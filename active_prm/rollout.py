from typing import List, Tuple, Optional
import os
from contextlib import contextmanager
import logging
import time
import requests
from requests import ConnectionError
from tqdm import tqdm
from collections import defaultdict
import pickle as pkl

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tensordict import TensorDict
import hydra
from omegaconf import DictConfig, OmegaConf
from vllm import LLM, SamplingParams, RequestOutput, TextPrompt
from transformers import AutoTokenizer
from datasets import Dataset
from utils import *
from dataset import HFDataset, collate_fn, GSM8KDataset, OpenThoughtsDataset, VerifierDataset, VerifierCollator
from math_verify import math_metric, LatexExtractionConfig, ExprExtractionConfig, parse
from math_verify.errors import TimeoutException
import wandb
# borrows code from verl's vllmrollout implementation

logger = logging.getLogger(__name__)

import re


def _post_process_text_outputs(request_outputs: List[RequestOutput], pad_token_id) -> List[str]:
    # for n = 1
    vllm_outputs = []
    for output in request_outputs:
        vllm_outputs.append(output.outputs[0].text)
    return vllm_outputs
        

def _post_process_outputs(request_outputs: List[RequestOutput], pad_token_id) -> Tuple[torch.Tensor, torch.Tensor]:
    output_token_ids = []
    logprobs = []
    for request_output in request_outputs:  # List[RequestOutput]
        outputs = request_output.outputs
        for output in outputs:  # List[CompletionOutput], usually len == 1
            output_token_ids.append(torch.tensor(output.token_ids))
            # TODO(shengguangming): can be optimzied by rewrite the Sampler._get_logprobs() logits
            logprobs_dicts = output.logprobs
            if logprobs_dicts is not None:
                logprob = []
                for logprobs_dict, id in zip(logprobs_dicts, output.token_ids):
                    logprob.append(logprobs_dict[id].logprob)
                logprobs.append(torch.tensor(logprob))

    output_token_ids = pad_sequence(output_token_ids, batch_first=True, padding_value=pad_token_id)
    if len(logprobs) > 0:
        logprobs = pad_sequence(logprobs, batch_first=True, padding_value=pad_token_id)
    return output_token_ids, logprobs
def _pre_process_inputs_right(pad_token_id, prompt_token_ids: torch.Tensor) -> List[int]:
    # Find the index of the last non-padded token because it is padded on the right
    non_pad_indices = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)
    if non_pad_indices.size(0) == 0:
        # If all tokens are padding tokens, return an empty list
        return []
    last_non_pad_index = non_pad_indices[-1][0]
    # Slice the tensor to remove right padding
    token_ids = prompt_token_ids[:last_non_pad_index + 1].tolist()
    return token_ids

class VLLMRollout:
    def __init__(self, config: DictConfig, **kwargs):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
            model_hf_config: the huggingface config to initiallize the generating model in vllm
            **kwargs: train_tp, for Megatron Backend to initialize hybrid engine (zero redundancy) process group
        """
        self.config = config
        
        assert not (not config.enforce_eager and config.free_cache_engine), \
            "disable CUDA graph (enforce_eager = False) if free cache engine"
        self.label_map = {
            'great' : 0,
            'okay' : 1,
            'bad' : 2,
            None : 3,
        }
        tensor_parallel_size = self.config.get('tensor_model_parallel_size', 1)
        # assert tensor_parallel_size <= torch.distributed.get_world_size(), \
        #     "tensor parallel size should be less than or equal to the world size"
        # max_num_batched_tokens = self.config.get('max_num_batched_tokens', 8192)
        self.max_response_length = self.config.get('step_response_length')
        self.num_steps = self.config.get('max_trajectory_steps')
        max_num_batched_tokens = self.max_response_length * 2 # in order to do chunked prefill
        # print(f"Debug check: Rollout response length {self.max_response_length}", f"enforce eager property: {config.enforce_eager}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model)
        if self.config.verifier:
            self.dataset = VerifierDataset(self.config.get('question_dataset'), self.tokenizer, is_traj=self.config.is_traj, max_length=self.config.max_prompt_length)
            self.collate_fn = VerifierCollator(self.tokenizer, self.config.max_prompt_length)
        else:
            self.collate_fn = collate_fn
            if 'gsm8k' in self.config.get('question_dataset'):
                self.dataset = GSM8KDataset(self.config.get('question_dataset'), self.tokenizer, max_length=self.config.max_prompt_length, split=config.split)
            elif 'openthoughts' in self.config.get('question_dataset').lower():
                self.dataset = OpenThoughtsDataset(self.config.get('question_dataset'), self.tokenizer, max_response_length=self.max_response_length, max_prompt_length=self.config.max_prompt_length)
            else:
                self.dataset = HFDataset(self.config.get('question_dataset'), self.tokenizer, max_length=self.config.max_prompt_length, split=config.split)
        if self.config.batch_size == -1:
            self.config.batch_size = len(self.dataset)  # use the whole dataset as a batch
        self.dataloader = DataLoader(self.dataset, batch_size=self.config.batch_size, shuffle=False, collate_fn=self.collate_fn)
        self.inference_engine = LLM(
            model=self.config.model,
            tokenizer=self.config.model,
            tensor_parallel_size=tensor_parallel_size,
            dtype=self.config.dtype,
            enforce_eager=self.config.enforce_eager, # hacky
            gpu_memory_utilization=config.gpu_memory_utilization,
            skip_tokenizer_init=False,
            disable_log_stats=config.disable_log_stats,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_chunked_prefill=config.enable_chunked_prefill,
            max_num_seqs=config.max_num_seqs,
            disable_custom_all_reduce=True,
        )
        # Offload vllm model to reduce peak memory usage
        # self.inference_engine.sleep()

        kwargs = dict(
            n=1,
            logprobs=0,  # can be set to 0 and let actor to recompute
            max_tokens=self.max_response_length, # this is for the actor case, which should be the default. Only when judge is called do we change this
        )

        # we may detokenize the result all together later
        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs[k] = config.get(k)
        encoded_eos = [self.tokenizer.eos_token_id]
        # custom_eos_tokens = [tokenizer.encode('\n\n'), tokenizer.encode('.\n\n')]
        kwargs['stop_token_ids'] = encoded_eos
        print(f"kwargs: {kwargs}")
        # my change - going to add more custom eos_token_ids here
        self.sampling_params = SamplingParams(**kwargs)
        self.pad_token_id = self.tokenizer.pad_token_id
        self.chunk_keywords = [
            'wait',
            'double-check',
            'alternatively',
            'make sure',
            'another way',
            'verify',
            'to confirm'
        ]
    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        # if len(old_sampling_params_args):
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)
    @torch.no_grad()
    def generate_rollouts(self, prompts: List[str], **kwargs):
        """
        Method to generate per-step rollouts, for up to self.max_response_length.
        Args:
            inputs (torch.TensorDict): A dictionary containing the following keys:
                - input_ids (torch.Tensor): Tensor containing the input IDs.
                - attention_mask (torch.Tensor): Tensor containing the attention mask.
                - answer_mask (torch.Tensor): Tensor containing the answer mask
        """
        # idx = prompts['input_ids']  # (bs, prompt_length)
        # left-padded attention_mask
        # attention_mask = prompts['attention_mask']
        # used to construct attention_mask
        # batch_size = idx.size(0)
        do_sample = kwargs.get('do_sample', True)
        if not do_sample:
            kwargs = {
                'best_of': 1,
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0,
                'n': 1  # if greedy, only 1 response
            }

        # users can customize different sampling_params at different run
        # idx_list = []
        # for i in range(batch_size):
        #     idx_list.append(_pre_process_inputs_right(self.pad_token_id, idx[i]))
        with self.update_sampling_params(**kwargs):
            output = self.inference_engine.generate(
                sampling_params=self.sampling_params,
                prompts=[TextPrompt(prompt=prompt) for prompt in prompts],
                use_tqdm=True)
            # import code; code.interact(local=dict(globals(), **locals()))
            vllm_outputs = _post_process_text_outputs(output, self.pad_token_id)
            # response = output[0].to(idx.device)
            # if response.shape[1] < self.max_response_length:
            #     response = pad_sequence_to_length(response, self.max_response_length, self.pad_token_id)
            #     # log_probs = pad_sequence_to_length(log_probs, self.config.response_length, self.pad_token_id)
        # both idx and response are padded but we need to merge them together and repad
        # notice we don't include the custom eos tokens because this is the actual answer tokens
        # response_attention_mask = get_eos_mask(response_id=response, eos_token=self.tokenizer.eos_token_id, dtype=attention_mask.dtype)
        # attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        # response = self.tokenizer.batch_decode(response, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        # batch = TensorDict(
        #     {
        #         'input_ids': seq,
        #         'attention_mask': attention_mask,
        #     },
        #     batch_size=batch_size)
        return vllm_outputs
    def get_rollouts(self):
        """
        Iterates through the question dataset and selects a number of questions to get trajectories for
        """
        bs = self.config.batch_size
        print("Dataset length", len(self.dataset))
        verify_func = math_metric(
            gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
            aggregation_function=max,
            precision=6
        )
        
        # self.inference_engine.wake_up()
        for ind, batch in enumerate(tqdm(self.dataloader, desc="Batch progress")):
            new_inputs, dataset_correctness, dataset_answers, dataset_questions = [], [], [], []
            if ind in self.config.resume_ind:
                continue
            answers = batch['answers']
            questions = batch['questions']
            # initial_prompts = TensorDict(
            #     {
            #         'input_ids': batch['input_ids'],
            #         'attention_mask': batch['attention_mask'],
            #     },
            # )
            if self.config.n > 1:
                # initial_prompts = repeat_interleave(initial_prompts, repeats=self.config.n) # for diverse sampling
                answers = [answer for answer in answers for _ in range(self.config.n)]
                questions = [question for question in questions for _ in range(self.config.n)]
            # import code; code.interact(local=dict(globals(), **locals()))
            responses = self.generate_rollouts(prompts=questions, do_sample=True)
            
            correctness, filtered_answers, filtered_questions, filtered_responses = [], [], [], []
            for i in range(0, len(responses), self.config.n):
                num_correct = 0
                possible_correctness, possible_answers, possible_questions, possible_responses = [], [], [], []
                for response in responses[i:i + self.config.n]:
                    # trunc = truncate_after_nth_boxed(response, 1)
                    # if trunc is not None:
                    #     try:
                    #         is_correct, _ = verify_func([answers[i]], [trunc])
                    #         num_correct += is_correct
                            
                    #     except (Exception, TimeoutException) as e:
                    #         is_correct = None
                    #         logger.warning(f"Error verifying response {i}: {e}")
                    possible_correctness.append(None)
                    possible_answers.append(answers[i])
                    possible_questions.append(questions[i])
                    possible_responses.append(response)
                # if num_correct >= self.config.n * 0.2 and num_correct <= self.config.n * 0.8:
                correctness.extend(possible_correctness)
                filtered_answers.extend(possible_answers)
                filtered_questions.extend(possible_questions)
                filtered_responses.extend(possible_responses)
                    # Skip adding to correctness if there's an exception
            
            # https://arxiv.org/pdf/2504.05419v1 - using the answer processing algorithm giving in section 3.1
            # for response in responses:
            #     # paragraphs = response.split('\n\n') 
            #     response = response.replace('\n\n', '<extra_0>')
            # Process the rollouts as needed - here response_steps contains the actual responses of each, but we need the answer masks to filter everything out as well
            # new_inputs += [response.replace('\n\n', '<extra_0>') + '<extra_0>' for response in responses]
            print("inp", filtered_responses[:3])
            print("labsl", correctness[:3])
            print("filtered_answers", filtered_answers[:3])
            print("questions", filtered_questions[:3])
            new_inputs += filtered_responses
            dataset_correctness += correctness
            dataset_answers += filtered_answers
            dataset_questions += filtered_questions
            if (ind % self.config.save_interval and ind > 0) or ind == len(self.dataloader) - 1 or self.config.save_interval == 1:
                os.makedirs(self.config.output_path, exist_ok=True)
                with open(f"{self.config.output_path}/rollouts_{ind}_bs_{self.config.batch_size}_sI_{self.config.save_interval}.pkl", 'wb') as f:
                    save_dict = {
                        'inputs': new_inputs,
                        'correctness': dataset_correctness,
                        'answers': dataset_answers,
                        'questions' : dataset_questions
                    }
                    pkl.dump(save_dict, f)
        return {
            'inputs': new_inputs,
            'correctness': dataset_correctness,
            'answers': dataset_answers,
            'questions' : dataset_questions
        }
    def traj_verification_rollouts(self):
        traj_labels = []
        for i, batch in enumerate(tqdm(self.dataloader, desc="Batch progress")):
            if i < self.config.resume_ind:
                continue
            batch_traj_labels = []
            questions = batch['question']
            num_steps = batch['num_steps']
            print(num_steps)
            initial_prompts = TensorDict(
                {
                    'input_ids': batch['input_ids'],
                    'attention_mask': batch['attention_mask'],
                },
            )
            if self.config.n > 1:
                # initial_prompts = repeat_interleave(initial_prompts, repeats=self.config.n) # for diverse sampling
                questions = [question for question in questions for _ in range(self.config.n)]
            responses = self.generate_rollouts(initial_prompts, do_sample=True)
            # print(responses[0], responses[self.config.n])
            for ind in range(0, len(responses), self.config.n):
                batch_ind = ind // self.config.n
                matches = defaultdict()
                matches[None] = 0
                for response in responses[ind:ind + self.config.n]:
                    conclusion_pattern = re.compile(r"<conclusion>(.*?)</conclusion>", re.DOTALL)
                    match = conclusion_pattern.search(response)
                    if match:
                        conclusion_text = match.group(1).strip()
                    else:
                        conclusion_text = None
                    if conclusion_text is not None:
                        conclusion_text = conclusion_text.replace('\n', '')
                        if conclusion_text.lower() == "correct":
                            matches["correct"] = matches.get("correct", 0) + 1
                        elif conclusion_text.lower() == "incorrect":
                            paragraph_number = response.count('<analysis_') # the count tell us what paragraph number it is
                            matches[paragraph_number] = matches.get(paragraph_number, 0) + 1
                max_value = max(matches.values())
                most_common_paragraph = min(key for key, value in matches.items() if value == max_value)
                if most_common_paragraph is None:
                    batch_traj_labels.append(None)  # All paragraphs are correct
                elif most_common_paragraph == "correct":
                    input_li = [1] * num_steps[batch_ind]
                    batch_traj_labels.append(input_li)  # All paragraphs are correct
                else:
                    bad_index = most_common_paragraph
                    input_li = [1] * (bad_index - 1) + [0] + [1] * (num_steps[batch_ind] - bad_index)
                    batch_traj_labels.append(input_li)  # All paragraphs
            # list of lists
            batch_traj_labels = [int("".join(str(digit) for digit in traj)) if traj is not None else None for traj in batch_traj_labels]
            traj_labels.extend(batch_traj_labels)
            if (i % self.config.save_interval and i > 0) or i == len(self.dataloader) - 1:
                with open(f"{self.config.output_path}/traj_labels_{i}_bs_{self.config.batch_size}.pkl", 'wb') as f:
                    pkl.dump(traj_labels, f)
            
        print(traj_labels)
        return traj_labels
    def step_verification_rollouts(self):
        
        key_preference_order = ["bad", "okay", "great", None] # pessimistic focused labeler
        for i, batch in enumerate(tqdm(self.dataloader, desc="Batch progress")):
            step_labels = []
            if i not in self.config.resume_ind:
                continue
            questions = batch['question']
            num_steps = batch['num_steps']
            initial_prompts = TensorDict(
                {
                    'input_ids': batch['input_ids'],
                    'attention_mask': batch['attention_mask'],
                },
            )
            if self.config.n > 1:
                # initial_prompts = repeat_interleave(initial_prompts, repeats=self.config.n) # for diverse sampling
                questions = [question for question in questions for _ in range(self.config.n)]
            responses = self.generate_rollouts(initial_prompts, do_sample=True)
            for ind in range(0, len(responses), self.config.n):
                batch_ind = ind // self.config.n
                matches_list = [defaultdict(int) for _ in range(num_steps[batch_ind])]
                valid_response = False
                for response in responses[ind:ind + self.config.n]:
                    # we have to try two different cases: boxed{[]} and \boxed, \boxed, \boxed
                    matches = last_boxed_only_string(response)
                    if matches is None:
                        print("Boxed was not in actual string")
                        continue
                    try:
                        matches = remove_boxed(matches).strip()
                        matches = matches.split(",")
                        matches = [re.sub(r'[^a-zA-Z]', '', l) for l in matches]
                    except Exception as e:
                        print("Found some boxed, but there was an error in processing")
                    if len(matches) != len(matches_list):
                        print("Differing lengths in match and matches_list, trying alternate methods")
                        print("num steps", num_steps[batch_ind])
                        print("Matches", matches)
                        print("Response", response)
                        continue
                        
                    # want to do majority voting here on each of the steps to get something
                    for match_ind, match in enumerate(matches):
                        if match.lower() in ["great", "okay", "bad"]:
                            matches_list[match_ind][match.lower()] += 1
                        else:
                            matches_list[match_ind][None] = 0
                    valid_response = True
                # Now we have a list of dictionaries, one for each step
                labels = []
                if valid_response:
                    for j in range(num_steps[batch_ind]):
                        # Find the most common match for each step
                        # print(matches_list[i])
                        max_val = max(matches_list[j].values())
                        candidate_keys = [k for k, v in matches_list[j].items() if v == max_val]
                        candidate_keys = [k for k in candidate_keys if k in key_preference_order]
                        # print(candidate_keys)
                        candidate_keys.sort(key=lambda x : key_preference_order.index(x))
                        labels.append(self.label_map[candidate_keys[0]])
                else:
                    labels = [self.label_map[None]] * num_steps[batch_ind]  # if no valid response, we just put None
                # labels = "".join(str(digit) for digit in labels) # issue with strings - we still need to think of a good way to represent step labels
                step_labels.append(labels)
            if (i % self.config.save_interval == 0 and i > 0) or i == len(self.dataloader) - 1 or self.config.save_interval == 1:
                pkl.dump(step_labels, open(f"{self.config.output_path}/step_labels_{i}_bs_{self.config.batch_size}_sI_{self.config.save_interval}.pkl", 'wb'))
            print(step_labels)
        return step_labels

class VLLMClient:
    "Using a wrapper over the serving VLLM client, from TRL"
    """
    A client class to interact with a vLLM server.

    This class provides methods to generate completions, initialize and manage weight update groups, and update model
    weights in a distributed setting. Before using it, start the vLLM server with `trl vllm-serve`.

    Args:
        host (`str`, *optional*, defaults to `"0.0.0.0"`):
            IP address of the vLLM server.
        server_port (`int`, *optional*, defaults to `8000`):
            Port number of the vLLM server.
        group_port (`int`, *optional*, defaults to `51216`):
            Port number for the weight update group.
        connection_timeout (`float`, *optional*, defaults to `0.0`):
            Total timeout duration in seconds to wait for the server to be up. If the server is not up after the
            timeout, a `ConnectionError` is raised.

    Examples:
        Run the vLLM server with the model `Qwen/Qwen2.5-7B`:

        ```
        $ trl vllm-serve --model Qwen/Qwen2.5-7B
        ...
        INFO:     Application startup complete.
        INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
        ```

        Use the client to generate completions and update model weights:

        ```python
        >>> from trl.extras.vllm_client import VLLMClient
        >>> client = VLLMClient()
        >>> client.generate(["Hello, AI!", "Tell me a joke"])
        [[2980, 498, 1492, 752, 448, 264, 13027, 8645, 30, 358, 2776, 4460, 311, 3270, 264, 2025],
         [911, 7988, 1251, 382, 3838, 653, 498, 1618, 4325, 879, 2581, 20027, 264, 21428, 30, 362]]

        >>> from transformers import AutoModelForCausalLM
        >>> model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B", device_map="cuda")
        >>> client.init_communicator()
        >>> client.update_model_params(model)
        ```
    """

    def __init__(
        self, host: str = "0.0.0.0", server_port: int = 8000, group_port: int = 51216, connection_timeout: float = 0.0
    ):
        self.session = requests.Session()
        self.host = host
        self.server_port = server_port
        self.group_port = group_port
        self.check_server(connection_timeout, retry_interval=10)  # check server and fail after timeout

    def check_server(self, total_timeout: float = 0.0, retry_interval: float = 2.0):
        """
        Check server availability with retries on failure, within a total timeout duration. If the server is not up
        after the total timeout duration, raise a `ConnectionError`.

        Args:
            retry_interval (`float`, *optional*, defaults to `2.0`):
                Interval in seconds between retries.
            total_timeout (`float`, *optional*, defaults to `0.0`):
                Total timeout duration in seconds.
        """
        url = f"http://{self.host}:{self.server_port}/health/"
        start_time = time.time()  # Record the start time

        while True:
            try:
                response = requests.get(url)
            except requests.exceptions.RequestException as exc:
                # Check if the total timeout duration has passed
                elapsed_time = time.time() - start_time
                if elapsed_time >= total_timeout:
                    raise ConnectionError(
                        f"The vLLM server can't be reached at {self.host}:{self.server_port} after {total_timeout} "
                        "seconds. Make sure the server is running by running `trl vllm-serve`."
                    ) from exc
            else:
                if response.status_code == 200:
                    logger.info("Server is up!")
                    return None

            # Retry logic: wait before trying again
            logger.info(f"Server is not up yet. Retrying in {retry_interval} seconds...")
            time.sleep(retry_interval)

    def generate(
        self,
        prompts: list[str],
        n: int = 1,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        max_tokens: int = 16,
        guided_decoding_regex: Optional[str] = None,
    ) -> list[list[int]]:
        """
        Generates model completions for the provided prompts.

        Args:
            prompts (`list[str]`):
                List of text prompts for which the model will generate completions.
            n (`int`, *optional*, defaults to `1`):
                Number of completions to generate for each prompt.
            repetition_penalty (`float`, *optional*, defaults to `1.0`):
                Parameter for repetition penalty. 1.0 means no penalty.
            temperature (`float`, *optional*, defaults to `1.0`):
                Temperature parameter for sampling. Higher values increase diversity.
            top_p (`float`, *optional*, defaults to `1.0`):
                Top-p sampling parameter.`1.0` means no truncation.
            top_k (`int`, *optional*, defaults to `-1`):
                Top-k sampling parameter. `-1` means no truncation.
            min_p (`float`, *optional*, defaults to `0.0`):
                Minimum probability for sampling.
            max_tokens (`int`, *optional*, defaults to `16`):
                Maximum number of tokens to generate for each prompt.
            guided_decoding_regex (`str` or `None`, *optional*, defaults to `None`):
                Regular expression to guide the decoding process.

        Returns:
            `list[list[int]]`:
                List of lists of token IDs representing the model-generated completions for each prompt.
        """
        url = f"http://{self.host}:{self.server_port}/generate/"
        response = self.session.post(
            url,
            json={
                "prompts": prompts,
                "n": n,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "max_tokens": max_tokens,
                "repetition_penalty" : repetition_penalty,
            },
        )
        if response.status_code == 200:
            return response.json()["completion_ids"]
        else:
            raise Exception(f"Request failed: {response.status_code}, {response.text}")

@hydra.main(config_path="config", config_name="rollout_generator")
def main(cfg : DictConfig):
    # collect rollouts here
    print(OmegaConf.to_yaml(cfg))
    wandb.init(project="qwen32b_rollouts", name="testing_run", config=None)
    rollout = VLLMRollout(config=cfg)
    if cfg.verifier:
        if cfg.is_traj:
            new_dataset = rollout.traj_verification_rollouts()
            pkl.dump(new_dataset, open(f"{cfg.output_path}/traj_labels_last.pkl", 'wb'))
        else:
            new_dataset = rollout.step_verification_rollouts()
            pkl.dump(new_dataset, open(f"{cfg.output_path}/step_labels_last.pkl", 'wb'))
        # if it's verification we just pickle it
    else:
        new_dataset = rollout.get_rollouts()
        # Unify list of dictionaries into one larger dictionary
        import code; code.interact(local=dict(globals(), **locals()))
        unified_dataset = {}
        if new_dataset:
            # Get all keys from the first dictionary
            keys = new_dataset[0].keys()
            # For each key, collect all values from all dictionaries
            for key in keys:
                unified_dataset[key] = [item[key] for item in new_dataset]
            new_dataset = unified_dataset
        hf_dataset = Dataset.from_dict(new_dataset)

        # import code; code.interact(local=dict(globals(), **locals()))
        hf_dataset.to_parquet(f"{cfg.output_path}/processed.parquet")
    for i in range(cfg.num_examine):
        print("sample row from dataset")
        print(new_dataset['inputs'][i])
        print(new_dataset['correctness'][i])
        print(new_dataset['answers'][i])
        print(new_dataset['questions'][i])


if __name__ == '__main__':
    main()



