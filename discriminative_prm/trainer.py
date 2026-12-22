import os
from typing import Callable, Optional, Union, List, Tuple, Optional
import inspect
import importlib.metadata
import re
from collections import defaultdict

from packaging import version
from omegaconf import DictConfig, OmegaConf
import torch
from torch import Tensor
from tensordict import TensorDict
from torch.utils.data import Dataset, IterableDataset
from torch.nn import functional as F
import torch.distributed as dist

from transformers import Trainer, TrainingArguments, DataCollator, AutoModel, AutoTokenizer
from transformers.utils import logging, is_peft_available
from openai import OpenAI
import wandb

from utils import *
from prompts import HUMAN_LABELLER_PROMPT, TRAJ_LABEL_PROMPT
from prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel
from prm_modelling.modeling_qwen3_rm import Qwen3ForProcessRewardModel
from rollout import VLLMClient

from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
logger = logging.get_logger(__name__)

if is_peft_available():
    from peft import PeftModel


def redistribute_filtered(filtered_outputs: TensorDict):
    """Evenly scatter a TensorDict across processes so that each rank receives an equal slice."""
    world_size = dist.get_world_size()
    if world_size == 1:
        return filtered_outputs
    bs = filtered_outputs.size(0)
    splits = get_split_sizes(bs, world_size)
    split = [TensorDict() for i in range(world_size)]
    for k, tensor in filtered_outputs.items():
        tensor_chunks = torch.split(tensor, splits, dim=0)
        for rank in range(world_size):
            split[rank][k] = tensor_chunks[rank]
    return split

def distribute_tensor_from_rank0_sendrecv(tensor_on_rank0: Optional[Tensor]) -> Tensor:
    """
    Distributes a single Tensor from Rank 0 to all ranks using point-to-point
    send/recv operations.

    Args:
        tensor_on_rank0: The Tensor containing the full data on Rank 0.
                         Should be None on other ranks.

    Returns:
        The portion (chunk) of the Tensor belonging to the current rank.
        Returns an empty tensor if the input was empty or if the
        current rank receives no data (e.g., bs < world_size).
    """
    world_size = 1
    rank = 0
    device = torch.device("cuda") # Default device

    # # Check if distributed environment is initialized
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        # Attempt to get the current device for the rank
        if torch.cuda.is_available():
            try:
                 # Get device from PyTorch distributed settings if possible
                 device = torch.device(f"cuda:{dist.get_rank() % torch.cuda.device_count()}")
            except Exception:
                 # Fallback if rank device mapping isn't trivial
                 device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        # Non-distributed case
        if tensor_on_rank0 is None:
             print("Warning: distribute_tensor_from_rank0_sendrecv called with None in non-distributed mode.")
             # Return an empty tensor in this ambiguous case
             return torch.empty(0)
        # Ensure tensor is on the correct device even in single-process mode
        return tensor_on_rank0.to(device)

    # If only one process, return the data directly
    if world_size == 1:
        if tensor_on_rank0 is None:
             # Should not happen if called correctly, but handle defensively
             print("Error: tensor_on_rank0 is None in world_size=1 scenario.")
             return torch.empty(0, device=device)
        return tensor_on_rank0.to(device) # Ensure device placement

    # --- Rank 0 Logic ---
    if rank == 0:
        if tensor_on_rank0 is None:
            raise ValueError("Rank 0 must provide the tensor_on_rank0.")
        if not isinstance(tensor_on_rank0, Tensor):
             raise TypeError(f"Rank 0: Input must be a torch.Tensor, got {type(tensor_on_rank0)}")

        # Ensure data is on the correct device before splitting/sending
        tensor_on_rank0 = tensor_on_rank0.to(device)

        bs = tensor_on_rank0.size(0) if tensor_on_rank0.ndim > 0 else 0
        shape_suffix = tensor_on_rank0.shape[1:]
        dtype = tensor_on_rank0.dtype

        # 1. Calculate split sizes
        split_sizes = get_split_sizes(bs, world_size)

        # 2. Broadcast metadata (bs, shape suffix, dtype)
        #    Pack metadata into a list for broadcast_object_list
        metadata = {
            'bs': bs,
            'shape_suffix': shape_suffix,
            'dtype': dtype
        }
        metadata_list = [metadata]
        dist.broadcast_object_list(metadata_list, src=0)
        # print(f"Rank 0: Broadcasted metadata: {metadata}")

        # 3. Split tensor and send chunks
        tensor_chunks = []
        if bs > 0:
            tensor_chunks = list(torch.split(tensor_on_rank0, split_sizes, dim=0))
        else:
            # Handle zero batch size case - create empty tensors for all ranks
            tensor_chunks = [torch.empty(torch.Size([0, *shape_suffix]), dtype=dtype, device=device) for _ in range(world_size)]
        # print("Split sizes", split_sizes, "bs", bs)
        # print(f"Rank 0: Sending chunks...")
        for dest_rank in range(1, world_size):
            chunk_to_send = tensor_chunks[dest_rank]
            dist.send(tensor=chunk_to_send, dst=dest_rank)
            # Optional: Add barrier/wait handles if needed
        # 4. Keep Rank 0's chunk
        local_tensor = tensor_chunks[0]
        # print(f"Rank 0: Kept local chunk.")

    # --- Ranks > 0 Logic ---
    else:
        # 1. Receive metadata broadcasted from Rank 0

        metadata_list = [None]
        dist.broadcast_object_list(metadata_list, src=0)
        metadata = metadata_list[0]
        # print("metadata", metadata)
        if not isinstance(metadata, dict):
             raise RuntimeError(f"Rank {rank}: Did not receive valid metadata from Rank 0.")
        # print(f"Rank {rank}: Received metadata: {metadata}")

        received_bs = metadata['bs']
        shape_suffix = metadata['shape_suffix']
        dtype = metadata['dtype']

        # 2. Calculate expected chunk size for this rank
        split_sizes = get_split_sizes(received_bs, world_size)
        my_chunk_size = split_sizes[rank]

        # 3. Allocate buffer and receive tensor chunk
        expected_shape = torch.Size([my_chunk_size, *shape_suffix])
        local_tensor = torch.empty(expected_shape, dtype=dtype, device=device)

        # print(f"Rank {rank}: Receiving chunk with shape {expected_shape}...")
        # Only receive if the expected size is non-zero
        if my_chunk_size > 0:
            dist.recv(tensor=local_tensor, src=0)
            # print(f"Rank {rank}: Received local chunk.")
        # else:
        #     print(f"Rank {rank}: Expecting 0 items, not receiving tensor data.")


    # Return the specific chunk of data for the current rank
    return local_tensor

def _is_peft_model(model):
    if is_peft_available():
        classes_to_check = (PeftModel,) if is_peft_available() else ()
        # Here we also check if the model is an instance of `PeftMixedModel` introduced in peft>=0.7.0: https://github.com/huggingface/transformers/pull/28321
        if version.parse(importlib.metadata.version("peft")) >= version.parse("0.7.0"):
            from peft import PeftMixedModel
            classes_to_check = (*classes_to_check, PeftMixedModel)
        return isinstance(model, classes_to_check)
    return False
def get_output_dir(base_output_dir: str) -> str:
    """
    Generates a new output directory by finding the next available numbered folder
    in the base output directory. If the base directory already exists, it does not
    create it again.

    Args:
        base_output_dir (str): The base directory where output folders are created.

    Returns:
        str: The path to the newly created or existing output directory.
    """
    if not os.path.exists(base_output_dir):
        os.makedirs(base_output_dir)
    existing_dirs = [d for d in os.listdir(base_output_dir) if os.path.isdir(os.path.join(base_output_dir, d))]
    existing_numbers = sorted(
        [int(d) for d in existing_dirs if d.isdigit()],
        key=lambda x: x
    )
    next_number = 0
    for num in existing_numbers:
        if num != next_number:
            break
        next_number += 1
    new_output_dir = os.path.join(base_output_dir, str(next_number))
    if not os.path.exists(new_output_dir):
        os.makedirs(new_output_dir)
    return new_output_dir

class DiscriminativePRMTrainer(Trainer):
    
    def __init__(
        self,
        # fill this out later
        config : DictConfig,
        tokenizer: AutoTokenizer,
        data_collator: Optional[DataCollator] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset, "datasets.Dataset"]] = None,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset], "datasets.Dataset"]] = None,
        compute_loss_func : Optional[Callable] = None,
        **kwargs
    ):
        self.config = config
        training_args_dict = OmegaConf.to_container(config.training_args, resolve=True)
        self.compute_loss_func = compute_loss_func
        training_args = TrainingArguments(**training_args_dict)
        model = None
        if 'qwen2' in config.prm_path.lower():
            model = Qwen2ForProcessRewardModel.from_pretrained(config.prm_path, torch_dtype=torch.float32)
        elif 'qwen3' in config.prm_path.lower():
            model = Qwen3ForProcessRewardModel.from_pretrained(config.prm_path, torch_dtype=torch.float32)

        self.total_labels = 0
        self.trained_labels = 0
        super().__init__(
            model=model,
            processing_class=tokenizer,
            args=training_args,
            compute_loss_func=compute_loss_func,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            **kwargs)
        self.human_model = config.human_labeller.model_name
        inference_type = config.human_labeller.human_labeller_type
        if "local" == inference_type:
            # self.url = f"https://{self.config.human_labeller.host}:{self.config.human_labeller.server_port}"
            # self.client = OpenAI(base_url=self.url, api_key="EMPTY")
            self.client = VLLMClient(host=self.config.human_labeller.host, server_port=self.config.human_labeller.server_port, connection_timeout=1000) # 1000 seconds is >=15 min, more than enough time
            self.human_tokenizer = AutoTokenizer.from_pretrained(self.human_model)
        elif "openrouter" == inference_type: # openrouter, or some other api
            self.client = OpenAI(api_key=config.human_labeller, base_url="https://openrouter.ai/api/v1")
        elif "testing_dummy" == inference_type:
            self.client = None
        else:
            raise NotImplementedError
        if "DeepSeek-R1-Distill" in self.config.prm_path:
            self.step_sep_id = 151665
            self.assistant_start = "<｜Assistant｜>"
            self.user_start = "<｜User｜>"
        elif "Qwen2.5-Math-PRM" in self.config.prm_path:
            self.step_sep_id = 151651
            self.assistant_start = "<|im_start|>"
        else:
            raise Exception("Please provide a valid model path")
        print("Separation ID", self.step_sep_id)
        self.pad_value = 0 # makes it easier to get max probabilities, and get all nonzero values
        self.binary = True if model.config.num_labels == 2 else False
        self.good_index = 0
        if self.binary:
            self.bad_index = 1
            self.label_dict = {"good" : self.good_index, "bad": self.bad_index}
        else:
            self.okay_index = 1
            self.bad_index = 2
            self.label_dict = {"good" : self.good_index, "bad": self.bad_index, "okay" : self.okay_index}
        self.local_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.metrics = {}
    def _set_signature_columns_if_needed(self):
        "override to include source and correctness, don't need ground_truth though"
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            model_to_inspect = self.model
            if _is_peft_model(self.model):
                if hasattr(self.model, "get_base_model"):
                    model_to_inspect = self.model.get_base_model()
                else:
                    # PeftMixedModel do not provide a `get_base_model` method
                    model_to_inspect = self.model.base_model.model
            signature = inspect.signature(model_to_inspect.forward)
            self._signature_columns = list(signature.parameters.keys())
            
            # my change
            self._signature_columns += ['source', 'correct', 'inputs', 'problem', 'question']

            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids", "hard_labels"] + self.label_names))
    def flatten(self, traj_batch, logit_batch=None, label_batch=None, problems=None):
        """
        Flattens a batch of trajectories using the self.step_sep_id delimiter, lining up with the labels / logits
        
        Returns in the order: flat_inputs, flat_labels, flat_problems, flat_logits, the last three being empty lists
        if they are not included in the inputs
        """
        flat_logits, flat_inp, flat_labels, flat_problems = [], [], [], [] # for each step we need to also duplicate problems
        for ind, t in enumerate(traj_batch):
            delim = (t == self.step_sep_id).nonzero(as_tuple=True)[0]
            # bounds = torch.cat([torch.tensor([0], device=t.device), delim])
            # want to include the extra token as well
            if label_batch is not None: # add in indexing here to line up with the flattening
                label = label_batch[ind]
                label_chunks = [label[: min(bound + 1, label.shape[0])] for bound in delim]
                for chunk in label_chunks:
                    chunk[:-1] = -100
                flat_labels.extend(label_chunks)
            chunks = [t[: min(bound + 1, t.shape[0])] for bound in delim] # we need these for the online labelling case
            flat_inp.extend(chunks)
            if problems is not None:
                flat_problems.extend([problems[ind] for i in delim])
            if logit_batch is not None:
                flat_logits.extend(logit_batch[ind][i] for i in delim)
        if logit_batch is not None:
            flat_logits = torch.stack(flat_logits, dim=0)
        return pad_tensors_to_max_dim(tensor_list=flat_inp, pad_value=self.processing_class.pad_token_id), \
                    pad_tensors_to_max_dim(tensor_list=flat_labels, pad_value=-100), flat_problems, flat_logits
    def make_step_rewards(self, logits, token_masks, pad_value = 0.0):
        """
        Returns per step rewards as well as the input tokens for each step
        """
        probabilities = F.softmax(logits, dim=-1)
        probabilities = probabilities * token_masks.unsqueeze(-1)  # bs, seq_len, num_labels

        # Flatten the probabilities and token masks for batch processing
        batch_size, seq_len, num_labels = probabilities.size()

        # Reshape back to batch format while keeping all num_labels
        all_scores_res = probabilities.view(batch_size, seq_len, num_labels).cpu().tolist()
        all_scores_res = []
        for i in range(probabilities.size(0)): 
            sample = probabilities[i] # seq_len, num_labels
            positive_probs = sample[sample != 0].view(-1, num_labels) # valid_tokens, num_labels
            non_zero_elements_list = positive_probs.cpu() # tensor of shape (valid_tokens, num_labels)
            all_scores_res.append(non_zero_elements_list)
        # we need to pad here in order to be able to stack
        # all_scores_res is a bs list of tensors, each tensor is a valid_tokens x num_labels
        return pad_tensors_to_max_dim(all_scores_res, pad_value=pad_value) # pads each tensor to max_labels, padded with 0

    def create_label_mask(self, input_ids : torch.Tensor, is_step=False) -> torch.Tensor:
        """
        input_ids is of shape (batch_size, max_seq_len),
        labels is of shape (batch_size)
        """
        assert input_ids.ndim == 2
        label_mask = torch.zeros_like(input_ids)
        if is_step:
            # we only want the last <extra_0> token, since we are grading the step
            for ind in range(input_ids.shape[0]):
                last_occurrence = torch.nonzero(input_ids[ind] == self.step_sep_id, as_tuple=True)[0][-1]
                label_mask[ind][last_occurrence] = 1
            return label_mask.bool()
        return (input_ids == self.step_sep_id).bool()

    def algo2(self, step_labels: torch.Tensor, correct_mask: torch.Tensor):
        device = step_labels.device
        indices = torch.arange(step_labels.size(0), device=device)
        correct_mask = correct_mask.to(device=device)
        incorrect_mask = ~correct_mask
        d_incorrect = step_labels[incorrect_mask]
        if d_incorrect.numel():
            r1, _ = torch.max(d_incorrect[:, self.bad_index], dim=-1)
        else:
            r1 = torch.empty(0, device=device)

        correct_trajectories = step_labels[correct_mask]
        correct_indices = indices[correct_mask]
        d_pair_list, r2_list = [], []
        for traj, idx in zip(correct_trajectories, correct_indices):
            clean = traj[traj.any(dim=1)]
            max_label = clean.argmax(dim=-1)
            bad_pos = (max_label == self.bad_index).nonzero(as_tuple=True)[0]
            if bad_pos.numel():
                d_pair_list.append(idx)
                if bad_pos.numel() == 1:
                    r2_list.append(torch.tensor(0.0, device=device))
                else:
                    r2_list.append(clean[bad_pos[1:], self.bad_index].min())
        d_pair = torch.as_tensor(d_pair_list, dtype=torch.int32, device=device)
        r2 = torch.as_tensor(r2_list, dtype=torch.float32, device=device)
        return {
            "d_incorrect": incorrect_mask.nonzero(as_tuple=True)[0],
            "r1": r1,
            "d_pair": d_pair,
            "r2": r2,
        }

    def algo3(self, algo2_outputs: dict, uncert_measure: str = "margin"):
        inputs = algo2_outputs["inputs"]
        logits = algo2_outputs["logits"]
        traj_labels = algo2_outputs.get("labels", None)
        device = inputs.device
        batch_size = inputs.size(0)
        # choose k1
        d_incorrect, r1 = algo2_outputs["d_incorrect"], algo2_outputs["r1"]
        d1_indices = d_incorrect[torch.topk(r1, int(r1.shape[0] * self.config.discriminative_prm.k1), largest=False).indices] if r1.numel() else torch.empty(0, dtype=torch.long, device=device)

        d_pair, r2 = algo2_outputs["d_pair"], algo2_outputs["r2"]
        d2_indices = d_pair[torch.topk(r2, int(r2.shape[0] * self.config.discriminative_prm.k2), largest=False).indices] if r2.numel() else torch.empty(0, dtype=torch.long, device=device)

        # choose k3
        mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        mask[d1_indices] = 0
        mask[d2_indices] = 0
        d3_mask = mask.nonzero(as_tuple=True)[0]

        d12_indices = torch.cat([d1_indices, d2_indices])
        if d1_indices.numel() or d2_indices.numel():
            d12_inputs = inputs[d12_indices]
        else:
            d12_inputs = torch.empty(0, dtype=torch.int64, device=device)
        d12_labels = None
        if traj_labels is not None:
            d12_labels = traj_labels[d12_indices]
        # we can just copy the label shape here?

        # step_problems, traj_problems = [], []
        # for ind in range(inputs.shape[0]):
        #     if ind in d12_indices:
        #         traj_problems.append(algo2_outputs["problem"][ind])
        #     else:
        #         step_problems.append(algo2_outputs["problem"][ind])
        d3_inputs_full, d3_labels_full, step_problems, d3_logits_full = self.flatten(traj_batch=inputs[d3_mask], 
                            logit_batch=logits[d3_mask], label_batch=traj_labels[d3_mask] if traj_labels is not None else None, problems=None)
        d3_labels = None
        if uncert_measure == "margin" and d3_logits_full.numel():
            probs = F.softmax(d3_logits_full, dim=-1)
            margin = 1 - probs.max(dim=-1).values
            sel = torch.topk(margin, int(margin.shape[0] * self.config.discriminative_prm.k3), largest=True).indices
            if sel.shape[0] == 0:
                d3_inputs = torch.empty(0, dtype=torch.int64, device=device)
                d3_labels = torch.empty(0, dtype=torch.int64, device=device)
            else:
                d3_inputs = d3_inputs_full[sel]
                # step_problems = [step_problems[i] for i in sel]
                if traj_labels is not None:
                    d3_labels_full = d3_labels_full.to(device=device)
                    d3_labels = d3_labels_full[sel]
        else:
            raise NotImplementedError
        # final pad removal
        
        # keep d12 and d3 inputs + logits separate - we want to perform trajectory labelling on d12 and per-step labelling on d13
        # how do we keep d12 labelling 

        return TensorDict({
            "traj_inputs": d12_inputs,
            "traj_labels" : d12_labels,
            # "traj_problems" : traj_problems,
            "step_inputs": d3_inputs,
            "step_labels": d3_labels,
            # "step_problems" : step_problems
        })
        
        # union all together

    def query_step_human_labels(self, inputs, questions):
        # WIP
        word_inputs = self.processing_class.batch_decode(inputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        
        # each of these are already decoded
        labels = []
        prompts = []
        for inp, question in zip(word_inputs, questions):
            # need previous steps and current_step, so we need to decode again? word_inputs includes the extra_0 token, so we can remove and then
            # split on the extra_0 token
            inp = inp.split("\nassistant\n")[-1] # extract only the assistant message
            sep_split = inp.split("<extra_0>")[:-1] # extract the answer steps
            # if this is the first answer besides the first question, then we use none
            if len(sep_split) == 1:
                previous_steps = "None"
                current_step = sep_split[0]
            else:
                previous_steps, current_step = sep_split[:-1], sep_split[-1]
            prompt = HUMAN_LABELLER_PROMPT.format(question=question, previous_steps=previous_steps, current_step=current_step)
            prompt = prompt.replace('<think>', '')
            prompt = prompt.replace('</think>', '')
            self.human_tokenizer.apply_chat_template(
                [{"role" : "system", "content" : "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step and put your final answer within \\boxed{}."}, 
                {"role" : "user", "content" : prompt}], 
                add_generation_prompt=True, tokenize=False)
            prompts.append(prompt)

        
        completion_ids : List[List[int]] = self.client.generate(prompts,
                temperature=self.config.human_labeller.temperature,
                top_p=self.config.human_labeller.top_p,
                min_p=self.config.human_labeller.min_p,
                top_k=self.config.human_labeller.top_k,
                max_tokens=self.config.human_labeller.traj_response_length,
                repetition_penalty=self.config.human_labeller.repetition_penalty,
                n=self.config.human_labeller.n)
        responses = self.human_tokenizer.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True) # this will have length n
        print("step response", responses[0], questions[0])
        for ind in range(0, len(responses), self.config.human_labeller.n):
            matches = defaultdict(int)
            matches[None] = 0
            for response in responses[ind:ind + self.config.human_labeller.n]:
                boxed_resp = last_boxed_only_string(response)
                matches[boxed_resp] = matches.get(boxed_resp, 0) + 1
            most_common = max(matches, key=matches.get)
            if most_common is None or most_common.lower() not in ["good", "okay", "bad"]:
                labels.append(-100)  # All paragraphs are correct
            else:
                labels.append(self.label_dict[most_common])  # The most common paragraph number
        print("step labels", labels)
        labels = torch.tensor(labels)
        return labels
    
    def query_traj_human_labels(self, traj_inputs, traj_problems):
        """
        traj_inputs has shape: (num_trajs, input_length), where input_length is just some padding
        note: traj_inputs contains both the questions and the assistant response

        this should return a tensor that matches the traj_logits, which have labelled each extra_0 token
        """
        
        text_traj = self.processing_class.batch_decode(traj_inputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        # Plan: decode all the inputs back to get the separation strings, split according to those and then subsitute in paragraph numbers and construct prompts

        # after correctness labels are collected, if correct give a good label for all, and then give an incorrect label if not
        # our format for inputs is always this:
        # We first have a message telling the model to output in the boxed format
        # We then have a message telling the 
        labels = []
        responses, prompts = [], []
        for text, problem in zip(text_traj, traj_problems):
            assistant_message = text.split("\nassistant\n")[1].split('<extra_0>') # need a more robust method for this
            paragraphs = [f"<paragraph_{i+1}>\n{assistant_message[i]}\n<paragraph_{i+1}>" for i in range(len(assistant_message) - 1)]
            paragraphs = '\n'.join(paragraphs)
            prompt = TRAJ_LABEL_PROMPT.format(tagged_problem=problem, tagged_response=paragraphs)
            prompt = prompt.replace('<think>', '')
            prompt = prompt.replace('</think>', '')

            self.human_tokenizer.apply_chat_template([
                {"role" : "system", "content" : "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step and put your final answer with \\boxed{}."},
                {"role" : "user", "content" : prompt}], 
                add_generation_prompt=True, 
                tokenize=False)
            prompts.append(prompt)
            # import code; code.interact(local=locals())
        completion_ids : List[List[int]] = self.client.generate(prompts,
                temperature=self.config.human_labeller.temperature,
                top_p=self.config.human_labeller.top_p,
                min_p=self.config.human_labeller.min_p,
                top_k=self.config.human_labeller.top_k,
                max_tokens=self.config.human_labeller.traj_response_length,
                repetition_penalty=self.config.human_labeller.repetition_penalty,
                n=self.config.human_labeller.n)
        responses = self.human_tokenizer.batch_decode(completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True) # this will have length n * len(prompts)
        # models = self.client.models.list()
        # model = models.data[0].id

        # responses = self.client.chat.completions.create(
        #     messages=prompts,
        #     model=model,
        # )

        print("traj responses", prompts[0], responses[0])
        for ind in range(0, len(responses), self.config.human_labeller.n):
            matches = defaultdict()
            matches[None] = 0
            for response in responses[ind:ind + self.config.human_labeller.n]:
                # conclusion_pattern = re.compile(r"<conclusion>(.*?)</conclusion>", re.DOTALL)
                # match = conclusion_pattern.search(response)
                match = last_boxed_only_string(response)
                if match is not None:
                    if match.lower() == "correct":
                        labels.append(-1)
                    else:
                        paragraph_number = int(match) 
                        matches[paragraph_number] = matches.get(paragraph_number, 0) + 1
                #     pass
                # issue here: should we just switch to offline labelling and come in with an offline ground truth label? makes it much simpler but we lose the netural label
            most_common_paragraph = max(matches, key=matches.get)
            if most_common_paragraph is None:
                labels.append(-100)  # All paragraphs are correct
            else:
                labels.append(most_common_paragraph)  # The most common paragraph number

        print("traj labels", labels)        
        return torch.tensor(labels)
            
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        if self.model_accepts_loss_kwargs:
            loss_kwargs = {}
            if num_items_in_batch is not None:
                loss_kwargs["num_items_in_batch"] = num_items_in_batch
            inputs = {**inputs, **loss_kwargs}
        input_ids = inputs.get('input_ids')
        token_masks = (input_ids == self.step_sep_id)
        outputs = model(
            input_ids=inputs.get('input_ids'),
            attention_mask = inputs.get('attention_mask')
        )
        # by default, we get the model losses here IF we already got human
        step_labels = self.make_step_rewards(outputs.logits, token_masks, self.pad_value) # this gives a padded labels, so we're going to need to
        algo2_output = self.algo2(step_labels, inputs.get('correct').bool())
        total_labels = None
        if inputs.get("labels", None) is not None:
            total_labels = (inputs.get("labels", None) != -100).sum()
            self.total_labels += total_labels
            if self.world_size > 1:
                # Sum total_labels across all GPUs
                dist.all_reduce(total_labels, op=dist.ReduceOp.SUM)
                # Divide by world_size since each process adds to total_labels
        algo2_output.update({"inputs": input_ids, "logits": outputs.logits, "labels" : inputs.get("labels", None)})
        print("Finished algo2")
        # move everything to cuda
        final_gathered_dict_rank0 = {}
        if self.world_size > 1:
            # Iterate through items and gather differently based on type
            # we need to push up the d_incorrect and d_pair by batch_size
            algo2_output['d_incorrect'] += self.local_rank * self.args.per_device_train_batch_size
            algo2_output['d_pair'] += self.local_rank * self.args.per_device_train_batch_size
            for key, value in algo2_output.items():
                if torch.is_tensor(value):
                    # Pad tensors across processes (important if they might have different sizes)
                    # Choose dim carefully based on tensor shape, dim=0 is common for lists of things
                    # print(key, value, type(value))
                    value = value.to(self.accelerator.device)
                    padded_value = self.accelerator.pad_across_processes(value, dim=0, pad_index=-100)
                    # the only tensors that will be padded are r1,r2,d_incorrect,d_pair

                    # Gather tensors efficiently
                    gathered_tensors = self.accelerator.gather(padded_value)
                    # gathered_tensors is the stacked tensor on rank 0, or original tensor elsewhere

                    if self.accelerator.is_main_process:
                        # You might need to handle the gathered tensor structure
                        # accelerator.gather stacks along dim 0.
                        # Store the gathered tensor (potentially needs un-padding)
                        if key in ["d_incorrect", "d_pair", "r1", "r2"]:
                            final_gathered_dict_rank0[key] = unpad_tensor(tensor=gathered_tensors, pad_value=-100)
                        else:
                            final_gathered_dict_rank0[key] = gathered_tensors
                        # we can just unpad here
                        
                else:
                    # Gather non-tensor objects using gather_object
                    gathered_objects = None
                    if value is not None:
                        gathered_objects = self.accelerator.gather_for_metrics(value) # tensor agnostic version
                    # gathered_objects is a list of the objects from each rank (only on main process)

                    if self.accelerator.is_main_process:
                        final_gathered_dict_rank0[key] = gathered_objects
        else:
            # If only one process, just copy the local dictionary
            if self.accelerator.is_main_process:
                final_gathered_dict_rank0 = algo2_output.copy()

        if self.accelerator.is_main_process:
            # print("finished moving everything to main process")
            # would like some sort of metric here so we understand the deduction amount, like a tracking of how many step labels we train on?
            filtered = self.algo3(final_gathered_dict_rank0)
            # print("finished algo3")
            step_inputs = filtered['step_inputs']
            traj_inputs = filtered['traj_inputs']
            if inputs.get('labels', None) is None:
                print('querying')
                traj_labels = self.query_traj_human_labels(filtered["traj_inputs"], filtered["traj_problems"])
                step_labels = self.query_step_human_labels(filtered["step_inputs"], filtered["step_problems"])
                labeled_mask = torch.nonzero(step_labels != -100, as_tuple=True)[0]
                # we take out steps that were impossible to label after majority voting
                step_labels = step_labels[labeled_mask]
                step_inputs = filtered['step_inputs'][labeled_mask, :]
                # _, _, traj_labels, _ = self.flatten(filtered["traj_inputs"], filtered["traj_logits"], traj_labels)
                # need some more postprocessing here with labels - step labels is already processed here to match the output of algo2
            else:
                step_labels = filtered['step_labels'] # initialize with knowns
                traj_labels = filtered['traj_labels']
                # _, _, traj_labels, _ = self.flatten(filtered["traj_inputs"], filtered["traj_logits"], filtered["traj_labels"])
            # move flatten outputs to cuda here - this is just a small bug since we are constructing them from python lists so they're initialized on cpu
            traj_inputs = traj_inputs.to(self.accelerator.device)
            traj_labels = traj_labels.to(self.accelerator.device)
            num_process_labels = (step_labels != -100).sum() + (traj_labels != -100).sum()
        self.accelerator.wait_for_everyone()
            

            # so right now traj_inputs is still in trajectory form, and traj_labels is going to line up with that after we create the mask and flatten inside qwen2processrewardmodel forward
            

        # we need to rewrite this: we are going to instead distribute input_ids to each process instead of logits, and then we need to construct label mask using the current labels
        # then perform inference again and use qwen2processrewardmodel's custom modeling loss
        # create a label_mask for each input where we use self.step_id to set up the labels

        step_inputs = distribute_tensor_from_rank0_sendrecv(step_inputs if self.accelerator.is_main_process else None)
        step_labels = distribute_tensor_from_rank0_sendrecv(step_labels if self.accelerator.is_main_process else None)
        
        traj_inputs = distribute_tensor_from_rank0_sendrecv(traj_inputs if self.accelerator.is_main_process else None)
        traj_labels = distribute_tensor_from_rank0_sendrecv(traj_labels if self.accelerator.is_main_process else None)
        
        # step_label_mask = self.create_label_mask(step_inputs, is_step=True)
        if step_inputs.ndim < 2 or step_inputs.shape[0] == 0 or step_inputs.shape[1] == 0:
            step_output_loss = torch.tensor(0, device=step_inputs.device, requires_grad=True)
        else:
            step_output_loss = model(input_ids=step_inputs, labels=step_labels, return_dict=True).loss

        # traj_label_mask = self.create_label_mask(traj_inputs)
        # print(f"Shape check on rank {self.local_rank}, traj_labels shape {traj_labels.shape} and traj_sum {traj_label_mask.sum()}")
        # print(traj_label_mask.sum(), traj_labels.shape)
        if traj_inputs.ndim < 2 or traj_inputs.shape[0] == 0 or traj_inputs.shape[1] == 0:
            traj_output_loss = torch.tensor(0, device=traj_inputs.device, requires_grad=True)
        else:
            traj_output_loss = model(input_ids=traj_inputs, labels=traj_labels, return_dict=True).loss
        # create_label_mask
        # print('finished inference')
        
        # self.metrics['num_labels_trained'] = num_process_labels + self.metrics.get('num_labels_trained', 0)
        if self.accelerator.is_main_process:
            self.trained_labels += num_process_labels
            self.log({"frac_num_labels_trained" : num_process_labels / total_labels})
        loss = step_output_loss + traj_output_loss
        self.accelerator.wait_for_everyone()
        # if labels is not None:
        #     unwrapped_model = self.accelerator.unwrap_model(model)
        #     model_name = unwrapped_model._get_name()
        #     # User-defined compute_loss function
        #     if self.compute_loss_func is not None:
        #         loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
        #     elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
        #         loss = self.label_smoother(outputs, labels, shift_labels=True)
        #     else:
        #         loss = self.label_smoother(outputs, labels)
        # else:
        #     if isinstance(outputs, dict) and "loss" not in outputs:
        #         raise ValueError(
        #             "The model did not return a loss from the inputs, only the following keys: "
        #             f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
        #         )
        #     # We don't use .loss here since the model may return tuples instead of ModelOutput.
        #     loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if (
            self.args.average_tokens_across_devices
            and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            and num_items_in_batch is not None
        ):
            loss *= self.accelerator.num_processes

        print(loss)
        return (loss, outputs) if return_outputs else loss

    