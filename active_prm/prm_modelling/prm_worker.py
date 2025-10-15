import gc
import os
import re
import uuid
from typing import List

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import gather_object
from scipy.stats import mode
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .modeling_qwen2_rm import Qwen2ForProcessRewardModel
from .modeling_qwen3_rm import Qwen3ForProcessRewardModel


SYS_MESSAGE = {
    "default": "Please reason step by step, and put your final answer within \\boxed{}.",
}



class ModelWorker:
    def __init__(self, model_path, adapter_model_path=None, **kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model_id = self.get_model_id(model_path, adapter_model_path)

    def get_model_id(self, model_path, adapter_model_path=None):
        adapter_name = None
        if adapter_model_path is not None:
            adapter_name = os.path.basename(adapter_model_path.rstrip(os.sep))

        base_model_name = os.path.basename(model_path.rstrip(os.sep))
        if adapter_name:
            return f"{base_model_name}-{adapter_name}"
        else:
            return base_model_name

    def prompt2message(self, prompt):
        messages = [{"role": "system", "content": SYS_MESSAGE.get(self.model_id, SYS_MESSAGE["default"])}]
        if isinstance(prompt, str):
            prompt = [prompt]
        if len(prompt) % 2 == 1:
            prompt += [""]
        for i in range(len(prompt) // 2):
            messages.append({"role": "user", "content": prompt[2 * i]})
            messages.append({"role": "assistant", "content": prompt[2 * i + 1]})
        return messages

    def apply_chat_template(self, prompts):
        """
        Given a prompt
        - if the number of iteration is odd, we consider as a normal generation
            - e.g. ['what is your name']. The text is like <user> what is your name </user> <assistant>
        - if the number of iteration is even, we consider as a response completion
            - e.g. ['what is your name', 'my name is']. The text is like <user> what is your name </user> <assistant> my name is
        """
        messages = [self.prompt2message(p) for p in prompts]
        no_res_message = [m[:-1] for m in messages]
        res_message = [m[-1] for m in messages]
        text = self.tokenizer.apply_chat_template(no_res_message, tokenize=False, add_generation_prompt=True)
        text = [t + res_message[i]["content"] for i, t in enumerate(text)]
        return text

def make_step_rewards(logits, token_masks, pad_value = 0.0):
    """
    Returns per step rewards as well as the input tokens for each step
    """
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities * token_masks.unsqueeze(-1)  # bs, seq_len, num_labels
    # Check if token_masks has any 1 values
    if token_masks.sum() == 0:
        print("WARNING: token_masks has no 1 values")
    # Flatten the probabilities and token masks for batch processing
    bs, seq_len, num_labels = probabilities.size()

    # Reshape back to batch format while keeping all num_labels
    all_scores_res = []
    # samples = probabilities[probabilities != 0].reshape(-1, num_labels)
    for i in range(probabilities.size(0)): 
        sample = probabilities[i] # seq_len, num_labels
        positive_probs = sample[sample != 0].view(-1, num_labels) # valid_tokens, num_labels
        non_zero_elements_list = positive_probs.cpu() # tensor of shape (valid_tokens, num_labels)
        all_scores_res.append(non_zero_elements_list)
    # all_scores_res = torch.Tensor(all_scores_res)
    # returns a tensor of shape (batch-size, padded_valid_tokens, 3)
    return pad_tensors_to_max_dim(all_scores_res, dim=0)

def get_positive_probs(logits, token_masks, pad_value = 0.0):
    """
    Returns per step rewards as well as the input tokens for each step
    """
    probabilities = F.softmax(logits, dim=-1)
    
    probabilities = probabilities * token_masks.unsqueeze(-1)  # bs, seq_len, num_labels

    # Flatten the probabilities and token masks for batch processing
    bs, seq_len, num_labels = probabilities.size()

    # Reshape back to batch format while keeping all num_labels
    all_scores_res = []
    # samples = probabilities[probabilities != 0].reshape(-1, num_labels)
    for i in range(probabilities.size(0)): 
        sample = probabilities[i] # seq_len, num_labels
        positive_probs = sample[sample != 0].view(-1, num_labels)
        positive_probs = positive_probs[:, 0]  # ratio of positive to (positive + negative)
        non_zero_elements_list = positive_probs.cpu().tolist() # tensor of shape (valid_tokens, num_labels)
        all_scores_res.append(non_zero_elements_list)
    # all_scores_res = torch.Tensor(all_scores_res)
    # returns a tensor of shape (batch-size, padded_valid_tokens, 3)
    return all_scores_res

def pad_tensors_to_max_dim(tensor_list: List[torch.Tensor], pad_value: float = 0.0, dim=0) -> torch.Tensor:
    """
    Pads a list of tensors to the maximum size of the dimension dim with right-padding.
    Note: this method only works under the assumption that all the other dimensions of tensor_list are the same EXCEPT dim
    Args:
        tensor_list (List[torch.Tensor]): List of tensors to pad.
        pad_value (float): Value to use for padding.
        dim (int) : Dimension to pad on
    Returns:
        torch.Tensor: A single tensor with all tensors right-padded to the same size.
    """
    max_dim = max([tensor.shape[dim] for tensor in tensor_list])
    padded_tensors = []
    for tensor in tensor_list:
        # so if tensor has 4 dims and dim = 2, then 
        pad_size = (0, 0) * (tensor.dim() - dim - 1) + (0, max_dim - tensor.shape[dim]) + (0, 0) * dim
        # pad_size = (0, 0) * (tensor.dim() - 1) + (0, max_dim - tensor.shape[0])  # Right-padding
        padded_tensor = F.pad(tensor, pad_size, value=pad_value)
        padded_tensors.append(padded_tensor)
    return torch.stack(padded_tensors, dim=dim) if dim == 0 else torch.cat(padded_tensors, dim=0)



class QwenPRMWorker(ModelWorker):
    def __init__(self, model_path, binary = False, **kwargs):
        self.accelerator = Accelerator()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        # if 'qwen2' in model_path.lower():
        self.model = Qwen2ForProcessRewardModel.from_pretrained(model_path, trust_remote_code=True, **kwargs)
        # elif 'qwen3' in model_path.lower():
        #     self.model = Qwen3ForProcessRewardModel.from_pretrained(model_path, trust_remote_code=True, **kwargs)
        self.model = self.accelerator.prepare(self.model).eval()
        self.model_id = self.get_model_id(model_path)
        self.rr_token = "<extra_0>"
        self.rr_token_id = self.tokenizer(self.rr_token).input_ids[0]
        self.binary = binary

    @torch.no_grad()
    def generate(self, prompts, batch_size=2, verbose=True, **kwargs):
        def _process_solution(steps):
            assert type(steps) is list
            _strip = lambda s: re.sub(r"\s*\n\n", " \n\n", s).replace("\n\n", "")
            steps = [_strip(s) for s in steps]
            return self.rr_token.join(steps) + self.rr_token
        model, tokenizer = self.model, self.tokenizer
        total_outputs = []
        batch_size = batch_size * self.accelerator.num_processes

        for i in tqdm(range((len(prompts) + batch_size - 1) // batch_size), desc="Generating", disable=not verbose):
            batch = prompts[i * batch_size : min((i + 1) * batch_size, len(prompts))]
            batch_logits = []
            with self.accelerator.split_between_processes(batch) as batch_per_device:
                data = [[b[0], _process_solution(b[1])] for b in batch_per_device]
                text = self.apply_chat_template(data)
                model_inputs = tokenizer(text, return_tensors="pt", padding=True).to(model.device)
                pred_mask = model_inputs["input_ids"] == self.rr_token_id
                # NOTE: remove the rr tokens in the question
                outputs = model.forward(**model_inputs)
                if self.binary:
                    step_reward = get_positive_probs(outputs[0], pred_mask)
                else:
                    step_reward = make_step_rewards(outputs[0], pred_mask)
                batch_logits += step_reward

            batch_logits = gather_object(batch_logits)
            total_outputs += batch_logits
            if verbose and i == 0:
                print("Example:\n" f"Input: {batch[0]}\n" f"Output: {total_outputs[0]}\n")
            gc.collect()
            torch.cuda.empty_cache()
        return total_outputs
    @torch.no_grad()
    def processed_generate(self, prompts, batch_size=2, verbose=True, **kwargs):
        # actually this will be the tensor with self.token.rr_id seps
        model, tokenizer = self.model, self.tokenizer
        total_outputs = []
        batch_size = batch_size * self.accelerator.num_processes
        for i in tqdm(range((len(prompts) + batch_size - 1) // batch_size), desc="Generating", disable=not verbose):
            batch = prompts[i * batch_size : min((i + 1) * batch_size, len(prompts))]
            batch_logits = []
            with self.accelerator.split_between_processes(batch) as batch_per_device:
                model_inputs = tokenizer(batch_per_device, return_tensors="pt", padding=True).to(model.device)

                outputs = model.forward(**model_inputs)
                pred_mask = model_inputs["input_ids"] == self.rr_token_id
                step_reward = make_step_rewards(outputs[0], pred_mask)
                print(step_reward.shape)
                total_outputs.append(step_reward)
            if verbose and i == 0:
                print("Example:\n" f"Input: {batch[0]}\n" f"Output: {total_outputs[0]}\n")
            gc.collect()
            torch.cuda.empty_cache()
        total_outputs = gather_object(total_outputs)
        total_outputs = pad_tensors_to_max_dim(total_outputs, dim=1)
        return total_outputs