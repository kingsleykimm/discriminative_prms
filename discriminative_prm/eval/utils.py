import gc
import os
import re

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import gather_object
from scipy.stats import mode
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from discriminative_prm.prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel
from discriminative_prm.prm_modelling.modeling_qwen3_rm import Qwen3ForProcessRewardModel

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
        """Convert a prompt or list of prompts into a message format.
        
        Args:
            prompt (str or list): Input prompt or list of prompts
            
        Returns:
            list: List of message dictionaries with role and content
        """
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
        """Apply chat template to prompts.
        
        Given a prompt:
        - if the number of iteration is odd, we consider as a normal generation
            - e.g. ['what is your name']. The text is like <user> what is your name </user> <assistant>
        - if the number of iteration is even, we consider as a response completion
            - e.g. ['what is your name', 'my name is']. The text is like <user> what is your name </user> <assistant> my name is
        
        Args:
            prompts (list): List of prompts to process
            
        Returns:
            list: Processed text with chat template applied
        """
        messages = [self.prompt2message(p) for p in prompts]
        no_res_message = [m[:-1] for m in messages]
        res_message = [m[-1] for m in messages]
        text = self.tokenizer.apply_chat_template(no_res_message, tokenize=False, add_generation_prompt=True)
        text = [t + res_message[i]["content"] for i, t in enumerate(text)]
        return text

def make_step_rewards(logits, token_masks):
    """Calculate step rewards from logits and token masks. (this is for three label)
    
    Args:
        logits (torch.Tensor): Model output logits
        token_masks (torch.Tensor): Mask indicating valid tokens
        
    Returns:
        list: List of reward scores for each step
    """
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities * token_masks.unsqueeze(-1)  # bs, seq_len, num_labels

    all_scores_res = []
    for i in range(probabilities.size(0)):
        sample = probabilities[i]  # seq_len, num_labels
        probs = sample[sample != 0].view(-1, 3)  # valid_tokens, num_labels
        positive_probs = probs[:, 0] / (probs[:, 0] + probs[:, 2])  # ratio of positive to (positive + negative)
        non_zero_elements_list = positive_probs.cpu().tolist()
        all_scores_res.append(non_zero_elements_list)
    return all_scores_res




class QwenPRMWorker(ModelWorker):
    def __init__(self, model_path, **kwargs):
        super().__init__(model_path, **kwargs)
        self.accelerator = Accelerator()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        if 'qwen2' in model_path.lower():
            self.model = Qwen2ForProcessRewardModel.from_pretrained(model_path, trust_remote_code=True, **kwargs)
        elif 'qwen3' in model_path.lower():
            self.model = Qwen3ForProcessRewardModel.from_pretrained(model_path, trust_remote_code=True, **kwargs)
        else:
            raise ValueError(f"Model path {model_path} is not supported")
        self.model = self.accelerator.prepare(self.model).eval()
        self.model_id = self.get_model_id(model_path)
        self.rr_token = "<extra_0>"
        self.rr_token_id = self.tokenizer(self.rr_token).input_ids[0]

    @torch.no_grad()
    def generate(self, prompts, batch_size=2, verbose=True, **kwargs):
        """Generate step rewards for given prompts.
        
        Args:
            prompts (list): List of prompts to process
            batch_size (int, optional): Batch size for processing. Defaults to 2.
            verbose (bool, optional): Whether to print progress. Defaults to True.
            **kwargs: Additional arguments passed to the model
            
        Returns:
            list: Generated rewards for each prompt
        """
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
                outputs = model.forward(**model_inputs)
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
        """Generate step rewards for pre-processed prompts.
        
        Args:
            prompts (list): List of pre-processed prompts
            batch_size (int, optional): Batch size for processing. Defaults to 2.
            verbose (bool, optional): Whether to print progress. Defaults to True.
            **kwargs: Additional arguments passed to the model
            
        Returns:
            list: Generated rewards for each prompt
        """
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
                batch_logits += step_reward

            batch_logits = gather_object(batch_logits)
            total_outputs += batch_logits
            if verbose and i == 0:
                print("Example:\n" f"Input: {batch[0]}\n" f"Output: {total_outputs[0]}\n")
            gc.collect()
            torch.cuda.empty_cache()
        return total_outputs