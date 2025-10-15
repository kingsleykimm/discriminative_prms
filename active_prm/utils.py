# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Union, List, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from math_verify.metric import math_metric
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig
from tensordict import TensorDict
from transformers import PreTrainedTokenizer

def compute_score(model_output: str, ground_truth: str) -> bool:
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )
    ret_score = 0.

    # Wrap the ground truth in \boxed{} format for verification
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        ret_score, _ = verify_func([ground_truth_boxed], [model_output])
    except Exception as e:
        pass

    return ret_score

def serialize_sympy_object(obj: Any) -> str:
    """Convert sympy object to string representation."""
    if obj is None:
        return ""
    try:
        if isinstance(obj, (list, tuple)):
            return ", ".join(str(x) if x is not None else "" for x in obj)
        return str(obj)
    except Exception as e:
        return f"Error: {str(e)}"

def pad_sequence_to_length(tensors, max_seq_len, pad_token_id, left_pad=False):
    """
    pad a 2D tensors (e.g. responses, logprobs) in the last dim to max_seq_length.
    input shape: [bs, seq_length]
    output shape: [bs, max_seq_length]
    (0, max_seq_len - tensors.shape[-1]) means right pad to max_seq_length and no left pad
    """
    if tensors.shape[-1] >= max_seq_len:
        return tensors
    pad_tuple = (max_seq_len - tensors.shape[-1], 0) if left_pad else (0, max_seq_len - tensors.shape[-1])
    return nn.functional.pad(tensors, pad_tuple, 'constant', pad_token_id)

def shift_to_padded(input_ids: torch.Tensor, attention_mask: torch.Tensor, pad_token_id: int):
    # shifts input_ids and attention_mask, which after generation are usually not padded on either side, into a fully left or right padded tensor
    seq_length = input_ids.shape[0]
    non_mask_idx = torch.nonzero(attention_mask, as_tuple=True)
    input_ids = input_ids[non_mask_idx]

    pad_tuple = (0, seq_length - input_ids.shape[0])
    input_ids = nn.functional.pad(input_ids, pad_tuple, 'constant', pad_token_id)
    new_attention_mask = input_ids != pad_token_id
    new_attention_mask = new_attention_mask.long()

    return input_ids, new_attention_mask

def get_eos_mask(response_id: torch.Tensor, eos_token: Union[int, List[int]] = 2, dtype=torch.int64):
    '''
    end of sentence token can be int or list: 1 or [1, 2]
    e.g. eos_token=1
    response_id: [0, 0, 2, 42, 3, 5, 1, 0, 0]
    eos_mask:     [1, 1, 1, 1,  1, 1, 1, 0, 0]
    '''
    if isinstance(eos_token, int):
        eos_token = [eos_token]

    eos_mask = torch.zeros_like(response_id, dtype=torch.bool)
    # this for loop goes through the list and marks any occurrences of eos_tokens (plural)
    for token in eos_token:
        eos_mask |= response_id.eq(token)

    eos_mask = eos_mask.long()
    eos_mask = (torch.cumsum(eos_mask, dim=1) - eos_mask).bool()
    eos_mask = torch.logical_not(eos_mask).to(dtype)
    return eos_mask
def repeat_interleave(tensor_dict: TensorDict, repeats: int, dim=0):
    new_dict = {}
    for key in tensor_dict.keys():
        new_dict[key] = tensor_dict[key].repeat_interleave(repeats, dim)
    return TensorDict(source=new_dict)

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

def make_step_rewards(logits, token_masks, pad_value = 0.0):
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
    return pad_tensors_to_max_dim(all_scores_res, pad_value=pad_value)

def unpad_tensor(tensor: torch.Tensor, pad_value: int) -> torch.Tensor:
    # Find the last non-pad index along the last dimension
    non_pad_indices = torch.nonzero(tensor != pad_value, as_tuple=True)[0]
    # if len(non_pad_indices) == 0:
    #     # If all values are padding, return an empty tensor with the same shape except for the last dimension
    #     return torch.tensor([])
    # # Slice the tensor along the last dimension to remove padding
    if len(tensor.shape) == 1:
        return tensor[non_pad_indices]
    return tensor[non_pad_indices, :]
    

def tokenize_and_postprocess_data(prompt: str,
                                  tokenizer: PreTrainedTokenizer,
                                  max_length: int,
                                  pad_token_id: int,
                                  left_pad=True,
                                  truncation='error'):
    """
    input_data is the output from tokenizer.
    """
    assert truncation in ['left', 'right', 'error']

    input_data = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)

    input_ids = input_data['input_ids']
    attention_mask = input_data['attention_mask']

    assert input_ids.ndim == 2

    sequence_length = input_ids.shape[-1]
    if sequence_length < max_length:
        input_ids = pad_sequence_to_length(input_ids,
                                           max_seq_len=max_length,
                                           pad_token_id=pad_token_id,
                                           left_pad=left_pad)
        attention_mask = pad_sequence_to_length(attention_mask,
                                                max_seq_len=max_length,
                                                pad_token_id=0,
                                                left_pad=left_pad)
    elif sequence_length > max_length:
        if truncation == 'left':
            # actually, left truncation may not be reasonable
            input_ids = input_ids[:, -max_length:]
            attention_mask = attention_mask[:, -max_length:]
        elif truncation == 'right':
            input_ids = input_ids[:, :max_length]
            attention_mask = attention_mask[:, :max_length]
        elif truncation == 'error':
            raise NotImplementedError(f'{sequence_length=} is larger than {max_length=}')
        else:
            raise NotImplementedError(f'Unknown truncation method {truncation}')

    return input_ids, attention_mask
def remove_boxed(s):
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[:len(left)] == left
        return s[len(left):]

    left = "\\boxed{"

    assert s[:len(left)] == left
    assert s[-1] == "}"

    return s[len(left):-1]


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx:right_brace_idx + 1]

    return retval

def get_split_sizes(total_size: int, world_size: int) -> List[int]:
    """
    Calculates the sizes of chunks to distribute 'total_size' items
    as evenly as possible among 'world_size' ranks.

    Args:
        total_size: The total number of items (e.g., batch size).
        world_size: The number of processes to distribute among.

    Returns:
        A list of integers representing the size of the chunk for each rank.
        Returns empty list if world_size is 0.
        Returns list of zeros if total_size is 0.
    """
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if total_size == 0:
        # Each rank gets 0 items
        return [0] * world_size

    base_size = total_size // world_size
    remainder = total_size % world_size

    # The first 'remainder' ranks get 'base_size + 1' items
    sizes = [base_size + 1] * remainder
    # The remaining ranks get 'base_size' items
    sizes.extend([base_size] * (world_size - remainder))

    # Ensure the sum of sizes equals the total_size (sanity check)
    assert sum(sizes) == total_size, "Internal error: split sizes do not sum correctly"
    # Ensure the number of sizes equals the world_size (sanity check)
    assert len(sizes) == world_size, "Internal error: incorrect number of split sizes"

    return sizes



def prm_loss_func(logits, labels, num_items_in_batch=None):
    """
    Compute the loss for the PRM model.

    Args:
        outputs (torch.Tensor): Model outputs.
        labels (torch.Tensor): Ground truth labels.
        num_items_in_batch (int, optional): Number of items in the batch. Defaults to None.

    Returns:
        torch.Tensor: Computed loss.
    """
    if num_items_in_batch is None:
        num_items_in_batch = labels.shape[0]

    # Compute the loss
    loss = F.cross_entropy(logits, labels) # both same first dimensions, but logits has a second dimension of num_labels, labels is one dimension
    # loss = loss.view(num_items_in_batch, -1).sum(dim=-1).mean()

    return loss


def truncate_after_nth_boxed(text: str, n: int) -> str:
    """
    Finds the n-th occurrence of a LaTeX \\boxed{} environment in a string
    and truncates the string immediately after this occurrence.
    It correctly handles nested \\boxed{} commands and escaped braces \{ \}.

    Args:
        text: The input string containing LaTeX.
        n: The occurrence number of \\boxed{} to find (1-indexed).

    Returns:
        The truncated string ending after the n-th \\boxed{...},
        or None if the n-th occurrence cannot be found
        or if there's a malformed \\boxed{} structure.
    """

    # Constant for the command string
    boxed_command = "\\boxed{"
    len_boxed_command = len(boxed_command)

    current_occurrence = 0
    search_start_index = 0  # Where to start searching for the next \boxed{
    
    # This will store the end index of the n-th \boxed{} if found
    final_truncation_index = -1 

    while current_occurrence < n:
        # Find the start of the next \boxed{ command
        try:
            # box_start_command_index is the index of '\' in '\boxed{'
            box_start_command_index = text.index(boxed_command, search_start_index)
        except ValueError:
            # No more \boxed{ found in the remainder of the string
            return None

        current_occurrence += 1

        # Now, find the matching '}' for this current_occurrence
        # Content of the box starts right after "\boxed{"
        content_start_index = box_start_command_index + len_boxed_command
        brace_level = 1  # Start at 1 for the opening brace of \boxed{
        current_pos_in_box = content_start_index
        
        # Flag to check if the current box was properly closed
        current_box_closed = False 

        while current_pos_in_box < len(text):
            char = text[current_pos_in_box]
            # Look at previous char to handle escaped braces like \{ or \}
            prev_char = text[current_pos_in_box - 1] if current_pos_in_box > 0 else ''

            if char == '{' and prev_char != '\\':
                brace_level += 1
            elif char == '}' and prev_char != '\\':
                brace_level -= 1
                if brace_level == 0:
                    # Found the matching closing brace for the current \boxed{}
                    # The end of this \boxed{} is current_pos_in_box + 1
                    if current_occurrence == n:
                        final_truncation_index = current_pos_in_box + 1
                    
                    # Update search_start_index for the next iteration of the outer loop
                    search_start_index = current_pos_in_box + 1
                    current_box_closed = True
                    break  # Exit inner loop (parsing current box)
            current_pos_in_box += 1
        
        if not current_box_closed:
            # If we exited the inner loop because end of string was reached,
            # but brace_level is not 0, then it's malformed.
            return None

        if current_occurrence == n and final_truncation_index != -1:
            # We found and processed the n-th occurrence, so we can stop.
            break 
        elif current_occurrence == n and final_truncation_index == -1:
            # This should not happen if current_box_closed is true,
            # but as a safeguard for logic error.
            return None


    if final_truncation_index != -1:
        return text[:final_truncation_index]
    else:
        # This case should ideally be caught by earlier error messages.
        # If n was valid, but we somehow didn't find the n-th occurrence (e.g., n was too large)
        # it would have been caught by the text.index ValueError or the count check.
        # If n was found but malformed, that's also caught.
        # This is a fallback.
        return None
