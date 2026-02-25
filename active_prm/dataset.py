import re
from typing import List, Dict, Any
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset, load_from_disk
from transformers.data import DefaultDataCollator
from transformers import AutoTokenizer
from utils import tokenize_and_postprocess_data, serialize_sympy_object, last_boxed_only_string, truncate_after_nth_boxed
from prompts import HUMAN_LABELLER_PROMPT, TRAJ_LABEL_PROMPT
from math_verify import math_metric, LatexExtractionConfig, parse
from math_verify.errors import TimeoutException
def collate_fn(batch):
    # Extract the 'inputs' from the batch
    inputs = [item['input_ids'] for item in batch]
    attention_mask = [item['attention_mask'] for item in batch]
    # Use batch_encode_plus to tokenize the batch of questions
    answers = [item['answer'] for item in batch]
    question = [item['question'] for item in batch]
    return {
        'input_ids' : torch.stack(inputs, dim=0),
        'attention_mask' : torch.stack(attention_mask, dim=0),
        'answers': answers,
        'questions' : question
    }


# we separate these two collate functions because they have different data needs
def verify_collate_fn(batch):
    # Extract the 'inputs' from the batch
    inputs = [item['inputs_ids'] for item in batch]
    attention_mask = [item['attention_mask'] for item in batch]
    # Use batch_encode_plus to tokenize the batch of questions
    question = [item['question'] for item in batch]

    return {
        'input_ids' : torch.stack(inputs, dim=0),
        'attention_mask' : torch.stack(attention_mask, dim=0),
        'questions' : question
    }

class PRMCollator(DefaultDataCollator):

    def __init__(self, tokenizer, label_type='hard_labels', max_length=512, binary = False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.problem_keys = ['question', 'problem']
        self.step_token = tokenizer('<extra_0>').input_ids[0]
        self.label_type = label_type
        self.binary = binary

    def __call__(self, features: List[Dict[str, Any]], return_tensors=None) -> Dict[str, Any]:
        """
        PRM datasets will contain the question, response from the model, and the answer correctness. 
        This method should take in the question and response and combine them with a chat template, while also sending the answer correctness as part of the data.
        The expected format of the PRM dataset: 
        Keys: ['input_ids', 'source', 'ground_truth', 'correct']
        """
        inputs = [item['inputs'] for item in features]

        if 'correct' in features[0].keys():
            correct = [item['correct'] for item in features]
        else:
            correct = []
        if 'source' in features[0].keys():
            sources = [item['source'] for item in features]
        else:
            sources = None
        # Use batch_encode_plus to tokenize the batch of questions

        if self.max_length == -1:
            tokenized_inputs = self.tokenizer(inputs, padding=True, return_tensors='pt')
        else:
            tokenized_inputs = self.tokenizer(
                inputs,
                max_length=self.max_length,
                padding='max_length',
                return_tensors='pt'
            )

        if self.label_type in features[0].keys():
            labels = []
            gt = [item[self.label_type] for item in features]
            for inputs, gt_label in zip(tokenized_inputs.input_ids, gt):
                if self.binary:
                    gt_label = [0 if g in [0,1] else 1 for g in gt_label]
                label = inputs.clone()
                label[label != self.step_token] = -100
                try:
                    label[label != -100] = torch.tensor(gt_label).detach().clone().long()
                except:
                    print("alignment error")
                    _len = (label != -100).sum()
                    label[label != -100] = torch.tensor(gt_label[:_len]).detach().clone().long()
                labels.append(label)
        else:
            labels = None
        
        ret = {
            'input_ids': tokenized_inputs.input_ids,
            'attention_mask': tokenized_inputs.attention_mask,
            'correct' : torch.tensor(correct),
            'source' : sources,
            # 'problem' : problems,
        }
        if labels is not None:
            ret.update({'labels' : torch.stack(labels, dim=0)})
        return ret
    
class VerifierCollator(DefaultDataCollator):
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
    def __call__(self, features: List[Dict[str, Any]], return_tensors=None) -> Dict[str, Any]:
        outputs = self.tokenizer([
                item['rendered'] for item in features
            ],
            padding='longest',
            add_special_tokens=True,
            return_tensors="pt"
        )
        # Use batch_encode_plus to tokenize the batch of questions
        question = [item['question'] for item in features]
        num_steps = [item['num_steps'] for item in features]
        # Use batch_encode_plus to tokenize the batch of questions
        return {
            'input_ids' : outputs.input_ids,
            'attention_mask' : outputs.attention_mask,
            'question' : question,
            'num_steps' : num_steps
        }

class HFDataset(Dataset):
    def __init__(self, dataset_path, tokenizer, max_length=512, split='train'):
        if 'parquet' in dataset_path:
            self.dataset = load_dataset('parquet', data_files=dataset_path, split=split)
        else:
            self.dataset = load_dataset(dataset_path, split=split)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if 'question' in item.keys():
            question = item['question']
        else:
            question = item['problem']
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"{question}\n Please reason step by step, and put your final answer within \\boxed{{}}" }
        ]
        conversation_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids, attention_mask = tokenize_and_postprocess_data(prompt=conversation_str,
                                                                tokenizer=self.tokenizer,
                                                                max_length = self.max_length,
                                                                pad_token_id = self.tokenizer.pad_token_id,
                                                                left_pad=False,
                                                                truncation='error')
        output_dict = {
            'input_ids': input_ids[0],
            'attention_mask' : attention_mask[0],
            'question' : question
        }
        if 'answer' in item.keys():
            output_dict['answer'] = item['answer']
        if 'solution' in item.keys():
            output_dict['answer'] = item['solution']
        return output_dict

class VerifierDataset(HFDataset):
    def __init__(self, dataset_path, tokenizer, is_traj, max_length=512):
        super().__init__(dataset_path, tokenizer, max_length)
        self.is_traj = is_traj
        
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx): # doesn't have to return a tensor, so let's just return the formatted prompts and let collate handle the tensorizing
        item = self.dataset[idx]
        assistant_message = item['inputs'].split('assistant')[-1]
        assistant_message = assistant_message.split('<extra_0>')
        question = item['question']
        num_steps = None
        if self.is_traj:
            paragraphs = [f"<paragraph_{i+1}>\n{assistant_message[i]}\n<paragraph_{i+1}>" for i in range(len(assistant_message) - 1)]
            num_steps = len(paragraphs)
            paragraphs = '\n'.join(paragraphs)
            content = TRAJ_LABEL_PROMPT.format(tagged_problem=question, tagged_response=paragraphs)
        else:
            sep_split = assistant_message[:-1] # removes the last useless extra_0 token split
            steps = []
            for i, step in enumerate(sep_split):
                steps.append(f"Step {i + 1}: \n{step}")
            num_steps = len(steps)
            steps = '\n'.join(steps)
            content = HUMAN_LABELLER_PROMPT.format(question=question, steps=steps)
        outputs = self.tokenizer.apply_chat_template([
                {"role" : "system", "content" : "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step and put your final answer with \\boxed{}."},
                {"role" : "user", "content" : content}], 
                add_generation_prompt=True, 
                tokenize=False)
        return {
            "rendered" : outputs,
            "question" : question,
            "num_steps" : num_steps
        }
class GSM8KDataset(HFDataset):
    def __init__(self, dataset_path, tokenizer, max_length=512, split='train'):
        super().__init__(dataset_path, tokenizer, max_length, split=split)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        question = item['question']
        response = item['answer']
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question}
        ]
        conversation_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids, attention_mask = tokenize_and_postprocess_data(prompt=conversation_str,
                                                                tokenizer=self.tokenizer,
                                                                max_length = self.max_length,
                                                                pad_token_id = self.tokenizer.pad_token_id,
                                                                left_pad=False,
                                                                truncation='error')
        # Extract the correct answer from the response using regex
        response = response.split(' ')
        correct_answer = "\\boxed{" + response[-1] + "}"

        return {
            'input_ids': input_ids[0],
            'attention_mask' : attention_mask[0],
            'answer': correct_answer,
            'question': question
        }


class OpenThoughtsDataset(HFDataset):
    def __init__(self, dataset_path, tokenizer, source_keys = None, max_prompt_length=512, max_response_length=8192):
        super().__init__(dataset_path, tokenizer, max_prompt_length)
        self.source_keys = source_keys
        self.max_prompt_length = max_prompt_length
        self.max_response_length = max_response_length
        self.filtered_dataset = self.dataset.filter(self.filter_func)
    def filter_func(self, item):
        if item['generated_token_count'] > self.max_response_length:
            return False
        if len(item['problem'].split(" ")) > self.max_prompt_length:
            return False
        boxed_str = last_boxed_only_string(item['solution'])
        if boxed_str is None:
            return False
        if "text" in boxed_str:
            return False
        return True
    def __len__(self):
        return len(self.filtered_dataset)
    def __getitem__(self, idx):
        item = self.filtered_dataset[idx]
        question = item['problem']
        solution = item['solution']
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question}
        ]
        conversation_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        try:
            input_ids, attention_mask = tokenize_and_postprocess_data(prompt=conversation_str,
                                                                tokenizer=self.tokenizer,
                                                                max_length = self.max_length,
                                                                pad_token_id = self.tokenizer.pad_token_id,
                                                                left_pad=False,
                                                                truncation='error')
        except:
            print("Error tokenizing, skipping item")
            return {
                'input_ids': None,
                'attention_mask' : None,
                'answer': None,
                'question': question
            }
        return {
            'input_ids': input_ids[0],
            'attention_mask' : attention_mask[0],
            'answer': solution,
            'question': question
        }


class PRMDataset(Dataset):
    def __init__(self, dataset_path, tokenizer, split='train', num_points=-1, start_ind=0, max_length=512):
        self.dataset = load_dataset(dataset_path, split=split)
        self.tokenizer = tokenizer
        self.max_length = max_length
        if num_points != -1:
            # random permutation of num_points
            self.dataset = self.dataset.shuffle(seed=42)
            self.dataset = self.dataset.select(range(start_ind, start_ind + num_points))
    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        question = item['question']
        response = item['response']
        correctness = item['correct']
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question},
            {"role" : "assistant", "content" : response}
        ]
        conversation_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return {
            'inputs' : conversation_str,
            'raw_prompt' : question,
            'correct' : correctness
        }
    





class SAILActivePRMDataset(Dataset): # this is for the actual training, so we will tokenize and process here
    def __init__(self, dataset_path, tokenizer, max_length=512):
        # tokenizer here is assumed to be the PRM tokenizer
        self.dataset = load_dataset(dataset_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        question = item['question']
        response = '<extra_0>'.join(item['steps']) + '<extra_0>'
        hard_labels = item['hard_labels']
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": question},
            {"role" : "assistant", "content" : response}
        ]
        conversation_str = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        input_ids, _ = tokenize_and_postprocess_data(prompt=conversation_str,
                                                                tokenizer=self.tokenizer,
                                                                max_length = self.max_length,
                                                                pad_token_id = self.tokenizer.pad_token_id,
                                                                left_pad=False,
                                                                truncation='error')
        return {
            'inputs' : input_ids[0],
            'labels' : hard_labels, # needs to be padded? honestly probably not, since this will be on a case by case basis if it requires padding
            'correctness' : True if hard_labels[-1] == 1 else False,
        }



def merge_splits_max_length(splits: List[str], max_len: int) -> List[str]:
    """Greedily merge splits while respecting *max_len*."""
    """
    Greedily merge string splits, adding the next split to the current
    merged string only if the resulting length does not exceed max_len.

    If adding the next split would exceed max_len, the current merged string
    is finalized, and the next split starts a new merged string. Splits
    that are individually longer than max_len will become their own entry
    in the result list.

    Args:
        splits: A list of strings to merge.
        max_len: The maximum allowed length for a merged string.

    Returns:
        A list of merged strings, each respecting the max_len constraint.
    """
    if not splits:
        return []

    merged = []
    current_merged_split = ""

    for split in splits:
        split_len = len(split)

        # Handle case where the split itself is too long
        if split_len > max_len:
            # Finalize the previous buffer if it exists
            if current_merged_split:
                merged.append(current_merged_split)
            # Add the oversized split as its own entry
            merged.append(split)
            # Reset buffer for the next iteration
            current_merged_split = ""
            continue # Move to the next split

        # Check if adding the current split exceeds max_len
        if len(current_merged_split) + split_len <= max_len:
            # If it fits, append it
            current_merged_split += split
        else:
            # If it doesn't fit:
            # 1. Finalize the current buffer (if not empty)
            if current_merged_split:
                merged.append(current_merged_split)
            # 2. Start a new buffer with the current split
            current_merged_split = split

    # Add the last accumulated buffer if it's not empty
    if current_merged_split:
        merged.append(current_merged_split)

    return merged
def openthoughts_dataset_processing(dataset_path, tokenizer, max_response_length, max_chunk_length, max_prompt_length, output_path):
    # take in an actual dataset, with r1
    ds = load_dataset(dataset_path)
    
    def filter_func(item) -> bool:
        if item['generated_token_count'] <= max_response_length and len(item['problem']) <= max_prompt_length:
            return True
    def extract_answer(item):
        conversation = item['conversations']
        assistant_answer = conversation[1]['value']
        solution = parse(f"${item['solution']}$")
        if len(solution) > 0:
            solution = serialize_sympy_object(solution[0])
        else:
            solution = "None"
        answer_list = assistant_answer.split('\n\n')
        merged = merge_splits_max_length(answer_list, max_chunk_length)
        merged = ' <extra_0> '.join(merged) + ' <extra_0> '
        msgs = [
            {"role": "user", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": item["problem"]},
            {"role": "assistant", "content": merged,}
        ]
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
            )
        # toks = tokenizer(
        #     rendered,
        #     return_tensors="pt",
        #     padding="max_length",
        #     padding_side="right",
        #     max_length=max_prompt_length,
        # )
        return {
            'inputs' : rendered,
            'source' : item['source'],
            'ground_truth': solution,
        }
    ds = ds.filter(filter_func)
    ds = ds.map(extract_answer)
    ds = ds['train']
    ds.to_parquet(output_path)
    print(ds[0])
    # now we extract answer from conversations

def openthoughts_rollout_processing(dataset_path, tokenizer, max_prompt_length, max_chunk_length, output_path):
    """
    SO the rollout datasets have the format:
        "inputs" : is the actual generation from the rollout model
        "answers" : ground truth from the dataset
        "correctness" : correctness of answer, bool
        "questions" : questions

    """
    ds = load_dataset(dataset_path)['train']
    print("dataset length", len(ds))
    verify_func = math_metric(
            gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            pred_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            aggregation_function=max,
            precision=6
        )
    def pre_map_filter(item) -> bool:
        matches = list(re.finditer(r"\\boxed\{.*?\}", item["inputs"]))
        if len(matches) < 1: # if this is an answer + question, should have at least 2
            return False
        if "\\boxed" not in item["inputs"]:
            print(item["inputs"])
            return False
        # if "text" in last_boxed_only_string(item["inputs"]):
        #     return False
        return True
    def post_map_filter(item) -> bool:
        if item["inputs"] is None:
            return False
        if len(item["inputs"].split(" ")) > max_prompt_length:
            return False
        # if item['correct'] is None: # we will allow verification to address this, use traj_labels
        #     return False
        return True
    def map_func(item):
        assistant_answer = truncate_after_nth_boxed(item['inputs'], 1)
        if assistant_answer == None:
            return {
                "inputs" : None,
                "correct" : None,
                "question" : None
            }
        answer_list = assistant_answer.split('\n\n')
        merged = merge_splits_max_length(answer_list, max_chunk_length)
        merged = ' <extra_0> '.join(merged) + ' <extra_0> '
        msgs = [
            {"role": "user", "content": item["questions"]},
            {"role": "assistant", "content": merged,}
        ]
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
            )
        try:
            correctness, _ = verify_func([item["answers"]], [assistant_answer])
        except TimeoutException as timeout:
            print("Timeout error")
            correctness = None
        except Exception as e:
            correctness = None
        # print(correctness, item["answers"], assistant_answer)
        toks = tokenizer(
            rendered,
            return_tensors="pt",
            padding="max_length",
            padding_side="right",
            max_length=max_prompt_length,
        )
        return {
            'inputs' : rendered,
            'correctness' : correctness,
            # 'question' : item["questions"]
        }
    ds = ds.filter(pre_map_filter)
    ds = ds.map(map_func, num_proc=16)
    ds = ds.filter(post_map_filter) # take out unverifiable ones, or issues in math_verify
    print(len(ds))
    print(ds[0])
    ds.to_parquet(output_path)
    import code; code.interact(local=dict(globals(), **locals()))


def gsm8k_rollout_processing(dataset_path, tokenizer, max_prompt_length, max_chunk_length, output_path):
    """
    Process GSM8K rollout datasets.
    The rollout datasets have the format:
        "question" : the problem/question from GSM8K
        "answer" : ground truth answer from the dataset (in format "#### number")
        "inputs" : (optional) the actual generation from the rollout model

    If "inputs" key exists, it will be used as the model generation.
    Otherwise, it will look for the generation in other common keys.
    """
    ds = load_dataset(dataset_path)
    print("dataset info", ds)

    def pre_map_filter(item) -> bool:
        # Check if there's a generation to process
        generation_key = None
        if "inputs" in item:
            generation_key = "inputs"
        elif "response" in item:
            generation_key = "response"
        elif "output" in item:
            generation_key = "output"
        else:
            return False

        matches = list(re.finditer(r"\\boxed\{.*?\}", item[generation_key]))
        if len(matches) < 1:
            return False
        if "\\boxed" not in item[generation_key]:
            return False
        return True

    def post_map_filter(item) -> bool:
        if item["inputs"] is None:
            return False
        if len(item["inputs"].split(" ")) > max_prompt_length:
            return False
        return True

    def map_func(item):
        # Get the generation from the appropriate key
        generation_key = "inputs"
        if "inputs" not in item:
            if "response" in item:
                generation_key = "response"
            elif "output" in item:
                generation_key = "output"

        assistant_answer = truncate_after_nth_boxed(item[generation_key], 1)
        if assistant_answer == None:
            return {
                "inputs" : None,
                "correct" : None,
                "question" : None
            }
        answer_list = assistant_answer.split('\n\n')
        merged = merge_splits_max_length(answer_list, max_chunk_length)
        merged = ' <extra_0> '.join(merged) + ' <extra_0> '
        msgs = [
            {"role": "user", "content": item["question"]},
            {"role": "assistant", "content": merged,}
        ]
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False
            )

        return {
            'inputs' : rendered,
        }

    ds = ds.filter(pre_map_filter)
    ds = ds.map(map_func, num_proc=16)
    ds = ds.filter(post_map_filter)

    for split, split_dataset in ds.items():
        print(f"{split} dataset length: {len(split_dataset)}")
        split_dataset.to_parquet(f"{output_path}/{split}.parquet")
        if len(split_dataset) > 0:
            print(f"{split} sample:", split_dataset[0])


def act_prm_dataset_processing(dataset_path, tokenizer, output_path, max_prompt_length):
    ds = load_dataset(dataset_path)
    print("dataset info", ds)
    # ds = ds.filter(lambda x : sum([len(step.split(" ")) for step in x["steps"]]) + len(x["question"].split(" ")) < max_prompt_length)
    def map_func(item):

        question = item['question']
        steps = item['steps']
        labels = item['hard_labels']
        correct = True if labels[-1] == 1 else False
        valid_steps = '<extra_0>'.join(steps[:len(labels)]) + '<extra_0>'

        msgs = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": valid_steps,}
        ]
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        return {
            'inputs' : rendered,
            'correct' : correct,
            'problem' : question,
            'hard_labels' : labels
        }
    def prompt_length_filter(item):
        outputs = tokenizer(item['inputs'], add_special_tokens=True, return_tensors='pt')
        ids = outputs.input_ids[0]
        if ids.shape[0] + 10 > max_prompt_length:
            return False
        return True
    ds = ds.map(map_func)
    ds = ds.filter(prompt_length_filter)
    for split, split_dataset in ds.items():
        split_dataset.to_parquet(f"{output_path}{split}.parquet")
        print(ds[split][0])

if __name__ == '__main__':
    # model_path = '/scratch/bjb3az/active_prm/models/DeepSeek-R1-Distill-Qwen-1.5B-PRM'
    tokenizer = AutoTokenizer.from_pretrained('/localtmp/models/Qwen2.5-Math-7B-Instruct')
    # openthoughts_rollout_processing(
    #     dataset_path='/u/bjb3az/active_prm/dataset/gsm8k/main',
    #     tokenizer=tokenizer,
    #     max_chunk_length=410,
    #     max_prompt_length=4096,
    #     output_path='/u/bjb3az/active_prm/dataset/gsm8k/processed.parquet'
    # )
    openthoughts_rollout_processing(
      dataset_path='/u/bjb3az/active_prm/dataset/gsm8k/rollouts/test/',
      tokenizer=tokenizer,
      max_chunk_length=410,
      max_prompt_length=4096,
      output_path='/u/bjb3az/active_prm/dataset/gsm8k/rollouts/test/train.parquet'
  )
    # act_prm_dataset_processing(
    #     dataset_path='/scratch/bjb3az/active_prm/dataset/actprm_modified/',
    #     tokenizer=tokenizer,
    #     output_path='/scratch/bjb3az/active_prm/dataset/actprm_modified/',
    #     max_prompt_length=4096
    # )
    

# for the r1 outputs, we can use longer length and then train using the distilled model
# we can also use qwq 32b and output with wtih the same constraints to investigte model output quality
# we can also cap it at 4096 response length to use with the prm, using qwen 2,5-math-72b-instruct as the generator. This means we need to cap the prompt lengths to 512 probably
