import os
import sys
import re
from typing import Tuple
# Add the parent directory to sys.path to allow direct execution

import numpy as np
import torch
from datasets import load_dataset
from prm_modelling.prm_worker import QwenPRMWorker
from vllm import LLM
import pickle as pkl
from transformers import AutoTokenizer
class ProcessBench:
    def __init__(self, subset):
        self.data = load_dataset("Qwen/processbench")[subset]

    def process_results(self, preds):
        labels = np.array(self.data["label"])
        preds = np.array(preds)
        positive_mask = labels == -1
        _pos = np.mean(labels[positive_mask] == preds[positive_mask])
        _neg = np.mean(labels[~positive_mask] == preds[~positive_mask])
        # print(f"Positive: {_pos:.4f}, Negative: {_neg:.4f}")
        return _pos, _neg, 2 * _pos * _neg / (_pos + _neg)

    def process_data(self):
        def _process(example):
            list_strip = lambda x_list: [x.strip() for x in x_list]
            # return {"prompt": [example["problem"], list_strip(example["steps"])]}
            return {"prompt": [example["problem"], list_strip(example["steps"])]}

        return self.data.map(_process)


def predict_with_threshold(rating, threshold):
    rating = np.array(rating)
    preds = rating < threshold
    pos = np.argmax(preds)
    if preds.sum() == 0:
        pos = -1
    return pos


def predict_with_advantages(rating, threshold):
    rating = np.array(rating)
    advs_preds = (rating[1:] - rating[:-1]) < 0
    values_preds = rating[1:] < threshold
    preds = advs_preds & values_preds
    pos = np.argmax(preds)
    if preds.sum() == 0:
        pos = -1
    return pos

def modified_predict(logit_preds : torch.Tensor, threshold):
    preds = logit_preds[logit_preds.any(dim=1)]
    # print(preds)
    max_labels = preds.argmax(dim=-1)
    bad_pos = (max_labels == 2).nonzero(as_tuple=True)[0]
    if bad_pos.numel() == 0:
        return -1
    return bad_pos[0]

def one_head_predict(logit_preds : torch.Tensor, threshold):
    # preds = logit_preds[logit_preds.any(dim=1)]
    values = logit_preds[:, 0]  < threshold # so this will be 1s and 0s
    pos = values.nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return -1
    return pos[0]
     


def bad_threshold_predict(logit_preds : torch.Tensor, threshold):
    preds : torch.Tensor = logit_preds[logit_preds.any(dim=1)]
    preds = (preds[:, 2] > threshold).int()
    pos = preds.argmax()
    if preds.sum() == 0:
        pos = -1
    return pos


def prm_vllm(reward_model_path, subsets="gsm8k,math,olympiadbench,omnimath", rating_threshold=None, logits_path=None,**kwargs):
    def _get_list(k):
        if isinstance(k, Tuple):
            k_list = list(k)
        elif isinstance(k, str):
            k_list = str(k).split(",")
        elif isinstance(k, float):
            k_list = [k]
        return k_list
    subsets = _get_list(subsets)
    if rating_threshold is not None:
        thresholds = _get_list(rating_threshold)
    else:
        thresholds = [0.75, 0.85, 0.9]
    tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
    llm = LLM(model=reward_model_path,
              runner="pooling",
              enforce_eager=True,
              distributed_executor_backend="mp",
              max_model_len=4096,
              tensor_parallel_size=1,
              gpu_memory_utilization=0.75,
              dtype="bfloat16",
              pooler_config={
                "pooling_type" : "STEP",
                "step_tag_id" : 151651, 
                "softmax" : "true",
              },
              hf_overrides = {
                "num_labels" : 3,
              }
              )
    def _process_data(example):
        list_strip = lambda x_list: [x.strip() for x in x_list]
        stripped = "<extra_0>".join(list_strip(example["steps"]))

        messages = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."}]
        messages.append({"role": "user", "content": example["problem"]})
        messages.append({"role": "assistant", "content": stripped})
        return messages
    
    logits_dict = {}
    for subset in subsets:
        logits_dict[subset] = {"correct" : [], "incorrect" : []}
        process_bench = ProcessBench(subset)
        prompts = [_process_data(row) for row in process_bench.data]
        texts = tokenizer.apply_chat_template(prompts, tokenize=False)
        correctness = [row["final_answer_correct"] for row in process_bench.data]
        data = process_bench.data
        outputs = llm.reward(texts)
        for ind, val in enumerate(zip(correctness, outputs)):
            answer_correct, output = val
            # output is the current list of logit scores
            if answer_correct:
                logits_dict[subset]["correct"].append((data["id"][ind], output.outputs.data))
            else:
                logits_dict[subset]["incorrect"].append((data["id"][ind], output.outputs.data))
    os.makedirs(os.path.dirname(logits_path), exist_ok=True)
    pkl.dump(logits_dict, open(logits_path, "wb"))
    return logits_dict


def prm_entrypoint(reward_model_path, subsets="gsm8k,math,olympiadbench,omnimath", rating_threshold=None, binary=False, save_logits=False, logits_path=None,**kwargs):
    def _get_list(k):
        if isinstance(k, Tuple):
            k_list = list(k)
        elif isinstance(k, str):
            k_list = str(k).split(",")
        elif isinstance(k, float):
            k_list = [k]
        return k_list

    def _process_data(example):
        list_strip = lambda x_list: [x.strip() for x in x_list]
        stripped = "<extra_0>".join(list_strip(example["steps"]))

        messages = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."}]
        messages.append({"role": "user", "content": example["problem"]})
        messages.append({"role": "assistant", "content": stripped})
        return messages
    llm = LLM(model=reward_model_path,
              runner="pooling",
              enforce_eager=True,
              max_model_len=4096,
              tensor_parallel_size=1,
              gpu_memory_utilization=0.75,
              dtype="bfloat16",
              pooler_config={
                "pooling_type" : "STEP",
                "step_tag_id" : 151651, 
              },
              hf_overrides = {
                "num_labels" : 3,
              }
              )
    subsets = _get_list(subsets)
    if rating_threshold is not None:
        thresholds = _get_list(rating_threshold)
    else:
        thresholds = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.85, 0.9, 0.95, 0.97, 0.98]

    # TODO: THE FOLLOWING CODE IS NOT WORKING FOR JUDER
    best_threshold = None
    assert all(subset in ["gsm8k", "math", "olympiadbench", "omnimath"] for subset in subsets)
    seed_outputs = []
    average_f1 = []

    tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
        
    for i, subset in enumerate(subsets):
        process_bench = ProcessBench(subset)
        prompts = [_process_data(row) for row in process_bench.data]
        texts = tokenizer.apply_chat_template(prompts, tokenize=False)
        outputs = llm.reward(texts)
        # logits is now a tensor, where the second dim is padded
        if i == 0:
            f1_list, pos_list, neg_list = [], [], []
            for threshold in thresholds:
                preds = [one_head_predict(logit.outputs.data, float(threshold)) for logit in outputs]
                pos, neg, f1 = process_bench.process_results(preds)
                # print(f"F1 score: {acc:.4f} for {subset}")
                f1_list.append(f1)
                pos_list.append(pos)
                neg_list.append(neg)
            best_threshold = thresholds[np.argmax(f1_list)]
            print(f"Best F1: {max(f1_list):.4f} for {subset}, use this one {best_threshold} as the best threshold")
            print(
                f"Positive: {pos_list[np.argmax(f1_list)]:.4f}, Negative: {neg_list[np.argmax(f1_list)]:.4f}, F1: {f1_list[np.argmax(f1_list)]:.4f} for {subset}"
            )
            average_f1.append(f1_list[np.argmax(f1_list)])
        else:
            preds = [one_head_predict(logit.outputs.data, best_threshold) for logit in outputs]
            pos, neg, f1 = process_bench.process_results(preds)
            print(f"Positive: {pos:.4f}, Negative: {neg:.4f}, F1: {f1:.4f} for {subset}")
            average_f1.append(f1)
    print(f"Average F1: {np.mean(average_f1):.4f}")
    seed_outputs.append(np.mean(average_f1))


if __name__ == "__main__":
    import fire

    fire.Fire({"prm": prm_entrypoint, "prm_vllm": prm_vllm})

# python processbench.py prm --reward_model_path /scratch/bjb3az/active_prm/models/vanilla_prm_full --rating_threshold=0.4,0.5,0.6 --binary=True 