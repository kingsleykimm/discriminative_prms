import os
import sys
import re
from typing import Tuple

# Add the parent directory to sys.path to allow direct execution

import numpy as np
import torch
from datasets import load_dataset
from prm_modelling.prm_worker import QwenPRMWorker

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

def bad_threshold_predict(logit_preds : torch.Tensor, threshold):
    preds : torch.Tensor = logit_preds[logit_preds.any(dim=1)]
    preds = (preds[:, 2] > threshold).int()
    pos = preds.argmax()
    if preds.sum() == 0:
        pos = -1
    return pos


def prm_entrypoint(reward_model_path, subsets="gsm8k,math,olympiadbench,omnimath", rating_threshold=None, binary=False, **kwargs):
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
        return [example["problem"], list_strip(example["steps"])]
    worker = QwenPRMWorker(reward_model_path, torch_dtype=torch.bfloat16, binary=binary, **kwargs)
    worker.model.to("cuda")
    subsets = _get_list(subsets)
    if rating_threshold is not None:
        thresholds = _get_list(rating_threshold)
    else:
        thresholds = [0.5]

    # TODO: THE FOLLOWING CODE IS NOT WORKING FOR JUDER
    best_threshold = None
    assert all(subset in ["gsm8k", "math", "olympiadbench", "omnimath"] for subset in subsets)
    seed_outputs = []
    seeds = [0, 10]
    average_f1 = []
        
    for i, subset in enumerate(subsets):
        process_bench = ProcessBench(subset)
        prompts = [_process_data(row) for row in process_bench.data]
        logits = worker.generate(prompts, batch_size=64, verbose=True)
        # logits is now a tensor, where the second dim is padded
        if i == 0:
            f1_list, pos_list, neg_list = [], [], []
            for threshold in thresholds:
                preds = [modified_predict(logit, float(threshold)) for logit in logits]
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
            preds = [modified_predict(logit, best_threshold) for logit in logits]
            pos, neg, f1 = process_bench.process_results(preds)
            print(f"Positive: {pos:.4f}, Negative: {neg:.4f}, F1: {f1:.4f} for {subset}")
            average_f1.append(f1)
    print(f"Average F1: {np.mean(average_f1):.4f}")
    seed_outputs.append(np.mean(average_f1))


if __name__ == "__main__":
    import fire

    fire.Fire({"prm": prm_entrypoint})

# python processbench.py prm --reward_model_path /scratch/bjb3az/active_prm/models/vanilla_prm_full --rating_threshold=0.4,0.5,0.6 --binary=True 