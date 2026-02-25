import argparse
import math
import os
import pickle as pkl
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from datasets import load_dataset
from tqdm import tqdm

from math_verify import LatexExtractionConfig, math_metric
from utils import last_boxed_only_string
from vllm import LLM
from vllm.pooling_params import PoolingParams


def group_data_by_qa(dataset) -> Dict[Tuple[str, str], List[str]]:
    grouped_data: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for item in dataset:
        key = (item["questions"], item["answers"])
        grouped_data[key].append(item["inputs"])
    return dict(grouped_data)


def calculate_score(probabilities: List[torch.Tensor], score_type: str, temperature: float = 0.5, softmax: bool = False) -> List[float]:
    scores: List[float] = []
    for i in range(len(probabilities)):
        unpad_probs = probabilities[i]

        # if sample.dim() == 1:
        #     unpad_probs = (
        #         sample.unsqueeze(0)
        #         if (sample != 0).any()
        #         else torch.zeros(1, probabilities.shape[-1], device=sample.device)
        #     )
        # elif sample.dim() == 2:
        #     non_zero_mask = sample.abs().sum(dim=1) != 0
        #     unpad_probs = sample[non_zero_mask].reshape(-1, probabilities.shape[-1])
        # else:
        #     unpad_probs = sample.reshape(-1, probabilities.shape[-1])
        num_labels = unpad_probs.shape[-1]
        if unpad_probs.shape[0] == 0:
            score = torch.Tensor(0)
        if num_labels > 1:
            unpad_probs = torch.softmax(unpad_probs, dim=-1)
        else:
            unpad_probs = torch.sigmoid(unpad_probs)
        if score_type == "sum":
            score = torch.log(unpad_probs[:, 0]).sum()
        elif score_type == "orm":
            score = unpad_probs[-1, 0]
        elif score_type == "sum_norm":
            score = torch.mean(unpad_probs[:, 0])
        elif score_type == "softmin":
            p0 = unpad_probs[:, 0]
            score = -temperature * (torch.logsumexp(-p0 / temperature, dim=0) - math.log(p0.shape[0]))
        elif score_type == "min":
            score = torch.min(unpad_probs[:, 0])
        elif score_type == "norm":
            positive_probs = unpad_probs[:, 0]
            if positive_probs.shape[0] <= 1:
                score = torch.min(positive_probs)
            else:
                mean = torch.mean(positive_probs)
                std = torch.std(positive_probs, correction=1)
                if std == 0:
                    score = torch.min(positive_probs)
                else:
                    normalized = (positive_probs - mean) / (std + 1e-8)
                    score = torch.min(normalized)
        else:
            raise ValueError(f"Unsupported score type: {score_type}")
        scores.append(score.item())
    return scores


def check_correctness(inputs: str, answer: str) -> int:
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
        pred_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
        aggregation_function=max,
        precision=6,
    )
    return verify_func(["\\boxed{" + answer + "}"], [last_boxed_only_string(inputs)])[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-GPU Best-of-N evaluation.")
    parser.add_argument("--parquet-file", type=str, required=True, help="Path to parquet file.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to PRM model.")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size for inference.")
    parser.add_argument(
        "--intermediate-save-path",
        type=str,
        default=None,
        help="Path to save intermediate results.",
    )
    parser.add_argument("--score-type", type=str, default="sum", help="Scoring strategy.")
    parser.add_argument("--temperature", type=float, default=0.5, help="Temperature for softmin.")
    parser.add_argument("--tp-size", type=int, default=1, help="Tensor parallel size (must be 1).")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index to use.")
    parser.add_argument("--softmax", action="store_true", help="Apply softmax to probabilities.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.tp_size != 1:
        raise ValueError("bon.py only supports single-GPU inference. Please set --tp-size=1.")

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
        selected_device = torch.device("cuda", args.device)
    else:
        selected_device = torch.device("cpu")

    print(f"Loading dataset from {args.parquet_file}")
    dataset = load_dataset("parquet", data_files=args.parquet_file)["train"]
    grouped_data = group_data_by_qa(dataset)

    print(f"Found {len(grouped_data)} unique (question, answer) pairs")
    possible_num_labels = ["one", "two", "three", "four", "five"]

    # Search for num_labels in model path
    matches = [label for label in possible_num_labels if label in args.model_path.lower()]
    
    if len(matches) == 0:
        raise ValueError(f"No num_labels indicator found in model path: {args.model_path}")
    elif len(matches) > 1:
        raise ValueError(f"Multiple num_labels indicators found in model path: {matches}")
    
    # Map word to number
    num_labels_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
    }
    
    num_labels = num_labels_map[matches[0]]
    print(f"Detected num_labels: {num_labels}")
    llm = LLM(
        model=args.model_path,
        runner="pooling",
        enforce_eager=True,
        max_model_len=10000,
        tensor_parallel_size=1,
        distributed_executor_backend="mp",
        gpu_memory_utilization=0.70,
        dtype="bfloat16" if selected_device.type == "cuda" else "float32",
        pooler_config={
            "pooling_type": "STEP",
            "step_tag_id": 151651,
            "softmax" : "true",
        },
        hf_overrides={
            "num_labels": num_labels,
        },
        seed=args.seed,
    )

    pooling_params = PoolingParams(softmax=True, step_tag_id=151651)
    print("PRM worker loaded")

    num_n = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    results = {n: [] for n in num_n}

    prompts = list(grouped_data.items())
    # iterator = tqdm(prompts, desc="Processing Q&A pairs", leave=True)

    for (question, answer), inputs_list in prompts:
        outputs = llm.reward(inputs_list, pooling_params=pooling_params)
        # Save raw probabilities for each trajectory step (as lists for serialization)
        probs = [output.outputs.data.cpu().numpy().tolist() for output in outputs]

        for n in num_n:
            results[n].append(
                {
                    "question": question,
                    "ground_truth": answer,
                    "model_answers": inputs_list[: min(n, len(inputs_list))],
                    "probs": probs[: min(n, len(probs))],
                }
            )

    print("All Q&A pairs processed")
    if args.intermediate_save_path is not None:
        directory = os.path.dirname(args.intermediate_save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(args.intermediate_save_path, "wb") as file:
            pkl.dump(results, file)
        print(f"Saved intermediate results to {args.intermediate_save_path}")


if __name__ == "__main__":
    main()


