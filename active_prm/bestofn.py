import argparse
import random
from collections import defaultdict
from typing import Dict, List, Tuple
import pickle as pkl
import torch
from datasets import load_dataset
import math
from tqdm import tqdm
import numpy as np
import os
from prm_modelling.prm_worker import QwenPRMWorker
from math_verify import math_metric, LatexExtractionConfig, parse, ExprExtractionConfig

from utils import last_boxed_only_string

def group_data_by_qa(dataset) -> Dict[Tuple[str, str], List[str]]:
    """
    Group inputs by (question, answer) pairs.
    
    Args:
        dataset: Dataset with columns 'questions', 'answers', 'inputs'
        
    Returns:
        Dictionary mapping (question, answer) tuples to lists of inputs
    """
    grouped_data = defaultdict(list)
    
    for item in dataset:
        key = (item['questions'], item['answers'])
        grouped_data[key].append(item['inputs'])
    
    return dict(grouped_data)


def calculate_score(probabilities: torch.Tensor, score_type : str, temperature: float = 0.5) -> List[float]:
    """
    Calculate scores for each tensor from PRM inference.

    Args:
        tensors: List of tensors, each of shape (num_steps, num_labels)

    Returns:
        List of scores, one for each tensor
    """
    # TODO: Implement scoring method
    # Placeholder implementation - replace with actual scoring logic
    scores = []
    for i in range(probabilities.shape[0]):
        sample = probabilities[i]

        # Handle different tensor shapes
        if sample.dim() == 1:
            # If 1D tensor, treat as already unrolled
            # Check if any non-zero values exist
            unpad_probs = sample.unsqueeze(0) if (sample != 0).any() else torch.zeros(1, probabilities.shape[-1])
        elif sample.dim() == 2:
            # For 2D tensors, mask out rows where all values are zero
            # This correctly handles padding regardless of value cancellation
            non_zero_mask = (sample.abs().sum(dim=1) != 0)
            unpad_probs = sample[non_zero_mask].reshape(-1, probabilities.shape[-1])
        else:
            # Handle other cases
            unpad_probs = sample.reshape(-1, probabilities.shape[-1])

        # Ensure we have valid probabilities to work with
        # but if it's vanilla step prm min then we should use softmax across all
        if unpad_probs.shape[0] == 0:
            score = torch.Tensor(0)
        unpad_probs = torch.sigmoid(unpad_probs)
        if score_type == 'sum':
            score = torch.log(unpad_probs[:, 0]).sum()
        elif score_type == "orm":
            score = unpad_probs[-1, 0]
        elif score_type == 'sum_norm':
            score = torch.exp(torch.log(unpad_probs[:, 0]).sum()) / unpad_probs.shape[0]
        elif score_type == 'softmin':
            p0 = unpad_probs[:, 0]
            score = -temperature * (
                torch.logsumexp(-p0 / temperature, dim=0) - math.log(p0.shape[0])
            )  # (B,)
        elif score_type == 'min':
            score = torch.min(unpad_probs[:, 0])
        elif score_type == 'norm':
            positive_probs = unpad_probs[:, 0]
            if positive_probs.shape[0] <= 1:
                # Not enough samples for meaningful normalization
                score = torch.min(positive_probs)
            else:
                mean = torch.mean(positive_probs)
                std = torch.std(positive_probs, correction=1)  # Use sample std for n-1 degrees of freedom
                if std == 0:
                    score = torch.min(positive_probs)
                else:
                    normalized = (positive_probs - mean) / (std + 1e-8)
                    score = torch.min(normalized)
        scores.append(score.item())
    return scores


def check_correctness(inputs: str, answer: str) -> int:
    """
    Check if the generated input is correct for the given answer.
    
    Args:
        inputs: The input text to check (assumed to have a boxed answer)
        answer: The expected answer
        
    Returns:
        1 if correct, 0 if incorrect
    """
    # TODO: Implement correctness checking method
    # Placeholder implementation - replace with actual correctness logic
    
    verify_func = math_metric(
            gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            pred_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            aggregation_function=max,
            precision=6
        )
    return verify_func(["\\boxed{" + answer + "}"], [last_boxed_only_string(inputs)])[0]


def main():
    parser = argparse.ArgumentParser(description="Best-of-N evaluation script")
    parser.add_argument("--parquet_file", type=str, required=True, 
                       help="Path to parquet file")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to PRM model")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Batch size for inference")
    parser.add_argument("--intermediate_save_path", type=str, default=None,
                       help="Path to save intermediate results")
    parser.add_argument("--score_type", type=str, default='sum')
    parser.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading dataset from {args.parquet_file}")
    dataset = load_dataset("parquet", data_files=args.parquet_file)["train"]
    
    # Group data by (question, answer) pairs
    print("Grouping data by (question, answer) pairs...")
    grouped_data = group_data_by_qa(dataset)
    print(f"Found {len(grouped_data)} unique (question, answer) pairs")
    
    # Initialize PRM worker
    print(f"Initializing PRM worker with model: {args.model_path}")
    prm_worker = QwenPRMWorker(args.model_path)
    
    total_correct = 0
    total_pairs = len(grouped_data)

    num_n = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    results = {n : [] for n in num_n}
    # Process each (question, answer) pair
    ind = 0
    for (question, answer), inputs_list in tqdm(grouped_data.items(), 
                                               desc="Processing Q&A pairs"):
        # Sample n inputs (or all if less than n available)
        
        # Prepare data for PRM inference
        # Format: list of [question, input] pairs
        inference_data = [[question, inp] for inp in inputs_list]
        
        # Perform inference
        
            # processed_generate expects already formatted text
        tensors = prm_worker.processed_generate(
            inputs_list, 
            batch_size=args.batch_size,
            verbose=False
        )
        # tensors has shape (n_samples, max_padded_steps, 3)
        
        # Synchronize after distributed generation
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        
        # Calculate scores for each tensor
        if torch.distributed.get_rank() == 0:
            scores = calculate_score(tensors, args.score_type, args.temperature)
            # print(scores)
            print("scores len", len(scores), "input list len", len(inputs_list))
            for n in num_n:
                results[n].append(
                    {
                        "question": question,
                        "ground_truth": answer,
                        "model_answers" : [inp for inp in inputs_list[:min(n, len(inputs_list))]],
                        "scores": scores[:min(n, len(scores))]
                    }
                )
        
        # Synchronize after rank 0 processes results
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
                
        # except Exception as e:
        #     print(f"Error processing pair: {e}")
    
    # Synchronize before file I/O
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    
    if torch.distributed.get_rank() == 0:
        print("interemdiate save of results for later")
        if args.intermediate_save_path is not None:
            os.makedirs(os.path.dirname(args.intermediate_save_path), exist_ok=True)
            with open(args.intermediate_save_path, "wb") as f:
                pkl.dump(results, f)
        
        info = {n : [] for n in num_n}
        for n in num_n:
            num_correct = 0
            for result in results[n]:
                scores = np.array(result["scores"])
                pick = result["model_answers"][scores.argmax()]
                is_correct = check_correctness(pick, result["ground_truth"])
                num_correct += is_correct
            info[n].append(num_correct / len(results[n]))
            
        for n in num_n:
            print(f"Number of correct answers for n={n}: {info[n]}")
    
    # Final synchronization before exit
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

if __name__ == "__main__":
    main() 