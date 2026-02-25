import argparse
import random
from collections import defaultdict
from typing import Dict, List, Tuple
import pickle as pkl
import torch
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
import os
import time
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
    return verify_func(["\\boxed{" + str(answer) + "}"], [last_boxed_only_string(inputs)])[0]


def main():
    parser = argparse.ArgumentParser(description="Best-of-N evaluation script")
    parser.add_argument("--parquet-file", type=str, required=True, 
                       help="Path to parquet file")
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to PRM model")
    parser.add_argument("--batch-size", type=int, default=2,
                       help="Batch size for inference")
    parser.add_argument("--intermediate-save-path", type=str, default=None,
                       help="Path to save intermediate results")
    parser.add_argument("--score-type", type=str, default='sum')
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
    
    # Timing variables for reward generation
    total_reward_time = 0.0
    num_reward_calls = 0
    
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
        # Time ONLY the reward generation
        reward_start_time = time.time()
        tensors = prm_worker.processed_generate(
            inputs_list, 
            batch_size=args.batch_size,
            verbose=False
        )
        reward_end_time = time.time()
        
        # Accumulate timing statistics
        reward_generation_time = reward_end_time - reward_start_time
        total_reward_time += reward_generation_time
        num_reward_calls += 1
        
        # tensors has shape (n_samples, max_padded_steps, 3)

        # Synchronize after distributed generation
        probs = tensors.float().cpu().numpy().tolist()
        assert len(probs) == len(inputs_list), \
            f"Mismatch: {len(probs)} probs vs {len(inputs_list)} inputs. " \
            f"processed_generate returned wrong count (accelerate split issue?)"
        print("probs len", len(probs), "input list len", len(inputs_list))
        for n in num_n:
            results[n].append(
                {
                    "question": question,
                    "ground_truth": answer,
                    "model_answers" : [inp for inp in inputs_list[:min(n, len(inputs_list))]],
                    "probs": probs[:min(n, len(probs))],
                }
            )
        
        # Synchronize after rank 0 processes results
                
        # except Exception as e:
        #     print(f"Error processing pair: {e}")
    
    # Synchronize before file I/O
    is_distributed = torch.distributed.is_initialized()
    is_main_process = (not is_distributed) or (torch.distributed.get_rank() == 0)
    
    if is_distributed:
        torch.distributed.barrier()  # Ensure all ranks finish before writing
    
    # Print timing statistics
    if is_main_process:
        print("\n" + "="*60)
        print("REWARD GENERATION TIMING STATISTICS")
        print("="*60)
        print(f"Total reward generation time: {total_reward_time:.2f} seconds")
        print(f"Number of reward generation calls: {num_reward_calls}")
        if num_reward_calls > 0:
            print(f"Average time per call: {total_reward_time / num_reward_calls:.4f} seconds")
        print("="*60 + "\n")
    
    print("intermediate save of results for later")
    if args.intermediate_save_path is not None and is_main_process:
        os.makedirs(os.path.dirname(args.intermediate_save_path), exist_ok=True)
        with open(args.intermediate_save_path, "wb") as f:
            pkl.dump(results, f)
        
        # info = {n : [] for n in num_n}
        # for n in num_n:
        #     num_correct = 0
        #     for result in results[n]:
        #         probs = np.array(result["probs"])
        #         pick = result["model_answers"][probs.argmax()]
        #         is_correct = check_correctness(pick, result["ground_truth"])
        #         num_correct += is_correct
        #     info[n].append(num_correct / len(results[n]))
            
        # for n in num_n:
        #     print(f"Number of correct answers for n={n}: {info[n]}")
    
    # Final synchronization before exit

if __name__ == "__main__":
    main() 