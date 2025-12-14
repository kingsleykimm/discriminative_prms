import pickle as pkl
import numpy as np
import math
import random
import multiprocessing as mp
from functools import partial
from math_verify import math_metric, LatexExtractionConfig, parse, ExprExtractionConfig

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

def check_correctness(inputs: str, answer: str) -> int:
    """
    Check if the generated input is correct for the given answer.
    
    Args:
        inputs: The input text to check (assumed to have a boxed answer)
        answer: The expected answer
        
    Returns:
        1 if correct, 0 if incorrect
    """
    verify_func = math_metric(
            gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            pred_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
            aggregation_function=max,
            precision=6
        )
    return verify_func(["\\boxed{" + answer + "}"], [last_boxed_only_string(inputs)])[0]


    
def process_single_sample(args):
    """
    Process a single sample for multiprocessing.
    
    Args:
        args: Tuple containing (sample_id, results_1024, n, seed, sample)
        
    Returns:
        Score for this sample
    """
    sample_id, results_1024, n, seed, sample = args
    
    # Set seed for reproducibility (different for each worker)
    np.random.seed(seed + sample_id)
    
    num_correct = 0
    min_length = float("inf")
    
    for result in results_1024:
        min_length = min(min_length, len(result["model_answers"]))
        model_answers = np.array(result["model_answers"])
        scores = np.array(result["scores"])
        
        if sample:
            # Original behavior: shuffle and sample
            indices = np.random.permutation(len(model_answers))
            model_answers = model_answers[indices]
            scores = scores[indices]
        # else: keep original order
            answers_subsample = model_answers[:min(min_length, n)]
            scores_subsample = scores[:min(min_length, n)]
            # print(scores_subsample)
            max_index = scores_subsample.argmax()
            pick = answers_subsample[max_index]
        else:
            # Sort model_answers by scores (descending order)
            sorted_indices = np.argsort(scores)[::-1]
            # Ensure indices are within bounds
            sorted_indices = sorted_indices[:len(model_answers)]
            model_answers_sorted = model_answers[sorted_indices]
            
            # Take top n answers
            answers_subsample = model_answers_sorted[:min(min_length, n)]
            pick = answers_subsample[0]  # Pick the highest scored answer

        try:
            is_correct = check_correctness(str(pick), str(result["ground_truth"]))
        except Exception:
            is_correct = 0
        # else:
        #     is_correct = 0
        #     for candidate in answers_subsample:
        #         try:
        #             candidate_correct = check_correctness(str(candidate), str(result["ground_truth"]))
        #         except Exception:
        #             candidate_correct = 0
        #         if candidate_correct:
        #             is_correct = 1
        #             break
        num_correct += is_correct
    
    # Note: Using len(results_1024) instead of results[256] to be consistent
    score = num_correct / len(results_1024)
    return score

def process_n_value_parallel(results, n, num_samples=128, num_processes=None, base_seed=42, sample=True):
    """
    Process a single n value using multiprocessing.
    
    Args:
        results: The results dictionary
        n: The n value to process
        num_samples: Number of samples to run (ignored if sample=False)
        num_processes: Number of processes to use (None for auto)
        base_seed: Base seed for reproducibility
        sample: If True, randomly sample n items; if False, take first n items
        
    Returns:
        Tuple of (mean, std) for this n value
    """
    if not sample:
        # If not sampling, just run once without multiprocessing
        score = process_single_sample((0, results[min(1024, max(list(results.keys())))], n, base_seed, sample))
        return (round(score, 3), 0.0)
    
    if num_processes is None:
        num_processes = min(mp.cpu_count(), num_samples)
        print("Num processes", num_processes)
    
    # Prepare arguments for each sample
    sample_args = [(sample_id, results[min(1024, max(list(results.keys())))], n, base_seed, sample) 
                   for sample_id in range(num_samples)]
    
    # Use multiprocessing pool
    with mp.Pool(processes=num_processes) as pool:
        n_scores = pool.map(process_single_sample, sample_args)
    n_scores = np.array(n_scores)
    return (round(n_scores.mean(), 3), round(n_scores.std() / np.sqrt(num_samples), 3))

if __name__ == "__main__":
    num_n = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate best-of-n performance on a single file')
    parser.add_argument('--file', type=str, required=True, help='Path to the pickle file to process')
    parser.add_argument('--sample', action='store_true', help='If set, randomly sample n items; otherwise take first n items')
    args = parser.parse_args()
    
    file = args.file
    print(f"Processing {file}...")
    with open(file, 'rb') as f:
        results = pkl.load(f)
    
    info = {}
    for n in num_n:
        print(f"  Processing n={n}...")
        info[n] = process_n_value_parallel(results, n, num_samples=128, base_seed=42, sample=args.sample)
        print(f"    Result: {info[n]}")
    print("Info", info)