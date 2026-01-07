import pickle as pkl
import numpy as np
import math
import random
import multiprocessing as mp
import torch
from functools import partial
from typing import List
from math_verify import math_metric, LatexExtractionConfig, parse, ExprExtractionConfig


def calculate_score(probabilities: List[np.ndarray], score_type: str, temperature: float = 0.5) -> List[float]:
    """
    Calculate aggregated scores from raw step probabilities.

    Args:
        probabilities: List of probability arrays, one per trajectory
        score_type: Aggregation strategy ('sum', 'orm', 'sum_norm', 'softmin', 'min', 'norm')
        temperature: Temperature for softmin aggregation

    Returns:
        List of aggregated scores
    """
    scores: List[float] = []
    for i in range(len(probabilities)):
        unpad_probs = torch.tensor(probabilities[i])

        num_labels = unpad_probs.shape[-1]
        if unpad_probs.shape[0] == 0:
            score = torch.tensor(0.0)
        elif num_labels > 1:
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
        args: Tuple containing (sample_id, results_1024, n, seed, sample, score_type, temperature)

    Returns:
        Score for this sample
    """
    sample_id, results_1024, n, seed, sample, score_type, temperature = args

    # Use a per-task RNG so results are deterministic and independent of scheduling.
    rng = np.random.default_rng(int(seed) + int(sample_id))

    num_correct = 0

    for result in results_1024:
        model_answers = np.asarray(result["model_answers"], dtype=object)

        # Handle both new format (probs) and old format (scores) for backwards compatibility
        if "probs" in result:
            probs = result["probs"]
            scores = np.asarray(calculate_score(probs, score_type, temperature))
        else:
            scores = np.asarray(result["scores"])

        k = min(len(model_answers), int(n))
        if k <= 0:
            pick = ""
        elif sample:
            # Sampling behavior: shuffle then take first k, then pick max-score among that subset.
            indices = rng.permutation(len(model_answers))
            model_answers = model_answers[indices]
            scores = scores[indices]

            answers_subsample = model_answers[:k]
            scores_subsample = scores[:k]
            max_index = int(scores_subsample.argmax())
            pick = answers_subsample[max_index]
        else:
            # Deterministic best-of-n: sort by score and pick best among top-k.
            sorted_indices = np.argsort(scores)[::-1][: len(model_answers)]
            model_answers_sorted = model_answers[sorted_indices]
            pick = model_answers_sorted[:k][0]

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

def process_n_value_parallel(
    results,
    n,
    num_samples=128,
    num_processes=None,
    base_seed=42,
    sample=True,
    mp_start_method="spawn",
    score_type="min",
    temperature=0.5,
):
    """
    Process a single n value using multiprocessing.

    Args:
        results: The results dictionary
        n: The n value to process
        num_samples: Number of samples to run (ignored if sample=False)
        num_processes: Number of processes to use (None for auto)
        base_seed: Base seed for reproducibility
        sample: If True, randomly sample n items; if False, take first n items
        score_type: Aggregation strategy for raw probabilities
        temperature: Temperature for softmin aggregation

    Returns:
        Tuple of (mean, std) for this n value
    """
    if not sample:
        # If not sampling, just run once without multiprocessing
        score = process_single_sample((0, results[min(1024, max(list(results.keys())))], n, base_seed, sample, score_type, temperature))
        return (round(score, 3), 0.0)

    if num_processes is None:
        num_processes = min(mp.cpu_count(), num_samples)
        print("Num processes", num_processes)

    # Prepare arguments for each sample
    sample_args = [(sample_id, results[min(1024, max(list(results.keys())))], n, base_seed, sample, score_type, temperature)
                   for sample_id in range(num_samples)]
    
    # Use multiprocessing pool (spawn is safest/most portable).
    ctx = mp.get_context(mp_start_method)
    with ctx.Pool(processes=num_processes) as pool:
        n_scores = pool.map(process_single_sample, sample_args, chunksize=1)
    n_scores = np.array(n_scores)
    return (round(n_scores.mean(), 3), round(n_scores.std() / np.sqrt(num_samples), 3))

if __name__ == "__main__":
    num_n = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate best-of-n performance on a single file')
    parser.add_argument('--file', type=str, required=True, help='Path to the pickle file to process')
    parser.add_argument('--sample', action='store_true', help='If set, randomly sample n items; otherwise take first n items')
    parser.add_argument('--num-samples', type=int, default=128, help='Number of sampling iterations (only used when --sample is set)')
    parser.add_argument('--num-processes', type=int, default=None, help='Number of worker processes for sampling iterations (default: auto)')
    parser.add_argument('--base-seed', type=int, default=42, help='Base RNG seed; each sampling iteration uses base_seed + sample_id')
    parser.add_argument('--mp-start-method', type=str, default="spawn", help='multiprocessing start method (default: spawn)')
    parser.add_argument('--score-type', type=str, default="min", help='Score aggregation strategy (sum, orm, sum_norm, softmin, min, norm)')
    parser.add_argument('--temperature', type=float, default=0.5, help='Temperature for softmin aggregation')
    args = parser.parse_args()

    file = args.file
    print(f"Processing {file}...")
    print(f"Score type: {args.score_type}, Temperature: {args.temperature}")
    with open(file, 'rb') as f:
        results = pkl.load(f)

    info = {}
    for n in num_n:
        print(f"  Processing n={n}...")
        info[n] = process_n_value_parallel(
            results,
            n,
            num_samples=args.num_samples,
            num_processes=args.num_processes,
            base_seed=args.base_seed,
            sample=args.sample,
            mp_start_method=args.mp_start_method,
            score_type=args.score_type,
            temperature=args.temperature,
        )
        print(f"    Result: {info[n]}")
    print("Info", info)