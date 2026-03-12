import pickle as pkl
import numpy as np
import math
import random
import multiprocessing as mp
import sys
import torch
from functools import partial
from typing import List, Dict, Tuple
from tqdm import tqdm
from math_verify import math_metric, LatexExtractionConfig, parse, ExprExtractionConfig

# Create verify_func once at module level to avoid recreating on every call
_VERIFY_FUNC = math_metric(
    gold_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
    pred_extraction_target=(LatexExtractionConfig(boxed_match_priority=0),),
    aggregation_function=max,
    precision=6
)


def calculate_score(probabilities: List[np.ndarray], model_answers: List[str], score_type: str, temperature: float = 0.5) -> List[float]:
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
    assert len(probabilities) >= len(model_answers), \
        f"probs length {len(probabilities)} < model_answers length {len(model_answers)}"
    for i in range(len(model_answers)):
        model_answer = model_answers[i]
        num_steps = model_answer.count("<extra_0>")
        unpad_probs = torch.tensor(probabilities[i][:num_steps])
        # unpad_probs = - torch.log(1 - unpad_probs)
        # if unpad_probs.shape[0] == 0:
        #     score = torch.tensor(0.0)
        # elif num_labels > 1:
        #     unpad_probs = torch.softmax(unpad_probs, dim=-1)
        # else:
        #     unpad_probs = torch.sigmoid(unpad_probs)

        if score_type == "sum":
            score = torch.log(unpad_probs[:, 0]).sum()
        elif score_type == "orm":
            score = unpad_probs[-1, 0]
        elif score_type == "sum_norm":
            score = torch.mean(torch.log(unpad_probs[:, 0]))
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
    return _VERIFY_FUNC(["\\boxed{" + answer + "}"], [last_boxed_only_string(inputs)])[0]


def precompute_results_data(results_1024: List, score_type: str, temperature: float) -> List[Dict]:
    """
    Precompute scores for all results to avoid redundant calculation in workers.

    This converts raw probability data into scores ONCE, rather than repeating
    this computation for every sample iteration.

    Args:
        results_1024: List of result dictionaries containing model_answers and probs/scores
        score_type: Aggregation strategy for raw probabilities
        temperature: Temperature for softmin aggregation

    Returns:
        List of preprocessed dictionaries with model_answers, scores, and ground_truth
    """
    preprocessed = []
    for result in results_1024:
        model_answers = np.asarray(result["model_answers"], dtype=object)

        # Handle both new format (probs) and old format (scores) for backwards compatibility
        if "probs" in result:
            probs = result["probs"]
            scores = np.asarray(calculate_score(probs, model_answers, score_type, temperature))
        else:
            scores = np.asarray(result["scores"])

        preprocessed.append({
            "model_answers": model_answers,
            "scores": scores,
            "ground_truth": result["ground_truth"]
        })

    return preprocessed


def process_single_sample(args):
    """
    Process a single sample for multiprocessing.

    Args:
        args: Tuple containing (sample_id, preprocessed_data, n, seed, sample)
              where preprocessed_data already has scores computed

    Returns:
        Score for this sample
    """
    sample_id, preprocessed_data, n, seed, sample = args

    # Use a per-task RNG so results are deterministic and independent of scheduling.
    rng = np.random.default_rng(int(seed) + int(sample_id))

    num_correct = 0

    for item in preprocessed_data:
        model_answers = item["model_answers"]
        scores = item["scores"]

        k = min(len(model_answers), int(n))
        if k <= 0:
            pick = ""
        elif sample:
            # Sampling behavior: shuffle then take first k, then pick max-score among that subset.
            indices = rng.permutation(len(model_answers))
            model_answers_shuffled = model_answers[indices]
            scores_shuffled = scores[indices]

            answers_subsample = model_answers_shuffled[:k]
            scores_subsample = scores_shuffled[:k]
            max_index = int(scores_subsample.argmax())
            pick = answers_subsample[max_index]
        else:
            # Deterministic best-of-n: sort by score and pick best among top-k.
            sorted_indices = np.argsort(scores)[::-1][: len(model_answers)]
            model_answers_sorted = model_answers[sorted_indices]
            pick = model_answers_sorted[:k][0]

        try:
            is_correct = check_correctness(str(pick), str(item["ground_truth"]))
        except Exception:
            is_correct = 0
        num_correct += is_correct

    score = num_correct / len(preprocessed_data)
    return score

def get_default_mp_start_method():
    """Get the optimal multiprocessing start method for the current platform."""
    # Use 'fork' on Linux/macOS for faster worker startup (avoids reimporting modules)
    # Fall back to 'spawn' on Windows or if fork is unavailable
    if sys.platform in ('linux', 'darwin'):
        return 'fork'
    return 'spawn'


def process_n_value_parallel(
    preprocessed_data: List[Dict],
    n,
    num_samples=64,
    num_processes=None,
    base_seed=42,
    sample=True,
    mp_start_method=None,
    pool=None,
):
    """
    Process a single n value using multiprocessing.

    Args:
        preprocessed_data: List of preprocessed results with scores already computed
        n: The n value to process
        num_samples: Number of samples to run (ignored if sample=False)
        num_processes: Number of processes to use (None for auto)
        base_seed: Base seed for reproducibility
        sample: If True, randomly sample n items; if False, take first n items
        mp_start_method: multiprocessing start method (default: 'fork' on Linux/macOS)
        pool: Optional existing Pool to reuse (avoids creating new processes)

    Returns:
        Tuple of (mean, std) for this n value
    """
    if not sample:
        # If not sampling, just run once without multiprocessing
        score = process_single_sample((0, preprocessed_data, n, base_seed, sample))
        return (round(score, 3), 0.0)

    if num_processes is None:
        num_processes = min(mp.cpu_count() // 2, 16, num_samples)
        print("Num processes", num_processes)

    # Prepare arguments for each sample (preprocessed_data already has scores computed)
    sample_args = [(sample_id, preprocessed_data, n, base_seed, sample)
                   for sample_id in range(num_samples)]

    # Calculate optimal chunksize to reduce IPC overhead
    chunksize = max(1, num_samples // (num_processes * 4))

    if pool is not None:
        # Reuse existing pool with imap for progress tracking
        n_scores = list(tqdm(
            pool.imap(process_single_sample, sample_args, chunksize=chunksize),
            total=num_samples,
            desc=f"samples",
            position=1,
            leave=False
        ))
    else:
        # Create new pool (only if no pool provided)
        if mp_start_method is None:
            mp_start_method = get_default_mp_start_method()
        ctx = mp.get_context(mp_start_method)
        with ctx.Pool(processes=num_processes) as new_pool:
            n_scores = list(tqdm(
                new_pool.imap(process_single_sample, sample_args, chunksize=chunksize),
                total=num_samples,
                desc=f"samples",
                position=1,
                leave=False
            ))

    n_scores = np.array(n_scores)
    return (round(n_scores.mean(), 3), round(n_scores.std() / np.sqrt(num_samples), 3))


def process_all_n_values(
    results,
    n_values: List[int],
    num_samples=128,
    num_processes=None,
    base_seed=42,
    sample=True,
    mp_start_method=None,
    score_type="min",
    temperature=0.5,
) -> Dict[int, Tuple[float, float]]:
    """
    Process all n values efficiently using a single shared Pool.

    Args:
        results: The results dictionary
        n_values: List of n values to process
        num_samples: Number of samples to run (ignored if sample=False)
        num_processes: Number of worker processes (default: auto)
        base_seed: Base seed for reproducibility
        sample: If True, randomly sample n items; if False, take first n items
        mp_start_method: multiprocessing start method (default: 'fork' on Linux/macOS)
        score_type: Aggregation strategy for raw probabilities
        temperature: Temperature for softmin aggregation

    Returns:
        Dictionary mapping n values to (mean, std) tuples
    """
    if mp_start_method is None:
        mp_start_method = get_default_mp_start_method()

    if num_processes is None:
        num_processes = min(mp.cpu_count() // 2, 16, num_samples)
        print(f"Using {num_processes} processes with '{mp_start_method}' start method")

    # Get the results list (using the largest available key up to 1024)
    results_1024 = results[min(1024, max(list(results.keys())))]

    # Precompute scores ONCE before any parallel processing
    # This avoids redundant calculate_score calls across all samples and n values
    print("Precomputing scores...")
    preprocessed_data = precompute_results_data(results_1024, score_type, temperature)
    print(f"Preprocessed {len(preprocessed_data)} problems")

    info = {}

    if not sample:
        # No multiprocessing needed for deterministic mode
        for n in tqdm(n_values, desc="n values"):
            info[n] = process_n_value_parallel(
                preprocessed_data, n, num_samples=num_samples, base_seed=base_seed,
                sample=sample
            )
            tqdm.write(f"  n={n}: {info[n]}")
        return info

    # Create pool once and reuse for all n values
    ctx = mp.get_context(mp_start_method)
    with ctx.Pool(processes=num_processes) as pool:
        for n in tqdm(n_values, desc="n values", position=0):
            info[n] = process_n_value_parallel(
                preprocessed_data, n, num_samples=num_samples, num_processes=num_processes,
                base_seed=base_seed, sample=sample, pool=pool
            )
            tqdm.write(f"  n={n}: {info[n]}")

    return info

if __name__ == "__main__":
    num_n = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate best-of-n performance on a single file')
    parser.add_argument('--file', type=str, required=True, help='Path to the pickle file to process')
    parser.add_argument('--sample', action='store_true', help='If set, randomly sample n items; otherwise take first n items')
    parser.add_argument('--num-samples', type=int, default=128, help='Number of sampling iterations (only used when --sample is set)')
    parser.add_argument('--num-processes', type=int, default=None, help='Number of worker processes for sampling iterations (default: auto)')
    parser.add_argument('--base-seed', type=int, default=42, help='Base RNG seed; each sampling iteration uses base_seed + sample_id')
    parser.add_argument('--mp-start-method', type=str, default=None, help='multiprocessing start method (default: fork on Linux/macOS, spawn on Windows)')
    parser.add_argument('--score-type', type=str, default="min", help='Score aggregation strategy (sum, orm, sum_norm, softmin, min, norm)')
    parser.add_argument('--temperature', type=float, default=0.5, help='Temperature for softmin aggregation')
    args = parser.parse_args()

    file = args.file
    print(f"Processing {file}...")
    print(f"Score type: {args.score_type}, Temperature: {args.temperature}")
    with open(file, 'rb') as f:
        results = pkl.load(f)

    # Use the optimized function that reuses a single pool for all n values
    info = process_all_n_values(
        results,
        num_n,
        num_samples=args.num_samples,
        num_processes=args.num_processes,
        base_seed=args.base_seed,
        sample=args.sample,
        mp_start_method=args.mp_start_method,
        score_type=args.score_type,
        temperature=args.temperature,
    )
    print("Info", info)