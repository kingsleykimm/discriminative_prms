# Evaluation Pipeline

> **Note:** Ensure you are using the **evaluation** virtual environment (`uv sync --extra eval`). Training and evaluation require incompatible package versions — see [README.md](README.md#installation) for details.
>
> **Important:** vLLM 0.11.0 must be patched for 3-label PRM scoring. See [README.md](README.md#5-vllm-patch-for-3-label-prm) for instructions.

This document describes how to run the full evaluation pipeline for Best-of-N experiments using PRM models.

## Overview

The pipeline consists of four stages:

1. **bestofn.py** - Run inference to score trajectories and save raw probabilities
2. **evaluator.py** - Aggregate probabilities and compute Best-of-N metrics
3. **outputs.py** - Parse evaluation outputs into structured JSON
4. **graph.py** - Generate comparison plots from JSON files

See `scripts/eval/bestofn.sh` for a complete example of running steps 1-2, and `scripts/eval/search.sh` for running evaluation only.

## Step 1: Generate Raw Probabilities with bestofn.py

`bestofn.py` runs single-GPU inference on rollout data using a PRM model and saves raw step-level probabilities for later aggregation.

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--parquet-file` | Path to parquet file with rollouts | Required |
| `--model-path` | Path to PRM model | Required |
| `--intermediate-save-path` | Output path for pickle file | None |
| `--batch-size` | Batch size for inference | 2 |
| `--device` | CUDA device index | 0 |
| `--seed` | Random seed | 1 |

### Output Format

The pickle file contains a dictionary keyed by N values (1, 2, 4, ..., 1024), where each entry is a list of:

```python
{
    "question": str,
    "ground_truth": str,
    "model_answers": List[str],  # up to N answers
    "probs": List[List[float]]   # raw step-level probabilities per answer
}
```

## Step 2: Evaluate with Different Aggregation Strategies

`evaluator.py` loads the raw probabilities and performs score aggregation, allowing you to experiment with different strategies without re-running inference.

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--file` | Path to pickle file from bestofn.py | Required |
| `--score-type` | Aggregation strategy | `min` |
| `--temperature` | Temperature for softmin | 0.5 |
| `--sample` | Enable random sampling | False |
| `--num-samples` | Number of sampling iterations | 128 |
| `--num-processes` | Worker processes (auto if None) | None |
| `--base-seed` | Base RNG seed | 42 |

### Score Types

| Type | Description |
|------|-------------|
| `min` | Minimum step probability |
| `sum` | Sum of log probabilities |
| `sum_norm` | Mean step probability |
| `softmin` | Temperature-scaled soft minimum |
| `orm` | Last step probability only (ORM-style) |
| `norm` | Normalized minimum (z-score based) |

### Output

Prints results for each N value:

```
Processing /path/to/benchmark_rollouts.pkl...
Score type: min, Temperature: 0.5
  Processing n=1...
    Result: (0.507, 0.002)
  Processing n=2...
    Result: (0.523, 0.002)
...
Info {1: (0.507, 0.002), 2: (0.523, 0.002), ...}
```

## Step 3: Collect Outputs and Generate JSON

Run evaluations and pipe outputs to a file, then process with `outputs.py`:

```bash
# Run evaluation script and capture output
bash scripts/eval/search.sh > evaluation_results.out 2>&1

# Process outputs to JSON
python outputs.py -i evaluation_results.out -o ./model_perfs/
```

### Arguments for outputs.py

| Argument | Description | Default |
|----------|-------------|---------|
| `-i, --input_file` | Input file with evaluation outputs | Required |
| `-o, --output_dir` | Output directory for JSON files | Current dir |

### Output Format

Creates one JSON file per model (e.g., `model_name_min.json`):

```json
{
    "aime_2024": {
        "1": [0.121, 0.002],
        "2": [0.131, 0.002],
        ...
    },
    "math_500": {
        "1": [0.841, 0.001],
        ...
    }
}
```

## Step 4: Generate Comparison Plots

Use `graph.py` to create visual comparisons of model performance:

```bash
python graph.py --json_files ./model_perfs/*.json --file_name comparison_plot.png
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--json_files` | Model JSON files to compare | None (uses hardcoded data) |
| `--file_name` | Output filename for plot | Auto-generated |

### Output

- PNG file with grid of benchmark comparison plots
- Console summary of best performance per model/benchmark

## Example Scripts

### scripts/eval/bestofn.sh

Full pipeline: runs `bestofn.py` to generate raw probabilities, then `evaluator.py` to compute metrics.

```bash
bash scripts/eval/bestofn.sh > results.out 2>&1
```

### scripts/eval/search.sh

Evaluation only: runs `evaluator.py` on existing pickle files with configurable aggregation strategy.

```bash
bash scripts/eval/search.sh > results.out 2>&1
```

Both scripts have configurable variables at the top:
- `SCORE_TYPE` - aggregation strategy (min, sum, softmin, etc.)
- `TEMPERATURE` - temperature for softmin
- `files` - list of pickle files to evaluate

## Tips

- **Re-aggregation**: Since bestofn.py saves raw probabilities, you can try different `--score-type` values without re-running inference
- **Sampling**: Use `--sample` with `--num-samples 128` for confidence intervals; omit for deterministic top-k selection
- **Parallelism**: `evaluator.py` automatically uses multiprocessing; set `--num-processes` to limit CPU usage
- **Naming**: The output JSON filename is derived from the directory structure and score type suffix
