# Training Guide for Process Reward Models (PRM)

> **Note:** Ensure you are using the **training** virtual environment (`uv sync --extra train`). Training and evaluation require incompatible package versions — see [README.md](README.md#installation) for details.

This guide explains how to train Process Reward Models using the `active_prm` codebase.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Directory Structure](#directory-structure)
3. [Downloading Models](#downloading-models)
4. [Dataset Preparation](#dataset-preparation)
5. [Training Modes](#training-modes)
6. [CLI Arguments Reference](#cli-arguments-reference)
7. [Example Training Commands](#example-training-commands)

---

## Prerequisites

### Install uv

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### Setup Environment

```bash
# Clone the repository
git clone <repo_url>
cd active_prm

# Create virtual environment and install dependencies
uv sync

# Activate the environment
source .venv/bin/activate
```

### CUDA Toolkit

Ensure CUDA 12.8 and Ninja are available:

```bash
# Option A: System-wide — install from https://developer.nvidia.com/cuda-toolkit
# Verify with: nvcc --version

# Option B: HPC with lmod
module load cuda/12.8.0
module load ninja
```

### Environment Variables

```bash
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY=<your_wandb_api_key>
export HF_HOME=<your_hf_cache_dir>  # Optional: set HuggingFace cache
```

---

## Directory Structure

```
active_prm/
├── config/                          # DeepSpeed and training configs
│   ├── 7b_config.json              # Config for 7B model training
│   ├── warmup_config.json          # Config for warmup phase
│   ├── ds_config.json              # Standard DeepSpeed config
│   └── base.yaml                   # Hydra base config
├── prm_modelling/                   # Model definitions
│   ├── modeling_qwen2_rm.py        # Qwen2 PRM model
│   └── configuration_qwen2_rm.py   # Model configuration
├── scripts/
│   ├── trainer/                    # Training shell scripts
│   │   ├── tiny_train.sh          # Small-scale training
│   │   ├── vanilla_train.sh       # Full vanilla training
│   │   └── multi_node.sh          # Multi-node distributed
│   └── eval/                       # Evaluation scripts
│       ├── bestofn.sh             # Best-of-N evaluation
│       └── search.sh              # Search-based evaluation
├── offline_train.py                # Main training script
├── dataset.py                      # Dataset and collator classes
├── evaluator.py                    # Evaluation utilities
├── bon.py                          # Best-of-N scoring
└── bestofn.py                      # Best-of-N selection
```

---

## Downloading Models

Models must be downloaded using **git-lfs** (Git Large File Storage). Clone large files to a fast local disk for better I/O performance.

### Install git-lfs

```bash
# Install git-lfs (run once per system)
git lfs install
```

### Clone Models

```bash
# Create local directory for models
mkdir -p <your_local_dir>/models
cd <your_local_dir>/models

# Clone 7B PRM model
git lfs clone https://huggingface.co/kingsleykim/Qwen2.5-Math-7B-Prm-Three

# Clone 1.5B PRM model (smaller, for testing)
git lfs clone https://huggingface.co/kingsleykim/Qwen2.5-Math-1.5B-Prm-Three

# Clone base Qwen2.5-Math model (if needed for initialization)
git lfs clone https://huggingface.co/Qwen/Qwen2.5-Math-7B-Instruct
```

### Verify Download

```bash
# Check that large files were downloaded (not just pointers)
ls -lh <your_local_dir>/models/Qwen2.5-Math-7B-Prm-Three/model.safetensors
# Should show ~14GB for 7B model, not a few KB
```

---

## Dataset Preparation

### Dataset Format

The training script expects HuggingFace datasets with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `inputs` | string | Full problem + solution with `<extra_0>` step markers |
| `hard_labels` | list[int] | Label per step: 0=correct, 1=neutral, 2=incorrect |
| `correct` | bool | Whether the final answer is correct |

### Clone Datasets

Large datasets should be cloned to a fast local disk for performance:

```bash
mkdir -p <your_local_dir>/datasets
cd <your_local_dir>/datasets

# Clone training dataset
git lfs clone https://huggingface.co/datasets/<dataset_path>

# Or copy from shared storage
cp -r /path/to/dataset <your_local_dir>/datasets/
```

### Dataset Example

```python
# Example data point structure
{
    "inputs": "Problem: What is 2+2?\n<|im_start|>assistant\nStep 1: Add the numbers<extra_0>\nStep 2: 2+2=4<extra_0>\nFinal answer: 4<extra_0>",
    "hard_labels": [0, 0, 0],  # All steps correct
    "correct": True
}
```

---

## Training Modes

### Mode 1: Vanilla PRM Training (`--vanilla`)

Standard supervised fine-tuning on step-level labels with optional trajectory-level loss.

**Loss Functions:**
- **Step-level Cross Entropy**: Per-step classification loss
- **Trajectory Loss** (`--traj_loss`): Aggregates step predictions
  - `prod`: Product of step probabilities
  - `min`: Minimum step probability (most restrictive)
  - `softmin`: Differentiable soft minimum
- **Contrastive Loss** (`--include_contrastive`): Pushes correct/incorrect steps apart

### Mode 2: Active PRM Training (default)

Uses k-weighted sampling of different step types for curriculum learning.

**Parameters:**
- `k1`, `k2`, `k3`: Weights for different step difficulty levels
- `frac_data`: Random sampling fraction when k values are 0

### Mode 3: Combined Training (`--combined`)

Jointly trains on step-level and trajectory-level data with separate losses.

---

## CLI Arguments Reference

### Required Arguments

| Argument | Description |
|----------|-------------|
| `--config_path` | Path to DeepSpeed config JSON |
| `--model_path` | Path to pretrained model directory |
| `--data_path` | Path to training dataset |
| `--output_path` | Directory to save trained model |

### Mode Selection

| Argument | Description |
|----------|-------------|
| `--vanilla` | Use vanilla PRM training |
| `--lightman` | Use Lightman sampling strategy |
| `--combined` | Use combined step+trajectory training |

### Data Control

| Argument | Default | Description |
|----------|---------|-------------|
| `--num_points` | -1 | Number of training examples (-1 = all) |
| `--resume_index` | 0 | Starting index in dataset |
| `--frac_data` | 0.0 | Fraction of data to use |
| `--k1` | 0.0 | Weight for k1 step type |
| `--k2` | 0.0 | Weight for k2 step type |
| `--k3` | 0.0 | Weight for k3 step type |

### Loss Configuration

| Argument | Default | Description |
|----------|---------|-------------|
| `--traj_loss` | False | Enable trajectory-level loss |
| `--agg` | "prod" | Aggregation: prod, min, softmin, min_prod |
| `--alpha` | 1.0 | Weight multiplier for aggregation loss |
| `--orm` | False | Train as Outcome Reward Model |
| `--temperature` | 1.0 | Temperature for softmin |
| `--binary` | False | Convert to binary labels |
| `--epochs` | 1 | Number of training epochs |

### Contrastive Learning

| Argument | Default | Description |
|----------|---------|-------------|
| `--include_contrastive` | False | Enable contrastive loss |
| `--contrastive_margin` | 0.1 | Margin for contrastive pairs |
| `--contrastive_lambda` | 1.0 | Weight for contrastive loss |
| `--balanced_batches` | False | Balance correct/incorrect in batches |

---

## Example Training Commands

### Basic Training (1.5B Model)

```bash
deepspeed offline_train.py \
    --config_path config/ds_config.json \
    --model_path <your_local_dir>/models/Qwen2.5-Math-1.5B-Prm-Three \
    --data_path <your_local_dir>/datasets/prm_training_data \
    --output_path <your_local_dir>/models/output_1.5b \
    --vanilla \
    --num_points 10000 \
    --epochs 1
```

### 7B Model with Trajectory Loss

```bash
TOKENIZERS_PARALLELISM=false deepspeed offline_train.py \
    --config_path config/7b_config.json \
    --model_path <your_local_dir>/models/Qwen2.5-Math-7B-Prm-Three \
    --data_path <your_local_dir>/datasets/openthoughts_rollouts_labelled \
    --output_path <your_local_dir>/models/7b_traj_loss \
    --vanilla \
    --traj_loss \
    --agg min \
    --alpha 1.0 \
    --epochs 1
```

### Training with Contrastive Loss

```bash
TOKENIZERS_PARALLELISM=false deepspeed offline_train.py \
    --config_path config/warmup_config.json \
    --model_path <your_local_dir>/models/Qwen2.5-Math-7B-Prm-Three \
    --data_path <your_local_dir>/datasets/prm_data \
    --output_path <your_local_dir>/models/7b_contrastive \
    --vanilla \
    --traj_loss \
    --agg min \
    --include_contrastive \
    --contrastive_margin 0.3 \
    --contrastive_lambda 0.5 \
    --balanced_batches \
    --epochs 2
```

### Full Training Script

For a complete training script example with all options, see [`scripts/trainer/tiny_train.sh`](scripts/trainer/tiny_train.sh).
