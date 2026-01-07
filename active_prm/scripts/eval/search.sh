#!/bin/bash

# module load ninja
# module load gcc/14.2.0
# module load cuda/12.8.0
# module load miniforge

# conda activate active_prm

# List of pickle files to evaluate (containing raw probabilities from bon.py)
files=(
    "/localtmp/bestofn/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3/aimo_rollouts.pkl"
    "/localtmp/bestofn/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3/aime_2024_rollouts.pkl"
    "/localtmp/bestofn/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3/aime_2025_rollouts.pkl"
    "/localtmp/bestofn/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3/math_500_rollouts.pkl"
)

# Aggregation strategy: min, sum, sum_norm, softmin, orm, norm
SCORE_TYPE="min"
TEMPERATURE="0.5"

# Loop through each file and run evaluator.py
for file in "${files[@]}"; do
    python evaluator.py --file "$file" --score-type "$SCORE_TYPE" --temperature "$TEMPERATURE" --sample --num-processes 32 --mp-start-method fork
done