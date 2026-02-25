#!/bin/bash

# module load ninja
# module load gcc/14.2.0
# module load cuda/12.8.0
# module load miniforge

# conda activate active_prm

# List of pickle files to evaluate (containing raw probabilities from bon.py)
files=(
    "/localtmp/bestofn/vanilla_step_7b_three/aimo_rollouts.pkl"
    "/localtmp/bestofn/vanilla_step_7b_three/aime_2024_rollouts.pkl"
    "/localtmp/bestofn/vanilla_step_7b_three/aime_2025_rollouts.pkl"
    "/localtmp/bestofn/vanilla_step_7b_three/math_500_rollouts.pkl"
)

# Aggregation strategy: min, sum, sum_norm, softmin, orm, norm
SCORE_TYPE="softmin"
TEMPERATURE=0.1

# Loop through each file and run evaluator.py
for file in "${files[@]}"; do
    python evaluator.py --file "$file" --score-type "$SCORE_TYPE" --temperature "$TEMPERATURE" --sample --num-processes 4 
done