#!/bin/bash


# module load ninja
# module load gcc/14.2.0
# module load cuda/12.8.0
# module load miniforge



# conda activate active_prm

# List of pickle files to evaluate
files=(
    "/u/bjb3az/active_prm/dataset/bestofn/Qwen2.5-Math-PRM-7B/aime_2024_rollouts_min.pkl"
    "/u/bjb3az/active_prm/dataset/bestofn/Qwen2.5-Math-PRM-7B/aime_2025_rollouts_min.pkl"
    "/u/bjb3az/active_prm/dataset/bestofn/Qwen2.5-Math-PRM-7B/aimo_rollouts_min.pkl"
    "/u/bjb3az/active_prm/dataset/bestofn/Qwen2.5-Math-PRM-7B/math_500_rollouts_min.pkl"
)

# Loop through each file and run evaluator.py
for file in "${files[@]}"; do
    python evaluator.py --file "$file" --sample
done