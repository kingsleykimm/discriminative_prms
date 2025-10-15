#!/bin/bash
#SBATCH --job-name=mixed_loss_traj_weighted_1.5_search_norm
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=0:45:00
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4G
#SBATCH --partition=standard
#SBATCH --output=scratch_output/mixed_loss_traj_weighted_1.5_search_norm.out
#SBATCH --error=scratch_output/mixed_loss_traj_weighted_1.5_search_norm.err
#SBATCH --exclude=udc-an37-13

module load ninja
module load gcc/14.2.0
module load cuda/12.8.0
module load miniforge



conda activate active_prm

# List of pickle files to evaluate
files=(
    "/scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_traj_weighted_1.5/aime_2024_rollouts_1024_sum_norm.pkl"
    "/scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_traj_weighted_1.5/aime_2025_rollouts_sum_norm.pkl"
    "/scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_traj_weighted_1.5/aimo_rollouts_1024_sum_norm.pkl"
    "/scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_traj_weighted_1.5/math_500_rollouts_sum_norm.pkl"
)

# Loop through each file and run evaluator.py
for file in "${files[@]}"; do
    /scratch/bjb3az/.conda/envs/active_prm/bin/python evaluator.py --file "$file"
done