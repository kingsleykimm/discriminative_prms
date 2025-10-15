#!/bin/bash
#SBATCH --job-name=bestofn_mixed_loss_traj_weighted_sum_norm_1.2
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=18:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=24G
#SBATCH --output=scratch_output/bestofn_mixed_loss_traj_weighted_sum_norm.out
#SBATCH --error=scratch_output/bestofn_mixed_loss_traj_weighted_sum_norm.err
#SBATCH --exclude=udc-an37-13

module load ninja
module load gcc/14.2.0
module load cuda/12.8.0
module load miniforge

nvidia-smi

dataset_paths=(

    # /scratch/bjb3az/active_prm/dataset/bestofn/numinamath_cot/processed.parquet
    /scratch/bjb3az/active_prm/dataset/bestofn/aimo_rollouts_1024/processed.parquet
    /scratch/bjb3az/active_prm/dataset/bestofn/aime_2025_rollouts/processed.parquet
    /scratch/bjb3az/active_prm/dataset/bestofn/math_500_rollouts/processed.parquet
    /scratch/bjb3az/active_prm/dataset/bestofn/aime_2024_rollouts_1024/processed.parquet
    # Add more dataset paths here as needed
    # /scratch/bjb3az/active_prm/dataset/bestofn/other_dataset/processed.parquet
)

model_paths=(
    /scratch/bjb3az/active_prm/models/mixed_loss_traj_weighted_1.2
    # /scratch/bjb3az/active_prm/models/prod_loss_filtered
    # /scratch/bjb3az/active_prm/models/traj_loss
    # /scratch/bjb3az/active_prm/models/ours_full
    # /scratch/bjb3az/active_prm/models/lightman_full
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/vanilla_prm_full
    # /scratch/bjb3az/active_prm/models/vanilla_30k
    # /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/mixed_loss_filtered
    # /scratch/bjb3az/active_prm/models/prod_loss_filtered
    # /scratch/bjb3az/active_prm/models/traj_loss_filtered
)

intermediate_save_base_paths=(
    # /scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss
    /scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_traj_weighted_1.2
    # /scratch/bjb3az/active_prm/dataset/bestofn/traj_loss
    # /scratch/bjb3az/active_prm/dataset/bestofn/ours_full
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/vanilla_prm_full
    # /scratch/bjb3az/active_prm/dataset/bestofn/lightman_full
    # /scratch/bjb3az/active_prm/dataset/bestofn/min_loss
    # /scratch/bjb3az/active_prm/dataset/bestofn/vanilla_30k
    # /scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_filtered
    # /scratch/bjb3az/active_prm/dataset/bestofn/prod_loss_filtered
    # /scratch/bjb3az/active_prm/dataset/bestofn/traj_loss_filtered
)
# 
conda activate active_prm

for dataset_path in "${dataset_paths[@]}"; do
    # Extract dataset name for the intermediate save path
    dataset_name=$(basename "$(dirname "$dataset_path")")
    
    for i in "${!model_paths[@]}"; do
        intermediate_save_path="${intermediate_save_base_paths[$i]}/${dataset_name}_sum_norm.pkl"
        /scratch/bjb3az/.conda/envs/active_prm/bin/python bestofn.py --parquet_file "$dataset_path" --model_path "${model_paths[$i]}" --batch_size 64 --intermediate_save_path "$intermediate_save_path" --score_type "sum_norm"
    done
done