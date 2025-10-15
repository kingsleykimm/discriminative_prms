#!/bin/bash
#SBATCH --job-name=eval_tiny_full
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=1:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=24G
#SBATCH --output=eval_tiny_full.out
#SBATCH --error=eval_tiny_full.err

module load ninja
module load gcc/14.2.0
module load cuda/12.4.1
module load miniforge

conda activate active_prm
# data_output=/scratch/bjb3az/active_prm/training_runs/tiny_train_selection_k1k2k.pkl
# output_dir=/scratch/bjb3az/active_prm/models/k1k2k3_0.2
output_dir=/scratch/bjb3az/active_prm/models/random_sampling

module load cuda/12.4.1

# model_paths=(
#     /scratch/bjb3az/active_prm/models/vanilla_train_binary
# )

# for model_path in "${model_paths[@]}"; do
#     /scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
#         trainer.prm_path=$model_path \
#         data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
#         data.number_points=-1 \
#         data.resume_index=0 \
#         data.selection_type='eval'
# done

# Define a list of possible model paths
model_paths=(
    # /scratch/bjb3az/active_prm/models/lightman_30k
    # /scratch/bjb3az/active_prm/models/lightman_70k
    # /scratch/bjb3az/active_prm/models/lightman_110k
    /scratch/bjb3az/active_prm/models/mixed_loss
    # /scratch/bjb3az/active_prm/models/ours_full
    # /scratch/bjb3az/active_prm/models/random_sampling_full
    # /scratch/bjb3az/active_prm/models/vanilla_train_binary
)

# # Iterate through each model path
for model_path in "${model_paths[@]}"; do
    /scratch/bjb3az/.conda/envs/active_prm/bin/python processbench.py prm --reward_model_path "$model_path" --rating_threshold=0.3,0.35,0.4
done 
