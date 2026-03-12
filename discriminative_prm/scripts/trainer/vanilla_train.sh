#!/bin/bash
#SBATCH --job-name=7b_train
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=4:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:8
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=16G
#SBATCH --output=7b_train.out
#SBATCH --error=7b_train.err

module load ninja
module load gcc/14.2.0
module load cuda/12.8.0
module load miniforge

conda activate discriminative_prm

data_output=<your_data_dir>/openthoughts_rollouts/labelled_qwen7b
output_dir=<your_model_dir>/traj_loss_7b/

<your_conda_env>/bin/deepspeed offline_train.py \
    --config_path <your_project_dir>/discriminative_prm/config/7b_config.json \
    --model_path  <your_model_dir>/Qwen2.5-Math-PRM-7B-Three \
    --data_path $data_output \
    --output_path $output_dir \
    --traj_path <your_data_dir>/openthoughts_rollouts/labelled_qwen7b \
    --k1 1.0 \
    --k2 1.0 \
    --k3 1.0 \
    --traj_loss \
    --combined \
    --vanilla


# <your_conda_env>/bin/python offline_selection.py \
#     trainer.prm_path=$output_dir \
#     data.train_dataset='<your_data_dir>/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=-1 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=0 \
#     data.is_eval=True