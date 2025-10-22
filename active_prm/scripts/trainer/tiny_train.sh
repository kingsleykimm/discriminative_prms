#!/bin/bash
#SBATCH --job-name=tiny_train
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:4
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=16G
#SBATCH --output=scratch_output/orm.out
#SBATCH --error=scratch_output/orm.err

module load gcc/11.4.0
module load ninja
module load cuda/12.8.1
module load miniforge

conda activate active_prm
# data_output=/scratch/bjb3az/active_prm/training_runs/6_gpu_test.pkl
# data_output=/scratch/bjb3az/active_prm/training_runs/lightman_selection_full.pkl
# data_path=/scratch/bjb3az/active_prm/training_runs/ours_full.pkl
data_output=/u/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b_filtered
output_dir=/scratch/bjb3az/active_prm/models/orm/

# /scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
#     trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three_Selector \
#     trainer.active_prm.k1=1.0 \
#     trainer.active_prm.k2=1.0 \
#     trainer.active_prm.k3=1.0 \
#     data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=30000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=10000
# /scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py \
#     --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json \
#     --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three \
#     --data_path /scratch/bjb3az/active_prm/training_runs/offline_prm_data_test.pkl \
#     --output_path /scratch/bjb3az/active_prm/outputs/train_selector/k3_trunc/ 
# /scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three --data_path /scratch/bjb3az/active_prm/training_runs/offline_prm_data_30k_new.pkl --output_path /scratch/bjb3az/active_prm/outputs/train_selector/vanilla_prm/ --num_points 30000 --vanilla
module load cuda/12.8.0
/scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py  \
    --config_path /u/bjb3az/active_prm/active_prm/config/ds_config.json \
    --model_path /u/bjb3az/active_prm/models/Qwen2.5-Math-7B-Prm-Three \
    --data_path /u/bjb3az/active_prm/dataset/openthoughts_rollouts_labelled_qwen7b_filtered \
    --output_path /u/bjb3az/active_prm/models/traj_loss_7b \
    --traj_path /u/bjb3az/active_prm/dataset/openthoughts_rollouts_labelled_qwen7b_filtered \
    --num_points -1 \
    --k1 1.0 \
    --k2 1.0 \
    --k3 1.0 \
    --vanilla \
    --agg min \
    --traj_loss 

# module load cuda/12.4.1

# /scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
#     trainer.prm_path=$output_dir \
#     data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=1000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=0 \
#     data.is_eval=True