#!/bin/bash
#SBATCH --job-name=selection_full
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=2:45:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=30G
#SBATCH --output=selection_full.out
#SBATCH --error=selection_full.err

module load ninja
module load gcc/14.2.0
module load cuda/12.4.1
module load miniforge

conda activate active_prm
data_output=/scratch/bjb3az/active_prm/training_runs/lightman_selection_full.pkl
# output_dir=/scratch/bjb3az/active_prm/outputs/train_selector/large_selector/

/scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
    trainer.prm_path=/scratch/bjb3az/active_prm/models/vanilla_prm_full \
    data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
    data.number_points=-1 \
    trainer.active_prm.k1=1.0 \
    trainer.active_prm.k2=1.0 \
    trainer.active_prm.k3=1.0 \
    trainer.training_args.output_dir=$data_output \
    data.resume_index=0 \
    data.selection_type='lightman'