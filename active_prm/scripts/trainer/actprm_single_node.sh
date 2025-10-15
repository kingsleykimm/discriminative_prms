#!/bin/bash
#SBATCH --job-name=prm_normal
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=36:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:8
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --output=actprm_single.out
#SBATCH --error=actprm_single.err




module load cuda/12.4
module load gcc/14.2.0
module load miniforge
accelerate_path=/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate

export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HF_HOME="/scratch/bjb3az/.cache/datasets"
export GPUS_PER_NODE=8

export LAUNCHER="/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate launch --config_file active_prm/config/accelerate_config.yaml \
    --num_processes $((SLURM_NNODES * GPUS_PER_NODE)) \
    --num_machines $SLURM_NNODES \
    --mixed_precision fp16 \
    -m active_prm.main -- \
    "
export SCRIPT_ARGS="
        trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Binary \
        trainer.human_labeller.human_labeller_type='testing_dummy' \
        trainer.training_args.num_train_epochs=3 \
        trainer.is_active=False \
        trainer.active_prm.k1=0.8 \
        trainer.active_prm.k2=0.7 \
        trainer.active_prm.k3=0.2 \
        data.train_dataset=/scratch/bjb3az/active_prm/dataset/actprm_modified \
"       
export CMD="$LAUNCHER $SCRIPT_ARGS"


srun $CMD