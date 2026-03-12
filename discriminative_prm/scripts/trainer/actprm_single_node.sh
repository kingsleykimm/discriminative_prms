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
accelerate_path=<your_conda_env>/bin/accelerate

export WANDB_API_KEY=${WANDB_API_KEY}
export HF_HOME="${HF_HOME}"
export GPUS_PER_NODE=8

export LAUNCHER="<your_conda_env>/bin/accelerate launch --config_file discriminative_prm/config/accelerate_config.yaml \
    --num_processes $((SLURM_NNODES * GPUS_PER_NODE)) \
    --num_machines $SLURM_NNODES \
    --mixed_precision fp16 \
    -m discriminative_prm.main -- \
    "
export SCRIPT_ARGS="
        trainer.prm_path=<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Binary \
        trainer.human_labeller.human_labeller_type='testing_dummy' \
        trainer.training_args.num_train_epochs=3 \
        trainer.is_active=False \
        trainer.discriminative_prm.k1=0.8 \
        trainer.discriminative_prm.k2=0.7 \
        trainer.discriminative_prm.k3=0.2 \
        data.train_dataset=<your_data_dir>/actprm_modified \
"       
export CMD="$LAUNCHER $SCRIPT_ARGS"


srun $CMD