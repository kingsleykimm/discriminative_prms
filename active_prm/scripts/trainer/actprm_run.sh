#!/bin/bash
#SBATCH --job-name=actprm_test
#SBATCH -A cywlab
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:8
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=8G
#SBATCH --output=actprm_test.out
#SBATCH --error=actprm_test.err

module load cuda/12.4
module load gcc/14.2.0
module load miniforge
accelerate_path=/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate
conda activate active_prm

export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HF_HOME="/scratch/bjb3az/.cache/datasets"

GPUS_PER_NODE=8
batch_size=128
# so processes know who to talk to
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6000
NNODES=$SLURM_NNODES
NODE_RANK=$SLURM_PROCID 
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

# per_device_train_batch_size=$((batch_size / WORLD_SIZE))
per_device_train_batch_size=4

LAUNCHER="/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate launch \
    --multi_gpu \
    --num_machines $NNODES \
    --num_processes $WORLD_SIZE \
    --main_process_ip "$MASTER_ADDR" \
    --main_process_port $MASTER_PORT \
    --machine_rank \$SLURM_PROCID \
    --role \$SLURMD_NODENAME: \
    --rdzv_conf rdzv_backend=c10d \
    --mixed_precision fp16 \
    --max_restarts 0 \
    --tee 3 \
    "
CMD="\
    -m active_prm.main -- \
    trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-7B-Binary\
    trainer.human_labeller.human_labeller_type='testing_dummy' \
    trainer.training_args.per_device_train_batch_size=$per_device_train_batch_size \
    data.train_dataset=/scratch/bjb3az/active_prm/dataset/actprm_modified \
    
"
SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    "


srun $SRUN_ARGS --jobid $SLURM_JOB_ID bash -c "$LAUNCHER $CMD"