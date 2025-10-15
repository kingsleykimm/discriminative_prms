#!/bin/bash
#SBATCH --job-name=qwq-rollout-generation
#SBATCH -A cywlab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=16:00:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80gb
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=qwq32b_rollout.out
#SBATCH --error=qwq32b_rollout.err
my_env=active_prm
pythonpath=/scratch/bjb3az/.conda/envs/active_prm/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HYDRA_FULL_ERROR=1
nvidia-smi
module load cuda/12.4
module load gcc/13.3.0

/scratch/bjb3az/.conda/envs/active_prm/bin/python -m active_prm.rollout \
    model=/scratch/bjb3az/active_prm/models/QwQ-32B \
    question_dataset=/scratch/bjb3az/active_prm/dataset/OpenThoughts-114k-math/data \
    output_path=/scratch/bjb3az/active_prm/dataset/openthoughts_qwq/train.parquet \
    tensor_model_parallel_size=4 \
    step_response_length=16384 \
    max_prompt_length=1024 \
    max_chunk_tokens=512 \
    batch_size=64 \
    max_num_batched_tokens=20000 \
    n=32 \
    