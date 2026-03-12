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
my_env=discriminative_prm
pythonpath=<your_conda_env>/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY=${WANDB_API_KEY}
export HYDRA_FULL_ERROR=1
nvidia-smi
module load cuda/12.4
module load gcc/13.3.0

<your_conda_env>/bin/python -m discriminative_prm.rollout \
    model=<your_model_dir>/QwQ-32B \
    question_dataset=<your_data_dir>/OpenThoughts-114k-math/data \
    output_path=<your_data_dir>/openthoughts_qwq/train.parquet \
    tensor_model_parallel_size=4 \
    step_response_length=16384 \
    max_prompt_length=1024 \
    max_chunk_tokens=512 \
    batch_size=64 \
    max_num_batched_tokens=20000 \
    n=32 \
    