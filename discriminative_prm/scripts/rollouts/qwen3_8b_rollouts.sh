#!/bin/bash
#SBATCH --job-name=qwen3-8b-rollout-generation
#SBATCH -A cywlab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80gb
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=qwen3_8b_rollouts.out
#SBATCH --error=qwen3_8b_rollouts.err
my_env=discriminative_prm
pythonpath=<your_conda_env>/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_RPC_TIMEOUT=50000
export WANDB_API_KEY=${WANDB_API_KEY}
export HYDRA_FULL_ERROR=1
nvidia-smi
module load cuda/12.4
module load gcc/13.3.0

<your_conda_env>/bin/python -m discriminative_prm.rollout \
    model=<your_model_dir>/Qwen3-8B \
    question_dataset=<your_data_dir>/OpenThoughts-114k-math/data \
    output_path=<your_data_dir>/openthoughts_qwen3_8b/train.parquet \
    tensor_model_parallel_size=8 \
    step_response_length=16384 \
    max_prompt_length=1024 \
    batch_size=1024 \
    max_num_seqs=256 \
    n=4 \
    max_num_batched_tokens=20000 \
    save_interval=10 \

# remember to put a resume step as well 