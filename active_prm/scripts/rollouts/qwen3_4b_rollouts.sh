#!/bin/bash
#SBATCH --job-name=qwen3-4b-rollout-generation
#SBATCH -A cywlab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=25:30:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80gb
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24G
#SBATCH --output=qwen3_4b_rollouts.out
#SBATCH --error=qwen3_4b_rollouts.err
my_env=active_prm
pythonpath=/scratch/bjb3az/.conda/envs/active_prm/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_RPC_TIMEOUT=50000
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HYDRA_FULL_ERROR=1
nvidia-smi
module load cuda/12.4
module load gcc/14.2.0
module load miniforge
/scratch/bjb3az/.conda/envs/active_prm/bin/python -m active_prm.rollout \
    model=/scratch/bjb3az/active_prm/models/Qwen3-4B \
    question_dataset=/scratch/bjb3az/active_prm/dataset/OpenThoughts-114k-math/data \
    output_path=/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/qwen3_4b \
    tensor_model_parallel_size=4 \
    step_response_length=16384 \
    max_prompt_length=-1 \
    batch_size=2048 \
    swap_space=96 \
    max_num_seqs=256 \
    n=4 \
    max_num_batched_tokens=100000 \
    save_interval=1 \
    resume_ind=12 \

# remember to put a resume step as well 