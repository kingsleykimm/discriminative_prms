#!/bin/bash
#SBATCH --job-name=rollout-generation
#SBATCH -A cywlab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80gb
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=10G
#SBATCH --output=rollout_numinamath_cot.out
#SBATCH --error=rollout_numinamath_cot.err
my_env=active_prm
pythonpath=/scratch/bjb3az/.conda/envs/active_prm/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HYDRA_FULL_ERROR=1
nvidia-smi
module load gcc/14.2.0
module load cuda/12.4.1
# question_dataset=/scratch/bjb3az/active_prm/dataset/OpenThoughts-114k-math/data
question_dataset=/scratch/bjb3az/active_prm/dataset/NuminaMath-CoT
# output_path=/scratch/bjb3az/active_prm/openthoughts_rollouts/qwen7b_train.parquet
output_path=/scratch/bjb3az/active_prm/dataset/bestofn/numinamath_cot

/scratch/bjb3az/.conda/envs/active_prm/bin/python rollout.py \
    question_dataset=$question_dataset \
    output_path=$output_path\
    model=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-7B-Instruct \
    max_num_batched_tokens=14000 \
    batch_size=16 \
    tensor_model_parallel_size=2 \
    n=1024 \
    max_prompt_length=1024 \
    split=test \
    save_interval=1 \

    