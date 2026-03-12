#!/bin/bash
#SBATCH --job-name=prm_bench
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=1:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=24G
#SBATCH --output=scratch_output/prm_bench_min_loss.out
#SBATCH --error=scratch_output/prm_bench_min_loss.err

module load ninja
module load gcc/14.2.0
module load cuda/12.4.1
module load miniforge

conda activate discriminative_prm

<your_conda_env>/bin/accelerate launch --mixed_precision bf16 \
-m mr_eval \
--model discriminative_prm_min \
--model_args pretrained=<your_model_dir>/min_loss \
--task_name prmtest_classified \
--verbosity INFO \
--output_path ./scripts/logs/prmtest_classified/min_loss.jsonl

