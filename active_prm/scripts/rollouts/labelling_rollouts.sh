#!/bin/bash
#SBATCH --job-name=qwq-rollout-generation
#SBATCH -A cywlab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80gb
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=24G
#SBATCH --output=verifier_rollout_86.out
#SBATCH --error=verifier_rollout_86.err

nvidia-smi
module load cuda/12.4
module load gcc/14.2.0
module load miniforge

is_traj=false
if [ "$is_traj" = true ]; then
    output_name="traj_verification"
else
    output_name="step_verification"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_RPC_TIMEOUT=50000

output_path="/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/${output_name}.parquet";

/scratch/bjb3az/.conda/envs/active_prm/bin/python -m active_prm.rollout \
    verifier=True \
    is_traj=$is_traj \
    model=/scratch/bjb3az/active_prm/models/QwQ-32B \
    question_dataset=/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/filtered_qwen7b \
    output_path=/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/filtered_qwen7b \
    tensor_model_parallel_size=4 \
    max_num_seqs=512 \
    reasoning_parser=qwen3 \
    max_prompt_length=20000 \
    step_response_length=16384 \
    max_num_batched_tokens=100000 \
    reasoning_parser=qwen3 \
    batch_size=2048 \
    distributed_executor_backend=mp \
    save_interval=1 \
    swap_space=24\
    resume_ind=[63] \
    n=4 \

# some notes about labelling here:
# QwQ-32B response length should be around 16384 for complete responses - also the default sampling params inside the config file are the recommended ones and should not be changed
# If you are going to perform runs, keep the batch size the same as the ones already in the pkl directory, and make sure to change the resume_ind to pick up the rollouts where there
# is a gap in the indices of the pickled files. We want to ensure the same batch_size for every run for tracking purposes. We can also have a spreadsheet that tracks this.
