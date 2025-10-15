#!/bin/bash
#SBATCH --job-name=active_prm
#SBATCH -A cywlab
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:45:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:8
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=active_prm.out
#SBATCH --error=active_prm.err

printenv 
env_name=active_prm
python_path=/scratch/bjb3az/.conda/envs/active_prm/bin/python

module load cuda/12.4
module load gcc/13.3.0

conda activate $env_name
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HF_HOME="/scratch/bjb3az/.cache/datasets"
NODELIST=($(scontrol show hostnames $SLURM_JOB_NODELIST))

# Assign the first 4 nodes for training and the 5th node for vLLM
# TRAIN_NODES="${NODELIST[@]:0:4}"  # Nodes 0, 1, 2, 3 for training
TRAIN_NODES="${NODELIST[0]}"
VLLM_NODE="${NODELIST[1]}"  # Node 4 for vLLM
trl_path=/scratch/bjb3az/.conda/envs/active_prm/bin/trl/
accelerate_path=/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate
srun --nodes=1 --ntasks=1  --nodelist=$VLLM_NODE /scratch/bjb3az/.conda/envs/active_prm/bin/trl/ vllm-serve --model /scratch/bjb3az/active_prm/models/QwQ-32B \
        --tensor_parallel_size 8 \
        --max_model_len 20000 \ &

srun --nodes=1 --ntasks=1 --nodelist=$TRAIN_NODES $accelerate_path launch \
        --config_file active_prm/config/accelerate_config.yaml \
        --num_processes 8 \
        --num_machines 1 \
        --main_process_ip ${NODELIST[0]} \
        -m active_prm.main -- \
        trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three \
        trainer.human_labeller.human_labeller_type='local' \
        trainer.human_labeller.traj_response_length=16384 \
        trainer.human_labeller.host=$VLLM_NODE \
        data.train_dataset=/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/filtered_qwen7b 
        

wait

# good resources to look at for multi-node SLURM training + VLLM serve
# https://gist.github.com/pacman100/1cb1f17b2f1b3139a63b764263e70b25
# https://huggingface.co/docs/trl/main/en/grpo_trainer#grpo-at-scale-train-a-70b-model-on-multiple-nodes