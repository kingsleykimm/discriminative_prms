#!/bin/bash
#SBATCH --job-name=active_prm
#SBATCH -A cywlab
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:30:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:4
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=24G
#SBATCH --output=active_prm.out
#SBATCH --error=active_prm.err

env_name=active_prm
python_path=/scratch/bjb3az/.conda/envs/active_prm/bin/python

module load cuda/12.4
module load gcc/13.3.0


export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HF_HOME="/scratch/bjb3az/.cache/datasets"
vllm_cpus=4
vllm_num_gpus=2
trainer_num_gpus=2
trainer_cpus=4
vllm_path=/scratch/bjb3az/.conda/envs/active_prm/bin/vllm
accelerate_path=/scratch/bjb3az/.conda/envs/active_prm/bin/accelerate

gpu_list=(${CUDA_VISIBLE_DEVICES//,/ })

# Split into two groups (first 2 GPUs for vllm, rest for other_task)
trainer_gpus=""
vllm_gpus=""
for ((i=0; i<trainer_num_gpus; i++)); do
    trainer_gpus+="${gpu_list[i]},"
done
trainer_gpus=${trainer_gpus%,}  # Remove trailing comma

for ((i=trainer_num_gpus; i<trainer_num_gpus+vllm_num_gpus; i++)); do
    vllm_gpus+="${gpu_list[i]},"
done
vllm_gpus=${vllm_gpus%,}  # Remove trailing comma


srun --overlap --gres=gpu:$vllm_num_gpus env CUDA_VISIBLE_DEVICES=$vllm_gpus $vllm_path serve --config active_prm/config/human_labeller_params.yaml

srun --overlap --gres=gpu:$trainer_num_gpus env CUDA_VISIBLE_DEVICES=$trainer_gpus \
    $accelerate_path launch --config_file active_prm/config/accelerate_config.yaml -m active_prm.main --\
    trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three \
    trainer.human_labeller.human_labeller_type='local' \
    data.train_dataset=/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/filtered_qwen7b 

# start up the vllm rollout engine on a separate two gpu cluster, we're using Qwen 32B
# CUDA_VISIBLE_DEVICES=0,1 /scratch/bjb3az/.conda/envs/active_prm/bin/trl vllm-serve --model /scratch/bjb3az/active_prm/models/Qwen3-8B --tensor_parallel_size 2 --gpu_memory_utilization 0.8 --max_model_len 16000
# start up the actual script