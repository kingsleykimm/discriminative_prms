

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY='f62403f47c9ed980fe4dcd7b898426121794ae40'
export HYDRA_FULL_ERROR=1

# question_dataset=/scratch/bjb3az/active_prm/dataset/OpenThoughts-114k-math/data
question_dataset=/localtmp/bestofn/minervamath
# output_path=/scratch/bjb3az/active_prm/openthoughts_rollouts/qwen7b_train.parquet
output_path=/localtmp/bestofn/minervamath_rollouts/qwen7b_train.parquet

python rollout.py \
    question_dataset=$question_dataset \
    output_path=$output_path\
    model=/localtmp/models/Qwen2.5-Math-7B-Instruct \
    max_num_batched_tokens=14000 \
    batch_size=2048 \
    tensor_model_parallel_size=2 \
    n=256 \
    max_prompt_length=1024 \
    split=test \
    save_interval=1 \

    