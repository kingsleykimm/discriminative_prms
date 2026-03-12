

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_API_KEY=${WANDB_API_KEY}
export HYDRA_FULL_ERROR=1

# question_dataset=<your_data_dir>/OpenThoughts-114k-math/data
question_dataset=<your_data_dir>/minervamath
# output_path=<your_project_dir>/openthoughts_rollouts/qwen7b_train.parquet
output_path=<your_data_dir>/minervamath_rollouts/qwen7b_train.parquet

python rollout.py \
    question_dataset=$question_dataset \
    output_path=$output_path\
    model=<your_model_dir>/Qwen2.5-Math-7B-Instruct \
    max_num_batched_tokens=14000 \
    batch_size=2048 \
    tensor_model_parallel_size=2 \
    n=256 \
    max_prompt_length=1024 \
    split=test \
    save_interval=1 \

    