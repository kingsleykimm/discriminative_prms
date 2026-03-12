

# conda activate discriminative_prm
# data_output=<your_project_dir>/training_runs/6_gpu_test.pkl
# data_output=<your_project_dir>/training_runs/lightman_selection_full.pkl
# data_path=<your_project_dir>/training_runs/ours_full.pkl

# Define arrays of model names and config files
model_names=(
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One"
    "<your_model_dir>/Qwen2.5-Math-7B-PRM-Single/"
    # Add more model paths here
    # "<your_model_dir>/another_model/"
)

config_files=(
    "discriminative_prm/config/7b_config.json"
    # Add more config paths here (should match model_names length)
    # "discriminative_prm/config/another_config.json"
)

output_paths=(
# "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One_geo_mean/"
"<your_model_dir>/Qwen2.5-Math-7B-PRM-One_Orm/"
    # Add more output paths here (should match model_names length)
    # "<your_model_dir>/another_output/"
)

aggregations=(
    # "prod"
    "min_prod"
    # Add more aggregation methods here (should match model_names length)
    # Options: "min", "prod", "mean", etc.
)



# Iterate through models and configs
for i in "${!model_names[@]}"; do
    model_path="${model_names[$i]}"
    config_path="${config_files[$i]}"
    output_path="${output_paths[$i]}"
    agg="${aggregations[$i]}"
    
    echo "Training model $((i+1))/${#model_names[@]}: $model_path"
    echo "Using config: $config_path"
    echo "Output path: $output_path"
    echo "Aggregation: $agg"
    
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false deepspeed offline_train.py  \
        --config_path "$config_path" \
        --model_path "$model_path" \
        --data_path <your_data_dir>/openthoughts_rollouts_labelled_qwen7b_filtered/ \
        --output_path "$output_path" \
        --traj_path <your_data_dir>/openthoughts_rollouts_labelled_qwen7b_filtered/  \
        --num_points -1 \
        --k1 1.0 \
        --k2 1.0 \
        --k3 1.0 \
        --traj_loss \
        --vanilla \
        --agg "$agg" \
        --temperature 0.1 \
        --epochs 1 \
        --orm
    
    echo "Completed training for model $((i+1))/${#model_names[@]}"
    echo "----------------------------------------"
done

# <your_conda_env>/bin/python offline_selection.py \
#     trainer.prm_path=<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three_Selector \
#     trainer.discriminative_prm.k1=1.0 \
#     trainer.discriminative_prm.k2=1.0 \
#     trainer.discriminative_prm.k3=1.0 \
#     data.train_dataset='<your_data_dir>/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=30000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=10000
# <your_conda_env>/bin/deepspeed offline_train.py \
#     --config_path <your_project_dir>/discriminative_prm/config/ds_config.json \
#     --model_path <your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three \
#     --data_path <your_project_dir>/training_runs/offline_prm_data_test.pkl \
#     --output_path <your_project_dir>/outputs/train_selector/k3_trunc/ 
# <your_conda_env>/bin/deepspeed offline_train.py --config_path <your_project_dir>/discriminative_prm/config/ds_config.json --model_path <your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three --data_path <your_project_dir>/training_runs/offline_prm_data_30k_new.pkl --output_path <your_project_dir>/outputs/train_selector/vanilla_prm/ --num_points 30000 --vanilla
# module load cuda/12.8.0

# module load cuda/12.4.1

# <your_conda_env>/bin/python offline_selection.py \
#     trainer.prm_path=$output_dir \
#     data.train_dataset='<your_data_dir>/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=1000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=0 \
#     data.is_eval=True