#!/bin/bash
# module load ninja
# module load gcc/14.2.0
# module load cuda/12.8.0
# module load miniforge

nvidia-smi

dataset_paths=(

    # <your_data_dir>/bestofn/numinamath_cot/processed.parquet
    <your_data_dir>/aimo_rollouts/processed.parquet
    <your_data_dir>/aime_2025_rollouts/processed.parquet
    <your_data_dir>/math_500_rollouts/processed.parquet
    <your_data_dir>/aime_2024_rollouts/processed.parquet
    # Add more dataset paths here as needed
    # <your_data_dir>/bestofn/other_dataset/processed.parquet
)

model_paths=(
    "<your_model_dir>/vanilla_step_7b_three/"
    # "<your_model_dir>/vanilla_step_7b_geo_mean/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One_softmin/"
    # "<your_model_dir>/vanilla_step_1.5b_three/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One_orm/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One_softmin_t1e-5/"
        # <your_model_dir>/prod_loss_filtered
    # <your_model_dir>/traj_loss
    # <your_model_dir>/ours_full
    # <your_model_dir>/lightman/_full
    # <your_model_dir>/min_loss
    # <your_model_dir>/vanilla_prm_full
    # <your_model_dir>/vanilla_30k
    # <your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three
    # <your_model_dir>/min_loss
    # <your_model_dir>/mixed_loss_filtered
    # <your_model_dir>/prod_loss_filtered
    # <your_model_dir>/traj_loss_filtered
)

intermediate_save_base_paths=(
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-One_min_no_max_ml/"
    "<your_data_dir>/vanilla_step_7b_three/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-One_softmin/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Two_min/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Four_min/"
    # "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-One_prod/"
    # "<your_data_dir>/vanilla_step_1.5b/"
    # <your_data_dir>/Qwen2.5-Math-PRM-1.5B-One_orm/
    # <your_data_dir>/bestofn/traj_loss_7b_min_logit
    # <your_data_dir>/bestofn/traj_loss
    # <your_data_dir>/bestofn/ours_full
    # <your_model_dir>/min_loss
    # <your_model_dir>/vanilla_prm_full
    # <your_data_dir>/bestofn/lightman_full
    # <your_data_dir>/bestofn/min_loss
    # <your_data_dir>/bestofn/vanilla_30k
    # <your_data_dir>/bestofn/mixed_loss_filtered
    # <your_data_dir>/bestofn/prod_loss_filtered
    # <your_data_dir>/bestofn/traj_loss_filtered
)
# 
# conda activate discriminative_prm

for dataset_path in "${dataset_paths[@]}"; do
    # Extract dataset name for the intermediate save path
    dataset_name=$(basename "$(dirname "$dataset_path")")

    for i in "${!model_paths[@]}"; do
        intermediate_save_path="${intermediate_save_base_paths[$i]}/${dataset_name}.pkl"
        # bon.py now saves raw probabilities; aggregation (score-type) is done in evaluator.py
        accelerate launch -m bestofn --parquet-file "$dataset_path" --model-path "${model_paths[$i]}" --batch-size 16 --intermediate-save-path "$intermediate_save_path"
        #  bestofn.py --parquet-file "$dataset_path" --model-path "${model_paths[$i]}" --batch-size 32 --intermediate-save-path "$intermediate_save_path"
    done
done

# # Example files to evaluate (update paths as needed)
# files=(
#     "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Two_min/aimo_rollouts.pkl"
#     "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Two_min/aime_2024_rollouts.pkl"
#     "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Two_min/aime_2025_rollouts.pkl"
#     "<your_data_dir>/Qwen2.5-Math-PRM-1.5B-Two_min/math_500_rollouts.pkl"
# )

# # Aggregation strategy: min, sum, sum_norm, softmin, orm, norm
# SCORE_TYPE="min"
# TEMPERATURE="0.5"

# # Loop through each file and run evaluator.py
# for file in "${files[@]}"; do
#     python evaluator.py --file "$file" --score-type "$SCORE_TYPE" --temperature "$TEMPERATURE" --sample --num-processes 16 --mp-start-method fork
# done