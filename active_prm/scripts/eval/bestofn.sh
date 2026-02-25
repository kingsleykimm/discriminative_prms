#!/bin/bash
# module load ninja
# module load gcc/14.2.0
# module load cuda/12.8.0
# module load miniforge

nvidia-smi

dataset_paths=(

    # /scratch/bjb3az/active_prm/dataset/bestofn/numinamath_cot/processed.parquet
    /localtmp/bestofn/aimo_rollouts/processed.parquet
    /localtmp/bestofn/aime_2025_rollouts/processed.parquet
    /localtmp/bestofn/math_500_rollouts/processed.parquet
    /localtmp/bestofn/aime_2024_rollouts/processed.parquet
    # Add more dataset paths here as needed
    # /scratch/bjb3az/active_prm/dataset/bestofn/other_dataset/processed.parquet
)

model_paths=(
    "/localtmp/models/vanilla_step_7b_three/"
    # "/localtmp/models/vanilla_step_7b_geo_mean/"
    # "/localtmp/models/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "/localtmp/models/Qwen2.5-Math-PRM-1.5B-One_softmin/"
    # "/localtmp/models/vanilla_step_1.5b_three/"
    # "/localtmp/models/Qwen2.5-Math-PRM-1.5B-One_orm/"
    # "/localtmp/models/Qwen2.5-Math-PRM-1.5B-One_softmin_t1e-5/"
        # /scratch/bjb3az/active_prm/models/prod_loss_filtered
    # /scratch/bjb3az/active_prm/models/traj_loss
    # /scratch/bjb3az/active_prm/models/ours_full
    # /scratch/bjb3az/active_prm/models/lightman/_full
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/vanilla_prm_full
    # /scratch/bjb3az/active_prm/models/vanilla_30k
    # /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/mixed_loss_filtered
    # /scratch/bjb3az/active_prm/models/prod_loss_filtered
    # /scratch/bjb3az/active_prm/models/traj_loss_filtered
)

intermediate_save_base_paths=(
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-One_min_no_max_ml/"
    "/localtmp/bestofn/vanilla_step_7b_three/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-One_softmin/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Two_min/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Three_min/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Four_min/"
    # "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-One_prod/"
    # "/localtmp/bestofn/vanilla_step_1.5b/"
    # /localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-One_orm/
    # /u/bjb3az/active_prm/dataset/bestofn/traj_loss_7b_min_logit
    # /scratch/bjb3az/active_prm/dataset/bestofn/traj_loss
    # /scratch/bjb3az/active_prm/dataset/bestofn/ours_full
    # /scratch/bjb3az/active_prm/models/min_loss
    # /scratch/bjb3az/active_prm/models/vanilla_prm_full
    # /scratch/bjb3az/active_prm/dataset/bestofn/lightman_full
    # /scratch/bjb3az/active_prm/dataset/bestofn/min_loss
    # /scratch/bjb3az/active_prm/dataset/bestofn/vanilla_30k
    # /scratch/bjb3az/active_prm/dataset/bestofn/mixed_loss_filtered
    # /scratch/bjb3az/active_prm/dataset/bestofn/prod_loss_filtered
    # /scratch/bjb3az/active_prm/dataset/bestofn/traj_loss_filtered
)
# 
# conda activate active_prm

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
#     "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Two_min/aimo_rollouts.pkl"
#     "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Two_min/aime_2024_rollouts.pkl"
#     "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Two_min/aime_2025_rollouts.pkl"
#     "/localtmp/bestofn/Qwen2.5-Math-PRM-1.5B-Two_min/math_500_rollouts.pkl"
# )

# # Aggregation strategy: min, sum, sum_norm, softmin, orm, norm
# SCORE_TYPE="min"
# TEMPERATURE="0.5"

# # Loop through each file and run evaluator.py
# for file in "${files[@]}"; do
#     python evaluator.py --file "$file" --score-type "$SCORE_TYPE" --temperature "$TEMPERATURE" --sample --num-processes 16 --mp-start-method fork
# done