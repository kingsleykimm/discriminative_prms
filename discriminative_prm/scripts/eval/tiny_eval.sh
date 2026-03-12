model_paths=(
    # <your_model_dir>/min_loss_1.5B/ 
    "<your_model_dir>/vanilla_step_7b/"
    # "<your_model_dir>/vanilla_step_1.5b_three/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-One_softmin/"
    # "<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Five_min/"
)

# # Iterate through each model path
for model_path in "${model_paths[@]}"; do
    # python processbench.py prm_vllm --reward_model_path "$model_path" --logits_path <your_project_dir>/logits/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3_logits.pkl
    python processbench.py prm --reward_model_path "$model_path" 
done 
