model_paths=(
    /localtmp/models/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3
)

# # Iterate through each model path
for model_path in "${model_paths[@]}"; do
    # python processbench.py prm_vllm --reward_model_path "$model_path" --logits_path /u/bjb3az/active_prm/logits/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3_logits.pkl
    python processbench.py prm --reward_model_path "$model_path" 
done 
