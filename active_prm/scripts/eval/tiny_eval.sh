model_paths=(
    /localtmp/models/min_loss_7b_lr_5e-7_data_unified_auxillary_loss/
)

# # Iterate through each model path
for model_path in "${model_paths[@]}"; do
    # python processbench.py prm_vllm --reward_model_path "$model_path" --logits_path /u/bjb3az/active_prm/dataset/logits/pb_logits_min_loss_lr_5e-7_data_unified_auxillary_loss.pkl
    python processbench.py prm --reward_model_path "$model_path" 
done 
