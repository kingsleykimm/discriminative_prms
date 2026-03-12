models=(
implicitprm-1.5B-checkpoints-final
)
thresholds=(0.4 0.45 0.5 0.55 0.6 0.65)

# Loop through each model
for model in "${models[@]}"; do
    echo "Running evaluation for model: $model"
    
    # Loop through each threshold
    for threshold in "${thresholds[@]}"; do
        echo "Running evaluation with threshold: $threshold"
        
        accelerate launch  \
        -m mr_eval \
        --model implicit_prm \
        --model_args pretrained=/localtmp/models/${model}/,ref_pretrained=/localtmp/models/Qwen2.5-Math-1.5B-Instruct/,reward_coef=0.001,validity_threshold=$threshold\
        --task_name prmtest_classified \
        --verbosity INFO \
        --output_path ./logs/${model}_threshold_${threshold}.jsonl
        
        python vis_res.py --file_path ./logs/${model}_threshold_${threshold}.jsonl > ./logs/${model}_threshold_${threshold}_results.txt
    done
done