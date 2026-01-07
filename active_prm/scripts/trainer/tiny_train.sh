

# conda activate active_prm
# data_output=/scratch/bjb3az/active_prm/training_runs/6_gpu_test.pkl
# data_output=/scratch/bjb3az/active_prm/training_runs/lightman_selection_full.pkl
# data_path=/scratch/bjb3az/active_prm/training_runs/ours_full.pkl
data_output=/u/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b_filtered
output_dir=/scratch/bjb3az/active_prm/models/orm/

# /scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
#     trainer.prm_path=/scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three_Selector \
#     trainer.active_prm.k1=1.0 \
#     trainer.active_prm.k2=1.0 \
#     trainer.active_prm.k3=1.0 \
#     data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=30000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=10000
# /scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py \
#     --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json \
#     --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three \
#     --data_path /scratch/bjb3az/active_prm/training_runs/offline_prm_data_test.pkl \
#     --output_path /scratch/bjb3az/active_prm/outputs/train_selector/k3_trunc/ 
# /scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three --data_path /scratch/bjb3az/active_prm/training_runs/offline_prm_data_30k_new.pkl --output_path /scratch/bjb3az/active_prm/outputs/train_selector/vanilla_prm/ --num_points 30000 --vanilla
# module load cuda/12.8.0
TOKENIZERS_PARALLELISM=false deepspeed offline_train.py  \
    --config_path /u/bjb3az/active_prm/active_prm/config/warmup_config.json \
    --model_path /localtmp/models/Qwen2.5-Math-7B-Prm-Three/\
    --data_path /u/bjb3az/active_prm/dataset/openthoughts_rollouts_labelled_qwen7b_unified \
    --output_path /localtmp/models/min_loss_7b_lr_5e-7_pos_0.35_three_contrastive_mrg_0.3_lmb_0.3/    \
    --traj_path /u/bjb3az/active_prm/dataset/openthoughts_rollouts_labelled_qwen7b_unified \
    --num_points -1 \
    --k1 1.0 \
    --k2 1.0 \
    --k3 1.0 \
    --vanilla \
    --agg min \
    --temperature 1e-5 \
    --traj_loss \
    --epochs 1 \
    --include_contrastive \
    --contrastive_margin 0.3 \
    --contrastive_lambda 0.3 

# module load cuda/12.4.1

# /scratch/bjb3az/.conda/envs/active_prm/bin/python offline_selection.py \
#     trainer.prm_path=$output_dir \
#     data.train_dataset='/scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b' \
#     data.number_points=1000 \
#     trainer.training_args.output_dir=$data_output \
#     data.resume_index=0 \
#     data.is_eval=True