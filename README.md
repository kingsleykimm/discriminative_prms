# Active PRM

Note : On VLLM 0.11.0, in order to use the three-label PRM, you ned to change the num_labels under Qwen2ForProcessRewardModel to 3 under */python3.12/site-packages/vllm/model_executor/models/qwen2_rm.py, in your local vllm installation