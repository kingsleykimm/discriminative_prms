# main.py
import os
import argparse

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer, Trainer, TrainingArguments
from datasets import load_dataset
import torch
import torch.distributed as dist

from trainer import ActivePRMTrainer
from dataset import PRMCollator
from utils import prm_loss_func
from prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel
from prm_modelling.modeling_qwen3_rm import Qwen3ForProcessRewardModel
# Code from https://github.com/huggingface/transformers/blob/66291778dd7cea6622219257bf890b20835a6de9/examples/training/distributed_training.py
LOCAL_RANK = int(os.environ["LOCAL_RANK"])
WORLD_SIZE = int(os.environ["WORLD_SIZE"])
WORLD_RANK = int(os.environ["RANK"])

# LOCAL_RANK = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
# WORLD_SIZE = int(os.environ["OMPI_COMM_WORLD_SIZE"])
# WORLD_RANK = int(os.environ["OMPI_COMM_WORLD_RANK"])


def init_distributed_env():
    """Initializes distributed environment for DeepSpeed."""
    if not dist.is_available() or not torch.cuda.is_available():
        raise RuntimeError("Requires distributed and CUDA support.")

    # DeepSpeed works with the default process group
    dist.init_process_group(backend='nccl')

    global_rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    print(
        f"Initialized Rank {global_rank}/{world_size} (Local Rank {local_rank}) "
        f"on Device {device}. DeepSpeed will manage TP groups."
    )

    return global_rank, world_size, device

def cleanup_distributed():
    """Cleans up the distributed environment."""
    dist.destroy_process_group()
    print("Cleaned up distributed process group.")


@hydra.main(config_path="config", config_name="base")
def main(cfg: DictConfig) -> None:
    # Print the configuration to verify it's loaded correctly
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.resolve(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.trainer.prm_path)
    train_dataset = load_dataset(cfg.data.train_dataset)['train']
    prm_collator = PRMCollator(tokenizer, label_type=cfg.data.label_type, max_length=cfg.data.max_prompt_length)
    # eval_dataset = load_dataset("parquet", cfg.data.eval_dataset)

    if not cfg.trainer.is_active:
        model = None
        if 'qwen2' in cfg.prm_path.lower():
            model = Qwen2ForProcessRewardModel.from_pretrained(cfg.prm_path)
        elif 'qwen3' in cfg.prm_path.lower():
            model = Qwen3ForProcessRewardModel.from_pretrained(cfg.prm_path)
        training_args_dict = OmegaConf.to_container(cfg.training_args, resolve=True)
        training_args = TrainingArguments(**training_args_dict)
        trainer = Trainer(
            model=model,
            processing_class=tokenizer,
            training_args=training_args,
            data_collator=prm_collator,
            train_dataset=train_dataset,
        )
    else:
        trainer = ActivePRMTrainer(
            config=cfg.trainer,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            data_collator=prm_collator,
            # eval_dataset=eval_dataset,
            compute_loss_func=None
            )
    
    trainer.train()
    if isinstance(trainer, ActivePRMTrainer):
        print(f"Total labels trained: {trainer.trained_labels}")
        print(f"Total labels: {trainer.total_labels}")
        print(f"Fraction of labels trained: {trainer.trained_labels / trainer.total_labels}")


if __name__ == "__main__":
    global_rank, world_size, device = init_distributed_env()

    main()