import os
# Limit OpenMP threads to prevent resource exhaustion in distributed training
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import deepspeed
from deepspeed import comm
import pickle as pkl
import fire
import torch
import wandb
import random
import tqdm
from argparse import ArgumentParser
from typing import List
from torch.utils.data import Sampler
from prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel, Qwen2Config
from dataset import PRMDataset, PRMCollator


class BalancedBatchSampler(Sampler):
    """
    Distributed-aware sampler that ensures each batch has at least one correct and one incorrect sample.
    Useful for contrastive learning methods.
    """
    def __init__(self, dataset, batch_size: int, drop_last: bool = True,
                 rank: int = None, world_size: int = None, seed: int = 42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        # Get distributed info
        if rank is None:
            self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        else:
            self.rank = rank
        if world_size is None:
            self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        else:
            self.world_size = world_size

        # Pre-compute indices for correct and incorrect samples
        # Use the underlying HF dataset for faster access
        self.correct_indices = []
        self.incorrect_indices = []

        hf_dataset = dataset.dataset if hasattr(dataset, 'dataset') else dataset
        for idx in range(len(hf_dataset)):
            if hf_dataset[idx]['correct']:
                self.correct_indices.append(idx)
            else:
                self.incorrect_indices.append(idx)

        if self.rank == 0:
            print(f"BalancedBatchSampler: {len(self.correct_indices)} correct, {len(self.incorrect_indices)} incorrect samples")

    def set_epoch(self, epoch: int):
        """Set epoch for reproducible shuffling across epochs."""
        self.epoch = epoch

    def __iter__(self):
        # Set seed based on epoch for reproducibility
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # Shuffle indices
        correct_perm = torch.randperm(len(self.correct_indices), generator=g)
        incorrect_perm = torch.randperm(len(self.incorrect_indices), generator=g)

        shuffled_correct = [self.correct_indices[i] for i in correct_perm.tolist()]
        shuffled_incorrect = [self.incorrect_indices[i] for i in incorrect_perm.tolist()]

        # Ensure at least 1 of each type per batch
        min_correct = max(1, self.batch_size // 4) # this is actually world_size, should be modified accordingly
        min_incorrect = max(1, self.batch_size // 4)

        batches = []
        correct_ptr = 0
        incorrect_ptr = 0

        while correct_ptr < len(shuffled_correct) or incorrect_ptr < len(shuffled_incorrect):
            batch = []

            # Add minimum correct samples
            for _ in range(min_correct):
                if correct_ptr < len(shuffled_correct):
                    batch.append(shuffled_correct[correct_ptr])
                    correct_ptr += 1
                elif incorrect_ptr < len(shuffled_incorrect):
                    batch.append(shuffled_incorrect[incorrect_ptr])
                    incorrect_ptr += 1

            # Add minimum incorrect samples
            for _ in range(min_incorrect):
                if incorrect_ptr < len(shuffled_incorrect):
                    batch.append(shuffled_incorrect[incorrect_ptr])
                    incorrect_ptr += 1
                elif correct_ptr < len(shuffled_correct):
                    batch.append(shuffled_correct[correct_ptr])
                    correct_ptr += 1

            # Fill rest of batch
            remaining = self.batch_size - len(batch)
            for _ in range(remaining):
                # Alternate between correct and incorrect
                if correct_ptr < len(shuffled_correct) and incorrect_ptr < len(shuffled_incorrect):
                    if random.random() < 0.5:
                        batch.append(shuffled_correct[correct_ptr])
                        correct_ptr += 1
                    else:
                        batch.append(shuffled_incorrect[incorrect_ptr])
                        incorrect_ptr += 1
                elif correct_ptr < len(shuffled_correct):
                    batch.append(shuffled_correct[correct_ptr])
                    correct_ptr += 1
                elif incorrect_ptr < len(shuffled_incorrect):
                    batch.append(shuffled_incorrect[incorrect_ptr])
                    incorrect_ptr += 1
                else:
                    break

            if len(batch) == self.batch_size:
                random.shuffle(batch)
                batches.append(batch)
            elif not self.drop_last and len(batch) >= 2:  # Need at least 2 for contrastive
                random.shuffle(batch)
                batches.append(batch)

        # Distribute batches across ranks
        batches_for_rank = batches[self.rank::self.world_size]

        for batch in batches_for_rank:
            yield batch

    def __len__(self):
        total_samples = len(self.correct_indices) + len(self.incorrect_indices)
        num_batches = total_samples // self.batch_size if self.drop_last else (total_samples + self.batch_size - 1) // self.batch_size
        return num_batches // self.world_size
from transformers import AutoTokenizer
from torch.utils.data import Dataset
from datasets import load_dataset
class TinyDataset(Dataset):
    def __init__(self, input_li, label_li):
        self.input_li = input_li
        self.label_li = label_li
    def __len__(self):
        return len(self.input_li)
    def __getitem__(self, idx):
        return {
            'inputs': self.input_li[idx],
            'labels': self.label_li[idx]
        }


def traj_data_processing(traj_inputs : torch.Tensor, traj_labels : torch.Tensor, tokenizer : AutoTokenizer) -> List[str]:
    """
    traj_inputs comes in here as a fully padded tensor, we should remove all padding by doing a decode to encode
    """
    # remove padding
    strs = tokenizer.batch_decode(traj_inputs, skip_special_tokens=False)
    split = []
    for s in strs:
        split += s.split('<extra_0>')[:-1]
    strs = [s + '<extra_0>' for s in split]
    labels = []
    for tens in traj_labels:
        true_labels = tens[tens != -100].tolist()
        labels += true_labels
    print(len(strs), len(labels))
    assert len(strs) == len(labels)
    return strs, labels # we will do PRM Collator later

def step_data_processing(step_inputs : torch.Tensor, tokenizer : AutoTokenizer) -> List[str]:
    """
    step_inputs comes in here as a fully padded tensor, we should remove all padding by doing a decode to encode
    """
    strs = tokenizer.batch_decode(step_inputs, skip_special_tokens=True)
    strs = [s + '<extra_0>' for s in strs]
    return strs # we will do PRM Collator later

def active_prm_entrypoint(
    config_path : str,
    model_path : str,
    data_path : str,
    output_path : str,
    lightman : bool = False,
    num_points : int = -1,
    seed : int = 42,
    frac_data : float = 0,
    k1 : float = 0,
    k2 : float = 0,
    k3 : float = 0,
    combined : bool = False,
    traj_path : str = None,
    aggregation : str = 'prod',
    temperature : float = 1.0,
    ):
    torch.manual_seed(seed)

    # Initialize wandb on rank 0
    if comm.get_rank() == 0:
        import json
        with open(config_path, 'r') as f:
            ds_config = json.load(f)
        wandb_config = ds_config.get("wandb", {})
        wandb.init(
            project=wandb_config.get("project", "offline_train"),
            group=wandb_config.get("group", "active_prm"),
            config={
                "model_path": model_path,
                "data_path": data_path,
                "num_points": num_points,
                "k1": k1,
                "k2": k2,
                "k3": k3,
                "aggregation": aggregation,
                "temperature": temperature,
            }
        )

    config = Qwen2Config.from_pretrained(model_path)
    config.use_cache = False
    config._attn_implementation = "flash_attention_2"
    model = Qwen2ForProcessRewardModel.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )
    model.gradient_checkpointing_enable()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tsdict = pkl.load(open(data_path, "rb")) # will come in the form of k1,k2,k3 tensordict
    
    if lightman:
        k1_inp = step_data_processing(tsdict['k1_inputs'], tokenizer)
        k1_labels = tsdict['k1_labels'].tolist()
        k2_inp = step_data_processing(tsdict['k2_inputs'], tokenizer)
        k2_labels = tsdict['k2_labels'].tolist()
    else:
        k1_inp, k1_labels = traj_data_processing(tsdict['d1_inputs'], tsdict['d1_labels'], tokenizer)
        k2_inp, k2_labels = traj_data_processing(tsdict['d2_inputs'], tsdict['d2_labels'], tokenizer)
    k3_inp = []
    if 'd3_inputs' in tsdict:
        k3_inp = step_data_processing(tsdict['d3_inputs'], tokenizer)
        k3_labels = tsdict['d3_labels'].tolist()
    input_li = []
    label_li = []
    total_num_steps = len(k1_inp) + len(k2_inp) + len(k3_inp)
    print('total num steps' , total_num_steps)
    if k1 > 0:
        k1_ratio = len(k1_inp) / total_num_steps
        input_li += k1_inp[:min(int(k1_ratio * num_points), len(k1_inp))]
        label_li += k1_labels[:min(int(k1_ratio * num_points), len(k1_labels))]
        print("K1 contribution: ", min(int(k1_ratio * num_points), len(k1_inp)))
    if k2 > 0:
        input_li += k2_inp[:min(int(k2 * total_num_steps), len(k2_inp))]
        label_li += k2_labels[:min(int(k2 * total_num_steps), len(k2_labels))]
        print("K2 contribution: ", min(int(k2 * total_num_steps), len(k2_inp)))
    if k3 > 0:
        input_li += k3_inp[:min(int(k3 * total_num_steps), len(k3_inp))]
        label_li += k3_labels[:min(int(k3 * total_num_steps), len(k3_labels))]
        print("K3 contribution: ", min(int(k3 * total_num_steps), len(k3_inp)))
    if k1 == 0 and k2 == 0 and k3 == 0 and frac_data > 0:
        input_li = k1_inp + k2_inp + k3_inp
        label_li = k1_labels + k2_labels + k3_labels
        # vanilla samplign
        num_points = int(frac_data * total_num_steps)
        combined = list(zip(input_li, label_li))
        sampled = random.sample(combined, num_points)
        input_li, label_li = zip(*sampled)
        input_li = list(input_li)
        label_li = list(label_li)
        print(f"Randomly sampled {num_points} points")
    if lightman:
        k1_ratio = len(k1_inp) / total_num_steps
        k2_ratio = len(k2_inp) / total_num_steps
        input_li = k1_inp[:int(k1_ratio * num_points)] + k2_inp[:int(k2_ratio * num_points)]
        label_li = k1_labels[:int(k1_ratio * num_points)] + k2_labels[:int(k2_ratio * num_points)]
        print(f"Lightman sampled {num_points} points")
    
    if combined:
        combined_loss(input_li, label_li, model_path, traj_path, config_path, output_path, aggregation, temperature)
        exit()
    dataset = TinyDataset(input_li, label_li) 
    collator = PRMCollator(tokenizer, max_length=-1, label_type='labels')
    model_engine, _, dataloader, _ = deepspeed.initialize(
        model=model,
        config=config_path,
        model_parameters=model.parameters(),
        training_data=dataset,
        collate_fn=collator,
        distributed_port=29520,
        )
    model_engine.module.model.gradient_checkpointing = True
    client_sd = {}
    for step, batch in enumerate(tqdm.tqdm(dataloader)):
        input_ids, attention_mask, labels = batch['input_ids'], batch['attention_mask'], batch['labels']
        input_ids = input_ids.to('cuda')
        attention_mask = attention_mask.to('cuda')
        labels = labels.to('cuda')
        loss = model_engine(input_ids=input_ids, attention_mask=attention_mask, labels=labels, return_dict=True).loss
        model_engine.backward(loss)
        model_engine.step()
        if comm.get_rank() == 0:
            wandb.log({"train_loss": loss.item(), "global_step": step}, step=step)
        if step % 10 == 0:
            torch.cuda.empty_cache()

    # Save model using DeepSpeed's ZeRO-3 compatible method
    if comm.get_rank() == 0:
        os.makedirs(output_path, exist_ok=True)
    torch.distributed.barrier()

    success = model_engine.save_16bit_model(output_path, save_filename="model.safetensors")
    if success and comm.get_rank() == 0:
        model.config.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)

    # Finish wandb run
    if comm.get_rank() == 0:
        wandb.finish()


def make_collate_fn(tokenizer, step_token, binary, traj_loss):
    # Use batch_encode_plus to tokenize the batch of questions

    def collate_fn(batch):
        inputs = [item['inputs'] for item in batch]
        correct = [item['correct'] for item in batch]

        tokenized_inputs = tokenizer(
            inputs,
            padding='longest',
            return_tensors='pt'
        )

        if traj_loss:
            # For trajectory loss, we still need labels with shape (batch_size, seq_len)
            # to create valid_mask identifying reward token positions.
            # Set -100 for non-step-tokens, 0 for step-tokens (value doesn't matter, just marks position)
            labels = []
            for inp in tokenized_inputs.input_ids:
                label = inp.clone()
                label[label != step_token] = -100
                # Set step token positions to 0 (just a marker, actual loss uses correctness)
                label[label == step_token] = 0
                labels.append(label)

            ret = {
                'input_ids': tokenized_inputs.input_ids,
                'attention_mask': tokenized_inputs.attention_mask,
                'correct': torch.tensor(correct),
                'labels': torch.stack(labels, dim=0)  # (batch_size, seq_len) for valid_mask
            }
            return ret

        # For step-level loss, process hard_labels
        labels = []
        gt = [item['hard_labels'] for item in batch]
        for ind, (inp, gt_label) in enumerate(zip(tokenized_inputs.input_ids, gt)):
            if binary:
                gt_label = [0 if g in (0,1) else 1 for g in gt_label]
            label = inp.clone()
            label[label != step_token] = -100
            if len(gt_label) != (label != -100).sum():
                print("alignment error", inputs[ind], gt_label, (label != -100).sum(), len(gt_label))
                labels.append(None)
            else:
                label[label != -100] = torch.tensor(gt_label)
                labels.append(label)

        # Filter out None labels and corresponding inputs/correct values
        valid_indices = [i for i, label in enumerate(labels) if label is not None]
        if len(valid_indices) == 0:
            return None
        inputs = [inputs[i] for i in valid_indices]
        correct = [correct[i] for i in valid_indices]
        labels = [labels[i] for i in valid_indices]

        filtered_tokenized_inputs = tokenizer(
            inputs, padding="longest", return_tensors="pt"
        )
        ret = {
            'input_ids': filtered_tokenized_inputs.input_ids,
            'attention_mask': filtered_tokenized_inputs.attention_mask,
            'correct': torch.tensor(correct),
            'labels': torch.stack(labels, dim=0)
        }
        return ret
    return collate_fn

def vanilla_prm_entrypoint(
    config_path : str,
    model_path : str,
    data_path : str,
    output_path : str,
    num_points : int = -1,
    resume_index : int = 0,
    binary : bool = False,
    traj_loss : bool = False,
    aggregation : str = 'prod',
    orm : bool = False,
    alpha : float = 1.0,
    temperature : float = 1.0,
    num_epochs : float = 1,
    balanced_batches : bool = False,
    include_contrastive : bool = False,
    contrastive_margin : float = 0.1,
    contrastive_lambda : float = 1.0,
    ):
    torch.manual_seed(42)

    # Initialize wandb on rank 0 before DeepSpeed init
    # DeepSpeed with zero.Init() doesn't auto-initialize wandb from config
    if torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    else:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))

    # if rank == 0:
    #     # Load wandb config from deepspeed config if available
    #     import json
    #     with open(config_path, 'r') as f:
    #         ds_config = json.load(f)
    #     wandb_config = ds_config.get("wandb", {})
    #     wandb.init(
    #         project=wandb_config.get("project", "offline_train"),
    #         group=wandb_config.get("group", "active_prm"),
    #         config={
    #             "model_path": model_path,
    #             "data_path": data_path,
    #             "num_points": num_points,
    #             "traj_loss": traj_loss,
    #             "aggregation": aggregation,
    #             "temperature": temperature,
    #             "num_epochs": num_epochs,
    #             "orm": orm,
    #         }
    #     )

    config = Qwen2Config.from_pretrained(model_path)
    config.torch_dtype = torch.bfloat16
    config.use_cache = False  # Required for gradient checkpointing
    config._attn_implementation = "flash_attention_2"
    # with deepspeed.zero.Init():
    #     model = Qwen2ForProcessRewardModel(config)
    model = Qwen2ForProcessRewardModel.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )
    model.gradient_checkpointing_enable()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dataset = PRMDataset(data_path, tokenizer=tokenizer, split='train', num_points=num_points, start_ind=resume_index)
    step_token_id = tokenizer("<extra_0>").input_ids[0]
    collate_fn = make_collate_fn(tokenizer, step_token_id, binary, traj_loss)

    # Load DeepSpeed config to get batch size
    import json
    with open(config_path, 'r') as f:
        ds_config = json.load(f)
    micro_batch_size = ds_config.get('train_micro_batch_size_per_gpu', 1)

    batch_sampler = None
    if balanced_batches:
        # Create custom dataloader with balanced batch sampler
        from torch.utils.data import DataLoader
        batch_sampler = BalancedBatchSampler(dataset, batch_size=micro_batch_size, drop_last=True)
        dataloader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        model_engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=config_path,
            model_parameters=model.parameters(),
            distributed_port=29510,
        )
    else:
        model_engine, _, dataloader, _ = deepspeed.initialize(
            model=model,
            config=config_path,
            model_parameters=model.parameters(),
            training_data=dataset.dataset,
            collate_fn=collate_fn,
            distributed_port=29510,
        )

    # Enable gradient checkpointing after DeepSpeed init (when weights are materialized)
    model_engine.module.model.gradient_checkpointing = True
    client_sd = {}
    total_steps = int(len(dataloader) * num_epochs)
    current_step = 0
    max_pos = getattr(model_engine.module.config, "max_position_embeddings", None)
    overlength_samples = 0
    total_samples = 0
    max_seen_len = 0

    for epoch in range(int(num_epochs) + 1):
        # Update sampler epoch for proper shuffling
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch)
        for step, batch in enumerate(tqdm.tqdm(dataloader)):
            if current_step >= total_steps:
                break
            if batch is None:
                continue
            input_ids, attention_mask, labels, correct = batch['input_ids'], batch['attention_mask'], batch['labels'], batch['correct']
            if max_pos is not None:
                lengths = attention_mask.sum(dim=1)
                max_seen_len = max(max_seen_len, int(lengths.max().item()))
                overlength_samples += int((lengths > max_pos).sum().item())
                total_samples += int(lengths.shape[0])
            input_ids = input_ids.to('cuda')
            attention_mask = attention_mask.to('cuda')
            labels = labels.to('cuda')
            correct = correct.to('cuda')
            loss = model_engine(input_ids=input_ids, attention_mask=attention_mask, labels=labels, return_dict=True, traj_loss=traj_loss, correctness=correct, aggregation=aggregation, alpha=alpha, orm=orm, temperature=temperature, include_contrastive=include_contrastive, contrastive_margin=contrastive_margin, contrastive_lambda=contrastive_lambda).loss
            model_engine.backward(loss)
            model_engine.step()
            current_step += 1
            # if torch.distributed.get_rank() == 0:
            #     wandb.log({"train_loss": loss.item(), "global_step": current_step}, step=current_step)
            # if current_step % 25 == 0:
            #     torch.cuda.empty_cache()
            # if step % save_interval == 0:
        #     client_sd['step'] = step
        #     ckpt_id = loss.item()

    if torch.distributed.get_rank() == 0 and max_pos is not None and total_samples > 0:
        print(
            f"Overlength samples: {overlength_samples}/{total_samples} "
            f"({100.0 * overlength_samples / total_samples:.2f}%), "
            f"max seen length={max_seen_len}, max_position_embeddings={max_pos}"
        )

    # Save model using DeepSpeed checkpoint then convert to safetensors
    # This is more reliable for ZeRO-3 with large models than save_16bit_model
    # if torch.distributed.get_rank() == 0:
        os.makedirs(output_path, exist_ok=True)
        model_engine.module.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
    # torch.distributed.barrier()

    # Save DeepSpeed checkpoint (handles ZeRO-3 partitions properly)
    checkpoint_dir = os.path.join(output_path, "checkpoint")
    model_engine.save_checkpoint(checkpoint_dir, tag="final")
    torch.distributed.barrier()

    # Convert ZeRO checkpoint to fp16 model on rank 0
    if torch.distributed.get_rank() == 0:
        from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

        # Get the state dict from ZeRO checkpoint
        state_dict = convert_zero_checkpoint_to_fp32_state_dict(checkpoint_dir, tag="final")

        # Convert to bf16 and save as safetensors
        from safetensors.torch import save_file
        bf16_state_dict = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}
        save_file(bf16_state_dict, os.path.join(output_path, "model.safetensors"))

        # Save config and tokenizer
        model.config.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)

        # Clean up checkpoint directory to save space
        import shutil
        shutil.rmtree(checkpoint_dir, ignore_errors=True)

    # Finish wandb run
    # if torch.distributed.get_rank() == 0:
    #     wandb.finish()


class CombinedDataset(Dataset):
    def __init__(self, step_inputs: List[str], step_labels: List[int], traj_dataset: Dataset):
        self.original_step_inputs = step_inputs.copy()
        self.original_step_labels = step_labels.copy()
        self.step_inputs = step_inputs.copy()
        self.step_labels = step_labels.copy()
        self.traj_dataset = traj_dataset
        self.step_len = len(step_inputs)
        self.traj_len = len(traj_dataset)
        self.step_idx = 0  # Track current position in step data
    
    def __len__(self):
        return self.traj_len  # Length is determined by trajectory dataset
    
    def _reshuffle_step_data(self):
        """Reshuffle step data and reset index"""
        import random
        combined = list(zip(self.original_step_inputs, self.original_step_labels))
        random.shuffle(combined)
        self.step_inputs, self.step_labels = zip(*combined)
        self.step_inputs = list(self.step_inputs)
        self.step_labels = list(self.step_labels)
        self.step_idx = 0
    
    def __getitem__(self, idx):
        # Get trajectory item
        traj_item = self.traj_dataset[idx]
        traj_item['data_type'] = 'traj'
        
        # Check if we need to reshuffle step data
        if self.step_idx >= self.step_len:
            self._reshuffle_step_data()
        
        # Get step item
        step_item = {
            'inputs': self.step_inputs[self.step_idx],
            'labels': self.step_labels[self.step_idx],
            'data_type': 'step'
        }
        
        # Increment step index for next call
        self.step_idx += 1
        
        # Return both items as a tuple or list
        return [step_item, traj_item]

def make_unified_collate_fn(tokenizer, step_token, binary=False):
    """Unified collate function that handles both step and trajectory data"""
    
    def unified_collate_fn(batch):
        # Each item in batch is now a list [step_item, traj_item]
        step_items = [item[0] for item in batch]  # Extract step items
        traj_items = [item[1] for item in batch]  # Extract trajectory items
        
        # Process step items separately
        step_inputs = [item['inputs'] for item in step_items]
        step_labels_list = [item['labels'] for item in step_items]
        step_correct = [label_val == 1 for label_val in step_labels_list]
        
        # Process trajectory items separately  
        traj_inputs = [item['inputs'] for item in traj_items]
        traj_correct = [item['correct'] for item in traj_items]
        traj_hard_labels = [item['hard_labels'] for item in traj_items]
        
        # Tokenize step inputs
        step_tokenized = tokenizer(
            step_inputs,
            padding='longest',
            return_tensors='pt'
        )
        
        # Tokenize trajectory inputs
        traj_tokenized = tokenizer(
            traj_inputs,
            padding='longest', 
            return_tensors='pt'
        )
        
        # Create step labels tensor
        step_labels = []
        for inp, label_val in zip(step_tokenized.input_ids, step_labels_list):
            if binary:
                label_val = 0 if label_val in (0,1) else 1
                
            label = inp.clone()
            label[label != step_token] = -100
            
            # Single label case (step data)
            step_positions = (label != -100).nonzero(as_tuple=True)[0]
            if len(step_positions) > 0:
                label[step_positions[0]] = label_val
            
            step_labels.append(label)
        
        # Create trajectory labels tensor
        traj_labels = []
        for inp, gt_label in zip(traj_tokenized.input_ids, traj_hard_labels):
            if binary and isinstance(gt_label, list):
                gt_label = [0 if g in (0,1) else 1 for g in gt_label]
            
            label = inp.clone()
            label[label != step_token] = -100
            
            try:
                if isinstance(gt_label, list):
                    label[label != -100] = torch.tensor(gt_label)
                else:
                    step_positions = (label != -100).nonzero(as_tuple=True)[0]
                    if len(step_positions) > 0:
                        label[step_positions[0]] = gt_label
            except:
                _len = (label != -100).sum()
                if isinstance(gt_label, list):
                    label[label != -100] = torch.tensor(gt_label[:_len])
                else:
                    step_positions = (label != -100).nonzero(as_tuple=True)[0]
                    if len(step_positions) > 0:
                        label[step_positions[0]] = gt_label
            
            traj_labels.append(label)
        
        ret = {
            # Step data
            'step_input_ids': step_tokenized.input_ids,
            'step_attention_mask': step_tokenized.attention_mask,
            'step_labels': torch.stack(step_labels, dim=0) if step_labels else torch.empty(0),
            'step_correct': torch.tensor(step_correct),
            
            # Trajectory data
            'traj_input_ids': traj_tokenized.input_ids,
            'traj_attention_mask': traj_tokenized.attention_mask, 
            'traj_labels': torch.stack(traj_labels, dim=0) if traj_labels else torch.empty(0),
            'traj_correct': torch.tensor(traj_correct),
            
            # Metadata
            'batch_composition': {
                'num_step_items': len(step_items),
                'num_traj_items': len(traj_items)
            }
        }
        return ret
    
    return unified_collate_fn

def combined_loss(
    step_inputs : List[str],
    step_labels : List[int],
    model_path : str,
    traj_dataset_path : str,
    config_path : str,
    output_path : str,
    aggregation : str = 'prod',
    temperature : float = 1.0,
):
    config = Qwen2Config.from_pretrained(model_path)
    config.use_cache = False
    config._attn_implementation = "flash_attention_2"
    model = Qwen2ForProcessRewardModel.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )
    model.gradient_checkpointing_enable()
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load trajectory dataset
    traj_dataset = load_dataset(traj_dataset_path, split='train')

    # Create combined dataset
    combined_dataset = CombinedDataset(step_inputs, step_labels, traj_dataset)

    # Get step token for collate function
    step_token_id = tokenizer("<extra_0>").input_ids[0]

    # Create unified collate function
    unified_collate = make_unified_collate_fn(tokenizer, step_token_id, binary=False)

    model_engine, _, dataloader, _ = deepspeed.initialize(
        model=model,
        config=config_path,
        model_parameters=model.parameters(),
        training_data=combined_dataset,
        collate_fn=unified_collate,
        distributed_port=29510,
        )
    model_engine.module.model.gradient_checkpointing = True

    for step, batch in enumerate(tqdm.tqdm(dataloader)):
        step_input_ids, step_attention_mask, step_labels = batch['step_input_ids'], batch['step_attention_mask'], batch['step_labels']
        traj_input_ids, traj_attention_mask, traj_labels, traj_correct = batch['traj_input_ids'], batch['traj_attention_mask'], batch['traj_labels'], batch['traj_correct']
        step_input_ids = step_input_ids.to('cuda')
        step_attention_mask = step_attention_mask.to('cuda')
        step_labels = step_labels.to('cuda')
        traj_input_ids = traj_input_ids.to('cuda')
        traj_attention_mask = traj_attention_mask.to('cuda')
        traj_correct = traj_correct.to('cuda')
        traj_labels = traj_labels.to('cuda')
        step_loss = model_engine(input_ids=step_input_ids, attention_mask=step_attention_mask, labels=step_labels, return_dict=True).loss

        traj_loss = model_engine(input_ids=traj_input_ids, attention_mask=traj_attention_mask, labels=traj_labels, return_dict=True, traj_loss=True, aggregation=aggregation, correctness=traj_correct, temperature=temperature).loss

        # implement PCGrad here
        total_loss = step_loss + 1.2 * traj_loss
        model_engine.backward(total_loss)
        model_engine.step()
        if comm.get_rank() == 0:
            wandb.log({
                "train_loss": total_loss.item(),
                "step_loss": step_loss.item(),
                "traj_loss": traj_loss.item(),
                "global_step": step
            }, step=step)
        if step % 10 == 0:
            torch.cuda.empty_cache()

    # Save model using DeepSpeed's ZeRO-3 compatible method
    if comm.get_rank() == 0:
        os.makedirs(output_path, exist_ok=True)
    torch.distributed.barrier()

    success = model_engine.save_16bit_model(output_path, save_filename="model.safetensors")
    if success and comm.get_rank() == 0:
        model.config.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)



if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument("--local_rank", type=int)
    parser.add_argument('--config_path' ,type=str), 
    parser.add_argument('--model_path' ,type=str), 
    parser.add_argument('--data_path' ,type=str), 
    parser.add_argument('--output_path' , type=str)
    parser.add_argument('--num_points' , type=int, default=-1),
    parser.add_argument('--resume_index', type=int, default=0)
    parser.add_argument('--vanilla', action='store_true')
    parser.add_argument('--k1', type=float, default=0.0)
    parser.add_argument('--k2', type=float, default=0.0)
    parser.add_argument('--k3', type=float, default=0.0)
    parser.add_argument('--frac_data', type=float, default=0.0)
    parser.add_argument('--binary', action="store_true")
    parser.add_argument('--lightman', action="store_true")
    parser.add_argument('--combined', action="store_true")
    parser.add_argument('--traj_path', type=str, default=None)
    parser.add_argument('--traj_loss', action="store_true")
    parser.add_argument('--agg', type=str, default='prod')
    parser.add_argument('--orm', action="store_true")
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--epochs', type = float, default = 1)
    parser.add_argument('--include_contrastive', action="store_true")
    parser.add_argument('--contrastive_margin', type=float, default=0.1)
    parser.add_argument('--contrastive_lambda', type=float, default=1.0)
    parser.add_argument('--balanced_batches', action="store_true")
    args = parser.parse_args()
    if args.vanilla:
        vanilla_prm_entrypoint(
        config_path=args.config_path,  
        model_path=args.model_path,
        data_path=args.data_path,
        output_path=args.output_path, 
        num_points=args.num_points,
        resume_index=args.resume_index,
        binary=args.binary,
        traj_loss=args.traj_loss,
        aggregation=args.agg,
        orm=args.orm,
        alpha=args.alpha,
        temperature=args.temperature,
        num_epochs = args.epochs,
        include_contrastive = args.include_contrastive,
        contrastive_margin = args.contrastive_margin,
        contrastive_lambda = args.contrastive_lambda,
        balanced_batches = args.balanced_batches)
    else:
        active_prm_entrypoint(
            config_path=args.config_path,
            model_path=args.model_path,
            data_path=args.data_path,
            output_path=args.output_path,
            frac_data=args.frac_data,
            k1=args.k1,
            k2=args.k2,
            k3=args.k3,
            lightman=args.lightman,
            num_points=args.num_points,
            combined=args.combined,
            traj_path=args.traj_path,
            aggregation=args.agg,
            temperature=args.temperature,
        )



# sample command: /scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three --data_path /scratch/bjb3az/active_prm/dataset/openthoughts_rollouts/labelled_qwen7b --output_path /scratch/bjb3az/active_prm/outputs/train_selector/ --num_points 10000
# module load ninja, module load cuda/12.8.0 module load 

# for trunc tune: scratch/bjb3az/.conda/envs/active_prm/bin/deepspeed offline_train.py --config_path /scratch/bjb3az/active_prm/active_prm/config/ds_config.json --model_path /scratch/bjb3az/active_prm/models/Qwen2.5-Math-PRM-1.5B-Three --data_path /scratch/bjb3az/active_prm/training_runs/offline_prm_data_test.pkl --output_path /scratch/bjb3az/active_prm/outputs/train_selector/k3_trunc --num_points 10000