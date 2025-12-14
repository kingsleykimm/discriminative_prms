import deepspeed
from deepspeed import comm
import pickle as pkl
import fire
import torch
import random
import tqdm
from argparse import ArgumentParser
from typing import List
from prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel, Qwen2Config
from dataset import PRMDataset, PRMCollator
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
    with deepspeed.zero.Init():
        model = Qwen2ForProcessRewardModel.from_pretrained(
        model_path,
        low_cpu_mem_usage=False,
    )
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
    client_sd = {}
    for step, batch in enumerate(tqdm.tqdm(dataloader)):
        input_ids, attention_mask, labels = batch['input_ids'], batch['attention_mask'], batch['labels']
        input_ids = input_ids.to('cuda')
        attention_mask = attention_mask.to('cuda')
        labels = labels.to('cuda')
        loss = model_engine(input_ids=input_ids, attention_mask=attention_mask, labels=labels, return_dict=True).loss
        model_engine.backward(loss)
        model_engine.step()
        # if step % save_interval == 0:
        #     client_sd['step'] = step
        #     ckpt_id = loss.item()
        #     model_engine.save_checkpoint(output_path, ckpt_id, client_sd=client_sd)
    if comm.get_rank() == 0:
        lean_state_dict = deepspeed.checkpoint.utils.clone_tensors_for_torch_save(model_engine.module.state_dict())
        model.save_pretrained(save_directory=output_path, state_dict=lean_state_dict, safe_serialization=True)

def make_collate_fn(tokenizer, step_token, binary):
    # Use batch_encode_plus to tokenize the batch of questions

    def collate_fn(batch):
        inputs = []
        inputs = [item['inputs'] for item in batch]
        tokenized_inputs = tokenizer(
            inputs,
            padding='longest',
            return_tensors='pt'
        )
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
       
        # processed_inputs = []
        # for item in batch:
        #     inp = item['inputs']
        #     li = inp.split('<|im_start|>assistant')
        #     question, answer = li[-2], li[-1]
        #     question = question.replace('<extra_0>', '')

        #     processed_inputs.append(question + '<|im_start|>assistant' + answer)
        correct = [item['correct'] for item in batch]
        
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
            'correct' : torch.tensor(correct),
            'labels' : torch.stack(labels, dim=0)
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
    temperature : float = 1.0,
    ):
    torch.manual_seed(42)
    # config = Qwen2Config.from_pretrained(model_path)
    # with deepspeed.zero.Init():
    config = Qwen2Config.from_pretrained(model_path)
    model = Qwen2ForProcessRewardModel.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        # model = Qwen2ForProcessRewardModel(config)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dataset = PRMDataset(data_path, tokenizer=tokenizer, split='train', num_points=num_points, start_ind=resume_index)
    step_token_id = tokenizer("<extra_0>").input_ids[0]


    # Find max sequence length between trajectory and step inputs
    model_engine, _, dataloader, _ = deepspeed.initialize( 
        model=model, 
        config=config_path, 
        model_parameters=model.parameters(),
        training_data=dataset.dataset,
        collate_fn=make_collate_fn(tokenizer, step_token_id, binary),
        distributed_port=29510,
        )
    client_sd = {}
    for step, batch in enumerate(tqdm.tqdm(dataloader)):
        if batch is None:
            continue
        input_ids, attention_mask, labels, correct = batch['input_ids'], batch['attention_mask'], batch['labels'], batch['correct']
        input_ids = input_ids.to('cuda')
        attention_mask = attention_mask.to('cuda')
        labels = labels.to('cuda')
        correct = correct.to('cuda')
        loss = model_engine(input_ids=input_ids, attention_mask=attention_mask, labels=labels, return_dict=True, traj_loss=traj_loss, correctness=correct, aggregation=aggregation, orm=orm, temperature=temperature).loss
        model_engine.backward(loss)
        model_engine.step()
        # if step % save_interval == 0:
        #     client_sd['step'] = step
        #     ckpt_id = loss.item()
    with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=0):
        if torch.distributed.get_rank() == 0:
            model.save_pretrained(output_path)
    # lean_state_dict = deepspeed.checkpoint.utils.clone_tensors_for_torch_save(model_engine.module.state_dict())
    # if comm.get_rank() == 0:
    #     model.save_pretrained(save_directory=output_path, state_dict=lean_state_dict, safe_serialization=True)
    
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
    with deepspeed.zero.Init():
        model = Qwen2ForProcessRewardModel.from_pretrained(
        model_path,
        low_cpu_mem_usage=False,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load trajectory dataset
    # traj_dataset = PRMDataset(traj_dataset_path, tokenizer=tokenizer, split='train')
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
        model_engine.backward(step_loss + 1.2 * traj_loss)
        model_engine.step()
    lean_state_dict = deepspeed.checkpoint.utils.clone_tensors_for_torch_save(model_engine.module.state_dict())
    if comm.get_rank() == 0:
        model.save_pretrained(save_directory=output_path, state_dict=lean_state_dict, safe_serialization=True)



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
    parser.add_argument('--temperature', type=float, default=1.0)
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
        temperature=args.temperature,
    )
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