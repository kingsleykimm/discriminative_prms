from prm_modelling.prm_worker import QwenPRMWorker
from dataset import PRMDataset
import hydra
from omegaconf import DictConfig, OmegaConf
from utils import pad_tensors_to_max_dim
import torch
from torch.nn import functional as F
from tensordict import TensorDict
import pickle as pkl
from offline_train import make_collate_fn

# we used the first 10k to train on for a selector
def flatten(step_sep_id, pad_token_id, traj_batch, logit_batch=None, label_batch=None, problems=None):
    """
    Flattens a batch of trajectories using the self.step_sep_id delimiter, lining up with the labels / logits
    
    Returns in the order: flat_inputs, flat_labels, flat_problems, flat_logits, the last three being empty lists
    if they are not included in the inputs
    """
    print("TRAJ BATCH SHAPE", traj_batch.shape)
    flat_logits, flat_inp, flat_labels, flat_problems = [], [], [], [] # for each step we need to also duplicate problems
    for ind, t in enumerate(traj_batch):
        # print(t.shape)
        delim = (t == step_sep_id).nonzero(as_tuple=True)[0]
        # print(delim)
        # bounds = torch.cat([torch.tensor([0], device=t.device), delim])
        # want to include the extra token as well
        # if label_batch is not None: # add in indexing here to line up with the flattening
        #     label = label_batch[ind]
        #     label_chunks = [label[: min(bound + 1, label.shape[0])] for bound in delim]
        #     for chunk in label_chunks:
        #         chunk[:-1] = -100
        #     flat_labels.extend(label_chunks)
        flat_labels.extend([label_batch[ind][i] for i in range(delim.size(0))])
        chunks = [t[: min(bound + 1, t.shape[0])] for bound in delim] # we need these for the online labelling case
        flat_inp.extend(chunks)
        if problems is not None:
            flat_problems.extend([problems[ind] for i in delim])
        if logit_batch is not None:
            flat_logits.extend(logit_batch[ind][i] for i in range(delim.size(0)))
    return pad_tensors_to_max_dim(tensor_list=flat_inp, pad_value=pad_token_id), \
                flat_labels, flat_problems, flat_logits
def algo2(step_labels: torch.Tensor, correct_mask: torch.Tensor):
    device = step_labels.device
    indices = torch.arange(step_labels.size(0), device=device)
    correct_mask = correct_mask.to(device=device)
    incorrect_mask = ~correct_mask
    d_incorrect = step_labels[incorrect_mask]
    if d_incorrect.numel():
        r1, _ = torch.max(d_incorrect[:, 2], dim=-1)
    else:
        r1 = torch.empty(0, device=device)

    correct_trajectories = step_labels[correct_mask]
    correct_indices = indices[correct_mask]
    d_pair_list, r2_list = [], []
    for traj, idx in zip(correct_trajectories, correct_indices):
        clean = traj[traj.any(dim=1)]
        max_label = clean.argmax(dim=-1)
        bad_pos = (max_label == 2).nonzero(as_tuple=True)[0]
        if bad_pos.numel():
            d_pair_list.append(idx)
            if bad_pos.numel() == 1:
                r2_list.append(torch.tensor(0.0, device=device))
            else:
                r2_list.append(clean[bad_pos[1:], 2].min())
    d_pair = torch.as_tensor(d_pair_list, dtype=torch.int32, device=device)
    r2 = torch.as_tensor(r2_list, dtype=torch.float32, device=device)
    return {
        "d_incorrect": incorrect_mask.nonzero(as_tuple=True)[0],
        "r1": r1,
        "d_pair": d_pair,
        "r2": r2,
    }

def algo3(algo2_outputs: dict, k1, k2, k3, ids, uncert_measure: str = "margin"):
    step_sep_id, pad_token_id = ids
    inputs = algo2_outputs["inputs"]
    logits = algo2_outputs["logits"]
    traj_labels = algo2_outputs.get("labels", None)
    device = inputs.device
    batch_size = inputs.size(0)
    # choose k1
    d_incorrect, r1 = algo2_outputs["d_incorrect"], algo2_outputs["r1"]
    d1_indices = d_incorrect[torch.topk(r1, int(r1.shape[0] * k1), largest=False).indices] if r1.numel() else torch.empty(0, dtype=torch.long, device=device)

    d_pair, r2 = algo2_outputs["d_pair"], algo2_outputs["r2"]
    d2_indices = d_pair[torch.topk(r2, int(r2.shape[0] * k2), largest=False).indices] if r2.numel() else torch.empty(0, dtype=torch.long, device=device)

    # choose k3
    mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    mask[d1_indices] = 0
    mask[d2_indices] = 0
    d3_mask = mask.nonzero(as_tuple=True)[0]

    # d12_indices = torch.cat([d1_indices, d2_indices])
    d1_inputs, d2_inputs, d1_labels, d2_labels = None, None, None, None
    if d1_indices.numel():
        d1_inputs = inputs[d1_indices]
    if d2_indices.numel():
        d2_inputs = inputs[d2_indices]
    else:
        d12_inputs = torch.empty(0, dtype=torch.int64, device=device)
    d12_labels = None
    if traj_labels is not None:
        d1_labels = traj_labels[d1_indices]
        d2_labels = traj_labels[d2_indices]
    # we can just copy the label shape here?

    # step_problems, traj_problems = [], []
    # for ind in range(inputs.shape[0]):
    #     if ind in d12_indices:
    #         traj_problems.append(algo2_outputs["problem"][ind])
    #     else:
    #         step_problems.append(algo2_outputs["problem"][ind])
    d3_inputs_full, d3_labels_full, _, d3_logits_full = flatten(step_sep_id, pad_token_id, traj_batch=inputs[d3_mask], 
                        logit_batch=logits[d3_mask], label_batch=traj_labels[d3_mask] if traj_labels is not None else None, problems=None)
    # print(len(d3_labels_full), len(d3_logits_full), d3_logits_full[0])
    d3_logits_full = torch.stack(d3_logits_full, dim=0)
    d3_labels_full = torch.Tensor(d3_labels_full)
    print(d3_labels_full.shape, d3_logits_full.shape)
    d3_labels = None
    if uncert_measure == "margin" and d3_logits_full.numel():
        # probs = F.softmax(d3_logits_full, dim=-1)
        # logits is actually a misnomer here, should be probs
        margin = 1 - d3_logits_full.max(dim=-1).values
        sel = torch.topk(margin, int(margin.shape[0] * k3), largest=True).indices
        if sel.shape[0] == 0:
            d3_inputs = torch.empty(0, dtype=torch.int64, device=device)
            d3_labels = torch.empty(0, dtype=torch.int64, device=device)
        else:
            d3_inputs = d3_inputs_full[sel]
            # step_problems = [step_problems[i] for i in sel]
            if traj_labels is not None:
                d3_labels_full = d3_labels_full.to(device=device)
                d3_labels = d3_labels_full[sel]
    else:
        raise NotImplementedError
    # final pad removal
    
    # keep d12 and d3 inputs + logits separate - we want to perform trajectory labelling on d12 and per-step labelling on d13
    # how do we keep d12 labelling 
    # print("final shape check", d12_inputs.shape, d12_labels.shape, d3_inputs.shape, d3_labels.shape)
    return TensorDict({
        'd1_inputs' : d1_inputs.cpu() if d1_inputs is not None else None,
        'd1_labels' : d1_labels.cpu() if d1_labels is not None else None,
        'd2_inputs' : d2_inputs.cpu() if d2_inputs is not None else None,
        'd2_labels' : d2_labels.cpu() if d2_labels is not None else None,
        # "traj_problems" : traj_problems,
        "d3_inputs": d3_inputs.cpu() if d3_inputs is not None else None,
        "d3_labels": d3_labels.cpu() if d3_labels is not None else None,
        # "step_problems" : step_problems
    })

def lightman_selection(inputs, labels, logits, correct_mask: torch.Tensor, ids):
    device = inputs.device
    indices = torch.arange(inputs.size(0), device=device)
    correct_mask = correct_mask.to(device=device)
    incorrect_mask = ~correct_mask
    inputs_incorrect = inputs[incorrect_mask]
    labels_incorrect = labels[incorrect_mask]
    logits_incorrect = logits[incorrect_mask]

    inputs_correct = inputs[correct_mask]
    labels_correct = labels[correct_mask]
    logits_correct = logits[correct_mask]
    step_sep_id, pad_token_id = ids
    inputs_incorrect_full, labels_incorrect_full, _, logits_incorrect_full = flatten(step_sep_id, pad_token_id, traj_batch=inputs_incorrect, logit_batch=logits_incorrect, label_batch=labels_incorrect, problems=None)
    logits_incorrect_full = torch.stack(logits_incorrect_full, dim=0)
    labels_incorrect_full = torch.Tensor(labels_incorrect_full)
    confidence = logits_incorrect_full.max(dim=-1).values
    sel = torch.topk(confidence, int(confidence.shape[0] * 0.8), largest=True).indices
    unsel = torch.ones(confidence.shape[0], device=device)
    unsel[sel] = 0 # these are the indices we want to remove
    unsel = unsel.bool()
    inputs_correct_full, labels_correct_full, _, logits_correct_full = flatten(step_sep_id, pad_token_id, traj_batch=inputs_correct, logit_batch=logits_correct, label_batch=labels_correct, problems=None)
    logits_correct_full = torch.stack(logits_correct_full, dim=0)
    labels_correct_full = torch.Tensor(labels_correct_full)
    remaining_inputs = torch.cat([inputs_correct_full, inputs_incorrect_full[unsel]])
    remaining_labels = torch.cat([labels_correct_full, labels_incorrect_full[unsel]])
    remaining_logits = torch.cat([logits_correct_full, logits_incorrect_full[unsel]])

    remaining_confidence = torch.max(remaining_logits, dim=-1).values
    remaining_sel = torch.topk(remaining_confidence, int(remaining_confidence.shape[0] * 0.2), largest=True).indices
    return {
        "k1_inputs" : inputs_incorrect_full[sel],
        "k1_labels" : labels_incorrect_full[sel],
        "k2_inputs" : remaining_inputs[remaining_sel],
        "k2_labels" : remaining_labels[remaining_sel],
    }

def lets_verify(cfg, worker):
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)
    
    ids = (worker.tokenizer('<extra_0>').input_ids[0], worker.tokenizer.pad_token_id)
    logits, full_tokenized, correct, padded_labels = generate_prm_data(cfg, worker)
    return lightman_selection(full_tokenized.input_ids, padded_labels, logits, correct.int().bool(), ids, )

def generate_prm_data(cfg: DictConfig, worker: QwenPRMWorker, split : str = 'train') -> None:
    
    dataset = PRMDataset(cfg.data.train_dataset, tokenizer=worker.tokenizer, split=split, start_ind=cfg.data.resume_index, num_points=cfg.data.number_points) # this follows the ActPRMModified column format
    
    correct = torch.Tensor(dataset.dataset['correct'])
    labels = [torch.Tensor(x) for x in dataset.dataset['hard_labels']]
    padded_labels = pad_tensors_to_max_dim(labels, dim=0, pad_value=-100)
    # take a fraction of the data to first work with, and then also separate a train test split
    
    full_tokenized = worker.tokenizer(dataset.dataset["inputs"], return_tensors="pt", padding=True)
    probabilities = worker.processed_generate(dataset.dataset["inputs"], batch_size=128)
    return probabilities, full_tokenized, correct, padded_labels

def eval_prm_data(cfg: DictConfig, worker: QwenPRMWorker) -> None:
    probabilities, full_tokenized, correct, padded_labels = generate_prm_data(cfg, worker, split='test')
    # probabilites has shape (batch_size, max_num_labels (across batch), 3)
    num_correct = 0
    total_labels = 0
    for i in range(probabilities.shape[0]):
        sample = probabilities[i]
        unpad_probs = sample[sample != 0].reshape(-1, probabilities.shape[-1])
        preds = unpad_probs.argmax(dim=-1)
        gt = padded_labels[i]
        unpadded_labels = gt[gt != -100]
        try:
            num_correct += (preds == unpadded_labels).sum()
            total_labels += unpadded_labels.shape[0] # this is the number of labels we have for this sample
        except:
            print("SHAPE CHECK ERROR",preds.shape, unpadded_labels.shape)
            print(sample, sample.shape, gt, gt.shape)
            
    # 0.6923 - k3 (0.2) (corrected) : 0.8521  trunc - (with 8k points) 0. 7285 . 0.698 for trunc 4k points - clear increase in test accuracy when giving more points to k3
    # for 0.2 full (which is around 24k points) it gets 0.8616, which is near the same as vanilla
    # 0.6798 - k2 (0.2) - 0.6931 (correct lr 0.4) - 0.2406
    # 0.5721 - k1 (0.2) - 0.6605 (correct lr 0.4) - 0.5191
    # full  - (0.8881)
    # unpad
    score = num_correct / total_labels
    return score, preds, unpadded_labels

def discriminative_prm_offline(cfg: DictConfig, worker: QwenPRMWorker) -> None:
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)
    
    ids = (worker.tokenizer('<extra_0>').input_ids[0], worker.tokenizer.pad_token_id)
    print("generating")
    logits, full_tokenized, correct, padded_labels = generate_prm_data(cfg, worker)
    # logits = logits.cpu()
    print(full_tokenized.input_ids.shape)
    # now we have all the logits and can run algo2 and algo3
    algo2_outputs = algo2(logits, correct.int().bool())
    print(correct.shape, padded_labels.shape)
    algo2_outputs["inputs"] = full_tokenized.input_ids
    algo2_outputs["logits"] = logits
    algo2_outputs["labels"] = padded_labels
    
    return algo3(algo2_outputs, cfg.trainer.discriminative_prm.k1, cfg.trainer.discriminative_prm.k2, cfg.trainer.discriminative_prm.k3, ids)
    # cuda cache is empty here so we can run an actual inference this time


@hydra.main(version_base=None, config_path="config", config_name="base")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    worker = QwenPRMWorker(cfg.trainer.prm_path, torch_dtype=torch.bfloat16)
    worker.model.to("cuda")
    if cfg.data.selection_type == 'offline':
        output_dict = discriminative_prm_offline(cfg, worker)
        pkl.dump(output_dict, open(cfg.trainer.training_args.output_dir, "wb"))
    elif cfg.data.selection_type == 'eval':
        score, preds, unpadded_labels = eval_prm_data(cfg, worker)
        print("SCORE: ", score)
    elif cfg.data.selection_type == 'lightman':
        selected_data = lets_verify(cfg, worker)
        pkl.dump(selected_data, open(cfg.trainer.training_args.output_dir, "wb"))



if __name__ == "__main__":
    main()



# Plan - just choose a simple 30k subset from openthoughts_rollouts/filtered_qwen7b, and then we can 
# collect 6k offline labels and run train that, while also doing the 30k and comparing performance
# First determine a small validation set to determine k1,k2,k3, maybe like 7500 problems on the heldout testset of 1000
# or think of a better way to do this as well - then we can scale up and copy the graph from let's verify step by step
#accelerate launch --num_processes=2 -m discriminative_prm.offline_selection -- trainer.prm_path=<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three_Selector trainer.discriminative_prm.k1=0.2 trainer.discriminative_prm.k2=0 trainer.discriminative_prm.k3=0 data.train_dataset='<your_data_dir>/openthoughts_rollouts/labelled_qwen7b' data.number_points=512
"""
accelerate launch --num_processes=2 offline_selection.py -- trainer.prm_path=<your_model_dir>/Qwen2.5-Math-PRM-1.5B-Three_Selector trainer.discriminative_prm.k1=0.2 trainer.discriminative_prm.k2=0.2 trainer.discriminative_prm.k3=0.2 data.train_dataset='<your_data_dir>/openthoughts_rollouts/labelled_qwen7b' data.number_points=30000 data.resume_index=10000
"""
