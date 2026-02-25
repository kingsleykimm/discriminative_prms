import argparse
import os
import pickle as pkl
from tqdm import tqdm

from datasets import load_dataset
from vllm import LLM
from transformers import AutoTokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reward_model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()
    reward_model_path = args.reward_model_path

    tokenizer = AutoTokenizer.from_pretrained(reward_model_path)
    llm = LLM(model=reward_model_path,
                runner="pooling",
                enforce_eager=True,
                distributed_executor_backend="mp",
                max_model_len=4096,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.75,
                dtype="bfloat16",
                pooler_config={
                "pooling_type" : "STEP",
                "step_tag_id" : 151651, 
                "softmax" : "true",
                },
                hf_overrides = {
                "num_labels" : 3,
                }
                )
    
    dataset = load_dataset(args.dataset_path, split="train")
    logits_dict = {"correct" : [], "incorrect" : []}

    batch_size = 1000
    batch_messages = []
    batch_correctness = []
    batch_ids = []
    batch_hard_labels = []
    
    def process_batch(batch_messages, batch_correctness, batch_ids, batch_hard_labels):
        if not batch_messages:
            return
        
        # texts = tokenizer.apply_chat_template(batch_messages, tokenize=False)
        outputs = llm.reward(batch_messages)
        
        for idx, (batch_message, correctness, output, hard_labels) in enumerate(zip(batch_messages, batch_correctness, outputs, batch_hard_labels)):
            if correctness:
                logits_dict["correct"].append((batch_ids[idx], batch_message, output.outputs.data, hard_labels))
            else:
                logits_dict["incorrect"].append((batch_ids[idx], batch_message, output.outputs.data, hard_labels))

    # Iterate through the dataset
    for i, example in enumerate(tqdm(dataset, desc="Processing dataset")):
        # print(example.keys())
        batch_messages.append(example["inputs"])
        batch_correctness.append(example["correct"])
        # Use 'id' if available, otherwise use index
        batch_ids.append(example.get("id", i))
        batch_hard_labels.append(example["hard_labels"])
        
        if len(batch_messages) >= batch_size:
            process_batch(batch_messages, batch_correctness, batch_ids, batch_hard_labels)
            batch_messages = []
            batch_correctness = []
            batch_ids = []
            batch_hard_labels = []
            
    # Process remaining examples
    if batch_messages:
        process_batch(batch_messages, batch_correctness, batch_ids, batch_hard_labels)

    # Save results
    if os.path.dirname(args.output_path):
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, "wb") as f:
        pkl.dump(logits_dict, f)
    
    print(f"Saved logits to {args.output_path}")
