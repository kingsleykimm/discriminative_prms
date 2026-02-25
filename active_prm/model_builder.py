import torch
from transformers import Qwen2ForTokenClassification, AutoTokenizer, AutoModel
from prm_modelling.modeling_qwen2_rm import Qwen2ForProcessRewardModel
import torch.nn.functional as F
import huggingface_hub
import argparse

def make_step_rewards(logits, token_masks):
    print("logits shape check", logits.shape)
    probabilities = F.sigmoid(logits)
    probabilities = probabilities * token_masks.unsqueeze(-1) # bs, seq_len, num_labels
    
    all_scores_res = []
    for i in range(probabilities.size(0)):
        sample = probabilities[i] # seq_len, num_labels
        positive_probs = sample[sample != 0].view(-1, 1)[:, 0] # valid_tokens, num_labels
        non_zero_elements_list = positive_probs.cpu().tolist()
        print(len(non_zero_elements_list))
        all_scores_res.append(non_zero_elements_list)
    return all_scores_res

parser = argparse.ArgumentParser()
parser.add_argument("--base_model", type=str, default="minmax_loss_7b_lr_5e-7_pos_0.35_three")
parser.add_argument("--new_model", type=str, default="minmax_loss_7b_lr_5e-7_pos_0.35_three_prm")
args = parser.parse_args()

# model_name = "/scratch/bjb3az/active_prm/models/DeepSeek-R1-Distill-Qwen-1.5B-PRM"
# model_name = "/u/bjb3az/active_prm/models/traj_loss_7b_min"
# model_name = "Qwen/Qwen2.5-Math-7B-Instruct"
# model_name = "/scratch/bjb3az/active_prm/models/Qwen3-8B-PRM"
# model_name = "/scratch/bjb3az/active_prm/models/Qwen3-PRM-4B"
device = "cuda:0"

tokenizer = AutoTokenizer.from_pretrained(f"{args.base_model}", trust_remote_code=True)
model = Qwen2ForProcessRewardModel.from_pretrained(
    f"{args.base_model}", 
    device_map=device, 
    torch_dtype=torch.bfloat16,
    num_labels=3,
    trust_remote_code=True,
).eval()
print('Num_labels', model.num_labels)


data = {
    "system": "Please reason step by step, and put your final answer within \\boxed{}.",
    "query": "Sue lives in a fun neighborhood.  One weekend, the neighbors decided to play a prank on Sue.  On Friday morning, the neighbors placed 18 pink plastic flamingos out on Sue's front yard.  On Saturday morning, the neighbors took back one third of the flamingos, painted them white, and put these newly painted white flamingos back out on Sue's front yard.  Then, on Sunday morning, they added another 18 pink plastic flamingos to the collection. At noon on Sunday, how many more pink plastic flamingos were out than white plastic flamingos?",
    "response": [
      "To find out how many more pink plastic flamingos were out than white plastic flamingos at noon on Sunday, we can break down the problem into steps. First, on Friday, the neighbors start with 18 pink plastic flamingos.",
      "On Saturday, they take back one third of the flamingos. Since there were 18 flamingos, (1/3 \\times 18 = 6) flamingos are taken back. So, they have (18 - 6 = 12) flamingos left in their possession. Then, they paint these 6 flamingos white and put them back out on Sue's front yard. Now, Sue has the original 12 pink flamingos plus the 6 new white ones. Thus, by the end of Saturday, Sue has (12 + 6 = 18) pink flamingos and 6 white flamingos.",
      "On Sunday, the neighbors add another 18 pink plastic flamingos to Sue's front yard. By the end of Sunday morning, Sue has (18 + 18 = 36) pink flamingos and still 6 white flamingos.",
      "To find the difference, subtract the number of white flamingos from the number of pink flamingos: (36 - 6 = 30). Therefore, at noon on Sunday, there were 30 more pink plastic flamingos out than white plastic flamingos. The answer is (\\boxed{30})."
    ]
}

messages = [
    {"role": "system", "content": data['system']},
    {"role": "user", "content": data['query']},
    {"role": "assistant", "content": " <extra_0> ".join(data['response']) + " <extra_0> "},
]
print(messages)
conversation_str = tokenizer.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=False
)

input_ids = tokenizer.encode(
    conversation_str, 
    return_tensors="pt",
    add_special_tokens=True
).to(model.device)

outputs = model(input_ids=input_ids)

step_sep_id = tokenizer.encode("<extra_0>", add_special_tokens=True)[0]
print(step_sep_id)

token_masks = (input_ids == step_sep_id)
# print(torch.nonzero(token_masks, as_tuple=True))
step_reward = make_step_rewards(outputs[0], token_masks)
print(step_reward)  # [[1.0, 0.1904296875, 0.9765625, 1.0]]

model.save_pretrained(f"{args.new_model}")
# unmask = (input_ids != step_sep_id)
# unmask = torch.nonzero(unmask, as_tuple=True)
# print(tokenizer.decode(input_ids[unmask]))
# print(tokenizer.decode(input_ids.tolist()))


# model.save_pretrained('Qwen2.5-Math-7B-PRM-Three')
# model.save_pretrained('Qwen3-PRM-4B')