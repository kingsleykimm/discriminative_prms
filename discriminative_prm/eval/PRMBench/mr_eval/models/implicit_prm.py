import torch
import torch.nn.functional as F
from accelerate import Accelerator
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.nn.utils.rnn import pad_sequence

from ..utils.log_utils import get_logger
from ..utils.utils import *
from ..utils.model_utils import remove_step_prefix
from .abstract_model import prm

logger = get_logger(__name__)

# Common end-of-turn tokens for various model families
_END_OF_TURN_TOKENS = [
    "<|im_end|>",
    "<|eot_id|>",
    "<|start_header_id|>assistant<|end_header_id|>",
    "<|end|>",
    "</s>",
]


class ImplicitPRM(prm):
    """
    Implicit Process Reward Model that scores reasoning steps by comparing
    log-probability ratios between a finetuned policy model and a reference
    (base) model. Both models must share the same tokenizer.
    """

    def __init__(
        self,
        pretrained,
        ref_pretrained,
        redundancy_threshold="0.0",
        validity_threshold="0.5",
        reward_coef="0.001",
    ) -> None:
        super().__init__(
            validity_threshold=float(validity_threshold),
            redundancy_threshold=float(redundancy_threshold),
        )
        self.reward_coef = float(reward_coef)

        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained, trust_remote_code=True
        )
        if not self.tokenizer.pad_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            pretrained,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).eval()

        self.ref_model = AutoModelForCausalLM.from_pretrained(
            ref_pretrained,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).eval()

        self.accelerator = Accelerator()
        self.step_separator = "\n\n"

    def to(self, device):
        self.model = self.model.to(device)
        self.ref_model = self.ref_model.to(device)
        return self

    def _strip_end_tokens(self, text):
        """Strip common end-of-turn tokens from the end of text."""
        text = text.strip()
        for token in _END_OF_TURN_TOKENS:
            if text.endswith(token):
                text = text[: -len(token)]
                break
        return text

    def getitem_function(self, meta_data, index):
        data_idx = meta_data[index]["idx"]
        steps = meta_data[index]["steps"]
        question = meta_data[index]["question"]

        # Clean step prefixes and re-format to match training data format
        cleaned_steps = []
        for i, step in enumerate(steps):
            cleaned = remove_step_prefix(step)
            cleaned_steps.append(f"Step {i + 1}: {cleaned}")

        # Build full conversation and tokenize
        full_response = self.step_separator.join(cleaned_steps)
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": full_response},
        ]
        input_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )

        # Find step boundary positions by tokenizing prefixes.
        # For step_num k, the boundary is the token position at the end of
        # steps[:k] in the conversation. step_num=0 marks the response start.
        step_boundaries = []
        for step_num in range(len(cleaned_steps) + 1):
            prefix_response = self.step_separator.join(cleaned_steps[:step_num])
            prefix_messages = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": prefix_response},
            ]
            prefix_str = self.tokenizer.apply_chat_template(
                prefix_messages, tokenize=False, add_generation_prompt=False
            )

            # For non-final steps, strip end-of-turn tokens since they only
            # appear at the very end of the full conversation.
            if step_num != len(cleaned_steps):
                prefix_str = self._strip_end_tokens(prefix_str)

            # Add step separator between intermediate steps
            if 0 < step_num < len(cleaned_steps):
                prefix_str += self.step_separator

            prefix_ids = self.tokenizer.encode(
                prefix_str, add_special_tokens=False
            )
            step_boundaries.append(len(prefix_ids) - 2)

        # Label mask: 0 for prompt tokens, 1 for response tokens
        response_start = max(step_boundaries[0], 0)
        label_mask = torch.zeros(len(input_ids), dtype=torch.long)
        label_mask[response_start:] = 1

        return dict(
            idx=data_idx,
            input_ids=torch.tensor(input_ids),
            special_tokens=torch.tensor(step_boundaries),
            label_mask=label_mask,
        )

    def _get_logps(self, model, input_ids, attention_mask, labels):
        """Compute per-token log probabilities for next-token prediction."""
        logits = model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits
        shifted_labels = labels[:, 1:].clone().long()
        shifted_logits = logits[:, :-1, :]
        shifted_labels[shifted_labels == -100] = 0
        per_token_logps = torch.gather(
            shifted_logits.log_softmax(-1),
            dim=2,
            index=shifted_labels.unsqueeze(2),
        ).squeeze(2)
        loss_mask = labels[:, 1:] != -100
        per_token_logps = per_token_logps * loss_mask
        return per_token_logps

    def respond(self, dataloader) -> None:
        self.model, self.ref_model, dataloader = self.accelerator.prepare(
            self.model, self.ref_model, dataloader
        )
        self.accelerator.wait_for_everyone()
        self.model.eval()
        self.ref_model.eval()

        progress_bar = tqdm_rank0(len(dataloader), desc="ImplicitPRM Responding")
        if len(dataloader) == 0:
            self.accelerator.wait_for_everyone()
            return

        with torch.no_grad():
            for _, batch in enumerate(dataloader):
                idx = batch["idx"]
                input_ids = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                special_tokens_list = batch["special_tokens"]
                label_mask_list = batch["label_mask"]

                device = input_ids.device
                bs = input_ids.size(0)
                seq_len = input_ids.size(1)

                # Labels = input_ids with padding positions set to -100
                labels = input_ids.clone()
                labels[attention_mask == 0] = -100

                # Pad special_tokens to (bs, max_num_boundaries)
                special_tokens = pad_sequence(
                    special_tokens_list, padding_value=-100, batch_first=True
                ).to(device)

                # Pad label_mask and align to seq_len (handles truncation)
                label_mask = pad_sequence(
                    label_mask_list, padding_value=0, batch_first=True
                ).to(device)
                if label_mask.size(1) < seq_len:
                    label_mask = F.pad(
                        label_mask, (0, seq_len - label_mask.size(1)), value=0
                    )
                elif label_mask.size(1) > seq_len:
                    label_mask = label_mask[:, :seq_len]

                # Forward through both models
                policy_logps = self._get_logps(
                    self.model, input_ids, attention_mask, labels
                )
                ref_logps = self._get_logps(
                    self.ref_model, input_ids, attention_mask, labels
                )

                # Log-prob ratio masked to response tokens only
                raw_reward = (policy_logps - ref_logps) * label_mask[:, 1:]

                # Scale and cumulative sum
                cum_reward = (self.reward_coef * raw_reward).cumsum(-1)

                # Gather cumulative reward at step boundaries.
                # [:, 1:] skips the first boundary (response start).
                cur_index = torch.where(
                    special_tokens == -100,
                    torch.zeros_like(special_tokens),
                    special_tokens,
                ).to(device)

                max_valid_idx = cum_reward.size(1) - 1
                gather_indices = cur_index[:, 1:]
                out_of_range = gather_indices > max_valid_idx
                gather_indices = gather_indices.clamp(0, max_valid_idx)
                step_cum_rewards = cum_reward.gather(
                    dim=-1, index=gather_indices
                )

                # Valid step mask (not padding and not truncated)
                step_mask = (special_tokens[:, 1:] != -100) & (~out_of_range)

                # Per-step reward = difference of consecutive cumulative rewards
                step_rewards = step_cum_rewards - torch.cat(
                    [
                        torch.zeros(bs, 1, device=device),
                        step_cum_rewards[:, :-1],
                    ],
                    dim=-1,
                )

                for i in range(bs):
                    idx_item = idx[i]
                    try:
                        valid = step_mask[i]
                        scores = step_rewards[i][valid].cpu().tolist()
                        # Sigmoid maps log-ratio scores to [0, 1]
                        step_level_validity_scores = [
                            torch.sigmoid(torch.tensor(s)).item()
                            for s in scores
                        ]
                        score_dict = dict(
                            step_level_validity_scores=step_level_validity_scores,
                            step_level_validity_labels=[
                                item > self.validity_threshold
                                for item in step_level_validity_scores
                            ],
                        )
                        res = dict(scores=score_dict, idx=idx_item)
                    except Exception as e:
                        logger.error(
                            f"Error in processing idx: {idx[i]}: {e}"
                        )
                        res = dict(scores=dict(), idx=idx_item, validity=False)

                    dataloader.dataset.store_results(res)

                if progress_bar is not None:
                    progress_bar.update(1)

        self.accelerator.wait_for_everyone()
