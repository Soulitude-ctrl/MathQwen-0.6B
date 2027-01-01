import json
from pathlib import Path

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class SFTDataset(Dataset):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, data_path: str | Path):
        self.tokenizer = tokenizer

        with open(data_path, encoding="utf-8") as file:
            self.samples = [json.loads(line)["messages"] for line in file]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        user, assistant = self.samples[index]

        prompt_ids = self.tokenizer.apply_chat_template(
            [user],
            add_generation_prompt=True,
            return_dict=False,
        )

        answer_ids = self.tokenizer.encode(
            assistant["content"],
            add_special_tokens=False,
        )
        answer_ids.append(self.tokenizer.eos_token_id)

        input_ids = prompt_ids + answer_ids

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + answer_ids,
        }
