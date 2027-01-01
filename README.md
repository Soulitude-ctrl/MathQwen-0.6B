# MathQwen-0.6B

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![Qwen](https://img.shields.io/badge/Qwen3-0.6B--Base-615CED?logo=qwen&logoColor=white)](https://huggingface.co/Qwen/Qwen3-0.6B-Base)

![MathQwen-0.6B](./outputs_full/banner.png)

**MathQwen-0.6B** is a small language model for English math word problems and everyday instructions.
It was fine-tuned on [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) using 69,888 examples
from [Qwen4-35B-A3B-Math-Distill](https://huggingface.co/datasets/Soulitude/Qwen4-35B-A3B-Math-Distill)
and [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned).

- **Language:** Multilingual
- **License:** [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **Base Model:** Qwen/Qwen3-0.6B-Base

This repository contains the model's training code. The model weights are hosted
on [Soulitude/MathQwen-0.6B-GGUF](https://huggingface.co/Soulitude/MathQwen-0.6B-GGUF)

## Project structure

```text
MathQwen/
├── data/
│   ├── train.jsonl          # Training set
│   └── val.jsonl            # Validation set
├── Qwen3-0.6B-Base/         # Base model
├── outputs_full/            # Full SFT model
├── outputs_lora/            # LoRA SFT model
├── dataset.py               # Data Loading and Preprocessing
├── lora.py                  # LoRA Implementation and Weight Merging
├── train.py                 # Model Training and Validation
├── generate.py              # Model Inference and Generation
├── .gitignore      
├── README.md               
└── requirements.txt         # Python dependencies
```

## Dataset

MathQwen-0.6B was fine-tuned on a mixture of mathematical reasoning and general instruction-following datasets.

| Dataset                                                                                            | Purpose                       |
|----------------------------------------------------------------------------------------------------|-------------------------------|
| [Qwen4-35B-A3B-Math-Distill](https://huggingface.co/datasets/Soulitude/Qwen4-35B-A3B-Math-Distill) | Mathematical reasoning        |
| [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)                             | General instruction following |

Each sample is structured as a single-turn conversation between a user and an assistant.

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Lucy plans to purchase potato chips for a party. Ten people will be at the party, including Lucy. The potato chips cost 25 cents per pound. How much will Lucy pay (in dollars) for the potato chips if she wants each person to get 1.2 pounds?"
    },
    {
      "role": "assistant",
      "content": "**Step 1: Find the total pounds of chips needed.**\n\n10 people × 1.2 pounds per person = 12 pounds\n\nThis tells us how many pounds of potato chips Lucy must buy.\n\n**Step 2: Convert the price to dollars.**\n\n25 cents = $0.25 per pound\n\n**Step 3: Multiply total pounds by the price per pound.**\n\n12 pounds × $0.25 per pound = $3.00\n\nSo Lucy pays three dollars for the chips.\n\n\\boxed{3}"
    }
  ]
}

```

Only assistant response tokens, including the EOS token, contribute to the training loss.

## Training Configuration

| Hyperparameter              | Full SFT | LoRA (r=16, α=32) |
|-----------------------------|----------|-------------------|
| Epochs                      | 2        | 2                 |
| Batch Size                  | 1        | 4                 |
| Gradient Accumulation Steps | 16       | 4                 |
| Effective Batch Size        | 16       | 16                |
| Learning Rate               | 2e-5     | 1e-4              |
| Minimum Learning Rate       | 2e-6     | 1e-5              |
| Optimizer                   | AdamW    | AdamW             |
| LR Scheduler                | Cosine   | Cosine            |
| Warmup Ratio                | 5%       | 5%                |
| Weight Decay                | 0        | 0                 |
| Mixed Precision             | BF16     | BF16              |

## Examples

### Mathematical Reasoning

**User**

> Maya buys 3 packs of 8 pencils and gives away 5 pencils. How many pencils does she have left?

**MathQwen-0.6B**

> **Step 1: Find the total number of pencils Maya buys.**
>
> 3 × 8 = 24
>
> She has 3 packs, and each pack holds 8 pencils, so 24 pencils in all.
>
> **Step 2: Subtract the pencils she gave away.**
>
> 24 − 5 = 19
>
> She gave away 5 pencils, so take them away from the total.
>
> **Answer:** Maya has 19 pencils left.
>
> \\(\boxed{19}\\)

### Creative Writing

**User**

> Write a one-sentence bedtime story about a capybara who wants to visit the moon.

**MathQwen-0.6B**

> Once a curious baby capybara dreams of soaring to the moon to explore its vast expanse, but must wait for the perfect
> moment when its tiny siblings grow big enough to join its journey.

### Text Rewriting

**User**

> Rewrite the following sentence to make it more concise: Learning a new language opens the door to a world of opportunities.

**MathQwen-0.6B**

> Language learning opens doors to opportunities.
