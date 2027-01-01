import math
import random
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from dataset import SFTDataset
from lora import apply_lora, merge_lora

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "Qwen3-0.6B-Base"
TRAIN_FILE = ROOT / "data" / "train.jsonl"
VAL_FILE = ROOT / "data" / "val.jsonl"
TRAIN_MODE = "full"  # "full" or "lora"
OUTPUT_DIR = ROOT / f"outputs_{TRAIN_MODE}"

SEED = 42
EPOCHS = 2
BATCH_SIZE = 1 if TRAIN_MODE == "full" else 4
ACCUM_STEPS = 16 if TRAIN_MODE == "full" else 4
LEARNING_RATE = 2e-5 if TRAIN_MODE == "full" else 1e-4
MIN_LEARNING_RATE = 0.1 * LEARNING_RATE
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
LORA = dict(rank=16, alpha=32, dropout=0.05)


def make_batches(tokenizer: PreTrainedTokenizerBase, path: str | Path):
    samples = sorted(
        SFTDataset(tokenizer, path),
        key=lambda s: len(s["input_ids"]),
        reverse=True,
    )

    if not samples:
        raise ValueError(f"Empty dataset: {path}")

    padding = {
        "input_ids": tokenizer.pad_token_id,
        "attention_mask": 0,
        "labels": -100,
    }

    batches = []
    for group in batched(samples, BATCH_SIZE):
        width = math.ceil(len(group[0]["input_ids"]) / 8) * 8
        batch = {
            key: torch.tensor(
                [s[key] + [pad] * (width - len(s[key])) for s in group]
            )
            for key, pad in padding.items()
        }
        num_tokens = (batch["labels"][:, 1:] != -100).sum().item()
        batches.append((batch, num_tokens))

    return batches


def loss_sum(model: PreTrainedModel, batch: dict[str, torch.Tensor]):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(
            input_ids=batch["input_ids"].cuda(),
            attention_mask=batch["attention_mask"].cuda(),
            use_cache=False,
        ).last_hidden_state

        # Predict only supervised tokens, in chunks to limit vocabulary logits in memory.
        targets = batch["labels"].cuda()[:, 1:]
        mask = targets != -100

        return F.linear_cross_entropy(
            hidden[:, :-1][mask],
            model.lm_head.weight,
            targets[mask],
            reduction="sum",
            options=torch.nn.LinearCrossEntropyOptions(
                batch_chunk_size=256,
                chunking_method=None,
            ),
        ).float()


def train_step(
        model: PreTrainedModel,
        group: tuple[tuple[dict[str, torch.Tensor], int], ...],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
):
    # Weight each answer token equally, including in a partial final group.
    tokens = sum(count for _, count in group)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")

    for batch, _ in group:
        loss = loss_sum(model, batch)
        (loss / tokens).backward()
        total += loss.detach()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM,
        error_if_nonfinite=True,
    )

    optimizer.step()
    scheduler.step()

    return total.item() / tokens


@torch.no_grad()
def validate(model: PreTrainedModel, batches):
    model.eval()
    total = torch.zeros((), device="cuda")
    tokens = 0

    for batch, count in tqdm(batches, desc="Validation"):
        total += loss_sum(model, batch)
        tokens += count

    return total.item() / tokens


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Choose a new OUTPUT_DIR to avoid overwritting {OUTPUT_DIR}")

    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    train_batches = make_batches(tokenizer, TRAIN_FILE)
    val_batches = make_batches(tokenizer, VAL_FILE)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        attn_implementation="sdpa",
        use_kernels=False,
    )

    if TRAIN_MODE == "lora":
        model = apply_lora(model, **LORA)
    else:
        model.requires_grad_(True)

    model.cuda()
    model.activation_checkpointing_enable(
        activation_checkpointing_kwargs={"use_reentrant": False},
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    count = sum(p.numel() for p in trainable)
    print(f"Mode: {TRAIN_MODE} | Trainable: {count:,}/{total:,} ({count / total:.2%})")

    optimizer = torch.optim.AdamW(
        trainable,
        lr=LEARNING_RATE,
        weight_decay=0.0,
        fused=True,
    )

    steps_per_epoch = math.ceil(len(train_batches) / ACCUM_STEPS)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
    min_lr_ratio = MIN_LEARNING_RATE / LEARNING_RATE

    def lr_lambda(step: int):
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = math.inf
    best_weights = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(train_batches)

        progress = tqdm(
            batched(train_batches, ACCUM_STEPS),
            total=steps_per_epoch,
            desc=f"Epoch {epoch}/{EPOCHS}",
        )

        for group in progress:
            loss = train_step(model, group, optimizer, scheduler)
            progress.set_postfix(loss=loss, lr=scheduler.get_last_lr()[0])

        optimizer.zero_grad(set_to_none=True)
        val_loss = validate(model, val_batches)
        print(f"Epoch {epoch} | Validation loss: {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            # Keep only trainable weights on CPU until training finishes.
            best_weights = [p.detach().cpu() for p in trainable]

    if best_weights is None:
        raise RuntimeError("No valid validation loss.")

    with torch.no_grad():
        for param, weight in zip(trainable, best_weights):
            param.copy_(weight)

    print(f"Best epoch: {best_epoch} | Validation loss: {best_loss:.4f}")
    model.activation_checkpointing_disable()
    if TRAIN_MODE == "lora":
        model = merge_lora(model)
    model.config.use_cache = True

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
