import torch
from torch import nn


TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()

        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

        device = base.weight.device
        self.lora_A = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=device,
            dtype=torch.float32,
        )
        self.lora_B = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=device,
            dtype=torch.float32,
        )

        nn.init.zeros_(self.lora_B.weight)
        self.train(base.training)

    def forward(self, x: torch.Tensor):
        output = self.base(x)
        x = self.dropout(x.to(self.lora_A.weight.dtype))
        update = self.lora_B(self.lora_A(x)) * self.scale

        return output + update.to(output.dtype)


def apply_lora(
    model: nn.Module,
    rank=16,
    alpha=32,
    dropout=0.05,
    target_modules=TARGET_MODULES,
):
    if any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError("LoRA is already applied.")

    targets = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear) and name.split(".")[-1] in target_modules
    }

    if not targets:
        raise ValueError("No matching linear layers found.")

    model.requires_grad_(False)

    for name, layer in targets.items():
        model.set_submodule(name, LoRALinear(layer, rank, alpha, dropout))

    return model


@torch.no_grad()
def merge_lora(model: nn.Module):
    model.eval()

    for name, layer in list(model.named_modules()):
        if not isinstance(layer, LoRALinear):
            continue

        # W = W + (alpha / rank) * B @ A. Round to the base dtype only once.
        weight = layer.base.weight

        with torch.autocast(device_type=weight.device.type, enabled=False):
            delta = layer.lora_B.weight.float() @ layer.lora_A.weight.float()
            weight.copy_(weight.float().add_(delta, alpha=layer.scale))

        model.set_submodule(name, layer.base)

    return model
