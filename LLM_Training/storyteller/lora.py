"""LoRA (Low-Rank Adaptation), applied to a real trained model.

Extends genai_platform_engineer.ipynb's §3a `LoRALinear` (there, applied to a single
random 1024x1024 nn.Linear with no downstream task) to a real GPT's attention
projections, introduced in 14_finetuning_sft.ipynb. Not one of this course's five
canonical from-scratch components, but needed here and again in 15_finetuning_rl.ipynb,
which loads checkpoints/sft_model.pt back into a LoRA-wrapped architecture built the
same way -- so it lives here rather than being re-pasted in both notebooks.
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear: freezes its weight, adds a trainable low-rank
    update `B @ A` (rank r) alongside it. Forward pass: base(x) + scaling * (x @ A^T @ B^T)."""

    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_features, out_features = base.in_features, base.out_features
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.randn(r, in_features, device=device, dtype=dtype) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, device=device, dtype=dtype))  # B=0: no-op initially
        self.scaling = alpha / r

    def forward(self, x):
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * lora_out


def apply_lora(model, target_names=("qkv", "proj"), r=8, alpha=16):
    """Replace every nn.Linear submodule whose attribute name is in `target_names`
    (by default, the attention projections) with a LoRALinear wrapping it, in place.
    Returns the list of newly-created trainable LoRA parameters."""
    lora_params = []
    for block in model.blocks:
        for name in target_names:
            if hasattr(block.attn, name) and isinstance(getattr(block.attn, name), nn.Linear):
                wrapped = LoRALinear(getattr(block.attn, name), r=r, alpha=alpha)
                setattr(block.attn, name, wrapped)
                lora_params += [wrapped.lora_A, wrapped.lora_B]
    return lora_params
