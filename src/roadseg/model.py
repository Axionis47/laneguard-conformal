"""SegFormer with a frozen encoder and optional LoRA adapters."""

from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from roadseg.config import Config


class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, config: Config):
        super().__init__()
        self.original = original
        self.scale = config.lora_alpha / config.lora_r
        down = nn.Linear(original.in_features, config.lora_r, bias=False)
        up = nn.Linear(config.lora_r, original.out_features, bias=False)
        nn.init.zeros_(up.weight)
        # Keep the layer names used in saved checkpoints.
        self.lora = nn.Sequential(
            OrderedDict(lora_A=down, dropout=nn.Dropout(config.lora_dropout), lora_B=up)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original(x) + self.lora(x) * self.scale


def inject_adapters(encoder: nn.Module, config: Config) -> None:
    targets = set(config.lora_target_modules)
    matched = set()
    for name, layer in list(encoder.named_modules()):
        parent, _, attr = name.rpartition(".")
        if attr in targets and isinstance(layer, nn.Linear):
            setattr(encoder.get_submodule(parent), attr, LoRALinear(layer, config))
            matched.add(attr)
    if missing := targets - matched:
        raise ValueError(f"Unknown LoRA target modules: {sorted(missing)}")


class SegFormerLoRA(nn.Module):
    def __init__(self, config: Config, *, architecture: SegformerConfig | None = None):
        super().__init__()
        self.config = config
        if architecture is None:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                config.model_name,
                revision="7a91500a7086b805eeb868719ea5542a3e0bdeb3",
                num_labels=2,
                ignore_mismatched_sizes=True,
                weights_only=True,
            )
        else:
            if architecture.num_labels != 2:
                raise ValueError("The checkpoint must have a binary segmentation head")
            self.model = SegformerForSemanticSegmentation(architecture)
        self.model.segformer.requires_grad_(False)
        if not config.head_only:
            inject_adapters(self.model.segformer, config)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return two logits per pixel at the input resolution."""
        logits = self.model(pixel_values=pixels, return_dict=True).logits
        return F.interpolate(logits, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
