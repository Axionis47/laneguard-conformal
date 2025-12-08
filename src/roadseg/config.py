"""Shared settings persisted alongside model weights."""

import math
import os
from dataclasses import dataclass, field, fields

IGNORE_INDEX = 255


@dataclass(frozen=True)
class Config:
    image_size: tuple[int, int] = (512, 512)
    model_name: str = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: tuple[str, ...] = ("query", "key", "value", "dense")
    head_only: bool = False

    data_root: str = field(
        default_factory=lambda: os.getenv("ADAS_DATA_ROOT", "data/bdd100k_seg/bdd100k/seg")
    )
    batch_size: int = 8
    num_workers: int = 0
    num_epochs: int = 10
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 5
    use_amp: bool = True
    seed: int = 42
    train_limit: int | None = None
    val_limit: int | None = None

    bev_output_size: tuple[int, int] = (200, 200)
    camera_height: float = 1.5
    camera_pitch: float = 0.05
    bev_x_range: tuple[float, float] = (-10.0, 10.0)
    bev_y_range: tuple[float, float] = (3.0, 50.0)

    def __post_init__(self) -> None:
        for key in ("batch_size", "num_epochs", "lora_r", "lora_alpha", "early_stopping_patience"):
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("learning_rate", "grad_clip_norm", "camera_height"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.num_workers < 0 or self.seed < 0:
            raise ValueError("num_workers and seed must be non-negative")
        if any(n is not None and n < 1 for n in (self.train_limit, self.val_limit)):
            raise ValueError("Dataset limits must be positive")
        if not 0 <= self.lora_dropout < 1 or not self.lora_target_modules:
            raise ValueError("Invalid LoRA dropout or target modules")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid weight_decay")
        for key, minimum in (("image_size", 32), ("bev_output_size", 1)):
            size = getattr(self, key)
            if len(size) != 2 or not all(isinstance(n, int) and n >= minimum for n in size):
                raise ValueError(f"{key} must be (height, width) with dimensions >= {minimum}")
        for lo, hi in (self.bev_x_range, self.bev_y_range):
            if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
                raise ValueError("BEV ranges must be finite and increasing")
        if self.bev_y_range[0] <= 0 or not math.isfinite(self.camera_pitch):
            raise ValueError("Check the forward distance and camera pitch")

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        args = {f.name: values[f.name] for f in fields(cls) if f.name in values}
        for name in (
            "image_size",
            "lora_target_modules",
            "bev_output_size",
            "bev_x_range",
            "bev_y_range",
        ):
            if name in args:
                args[name] = tuple(args[name])
        return cls(**args)
