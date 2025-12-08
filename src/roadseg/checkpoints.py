"""Load local weights strictly and save complete training checkpoints atomically."""

import os
import pickle
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers import SegformerConfig

from roadseg.config import Config
from roadseg.model import SegFormerLoRA


def load_checkpoint(path: str | Path) -> tuple[SegFormerLoRA, dict]:
    """Restore the model offline. Return the remaining state for training resume."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        required = {"model_state_dict", "config", "architecture"}
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError(
                "Expected a complete RoadSeg checkpoint with model settings and weights"
            )
        metadata = state.pop("config")
        if (
            not {"image_size", "lora_r", "lora_alpha", "lora_target_modules", "head_only"}
            <= metadata.keys()
        ):
            raise ValueError("Incomplete image or LoRA settings")
        architecture = SegformerConfig.from_dict(state.pop("architecture"))
        model = SegFormerLoRA(Config.from_dict(metadata), architecture=architecture)
        model.load_state_dict(state.pop("model_state_dict"), strict=True)
        return model.eval(), state
    except (
        KeyError,
        AttributeError,
        EOFError,
        IndexError,
        RuntimeError,
        TypeError,
        ValueError,
        pickle.UnpicklingError,
    ) as exc:
        raise ValueError(f"Invalid checkpoint {path}: {str(exc)[:380]}") from exc


def save_checkpoint(path: Path, model: SegFormerLoRA, **training_state) -> None:
    payload = dict(
        model_state_dict=model.state_dict(),
        config=asdict(model.config),
        architecture=model.model.config.to_dict(),
        **training_state,
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
