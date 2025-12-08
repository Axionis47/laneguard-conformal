"""Predict road pixels from RGB frames using a local checkpoint."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from roadseg.checkpoints import load_checkpoint
from roadseg.data import preprocess
from roadseg.projection import project


def rgb_image(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[-1] != 3
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected an RGB uint8 array of shape (height, width, 3)")
    if min(image.shape) == 0:
        raise ValueError("Empty image")
    return Image.fromarray(image)


class InferencePipeline:
    def __init__(self, model_path: str | Path, device: str = "cpu"):
        model, _ = load_checkpoint(model_path)
        self.model = model.to(device)
        self.device = device

    @torch.inference_mode()
    def predict(self, image: Image.Image | np.ndarray) -> dict[str, np.ndarray]:
        """Return binary masks, an RGB overlay, a BEV visualization and its validity mask."""
        frame = rgb_image(image)
        config = self.model.config
        pixels = preprocess(frame, config.image_size).unsqueeze(0).to(self.device)
        logits = self.model(pixels)[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Model produced non-finite logits")
        labels = logits.argmax(0).byte().cpu().numpy()
        mask = np.array(Image.fromarray(labels).resize(frame.size, Image.Resampling.NEAREST))

        # Project at the true frame aspect ratio, after undoing the model's resize.
        bev, valid, preview = project(mask, config)
        return {
            "mask": mask,
            "overlay": overlay_mask(np.asarray(frame), mask),
            "bev_mask": bev,
            "bev_valid": valid,
            "bev_vis": preview,
        }


def overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a green tint only to road pixels."""
    output = image.copy()
    road = mask == 1
    output[road] = np.rint(image[road] * 0.6 + (0, 102, 0))
    return output
