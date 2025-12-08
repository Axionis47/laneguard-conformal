"""Identical RGB preprocessing for training, evaluation and inference."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from roadseg.config import IGNORE_INDEX, Config

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    """Resize an RGB image to (height, width) and apply ImageNet normalization."""
    resized = image.resize(size[::-1], Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    return torch.from_numpy((pixels - MEAN) / STD).permute(2, 0, 1).contiguous()


def road_labels(mask: np.ndarray) -> torch.Tensor:
    if mask.ndim != 2 or np.any(((mask < 0) | (mask > 18)) & (mask != IGNORE_INDEX)):
        raise ValueError("Expected Cityscapes train IDs 0 through 18 or 255")
    labels = (mask == 0).astype(np.int64)
    labels[mask == IGNORE_INDEX] = IGNORE_INDEX
    return torch.from_numpy(labels)


class BDDDrivableDataset(Dataset):
    def __init__(self, config: Config, split: str):
        self.images_dir = Path(config.data_root) / "images" / split
        self.masks_dir = Path(config.data_root) / "labels" / split
        self.size = config.image_size
        self.augment = split == "train"
        limit = config.train_limit if self.augment else config.val_limit
        for folder in (self.images_dir, self.masks_dir):
            if not folder.is_dir():
                raise FileNotFoundError(f"Dataset directory missing: {folder}")
        images = {p.stem for p in self.images_dir.glob("*.jpg")}
        masks = {
            p.name.removesuffix("_train_id.png") for p in self.masks_dir.glob("*_train_id.png")
        }
        if not images or not masks:
            raise ValueError(f"No image/mask pairs in {self.images_dir} and {self.masks_dir}")
        if images != masks:
            raise ValueError(
                f"Unpaired BDD100K files: {len(images - masks)} missing masks, "
                f"{len(masks - images)} missing images (e.g. {min(images ^ masks)})"
            )
        self.samples = sorted(images)[:limit]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.samples[index]
        image_path = self.images_dir / f"{stem}.jpg"
        mask_path = self.masks_dir / f"{stem}_train_id.png"
        try:
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size or len(mask.getbands()) != 1:
                    raise ValueError(
                        "Expected a single-channel train-ID mask matching the image size"
                    )
                pixels = preprocess(image.convert("RGB"), self.size)
                labels = road_labels(
                    np.asarray(mask.resize(self.size[::-1], Image.Resampling.NEAREST))
                )
                if self.augment and torch.rand(()).item() < 0.5:
                    return pixels.flip(-1), labels.flip(-1)
                return pixels, labels
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid dataset pair {image_path}, {mask_path}: {exc}") from exc


def make_loader(config: Config, split: str) -> DataLoader:
    return DataLoader(
        BDDDrivableDataset(config, split),
        batch_size=config.batch_size,
        shuffle=split == "train",
        num_workers=config.num_workers,
    )
