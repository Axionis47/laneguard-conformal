"""Run the real model and image loader offline."""

import os

import numpy as np
import pytest
import torch
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
torch.set_num_threads(1)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for split in ("train", "val"):
        images, masks = tmp_path / "images" / split, tmp_path / "labels" / split
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        for i in range(2):
            pixels = np.zeros((16, 48, 3), dtype=np.uint8)
            pixels[:, :16, i] = 255
            Image.fromarray(pixels).save(images / f"{i}.jpg")
            mask = Image.new("L", (48, 16), 13)
            mask.paste(0, (0, 0, 16, 16))
            mask.paste(255, (32, 0, 48, 16))
            mask.save(masks / f"{i}_train_id.png")
    return tmp_path
