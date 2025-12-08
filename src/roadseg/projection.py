"""Map the road mask to a flat ground plane with approximate camera intrinsics."""

import numpy as np

from roadseg.config import Config


def project(mask: np.ndarray, config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a top-down road mask, visible cells and an RGB preview."""
    h, w = mask.shape
    rows, cols = config.bev_output_size
    # Positive x points right. The first row represents the far edge.
    x, y = np.meshgrid(
        np.linspace(*config.bev_x_range, cols), np.linspace(*config.bev_y_range[::-1], rows)
    )
    sin, cos = np.sin(config.camera_pitch), np.cos(config.camera_pitch)
    depth = y * cos + config.camera_height * sin
    depth[depth <= 0] = np.nan
    focal = 0.8 * w
    u = w / 2 + focal * x / depth
    v = h / 2 + focal * (config.camera_height * cos - y * sin) / depth

    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    top = np.zeros((rows, cols), dtype=np.uint8)
    top[valid] = mask[
        np.rint(v[valid]).astype(int).clip(0, h - 1), np.rint(u[valid]).astype(int).clip(0, w - 1)
    ]
    preview = np.full((rows, cols, 3), 48, dtype=np.uint8)
    preview[top == 1] = (0, 200, 90)
    preview[~valid] = (12, 12, 12)
    return top, valid, preview
