"""Accumulate binary intersection over union across the entire dataset."""

import torch

from roadseg.config import IGNORE_INDEX


class IoUMeter:
    def __init__(self) -> None:
        self.matrix = torch.zeros(2, 2, dtype=torch.long)
        self.num_samples = 0

    def update(self, predictions: torch.Tensor, labels: torch.Tensor) -> None:
        if predictions.shape != labels.shape or labels.ndim != 3:
            raise ValueError("Expected matching batches of masks with shape (batch, height, width)")
        valid = labels != IGNORE_INDEX
        # Rows are reference classes, columns are predictions.
        codes = (2 * labels + predictions)[valid]
        self.matrix += torch.bincount(codes.cpu(), minlength=4).reshape(2, 2)
        self.num_samples += labels.shape[0]

    def compute(self) -> dict:
        intersection = self.matrix.diagonal()
        union = self.matrix.sum(0) + self.matrix.sum(1) - intersection
        scores = [
            i / u if u else None for i, u in zip(intersection.tolist(), union.tolist(), strict=True)
        ]
        present = [score for score in scores if score is not None]
        if not present:
            raise ValueError("No labeled pixels to evaluate")
        return {
            "num_samples": self.num_samples,
            "background_iou": scores[0],
            "drivable_iou": scores[1],
            "mean_iou": sum(present) / len(present),
        }
