import pytest
import torch

from roadseg.config import Config
from roadseg.data import BDDDrivableDataset
from roadseg.metrics import IoUMeter


def test_resize_and_flip_preserve_pixel_and_label_alignment(dataset):
    config = Config(data_root=str(dataset), image_size=(32, 96))
    image, mask = BDDDrivableDataset(config, "val")[0]
    # The red, black and unlabeled stripes each occupy one third of the frame.
    torch.testing.assert_close(
        image[:, 8, 8], torch.tensor([2.249, -2.036, -1.804]), atol=0.03, rtol=0
    )
    expected = torch.tensor([1, 0, 255]).repeat_interleave(32).expand(32, -1)
    torch.testing.assert_close(mask, expected)

    torch.manual_seed(0)  # The first random draw selects a horizontal flip.
    flipped, labels = BDDDrivableDataset(config, "train")[0]
    torch.testing.assert_close(flipped, image.flip(-1))
    torch.testing.assert_close(labels, mask.flip(-1))


def test_missing_or_corrupt_pair_never_uses_the_next_frame(dataset):
    config = Config(data_root=str(dataset))
    (dataset / "images/val/0.jpg").write_bytes(b"broken")
    with pytest.raises(ValueError, match="0.jpg"):
        BDDDrivableDataset(config, "val")[0]
    (dataset / "labels/val/1_train_id.png").unlink()
    with pytest.raises(ValueError, match="1 missing masks"):
        BDDDrivableDataset(config, "val")


def test_iou_uses_global_pixel_counts_and_ignores_void():
    meter = IoUMeter()
    meter.update(torch.tensor([[[1, 0, 0, 1]]]), torch.tensor([[[1, 1, 0, 255]]]))
    meter.update(torch.tensor([[[1, 1]]]), torch.tensor([[[1, 0]]]))
    assert meter.compute() == {
        "num_samples": 2,
        "drivable_iou": 2 / 4,
        "background_iou": 1 / 3,
        "mean_iou": pytest.approx(5 / 12),
    }


def test_absent_class_does_not_lower_mean_iou():
    meter = IoUMeter()
    background = torch.zeros((1, 2, 2), dtype=torch.long)
    meter.update(background, background)
    scores = meter.compute()
    assert scores["drivable_iou"] is None
    assert scores["mean_iou"] == 1
