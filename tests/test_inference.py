import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import SegformerConfig

from roadseg.checkpoints import load_checkpoint, save_checkpoint
from roadseg.cli import main
from roadseg.config import Config
from roadseg.inference import InferencePipeline
from roadseg.model import SegFormerLoRA
from roadseg.projection import project


def test_cli_uses_saved_classifier_and_geometry(dataset, capsys):
    cfg = Config(image_size=(64, 96), bev_output_size=(16, 30), lora_r=3)
    model = SegFormerLoRA(cfg, architecture=SegformerConfig())
    with torch.no_grad():
        classifier = model.model.decode_head.classifier
        classifier.weight.zero_()
        classifier.bias.copy_(torch.tensor([-2.0, 2.0]))
    checkpoint = dataset / "model.pt"
    save_checkpoint(checkpoint, model)
    frame = dataset / "frame.png"
    Image.new("RGB", (157, 71), (10, 20, 30)).save(frame)
    output = dataset / "results"
    argv = ["predict", str(frame), "--checkpoint", str(checkpoint), "--output-dir", str(output)]
    # Equal amounts of road and background, with the final third ignored.
    main(["evaluate", "--data-root", ".", "--checkpoint", str(checkpoint)])
    scores = json.loads(capsys.readouterr().out)
    assert scores["drivable_iou"] == 0.5
    assert scores["loss"] == pytest.approx(np.logaddexp(-2, 2))
    main(argv)
    with Image.open(output / "mask.png") as mask, Image.open(output / "overlay.png") as overlay:
        assert mask.size == overlay.size == (157, 71)
        assert mask.getextrema() == (255, 255)
        assert overlay.getpixel((0, 0)) == (6, 114, 18)
    with Image.open(output / "bev_valid.png") as valid, Image.open(output / "bev_mask.png") as bev:
        assert valid.size == (30, 16)
        assert valid.getextrema() == (0, 255)
        np.testing.assert_array_equal(bev, valid)
    with pytest.raises(SystemExit):
        main(argv)
    assert "exists" in capsys.readouterr().err


def test_invalid_weights_never_produce_a_prediction(tmp_path):
    path = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError, match="missing.pt"):
        load_checkpoint(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        load_checkpoint(path)
    torch.save({"wrong": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="complete RoadSeg checkpoint"):
        load_checkpoint(path)
    save_checkpoint(path, SegFormerLoRA(Config(), architecture=SegformerConfig()))
    payload = torch.load(path, weights_only=True)
    del payload["model_state_dict"]["model.decode_head.classifier.bias"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Missing key"):
        InferencePipeline(path)


def test_projection_excludes_both_edges_and_respects_camera_pose():
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[48, 50] = 1  # height 1 m, depth 10 m, focal length 80 px
    config = Config(
        camera_pitch=0,
        camera_height=1,
        bev_output_size=(2, 3),
        bev_x_range=(-10, 10),
        bev_y_range=(5, 10),
    )
    top, valid, preview = project(mask, config)
    np.testing.assert_array_equal(valid, [[0, 1, 0], [0, 1, 0]])
    np.testing.assert_array_equal(top, [[0, 1, 0], [0, 0, 0]])
    assert not np.array_equal(preview[1, 0], preview[1, 1])
    assert not project(mask, replace(config, camera_height=2))[0].any()
    assert not project(mask, replace(config, camera_pitch=0.25))[0].any()
