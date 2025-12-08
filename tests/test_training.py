import json
import shutil
from dataclasses import replace

import pytest
import torch
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from roadseg import training
from roadseg.checkpoints import load_checkpoint
from roadseg.cli import main
from roadseg.config import Config
from roadseg.model import SegFormerLoRA


def test_zero_init_preserves_logits_and_only_adapters_and_decoder_receive_gradients():
    cfg = Config(lora_r=2)
    torch.manual_seed(42)
    base = SegFormerLoRA(replace(cfg, head_only=True), architecture=SegformerConfig()).eval()
    torch.manual_seed(42)
    model = SegFormerLoRA(cfg, architecture=SegformerConfig()).eval()
    images = torch.rand(2, 3, 32, 64)
    logits = model(images)
    torch.testing.assert_close(logits, base(images))
    logits[:, 1].mean().backward()
    for name, param in model.named_parameters():
        assert (param.grad is not None) == (".lora." in name or ".decode_head." in name), name
    assert any(p.grad.abs().sum() > 0 for n, p in model.named_parameters() if ".lora_B." in n)
    assert model.model.decode_head.classifier.weight.grad.abs().sum() > 0


def test_resume_reproduces_uninterrupted_training_and_validation(dataset, monkeypatch, capsys):
    # Use a local 19-class checkpoint to exercise real classifier replacement.
    base = SegformerForSemanticSegmentation(SegformerConfig(num_labels=19))
    base.save_pretrained(Config().model_name)
    snapshot = dataset / "resume" / "last_checkpoint.pt"
    snapshot.parent.mkdir()
    save = training.save_checkpoint

    def capture_first_epoch(path, model, **state):
        save(path, model, **state)
        if path.name == snapshot.name and state["epoch"] == 0:
            shutil.copyfile(path, snapshot)

    monkeypatch.setattr(training, "save_checkpoint", capture_first_epoch)
    args = [
        "train",
        "--data-root",
        ".",
        "--num-epochs",
        "2",
        "--batch-size",
        "2",
        "--image-size",
        "32",
        "64",
        "--output-dir",
        "run",
    ]
    main(args)
    main(["train", "--resume-from", str(snapshot)])
    full, state = load_checkpoint("run/last_checkpoint.pt")
    resumed, restored = load_checkpoint(snapshot)
    assert restored["metrics_history"] == state["metrics_history"]
    torch.testing.assert_close(resumed.state_dict(), full.state_dict(), rtol=0, atol=0)

    capsys.readouterr()
    main(["evaluate", "--checkpoint", str(snapshot)])
    scores = json.loads(capsys.readouterr().out)
    history = json.loads((dataset / "resume/training_results.json").read_text())["history"]
    assert scores["mean_iou"] == history[-1]["val_mean_iou"]
    assert scores["loss"] == history[-1]["val_loss"]
    with pytest.raises(SystemExit):
        main(args)
    assert "already exist" in capsys.readouterr().err
