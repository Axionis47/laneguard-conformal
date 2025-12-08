"""Training and evaluation share one pass over the data."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from roadseg.checkpoints import save_checkpoint
from roadseg.config import IGNORE_INDEX
from roadseg.metrics import IoUMeter
from roadseg.model import SegFormerLoRA

logger = logging.getLogger(__name__)


def run_epoch(
    model: SegFormerLoRA,
    loader: DataLoader,
    device: str,
    *,
    optimizer: AdamW | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    meter = IoUMeter()
    total_loss, pixels = 0.0, 0
    amp = model.config.use_amp and device == "cuda"
    for images, labels in loader:
        count = int((labels != IGNORE_INDEX).sum())
        if not count:
            raise ValueError("Batch contains no labeled pixels")
        images, labels = images.to(device), labels.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", enabled=amp):
            logits = model(images)
            loss = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        if optimizer is not None:
            if scaler is None:
                raise ValueError("Training requires a gradient scaler")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), model.config.grad_clip_norm, error_if_nonfinite=not amp
            )
            scaler.step(optimizer)
            scaler.update()
        meter.update(logits.detach().argmax(1), labels)
        total_loss += loss.item() * count
        pixels += count
    if not pixels:
        raise ValueError("Cannot run an epoch with an empty dataset")
    return {"loss": total_loss / pixels, **meter.compute()}


def fit(
    model: SegFormerLoRA,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    device: str,
    output: Path,
    resume: dict | None = None,
) -> None:
    config = model.config
    model.to(device)
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp and device == "cuda")
    history: list[dict] = []
    best_loss = float("inf")
    patience = 0
    start = 0

    if resume is not None:
        required = {
            "optimizer_state_dict",
            "scheduler_state_dict",
            "epoch",
            "best_val_loss",
            "metrics_history",
            "patience_counter",
            "rng_state",
        }
        if not required <= resume.keys():
            raise ValueError("Resume requires a complete training checkpoint")
        start = resume["epoch"] + 1
        history = resume["metrics_history"]
        best_loss = resume["best_val_loss"]
        patience = resume["patience_counter"]
        if start >= config.num_epochs or patience >= config.early_stopping_patience:
            raise ValueError("This training run is already complete")
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        if resume.get("scaler_state_dict"):
            scaler.load_state_dict(resume["scaler_state_dict"])
        torch.set_rng_state(resume["rng_state"])
        if device != "cpu" and f"{device}_rng_state" in resume:
            getattr(torch, device).set_rng_state(resume[f"{device}_rng_state"])

    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    for epoch in range(start, config.num_epochs):
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, train_loader, device, optimizer=optimizer, scaler=scaler)
        val = run_epoch(model, val_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "lr": lr,
                **{f"train_{k}": v for k, v in train.items()},
                **{f"val_{k}": v for k, v in val.items()},
            }
        )
        improved = val["loss"] < best_loss
        best_loss = min(best_loss, val["loss"])
        patience = 0 if improved else patience + 1
        state = dict(
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            epoch=epoch,
            best_val_loss=best_loss,
            patience_counter=patience,
            metrics_history=history,
            rng_state=torch.get_rng_state(),
        )
        if device != "cpu":
            state[f"{device}_rng_state"] = getattr(torch, device).get_rng_state()
        if improved:
            save_checkpoint(output / "best_checkpoint.pt", model, **state)
        save_checkpoint(output / "last_checkpoint.pt", model, **state)
        logger.info(
            "Epoch %s/%s  loss %.4f  val loss %.4f  road IoU %s",
            epoch + 1,
            config.num_epochs,
            train["loss"],
            val["loss"],
            val["drivable_iou"],
        )
        if patience >= config.early_stopping_patience:
            logger.info("Stopping after %d epochs without improvement", patience)
            break

    summary = {"best_val_loss": best_loss, "total_epochs": len(history), "history": history}
    (output / "training_results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
