"""Command line for prediction, training, and validation."""

import argparse
import json
import logging
import os
from dataclasses import fields, replace
from pathlib import Path

from roadseg.config import Config


def predict(args: argparse.Namespace) -> None:
    from PIL import Image

    from roadseg.inference import InferencePipeline

    output = args.output_dir or Path("outputs/predictions") / args.image.stem
    with Image.open(args.image) as frame:
        pipeline = InferencePipeline(model_path=args.checkpoint, device=args.device)
        result = pipeline.predict(frame)
    for name in result:
        path = output / f"{name}.png"
        if path.resolve() in (args.image.resolve(), args.checkpoint.resolve()):
            raise ValueError(f"Refusing to overwrite input {path}")
        if path.exists() and not args.overwrite:
            raise ValueError(f"{path} exists. Choose a different --output-dir or pass --overwrite.")
    output.mkdir(parents=True, exist_ok=True)
    for name, array in result.items():
        if array.ndim == 2:
            array = array.astype("uint8") * 255
        Image.fromarray(array).save(output / f"{name}.png")
    print(f"Road pixels: {result['mask'].mean():.1%}. Saved {len(result)} images in {output}")


def evaluate(args: argparse.Namespace) -> None:
    from roadseg.checkpoints import load_checkpoint
    from roadseg.data import make_loader
    from roadseg.training import run_epoch

    model, _ = load_checkpoint(args.checkpoint)
    config = replace(
        model.config,
        val_limit=args.limit,
        batch_size=model.config.batch_size if args.batch_size is None else args.batch_size,
        data_root=args.data_root or os.getenv("ADAS_DATA_ROOT", model.config.data_root),
    )
    scores = run_epoch(model.to(args.device), make_loader(config, "val"), args.device)
    print(json.dumps(scores, indent=2, allow_nan=False))


def train(args: argparse.Namespace) -> None:
    import torch

    from roadseg.checkpoints import load_checkpoint
    from roadseg.data import make_loader
    from roadseg.model import SegFormerLoRA
    from roadseg.training import fit

    options = {f.name: getattr(args, f.name) for f in fields(Config) if hasattr(args, f.name)}
    if args.resume_from:
        if options:
            raise ValueError("--resume-from uses saved settings. Omit new run settings.")
        output = args.output_dir or args.resume_from.parent
        model, resume = load_checkpoint(args.resume_from)
        config = model.config
    else:
        output = args.output_dir or Path("outputs/training")
        if any((output / name).exists() for name in ("best_checkpoint.pt", "last_checkpoint.pt")):
            raise ValueError(
                f"Checkpoints already exist in {output}. Use a new --output-dir or --resume-from."
            )
        config = Config.from_dict(options)
        resume = None
    train_loader = make_loader(config, "train")
    val_loader = make_loader(config, "val")
    if resume is None:
        torch.manual_seed(config.seed)
        model = SegFormerLoRA(config)
    fit(model, train_loader, val_loader, device=args.device, output=output, resume=resume)
    print(f"Saved training results in {output}")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="roadseg", description="Segment road surfaces with SegFormer-B0."
    )
    commands = cli.add_subparsers(required=True)
    pred = commands.add_parser("predict", help="Save masks and previews for one image")
    pred.add_argument("image", type=Path)
    pred.add_argument("--output-dir", type=Path, help="Default: outputs/predictions/<image name>")
    pred.add_argument("--overwrite", action="store_true", help="Replace previous prediction PNGs")
    pred.set_defaults(run=predict)

    val = commands.add_parser(
        "evaluate", help="Measure a saved checkpoint on BDD100K validation images"
    )
    val.add_argument("--data-root")
    val.add_argument(
        "--limit", type=int, help="Use the first N validation pairs. The default uses all pairs."
    )
    val.add_argument("--batch-size", type=int)
    val.set_defaults(run=evaluate)

    fit = commands.add_parser("train", help="Train a model or resume an interrupted run")
    fit.add_argument("--output-dir", type=Path)
    fit.add_argument("--resume-from", type=Path, help="Continue a run with its saved settings")
    fit.set_defaults(run=train)
    settings = fit.add_argument_group("New run settings", argument_default=argparse.SUPPRESS)
    settings.add_argument("--data-root", help="Directory that contains images/ and labels/")
    settings.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    for flag in (
        "num-epochs",
        "batch-size",
        "num-workers",
        "seed",
        "early-stopping-patience",
        "lora-r",
        "lora-alpha",
        "train-limit",
        "val-limit",
    ):
        settings.add_argument("--" + flag, type=int)
    for flag in ("learning-rate", "grad-clip-norm", "lora-dropout", "weight-decay"):
        settings.add_argument("--" + flag, type=float)
    settings.add_argument("--no-amp", dest="use_amp", action="store_false")
    settings.add_argument("--head-only", action="store_true", help="Train the decoder without LoRA")
    for command in (pred, val):
        command.add_argument("--checkpoint", required=True, type=Path)
    for command in (pred, val, fit):
        command.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    return cli


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.device != "cpu":
            import torch

            available = (
                torch.cuda.is_available()
                if args.device == "cuda"
                else torch.backends.mps.is_available()
            )
            if not available:
                raise ValueError(f"{args.device} is unavailable. Use --device cpu.")
        args.run(args)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        cli.error(str(exc))
