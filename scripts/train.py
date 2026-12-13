"""Standalone YOLO11n training; --dry-run validates configuration without training."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dataset import ROOT, NAMES, write_json
from runtime import logged, resolve_device, verify_model_names
from validate_dataset import validate_dataset


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/cherry_tomato/data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=positive, default=100)
    parser.add_argument("--batch", type=positive, help="Default 8; resume keeps checkpoint value unless specified")
    parser.add_argument("--imgsz", type=positive, help="Default 640; resume keeps checkpoint value unless specified")
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA index such as 0")
    parser.add_argument("--resume", type=Path, help="Explicit path to interrupted run's weights/last.pt")
    parser.add_argument("--project", type=Path, default=ROOT / "runs/detect")
    parser.add_argument("--name", default="cherry_yolo11n")
    parser.add_argument("--skip-test", action="store_true", help="Skip final official test evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Check environment, dataset, device and options; never construct/train a model")
    return parser.parse_args(argv)


def training_options(args, device: str) -> dict:
    if args.resume:
        checkpoint = args.resume.resolve()
        if not checkpoint.is_file() or checkpoint.suffix.lower() != ".pt":
            raise ValueError(f"Resume checkpoint does not exist or is not .pt: {checkpoint}")
        # Ultralytics restores epochs, seed, patience and output directory from checkpoint.
        # Batch/imgsz/device are the supported overrides in the pinned library.
        options = dict(resume=str(checkpoint), device=device, workers=0)
        for key in ("batch", "imgsz"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        return options
    return dict(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch or 8, imgsz=args.imgsz or 640,
                device=device, patience=20, seed=42, workers=0, deterministic=True,
                project=str(args.project.resolve()), name=args.name, exist_ok=False,
                task="detect", pretrained=True, save=True, save_period=1, plots=True, val=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = ROOT / "runs/logs" / f"train-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    try:
        with logged(log_path):
            import torch
            import ultralytics
            print(f"Python: {sys.version.split()[0]}; torch: {torch.__version__}; ultralytics: {ultralytics.__version__}")
            device = resolve_device(args.device)
            print("Validating dataset (all images, labels, hashes and splits)...", flush=True)
            validation = validate_dataset(args.data)
            print(json.dumps(validation, indent=2))
            options = training_options(args, device)
            print("Training options:", json.dumps(options, indent=2))
            if args.dry_run:
                print("PASS: dry-run complete. No model loaded; no training started.")
                return 0
            model = ultralytics.YOLO(str(args.resume.resolve()) if args.resume else args.model, task="detect")
            if args.resume:
                saved = model.ckpt.get("train_args", {})
                if saved.get("workers", 0) != 0:
                    raise ValueError("Resume checkpoint workers must be 0 for this Windows pipeline")
                if Path(saved.get("data", "")).resolve() != args.data.resolve():
                    raise ValueError("Resume checkpoint dataset path differs; use its original --data path")
                verify_model_names(model.names)
            model.train(**options)
            run_dir = Path(model.trainer.save_dir).resolve()
            best = run_dir / "weights/best.pt"
            if not best.is_file():
                raise RuntimeError(f"Training returned without best checkpoint: {best}")
            from evaluate import evaluate_model
            final_model = ultralytics.YOLO(str(best), task="detect")
            verify_model_names(final_model.names)
            splits = ("val",) if args.skip_test else ("val", "test")
            for split in splits:
                evaluate_model(final_model, args.data, split, run_dir / "evaluation",
                               model.trainer.args.imgsz, model.trainer.args.batch, device)
            write_json(run_dir / "pipeline_summary.json", dict(best=str(best), last=str(run_dir / "weights/last.pt"),
                        console_log=str(log_path), dataset_validation=validation, evaluated_splits=list(splits)))
            print(f"Training and evaluation finished. Artifacts: {run_dir}")
        return 0
    except KeyboardInterrupt:
        print(f"Interrupted. Resume from this run's last.pt; see {log_path}", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}\nFull log: {log_path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
