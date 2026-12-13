"""Evaluate a trained checkpoint on validation or the untouched official test split."""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from dataset import ROOT, write_json
from runtime import logged, metrics_report, resolve_device, verify_model_names
from train import positive
from validate_dataset import validate_dataset


def evaluate_model(model, data: Path, split: str, output: Path, imgsz: int, batch: int, device: str) -> dict:
    from ultralytics.utils.files import increment_path
    verify_model_names(model.names)
    destination_dir = increment_path(output.resolve() / split, exist_ok=False)
    destination_dir.mkdir(parents=True, exist_ok=False)
    metrics = model.val(data=str(data.resolve()), split=split, imgsz=imgsz, batch=batch, device=device,
                        workers=0, plots=True, save_json=True, project=str(destination_dir.parent),
                        name=destination_dir.name, exist_ok=True)
    report = metrics_report(metrics, model.names)
    report.update(split=split, data=str(data.resolve()))
    destination = destination_dir / "metrics.json"
    write_json(destination, report)
    print(f"{split} metrics: {destination}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/cherry_tomato/data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--batch", type=positive, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/evaluate")
    args = parser.parse_args(argv)
    log = ROOT / "runs/logs" / f"evaluate-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    try:
        with logged(log):
            if not args.weights.is_file():
                raise ValueError(f"Checkpoint does not exist: {args.weights}")
            validate_dataset(args.data)
            from ultralytics import YOLO
            evaluate_model(YOLO(str(args.weights.resolve()), task="detect"), args.data, args.split,
                           args.output, args.imgsz, args.batch, resolve_device(args.device))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}; log: {log}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
