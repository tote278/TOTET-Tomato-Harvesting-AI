"""Standalone YOLO11n detector trainer for a manually curated grape-tomato dataset.

This command never starts unless an explicit reviewed readiness manifest is supplied.
It writes all Ultralytics checkpoints, epoch metrics, plots and logs under harvest_ai/models/runs.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["ripe_grape_tomato", "partially_ripe_grape_tomato", "unripe_grape_tomato"]


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def validate_inputs(data_path: Path, ready_path: Path, weights: Path, *, resume: bool) -> dict:
    if not data_path.is_file():
        raise ValueError(f"data YAML does not exist: {data_path}")
    if not ready_path.is_file():
        raise ValueError(f"Reviewed readiness manifest is required: {ready_path}")
    manifest = json.loads(ready_path.read_text(encoding="utf-8"))
    required = (manifest.get("status") == "READY_FOR_TRAINING" and
                manifest.get("annotation_review_complete") is True and
                manifest.get("split_leakage_checked") is True and
                manifest.get("source_labels_audited") is True and
                manifest.get("class_names") == CLASSES and
                isinstance(manifest.get("reviewer"), str) and bool(manifest["reviewer"].strip()) and
                isinstance(manifest.get("reviewed_utc"), str) and bool(manifest["reviewed_utc"].strip()) and
                isinstance(manifest.get("evidence"), list) and bool(manifest["evidence"]))
    if not required:
        raise ValueError("Readiness manifest must explicitly certify reviewed annotations, audited source labels, leak check and exact class_names")
    config = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    names = config.get("names") if isinstance(config, dict) else None
    normalized_names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    if not isinstance(config, dict) or normalized_names != CLASSES:
        raise ValueError(f"data.yaml names must match exact class order: {CLASSES}")
    for split in ("train", "val"):
        if not config.get(split):
            raise ValueError(f"data.yaml is missing {split}")
        dataset_root = Path(config.get("path", data_path.parent))
        if not dataset_root.is_absolute():
            dataset_root = (data_path.parent / dataset_root).resolve()
        split_path = Path(config[split])
        if not split_path.is_absolute():
            split_path = (dataset_root / split_path).resolve()
        if not split_path.exists():
            raise ValueError(f"{split} path does not exist: {split_path}")
    if resume and not weights.is_file():
        raise ValueError(f"resume checkpoint does not exist: {weights}")
    if not resume and not weights.is_file():
        raise ValueError(f"initial weights do not exist: {weights}")
    return config


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Reviewed YOLO data.yaml")
    parser.add_argument("--readiness", type=Path, required=True, help="Human-curated training readiness manifest")
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "runs/detect/cherry_yolo11n/weights/best.pt")
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from its last.pt checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="CUDA device index, cpu, or auto")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without starting training")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.imgsz) <= 0:
        parser.error("epochs, batch, and imgsz must be positive")
    data, readiness, weights = args.data.resolve(), args.readiness.resolve(), (args.resume or args.weights).resolve()
    try:
        config = validate_inputs(data, readiness, weights, resume=args.resume is not None)
    except (ValueError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(f"Validated dataset configuration with {len(CLASSES)} classes; train={config['train']} val={config['val']}")
    if args.dry_run:
        print("DRY RUN: no model, checkpoint, or training process created.")
        return 0
    log_dir = ROOT / "reports" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train-{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    from ultralytics import YOLO
    with log_path.open("a", encoding="utf-8", buffering=1) as log, contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
        logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(sys.stdout)], force=True)
        model = YOLO(str(weights))
        kwargs = {"data": str(data), "device": args.device, "project": str(ROOT / "models" / "runs"),
                  "name": "fruit_detect", "exist_ok": False, "save": True, "save_period": 1,
                  "plots": True, "workers": 0, "seed": 42, "deterministic": True,
                  "patience": 20, "verbose": True}
        if args.resume:
            kwargs["resume"] = True
        else:
            kwargs.update(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
        logging.info("Local training logs: %s", log_path)
        try:
            model.train(**kwargs)
            logging.info("Training finished. Run outputs and weights are under %s", ROOT / "models" / "runs")
        except Exception:
            logging.exception("Training failed; inspect local checkpoint and resume with last.pt if valid")
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
