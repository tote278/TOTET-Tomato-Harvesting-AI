"""Draw maturity class names, confidence and bounding boxes using a trained model."""
from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

from dataset import ROOT, write_json
from runtime import logged, resolve_device, verify_model_names
from train import positive


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/detect/cherry_yolo11n/weights/best.pt")
    parser.add_argument("--source", type=Path, required=True, help="Local image, image directory or video")
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--imgsz", type=positive, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/predict")
    args = parser.parse_args(argv)
    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1]")
    log = ROOT / "runs/logs" / f"predict-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    try:
        with logged(log):
            if not args.weights.is_file() or not args.source.exists():
                raise ValueError(f"Weights/source must exist: {args.weights}, {args.source}")
            from ultralytics import YOLO
            model = YOLO(str(args.weights.resolve()), task="detect")
            verify_model_names(model.names)
            results = model.predict(source=str(args.source.resolve()), conf=args.conf, imgsz=args.imgsz,
                        device=resolve_device(args.device), save=True, save_txt=True, save_conf=True,
                        show_labels=True, show_conf=True, project=str(args.output.resolve()), name="cherry", exist_ok=False, stream=True)
            count, destination = 0, None
            for result in results:
                count += 1
                destination = Path(result.save_dir)
            if destination is None:
                raise ValueError("No readable prediction inputs found")
            write_json(destination / "prediction_summary.json", dict(weights=str(args.weights.resolve()),
                       source=str(args.source.resolve()), frames=count, confidence=args.conf, names=model.names, console_log=str(log)))
            print(f"Predictions saved: {destination}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}; log: {log}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
