"""Standalone inference for a curated individual grape-tomato detector."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {0: "ripe_grape_tomato", 1: "partially_ripe_grape_tomato", 2: "unripe_grape_tomato"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Image, folder, or video")
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    if not args.weights.is_file() or not args.source.exists():
        parser.error("weights and source must exist")
    model = YOLO(str(args.weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    if names != CLASSES:
        parser.error(f"checkpoint class names mismatch; got {names}, expected {CLASSES}")
    name = "predict-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    result_dir = ROOT / "models" / "predictions" / name
    results = model.predict(source=str(args.source), conf=args.conf, device=args.device,
                            project=str(result_dir.parent), name=name, save=True, save_txt=True,
                            save_conf=True, verbose=False)
    summary = []
    for result in results:
        boxes = result.boxes
        summary.append({"source": str(result.path), "detections": [
            {"class_id": int(box.cls.item()), "class_name": names[int(box.cls.item())],
             "confidence": float(box.conf.item()), "xyxy_px": [float(v) for v in box.xyxy[0].tolist()]}
            for box in boxes] if boxes is not None else []})
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "prediction_summary.json").write_text(json.dumps({"weights": str(args.weights.resolve()), "results": summary}, indent=2), encoding="utf-8")
    print(result_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
