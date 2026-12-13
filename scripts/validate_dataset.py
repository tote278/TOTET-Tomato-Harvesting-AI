"""Audit every YOLO image, label, split and manifest hash before training."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from dataset import IMAGE_SUFFIXES, NAMES, ROOT, file_hash, pixel_hash, write_json


def validate_dataset(data_yaml: Path) -> dict:
    data_yaml = Path(data_yaml).resolve()
    try:
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("names") != dict(enumerate(NAMES)):
            raise ValueError("data.yaml names must be the exact three maturity classes")
        root = Path(config["path"])
        if not root.is_absolute() or not root.is_dir():
            raise ValueError(f"data.yaml path must be an existing absolute path: {root}")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        entries = manifest["images"]
        if manifest.get("version") != 1 or manifest.get("names") != {str(i): n for i, n in enumerate(NAMES)}:
            raise ValueError("Unsupported manifest version or classes")
        indexed = {}
        for entry in entries:
            if entry["image"] in indexed:
                raise ValueError(f"Duplicate manifest image: {entry['image']}")
            indexed[entry["image"]] = entry
        seen, hashes, groups, stats = set(), {}, {}, {}
        for split in ("train", "val", "test"):
            if config.get(split) != f"images/{split}":
                raise ValueError(f"Unexpected {split} directory in YAML")
            images, labels = root / "images" / split, root / "labels" / split
            if not images.is_dir() or not labels.is_dir():
                raise ValueError(f"Missing image/label directory for {split}")
            paths = sorted(p for p in images.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            expected_labels, counts, empty = set(), Counter(), 0
            if not paths:
                raise ValueError(f"Empty {split} image split")
            for path in paths:
                relative = path.relative_to(root).as_posix()
                entry = indexed.get(relative)
                if entry is None or entry["split"] != split:
                    raise ValueError(f"Image absent from manifest or in wrong split: {path}")
                label = labels / (path.stem + ".txt")
                expected_labels.add(label.resolve())
                if not label.is_file() or entry["label"] != label.relative_to(root).as_posix():
                    raise ValueError(f"Missing/mispaired label: {label}")
                if file_hash(path) != entry["output_sha256"] or file_hash(label) != entry["label_sha256"]:
                    raise ValueError(f"Image/label changed since preparation: {path}")
                with Image.open(path) as raw:
                    if raw.getexif().get(274, 1) != 1:
                        raise ValueError(f"Output EXIF orientation must be normalized: {path}")
                    im = ImageOps.exif_transpose(raw)
                    im.load()
                    if im.size != (entry["width"], entry["height"]):
                        raise ValueError(f"Image dimension mismatch: {path}")
                    digest = pixel_hash(im)
                if digest != entry["pixels_sha256"]:
                    raise ValueError(f"Decoded pixels differ from source: {path}")
                if digest in hashes and hashes[digest] != split:
                    raise ValueError(f"Leakage: duplicate image pixels in {hashes[digest]} and {split}: {path}")
                hashes[digest] = split
                if split in ("train", "val"):
                    previous = groups.get(entry["group"])
                    if previous is not None and previous != split:
                        raise ValueError(f"Leakage: group spans train/val: {entry['group']}")
                    groups[entry["group"]] = split
                if (split == "test") != (entry["original_split"] == "test"):
                    raise ValueError(f"Official test membership changed: {path}")
                lines = label.read_text(encoding="utf-8").splitlines()
                if len(lines) != entry["boxes"]:
                    raise ValueError(f"Annotation count mismatch: {label}")
                empty += not lines
                for number, line in enumerate(lines, 1):
                    values = line.split()
                    if len(values) != 5:
                        raise ValueError(f"Expected five YOLO fields: {label}:{number}")
                    cid = int(values[0])
                    x, y, w, h = map(float, values[1:])
                    if str(cid) != values[0] or cid not in range(3) or not all(math.isfinite(v) for v in (x, y, w, h)):
                        raise ValueError(f"Invalid YOLO class/values: {label}:{number}")
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and
                            x - w / 2 >= -1e-9 and y - h / 2 >= -1e-9 and x + w / 2 <= 1 + 1e-9 and y + h / 2 <= 1 + 1e-9):
                        raise ValueError(f"YOLO bbox exceeds image: {label}:{number}")
                    counts[cid] += 1
                seen.add(relative)
            actual_labels = {p.resolve() for p in labels.rglob("*.txt")}
            if actual_labels != expected_labels:
                raise ValueError(f"Unpaired/orphan labels in {split}: {actual_labels ^ expected_labels}")
            stats[split] = dict(images=len(paths), boxes=sum(counts.values()), empty_images=empty,
                                classes={name: counts[i] for i, name in enumerate(NAMES)})
        if seen != set(indexed):
            raise ValueError(f"Manifest images missing from dataset: {set(indexed) - seen}")
        return dict(status="PASS", data_yaml=str(data_yaml), splits=stats, exact_content_leakage=0, train_val_group_leakage=0,
                    scene_independence="UNKNOWN", note="Hash checks detect exact duplicates, not near-duplicates or shared scenes.")
    except (OSError, KeyError, TypeError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Dataset validation failed: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/cherry_tomato/data.yaml")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/dataset_validation.json")
    args = parser.parse_args()
    print(f"Checking all images, labels, hashes and split membership: {args.data.resolve()}", flush=True)
    try:
        report = validate_dataset(args.data)
    except ValueError as exc:
        write_json(args.report, dict(status="FAIL", errors=[str(exc)]))
        parser.exit(1, f"ERROR: {exc}\n")
    write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
