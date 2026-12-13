"""Prepare separate YOLO images/labels and reproducible, audited splits."""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from dataset import NAMES, ROOT, file_hash, group_split, inspect_source, split_statistics, write_json


def preview(record, path: Path) -> None:
    with Image.open(record.path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        image.thumbnail((1280, 1280))
    draw = ImageDraw.Draw(image)
    colors = ("#ff4949", "#ffba32", "#31d875")
    for cid, (x, y, w, h) in record.boxes:
        left, top = (x - w / 2) * image.width, (y - h / 2) * image.height
        right, bottom = (x + w / 2) * image.width, (y + h / 2) * image.height
        draw.rectangle((left, top, right, bottom), outline=colors[cid], width=3)
        text = NAMES[cid]
        text_box = draw.textbbox((left, max(0, top - 13)), text)
        draw.rectangle(text_box, fill=colors[cid])
        draw.text((left, max(0, top - 13)), text, fill="black")
    image.save(path, quality=92)


def prepare_dataset(source: Path, output: Path, seed: int = 42, val_ratio: float = .2, expected_test_count: int | None = None) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists; use a new --output path: {output}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output and source directories must be separate")
    inspection = inspect_source(source)
    original_train = sorted((r for r in inspection.records if r.original_split == "train"), key=lambda r: r.source)
    test = sorted((r for r in inspection.records if r.original_split == "test"), key=lambda r: r.source)
    if expected_test_count is not None and len(test) != expected_test_count:
        raise ValueError(f"Official test count expected {expected_test_count}, found {len(test)}")
    train_pixels = {r.pixels_sha256 for r in original_train}
    overlaps = [r.source for r in test if r.pixels_sha256 in train_pixels]
    if overlaps:
        raise ValueError(f"Leakage: identical decoded pixels between official train/test: {overlaps}")
    train, val = group_split(original_train, val_ratio, seed)
    splits = dict(train=train, val=val, test=test)
    test_group_overlap = sorted({r.group for r in original_train} & {r.group for r in test})
    warnings = ["No leaf annotations. Only three fruit maturity classes are supported.",
                "Exact file/pixel hashes cannot establish absence of near-duplicate or same-scene leakage."]
    if any(r.group_method.startswith("filename") for r in inspection.records):
        warnings.append("Groups inferred from filename minute windows / numeric index blocks of ten are proxies; no verified scene IDs are available.")
    if test_group_overlap:
        warnings.append("Official test overlaps filename group proxies with original train. Test membership is preserved; scene independence is UNKNOWN.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        manifest = dict(version=1, names=dict(enumerate(NAMES)), seed=seed, val_ratio=val_ratio, images=[])
        for split, records in splits.items():
            image_dir, label_dir = staging / "images" / split, staging / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            for r in records:
                suffix = ".png" if r.orientation != 1 else r.path.suffix.lower()
                name = f"{r.original_split}_{r.image_id:06d}_{r.path.stem}{suffix}"
                destination = image_dir / name
                if r.orientation != 1:
                    with Image.open(r.path) as raw:
                        image = ImageOps.exif_transpose(raw).convert("RGB")
                        image.save(destination, format="PNG", compress_level=1)
                else:
                    shutil.copy2(r.path, destination)
                label = label_dir / (Path(name).stem + ".txt")
                label.write_text("".join(f"{cid} " + " ".join(f"{v:.10f}" for v in box) + "\n" for cid, box in r.boxes), encoding="utf-8")
                manifest["images"].append(dict(source=r.source, original_split=r.original_split, source_image_id=r.image_id,
                    source_sha256=r.sha256, pixels_sha256=r.pixels_sha256, output_sha256=file_hash(destination),
                    label_sha256=file_hash(label), image=destination.relative_to(staging).as_posix(),
                    label=label.relative_to(staging).as_posix(), split=split, group=r.group, group_method=r.group_method,
                    width=r.width, height=r.height, boxes=len(r.boxes), exif_normalized=r.orientation != 1))
        (staging / "data.yaml").write_text(yaml.safe_dump(dict(path=staging.as_posix(), train="images/train", val="images/val", test="images/test", names=dict(enumerate(NAMES))), sort_keys=False), encoding="utf-8")
        report = dict(status="PASS", names=dict(enumerate(NAMES)), seed=seed, val_ratio_requested=val_ratio,
            val_ratio_actual=len(val) / len(original_train), splits={s: split_statistics(rs) for s, rs in splits.items()},
            source=inspection.report, leakage=dict(exact_content_cross_split=0, train_val_group_overlap=0,
                official_test_group_proxy_overlap=test_group_overlap, scene_independence="UNKNOWN"), warnings=warnings)
        write_json(staging / "manifest.json", manifest)
        write_json(staging / "reports/statistics.json", report)
        (staging / "previews").mkdir()
        for split, records in splits.items():
            # Select a dense example with as many distinct classes as possible.
            chosen = max(records, key=lambda r: (len({c for c, _ in r.boxes}), len(r.boxes)))
            preview(chosen, staging / "previews" / f"{split}.jpg")
        from validate_dataset import validate_dataset
        validate_dataset(staging / "data.yaml")
        # Write final absolute Windows-compatible root only after staging has passed.
        (staging / "data.yaml").write_text(yaml.safe_dump(dict(path=output.as_posix(), train="images/train", val="images/val", test="images/test", names=dict(enumerate(NAMES))), sort_keys=False), encoding="utf-8")
        staging.rename(output)
    except BaseException:
        # This exact staging directory was created here; never delete user data.
        if staging.exists() and staging.parent == output.parent and staging.name.startswith(f".{output.name}-"):
            shutil.rmtree(staging)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "laboro_little")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/cherry_tomato")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=.2)
    parser.add_argument("--expected-test-count", type=int, default=73)
    args = parser.parse_args()
    print("Inspecting source, normalizing EXIF and writing separate YOLO data; full-resolution PNG output may take several minutes.", flush=True)
    try:
        report = prepare_dataset(args.source, args.output, args.seed, args.val_ratio, args.expected_test_count)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    for split, stats in report["splits"].items():
        print(f"{split}: {stats}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Dataset: {args.output.resolve()}")


if __name__ == "__main__":
    main()
