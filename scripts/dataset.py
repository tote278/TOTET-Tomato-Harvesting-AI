"""Strict Laboro COCO reading and shared dataset primitives (no torch imports)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("l_fully_ripened", "l_half_ripened", "l_green")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_hash(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def category_mapping(categories: list[dict]) -> dict[int, int]:
    if not isinstance(categories, list):
        raise ValueError("categories must be a list")
    mapping, seen = {}, set()
    for cat in categories:
        if not isinstance(cat, dict):
            raise ValueError(f"category must be a JSON object: {cat!r}")
        cid, name = cat.get("id"), cat.get("name")
        if type(cid) is not int or cid in mapping or name not in NAMES or name in seen:
            raise ValueError(f"Invalid/duplicate category: {cat}")
        mapping[cid] = NAMES.index(name)
        seen.add(name)
    if seen != set(NAMES):
        raise ValueError(f"Expected exactly these categories: {NAMES}; got {seen}")
    return mapping


def bbox_to_yolo(bbox, width: int, height: int) -> tuple[float, ...]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox must contain four xywh values: {bbox}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in bbox):
        raise ValueError(f"bbox has non-finite/non-numeric values: {bbox}")
    x, y, w, h = map(float, bbox)
    if width <= 0 or height <= 0 or x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
        raise ValueError(f"bbox outside {width}x{height} or nonpositive: {bbox}")
    # Only remove sub-micro-pixel floating point overshoot at the image edge.
    w, h = min(w, width - x), min(h, height - y)
    return ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


@dataclass
class Record:
    path: Path
    source: str
    original_split: str
    image_id: int
    width: int
    height: int
    orientation: int
    sha256: str
    pixels_sha256: str
    group: str
    group_method: str
    boxes: list[tuple[int, tuple[float, ...]]]


@dataclass
class Inspection:
    records: list[Record]
    report: dict


def image_group(info: dict) -> tuple[str, str]:
    for key in ("group_id", "sequence_id", "video_id", "scene_id", "capture_id"):
        if info.get(key) is not None:
            return f"{key}:{info[key]}", "metadata"
    stem = Path(info["file_name"]).stem
    match = re.fullmatch(r"IMG_(\d{8})_(\d{4})\d{2}(?:_\d+)?", stem)
    if match:
        return f"minute:{match[1]}_{match[2]}", "filename_minute_proxy"
    match = re.fullmatch(r"IMG_(\d{4})(?:_\d+)?", stem)
    if match:
        return f"index_block10:{int(match[1]) // 10}", "filename_index_proxy"
    return f"image:{info['file_name']}", "single_image"


def split_statistics(records: list[Record]) -> dict:
    counts = Counter(cid for r in records for cid, _ in r.boxes)
    return dict(images=len(records), boxes=sum(counts.values()), empty_images=sum(not r.boxes for r in records),
                classes={name: counts[i] for i, name in enumerate(NAMES)})


def inspect_source(source: Path) -> Inspection:
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    files = sorted(p for p in source.rglob("*") if p.is_file())
    inventory = [{"path": p.relative_to(source).as_posix(), "bytes": p.stat().st_size} for p in files]
    records, referenced, annotation_reports = [], set(), {}
    for split in ("train", "test"):
        annotation = source / "annotations" / f"{split}.json"
        try:
            doc = json.loads(annotation.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read COCO annotation {annotation}: {exc}") from exc
        if not isinstance(doc, dict) or not all(isinstance(doc.get(k), list) for k in ("images", "annotations", "categories")):
            raise ValueError(f"Not supported COCO detection JSON: {annotation}")
        mapping = category_mapping(doc["categories"])
        image_info, by_image, annotation_ids = {}, defaultdict(list), set()
        for info in doc["images"]:
            if not isinstance(info, dict):
                raise ValueError(f"image must be a JSON object in {annotation}: {info!r}")
            iid = info.get("id")
            if type(iid) is not int or iid in image_info:
                raise ValueError(f"Invalid/duplicate image id {iid} in {annotation}")
            if any(type(info.get(k)) is not int or info[k] <= 0 for k in ("width", "height")):
                raise ValueError(f"Invalid image dimensions: {info}")
            image_info[iid] = info
        if not image_info:
            raise ValueError(f"No images in {annotation}")
        for ann in doc["annotations"]:
            if not isinstance(ann, dict):
                raise ValueError(f"annotation must be a JSON object in {annotation}: {ann!r}")
            aid, iid, cid = ann.get("id"), ann.get("image_id"), ann.get("category_id")
            if type(aid) is not int or aid in annotation_ids:
                raise ValueError(f"Invalid/duplicate annotation id {aid} in {annotation}")
            annotation_ids.add(aid)
            if type(iid) is not int or iid not in image_info:
                raise ValueError(f"Unknown image id in annotation {aid}: {iid}")
            if type(cid) is not int or cid not in mapping:
                raise ValueError(f"Unknown category id in annotation {aid}: {cid}")
            if ann.get("iscrowd", 0) != 0:
                raise ValueError(f"Unsupported iscrowd annotation {aid}; cannot silently convert")
            if "area" in ann and (not isinstance(ann["area"], (int, float)) or not math.isfinite(ann["area"]) or ann["area"] <= 0):
                raise ValueError(f"Invalid annotation area: {aid}")
            info = image_info[iid]
            try:
                box = bbox_to_yolo(ann.get("bbox"), info["width"], info["height"])
            except ValueError as exc:
                raise ValueError(f"{annotation.name} annotation {aid}: {exc}") from exc
            by_image[iid].append((mapping[cid], box))
        for iid, info in image_info.items():
            name = info.get("file_name")
            if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts or ":" in name:
                raise ValueError(f"Unsafe image path: {name!r}")
            candidates = [source / split / name, source / name]
            candidates = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
            if len(candidates) != 1 or not candidates[0].is_relative_to(source):
                raise ValueError(f"Missing/ambiguous image path {name} in {split}")
            path = candidates[0]
            if path in referenced:
                raise ValueError(f"Repeated source image path {path}")
            referenced.add(path)
            try:
                with Image.open(path) as raw:
                    orientation = raw.getexif().get(274, 1)
                    oriented = ImageOps.exif_transpose(raw)
                    oriented.load()
                    if oriented.size != (info["width"], info["height"]):
                        raise ValueError(f"image dimension mismatch after EXIF transpose: {path}: {oriented.size} vs {(info['width'], info['height'])}")
                    pixels = pixel_hash(oriented)
            except (OSError, ValueError, SyntaxError) as exc:
                raise ValueError(f"Cannot read/validate image {path}: {exc}") from exc
            group, method = image_group(info)
            records.append(Record(path, path.relative_to(source).as_posix(), split, iid, info["width"], info["height"],
                                  orientation, file_hash(path), pixels, group, method, by_image[iid]))
        annotation_reports[split] = dict(path=annotation.relative_to(source).as_posix(), sha256=file_hash(annotation),
                                         category_id_mapping={str(k): v for k, v in mapping.items()})
    unreferenced = [p.relative_to(source).as_posix() for p in files if p.suffix.lower() in IMAGE_SUFFIXES and p.resolve() not in referenced]
    if unreferenced:
        raise ValueError(f"Found unreferenced image files: {unreferenced[:20]}")
    content = defaultdict(list)
    for record in records:
        content[record.pixels_sha256].append(record.source)
    duplicates = [paths for paths in content.values() if len(paths) > 1]
    report = dict(status="PASS", format="COCO detection xywh pixels", source=str(source), inventory=inventory,
                  annotations=annotation_reports, names=dict(enumerate(NAMES)),
                  splits={s: split_statistics([r for r in records if r.original_split == s]) for s in ("train", "test")},
                  exif_normalization_images=sum(r.orientation != 1 for r in records),
                  group_methods=dict(Counter(r.group_method for r in records)), duplicate_pixels=duplicates,
                  errors=[], missing_images=0, invalid_annotations=0)
    return Inspection(records, report)


def group_split(records: list[Record], ratio: float, seed: int) -> tuple[list[Record], list[Record]]:
    if not 0 < ratio < 1:
        raise ValueError("val ratio must be between 0 and 1")
    # Merge groups sharing identical decoded pixels to keep duplicates together.
    parent = {r.group: r.group for r in records}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    by_hash = {}
    for r in records:
        if r.pixels_sha256 in by_hash:
            parent[find(r.group)] = find(by_hash[r.pixels_sha256])
        by_hash[r.pixels_sha256] = r.group
    groups = defaultdict(list)
    for r in records:
        r.group = find(r.group)
        groups[r.group].append(r)
    if len(groups) < 2:
        raise ValueError("Need at least two independent groups for train/val split")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # Seeded subset-sum chooses the closest possible image count without cutting a group.
    reachable = {0: ()}
    for key in keys:
        for count, subset in list(reachable.items()):
            size = count + len(groups[key])
            if size not in reachable:
                reachable[size] = subset + (key,)
    target = math.ceil(len(records) * ratio)
    size = min((n for n in reachable if 0 < n < len(records)), key=lambda n: (abs(n - target), n))
    selected = set(reachable[size])
    return ([r for r in records if r.group not in selected], [r for r in records if r.group in selected])


def prepare_dataset(*args, **kwargs):
    from prepare_dataset import prepare_dataset as prepare
    return prepare(*args, **kwargs)


def validate_dataset(*args, **kwargs):
    from validate_dataset import validate_dataset as validate
    return validate(*args, **kwargs)
