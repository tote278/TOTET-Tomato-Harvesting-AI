"""Audit the supplied v7 COCO release and stage a source-annotated comparison."""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw

from data_v6 import (PROJECT, ROOT, SPLITS, fingerprints, inside, is_near, official_exclusions,
                     polygon, publish, publish_dataset, read_json, rgb, sha, split_classes, write_json)

RAW = ROOT / "sources" / "ripeness0429-v7-coco"
REVIEW = ROOT / "review_ripeness0429_v7"
AUDIT = ROOT / "evidence" / "v61_source_audit.json"
EXPERIMENT = "SOURCE_ANNOTATED / EXPERIMENTAL_UNREVIEWED"
CLASSES = {"tomato": "fruit", "calyx": "calyx", "pedicel": "pedicel"}
HOLDOUT = PROJECT / "harvest_ai" / "v41" / "workspaces" / "real-research-20261108-01" / "images"
INVENTORY = PROJECT / "harvest_ai" / "reports" / "V2-ELONGATED-20261102-130802" / "image_inventory.json"
PRIORITY = {"train": 0, "val": 1, "test": 2}
ARCHIVE = PROJECT / "Tomato_Ripeness0429.v7i.coco-segmentation.zip"


def check_archive(extract):
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = archive.infolist()
        names = set()
        for entry in members:
            path = PureWindowsPath(entry.filename)
            if (path.drive or path.root or not path.parts or ".." in path.parts
                    or any(":" in name or name.endswith((" ", ".")) or PureWindowsPath(name).is_reserved()
                           for name in path.parts)
                    or stat.S_ISLNK(entry.external_attr >> 16) or path in names):
                raise ValueError(f"Unsafe or duplicate ZIP entry: {entry.filename}")
            names.add(path)
        if bad := archive.testzip():
            raise ValueError(f"ZIP CRC failed for {bad}")
        def copy(stage):
            for entry in members:
                path = inside(stage, entry.filename)
                if entry.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
        if extract:
            publish(RAW, copy)
        else:
            for entry in members:
                if not entry.is_dir() and inside(RAW, entry.filename).read_bytes() != archive.read(entry):
                    raise ValueError(f"Extracted ZIP content differs: {entry.filename}")
        print(f"ZIP {len(members)} members, CRC and paths PASS. SHA256 {sha(ARCHIVE)}")


def group_key(original):
    match = re.match(r"IMG[_ ](\d+)(?:\D|$)", original, re.I)
    return f"IMG-block-{int(match[1]) // 10}" if match else original.casefold()


def split_conflicts(rows):
    result = {}
    for row in rows:
        key, split = row["group"], row["split"]
        if PRIORITY[split] >= PRIORITY.get(result.get(key), -1):
            result[key] = split
    return result


def decode_rle(segmentation):
    size, counts = segmentation["size"], segmentation["counts"]
    height, width = size
    if not isinstance(height, int) or not isinstance(width, int) or not (0 < height <= 4096 and 0 < width <= 4096):
        raise ValueError("RLE size invalid")
    if isinstance(counts, str):
        lengths = []
        pos = 0
        while pos < len(counts):
            value = shift = 0
            while True:
                if pos >= len(counts) or shift >= 35:
                    raise ValueError("Truncated/invalid RLE")
                code = ord(counts[pos]) - 48
                pos += 1
                if not 0 <= code <= 63:
                    raise ValueError("Invalid RLE character")
                value |= (code & 31) << shift
                shift += 5
                if not code & 32:
                    if code & 16:
                        value -= 1 << shift
                    break
            lengths.append(value + (lengths[-2] if len(lengths) > 2 else 0))
        counts = lengths
    if not all(isinstance(n, int) and n >= 0 for n in counts) or sum(counts) != height * width:
        raise ValueError("Invalid RLE runs")
    out = np.zeros(height * width, np.uint8)
    start = 0
    for i, length in enumerate(counts):
        if i % 2:
            out[start:start + length] = 1
        start += length
    return out.reshape((height, width), order="F")


def crop_window(points, width, height):
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    half = max(48, float(max(high - low)) * 1.25)
    return (max(0, int(center[0] - half)), max(0, int(center[1] - half)),
            min(width, int(np.ceil(center[0] + half))), min(height, int(np.ceil(center[1] + half))))


def raster(points, width, height, size, ratio):
    from ultralytics.data.utils import polygon2mask
    from ultralytics.utils.ops import resample_segments
    scale = size / max(width, height)
    offset = np.array([round((size - round(width * scale)) / 2 - 0.1),
                       round((size - round(height * scale)) / 2 - 0.1)])
    resampled = resample_segments([np.asarray(points, np.float32)], n=max(1000, len(points) + 1))[0]
    mask = polygon2mask((size, size), [resampled * scale + offset], downsample_ratio=ratio)
    reference = polygon2mask((size, size), [resampled * scale + offset], downsample_ratio=1)
    up = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    intersection = np.count_nonzero(up & reference)
    return dict(cells=int(mask.sum()), coverage=intersection / max(int(reference.sum()), 1),
                native_width=float(2 * cv2.distanceTransform(
                    polygon2mask((height, width), [points]), cv2.DIST_L2, 5).max()))


def source_rows():
    for sub, split in (("train", "train"), ("valid", "val"), ("test", "test")):
        file = RAW / sub / "_annotations.coco.json"
        doc = read_json(file)
        categories = {c["id"]: c["name"] for c in doc["categories"]}
        index = defaultdict(list)
        for ann in doc["annotations"]:
            index[ann["image_id"]].append(dict(ann, name=categories[ann["category_id"]]))
        ids = {row["id"] for row in doc["images"]}
        assert len(ids) == len(doc["images"]) and index.keys() <= ids
        assert len({ann["id"] for ann in doc["annotations"]}) == len(doc["annotations"])
        for item in doc["images"]:
            yield split, item, file.parent / item["file_name"], index[item["id"]]


def identify_overlaps(rows, official, official_names, holdout, historic):
    ownership = split_conflicts(rows)
    retained = []
    for row in sorted(rows, key=lambda item: -PRIORITY[item["split"]]):
        digest, fp = row["sha256"], tuple(row["fingerprint"])
        original = row["original"].casefold()
        if original in official_names or any(is_near(fp, old) for old in official):
            row["exclude"].append("LABORO_OFFICIAL_TEST")
        if any(is_near(fp, old) for old in holdout):
            row["exclude"].append("V41_RESEARCH_HOLDOUT")
        if digest in historic:
            row["exclude"].append("HISTORIC_INVENTORY_EXACT")
        if not re.fullmatch(r"IMG[_ ]\d+\.(?:jpe?g|png)", original, re.I):
            row["exclude"].append("ORIGINAL_SOURCE_UNCLEAR")
        if ownership[row["group"]] != row["split"]:
            row["exclude"].append("FILENAME_BLOCK_CROSSES_SPLIT")
        for other in retained:
            if row["original"].casefold() == other["original"].casefold() or is_near(fp, other["fingerprint"]):
                reason = ("EXACT_SHA" if digest == other["sha256"] else
                          "DECODED_PIXEL" if fp[0] == other["fingerprint"][0] else
                          "NEAR_PHASH" if is_near(fp, other["fingerprint"]) else "ORIGINAL_FILENAME")
                row["exclude"].append(reason)
                row["similar_to"] = other["export_name"]
                break
        # A held-out image remains a deduplication reference even if it has annotation issues.
        if not row.get("similar_to") or row["split"] == "test":
            retained.append(row)


def gallery(rows, path):
    # Show development examples. The source test remains sealed for qualitative tuning.
    categories = ("pedicel_present", "thin", "crowded", "competition_proxy", "unlinked_parts",
                  "rle", "polygon_issue", "no_pedicel", "elongated_proxy", "round_proxy")
    colors = {"fruit": "#ff705d", "calyx": "#ffce4a", "pedicel": "#5cff8d"}
    sheet = Image.new("RGB", (750, 160 * len(categories)), "#15221c")
    draw = ImageDraw.Draw(sheet)
    for i, category in enumerate(categories):
        examples = [r for r in rows if r["split"] == "train" and category in r["flags"]][:5]
        draw.text((6, 160 * i + 2), category, fill="white")
        for j, row in enumerate(examples):
            tile = rgb(RAW / "train" / row["export_name"]).resize((144, 122))
            pen = ImageDraw.Draw(tile)
            for obj in row["objects"]:
                scaled = [(x * 144 / row["width"], y * 122 / row["height"]) for x, y in obj["points"]]
                pen.line(scaled + [scaled[0]], fill=colors[obj["label"]], width=1)
            x, y = j * 150, i * 160 + 18
            sheet.paste(tile, (x, y))
            draw.text((x + 2, y + 125), row["original"][:22], fill="white")
    sheet.save(path, quality=92)


def audit():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime" / "settings"))
    cv2.setNumThreads(1)
    rows, counts = [], defaultdict(Counter)
    official_names, official = official_exclusions()
    holdout = [fingerprints(rgb(path)) for path in HOLDOUT.iterdir() if path.suffix.lower() in {".jpg", ".png"}]
    historic = {row["source_sha256"] for row in read_json(INVENTORY)["images"]}
    for split, item, path, anns in source_rows():
        image = rgb(path)
        width, height = image.size
        assert (width, height) == (item["width"], item["height"])
        with Image.open(path) as raw:
            assert raw.getexif().get(274, 1) == 1
        original = item.get("extra", {}).get("name", path.name)
        row = dict(export_name=path.name, original=original, split=split, group=group_key(original),
                   width=width, height=height, sha256=sha(path), fingerprint=fingerprints(image),
                   exclude=[], objects=[], flags=[], masks=[], issues=[])
        counts[split]["images"] += 1
        counts[split]["annotations"] += len(anns)
        part_counts, flags = Counter(), set()
        for ann in anns:
            part = CLASSES.get(ann["name"])
            if part is None:
                row["issues"].append(dict(id=ann["id"], error="UNMAPPED_CLASS", label=ann["name"]))
                continue
            part_counts[part] += 1
            counts[split][part] += 1
            try:
                seg = ann["segmentation"]
                if isinstance(seg, dict):
                    flags.add("rle")
                    counts[split]["rle"] += 1
                    mask = decode_rle(seg)
                    if mask.shape != (height, width) or not mask.any():
                        raise ValueError("Invalid RLE geometry")
                    n, _ = cv2.connectedComponents(mask)
                    if n > 2:
                        flags.add("disconnected_mask")
                    row["issues"].append(dict(id=ann["id"], error="RLE_REVIEW_REQUIRED", label=part,
                                              components=n - 1, pixels=int(mask.sum())))
                    continue
                counts[split]["polygon"] += 1
                if ann["iscrowd"] or len(seg) != 1 or len(seg[0]) % 2:
                    raise ValueError("Unsupported or malformed polygon")
                pts, _ = polygon(list(zip(seg[0][::2], seg[0][1::2])), width, height)
                row["objects"].append(dict(id=f"a-{ann['id']}", label=part, points=pts))
                if part == "pedicel":
                    at640 = raster(pts, width, height, 640, 2)
                    at960 = raster(pts, width, height, 960, 2)
                    row["masks"].append(dict(id=ann["id"], at640=at640, at960=at960))
                    if at640["cells"] < 5 or at640["coverage"] < .70:
                        flags.add("thin")
                if part == "fruit":
                    spans = np.ptp(np.asarray(pts), axis=0)
                    ratio = float(max(spans) / max(min(spans), 1))
                    flags.add("elongated_proxy" if ratio >= 1.35 else "round_proxy")
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                flags.add("polygon_issue")
                row["issues"].append(dict(id=ann["id"], error=str(exc), label=part))
        if part_counts["fruit"] >= 4:
            flags.add("crowded")
        if part_counts["pedicel"] >= 2:
            flags.add("competition_proxy")
        flags.add("pedicel_present" if part_counts["pedicel"] else "no_pedicel")
        if part_counts["pedicel"] != part_counts["calyx"] or part_counts["calyx"] != part_counts["fruit"]:
            flags.add("unlinked_parts")
        if not anns:
            flags.add("empty")
        row["flags"] = sorted(flags)
        row["counts"] = dict(part_counts)
        rows.append(row)
    identify_overlaps(rows, official, official_names, holdout, historic)
    for row in rows:
        for reason in row["exclude"]:
            counts[row["split"]]["excluded_" + reason] += 1
        for issue in row["issues"]:
            counts[row["split"]]["issues_" + issue["error"]] += 1
        masks = row["masks"]
        counts[row["split"]]["pedicel_640_empty"] += sum(m["at640"]["cells"] == 0 for m in masks)
        counts[row["split"]]["pedicel_960_empty"] += sum(m["at960"]["cells"] == 0 for m in masks)
    write_json(AUDIT, dict(split_summary={k: dict(v) for k, v in counts.items()},
                           references=dict(official=len(official), v41_holdout=len(holdout),
                                           historic_exact_hashes=len(historic)),
                           scene_independence="UNKNOWN", images={r["export_name"]: r for r in rows}))
    gallery(rows, ROOT / "evidence" / "v61_source_gallery.jpg")
    print(AUDIT)


def roi_rows(row):
    """Keep the crop only if all intersecting source polygons are fully inside it."""
    image = rgb(row["source_path"])
    windows = {}
    objects = [(obj, np.asarray(obj["points"])) for obj in row["objects"]]
    for target, vertices in objects:
        if target["label"] != "fruit":
            continue
        window = crop_window(vertices, row["width"], row["height"])
        x0, y0, x1, y1 = window
        origin, end = np.array([x0, y0]), np.array([x1, y1])
        nearby = [(obj, pts) for obj, pts in objects
                  if (pts.max(axis=0) > origin).all() and (pts.min(axis=0) < end).all()]
        if any(((pts < origin) | (pts > end)).any() for _, pts in nearby):
            continue
        cropped = [dict(obj, points=(pts - origin).tolist()) for obj, pts in nearby]
        if not any(o["label"] == "pedicel" for o in cropped):
            continue
        if window not in windows:
            windows[window] = dict(row, objects=cropped, width=x1 - x0, height=y1 - y0,
                                   roi_xyxy=list(window), parent_key=row["key"], roi_anchor_ids=[],
                                   key=f"{row['key']}:roi:{len(windows) + 1}",
                                   fingerprint=fingerprints(image.crop(window)))
        windows[window]["roi_anchor_ids"].append(target["id"])
    return list(windows.values())


def build(variant):
    report = read_json(AUDIT)
    destination = ROOT / f"dataset_v61_source_{variant}"
    chosen = {split: [] for split in SPLITS}
    rejected = []
    for row in report["images"].values():
        reason = row["exclude"] + [issue["error"] for issue in row["issues"]]
        if not row["objects"] or "no_pedicel" in row["flags"]:
            reason.append("NO_PEDICEL_COVERAGE_UNKNOWN")
        if any(m["at640"]["cells"] == 0 for m in row["masks"]):
            reason.append("PEDICEL_VANISHES_AT_640")
        if reason:
            rejected.append(dict(key=row["export_name"], reason=sorted(set(reason))))
            continue
        split = row["split"]
        sub = "valid" if split == "val" else split
        path = RAW / sub / row["export_name"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Source image changed after audit: {path}")
        base = dict(key=row["export_name"], source_path=path, source_id="roboflow-tomato-ripeness0429-v7",
                    original_name=row["original"], original_sha256=row["sha256"], group=row["group"],
                    reviewed=False, reviewer="", links=[], tags=[], visibility={}, fingerprint=row["fingerprint"],
                    width=row["width"], height=row["height"], objects=row["objects"])
        variants = roi_rows(base) if variant == "roi" else [base]
        if not variants:
            rejected.append(dict(key=row["export_name"], reason=["NO_COMPLETE_ROI_WITH_PEDICEL"]))
        chosen[split].extend(variants)
    # Prefer held-out derivatives when a visually similar crop appears in multiple splits.
    if variant == "roi":
        prior = []
        for split in reversed(SPLITS):
            filtered = []
            for row in chosen[split]:
                if any(is_near(row["fingerprint"], other) for other in prior):
                    rejected.append(dict(key=row["key"], reason=["DUPLICATE_ROI_ACROSS_SPLITS"]))
                else:
                    filtered.append(row)
            prior.extend(row["fingerprint"] for row in filtered)
            chosen[split] = filtered
    receipts = [dict(source=read_json(ROOT / "sources" / "ripeness0429-v7-source.json"),
                     archive=read_json(ROOT / "evidence" / "v61_zip.json")["sha256"], audit=sha(AUDIT))]
    publish_dataset(destination, chosen, split_classes(chosen), receipts, rejected, 42, True,
                    annotation_mode=EXPERIMENT, variant=variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", choices=("full_frame", "roi"))
    mode.add_argument("--verify-archive", action="store_true")
    mode.add_argument("--extract", action="store_true")
    options = parser.parse_args()
    if options.build:
        build(options.build)
    elif options.extract or options.verify_archive:
        check_archive(options.extract)
    else:
        audit()
