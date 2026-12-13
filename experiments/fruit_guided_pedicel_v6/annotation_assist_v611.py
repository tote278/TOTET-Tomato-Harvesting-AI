"""Benchmark local mask proposals without mutating reviewed or source labels."""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from data_v6 import CLASSES, ROOT, inside, publish, read_json, rgb, sha, write_json


REVIEW = ROOT / "review_ripeness0429_v7"
OUTPUT = ROOT / "evidence" / "v611_mask_benchmark"
WEIGHTS = ROOT / "weights" / "v611-annotation"
DETECTOR = ROOT / "runs" / "smoke-20261205T070540718936Z" / "weights" / "best.pt"
ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
IDENTITY = ("image", "original_name", "original_sha256", "image_sha256", "width", "height")


def mask_geometry_sha256(item):
    data = [item["label"], [[float(x), float(y)] for x, y in item["points"]]]
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load_mask_proposals(path, image_id, image_sha256):
    """Return display-only candidates for the exact oriented image."""
    path = Path(path)
    if not path.is_file():
        return []
    payload = read_json(path)
    if payload.get("schema") != "v611-mask-proposals-v1":
        raise ValueError("Unsupported mask proposal schema")
    return [
        row for row in payload["by_image"].get(image_id, [])
        if row["image_sha256"] == image_sha256 and row["state"] == "AUTO_PROPOSED"
    ]


def mask_from_points(points, shape):
    mask = np.zeros(shape, np.uint8)
    vertices = np.rint(np.asarray(points) * 256).astype(np.int32)
    cv2.fillPoly(mask, [vertices], 1, shift=8)
    return mask


def mask_prompt(mask, other):
    """Derive a padded box, an interior point and up to two local negative points."""
    x, y, width, height = cv2.boundingRect(mask)
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    foreground_y, foreground_x = np.unravel_index(distance.argmax(), mask.shape)
    padding = max(3, min(20, round(max(width, height) * .04)))
    x0, y0 = max(0, x - padding), max(0, y - padding)
    x1, y1 = min(mask.shape[1] - 1, x + width - 1 + padding), min(mask.shape[0] - 1, y + height - 1 + padding)
    distances = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)[y0:y1 + 1, x0:x1 + 1]
    neighbors = other[y0:y1 + 1, x0:x1 + 1]
    score = np.where(distances >= 2, np.minimum(distances, 30) + 4 * neighbors, -1)
    points, labels = [[int(foreground_x), int(foreground_y)]], [1]
    for _ in range(2):
        row, col = np.unravel_index(score.argmax(), score.shape)
        if score[row, col] < 0:
            points.append(points[0])
            labels.append(-1)
            continue
        points.append([int(x0 + col), int(y0 + row)])
        labels.append(0)
        exclusion = max(3, min(width, height) // 3)
        score[max(0, row - exclusion):row + exclusion + 1, max(0, col - exclusion):col + exclusion + 1] = -1
    return dict(bbox=[x0, y0, x1, y1], points=points, labels=labels)


def opencv_close(mask, other):
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask | (closed & ~other)


def mask_iou(a, b):
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return float(intersection / union) if union else None


def contours(mask):
    paths, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    exterior, holes = [], []
    for index, path in enumerate(paths):
        if len(path) < 3 or cv2.contourArea(path) == 0:
            continue
        depth = 0
        parent = hierarchy[0, index, 3]
        while parent >= 0:
            depth += 1
            parent = hierarchy[0, parent, 3]
        (holes if depth % 2 else exterior).append(path.reshape(-1, 2).tolist())
    return exterior, holes


def select_images(args):
    source, reviewed = read_json(args.source), read_json(args.reviewed)
    if source["source"]["id"] != reviewed["source"]["id"]:
        raise ValueError("Benchmark inputs refer to different source collections")
    by_id = {row["id"]: row for row in reviewed["images"]}
    selected = []
    for row in source["images"]:
        if row["id"] not in args.images:
            continue
        reference = by_id[row["id"]]
        if any(reference[field] != row[field] for field in IDENTITY):
            raise ValueError(f"Image identity mismatch: {row['id']}")
        image_path = inside(args.source.parent, row["image"])
        if sha(image_path) != row["image_sha256"] or rgb(image_path).size != (row["width"], row["height"]):
            raise ValueError(f"Oriented image mismatch: {row['id']}")
        accepted = {obj["id"]: obj for obj in reference["objects"] if obj.get("review_decision") == "accepted"}
        selected.append((row, image_path, accepted))
    if {row["id"] for row, _, _ in selected} != set(args.images) or not set(args.confirmed) <= set(args.images):
        raise ValueError("Unknown benchmark image or confirmed cohort ID")
    return selected


def match_annotations(path, objects, masks, shape):
    """Match detector labels one-to-one within class and retain unpaired regions for review."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            category, *points = line.split()
            vertices = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            vertices *= [shape[1], shape[0]]
            candidate = mask_from_points(vertices, shape)
            rows.append((CLASSES[int(category)], candidate))
    if not rows:
        return {}, []
    scores = [
        (mask_iou(mask, predicted), i, j)
        for i, (obj, mask) in enumerate(zip(objects, masks))
        for j, (label, predicted) in enumerate(rows)
        if obj["label"] == label
    ]
    matches, assigned = {}, set()
    for score, i, j in sorted(scores, key=lambda entry: -entry[0]):
        if score >= .1 and i not in matches and j not in assigned:
            matches[i] = j
            assigned.add(j)
    unmatched = [
        dict(label=label, polygons=contours(candidate)[0], state="AUTO_PROPOSED")
        for j, (label, candidate) in enumerate(rows) if j not in assigned
    ]
    return {i: rows[j][1] for i, j in matches.items()}, unmatched


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        for cohort in (row["cohort"], "all"):
            for label in (row["class"], "all"):
                groups[(row["method"], cohort, label)].append(row)
    summaries = []
    for (method, cohort, label), rows in sorted(groups.items()):
        matched = [row for row in rows if row["source_iou"] is not None]
        verified = [row for row in rows if row["review_reference"]]
        scores = [row["review_iou"] for row in verified if row["review_iou"] is not None]
        summaries.append(dict(
            method=method, cohort=cohort, label=label, prompts=len(rows), nonempty_masks=len(matched),
            drawable_candidates=sum(row["drawable"] for row in rows),
            mean_source_iou=round(mean(row["source_iou"] for row in matched), 4) if matched else None,
            reviewed_mask_references=len(verified), reviewed_reference_matches=len(scores),
            median_review_iou=round(median(scores), 4) if scores else None,
            review_iou50_count=sum(score >= .5 for score in scores),
            review_iou75_count=sum(score >= .75 for score in scores),
        ))
    return summaries


def benchmark(args, output):
    import torch
    import ultralytics
    from ultralytics.data.annotator import auto_annotate
    from ultralytics.models.sam.predict import Predictor, SAM2Predictor

    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("An available CUDA device is required for the benchmark")
    for model in (args.mobile_sam, args.sam2, args.detector):
        if not model.is_file():
            raise FileNotFoundError(model)
    selected = select_images(args)
    auto_dir = output / "auto_annotate_labels"
    with TemporaryDirectory(dir=output) as temporary:
        inputs = Path(temporary)
        for row, path, _ in selected:
            shutil.copyfile(path, inputs / f"{row['id']}.png")
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(args.device)
        start = perf_counter()
        auto_annotate(inputs, det_model=str(args.detector), sam_model=str(args.mobile_sam), device=args.device,
                      conf=.25, iou=.45, imgsz=640, max_det=50, output_dir=auto_dir)
        torch.cuda.synchronize(args.device)
        auto_seconds = perf_counter() - start
        auto_memory = torch.cuda.max_memory_allocated(args.device)
    gc.collect()
    torch.cuda.empty_cache()

    models = {
        "mobile_sam": Predictor(overrides=dict(model=str(args.mobile_sam), device=args.device, imgsz=1024)),
        "sam2.1_t": SAM2Predictor(overrides=dict(model=str(args.sam2), device=args.device, imgsz=1024)),
    }
    timing = defaultdict(list)
    records, unmatched = [], []
    proposals = defaultdict(list)
    torch.cuda.reset_peak_memory_stats(args.device)
    for row, path, accepted in selected:
        shape = row["height"], row["width"]
        bgr = cv2.cvtColor(np.asarray(rgb(path)), cv2.COLOR_RGB2BGR)
        objects = row["objects"]
        masks = [mask_from_points(obj["points"], shape) for obj in objects]
        count = np.sum(masks, axis=0, dtype=np.uint16)
        other = [count > mask for mask in masks]
        prompts = [mask_prompt(mask, blocked) for mask, blocked in zip(masks, other)]
        auto_matches, unpaired = match_annotations(auto_dir / f"{row['id']}.txt", objects, masks, shape)
        unmatched.extend(dict(candidate, image_id=row["id"], image_sha256=row["image_sha256"]) for candidate in unpaired)
        start = perf_counter()
        predictions = {"opencv_close": [opencv_close(mask, blocked) for mask, blocked in zip(masks, other)],
                       "auto_annotate": [auto_matches.get(index) for index in range(len(objects))]}
        timing["opencv_close"].append(perf_counter() - start)
        for method, model in models.items():
            start = perf_counter()
            model.set_image(bgr)
            predictions[method] = []
            for offset in range(0, len(prompts), args.prompt_batch):
                chunk = prompts[offset:offset + args.prompt_batch]
                mask_data, _ = model.inference_features(
                    model.features, shape, bboxes=[prompt["bbox"] for prompt in chunk],
                    points=[prompt["points"] for prompt in chunk], labels=[prompt["labels"] for prompt in chunk],
                )
                if mask_data is None or len(mask_data) != len(chunk):
                    raise RuntimeError(f"Prompt order could not be preserved: {method}")
                predictions[method].extend(mask_data.cpu().numpy().astype(np.uint8))
            torch.cuda.synchronize(args.device)
            timing[method].append(perf_counter() - start)
            model.reset_image()
        print(f"{row['id']}: {len(objects)} source polygon prompts", flush=True)
        for index, obj in enumerate(objects):
            source = masks[index]
            verified = accepted.get(obj["id"])
            reference = mask_from_points(verified["points"], shape) if verified and verified["label"] == obj["label"] else None
            for method, results in predictions.items():
                candidate = results[index]
                nonempty = candidate is not None and candidate.any()
                exterior, holes = contours(candidate) if nonempty else ([], [])
                score = mask_iou(candidate, source) if nonempty else None
                entry = dict(
                    method=method, image_id=row["id"], image_sha256=row["image_sha256"],
                    original_sha256=row["original_sha256"], source_id=obj["id"], state="AUTO_PROPOSED",
                    source_geometry_sha256=mask_geometry_sha256(obj), source_iou=score,
                    **{"class": obj["label"]},
                )
                records.append(dict(entry, cohort="confirmed" if row["id"] in args.confirmed else "hard",
                                    review_reference=reference is not None, drawable=bool(exterior),
                                    review_iou=mask_iou(candidate, reference) if nonempty and reference is not None else None))
                if exterior:
                    proposals[row["id"]].append(dict(entry, polygons=exterior, holes=holes,
                                                      prompt=prompts[index] if method in models else None))
    write_json(output / "mask_proposals.json", dict(schema="v611-mask-proposals-v1", source=read_json(args.source)["source"],
                                                   by_image=proposals))
    write_json(output / "benchmark.json", dict(
        device=torch.cuda.get_device_name(args.device), total_vram_bytes=torch.cuda.get_device_properties(args.device).total_memory,
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        ultralytics=ultralytics.__version__, opencv=cv2.__version__,
        source_review_sha256=sha(args.source), reviewed_reference_sha256=sha(args.reviewed),
        images=[dict(id=row["id"], original_sha256=row["original_sha256"],
                     cohort="confirmed" if row["id"] in args.confirmed else "hard") for row, _, _ in selected],
        models={method: dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size, url=ASSETS + path.name)
                for method, path in (("mobile_sam", args.mobile_sam), ("sam2.1_t", args.sam2))},
        detector=dict(path=str(args.detector), sha256=sha(args.detector), role="V6.1 one-epoch full-frame smoke detector"),
        sam_imgsz=1024, prompt_batch=args.prompt_batch, auto_annotate_seconds=round(auto_seconds, 3),
        auto_annotate_peak_allocated_bytes=auto_memory, prompted_peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
        median_seconds_per_image={method: round(median(times), 4) for method, times in timing.items()},
        summaries=summarize(records), records=records, auto_annotate_unmatched=unmatched,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REVIEW / "review.json")
    parser.add_argument("--reviewed", type=Path, default=REVIEW / "reviewed_seed10.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--images", nargs="+", default=[f"img-{i:05}" for i in range(1, 11)])
    parser.add_argument("--confirmed", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mobile-sam", type=Path, default=WEIGHTS / "mobile_sam.pt")
    parser.add_argument("--sam2", type=Path, default=WEIGHTS / "sam2.1_t.pt")
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--prompt-batch", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    publish(args.output, lambda staging: benchmark(args, staging))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
