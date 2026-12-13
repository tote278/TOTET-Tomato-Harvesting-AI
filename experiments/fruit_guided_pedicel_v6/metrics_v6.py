"""Evaluate held-out V6 instance masks and verify an FP32 ONNX export."""

from collections import defaultdict
import csv
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np

from data_v6 import rgb, sha, write_json


MASK_METRICS = ("precision", "recall", "mAP50", "mAP50_95")


def binary_mask(points, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    vertices = np.rint(np.array(points) * 16).astype(np.int32)
    cv2.fillPoly(mask, [vertices], 1, shift=4)
    return mask


def predictions(result, name):
    if result.masks is None:
        return []
    return [(mask.astype(np.uint8), float(score), box) for mask, score, box, label in zip(
        result.masks.data.cpu().numpy() > 0.5, result.boxes.conf.tolist(),
        result.boxes.xyxy.cpu().numpy(), result.boxes.cls.tolist()) if result.names[int(label)] == name]


def scores(left, right):
    intersection = np.count_nonzero(left & right)
    union = np.count_nonzero(left | right)
    total = np.count_nonzero(left) + np.count_nonzero(right)
    return (intersection / union if union else 0.0, 2 * intersection / total if total else 0.0)


def match(left, right):
    options = [(scores(a, b)[0], i, j) for i, a in enumerate(left) for j, b in enumerate(right)]
    used_left, used_right, pairs = set(), set(), []
    for overlap, i, j in sorted(options, reverse=True):
        if overlap > 0 and i not in used_left and j not in used_right:
            pairs.append((i, j))
            used_left.add(i)
            used_right.add(j)
    return pairs


def skeleton(mask):
    # Morphological centerline using a cross structuring element.
    padded = np.pad(mask, 1)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    output = np.zeros_like(padded)
    while padded.any():
        eroded = cv2.erode(padded, cross, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        opened = cv2.dilate(eroded, cross)
        output |= padded & ~opened
        padded = eroded
    return output[1:-1, 1:-1]


def centerline_f1(left, right):
    a, b = skeleton(left), skeleton(right)
    window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    precision = int(np.count_nonzero(a & cv2.dilate(b, window))) / max(int(a.sum()), 1)
    recall = int(np.count_nonzero(b & cv2.dilate(a, window))) / max(int(b.sum()), 1)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def centerline_distances(truth, predicted):
    """GT coverage at the existing 2-native-pixel diagnostic tolerance and symmetric mean distance."""
    gt = skeleton(truth) > 0
    observed = skeleton(predicted) > 0
    if not gt.any() or not observed.any():
        return 0., None
    to_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    to_obs = cv2.distanceTransform((~observed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return float((to_obs[gt] <= 2.).mean()), float((to_obs[gt].mean() + to_gt[observed].mean()) / 2)


def average(values):
    return float(np.mean(values)) if values else None


def gallery(image, truth, predicted, output, status):
    overlay = image.copy()
    for mask in truth:
        overlay[mask.astype(bool)] = (63, 245, 112)
    for mask in predicted:
        overlay[mask.astype(bool)] = (21, 144, 255)
    labeled = cv2.addWeighted(image, 0.52, overlay, 0.48, 0)
    cv2.putText(labeled, f"{status}  green: GT  orange: prediction", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if not cv2.imwrite(str(output), labeled):
        raise OSError(f"Writing gallery image failed: {output}")


def evaluate(YOLO, checkpoint, dataset, manifest, split, inference, stage):
    import torch

    model = YOLO(str(checkpoint))
    torch.cuda.reset_peak_memory_stats()
    stats = model.val(data=str(dataset / "data.yaml"), split=split, device=0, imgsz=inference["imgsz"],
                      batch=4, workers=0, plots=True, project=str(stage), name="ultralytics")
    names = manifest["names"]
    classes = {name: dict.fromkeys(MASK_METRICS) for name in names}
    for row_index, class_id in enumerate(stats.seg.ap_class_index):
        values = stats.seg.class_result(row_index)
        classes[names[int(class_id)]] = dict(zip(MASK_METRICS, (float(v) for v in values)))
    if not any(row["mAP50"] is not None for row in classes.values()):
        raise ValueError("Mask validation returned no evaluable classes")

    rows, gt_scores, gallery_counts = [], [], defaultdict(int)
    centerline_coverage, centerline_errors = [], []
    empty_fp = negatives = 0
    for entry in manifest["images"]:
        if entry["split"] != split:
            continue
        bgr = cv2.cvtColor(np.asarray(rgb(dataset / entry["image"])), cv2.COLOR_RGB2BGR)
        truth = [binary_mask(obj["points"], *bgr.shape[:2])
                 for obj in entry["objects"] if obj["label"] == "pedicel"]
        torch.cuda.synchronize()
        start = perf_counter()
        result = model.predict(bgr, device=0, **inference)[0]
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        predicted = [value[0] for value in predictions(result, "pedicel")]
        pairs = match(truth, predicted)
        metrics = {i: (*scores(truth[i], predicted[j]), centerline_f1(truth[i], predicted[j]))
                   for i, j in pairs}
        sample = [metrics.get(i, (0.0, 0.0, 0.0)) for i in range(len(truth))]
        gt_scores.extend(sample)
        distances = [centerline_distances(truth[i], predicted[j]) for i, j in pairs]
        centerline_coverage.extend([d[0] for d in distances] + [0.] * (len(truth) - len(pairs)))
        centerline_errors.extend(d[1] for d in distances if d[1] is not None)
        negatives += not truth
        empty_fp += not truth and bool(predicted)
        good = (len(pairs) == len(truth) == len(predicted) and all(value[0] >= 0.5 for value in sample))
        status = "success" if good else "failure"
        if gallery_counts[status] < 12:
            folder = stage / "gallery" / status
            folder.mkdir(parents=True, exist_ok=True)
            gallery(bgr, truth, predicted, folder / (Path(entry["image"]).stem + ".jpg"), status)
            gallery_counts[status] += 1
        rows.append(dict(image=entry["image"], latency_ms=elapsed, ground_truth=len(truth), predicted=len(predicted),
                         matched=len(pairs), pedicel_iou=average([v[0] for v in sample]),
                         pedicel_dice=average([v[1] for v in sample]), centerline_f1_2px=average([v[2] for v in sample]),
                         gallery_category=status))
    with (stage / "metrics_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    latencies = [row["latency_ms"] for row in rows]
    warm = latencies[1:]
    write_json(stage / "metrics.json", dict(
        status="PASS", split=split, checkpoint_sha256=sha(checkpoint), image_count=len(rows),
        manifest_sha256=sha(dataset / "manifest.json"), inference=inference,
        mask_metrics_note="Ultralytics PR/AP sweep, precision and recall at its best-mean-F1 operating point",
        mask_metrics=classes, mask_map50=float(stats.seg.map50), mask_map50_95=float(stats.seg.map),
        pedicel_iou=average([v[0] for v in gt_scores]), pedicel_dice=average([v[1] for v in gt_scores]),
        pedicel_gt_instances=len(gt_scores), centerline_f1_2px=average([v[2] for v in gt_scores]),
        centerline_note="Native pixels, centerline F1 for one-to-one matched masks, missed GT grounds score zero",
        images_without_pedicels=negatives, images_without_pedicels_with_prediction=empty_fp,
        keypoint_error=None, association_accuracy=None, wrong_fruit_pedicel_rate=None,
        occlusion_rejection_rate=None, unavailable_metric_status="NOT_EVALUATED",
        centerline_coverage_2px=average(centerline_coverage),
        centerline_symmetric_distance_px_matched=average(centerline_errors),
        centerline_distance_evaluable_instances=len(centerline_errors), latency_first_ms=latencies[0],
        inference_fps_warm=len(warm)*1000/sum(warm) if warm and sum(warm) > 0 else None,
        latency_warm_median_ms=float(np.median(warm)) if warm else None,
        latency_warm_p95_ms=float(np.percentile(warm, 95)) if warm else None,
        peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_vram_reserved_bytes=torch.cuda.max_memory_reserved(), checkpoint_bytes=checkpoint.stat().st_size))


def export_onnx(YOLO, checkpoint, dataset, manifest, inference, stage):
    import onnx
    import onnxruntime as ort

    copy = stage / "v6.pt"
    shutil.copyfile(checkpoint, copy)
    exported = Path(YOLO(str(copy)).export(format="onnx", imgsz=inference["imgsz"], batch=1,
                                          device="cpu", dynamic=False, half=False, nms=False,
                                          simplify=False, opset=13))
    copy.unlink()
    onnx.checker.check_model(str(exported))
    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 2:
        raise ValueError("Expected one RGB input and separate predictions and mask prototypes")
    pt, graph = YOLO(str(checkpoint)), YOLO(str(exported), task="segment")
    dataset_rows = [row for row in manifest["images"] if row["split"] == "val"]
    # Cap validation samples, retaining a mix of positive and negative frames.
    pos = [row for row in dataset_rows if any(obj["label"] == "pedicel" for obj in row["objects"])]
    neg = [row for row in dataset_rows if row not in pos]
    sample = (pos[:20] + neg[:4]) or dataset_rows[:24]
    checks, matched_pedicels, mismatches = [], 0, 0
    for entry in sample:
        image = cv2.cvtColor(np.asarray(rgb(dataset / entry["image"])), cv2.COLOR_RGB2BGR)
        left = pt.predict(image, device="cpu", rect=False, **inference)[0]
        right = graph.predict(image, device="cpu", rect=False, **inference)[0]
        for name in manifest["names"]:
            a, b = predictions(left, name), predictions(right, name)
            pairs = match([p[0] for p in a], [p[0] for p in b])
            passed = len(a) == len(b) == len(pairs)
            for i, j in pairs:
                iou, _ = scores(a[i][0], b[j][0])
                delta = abs(a[i][1] - b[j][1])
                box_delta = float(np.max(np.abs(a[i][2] - b[j][2])))
                passed &= iou >= 0.98 and delta <= 0.01 and box_delta <= 1.0
                if name == "pedicel":
                    matched_pedicels += 1
                checks.append(dict(image=entry["image"], label=name, mask_iou=iou,
                                   confidence_delta=delta, box_delta_px=box_delta))
            if not passed:
                mismatches += 1
                checks.append(dict(image=entry["image"], label=name, status="FAIL", pt=len(a), onnx=len(b)))
    status = "PASS" if not mismatches and matched_pedicels else "FAIL"
    write_json(stage / "parity.json", dict(status=status, split="val", images=len(sample),
               matched_pedicels=matched_pedicels, mismatches=mismatches, checkpoint_sha256=sha(checkpoint),
               onnx_sha256=sha(exported), onnx_bytes=exported.stat().st_size, checks=checks))
    print(f"ONNX PT parity {status} on {len(sample)} validation images")
