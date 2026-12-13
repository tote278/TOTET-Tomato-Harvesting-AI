"""Compare full-frame and ROI segmentation on the same validation windows."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from data_v6 import ROOT, load_dataset, read_json, rgb, sha, write_json
from metrics_v6 import binary_mask, centerline_f1, match, predictions, scores
from pipeline_v6 import INFERENCE, runtime
from source_v61 import raster


def model_from_receipt(YOLO, run, dataset):
    inputs, completed = [read_json(run / name) for name in ("v6_inputs.json", "completed.json")]
    path = run / "weights" / "best.pt"
    if (inputs["manifest_sha256"] != sha(dataset / "manifest.json") or completed["status"] != "PASS"
            or completed["weights"]["best.pt"] != sha(path)):
        raise ValueError(f"Run, checkpoint and dataset do not match: {run}")
    return YOLO(str(path)), sha(path)


def measure(truth, predicted):
    pairs = match(truth, predicted)
    per_instance = np.zeros((len(truth), 3))
    for gt, prediction in pairs:
        pair = truth[gt], predicted[prediction]
        per_instance[gt] = (*scores(*pair), centerline_f1(*pair))
    return dict(values=per_instance.tolist(), true_masks=len(truth), predicted_masks=len(predicted),
                matched=len(pairs), matched_iou50=int((per_instance[:, 0] >= .5).sum()))


def compare(args):
    if args.output.exists():
        raise ValueError(f"Existing comparison result: {args.output}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime" / "settings"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    full_root, roi_root = args.full_dataset.resolve(), args.roi_dataset.resolve()
    full_data, roi_data = load_dataset(full_root), load_dataset(roi_root)
    if full_data["variant"] != "full_frame" or roi_data["variant"] != "roi":
        raise ValueError("Use the full-frame dataset and its paired ROI dataset")
    if full_data["annotation_mode"] != roi_data["annotation_mode"] or full_data["names"] != roi_data["names"]:
        raise ValueError("Paired datasets must use the same annotation mode and class map")
    parents = {r["key"]: r for r in full_data["images"] if r["split"] == "val"}
    cases = [r for r in roi_data["images"] if r["split"] == "val"]
    different = [r["key"] for r in cases if r["parent_key"] not in parents]
    if different or not cases:
        raise ValueError(f"Missing validation parents for ROI comparison: {different}")
    if not args.geometry_only:
        torch, YOLO = runtime()
        full, full_sha = model_from_receipt(YOLO, args.full, full_root)
        roi, roi_sha = model_from_receipt(YOLO, args.roi, roi_root)
    timings = {"full_frame_per_parent": [], "roi_per_window": []}
    def run_model(model, bgr, timing):
        torch.cuda.synchronize()
        start = perf_counter()
        result = model.predict(bgr, device=0, **INFERENCE)[0]
        torch.cuda.synchronize()
        timings[timing].append((perf_counter() - start) * 1000)
        return [p[0] for p in predictions(result, "pedicel")]
    rows, sampled_shapes = [], []
    cached_parent = None
    for row in cases:
        parent = parents[row["parent_key"]]
        x0, y0, x1, y1 = row["roi_xyxy"]
        original = {obj["id"]: obj for obj in parent["objects"]}
        pedicels = [obj for obj in row["objects"] if obj["label"] == "pedicel"]
        for obj in pedicels:
            source_obj = original[obj["id"]]
            if source_obj["label"] != obj["label"] or not np.allclose(
                    np.asarray(obj["points"]) + (x0, y0), source_obj["points"], rtol=0, atol=1e-7):
                raise ValueError(f"ROI pedicel mask does not match the full frame: {row['key']} {obj['id']}")
            sampled_shapes.append(dict(window=row["key"], pedicel=obj["id"], resolutions={
                str(size): dict(full_frame=raster(source_obj["points"], parent["width"], parent["height"], size, 2),
                                roi=raster(obj["points"], row["width"], row["height"], size, 2))
                for size in (640, 960)}))
        if args.geometry_only:
            continue
        if cached_parent != parent["key"]:
            source = cv2.cvtColor(np.asarray(rgb(full_root / parent["image"])), cv2.COLOR_RGB2BGR)
            full_masks = run_model(full, source, "full_frame_per_parent")
            cached_parent = parent["key"]
        crop = np.ascontiguousarray(source[y0:y1, x0:x1])
        truth = [binary_mask(o["points"], *crop.shape[:2]) for o in pedicels]
        cropped = [mask[y0:y1, x0:x1] for mask in full_masks if mask[y0:y1, x0:x1].any()]
        runs = dict(full_frame=measure(truth, cropped), roi=measure(truth, run_model(roi, crop, "roi_per_window")))
        rows.append(dict(window=row["key"], parent=parent["key"], roi_xyxy=row["roi_xyxy"], **runs))
    raster_summary = {}
    for size in ("640", "960"):
        raster_summary[size] = {}
        for mode in ("full_frame", "roi"):
            rasters = [sample["resolutions"][size][mode] for sample in sampled_shapes]
            raster_summary[size][mode] = dict(
                median_cells=float(np.median([shape["cells"] for shape in rasters])),
                median_coverage=float(np.median([shape["coverage"] for shape in rasters])),
                vanished=sum(shape["cells"] == 0 for shape in rasters))
    common = dict(split="val", scope=full_data["annotation_mode"], windows=len(cases),
                  parents=len({row["parent_key"] for row in cases}), instances=len(sampled_shapes),
                  full_frame_val_images=len(parents), mask_ratio=2,
                  rasterization=dict(summary=raster_summary, masks=sampled_shapes),
                  manifest_sha256=dict(full_frame=sha(full_root / "manifest.json"), roi=sha(roi_root / "manifest.json")))
    if args.geometry_only:
        write_json(args.output, common)
        print(args.output)
        return
    summary = {}
    for model in ("full_frame", "roi"):
        values = np.asarray([v for row in rows for v in row[model]["values"]])
        summary[model] = dict(zip(("iou", "dice", "centerline_f1_2px"), values.mean(axis=0).tolist()))
        summary[model]["predicted_masks"] = sum(row[model]["predicted_masks"] for row in rows)
        summary[model]["matched_iou50"] = sum(row[model]["matched_iou50"] for row in rows)
    write_json(args.output, dict(common, checkpoint_sha256=dict(full_frame=full_sha, roi=roi_sha), inference=INFERENCE,
               summary=summary, latency={mode: dict(cold_ms=ms[0],
                                                    warm_p50_ms=float(np.median(ms[1:])) if len(ms) > 1 else None,
                                                    warm_p95_ms=float(np.percentile(ms[1:], 95)) if len(ms) > 1 else None)
                                        for mode, ms in timings.items()},
               association_accuracy=None, rows=rows))
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="Completed full-frame run")
    parser.add_argument("--roi", type=Path, help="Completed ROI run")
    parser.add_argument("--full-dataset", type=Path, default=ROOT / "dataset_v61_source_full_frame")
    parser.add_argument("--roi-dataset", type=Path, default=ROOT / "dataset_v61_source_roi")
    parser.add_argument("--geometry-only", action="store_true", help="Compare mask rasterization without model inference")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not args.geometry_only and (not args.full or not args.roi):
        parser.error("Both --full and --roi completed runs are required for inference")
    compare(args)
