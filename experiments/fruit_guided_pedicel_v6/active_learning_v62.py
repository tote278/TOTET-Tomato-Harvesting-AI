"""Build a small human review queue from both A checkpoints using development TRAIN only."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from active_learning_v611 import train_candidates
from data_v6 import CLASSES, ROOT, inside, publish, read_json, rgb, sha, write_json
from data_v611 import ASSOCIATION, REVIEW, REVIEW_SEED, dataset_location, draft_review
from fusion_v6 import skeleton_path
from metrics_v6 import binary_mask, match, predictions, scores
from pipeline_v6 import INFERENCE, runtime


def load_run(variant):
    dataset = dataset_location("source", variant, "r2").resolve()
    run = ROOT / "runs" / f"v611-source-{variant}-r2"
    inputs = read_json(run / "v6_inputs.json")
    completed = read_json(run / "completed.json")
    checkpoint = run / "weights" / "best.pt"
    manifest_sha256, checkpoint_sha256 = sha(dataset / "manifest.json"), sha(checkpoint)
    manifest = read_json(dataset / "manifest.json")
    if (manifest["v611_gate"] != "PASS" or manifest["v611_revision"] != "r2"
            or manifest["names"] != list(CLASSES[:3]) or completed["status"] != "PASS"
            or any(record["variant"] != variant or record["annotation_mode"] != "SOURCE_ANNOTATED"
                   for record in (manifest, inputs, completed))
            or Path(inputs["dataset"]).resolve() != dataset or inputs["manifest_sha256"] != manifest_sha256
            or completed["weights"]["best.pt"] != checkpoint_sha256):
        raise ValueError(f"A {variant} checkpoint and dataset provenance differ")
    return dataset, manifest, checkpoint, dict(manifest_sha256=manifest_sha256, checkpoint_sha256=checkpoint_sha256)


def development_windows(full, roi, roi_root, association, touched, full_root):
    full_holdout = [row for row in full["images"] if row["split"] != "train"]
    roi_holdout = [row for row in roi["images"] if row["split"] != "train"]
    holdout_groups = {row["group"] for row in full_holdout + roi_holdout}
    holdout_sources = {row["original_sha256"] for row in full_holdout + roi_holdout}
    for manifest in (full, roi):
        for row in manifest["images"]:
            if row["split"] == "train" and (row["source_split"] not in {"train", "val"}
                    or row["group"] in holdout_groups or row["original_sha256"] in holdout_sources):
                raise ValueError(f"Holdout membership entered the review pool: {row['key']}")
    available = {row["key"]: (row, path, source) for row, path, source in
                 train_candidates(full_root, full, association, touched)}
    windows = {}
    for row in roi["images"]:
        if row["split"] != "train":
            continue
        key = row["parent_key"]
        if (key in windows or row["source_split"] not in {"train", "val"} or row["group"] in holdout_groups
                or row["original_sha256"] in holdout_sources):
            raise ValueError(f"Holdout or repeated ROI parent entered the review pool: {key}")
        windows[key] = row
    for key, (parent, path, source) in sorted(available.items()):
        if (parent["source_split"] not in {"train", "val"} or source["split"] != parent["source_split"]
                or parent["group"] in holdout_groups or parent["original_sha256"] in holdout_sources):
            raise ValueError(f"Holdout parent entered the review pool: {key}")
        row = windows.get(key)
        if row is None:
            continue
        if any(row[field] != parent[field] for field in (
                "review_image_id", "source_split", "group", "original_sha256")):
            raise ValueError(f"ROI parent identity differs: {key}")
        roi_path = inside(roi_root, row["image"])
        if roi_path.parent != roi_root / "images" / "train" or sha(roi_path) != row["image_sha256"]:
            raise ValueError(f"ROI image path or digest differs: {key}")
        yield parent, path, source, row, roi_path


def mask_observations(result, shape):
    output = {name: predictions(result, name) for name in CLASSES[:3]}
    if any(mask.shape != shape for instances in output.values() for mask, _, _ in instances):
        raise ValueError("Model masks must use the exact observed pixel geometry")
    return output


def matched_masks(truth, observed):
    pairs = match(list(truth.values()), [mask for mask, _, _ in observed])
    keys = list(truth)
    return {keys[i]: observed[j] for i, j in pairs}


def window_diagnostics(truth, observed, mapped):
    results, panels, masks = {}, {}, {}
    shape = next(iter(truth["fruit"].values())).shape
    for category in ("calyx", "pedicel"):
        items = truth[category]
        masks[category] = {}
        results[category] = {}
        for model, matches in mapped.items():
            values = {key: float(scores(annotation, matches[category][key][0])[0])
                      if key in matches[category] else 0. for key, annotation in items.items()}
            results[category][model] = dict(annotation_ious=values,
                                            unmatched_predictions=len(observed[model][category]) - len(matches[category]),
                                            annotation_misses_iou50=sum(value < .5 for value in values.values()))
            masks[category][model] = np.zeros(shape, np.uint8)
            for mask, _, _ in observed[model][category]:
                masks[category][model] |= mask
        combined_annotation = np.zeros(shape, np.uint8)
        for mask in items.values():
            combined_annotation |= mask
        panels[category] = (combined_annotation, *masks[category].values())
    return results, panels


def source_geometry(target, linked, x0, y0, width, height):
    points = np.asarray(target["points"], dtype=float)
    _, _, fruit_w, fruit_h = cv2.boundingRect(points.astype(np.float32))
    largest, smallest = sorted(cv2.minAreaRect(points.astype(np.float32))[1], reverse=True)
    aspect = float(largest / smallest) if smallest else None
    span = max(fruit_w / width, fruit_h / height)
    flags = []
    if span >= .35:
        flags.append("LARGE_FRUIT_IN_SOURCE_FRAME")
    if aspect is not None and aspect >= 1.35:
        flags.append("ELONGATED_FRUIT_OUTLINE")
    if len(linked) != 1:
        flags.append("FRUIT_PEDICEL_LINK_UNRESOLVED")
    return points.min(axis=0) - [x0, y0], points.max(axis=0) - [x0, y0], span, aspect, flags


def analyze(parent, window, source, original, full, roi):
    x0, y0, x1, y1 = window["roi_xyxy"]
    crop = np.ascontiguousarray(original[y0:y1, x0:x1])
    h, w = crop.shape[:2]
    objects = {obj["id"]: obj for obj in window["objects"]}
    truth = {name: {key: binary_mask(obj["points"], h, w) for key, obj in objects.items() if obj["label"] == name}
             for name in CLASSES[:3]}
    full_crop = {name: [(mask[y0:y1, x0:x1], confidence, box) for mask, confidence, box in observed
                         if mask[y0:y1, x0:x1].any()] for name, observed in full.items()}
    observed = dict(a_full=full_crop, a_roi=roi)
    mapped = {name: {category: matched_masks(truth[category], masks[category]) for category in truth}
              for name, masks in observed.items()}
    contextual_metrics, contextual_masks = window_diagnostics(truth, observed, mapped)
    anchors = set(window["roi_anchor_ids"])
    rows, visuals = [], {}
    for key in sorted(anchors):
        if key not in truth["fruit"]:
            raise ValueError(f"ROI anchor is missing from annotated objects: {window['key']} {key}")
        links = [link for link in source["proposals"] if link["fruit"] == key
                 and link["calyx"] in truth["calyx"] and link["pedicel"] in truth["pedicel"]]
        target = dict(objects[key], points=(np.asarray(objects[key]["points"]) + (x0, y0)).tolist())
        low, high, span, aspect, flags = source_geometry(target, links, x0, y0, parent["width"], parent["height"])
        requested = {"fruit": key}
        if len(links) == 1:
            requested.update({category: links[0][category] for category in ("calyx", "pedicel")})
            pedicel = truth["pedicel"][requested["pedicel"]]
            path, reason = skeleton_path(pedicel)
            if reason:
                flags.append("PEDICEL_TOPOLOGY_NEEDS_REVIEW")
            else:
                samples = np.asarray(path)
                arc = np.linalg.norm(np.diff(samples, axis=0), axis=1).sum()
                chord = np.linalg.norm(samples[-1] - samples[0])
                if arc / chord >= 1.15:
                    flags.append("CURVED_PEDICEL_OUTLINE")
            if pedicel[0].any() or pedicel[-1].any() or pedicel[:, 0].any() or pedicel[:, -1].any():
                flags.append("PEDICEL_TOUCHES_CROP_EDGE")
        detail, target_masks, disagreement = {}, {}, {}
        for category, object_id in requested.items():
            annotation = truth[category][object_id]
            detail[category] = {}
            model_masks = {}
            for model in observed:
                pair = mapped[model][category].get(object_id)
                mask, confidence = (pair[0], pair[1]) if pair else (np.zeros_like(annotation), None)
                model_masks[model] = mask
                iou, dice = scores(annotation, mask)
                detail[category][model] = dict(iou=float(iou), dice=float(dice), confidence=confidence,
                                               miss_iou50=bool(iou < .5))
            disagreement[category] = float(1 - scores(*model_masks.values())[0]) if any(
                m.any() for m in model_masks.values()) else 0.
            target_masks[category] = (annotation, *model_masks.values())
        # Missing/poor pedicel masks lead. Geometry and source composition break close calls.
        weights = dict(fruit=.5, calyx=1., pedicel=2.)
        error = sum(weights[c] * sum(1 - value["iou"] for value in models.values()) / 2
                    for c, models in detail.items())
        if "pedicel" not in detail:
            # A window-level error can guide review, while the chosen fruit's link stays unresolved.
            metrics = contextual_metrics["pedicel"].values()
            error += sum(sum(1 - iou for iou in item["annotation_ious"].values()) /
                         max(1, len(item["annotation_ious"])) for item in metrics)
            target_masks.update(contextual_masks)
        score = error + sum(weights[c] * value / 2 for c, value in disagreement.items()) + .2 * len(flags)
        rows.append(dict(target_id=key, annotated_roi_bbox_xyxy=[*low.tolist(), *high.tolist()],
                         fruit_span_fraction=round(span, 4), fruit_outline_aspect=aspect, flags=flags,
                         source_association="AUTO_PROPOSED" if len(links) == 1 else "UNRESOLVED",
                         source_link=links[0] if len(links) == 1 else None, mask_metrics=detail,
                         contextual_mask_metrics=contextual_metrics if len(links) != 1 else None,
                         model_mask_disagreement=disagreement, ranking_score=round(score, 6)))
        visuals[key] = target_masks
    if not rows:
        raise ValueError(f"ROI has no source fruit anchor: {window['key']}")
    chosen = max(rows, key=lambda row: (row["source_link"] is not None, row["ranking_score"], row["target_id"]))
    record = dict(id=parent["review_image_id"], group=parent["group"], original_name=parent["original_name"],
                  split="train", source_split=parent["source_split"], parent_key=parent["key"],
                  native_frame=parent["image"], native_frame_sha256=parent["image_sha256"],
                  digital_crop=window["image"], digital_crop_sha256=window["image_sha256"],
                  roi_xyxy=window["roi_xyxy"], target_count=len(rows), review_status="PENDING", **chosen)
    return record, crop, visuals[chosen["target_id"]]


def preview(crop, masks, contextual):
    colors = dict(fruit=(236, 121, 46), calyx=(100, 232, 158), pedicel=(56, 240, 255))
    panels = []
    for i, title in enumerate(("Source annotation", "A Full", "A ROI")):
        if contextual:
            title += " | context unlinked"
        overlay = crop.copy()
        for name, parts in masks.items():
            overlay[parts[i].astype(bool)] = colors[name]
        image = cv2.addWeighted(crop, .55, overlay, .45, 0)
        scale = min(1., 416 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = cv2.copyMakeBorder(image, 25, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        cv2.putText(image, title, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
        panels.append(image)
    return np.concatenate(panels, axis=1)


def select_review_queue(ranked, queue_size):
    resolved = [item for item in ranked if item[0]["source_link"] is not None]
    unresolved = [item for item in ranked if item[0]["source_link"] is None]
    resolved.sort(key=lambda item: (not any(flag in item[0]["flags"] for flag in (
        "CURVED_PEDICEL_OUTLINE", "PEDICEL_TOPOLOGY_NEEDS_REVIEW", "PEDICEL_TOUCHES_CROP_EDGE")),
        -item[0]["ranking_score"], item[0]["id"]))
    chosen, groups, used_ids = [], set(), set()
    for pool, limit in ((resolved, queue_size // 2), (unresolved, queue_size - queue_size // 2),
                        (ranked, queue_size), (ranked, queue_size)):
        added = 0
        for item in pool:
            row = item[0]
            if added >= limit or len(chosen) >= queue_size:
                break
            if row["id"] in used_ids or (row["group"] in groups and pool is not ranked):
                continue
            if row["group"] in groups and any(candidate[0]["group"] not in groups for candidate in ranked):
                continue
            chosen.append(item)
            groups.add(row["group"])
            used_ids.add(row["id"])
            added += 1
    return chosen


def run(args, destination):
    full_root, full, full_pt, full_receipt = load_run("full_frame")
    roi_root, roi, roi_pt, roi_receipt = load_run("roi")
    association_sha256 = sha(ASSOCIATION)
    if any(manifest["source_reviews"][0]["association_audit_sha256"] != association_sha256
           for manifest in (full, roi)):
        raise ValueError("Use the association audit pinned by both A manifests")
    association = read_json(ASSOCIATION)["images"]
    touched = draft_review(read_json(REVIEW / "review.json"), read_json(args.review))
    windows = list(development_windows(full, roi, roi_root, association, touched, full_root))
    if not windows:
        raise ValueError("No unreviewed development training image has an eligible paired ROI")
    if args.limit:
        windows = windows[:args.limit]
    torch, yolo = runtime()
    if args.device == "cpu":
        torch.set_num_threads(4)
    full_model, roi_model = yolo(str(full_pt)), yolo(str(roi_pt))
    ranked = []
    for parent, parent_path, source, row, roi_path in windows:
        parent_image, roi_image = rgb(parent_path), rgb(roi_path)
        x0, y0, x1, y1 = row["roi_xyxy"]
        if (parent_image.size != (parent["width"], parent["height"])
                or roi_image.size != (row["width"], row["height"])
                or not (0 <= x0 < x1 <= parent["width"] and 0 <= y0 < y1 <= parent["height"])
                or not np.array_equal(np.asarray(parent_image.crop((x0, y0, x1, y1))), np.asarray(roi_image))):
            raise ValueError(f"EXIF-oriented paired geometry differs: {row['key']}")
        parent_bgr = cv2.cvtColor(np.asarray(parent_image), cv2.COLOR_RGB2BGR)
        roi_bgr = cv2.cvtColor(np.asarray(roi_image), cv2.COLOR_RGB2BGR)
        masks = []
        for image, model in ((parent_bgr, full_model), (roi_bgr, roi_model)):
            result, = model.predict(image, device=args.device, save=False, **INFERENCE)
            masks.append(mask_observations(result, image.shape[:2]))
        record, crop, best_masks = analyze(parent, row, source, parent_bgr, *masks)
        ranked.append((record, preview(crop, best_masks, record["source_link"] is None)))
    ranked.sort(key=lambda item: (-item[0]["ranking_score"], item[0]["id"]))
    gallery = destination / "review"
    gallery.mkdir()
    queue = []
    for position, (row, rendered) in enumerate(select_review_queue(ranked, args.queue_size), 1):
        filename = f"{position:02d}-{row['id']}.jpg"
        if not cv2.imwrite(str(gallery / filename), rendered):
            raise OSError(f"Cannot write review preview: {filename}")
        queue.append(dict(row, queue_position=position, preview=f"review/{filename}"))
    write_json(destination / "review_queue.json", dict(
        schema="totet.v62.active_learning_queue_v1", status="REVIEW_QUEUE", split="train",
        intended_use="Training development review, in-sample for A; no independent accuracy or model selection",
        checkpoints=dict(a_full=full_receipt, a_roi=roi_receipt), association_sha256=association_sha256,
        review_sha256=sha(args.review), inference=INFERENCE, device=args.device,
        ranked_images=len(ranked), review_images=len(queue), review_groups=len({row["group"] for row in queue}),
        target_rule=("One source anchor per parent, preferring a proposed link; half of slots prioritize traced "
                     "or difficult source-linked geometry and half prioritize unresolved associations when available. "
                     "Prefer distinct filename groups."),
        excluded_from_ranking="Images already touched by a reviewer, unpaired parents, validation and test",
        limits=dict(native_closeup="UNKNOWN", occlusion="UNKNOWN", cultivar="UNKNOWN", scene_independence="UNKNOWN"),
        flags=dict(Counter(flag for row in queue for flag in row["flags"])), pseudo_labels_accepted=0,
        rows=queue, PROTOCOL_PENDING=True, READY_FOR_CUT=False, execution_authorized=False))
    print(f"Ranked {len(ranked)} paired TRAIN images and queued {len(queue)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=REVIEW_SEED)
    parser.add_argument("--device", choices=("cpu", "0"), default="cpu")
    parser.add_argument("--queue-size", type=int, default=20)
    parser.add_argument("--limit", type=int, help="Optional candidate cap for inference-only smoke testing")
    args = parser.parse_args()
    if not 1 <= args.queue_size <= 40 or args.limit is not None and args.limit < 1:
        parser.error("Use 1–40 review images and a positive candidate cap")
    publish(args.output.resolve(), lambda destination: run(args, destination))
