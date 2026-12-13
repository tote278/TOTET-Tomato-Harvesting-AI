"""Rank unreviewed train images using mask and proposed association disagreements."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from association_v611 import propose
from data_v6 import CLASSES, inside, read_json, rgb, sha
from data_v611 import ASSOCIATION, REVIEW, REVIEW_SEED, dataset_location, draft_review
from metrics_v6 import binary_mask, match, predictions, scores
from pipeline_v6 import INFERENCE, runtime


def train_candidates(dataset, manifest, association, touched):
    """Resolve and verify development TRAIN input paths only."""
    holdout = {row["group"] for row in manifest["images"] if row["split"] != "train"}
    seen = set()
    for row in manifest["images"]:
        if row["split"] != "train":
            continue
        key = row["review_image_id"]
        source = association[key]
        if row["source_split"] == "test" or source["split"] == "test" or row["group"] in holdout:
            raise ValueError(f"Holdout image or group entered the training pool: {key}")
        if key in seen:
            raise ValueError(f"Repeated full-frame review ID: {key}")
        seen.add(key)
        if row["reviewed"] or key in touched:
            continue
        path = inside(dataset, row["image"])
        label = inside(dataset, row["label"])
        if (path.parent != dataset / "images" / "train" or label.parent != dataset / "labels" / "train"
                or sha(path) != row["image_sha256"] or sha(label) != row["label_sha256"]):
            raise ValueError(f"Train image or label path/digest mismatch: {key}")
        yield row, path, source


def rank_row(row, source, result):
    """Compare source polygons and model masks in their native frame coordinates."""
    shape = (row["height"], row["width"])
    proposed_objects, correspondences, masks = [], {}, {}
    for category in CLASSES[:3]:
        truth = [obj for obj in row["objects"] if obj["label"] == category]
        observed = predictions(result, category)
        for mask, _, _ in observed:
            if mask.shape != shape:
                raise ValueError("A prediction mask does not share the source image geometry")
        native = [binary_mask(obj["points"], *shape) for obj in truth]
        pairs = [(i, j, scores(native[i], observed[j][0])[0])
                 for i, j in match(native, [mask for mask, _, _ in observed])]
        accepted = [(i, j, iou) for i, j, iou in pairs if iou >= 0.50]
        known, observed_ids = {i for i, _, _ in accepted}, {j for _, j, _ in accepted}
        for i, j, _ in accepted:
            correspondences[f"{category}-{j}"] = truth[i]["id"]
        masks[category] = dict(source=len(truth), predicted=len(observed),
                               matched_iou50=len(accepted), mean_iou_with_misses=(
                                   sum(iou for _, _, iou in pairs) / len(truth) if truth else None),
                               source_disagreement=[obj["id"] for i, obj in enumerate(truth) if i not in known],
                               unmatched_model=[dict(id=f"{category}-{j}", confidence=confidence,
                                                     box=box.astype(float).tolist())
                                                for j, (_, confidence, box) in enumerate(observed)
                                                if j not in observed_ids])
        for j, (mask, _, _) in enumerate(observed):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 1 and len(contours[0]) >= 3:
                proposed_objects.append(dict(id=f"{category}-{j}", label=category,
                                             points=contours[0].reshape(-1, 2).tolist()))
    observed = propose(dict(id=row["review_image_id"], image_sha256=row["image_sha256"], width=shape[1],
                            height=shape[0], objects=proposed_objects, links=[]))
    parts = ("fruit", "calyx", "pedicel")
    source_chains = {tuple(p[key] for key in parts) for p in source["proposals"]}
    mapped_chains = {tuple(correspondences.get(p[key]) for key in parts) for p in observed["proposals"]}
    complete_model_chains = {chain for chain in mapped_chains if None not in chain}
    disagreements = (sorted(source_chains - complete_model_chains), sorted(complete_model_chains - source_chains))
    uncertainty = sum((1 - (stats["mean_iou_with_misses"] or 0)) +
                      len(stats["unmatched_model"]) / max(1, stats["source"] + stats["predicted"])
                      for stats in masks.values())
    score = round(uncertainty + len(disagreements[0]) + len(disagreements[1]) +
                  int(None in {node for chain in mapped_chains for node in chain}), 6)
    return dict(id=row["review_image_id"], split="train", original_name=row["original_name"], group=row["group"],
                image=row["image"], train_image_sha256=row["image_sha256"], ranking_score=score,
                masks=masks, source_chain_only=disagreements[0], model_chain_only=disagreements[1],
                model_unmatched_chain_count=sum(any(p[key] not in correspondences for key in parts)
                                                for p in observed["proposals"]),
                association_provenance="AUTO_PROPOSED / MODEL_PROPOSED", review_status="PENDING")


def run(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    dataset, run_dir = args.dataset.resolve(), args.run.resolve()
    manifest_hash = sha(dataset / "manifest.json")
    manifest = read_json(dataset / "manifest.json")
    mode = manifest.get("annotation_mode")
    tier = {"SOURCE_ANNOTATED": "source", "AUTO_ASSISTED": "auto"}.get(mode)
    if (tier is None or manifest["variant"] != "full_frame" or manifest.get("v611_gate") != "PASS"
            or dataset != dataset_location(tier, "full_frame", manifest.get("v611_revision", ""))):
        raise ValueError("Use a published V6.1.1 full-frame dataset")
    inputs = read_json(run_dir / "v6_inputs.json")
    completed = read_json(run_dir / "completed.json")
    checkpoint = run_dir / "weights" / "best.pt"
    checkpoint_hash = sha(checkpoint)
    if (Path(inputs["dataset"]).resolve() != dataset or inputs["manifest_sha256"] != manifest_hash
            or completed["status"] != "PASS" or completed["weights"]["best.pt"] != checkpoint_hash):
        raise ValueError("Checkpoint must belong to the completed run for this dataset")
    sidecar_hash = sha(args.association)
    if sidecar_hash != manifest["source_reviews"][0]["association_audit_sha256"]:
        raise ValueError("Use the association audit pinned by the dataset manifest")
    association = read_json(args.association)["images"]
    touched = draft_review(read_json(REVIEW / "review.json"), read_json(args.review))
    candidates = list(train_candidates(dataset, manifest, association, touched))
    if args.limit:
        candidates = candidates[:args.limit]
    if not candidates:
        raise ValueError("No unreviewed train images in the requested dataset")
    _, YOLO = runtime()
    model = YOLO(str(checkpoint))
    rows = []
    for row, image_path, source in candidates:
        image = rgb(image_path)
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"EXIF-oriented dimensions differ: {image_path}")
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        result = model.predict(bgr, device=0, **INFERENCE)[0]
        rows.append(rank_row(row, source, result))
    rows.sort(key=lambda row: (-row["ranking_score"], row["id"]))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(dict(split="train", status="REVIEW_QUEUE", dataset=str(dataset), manifest_sha256=manifest_hash,
                       checkpoint_sha256=checkpoint_hash, association_sha256=sidecar_hash,
                       review_sha256=sha(args.review), ranked_images=len(rows), smoke_fixture=run_dir.name.startswith("smoke-"),
                       pseudo_labels_accepted=0, rows=rows), output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(f"{args.output} ({len(rows)} unreviewed TRAIN images)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=REVIEW_SEED)
    parser.add_argument("--association", type=Path, default=ASSOCIATION)
    parser.add_argument("--limit", type=int, help="Optional prefix size for an inference-only workflow check")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)
