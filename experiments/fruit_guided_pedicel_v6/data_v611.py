"""Publish V6.1.1 experimental datasets without changing the sealed v7 holdout."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from data_v6 import (CLASSES, ROOT, SPLITS, check_review, fingerprints, inside, is_near,
                     publish_dataset, read_json, rgb, sha, split_classes)
from source_v61 import AUDIT, RAW, REVIEW


ASSOCIATION = ROOT / "evidence" / "v611_association.json"
SEED = 42
PROXY_CONFLICT = "FILENAME_BLOCK_CROSSES_SPLIT"
MODES = {"source": "SOURCE_ANNOTATED", "auto": "AUTO_ASSISTED"}
OBJECT_NAMES = set(CLASSES[:3])
REVIEW_SEED = REVIEW / "reviewed_seed10.json"


def dataset_location(tier, variant, revision):
    if tier not in MODES or variant not in {"full_frame", "roi"} or not re.fullmatch(r"r[1-9]\d*", revision):
        raise ValueError("Invalid V6.1.1 dataset name or revision")
    suffix = "" if revision == "r1" else f"_{revision}"
    return ROOT / f"dataset_v611_{tier}_{variant}{suffix}"


def sealed_test(variant, by_name):
    prior = ROOT / f"dataset_v61_source_{variant}"
    manifest = read_json(prior / "manifest.json")
    if manifest["names"] != list(CLASSES[:3]):
        raise ValueError(f"Unexpected sealed test class map: {prior}")
    frozen, keys = [], set()
    for row in manifest["images"]:
        if row["split"] != "test":
            continue
        image = inside(prior, row["image"])
        label = inside(prior, row["label"])
        entry = by_name[row.get("parent_key", row["key"])]
        if (sha(image) != row["image_sha256"] or sha(label) != row["label_sha256"]
                or row["key"] in keys or entry["original_sha256"] != row["original_sha256"]):
            raise ValueError(f"V6.1 test seal failed: {row['key']}")
        keys.add(row["key"])
        clean = {k: v for k, v in row.items() if k not in ("image", "label", "split")}
        frozen.append(dict(clean, prepared_image_path=image, review_image_id=entry["id"], source_split="test",
                           geometry_provenance="V6.1_SEALED_SOURCE", sealed_hashes={
                               k: row[k] for k in ("image_sha256", "label_sha256", "pixel_sha256", "phash")},
                           fingerprint=(row["pixel_sha256"], int(row["phash"], 16))))
    expected = 26 if variant == "full_frame" else 6
    if len(frozen) != expected:
        raise ValueError(f"Expected {expected} members in the V6.1 test seal for {variant}")
    return frozen, sha(prior / "manifest.json")


def allocate_groups(rows, screened):
    """Choose one deterministic validation group allocation shared by both tiers."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    if len(groups) < 2:
        raise ValueError("At least two development groups are required")
    counts = {key: (len(values), sum(row["review_image_id"] in screened for row in values))
              for key, values in groups.items()}
    total, total_auto = map(sum, zip(*counts.values()))
    target = 0.20
    best = None
    for attempt in range(256):
        ordered = sorted(groups, key=lambda k: hashlib.sha256(f"{SEED}:{attempt}:{k}".encode()).digest())
        val_count = auto_count = 0
        for stop, key in enumerate(ordered[:-1], 1):
            size, auto_size = counts[key]
            val_count += size
            auto_count += auto_size
            missing_auto_split = total_auto > 0 and auto_count in (0, total_auto)
            distance = abs(val_count / total - target)
            if total_auto:
                distance += abs(auto_count / total_auto - target)
            rank = (missing_auto_split, distance, attempt, stop)
            if best is None or rank < best[0]:
                best = rank, set(ordered[:stop])
    val_groups = best[1]
    return {key: "val" if key in val_groups else "train" for key in groups}


def roi_row(row):
    """Expand around a fruit until every intersecting source polygon is retained."""
    width, height = row["width"], row["height"]
    size = np.array([width, height])
    objects = [(obj, np.asarray(obj["points"])) for obj in row["objects"]]
    bounds = [(points.min(axis=0), points.max(axis=0)) for _, points in objects]
    windows = {}
    for index, (anchor, _) in enumerate(objects):
        if anchor["label"] != "fruit":
            continue
        fruit_low, fruit_high = bounds[index]
        for fraction in (.12, .25, .40, .60):
            padding = np.maximum(24, (fruit_high - fruit_low) * fraction)
            origin = np.maximum(0, np.floor(fruit_low - padding).astype(int))
            end = np.minimum(size, np.ceil(fruit_high + padding).astype(int))
            while True:
                neighbors = [i for i, (low, high) in enumerate(bounds)
                             if i == index or ((high >= origin).all() and (low <= end).all())]
                low = np.min([bounds[i][0] for i in neighbors], axis=0)
                high = np.max([bounds[i][1] for i in neighbors], axis=0)
                covering_origin = np.maximum(0, np.minimum(origin, np.floor(low).astype(int) - 4))
                covering_end = np.minimum(size, np.maximum(end, np.ceil(high).astype(int) + 4))
                if (covering_origin == origin).all() and (covering_end == end).all():
                    break
                origin, end = covering_origin, covering_end
            if int(np.prod(end - origin)) > .98 * width * height:
                break
            if {objects[i][0]["label"] for i in neighbors} != OBJECT_NAMES:
                continue
            box = tuple(int(v) for v in (*origin, *end))
            if box not in windows:
                parts = [dict(objects[i][0], points=(objects[i][1] - origin).tolist()) for i in neighbors]
                windows[box] = (parts, [])
            windows[box][1].append(anchor["id"])
    if not windows:
        return None
    box, (parts, anchors) = min(windows.items(), key=lambda item: (
        -sum(obj["label"] == "pedicel" for obj in item[1][0]), -len(item[1][0]),
        (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), item[0]))
    x0, y0, x1, y1 = box
    fp = fingerprints(rgb(row["source_path"]).crop(box))
    return dict(row, key=f"{row['key']}:roi:1", parent_key=row["key"], roi_anchor_ids=anchors,
                roi_xyxy=list(box), width=x1 - x0, height=y1 - y0, objects=parts, fingerprint=fp)


def development_rows(baseline, sidecar, by_name, reviewed, test_groups):
    accepted, rejected, screened = [], [], set()
    unsafe_flags = {"INVALID_POLYGON", "DUPLICATE_INSTANCE", "POSSIBLE_SPLIT_FRUIT_OR_SHARED_CALYX",
                    "SHARED_STEM_OR_TRUSS_RISK", "POSSIBLE_INCOMPLETE_COVERAGE"}
    for key, row in baseline.items():
        if row["split"] == "test":
            continue
        entry = by_name[key]
        image_id = entry["id"]
        report = sidecar[image_id]
        if (report["original_name"] != key or report["image_sha256"] != entry["image_sha256"]
                or entry["original_sha256"] != row["sha256"]):
            raise ValueError(f"Association and source identities differ: {image_id}")
        reasons = set(row["exclude"]) - {PROXY_CONFLICT}
        reasons.update(issue["error"] for issue in row["issues"])
        reasons.update(set(report["flags"]) & unsafe_flags)
        if row["group"] in test_groups:
            reasons.add("SEALED_TEST_FILENAME_GROUP")
        if {obj["label"] for obj in row["objects"]} != OBJECT_NAMES:
            reasons.add("MISSING_CLASS_COVERAGE_UNVERIFIED")
        if any(m["at640"]["cells"] == 0 for m in row["masks"]):
            reasons.add("PEDICEL_VANISHES_AT_640")
        if image_id in reviewed:
            reasons.add("SEED_REVIEW_REQUIRES_RECONCILIATION")
        if reasons:
            rejected.append(dict(key=key, review_image_id=image_id, reason=sorted(reasons)))
            continue
        split = row["split"]
        sub = "valid" if split == "val" else split
        path = inside(RAW / sub, key)
        if sha(path) != row["sha256"] or rgb(path).size != (row["width"], row["height"]):
            raise ValueError(f"Source bytes or EXIF-oriented dimensions changed: {key}")
        accepted.append(dict(key=key, source_path=path, source_id="roboflow-tomato-ripeness0429-v7",
                             original_name=row["original"], original_sha256=row["sha256"], group=row["group"],
                             review_image_id=image_id, source_split=split, reviewed=False, reviewer="",
                             links=[], tags=[], visibility={}, fingerprint=row["fingerprint"], width=row["width"],
                             height=row["height"], objects=row["objects"], geometry_provenance="SOURCE_ANNOTATED"))
        if report["training_candidate"]:
            screened.add(image_id)
    return accepted, rejected, screened


def draft_review(before, after):
    if after.get("annotation_contract") == "TOTET_V64":
        raise ValueError("Use revision_v64.py for V6.4 annotation revisions")
    by_id = {row["id"]: row for row in before["images"]}
    rows = {row["id"]: row for row in after["images"]}
    if (before["source"] != after["source"] or len(rows) != len(after["images"])
            or by_id.keys() != rows.keys()):
        raise ValueError("Human review does not match the original intake membership")
    keep = {}
    for key, row in rows.items():
        for field in ("image", "original_name", "image_sha256", "original_sha256", "width", "height"):
            if row[field] != by_id[key][field]:
                raise ValueError(f"Human review modified the intake identity for {key}")
        prior = by_id[key]
        if any(row.get(field) != prior.get(field) for field in (
                "reviewed", "reviewer", "notes", "links", "objects", "tags", "group")):
            keep[key] = row
    return keep


def publish_revision(revision, review_path, association_path):
    destinations = {(tier, kind): dataset_location(tier, kind, revision)
                    for tier in MODES for kind in ("full_frame", "roi")}
    summary_path = ROOT / "evidence" / ("v611_training_datasets.json" if revision == "r1"
                                        else f"v611_training_datasets_{revision}.json")
    for path in [*destinations.values(), summary_path]:
        if path.exists():
            raise ValueError(f"Output already exists: {path}")
    baseline = read_json(AUDIT)["images"]
    association = read_json(association_path)["images"]
    intake = read_json(REVIEW / "review.json")
    by_name = {row["original_name"]: row for row in intake["images"]}
    if set(by_name) != set(baseline) or {row["id"] for row in by_name.values()} != set(association):
        raise ValueError("Association audit coverage does not match the v7 intake")
    reviewed = draft_review(intake, read_json(review_path))
    test_groups = {row["group"] for row in baseline.values() if row["split"] == "test"}
    frozen = {kind: sealed_test(kind, by_name) for kind in ("full_frame", "roi")}
    eligible, rejected, screened = development_rows(baseline, association, by_name, reviewed, test_groups)
    allocation = allocate_groups(eligible, screened)
    verified = []
    for key, record in reviewed.items():
        try:
            check_review(record)
            verified.append(key)
        except ValueError:
            continue
    partitions = {split: [row for row in eligible if allocation[row["group"]] == split] for split in SPLITS[:2]}
    crops, crop_rejected = {"train": [], "val": []}, []
    earlier = [row["fingerprint"] for row in frozen["roi"][0]]
    for split in ("val", "train"):
        for row in partitions[split]:
            if not (crop := roi_row(row)):
                crop_rejected.append(dict(key=row["key"], reason=["NO_CONTEXT_ROI_WITH_ALL_MASK_CLASSES"]))
            elif any(is_near(crop["fingerprint"], fp) for fp in earlier):
                crop_rejected.append(dict(key=row["key"], reason=["ROI_MATCHES_HIGHER_PRIORITY_SPLIT"]))
            else:
                crops[split].append(crop)
        earlier.extend(row["fingerprint"] for row in crops[split])
    receipts = [dict(source=intake["source"], archive=read_json(ROOT / "evidence" / "v61_zip.json")["sha256"],
                     source_audit_sha256=sha(AUDIT), association_audit_sha256=sha(association_path),
                     review_sha256=sha(review_path))]
    summary = dict(revision=revision, scene_independence="UNKNOWN", seed=SEED,
                   split_policy="Assign whole development filename blocks deterministically with 20% validation target. "
                                "Exclude development siblings of all source test blocks.",
                   grouping_limit="Filename blocks and Hamming<=6 pHash do not verify plants or capture sessions.",
                   sealed_roboflow_test_source_members=62, protected_test_groups=sorted(test_groups),
                   sealed_laboro_official_test_source_members=73,
                   development_groups=allocation, gates={}, variants={})
    for tier, mode in MODES.items():
        for kind, development in (("full_frame", partitions), ("roi", crops)):
            chosen = {split: [row for row in development[split]
                              if tier == "source" or row["review_image_id"] in screened]
                      for split in SPLITS[:2]}
            chosen["test"], seal_sha = frozen[kind]
            full_id = f"{tier}_{kind}"
            label_counts = {split: Counter(obj["label"] for row in rows for obj in row["objects"])
                            for split, rows in chosen.items()}
            record = dict(images={split: len(rows) for split, rows in chosen.items()}, objects=label_counts,
                          parents={split: len({row.get("parent_key", row["key"]) for row in rows})
                                   for split, rows in chosen.items()})
            try:
                classes = split_classes(chosen)
            except ValueError as exc:
                summary["variants"][full_id] = dict(record, status="BLOCKED", reason=str(exc))
                continue
            notes = list(rejected)
            if tier == "auto":
                notes.extend(dict(key=row["key"], reason=["AUTO_ASSOCIATION_SCREEN_DEFERRED"])
                             for row in eligible if row["review_image_id"] not in screened)
            if kind == "roi":
                notes.extend(crop_rejected)
            destination = destinations[tier, kind]
            publish_dataset(destination, chosen, classes, receipts, notes, SEED, True,
                            annotation_mode=mode, variant=kind, metadata=dict(
                                v611_revision=revision, v611_gate="PASS", sealed_v61_manifest_sha256=seal_sha,
                                association_proposals_use="SCREENING_ONLY", scene_independence="UNKNOWN"))
            summary["variants"][full_id] = dict(record, status="PASS", path=str(destination),
                                                manifest_sha256=sha(destination / "manifest.json"))
        summary["gates"][mode] = dict(status=summary["variants"][f"{tier}_full_frame"]["status"],
                                      geometry="Source polygons; candidates screened before publication.")
    summary["gates"]["HUMAN_VERIFIED"] = dict(
        status="BLOCKED", complete_review_schema_image_ids=sorted(verified), ready_for_training=False,
        reason="Seed review has no independently verified validation/test coverage; unresolved notes remain.")
    summary["development_review_pending"] = sum(row["id"] not in verified for name, row in by_name.items()
                                                if baseline[name]["split"] != "test")
    summary["technical_and_geometry_rejections"] = dict(
        Counter(reason for item in rejected for reason in item["reason"]))
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="r1")
    parser.add_argument("--review", type=Path, default=REVIEW_SEED)
    parser.add_argument("--association", type=Path, default=ASSOCIATION)
    args = parser.parse_args()
    publish_revision(args.revision, args.review, args.association)
