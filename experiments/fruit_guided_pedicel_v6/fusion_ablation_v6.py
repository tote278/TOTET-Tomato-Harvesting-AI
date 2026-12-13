"""Evaluate target-bound ablations, or reproduce the archived RGB-only heuristic on a saved ZED frame."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harvest_ai.v5_rgbd.engine import DIGEST
from harvest_ai.v5_rgbd.harvest import propose_rgb_branches
from harvest_ai.v5_rgbd.harvest_models import saved_frame
from harvest_ai.v5_rgbd.samples import load_sample
from fusion_v6 import Binding, FLAGS
from fusion_replay_v6 import check_saved_geometry

MODES = {"A":"Laboro + HSV/skeleton", "B":"Laboro + V6 segmentation/tracing",
         "C":"Laboro + V6 pose", "D":"Laboro + V6 segmentation/tracing + V6 pose",
         "E":"D + WUR structural context"}


def ratio(left, right):
    return left/right if right else None


def evaluate_rows(cohort, predictions):
    """IDs in predictions must already have a reviewed crosswalk to each target's GT instance."""
    ids = {row["target"] for row in cohort}
    if len(ids) != len(cohort) or set(predictions) - ids:
        raise ValueError("Predictions must belong to the same unique target cohort")
    accepted = reviewed = correct = wrong = support = accepted_reviewed = 0
    support_known = 0
    latency, memory = [], []
    error = [[], [], []]
    visible = [0, 0, 0]
    pck_denominator = [0, 0, 0]
    pck_hits = [0, 0, 0]
    for row in cohort:
        pred = predictions.get(row["target"], {})
        link = pred.get("predicted_pedicel_id")
        accepted += link is not None
        actual = row.get("true_pedicel_id")
        if actual is not None:
            reviewed += 1
            accepted_reviewed += link is not None
            correct += link == actual
            wrong += link is not None and link != actual
            if "support_branch_ids" in row:
                support_known += 1
                support += link in row["support_branch_ids"]
        for i, point in enumerate(row.get("points") or []):
            if i >= 3 or len(point) != 3:
                raise ValueError("Expected P1/P2/P3 with visibility")
            if point[2] != 2:
                continue
            visible[i] += 1
            threshold = row.get("pck_tolerance_px")
            pck_denominator[i] += threshold is not None
            positions = pred.get("points")
            if positions is not None and positions[i] is not None:
                distance = float(np.linalg.norm(np.asarray(point[:2])-positions[i]))
                if not np.isfinite(distance):
                    raise ValueError("Nonfinite keypoint error")
                error[i].append(distance)
                if threshold is not None:
                    pck_hits[i] += distance <= threshold
        if pred.get("end_to_end_ms") is not None:
            latency.append(float(pred["end_to_end_ms"]))
        if pred.get("peak_vram_bytes") is not None:
            memory.append(int(pred["peak_vram_bytes"]))
    return dict(targets=len(cohort), accepted=accepted, association_reviewed=reviewed,
                coverage=ratio(accepted, len(cohort)), rejection_rate=ratio(len(cohort)-accepted, len(cohort)),
                correct_link_rate=ratio(correct, reviewed), wrong_link_rate=ratio(wrong, reviewed),
                accepted_link_accuracy=ratio(correct, accepted_reviewed),
                support_branch_confusion_rate=ratio(support, support_known),
                keypoints={f"P{i+1}": dict(visible=visible[i], predictions=len(error[i]),
                    pck=ratio(pck_hits[i], pck_denominator[i]), mean_px_on_predicted=ratio(sum(error[i]), len(error[i])))
                    for i in range(3)},
                latency_p50_ms=float(np.median(latency)) if latency else None,
                latency_p95_ms=float(np.percentile(latency,95)) if latency else None,
                peak_vram_bytes=max(memory, default=None), fps=None,
                mask_precision=None, mask_recall=None, mask_map50=None, mask_map50_95=None,
                pedicel_iou=None, pedicel_dice=None, centerline_coverage=None,
                centerline_distance_px=None, keypoint_ap=None)


def comparison(cohort, modes):
    encoded = json.dumps(cohort, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    reports = {}
    for mode, label in MODES.items():
        available = mode in modes and modes[mode] is not None
        metrics = evaluate_rows(cohort, modes[mode] if available else {})
        if not available:
            metrics = {key: (len(cohort) if key == "targets" else None) for key in metrics}
        reports[mode] = dict(label=label, status="EVALUATED_AVAILABLE_FIELDS" if available else "NOT_EVALUATED",
                             metrics=metrics)
    return dict(cohort_sha256=hashlib.sha256(encoded).hexdigest(), cohort=cohort, modes=reports,
                metric_null="NOT_EVALUATED", **FLAGS)


def archived_baseline(sample):
    frame, meta, digest = saved_frame(sample)
    _, _, raw, checked = load_sample(sample)
    if (checked != digest or raw["detector"]["sha256"] != DIGEST):
        raise ValueError("Archived Laboro checkpoint or sample fingerprint mismatch")
    fruits = raw["predictions"]
    cohort, mode_a, rows = [], {}, []
    for fruit in fruits:
        if fruit["class_name"] != "l_fully_ripened":
            continue
        target = fruit["prediction_id"]
        cohort.append(dict(target=target, frame_id=frame.frame_id, bbox_xyxy=fruit["bbox_xyxy"]))
        adjacent = [f["bbox_xyxy"] for f in fruits if f["prediction_id"] != target]
        start = perf_counter()
        result = propose_rgb_branches(frame.rgb, fruit, adjacent, [], [])
        elapsed = (perf_counter()-start)*1000
        links = [b["branch_id"] for b in result["branches"] if b["status"] == "PEDICEL_CANDIDATE"]
        mode_a[target] = dict(predicted_pedicel_id=links[0] if len(links)==1 else None)
        rows.append(dict(target=target, heuristic_stage_ms=elapsed, proposals=len(links),
                         reason_codes=result["reason_codes"]))
    result = comparison(cohort, {"A":mode_a})
    result.update(sample_manifest_sha256=digest, laboro_sha256=DIGEST,
                  cohort_scope="All archived Laboro ripe proposals; fruit detection recall and anatomy GT unavailable",
                  heuristic_only=rows, sample_resolution=[frame.k.width, frame.k.height])
    if cohort:
        ctx = Binding(meta["camera"]["session_id"], 0, frame.frame_id, str(frame.timestamp_ns),
                      cohort[0]["target"], (frame.k.width, frame.k.height))
        result["sample_depth_check"] = check_saved_geometry(sample, ctx, None, None, None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", type=Path, help="V5 saved RGB-D sample with archived Laboro predictions")
    source.add_argument("--bundle", type=Path, help="JSON with one explicit cohort and modes A–E")
    parser.add_argument("--output", required=True, type=Path, help="New result JSON")
    args = parser.parse_args()
    if args.sample:
        report = archived_baseline(args.sample)
    else:
        value = json.loads(args.bundle.read_text(encoding="utf-8-sig"))
        report = comparison(value["cohort"], value["modes"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
