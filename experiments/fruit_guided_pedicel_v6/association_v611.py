"""Produce versioned review proposals from visible source polygons."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from data_v6 import PROJECT, ROOT, check_review, polygon, read_json, rgb, sha, write_json
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from fusion_v6 import skeleton_path

REVIEW = ROOT / "review_ripeness0429_v7"
BASELINE = REVIEW / "review.json"
AUDIT_V61 = ROOT / "evidence" / "v61_source_audit.json"
RESULT = ROOT / "evidence" / "v611_association.json"
COHORT = ROOT / "evidence" / "v611_association_independent.json"
SEED_AUDIT = ROOT / "evidence" / "v611_seed10_audit.json"
METHOD = "v611-visible-endpoint-v1"
CLASSES = ("fruit", "calyx", "pedicel", "supporting_branch")


@dataclass
class Mask:
    box: tuple[int, int, int, int]
    raster: np.ndarray


def render(points, width, height):
    vertices = np.rint(points).astype(np.int32)
    vertices = np.clip(vertices, 0, [width - 1, height - 1]).astype(np.int32)
    left, top, w, h = cv2.boundingRect(vertices)
    raster = np.zeros((h, w), np.uint8)
    cv2.fillPoly(raster, [vertices - np.array([left, top], np.int32)], 1)
    return Mask((left, top, left + w, top + h), raster)


def contacts(a, b):
    """Return observed pixels on b, overlap and boundary distance up to two pixels."""
    x, y, r, d = a.box
    p, q, s, t = b.box
    lo, hi = max(x - 2, p), min(r + 2, s)
    up, down = max(y - 2, q), min(d + 2, t)
    if lo >= hi or up >= down:
        return None
    outside = np.pad(1 - a.raster, 2, constant_values=1)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distances = dist[up - y + 2:down - y + 2, lo - x + 2:hi - x + 2]
    support = b.raster[up - q:down - q, lo - p:hi - p].astype(bool)
    iy, ix = np.nonzero(support & (distances <= 1.45))
    if len(ix) == 0:
        return None
    gap = float(distances[iy, ix].min())
    overlap = int(np.sum(support & (distances == 0)))
    return np.column_stack((ix + lo, iy + up)), gap, overlap


def object_signature(row):
    body = [[o["id"], o["label"], o["points"]] for o in row["objects"]]
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def propose(row, source_issues=()):
    by_class = {name: [] for name in CLASSES}
    masks = {}
    flags = set()
    width, height = row["width"], row["height"]
    for obj in row["objects"]:
        key = obj["id"]
        try:
            label = obj["label"]
            if key in masks or label not in by_class:
                raise ValueError("Invalid class or repeated ID")
            vertices, _ = polygon(obj["points"], width, height)
            masks[key] = render(vertices, width, height)
            by_class[label].append(key)
        except (TypeError, KeyError, ValueError):
            flags.add("INVALID_POLYGON")
    if source_issues:
        flags.add("SOURCE_ISSUE")
    fruits, calyces, stems, supports = by_class.values()
    for name, objects in by_class.items():
        if name != "supporting_branch" and not objects:
            flags.add("MISSING_" + name.upper())
        for i, first in enumerate(objects):
            for second in objects[i + 1:]:
                a, b = masks[first], masks[second]
                if a.box == b.box and np.array_equal(a.raster, b.raster):
                    flags.add("DUPLICATE_INSTANCE")

    @lru_cache(maxsize=None)
    def touch(a, b):
        return contacts(masks[a], masks[b])

    fruit_by_calyx = {c: [f for f in fruits if touch(f, c)] for c in calyces}
    for attached in fruit_by_calyx.values():
        if len(attached) > 1:
            flags.add("POSSIBLE_SPLIT_FRUIT_OR_SHARED_CALYX")
        if not attached:
            flags.add("DETACHED_CALYX")
    if len(fruits) >= 2 and any(not any(f in ff for ff in fruit_by_calyx.values()) for f in fruits):
        flags.add("FRUIT_WITHOUT_VISIBLE_CALYX")

    def stem_path(stem):
        points, reason = skeleton_path(stem.raster.astype(bool))
        if reason:
            return None, reason
        return np.asarray(points, np.int32) + np.array(stem.box[:2]), None

    options = {fid: [] for fid in fruits}
    rejected_by_fruit = {fid: set() for fid in fruits}
    for pid in stems:
        stem = masks[pid]
        incident = [c for c in calyces if touch(c, pid)]
        claimants = {f for c in incident for f in fruit_by_calyx[c]}
        direct = {f for f in fruits if touch(f, pid)}
        if not claimants:
            flags.add("STEM_ATTACHMENT_UNRESOLVED")
            continue
        reason = None
        if len(claimants | direct) > 1:
            reason = "SHARED_STEM_OR_TRUSS_RISK"
        elif any(other != pid and touch(other, pid) for other in stems):
            reason = "CROSSING_PEDICELS"
        elif any((support_contact := touch(p, pid)) and support_contact[2] > 0 for p in supports):
            reason = "SUPPORT_OVERLAP"
        path = None
        if not reason:
            path, reason = stem_path(stem)
        if reason:
            flags.add(reason)
            for f in claimants:
                rejected_by_fruit[f].add(reason)
            continue
        width_px = np.count_nonzero(stem.raster) / len(path)
        for c in incident:
            attached = fruit_by_calyx[c]
            if len(attached) != 1:
                continue
            f = attached[0]
            stem_contact, stem_gap, _ = touch(c, pid)
            endpoint_dist = np.linalg.norm(stem_contact[:, None] - path[[0, -1]][None, :], axis=2).min(axis=0)
            limit = max(2., 1.2 * width_px)
            if (endpoint_dist <= limit).sum() != 1:
                reason = "STEM_CONTACT_NOT_UNIQUE_ENDPOINT"
                flags.add(reason)
                rejected_by_fruit[f].add(reason)
                continue
            line = path if endpoint_dist[0] < endpoint_dist[1] else path[::-1]
            fruit_contact, fruit_gap, _ = touch(f, c)
            _, middle, _ = touch(pid, c)
            calyx_end = touch(pid, c)[0]
            pair_dist = np.linalg.norm(fruit_contact[:, None] - line[0][None, None], axis=2).ravel()
            fruit_side = fruit_contact[pair_dist.argmin()]
            stem_side = stem_contact[np.linalg.norm(stem_contact - line[0], axis=1).argmin()]
            calyx_side = calyx_end[np.linalg.norm(calyx_end - stem_side, axis=1).argmin()]
            end = line[-1]
            edge = min(end[0], end[1], width - 1 - end[0], height - 1 - end[1]) <= max(2, width_px)
            supporting = [p for p in supports if (connection := touch(p, pid))
                          and np.linalg.norm(connection[0] - end, axis=1).min() <= limit]
            notes = ["OBSERVED_ATTACHMENT", "FRAME_EDGE" if edge else "SUPPORT_UNVERIFIED"]
            if len(supporting) == 1:
                notes.append("SUPPORT_MASK_TOUCHES_DISTAL_ENDPOINT")
            # Ordinal rule score for triage, not a calibrated probability.
            score = 1 - .12 * max(fruit_gap, stem_gap, middle) - .16 * endpoint_dist.min() / limit
            options[f].append(dict(fruit=f, calyx=c, pedicel=pid, visibility="visible",
                                   status="AUTO_PROPOSED", confidence=round(float(score), 4),
                                   chain=[fruit_side.tolist(), calyx_side.tolist(), stem_side.tolist(), end.tolist()],
                                   centerline=line.tolist(), support=supporting[0] if len(supporting) == 1 else None,
                                   reason_codes=notes))

    recorded = {link["fruit"]: link for link in row.get("links", ())}
    used = {link[part] for link in recorded.values() for part in ("calyx", "pedicel") if link.get(part)}
    proposals, outcomes = [], []
    for fid in fruits:
        if fid in recorded:
            outcomes.append(dict(fruit=fid, status="SOURCE_ANNOTATED", reason_codes=["EXISTING_REVIEW_LINK"]))
            continue
        ranked = sorted(options[fid], key=lambda item: (-item["confidence"], item["calyx"], item["pedicel"]))
        best = ranked[0] if ranked else None
        if best and (best["calyx"] in used or best["pedicel"] in used or
                     (len(ranked) > 1 and best["confidence"] - ranked[1]["confidence"] <= .12)):
            flags.add("COMPETING_LINKS")
            outcomes.append(dict(fruit=fid, status="AMBIGUOUS", reason_codes=["COMPETING_LINKS"],
                                 candidates=[{k: p[k] for k in ("calyx", "pedicel", "confidence")} for p in ranked]))
        elif best:
            proposals.append(best)
            used.update((best["calyx"], best["pedicel"]))
            outcomes.append(dict(fruit=fid, status="AUTO_PROPOSED", reason_codes=best["reason_codes"]))
        else:
            reasons = sorted(rejected_by_fruit[fid])
            outcomes.append(dict(fruit=fid, status="AMBIGUOUS" if reasons else "REJECTED",
                                 reason_codes=reasons or ["NO_VISIBLE_ATTACHMENT_CHAIN"]))
    if max(0, len(fruits) - len(calyces), len(fruits) - len(stems)) >= max(2, len(fruits) / 2):
        flags.add("POSSIBLE_INCOMPLETE_COVERAGE")
    severe = {"SOURCE_ISSUE", "INVALID_POLYGON", "DUPLICATE_INSTANCE", "SHARED_STEM_OR_TRUSS_RISK",
              "DETACHED_CALYX", "POSSIBLE_INCOMPLETE_COVERAGE"}
    priority = 3 * len(flags & severe) + len(flags - severe)
    return dict(id=row["id"], image_sha256=row["image_sha256"], signature=object_signature(row),
                original_name=row.get("original_name"), proposals=proposals, outcomes=outcomes,
                flags=sorted(flags), priority=priority,
                training_candidate=bool(proposals and not flags & severe))


def seed_snapshot(base_rows, results):
    path = REVIEW / "reviewed_seed10.json"
    digest = sha(path)
    backup = ROOT / "evidence" / f"reviewed_seed10-backup-{digest[:12]}.json"
    if sha(backup) != digest:
        raise ValueError("Seed backup does not match the original")
    seed = read_json(backup)
    assert seed["source"] == read_json(BASELINE)["source"]
    assert len(seed["images"]) == len(base_rows) == len({row["id"] for row in seed["images"]})
    stats = Counter()
    records = []
    for row in seed["images"]:
        original = base_rows[row["id"]]
        keys = ("original_name", "original_sha256", "image", "image_sha256", "width", "height")
        if any(row[k] != original[k] for k in keys):
            raise ValueError(f"Seed identity changed: {row['id']}")
        if row == original:
            continue
        if sha(REVIEW / row["image"]) != row["image_sha256"]:
            raise ValueError(f"Seed image hash mismatch: {row['id']}")
        stats["touched"] += 1
        stats["export_marked_reviewed"] += bool(row["reviewed"])
        accepted = [o["id"] for o in row["objects"] if o.get("review_decision") == "accepted"]
        stats["accepted_polygon_clicks"] += len(accepted)
        stats["rejected_polygon_clicks"] += len(row.get("rejected_objects", ()))
        visible = [l for l in row["links"] if l["visibility"] == "visible" and l.get("pedicel")]
        try:
            check_review(row)
            valid, problem = True, None
        except (ValueError, KeyError) as exc:
            valid, problem = False, str(exc)
        stats["completed_schema"] += valid
        proposals = {p["fruit"]: p for p in results[row["id"]]["proposals"]}
        confirmed = visible if valid else []
        comparisons = []
        for link in confirmed:
            pred = proposals.get(link["fruit"])
            outcome = "ABSTAINED" if pred is None else (
                "SAME" if (pred["calyx"], pred["pedicel"]) == (link["calyx"], link["pedicel"]) else "DIFFERENT")
            comparisons.append(dict(link=dict(link, status="HUMAN_VERIFIED"), proposal=pred, result=outcome))
            stats["seed_" + outcome.lower()] += 1
        stats["completed_visible_links"] += len(confirmed)
        stats["draft_visible_links"] += len(visible) - len(confirmed)
        records.append(dict(id=row["id"], name=row["original_name"], original_sha256=row["original_sha256"],
                            image_sha256=row["image_sha256"], schema_complete=valid, issue=problem,
                            notes=row["notes"], tags=row["tags"], accepted_polygons=accepted,
                            rejected_polygons=row.get("rejected_objects", ()), links=row["links"],
                            seed_comparison=comparisons))
    return dict(sha256=digest, backup=backup.name, counts=dict(stats), images=records)


def association_metrics(samples):
    counts = Counter()
    for labels, proposals in samples:
        resolved = {link["fruit"]: link for link in labels if link["visibility"] != "ambiguous"}
        predicted = {link["fruit"]: link for link in proposals}
        counts["resolved_targets"] += len(resolved)
        counts["unknown_targets"] += len(labels) - len(resolved)
        counts["unresolved_proposals"] += len(predicted.keys() - resolved.keys())
        for fid, link in resolved.items():
            pred = predicted.get(fid)
            visible = link["visibility"] == "visible"
            counts["true_visible"] += visible
            counts["target_proposed"] += pred is not None
            if pred:
                counts["visible_proposed"] += visible
                counts["correct_triples"] += visible and (pred["pedicel"], pred["calyx"]) == (link["pedicel"], link["calyx"])
    attempts = counts["target_proposed"]
    known = counts["resolved_targets"]
    true = counts["true_visible"]
    return dict(counts=dict(counts), precision=counts["correct_triples"] / attempts if attempts else None,
                coverage=counts["visible_proposed"] / true if true else None,
                wrong_pair_rate=(attempts - counts["correct_triples"]) / attempts if attempts else None,
                refusal_rate=(known - attempts) / known if known else None)


def evaluate(review, output):
    cohort = read_json(COHORT)
    locked = read_json(RESULT)
    if cohort["association_sha256"] != sha(RESULT) or locked["source_sha256"] != sha(BASELINE):
        raise ValueError("The proposals or base annotation changed after the cohort was frozen")
    reviewed = read_json(review)
    if reviewed["source"] != read_json(BASELINE)["source"]:
        raise ValueError("Review source must match the frozen COCO import")
    rows = {row["id"]: row for row in reviewed["images"]}
    if len(rows) != len(reviewed["images"]):
        raise ValueError("Repeated image ID in independent review")
    samples, missing = [], []
    for item in cohort["selection"]:
        row = rows.get(item["id"])
        try:
            if row is None or row["image_sha256"] != item["image_sha256"]:
                raise ValueError("Missing review or incorrect image hash")
            check_review(row)
        except (KeyError, ValueError) as exc:
            missing.append(dict(id=item["id"], issue=str(exc)))
            continue
        samples.append((row["links"], locked["images"][item["id"]]["proposals"]))
    if missing:
        write_json(output, dict(status="BLOCKED", complete=len(samples), missing=missing))
    else:
        write_json(output, dict(status="EVALUATED", cohort_sha256=sha(COHORT), review_sha256=sha(review),
                                images=len(samples), metrics=association_metrics(samples)))


def operator_summary():
    """Preserve the frozen audit and report the operator-completed reference cohort separately."""
    ground = read_json(SEED_AUDIT)
    if ground["sha256"] != sha(REVIEW / "reviewed_seed10.json"):
        raise ValueError("Seed changed since the frozen audit")
    frozen = read_json(RESULT)
    locked_ids = {row["id"] for row in ground["images"]}
    if len(locked_ids) != 10 or ground["counts"]["export_marked_reviewed"] != 10:
        raise ValueError("The operator export does not contain ten completed reviews")
    counts = Counter()
    records = []
    for row in ground["images"]:
        report = frozen["images"][row["id"]]
        predicted = {p["fruit"]: p for p in report["proposals"]}
        positive_ids = set(row["accepted_polygons"])
        decisions = []
        for link in row["links"]:
            fruit, calyx, pedicel = (link[k] for k in ("fruit", "calyx", "pedicel"))
            # The written note for this image explicitly limits the positive to a-7.
            conflict = row["id"] == "img-00002" and fruit in {"a-6", "a-8"}
            if conflict:
                kind = "NOTES_CONFLICT_WITH_VISIBLE_LINK"
            elif link["visibility"] == "visible" and not pedicel:
                kind = "VISIBLE_FLAG_WITHOUT_PEDICEL"
            elif not pedicel:
                kind = "UNASSIGNED_" + link["visibility"].upper()
            elif not calyx:
                kind = "PEDICEL_WITHOUT_CALYX"
            elif {fruit, calyx, pedicel} <= positive_ids:
                kind = "RECORDED_TRIPLE_WITH_ACCEPTED_POLYGONS"
            else:
                kind = "RECORDED_TRIPLE_WITH_PENDING_POLYGON"
            counts[kind] += 1
            pred = predicted.get(fruit)
            comparison = None
            if kind == "RECORDED_TRIPLE_WITH_ACCEPTED_POLYGONS":
                comparison = ("ABSTAINED" if pred is None else
                              "SAME" if (pred["calyx"], pred["pedicel"]) == (calyx, pedicel) else "DIFFERENT")
                counts["comparison_" + comparison] += 1
            elif kind.startswith("UNASSIGNED_") or kind in ("VISIBLE_FLAG_WITHOUT_PEDICEL",
                                                           "NOTES_CONFLICT_WITH_VISIBLE_LINK"):
                comparison = "PROPOSED_WITH_UNRESOLVED_REFERENCE" if pred else "ABSTAINED_WITH_UNRESOLVED_REFERENCE"
                counts[comparison] += 1
            decisions.append(dict(recorded=link, reference_kind=kind, rule_proposal=pred, comparison=comparison))
        records.append(dict(id=row["id"], image_sha256=row["image_sha256"], operator_completed=True,
                            training_schema_complete=row["schema_complete"], notes=row["notes"], decisions=decisions))
    remaining = {key: row for key, row in frozen["images"].items() if key not in locked_ids}
    write_json(ROOT / "evidence" / "v611_seed10_operator_completion.json",
               dict(operator_completed=10, schema_complete=ground["counts"]["completed_schema"],
                    seed_sha256=ground["sha256"], counts=dict(counts), images=records))
    write_json(ROOT / "evidence" / "v611_remaining_association.json",
               dict(version=1, method=METHOD, full_audit_sha256=sha(RESULT), source_sha256=frozen["source_sha256"],
                    excluded_operator_seed_ids=sorted(locked_ids), images=remaining,
                    summary=dict(images=len(remaining), proposals=sum(len(r["proposals"]) for r in remaining.values()),
                                 images_with_proposals=sum(bool(r["proposals"]) for r in remaining.values()),
                                 high_priority=sum(r["priority"] >= 6 for r in remaining.values()),
                                 medium_priority=sum(3 <= r["priority"] < 6 for r in remaining.values()))))


def gallery(rows, reports, destination):
    labels = ("SHARED_STEM_OR_TRUSS_RISK", "CROSSING_PEDICELS", "DETACHED_CALYX",
              "MISSING_PEDICEL", "SOURCE_ISSUE", "STEM_CONTACT_NOT_UNIQUE_ENDPOINT")
    sheet = Image.new("RGB", (900, 178 * len(labels)), "#1b2723")
    writer = ImageDraw.Draw(sheet)
    for y, label in enumerate(labels):
        writer.text((7, y * 178 + 4), label, fill="white")
        examples = sorted((r for r in reports.values() if label in r["flags"] and r["split"] == "train"),
                          key=lambda r: -r["priority"])[:5]
        for x, report in enumerate(examples):
            row = rows[report["id"]]
            tile = rgb(REVIEW / row["image"]).resize((173, 140))
            pen = ImageDraw.Draw(tile)
            def scaled(points):
                return [(a * tile.width / row["width"], b * tile.height / row["height"]) for a, b in points]
            for obj in row["objects"]:
                color = {"fruit": "#fd756b", "calyx": "#eed665", "pedicel": "#5be181"}.get(obj["label"], "white")
                pts = scaled(obj["points"])
                pen.line(pts + pts[:1], fill=color)
            for decision in report["proposals"]:
                pen.line(scaled(decision["chain"]), fill="#67c4ff", width=2)
            sheet.paste(tile, (180 * x, 178 * y + 21))
            writer.text((180 * x + 2, 178 * y + 163), row["id"], fill="white")
    sheet.save(destination, quality=90)


def audit():
    cv2.setNumThreads(1)
    source = read_json(AUDIT_V61)
    files = source["images"]
    rows = {row["id"]: row for row in read_json(BASELINE)["images"]}
    results = {}
    for row in rows.values():
        info = files[row["original_name"]]
        if row["original_sha256"] != info["sha256"]:
            raise ValueError(f"Association audit source image hash mismatch: {row['id']}")
        report = propose(row, info["issues"])
        report.update(split=info["split"], source_flags=info["flags"], source_exclusions=info["exclude"])
        results[row["id"]] = report
    seed = seed_snapshot(rows, results)
    write_json(ROOT / "evidence" / "v611_seed10_audit.json", seed)
    stats = dict(images=len(results), proposals=sum(len(r["proposals"]) for r in results.values()),
                 images_with_proposals=sum(bool(r["proposals"]) for r in results.values()),
                 images_requiring_human_review=len(results) - seed["counts"]["completed_schema"],
                 geometry_screen_candidates=sum(r["training_candidate"] for r in results.values()),
                 development_proposals=sum(len(r["proposals"]) for r in results.values() if r["split"] != "test"),
                 flags=dict(Counter(flag for r in results.values() for flag in r["flags"])),
                 fruit_outcomes=dict(Counter(out["status"] for r in results.values() for out in r["outcomes"])))
    write_json(RESULT, dict(version=1, method=METHOD, source_sha256=sha(BASELINE),
                            source_audit_sha256=sha(AUDIT_V61), summary=stats, images=results))
    independent = sorted((r for r in results.values() if r["split"] == "val"
                          and r["id"] not in {s["id"] for s in seed["images"]}),
                         key=lambda r: hashlib.sha256(f"42:{r['id']}".encode()).hexdigest())[:24]
    write_json(COHORT,
               dict(status="NOT_EVALUATED", method=METHOD, association_sha256=sha(RESULT),
                    policy="Seed-disjoint Roboflow source validation, ordered by SHA256(42:image_id). Freeze before grading.",
                    selection=[dict(id=r["id"], image_sha256=r["image_sha256"]) for r in independent],
                    metrics=dict(precision=None, coverage=None, wrong_pair_rate=None, refusal_rate=None)))
    gallery(rows, results, ROOT / "evidence" / "v611_association_gallery.jpg")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--operator-summary", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "v611_independent_score.json")
    options = parser.parse_args()
    if options.evaluate:
        evaluate(options.evaluate, options.output)
    elif options.operator_summary:
        operator_summary()
    else:
        audit()
