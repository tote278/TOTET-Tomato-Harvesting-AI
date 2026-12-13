"""Validate typed source-grounded annotations without inventing missing facts."""
from __future__ import annotations

import math
import re

SCHEMA_VERSION = "1.0"
PART_TYPES = {"fruit", "pedicel", "fruit_attachment", "peduncle", "petiole", "main_stem"}
RIPENESS = {"ripe", "partially_ripe", "unripe", "unknown"}
SHAPE = {"elongated", "round", "unknown"}
OCCLUSION = {"none", "partial", "heavy", "complete", "unknown"}


class AnnotationError(ValueError):
    """Canonical annotation cannot safely represent the provided labels."""


def _required(value, key, context):
    if key not in value:
        raise AnnotationError(f"{context} is missing {key}")
    return value[key]


def _nonempty(value, context):
    if not isinstance(value, str) or not value.strip():
        raise AnnotationError(f"{context} must be a non-empty string")


def _xy(value, width, height, context):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise AnnotationError(f"{context} must be an [x, y] pixel pair")
    x, y = value
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y)):
        raise AnnotationError(f"{context} coordinates must be finite numbers")
    if not (0 <= x <= width and 0 <= y <= height):
        raise AnnotationError(f"{context} lies outside image dimensions")


def _unique_ids(rows, key, context):
    ids = [_required(row, key, context) for row in rows]
    for item in ids:
        _nonempty(item, f"{context} {key}")
    if len(ids) != len(set(ids)):
        raise AnnotationError(f"duplicate {context} {key}")
    return set(ids)


def validate_annotation(record: dict) -> bool:
    if not isinstance(record, dict) or _required(record, "schema_version", "record") != SCHEMA_VERSION:
        raise AnnotationError(f"schema_version must be {SCHEMA_VERSION}")
    source = _required(record, "source", "record")
    image = _required(record, "image", "record")
    if not isinstance(source, dict) or not isinstance(image, dict):
        raise AnnotationError("source and image must be objects")
    for key in ("dataset_id", "version", "image_id", "image_path", "source_split"):
        _nonempty(_required(source, key, "source"), f"source.{key}")
    if source["source_split"] not in {"train", "val", "test", "unassigned"}:
        raise AnnotationError("source_split must preserve the source split or be unassigned")
    width, height = _required(image, "width", "image"), _required(image, "height", "image")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise AnnotationError("image width/height must be positive integer pixels after EXIF orientation")
    digest = _required(image, "sha256", "image")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise AnnotationError("image.sha256 must be a lowercase SHA-256 digest")
    if _required(image, "annotation_coverage", "image") not in {"complete", "partial", "unknown"}:
        raise AnnotationError("annotation_coverage must be complete, partial or unknown")
    for collection in ("fruits", "structures", "associations", "cut_candidates"):
        if not isinstance(_required(record, collection, "record"), list):
            raise AnnotationError(f"{collection} must be a list")
    fruit_ids = _unique_ids(record["fruits"], "fruit_id", "fruit")
    part_ids = _unique_ids(record["structures"], "part_id", "structure")
    for fruit in record["fruits"]:
        box = _required(fruit, "bbox_xywh_px", "fruit")
        if not isinstance(box, list) or len(box) != 4:
            raise AnnotationError("fruit bbox must be pixel xywh")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
            raise AnnotationError("fruit bbox values must be finite numbers")
        x, y, w, h = box
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6:
            raise AnnotationError(f"fruit bbox exceeds image: {box}")
        if _required(fruit, "shape", "fruit") not in SHAPE or _required(fruit, "ripeness", "fruit") not in RIPENESS:
            raise AnnotationError("fruit shape/ripeness must keep unknown as an explicit option")
        if _required(fruit, "occlusion", "fruit") not in OCCLUSION:
            raise AnnotationError("unsupported occlusion category")
    for part in record["structures"]:
        if _required(part, "part_type", "structure") not in PART_TYPES - {"fruit"}:
            raise AnnotationError("structure part_type must distinguish pedicel, attachment, peduncle, petiole and main_stem")
        _nonempty(_required(part, "source_category", "structure"), "structure.source_category")
        points = _required(part, "keypoints", "structure")
        if not isinstance(points, list):
            raise AnnotationError("keypoints must be a list")
        for point in points:
            name, visibility = _required(point, "name", "keypoint"), _required(point, "visibility", "keypoint")
            _nonempty(name, "keypoint.name")
            if visibility not in {"visible", "occluded", "not_labeled"}:
                raise AnnotationError(f"invalid keypoint visibility: {visibility}")
            if visibility == "not_labeled":
                if point.get("x_px") is not None or point.get("y_px") is not None:
                    raise AnnotationError("not_labeled keypoints must have null coordinates")
            else:
                _xy([_required(point, "x_px", "keypoint"), _required(point, "y_px", "keypoint")], width, height, "keypoint")
    association_by_pair = set()
    for association in record["associations"]:
        fruit_id = _required(association, "fruit_id", "association")
        status = _required(association, "status", "association")
        pedicel_id = association.get("pedicel_id")
        if fruit_id not in fruit_ids or status not in {"verified", "ambiguous", "unlabeled"}:
            raise AnnotationError("association must point to a known fruit and valid status")
        if status == "verified":
            if pedicel_id not in part_ids or next(p for p in record["structures"] if p["part_id"] == pedicel_id)["part_type"] != "pedicel":
                raise AnnotationError("verified association must point to an explicitly labeled pedicel")
            _nonempty(_required(association, "reviewer", "verified association"), "association.reviewer")
            evidence = _required(association, "evidence", "verified association")
            if not isinstance(evidence, list) or not evidence or any(not isinstance(x, str) or not x.strip() for x in evidence):
                raise AnnotationError("verified association requires review evidence")
            association_by_pair.add((fruit_id, pedicel_id))
        elif pedicel_id is not None and pedicel_id not in part_ids:
            raise AnnotationError("association pedicel_id must be null or a known structure id")
    for candidate in record["cut_candidates"]:
        fruit_id, pedicel_id = _required(candidate, "fruit_id", "cut candidate"), _required(candidate, "pedicel_id", "cut candidate")
        if (fruit_id, pedicel_id) not in association_by_pair:
            raise AnnotationError("cut candidate requires a separately verified fruit-pedicel association")
        _xy([_required(candidate, "x_px", "cut candidate"), _required(candidate, "y_px", "cut candidate")], width, height, "cut candidate")
        for key in ("reviewer", "geometry_basis"):
            _nonempty(_required(candidate, key, "cut candidate"), f"cut_candidate.{key}")
        evidence = _required(candidate, "evidence", "cut candidate")
        if not isinstance(evidence, list) or not evidence or any(not isinstance(x, str) or not x.strip() for x in evidence):
            raise AnnotationError("cut candidate requires independent geometry evidence")
    return True
