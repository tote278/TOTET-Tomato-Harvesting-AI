"""Fit research-only camera-space geometry from one bound RGB-D observation."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from harvest_ai.v5_rgbd.geometry import Intrinsics, aligned_points, bind_frame
from harvest_ai.v5_rgbd.harvest_models import saved_frame

from data_v6 import sha
from fusion_v6 import FLAGS, trace_pedicel


@dataclass(frozen=True)
class FitSettings:
    trials: int = 160
    residual_m: float = .004
    minimum_length_m: float = .015
    minimum_points: int = 12
    minimum_coverage: float = .70
    maximum_gap_fraction: float = .15
    curve_improvement_m: float = .0008
    tangent_fraction: float = .65
    local_support_fraction: float = .15
    seed: int = 62

    def __post_init__(self):
        if (type(self.trials) is not int or self.trials < 1 or type(self.seed) is not int or self.seed < 0
                or type(self.minimum_points) is not int or self.minimum_points < 4
                or not all(np.isfinite(d) and d > 0 for d in (
                    self.residual_m, self.minimum_length_m, self.curve_improvement_m))
                or not 0 < self.minimum_coverage <= 1 or not 0 < self.maximum_gap_fraction < 1
                or not 0 < self.tangent_fraction < 1 or not 0 < self.local_support_fraction < .5):
            raise ValueError("Invalid research fit settings")


DEFAULT_SETTINGS = FitSettings()
CATEGORIES = {"fruit", "calyx", "pedicel", "supporting_branch"}


def mask_digest(masks):
    digest = hashlib.sha256()
    for name, instances in sorted(masks.items()):
        for key, mask in sorted(instances.items()):
            digest.update(json.dumps([name, key, mask.shape]).encode("utf-8"))
            digest.update(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
    return digest.hexdigest()


def unsupported_fraction(t, keep):
    """Report longest unsupported arc fraction, including use of the endpoints."""
    supported_t = np.r_[0., t[keep], 1.]
    step = np.median(np.diff(t))
    return float(max(0., np.diff(supported_t).max() - step))


def fit_curve(coordinates, t, degree, settings):
    """Run RANSAC over the ordered skeleton parameter and Euclidean residual in meters."""
    design = np.polynomial.polynomial.polyvander(t, degree)
    sample_size = degree + 1
    rng = np.random.default_rng(settings.seed)
    best_mask, best_rank = None, None
    for _ in range(settings.trials):
        pick = rng.choice(len(t), sample_size, replace=False)
        if np.ptp(t[pick]) < .3 or np.min(np.diff(np.sort(t[pick]))) < .05:
            continue
        coefficients = np.linalg.solve(design[pick], coordinates[pick])
        residual = np.linalg.norm(design @ coefficients - coordinates, axis=1)
        keep = residual <= settings.residual_m
        rank = (int(keep.sum()), -float(np.median(residual[keep])))
        if best_rank is None or rank > best_rank:
            best_mask, best_rank = keep, rank
    if best_mask is None:
        return None
    for _ in range(2):
        coefficients = np.linalg.lstsq(design[best_mask], coordinates[best_mask], rcond=None)[0]
        residual = np.linalg.norm(design @ coefficients - coordinates, axis=1)
        best_mask = residual <= settings.residual_m
        if best_mask.sum() < sample_size:
            return None
    return coefficients, residual, best_mask


def fit_plane(coordinates, settings):
    """Return plane diagnostics when the consensus points constrain a plane."""
    rng = np.random.default_rng(settings.seed)
    best_mask, best_rank = None, None
    for _ in range(settings.trials):
        a, b, c = coordinates[rng.choice(len(coordinates), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal)
        if area < settings.residual_m ** 2 / 4:
            continue
        errors = np.abs((coordinates - a) @ (normal / area))
        keep = errors <= settings.residual_m
        rank = (int(keep.sum()), -float(np.median(errors[keep])))
        if best_rank is None or rank > best_rank:
            best_mask, best_rank = keep, rank
    if best_mask is None or best_mask.mean() < settings.minimum_coverage:
        return None
    points = coordinates[best_mask]
    center = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] / np.sqrt(len(points)) < settings.residual_m / 4:
        return None
    normal = vectors[-1]
    normal *= 1 if normal[np.argmax(np.abs(normal))] >= 0 else -1
    errors = np.abs((coordinates - center) @ normal)
    return dict(normal=normal.tolist(), inlier_fraction=float((errors <= settings.residual_m).mean()),
                residual_p95_m=float(np.percentile(errors[best_mask], 95)))


def fit_skeleton(result, xy, xyz, aligned, settings):
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    t /= t[-1]
    ids = np.flatnonzero(aligned)
    longest_gap = unsupported_fraction(t, aligned)
    result["depth_sampling"] = dict(aligned_points=int(aligned.sum()), sampled_pixels=len(xy),
                                    coverage=float(aligned.mean()), maximum_unsupported_arc_fraction=longest_gap)
    result["point_cloud"] = [dict(pixel=xy[i].tolist(), xyz_m=xyz[i].tolist(),
                                  arc_fraction=float(t[i]), fit_inlier=False) for i in ids]
    if aligned.sum() < settings.minimum_points or aligned.mean() < settings.minimum_coverage:
        return "INSUFFICIENT_ALIGNED_DEPTH"
    if longest_gap > settings.maximum_gap_fraction:
        return "UNOBSERVED_DEPTH_GAP"
    coordinates, positions = xyz[aligned].astype(float), t[aligned]
    fitted = {}
    for degree, key in ((1, "line"), (2, "quadratic")):
        fit = fit_curve(coordinates, positions, degree, settings)
        if fit is None:
            continue
        coefficients, residual, inliers = fit
        supported = np.zeros(len(t), dtype=bool)
        supported[ids] = inliers
        stats = dict(inlier_points=int(inliers.sum()), inlier_depth_fraction=float(inliers.mean()),
                     inlier_path_fraction=float(supported.mean()), median_residual_m=float(np.median(residual)),
                     inlier_p95_residual_m=float(np.percentile(residual[inliers], 95)),
                     maximum_unsupported_arc_fraction=unsupported_fraction(t, supported),
                     observed_endpoint_distance_m=float(np.linalg.norm(coordinates[inliers][-1] - coordinates[inliers][0])))
        result["fits"][key] = stats
        if (inliers.sum() >= settings.minimum_points and supported.mean() >= settings.minimum_coverage
                and stats["maximum_unsupported_arc_fraction"] <= settings.maximum_gap_fraction
                and stats["observed_endpoint_distance_m"] >= settings.minimum_length_m):
            fitted[key] = (coefficients, inliers)
    if not fitted:
        return "NO_SUPPORTED_CURVE_FIT"
    selected = "line" if "line" in fitted else "quadratic"
    if set(fitted) == {"line", "quadratic"}:
        line, curve = (result["fits"][key] for key in ("line", "quadratic"))
        if (line["median_residual_m"] - curve["median_residual_m"] >= settings.curve_improvement_m
                and curve["inlier_points"] >= line["inlier_points"]):
            selected = "quadratic"
    coefficients, inliers = fitted[selected]
    inlier_t = positions[inliers]
    center = float(inlier_t[np.argmin(np.abs(inlier_t - settings.tangent_fraction))])
    local = inlier_t[np.abs(inlier_t - center) <= settings.local_support_fraction]
    if (abs(center - settings.tangent_fraction) > settings.maximum_gap_fraction / 2
            or np.count_nonzero(local < center) < 2 or np.count_nonzero(local > center) < 2):
        return "TANGENT_LACKS_LOCAL_DEPTH_SUPPORT"
    tangent = coefficients[1].copy()
    if selected == "quadratic":
        tangent += 2 * center * coefficients[2]
        result["fits"]["plane"] = fit_plane(coordinates[inliers], settings)
    length = np.linalg.norm(tangent)
    if length < settings.minimum_length_m / 4:
        return "TANGENT_DIRECTION_UNSTABLE"
    for point, is_inlier in zip(result["point_cloud"], inliers):
        point["fit_inlier"] = bool(is_inlier)
    result.update(outcome="RESEARCH_GEOMETRY_OBSERVED", selected_fit=selected,
                  tangent=dict(arc_fraction=center, unit_vector=(tangent / length).tolist(),
                               orientation="CALYX_TO_DISTAL_VISIBLE_PATH", local_points=len(local)))
    return None


def study_pedicel(frame, *, observation_frame_id, observation_timestamp_ns, target_id,
                  target_box, masks, support_attachment_xy=None, settings=DEFAULT_SETTINGS):
    """Trace one visible calyx-to-distal route and sample its exact aligned pixels."""
    if (frame.frame_id != observation_frame_id or frame.timestamp_ns != observation_timestamp_ns
            or not isinstance(target_id, str) or not target_id.strip()):
        raise ValueError("Target observation belongs to a different frame or has no target identity")
    h, w = frame.depth.shape
    box = np.asarray(target_box, dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all()
            or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
        raise ValueError("Target box must use the native rectified frame")
    if set(masks) - CATEGORIES:
        raise ValueError("Unknown anatomical mask category")
    if any(mask.shape != (h, w) or not np.isin(mask, [0, 1]).all() for category in masks.values()
           for mask in category.values()):
        raise ValueError("Geometry requires full-size native rectified binary masks")
    trace_masks = {name: {key: value.astype(bool) for key, value in category.items()}
                   for name, category in masks.items()}
    result = dict(schema="totet.v62.skeleton_geometry_v1", frame_id=frame.frame_id,
                  timestamp_ns=str(frame.timestamp_ns), target_id=target_id, source_resolution=[w, h],
                  intrinsics=asdict(frame.k), frame_coordinates="LEFT_RECTIFIED_CAMERA_RIGHT_DOWN_FORWARD_METERS",
                  masks_sha256=mask_digest(masks), settings=asdict(settings), outcome="NEEDS_REOBSERVATION",
                  reasons=[], trace=None, support_attachment=None, point_cloud=[], fits={}, tangent=None, **FLAGS)
    if tuple(frame.mat_timestamps_ns) != (frame.timestamp_ns,) * 3:
        result["reasons"] = ["RGB_DEPTH_XYZ_NOT_EXACTLY_TIMESTAMP_BOUND"]
        return result
    trace = trace_pedicel(box, trace_masks)
    result["trace"] = trace
    if trace["status"] != "TRACED_2D":
        result["reasons"] = trace["reason_codes"]
        return result
    xy = np.asarray(trace["centerline_xy"])
    if support_attachment_xy is not None:
        support = np.asarray(support_attachment_xy, dtype=float)
        if (support.shape != (2,) or not np.isfinite(support).all()
                or np.any(support < 0) or np.any(support >= [w, h])):
            raise ValueError("Support attachment must use the native rectified frame")
        distance = float(np.linalg.norm(xy[-1] - support))
        result["support_attachment"] = dict(input_xy=support.tolist(), endpoint_distance_px=distance,
                                            provenance="SUPPLIED_RESEARCH_OBSERVATION")
        if distance > max(2., trace["observed_width_px"]):
            result["reasons"] = ["SUPPORT_ATTACHMENT_AT_DIFFERENT_LOCATION"]
            return result
    if len(xy) < settings.minimum_points:
        result["reasons"] = ["SKELETON_TOO_SHORT"]
        return result
    u, v = xy.T
    xyz = frame.xyz[v, u]
    valid, _ = aligned_points(frame.depth[v, u], xyz, u, v, frame.k)
    reason = fit_skeleton(result, xy, xyz, valid, settings)
    if reason:
        result["reasons"] = [reason]
    return result


def geometry_from_saved(sample_path, observation_path):
    frame, meta, sample_digest = saved_frame(sample_path)
    if (meta["camera"]["reference_frame"] != "LEFT_RECTIFIED_CAMERA"
            or meta["camera"]["axes"] != ["right", "down", "forward"]):
        raise ValueError("A native left-rectified camera-space sample is required")
    observation_path = observation_path.resolve()
    observation_bytes = observation_path.read_bytes()
    observation = json.loads(observation_bytes)
    if (observation["schema"] != "totet.v62.skeleton_observation_v1"
            or observation["sample_manifest_sha256"] != sample_digest
            or observation["frame_id"] != frame.frame_id or observation["timestamp_ns"] != str(frame.timestamp_ns)
            or observation["association_provenance"] not in {"MODEL_PROPOSED", "HUMAN_OBSERVED_PROTOCOL_PENDING"}):
        raise ValueError("Observation is not bound to this saved RGB-D sample")
    mask_name = observation["mask_archive"]
    archive = observation_path.parent / mask_name
    if (Path(mask_name).name != mask_name or archive.suffix != ".npz" or archive.resolve() != archive
            or sha(archive) != observation["mask_archive_sha256"]):
        raise ValueError("Unexpected native mask archive path or digest")
    if any(name not in CATEGORIES for name in observation["masks"]):
        raise ValueError("Unknown anatomical mask category")
    with np.load(archive, allow_pickle=False) as values:
        masks = {name: {key: values[array] for key, array in instances.items()}
                 for name, instances in observation["masks"].items()}
    return dict(study_pedicel(frame, observation_frame_id=observation["frame_id"],
                              observation_timestamp_ns=int(observation["timestamp_ns"]),
                              target_id=observation["target_id"], target_box=observation["target_box"], masks=masks,
                              support_attachment_xy=observation.get("support_attachment_xy")),
                sample_manifest_sha256=sample_digest, observation_sha256=hashlib.sha256(observation_bytes).hexdigest(),
                association_provenance=observation["association_provenance"], data_kind="SAVED_V5_RGBD")


def fixture_inputs(kind):
    k = Intrinsics(112, 112, 520., 520., 55.5, 55.5, .3, 4.)
    shape = (k.height, k.width)
    fruit, calyx, pedicel = (np.zeros(shape, np.uint8) for _ in range(3))
    cv2.ellipse(fruit, (54, 86), (16, 14), 0, 0, 360, 1, -1)
    cv2.ellipse(calyx, (54, 69), (9, 4), 0, 0, 360, 1, -1)
    curved = kind != "straight"
    path = np.array([(54 + round(.009 * offset**2) * curved, 66 - offset) for offset in range(49)], np.int32)
    cv2.polylines(pedicel, [path], False, 1, 4)
    if kind == "branched":
        cv2.line(pedicel, tuple(path[28]), (38, 21), 1, 4)
    masks = dict(fruit={"fixture-fruit": fruit}, calyx={"fixture-calyx": calyx}, pedicel={"fixture-stem": pedicel})
    yy, xx = np.indices(shape)
    depth = np.full(shape, .75, np.float32)
    if kind == "occluded":
        depth[36:47, :] = np.nan
    if kind == "depth_outliers":
        depth[21:63:6, :] = 1.35
    xyz = np.stack(((xx - k.cx) * depth / k.fx, (yy - k.cy) * depth / k.fy, depth), axis=-1).astype(np.float32)
    frame = bind_frame(f"fixture-{kind}", 62, 0, (62, 62, 62), k, np.zeros((*shape, 3), np.uint8), depth, xyz, unit="m")
    return frame, dict(observation_frame_id=frame.frame_id, observation_timestamp_ns=62,
                       target_id="fixture-target", target_box=[38, 72, 71, 101], masks=masks)


def fixture_geometry():
    snapshots = {}
    for kind in ("straight", "curved", "depth_outliers", "occluded", "branched"):
        frame, kwargs = fixture_inputs(kind)
        snapshots[kind] = study_pedicel(frame, **kwargs)
    return dict(data_kind="SYNTHETIC_FIXTURES", real_target_geometry="NOT_EVALUATED", cases=snapshots, **FLAGS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixtures", action="store_true")
    source.add_argument("--sample", type=Path)
    parser.add_argument("--observation", type=Path, help="Bound V6.2 observation JSON for a saved V5 sample")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.sample is None) != (args.observation is None):
        parser.error("Use --sample and --observation together")
    result = fixture_geometry() if args.fixtures else geometry_from_saved(args.sample, args.observation)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)
