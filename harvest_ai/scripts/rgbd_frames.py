"""Validate timestamped aligned RGB-D samples. No hardware driver or robot transform."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RGBDCheck:
    valid: bool
    valid_depth_fraction: float
    metric_coordinates_allowed: bool
    source: str
    reasons: tuple[str, ...]


def validate_rgbd(rgb_shape, depth_shape, timestamp_delta_ms, depth_scale_to_m, depth_values,
                  intrinsics, source="replay", max_skew_ms=50, min_valid_depth_fraction=.5) -> RGBDCheck:
    reasons = []
    if not (isinstance(rgb_shape, (tuple, list)) and len(rgb_shape) == 2 and
            isinstance(depth_shape, (tuple, list)) and len(depth_shape) == 2 and rgb_shape == depth_shape and
            all(type(v) is int and v > 0 for v in rgb_shape)):
        reasons.append("RGB and depth must have identical positive [height, width] dimensions")
    if not isinstance(timestamp_delta_ms, (int, float)) or not math.isfinite(timestamp_delta_ms) or abs(timestamp_delta_ms) > max_skew_ms:
        reasons.append(f"RGB/depth timestamp skew exceeds {max_skew_ms} ms")
    if isinstance(depth_scale_to_m, bool) or not isinstance(depth_scale_to_m, (int, float)) or not math.isfinite(depth_scale_to_m) or depth_scale_to_m <= 0:
        reasons.append("depth scale to meters must be a positive finite number")
    expected = rgb_shape[0] * rgb_shape[1] if isinstance(rgb_shape, (tuple, list)) and len(rgb_shape) == 2 and all(type(v) is int and v > 0 for v in rgb_shape) else 0
    if not isinstance(depth_values, (tuple, list)) or len(depth_values) != expected:
        reasons.append("depth sample length must match RGB frame dimensions")
        valid_fraction = 0.
    else:
        valid_fraction = sum(1 for value in depth_values if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0) / max(expected, 1)
        if valid_fraction < min_valid_depth_fraction:
            reasons.append("valid depth fraction is below configured threshold")
    intrinsic_valid = isinstance(intrinsics, dict) and intrinsics.get("calibrated") is True and all(
        isinstance(intrinsics.get(key), (int, float)) and math.isfinite(intrinsics[key]) and intrinsics[key] > 0
        for key in ("fx", "fy")) and all(isinstance(intrinsics.get(key), (int, float)) and math.isfinite(intrinsics[key])
                                           for key in ("cx", "cy"))
    if not intrinsic_valid:
        reasons.append("camera intrinsics are missing or uncalibrated")
    valid = not reasons
    return RGBDCheck(valid, valid_fraction, valid and source == "live" and intrinsic_valid, source, tuple(reasons))
