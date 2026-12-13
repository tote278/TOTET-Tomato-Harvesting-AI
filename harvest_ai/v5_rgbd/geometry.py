"""Frame binding and conservative camera-space measurements."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    minimum_m: float
    maximum_m: float

    def __post_init__(self):
        values = (self.fx, self.fy, self.cx, self.cy, self.minimum_m, self.maximum_m)
        if (not all(math.isfinite(v) for v in values) or min(self.width, self.height) <= 0
                or min(self.fx, self.fy) <= 0 or not 0 < self.minimum_m < self.maximum_m):
            raise ValueError('Invalid camera intrinsics or depth range')


@dataclass(frozen=True)
class Frame:
    frame_id: str
    timestamp_ns: int
    mat_timestamps_ns: tuple
    k: Intrinsics
    rgb: np.ndarray
    depth: np.ndarray
    xyz: np.ndarray
    right_rgb: np.ndarray | None = None
    right_timestamp_ns: int | None = None


class FrameBindingError(ValueError):
    pass


def bind_frame(frame_id, timestamp_ns, previous_ns, mat_timestamps_ns, k, rgb, depth, xyz, *, unit,
               right_rgb=None, right_timestamp_ns=None):
    shape = (k.height, k.width)
    if rgb.shape != (*shape, 3) or depth.shape != shape or xyz.shape != (*shape, 3):
        raise ValueError('RGB, depth, XYZ and rectified calibration dimensions differ')
    if rgb.dtype != np.uint8 or depth.dtype != np.float32 or xyz.dtype != np.float32:
        raise ValueError('Expected RGB uint8 and native float32 depth/XYZ')
    if (timestamp_ns <= previous_ns or len(mat_timestamps_ns) != 3
            or any(t not in (None, 0, timestamp_ns) for t in mat_timestamps_ns)):
        raise FrameBindingError('Repeated, reversed or unbound image timestamp')
    if right_rgb is not None:
        if (right_rgb.shape != rgb.shape or right_rgb.dtype != np.uint8 or right_timestamp_ns != timestamp_ns
                or any(t != timestamp_ns for t in mat_timestamps_ns)):
            raise FrameBindingError('Stereo RGB, depth and XYZ must share dimensions and exact timestamps')
        right_rgb = right_rgb.copy(order='C')
        right_rgb.setflags(write=False)
    elif right_timestamp_ns is not None:
        raise FrameBindingError('Right timestamp without a right image')
    scale = {'m': 1., 'mm': .001}.get(unit)
    if scale is None:
        raise ValueError('Unsupported camera unit')
    rgb = rgb.copy(order='C')
    depth = depth.copy(order='C') if unit == 'm' else depth * np.float32(scale)
    xyz = xyz.copy(order='C') if unit == 'm' else xyz * np.float32(scale)
    for array in (rgb, depth, xyz):
        array.setflags(write=False)
    return Frame(frame_id, timestamp_ns, tuple(t or None for t in mat_timestamps_ns), k, rgb, depth, xyz,
                 right_rgb, right_timestamp_ns)


def valid_depth(depth, k):
    return np.isfinite(depth) & (depth >= k.minimum_m) & (depth <= k.maximum_m)


def all_finite_xyz(xyz):
    return np.isfinite(xyz[..., 0]) & np.isfinite(xyz[..., 1]) & np.isfinite(xyz[..., 2])


def count_xyz_any(xyz, predicate):
    return int(np.count_nonzero(predicate(xyz[..., 0]) | predicate(xyz[..., 1]) | predicate(xyz[..., 2])))


def aligned_points(depth, xyz, x, y, k):
    valid = valid_depth(depth, k) & all_finite_xyz(xyz)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        z = xyz[..., 2]
        error_px = np.hypot(k.fx * xyz[..., 0] / z + k.cx - x,
                            k.fy * xyz[..., 1] / z + k.cy - y)
        valid &= (z > 0) & (np.abs(z - depth) <= .002) & (error_px <= 1.)
    return valid, error_px


def diagnostics(frame):
    k, depth = frame.k, frame.depth
    df, xyz = depth[::4, ::4], frame.xyz[::4, ::4]
    y, x = np.ogrid[:k.height:4, :k.width:4]
    good, error_px = aligned_points(df, xyz, x, y, k)
    sampled_depth_valid = valid_depth(df, k)
    comparable = sampled_depth_valid & all_finite_xyz(xyz)
    projectable = comparable & np.isfinite(error_px)
    values = depth[valid_depth(depth, k)]
    xyz_finite = all_finite_xyz(frame.xyz)
    return dict(valid_fraction=float(values.size / depth.size),
                depth_nan=int(np.count_nonzero(np.isnan(depth))), depth_pos_inf=int(np.count_nonzero(depth == np.inf)),
                depth_neg_inf=int(np.count_nonzero(depth == -np.inf)),
                depth_finite_out_of_range=int(np.count_nonzero(np.isfinite(depth)) - values.size),
                xyz_finite_pixel_fraction=float(np.count_nonzero(xyz_finite)/xyz_finite.size),
                xyz_nan_pixels=count_xyz_any(frame.xyz, np.isnan),
                xyz_inf_pixels=count_xyz_any(frame.xyz, np.isinf),
                sampled_valid_depth=int(np.count_nonzero(sampled_depth_valid)),
                sampled_comparable=int(comparable.sum()), sampled_aligned=int(good.sum()),
                sampled_unprojectable=int((comparable & ~projectable).sum()),
                projection_p95_px=float(np.percentile(error_px[projectable], 95)) if projectable.any() else None,
                depth_percentiles_m=np.percentile(values, [5, 25, 50, 75, 95]).tolist() if values.size else None)


def inspect_pixel(frame, u, v):
    if type(u) is not int or type(v) is not int or not (0 <= u < frame.k.width and 0 <= v < frame.k.height):
        raise ValueError('Pixel outside rectified left image')
    z, point = frame.depth[v, u], frame.xyz[v, u]
    valid, _ = aligned_points(z, point, u, v, frame.k)
    return dict(frame_id=frame.frame_id, pixel=[u, v],
                status='OBSERVED' if valid else 'DEPTH_INVALID',
                depth_m=float(z) if valid else None, xyz=point.tolist() if valid else None,
                range_m=float(np.linalg.norm(point)) if valid else None,
                valid_fraction=float(valid),
                reason_codes=[] if valid else ['PIXEL_DEPTH_INVALID' if not valid_depth(z, frame.k)
                                               else 'PIXEL_XYZ_UNALIGNED'])


def box_in_source(xyxy, result_shape, source_shape):
    # Ultralytics result.boxes.xyxy is already inverse-letterboxed to result.orig_shape.
    if tuple(result_shape) != tuple(source_shape):
        raise ValueError('YOLO result shape does not match source frame')
    if len(xyxy) != 4 or not all(math.isfinite(v) for v in xyxy):
        raise ValueError('Invalid detector box')
    height, width = source_shape
    x1, y1, x2, y2 = np.clip(xyxy, 0, [width, height, width, height]).tolist()
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Empty source box')
    return [x1, y1, x2, y2]


def viewport_pixel(client_x, client_y, left, top, width, height, image_width, image_height):
    if not (width > 0 and height > 0 and left <= client_x < left+width and top <= client_y < top+height):
        return None
    return int((client_x-left)*image_width/width), int((client_y-top)*image_height/height)


def depth_details(depth, eligible, good, k):
    """Diagnostics use only the selected native pixels and never invent missing depth."""
    region = depth[eligible]
    samples = depth[good]
    raw_valid = valid_depth(region, k)
    counts = dict(nan=int(np.isnan(region).sum()), pos_inf=int(np.isposinf(region).sum()),
                  neg_inf=int(np.isneginf(region).sum()),
                  out_of_range=int(np.isfinite(region).sum() - raw_valid.sum()))
    result = dict(invalid_depth=counts, raw_valid_pixels=int(raw_valid.sum()),
                  unaligned_pixels=int(raw_valid.sum())-samples.size,
                  depth_median_m=None, depth_mad_m=None, depth_std_m=None, tolerance_m=None,
                  near_fraction=None, far_fraction=None, layer_fraction=None, depth_clusters=None)
    if not samples.size:
        return result
    median = float(np.median(samples))
    tolerance = min(.060, max(.020, .025*median))
    ordered = np.sort(samples)
    splits = np.flatnonzero(np.diff(ordered) > tolerance) + 1
    regions = np.split(ordered, splits)
    retained = [r for r in regions if r.size >= max(3, .05*samples.size)]
    near = float(np.mean(samples < median-tolerance))
    far = float(np.mean(samples > median+tolerance))
    result.update(
        depth_median_m=median, depth_mad_m=float(np.median(np.abs(samples-median))),
        depth_std_m=float(np.std(samples)), tolerance_m=tolerance,
        near_fraction=near, far_fraction=far,
        layer_fraction=float(np.mean(np.abs(samples-median) <= tolerance)),
        depth_clusters=dict(count=len(retained), gap_m=tolerance, ignored_pixels=int(samples.size-sum(map(len, retained))),
                            layers=[dict(median_m=float(np.median(r)), pixels=int(r.size)) for r in retained]),
    )
    return result


def depth_layer_codes(stats):
    if stats['depth_median_m'] is None:
        return []
    return [
        code for fails, code in (
            (stats['depth_mad_m'] > stats['tolerance_m']*.5, 'DEPTH_MAD_HIGH'),
            (stats['near_fraction'] >= .12, 'NEAR_LAYER_MIX'),
            (stats['far_fraction'] >= .20, 'FAR_LAYER_MIX'),
        ) if fails
    ]


def surface(frame, box, other_boxes=()):
    """Use an observed pixel from a dominant depth layer in an inner ellipse."""
    k = frame.k
    left, top, right, bottom = box_in_source(box, frame.depth.shape, frame.depth.shape)
    x0, y0 = math.floor(left), math.floor(top)
    x1, y1 = math.ceil(right), math.ceil(bottom)
    y, x = np.ogrid[y0:y1, x0:x1]
    cx, cy = (left+right)/2, (top+bottom)/2
    rx, ry = (right-left)*.42, (bottom-top)*.42
    radius = ((x+.5-cx)/rx)**2 + ((y+.5-cy)/ry)**2
    roi = radius <= 1
    overlap = np.zeros(roi.shape, dtype=bool)
    for l, t, r, b in other_boxes:
        overlap |= (l <= x+.5) & (x+.5 < r) & (t <= y+.5) & (y+.5 < b)
    depth = frame.depth[y0:y1, x0:x1]
    xyz = frame.xyz[y0:y1, x0:x1]
    good, _ = aligned_points(depth, xyz, x, y, k)
    eligible = roi & ~overlap
    good &= eligible
    count = int(roi.sum())
    valid_count = int(good.sum())
    result = dict(frame_id=frame.frame_id, status='DEPTH_INVALID', xyz=None, pixel=None,
                  depth_m=None, range_m=None, valid_fraction=valid_count/max(count, 1),
                  overlap_fraction=float((roi & overlap).sum())/max(count, 1),
                  roi_pixels=count, eligible_pixels=int(eligible.sum()), valid_pixels=valid_count,
                  sampling_roi=dict(kind='ellipse', center_px=[cx, cy], radii_px=[rx, ry],
                                    core_radius_fraction=math.sqrt(.40)),
                  reason=None, reason_codes=[])
    result.update(depth_details(depth, eligible, good, k))
    median = result['depth_median_m']
    tolerance = result['tolerance_m']
    core = good & (radius <= .40)
    layer = good & (np.abs(depth-median) <= tolerance) if median is not None else good
    core_count, core_layer_count = int(core.sum()), int((core & layer).sum())
    result.update(core_pixels=core_count, core_layer_pixels=core_layer_count,
                  core_layer_fraction=core_layer_count/core_count if core_count else None)
    layer_codes = depth_layer_codes(result)
    if core_count < 4:
        layer_codes.append('CORE_SUPPORT_LOW')
    if core_count and core_layer_count < .8*core_count:
        layer_codes.append('CORE_LAYER_DISAGREES')
    if valid_count < 12 or result['valid_fraction'] < .55:
        support_codes = []
        if valid_count < 12:
            support_codes.append('ROI_TOO_FEW_ALIGNED_PIXELS')
        if result['valid_fraction'] < .55:
            support_codes.append('ROI_ALIGNED_FRACTION_LOW')
        return dict(result, reason='INSUFFICIENT_ALIGNED_PIXELS', reason_codes=support_codes+layer_codes)
    if layer_codes:
        return dict(result, reason='DISPERSED_OR_COMPETING_DEPTH', reason_codes=layer_codes)
    rows, cols = np.where(core & layer)
    # Choose a real XYZ close to the median surface, with a centrality tie-break.
    winner = np.argmin(np.abs(depth[rows, cols]-median)/tolerance + .2*radius[rows, cols])
    pixel = inspect_pixel(frame, int(cols[winner] + x0), int(rows[winner] + y0))
    return {**pixel, **result, 'pixel': pixel['pixel'], 'depth_m': pixel['depth_m'],
            'xyz': pixel['xyz'], 'range_m': pixel['range_m'], 'status': 'SURFACE_OBSERVED'}
