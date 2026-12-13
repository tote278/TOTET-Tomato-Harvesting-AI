"""Fruit-first research proposals. All geometric thresholds are provisional."""

from collections import defaultdict, deque
import math

import cv2
import numpy as np

from harvest_ai.scripts.iou_tracker import FruitObservation, IoUTracker
from .geometry import aligned_points
from .measurement import iou

RIPE = 'l_fully_ripened'
WEIGHTS = dict(contact=.25, branch_visibility=.20, fruit_depth=.15, branch_depth=.15,
               temporal_stability=.15, visibility=.10)


def research_roi(box, width, height):
    l, t, r, b = box
    dx, dy = .6*(r-l), .6*(b-t)
    return [max(0, math.floor(l-dx)), max(0, math.floor(t-dy)),
            min(width, math.ceil(r+dx)), min(height, math.ceil(b+dy))]


def thinning_rules():
    patterns = (np.arange(256)[:, None] >> np.arange(8)) & 1
    count = patterns.sum(axis=1)
    transitions = ((patterns == 0) & (np.roll(patterns, -1, axis=1) == 1)).sum(axis=1)
    base = (count >= 2) & (count <= 6) & (transitions == 1)
    return tuple((base & ~patterns[:, a].all(axis=1) & ~patterns[:, b].all(axis=1)).astype(np.uint8)
                 for a, b in [((0, 2, 4), (2, 4, 6)), ((0, 2, 6), (0, 4, 6))])


THIN_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)
THIN_RULES = thinning_rules()


def thin(mask):
    """Same Zhang–Suen substeps using a native filter and their 8-neighbor truth tables."""
    padded = np.pad(mask.astype(np.uint8), 1)
    center = padded[1:-1, 1:-1]
    codes = np.empty_like(padded)
    for _ in range(96):
        changed = False
        for rules in THIN_RULES:
            cv2.filter2D(padded, cv2.CV_8U, THIN_KERNEL, dst=codes, borderType=cv2.BORDER_CONSTANT)
            remove = center & rules[codes[1:-1, 1:-1]]
            changed |= bool(remove.any())
            center ^= remove
        if not changed:
            return center.astype(bool)
    return None


def skeleton_paths(skeleton, radial):
    points = {(int(x), int(y)) for y, x in np.argwhere(skeleton)}
    if len(points) > 6000:
        return []
    neighbors = {}
    for x, y in points:
        neighbors[x, y] = [
            (x+dx, y+dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            if (dx or dy) and (x+dx, y+dy) in points
            and (not dx or not dy or ((x+dx, y) not in points and (x, y+dy) not in points))
        ]
    paths = []
    for x, y in sorted(points):
        if len(neighbors[x, y]) != 1 or not .70 <= radial[y, x] <= 1.18:
            continue
        path = [(x, y), neighbors[x, y][0]]
        while len(path) < 180 and len(neighbors[path[-1]]) == 2:
            following = next(p for p in neighbors[path[-1]] if p != path[-2])
            if following == path[0]:
                break
            path.append(following)
        end_x, end_y = path[-1]
        radius_gain = radial[end_y, end_x]-radial[y, x]
        chord = math.hypot(end_x-x, end_y-y)
        if len(path) >= 8 and radius_gain >= .24 and chord >= .55*(len(path)-1):
            paths.append((path, len(neighbors[path[-1]]) > 2 or len(path) == 180))
    return paths


def contact_paths(mask, radial):
    """Thin only original connected plant components that touch the fruit shell."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    contact_labels = set(np.unique(labels[mask & (radial <= 1.18)])) - {0}
    outer_labels = set(np.unique(labels[mask & (radial >= 1.10)])) - {0}
    eligible = [i for i in range(1, count)
                if i in contact_labels and i in outer_labels and stats[i, cv2.CC_STAT_AREA] >= 8]
    if len(eligible) > 12:
        return None
    paths = []
    for i in eligible:
        l, t, w, h, _ = stats[i]
        region = np.s_[t:t+h, l:l+w]
        skeleton = thin(labels[region] == i)
        if skeleton is None:
            return None
        routes = skeleton_paths(skeleton, radial[region])
        paths.extend(([(int(x+l), int(y+t)) for x, y in path], junction)
                     for path, junction in routes)
    return paths


def branch_depth(frame, points, plant_support=None):
    """Organized point cloud samples. [u,v] are native pixel centers."""
    xy = np.asarray(points, dtype=int)
    x, y = xy.T
    depth = frame.depth[y, x]
    xyz = frame.xyz[y, x]
    good, _ = aligned_points(depth, xyz, x, y, frame.k)
    valid_count = int(good.sum())
    fraction = valid_count/len(points)
    jumps = int((np.abs(np.diff(depth[good])) > .035).sum())
    reasons = []
    if valid_count < 6 or fraction < .75:
        reasons.append('THIN_DEPTH_SUPPORT_LOW')
    if jumps:
        reasons.append('DEPTH_DISCONTINUITY')
    mixed = 0
    side_hits = 0
    if plant_support is not None:
        mask, left, top = plant_support
        h, w = mask.shape
        for i in np.flatnonzero(good):
            u, v = points[i]
            cx, cy = u-left, v-top
            l, t, r, b = max(0, cx-1), max(0, cy-1), min(w, cx+2), min(h, cy+2)
            local = frame.depth[top+t:top+b, left+l:left+r][mask[t:b, l:r]]
            if np.any(np.isfinite(local) & (np.abs(local-depth[i]) > .035)):
                mixed += 1
            before, after = xy[max(0, i-1)], xy[min(len(xy)-1, i+1)]
            tangent = after-before
            normal = 4*np.array([-tangent[1], tangent[0]])/max(1, np.linalg.norm(tangent))
            for su, sv in np.rint(xy[i]+np.array([-normal, normal])).astype(int):
                px, py = su-left, sv-top
                if 0 <= px < w and 0 <= py < h and not mask[py, px]:
                    background = frame.depth[sv, su]
                    if np.isfinite(background) and background > depth[i]+.035:
                        side_hits += 1
                        break
    if mixed:
        reasons.append('MIXED_DEPTH_NEAR_CENTERLINE')
    if side_hits < max(3, .25*valid_count):
        reasons.append('DEPTH_LAYER_CONTRAST_UNCONFIRMED')
    runs = np.split(np.flatnonzero(good), np.flatnonzero(np.diff(np.flatnonzero(good)) > 1)+1)
    longest = max(runs, key=len)
    direction, residual_mm = None, None
    if len(longest) < max(6, .75*len(points)):
        reasons.append('CONTIGUOUS_XYZ_SUPPORT_LOW')
    if not reasons:
        segment = xyz[longest].astype(float)
        delta = segment[-1]-segment[0]
        _, _, axes = np.linalg.svd(segment-segment.mean(0), full_matrices=False)
        axis = axes[0]
        residual_mm = float(np.sqrt(np.mean(np.linalg.norm(np.cross(segment-segment.mean(0), axis), axis=1)**2))*1000)
        if np.linalg.norm(delta) < .010 or residual_mm > 6.:
            reasons.append('DIRECTION_GEOMETRY_INCONCLUSIVE')
        else:
            direction = (axis if np.dot(delta, axis) >= 0 else -axis).tolist()
    return dict(valid_fraction=fraction, z_std_mm=float(np.std(depth[good])*1000) if valid_count else None,
                adjacent_valid_depth_jumps=jumps, mixed_depth_pixels=mixed, lateral_background_hits=side_hits,
                longest_contiguous_pixels=len(longest), direction_unit_xyz=direction, fit_residual_mm=residual_mm,
                reason_codes=reasons, samples=[
                    dict(uv=pt, xyz_m=xyz[i].tolist() if good[i] else None) for i, pt in enumerate(points)])


def inside(point, box, margin=0):
    u, v = point
    l, t, r, b = box
    return l-margin <= u < r+margin and t-margin <= v < b+margin


def structure_hits(points, detect, pose):
    categories = {d['class_name'] for d in detect if d['class_name'] != 'tomato'
                  and sum(inside(p, d['bbox_xyxy_px']) for p in points) >= .65*len(points)}
    array = np.array(points)
    for region in pose:
        if region['status'] != 'SUCCESS':
            continue
        selected = region['candidates'][region['selected_index']]
        keypoints = np.array([k['xy_source_px'] for k in selected['keypoints']])
        distances = []
        for a, b in region['skeleton']:
            start, end = keypoints[a-1], keypoints[b-1]
            delta = end-start
            tangent = np.clip((array-start)@delta/max(1., delta@delta), 0, 1)
            distances.append(np.linalg.norm(array-(start+tangent[:, None]*delta), axis=1))
        if distances and np.mean(np.min(distances, axis=0) <= 4.) >= .45:
            categories.add(region['class_name'])
    return sorted(categories)


def propose_branches(frame, fruit, neighbors, detect, pose):
    return propose_rgb_branches(frame.rgb, fruit, neighbors, detect, pose,
                                sample_depth=lambda path, support: branch_depth(frame, path, support))


def propose_rgb_branches(rgb, fruit, neighbors, detect, pose, *, sample_depth=None, max_roi_pixels=180000):
    box = fruit['bbox_xyxy']
    height, width = rgb.shape[:2]
    l, t, r, b = research_roi(box, width, height)
    coverage = max((iou(box, n) for n in neighbors), default=0.)
    clipped = min(box[0], box[1], width-box[2], height-box[3]) <= 2
    out = dict(roi_xyxy=[l, t, r, b], branches=[], occlusion_proxy=max(coverage, .5 if clipped else 0.),
               reason_codes=[], calyx_status='UNVERIFIED')
    if (r-l)*(b-t) > max_roi_pixels:
        return dict(out, reason_codes=['RESEARCH_ROI_BUDGET'])
    x1, y1, x2, y2 = box
    y, x = np.ogrid[t:b, l:r]
    radial = np.hypot((x+.5-(x1+x2)/2)/((x2-x1)/2), (y+.5-(y1+y2)/2)/((y2-y1)/2))
    hsv = cv2.cvtColor(rgb[t:b, l:r], cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (20, 40, 35), (95, 255, 255)).astype(bool) & (radial >= .72)
    for a, d, c, e in neighbors:
        mask &= ~((x+.5 >= a) & (x+.5 < c) & (y+.5 >= d) & (y+.5 < e))
    if int(mask.sum()) > .50*mask.size:
        return dict(out, reason_codes=['VEGETATION_MASK_TOO_DENSE'])
    paths = contact_paths(mask, radial)
    if paths is None:
        return dict(out, reason_codes=['SKELETON_BUDGET'])
    if not paths:
        return dict(out, reason_codes=['NO_CONTINUOUS_CONTACT_BRANCH'])
    if len(paths) > 4:
        out['reason_codes'].append('MULTIPLE_COMPETING_PATHS')
    for i, (path, junction) in enumerate(paths[:4], 1):
        native = [[x+l, y+t] for x, y in path]
        risks = structure_hits(native, detect, pose)
        neighbor = any(inside(pt, n, margin=5) for pt in native for n in neighbors)
        status = 'ASSOCIATION_UNKNOWN' if len(paths) != 1 or junction or risks or neighbor else 'PEDICEL_CANDIDATE'
        out['branches'].append(dict(branch_id=f"{fruit['prediction_id']}-branch-{i}", status=status,
            centerline_uv=native, attachment_hint_uv=native[0], attachment_status='UNVERIFIED',
            association_status='UNVERIFIED', contact_visible_proxy=True, branching_ambiguity=junction,
            neighboring_fruit_risk=neighbor, structural_conflict=bool(risks), structural_context=risks,
            depth=sample_depth(native, (mask, l, t)) if sample_depth else None, cut_xyz_m=None))
    return out


def rank_fruits(fruits):
    queue = dict(status='PROVISIONAL', weights=WEIGHTS, research_candidates=[], needs_reobservation=[], ignored=[])
    for fruit in fruits:
        entry = dict(prediction_id=fruit['prediction_id'], score=None, reasons=list(fruit['reason_codes']))
        if fruit['class_name'] != RIPE:
            entry['reasons'].append('MATURITY_OUTSIDE_RIPE_QUEUE')
            queue['ignored'].append(entry)
            continue
        branches = fruit['branches']
        branch = branches[0] if len(branches) == 1 else None
        if branch is None or branch['status'] != 'PEDICEL_CANDIDATE':
            entry['reasons'].append('ASSOCIATION_UNKNOWN')
        if fruit['occlusion_proxy'] >= .25:
            entry['reasons'].append('FRUIT_OCCLUSION_PROXY')
        if fruit['surface']['xyz'] is None:
            entry['reasons'].append('FRUIT_DEPTH_INVALID')
        if not branch or branch['depth']['direction_unit_xyz'] is None:
            entry['reasons'].append('PEDICEL_DEPTH_UNCERTAIN')
        if not fruit['track']['stable']:
            entry['reasons'].append('OBSERVATION_STABILITY_PENDING')
        if entry['reasons']:
            queue['needs_reobservation'].append(entry)
            continue
        features = dict(contact=float(branch['contact_visible_proxy']), branch_visibility=1.,
                        fruit_depth=fruit['surface']['valid_fraction'], branch_depth=branch['depth']['valid_fraction'],
                        temporal_stability=max(0., 1-fruit['track']['xyz_std_mm']/25),
                        visibility=1-fruit['occlusion_proxy'])
        entry.update(score=sum(WEIGHTS[k]*v for k, v in features.items()), features=features,
                     reasons=['RIPE_PROPOSAL', 'UNIQUE_VISIBLE_ROUTE_PROXY', 'ALIGNED_DEPTH', 'TEMPORAL_SUPPORT'])
        queue['research_candidates'].append(entry)
    queue['research_candidates'].sort(key=lambda item: (-item['score'], item['prediction_id']))
    return queue


class FruitTracks:
    def __init__(self):
        self.tracker = IoUTracker()
        self.positions = defaultdict(lambda: deque(maxlen=5))
        self.index = 0

    def update(self, fruits):
        tracks = self.tracker.update(self.index, [
            FruitObservation(tuple(f['bbox_xyxy']), f['class_name'], f['confidence']) for f in fruits])
        self.index += 1
        active = set()
        for fruit, track in zip(fruits, tracks):
            active.add(track.track_id)
            history = self.positions[track.track_id]
            xyz = fruit['surface']['xyz']
            if not track.stable or xyz is None:
                history.clear()
            if xyz is not None:
                history.append(xyz)
            jitter = float(np.linalg.norm(np.std(history, axis=0))*1000) if len(history) >= 3 else None
            fruit['track'] = dict(id=track.track_id, stable=jitter is not None and jitter <= 25.,
                                  xyz_std_mm=jitter, observations=len(history), match_status=track.match_status,
                                  physical_identity='UNVERIFIED')
        for missing in self.positions.keys()-active:
            del self.positions[missing]
