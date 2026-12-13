"""Source-pixel V6 fusion for offline research. All trace IDs are frame-local."""
from dataclasses import asdict, dataclass
import hashlib
import math
import re

import cv2
import numpy as np

from harvest_ai.v5_rgbd.harvest import thin
from harvest_ai.v5_rgbd.measurement import iou

NAMESPACES = {"laboro": "laboro.ripeness", "v6_seg": "v6.anatomy", "v6_pose": "v6.harvest_pose",
              "wur_detect": "wur.structure", "wur_peduncle": "wur.peduncle_pose",
              "wur_petiole": "wur.petiole_pose", "cnn": "cnn.ripeness_control"}
FLAGS = dict(PROTOCOL_PENDING=True, READY_FOR_CUT=False, execution_authorized=False)


@dataclass(frozen=True)
class Binding:
    session_id: str
    scene_revision: int
    frame_id: str
    capture_timestamp: str | None
    target_id: str
    source_resolution: tuple

    def __post_init__(self):
        if (not all(isinstance(k, str) and k.strip() for k in (self.session_id, self.frame_id, self.target_id))
                or type(self.scene_revision) is not int or self.scene_revision < 0
                or len(self.source_resolution) != 2 or any(type(n) is not int or n <= 0 for n in self.source_resolution)
                or (self.capture_timestamp is not None and not isinstance(self.capture_timestamp, str))):
            raise ValueError("Invalid observation binding")

    def payload(self):
        return dict(asdict(self), source_resolution=list(self.source_resolution))


@dataclass(frozen=True)
class Transform:
    source_resolution: tuple
    roi_xyxy: tuple
    resized_roi_wh: tuple
    network_content_wh: tuple
    pad_left_top: tuple

    @classmethod
    def identity(cls, wh):
        return cls(wh, (0, 0, *wh), wh, wh, (0, 0))

    def __post_init__(self):
        l, t, r, b = self.roi_xyxy
        w, h = self.source_resolution
        if (not 0 <= l < r <= w or not 0 <= t < b <= h
                or any(type(n) is not int or n <= 0 for n in (*self.resized_roi_wh, *self.network_content_wh))
                or any(type(n) is not int or n < 0 for n in self.pad_left_top)):
            raise ValueError("Invalid ROI or letterbox dimensions")

    def to_source(self, xy, space):
        """Map continuous box/keypoint coordinates with the recorded integer resize and pad."""
        xy = np.asarray(xy, dtype=float)
        l, t, r, b = self.roi_xyxy
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Invalid XY")
        if space == "network":
            xy = (xy - self.pad_left_top) * self.resized_roi_wh / self.network_content_wh
            space = "resized_roi"
        if space == "resized_roi":
            xy = xy * (r-l, b-t) / self.resized_roi_wh
            space = "native_roi"
        if space == "native_roi":
            xy = xy + (l, t)
        elif space != "source":
            raise ValueError("Unknown point coordinate space")
        if not (l <= xy[0] <= r and t <= xy[1] <= b):
            raise ValueError("Point outside observed ROI")
        return xy.tolist()

    def mask_to_source(self, mask, space):
        """Restore categorical masks at native ROI resolution in one nearest-neighbor resize."""
        if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
            raise ValueError("Expected a decoded binary mask")
        mask = mask.astype(np.uint8)
        l, t, r, b = self.roi_xyxy
        if space == "source" and mask.shape == self.source_resolution[::-1]:
            return mask
        if space == "network":
            x, y = self.pad_left_top
            width, height = self.network_content_wh
            mask = mask[y:y+height, x:x+width]
            expected = (height, width)
        elif space == "native_roi":
            expected = (b-t, r-l)
        elif space == "resized_roi":
            expected = self.resized_roi_wh[::-1]
        else:
            raise ValueError("Unknown mask coordinates or source resolution mismatch")
        if mask.shape != expected:
            raise ValueError("Mask shape does not match recorded ROI transform")
        output = np.zeros(self.source_resolution[::-1], np.uint8)
        output[t:b, l:r] = cv2.resize(mask, (r-l, b-t), interpolation=cv2.INTER_NEAREST_EXACT)
        return output


@dataclass(frozen=True)
class ModelEvidence:
    model_id: str
    checkpoint_sha256: str | None
    binding: Binding
    roi_transform: Transform
    confidence: float | None
    validity: str
    reason_codes: tuple = ()

    def __post_init__(self):
        if (self.model_id not in NAMESPACES or self.binding.source_resolution != self.roi_transform.source_resolution
                or (self.validity == "VALID" or self.checkpoint_sha256 is not None)
                and not re.fullmatch("[a-f0-9]{64}", self.checkpoint_sha256 or "")
                or self.confidence is not None and not 0 <= self.confidence <= 1):
            raise ValueError("Invalid model evidence")

    def payload(self):
        return dict(asdict(self), binding=self.binding.payload(), class_namespace=NAMESPACES[self.model_id])


@dataclass(frozen=True)
class ValidationTolerance:
    validation_manifest_sha256: str
    fruit_diagonal_fraction: float
    pedicel_width_factor: float

    def __post_init__(self):
        if (not re.fullmatch("[a-f0-9]{64}", self.validation_manifest_sha256)
                or not 0 < self.fruit_diagonal_fraction < 1
                or not math.isfinite(self.pedicel_width_factor) or self.pedicel_width_factor <= 0):
            raise ValueError("Expected a validation-pinned tolerance policy")


def rejected(reason, ambiguous=False):
    return dict(status="AMBIGUOUS" if ambiguous else "UNKNOWN", reason_codes=[reason],
                centerline_xy=[], attachment_xy=None)


def neighbors(mask):
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def touches(a, b):
    return bool((neighbors(a) & b).any())


def skeleton_path(mask):
    y, x = np.nonzero(mask)
    rect = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    component = mask[rect]
    if cv2.connectedComponents(component.astype(np.uint8), connectivity=8)[0] != 2:
        return None, "DISCONNECTED_PEDICEL"
    skeleton = thin(component)
    if skeleton is None:
        return None, "THINNING_INCONCLUSIVE"
    left, top = int(x.min()), int(y.min())
    points = {(int(px) + left, int(py) + top) for py, px in np.argwhere(skeleton)}
    graph = {}
    for u, v in points:
        graph[u, v] = [(u+i, v+j) for i in (-1, 0, 1) for j in (-1, 0, 1)
                       if (i or j) and (u+i, v+j) in points and
                       (not i or not j or ((u+i, v) not in points and (u, v+j) not in points))]
    ends = [pt for pt, adjacent in graph.items() if len(adjacent) == 1]
    if len(ends) != 2 or any(len(adjacent) > 2 for adjacent in graph.values()):
        return None, "BRANCHED_OR_CYCLIC_SKELETON"
    route = [ends[0]]
    previous = None
    while True:
        following = [pt for pt in graph[route[-1]] if pt != previous]
        if not following:
            break
        previous = route[-1]
        route.append(following[0])
    if len(route) != len(points):
        return None, "DISCONNECTED_SKELETON"
    return route, None


def trace_pedicel(bbox, masks):
    """Match one locked fruit, then require an observed fruit–calyx–pedicel contact chain."""
    fruits, calyces, stems = (masks.get(key, {}) for key in ("fruit", "calyx", "pedicel"))
    matched = []
    for fid, fruit in fruits.items():
        x, y, w, h = cv2.boundingRect(fruit.astype(np.uint8))
        if w and iou(bbox, (x, y, x+w, y+h)) >= .5:
            matched.append(fid)
    if len(matched) != 1:
        return rejected("FRUIT_MASK_MATCH_AMBIGUOUS" if matched else "TARGET_FRUIT_MASK_MISSING", bool(matched))
    fid = matched[0]
    contacts = [(cid, pid) for cid, calyx in calyces.items() if touches(fruits[fid], calyx)
                for pid, stem in stems.items() if touches(calyx, stem)]
    if len(contacts) != 1:
        return rejected("COMPETING_ATTACHMENT_PATHS" if contacts else "ATTACHMENT_NOT_VISIBLE", bool(contacts))
    cid, pid = contacts[0]
    stem, calyx = stems[pid], calyces[cid]
    if cv2.connectedComponents(calyx.astype(np.uint8), connectivity=8)[0] != 2:
        return rejected("DISCONNECTED_CALYX")
    for other, fruit in fruits.items():
        if other != fid and (touches(stem, fruit) or any(touches(fruit, c) and touches(c, stem)
                                                         for c in calyces.values())):
            return rejected("PEDICEL_CLAIMED_BY_MULTIPLE_FRUITS", True)
    if any(other != pid and touches(stem, candidate) for other, candidate in stems.items()):
        return rejected("CROSSING_PEDICEL_INSTANCES", True)
    if any((stem & branch).any() for branch in masks.get("supporting_branch", {}).values()):
        return rejected("SUPPORTING_BRANCH_OVERLAP", True)
    path, reason = skeleton_path(stem)
    if reason:
        return rejected(reason, reason == "BRANCHED_OR_CYCLIC_SKELETON")
    contact_y, contact_x = np.nonzero(neighbors(calyx) & stem)
    contacts_xy = np.column_stack((contact_x, contact_y))
    distances = [np.linalg.norm(contacts_xy - pt, axis=1).min() for pt in (path[0], path[-1])]
    # A thick mask recedes from its ends during thinning. Keep the actual observed contact.
    width = np.count_nonzero(stem) / len(path)
    if sum(d <= max(1., width) for d in distances) != 1:
        return rejected("PEDICEL_ENDPOINT_CONTACT_UNRESOLVED", True)
    if distances[1] < distances[0]:
        path.reverse()
    attachment = contacts_xy[np.argmin(np.linalg.norm(contacts_xy - path[0], axis=1))]
    return dict(status="TRACED_2D", reason_codes=[], fruit_id=fid, calyx_id=cid, pedicel_id=pid,
                centerline_xy=[list(pt) for pt in path], attachment_xy=attachment.tolist(),
                observed_width_px=width)


def pose_check(trace, masks, keypoints, protocol):
    if not isinstance(keypoints, dict) or keypoints.get("fruit_id") != trace["fruit_id"]:
        return ["POSE_INSTANCE_MISMATCH"]
    points = np.asarray(keypoints.get("points"), dtype=float)
    if points.shape != (3, 3) or not np.isfinite(points).all() or not np.all(points[:, 2] == 2):
        return ["POSE_POINTS_UNOBSERVED"]
    fruit = masks["fruit"][trace["fruit_id"]]
    height, width = fruit.shape
    if (np.any(points[:, :2] < 0) or np.any(points[:, :2] >= [width, height])):
        return ["POSE_POINT_OUTSIDE_IMAGE"]
    p1, p2, p3 = points[:, :2]
    _, _, fw, fh = cv2.boundingRect(fruit.astype(np.uint8))
    tol = max(protocol.fruit_diagonal_fraction * math.hypot(fw, fh),
              protocol.pedicel_width_factor * trace["observed_width_px"])
    path = np.asarray(trace["centerline_xy"])
    attachment = np.asarray(trace["attachment_xy"])
    residual = np.linalg.norm(path-p1, axis=1)
    nearest = int(np.argmin(residual))
    reasons = []
    if residual[nearest] > tol or np.linalg.norm(p1-attachment) <= tol:
        reasons.append("P1_OFF_INDIVIDUAL_CENTERLINE")
    x, y = np.floor(p1+.5).astype(int).clip(0, [width-1, height-1])
    if any(f[y, x] for f in masks["fruit"].values()) or any(
            b[y, x] for b in masks.get("supporting_branch", {}).values()):
        reasons.append("P1_ON_FRUIT_OR_SUPPORT")
    if np.linalg.norm(p2-attachment) > tol:
        reasons.append("P2_ATTACHMENT_MISMATCH")
    x3, y3 = np.floor(p3+.5).astype(int).clip(0, [width-1, height-1])
    if any(f[y3,x3] for name, f in masks["fruit"].items() if name != trace["fruit_id"]):
        reasons.append("P3_ON_COMPETING_FRUIT")
    # Distal fruit cap is orientation-independent: project opposite the attachment through the mask centroid.
    fy, fx = np.nonzero(fruit)
    coords = np.column_stack((fx, fy))
    axis = coords.mean(axis=0) - attachment
    if np.linalg.norm(axis) == 0:
        reasons.append("P3_AXIS_UNRESOLVED")
    else:
        projection = coords @ (axis / np.linalg.norm(axis))
        cap = coords[projection >= projection.max()-tol]
        if np.min(np.linalg.norm(cap-p3, axis=1)) > tol:
            reasons.append("P3_DISTAL_FRUIT_MISMATCH")
    radius = max(1, round(trace["observed_width_px"]))
    tangent = path[min(nearest+radius, len(path)-1)] - path[max(0, nearest-radius)]
    trace["tangent_xy"] = (tangent/np.linalg.norm(tangent)).tolist()
    return reasons


def mask_digests(masks):
    return {group: {name: hashlib.sha256(np.asarray(mask, dtype=np.uint8, order="C")).hexdigest()
                    for name, mask in items.items()} for group, items in masks.items()}


def structure_conflict(trace, masks, supporting, structure_context):
    roles = {item.model_id: item for item in supporting if item.validity == "VALID"}
    stem = masks["pedicel"][trace["pedicel_id"]]
    for item in structure_context:
        role = item["model_id"]
        if role not in roles or role not in ("wur_peduncle", "wur_petiole"):
            raise ValueError("Support centerline requires matching bound WUR pose evidence")
        if item["class_name"] != role.removeprefix("wur_"):
            raise ValueError("WUR part type mismatch")
        points = [roles[role].roi_transform.to_source(p, "source") for p in item["centerline_xy"]]
        if len(points) < 2:
            continue
        overlay = np.zeros_like(stem, dtype=np.uint8)
        cv2.polylines(overlay, [np.rint(points).astype(np.int32)], False, 1, thickness=1)
        if np.any(stem & overlay):
            return True
    return False


def fuse(laboro, class_name, bbox, *, segmentation=None, masks=None, pose=None, keypoints=None,
         protocol=None, supporting=(), structure_context=()):
    if laboro.model_id != "laboro" or class_name not in ("l_fully_ripened", "l_half_ripened", "l_green"):
        raise ValueError("Expected an existing Laboro target")
    if (segmentation and segmentation.model_id != "v6_seg" or pose and pose.model_id != "v6_pose"
            or any(item.model_id not in ("wur_detect", "wur_petiole", "wur_peduncle", "cnn") for item in supporting)):
        raise ValueError("Evidence supplied to the wrong role")
    l, t, r, b = bbox
    w, h = laboro.binding.source_resolution
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError("Invalid source target box")
    roles = [laboro, *[e for e in (segmentation, pose) if e], *supporting]
    report = dict(binding=laboro.binding.payload(), class_name=class_name, bbox=list(bbox),
                  evidence=[e.payload() for e in roles], trace=None,
                  model_status={role: "MODEL_NOT_AVAILABLE" for role in ("v6_seg", "v6_pose")},
                  validity="RESEARCH_ONLY", depth_status="NO_DEPTH_VALIDATION", cut_xyz_m=None, **FLAGS)
    report["model_status"].update({e.model_id: e.validity for e in roles})
    def finish(status, *reasons):
        return dict(report, status=status, reason_codes=list(reasons))
    if any(e.binding != laboro.binding for e in roles):
        return finish("REOBSERVE", "BINDING_MISMATCH")
    if laboro.validity != "VALID":
        return finish("REOBSERVE", "LABORO_TARGET_INVALID")
    if class_name != "l_fully_ripened":
        return finish("OUTSIDE_RIPE_QUEUE", "MATURITY_OUTSIDE_RIPE_QUEUE")
    if segmentation is None or segmentation.validity != "VALID" or masks is None:
        return finish("LOCAL_RESEARCH_ONLY", "SEGMENTATION_UNAVAILABLE")
    roi = segmentation.roi_transform.roi_xyxy
    for group in masks.values():
        for mask in group.values():
            if not isinstance(mask, np.ndarray) or mask.shape != (h, w) or not np.isin(mask, [0, 1]).all():
                return finish("REOBSERVE", "INVALID_SOURCE_MASK")
            x, y, mw, mh = cv2.boundingRect(mask.astype(np.uint8))
            if mw and not (roi[0] <= x and roi[1] <= y and x+mw <= roi[2] and y+mh <= roi[3]):
                return finish("REOBSERVE", "MASK_OUTSIDE_SOURCE_ROI")
    trace = report["trace"] = trace_pedicel(bbox, masks)
    if trace["status"] != "TRACED_2D":
        return finish("REOBSERVE", *trace["reason_codes"])
    if structure_conflict(trace, masks, supporting, structure_context):
        return finish("REOBSERVE", "WUR_SUPPORT_CONFLICT")
    for x, y in (trace["centerline_xy"][0], trace["centerline_xy"][-1]):
        if x <= roi[0] or y <= roi[1] or x >= roi[2]-1 or y >= roi[3]-1:
            return finish("REOBSERVE", "PEDICEL_TOUCHES_ROI_EDGE")
    if pose is None or pose.validity != "VALID":
        return finish("LOCAL_RESEARCH_ONLY", "POSE_UNAVAILABLE")
    if protocol is None:
        return finish("LOCAL_RESEARCH_ONLY", "VALIDATION_TOLERANCE_UNAVAILABLE")
    reasons = pose_check(trace, masks, keypoints, protocol)
    report["validation_policy"] = asdict(protocol)
    if not reasons:
        for pt in keypoints["points"]:
            try:
                pose.roi_transform.to_source(pt[:2], "source")
            except ValueError:
                return finish("REOBSERVE", "POSE_OUTSIDE_SOURCE_ROI")
        report["keypoints"] = dict(fruit_id=trace["fruit_id"], points=np.asarray(keypoints["points"]).tolist())
        report["mask_sha256"] = mask_digests(masks)
    return finish("REOBSERVE" if reasons else "CONSISTENT_2D_RESEARCH_ONLY", *reasons)
