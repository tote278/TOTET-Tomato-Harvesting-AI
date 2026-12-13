"""V6 offline adapters for the V2 observation budget and recorded V5 left-camera RGB-D."""
from dataclasses import replace
from hashlib import sha256
import time

import numpy as np

from harvest_ai.v2.active_vision import ActiveVisionEpisode, AssociationEvidence
from harvest_ai.v5_rgbd.camera import utc_from_ns
from harvest_ai.v5_rgbd.geometry import inspect_pixel
from harvest_ai.v5_rgbd.harvest import branch_depth
from harvest_ai.v5_rgbd.harvest_models import saved_frame
from fusion_v6 import FLAGS, mask_digests


def check_saved_geometry(sample, binding, report, masks, keypoints):
    """Read the original V5 sample; its capture timestamp is the decimal nanosecond string."""
    frame, meta, digest = saved_frame(sample)
    camera = meta["camera"]
    result = dict(sample_manifest_sha256=digest, frame_id=frame.frame_id, binding=binding.payload(),
                  coordinate_frame="LEFT_RECTIFIED_CAMERA", p1_observed_xyz_m=None, cut_xyz_m=None,
                  validity="RESEARCH_ONLY", **FLAGS)
    if (binding.session_id != camera["session_id"] or binding.frame_id != frame.frame_id
            or binding.capture_timestamp != str(frame.timestamp_ns)
            or binding.source_resolution != (frame.k.width, frame.k.height)
            or any(t != frame.timestamp_ns for t in frame.mat_timestamps_ns)
            or camera.get("reference_frame") != "LEFT_RECTIFIED_CAMERA"
            or camera.get("rgb_view") != "LEFT_RECTIFIED" or not camera.get("serial_number")
            or sha256(frame.rgb).hexdigest() != meta["rectified_rgb_pixels_sha256"]):
        return dict(result, status="RGB_DEPTH_BINDING_MISMATCH")
    result.update(camera_serial=camera["serial_number"], observed_rgb_sha256=meta["rectified_rgb_pixels_sha256"])
    if (not report or report.get("status") != "CONSISTENT_2D_RESEARCH_ONLY"
            or report.get("binding") != binding.payload() or not masks or not keypoints
            or report.get("mask_sha256") != mask_digests(masks)
            or keypoints.get("fruit_id") != report["trace"]["fruit_id"]
            or not np.array_equal(keypoints.get("points"), report["keypoints"]["points"])):
        return dict(result, status="NO_BOUND_2D_CONSENSUS")
    trace = report["trace"]
    stem = masks["pedicel"][trace["pedicel_id"]].astype(bool)
    excluded = np.zeros_like(stem)
    for kind in ("fruit", "calyx", "leaf", "supporting_branch", "pedicel"):
        for instance, mask in masks.get(kind, {}).items():
            if kind != "pedicel" or instance != trace["pedicel_id"]:
                excluded |= mask.astype(bool)
    eligible = stem & ~excluded
    x, y = np.floor(np.asarray(keypoints["points"][0][:2]) + .5).astype(int)
    if not (0 <= x < frame.k.width and 0 <= y < frame.k.height and eligible[y, x]):
        return dict(result, status="P1_LACKS_EXCLUSIVE_PEDICEL_PIXEL")
    sample_xyz = inspect_pixel(frame, int(x), int(y))
    if sample_xyz["status"] != "OBSERVED":
        return dict(result, status="P1_DEPTH_UNOBSERVED", reason_codes=sample_xyz["reason_codes"])
    points = np.asarray(trace["centerline_xy"])
    # Use only the contiguous owned section around P1. No line is drawn over an excluded pixel.
    nearest = int(np.argmin(np.linalg.norm(points - (x, y), axis=1)))
    valid = eligible[points[:, 1], points[:, 0]]
    if not valid[nearest]:
        return dict(result, status="P1_CENTERLINE_NOT_EXCLUSIVE")
    a = b = nearest
    while a > 0 and valid[a-1]:
        a -= 1
    while b+1 < len(points) and valid[b+1]:
        b += 1
    depth = branch_depth(frame, points[a:b+1].tolist(), (eligible, 0, 0))
    reasons = depth["reason_codes"]
    result.update(direction_unit_xyz=depth["direction_unit_xyz"], fit_residual_mm=depth["fit_residual_mm"],
                  z_std_mm=depth["z_std_mm"], valid_fraction=depth["valid_fraction"],
                  absolute_metric_uncertainty_m=None, reason_codes=reasons)
    if reasons:
        return dict(result, status="DEPTH_SUPPORT_INSUFFICIENT")
    return dict(result, status="OBSERVED_OFFLINE_RESEARCH_GEOMETRY", p1_observed_xyz_m=sample_xyz["xyz"])


class ResearchSession:
    """One owner of V2 episodes and a monotonically increasing manually confirmed scene revision."""
    def __init__(self, session_id, *, clock=time.monotonic):
        self.session_id = session_id
        self.clock = clock
        self.scene_revision = 0
        self.episode = self.decision = self.last_report = None
        self.seen_frames = set()

    def lock(self, laboro, class_name, *, reference_utc, calibration_bindings=(), envelope=None):
        ctx = laboro.binding
        if (self.episode is not None or ctx.session_id != self.session_id or ctx.scene_revision != self.scene_revision
                or ctx.frame_id in self.seen_frames or laboro.model_id != "laboro" or laboro.validity != "VALID"
                or class_name != "l_fully_ripened"):
            raise ValueError("Select one fresh Laboro ripe target in the current scene")
        self.episode = ActiveVisionEpisode(ctx.target_id, reference_utc=reference_utc, clock=self.clock,
                data_kind="OFFLINE_METADATA_REPLAY", calibration_bindings=calibration_bindings, envelope=envelope)
        self.decision = self.episode.begin()
        self.seen_frames.add(ctx.frame_id)
        return self.decision

    def observe(self, observation, report, *, geometry=None):
        if self.episode is None or not self.decision.request_id:
            raise ValueError("A pending V2 observation is required")
        ctx = report["binding"]
        timestamp = ctx["capture_timestamp"]
        captured_utc = utc_from_ns(int(timestamp)) if timestamp and timestamp.isdecimal() else timestamp
        if (ctx["session_id"] != self.session_id or ctx["scene_revision"] != self.scene_revision
                or ctx["target_id"] != self.episode.selected_fruit_entity_id or ctx["frame_id"] != observation.frame_id
                or captured_utc != observation.captured_utc):
            self.last_report = None
            self.decision = self.episode.capture_failed(self.decision.request_id, "FRAME_OR_SCENE_MISMATCH")
            return self.decision
        self.seen_frames.add(observation.frame_id)
        self.last_report = report
        if report["status"] != "CONSISTENT_2D_RESEARCH_ONLY":
            status = "AMBIGUOUS" if (report.get("trace") or {}).get("status") == "AMBIGUOUS" else "UNKNOWN"
            observation = replace(observation, association=AssociationEvidence(status, ctx["target_id"], None, None, None))
        if (not geometry or geometry.get("status") != "OBSERVED_OFFLINE_RESEARCH_GEOMETRY"
                or geometry.get("binding") != ctx or geometry.get("observed_rgb_sha256") != observation.source_sha256
                or observation.association.pedicel_id != (report.get("trace") or {}).get("pedicel_id")):
            observation = replace(observation, uses_3d=False, depth_status="UNKNOWN", geometry_ref=None)
        self.decision = self.episode.observe(self.decision.request_id, observation)
        return self.decision

    def request_observation(self):
        if self.episode is None:
            raise ValueError("No active target")
        self.decision = self.episode.request_observation()
        return self.decision

    def confirm_manual_removal(self, episode_id, target_id, confirmed):
        if (confirmed is not True or self.episode is None or self.episode.episode_id != episode_id
                or self.episode.selected_fruit_entity_id != target_id):
            raise ValueError("Confirm removal of the currently locked fruit")
        self.scene_revision += 1
        self.episode = self.decision = self.last_report = None
        return dict(state="SEARCH", scene_revision=self.scene_revision, **FLAGS)
