"""Deterministic staged harvest decision. Emits proposals only; never robot commands."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HarvestEvidence:
    detections_present: bool
    target_id: str | None
    track_stable: bool
    inspection_view_planned: bool
    closeup_observed: bool
    closeup_ripeness: str
    ripeness_confidence: float
    pedicel_status: str
    pedicel_fruit_id: str | None
    pedicel_id: str | None
    cut_candidate_verified: bool
    depth_valid: bool
    calibrated: bool
    clearance_safe: bool | None
    robot_safety_verified: bool
    reobserve_count: int
    abort: bool = False


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    confidence: float
    safety_status: str
    selected_fruit_id: str | None
    proposed_view_pose: None = None
    proposed_view_request: str | None = None
    motion_command_issued: bool = False

    def payload(self):
        return asdict(self)


def decide(evidence: HarvestEvidence, max_reobservations: int = 2, min_ripeness_confidence: float = .8) -> Decision:
    def result(state, reason, safety="NOT_READY", view=None, confidence=0.0):
        return Decision(state, reason, confidence, safety, evidence.target_id, None, view, False)

    if max_reobservations < 0 or evidence.reobserve_count < 0 or evidence.reobserve_count > max_reobservations:
        return result("ABORT", "Invalid or exhausted re-observation budget")
    if evidence.abort:
        return result("ABORT", "Operator/system requested abort")
    if not evidence.detections_present:
        return result("SCAN", "No fruit detections in current observation")
    if not evidence.target_id:
        return result("SELECT_TARGET", "No target fruit selected")
    if not evidence.track_stable:
        return result("TARGET_LOST", "Target ID is not stable across consecutive frames")
    if not evidence.inspection_view_planned:
        return result("PLAN_INSPECTION_VIEW", "Request a closer operator-approved view", "REVIEW_REQUIRED", "capture_closeup_view")
    if not evidence.closeup_observed:
        if evidence.reobserve_count >= max_reobservations:
            return result("ABORT", "Re-observation budget exhausted before close-up evidence")
        return result("REOBSERVE_REQUIRED", "Close-up evidence is required before ripeness verification", "REVIEW_REQUIRED", "capture_closeup_view")
    if evidence.closeup_ripeness == "unripe":
        return result("NOT_RIPE", "Close-up observation classifies the fruit as unripe")
    if evidence.closeup_ripeness == "unknown":
        if evidence.reobserve_count >= max_reobservations:
            return result("ABORT", "Re-observation budget exhausted with unknown ripeness")
        return result("REOBSERVE_REQUIRED", "Ripeness is unknown; request another close-up", "REVIEW_REQUIRED", "capture_another_ripeness_view")
    if evidence.closeup_ripeness != "ripe" or evidence.ripeness_confidence < min_ripeness_confidence:
        return result("VERIFY_RIPENESS", "Ripeness is unknown, partial, or below confidence threshold", "REVIEW_REQUIRED", "capture_another_ripeness_view", evidence.ripeness_confidence)
    if evidence.pedicel_status == "OCCLUDED":
        if evidence.reobserve_count >= max_reobservations:
            return result("ABORT", "Re-observation budget exhausted while pedicel remains occluded", "BLOCKED")
        return result("PEDICEL_OCCLUDED", "No individually visible fruit pedicel", "BLOCKED", "capture_alternate_pedicel_view")
    if evidence.pedicel_status != "VERIFIED" or evidence.pedicel_fruit_id != evidence.target_id or not evidence.pedicel_id:
        if evidence.reobserve_count >= max_reobservations:
            return result("ABORT", "Re-observation budget exhausted without exact pedicel association", "BLOCKED")
        return result("PEDICEL_AMBIGUOUS", "Exact reviewed fruit_id ↔ pedicel_id association is required", "BLOCKED", "capture_alternate_pedicel_view")
    if not evidence.cut_candidate_verified:
        return result("CUT_POSE_UNSAFE", "No manually reviewed cut candidate with a geometric basis", "BLOCKED")
    if not evidence.depth_valid or not evidence.calibrated:
        reason = "Depth is invalid" if not evidence.depth_valid else "Camera/robot transforms are uncalibrated"
        return result("DEPTH_INVALID", reason, "BLOCKED")
    if evidence.clearance_safe is not True or not evidence.robot_safety_verified:
        return result("CUT_POSE_UNSAFE", "Clearance and robot safety evidence are incomplete", "BLOCKED")
    return result("READY_FOR_CUT", "All explicit perception, geometry, depth and safety gates were reviewed",
                  "DECISION_ONLY_NO_ACTUATION", confidence=min(1.0, evidence.ripeness_confidence))


class HarvestMachine:
    """Stateful, replayable workflow. It only returns review/view proposals, never motion."""
    def __init__(self, max_reobservations: int = 2, min_ripeness_confidence: float = .8):
        if max_reobservations < 0 or not 0 < min_ripeness_confidence <= 1:
            raise ValueError("invalid workflow thresholds")
        self.max_reobservations = max_reobservations
        self.min_ripeness_confidence = min_ripeness_confidence
        self.state = "SCAN"
        self.terminal = False

    def _result(self, state, reason, evidence, safety="NOT_READY", view=None, confidence=0.0):
        self.state = state
        self.terminal = state in {"ABORT", "NOT_RIPE", "READY_FOR_CUT"}
        return Decision(state, reason, confidence, safety, evidence.target_id, None, view, False)

    def step(self, evidence: HarvestEvidence) -> Decision:
        if self.terminal:
            return Decision(self.state, "Workflow is terminal; explicitly reset before another target", 0.0,
                            "DECISION_ONLY_NO_ACTUATION" if self.state == "READY_FOR_CUT" else "BLOCKED",
                            evidence.target_id, None, None, False)
        if evidence.abort:
            return self._result("ABORT", "Operator/system requested abort", evidence, "BLOCKED")
        if evidence.reobserve_count < 0 or evidence.reobserve_count >= self.max_reobservations and self.state == "REOBSERVE_REQUIRED":
            return self._result("ABORT", "Invalid or exhausted re-observation budget", evidence, "BLOCKED")
        if self.state == "SCAN":
            if not evidence.detections_present:
                return self._result("SCAN", "No fruit detections in current observation", evidence)
            return self._result("DETECT_TARGET", "Fruit detections found; inspect candidates", evidence)
        if self.state == "DETECT_TARGET":
            if not evidence.target_id:
                return self._result("SELECT_TARGET", "Select one detected fruit for individual review", evidence, "REVIEW_REQUIRED")
            if not evidence.track_stable:
                return self._result("TARGET_LOST", "Target ID is not stable across consecutive frames", evidence, "BLOCKED")
            return self._result("SELECT_TARGET", "Target candidate is available for explicit selection", evidence, "REVIEW_REQUIRED")
        if self.state == "SELECT_TARGET":
            if not evidence.target_id:
                return self._result("SELECT_TARGET", "No target fruit selected", evidence, "REVIEW_REQUIRED")
            if not evidence.track_stable:
                return self._result("TARGET_LOST", "Target ID is not stable across consecutive frames", evidence, "BLOCKED")
            return self._result("PLAN_INSPECTION_VIEW", "Plan an operator-reviewed close-up view", evidence, "REVIEW_REQUIRED", "capture_closeup_view")
        if self.state == "PLAN_INSPECTION_VIEW":
            if not evidence.inspection_view_planned:
                return self._result("PLAN_INSPECTION_VIEW", "An inspection view request is not yet reviewed", evidence, "REVIEW_REQUIRED", "capture_closeup_view")
            return self._result("APPROACH_PREVIEW", "Inspection view is planned; await a new observation", evidence, "REVIEW_REQUIRED", "capture_closeup_view")
        if self.state in {"APPROACH_PREVIEW", "REOBSERVE_REQUIRED"}:
            if not evidence.closeup_observed:
                if evidence.reobserve_count >= self.max_reobservations:
                    return self._result("ABORT", "Re-observation budget exhausted before close-up evidence", evidence, "BLOCKED")
                return self._result("REOBSERVE_REQUIRED", "Capture a close-up for human/model review", evidence, "REVIEW_REQUIRED", "capture_closeup_view")
            return self._result("VERIFY_RIPENESS", "Close-up observed; verify fruit maturity", evidence, "REVIEW_REQUIRED")
        if self.state == "VERIFY_RIPENESS":
            if evidence.closeup_ripeness == "unripe":
                return self._result("NOT_RIPE", "Close-up observation classifies the fruit as unripe", evidence, "BLOCKED")
            if evidence.closeup_ripeness != "ripe" or evidence.ripeness_confidence < self.min_ripeness_confidence:
                if evidence.reobserve_count >= self.max_reobservations:
                    return self._result("ABORT", "Re-observation budget exhausted without ripe close-up evidence", evidence, "BLOCKED")
                return self._result("REOBSERVE_REQUIRED", "Ripeness is unknown, partial, or below threshold", evidence, "REVIEW_REQUIRED", "capture_another_ripeness_view", evidence.ripeness_confidence)
            return self._result("LOCALIZE_PEDICEL", "Ripeness evidence accepted; inspect the individual pedicel", evidence, "REVIEW_REQUIRED", confidence=evidence.ripeness_confidence)
        if self.state == "LOCALIZE_PEDICEL":
            if evidence.pedicel_status == "OCCLUDED":
                if evidence.reobserve_count >= self.max_reobservations:
                    return self._result("ABORT", "Re-observation budget exhausted while pedicel remains occluded", evidence, "BLOCKED")
                return self._result("PEDICEL_OCCLUDED", "No individually visible fruit pedicel", evidence, "BLOCKED", "capture_alternate_pedicel_view")
            if evidence.pedicel_status != "VERIFIED" or evidence.pedicel_fruit_id != evidence.target_id or not evidence.pedicel_id:
                if evidence.reobserve_count >= self.max_reobservations:
                    return self._result("ABORT", "Re-observation budget exhausted without exact pedicel association", evidence, "BLOCKED")
                return self._result("PEDICEL_AMBIGUOUS", "Exact reviewed fruit_id-pedicel_id link is required", evidence, "BLOCKED", "capture_alternate_pedicel_view")
            return self._result("ESTIMATE_CUT_POSE", "Exact pedicel link is reviewed; inspect independent cut geometry", evidence, "REVIEW_REQUIRED")
        if self.state == "ESTIMATE_CUT_POSE":
            if not evidence.cut_candidate_verified:
                return self._result("CUT_POSE_UNSAFE", "No independently reviewed geometric cut candidate", evidence, "BLOCKED")
            return self._result("CHECK_CLEARANCE", "Cut candidate is reviewed; verify depth, calibration and clearance", evidence, "REVIEW_REQUIRED")
        if self.state == "CHECK_CLEARANCE":
            if not evidence.depth_valid or not evidence.calibrated:
                return self._result("DEPTH_INVALID", "Depth or camera/robot calibration evidence is missing", evidence, "BLOCKED")
            if evidence.clearance_safe is not True or not evidence.robot_safety_verified:
                return self._result("CUT_POSE_UNSAFE", "Clearance or robot safety evidence is incomplete", evidence, "BLOCKED")
            return self._result("READY_FOR_CUT", "All reviewed gates pass; this is a decision record only", evidence,
                                "DECISION_ONLY_NO_ACTUATION", confidence=min(1.0, evidence.ripeness_confidence))
        return self._result("ABORT", f"Unsupported workflow state: {self.state}", evidence, "BLOCKED")
