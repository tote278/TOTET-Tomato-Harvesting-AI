"""Operator-coordinated fruit observations backed by the existing V2 episode."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import re
import time

from harvest_ai.v2.active_vision import ActiveVisionEpisode, AssociationEvidence, EvidenceRef, IdentityEvidence, Observation
from fusion_v6 import FLAGS

SAME = "REVIEWED_SAME_FRUIT"
NATIVE = "NATIVE_NEW_VIEW"
RECORD_KIND = "OFFLINE_METADATA_REPLAY"
RIPE = "l_fully_ripened"


def utc(value):
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


class ReviewEpisode:
    """Bind an operator-reviewed reacquisition to a locked Laboro fruit and a V2 request."""

    def __init__(self, *, frame_id, target_id, source_sha256, detection, clock=time.monotonic):
        if detection.get("prediction_id") != target_id or detection.get("class_name") != RIPE:
            raise ValueError("Select a ripe Laboro fruit before locking an episode")
        if not valid_sha(source_sha256) or not frame_id:
            raise ValueError("Initial frame must have a source digest")
        self.clock = clock
        self.anchor = datetime.now(timezone.utc)
        self.start = clock()
        self.core = ActiveVisionEpisode(target_id, reference_utc=utc(self.anchor), clock=clock,
                                       data_kind=RECORD_KIND)
        self.target_id = target_id
        self.frames = {frame_id}
        self.sources = {source_sha256}
        self.views = [dict(frame_id=frame_id, source_sha256=source_sha256, kind="INITIAL_VIEW",
                           detection_id=target_id, class_name=RIPE, status="TARGET_LOCKED")]
        self.decision = None
        self.reasons = []
        self.manual_removal = None

    def request(self):
        if self.manual_removal is not None:
            raise ValueError("Start a new scan after recording manual removal")
        self.decision = self.core.begin() if self.decision is None else self.core.request_observation()
        self.reasons = []
        return self.snapshot()

    def poll(self):
        if self.decision and self.manual_removal is None:
            self.decision = self.core.poll()
        return self.snapshot()

    def confirm_manual_removal(self, *, confirmed, reviewer, note):
        if self.manual_removal is not None:
            raise ValueError("Manual removal has already been recorded")
        if (confirmed is not True or not isinstance(reviewer, str) or not reviewer.strip()
                or not isinstance(note, str) or not note.strip()):
            raise ValueError("Explicit manual removal confirmation, reviewer and note are required")
        self.manual_removal = dict(reviewer=reviewer.strip(), note=note.strip(),
                                   receipt_utc=utc(datetime.now(timezone.utc)))
        return self.snapshot()

    def observe(self, *, request_id, frame_id, source_sha256, detection, identity_status,
                reviewer="", identity_note="", view_kind=NATIVE, capture_timestamp=None, research=None):
        if (self.manual_removal is not None or not self.decision or not self.decision.request_id
                or request_id != self.decision.request_id):
            raise ValueError("Submit the current pending observation request")
        if not valid_sha(source_sha256) or not frame_id:
            raise ValueError("A hash-bound observation frame is required")
        if not isinstance(reviewer, str) or not isinstance(identity_note, str):
            raise ValueError("Reviewer and identity evidence must be text")
        # V2 uses the controlled receipt timeline during replay. The source capture stamp is
        # retained independently and is never repurposed as the ZED frame timestamp.
        receipt_utc = utc(self.anchor + timedelta(seconds=self.clock() - self.start))
        view = dict(frame_id=frame_id, source_sha256=source_sha256, source_capture_timestamp=capture_timestamp,
                    receipt_utc=receipt_utc, kind=view_kind, detection_id=(detection or {}).get("prediction_id"),
                    class_name=(detection or {}).get("class_name"), identity_status=identity_status,
                    reviewer=reviewer, identity_note=identity_note)
        if (frame_id in self.frames or source_sha256 in self.sources) or view_kind != NATIVE:
            return self._refuse(request_id, view, "NEW_NATIVE_VIEW_REQUIRED")
        self.frames.add(frame_id)
        self.sources.add(source_sha256)
        if identity_status != SAME or not reviewer.strip() or not identity_note.strip():
            return self._refuse(request_id, view, "ASSOCIATION_UNKNOWN")
        if not view["detection_id"] or view["class_name"] != RIPE:
            return self._refuse(request_id, view, "RIPE_TARGET_NOT_REACQUIRED")

        provenance = json.dumps({**view, "target_id": self.target_id}, sort_keys=True, ensure_ascii=False).encode()
        reference = EvidenceRef("identity-review", sha256(provenance).hexdigest(), self.core.episode_id,
                                self.target_id, frame_id, source_sha256)
        view["identity_review_sha256"] = reference.artifact_sha256
        observation = Observation(RECORD_KIND, self.core.episode_id, self.target_id, frame_id, frame_id,
                                  receipt_utc, source_sha256, IdentityEvidence("VERIFIED", "REVIEWED_IDENTITY", reference),
                                  AssociationEvidence("UNKNOWN", self.target_id, None, None, None),
                                  "reviewed-rgb-source", "research-replay", "SOURCE_PIXELS")
        self.decision = self.core.observe(request_id, observation)
        accepted = "ASSOCIATION_UNKNOWN_NEEDS_DIFFERENT_VIEW" in self.decision.reasons
        binding = (research or {}).get("binding") or {}
        # Model/detection results are frame-local. This cannot convert a prediction into a verified association.
        if accepted and binding.get("frame_id") == frame_id and binding.get("target_id") == view["detection_id"]:
            trace = research.get("trace") or {}
            view["research"] = dict(status=research.get("status"), reason_codes=research.get("reason_codes", []),
                                    trace_status=trace.get("status"), pedicel_id=trace.get("pedicel_id"),
                                    evidence=research.get("evidence", []),
                                    **{part: research[part] for part in
                                       ("checkpoint_id", "checkpoint_sha256", "input_kind", "mask_ids")
                                       if part in research})
        self.reasons = ["PEDICEL_ASSOCIATION_REQUIRES_VERIFICATION"] if accepted else []
        view["status"] = "REVIEWED_REACQUISITION" if accepted else "REFUSED"
        self.views.append(view)
        return self.snapshot()

    def _refuse(self, request_id, view, reason):
        self.decision = self.core.capture_failed(request_id, reason)
        self.reasons = [reason]
        self.views.append(dict(view, status="REFUSED", reasons=self.reasons[:]))
        return self.snapshot()

    def snapshot(self):
        decision = self.decision
        stage = ("TARGET_LOCKED" if decision is None else
                 "STOP" if decision.state == "STOP" else
                 "NEEDS_REOBSERVATION" if len(self.views) > 1 else decision.state)
        reasons = list(dict.fromkeys(self.reasons + list(decision.reasons if decision else ())))
        if self.manual_removal is not None:
            stage = "MANUAL_REMOVAL_RECORDED"
            reasons.append("OPERATOR_REPORTED_REMOVAL")
        return dict(episode_id=self.core.episode_id, target_id=self.target_id, stage=stage, reason_codes=reasons,
                    request_id=decision.request_id if decision and self.manual_removal is None else None,
                    view_history=[dict(view) for view in self.views],
                    manual_removal=dict(self.manual_removal) if self.manual_removal is not None else None,
                    view_guidance="Manually provide a native oblique view showing the fruit, calyx and both sides of the stalk.",
                    v2=decision.payload() if decision else None, **FLAGS)


def episode_metrics(episodes=()):
    """Fixture evidence stays separate from field metrics until independent GT exists."""
    names = ("initial_view_detection_rate", "target_reacquisition_rate", "pedicel_association_precision",
             "wrong_pedicel_rate", "verified_coverage", "observations_per_verified_fruit",
             "seconds_per_verified_fruit", "multiview_success_rate", "safe_refusal_rate")
    return dict(status="NOT_EVALUATED", ground_truth_episodes=0, metrics=dict.fromkeys(names),
                fixture_outcomes=[dict(target_id=item["target_id"], stage=item["stage"],
                                       observations=len(item["view_history"]) - 1,
                                       attempts=(item["v2"] or {}).get("observation_attempts", 0),
                                       elapsed_s=(item["v2"] or {}).get("elapsed_s", 0))
                                  for item in episodes])
