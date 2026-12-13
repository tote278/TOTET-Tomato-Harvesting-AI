"""Offline-only Active Vision contract. Bound records are not proof of physical truth.

No geometry generation, nearest-box identity, camera/controller imports or actuation.
Each request reserves an owned attempt before capture. Terminal outputs are absorbing.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Callable
from uuid import uuid4

STATES = frozenset({'REQUEST_NEW_OBSERVATION', 'BLOCKED_DATA_OR_CALIBRATION', 'STOP', 'OFFLINE_CANDIDATE_FOR_REVIEW'})
DATA_KINDS = frozenset({'SYNTHETIC_TEST', 'OFFLINE_METADATA_REPLAY'})


def _id(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}', value))


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[a-f0-9]{64}', value))


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def parse_utc(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z', value):
        raise ValueError('UTC timestamp with seconds and Z required')
    return datetime.fromisoformat(value[:-1] + '+00:00')


@dataclass(frozen=True)
class EvidenceRef:
    reference_id: str
    artifact_sha256: str
    episode_id: str
    fruit_id: str
    frame_id: str
    source_sha256: str


@dataclass(frozen=True)
class IdentityEvidence:
    status: str
    method: str
    reference: EvidenceRef | None


@dataclass(frozen=True)
class AssociationEvidence:
    status: str
    fruit_id: str | None
    pedicel_id: str | None
    part_type: str | None
    reference: EvidenceRef | None


@dataclass(frozen=True)
class CalibrationBinding:
    calibration_id: str
    artifact_sha256: str
    camera_id: str
    stream_profile_id: str
    coordinate_frame: str
    valid_from_utc: str
    valid_until_utc: str


@dataclass(frozen=True)
class ObservationEnvelope:
    envelope_id: str
    artifact_sha256: str
    camera_id: str
    calibration_id: str
    min_distance_m: float
    max_distance_m: float


@dataclass(frozen=True)
class Observation:
    data_kind: str
    episode_id: str
    fruit_id: str | None
    frame_id: str
    view_id: str
    captured_utc: str
    source_sha256: str
    identity: IdentityEvidence
    association: AssociationEvidence
    camera_id: str
    stream_profile_id: str
    coordinate_frame: str
    uses_3d: bool = False
    depth_status: str = 'UNKNOWN'
    calibration_id: str | None = None
    calibration_sha256: str | None = None
    geometry_ref: EvidenceRef | None = None
    scene_motion: str = 'UNKNOWN'
    scene_motion_ref: EvidenceRef | None = None
    workspace_status: str = 'UNKNOWN'
    workspace_ref: EvidenceRef | None = None
    collision_status: str = 'UNKNOWN'
    collision_ref: EvidenceRef | None = None
    reachability_status: str = 'UNKNOWN'
    reachability_ref: EvidenceRef | None = None
    measured_distance_m: float | None = None


@dataclass(frozen=True)
class Decision:
    state: str
    reasons: tuple[str, ...]
    episode_id: str
    selected_fruit_entity_id: str
    data_kind: str
    observation_attempts: int
    transitions: int
    elapsed_s: float
    request_id: str | None
    frame_id: str | None
    source_sha256: str | None
    motion_command_issued: bool = field(default=False, init=False)
    execution_authorized: bool = field(default=False, init=False)
    proposed_pose: None = field(default=None, init=False)
    READY_FOR_CUT: bool = field(default=False, init=False)
    evidence_truth: str = field(default='BOUND_CALLER_RECORDS_NOT_INDEPENDENT_PHYSICAL_VERIFICATION', init=False)

    def payload(self):
        return asdict(self)


class ActiveVisionEpisode:
    """Single-owner offline episode; create another instance to select another fruit.

    Calibration/envelope entries are pinned offline inputs, not approvals generated
    by this module. No method resets IDs, budgets, deadline or prior history.
    """
    def __init__(self, selected_fruit_entity_id: str, *, reference_utc: str,
                 clock: Callable[[], float] = time.monotonic, calibration_bindings=(),
                 envelope: ObservationEnvelope | None = None, data_kind: str):
        if not _id(selected_fruit_entity_id) or data_kind not in DATA_KINDS:
            raise ValueError('Explicit fruit ID and offline data kind required')
        self._reference_utc = parse_utc(reference_utc)
        self._clock = clock; initial = clock()
        if not _number(initial): raise ValueError('Finite monotonic clock required')
        self._started_at = self._now = float(initial)
        self._episode_id = str(uuid4()); self._fruit_id = selected_fruit_entity_id; self._data_kind = data_kind
        self._calibrations = {}
        for binding in calibration_bindings:
            if not isinstance(binding, CalibrationBinding) or not all(_id(getattr(binding, k)) for k in
                ('calibration_id','camera_id','stream_profile_id','coordinate_frame')) or not _sha(binding.artifact_sha256):
                raise ValueError('Invalid calibration binding')
            if binding.calibration_id in self._calibrations or parse_utc(binding.valid_until_utc) < parse_utc(binding.valid_from_utc):
                raise ValueError('Duplicate calibration ID or invalid validity interval')
            self._calibrations[binding.calibration_id] = binding
        if envelope is not None and (not isinstance(envelope, ObservationEnvelope) or
            not all(_id(getattr(envelope,k)) for k in ('envelope_id','camera_id','calibration_id')) or
            not _sha(envelope.artifact_sha256) or not _number(envelope.min_distance_m) or not _number(envelope.max_distance_m) or
            not 0 < envelope.min_distance_m < envelope.max_distance_m):
            raise ValueError('Invalid observation envelope')
        self._envelope = envelope
        self._attempts = self._transitions = 0
        self._pending = None; self._request_started = None; self._begun = False; self._terminal = False
        self._history = []; self._seen_frames = set(); self._seen_views = set(); self._seen_sources = set()
        self._last_capture = None; self._frame_id = self._source_sha = None

    @property
    def episode_id(self): return self._episode_id

    @property
    def selected_fruit_entity_id(self): return self._fruit_id

    @property
    def history(self): return tuple(self._history)

    def _emit(self, state, *reasons):
        assert state in STATES
        if state in ('STOP','OFFLINE_CANDIDATE_FOR_REVIEW'):
            self._terminal = True; self._pending = None
        decision = Decision(state, tuple(reasons), self._episode_id, self._fruit_id, self._data_kind,
            self._attempts, self._transitions, self._now-self._started_at, self._pending, self._frame_id, self._source_sha)
        self._history.append(decision)
        return decision

    def _enter(self):
        if self._terminal: return self._history[-1]
        self._transitions += 1
        try: now = self._clock()
        except Exception: return self._emit('STOP','CLOCK_INVALID')
        if not _number(now) or now < self._now: return self._emit('STOP','CLOCK_INVALID')
        self._now = float(now)
        if self._now-self._started_at >= 60: return self._emit('STOP','EPISODE_DEADLINE')
        if self._pending is not None and self._now-self._request_started >= 10: return self._emit('STOP','CAPTURE_TIMEOUT')
        if self._transitions >= 32: return self._emit('STOP','TRANSITION_BUDGET_EXHAUSTED')
        return None

    def _reserve(self, reason):
        if self._attempts >= 4: return self._emit('STOP','OBSERVATION_BUDGET_EXHAUSTED',reason)
        self._attempts += 1; self._pending = str(uuid4()); self._request_started = self._now
        self._frame_id = self._source_sha = None
        return self._emit('REQUEST_NEW_OBSERVATION',reason)

    def _blocked(self, *reasons):
        if self._attempts >= 4: return self._emit('STOP','OBSERVATION_BUDGET_EXHAUSTED',*reasons)
        return self._emit('BLOCKED_DATA_OR_CALIBRATION',*reasons)

    def begin(self):
        end = self._enter()
        if end is not None: return end
        if self._begun: return self._emit('STOP','EPISODE_ALREADY_BEGUN')
        self._begun = True
        return self._reserve('INITIAL_OBSERVATION_REQUIRED')

    def request_observation(self):
        end = self._enter()
        if end is not None: return end
        if not self._begun: return self._emit('STOP','EPISODE_NOT_BEGUN')
        if self._pending is not None: return self._emit('REQUEST_NEW_OBSERVATION','EXISTING_REQUEST_STILL_WAITING')
        return self._reserve('EXPLICIT_REOBSERVATION_REQUIRED')

    def poll(self):
        end = self._enter()
        if end is not None: return end
        if not self._begun: return self._emit('STOP','EPISODE_NOT_BEGUN')
        if self._pending is not None: return self._emit('REQUEST_NEW_OBSERVATION','WAITING_WITHOUT_RENEWING_TIMEOUT')
        return self._blocked('NEW_BOUND_EVIDENCE_REQUIRED')

    def capture_failed(self, request_id: str, reason: str):
        end = self._enter()
        if end is not None: return end
        if self._pending is None or request_id != self._pending: return self._emit('STOP','UNKNOWN_OR_CONSUMED_CAPTURE_REQUEST')
        self._pending = None
        if not isinstance(reason,str) or not reason.strip(): return self._emit('STOP','CAPTURE_FAILURE_REASON_REQUIRED')
        return self._reserve('CAPTURE_FAILED_ATTEMPT_CONSUMED')

    def _bound(self, reference, observation):
        return (isinstance(reference, EvidenceRef) and _id(reference.reference_id) and _sha(reference.artifact_sha256) and
            reference.episode_id == self._episode_id and reference.fruit_id == self._fruit_id and
            reference.frame_id == observation.frame_id and reference.source_sha256 == observation.source_sha256)

    def observe(self, request_id: str, observation: Observation, *, observation_count=None):
        """The optional legacy caller counter is deliberately ignored, never authoritative."""
        end = self._enter()
        if end is not None: return end
        if self._pending is None or request_id != self._pending: return self._emit('STOP','UNKNOWN_OR_CONSUMED_CAPTURE_REQUEST')
        self._pending = None  # reserved attempt consumed even when evidence is rejected
        if not isinstance(observation, Observation): return self._emit('STOP','MALFORMED_OBSERVATION')
        o = observation
        if o.episode_id != self._episode_id or o.data_kind != self._data_kind: return self._emit('STOP','EPISODE_OR_DATA_KIND_MISMATCH')
        if o.fruit_id is None: return self._emit('STOP','TARGET_LOST')
        if o.fruit_id != self._fruit_id: return self._emit('STOP','TARGET_CHANGED')
        if (not isinstance(o.identity, IdentityEvidence) or o.identity.status != 'VERIFIED' or o.identity.method not in
            ('REVIEWED_IDENTITY','CALIBRATED_MULTIVIEW_IDENTITY') or not self._bound(o.identity.reference,o)):
            return self._emit('STOP','TARGET_IDENTITY_NOT_VERIFIED')
        if not isinstance(o.association, AssociationEvidence): return self._emit('STOP','MALFORMED_ASSOCIATION')
        a = o.association
        if a.status == 'AMBIGUOUS': return self._emit('STOP','ASSOCIATION_AMBIGUOUS')
        if a.fruit_id != self._fruit_id: return self._emit('STOP','ASSOCIATION_TARGET_MISMATCH')
        if not all(_id(getattr(o,k)) for k in ('frame_id','view_id','camera_id','stream_profile_id','coordinate_frame')) or not _sha(o.source_sha256):
            return self._blocked('FRAME_OR_SOURCE_BINDING_INVALID')
        self._frame_id = o.frame_id; self._source_sha = o.source_sha256
        duplicate = o.frame_id in self._seen_frames or o.view_id in self._seen_views or o.source_sha256 in self._seen_sources
        self._seen_frames.add(o.frame_id); self._seen_views.add(o.view_id); self._seen_sources.add(o.source_sha256)
        if duplicate: return self._blocked('DUPLICATE_OBSERVATION')
        try: captured = parse_utc(o.captured_utc)
        except (ValueError,TypeError): return self._blocked('TIMESTAMP_INVALID')
        earliest_allowed = self._reference_utc + timedelta(seconds=self._request_started-self._started_at)
        latest_allowed = self._reference_utc + timedelta(seconds=self._now-self._started_at)
        if captured < earliest_allowed or captured > latest_allowed or self._last_capture is not None and captured <= self._last_capture:
            return self._blocked('STALE_OR_FUTURE_TIMESTAMP')
        self._last_capture = captured
        if a.status in ('UNKNOWN','NOT_VISIBLE'): return self._reserve('ASSOCIATION_UNKNOWN_NEEDS_DIFFERENT_VIEW')
        if a.status != 'VERIFIED' or a.part_type != 'individual_pedicel' or not _id(a.pedicel_id) or not self._bound(a.reference,o):
            return self._emit('STOP','INDIVIDUAL_PEDICEL_ASSOCIATION_NOT_VERIFIED')
        if type(o.uses_3d) is not bool or not o.uses_3d: return self._blocked('RGB_ONLY_NO_METRIC_EVIDENCE')
        calibration = self._calibrations.get(o.calibration_id) if isinstance(o.calibration_id,str) else None
        if calibration is None or calibration.artifact_sha256 != o.calibration_sha256 or (
            calibration.camera_id,calibration.stream_profile_id,calibration.coordinate_frame) != (o.camera_id,o.stream_profile_id,o.coordinate_frame):
            return self._blocked('CALIBRATION_MISSING_OR_MISMATCHED')
        if not parse_utc(calibration.valid_from_utc) <= captured <= parse_utc(calibration.valid_until_utc):
            return self._blocked('CALIBRATION_OUTSIDE_VALIDITY')
        if o.depth_status != 'VALID' or not self._bound(o.geometry_ref,o): return self._blocked('DEPTH_OR_GEOMETRY_INVALID')
        if o.scene_motion not in ('STABLE','RESOLVED') or not self._bound(o.scene_motion_ref,o): return self._blocked('SCENE_MOTION_UNRESOLVED')
        for kind in ('workspace','collision','reachability'):
            if getattr(o,kind+'_status') != 'VERIFIED' or not self._bound(getattr(o,kind+'_ref'),o):
                return self._blocked(kind.upper()+'_EVIDENCE_UNVERIFIED')
        envelope = self._envelope
        if envelope is None or envelope.camera_id != o.camera_id or envelope.calibration_id != o.calibration_id:
            return self._blocked('OBSERVATION_ENVELOPE_MISSING_OR_MISMATCHED')
        if not _number(o.measured_distance_m) or not envelope.min_distance_m <= o.measured_distance_m <= envelope.max_distance_m:
            return self._blocked('DISTANCE_OUTSIDE_BOUND_ENVELOPE')
        return self._emit('OFFLINE_CANDIDATE_FOR_REVIEW','BOUND_OFFLINE_RECORDS_REQUIRE_HUMAN_REVIEW')
