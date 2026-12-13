"""Deterministic lightweight replay tracker. IDs are hypotheses, never re-identification proof."""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FruitObservation:
    xyxy: tuple[float, float, float, float]
    ripeness: str
    confidence: float


@dataclass(frozen=True)
class TrackObservation:
    track_id: str
    xyxy: tuple[float, float, float, float]
    ripeness: str
    confidence: float
    stable: bool
    match_status: str


@dataclass
class _Track:
    track_id: str
    box: tuple[float, float, float, float]
    frame: int
    streak: int
    hits: int
    history: deque = field(default_factory=lambda: deque(maxlen=5))


def _validate(observation):
    box = observation.xyxy
    if len(box) != 4 or any(isinstance(v, bool) or not math.isfinite(v) for v in box):
        raise ValueError("detection xyxy must contain four finite numbers")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("detection box must have positive area")
    if not isinstance(observation.ripeness, str) or not 0 < observation.confidence <= 1:
        raise ValueError("ripeness must be a string and confidence in (0, 1]")


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., x2 - x1) * max(0., y2 - y1)
    if not intersection:
        return 0.
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union


class IoUTracker:
    def __init__(self, iou_threshold=.25, min_hits=2, max_missed=2, tie_margin=.05):
        if not 0 < iou_threshold <= 1 or min_hits < 1 or max_missed < 0 or tie_margin < 0:
            raise ValueError("invalid tracker limits")
        self.iou_threshold, self.min_hits = iou_threshold, min_hits
        self.max_missed, self.tie_margin = max_missed, tie_margin
        self.tracks, self.next_id, self.last_frame = {}, 1, None

    def update(self, frame_index: int, detections: list[FruitObservation]) -> list[TrackObservation]:
        if type(frame_index) is not int or (self.last_frame is not None and frame_index <= self.last_frame):
            raise ValueError("frame index must be an increasing integer")
        for detection in detections:
            _validate(detection)
        self.last_frame = frame_index
        self.tracks = {key: track for key, track in self.tracks.items() if frame_index - track.frame <= self.max_missed + 1}
        available = set(self.tracks)
        output = []
        for detection in detections:
            ranked = sorted((( _iou(self.tracks[key].box, detection.xyxy), key) for key in available), reverse=True)
            status = "new"
            if ranked and ranked[0][0] >= self.iou_threshold:
                best, key = ranked[0]
                tied = len(ranked) > 1 and ranked[1][0] >= self.iou_threshold and best - ranked[1][0] <= self.tie_margin
                if not tied:
                    available.remove(key)
                    track = self.tracks[key]
                    consecutive = frame_index - track.frame == 1
                    track.streak = track.streak + 1 if consecutive else 1
                    track.hits += 1
                    track.frame, track.box = frame_index, detection.xyxy
                    track.history.append((detection.ripeness, detection.confidence))
                    status = "matched" if consecutive else "reacquired_after_gap"
                else:
                    status = "ambiguous_iou_tie"
                    self._new_track(frame_index, detection)
                    track = self.tracks[f"fruit-{self.next_id - 1:06d}"]
            else:
                track = self._new_track(frame_index, detection)
            if status == "new":
                track = self.tracks[track]
                track.history.append((detection.ripeness, detection.confidence))
            elif status == "ambiguous_iou_tie":
                track.history.append((detection.ripeness, detection.confidence))
            counts = Counter(label for label, _ in track.history)
            ripeness = sorted(counts.items(), key=lambda row: (-row[1], row[0]))[0][0]
            confidence = sum(score for label, score in track.history if label == ripeness) / counts[ripeness]
            output.append(TrackObservation(track.track_id, detection.xyxy, ripeness, confidence,
                track.streak >= self.min_hits and status == "matched", status))
        return output

    def _new_track(self, frame, detection):
        key = f"fruit-{self.next_id:06d}"
        self.next_id += 1
        self.tracks[key] = _Track(key, detection.xyxy, frame, 1, 1)
        return key
