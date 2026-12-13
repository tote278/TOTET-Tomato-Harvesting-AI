"""Operator-owned target review using the V2 offline evidence contract."""

from hashlib import sha256
import json
from time import monotonic
from uuid import uuid4

from harvest_ai.v2.active_vision import (
    ActiveVisionEpisode, AssociationEvidence, EvidenceRef, IdentityEvidence, Observation, parse_utc,
)
from . import FLAGS
from .harvest import RIPE, inside
from .engine import sha256 as file_digest
from .samples import RUNTIME, publish, safe_directory, save_sample, write_json


def prediction(metadata, prediction_id):
    if metadata['harvest']['frame_id'] != metadata['frame_id']:
        raise ValueError('Harvest metadata belongs to a different frame')
    row = next((p for p in metadata['harvest']['fruits'] if p['prediction_id'] == prediction_id), None)
    if row is None:
        raise ValueError('Select a prediction in the current frame')
    return row


class TargetReview:
    """Use V4's fruit-first ordering and pending association semantics with V2 replay."""
    def __init__(self, *, clk=monotonic):
        self.clk = clk
        self.core = self.decision = None
        self.state, self.reason = 'IDLE', None
        self.log = []

    def status(self):
        if self.core is None:
            return dict(state='IDLE', cut_xyz_m=None, physical_identity_verified=False, **FLAGS)
        self._expire()
        return dict(state=self.state, reason=self.reason, episode_id=self.core.episode_id,
                    anchor_prediction_id=self.anchor_prediction, last_prediction_id=self.last_prediction,
                    anchor_frame_id=self.anchor_frame, last_frame_id=self.last_frame,
                    manual_observations=list(self.log), live_track_hint=self.track_hint,
                    core=self.decision.payload(), cut_xyz_m=None, physical_identity_verified=False, **FLAGS)

    def _expire(self):
        if self.state in ('STOP', 'REMOVED'):
            return
        if self.clk()-self.last_action >= 10 or self.clk()-self.started >= 60:
            self.stop('OPERATOR_OBSERVATION_TIMEOUT')

    def _record(self, frame, metadata, fruit, note, *, initial=False):
        absolute = parse_utc(metadata['captured_utc'])
        self.replay_time = (absolute-self.reference_utc).total_seconds()
        pixels_sha = sha256(frame.rgb).hexdigest()
        record = dict(event_id='obs-'+uuid4().hex, frame_id=frame.frame_id,
                      frame_timestamp_ns=str(frame.timestamp_ns), prediction_id=fruit['prediction_id'],
                      source_rgb_pixels_sha256=pixels_sha, note=note,
                      maturity_proposal=fruit['class_name'], observed_branch_ids=[b['branch_id'] for b in fruit['branches']],
                      identity='INITIAL_OPERATOR_SELECTION' if initial else 'OPERATOR_ATTESTED_SAME_FRUIT',
                      association='UNVERIFIED', cut_xyz_m=None, **FLAGS)
        digest = sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        ref = EvidenceRef(record['event_id'], digest, self.core.episode_id, self.core.selected_fruit_entity_id,
                          frame.frame_id, pixels_sha)
        observation = Observation(
            'OFFLINE_METADATA_REPLAY', self.core.episode_id, self.core.selected_fruit_entity_id,
            frame.frame_id, frame.frame_id, metadata['captured_utc'], pixels_sha,
            IdentityEvidence('VERIFIED', 'REVIEWED_IDENTITY', ref),
            AssociationEvidence('UNKNOWN', self.core.selected_fruit_entity_id, None, None, None),
            f"zed-{metadata['camera']['serial_number']}", self.session, 'left_rectified')
        self.decision = self.core.observe(self.decision.request_id, observation)
        self.log.append(dict(record, core_decision=self.decision.payload()))
        self.last_frame, self.last_ns = frame.frame_id, frame.timestamp_ns
        self.last_prediction, self.track_hint = fruit['prediction_id'], fruit['track']['id']
        self.last_action = self.clk()
        if self.decision.state == 'STOP':
            self.state, self.reason = 'STOP', self.decision.reasons[0]
        elif self.decision.state == 'BLOCKED_DATA_OR_CALIBRATION':
            self.state, self.reason = 'STOP', self.decision.reasons[0]
        else:
            self.state, self.reason = 'AWAITING_MANUAL_CONFIRMATION', 'CHECK_SAME_FRUIT_AND_MATURITY'

    def lock(self, frame, metadata, prediction_id):
        if self.core is not None:
            self._expire()
        if frame.frame_id != metadata['frame_id']:
            raise ValueError('Frame khóa không khớp')
        if self.core and self.state not in ('STOP', 'REMOVED'):
            raise ValueError('Dừng mục tiêu hiện tại trước khi chọn quả khác')
        fruit = prediction(metadata, prediction_id)
        if fruit['class_name'] != RIPE:
            raise ValueError('Chọn một hộp Laboro chín hoàn toàn')
        self.anchor_frame, self.anchor_prediction = frame.frame_id, prediction_id
        self.session = metadata['camera']['session_id']
        self.started = self.clk()
        self.replay_time = 0.
        self.reference_utc = parse_utc(metadata['captured_utc'])
        self.log = []
        self.core = ActiveVisionEpisode('fruit-review-'+uuid4().hex, reference_utc=metadata['captured_utc'],
                                        clock=lambda: self.replay_time, data_kind='OFFLINE_METADATA_REPLAY')
        self.decision = self.core.begin()
        self._record(frame, metadata, fruit, '', initial=True)
        return self.status()

    def watch(self, frame, metadata):
        if self.core is None or self.state in ('STOP', 'REMOVED'):
            return
        self._expire()
        if self.state == 'STOP':
            return
        if metadata['camera']['session_id'] != self.session:
            self.stop('CAMERA_SESSION_CHANGED')
            return
        hints = [f for f in metadata['harvest']['fruits'] if f['track']['id'] == self.track_hint]
        if frame.timestamp_ns > self.last_ns and (len(hints) != 1 or hints[0]['track']['match_status'] != 'matched'
                                                  or hints[0]['class_name'] != RIPE):
            self.reason = 'TARGET_LOST_OR_UNCERTAIN_MANUAL_CONFIRMATION'

    def confirm(self, frame, metadata, prediction_id, episode_id, note, same_fruit, visually_ripe):
        self._require_episode(episode_id, active=True)
        if (same_fruit is not True or visually_ripe is not True or not isinstance(note, str)
                or not 3 <= len(note.strip()) <= 400):
            raise ValueError('Xác nhận cùng quả, kiểm tra lại độ chín và ghi bằng chứng quan sát')
        if (frame.frame_id != metadata['frame_id'] or metadata['camera']['session_id'] != self.session
                or frame.timestamp_ns <= self.last_ns):
            raise ValueError('Yêu cầu frame mới thuộc cùng phiên camera')
        fruit = prediction(metadata, prediction_id)
        if fruit['class_name'] != RIPE:
            return self.stop('MATURITY_RECHECK_FAILED')
        self._record(frame, metadata, fruit, note.strip())
        return self.status()

    def _require_episode(self, episode_id, *, active=False):
        if self.core is None or episode_id != self.core.episode_id:
            raise ValueError('Episode đã đổi')
        self._expire()
        if active and self.state in ('STOP', 'REMOVED'):
            raise ValueError('Episode đã đóng')

    def stop(self, reason):
        if self.core is not None and self.state not in ('STOP', 'REMOVED'):
            self.state, self.reason = 'STOP', reason
            if self.decision.state != 'STOP':
                self.decision = self.core.observe(self.decision.request_id, None)
        return self.status()

    def remove(self, episode_id, stated_removed):
        self._require_episode(episode_id)
        if stated_removed is not True or self.state == 'REMOVED':
            raise ValueError('Cần xác nhận đã lấy quả đã khóa bằng tay')
        self.stop('OPERATOR_REPORTED_MANUAL_REMOVAL')
        self.state, self.reason = 'REMOVED', 'OPERATOR_REPORTED_MANUAL_REMOVAL'
        return self.status()

    def export(self, frame, metadata, payload, *, root=RUNTIME/'harvest_reviews', data_kind='ZED2_LIVE'):
        self._require_episode(payload.get('episode_id'))
        if frame.frame_id != self.last_frame or self.state == 'REMOVED':
            raise ValueError('Chọn lại frame đã quan sát của episode này')
        fruit = prediction(metadata, self.last_prediction)
        association = payload.get('association')
        branch_id = payload.get('branch_id')
        mark = payload.get('mark_uv')
        note = payload.get('note', '')
        if association not in ('UNKNOWN', 'OBSERVED_CONTINUOUS', 'NOT_VISIBLE', 'AMBIGUOUS'):
            raise ValueError('Chọn nhận xét quan hệ')
        ids = {b['branch_id'] for b in fruit['branches']}
        if ((branch_id is not None and branch_id not in ids)
                or (association == 'OBSERVED_CONTINUOUS' and branch_id is None)):
            raise ValueError('Chọn nhánh quan sát trong đúng frame')
        if mark is not None and (not isinstance(mark, list) or len(mark) != 2
                                 or any(type(v) is not int for v in mark)
                                 or fruit['roi_xyxy'] is None or not inside(mark, fruit['roi_xyxy'])):
            raise ValueError('Điểm nghiên cứu cần nằm trong ROI nguồn')
        if not isinstance(note, str) or len(note) > 400:
            raise ValueError('Ghi chú vượt giới hạn')
        target, stage = safe_directory(root, 'review-'+uuid4().hex)
        sample = save_sample(frame, metadata, point_cloud=True, root=stage/'samples', data_kind=data_kind)
        manifest = sample/'manifest.json'
        value = dict(schema='totet.v5.harvest_review_v1', frame_id=frame.frame_id, prediction_id=self.last_prediction,
                     branch_id=branch_id, research_mark_uv=mark, operator_observation=association, note=note,
                     review=self.status(), association_status='PROTOCOL_PENDING_UNVERIFIED',
                     sample=manifest.relative_to(stage).as_posix(), sample_sha256=file_digest(manifest),
                     cut_xyz_m=None, **FLAGS)
        write_json(stage/'review.json', value)
        return publish(stage, target)
