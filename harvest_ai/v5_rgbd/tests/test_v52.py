from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pytest

from harvest_ai.v5_rgbd.harvest import FruitTracks, branch_depth, propose_branches, rank_fruits
from harvest_ai.v5_rgbd.harvest_review import TargetReview
from test_geometry import make_frame


def fruit(id='a', label='l_fully_ripened', confidence=.8, *, branches=None):
    return dict(prediction_id=id, class_name=label, confidence=confidence, bbox_xyxy=[27, 20, 49, 42],
                surface=dict(xyz=[0, 0, 1], valid_fraction=.9),
                track=dict(id='temp-'+id, stable=True, xyz_std_mm=2., match_status='matched'),
                branches=[] if branches is None else branches, occlusion_proxy=.1, reason_codes=[])


def branch(quality):
    return dict(status='PEDICEL_CANDIDATE', contact_visible_proxy=True,
                neighboring_fruit_risk=False, structural_conflict=False,
                depth=dict(valid_fraction=quality, direction_unit_xyz=[1., 0., 0.]))


def test_rank_excludes_nonripe_and_does_not_sort_by_confidence():
    good = fruit('a', confidence=.3, branches=[branch(.99)])
    other = fruit('b', confidence=.99, branches=[branch(.8)])
    green = fruit('c', label='l_green', branches=[branch(1.)])
    green['cnn_control'] = dict(class_name='l_fully_ripened')
    mixed = fruit('d', label='l_half_ripened', branches=[branch(1.)])
    no_route = fruit('e')
    queue = rank_fruits([other, green, no_route, good, mixed])
    assert [p['prediction_id'] for p in queue['research_candidates']] == ['a', 'b']
    assert [p['prediction_id'] for p in queue['needs_reobservation']] == ['e']
    assert [p['prediction_id'] for p in queue['ignored']] == ['c', 'd']
    assert queue['status'] == 'PROVISIONAL'


def test_thin_depth_stops_at_holes_and_rejects_mixed_depth():
    depth = np.ones((60, 80), dtype=np.float32)
    depth[30, 19] = np.nan
    depth[30, 20:26] = 1.4
    frame = make_frame(depth)
    pts = [[x, 30] for x in range(12, 26)]
    result = branch_depth(frame, pts)
    assert result['direction_unit_xyz'] is None
    assert result['samples'][7]['xyz_m'] is None
    assert 'DEPTH_DISCONTINUITY' in result['reason_codes']


@pytest.mark.parametrize('side', ['left', 'bottom'])
def test_route_proposal_has_no_preferred_vertical_direction(side):
    original = make_frame()
    rgb = original.rgb.copy()
    if side == 'left':
        rgb[30:33, 16:30] = [45, 180, 35]
    else:
        rgb[39:53, 36:39] = [45, 180, 35]
    frame = replace(original, rgb=rgb)
    proposal = propose_branches(frame, fruit(), [], [], [])
    assert proposal['branches']
    assert proposal['branches'][0]['attachment_status'] == 'UNVERIFIED'
    assert proposal['branches'][0]['cut_xyz_m'] is None


def test_direction_requires_isolated_background_and_contiguous_plant_depth():
    depth = np.full((60, 80), 1.22, dtype=np.float32)
    depth[29:32, 12:27] = 1.
    plant = depth == 1.
    frame = make_frame(depth)
    pts = [[x, 30] for x in range(12, 27)]
    result = branch_depth(frame, pts, (plant, 0, 0))
    assert result['direction_unit_xyz'] == pytest.approx([1, 0, 0])
    assert result['lateral_background_hits'] == len(pts)


def test_partial_occlusion_does_not_bridge_two_green_components():
    original = make_frame()
    rgb = original.rgb.copy()
    rgb[30:33, 25:30] = [45, 180, 35]
    rgb[30:33, 16:22] = [45, 180, 35]
    frame = replace(original, rgb=rgb)
    assert not propose_branches(frame, fruit(), [], [], [])['branches']


def test_wur_structure_conflict_cannot_be_ranked_as_individual_branch():
    original = make_frame()
    rgb = original.rgb.copy()
    rgb[30:33, 16:30] = [45, 180, 35]
    proposal = propose_branches(replace(original, rgb=rgb), fruit(), [],
                                [dict(class_name='petiole', bbox_xyxy_px=[12, 27, 30, 38])], [])
    found = proposal['branches'][0]
    assert found['status'] == 'ASSOCIATION_UNKNOWN'
    assert found['structural_context'] == ['petiole']
    queue = rank_fruits([dict(fruit(), **proposal)])
    assert not queue['research_candidates']


def snapshot(frame, offset=0, detections=None):
    time = datetime(2026, 12, 3, 9, tzinfo=timezone.utc) + timedelta(seconds=offset)
    return frame, dict(frame_id=frame.frame_id, captured_utc=time.isoformat().replace('+00:00', 'Z'),
                       camera=dict(session_id='test-camera', serial_number=123),
                       harvest=dict(frame_id=frame.frame_id, fruits=[fruit()] if detections is None else detections))


def test_target_lock_never_substitutes_tracking_id_or_automatic_matches():
    first = snapshot(make_frame())
    review = TargetReview(clk=lambda: 0)
    started = review.lock(*first, 'a')
    next_frame = replace(first[0], frame_id='next', timestamp_ns=11, rgb=np.full_like(first[0].rgb, 2))
    unfamiliar = snapshot(next_frame, 1, [fruit('b')])
    review.watch(*unfamiliar)
    assert review.status()['state'] == 'AWAITING_MANUAL_CONFIRMATION'
    assert review.status()['anchor_prediction_id'] == 'a'
    with pytest.raises(ValueError):
        review.confirm(*unfamiliar, 'b', started['episode_id'], '', True, True)
    assert not review.status()['physical_identity_verified']


def test_fresh_manually_bound_observation_keeps_protocol_pending():
    first = snapshot(make_frame())
    review = TargetReview(clk=lambda: 0)
    lock = review.lock(*first, 'a')
    next_frame = replace(first[0], frame_id='next', timestamp_ns=11, rgb=np.ones_like(first[0].rgb))
    new = snapshot(next_frame, 1, [fruit('b')])
    result = review.confirm(*new, 'b', lock['episode_id'], 'Quan sát bằng tay từ cùng chùm', True, True)
    assert result['last_prediction_id'] == 'b'
    assert result['anchor_prediction_id'] == 'a'
    assert result['core']['observation_attempts'] == 3
    assert result['cut_xyz_m'] is None
    assert not result['execution_authorized']
    assert result['PROTOCOL_PENDING']


def test_review_rejects_second_lock_stale_frame_and_unconfirmed_removal():
    frame, meta = snapshot(make_frame())
    review = TargetReview(clk=lambda: 0)
    locked = review.lock(frame, meta, 'a')
    with pytest.raises(ValueError):
        review.lock(frame, meta, 'a')
    with pytest.raises(ValueError):
        review.confirm(frame, meta, 'a', locked['episode_id'], 'same fruit observed', True, True)
    with pytest.raises(ValueError):
        review.remove(locked['episode_id'], False)
    removed = review.remove(locked['episode_id'], True)
    assert removed['state'] == 'REMOVED' and removed['reason'] == 'OPERATOR_REPORTED_MANUAL_REMOVAL'


def test_scene_refresh_drops_inflight_old_revision(tmp_path):
    from harvest_ai.v5_rgbd.server import Feed

    frame, meta = snapshot(make_frame())
    meta['harvest']['revision'] = 0
    feed = Feed(enable_harvest=True, event_root=tmp_path/'events')
    feed.put(frame, meta)
    locked = feed.harvest_action(dict(action='lock', frame_id=frame.frame_id, prediction_id='a'))
    removed = feed.harvest_action(dict(action='remove', frame_id=frame.frame_id,
                                        episode_id=locked['episode_id'], stated_removed=True))
    assert removed['state'] == 'REMOVED'
    assert feed.status()['latest'] is None
    feed.put(frame, meta)
    assert feed.status()['latest'] is None
    later = replace(frame, frame_id='later', timestamp_ns=11)
    _, new_meta = snapshot(later, 1)
    new_meta['harvest']['revision'] = 1
    feed.put(later, new_meta)
    assert feed.status()['latest'] == 'later'


def test_temporal_track_is_temporary_and_requires_clean_xyz():
    tracker = FruitTracks()
    for i in range(3):
        row = fruit(str(i))
        tracker.update([row])
        assert row['track']['physical_identity'] == 'UNVERIFIED'
    assert row['track']['stable'] and row['track']['observations'] == 3
    missing = fruit('missing')
    missing['surface']['xyz'] = None
    tracker.update([missing])
    assert not missing['track']['stable'] and missing['track']['observations'] == 0


def test_review_export_binds_sample_and_never_promotes_manual_mark(tmp_path):
    frame = replace(make_frame(), frame_id='zed-'+'a'*32+'-000001')
    row = fruit()
    row.update(roi_xyxy=[10, 10, 55, 55], branches=[dict(branch(.9), branch_id='branch-1')])
    row['surface']['frame_id'] = frame.frame_id
    _, meta = snapshot(frame, detections=[row])
    meta.update(timestamp_ns=str(frame.timestamp_ns), predictions=[row], detector=None)
    review = TargetReview(clk=lambda: 0)
    locked = review.lock(frame, meta, 'a')
    data = dict(episode_id=locked['episode_id'], mark_uv=[25, 30], branch_id='branch-1',
                association='OBSERVED_CONTINUOUS')
    with pytest.raises(ValueError):
        review.export(frame, meta, dict(data, mark_uv=[70, 30]), root=tmp_path)
    out = review.export(frame, meta, data, root=tmp_path, data_kind='SYNTHETIC_TEST')
    payload = json.loads((out/'review.json').read_bytes())
    assert payload['research_mark_uv'] == [25, 30]
    assert payload['cut_xyz_m'] is None and payload['association_status'] == 'PROTOCOL_PENDING_UNVERIFIED'
    manifest = json.loads((out/payload['sample']).read_bytes())
    assert manifest['data_kind'] == 'SYNTHETIC_TEST' and manifest['frame_id'] == frame.frame_id
