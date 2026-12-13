from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from harvest_ai.v5_rgbd.engine import DIGEST
from harvest_ai.v5_rgbd.camera import CaptureFault, Zed
from harvest_ai.v5_rgbd.geometry import FrameBindingError, Intrinsics, bind_frame
from harvest_ai.v5_rgbd.live_v62 import LiveStudy, local_cloud, require_frame
from harvest_ai.v5_rgbd.server import Feed


class Clock:
    now = 1.

    def __call__(self):
        return self.now


def sample(number, *, session='zed-'+'1'*32, stereo=True, depth_present=True):
    k = Intrinsics(72, 72, 200., 200., 35.5, 35.5, .5, 10.)
    y, x = np.indices((72, 72))
    rgb = np.full((72, 72, 3), number, np.uint8)
    depth = np.full((72, 72), .75 if depth_present else np.nan, np.float32)
    xyz = np.stack(((x-k.cx)*depth/k.fx, (y-k.cy)*depth/k.fy, depth), axis=-1).astype(np.float32)
    stamp = number * 1000
    frame = bind_frame(f'{session}-{number:06}', stamp, 0, [stamp]*3, k, rgb, depth, xyz, unit='m',
                       right_rgb=rgb+1 if stereo else None, right_timestamp_ns=stamp if stereo else None)
    meta = dict(frame_id=frame.frame_id, timestamp_ns=str(stamp), mat_timestamps_ns=[str(stamp)]*3,
                captured_utc='2026-12-07T00:00:01Z',
                camera=dict(session_id=session, intrinsics=asdict(k), stereo_calibration={'fixture': True}),
                predictions=[dict(prediction_id=f'{frame.frame_id}-{i}', class_name='l_fully_ripened',
                                  bbox_xyxy=box, confidence=.92, surface=dict(frame_id=frame.frame_id))
                             for i, box in enumerate(([18, 33, 39, 58], [49, 33, 68, 58]), 1)],
                detector=dict(sha256=DIGEST))
    if stereo:
        meta['right_timestamp_ns'] = str(stamp)
    return frame, meta


def prediction_masks(key, rgb, region):
    l, t, r, b = region
    shapes = {'fruit': (19, 34, 37, 56), 'calyx': (23, 29, 35, 34), 'pedicel': (27, 11, 29, 29)}
    names = {part: {} for part in shapes}
    scores = {}
    for kind, (x, y, right, bottom) in shapes.items():
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.rectangle(mask, (x,y), (right,bottom), 1, -1)
        clipped = np.zeros_like(mask)
        clipped[t:b, l:r] = mask[t:b, l:r]
        names[kind][kind+'-1'] = clipped
        scores[kind+'-1'] = .8
    return names, scores


def call(study, clock, action, *, pair=None, lease='tab-a', source='ZED2_LIVE', generation=0, **kw):
    payload = dict(action=action, scene='SCREEN_RGB_TEST', **kw)
    if pair:
        frame, meta = pair
        payload.setdefault('frame_id', frame.frame_id)
    result = study.action(lease, generation, payload, source,
                          lambda _: (*pair, clock.now), lambda: None)
    assert result['PROTOCOL_PENDING'] and not result['READY_FOR_CUT'] and not result['execution_authorized']
    return result


def select(pair, index=0):
    return pair[1]['predictions'][index]['prediction_id']


def test_locked_fruit_and_stereo_artifacts_persist_for_all_views(tmp_path):
    clock = Clock()
    study = LiveStudy('cpu', root=tmp_path, predict_masks=prediction_masks, clock=clock)
    assert len(call(study, clock, 'enable')['pilot_slots']) == 28
    pair = sample(1)
    with pytest.raises(PermissionError, match='Another'):
        call(study, clock, 'enable', lease='tab-b')
    initial = call(study, clock, 'lock', pair=pair, prediction_id=select(pair), mode='compare_a')
    assert list(initial['report']['models']) == ['a_roi', 'a_full']
    for model in initial['report']['models'].values():
        assert model['cloud']['status'] == 'SCREEN_RGB_TEST'
        assert model['fusion']['binding']['target_id'] == select(pair)
    view_dir = Path(initial['directory']) / pair[0].frame_id
    assert set(p.name for p in view_dir.iterdir()) == {
        'left.png', 'right.png', 'depth_m.npy', 'xyz_m.npy', 'masks.npz', 'observation.json'}
    with np.load(view_dir / 'masks.npz', allow_pickle=False) as masks:
        assert len(masks.files) == 6
        assert all(masks[key].shape == (72, 72) for key in masks)
    other = sample(2)
    with pytest.raises(ValueError, match='Release'):
        call(study, clock, 'lock', pair=other, prediction_id=select(other, 1))
    request = call(study, clock, 'request')['episode']
    with pytest.raises(ValueError, match='newer'):
        call(study, clock, 'observe', pair=pair, request_id=request['request_id'], view_kind='NATIVE_NEW_VIEW')
    clock.now += 1
    outcome = call(study, clock, 'observe', pair=other, prediction_id=select(other, 1),
                   request_id=request['request_id'], identity='DIFFERENT', view_kind='NATIVE_NEW_VIEW')
    assert outcome['episode']['target_id'] == select(pair)
    assert outcome['episode']['stage'] == 'NEEDS_REOBSERVATION'
    assert outcome['episode']['view_history'][-1]['status'] == 'REFUSED'
    next_view = sample(3)
    clock.now += 1
    accepted = call(study, clock, 'observe', pair=next_view, prediction_id=select(next_view), identity='REVIEWED_SAME_FRUIT',
                    reviewer='Test operator', note='Distinct cluster and fruit shape', ripe=True,
                    request_id=outcome['episode']['request_id'], view_kind='NATIVE_NEW_VIEW')
    assert accepted['episode']['view_history'][-1]['status'] == 'REVIEWED_REACQUISITION'
    assert accepted['episode']['target_id'] == select(pair)
    assert accepted['episode']['view_history'][-1]['research']['checkpoint_id'] == 'a_roi'
    call(study, clock, 'save')
    record = json.loads((Path(initial['directory']) / next_view[0].frame_id / 'observation.json').read_bytes())
    assert record['episode']['view_history'][-1]['reviewer'] == 'Test operator'
    assert record['right_timestamp_ns'] == record['timestamp_ns']


def test_timeout_retains_target_and_session_change_revokes_lease(tmp_path):
    clock = Clock()
    study = LiveStudy('cpu', root=tmp_path, predict_masks=prediction_masks, clock=clock)
    call(study, clock, 'enable')
    pair = sample(1)
    anchor = call(study, clock, 'lock', pair=pair, prediction_id=select(pair))
    call(study, clock, 'request')
    clock.now += 10
    state = call(study, clock, 'poll')['episode']
    assert state['stage'] == 'STOP'
    assert state['target_id'] == select(pair)
    assert 'CAPTURE_TIMEOUT' in state['reason_codes']
    with pytest.raises(PermissionError):
        call(study, clock, 'request', generation=1)
    assert call(study, clock, 'enable', generation=1)['episode'] is None
    assert Path(anchor['directory']).is_dir()


def test_missing_right_and_depth_have_distinct_behavior(tmp_path):
    frame, meta = sample(1, stereo=False)
    with pytest.raises(ValueError, match='right RGB'):
        require_frame(frame, meta, True)
    require_frame(frame, meta, False)
    with pytest.raises(FrameBindingError, match='exact timestamps'):
        bind_frame(frame.frame_id, 2, 0, (2, 2, 2), frame.k, frame.rgb, frame.depth, frame.xyz, unit='m',
                   right_rgb=frame.rgb, right_timestamp_ns=1)
    missing, _ = sample(2, depth_present=False)
    not_measured = local_cloud(missing, (0, 0, 72, 72), None, 'REAL_FRUIT_OPERATOR_DECLARED')
    assert not_measured == dict(status='DEPTH_UNAVAILABLE', points=[], skeleton=[])
    assert local_cloud(frame, (0, 0, 72, 72), None, 'SCREEN_RGB_TEST')['status'] == 'SCREEN_RGB_TEST'


def test_feed_stop_invalidates_held_v62_frames(tmp_path):
    feed = Feed()
    feed.v62 = LiveStudy('cpu', root=tmp_path, predict_masks=prediction_masks)
    frame, meta = sample(1)
    feed.put(frame, meta)
    feed.lookup(frame.frame_id, hold=True)
    feed.v62_action('tab', {'action':'enable'}, lambda: None)
    assert feed.status()['v62_stereo_ready']
    feed.release_frames()
    with pytest.raises(PermissionError):
        feed.v62_action('tab', {'action':'preview', 'frame_id':frame.frame_id}, lambda: None)
    assert feed.status()['latest'] is None


def test_adaptive_mode_retains_target_frame_and_camera_contract(tmp_path):
    clock = Clock()
    study = LiveStudy('cpu', root=tmp_path, predict_masks=prediction_masks, clock=clock)
    call(study, clock, 'enable')
    pair = sample(1)
    answer = call(study, clock, 'lock', pair=pair, prediction_id=select(pair), mode='adaptive_full')
    report = answer['report']
    assert report['frame_id'] == pair[0].frame_id
    assert report['locked_target_id'] == answer['episode']['target_id'] == select(pair)
    assert report['adaptive_v63']['input_kind'] == 'DIGITAL_CROP_SOURCE_PIXELS'
    assert all(model['fusion']['binding']['frame_id'] == report['frame_id'] for model in report['models'].values())
    assert not report['adaptive_v63']['READY_FOR_CUT']


@pytest.mark.parametrize('right_stamp', [900, 901])
def test_camera_stereo_uses_one_grab_and_discards_wrong_right_timestamp(right_stamp):
    frame, _ = sample(1)
    events = []

    def mat(array, stamp=900):
        return SimpleNamespace(get_data=lambda: array, timestamp=SimpleNamespace(get_nanoseconds=lambda: stamp))

    def retrieve(_, view, memory):
        events.append(view)
        return 0

    camera = object.__new__(Zed)
    camera.sl = SimpleNamespace(
        ERROR_CODE=SimpleNamespace(SUCCESS=0), TIME_REFERENCE=SimpleNamespace(IMAGE='IMAGE'),
        VIEW=SimpleNamespace(LEFT='LEFT', RIGHT='RIGHT'), MEASURE=SimpleNamespace(DEPTH='DEPTH', XYZ='XYZ'),
        MEM=SimpleNamespace(CPU='CPU'))
    camera.camera = SimpleNamespace(
        grab=lambda _: events.append('grab') or 0,
        get_timestamp=lambda _: SimpleNamespace(get_nanoseconds=lambda: 900),
        retrieve_image=retrieve, retrieve_measure=retrieve, get_current_fps=lambda: 30)
    camera.runtime = object()
    camera.runtime_read_pending = False
    camera.capture_stereo = True
    camera.session_id = 'zed-'+'1'*32
    camera.previous_ns = camera.index = 0
    camera.k = frame.k
    camera.image = mat(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGRA))
    camera.right = mat(cv2.cvtColor(frame.right_rgb, cv2.COLOR_RGB2BGRA), right_stamp)
    camera.depth, camera.xyz = mat(frame.depth), mat(frame.xyz)
    if right_stamp == 900:
        captured, timing = camera.capture()
        assert captured.right_timestamp_ns == captured.timestamp_ns == 900
        assert np.array_equal(captured.right_rgb, frame.right_rgb)
        assert 'right_retrieve_ms' in timing
    else:
        with pytest.raises(CaptureFault) as error:
            camera.capture()
        assert error.value.phase == 'bind'
        assert camera.index == 0 and camera.previous_ns == 0
    assert events == ['grab', 'LEFT', 'DEPTH', 'XYZ', 'RIGHT']
