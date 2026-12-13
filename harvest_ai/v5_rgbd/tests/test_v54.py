from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from harvest_ai.v5_rgbd.geometry import Intrinsics, bind_frame, diagnostics
from harvest_ai.v5_rgbd.realtime import LatestSlot, WindowRate


def test_latest_slot_keeps_only_newest_and_discards_pending_on_close():
    slot = LatestSlot()
    assert slot.put(('first', 0)) == 0
    assert slot.put(('second', 0)) == 1
    assert slot.put(('third', 1)) == 2
    assert slot.take() == ('third', 1)
    assert slot.put(('fourth', 1)) == 2
    slot.close()
    assert slot.take() is None
    assert slot.put(('after_close', 2)) is None


def test_rate_tracks_recent_completed_events_only():
    rate = WindowRate()
    assert rate.add(10.) is None
    assert rate.add(10.5) == pytest.approx(2.)
    assert rate.add(10.9) == pytest.approx(2/0.9)
    assert rate.add(13.) is None


def test_latest_capture_only_owner_and_no_publication_across_scene_revision(monkeypatch):
    from harvest_ai.v5_rgbd import capture_worker

    owner = get_ident()
    first_started, continue_first, published = Event(), Event(), Event()
    revision, stop = SimpleNamespace(value=0), SimpleNamespace(value=0)
    messages = []

    class Camera:
        metadata = {}
        index = 0

        def capture(self):
            assert get_ident() == owner
            self.index += 1
            if self.index == 2:
                assert first_started.wait(2)
                revision.value = 1
            if self.index == 4:
                continue_first.set()
                assert published.wait(2)
            return self.index, {}

    def describe(frame, camera, detector, resources, timing, harvest, scene):
        assert get_ident() != owner
        if frame == 1:
            first_started.set()
            assert continue_first.wait(2)
        return dict(frame=frame, revision=scene, metrics=timing)

    def send(message):
        messages.append(message)
        stop.value = 1
        published.set()

    monkeypatch.setattr(capture_worker, 'describe_frame', describe)
    capture_worker.stream_latest(Camera(), None, None, SimpleNamespace(send=send), stop, revision)
    assert len(messages) == 1
    kind, (frame, meta) = messages[0]
    assert kind == 'frame' and frame == meta['frame'] == 3 and meta['revision'] == 1
    assert meta['metrics']['dropped_before_inference'] == 1


def test_latest_rejects_a_binding_fault_and_recovers_on_next_bound_frame(monkeypatch):
    from harvest_ai.v5_rgbd import capture_worker
    from harvest_ai.v5_rgbd.camera import CaptureFault

    delivered = Event()
    revision, stop = SimpleNamespace(value=0), SimpleNamespace(value=0)
    messages = []

    class Camera:
        metadata = {}
        index = 0

        def capture(self):
            self.index += 1
            if self.index == 1:
                raise CaptureFault('GRAB_ERROR', 'TIMESTAMP_MISMATCH', 'bind')
            if self.index == 3:
                assert delivered.wait(2)
            return self.index, {}

    def send(message):
        messages.append(message)
        stop.value = 1
        delivered.set()

    monkeypatch.setattr(capture_worker, 'describe_frame', lambda frame, camera, detector, resources, timing,
                        harvest, scene: {'frame': frame, 'metrics': timing})
    capture_worker.stream_latest(Camera(), None, None, SimpleNamespace(send=send), stop, revision)
    assert len(messages)==1 and messages[0][1][0]==2
    assert messages[0][1][1]['metrics']['binding_rejected']==1


def test_diagnostics_keeps_nonfinite_and_alignment_counts_for_optimized_channels():
    k = Intrinsics(12, 8, 12, 12, 5, 3, .5, 10.)
    y, x = np.mgrid[:8, :12]
    z = np.ones((8,12), dtype=np.float32)
    z[0,1:5] = (np.nan, np.inf, -np.inf, .3)
    xyz = np.stack(((x-5)/12.,(y-3)/12.,np.ones((8,12))), -1).astype(np.float32)
    xyz[0,0,0], xyz[0,4,1], xyz[4,8,2] = np.nan, np.inf, -np.inf
    frame = bind_frame('test', 100, 0, [100]*3, k, np.zeros((8,12,3),np.uint8), z, xyz, unit='m')
    result = diagnostics(frame)
    assert result['xyz_finite_pixel_fraction'] == 93/96
    assert result['depth_nan'] == result['depth_pos_inf'] == result['depth_neg_inf'] == 1
    assert result['depth_finite_out_of_range'] == 1
    assert result['xyz_nan_pixels'] == 1 and result['xyz_inf_pixels'] == 2
    assert result['sampled_aligned'] == result['sampled_comparable'] == 3
    assert result['sampled_valid_depth'] == 5
    assert result['projection_p95_px'] == pytest.approx(0, abs=1e-5)


def test_jpeg_cached_for_exact_frame_and_cleared_on_release(monkeypatch):
    from harvest_ai.v5_rgbd import server

    feed = server.Feed()
    frame = type('Frame', (), {'frame_id':'key'})()
    calls = []
    monkeypatch.setattr(server, 'image_bytes', lambda f,v: calls.append(f) or str(len(calls)).encode())
    assert feed.frame_image(frame, 'rgb.jpg') == feed.frame_image(frame, 'rgb.jpg') == b'1'
    other = type('Frame', (), {'frame_id':'key'})()
    assert feed.frame_image(other, 'rgb.jpg') == b'2'
    feed.release_frames()
    assert feed.frame_image(other, 'rgb.jpg') == b'3'


def test_thinning_matches_known_skeleton_and_preserves_input():
    from harvest_ai.v5_rgbd.harvest import thin

    mask = np.zeros((21,18),bool)
    mask[3:18,7:12] = True
    baseline = np.zeros_like(mask)
    baseline[5:15,9] = True
    assert np.array_equal(thin(mask), baseline)
    assert mask.sum() == 75
