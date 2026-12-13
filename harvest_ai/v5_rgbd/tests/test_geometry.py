import numpy as np
import pytest

from harvest_ai.v5_rgbd.geometry import (
    Intrinsics, bind_frame, box_in_source, diagnostics, inspect_pixel, surface, viewport_pixel,
)


def make_frame(depth=None, timestamps=(10, 10, 10), previous_ns=0, unit='m'):
    k = Intrinsics(80, 60, 100., 101., 40., 30., .3, 10.)
    if depth is None:
        depth = np.full((60, 80), 1000 if unit == 'mm' else 1, dtype=np.float32)
    y, x = np.indices(depth.shape)
    xyz = np.stack(((x-k.cx)*depth/k.fx, (y-k.cy)*depth/k.fy, depth), axis=-1)
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    return bind_frame('test-0001', 10, previous_ns, timestamps, k, rgb, depth,
                      xyz.astype(np.float32), unit=unit)


def test_binding_and_metric_coordinate_conversion():
    frame = make_frame(unit='mm')
    result = inspect_pixel(frame, 50, 40)
    assert result['frame_id'] == 'test-0001'
    assert result['depth_m'] == pytest.approx(1)
    assert result['xyz'] == pytest.approx([.1, 10/101, 1])


def test_reject_timestamps_and_dimensions():
    with pytest.raises(ValueError, match='timestamp'):
        make_frame(timestamps=(10, 9, 10))
    with pytest.raises(ValueError, match='timestamp'):
        make_frame(previous_ns=10)
    with pytest.raises(ValueError, match='dimensions'):
        make_frame(np.ones((50, 80), np.float32))


def test_unknown_mat_timestamp_is_reported():
    assert make_frame(timestamps=(0, 0, 0)).mat_timestamps_ns == (None, None, None)


def test_bind_copies_raw_buffers_and_rejects_projected_pixel_mismatch():
    source = make_frame()
    depth = source.depth.copy()
    xyz = source.xyz.copy()
    xyz[28, 40, 2] = 0.
    xyz[30, 40, 0] = .1
    frame = bind_frame('test-new', 11, 10, (11, 11, 11), source.k, source.rgb, depth, xyz, unit='m')
    depth.fill(0)
    xyz.fill(0)
    assert inspect_pixel(frame, 40, 30)['xyz'] is None
    assert inspect_pixel(frame, 41, 30)['depth_m'] == pytest.approx(1)
    assert not frame.depth.flags.writeable
    assert diagnostics(frame)['sampled_unprojectable'] == 1
    assert np.isfinite(diagnostics(frame)['projection_p95_px'])


@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf, 0., .1, 15.])
def test_invalid_depth_returns_null(invalid):
    with np.errstate(invalid='ignore'):
        frame = make_frame(np.full((60, 80), invalid, dtype=np.float32))
    result = inspect_pixel(frame, 30, 30)
    assert result['status'] == 'DEPTH_INVALID'
    assert result['xyz'] is None and result['depth_m'] is None
    assert surface(frame, [20, 20, 60, 45])['xyz'] is None


def test_surface_samples_observed_xyz_and_rejects_competing_layers():
    depth = np.ones((60, 80), dtype=np.float32)
    depth[30, 40] = np.nan
    frame = make_frame(depth)
    result = surface(frame, [20, 10, 60, 50])
    assert result['status'] == 'SURFACE_OBSERVED'
    assert result['xyz'] == inspect_pixel(frame, *result['pixel'])['xyz']
    assert result['pixel'] != [40, 30]
    depth[:, :40] = .6
    frame = make_frame(depth)
    assert surface(frame, [20, 10, 60, 50])['status'] == 'DEPTH_INVALID'


def test_surface_rejects_overlapping_boxes_and_tiny_rois():
    frame = make_frame()
    box = [20, 10, 60, 50]
    assert surface(frame, box, [box])['xyz'] is None
    assert surface(frame, [1, 1, 3, 3])['xyz'] is None


def test_source_box_keeps_native_non_square_coordinates_and_clips():
    assert box_in_source([-4, 11.2, 1200.9, 1016], (720, 1280), (720, 1280)) == [0, 11.2, 1200.9, 720]
    with pytest.raises(ValueError):
        box_in_source([1, 2, 3, 4], (640, 640), (720, 1280))


def test_viewport_mapping_half_open_edges_and_offsets():
    assert viewport_pixel(150, 75, 50, 25, 200, 100, 1280, 720) == (640, 360)
    assert viewport_pixel(250, 125, 50, 25, 200, 100, 1280, 720) is None
    assert viewport_pixel(49.9, 25, 50, 25, 200, 100, 1280, 720) is None
