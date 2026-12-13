from dataclasses import replace
from http.client import HTTPConnection
import json
from threading import Thread

import numpy as np
import pytest

from harvest_ai.v5_rgbd.camera import CaptureFault, classify_sdk_error
from harvest_ai.v5_rgbd.geometry import surface
from harvest_ai.v5_rgbd.measurement import Series, export_measurement, measurement_config, observation
from harvest_ai.v5_rgbd.server import Feed, make_server

from test_geometry import make_frame


def test_depth_rejection_identifies_layers_and_counts_invalids():
    depth = np.ones((60, 80), dtype=np.float32)
    depth[:, 40:] = 1.24
    depth[30, 40:44] = [np.nan, np.inf, -np.inf, .1]
    with np.errstate(invalid='ignore'):
        result = surface(make_frame(depth), [20, 10, 60, 50])
    assert result['xyz'] is None
    assert result['depth_clusters']['count'] == 2
    assert result['invalid_depth'] == {'nan': 1, 'pos_inf': 1, 'neg_inf': 1, 'out_of_range': 1}
    assert result['reason_codes']
    assert result['sampling_roi']['radii_px'] == pytest.approx([16.8, 16.8])


@pytest.mark.parametrize('roi', [[80, 0], [-1, 2, 3, 4], [4, 4, 3, 5], [True, 0], [2.5, 2]])
def test_manual_selection_requires_native_integer_pixels(roi):
    with pytest.raises(ValueError):
        measurement_config(make_frame(), dict(target='reference', selection=roi, frames=3,
                                             reference_z_mm=1000, uncertainty_mm=2))


def test_reference_requires_measured_value_and_reports_axial_vs_range():
    frame = make_frame(unit='mm')
    with pytest.raises(ValueError):
        measurement_config(frame, dict(target='reference', selection=[60, 30], frames=3,
                                       reference_z_mm=None, uncertainty_mm=2))
    config = measurement_config(frame, dict(target='reference', selection=[60, 30], frames=3,
                                            reference_z_mm=990, uncertainty_mm=2))
    result = observation(frame, {'predictions': []}, config)
    assert result['xyz_mm'] == pytest.approx([200, 0, 1000])
    assert result['range_mm'] == pytest.approx(np.hypot(200, 1000))
    assert result['absolute_error_mm'] == pytest.approx(10)


def test_manual_roi_mixed_depth_abstains():
    depth = np.ones((60, 80), dtype=np.float32)
    depth[:, 40:] = 1.25
    frame = make_frame(depth)
    config = measurement_config(frame, dict(target='reference', selection=[20, 20, 60, 40], frames=2,
                                            reference_z_mm=1000, uncertainty_mm=1))
    observed = observation(frame, {'predictions': []}, config)
    assert observed['xyz_mm'] is None and observed['depth_clusters']['count'] == 2


def test_manual_plane_returns_observed_pixel_near_roi_center():
    frame = make_frame()
    config = measurement_config(frame, dict(target='reference', selection=[20, 20, 60, 40], frames=2,
                                            reference_z_mm=1000, uncertainty_mm=1))
    observed = observation(frame, {'predictions': []}, config)
    assert observed['pixel'] == [39, 29]
    assert observed['depth_clusters']['count'] == 1


def test_series_ignores_old_and_duplicate_timestamps_and_stops_on_camera_session_change():
    frame = make_frame()
    data = dict(camera=dict(session_id='session-a'), predictions=[])
    config = measurement_config(frame, dict(target='reference', selection=[40, 30], frames=3,
                                            reference_z_mm=1000, uncertainty_mm=2))
    series = Series(config, frame, data, now=0)
    series.consume(frame, data)
    new = replace(frame, frame_id='second', timestamp_ns=11)
    series.consume(new, data)
    series.consume(replace(new, frame_id='duplicate'), data)
    series.consume(replace(new, timestamp_ns=12), dict(data, camera=dict(session_id='session-b')))
    report = series.result()
    assert report['state'] == 'INTERRUPTED' and len(report['observations']) == 1
    assert report['summary']['mean_absolute_error_mm'] == pytest.approx(0)


def test_disconnected_feed_does_not_expose_cached_live_frame():
    frame = make_frame()
    feed = Feed()
    feed.put(frame, {})
    feed.lookup(frame.frame_id, hold=True)
    feed.failure('USB missing', state='DISCONNECTED')
    assert feed.status()['state'] == 'DISCONNECTED'
    assert feed.status()['latest'] is None
    with pytest.raises(KeyError):
        feed.lookup(frame.frame_id, hold=True)
    assert feed.lookup(frame.frame_id)[0] is frame  # explicit historical hold only


def test_sdk_error_phase_remains_distinct():
    assert classify_sdk_error('open', 'CAMERA_FAILED_TO_SETUP') == 'OPEN_ERROR'
    assert classify_sdk_error('grab', 'CAMERA_NOT_DETECTED') == 'DISCONNECTED'
    assert classify_sdk_error('depth', 'CUDA_ERROR') == 'DEPTH_ERROR'


def test_fruit_window_abstains_when_two_proposals_overlap():
    frame = make_frame()
    box = [20, 10, 60, 50]
    item = dict(prediction_id='one', bbox_xyxy=box, class_name='l_green', surface=surface(frame, box))
    config = measurement_config(frame, dict(target='fruit', selection=box, frames=3))
    assert observation(frame, dict(predictions=[item]), config)['xyz_mm'] is not None
    value = observation(frame, dict(predictions=[item, dict(item, prediction_id='two')]), config)
    assert value['xyz_mm'] is None and value['reason_codes'] == ['WINDOW_AMBIGUOUS']


def test_measurement_http_binding_and_export(monkeypatch, tmp_path):
    def do_export(report, sample):
        return export_measurement(report, sample, root=tmp_path, data_kind='SYNTHETIC_TEST')

    monkeypatch.setattr('harvest_ai.v5_rgbd.server.export_measurement', do_export)
    anchor = replace(make_frame(), frame_id='zed-'+'1'*32+'-000000')
    metadata = dict(camera=dict(session_id='test-session'), detector=None, predictions=[])
    feed = Feed()
    feed.put(anchor, dict(metadata, frame_id=anchor.frame_id, timestamp_ns='10'))
    with make_server(0, feed) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            with_connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            headers = {'Content-Type': 'application/json', 'X-V5-Token': server.token,
                       'Origin': f'http://127.0.0.1:{server.server_port}'}

            def call(method, endpoint, value=None):
                with_connection.request(method, endpoint, None if value is None else json.dumps(value), headers)
                response = with_connection.getresponse()
                return response.status, json.loads(response.read())

            request = dict(frame_id=anchor.frame_id, target='reference', selection=[40, 30], frames=2,
                           stationary=True, reference_z_mm=999, uncertainty_mm=2)
            assert call('POST', '/api/measure', dict(request, reference_z_mm=None))[0] == 400
            code, series = call('POST', '/api/measure', request)
            assert code == 201
            for i in range(1, 3):
                frame_id = f'zed-{"1"*32}-{i:06}'
                new = replace(anchor, frame_id=frame_id, timestamp_ns=10+i)
                feed.put(new, dict(metadata, frame_id=frame_id, timestamp_ns=str(10+i)))
            series_id = series['series_id']
            code, report = call('GET', f'/api/measure/{series_id}')
            assert code == 200 and report['state'] == 'COMPLETE'
            assert report['summary']['mean_absolute_error_mm'] == pytest.approx(1)
            assert report['accuracy_acceptance'] == 'UNKNOWN'
            assert call('POST', '/api/measure/export', dict(series_id=series_id))[0] == 201
            output = tmp_path/series_id
            exported = json.loads((output/'measurement.json').read_bytes())
            assert (output/exported['sample']['manifest']).exists()
            assert len((output/'measurement.csv').read_text(encoding='utf-8-sig').splitlines()) == 3
            assert call('POST', '/api/measure/export', dict(series_id=series_id))[0] == 409
            feed.failure('unplugged', state='DISCONNECTED')
            assert call('POST', '/api/measure', request)[0] == 400
            with_connection.close()
        finally:
            server.shutdown()
            worker.join(timeout=3)
