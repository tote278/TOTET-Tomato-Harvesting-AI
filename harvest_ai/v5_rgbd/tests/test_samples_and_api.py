from dataclasses import replace
from http.client import HTTPConnection
import json
from threading import Thread

import numpy as np
from PIL import Image
import pytest

from harvest_ai.v5_rgbd.geometry import diagnostics
from harvest_ai.v5_rgbd.samples import load_sample, save_sample
from harvest_ai.v5_rgbd.server import Feed, cloud_bytes, make_server

from test_geometry import make_frame


def snapshot():
    depth = np.full((60, 80), 1., dtype=np.float32)
    depth[20, 30] = np.nan
    depth[10, 10] = np.inf
    with np.errstate(invalid='ignore'):
        frame = replace(make_frame(depth), frame_id='zed-'+'1'*32+'-000000')
    data = dict(frame_id=frame.frame_id, timestamp_ns='10', detector=None, predictions=[],
                camera=dict(camera_model='ZED 2', unit='m', coordinate_system='IMAGE'))
    return frame, data


def test_lossless_sample_and_no_overwrite(tmp_path):
    frame, data = snapshot()
    root = tmp_path/'samples'
    folder = save_sample(frame, data, point_cloud=True, root=root, data_kind='SYNTHETIC_TEST')
    assert np.array_equal(np.array(Image.open(folder/'left.png')), frame.rgb)
    assert np.array_equal(np.load(folder/'depth_m.npy'), frame.depth, equal_nan=True)
    assert np.array_equal(np.load(folder/'xyz_m.npy'), frame.xyz, equal_nan=True)
    manifest = json.loads((folder/'manifest.json').read_bytes())
    assert manifest['data_kind'] == 'SYNTHETIC_TEST'
    assert manifest['frame_id'] == data['frame_id']
    assert set(manifest['files']) == {'left.png', 'depth_m.npy', 'xyz_m.npy', 'predictions.json'}
    with pytest.raises(FileExistsError):
        save_sample(frame, data, root=root)
    with pytest.raises(ValueError, match='native'):
        load_sample(folder)
    with pytest.raises(ValueError, match='match frame'):
        save_sample(frame, dict(data, timestamp_ns='11'), root=root)


def test_diagnostics_and_cloud_keep_invalid_values_out_of_the_preview():
    frame, _ = snapshot()
    stats = diagnostics(frame)
    assert stats['depth_nan'] == stats['depth_pos_inf'] == 1
    assert stats['sampled_valid_depth'] == stats['sampled_aligned']
    points = np.frombuffer(cloud_bytes(frame), dtype='<f4').reshape(-1, 6)
    assert np.isfinite(points).all()
    assert (points[:, 2] == 1).all()


def test_exact_frame_endpoints_and_hold(monkeypatch, tmp_path):
    frame, data = snapshot()
    feed = Feed()
    feed.put(frame, data)
    import harvest_ai.v5_rgbd.server as dashboard

    def save_for_test(frame, metadata, *, point_cloud):
        return save_sample(frame, metadata, point_cloud=point_cloud,
                           root=tmp_path/'api', data_kind='SYNTHETIC_TEST')

    monkeypatch.setattr(dashboard, 'save_sample', save_for_test)
    with make_server(0, feed) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            connection = HTTPConnection('127.0.0.1', server.server_port, timeout=3)

            def call(method, endpoint, *, body=None, headers=None):
                connection.request(method, endpoint, body, headers or {})
                response = connection.getresponse()
                return response.status, response.headers, response.read()

            api = f'/api/frame/{frame.frame_id}'
            assert call('GET', '/favicon.ico')[0] == 204
            code, headers, body = call('GET', api+'/pixel?u=40&v=30')
            assert code == 200
            assert headers['X-Frame-ID'] == frame.frame_id
            assert json.loads(body)['xyz'] == pytest.approx([0, 0, 1])
            assert call('GET', api+'/pixel?u=80&v=20')[0] == 400
            assert call('GET', '/api/frame/unknown/meta')[0] == 410
            assert call('GET', api+'/rgb.jpg', headers={'Host': 'external.test'})[0] == 403
            body = json.dumps(dict(frame_id=frame.frame_id, cloud=True))
            headers = {'Content-Type': 'application/json', 'X-V5-Token': server.token,
                       'Origin': f'http://127.0.0.1:{server.server_port}'}
            assert call('POST', '/api/hold', body=body, headers=headers)[0] == 200
            # Rotate away the original frame. The held ID still returns its own unchanged arrays.
            for i in range(1, 10):
                new = replace(frame, frame_id=f'zed-{"1"*32}-{i:06}')
                feed.put(new, dict(data, frame_id=new.frame_id))
            assert call('GET', api+'/depth.png')[1]['X-Frame-ID'] == frame.frame_id
            assert call('POST', '/api/save', body=body, headers=headers)[0] == 201
            assert call('POST', '/api/save', body=body, headers=headers)[0] == 409
            assert call('POST', '/api/save', body=body, headers=dict(headers, Origin='https://external.test'))[0] == 403
            connection.close()
        finally:
            server.shutdown()
            worker.join(timeout=3)
