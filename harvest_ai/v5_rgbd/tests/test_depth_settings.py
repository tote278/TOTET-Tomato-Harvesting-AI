from dataclasses import replace
from http.client import HTTPConnection
from json import dumps, loads
from threading import Thread

import numpy as np
import pytest

from harvest_ai.v5_rgbd.depth_settings import BASELINE_DEPTH, NEAR_DEPTH, DepthSettings, DepthStore
from harvest_ai.v5_rgbd.geometry import Intrinsics, bind_frame, inspect_pixel
from harvest_ai.v5_rgbd.lifecycle import CameraLifecycle


def test_near_range_preset_and_json_validation(tmp_path):
    assert NEAR_DEPTH.payload() == dict(mode='NEURAL', precision='FP16', minimum_m=.01, maximum_m=3.,
                                        stabilization=30, remove_saturated=False, confidence=95,
                                        texture_confidence=100)
    saved = DepthStore(tmp_path/'depth.json')
    assert saved.load(BASELINE_DEPTH) == BASELINE_DEPTH
    saved.save(NEAR_DEPTH)
    assert saved.load(BASELINE_DEPTH) == NEAR_DEPTH
    for patch in ({'minimum_m':float('nan')},{'maximum_m':.01},{'confidence':False},
                  {'texture_confidence':101},{'mode':'CUSTOM'},{'precision':'FP12'},{'stabilization':30.5}):
        with pytest.raises(ValueError):
            DepthSettings.parse(NEAR_DEPTH.payload()|patch)
    assert saved.load(BASELINE_DEPTH) == NEAR_DEPTH


def test_near_geometry_uses_sdk_readback_range_instead_of_baseline_floor():
    k = Intrinsics(5, 3, 10, 10, 2, 1, .12, 3.)
    yy, xx = np.mgrid[:3, :5]
    d = np.full((3,5),.175,np.float32)
    d[1,0] = .1
    xyz = np.stack([(xx-k.cx)/k.fx*d,(yy-k.cy)/k.fy*d,d],axis=-1).astype(np.float32)
    frame = bind_frame('near',50,0,[50]*3,k,np.zeros((3,5,3),np.uint8),d,xyz,unit='m')
    assert inspect_pixel(frame,2,1)['depth_m'] == pytest.approx(.175)
    assert inspect_pixel(frame,0,1)['status'] == 'DEPTH_INVALID'


class Worker:
    def __init__(self, pid, depth):
        self.pid, self.alive_value = pid, True
        self.depth_token = depth.runtime_token(0)

    def activate(self):
        pass

    def alive(self):
        return self.alive_value

    def drained(self):
        return True

    def stop(self):
        self.alive_value = False

    def dispose(self):
        pass

    def set_depth_runtime(self, depth, revision):
        self.depth_token = depth.runtime_token(revision)


def test_apply_runtime_flushes_old_frames_without_reopening_then_restarts_for_init():
    frames, flushes, workers = [], [], []

    def create():
        worker = Worker(len(workers)+1, life.depth_settings)
        workers.append(worker)
        return worker

    life = CameraLifecycle(create, lambda: flushes.append(1), on_frame=lambda f,d: frames.append(f),
                           depth_settings=BASELINE_DEPTH)
    session = life.create_session(1.)
    life.command(session,'connect',1.)
    one, = workers
    initial = one.depth_token
    runtime = replace(BASELINE_DEPTH, confidence=75,remove_saturated=False)
    life.apply_depth(session,runtime,1.1)
    assert life.worker is one and one.depth_token != initial
    life.message(one,'frame',1.2,('stale',dict(camera=dict(depth=dict(runtime_token=initial)))))
    life.message(one,'frame',1.3,('fresh',dict(camera=dict(depth=dict(runtime_token=one.depth_token)))))
    assert frames==['fresh'] and len(flushes)==1
    life.apply_depth(session,NEAR_DEPTH,2.)
    assert life.worker is one and life.state=='STOPPING'
    life.tick(2.2)
    assert len(workers)==2 and life.worker is workers[1]
    assert life.snapshot(2.2)['depth_settings']==NEAR_DEPTH.payload()
    life.message(one,'frame',2.3,('old-worker',{}))
    assert frames==['fresh']


def test_runtime_token_separates_identical_settings_across_apply_revisions():
    assert BASELINE_DEPTH.runtime_token(1) != BASELINE_DEPTH.runtime_token(2)
    token = NEAR_DEPTH.runtime_token(12)
    assert BASELINE_DEPTH.with_runtime_token(token).runtime_fields() == NEAR_DEPTH.runtime_fields()


def test_dashboard_apply_and_save_are_authenticated_and_separate(tmp_path):
    from harvest_ai.v5_rgbd.server import Feed, make_server

    with make_server(0, Feed()) as http:
        http.lifecycle = CameraLifecycle(lambda: pytest.fail('Apply must not open a released camera'), lambda: None,
                                         depth_settings=BASELINE_DEPTH)
        http.depth_store = DepthStore(tmp_path/'depth.json')
        key = http.lifecycle.create_session()
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def send(action, settings, token=http.token):
            client = HTTPConnection('127.0.0.1', http.server_port, timeout=2)
            try:
                client.request('POST','/api/depth', dumps(dict(action=action, settings=settings, session_id=key)),
                               {'Content-Type':'application/json', 'Origin':f'http://127.0.0.1:{http.server_port}',
                                'X-V5-Token':token})
                reply = client.getresponse()
                return reply.status, loads(reply.read())
            finally:
                client.close()

        try:
            assert send('apply',NEAR_DEPTH.payload(),token='wrong')[0]==403
            assert send('apply',NEAR_DEPTH.payload()|{'maximum_m':0})[0]==400
            assert send('save',NEAR_DEPTH.payload())[0]==200
            assert http.lifecycle.depth_settings==BASELINE_DEPTH
            assert send('apply',NEAR_DEPTH.payload())[0]==202
            assert http.lifecycle.depth_settings==NEAR_DEPTH
            assert send('apply',BASELINE_DEPTH.payload())[0]==202
            assert http.depth_store.load(BASELINE_DEPTH)==NEAR_DEPTH
        finally:
            http.shutdown()
            thread.join(3)
