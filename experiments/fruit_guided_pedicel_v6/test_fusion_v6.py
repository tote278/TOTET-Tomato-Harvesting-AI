from dataclasses import replace

import cv2
import numpy as np
import pytest

from fusion_v6 import Binding, ModelEvidence, Transform, ValidationTolerance, fuse, trace_pedicel


SIZE = (84, 64)
BOX = (10, 24, 35, 45)
BIND = Binding("session", 0, "frame", "1234", "locked", SIZE)
TRANSFORM = Transform.identity(SIZE)
TOL = ValidationTolerance("a" * 64, .03, 1.0)


def mask(box=None):
    result = np.zeros(SIZE[::-1], np.uint8)
    if box:
        x, y, r, b = box
        result[y:b, x:r] = 1
    return result


def scene():
    return {"fruit": {"f": mask(BOX)}, "calyx": {"c": mask((33, 31, 39, 37))},
            "pedicel": {"p": mask((38, 33, 60, 35))}}


def evidence(role, **changes):
    row = ModelEvidence(role, "b" * 64, BIND, TRANSFORM, .84, "VALID")
    return replace(row, **changes)


def analyze(masks=None, **kw):
    return fuse(evidence("laboro"), "l_fully_ripened", BOX, segmentation=evidence("v6_seg"),
                masks=scene() if masks is None else masks, **kw)


def test_horizontal_attachment_uses_target_mask_and_touching_calyx():
    trace = trace_pedicel(BOX, scene())
    assert trace["status"] == "TRACED_2D"
    assert trace["fruit_id"] == "f" and trace["pedicel_id"] == "p"
    assert trace["centerline_xy"][0][0] < trace["centerline_xy"][-1][0]
    assert analyze()["status"] == "LOCAL_RESEARCH_ONLY"


@pytest.mark.parametrize("kind", ["y", "crossed", "gap", "neighbor", "shared", "contested"])
def test_uncertain_paths(kind):
    m = scene()
    p = m["pedicel"]["p"]
    if kind == "y":
        cv2.line(p, (48, 33), (58, 20), 1, 2)
    elif kind == "crossed":
        m["pedicel"]["q"] = mask((47, 15, 49, 50))
    elif kind == "gap":
        p[:, 45:49] = 0
    elif kind == "neighbor":
        m["fruit"] = {"other": mask((36, 23, 61, 44))}
    elif kind == "shared":
        m["fruit"]["g"] = mask((58, 29, 81, 50))
        m["calyx"]["d"] = mask((56, 31, 61, 37))
        assert trace_pedicel((58, 29, 81, 50), m)["status"] == "AMBIGUOUS"
    else:
        m["pedicel"]["q"] = mask((38, 31, 51, 33))
    assert trace_pedicel(BOX, m)["status"] in ("UNKNOWN", "AMBIGUOUS")


@pytest.mark.parametrize("field,value", [("frame_id","other"), ("session_id","another"),
    ("target_id","neighbor"), ("capture_timestamp","1235"), ("scene_revision",1)])
def test_stale_evidence_cannot_confirm(field, value):
    row = evidence("v6_seg", binding=replace(BIND, **{field: value}))
    result = fuse(evidence("laboro"), "l_fully_ripened", BOX, segmentation=row, masks=scene())
    assert result["trace"] is None and "BINDING_MISMATCH" in result["reason_codes"]


def test_pose_checks_instance_attachment_bottom_and_pedicel():
    kwargs = dict(pose=evidence("v6_pose"), protocol=TOL)
    points = dict(fruit_id="f", points=[(48, 33, 2), (38, 33, 2), (10, 34, 2)])
    result = analyze(keypoints=points, **kwargs)
    assert result["status"] == "CONSISTENT_2D_RESEARCH_ONLY"
    assert result["trace"]["tangent_xy"][0] > .9
    for i, new in enumerate([(22, 33, 2), (58, 33, 2), (30, 34, 2)]):
        revised = list(points["points"])
        revised[i] = new
        assert analyze(keypoints=dict(points, points=revised), **kwargs)["status"] == "REOBSERVE"
    assert analyze(keypoints=dict(points, fruit_id="neighbor"), **kwargs)["status"] == "REOBSERVE"
    assert analyze(keypoints=points, pose=evidence("v6_pose"))["status"] == "LOCAL_RESEARCH_ONLY"
    assert result["READY_FOR_CUT"] is result["execution_authorized"] is False


def test_source_inverse_and_native_points():
    transform = Transform((1000, 800), (100, 40, 500, 240), (200, 100), (320, 160), (3, 80))
    assert transform.to_source((83, 120), "network") == pytest.approx((200, 90))
    assert transform.to_source((50, 25), "resized_roi") == pytest.approx((200, 90))
    assert transform.to_source((100, 50), "native_roi") == pytest.approx((200, 90))
    assert transform.to_source((200, 90), "source") == pytest.approx((200, 90))
    with pytest.raises(ValueError):
        transform.to_source((2, 12), "network")


def test_wur_and_cnn_never_vote_on_maturity():
    result = fuse(evidence("laboro"), "l_green", BOX, supporting=(evidence("wur_detect"), evidence("cnn")))
    assert result["class_name"] == "l_green" and result["trace"] is None
    assert result["status"] == "OUTSIDE_RIPE_QUEUE"

def test_recorded_depth_binding_and_no_fruit_depth_fallback():
    from pathlib import Path
    from harvest_ai.v5_rgbd.harvest_models import saved_frame
    from fusion_replay_v6 import check_saved_geometry
    sample = Path(__file__).resolve().parents[2]/"harvest_ai/v5_rgbd/runtime/samples/zed-8b5c552a465146068db091bb9031c0bb-000046"
    frame, meta, _ = saved_frame(sample)
    binding = Binding(meta["camera"]["session_id"], 0, frame.frame_id, str(frame.timestamp_ns),
                      "fixture", (frame.k.width, frame.k.height))
    result = check_saved_geometry(sample, binding, None, None, None)
    assert result["status"] == "NO_BOUND_2D_CONSENSUS" and result["p1_observed_xyz_m"] is None
    result = check_saved_geometry(sample, replace(binding, capture_timestamp="999"), None, None, None)
    assert result["status"] == "RGB_DEPTH_BINDING_MISMATCH"


def test_active_vision_locks_one_target_and_invalidates_removed_scene():
    from fusion_replay_v6 import ResearchSession
    session = ResearchSession("session")
    session.lock(evidence("laboro"), "l_fully_ripened", reference_utc="2026-12-01T00:00:00Z")
    old = session.episode.episode_id
    with pytest.raises(ValueError):
        session.lock(evidence("laboro"), "l_fully_ripened", reference_utc="2026-12-01T00:00:00Z")
    with pytest.raises(ValueError):
        session.confirm_manual_removal(old, "locked", False)
    session.confirm_manual_removal(old, "locked", True)
    assert session.scene_revision == 1 and session.episode is None and session.last_report is None
    with pytest.raises(ValueError):
        session.lock(evidence("laboro"), "l_fully_ripened", reference_utc="2026-12-01T00:00:00Z")


def test_resize_mask_inverse_native_coordinate_without_double_translation():
    transform = Transform((12,10), (2,3,8,7), (3,2), (6,4), (1,1))
    network = np.zeros((6,8), dtype=np.uint8)
    network[2:4,3:5] = 1
    out = transform.mask_to_source(network, "network")
    assert np.array_equal(out[4:6,4:6], np.ones((2,2))) and out.sum() == 4
    assert np.array_equal(out, transform.mask_to_source(out, "source"))

def test_wur_observed_support_can_flag_conflict_but_never_supply_a_trace():
    p = dict(fruit_id="f", points=[(48,33,2),(38,33,2),(10,34,2)])
    context = [dict(model_id="wur_peduncle", class_name="peduncle", centerline_xy=[(48,24),(48,42)])]
    kwargs = dict(pose=evidence("v6_pose"), protocol=TOL, keypoints=p,
                  supporting=(evidence("wur_peduncle"),), structure_context=context)
    report = analyze(**kwargs)
    assert report["status"] == "REOBSERVE" and "WUR_SUPPORT_CONFLICT" in report["reason_codes"]
    report = fuse(evidence("laboro"), "l_fully_ripened", BOX, **kwargs)
    assert report["trace"] is None


def test_ablation_denominator_retains_missed_and_rejected_targets():
    from fusion_ablation_v6 import evaluate_rows
    cohort = [{"target": "one", "true_pedicel_id":"p1"}, {"target":"two","true_pedicel_id":"p2"}]
    metrics = evaluate_rows(cohort, {"one": {"predicted_pedicel_id":"neighbor"}})
    assert metrics["targets"] == 2 and metrics["rejection_rate"] == .5
    assert metrics["wrong_link_rate"] == .5 and metrics["correct_link_rate"] == 0.
    assert metrics["accepted_link_accuracy"] == 0.
    assert evaluate_rows([{"target":"one"}], {})["correct_link_rate"] is None

def test_inclined_fruit_and_curved_pedicel():
    m = {key: {} for key in ("fruit","calyx","pedicel")}
    fruit, calyx, stem = mask(), mask(), mask()
    cv2.ellipse(fruit,(24,37),(13,7),-35,0,360,1,-1)
    cv2.circle(calyx,(34,30),3,1,-1)
    cv2.polylines(stem,[np.array([(36,29),(47,22),(56,22),(63,29)],np.int32)],False,1,2)
    m["fruit"]["tilted"],m["calyx"]["c"],m["pedicel"]["p"] = fruit, calyx, stem
    x,y,w,h = cv2.boundingRect(fruit)
    trace = trace_pedicel((x,y,x+w,y+h), m)
    assert trace["status"] == "TRACED_2D" and trace["centerline_xy"][-1][0] >= 61


def test_geometry_observed_or_rejected_using_own_pixel(monkeypatch):
    from hashlib import sha256
    from harvest_ai.v5_rgbd.geometry import Frame, Intrinsics
    import fusion_replay_v6 as replay
    masks = scene()
    pts = dict(fruit_id="f", points=[(48,33,2),(38,33,2),(10,34,2)])
    result = analyze(keypoints=pts, pose=evidence("v6_pose"), protocol=TOL)
    k = Intrinsics(*SIZE, 400,400,40,30,.3,4.)
    w,h = SIZE
    depth = np.full((h,w),2.,np.float32)
    depth[masks["pedicel"]["p"]>0] = 1.
    y,x = np.indices((h,w))
    cloud = np.stack(((x-k.cx)*depth/k.fx,(y-k.cy)*depth/k.fy,depth),axis=-1).astype(np.float32)
    frame = Frame(BIND.frame_id,1234,(1234,1234,1234),k,np.zeros((h,w,3),np.uint8),depth,cloud)
    meta = dict(camera=dict(session_id="session",serial_number=987,reference_frame="LEFT_RECTIFIED_CAMERA",
                            rgb_view="LEFT_RECTIFIED"),rectified_rgb_pixels_sha256=sha256(frame.rgb).hexdigest())
    monkeypatch.setattr(replay,"saved_frame",lambda _: (frame,meta,"a"*64))
    output = replay.check_saved_geometry(None,BIND,result,masks,pts)
    assert output["status"] == "OBSERVED_OFFLINE_RESEARCH_GEOMETRY" and output["direction_unit_xyz"][0] > .99
    depth[33,48] = np.nan
    output = replay.check_saved_geometry(None,BIND,result,masks,pts)
    assert output["status"] == "P1_DEPTH_UNOBSERVED" and output["p1_observed_xyz_m"] is None


def test_v2_receives_unknown_association_and_wrong_identity_terminal():
    from harvest_ai.v2.active_vision import EvidenceRef, IdentityEvidence, AssociationEvidence, Observation
    from fusion_replay_v6 import ResearchSession
    session = ResearchSession("session",clock=lambda:0.)
    session.lock(evidence("laboro"),"l_fully_ripened",reference_utc="1970-01-01T00:00:00.000001Z")
    episode = session.episode
    ref = EvidenceRef("ev","c"*64,episode.episode_id,"locked","frame","d"*64)
    obs = Observation("OFFLINE_METADATA_REPLAY",episode.episode_id,"locked","frame","view","1970-01-01T00:00:00.000001Z",
                      "d"*64,IdentityEvidence("VERIFIED","REVIEWED_IDENTITY",ref),
                      AssociationEvidence("VERIFIED","locked","p","individual_pedicel",ref),"cam","profile","left")
    decision = session.observe(obs,analyze())
    assert decision.state == "REQUEST_NEW_OBSERVATION"
    assert session.observe(replace(obs,fruit_id="other"),analyze()).state == "STOP"


def test_mask_centerline_distances_are_native_with_missed_denominator():
    from metrics_v6 import centerline_distances
    left = mask((21,19,55,20))
    right = mask((21,23,55,24))
    coverage, error = centerline_distances(left,right)
    assert coverage == 0 and error == pytest.approx(4.)
    assert centerline_distances(left,mask()) == (0.,None)
