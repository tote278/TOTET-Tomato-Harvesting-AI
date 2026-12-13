from dataclasses import replace
import json

import numpy as np
import pytest

import geometry_v62
from data_v6 import sha
from geometry_v62 import fixture_geometry, fixture_inputs, geometry_from_saved, study_pedicel


def test_geometry_uses_camera_backed_pixels_and_estimates_oriented_tangents():
    results = fixture_geometry()["cases"]
    straight = results["straight"]
    curved = results["curved"]
    outliers = results["depth_outliers"]
    assert straight["selected_fit"] == "line"
    np.testing.assert_allclose(straight["tangent"]["unit_vector"], [0, -1, 0], atol=1e-6)
    assert curved["selected_fit"] == outliers["selected_fit"] == "quadratic"
    np.testing.assert_allclose(curved["fits"]["plane"]["normal"], [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(curved["tangent"]["unit_vector"], [.52, -.85, 0], atol=.03)
    np.testing.assert_allclose(outliers["tangent"]["unit_vector"], curved["tangent"]["unit_vector"], atol=.03)
    assert sum(not row["fit_inlier"] for row in outliers["point_cloud"]) == 8
    frame, _ = fixture_inputs("depth_outliers")
    for row in outliers["point_cloud"]:
        x, y = row["pixel"]
        np.testing.assert_array_equal(row["xyz_m"], frame.xyz[y, x])
    for outcome in results.values():
        assert outcome["PROTOCOL_PENDING"]
        assert outcome["READY_FOR_CUT"] is outcome["execution_authorized"] is False
        assert not {"K1", "K2", "K3", "K4", "P1", "P2", "P3", "cut_point"} & set(outcome)


def test_rejects_branch_and_unsupported_arc_even_if_most_depth_is_present():
    results = fixture_geometry()["cases"]
    assert results["occluded"]["depth_sampling"]["coverage"] == .8
    assert results["occluded"]["reasons"] == ["UNOBSERVED_DEPTH_GAP"]
    assert results["branched"]["reasons"] == ["BRANCHED_OR_CYCLIC_SKELETON"]
    for name in ("occluded", "branched"):
        assert results[name]["outcome"] == "NEEDS_REOBSERVATION"
        assert results[name]["tangent"] is None


def test_stale_frame_native_mask_and_calibration_guards():
    frame, kwargs = fixture_inputs("curved")
    with pytest.raises(ValueError, match="different frame"):
        study_pedicel(frame, **dict(kwargs, observation_timestamp_ns=61))
    bad_mask = dict(kwargs["masks"], pedicel={"s": np.ones((30, 30), np.uint8)})
    with pytest.raises(ValueError, match="native rectified"):
        study_pedicel(frame, **dict(kwargs, masks=bad_mask))
    drifted = frame.xyz.copy()
    drifted[..., 0] += .030
    misaligned = study_pedicel(replace(frame, xyz=drifted), **kwargs)
    assert misaligned["reasons"] == ["INSUFFICIENT_ALIGNED_DEPTH"]
    assert misaligned["point_cloud"] == []
    missing = study_pedicel(replace(frame, mat_timestamps_ns=(62, 62, None)), **kwargs)
    assert missing["reasons"] == ["RGB_DEPTH_XYZ_NOT_EXACTLY_TIMESTAMP_BOUND"]


def test_unknown_support_is_explicit_and_an_inconsistent_support_fails():
    frame, kwargs = fixture_inputs("curved")
    baseline = study_pedicel(frame, **kwargs)
    assert baseline["support_attachment"] is None
    endpoint = baseline["trace"]["centerline_xy"][-1]
    observed = study_pedicel(frame, **kwargs, support_attachment_xy=endpoint)
    assert observed["support_attachment"]["endpoint_distance_px"] == 0
    assert observed["tangent"] == baseline["tangent"]
    wrong = study_pedicel(frame, **kwargs, support_attachment_xy=(0, 0))
    assert wrong["reasons"] == ["SUPPORT_ATTACHMENT_AT_DIFFERENT_LOCATION"]
    assert wrong["tangent"] is None


def test_saved_observation_checks_frame_manifest_and_mask_archive(tmp_path, monkeypatch):
    frame, kwargs = fixture_inputs("curved")
    camera = dict(reference_frame="LEFT_RECTIFIED_CAMERA", axes=["right", "down", "forward"])
    digest = "b" * 64
    monkeypatch.setattr(geometry_v62, "saved_frame", lambda _: (frame, {"camera": camera}, digest))
    archive = tmp_path / "masks.npz"
    np.savez(archive, **{category: next(iter(masks.values())) for category, masks in kwargs["masks"].items()})
    note = dict(schema="totet.v62.skeleton_observation_v1", sample_manifest_sha256=digest,
                frame_id=frame.frame_id, timestamp_ns=str(frame.timestamp_ns),
                target_id=kwargs["target_id"], target_box=kwargs["target_box"], mask_archive=archive.name,
                mask_archive_sha256=sha(archive), association_provenance="MODEL_PROPOSED",
                masks={category: {next(iter(masks)): category} for category, masks in kwargs["masks"].items()})
    path = tmp_path / "observation.json"
    path.write_text(json.dumps(note), encoding="utf-8")
    result = geometry_from_saved(tmp_path, path)
    assert result["sample_manifest_sha256"] == digest
    assert result["observation_sha256"] == sha(path)
    assert result["association_provenance"] == "MODEL_PROPOSED"
    assert result["selected_fit"] == "quadratic"
    path.write_text(json.dumps(dict(note, timestamp_ns="0")), encoding="utf-8")
    with pytest.raises(ValueError, match="bound"):
        geometry_from_saved(tmp_path, path)
    path.write_text(json.dumps(note), encoding="utf-8")
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        geometry_from_saved(tmp_path, path)
