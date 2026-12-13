import json

import pytest

from active_v62 import ReviewEpisode, episode_metrics


class Clock:
    now = 0

    def __call__(self):
        return self.now


def detected(key, class_name="l_fully_ripened"):
    return dict(prediction_id=key, class_name=class_name)


def begin(clock):
    return ReviewEpisode(frame_id="f0", target_id="fruit-a", source_sha256="a" * 64,
                         detection=detected("fruit-a"), clock=clock)


def observe(reviewer, request, frame, digest, **kwargs):
    case = dict(request_id=request["request_id"], frame_id=frame, source_sha256=digest,
                detection=detected("frame-detection"), identity_status="REVIEWED_SAME_FRUIT",
                reviewer="Fixture reviewer", identity_note="Reviewed attached truss across images")
    case.update(kwargs)
    return reviewer.observe(**case)


def test_duplicate_and_digital_crops_cannot_verify_identity():
    clock = Clock()
    review = begin(clock)
    started = review.request()
    duplicate = observe(review, started, "f1", "a" * 64)
    assert duplicate["stage"] == "NEEDS_REOBSERVATION"
    assert "NEW_NATIVE_VIEW_REQUIRED" in duplicate["reason_codes"]
    cropped = observe(review, duplicate, "f2", "b" * 64, view_kind="DIGITAL_CROP")
    assert cropped["view_history"][-1]["status"] == "REFUSED"
    assert cropped["target_id"] == "fruit-a"


def test_unknown_and_cross_target_evidence_remain_unverified():
    clock = Clock()
    review = begin(clock)
    first = review.request()
    unknown = observe(review, first, "f1", "b" * 64, identity_status="UNKNOWN")
    assert "ASSOCIATION_UNKNOWN" in unknown["reason_codes"]
    fresh = observe(review, unknown, "f2", "c" * 64,
                    research={"binding": {"frame_id": "f2", "target_id": "other"},
                              "status": "CONSISTENT_2D_RESEARCH_ONLY"})
    assert fresh["view_history"][-1]["status"] == "REVIEWED_REACQUISITION"
    assert "research" not in fresh["view_history"][-1]
    assert "PEDICEL_ASSOCIATION_REQUIRES_VERIFICATION" in fresh["reason_codes"]
    assert fresh["target_id"] == "fruit-a"
    assert not fresh["execution_authorized"] and not fresh["READY_FOR_CUT"]


def test_v2_budget_deadline_and_evidence_serialization(tmp_path):
    clock = Clock()
    review = begin(clock)
    result = review.request()
    for index, letter in enumerate("bcde", 1):
        clock.now += 1
        result = observe(review, result, f"f{index}", letter * 64, identity_status="UNKNOWN")
    assert result["stage"] == "STOP"
    assert result["v2"]["observation_attempts"] == 4
    assert "OBSERVATION_BUDGET_EXHAUSTED" in result["reason_codes"]
    assert review.poll()["v2"] == result["v2"]
    second = begin(clock)
    second.request()
    clock.now += 10
    timeout = second.poll()
    assert timeout["stage"] == "STOP"
    assert "CAPTURE_TIMEOUT" in timeout["reason_codes"]
    third = begin(clock)
    clock.now += 60
    deadline = third.request()
    assert deadline["stage"] == "STOP"
    assert "EPISODE_DEADLINE" in deadline["reason_codes"]
    metrics = episode_metrics([result, timeout])
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(metrics))
    assert len(metrics["fixture_outcomes"]) == 2
    assert all(v is None for v in metrics["metrics"].values())


def test_same_frame_trace_is_reviewable_but_does_not_verify_association():
    clock = Clock()
    review = begin(clock)
    request = review.request()
    result = observe(review, request, "f1", "b" * 64,
                     research={"binding": {"frame_id": "f1", "target_id": "frame-detection"},
                               "status": "LOCAL_RESEARCH_ONLY",
                               "trace": {"status": "TRACED_2D", "pedicel_id": "p1"}})
    assert result["view_history"][-1]["research"]["pedicel_id"] == "p1"
    assert result["stage"] == "NEEDS_REOBSERVATION"
    assert "ASSOCIATION_UNKNOWN_NEEDS_DIFFERENT_VIEW" in result["reason_codes"]


def test_late_confirmation_does_not_add_reacquisition_evidence():
    clock = Clock()
    review = begin(clock)
    request = review.request()
    clock.now += 10
    result = observe(review, request, "late", "e" * 64)
    assert result["view_history"][-1]["status"] == "REFUSED"
    assert "CAPTURE_TIMEOUT" in result["reason_codes"]


def test_operator_confirmation_only_closes_and_preserves_evidence():
    review = begin(Clock())
    request = review.request()
    with pytest.raises(ValueError, match="Explicit manual removal"):
        review.confirm_manual_removal(confirmed=False, reviewer="Reviewer", note="Observed manual removal")
    closed = review.confirm_manual_removal(confirmed=True, reviewer="Reviewer", note="Observed manual removal")
    assert closed["stage"] == "MANUAL_REMOVAL_RECORDED"
    assert closed["request_id"] is None
    assert closed["manual_removal"]["reviewer"] == "Reviewer"
    assert closed["view_history"] == request["view_history"]
    assert closed["PROTOCOL_PENDING"] and not closed["execution_authorized"] and not closed["READY_FOR_CUT"]
    with pytest.raises(ValueError, match="Start a new scan"):
        review.request()
    with pytest.raises(ValueError, match="current pending"):
        observe(review, request, "f1", "b" * 64)
