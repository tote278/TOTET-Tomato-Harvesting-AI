import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from harvest_gate import HarvestEvidence, HarvestMachine, decide


def safe_evidence(**changes):
    values = dict(detections_present=True, target_id="fruit-1", track_stable=True,
        inspection_view_planned=True, closeup_observed=True, closeup_ripeness="ripe",
        ripeness_confidence=.97, pedicel_status="VERIFIED", pedicel_fruit_id="fruit-1",
        pedicel_id="pedicel-1", cut_candidate_verified=True, depth_valid=True,
        calibrated=True, clearance_safe=True, robot_safety_verified=True,
        reobserve_count=0, abort=False)
    values.update(changes)
    return HarvestEvidence(**values)


class HarvestGateTests(unittest.TestCase):
    def test_stateful_workflow_walks_every_stage_without_actuation(self):
        machine = HarvestMachine()
        evidence = safe_evidence()
        states = [machine.step(evidence).state]
        for _ in range(8):
            decision = machine.step(evidence)
            states.append(decision.state)
            self.assertIsNone(decision.proposed_view_pose)
            self.assertFalse(decision.motion_command_issued)
        self.assertEqual(states, ["DETECT_TARGET", "SELECT_TARGET", "PLAN_INSPECTION_VIEW", "APPROACH_PREVIEW",
                                  "VERIFY_RIPENESS", "LOCALIZE_PEDICEL", "ESTIMATE_CUT_POSE", "CHECK_CLEARANCE", "READY_FOR_CUT"])
        self.assertTrue(machine.terminal)

    def test_stateful_workflow_reobserves_then_aborts_when_budget_ends(self):
        machine = HarvestMachine(max_reobservations=2)
        machine.step(safe_evidence())
        machine.step(safe_evidence())
        machine.step(safe_evidence())
        machine.step(safe_evidence())
        missing_closeup = safe_evidence(closeup_observed=False, reobserve_count=0)
        # Advance through the already planned preview; the next step requests a close-up.
        self.assertEqual(machine.step(missing_closeup).state, "REOBSERVE_REQUIRED")
        self.assertEqual(machine.step(safe_evidence(closeup_observed=False, reobserve_count=2)).state, "ABORT")

    def test_full_reviewed_evidence_is_only_route_to_ready_for_cut(self):
        self.assertEqual(decide(safe_evidence()).state, "READY_FOR_CUT")

    def test_empty_scene_stays_in_scan(self):
        self.assertEqual(decide(safe_evidence(detections_present=False, target_id=None)).state, "SCAN")

    def test_unstable_target_or_lost_id_is_rejected(self):
        self.assertEqual(decide(safe_evidence(track_stable=False)).state, "TARGET_LOST")
        self.assertEqual(decide(safe_evidence(target_id=None)).state, "SELECT_TARGET")

    def test_closeup_ripeness_must_be_explicit(self):
        self.assertEqual(decide(safe_evidence(closeup_observed=False)).state, "REOBSERVE_REQUIRED")
        self.assertEqual(decide(safe_evidence(closeup_ripeness="unripe")).state, "NOT_RIPE")
        self.assertEqual(decide(safe_evidence(closeup_ripeness="unknown")).state, "REOBSERVE_REQUIRED")

    def test_mismatched_or_ambiguous_pedicel_never_authorizes_cut(self):
        self.assertEqual(decide(safe_evidence(pedicel_status="PEDICEL_AMBIGUOUS")).state, "PEDICEL_AMBIGUOUS")
        self.assertEqual(decide(safe_evidence(pedicel_fruit_id="fruit-2")).state, "PEDICEL_AMBIGUOUS")

    def test_missing_cut_depth_calibration_or_clearance_refuses(self):
        self.assertEqual(decide(safe_evidence(cut_candidate_verified=False)).state, "CUT_POSE_UNSAFE")
        self.assertEqual(decide(safe_evidence(depth_valid=False)).state, "DEPTH_INVALID")
        self.assertEqual(decide(safe_evidence(calibrated=False)).state, "DEPTH_INVALID")
        self.assertEqual(decide(safe_evidence(clearance_safe=False)).state, "CUT_POSE_UNSAFE")
        self.assertEqual(decide(safe_evidence(robot_safety_verified=False)).state, "CUT_POSE_UNSAFE")

    def test_bounded_reobservations_and_abort_are_deterministic(self):
        machine_case = safe_evidence(closeup_observed=False, reobserve_count=2)
        self.assertEqual(decide(machine_case, max_reobservations=2).state, "ABORT")
        self.assertEqual(decide(safe_evidence(abort=True)).state, "ABORT")
        self.assertEqual(decide(safe_evidence(pedicel_status="OCCLUDED")).state, "PEDICEL_OCCLUDED")

    def test_decision_only_proposes_an_operator_view_request(self):
        decision = decide(safe_evidence(pedicel_status="PEDICEL_AMBIGUOUS", reobserve_count=0))
        self.assertIn("proposed_view_pose", decision.payload())
        self.assertIsNone(decision.payload()["proposed_view_pose"])
        self.assertTrue(decision.payload()["reason"])
        self.assertFalse(decision.payload()["motion_command_issued"])


if __name__ == "__main__":
    unittest.main()
