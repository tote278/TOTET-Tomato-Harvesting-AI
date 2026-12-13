import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from iou_tracker import FruitObservation, IoUTracker
from rgbd_frames import validate_rgbd


class TrackingRgbdTests(unittest.TestCase):
    def test_track_id_persists_and_requires_consecutive_hits(self):
        tracker = IoUTracker(min_hits=2)
        first = tracker.update(0, [FruitObservation((0, 0, 20, 20), "ripe", .9)])[0]
        second = tracker.update(1, [FruitObservation((1, 0, 21, 20), "ripe", .8)])[0]
        self.assertEqual(first.track_id, second.track_id)
        self.assertFalse(first.stable)
        self.assertTrue(second.stable)

    def test_bad_frame_order_fails(self):
        tracker = IoUTracker()
        tracker.update(2, [])
        with self.assertRaisesRegex(ValueError, "frame"):
            tracker.update(2, [])

    def test_one_detection_never_claims_two_tracks(self):
        tracker = IoUTracker(min_hits=1)
        tracker.update(0, [FruitObservation((0, 0, 20, 20), "ripe", .9), FruitObservation((2, 0, 22, 20), "ripe", .8)])
        results = tracker.update(1, [FruitObservation((1, 0, 21, 20), "ripe", .9)])
        self.assertEqual(len({r.track_id for r in results}), 1)

    def test_new_frames_return_distinct_instance_ids_for_neighbor_fruit(self):
        tracker = IoUTracker(min_hits=1)
        first = tracker.update(0, [FruitObservation((0, 0, 20, 20), "ripe", .9), FruitObservation((60, 0, 80, 20), "ripe", .9)])
        self.assertNotEqual(first[0].track_id, first[1].track_id)

    def test_rgbd_requires_aligned_dimensions_scale_and_timestamp(self):
        result = validate_rgbd(rgb_shape=(2, 2), depth_shape=(2, 2), timestamp_delta_ms=10,
                               depth_scale_to_m=.001, depth_values=(1000, 1000, 0, 1000),
                               intrinsics={"fx": 1., "fy": 1., "cx": .5, "cy": .5, "calibrated": True}, source="live")
        self.assertTrue(result.valid)
        self.assertTrue(result.metric_coordinates_allowed)

    def test_missing_calibration_or_mock_depth_cannot_claim_metric_coordinates(self):
        no_calibration = validate_rgbd(rgb_shape=(1, 1), depth_shape=(1, 1), timestamp_delta_ms=0,
            depth_scale_to_m=.001, depth_values=(500,), intrinsics=None)
        self.assertFalse(no_calibration.valid)
        mock = validate_rgbd(rgb_shape=(1, 1), depth_shape=(1, 1), timestamp_delta_ms=0,
            depth_scale_to_m=.001, depth_values=(500,), intrinsics={"fx": 1., "fy": 1., "cx": 0., "cy": 0., "calibrated": True}, source="mock")
        self.assertTrue(mock.valid)
        self.assertFalse(mock.metric_coordinates_allowed)

    def test_invalid_depth_or_excessive_rgbd_skew_fails(self):
        result = validate_rgbd(rgb_shape=(2, 2), depth_shape=(1, 4), timestamp_delta_ms=500,
            depth_scale_to_m=0, depth_values=(0, -1, float("nan"), 0), intrinsics=None)
        self.assertFalse(result.valid)
        self.assertIn("timestamp", " ".join(result.reasons))
        self.assertIn("depth", " ".join(result.reasons))


if __name__ == "__main__":
    unittest.main()
