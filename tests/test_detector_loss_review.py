"""Prevent a high-overlap candidate assigned to a neighbor being called absent."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_wildtrack_detector_losses import inspect_overlap


class LossReviewTests(unittest.TestCase):
    def test_candidate_assigned_to_neighbor_retains_assignment_owner(self):
        truth = [dict(person_id=1, bbox=np.array([0, 0, 9, 20])),
                 dict(person_id=2, bbox=np.array([0, 0, 10, 20]))]
        pred = pd.DataFrame([dict(confidence=.8, x1=0, y1=0, x2=10, y2=20)], index=[43])
        original = pred.copy(deep=True)
        result, _ = inspect_overlap(pred, truth, 1, .2)
        self.assertEqual(result['reason'], 'one_to_one_assignment_competition')
        self.assertEqual(result['best_active_assigned_gt'], 2)
        self.assertEqual(result['best_active_detection_row'], 43)
        self.assertGreaterEqual(result['max_iou_at_threshold'], .5)
        pd.testing.assert_frame_equal(pred, original)

    def test_below_threshold_candidate_and_borderline_localization_are_distinct(self):
        truth = [dict(person_id=1, bbox=np.array([0, 0, 10, 20]))]
        weak = pd.DataFrame([dict(confidence=.1, x1=0, y1=0, x2=10, y2=20)])
        result, _ = inspect_overlap(weak, truth, 1, .2)
        self.assertEqual(result['reason'], 'confidence_filter')
        self.assertEqual(result['max_iou_at_threshold'], 0.)
        boundary = pd.DataFrame([dict(confidence=.8, x1=0, y1=0, x2=10, y2=41)])
        result, _ = inspect_overlap(boundary, truth, 1, .2)
        self.assertEqual(result['reason'], 'iou_boundary_0_45_to_0_50')
        self.assertLess(result['max_iou_at_threshold'], .5)


if __name__ == '__main__':
    unittest.main()
