"""Regressions for shared-frame detector comparison."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_wildtrack_detectors import BOX_COLUMNS, evaluate_predictions, load_trial_frames


class ComparisonTests(unittest.TestCase):
    def test_empty_predictions_still_count_both_camera_ground_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '00000000.json'
            path.write_text('[{"personID":7,"positionID":0,"views":['
                            '{"viewNum":0,"xmin":10,"ymin":10,"xmax":30,"ymax":80},'
                            '{"viewNum":2,"xmin":10,"ymin":10,"xmax":30,"ymax":80}]}]')
            frames = pd.DataFrame([dict(frame_name='00000000', annotation_path=str(path))])
            metrics, people = evaluate_predictions(pd.DataFrame(columns=BOX_COLUMNS), frames, [.25])
            self.assertEqual(metrics.missed.tolist(), [1, 1])
            self.assertEqual(metrics.matched.tolist(), [0, 0])
            self.assertTrue(people.empty)

    def test_confidence_boundary_and_duplicate_boxes_use_one_to_one_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '00000000.json'
            path.write_text('[{"personID":7,"positionID":0,"views":['
                            '{"viewNum":0,"xmin":10,"ymin":10,"xmax":30,"ymax":80}]}]')
            frames = pd.DataFrame([dict(frame_name='00000000', annotation_path=str(path))])
            predictions = pd.DataFrame([['00000000', 0, 'C1', score, 10, 10, 30, 80]
                                        for score in [.25, .20]], columns=BOX_COLUMNS)
            metrics, people = evaluate_predictions(predictions, frames, [.20, .25, .30])
            left = metrics[metrics.camera_id.eq('C1')]
            self.assertEqual(left.matched.tolist(), [1, 1, 0])
            self.assertEqual(left.unmatched.tolist(), [1, 0, 0])
            self.assertEqual(left.missed.tolist(), [0, 0, 1])
            self.assertEqual(people.person_id.tolist(), [7])

    def test_trial_manifest_rejects_split_leakage_before_opening_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'manifest.csv'
            pd.DataFrame([dict(frame_name='00001600', frame_ordinal=320, split='development',
                               protocol_id='WILDTRACK_MEASUREMENT_V1', annotation_path='absent',
                               C1_image_path='absent', C3_image_path='absent')]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'canonical'):
                load_trial_frames(path, 'development', 40)


if __name__ == '__main__':
    unittest.main()
