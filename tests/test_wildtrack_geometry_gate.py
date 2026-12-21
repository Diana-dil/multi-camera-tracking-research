from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from associate_wildtrack_global_tracks import match_frame
from compare_wildtrack_geometry_gate import pair_cases


def test_gate_toggle_keeps_the_same_pair_cost():
    a = pd.DataFrame({
        'frame_name': ['00000000'], 'frame_index': [0], 'track_id': [1],
        'local_embedding_index': [0], 'ground_x_m': [0.], 'ground_y_m': [0.],
    })
    b = a.assign(track_id=2, ground_x_m=3.)
    features = np.array([[1., 0.]])
    options = dict(alpha=0.75, geometry_threshold=2., acceptance_cost=0.5)
    assert match_frame(a, b, features, features, **options) == []
    pair, = match_frame(a, b, features, features, **options, apply_geometry_gate=False)
    assert pair['distance_m'] == 3.
    assert pair['cost'] == 0.375


def test_pair_cases_keep_wrong_split_and_unresolved_separate():
    pred = pd.DataFrame({
        'frame_index': [0] * 8, 'camera_id': ['C1'] * 4 + ['C3'] * 4,
        'source_row': range(8), 'track_id': range(8),
        'global_id': [100, 101, 102, 103, 100, 101, 102, 104],
        'ground_x_m': [0., 1., 2., 3., 0., 4., 2., 3.1], 'ground_y_m': 0.,
    })
    people = pd.Series([1, 2, 3, 4, 1, 5, np.nan, 4])
    _, summary = pair_cases(pred, people)
    assert summary == dict(jointly_detected=2, selected_pairs=3, correct_merge=1, wrong_merge=1,
                           unresolved=1, missed_merge=1, splits_over_2m=0, wrong_merges_over_2m=1)
