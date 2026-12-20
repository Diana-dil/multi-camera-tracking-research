import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('consistency', Path(__file__).resolve().parents[1] /
                                             'scripts/diagnose_wildtrack_global_consistency.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def observations():
    return pd.DataFrame({'frame_name': ['00000005'] * 3, 'camera_id': ['C1', 'C3', 'C6'],
                         'global_id': [1] * 3, 'source_row': [0, 0, 0], 'track_id': [1, 4, 7],
                         'ground_x_m': [0., 2., 5.], 'ground_y_m': [0.] * 3})


def test_three_cameras_counts_pairs_and_groups_separately():
    data = observations()
    original = data.copy(deep=True)
    normalized, pairs, summary = module.diagnose(data)
    assert sorted(pairs.distance_m) == [2., 3., 5.]
    assert summary['flagged_pairs'] == 2  # Strict > 2, not >= 2.
    assert summary['flagged_groups'] == 1
    assert summary['cross_camera_pairs'] == 3
    pd.testing.assert_frame_equal(data, original)
    assert normalized.frame_name.iloc[0] == '00000005'


def test_same_camera_collision_rejected():
    data = observations()
    data.loc[1, 'camera_id'] = 'C1'
    with pytest.raises(ValueError, match='same camera-time'):
        module.diagnose(data)


def test_non_finite_projection_rejected():
    data = observations()
    data.loc[0, 'ground_x_m'] = float('inf')
    with pytest.raises(ValueError, match='Non-finite'):
        module.diagnose(data)


def test_single_camera_and_empty_have_valid_zero_counts():
    for data in [observations().iloc[:1], observations().iloc[:0]]:
        _, pairs, summary = module.diagnose(data)
        assert pairs.empty
        assert summary['flagged_groups'] == 0
        assert summary['max_distance_m'] is None


def test_distinct_global_ids_not_compared():
    data = observations()
    data.global_id = [1, 2, 3]
    assert module.diagnose(data)[1].empty


def test_cli_does_not_overwrite_and_preserves_review_lineage(tmp_path):
    import subprocess
    import sys
    data = observations()
    data.to_csv(tmp_path / 'input.csv', index=False)
    command = [sys.executable, str(Path(module.__file__)), '--observations',
               str(tmp_path / 'input.csv'), '--output', str(tmp_path / 'out')]
    subprocess.run(command, check=True, capture_output=True)
    review = pd.read_csv(tmp_path / 'out/review_observations.csv', dtype={'frame_name': str})
    assert len(review) == 3
    assert set(review.track_id) == {1, 4, 7}
    assert review.frame_name.eq('00000005').all()
    assert subprocess.run(command, capture_output=True).returncode != 0
