import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tracker(monkeypatch):
    # Algorithm/CLI tests supply embeddings explicitly; no neural inference occurs.
    for name in ('torch', 'torch.nn', 'torch.nn.functional', 'torchreid', 'torchreid.utils'):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['torch'].cuda = type('CUDA', (), {'is_available': staticmethod(lambda: False)})
    sys.modules['torchreid.utils'].FeatureExtractor = lambda **kwargs: None
    name = 'local_confidence_tracker_test'
    path = Path(__file__).resolve().parents[1] / 'scripts/track_wildtrack_reid_geometry.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_strong_priority_and_recent_weak_continuation(tracker):
    cost = np.array([[.3, .01, 1e6], [1e6, 1e6, .1], [1e6, 1e6, .01]])
    result = tracker.solve_confidence_stages(cost, .5, np.array([.9, .15, .2]), .25, np.array([1, 1, 2]))
    assert result == [(0, 0, .3), (1, 2, .1)]


@pytest.mark.parametrize('shape', [(0, 3), (3, 0), (0, 0)])
def test_empty_assignment(tracker, shape):
    assert tracker.solve_confidence_stages(np.empty(shape), .5, np.ones(shape[1]), .25, np.ones(shape[0])) == []


def test_disabled_mode_and_all_strong_preserve_assignment(tracker):
    rng = np.random.default_rng(19)
    for shape in [(3, 5), (5, 3), (7, 7)]:
        cost = rng.random(shape)
        expected = tracker.solve_with_unmatched(cost, .5)
        for threshold in (None, .25):
            assert tracker.solve_confidence_stages(cost, .5, np.full(shape[1], .25), threshold, np.ones(shape[0])) == expected


def run_tracker(tracker, monkeypatch, tmp_path, rows, embeddings, threshold=.25, alpha=0, selected_indices=None):
    data = pd.DataFrame(rows)
    data['camera_id'] = 'C1'
    data['frame_name'] = data.frame_index.map(lambda f: f'{f * 5:08d}')
    data['detection_id'] = np.arange(len(data))
    data['x1'], data['y1'], data['x2'], data['y2'] = 1, 1, 10, 20
    data['foot_u'], data['foot_v'] = data.get('point_x', 0), 0
    data['crop_path'], data['crop_status'] = 'unused.jpg', 'valid'
    data['gt_person_id'] = 999  # Must be removed from direct detector input.
    data['matched_gt'] = 1
    data.to_csv(tmp_path / 'input.csv', index=False)
    frames = pd.DataFrame({'frame_ordinal': range(8)})
    monkeypatch.setattr(tracker, 'load_manifest', lambda path: frames)
    monkeypatch.setattr(tracker, 'select_frames', lambda manifest, split: frames)
    monkeypatch.setattr(tracker, 'select_rows', lambda rows, *args: rows if selected_indices is None else rows.iloc[selected_indices])
    monkeypatch.setattr(tracker, 'preflight_crops', lambda *args: [])
    monkeypatch.setattr(tracker, 'load_calibration', lambda **kwargs: (None, None, None))
    monkeypatch.setattr(tracker, 'image_point_to_ground', lambda u, v, **kwargs: np.array([u, v]))
    monkeypatch.setattr(tracker, 'extract_embeddings', lambda observations, **kwargs: embeddings[observations.source_row.to_numpy(dtype=int)].copy())
    args = ['tracker', '--observations', str(tmp_path / 'input.csv'), '--crops-root', str(tmp_path),
            '--weights', str(tmp_path / 'input.csv'), '--camera', 'C1', '--manifest', 'unused.csv',
            '--split', 'development', '--output', str(tmp_path / 'output'), '--alpha', str(alpha)]
    if threshold is not None:
        args += ['--new-track-confidence', str(threshold)]
    monkeypatch.setattr(sys, 'argv', args)
    tracker.main()
    return tmp_path / 'output'


def test_cli_rejection_alignment_gap_and_new_birth(tracker, monkeypatch, tmp_path):
    rows = dict(frame_index=[0, 0, 1, 3, 4, 6], confidence=[.1, .9, .15, .1, .9, .1], point_x=[20, 0, .1, .2, .2, .3])
    embeddings = np.tile([1., 0.], (6, 1))
    output = run_tracker(tracker, monkeypatch, tmp_path, rows, embeddings)
    accepted = pd.read_csv(output / 'observations.csv')
    rejected = pd.read_csv(output / 'rejected_detections.csv')
    assert accepted.source_row.tolist() == [1, 2, 4]
    assert accepted.track_id.tolist() == [1, 1, 1]
    assert accepted.embedding_index.tolist() == [0, 1, 2]
    assert rejected.source_row.tolist() == [0, 3, 5]
    assert 'gt_person_id' not in accepted
    np.testing.assert_array_equal(np.load(output / 'embeddings.npy'), embeddings[[1, 2, 4]])
    config = json.loads((output / 'config.json').read_text())
    assert (config['input_detections'], config['detections'], config['rejected_detections']) == (6, 3, 3)


def test_weak_observation_does_not_change_appearance(tracker, monkeypatch, tmp_path):
    vectors = np.array([[1., 0.], [.8, .6], [.45, np.sqrt(1 - .45**2)]])
    output = run_tracker(tracker, monkeypatch, tmp_path,
                         dict(frame_index=[0, 1, 2], confidence=[.9, .15, .15]), vectors, alpha=1)
    assert pd.read_csv(output / 'observations.csv').source_row.tolist() == [0, 1]
    assert pd.read_csv(output / 'rejected_detections.csv').source_row.tolist() == [2]


def test_all_weak_input_exports_empty_consistent_outputs(tracker, monkeypatch, tmp_path):
    output = run_tracker(tracker, monkeypatch, tmp_path,
                         dict(frame_index=[0, 1], confidence=[.1, .1]), np.ones((2, 2)))
    assert pd.read_csv(output / 'observations.csv').empty
    assert pd.read_csv(output / 'tracks_summary.csv').empty
    assert np.load(output / 'embeddings.npy').shape == (0, 2)


def test_expired_track_does_not_reuse_identity(tracker, monkeypatch, tmp_path):
    output = run_tracker(tracker, monkeypatch, tmp_path,
                         dict(frame_index=[0, 5], confidence=[.9, .9]), np.ones((2, 2)))
    assert pd.read_csv(output / 'observations.csv').track_id.tolist() == [1, 2]


def test_invalid_confidence_rejected_before_matching(tracker, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='confidence must be finite'):
        run_tracker(tracker, monkeypatch, tmp_path,
                    dict(frame_index=[0], confidence=[np.nan]), np.ones((1, 2)))


def test_split_selection_preserves_source_rows_and_resets_array_indices(tracker, monkeypatch, tmp_path):
    embeddings = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
    output = run_tracker(tracker, monkeypatch, tmp_path,
                         dict(frame_index=[0, 1, 2, 3], confidence=[.9] * 4), embeddings,
                         selected_indices=[2, 3])
    accepted = pd.read_csv(output / 'observations.csv')
    assert accepted.source_row.tolist() == [2, 3]
    assert accepted.track_id.tolist() == [1, 1]
    np.testing.assert_array_equal(np.load(output / 'embeddings.npy'), embeddings[2:])
