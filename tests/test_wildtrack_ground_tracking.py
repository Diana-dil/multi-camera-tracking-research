import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('ground_tracking', SCRIPTS / 'evaluate_wildtrack_ground_tracking.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_fusion_preserves_lineage_and_rejects_camera_collisions():
    manifest = pd.DataFrame({'frame_name': ['00000000'], 'frame_ordinal': [0]})
    observations = pd.DataFrame({
        'frame_name': ['00000000'] * 2, 'global_id': [8, 8], 'camera_id': ['C3', 'C1'],
        'source_row': [4, 9], 'ground_x_m': [2.0, 4.0], 'ground_y_m': [0.0, 2.0],
    })
    track = module.fuse_observations(observations, manifest, ['C1', 'C3']).iloc[0]
    assert (track.x_m, track.y_m, track.camera_count, track.source_rows) == (3.0, 1.0, 2, '9 4')
    with pytest.raises(ValueError, match='multiple observations'):
        module.fuse_observations(observations.assign(camera_id='C1'), manifest, ['C1', 'C3'])


def test_ground_identity_penalizes_splits_and_ignores_points_outside_aoi(tmp_path):
    frames = pd.DataFrame({'frame_ordinal': [0, 1], 'annotation_path': [tmp_path/'0.json', tmp_path/'1.json']})
    annotation = [{'personID': 1, 'positionID': 480*360+120, 'views': [
        {'viewNum': 0, 'xmin': 0, 'ymin': 0, 'xmax': 10, 'ymax': 10},
    ]}]
    for path in frames.annotation_path:
        path.write_text(json.dumps(annotation), encoding='utf-8')
    tracks = pd.DataFrame({'frame_index': [0, 1, 1], 'global_id': [6, 8, 9],
                           'x_m': [0., 0., 9.], 'y_m': [0., 0., 0.]})
    identity, matches = module.evaluate_identity(frames, tracks, 'C1+C3')
    assert (identity['idtp'], identity['idfp'], identity['idfn'], identity['idf1']) == (1, 1, 1, .5)
    assert identity['adjacent_id_changes'] == 1
    assert matches.distance_m.eq(0).all()
    boundary = tracks.assign(x_m=[1., 1., 9.])
    assert module.evaluate_identity(frames, boundary, 'C1+C3')[0]['idtp'] == 0


def test_identity_assignment_can_use_non_nearest_admissible_matches(tmp_path):
    frames = pd.DataFrame({'frame_ordinal': [0, 1], 'annotation_path': [tmp_path/'0.json', tmp_path/'1.json']})
    view = {'viewNum': 0, 'xmin': 0, 'ymin': 0, 'xmax': 10, 'ymax': 10}
    annotation = [{'personID': i, 'positionID': 480*360+col, 'views': [view]}
                  for i, col in [(1,120), (2,136)]]
    for path in frames.annotation_path:
        path.write_text(json.dumps(annotation), encoding='utf-8')
    tracks = pd.DataFrame({'frame_index': [0, 0, 1, 1], 'global_id': [6, 8, 6, 8],
                           'x_m': [0., .4, .4, 0.], 'y_m': [0., 0., 0., 0.]})
    identity, matches = module.evaluate_identity(frames, tracks, 'C1+C3')
    assert identity['idf1'] == 1.
    assert identity['adjacent_id_changes'] == 2
    assert matches.distance_m.max() < 1e-9
