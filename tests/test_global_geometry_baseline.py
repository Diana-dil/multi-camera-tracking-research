import importlib.util
from pathlib import Path

import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('geometry_baseline', Path(__file__).resolve().parents[1]
                                             / 'scripts/run_global_geometry_baseline.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(cameras, positions):
    return pd.DataFrame(dict(camera_id=cameras, source_row=range(len(cameras)),
                             ground_x_m=positions, ground_y_m=[0.] * len(cameras)))


def test_current_two_camera_matches_and_expiration():
    tracker = module.GlobalGeometryTracker()
    rows = sample(['C1', 'C3', 'C1'], [0., 0.1, 5.])
    first, centers = tracker.update(0, rows)
    assert len(centers) == 2
    assert first.loc[first.source_row.isin([0, 1]), 'global_id'].nunique() == 1
    original_id = first.loc[first.source_row == 0, 'global_id'].item()
    tracker.update(1, rows.iloc[:0])
    next_rows, _ = tracker.update(2, sample(['C3'], [0.5]))
    assert next_rows.global_id.item() == original_id
    later, _ = tracker.update(6, sample(['C3'], [0.5]))
    assert later.global_id.item() != original_id
    with pytest.raises(ValueError, match='timestamps'):
        tracker.update(5, rows)


def test_strict_pair_gate_and_unique_assignments():
    tracker = module.GlobalGeometryTracker()
    rows, _ = tracker.update(0, sample(['C1', 'C3'], [0., 2.]))
    assert rows.global_id.nunique() == 2
    rows, _ = tracker.update(1, sample(['C1', 'C1'], [0.2, 0.3]))
    assert rows.global_id.nunique() == 2


def test_local_ids_can_resolve_crossing_but_cannot_override_gate():
    tracker = module.GlobalGeometryTracker(local_continuity=True)
    a = sample(['C1','C1'], [0., 1.]).assign(track_id=[10, 11])
    before, _ = tracker.update(0, a)
    after, _ = tracker.update(1, a.assign(ground_x_m=[0.65, 0.35]))
    assert list(before.global_id) == list(after.global_id)
    outlier, _ = tracker.update(2, a.iloc[:1].assign(ground_x_m=20.))
    assert outlier.global_id.item() not in set(before.global_id)
