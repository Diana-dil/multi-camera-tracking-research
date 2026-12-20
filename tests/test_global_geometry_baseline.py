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


def test_velocity_preserves_identity_through_crossing_inside_gate():
    tracker = module.GlobalGeometryTracker(motion=True)
    def step(t, xy):
        rows, _ = tracker.update(t, sample(['C1', 'C1'], xy))
        return list(rows.global_id)
    ids = step(0, [0., 2.])
    assert step(1, [0.7, 1.3]) == ids
    assert step(2, [1.2, 0.8]) == ids


def test_unique_recent_link_has_priority_over_unlinked_nearby_detection():
    tracker = module.GlobalGeometryTracker(reserve_links=True)
    old, _ = tracker.update(0, sample(['C1'], [0.]).assign(track_id=[42]))
    new, _ = tracker.update(1, sample(['C1','C1'], [0.01, 0.6]).assign(track_id=[7,42]))
    assert new.loc[new.track_id == 42, 'global_id'].item() == old.global_id.item()
    assert new.global_id.nunique() == 2


def test_relaxed_gate_only_for_linked_person_and_camera():
    for camera, local, expected in [('C1', 7, True), ('C3', 7, False), ('C1', 8, False)]:
        tracker = module.GlobalGeometryTracker(link_radius=2., allow_unmatched=True)
        before, _ = tracker.update(0, sample(['C1'], [0.]).assign(track_id=7))
        after, _ = tracker.update(1, sample([camera], [1.6]).assign(track_id=local))
        assert (before.global_id.item() == after.global_id.item()) == expected


def test_reid_prefers_visual_match_over_closer_impostor():
    import numpy as np
    rows = sample(['C1', 'C3', 'C3'], [0., .1, .6]).assign(
        track_id=[10, 22, 33], frame_name='00000000', frame_index=0,
        local_embedding_index=[0, 1, 0])
    features = {'C1': np.array([[1., 0.]]), 'C3': np.eye(2)}
    online, _ = module.GlobalGeometryTracker().update(0, rows, features=features)
    saved, _ = module.GlobalGeometryTracker().update(0, rows, links=[(10, 33)])
    assert online.global_id.tolist() == saved.global_id.tolist() == [1, 2, 1]
    with pytest.raises(ValueError, match='one-to-one'):
        module.GlobalGeometryTracker().update(0, rows, links=[(10, 33), (10, 22)])
    singles, _ = module.GlobalGeometryTracker().update(0, rows, links=[])
    assert singles.global_id.nunique() == 3


def test_pair_diagnostic_keeps_unmatched_boxes_separate_from_wrong_ids():
    pred = pd.DataFrame({'camera_id': ['C1', 'C3'] * 3, 'global_id': [1,1,2,2,3,3],
                         'track_id': [9,8,9,8,9,8], 'source_row': range(6),
                         'frame_index': [0,0,1,1,2,2], 'x1': 0, 'x2': 10, 'y1': 0, 'y2': 10})
    gt = pred.iloc[:5].copy()
    gt['frame_index'] = range(5)
    gt['track_id'] = [40,40,40,41,40]
    result = module.association_diagnostics(pred, gt)
    assert (result['same_person'], result['different_people'], result['unresolved']) == (1, 1, 1)
    assert result['global_changes_same_local'] == result['adjacent_transitions'] == 2


def test_recovery_requires_unique_unexpired_dormant_id():
    def label_after(positions, elapsed):
        tracker = module.GlobalGeometryTracker(recovery_window=10)
        first, _ = tracker.update(0, sample(['C1'] * len(positions), positions))
        returned, _ = tracker.update(elapsed, sample(['C3'], [0.]))
        return returned.global_id.item() in set(first.global_id)

    assert label_after([0.], 4)
    assert not label_after([0., 0.5], 4)
    assert not label_after([0.], 11)


def test_recovery_iou_uses_same_camera():
    for camera, x, expected in [('C1', 1., True), ('C1', 30., False), ('C3', 1., False)]:
        tracker = module.GlobalGeometryTracker(recovery_window=10, recovery_iou=0.5)
        old = sample(['C1'], [0.]).assign(x1=0., y1=0., x2=10., y2=10.)
        first, _ = tracker.update(0, old)
        returned, _ = tracker.update(5, old.assign(camera_id=camera, x1=x, x2=x+10.))
        assert (first.global_id.item() == returned.global_id.item()) == expected


def test_active_track_keeps_priority_over_recovery():
    tracker = module.GlobalGeometryTracker(recovery_window=10)
    first, _ = tracker.update(0, sample(['C1', 'C1'], [0., 0.8]))
    tracker.update(1, sample(['C1'], [0.8]))
    returned, _ = tracker.update(4, sample(['C1'], [0.1]))
    assert returned.global_id.item() == first.global_id.iloc[1]
    assert not tracker.recoveries


def test_new_pair_with_conflicting_recent_ids_requires_consecutive_confirmation():
    tracker = module.GlobalGeometryTracker(local_continuity=True, confirm_conflicting_pairs=True)
    rows = sample(['C1', 'C3'], [0., 0.1]).assign(track_id=[42, 44])
    initial, _ = tracker.update(0, rows, links=[])
    tentative, _ = tracker.update(1, rows, links=[(42, 44)])
    assert tentative.global_id.tolist() == initial.global_id.tolist()
    assert len(tracker.deferred_pairs) == 1
    confirmed, _ = tracker.update(2, rows, links=[(42, 44)])
    assert confirmed.global_id.nunique() == 1


def test_switch_audit_marks_merge_and_split(tmp_path):
    rows = pd.DataFrame({
        'frame_index': [0, 0, 0, 1, 1, 1], 'camera_id': ['C1', 'C1', 'C3'] * 2,
        'track_id': [10, 11, 20] * 2, 'global_id': [1, 2, 1, 1, 2, 2],
    })
    changes = rows.iloc[[-1]].assign(previous_global_id=1)
    output = tmp_path / 'changes.csv'
    module.write_switch_audit(rows, changes, output)
    assert pd.read_csv(output)[['merges_prior_ids', 'splits_prior_id']].iloc[0].tolist() == [True, True]
