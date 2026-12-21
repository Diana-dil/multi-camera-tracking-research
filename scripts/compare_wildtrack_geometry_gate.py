"""Factorial ablation of cross-camera geometry on the frozen WILDTRACK development run."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from associate_wildtrack_global_tracks import match_frame, normalize_embeddings
from evaluate_wildtrack_ground_tracking import annotation_paths, evaluate_identity, fuse_observations
from run_global_geometry_baseline import (
    COLUMNS, ROOT, RUN, XY, GlobalGeometryTracker, evaluate_image_ids,
    matched_ground_truth_people,
)
from mct_research.wildtrack_integrity import select_frames, validate_frame_rows

CAMERAS = ['C1', 'C3']
GEOMETRY_SCALE_M = 2.0
ACCEPTANCE_COST = 0.5
TRACKER_SETTINGS = dict(local_continuity=True, link_radius=2.0, allow_unmatched=True)
VARIANTS = (
    ('appearance_ungated', 1.0, False),
    ('appearance_gated', 1.0, True),
    ('fusion_ungated', 0.75, False),
    ('fusion_gated', 0.75, True),
)
PAIR_KEYS = ['frame_index', 'track_a', 'track_b']
CASE_COLUMNS = ['frame_index', 'source_row', 'track_id', 'global_id', 'person', *XY]


def load_replay_inputs(run_dir, manifest, frames):
    path = run_dir / 'global/global_observations.csv'
    raw = pd.read_csv(path, usecols=COLUMNS + ['embedding_index'], dtype={'frame_name': str})
    data = validate_frame_rows(raw, manifest)
    data = data.rename(columns={'embedding_index': 'local_embedding_index'})
    if (set(data.frame_index) != set(frames.frame_ordinal) or set(data.camera_id) != set(CAMERAS)
            or data.source_row.duplicated().any()):
        raise ValueError('Expected the complete C1/C3 development cache with unique source rows')
    features = {}
    files = [path]
    for camera in CAMERAS:
        file = run_dir / camera / 'embeddings.npy'
        values = np.load(file, allow_pickle=False)
        indices = data.loc[data.camera_id == camera, 'local_embedding_index'].to_numpy()
        if (values.ndim != 2 or not np.isfinite(values).all()
                or not np.array_equal(np.sort(indices), np.arange(len(values)))):
            raise ValueError(f'Invalid embedding file or index mapping for {camera}')
        features[camera] = normalize_embeddings(values.astype(np.float32))
        files.append(file)
    return data.sort_values(['camera_id', 'source_row']), features, files


def replay(data, frames, features, alpha, gate):
    # For ungated experiment links, keep only a bound above the cache's full spatial extent.
    # The trajectory linker still uses exactly the same motion gates as the baseline.
    span = data[XY].max() - data[XY].min()
    validation_bound = GEOMETRY_SCALE_M if gate else max(GEOMETRY_SCALE_M, float(np.linalg.norm(span)) + 1)
    tracker = GlobalGeometryTracker(pair_radius=validation_bound, **TRACKER_SETTINGS)
    predictions, selected_pairs = [], []
    groups = dict(tuple(data.groupby('frame_index')))
    for frame in frames.frame_ordinal:
        rows = groups[frame]
        pairs = match_frame(
            rows[rows.camera_id == 'C1'], rows[rows.camera_id == 'C3'],
            features['C1'], features['C3'], alpha=alpha, geometry_threshold=GEOMETRY_SCALE_M,
            acceptance_cost=ACCEPTANCE_COST, apply_geometry_gate=gate,
        )
        links = [(match['track_a'], match['track_b']) for match in pairs]
        prediction, _ = tracker.update(frame, rows, links=links)
        predictions.append(prediction)
        selected_pairs.extend(pairs)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(
        selected_pairs, columns=['frame_name', *PAIR_KEYS, 'similarity', 'distance_m', 'cost'])


def pair_cases(predictions, person_by_source):
    checked = predictions.assign(person=predictions.source_row.map(person_by_source).astype('Int64'))
    left, right = (checked.loc[checked.camera_id == camera, CASE_COLUMNS] for camera in CAMERAS)
    accepted = left.merge(right, on=['frame_index', 'global_id'], suffixes=('_c1', '_c3'), validate='one_to_one')
    resolved = accepted[['person_c1', 'person_c3']].notna().all(axis=1)
    accepted['case'] = 'unresolved'
    accepted.loc[resolved & accepted.person_c1.eq(accepted.person_c3), 'case'] = 'correct_merge'
    accepted.loc[resolved & accepted.person_c1.ne(accepted.person_c3), 'case'] = 'wrong_merge'
    shared = left.dropna(subset='person').merge(
        right.dropna(subset='person'), on=['frame_index', 'person'],
        suffixes=('_c1', '_c3'), validate='one_to_one')
    split = shared[shared.global_id_c1.ne(shared.global_id_c3)].copy()
    split['case'] = 'missed_merge'
    split['person_c1'] = split['person_c3'] = split.pop('person')
    cases = pd.concat([accepted, split], ignore_index=True)
    cases['distance_m'] = np.hypot(cases.ground_x_m_c1 - cases.ground_x_m_c3,
                                  cases.ground_y_m_c1 - cases.ground_y_m_c3)
    counts = {name: int(cases.case.eq(name).sum()) for name in
              ('correct_merge', 'wrong_merge', 'unresolved', 'missed_merge')}
    return cases, dict(jointly_detected=len(shared), selected_pairs=len(accepted), **counts,
                       splits_over_2m=int((cases.case.eq('missed_merge') & cases.distance_m.gt(GEOMETRY_SCALE_M)).sum()),
                       wrong_merges_over_2m=int((cases.case.eq('wrong_merge') & cases.distance_m.gt(GEOMETRY_SCALE_M)).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv')
    parser.add_argument('--annotations', type=Path, required=True, help='WILDTRACK annotations folder or ZIP')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest, dtype={'frame_name': str})
    frames = select_frames(manifest, 'development')
    if frames.frame_ordinal.tolist() != list(range(320)):
        raise ValueError('Expected exactly the 320 development timestamps')
    data, features, files = load_replay_inputs(args.run_dir, manifest, frames)
    gt_path = args.run_dir/'identity/ground_truth_camera_slots.csv'
    cached_path = args.run_dir/'global/frame_matches.csv'
    gt = pd.read_csv(gt_path)
    cached = pd.read_csv(cached_path)
    person_by_source = matched_ground_truth_people(data, gt).set_axis(data.source_row)
    files.extend([gt_path, cached_path, args.manifest])
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        'split': 'development', 'cameras': CAMERAS,
        'observations': len(data), 'timestamps': len(frames),
        'cost_scale_m': GEOMETRY_SCALE_M, 'acceptance_cost': ACCEPTANCE_COST,
        'tracker_settings': TRACKER_SETTINGS,
        'case_scope': 'GT for pair cases matched per image at IoU >= 0.5; counts are person-timestamps and selected pair-timestamps',
        'input_sha256': {str(path.relative_to(args.run_dir) if path.is_relative_to(args.run_dir) else path.name):
                         hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        'runs': {},
    }
    with TemporaryDirectory() as temporary:
        paths = annotation_paths(args.annotations, Path(temporary), frames.frame_name)
        frames = frames.assign(annotation_path=paths)
        digest = hashlib.sha256()
        for path in paths:
            digest.update(path.read_bytes())
        report['annotations_in_frame_order_sha256'] = digest.hexdigest()
        for name, alpha, gate in VARIANTS:
            predictions, pairs = replay(data, frames, features, alpha, gate)
            if name == 'fusion_gated':
                expected = cached[PAIR_KEYS].sort_values(PAIR_KEYS).reset_index(drop=True)
                actual = pairs[PAIR_KEYS].sort_values(PAIR_KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(expected, actual)
                report['gated_fusion_reproduces_cached_pairs'] = len(actual)
            cases, counts = pair_cases(predictions, person_by_source)
            tracks = fuse_observations(predictions, manifest, CAMERAS)
            ground_identity, _ = evaluate_identity(frames, tracks, 'C1+C3')
            cases.to_csv(args.output/f'{name}_cases.csv', index=False)
            pairs.to_csv(args.output/f'{name}_pairs.csv', index=False)
            report['runs'][name] = dict(
                alpha=alpha, apply_geometry_gate=gate, **counts,
                image_identity=evaluate_image_ids(predictions, gt), ground_identity=ground_identity,
            )
    serialized = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (args.output/'comparison.json').write_text(serialized, encoding='utf-8')
    print(serialized, end='')


if __name__ == '__main__':
    main()
