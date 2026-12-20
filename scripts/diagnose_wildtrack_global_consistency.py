"""Review spatial disagreements in saved global observations, without GT or inference.

A distance flag is a diagnostic symptom, not a verified identity error.
Run on one saved run/split at a time. No AOI filtering or coordinate correction.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_COLUMNS = ['frame_name', 'global_id', 'camera_a', 'camera_b',
                'source_row_a', 'source_row_b', 'track_id_a', 'track_id_b',
                'distance_m', 'flagged']


def diagnose(observations: pd.DataFrame, threshold_m: float = 2.0):
    if not np.isfinite(threshold_m) or threshold_m <= 0:
        raise ValueError('threshold_m must be finite and positive')
    required = {'frame_name', 'camera_id', 'global_id', 'source_row', 'track_id',
                'ground_x_m', 'ground_y_m'}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data = observations.copy()
    if data[list(required)].isna().any().any():
        raise ValueError('Missing values in required columns')
    frames = data['frame_name'].astype(str)
    if not frames.str.fullmatch(r'\d{1,8}').all():
        raise ValueError('frame_name must contain 1-8 decimal digits')
    data['frame_name'] = frames.str.zfill(8)
    for column in ['camera_id', 'global_id', 'source_row', 'track_id']:
        data[column] = data[column].astype(str)
        if data[column].str.strip().eq('').any():
            raise ValueError(f'Empty values in {column}')
    if data.duplicated(['frame_name', 'global_id', 'camera_id']).any():
        raise ValueError('Multiple observations for one global ID in the same camera-time')
    if data.duplicated(['camera_id', 'source_row']).any():
        raise ValueError('Duplicate camera/source_row lineage')
    coords = data[['ground_x_m', 'ground_y_m']].to_numpy(dtype=float)
    if not np.isfinite(coords).all():
        raise ValueError('Non-finite ground coordinates')
    data[['ground_x_m', 'ground_y_m']] = coords
    pairs = []
    for (frame, gid), group in data.groupby(['frame_name', 'global_id'], sort=True):
        rows = group.sort_values('camera_id').to_dict('records')
        for a, b in itertools.combinations(rows, 2):
            distance = float(np.hypot(a['ground_x_m'] - b['ground_x_m'],
                                      a['ground_y_m'] - b['ground_y_m']))
            pairs.append([frame, gid, a['camera_id'], b['camera_id'],
                          a['source_row'], b['source_row'], a['track_id'], b['track_id'],
                          distance, distance > threshold_m])
    pairs = pd.DataFrame(pairs, columns=PAIR_COLUMNS)
    flagged = pairs.loc[pairs['flagged'].astype(bool)]
    summary = {
        'observations': len(data), 'timestamps_with_observations': data['frame_name'].nunique(),
        'global_ids': data['global_id'].nunique(), 'cross_camera_pairs': len(pairs),
        'cross_camera_groups': len(pairs[['frame_name', 'global_id']].drop_duplicates()),
        'threshold_m': threshold_m, 'comparison': 'distance_m > threshold_m',
        'flagged_pairs': len(flagged),
        'flagged_groups': len(flagged[['frame_name', 'global_id']].drop_duplicates()),
        'median_distance_m': float(pairs['distance_m'].median()) if len(pairs) else None,
        'max_distance_m': float(pairs['distance_m'].max()) if len(pairs) else None,
        'scope': 'All supplied observations; no GT or AOI filtering; not benchmark metrics',
        'interpretation': 'Flags may arise from association, local tracking or projection errors',
    }
    return data, pairs, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--threshold-m', type=float, default=2.0)
    parser.add_argument('--top-k', type=int, default=20)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    if args.output.exists():
        parser.error('Output already exists: choose a new directory to preserve prior results')
    # Read bytes once: hash and parsing refer to the same input snapshot.
    import io
    source = args.observations.read_bytes()
    data, pairs, summary = diagnose(pd.read_csv(io.BytesIO(source), dtype={
        'frame_name': str, 'camera_id': str, 'global_id': str,
        'source_row': str, 'track_id': str}), args.threshold_m)
    flags = pairs.loc[pairs['flagged'].astype(bool)].sort_values(
        ['distance_m', 'frame_name', 'global_id'], ascending=[False, True, True])
    selected = flags.drop_duplicates(['frame_name', 'global_id']).head(args.top_k)
    review = data.merge(selected[['frame_name', 'global_id', 'distance_m']].rename(
        columns={'distance_m': 'group_max_distance_m'}), on=['frame_name', 'global_id'])
    review = review.sort_values(['group_max_distance_m', 'frame_name', 'global_id', 'camera_id'],
                               ascending=[False, True, True, True])
    summary.update(input_path=str(args.observations), input_sha256=hashlib.sha256(source).hexdigest(),
                   review_groups=len(selected), top_k=args.top_k)
    args.output.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(args.output / 'pair_distances.csv', index=False)
    flags.to_csv(args.output / 'flagged_pairs.csv', index=False)
    review.to_csv(args.output / 'review_observations.csv', index=False)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'summary.json').write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
