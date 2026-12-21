"""Fuse observed global tracks and measure their ground-plane identity on WILDTRACK."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from evaluate_wildtrack_ground_detection import (
    PROTOCOL_ID, X_MIN, X_MAX, Y_MIN, Y_MAX,
    camera_universe, evaluate as evaluate_detection, in_support, load_gt,
)
from mct_research.wildtrack_integrity import _integers, select_frames, validate_frame_rows
from mct_research.wildtrack_matching import threshold_aware_assignment

ROOT = Path(__file__).resolve().parents[1]
ID_RADIUS_M = 1.0
GROUND = ['x_m', 'y_m']


def fuse_observations(rows, manifest, cameras):
    """Average simultaneous measured positions, with at most one from each camera."""
    rows = validate_frame_rows(rows, manifest).copy()
    rows['global_id'] = _integers(rows.global_id, 'global_id')
    rows['source_row'] = _integers(rows.source_row, 'source_row')
    rows[['ground_x_m', 'ground_y_m']] = rows[['ground_x_m', 'ground_y_m']].apply(pd.to_numeric)
    if not np.isfinite(rows[['ground_x_m', 'ground_y_m']].to_numpy(dtype=float)).all():
        raise ValueError('Ground coordinates must be finite')
    if not rows.camera_id.isin(cameras).all():
        raise ValueError('Observation outside the selected cameras')
    if (rows.source_row < 0).any() or rows.source_row.duplicated().any():
        raise ValueError('Expected unique nonnegative source_row values')
    if rows.duplicated(['frame_index', 'global_id', 'camera_id']).any():
        raise ValueError('A global ID has multiple observations in one camera at the same time')
    rows = rows.sort_values(['frame_index', 'global_id', 'camera_id'])
    return (rows.groupby(['frame_index', 'frame_name', 'global_id'], as_index=False)
            .agg(x_m=('ground_x_m', 'mean'), y_m=('ground_y_m', 'mean'),
                 camera_count=('camera_id', 'size'), cameras=('camera_id', ' '.join),
                 source_rows=('source_row', lambda ids: ' '.join(ids.astype(str)))))


def evaluate_identity(frames, tracks, universe):
    """Use every eligible (strict radius) overlap for the global identity assignment."""
    tracks = tracks[in_support(tracks.x_m, tracks.y_m)]
    gt_by_frame = {
        frame.frame_index: pd.DataFrame(load_gt(Path(frame.annotation_path), universe),
                                        columns=['person_id', *GROUND])
        for frame in frames.rename(columns={'frame_ordinal': 'frame_index'}).itertuples(index=False)
    }
    pred_by_frame = dict(tuple(tracks.groupby('frame_index')))
    pred_ids = {value: i for i, value in enumerate(sorted(tracks.global_id.unique()))}
    gt_ids = {value: i for i, value in enumerate(sorted({
        value for group in gt_by_frame.values() for value in group.person_id
    }))}
    hits = np.zeros((len(pred_ids), len(gt_ids)), dtype=np.int64)
    frame_matches = []
    for ordinal, gt in gt_by_frame.items():
        pred = pred_by_frame.get(ordinal, tracks.iloc[:0])
        distances = cdist(pred[GROUND].to_numpy(dtype=float), gt[GROUND].to_numpy(dtype=float))
        p, g = np.nonzero(distances < ID_RADIUS_M)
        # Each (global ID, person ID) cell can receive at most one hit in this frame.
        if p.size:
            hits[pred.global_id.map(pred_ids).to_numpy()[p], gt.person_id.map(gt_ids).to_numpy()[g]] += 1
        for i, j, distance in threshold_aware_assignment(distances, ID_RADIUS_M):
            frame_matches.append((ordinal, int(gt.person_id.iat[j]), int(pred.global_id.iat[i]),
                                  *gt[GROUND].iloc[j], *pred[GROUND].iloc[i], distance))
    g_count = sum(len(gt) for gt in gt_by_frame.values())
    p_count = len(tracks)
    row, column = linear_sum_assignment(-hits)
    idtp = int(hits[row, column].sum())
    matches = pd.DataFrame(frame_matches, columns=[
        'frame_index', 'gt_person_id', 'global_id', 'gt_x_m', 'gt_y_m',
        'pred_x_m', 'pred_y_m', 'distance_m',
    ])
    by_person = matches.groupby('gt_person_id')
    adjacent = by_person.frame_index.diff().eq(1)
    changes = adjacent & by_person.global_id.diff().ne(0)
    return dict(radius_m=ID_RADIUS_M, gt_count=g_count, prediction_count=p_count,
                idtp=idtp, idfp=p_count - idtp, idfn=g_count - idtp,
                idf1=2 * idtp / (p_count + g_count) if p_count + g_count else None,
                adjacent_matched_transitions=int(adjacent.sum()), adjacent_id_changes=int(changes.sum())), matches


def annotation_paths(source, destination, names):
    if source.is_dir():
        return [source / f'{name}.json' for name in names]
    with ZipFile(source) as archive:
        members = {}
        for member in archive.namelist():
            file_name = Path(member.replace('\\', '/')).name
            if file_name.endswith('.json'):
                if file_name in members:
                    raise ValueError(f'Duplicate annotation basename {file_name}')
                members[file_name] = member
        paths = []
        for name in names:
            path = destination / f'{name}.json'
            path.write_bytes(archive.read(members[path.name]))
            paths.append(path)
        return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, required=True,
                        help='Global observations CSV or replay ZIP containing observations.csv')
    parser.add_argument('--annotations', type=Path, required=True, help='Annotation folder or ZIP')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv')
    parser.add_argument('--split', choices=['development', 'validation', 'test'], required=True)
    parser.add_argument('--cameras', nargs='+', default=['C1', 'C3'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    universe = camera_universe(args.cameras)
    manifest = pd.read_csv(args.manifest, dtype={'frame_name': str})
    frames = select_frames(manifest, args.split).sort_values('frame_ordinal')
    if frames.empty or frames.frame_name.duplicated().any() or frames.frame_ordinal.duplicated().any():
        raise ValueError('Expected unique manifest names and ordinals in the selected split')
    if args.observations.suffix.lower() == '.zip':
        with ZipFile(args.observations) as archive, archive.open('observations.csv') as handle:
            observations = pd.read_csv(handle, dtype={'frame_name': str})
    else:
        observations = pd.read_csv(args.observations, dtype={'frame_name': str})
    tracks = fuse_observations(observations, manifest, args.cameras)
    tracks = tracks[tracks.frame_name.isin(frames.frame_name)].reset_index(drop=True)
    with TemporaryDirectory() as temporary:
        paths = annotation_paths(args.annotations, Path(temporary), frames.frame_name)
        frames = frames.assign(annotation_path=paths)
        manifest.loc[frames.index, 'annotation_path'] = paths
        detection, per_frame, _ = evaluate_detection(
            manifest, tracks.assign(prediction_id=tracks.global_id), args.split, args.cameras)
        identity, matches = evaluate_identity(frames, tracks, universe)
        annotation_hash = hashlib.sha256()
        for path in paths:
            annotation_hash.update(path.read_bytes())
    summary = dict(protocol_id=PROTOCOL_ID, split=args.split, cameras=args.cameras,
                   frames=len(frames), source_observations=int(tracks.camera_count.sum()),
                   fused_points=len(tracks), multi_camera_points=int(tracks.camera_count.gt(1).sum()),
                   aoi_bounds_m={'x_min': X_MIN, 'x_max_exclusive': X_MAX,
                                 'y_min': Y_MIN, 'y_max_exclusive': Y_MAX},
                   inputs={'observations': args.observations.name,
                           'observations_sha256': hashlib.sha256(args.observations.read_bytes()).hexdigest(),
                           'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                           'annotation_contents_in_frame_order_sha256': annotation_hash.hexdigest()},
                   detection=json.loads(detection.to_json(orient='records'))[0],
                   identity=identity)
    args.output.mkdir(parents=True, exist_ok=False)
    tracks.to_csv(args.output / 'ground_tracks.csv', index=False)
    per_frame.to_csv(args.output / 'detection_per_frame.csv', index=False)
    matches.to_csv(args.output / 'position_matches_1m.csv', index=False)
    report = json.dumps(summary, indent=2, allow_nan=False) + '\n'
    (args.output / 'summary.json').write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
