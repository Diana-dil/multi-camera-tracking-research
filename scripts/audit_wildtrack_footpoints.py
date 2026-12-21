"""Measure how bbox footpoints affect C1/C3 projection on WILDTRACK development."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from evaluate_wildtrack_ground_tracking import annotation_paths
from mct_research.wildtrack_geometry import position_id_to_world_m
from mct_research.wildtrack_integrity import select_frames, validate_frame_rows
from mct_research.wildtrack_projection import CAMERA_CALIBRATION_NAMES, load_calibration
from run_global_geometry_baseline import ROOT, RUN, matched_ground_truth_people

CAMERAS = ('C1', 'C3')
FRAME_WIDTH_PX, FRAME_HEIGHT_PX = 1920, 1080
EDGE_MARGIN_PX = 12
GATE_M = 2.0
PIXEL_GAP_PX = 25
VARIANTS = {'baseline': ('foot_u', 'foot_v'),
            'oracle_u': ('gt_u', 'foot_v'), 'oracle_v': ('foot_u', 'gt_v')}


def transform_planar(matrix, points):
    xy = np.asarray(points, dtype=float)
    projected = np.column_stack((xy, np.ones(len(xy)))) @ matrix.T
    if not np.isfinite(projected).all() or (np.abs(projected[:, 2]) < 1e-10).any():
        raise ValueError('Non-finite projection or point too close to the projection horizon')
    return projected[:, :2] / projected[:, 2:]


def ground_to_image_matrix(camera_matrix, rvec, tvec):
    """Map ground XY in metres to undistorted pixels using the centimetre calibration."""
    rotation = Rotation.from_rotvec(np.ravel(rvec)).as_matrix()
    return camera_matrix @ np.column_stack((100.0 * rotation[:, :2], np.ravel(tvec)))


def load_positions(paths):
    rows = []
    digest = hashlib.sha256()
    for path in paths:
        raw = path.read_bytes()
        digest.update(raw)
        for person in json.loads(raw):
            xy = position_id_to_world_m(person['positionID'])[:2]
            rows.append((path.stem, int(person['personID']), *xy))
    return pd.DataFrame(rows, columns=['frame_name', 'person', 'gt_x', 'gt_y']), digest.hexdigest()


def diagnose_camera(rows, truth, matrix):
    inv = np.linalg.inv(matrix)
    measured = transform_planar(inv, rows[['foot_u', 'foot_v']])
    residual = np.linalg.norm(measured - rows[['ground_x_m', 'ground_y_m']].to_numpy(), axis=1)
    max_residual = float(residual.max())
    if not np.isfinite(max_residual) or max_residual > 1e-6:
        raise ValueError('Calibration fails to reproduce the cached projection')

    matched = rows.dropna(subset=['person']).merge(
        truth, on=['frame_name', 'person'], validate='one_to_one', how='left')
    if matched[['gt_x', 'gt_y']].isna().any().any():
        raise ValueError('Image match references a person absent from the ground annotations')
    ground = matched[['gt_x', 'gt_y']].to_numpy()
    matched[['gt_u', 'gt_v']] = transform_planar(matrix, ground)
    matched['vertical_error_px'] = matched.foot_v - matched.gt_v
    matched['horizontal_error_px'] = matched.foot_u - matched.gt_u
    matched['near_bottom'] = matched.y2.ge(FRAME_HEIGHT_PX - EDGE_MARGIN_PX)
    matched['near_edge'] = (matched.near_bottom | matched.x1.le(EDGE_MARGIN_PX)
                            | matched.x2.ge(FRAME_WIDTH_PX - EDGE_MARGIN_PX) | matched.y1.le(EDGE_MARGIN_PX))
    matched['gt_v_outside_frame'] = matched.gt_v.lt(0) | matched.gt_v.ge(FRAME_HEIGHT_PX)
    for name, columns in VARIANTS.items():
        position = transform_planar(inv, matched[list(columns)])
        matched[[f'{name}_x', f'{name}_y']] = position
        matched[f'{name}_error_m'] = np.linalg.norm(position - ground, axis=1)
    summary = {
        'observations': len(rows), 'gt_matched_observations': len(matched),
        'cache_max_residual_m': max_residual,
        'median_error_m': {name: median_or_none(matched[f'{name}_error_m']) for name in VARIANTS},
    }
    return matched, summary


def diagnose_pairs(left, right):
    columns = ['frame_index', 'frame_name', 'person', 'track_id', 'source_row',
               'x1', 'y1', 'x2', 'y2', 'foot_u', 'foot_v', 'gt_u', 'gt_v', 'gt_x', 'gt_y',
               'near_bottom', 'near_edge', 'gt_v_outside_frame', 'vertical_error_px', 'horizontal_error_px']
    columns.extend(f'{name}_{suffix}' for name in VARIANTS for suffix in ('x', 'y', 'error_m'))
    pairs = left[columns].merge(right[columns], on=['frame_index', 'frame_name', 'person'],
                                suffixes=('_c1', '_c3'), validate='one_to_one')
    for name in VARIANTS:
        pairs[f'{name}_distance_m'] = np.hypot(pairs[f'{name}_x_c1'] - pairs[f'{name}_x_c3'],
                                              pairs[f'{name}_y_c1'] - pairs[f'{name}_y_c3'])
    pairs['either_near_edge'] = pairs.near_edge_c1 | pairs.near_edge_c3
    pairs['either_near_bottom'] = pairs.near_bottom_c1 | pairs.near_bottom_c3
    pairs['either_gt_v_outside_frame'] = pairs.gt_v_outside_frame_c1 | pairs.gt_v_outside_frame_c3
    pairs['either_foot_above_gt_by_more_than_25px'] = (
        pairs[['vertical_error_px_c1', 'vertical_error_px_c3']].min(axis=1).lt(-PIXEL_GAP_PX)
    )
    return pairs


def median_or_none(values):
    return None if values.empty else float(values.median())


def summarize_pairs(pairs):
    return {
        'pairs': len(pairs),
        'near_either_image_edge': int(pairs.either_near_edge.sum()),
        'near_either_bottom_edge': int(pairs.either_near_bottom.sum()),
        'gt_projected_v_outside_either_image': int(pairs.either_gt_v_outside_frame.sum()),
        'foot_above_projected_gt_by_more_than_25px': int(pairs.either_foot_above_gt_by_more_than_25px.sum()),
        'median_separation_m': {name: median_or_none(pairs[f'{name}_distance_m']) for name in VARIANTS},
        'within_gate': {name: int(pairs[f'{name}_distance_m'].le(GATE_M).sum()) for name in VARIANTS},
        'median_projection_error_m': {
            camera: median_or_none(pairs[f'baseline_error_m_{camera.lower()}']) for camera in CAMERAS
        },
        'median_vertical_error_px': {
            camera: median_or_none(pairs[f'vertical_error_px_{camera.lower()}']) for camera in CAMERAS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--manifest', type=Path, default=ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv')
    parser.add_argument('--annotations', type=Path, required=True, help='Annotation folder or ZIP')
    parser.add_argument('--calibrations', type=Path, required=True, help='WILDTRACK calibration directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest, dtype={'frame_name': str})
    frames = select_frames(manifest, 'development')
    cached = args.run_dir/'global/global_observations.csv'
    bbox_gt = args.run_dir/'identity/ground_truth_camera_slots.csv'
    observations = validate_frame_rows(pd.read_csv(cached, dtype={'frame_name': str}), manifest)
    if (set(observations.frame_index) != set(range(320)) or frames.frame_ordinal.tolist() != list(range(320))
            or observations.source_row.duplicated().any() or set(observations.camera_id) != set(CAMERAS)):
        raise ValueError('Expected unique C1/C3 observations from the 320 development timestamps')
    if not (observations.foot_u.eq((observations.x1 + observations.x2) / 2)
            & observations.foot_v.eq(observations.y2)).all():
        raise ValueError('Expected the cached bbox bottom midpoints')
    gt = pd.read_csv(bbox_gt, dtype={'frame_name': str})
    observations['person'] = matched_ground_truth_people(observations, gt).astype('Int64')
    with TemporaryDirectory() as temporary:
        paths = annotation_paths(args.annotations, Path(temporary), frames.frame_name)
        truth, annotation_digest = load_positions(paths)

    per_camera, camera_summaries, calibration_files = {}, {}, {}
    for camera in CAMERAS:
        name = CAMERA_CALIBRATION_NAMES[camera]
        for directory, filename in [('intrinsic_zero', f'intr_{name}.xml'), ('extrinsic', f'extr_{name}.xml')]:
            path = args.calibrations / directory / filename
            calibration_files[f'{directory}/{filename}'] = hashlib.sha256(path.read_bytes()).hexdigest()
        matrix = ground_to_image_matrix(*load_calibration(args.calibrations, camera))
        per_camera[camera], camera_summaries[camera] = diagnose_camera(
            observations[observations.camera_id.eq(camera)], truth, matrix)
    pairs = diagnose_pairs(per_camera['C1'], per_camera['C3'])
    over_gate = pairs.baseline_distance_m.gt(GATE_M)
    report = dict(
        split='development', cameras=list(CAMERAS), gate_m=GATE_M, frames=len(frames),
        image_shape_px=[FRAME_WIDTH_PX, FRAME_HEIGHT_PX], edge_margin_px=EDGE_MARGIN_PX,
        vertical_gap_px=PIXEL_GAP_PX,
        scope='Same GT person matched in both cameras at bbox IoU >= 0.5; no AOI filtering',
        oracle='Replace one pixel coordinate with the projected annotated ground position; diagnostic only',
        input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (args.manifest, cached, bbox_gt)},
        annotations_in_frame_order_sha256=annotation_digest,
        calibration_sha256=calibration_files, per_camera=camera_summaries,
        all_pairs=summarize_pairs(pairs),
        beyond_gate=summarize_pairs(pairs[over_gate]),
        within_gate=summarize_pairs(pairs[~over_gate]),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    pairs.sort_values(['frame_index', 'person']).to_csv(args.output/'footpoint_pairs.csv', index=False)
    summary = json.dumps(report, indent=2, allow_nan=False) + '\n'
    (args.output/'summary.json').write_text(summary, encoding='utf-8')
    print(summary, end='')


if __name__ == '__main__':
    main()
