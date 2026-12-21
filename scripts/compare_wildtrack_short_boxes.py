"""Development replay for one causal correction of a suddenly shortened person box."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from audit_wildtrack_footpoints import ground_to_image_matrix, transform_planar
from compare_wildtrack_geometry_gate import CAMERAS, load_replay_inputs, pair_cases, replay
from evaluate_wildtrack_ground_tracking import annotation_paths, evaluate_identity, fuse_observations
from mct_research.wildtrack_integrity import select_frames
from mct_research.wildtrack_projection import load_calibration
from run_global_geometry_baseline import ROOT, RUN, XY, evaluate_image_ids, matched_ground_truth_people


def adjust(rows, matrix):
    rows = rows.sort_values(['track_id', 'frame_index']).copy()
    height = rows.y2 - rows.y1
    history = rows.assign(height=height).groupby('track_id')
    previous = history.height.shift()
    # Require a recent full-height observation with a stable top edge.
    use = (history.frame_index.diff().eq(1) & height.lt(.75 * previous)
           & history.y1.diff().abs().lt(.15 * previous))
    pixels = pd.DataFrame({'u': (rows.x1 + rows.x2) / 2, 'v': rows.y1 + previous})
    rows.loc[use, XY] = transform_planar(np.linalg.inv(matrix), pixels.loc[use])
    return rows, int(use.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrations', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest_path = ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv'
    manifest = pd.read_csv(manifest_path, dtype={'frame_name': str})
    frames = select_frames(manifest, 'development')
    rows, features, files = load_replay_inputs(RUN, manifest, frames)
    gt_path = RUN/'identity/ground_truth_camera_slots.csv'
    gt = pd.read_csv(gt_path)
    people = matched_ground_truth_people(rows, gt).set_axis(rows.source_row)
    corrected, count = [], {}
    for camera in CAMERAS:
        data = rows[rows.camera_id.eq(camera)]
        matrix = ground_to_image_matrix(*load_calibration(args.calibrations, camera))
        uv = np.column_stack(((data.x1 + data.x2) / 2, data.y2))
        np.testing.assert_allclose(transform_planar(np.linalg.inv(matrix), uv), data[XY], atol=1e-6, rtol=0)
        adjusted, count[camera] = adjust(data, matrix)
        corrected.append(adjusted)
    result = {'split': 'development', 'adjusted_rows': count, 'input_sha256': {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [manifest_path, gt_path, *files]}, 'runs': {}}
    with TemporaryDirectory() as tmp:
        paths = annotation_paths(args.annotations, Path(tmp), frames.frame_name)
        frames = frames.assign(annotation_path=paths)
        for name, data in [('baseline', rows), ('previous_height', pd.concat(corrected))]:
            pred, _ = replay(data, frames, features, alpha=.75, gate=True)
            _, cases = pair_cases(pred, people)
            identity, _ = evaluate_identity(frames, fuse_observations(pred, manifest, CAMERAS), 'C1+C3')
            result['runs'][name] = dict(pairs=cases, image=evaluate_image_ids(pred, gt), ground=identity)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
