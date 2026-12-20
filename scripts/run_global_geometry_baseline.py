"""Replay WILDTRACK C1/C3 development ground observations through a causal tracker."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from mct_research.wildtrack_matching import threshold_aware_assignment
from mct_research.evaluation import evaluate_tracking

RUN = ROOT / 'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'
XY = ['ground_x_m', 'ground_y_m']
COLUMNS = ['frame_index', 'frame_name', 'camera_id', 'source_row', 'track_id',
           'x1', 'y1', 'x2', 'y2', *XY]


class GlobalGeometryTracker:
    """One update per timestamp. Coordinates in metres, time in sampled ordinals."""
    def __init__(self, pair_radius=2.0, step_radius=1.0, max_gap=3, local_continuity=False, motion=False, reserve_links=False):
        if not all(np.isfinite(x) and x > 0 for x in (pair_radius, step_radius)):
            raise ValueError('Distance gates must be positive and finite')
        if max_gap < 1 or int(max_gap) != max_gap:
            raise ValueError('max_gap must be a positive integer')
        self.pair_radius = pair_radius
        self.step_radius = step_radius
        self.max_gap = max_gap
        self.active = {}
        self.motion = motion
        self.next_id = 1
        self.reserve_links = reserve_links
        self.local_continuity = local_continuity or reserve_links
        self.local_links = {}
        self.last_frame = -1

    def update(self, frame, rows):
        if frame <= self.last_frame:
            raise ValueError('Expected strictly increasing timestamps')
        rows = rows.sort_values(['camera_id', 'source_row']).reset_index(drop=True).copy()
        if not rows.camera_id.isin(['C1', 'C3']).all() or rows.source_row.duplicated().any():
            raise ValueError('Expected C1/C3 observations with unique source rows')
        xy = rows[XY].to_numpy(dtype=float)
        if not np.isfinite(xy).all():
            raise ValueError('Non-finite ground coordinates')
        left = np.flatnonzero(rows.camera_id == 'C1')
        right = np.flatnonzero(rows.camera_id == 'C3')
        pairs = threshold_aware_assignment(cdist(xy[left], xy[right]), self.pair_radius)
        groups = [[left[i], right[j]] for i, j, _ in pairs]
        paired = {index for group in groups for index in group}
        groups.extend([i] for i in range(len(rows)) if i not in paired)
        centers = np.array([xy[g].mean(axis=0) for g in groups]).reshape(-1, 2)
        self.active = {gid: state for gid, state in self.active.items()
                       if frame - state[0] <= self.max_gap}
        ids = list(self.active)
        assignments = {}
        if self.local_continuity:
            if rows.track_id.isna().any() or rows.duplicated(['camera_id', 'track_id']).any():
                raise ValueError('Expected one detection per local track and camera at each timestamp')
            self.local_links = {key: (gid, t) for key, (gid, t) in self.local_links.items()
                                if frame - t <= self.max_gap}
            keys = list(zip(rows.camera_id, rows.track_id))
        if ids and groups:
            previous = [self.active[gid][1] for gid in ids]
            gaps = np.array([frame - self.active[gid][0] for gid in ids])
            rate = cdist(previous, centers) / gaps[:, None]
            costs = rate.copy()
            if self.motion:
                velocity = np.asarray([self.active[gid][2] for gid in ids])
                forecasts = previous + gaps[:, None] * velocity
                residual_rate = cdist(forecasts, centers) / gaps[:, None]
                # Physical displacement gate stays fixed. Both observed and
                # estimated speeds are below step_radius, so eligible forecast
                # residuals are below 2 * step_radius. Scale uniformly.
                costs = np.where(rate < self.step_radius, residual_rate / 2, np.inf)
            supported = []
            if self.local_continuity:
                # Within the original motion gate, prefer a recent local-ID link.
                # The assignment still maximizes cardinality first.
                id_index = {gid: i for i, gid in enumerate(ids)}
                for j, group in enumerate(groups):
                    for index in group:
                        previous_link = self.local_links.get(keys[index])
                        if previous_link is not None and previous_link[0] in id_index:
                            i = id_index[previous_link[0]]
                            if rate[i, j] < self.step_radius:
                                base = residual_rate[i, j] / 2 if self.motion else rate[i, j]
                                costs[i, j] = base * 0.25
                                supported.append((i, j))
            # Reserve only mutually unique, recent, geometrically admissible links.
            # All collisions continue through the usual assignment.
            if self.reserve_links:
                from collections import Counter
                distinct = set(supported)
                by_track = Counter(i for i, _ in distinct)
                by_group = Counter(j for _, j in distinct)
                for i, j in distinct:
                    if by_track[i] == by_group[j] == 1:
                        assignments[j] = ids[i]
                        costs[i, :] = np.inf
                        costs[:, j] = np.inf
            assignments.update({j: ids[i] for i, j, _ in
                                threshold_aware_assignment(costs, self.step_radius)})
        labels = np.empty(len(rows), dtype=int)
        points = []
        for j, group in enumerate(groups):
            gid = assignments.get(j)
            if gid is None:
                gid = self.next_id
                self.next_id += 1
            velocity = np.zeros(2)
            if self.motion and gid in self.active:
                last_frame, last_position, old_velocity = self.active[gid]
                measured = (centers[j] - last_position) / (frame - last_frame)
                velocity = (measured + old_velocity) / 2
            self.active[gid] = (frame, centers[j], velocity)
            labels[group] = gid
            if self.local_continuity:
                for index in group:
                    self.local_links[keys[index]] = (gid, frame)
            points.append((frame, gid, *centers[j], len(group)))
        rows['global_id'] = labels
        self.last_frame = frame
        return rows, points


def evaluate_image_ids(observations, gt):
    pred = observations.copy()
    pred['track_id'] = pred.global_id
    pred['frame_index'] = 2 * pred.frame_index + pred.camera_id.map({'C1': 0, 'C3': 1})
    result = evaluate_tracking(gt, pred, iou_threshold=0.5, start_frame=0, end_frame=639)
    return {k: result.metrics[k] for k in ['idtp', 'idfp', 'idfn', 'idf1']}


def run(out, dataset, video, local_continuity=False, motion=False, reserve_links=False):
    cached = RUN / 'global/global_observations.csv'
    data = pd.read_csv(cached, dtype={'frame_name': str}, usecols=COLUMNS)
    manifest = pd.read_csv(ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv',
                           dtype={'frame_name': str}).query("split == 'development'").sort_values('frame_ordinal')
    names = manifest.set_index('frame_ordinal', verify_integrity=True).frame_name
    if list(names.index) != list(range(320)) or not data.frame_name.eq(data.frame_index.map(names)).all():
        raise ValueError('Expected the 320 development timestamps in the saved manifest')
    if data.source_row.duplicated().any():
        raise ValueError('source_row must be unique')
    tracker = GlobalGeometryTracker(local_continuity=local_continuity, motion=motion, reserve_links=reserve_links)
    frames = dict(tuple(data.groupby('frame_index')))
    results, points = [], []
    for frame in names.index:
        rows, positions = tracker.update(frame, frames.get(frame, data.iloc[:0]))
        results.append(rows)
        points.extend(positions)
    pred = pd.concat(results, ignore_index=True)
    pred.to_csv(out / 'observations.csv', index=False)
    pd.DataFrame(points, columns=['frame_index', 'global_id', *XY, 'camera_count']).to_csv(
        out / 'ground_tracks.csv', index=False)
    tracks = pred.groupby('global_id').camera_id.nunique().gt(1).astype(int)
    tracks.rename('is_cross_camera').to_csv(out / 'track_summary.csv')
    gt = pd.read_csv(RUN / 'identity/ground_truth_camera_slots.csv')
    # Prior global IDs are read only here, after all online predictions are complete.
    reference = pd.read_csv(cached, usecols=['global_id', 'camera_id', 'frame_index', 'x1','y1','x2','y2'])
    metrics = {key: evaluate_image_ids(obs, gt) for key, obs in [('offline', reference), ('online', pred)]}
    report = dict(reserve_links=reserve_links, motion=motion, velocity_update_weight=0.5 if motion else None, local_continuity=tracker.local_continuity, local_link_cost_multiplier=0.25 if tracker.local_continuity else 1.0,
                  pair_radius_m=tracker.pair_radius, step_radius_m_per_ordinal=tracker.step_radius,
                  max_ordinal_difference=tracker.max_gap, input_sha256=hashlib.sha256(cached.read_bytes()).hexdigest(),
                  split='development', cameras=['C1','C3'], observations=len(pred), timestamps=len(names),
                  ground_points=len(points), global_ids=len(tracks), metrics=metrics,
                  evaluation='Repository pooled camera-slot bbox identity diagnostic, IoU >= 0.5',
                  input='Cached projected detector observations; no new inference')
    log = json.dumps(report, indent=2, default=lambda v: v.item())
    print(log)
    (out / 'run.json').write_text(log, encoding='utf-8')
    if video:
        import cv2
        target = out / 'demo.mp4'
        cmd = [sys.executable, str(ROOT / 'scripts/visualize_wildtrack_global_tracks.py'),
               '--global-observations', str(out/'observations.csv'), '--global-tracks', str(out/'track_summary.csv'),
               '--dataset-root', str(dataset), '--show', 'all', '--min-global-observations', '1',
               '--start-frame-ordinal', '295', '--end-frame-ordinal', '319', '--output', str(target)]
        completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        (out/'video.log').write_bytes(completed.stdout)
        capture = cv2.VideoCapture(str(target))
        count = 0
        while capture.read()[0]:
            count += 1
        capture.release()
        if count != 25:
            raise RuntimeError(f'Expected 25 video frames, decoded {count}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/raw/WILDTRACK')
    parser.add_argument('--without-video', action='store_true')
    parser.add_argument('--local-continuity', action='store_true')
    parser.add_argument('--motion', action='store_true')
    parser.add_argument('--reserve-links', action='store_true')
    args = parser.parse_args()
    parent = ROOT/'results/industrial_mtmct'
    parent.mkdir(parents=True, exist_ok=True)
    prefix = 'geometry_local_' if args.local_continuity else 'geometry_v1_'
    if args.motion:
        prefix += 'motion_'
    if args.reserve_links:
        prefix += 'reserved_'
    destination = parent / (prefix + uuid4().hex[:10] + '.zip')
    with TemporaryDirectory(dir=parent) as tmp:
        output = Path(tmp)/'run'
        output.mkdir()
        run(output, args.dataset, not args.without_video, args.local_continuity, args.motion, args.reserve_links)
        archive = shutil.make_archive(str(Path(tmp)/'run'), 'zip', output)
        Path(archive).rename(destination)
    print(destination)


if __name__ == '__main__':
    main()
