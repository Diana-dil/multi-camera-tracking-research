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
sys.path.insert(0, str(ROOT / 'scripts'))
from associate_wildtrack_global_tracks import solve_with_unmatched, match_frame, normalize_embeddings
from mct_research.wildtrack_matching import threshold_aware_assignment
from mct_research.evaluation import _frame_matches, box_iou_matrix, evaluate_tracking

RUN = ROOT / 'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'
XY = ['ground_x_m', 'ground_y_m']
COLUMNS = ['frame_index', 'frame_name', 'camera_id', 'source_row', 'track_id',
           'x1', 'y1', 'x2', 'y2', *XY]


def resolve_local_pairs(rows, xy, left, right, links, radius):
    """Resolve the local IDs in a single timestamp of frame_matches.csv."""
    lookup = {}
    for indices, camera in [(left, 'C1'), (right, 'C3')]:
        for position, row in enumerate(indices):
            key = (camera, rows.track_id.iat[row])
            if key in lookup:
                raise ValueError('Duplicate local ID in one camera')
            lookup[key] = position
    pairs = []
    seen_left, seen_right = set(), set()
    for a, b in links:
        if ('C1', a) not in lookup or ('C3', b) not in lookup:
            raise ValueError('Cached pair references missing local track')
        i, j = lookup['C1', a], lookup['C3', b]
        if i in seen_left or j in seen_right:
            raise ValueError('Cached pairs must be one-to-one')
        distance = float(np.linalg.norm(xy[left[i]] - xy[right[j]]))
        if distance > radius:
            raise ValueError('Cached pair violates spatial gate')
        seen_left.add(i)
        seen_right.add(j)
        pairs.append((i, j, distance))
    return sorted(pairs)


def compute_links(rows, left, right, features, radius):
    """Use the same per-frame association as the October experiment."""
    matches = match_frame(rows.iloc[left], rows.iloc[right],
                          features['C1'], features['C3'], alpha=0.75,
                          geometry_threshold=radius, acceptance_cost=0.5)
    return [(pair['track_a'], pair['track_b']) for pair in matches]


class GlobalGeometryTracker:
    """One update per timestamp. Coordinates in metres, time in sampled ordinals."""
    def __init__(self, pair_radius=2.0, step_radius=1.0, max_gap=3, local_continuity=False, motion=False,
                 reserve_links=False, link_radius=None, allow_unmatched=False, recovery_window=0,
                 recovery_iou=0., confirm_conflicting_pairs=False):
        if not all(np.isfinite(x) and x > 0 for x in (pair_radius, step_radius)):
            raise ValueError('Distance gates must be positive and finite')
        if max_gap < 1 or int(max_gap) != max_gap:
            raise ValueError('max_gap must be a positive integer')
        self.pair_radius = pair_radius
        self.step_radius = step_radius
        self.max_gap = max_gap
        self.link_radius = step_radius if link_radius is None else link_radius
        if not np.isfinite(self.link_radius) or not step_radius <= self.link_radius <= 2 * step_radius:
            raise ValueError('Linked motion gate must be between one and two step radii')
        self.allow_unmatched = allow_unmatched
        if recovery_window and (int(recovery_window) != recovery_window or recovery_window <= max_gap):
            raise ValueError('Recovery window must exceed the active gap in sampled ordinals')
        if not 0 <= recovery_iou <= 1 or (recovery_iou and not recovery_window):
            raise ValueError('Recovery IoU needs a valid window and a threshold in [0, 1]')
        self.recovery_iou = recovery_iou
        self.last_boxes = {}
        self.recovery_window = recovery_window
        self.lost = {}
        self.recoveries = []
        self.active = {}
        self.motion = motion
        self.next_id = 1
        self.reserve_links = reserve_links
        self.local_continuity = local_continuity or reserve_links or link_radius is not None
        if confirm_conflicting_pairs and not self.local_continuity:
            raise ValueError('Pair confirmation needs local continuity')
        self.confirm_conflicting_pairs = confirm_conflicting_pairs
        self.previous_proposals = set()
        self.deferred_pairs = []
        self.local_links = {}
        self.last_frame = -1

    def recover(self, frame, centers, assignments, boxes):
        """Re-use an expired ID only for an isolated nearby unmatched measurement."""
        self.lost = {gid: state for gid, state in self.lost.items()
                     if frame - state[0] <= self.recovery_window}
        if self.recovery_iou:
            live = self.active.keys() | self.lost.keys()
            self.last_boxes = {gid: b for gid, b in self.last_boxes.items() if gid in live}
        available = [j for j in range(len(centers)) if j not in assignments]
        ids = list(self.lost)
        if not available or not ids:
            return
        near = cdist([self.lost[gid][1] for gid in ids], centers[available]) < self.step_radius
        if self.recovery_iou:
            for i, k in zip(*np.nonzero(near)):
                old = self.last_boxes[ids[i]]
                new = boxes[available[k]]
                common = old.keys() & new.keys()
                near[i, k] = any(box_iou_matrix(old[c][None, :], new[c][None, :])[0, 0]
                                 >= self.recovery_iou for c in common)
        # Reject ambiguity in either direction, including multiple returning groups.
        unique = near & (near.sum(axis=0) == 1) & (near.sum(axis=1)[:, None] == 1)
        for i, k in zip(*np.nonzero(unique)):
            gid = ids[i]
            last_frame, _, _ = self.lost.pop(gid)
            assignments[available[k]] = gid
            self.recoveries.append((gid, last_frame, frame))

    def confirm_pairs(self, frame, pairs, left, right, keys):
        """Defer a new conflicting pair until it is proposed twice in a row."""
        previous = self.previous_proposals if frame == self.last_frame + 1 else set()
        proposed = set()
        accepted = []
        for i, j, distance in pairs:
            a, b = keys[left[i]], keys[right[j]]
            proposed.add((a, b))
            prior_a, prior_b = self.local_links.get(a), self.local_links.get(b)
            conflict = (prior_a is not None and prior_b is not None
                        and prior_a[1] == prior_b[1] == frame - 1 and prior_a[0] != prior_b[0])
            if conflict and (a, b) not in previous:
                self.deferred_pairs.append((frame, a[1], b[1], prior_a[0], prior_b[0], distance))
            else:
                accepted.append((i, j, distance))
        self.previous_proposals = proposed
        return accepted

    def update(self, frame, rows, *, links=None, features=None, soft_geometry=False):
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
        if sum([links is not None, features is not None, soft_geometry]) > 1:
            raise ValueError('Select a single cross-camera pairing method')
        if features is not None:
            links = compute_links(rows, left, right, features, self.pair_radius)
        if links is not None:
            pairs = resolve_local_pairs(rows, xy, left, right, links, self.pair_radius)
        elif soft_geometry:
            distances = cdist(xy[left], xy[right])
            pairs = solve_with_unmatched(distances / self.pair_radius, acceptance_cost=0.5)
        else:
            pairs = threshold_aware_assignment(cdist(xy[left], xy[right]), self.pair_radius)
        if self.local_continuity:
            if rows.track_id.isna().any() or rows.duplicated(['camera_id', 'track_id']).any():
                raise ValueError('Expected one detection per local track and camera at each timestamp')
            self.local_links = {key: (gid, t) for key, (gid, t) in self.local_links.items()
                                if frame - t <= self.max_gap}
            keys = list(zip(rows.camera_id, rows.track_id))
        if self.confirm_conflicting_pairs:
            pairs = self.confirm_pairs(frame, pairs, left, right, keys)
        groups = [[left[i], right[j]] for i, j, _ in pairs]
        paired = {index for group in groups for index in group}
        groups.extend([i] for i in range(len(rows)) if i not in paired)
        centers = np.array([xy[g].mean(axis=0) for g in groups]).reshape(-1, 2)
        if self.recovery_window:
            self.lost.update({gid: state for gid, state in self.active.items()
                              if self.max_gap < frame - state[0] <= self.recovery_window})
        self.active = {gid: state for gid, state in self.active.items()
                       if frame - state[0] <= self.max_gap}
        ids = list(self.active)
        assignments = {}
        if ids and groups:
            previous = [self.active[gid][1] for gid in ids]
            gaps = np.array([frame - self.active[gid][0] for gid in ids])
            rate = cdist(previous, centers) / gaps[:, None]
            # A recent local ID may relax the gate for its own candidate only.
            base_costs = rate
            if self.motion:
                velocity = np.asarray([self.active[gid][2] for gid in ids])
                forecasts = previous + gaps[:, None] * velocity
                residual_rate = cdist(forecasts, centers) / gaps[:, None]
                # Bound the residual by the sum of the ordinary gate and
                # the maximum velocity of a previously accepted track.
                base_costs = residual_rate / (1 + self.link_radius / self.step_radius)
            costs = np.where(rate < self.step_radius, base_costs, np.inf)
            supported = []
            if self.local_continuity:
                # Within the original motion gate, prefer a recent local-ID link.
                id_index = {gid: i for i, gid in enumerate(ids)}
                for j, group in enumerate(groups):
                    for index in group:
                        previous_link = self.local_links.get(keys[index])
                        if previous_link is not None and previous_link[0] in id_index:
                            i = id_index[previous_link[0]]
                            if rate[i, j] < self.link_radius:
                                costs[i, j] = base_costs[i, j] * 0.25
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
            solver = solve_with_unmatched if self.allow_unmatched else threshold_aware_assignment
            assignments.update({j: ids[i] for i, j, _ in solver(costs, self.step_radius)})
        boxes = []
        if self.recovery_iou:
            coordinates = rows[['x1', 'y1', 'x2', 'y2']].to_numpy(dtype=float)
            cameras = rows.camera_id.to_numpy()
            boxes = [{cameras[i]: coordinates[i].copy() for i in group} for group in groups]
        if self.recovery_window:
            self.recover(frame, centers, assignments, boxes)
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
            if self.recovery_iou:
                self.last_boxes[gid] = boxes[j]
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


def write_switch_audit(checked, switches, path):
    """Mark changes coinciding with a merge or split of consecutive local tracks."""
    key_columns = ['frame_index', 'camera_id', 'track_id']
    previous = checked[key_columns + ['global_id']].copy()
    previous['frame_index'] += 1
    previous = previous.rename(columns={'global_id': 'previous_global_id'})
    consecutive = checked[key_columns + ['global_id']].merge(
        previous, on=key_columns, validate='one_to_one')
    old_ids_per_group = consecutive.groupby(['frame_index', 'global_id']).previous_global_id.nunique()
    new_ids_per_group = consecutive.groupby(['frame_index', 'previous_global_id']).global_id.nunique()
    new_keys = pd.MultiIndex.from_frame(switches[['frame_index', 'global_id']])
    old_keys = pd.MultiIndex.from_frame(switches[['frame_index', 'previous_global_id']])
    switches['merges_prior_ids'] = old_ids_per_group.reindex(new_keys, fill_value=0).to_numpy() > 1
    switches['splits_prior_id'] = new_ids_per_group.reindex(old_keys, fill_value=0).to_numpy() > 1
    switches.to_csv(path, index=False)


def matched_ground_truth_people(pred, gt):
    """Map observation source rows to GT persons using the frozen per-camera bbox matching."""
    groups = dict(tuple(gt.groupby('frame_index')))
    person_by_source = {}
    for (frame, camera), rows in pred.groupby(['frame_index', 'camera_id']):
        slot = 2 * frame + int(camera == 'C3')
        truth = groups.get(slot, gt.iloc[:0])
        for i, j, _ in _frame_matches(truth, rows, 0.5):
            person_by_source[rows.source_row.iat[j]] = truth.track_id.iat[i]
    return pred.source_row.map(person_by_source)


def association_diagnostics(pred, gt, recoveries=(), recovery_csv=None, switch_csv=None):
    """Evaluate camera pairs, temporal continuity and lost-track returns after tracking."""
    checked = pred.assign(person=matched_ground_truth_people(pred, gt))
    left = checked[checked.camera_id == 'C1']
    right = checked[checked.camera_id == 'C3']
    pairs = left.merge(right, on=['frame_index', 'global_id'], validate='one_to_one')
    both = pairs.dropna(subset=['person_x', 'person_y'])
    same = int((both.person_x == both.person_y).sum())
    matched = checked.dropna(subset=['person']).sort_values('frame_index')
    history = matched.groupby(['person', 'camera_id'])
    adjacent = history.frame_index.diff() == 1
    changed = adjacent & (history.global_id.diff() != 0)
    same_local = history.track_id.diff() == 0
    if switch_csv is not None:
        columns = ['frame_index', 'camera_id', 'track_id', 'person', 'global_id']
        switches = matched.loc[changed & same_local, columns].copy()
        switches['previous_global_id'] = history.global_id.shift().loc[switches.index].astype(int)
        switches['person'] = switches.person.astype(int)
        write_switch_audit(checked, switches, switch_csv)
    endpoints = matched.groupby(['frame_index', 'global_id']).person.agg(frozenset)
    recovery_counts = dict(same=0, different=0, unresolved=0)
    events = []
    for gid, last_seen, returned in recoveries:
        before = endpoints.get((last_seen, gid), frozenset())
        after = endpoints.get((returned, gid), frozenset())
        result = 'unresolved'
        if len(before) == len(after) == 1:
            result = 'same' if before == after else 'different'
        recovery_counts[result] += 1
        events.append((gid, last_seen, returned, result, ' '.join(str(int(p)) for p in sorted(before)),
                       ' '.join(str(int(p)) for p in sorted(after))))
    if recovery_csv is not None:
        pd.DataFrame(events, columns=['global_id', 'last_seen', 'returned', 'endpoint_verdict',
                                      'gt_ids_before', 'gt_ids_after']).to_csv(recovery_csv, index=False)
    # Per-camera reappearance after missing image matches (not necessarily occlusion).
    gap = history.frame_index.diff()
    returns = gap > 1
    retained = history.global_id.diff() == 0
    return dict(recovery_endpoints=recovery_counts, matched_returns=int(returns.sum()),
                same_id_on_return=int((returns & retained).sum()), pairs=len(pairs), same_person=same, different_people=len(both) - same,
                unresolved=len(pairs) - len(both), adjacent_transitions=int(adjacent.sum()),
                global_changes=int(changed.sum()),
                global_changes_same_local=int((changed & same_local).sum()))


def run(out, dataset, video, local_continuity=False, motion=False, reserve_links=False,
        pairing='geometry', link_radius=None, allow_unmatched=False, recovery_window=0,
        recovery_iou=0., confirm_conflicting_pairs=False):
    cached = RUN / 'global/global_observations.csv'
    columns = COLUMNS + (['embedding_index'] if pairing == 'reid' else [])
    data = pd.read_csv(cached, dtype={'frame_name': str}, usecols=columns)
    features = None
    saved = {}
    hashes = {}
    if pairing == 'cached-reid':
        source = RUN / 'global/frame_matches.csv'
        hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        links = pd.read_csv(source, dtype={'frame_name': str})
        frame_names = data.groupby('frame_index').frame_name.first()
        if not links.frame_name.eq(links.frame_index.map(frame_names)).all():
            raise ValueError('Frame mismatch in cached pairs')
        saved = {f: list(zip(group.track_a, group.track_b))
                 for f, group in links.groupby('frame_index')}
    elif pairing == 'reid':
        features = {}
        for camera in ['C1', 'C3']:
            source = RUN / camera / 'embeddings.npy'
            hashes[camera] = hashlib.sha256(source.read_bytes()).hexdigest()
            values = np.load(source, allow_pickle=False)
            indices = data.loc[data.camera_id == camera, 'embedding_index']
            if (values.ndim != 2 or not np.isfinite(values).all() or
                    not np.array_equal(np.sort(indices), np.arange(len(values)))):
                raise ValueError(f'Invalid {camera} embedding file or index mapping')
            features[camera] = normalize_embeddings(values.astype(np.float32))
        data['local_embedding_index'] = data.pop('embedding_index').astype(int)
    manifest = pd.read_csv(ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv',
                           dtype={'frame_name': str}).query("split == 'development'").sort_values('frame_ordinal')
    names = manifest.set_index('frame_ordinal', verify_integrity=True).frame_name
    if list(names.index) != list(range(320)) or not data.frame_name.eq(data.frame_index.map(names)).all():
        raise ValueError('Expected the 320 development timestamps in the saved manifest')
    if data.source_row.duplicated().any():
        raise ValueError('source_row must be unique')
    tracker = GlobalGeometryTracker(local_continuity=local_continuity, motion=motion,
                                    reserve_links=reserve_links, link_radius=link_radius,
                                    allow_unmatched=allow_unmatched, recovery_window=recovery_window,
                                    recovery_iou=recovery_iou, confirm_conflicting_pairs=confirm_conflicting_pairs)
    frames = dict(tuple(data.groupby('frame_index')))
    results, points = [], []
    for frame in names.index:
        links = saved.get(frame, []) if pairing == 'cached-reid' else None
        rows, positions = tracker.update(frame, frames.get(frame, data.iloc[:0]), links=links,
                                         features=features, soft_geometry=pairing == 'soft-geometry')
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
    diagnostics = association_diagnostics(pred, gt, tracker.recoveries, out / 'recoveries.csv',
                                          out / 'same_local_id_switches.csv')
    if confirm_conflicting_pairs:
        pd.DataFrame(tracker.deferred_pairs, columns=['frame_index', 'track_id_c1', 'track_id_c3',
                     'prior_id_c1', 'prior_id_c3', 'distance_m']).to_csv(out / 'deferred_pairs.csv', index=False)
    report = dict(diagnostics=diagnostics,
                  confirm_conflicting_pairs=confirm_conflicting_pairs, deferred_pairs=len(tracker.deferred_pairs),
                  recovery_window=recovery_window, recovery_iou=recovery_iou, recovery_radius_m=tracker.step_radius,
                  link_radius_m_per_ordinal=tracker.link_radius, allow_unmatched=allow_unmatched,
                  pairing=pairing, additional_inputs=hashes,
                  reid_alpha=0.75 if pairing in ('cached-reid', 'reid') else None,
                  pair_acceptance_cost=0.5 if pairing != 'geometry' else None,
                  reserve_links=reserve_links, motion=motion,
                  velocity_update_weight=0.5 if motion else None,
                  local_continuity=tracker.local_continuity,
                  local_link_cost_multiplier=0.25 if tracker.local_continuity else 1.0,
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
    parser.add_argument('--pairing', choices=['geometry', 'soft-geometry', 'cached-reid', 'reid'],
                        default='geometry', help='Source of simultaneous camera pairs')
    parser.add_argument('--link-radius', type=float, help='Metres per step for recent local links (1 to 2)')
    parser.add_argument('--allow-unmatched', action='store_true',
                        help='Allow a track to end instead of prioritizing the number of assignments')
    parser.add_argument('--recovery-window', type=int, default=0,
                        help='Maximum elapsed sampled ordinals for isolated lost-track recovery')
    parser.add_argument('--recovery-iou', type=float, default=0.,
                        help='Require overlap with last observed box in a common camera')
    parser.add_argument('--confirm-conflicting-pairs', action='store_true',
                        help='Wait for a repeated pair before joining two different IDs from the previous timestamp')
    args = parser.parse_args()
    parent = ROOT/'results/industrial_mtmct'
    parent.mkdir(parents=True, exist_ok=True)
    prefix = 'geometry_local_' if args.local_continuity else 'geometry_v1_'
    if args.motion:
        prefix += 'motion_'
    if args.reserve_links:
        prefix += 'reserved_'
    if args.confirm_conflicting_pairs:
        prefix += 'confirmed_pairs_'
    if args.pairing != 'geometry':
        prefix += args.pairing + '_'
    destination = parent / (prefix + uuid4().hex[:10] + '.zip')
    with TemporaryDirectory(dir=parent) as tmp:
        output = Path(tmp)/'run'
        output.mkdir()
        run(output, args.dataset, not args.without_video, args.local_continuity, args.motion, args.reserve_links,
            args.pairing, args.link_radius, args.allow_unmatched, args.recovery_window, args.recovery_iou,
            args.confirm_conflicting_pairs)
        archive = shutil.make_archive(str(Path(tmp)/'run'), 'zip', output)
        Path(archive).rename(destination)
    print(destination)


if __name__ == '__main__':
    main()
