"""One-step recovery from cached C1/C3 proposals; compare independent frozen splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_wildtrack_geometry_gate import pair_cases
from run_global_geometry_baseline import GlobalGeometryTracker, RUN, matched_ground_truth_people, XY
from validate_wildtrack_local_priority import MANIFEST, load_observations, load_gt


def replay(data, proposals, extend):
    tracker = GlobalGeometryTracker(local_continuity=True, link_radius=2., allow_unmatched=True)
    previous = {}
    last_frame = None
    batches = []
    recovered = 0
    for frame, group in data.groupby('frame_index', sort=True):
        rows = group.copy()
        links = list(proposals.get(frame, []))
        occupied = [{link[i] for link in links} for i in range(2)]
        lookup = {(r.camera_id, r.track_id): idx for idx, r in rows.iterrows()}
        current = {}
        for a, b in links:
            positions = rows.loc[[lookup['C1', a], lookup['C3', b]], XY].to_numpy()
            current[a, b] = positions.mean(axis=0)
        if extend and last_frame == frame - 1:
            for (a, b), center in previous.items():
                if a in occupied[0] or b in occupied[1] or ('C1', a) not in lookup or ('C3', b) not in lookup:
                    continue
                indices = [lookup['C1', a], lookup['C3', b]]
                positions = rows.loc[indices, XY].to_numpy()
                distances = np.linalg.norm(positions - center, axis=1)
                if np.linalg.norm(positions[0] - positions[1]) > 2 and distances.min() < 1 and distances.max() > 2:
                    rows.loc[indices[distances.argmax()], XY] = positions[distances.argmin()]
                    links.append((a, b))
                    recovered += 1
        batch, _ = tracker.update(frame, rows, links=links)
        batches.append(batch)
        previous, last_frame = current, frame
    return pd.concat(batches, ignore_index=True), recovered


def compare(data, proposals, gt):
    people = matched_ground_truth_people(data, gt).set_axis(data.source_row)
    result = {'matched_boxes': int(people.notna().sum()), 'gt_boxes': len(gt), 'observations': len(data)}
    for extend in (False, True):
        pred, count = replay(data, proposals, extend)
        _, metrics = pair_cases(pred, people)
        result['bridge' if extend else 'baseline'] = dict(added=count, **metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations-archive', type=Path, required=True)
    parser.add_argument('--annotations-archive', type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(MANIFEST, dtype={'frame_name': str})
    frames = manifest.query("split == 'validation'")
    archived, saved = load_observations(args.observations_archive, manifest, frames)
    data = pd.read_csv(RUN/'global/global_observations.csv', dtype={'frame_name': str})
    links = pd.read_csv(RUN/'global/frame_matches.csv')
    proposals = {f: list(zip(g.track_a, g.track_b)) for f, g in links.groupby('frame_index')}
    gt = pd.read_csv(RUN/'identity/ground_truth_camera_slots.csv')
    result = {'development': compare(data, proposals, gt),
              'validation': compare(archived, saved, load_gt(args.annotations_archive, frames))}
    # Count misses per camera at the original operating point.
    people = matched_ground_truth_people(data, gt)
    detected = set(zip(data.frame_index, data.camera_id, people.fillna(-1)))
    coverage = {}
    for camera, offset in [('C1', 0), ('C3', 1)]:
        truth = gt[gt.frame_index.mod(2).eq(offset)]
        hits = sum((r.frame_index // 2, camera, r.track_id) in detected for r in truth.itertuples())
        coverage[camera] = dict(gt=len(truth), matched=hits, missed=len(truth)-hits)
    result['development_camera_coverage'] = coverage
    detector = {}
    for threshold in (.25, .35, .50):
        selected = data[data.confidence >= threshold]
        tp = int(matched_ground_truth_people(selected, gt).notna().sum())
        detector[str(threshold)] = dict(tp=tp, fp=len(selected)-tp, fn=len(gt)-tp,
                                        precision=tp/len(selected), recall=tp/len(gt),
                                        f1=2*tp/(len(selected)+len(gt)))
    result['development_cached_confidence_filter'] = detector
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
