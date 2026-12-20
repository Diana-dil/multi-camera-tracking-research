"""Compare frozen local-priority settings on the archived WILDTRACK validation frames."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from run_global_geometry_baseline import (
    COLUMNS,
    ROOT,
    GlobalGeometryTracker,
    association_diagnostics,
    evaluate_tracking,
)
from mct_research.wildtrack_integrity import select_frames, validate_frame_rows
from mct_research.wildtrack_visibility import valid_bbox

MANIFEST = ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv'
CAMERA_SLOTS = {'C1': 0, 'C3': 1}
TRACKER_OPTIONS = dict(local_continuity=True, link_radius=2.0, allow_unmatched=True)
METRICS = ('idtp', 'idfp', 'idfn', 'idf1')


def load_observations(path, manifest, frames):
    with ZipFile(path) as archive:
        members = {Path(name.replace('\\', '/')).name: name for name in archive.namelist()
                   if Path(name.replace('\\', '/')).parent.name == 'wildtrack_global_tracks_C1_C3'}
        observations = pd.read_csv(archive.open(members['global_observations.csv']), dtype={'frame_name': str})
        pairs = pd.read_csv(archive.open(members['frame_matches.csv']))
        config = pd.read_csv(archive.open(members['summary.csv'])).iloc[0]

    if (config.alpha, config.geometry_threshold_m, config.acceptance_cost) != (0.75, 2.0, 0.5):
        raise ValueError('Expected the archived appearance/geometry pairs with the frozen configuration')
    observations['source_row'] = observations.index
    observations = observations[observations.frame_index.isin(frames.frame_ordinal)].copy()
    observations['frame_name'] = observations.frame_name.str.zfill(8)
    observations = validate_frame_rows(observations[COLUMNS], manifest)
    if set(observations.camera_id) != CAMERA_SLOTS.keys():
        raise ValueError('Expected validation observations from C1 and C3')
    pairs = pairs[pairs.frame_index.isin(frames.frame_ordinal)]
    saved = {frame: list(zip(group.track_a, group.track_b)) for frame, group in pairs.groupby('frame_index')}
    return observations, saved


def load_gt(path, frames):
    rows = []
    with ZipFile(path) as archive:
        members = {Path(name.replace('\\', '/')).name: name for name in archive.namelist()}
        for frame in frames.itertuples():
            for person in json.loads(archive.read(members[frame.frame_name + '.json'])):
                for view in person['views']:
                    camera = f"C{int(view['viewNum']) + 1}"
                    if camera in CAMERA_SLOTS and valid_bbox(view):
                        slot = 2 * frame.frame_ordinal + CAMERA_SLOTS[camera]
                        box = [int(view[key]) for key in ('xmin', 'ymin', 'xmax', 'ymax')]
                        rows.append((slot, int(person['personID']), *box))
    return pd.DataFrame(rows, columns=['frame_index', 'track_id', 'x1', 'y1', 'x2', 'y2'])


def compare(observations, proposals, ground_truth, frames, output):
    runs = {}
    ordinals = frames.frame_ordinal
    slots = 2 * ordinals.iloc[0], 2 * ordinals.iloc[-1] + 1
    observations_by_frame = dict(tuple(observations.groupby('frame_index')))
    empty = observations.iloc[:0]
    for name, reserve in [('baseline', False), ('local_priority', True)]:
        tracker = GlobalGeometryTracker(**TRACKER_OPTIONS, reserve_links=reserve)
        batches = []
        for frame in ordinals:
            pred, _ = tracker.update(frame, observations_by_frame.get(frame, empty), links=proposals.get(frame, []))
            batches.append(pred)
        predicted = pd.concat(batches, ignore_index=True)
        image_slots = predicted.assign(
            frame_index=2 * predicted.frame_index + predicted.camera_id.map(CAMERA_SLOTS),
            track_id=predicted.global_id,
        )
        evaluated = evaluate_tracking(ground_truth, image_slots, iou_threshold=0.5,
                                      start_frame=slots[0], end_frame=slots[1])
        diagnostic = association_diagnostics(predicted, ground_truth, switch_csv=output / f'{name}_switches.csv')
        predicted.to_csv(output / f'{name}_observations.csv', index=False)
        runs[name] = {
            'reserve_links': reserve,
            'identity': {key: evaluated.metrics[key] for key in METRICS},
            'global_ids': int(predicted.global_id.nunique()),
            'continuity': diagnostic,
        }
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations-archive', type=Path, required=True)
    parser.add_argument('--annotations-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    # This replay needs archived rows, so the original manifest's machine-specific paths are unused.
    manifest = pd.read_csv(MANIFEST, dtype={'frame_name': str})
    frames = select_frames(manifest, 'validation')
    if frames.frame_ordinal.tolist() != list(range(320, 360)):
        raise ValueError('Expected 40 consecutive validation frames at ordinals 320 to 359')
    observations, proposals = load_observations(args.observations_archive, manifest, frames)
    ground_truth = load_gt(args.annotations_archive, frames)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        'split': 'validation',
        'source': 'September archive of projected observations and simultaneous ReID/geometry pairs',
        'identity_protocol': 'Pooled camera slots, IoU >= 0.5, identity assignment over image matches',
        'start_frame': frames.frame_name.iloc[0],
        'end_frame': frames.frame_name.iloc[-1],
        'timestamps': len(frames),
        'cameras': list(CAMERA_SLOTS),
        'observations': len(observations),
        'gt_observations': len(ground_truth),
        'tracker_options': TRACKER_OPTIONS,
        'input_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (args.observations_archive, args.annotations_archive, MANIFEST)},
        'runs': compare(observations, proposals, ground_truth, frames, args.output),
    }
    diagnostics = json.dumps(report, indent=2) + '\n'
    (args.output / 'comparison.json').write_text(diagnostics, encoding='utf-8')
    print(diagnostics, end='')


if __name__ == '__main__':
    main()
