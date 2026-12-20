"""Use the existing identity evaluator in pooled camera-observation scope.

Composite camera-frame slots forbid cross-camera image-space matches.
Cross-camera pair precision includes unmatched/wrong-GT system pairs as FP.
This is a research diagnostic, not a certified official identity benchmark.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from mct_research.evaluation import evaluate_tracking
from mct_research.wildtrack_integrity import load_manifest, select_frames, validate_frame_rows
from mct_research.wildtrack_visibility import valid_bbox

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
CAMERAS = ['C1', 'C3']

def camera_slots(rows):
    result = rows.copy()
    result['frame_index'] = 2 * result.frame_index + result.camera_id.map({'C1': 0, 'C3': 1})
    return result

def checks():
    box = {'x1': 0., 'y1': 0., 'x2': 10., 'y2': 20.}
    gt = pd.DataFrame([dict(box, frame_index=0, camera_id='C1', track_id=1), dict(box, frame_index=0, camera_id='C3', track_id=1)])
    local = gt.copy(); local['track_id'] = [1, 2]
    assert evaluate_tracking(camera_slots(gt), camera_slots(gt)).metrics['idf1'] == 1.
    assert evaluate_tracking(camera_slots(gt), camera_slots(local)).metrics['idf1'] == .5
    wrong = gt.iloc[[1]].copy(); wrong['frame_index'] = 1
    assert evaluate_tracking(camera_slots(gt.iloc[[0]]), camera_slots(wrong)).metrics['true_positives'] == 0

def main():
    checks()
    manifest = load_manifest(ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv')
    frames = select_frames(manifest, 'development')
    observations = pd.read_csv(OUT / 'global/global_observations.csv', dtype={'frame_name': str})
    observations = validate_frame_rows(observations, manifest)
    assert observations.frame_name.isin(frames.frame_name).all()
    assert len(observations) == 19989 and observations.source_row.is_unique
    ledger = pd.read_csv(ROOT / 'data/processed/wildtrack_C1_C3_development_measurement_v1/detections.csv', dtype={'frame_name': str})
    ordered = observations.sort_values('source_row').reset_index(drop=True)
    assert ordered.source_row.tolist() == list(range(len(ledger)))
    for column in ['frame_name', 'camera_id', 'detection_id', 'confidence', 'x1', 'y1', 'x2', 'y2', 'foot_u', 'foot_v', 'crop_path', 'crop_status']:
        pd.testing.assert_series_equal(ordered[column], ledger[column], check_names=False, check_dtype=False)
    assert not observations.duplicated(['frame_name', 'camera_id', 'global_id']).any()
    assert np.isfinite(observations[['ground_x_m', 'ground_y_m']].to_numpy()).all()
    gt_rows = []
    both = set()
    for frame in frames.itertuples():
        persons = json.loads(Path(frame.annotation_path).read_text(encoding='utf-8'))
        for person in persons:
            visible = set()
            for view in person['views']:
                camera = f"C{int(view['viewNum']) + 1}"
                if camera not in CAMERAS or not valid_bbox(view):
                    continue
                visible.add(camera)
                gt_rows.append({'frame_name': frame.frame_name, 'frame_index': frame.frame_ordinal, 'camera_id': camera, 'track_id': int(person['personID']), 'x1': view['xmin'], 'y1': view['ymin'], 'x2': view['xmax'], 'y2': view['ymax']})
            if visible == set(CAMERAS):
                both.add((frame.frame_ordinal, int(person['personID'])))
    gt = camera_slots(pd.DataFrame(gt_rows))
    assert set(gt.frame_index) == set(range(640)), 'Existing evaluator must cover every selected camera-frame'
    local = camera_slots(observations)
    keys = sorted(set(zip(local.camera_id, local.track_id)))
    mapping = {key: i + 1 for i, key in enumerate(keys)}
    local['track_id'] = [mapping[key] for key in zip(local.camera_id, local.track_id)]
    global_pred = camera_slots(observations)
    global_pred['track_id'] = global_pred.global_id
    folder = OUT / 'identity'; folder.mkdir(exist_ok=True)
    gt.to_csv(folder / 'ground_truth_camera_slots.csv', index=False)
    summaries = []
    for name, predictions in [('local', local), ('global', global_pred)]:
        result = evaluate_tracking(gt, predictions, iou_threshold=.5, start_frame=0, end_frame=639)
        assert result.metrics['frames_evaluated'] == 640
        predictions.to_csv(folder / f'{name}_camera_slots.csv', index=False)
        result.matches.to_csv(folder / f'{name}_matches.csv', index=False)
        (folder / f'{name}_metrics.json').write_text(json.dumps(result.metrics, indent=2), encoding='utf-8')
        summaries.append({'system': name, **result.metrics})
        if name == 'global':
            matches = result.matches
    pd.DataFrame(summaries).to_csv(folder / 'summary.csv', index=False)
    lookup = {(int(r.frame_index)//2, CAMERAS[int(r.frame_index)%2], int(r.pred_id)): int(r.gt_id) for r in matches.itertuples()}
    by_gt = {(int(r.frame_index)//2, CAMERAS[int(r.frame_index)%2], int(r.gt_id)): int(r.pred_id) for r in matches.itertuples()}
    detectable = sum((ordinal, 'C1', person) in by_gt and (ordinal, 'C3', person) in by_gt for ordinal, person in both)
    same = sum((ordinal, 'C1', person) in by_gt and (ordinal, 'C3', person) in by_gt and by_gt[ordinal, 'C1', person] == by_gt[ordinal, 'C3', person] for ordinal, person in both)
    pairs = observations.groupby(['frame_index', 'global_id']).camera_id.nunique()
    pair_keys = pairs[pairs == 2].index.tolist()
    tp = sum(lookup.get((int(ordinal), 'C1', int(identity))) is not None and lookup.get((int(ordinal), 'C1', int(identity))) == lookup.get((int(ordinal), 'C3', int(identity))) for ordinal, identity in pair_keys)
    assert tp == same
    precision = tp / len(pair_keys) if pair_keys else float('nan')
    recall = tp / len(both) if both else float('nan')
    xc = {'gt_person_timestamps_visible_both': len(both), 'gt_unique_persons_visible_both': len({person for _, person in both}), 'detectable_both_iou_0_5': int(detectable), 'same_global_id': int(same), 'different_global_id': int(detectable - same), 'system_cross_camera_pairs': len(pair_keys), 'xc_tp': int(tp), 'xc_fp': len(pair_keys)-int(tp), 'xc_fn': len(both)-int(tp), 'xc_precision': precision, 'xc_recall': recall, 'xc_f1': 2*tp/(len(pair_keys)+len(both)), 'conditional_same_id_rate': same/detectable if detectable else float('nan')}
    (folder / 'cross_camera.json').write_text(json.dumps(xc, indent=2), encoding='utf-8')
    counts = {'C1_local_tracks': observations[observations.camera_id == 'C1'].track_id.nunique(), 'C3_local_tracks': observations[observations.camera_id == 'C3'].track_id.nunique(), 'global_ids': observations.global_id.nunique(), 'cross_camera_global_ids': int((observations.groupby('global_id').camera_id.nunique() == 2).sum()), 'gt_camera_observations': len(gt), 'pred_camera_observations': len(observations)}
    print(pd.DataFrame(summaries)[['system', 'id_precision', 'id_recall', 'idf1', 'idtp', 'idfp', 'idfn']].to_string(index=False))
    print(json.dumps(counts, indent=2)); print(json.dumps(xc, indent=2))
    (folder / 'scope.json').write_text(json.dumps({'split': 'development', 'timestamps': 320, 'camera_frame_slots': 640, 'iou_threshold': .5, 'aoi_gate': 'none for image identity diagnostic; all detector rows retained', 'evaluator': 'mct_research.evaluation.evaluate_tracking: identity mapping over per-frame IoU matches', 'warning': 'research diagnostic, not official certified IDF1; MOTA switches across camera slots are not interpretable and not reported', 'counts': {key: int(value) for key, value in counts.items()}}, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
