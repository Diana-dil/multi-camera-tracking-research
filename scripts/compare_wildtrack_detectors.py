"""Compare pretrained detectors on an explicit shared WILDTRACK frame manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

from detect_wildtrack_pair import load_gt_for_camera, match_predictions_to_gt

BOX_COLUMNS = ['frame_name', 'frame_index', 'camera_id', 'confidence', 'x1', 'y1', 'x2', 'y2']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_trial_frames(path, split, limit):
    """Accept a full manifest or a relocated excerpt with canonical timestamp keys."""
    frames = pd.read_csv(path, dtype={'frame_name': str})
    required = {'frame_name', 'frame_ordinal', 'split', 'annotation_path',
                'C1_image_path', 'C3_image_path', 'protocol_id'}
    if not required <= set(frames):
        raise ValueError(f'Missing manifest columns: {sorted(required - set(frames))}')
    if frames.frame_name.duplicated().any() or frames.frame_ordinal.duplicated().any():
        raise ValueError('Manifest timestamp keys must be unique')
    ordinals = pd.to_numeric(frames.frame_ordinal, errors='raise')
    expected_names = ordinals.map(lambda value: f'{int(value) * 5:08d}')
    expected_splits = np.where(ordinals < 320, 'development', np.where(ordinals < 360, 'validation', 'test'))
    if (not ordinals.between(0, 399).all() or not ordinals.mod(1).eq(0).all()
            or not frames.frame_name.eq(expected_names).all()
            or not frames.split.eq(expected_splits).all()
            or not frames.protocol_id.eq('WILDTRACK_MEASUREMENT_V1').all()):
        raise ValueError('Manifest must retain the canonical WILDTRACK frame mapping and split')
    frames = frames[frames.split.eq(split)].sort_values('frame_ordinal').head(limit).copy()
    if frames.empty:
        raise ValueError('Selected split has no frames')
    for column in ['annotation_path', 'C1_image_path', 'C3_image_path']:
        for row in frames.itertuples():
            path = Path(getattr(row, column))
            if not path.is_file() or path.stem != row.frame_name:
                raise ValueError(f'Missing or inconsistent manifest path: {path}')
    return frames


def evaluate_predictions(predictions, frames, thresholds):
    metrics = []
    matches = []
    for threshold in thresholds:
        for camera in ['C1', 'C3']:
            counts = np.zeros(3, dtype=int)
            gt_count = 0
            for row in frames.itertuples():
                truth = load_gt_for_camera(Path(row.annotation_path), camera)
                selected = predictions[predictions.frame_name.eq(row.frame_name)
                                       & predictions.camera_id.eq(camera)
                                       & predictions.confidence.ge(threshold)]
                assignment, tp, fp, fn = match_predictions_to_gt(
                    selected[['x1', 'y1', 'x2', 'y2']].to_numpy(float), truth, .5,
                )
                counts += [tp, fp, fn]
                gt_count += len(truth)
                if threshold == .25:
                    matches.extend(dict(camera_id=camera, frame_name=row.frame_name,
                                        person_id=truth[index]['person_id'])
                                   for index, _ in assignment.values())
            tp, fp, fn = map(int, counts)
            metrics.append(dict(threshold=threshold, camera_id=camera, frames=len(frames),
                                gt=gt_count, predictions=tp + fp, matched=tp, unmatched=fp,
                                missed=fn, precision=tp / max(1, tp + fp),
                                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn)))
    return pd.DataFrame(metrics), pd.DataFrame(matches, columns=['camera_id', 'frame_name', 'person_id'])


def run_model(weights, frames, output, args):
    folder = output / weights.stem
    folder.mkdir()
    model = YOLO(str(weights))
    predict_args = dict(classes=[0], conf=.05, iou=.70, imgsz=args.imgsz,
                        device=args.device, verbose=False, max_det=300)
    # Use the same one-to-many + NMS inference policy for all three models.
    if hasattr(model.model, 'end2end'):
        predict_args['end2end'] = False
    first = cv2.imread(str(frames.C1_image_path.iloc[0]))
    for _ in range(3):
        model.predict(first, **predict_args)
    torch.set_num_threads(args.threads)
    timings = []
    records = []
    for frame in frames.itertuples():
        for camera in ['C1', 'C3']:
            image = cv2.imread(str(getattr(frame, f'{camera}_image_path')))
            if image is None:
                raise ValueError(f'Cannot decode {camera}/{frame.frame_name}')
            if args.device != 'cpu' and torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = model.predict(image, **predict_args)[0]
            if args.device != 'cpu' and torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            timings.append(dict(frame_name=frame.frame_name, camera_id=camera, wall_ms=1000 * elapsed,
                                **{f'{key}_ms': value for key, value in result.speed.items()}))
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                records.append(dict(frame_name=frame.frame_name, frame_index=int(frame.frame_ordinal),
                                    camera_id=camera, confidence=float(score),
                                    **dict(zip(['x1', 'y1', 'x2', 'y2'], map(float, box)))))
        print(f'{weights.stem}: {frame.frame_name}', flush=True)
    predictions = pd.DataFrame(records, columns=BOX_COLUMNS)
    predictions.to_csv(folder / 'detections.csv', index=False)
    pd.DataFrame(timings).to_csv(folder / 'timings.csv', index=False)
    thresholds = [.05, .10, .15, .20, .25, .30, .35, .40, .50, .60, .70, .80, .90]
    metrics, matches = evaluate_predictions(predictions, frames, thresholds)
    metrics.to_csv(folder / 'metrics.csv', index=False)
    matches.to_csv(folder / 'matched_people_at_025.csv', index=False)
    actual_end2end = getattr(model.predictor.model, 'end2end', None)
    metadata = dict(weights_sha256=sha256(weights), parameters=sum(p.numel() for p in model.model.parameters()),
                    predict_args=predict_args, actual_end2end=actual_end2end,
                    median_predict_wall_ms=float(np.median([r['wall_ms'] for r in timings])),
                    p95_predict_wall_ms=float(np.percentile([r['wall_ms'] for r in timings], 95)))
    (folder / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metrics.assign(model=weights.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=['development', 'validation'], default='development')
    parser.add_argument('--frames', type=int, default=40)
    parser.add_argument('--weights', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if min(args.frames, args.imgsz, args.threads) <= 0:
        parser.error('frames, imgsz and threads must be positive')
    if len({w.stem for w in args.weights}) != len(args.weights):
        parser.error('Weight filenames must have distinct stems')
    for path in args.weights:
        if not path.is_file():
            parser.error(f'Missing weights: {path}')
    frames = load_trial_frames(args.manifest, args.split, args.frames)
    args.output.mkdir(parents=True, exist_ok=False)
    frames.to_csv(args.output / 'frames.csv', index=False)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    provenance = dict(manifest_sha256=sha256(args.manifest), split=args.split, timestamps=len(frames),
                      images=len(frames) * 2, cameras=['C1', 'C3'], imgsz=args.imgsz,
                      software=dict(python=platform.python_version(), torch=torch.__version__,
                                    ultralytics=ultralytics.__version__, opencv=cv2.__version__),
                      device=args.device, cpu=platform.processor() or platform.machine(), threads=args.threads,
                      evaluation='Image-space diagnostic; matching IoU >= 0.5; all predictions included; no AOI filtering',
                      timing='Three warmup calls; batch=1; model.predict wall time on decoded image; excludes disk IO, evaluation and rendering',
                      input_sha256={f'{column}/{row.frame_name}': sha256(getattr(row, column))
                                    for row in frames.itertuples()
                                    for column in ['annotation_path', 'C1_image_path', 'C3_image_path']})
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    summaries = [run_model(weights, frames, args.output, args) for weights in args.weights]
    pd.concat(summaries, ignore_index=True).to_csv(args.output / 'comparison.csv', index=False)
    print('Completed detector comparison', flush=True)


if __name__ == '__main__':
    main()
