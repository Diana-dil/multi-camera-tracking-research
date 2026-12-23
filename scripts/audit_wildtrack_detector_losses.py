"""Explain saved detector coverage losses using confidence, IoU and assignment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from compare_wildtrack_detectors import load_trial_frames
from detect_wildtrack_pair import load_gt_for_camera, match_predictions_to_gt, pairwise_iou


def inspect_overlap(predictions, truth, person_id, threshold):
    """Classify a matching failure, retaining the best overlapping candidate."""
    target_index = next(i for i, person in enumerate(truth) if person['person_id'] == person_id)
    target_box = truth[target_index]['bbox']
    selected = predictions[predictions.confidence.ge(threshold)]
    assignment, _, _, _ = match_predictions_to_gt(selected[['x1', 'y1', 'x2', 'y2']].to_numpy(float), truth, .5)
    active_iou = pairwise_iou(selected[['x1', 'y1', 'x2', 'y2']].to_numpy(float), np.array([target_box])).ravel()
    all_iou = pairwise_iou(predictions[['x1', 'y1', 'x2', 'y2']].to_numpy(float), np.array([target_box])).ravel()
    best_position = int(active_iou.argmax()) if active_iou.size else None
    best = selected.iloc[best_position] if best_position is not None else None
    best_iou = float(active_iou[best_position]) if best_position is not None else 0.
    raw_best = float(all_iou.max()) if all_iou.size else 0.
    assigned_person = None
    if best_position in assignment:
        assigned_person = truth[assignment[best_position][0]]['person_id']
    if any(index == target_index for index, _ in assignment.values()):
        reason = 'matched'
    elif best_iou >= .5:
        reason = 'one_to_one_assignment_competition'
    elif raw_best >= .5:
        reason = 'confidence_filter'
    elif best_iou >= .45:
        reason = 'iou_boundary_0_45_to_0_50'
    else:
        reason = 'low_overlap_at_saved_confidence_floor'
    return dict(reason=reason, max_iou_at_threshold=best_iou, max_iou_in_saved_predictions=raw_best,
                confidence_at_best_active_iou=float(best.confidence) if best is not None else None,
                best_active_assigned_gt=assigned_person,
                best_active_detection_row=int(best.name) if best is not None else None), target_box


def render_panel(image, target, neighbors, selected, title, diagnostic):
    """GT defines the review crop only; the boxes come from the frozen detector run."""
    width = target[2] - target[0]
    height = target[3] - target[1]
    left = max(0, int(target[0] - max(width, .35 * height)))
    right = min(image.shape[1], int(target[2] + max(width, .35 * height)))
    top = max(0, int(target[1] - .15 * height))
    bottom = min(image.shape[0], int(target[3] + .15 * height))
    canvas = np.zeros((540, 640, 3), np.uint8)
    scale = min(640 / (right - left), 410 / (bottom - top))
    patch = cv2.resize(image[top:bottom, left:right], None, fx=scale, fy=scale)
    offset_x = (640 - patch.shape[1]) // 2
    canvas[130:130 + patch.shape[0], offset_x:offset_x + patch.shape[1]] = patch

    def box(bbox, text, color, thickness):
        x1, y1, x2, y2 = bbox
        if x2 <= left or x1 >= right or y2 <= top or y1 >= bottom:
            return
        x1, x2 = np.clip([x1, x2], left, right - 1)
        y1, y2 = np.clip([y1, y2], top, bottom - 1)
        start = (offset_x + round((x1 - left) * scale), 130 + round((y1 - top) * scale))
        end = (offset_x + round((x2 - left) * scale), 130 + round((y2 - top) * scale))
        cv2.rectangle(canvas, start, end, color, thickness)
        cv2.putText(canvas, text, (start[0], max(143, start[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)

    for person in neighbors:
        box(person['bbox'], f"GT {person['person_id']}", (160, 110, 30), 1)
    for row in selected.itertuples():
        box([row.x1, row.y1, row.x2, row.y2], f'{row.confidence:.2f}', (40, 220, 40), 2)
    box(target, 'TARGET GT', (255, 0, 255), 3)
    labels = dict(matched='Matched to target GT',
                  one_to_one_assignment_competition='Overlapping box assigned to neighboring GT',
                  confidence_filter='Overlapping box below confidence threshold',
                  iou_boundary_0_45_to_0_50='Best active IoU just below 0.50',
                  low_overlap_at_saved_confidence_floor='Low overlap in saved candidates')
    for i, text in enumerate([title, labels[diagnostic['reason']],
            f"best active IoU {diagnostic['max_iou_at_threshold']:.3f}; all saved {diagnostic['max_iou_in_saved_predictions']:.3f}",
            f"best active assigned GT {diagnostic['best_active_assigned_gt']}"]):
        cv2.putText(canvas, text, (10, 23 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, .49, (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.comparison_dir / 'fixed_comparison.json').read_text())
    plan = summary['plan']
    settings = [plan['reference'], plan['candidate']]
    frames = load_trial_frames(args.manifest, 'validation', 40).set_index('frame_name')
    if frames.index.tolist() != plan['frame_names']:
        raise ValueError('Audit frames must equal the recorded comparison frames')
    cases = pd.read_csv(args.comparison_dir / 'changed_two_camera_coverage.csv', dtype={'frame_name': str})
    cases = cases[cases.change.eq('lost_any_view')]
    data = {s['model']: pd.read_csv(args.comparison_dir / s['model'] / 'detections.csv', dtype={'frame_name': str}) for s in settings}
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    case_summary = []
    temporary_video = args.output / 'review.partial.mp4'
    video = cv2.VideoWriter(str(temporary_video), cv2.VideoWriter_fourcc(*'mp4v'), 2, (1280, 1080))
    if not video.isOpened():
        raise RuntimeError('Cannot open review video')
    try:
        for case in cases.itertuples():
            frame = frames.loc[case.frame_name]
            rows = []
            candidate_reasons = []
            for setting in settings:
                panels = []
                model = setting['model']
                for camera in ['C1', 'C3']:
                    truth = load_gt_for_camera(Path(frame.annotation_path), camera)
                    predictions = data[model][data[model].frame_name.eq(case.frame_name) & data[model].camera_id.eq(camera)]
                    result, target = inspect_overlap(predictions, truth, case.person_id, setting['confidence'])
                    records.append(dict(model=model, camera_id=camera, frame_name=case.frame_name, person_id=case.person_id, **result))
                    if model == plan['candidate']['model']:
                        candidate_reasons.append(result['reason'])
                    selected = predictions[predictions.confidence.ge(setting['confidence'])]
                    image = cv2.imread(str(frame[f'{camera}_image_path']))
                    if image is None:
                        raise ValueError(f'Cannot decode {camera}/{case.frame_name}')
                    panels.append(render_panel(image, target, truth, selected,
                        f"{model} {camera} frame {case.frame_name} GT {case.person_id}", result))
                rows.append(np.concatenate(panels, axis=1))
            priority = ['one_to_one_assignment_competition', 'confidence_filter', 'iou_boundary_0_45_to_0_50', 'low_overlap_at_saved_confidence_floor']
            if 'matched' in candidate_reasons:
                raise ValueError('Stored loss case disagrees with the current one-to-one matcher')
            category = next(reason for reason in priority if reason in candidate_reasons)
            case_summary.append(dict(frame_name=case.frame_name, person_id=case.person_id, diagnostic_category=category))
            panel = np.concatenate(rows, axis=0)
            cv2.imwrite(str(args.output / f'{case.frame_name}_GT{case.person_id}.jpg'), panel)
            for _ in range(6):
                video.write(panel)
    finally:
        video.release()
    temporary_video.replace(args.output / 'review.mp4')
    pd.DataFrame(records).to_csv(args.output / 'per_camera_review.csv', index=False)
    pd.DataFrame(case_summary).to_csv(args.output / 'case_summary.csv', index=False)
    counts = pd.Series([c['diagnostic_category'] for c in case_summary]).value_counts().to_dict()
    result = dict(cases=len(case_summary), diagnostic_counts=counts,
                  audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_comparison_sha256=hashlib.sha256((args.comparison_dir / 'fixed_comparison.json').read_bytes()).hexdigest(),
                  prediction_sha256={model: hashlib.sha256((args.comparison_dir / model / 'detections.csv').read_bytes()).hexdigest() for model in data},
                  interpretation='Diagnostic categories are ordered by availability of overlapping candidates in either view. They are not verified physical causes. GT was used only for evaluation and review crops. Saved predictions start at confidence 0.05.')
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
