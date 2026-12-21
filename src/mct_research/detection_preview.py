"""Image-space detector diagnostics using the detector's existing GT matches."""
from pathlib import Path

import cv2
import numpy as np


def render_detection_panel(image, camera, frame_name, boxes, scores, gt_rows, matches):
    """Render a fixed-size panel without changing source images or predictions.

    Orange predictions are unmatched at the evaluation IoU threshold. They may
    include real people outside the annotated area and are not labelled false people.
    """
    canvas = np.zeros((620, 960, 3), dtype=np.uint8)
    height, width = image.shape[:2]
    scale = min(960 / width, 540 / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    left = (960 - size[0]) // 2
    top = 80 + (540 - size[1]) // 2
    canvas[top:top + size[1], left:left + size[0]] = cv2.resize(image, size)
    matched_gt = {gt_index for gt_index, _ in matches.values()}
    missed = len(gt_rows) - len(matched_gt)
    cv2.putText(canvas, f'{camera} | frame {frame_name} | detections {len(boxes)} | missed GT {missed}',
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Green: matched | Orange: unmatched | Magenta: missed GT',
                (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_box(box, label, color):
        x1, y1, x2, y2 = np.asarray(box, dtype=float)
        x1, x2 = np.clip([x1, x2], 0, width - 1)
        y1, y2 = np.clip([y1, y2], 0, height - 1)
        start = (left + round(x1 * scale), top + round(y1 * scale))
        end = (left + round(x2 * scale), top + round(y2 * scale))
        cv2.rectangle(canvas, start, end, color, 2)
        cv2.putText(canvas, label, (start[0], max(top + 12, start[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)

    for index, (box, score) in enumerate(zip(boxes, scores)):
        color = (60, 220, 60) if index in matches else (0, 170, 255)
        draw_box(box, f'{score:.2f}', color)
    for index, row in enumerate(gt_rows):
        if index not in matched_gt:
            draw_box(row['bbox'], f"GT {row['person_id']}", (255, 0, 255))
    return canvas


class DetectionPairVideo:
    """Publish a complete two-camera preview only after successful processing."""

    def __init__(self, path: Path, fps: float):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Preview FPS must be positive and finite.')
        self.path = Path(path)
        self.temporary_path = self.path.with_suffix('.partial.mp4')
        self.fps = fps
        self.writer = None

    def __enter__(self):
        return self

    def write(self, panels):
        if len(panels) != 2 or any(panel.shape != (620, 960, 3) for panel in panels):
            raise ValueError('Expected two synchronized detection panels.')
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.temporary_path),
                                          cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (1920, 620))
            if not self.writer.isOpened():
                raise RuntimeError(f'Cannot open video writer: {self.temporary_path}')
        self.writer.write(np.concatenate(panels, axis=1))

    def __exit__(self, exc_type, exc_value, traceback):
        if self.writer is not None:
            self.writer.release()
        if exc_type is None and self.writer is not None:
            self.temporary_path.replace(self.path)
        else:
            self.temporary_path.unlink(missing_ok=True)
