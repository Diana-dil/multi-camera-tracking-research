"""Show cached YOLO detections beside WILDTRACK annotations (without tracking)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


BOX = ["x1", "y1", "x2", "y2"]
SAMPLES = {"C1": [20, 235, 300], "C3": [180, 235, 1045]}


def gt_boxes(root: Path, camera: str, frame: int) -> np.ndarray:
    path = root / "annotations_positions" / f"{frame:08d}.json"
    people = json.loads(path.read_text(encoding="utf-8"))
    view_number = int(camera[1:]) - 1
    boxes = []
    for person in people:
        view = next((v for v in person.get("views", []) if int(v["viewNum"]) == view_number), None)
        if view is not None:
            b = [float(view[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
            if b[0] >= 0 and b[1] >= 0 and b[2] > b[0] and b[3] > b[1]:
                boxes.append(b)
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def matched_gt(gt: np.ndarray, detections: np.ndarray) -> set[int]:
    if not len(gt) or not len(detections):
        return set()
    lo = np.maximum(gt[:, None, :2], detections[None, :, :2])
    hi = np.minimum(gt[:, None, 2:], detections[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    gt_area = (gt[:, 2:] - gt[:, :2]).prod(axis=1)[:, None]
    det_area = (detections[:, 2:] - detections[:, :2]).prod(axis=1)[None, :]
    iou = np.divide(intersection, gt_area + det_area - intersection,
                    out=np.zeros_like(intersection), where=(gt_area + det_area - intersection) > 0)
    valid = iou >= 0.5
    score = np.where(valid, min(iou.shape) + 1 + iou, 0)
    rows, columns = linear_sum_assignment(-score)
    return {int(r) for r, c in zip(rows, columns) if valid[r, c]}


def draw_frame(image: np.ndarray, gt: np.ndarray, raw: pd.DataFrame,
               camera: str, frame: int, width: int) -> np.ndarray:
    height = round(image.shape[0] * width / image.shape[1])
    scale = width / image.shape[1]
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    left, right = resized.copy(), resized.copy()
    strong = raw.loc[raw.confidence >= 0.25]
    matched = matched_gt(gt, strong[BOX].to_numpy(dtype=float))

    def rectangle(canvas: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str) -> None:
        x1, y1, x2, y2 = (int(round(float(v) * scale)) for v in box)
        x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
        y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
        if x2 <= x1 or y2 <= y1:
            return
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)

    for index, box in enumerate(gt):
        rectangle(left, box, (0, 255, 255) if index in matched else (0, 0, 255),
                  "GT" if index in matched else "MISSED@.25")
    for row in raw.itertuples(index=False):
        if row.confidence < 0.10:
            continue
        color = (0, 220, 0) if row.confidence >= 0.25 else (0, 180, 255)
        rectangle(right, [row.x1, row.y1, row.x2, row.y2], color, f"{row.confidence:.2f}")

    canvas = np.zeros((height + 78, width * 2, 3), dtype=np.uint8)
    canvas[78:, :width], canvas[78:, width:] = left, right
    labels = [f"{camera} frame {frame:08d} | GT: {len(gt)} | matched@.25: {len(matched)}",
              f"YOLO raw | >=.25: {len(strong)} | .10-.25: {len(raw) - len(strong)}"]
    for i, title in enumerate(labels):
        cv2.putText(canvas, title, (i * width + 12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.64, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Red left: no IoU>=.5 match at confidence .25; orange right: confidence .10-.25",
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (210, 210, 210), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-csv", type=Path, default=Path("results/detection_audit_20260930_030905/raw_detections.csv"))
    p.add_argument("--dataset-root", type=Path, default=Path("data/raw/WILDTRACK"))
    p.add_argument("--output", type=Path, default=Path("results/visual_raw_detection_check"))
    p.add_argument("--video-frames", type=int, default=80, help="Consecutive frames per camera; 0 skips videos")
    p.add_argument("--width", type=int, default=960, help="Width of each panel")
    a = p.parse_args()
    if not a.raw_csv.is_file():
        p.error(f"No raw detection CSV: {a.raw_csv}")
    raw = pd.read_csv(a.raw_csv)
    missing = {"camera", "frame", "confidence", *BOX} - set(raw.columns)
    if missing:
        p.error(f"Missing CSV columns: {sorted(missing)}")
    if a.width < 400 or a.video_frames < 0:
        p.error("Use --width >= 400 and --video-frames >= 0")
    raw = raw.loc[(raw.camera.isin(SAMPLES)) & (raw.confidence >= 0.10)].copy()
    raw.frame = raw.frame.astype(int)
    grouped = {(cam, int(frame)): group for (cam, frame), group in raw.groupby(["camera", "frame"])}
    a.output.mkdir(parents=True, exist_ok=True)
    print(f"Input detections: {a.raw_csv.resolve()}", flush=True)
    for camera, samples in SAMPLES.items():
        folder = a.output / camera
        folder.mkdir(exist_ok=True)
        images = a.dataset_root / "Image_subsets" / camera
        frames = sorted(int(path.stem) for path in images.glob("*.png") if path.stem.isdigit())
        if not frames:
            raise FileNotFoundError(f"No images found in {images}")
        selection = sorted(set(samples + [frames[0]]))
        absent = set(selection) - set(frames)
        if absent:
            raise FileNotFoundError(f"Missing {camera} images for frames: {sorted(absent)}")

        def render(frame: int) -> np.ndarray:
            image_path = images / f"{frame:08d}.png"
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            group = grouped.get((camera, frame), raw.iloc[:0])
            return draw_frame(image, gt_boxes(a.dataset_root, camera, frame), group, camera, frame, a.width)

        for frame in selection:
            path = folder / f"frame_{frame:08d}.jpg"
            if not cv2.imwrite(str(path), render(frame)):
                raise OSError(f"Could not save {path}")
        if a.video_frames:
            video_path = folder / "detections.mp4"
            writer = None
            count = 0
            try:
                for frame in frames[:a.video_frames]:
                    canvas = render(frame)
                    if writer is None:
                        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 2, (canvas.shape[1], canvas.shape[0]))
                        if not writer.isOpened():
                            raise OSError(f"Could not open video writer for {video_path}")
                    writer.write(canvas)
                    count += 1
            finally:
                if writer is not None:
                    writer.release()
            print(f"{camera}: {len(selection)} images, video {count} frames: {video_path}", flush=True)
        else:
            print(f"{camera}: {len(selection)} images: {folder}", flush=True)
    print(f"Results: {a.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
