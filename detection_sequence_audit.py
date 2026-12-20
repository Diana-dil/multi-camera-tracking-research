r"""Audit raw YOLO detections and saved tracking observations on WILDTRACK.

Run from the repository root with the existing virtual environment:

    .\.venv\Scripts\python.exe .\detection_sequence_audit.py

The default run processes the first 400 frames of C1 and C3 at confidence
0.10, then compares detections at 0.25 with the previously saved tracker
observations. It never changes those observations. For an offline audit of an
existing raw-detections CSV, pass --raw-csv and its original --conf.

The GT convention deliberately matches scripts/evaluate_wildtrack_tracklets.py:
views with xmin/ymin >= 0 and positive area, without clipping coordinates to
the image. The primary assignment maximizes summed IoU before applying the
0.5 threshold. This lets us compare its saved true-positive counts directly.
Unmatched predictions may be real people outside annotated coverage, so this
script does not label them as detector false positives or compute precision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
RAW_COLUMNS = ["camera", "frame", "confidence", *BOX_COLUMNS]
IOU_THRESHOLD = 0.5


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/WILDTRACK"))
    parser.add_argument("--baseline-root", type=Path, default=Path("results"))
    parser.add_argument("--cameras", nargs="+", choices=[f"C{i}" for i in range(1, 8)], default=["C1", "C3"])
    parser.add_argument("--frames", type=int, default=400, help="First N sorted images per camera (in inference mode).")
    parser.add_argument("--model", type=Path, default=Path("yolo11n.pt"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.10, help="Inference confidence, or the cutoff used to create --raw-csv.")
    parser.add_argument("--iou", type=float, default=0.70, help="YOLO NMS IoU, not the GT match threshold.")
    parser.add_argument("--device", default=None, help="Optional Ultralytics device override, e.g. 0 or cpu.")
    parser.add_argument("--reference-conf", type=float, default=0.25, help="Raw confidence for comparison to the saved tracker.")
    parser.add_argument("--thresholds", default="0.10,0.25,0.50", help="Raw confidence thresholds to evaluate from the single cached run.")
    parser.add_argument("--raw-csv", type=Path, help="Analyze existing raw detections without running YOLO.")
    parser.add_argument("--saved-c1", type=Path, help="Optional C1 observations.csv override.")
    parser.add_argument("--saved-c3", type=Path, help="Optional C3 observations.csv override.")
    parser.add_argument("--output", type=Path, default=Path("results") / ("detection_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S")))
    return parser.parse_args()


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    intersection = np.maximum(
        0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    ).prod(axis=2)
    area_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(1e-12, area_a[:, None] + area_b[None, :] - intersection)


def match_legacy(matrix: np.ndarray) -> list[tuple[int, int]]:
    """Mirror the existing local evaluator's IoU assignment and gate."""
    if matrix.size == 0:
        return []
    rows, cols = linear_sum_assignment(1.0 - matrix)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if matrix[r, c] >= IOU_THRESHOLD]


def load_gt(root: Path, camera: str, frame: int) -> tuple[list[int], np.ndarray]:
    path = root / "annotations_positions" / f"{frame:08d}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing WILDTRACK annotation: {path}")
    people = json.loads(path.read_text(encoding="utf-8"))
    person_ids: list[int] = []
    boxes: list[list[float]] = []
    view_num = int(camera[1:]) - 1
    for person in people:
        view = next((v for v in person.get("views", []) if int(v["viewNum"]) == view_num), None)
        if view is None:
            continue
        box = [float(view[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        if box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]:
            continue
        person_ids.append(int(person["personID"]))
        boxes.append(box)
    return person_ids, np.asarray(boxes, dtype=float).reshape(-1, 4)


def load_saved(args: argparse.Namespace, camera: str) -> pd.DataFrame:
    override = getattr(args, f"saved_{camera.lower()}", None)
    path = override or args.baseline_root / f"wildtrack_tracklets_{camera}" / "observations.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved tracker observations: {path}")
    observations = pd.read_csv(path)
    missing = set(["frame_name", "confidence", *BOX_COLUMNS]) - set(observations.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    observations["frame"] = pd.to_numeric(observations["frame_name"], errors="raise").astype(int)
    return observations


def check_baseline_configs(args: argparse.Namespace) -> dict:
    """Stop early if saved results used different detector settings."""
    checks: dict[str, dict] = {}
    for camera in args.cameras:
        config_path = args.baseline_root / f"wildtrack_tracklets_{camera}" / "config.json"
        if not config_path.is_file():
            print(f"Warning: baseline config not found for {camera}: {config_path}")
            checks[camera] = {"status": "missing", "path": str(config_path)}
            continue
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        expected = {
            "imgsz": args.imgsz,
            "confidence_threshold": args.reference_conf,
            "nms_iou_threshold": args.iou,
        }
        differences = {
            key: {"saved": config[key], "requested": value}
            for key, value in expected.items()
            if key in config and not np.isclose(float(config[key]), float(value))
        }
        if "model" in config and Path(str(config["model"])).name != args.model.name:
            differences["model"] = {"saved": config["model"], "requested": str(args.model)}
        if differences:
            raise ValueError(f"Baseline detector settings differ for {camera}: {differences}. "
                             "Use the original weights and reference settings before comparing runs.")
        checks[camera] = {"status": "compatible_settings", "path": str(config_path), "config": config}
    return checks


def collect_raw(args: argparse.Namespace, target: Path) -> tuple[pd.DataFrame, list[tuple[str, int]], dict]:
    if args.raw_csv is not None:
        if not args.raw_csv.is_file():
            raise FileNotFoundError(args.raw_csv)
        raw = pd.read_csv(args.raw_csv)
        if set(RAW_COLUMNS) - set(raw.columns):
            raise ValueError(f"{args.raw_csv} lacks columns {sorted(set(RAW_COLUMNS) - set(raw.columns))}")
        raw["frame"] = pd.to_numeric(raw["frame"], errors="raise").astype(int)
        raw = raw.loc[raw.camera.isin(args.cameras)].copy()
        if raw.empty:
            raise ValueError("--raw-csv has no rows for the selected cameras")
        frames = sorted({(str(row.camera), int(row.frame)) for row in raw[["camera", "frame"]].itertuples(index=False)})
        destination = target / "raw_detections.csv"
        if args.raw_csv.resolve() != destination.resolve():
            raw.to_csv(destination, index=False)
        return raw, frames, {"mode": "existing_csv", "input_csv": str(args.raw_csv.resolve())}

    if not args.model.is_file():
        raise FileNotFoundError(f"Use the original local weights with --model: {args.model}")
    from ultralytics import YOLO
    import ultralytics

    model = YOLO(str(args.model))
    all_frames: list[tuple[str, int]] = []
    path = target / "raw_detections.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        for camera in args.cameras:
            image_dir = args.dataset_root / "Image_subsets" / camera
            images = sorted(image_dir.glob("*.png"))[: args.frames]
            if not images or (args.frames > 0 and len(images) < args.frames):
                raise FileNotFoundError(f"Expected {args.frames} PNG images in {image_dir}; found {len(images)}")
            print(f"{camera}: {len(images)} images")
            for index, image_path in enumerate(images, start=1):
                frame = int(image_path.stem)
                all_frames.append((camera, frame))
                settings = dict(classes=[0], conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)
                if args.device is not None:
                    settings["device"] = args.device
                result = model.predict(source=str(image_path), **settings)[0]
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    for box, score in zip(boxes, scores):
                        writer.writerow(dict(camera=camera, frame=frame, confidence=float(score), **dict(zip(BOX_COLUMNS, map(float, box)))))
                if index % 25 == 0 or index == len(images):
                    output.flush()
                    print(f"{camera}: {index}/{len(images)}")
    raw = pd.read_csv(path)
    return raw, all_frames, {
        "mode": "yolo_predict",
        "ultralytics_version": ultralytics.__version__,
        "weights_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
    }


def analyze(args: argparse.Namespace, raw: pd.DataFrame, frames: list[tuple[str, int]], thresholds: list[float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    saved = {camera: load_saved(args, camera) for camera in args.cameras}
    selected = set(frames)
    if len(selected) != len(frames):
        raise ValueError("Duplicate camera/frame pairs in processed frames")
    if not set(zip(raw.camera, raw.frame)).issubset(selected):
        raise ValueError("Raw detections contain a frame outside processed frames")
    gt_rows: list[dict] = []
    frame_rows: list[dict] = []
    sweep_rows: list[dict] = []
    for camera, frame in frames:
        r_all = raw.loc[(raw.camera == camera) & (raw.frame == frame)].reset_index(drop=True)
        r = r_all.loc[r_all.confidence >= args.reference_conf].reset_index(drop=True)
        s = saved[camera].loc[saved[camera].frame == frame].reset_index(drop=True)
        person_ids, gt = load_gt(args.dataset_root, camera, frame)
        rg = pairwise_iou(gt, r[BOX_COLUMNS].to_numpy())
        sg = pairwise_iou(gt, s[BOX_COLUMNS].to_numpy())
        raw_pairs = match_legacy(rg)
        saved_pairs = match_legacy(sg)
        raw_by_gt = {g: d for g, d in raw_pairs}
        saved_by_gt = {g: d for g, d in saved_pairs}
        raw_only = set(raw_by_gt) - set(saved_by_gt)
        saved_only = set(saved_by_gt) - set(raw_by_gt)
        overlap = sum((Counter(float(v) for v in r.confidence) & Counter(float(v) for v in s.confidence)).values())
        saved_scores = set(float(v) for v in s.confidence)
        raw_missing = 0
        for gi in sorted(raw_only):
            if float(r.iloc[raw_by_gt[gi]].confidence) not in saved_scores:
                raw_missing += 1
        miss_iou = np.max(rg, axis=1) if len(r) else np.zeros(len(gt))
        frame_rows.append(dict(
            camera=camera, frame=frame, gt=len(gt), raw_boxes=len(r), saved_boxes=len(s),
            raw_tp=len(raw_pairs), saved_tp=len(saved_pairs), raw_only_gt=len(raw_only),
            saved_only_gt=len(saved_only), raw_only_gt_detection_absent=raw_missing,
            saved_confidences_present_in_raw=overlap,
            raw_gt_missed_max_iou_lt_0_1=int(sum(i not in raw_by_gt and mx < 0.1 for i, mx in enumerate(miss_iou))),
            raw_gt_missed_max_iou_0_1_to_0_5=int(sum(i not in raw_by_gt and 0.1 <= mx < 0.5 for i, mx in enumerate(miss_iou))),
            raw_gt_missed_max_iou_ge_0_5=int(sum(i not in raw_by_gt and mx >= 0.5 for i, mx in enumerate(miss_iou))),
        ))
        for i, pid in enumerate(person_ids):
            row = dict(camera=camera, frame=frame, person_id=pid,
                       gt_width=float(gt[i, 2] - gt[i, 0]), gt_height=float(gt[i, 3] - gt[i, 1]),
                       raw_matched=i in raw_by_gt, saved_matched=i in saved_by_gt,
                       raw_max_iou=float(miss_iou[i]),
                       saved_max_iou=float(sg[i].max()) if len(s) else 0.0)
            row["raw_confidence"] = float(r.iloc[raw_by_gt[i]].confidence) if i in raw_by_gt else np.nan
            row["saved_confidence"] = float(s.iloc[saved_by_gt[i]].confidence) if i in saved_by_gt else np.nan
            gt_rows.append(row)
        for threshold in thresholds:
            if threshold < args.conf - 1e-8:
                continue
            subset = r_all.loc[r_all.confidence >= threshold]
            matches = match_legacy(pairwise_iou(gt, subset[BOX_COLUMNS].to_numpy()))
            sweep_rows.append(dict(camera=camera, frame=frame, threshold=threshold, gt=len(gt),
                                   raw_boxes=len(subset), raw_tp=len(matches)))
    return pd.DataFrame(frame_rows), pd.DataFrame(gt_rows), pd.DataFrame(sweep_rows)


def main() -> None:
    args = arguments()
    if args.frames <= 0 or not 0 < args.conf <= args.reference_conf <= 1 or not 0 < args.iou <= 1:
        raise ValueError("Require frames > 0, 0 < conf <= reference-conf <= 1, and 0 < iou <= 1")
    if len(args.cameras) != len(set(args.cameras)):
        raise ValueError("Duplicate cameras")
    thresholds = sorted(set(float(t.strip()) for t in args.thresholds.split(",") if t.strip()))
    if not thresholds or not all(0 < t <= 1 for t in thresholds):
        raise ValueError("--thresholds must contain confidence values in (0, 1]")
    # Preflight inputs so the user is not asked to rerun inference after a missing CSV.
    for camera in args.cameras:
        load_saved(args, camera)
    baseline_configs = check_baseline_configs(args)
    args.output.mkdir(parents=True, exist_ok=False)
    raw, frames, provenance = collect_raw(args, args.output)
    pd.DataFrame(frames, columns=["camera", "frame"]).to_csv(args.output / "processed_frames.csv", index=False)
    per_frame, per_person, sweep = analyze(args, raw, frames, thresholds)
    per_frame.to_csv(args.output / "frame_summary.csv", index=False)
    per_person.to_csv(args.output / "gt_diagnostics.csv", index=False)
    by_camera = per_frame.groupby("camera").sum(numeric_only=True).drop(columns="frame", errors="ignore")
    by_camera.loc["TOTAL"] = by_camera.sum()
    by_camera.to_csv(args.output / "summary.csv")
    sweep_summary = sweep.groupby(["camera", "threshold"], as_index=False)[["gt", "raw_boxes", "raw_tp"]].sum()
    sweep_summary.to_csv(args.output / "confidence_sweep.csv", index=False)
    metadata = {
        "protocol": "GT: existing evaluator's valid view, no image clipping; maximize summed IoU, then require IoU >= 0.5. Unmatched detections are not necessarily false positives.",
        "dataset_root": str(args.dataset_root), "baseline_root": str(args.baseline_root),
        "cameras": args.cameras, "processed_frames": len(frames), "imgsz": args.imgsz,
        "inference_conf": args.conf, "nms_iou": args.iou, "model": str(args.model),
        "device": args.device, "reference_conf": args.reference_conf,
        "confidence_sweep": [t for t in thresholds if t >= args.conf - 1e-8],
        "baseline_configs": baseline_configs,
        **provenance,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nComparison at raw confidence", args.reference_conf)
    print(by_camera[["gt", "raw_boxes", "saved_boxes", "raw_tp", "saved_tp", "raw_only_gt", "saved_only_gt", "raw_only_gt_detection_absent"]].to_string())
    print("\nConfidence sweep (raw detections; GT matches only)")
    print(sweep_summary.to_string(index=False))
    print("\nResults:", args.output)


if __name__ == "__main__":
    main()
