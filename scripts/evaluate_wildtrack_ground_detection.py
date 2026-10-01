"""Ground detection metrics under WILDTRACK_MEASUREMENT_V1, without identities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mct_research.wildtrack_geometry import position_id_to_world_m
from mct_research.wildtrack_integrity import (
    PROTOCOL_ID, add_manifest_arguments, load_manifest, select_frames,
    validate_frame_rows,
)
from mct_research.wildtrack_matching import threshold_aware_assignment
from mct_research.wildtrack_visibility import evaluation_visible

RADIUS_M = 0.5
# Derived half-cell support: contract completion, not an authors-defined polygon.
# Exact versioned bounds avoid floating derivation rounding at exclusive edges.
X_MIN, X_MAX = -3.0125, 8.9875
Y_MIN, Y_MAX = -9.0125, 26.9875
FRAME_COLUMNS = ["frame_name", "frame_ordinal", "split", "gt_count",
                 "prediction_count", "ignored_prediction_count", "tp", "fp", "fn"]
MATCH_COLUMNS = ["frame_name", "gt_person_id", "prediction_row", "prediction_id",
                 "gt_x_m", "gt_y_m", "pred_x_m", "pred_y_m", "distance_m"]


def camera_universe(cameras: list[str]) -> str:
    selected = set(cameras)
    if len(selected) != len(cameras):
        raise ValueError("Select unique cameras")
    scopes = {frozenset(("C1", "C3")): "C1+C3",
              **{frozenset((f"C{i}",)): f"C{i}" for i in range(1, 8)},
              frozenset(("C1", "C6")): "C1+C6",
              frozenset(f"C{i}" for i in range(1, 8)): "WT7"}
    if frozenset(selected) not in scopes:
        raise ValueError("Supported camera scopes: one C1..C7, C1+C3, C1+C6, or all C1..C7")
    return scopes[frozenset(selected)]


def in_support(x, y):
    return (X_MIN <= x) & (x < X_MAX) & (Y_MIN <= y) & (y < Y_MAX)


def validate_predictions(rows: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    missing = {"frame_name", "x_m", "y_m"} - set(rows.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")
    result = validate_frame_rows(rows, manifest)
    for column in ("x_m", "y_m"):
        result[column] = pd.to_numeric(result[column], errors="raise")
    if not np.isfinite(result[["x_m", "y_m"]].to_numpy(dtype=float)).all():
        raise ValueError("Prediction ground coordinates must be finite")
    # Zero-based CSV data-row number, retained through split/AOI selection.
    result["prediction_row"] = np.arange(len(result))
    return result


def load_gt(annotation_path: Path, universe: str) -> list[dict]:
    with annotation_path.open(encoding="utf-8") as handle:
        persons = json.load(handle)
    gt = []
    seen = set()
    for person in persons:
        x, y, _ = position_id_to_world_m(person["positionID"])
        person_id = person["personID"]
        if person_id in seen:
            raise ValueError(f"Duplicate GT personID in {annotation_path}: {person_id}")
        seen.add(person_id)
        if in_support(x, y) and evaluation_visible(person, universe):
            gt.append({"person_id": person_id, "x_m": x, "y_m": y})
    return gt


def evaluate(manifest: pd.DataFrame, predictions: pd.DataFrame, split: str,
             cameras: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    universe = camera_universe(cameras)
    predictions = validate_predictions(predictions, manifest)
    frames = select_frames(manifest, split)
    predictions = predictions[predictions.frame_name.isin(frames.frame_name)]
    groups = {name: group for name, group in predictions.groupby("frame_name", sort=False)}
    empty = predictions.iloc[:0]
    frame_rows, match_rows = [], []
    for frame in frames.itertuples(index=False):
        gt = load_gt(Path(frame.annotation_path), universe)
        raw = groups.get(frame.frame_name, empty)
        pred = raw[in_support(raw.x_m, raw.y_m)].reset_index(drop=True)
        pred_xy = pred[["x_m", "y_m"]].to_numpy(dtype=float)
        gt_xy = np.array([[p["x_m"], p["y_m"]] for p in gt], dtype=float).reshape(-1, 2)
        distances = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
        matched = threshold_aware_assignment(distances, RADIUS_M)
        for pred_index, gt_index, distance in matched:
            p, g = pred.iloc[pred_index], gt[gt_index]
            match_rows.append({"frame_name": frame.frame_name,
                               "gt_person_id": g["person_id"],
                               "prediction_row": int(p.prediction_row),
                               "prediction_id": p.get("prediction_id", ""),
                               "gt_x_m": g["x_m"], "gt_y_m": g["y_m"],
                               "pred_x_m": p.x_m, "pred_y_m": p.y_m,
                               "distance_m": distance})
        tp = len(matched)
        frame_rows.append({"frame_name": frame.frame_name, "frame_ordinal": frame.frame_ordinal,
                           "split": frame.split, "gt_count": len(gt),
                           "prediction_count": len(pred), "ignored_prediction_count": len(raw) - len(pred),
                           "tp": tp, "fp": len(pred) - tp, "fn": len(gt) - tp})
    per_frame = pd.DataFrame(frame_rows, columns=FRAME_COLUMNS)
    matches = pd.DataFrame(match_rows, columns=MATCH_COLUMNS)
    totals = per_frame[["gt_count", "prediction_count", "ignored_prediction_count", "tp", "fp", "fn"]].sum()
    tp, fp, fn = (int(totals[k]) for k in ("tp", "fp", "fn"))
    count_gt = int(totals.gt_count)
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else float("nan")
    summary = {"protocol_id": PROTOCOL_ID, "scope": universe, "split": split,
               "radius_m": RADIUS_M, "frames": len(per_frame),
               "gt_count": count_gt, "prediction_count": int(totals.prediction_count),
               "ignored_prediction_count": int(totals.ignored_prediction_count),
               "TP": tp, "FP": fp, "FN": fn,
               "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
               "MODA": 1 - ratio(fp + fn, count_gt),
               "MODP": 1 - ratio(matches.distance_m.sum(), RADIUS_M * tp),
               "mean_matched_distance_m": matches.distance_m.mean(),
               "median_matched_distance_m": matches.distance_m.median(),
               "p90_matched_distance_m": matches.distance_m.quantile(0.9)}
    return pd.DataFrame([summary]), per_frame, matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_manifest_arguments(parser)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cameras", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    camera_universe(args.cameras)
    missing = {f"{camera}_image_path" for camera in args.cameras} - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing selected camera paths: {sorted(missing)}")
    predictions = pd.read_csv(args.predictions, dtype={"frame_name": str}, keep_default_na=False)
    summary, per_frame, matches = evaluate(manifest, predictions, args.split, args.cameras)
    metadata = {"protocol_id": PROTOCOL_ID, "role": "ground_detection_evaluator",
                "selected_cameras": sorted(args.cameras), "split": args.split,
                "independent_test": args.split == "test", "radius_m": RADIUS_M,
                "manifest_path": str(args.manifest.resolve()),
                "predictions_path": str(args.predictions.resolve()),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                "aoi_policy": "WILDTRACK_MEASUREMENT_V1 contract completion; not an official polygon",
                "aoi_bounds_m": {"x_min": X_MIN, "x_max_exclusive": X_MAX,
                                 "y_min": Y_MIN, "y_max_exclusive": Y_MAX},
                "prediction_row": "zero-based input CSV data-row number; no deduplication"}
    # Input validation and all evaluation complete before creating outputs.
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (("summary", summary), ("per_frame", per_frame), ("matches", matches)):
        table.to_csv(args.output / f"{name}.csv", index=False)
    (args.output / "measurement_protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
