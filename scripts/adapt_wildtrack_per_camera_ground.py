"""Lossless detector + geometry adapter; no tracker, ReID or association."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mct_research.wildtrack_integrity import (
    PROTOCOL_ID, add_manifest_arguments, load_manifest, select_frames, validate_frame_rows,
)
from mct_research.wildtrack_projection import (
    CAMERA_CALIBRATION_NAMES, load_calibration, image_point_to_ground,
)

ADAPTER_ID = "WILDTRACK_PER_CAMERA_GROUND_V1"
OUTPUT_COLUMNS = ["frame_name", "frame_index", "camera_id", "prediction_id", "x_m", "y_m",
                  "source_detection_id", "source_row"]


def adapt(detections: pd.DataFrame, manifest: pd.DataFrame, camera: str,
          split: str, calibrations_root: Path) -> pd.DataFrame:
    if camera not in CAMERA_CALIBRATION_NAMES:
        raise ValueError("Camera must be C1..C7")
    missing = {"frame_name", "camera_id", "detection_id", "foot_u", "foot_v"} - set(detections)
    if missing:
        raise ValueError(f"Detector ledger missing columns: {sorted(missing)}")
    validated = validate_frame_rows(detections, manifest)
    validated["source_row"] = np.arange(len(validated))
    frames = select_frames(manifest, split)
    selected = validated[validated.camera_id.eq(camera) & validated.frame_name.isin(frames.frame_name)]
    selected = selected.copy().reset_index(drop=True)
    if selected.detection_id.isna().any() or selected.detection_id.astype(str).str.strip().eq("").any():
        raise ValueError("Selected detection_id must be nonempty")
    feet = selected[["foot_u", "foot_v"]].to_numpy(dtype=float)
    if not np.isfinite(feet).all():
        raise ValueError("Selected foot coordinates must be finite")
    calibration = load_calibration(calibrations_root, camera)
    rows = []
    for row in selected.itertuples(index=False):
        point = image_point_to_ground(float(row.foot_u), float(row.foot_v), *calibration)
        if np.asarray(point).shape != (2,) or not np.isfinite(point).all():
            raise ValueError(f"Non-finite/invalid projection for source row {row.source_row}")
        rows.append({"frame_name": row.frame_name, "frame_index": int(row.frame_index),
                     "camera_id": camera,
                     "prediction_id": f"{camera}:{row.frame_name}:{row.detection_id}:{row.source_row}",
                     "x_m": float(point[0]), "y_m": float(point[1]),
                     "source_detection_id": row.detection_id, "source_row": int(row.source_row)})
    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if len(result) != len(selected):
        raise RuntimeError("Adapter row-count invariant violated")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_manifest_arguments(parser)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--camera", choices=sorted(CAMERA_CALIBRATION_NAMES), required=True)
    parser.add_argument("--calibrations", type=Path, default=Path("data/raw/WILDTRACK/calibrations"))
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if f"{args.camera}_image_path" not in manifest:
        raise ValueError("Manifest missing selected camera image paths")
    detections = pd.read_csv(args.detections, dtype={"frame_name": str, "detection_id": str}, keep_default_na=False)
    result = adapt(detections, manifest, args.camera, args.split, args.calibrations)
    name = CAMERA_CALIBRATION_NAMES[args.camera]
    calibration_files = [args.calibrations / "intrinsic_zero" / f"intr_{name}.xml",
                         args.calibrations / "extrinsic" / f"extr_{name}.xml"]
    metadata = {"adapter_id": ADAPTER_ID, "protocol_id": PROTOCOL_ID,
                "role": "detector_plus_geometry_per_camera_diagnostic", "camera": args.camera,
                "split": args.split, "manifest": str(args.manifest.resolve()),
                "input_ledger": str(args.detections.resolve()),
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "input_ledger_sha256": hashlib.sha256(args.detections.read_bytes()).hexdigest(),
                "calibration_source": str(args.calibrations.resolve()),
                "calibration_files_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in calibration_files},
                "units": "metres", "ground_plane_z_m": 0.0, "aoi_filter_applied": False,
                "selected_input_count": len(result), "output_count": len(result),
                "prediction_id_mapping": "camera:frame_name:detection_id:zero-based input data-row number"}
    # Preflight and projection finish before any output; never overwrite an old run.
    args.output.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output / "predictions.csv", index=False)
    (args.output / "measurement_protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Selected detections = output predictions = {len(result)}")


if __name__ == "__main__":
    main()
