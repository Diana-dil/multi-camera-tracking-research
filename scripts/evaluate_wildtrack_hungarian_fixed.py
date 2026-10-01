from __future__ import annotations

import argparse
import json
from pathlib import Path

from mct_research.wildtrack_integrity import (
    add_manifest_arguments,
    load_manifest,
    select_frames,
    select_rows,
    write_measurement_metadata,
)

import numpy as np
import pandas as pd

from evaluate_wildtrack_hungarian import evaluate_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Оценка фиксированных параметров венгерского "
            "межкамерного сопоставления без повторной настройки."
        )
    )

    parser.add_argument(
        "--features-dir",
        type=Path,
        required=True,
        help=(
            "Папка с detections_with_features.csv "
            "и embeddings.npy."
        ),
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "data/raw/WILDTRACK/annotations_positions"
        ),
    )

    parser.add_argument("--camera-a", required=True)
    parser.add_argument("--camera-b", required=True)

    parser.add_argument(
        "--geometry-threshold",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        required=True,
        help="Вес appearance-cost.",
    )

    parser.add_argument(
        "--acceptance-cost",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    add_manifest_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.alpha, args.geometry_threshold, args.acceptance_cost) != (0.75, 2.0, 0.5):
        raise ValueError("WILDTRACK_MEASUREMENT_V1 requires frozen alpha=0.75, geometry=2.0, acceptance=0.5")
    manifest = load_manifest(args.manifest)
    frames = select_frames(manifest, args.split)

    features_dir = args.features_dir.resolve()
    detections_path = (
        features_dir / "detections_with_features.csv"
    )
    embeddings_path = (
        features_dir / "embeddings.npy"
    )

    if not detections_path.exists():
        raise FileNotFoundError(detections_path)

    if not embeddings_path.exists():
        raise FileNotFoundError(embeddings_path)

    detections = pd.read_csv(
        detections_path, dtype={"frame_name": str}
    ).reset_index(drop=True)

    embeddings = np.load(
        embeddings_path
    )

    required_columns = {
        "frame",
        "camera_id",
        "detection_id",
        "matched_gt",
        "gt_person_id",
        "ground_x_m",
        "ground_y_m",
        "embedding_index",
    }

    missing = required_columns - set(
        detections.columns
    )

    if missing:
        raise ValueError(
            "В detections_with_features.csv "
            f"отсутствуют поля: {sorted(missing)}"
        )

    if len(detections) != len(embeddings):
        raise ValueError(
            "Количество detections не совпадает "
            "с количеством embeddings: "
            f"{len(detections)} != {len(embeddings)}"
        )

    detections = select_rows(detections, manifest, frames, [args.camera_a, args.camera_b])

    detections["frame"] = (
        detections["frame"].astype(int)
    )
    detections["matched_gt"] = (
        detections["matched_gt"].astype(int)
    )
    detections["gt_person_id"] = (
        detections["gt_person_id"].astype(int)
    )

    detections = detections[
        detections["camera_id"].isin(
            [args.camera_a, args.camera_b]
        )
    ].reset_index(drop=True)

    selected_frames = frames.frame_name.tolist()

    metrics, per_frame, assigned_pairs = (
        evaluate_frames(
            detections=detections,
            embeddings=embeddings,
            annotations_root=(
                args.annotations.resolve()
            ),
            frames=selected_frames,
            manifest_frames=frames,
            camera_a=args.camera_a,
            camera_b=args.camera_b,
            method="fused",
            geometry_threshold_m=(
                args.geometry_threshold
            ),
            alpha=args.alpha,
            acceptance_cost=(
                args.acceptance_cost
            ),
            keep_pair_rows=True,
        )
    )

    per_frame = per_frame.rename(columns={"frame": "frame_name"})
    assigned_pairs = assigned_pairs.rename(columns={"frame": "frame_name"})
    metrics["split"] = args.split
    metrics["source"] = (
        "fixed_parameters_without_retuning"
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = pd.DataFrame([metrics])

    summary.to_csv(
        args.output / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_frame.to_csv(
        args.output / "per_frame.csv",
        index=False,
        encoding="utf-8-sig",
    )

    assigned_pairs.to_csv(
        args.output / "assigned_pairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    split_info = {
        "camera_a": args.camera_a,
        "camera_b": args.camera_b,
        "split": args.split,
        "manifest": str(args.manifest.resolve()),
        "role": "active_fixed_diagnostic_evaluator",
        "evaluated_frames": selected_frames,
        "fixed_parameters": {
            "geometry_threshold_m": (
                args.geometry_threshold
            ),
            "alpha": args.alpha,
            "acceptance_cost": (
                args.acceptance_cost
            ),
        },
    }

    with (
        args.output / "config.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            split_info,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print()
    print("Фиксированные параметры:")
    print(
        f"  geometry threshold: "
        f"{args.geometry_threshold:.2f} м"
    )
    print(f"  alpha: {args.alpha:.2f}")
    print(
        f"  acceptance cost: "
        f"{args.acceptance_cost:.2f}"
    )
    print()
    print("Результат:")
    print(
        summary[
            [
                "split",
                "frames",
                "common_gt_ids",
                "detectable_gt_ids",
                "pair_detection_coverage",
                "predicted_pairs",
                "true_positive",
                "false_positive",
                "precision",
                "recall",
                "f1",
                "conditional_accuracy",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print()
    print(
        "Файлы сохранены:",
        args.output.resolve(),
    )

    write_measurement_metadata(args.output, args.manifest, args.split,
                               "active_fixed_diagnostic_evaluator")


if __name__ == "__main__":
    main()
