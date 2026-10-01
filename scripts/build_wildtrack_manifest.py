"""Build WILDTRACK_MEASUREMENT_V1 from actual annotation basenames.

The 320/40 split of the first 360 frames is a research contract, not an
official WILDTRACK split. The last 40 frames are frozen test.
frame_name (annotation stem) is the canonical timestamp key.
"""

import argparse
import csv
from pathlib import Path

PROTOCOL_ID = "WILDTRACK_MEASUREMENT_V1"


def build_manifest(dataset_root: Path, cameras: list[str]) -> list[dict]:
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("Select unique cameras")
    if any(camera not in {f"C{i}" for i in range(1, 8)} for camera in cameras):
        raise ValueError("Cameras must be C1..C7")
    annotations = sorted((dataset_root / "annotations_positions").glob("*.json"))
    if len(annotations) != 400:
        raise ValueError(f"Expected exactly 400 annotations, found {len(annotations)}")
    names = [path.stem for path in annotations]
    if len(set(names)) != 400 or any(not name.isdecimal() for name in names):
        raise ValueError("Annotation basenames must be unique numeric timestamps")
    numbers = [int(name) for name in names]
    if any(b - a != 5 for a, b in zip(numbers, numbers[1:])):
        raise ValueError("Numeric temporal sampling step must equal 5")
    rows = []
    for ordinal, annotation in enumerate(annotations):
        if not annotation.is_file():
            raise FileNotFoundError(annotation)
        row = {
            "protocol_id": PROTOCOL_ID,
            "frame_ordinal": ordinal,
            "frame_name": annotation.stem,
            "split": "development" if ordinal < 320 else "validation" if ordinal < 360 else "test",
            "annotation_path": str(annotation.resolve()),
        }
        for camera in cameras:
            image = dataset_root / "Image_subsets" / camera / f"{annotation.stem}.png"
            if not image.is_file():
                raise FileNotFoundError(image)
            row[f"{camera}_image_path"] = str(image.resolve())
        rows.append(row)
    return rows


def write_manifest(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/WILDTRACK"))
    parser.add_argument("--cameras", nargs="+", default=[f"C{i}" for i in range(1, 8)])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build_manifest(args.dataset_root, args.cameras)
    write_manifest(rows, args.output)


if __name__ == "__main__":
    main()
