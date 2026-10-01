"""Frame/camera/crop integrity for WILDTRACK_MEASUREMENT_V1.

No matching or model policy lives here. Repeated frame names in a ledger are
normal (multiple persons); the manifest mapping itself must be one-to-one.
"""

import json
from pathlib import Path

import pandas as pd

PROTOCOL_ID = "WILDTRACK_MEASUREMENT_V1"
SPLITS = ("development", "validation", "test", "full_diagnostic")


def add_manifest_arguments(parser) -> None:
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)


def _integers(values: pd.Series, label: str) -> pd.Series:
    text = values.astype(str)
    if not text.str.fullmatch(r"[0-9]+").all():
        raise ValueError(f"{label} must contain nonnegative integers")
    return text.map(int)


def load_manifest(path: Path) -> pd.DataFrame:
    manifest = pd.read_csv(path, dtype={"frame_name": str}, keep_default_na=False)
    required = {"protocol_id", "frame_ordinal", "frame_name", "split", "annotation_path"}
    if not required <= set(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required - set(manifest.columns))}")
    if len(manifest) != 400:
        raise ValueError("Manifest must contain exactly 400 frames")
    if not manifest.protocol_id.eq(PROTOCOL_ID).all():
        raise ValueError("Unexpected manifest protocol_id")
    manifest["frame_ordinal"] = _integers(manifest.frame_ordinal, "frame_ordinal")
    if manifest.frame_ordinal.tolist() != list(range(400)):
        raise ValueError("Manifest frame_ordinal must be unique and ordered 0..399")
    numbers = _integers(manifest.frame_name, "frame_name")
    if manifest.frame_name.duplicated().any() or numbers.duplicated().any():
        raise ValueError("Duplicate manifest frame mapping")
    if not numbers.diff().iloc[1:].eq(5).all():
        raise ValueError("Manifest numeric temporal step must be 5")
    expected = ["development"] * 320 + ["validation"] * 40 + ["test"] * 40
    if manifest.split.tolist() != expected:
        raise ValueError("Manifest split must follow 320/40/40")
    path_columns = ["annotation_path"] + [c for c in manifest if c.endswith("_image_path")]
    for column in path_columns:
        for frame_name, value in zip(manifest.frame_name, manifest[column]):
            item = Path(value)
            if not item.is_file():
                raise ValueError(f"Manifest {column} is not a regular file: {value}")
            if item.stem != frame_name:
                raise ValueError(f"Manifest path/frame_name mismatch: {value} != {frame_name}")
    return manifest


def select_frames(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return (manifest if split == "full_diagnostic" else manifest[manifest.split == split]).copy()


def validate_frame_rows(rows: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    if "frame_name" not in rows:
        raise ValueError("CSV requires canonical frame_name; legacy numeric frame alone is insufficient")
    result = rows.copy()
    ordinals = manifest.set_index("frame_name").frame_ordinal
    if not result.frame_name.isin(ordinals.index).all():
        unknown = result.loc[~result.frame_name.isin(ordinals.index), "frame_name"].tolist()
        raise ValueError(f"Unknown frame_name in manifest: {unknown[:5]}")
    expected = result.frame_name.map(ordinals)
    if "frame_index" in result:
        actual = _integers(result.frame_index, "frame_index")
        if not actual.eq(expected).all():
            raise ValueError("frame_index must equal manifest frame_ordinal for frame_name")
    if "frame" in result:
        if not _integers(result.frame, "frame").eq(result.frame_name.map(int)).all():
            raise ValueError("Legacy frame timestamp disagrees with frame_name")
    result["frame_index"] = expected.astype(int)
    return result


def select_camera_rows(rows: pd.DataFrame, cameras: list[str]) -> pd.DataFrame:
    if "camera_id" not in rows:
        raise ValueError("CSV requires camera_id")
    return rows[rows.camera_id.isin(cameras)].copy().reset_index(drop=True)


def select_rows(rows: pd.DataFrame, manifest: pd.DataFrame, frames: pd.DataFrame,
                cameras: list[str]) -> pd.DataFrame:
    validated = validate_frame_rows(rows, manifest)
    selected = select_camera_rows(validated, cameras)
    return selected[selected.frame_name.isin(frames.frame_name)].reset_index(drop=True)


def common_visible_ids(annotation_path: Path, camera_a: str, camera_b: str) -> set[int]:
    """Existing pair GT visibility, evaluated at an actual manifest path."""
    from mct_research.wildtrack_visibility import valid_bbox

    with annotation_path.open(encoding="utf-8") as file:
        persons = json.load(file)
    required = {int(camera_a[1:]) - 1, int(camera_b[1:]) - 1}
    return {int(person["personID"]) for person in persons if required <= {
        int(view["viewNum"]) for view in person.get("views", []) if valid_bbox(view)
    }}


def preflight_crops(rows: pd.DataFrame, root: Path) -> list[str]:
    if "crop_path" not in rows:
        raise ValueError("CSV requires crop_path")
    paths = []
    errors = []
    for index, row in rows.iterrows():
        value = row["crop_path"]
        text = "" if pd.isna(value) else str(value).strip()
        path = root / text
        status = row.get("crop_status", "valid")
        if text.lower() in {"", "nan"} or status != "valid" or not path.is_file():
            errors.append(f"row {index}: crop_path={value!r}, crop_status={status!r}")
        else:
            paths.append(str(path.resolve()))
    if errors:
        raise ValueError("Crop preflight failed; no partial feature evaluation: " + "; ".join(errors[:5]))
    return paths


def save_crop(crop, path: Path, root: Path, min_width: int = 0,
              min_height: int = 0) -> tuple[str, str]:
    """Preserve the caller's ledger even when no usable crop can be saved."""
    import cv2

    if crop.size == 0:
        return "", "empty"
    if crop.shape[1] < min_width or crop.shape[0] < min_height:
        return "", "too_small"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(path), crop)
    except (OSError, cv2.error):
        success = False
    if not success or not path.is_file():
        return "", "write_failed"
    return path.relative_to(root).as_posix(), "valid"


def write_measurement_metadata(output: Path, manifest_path: Path, split: str,
                               role: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "measurement_protocol.json").write_text(json.dumps({
        "protocol_id": PROTOCOL_ID, "manifest": str(manifest_path.resolve()),
        "split": split, "role": role,
        "independent_test": split == "test",
    }, indent=2), encoding="utf-8")
