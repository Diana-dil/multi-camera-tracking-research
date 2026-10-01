"""Lossless per-camera adapter and visibility regressions; synthetic only."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mct_research.wildtrack_integrity import PROTOCOL_ID
from mct_research.wildtrack_projection import image_point_to_ground
from mct_research.wildtrack_visibility import evaluation_visible

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = script("adapt_wildtrack_per_camera_ground")
evaluator = script("evaluate_wildtrack_ground_detection")
ground = script("analyze_wildtrack_detection_ground")
validator = script("validate_wildtrack_geometry")


@pytest.fixture
def manifest():
    return pd.DataFrame({"frame_name": ["00000100", "00000105"], "frame_ordinal": [0, 1],
                         "split": ["development", "validation"]})


@pytest.fixture
def ledger():
    return pd.DataFrame({"frame_name": ["00000100"] * 3 + ["00000105"],
                         "frame_index": [0, 0, 0, 1], "camera_id": ["C1", "C3", "C1", "C1"],
                         "detection_id": [0, 0, 0, 1], "foot_u": [1.5] * 4, "foot_v": [2.5] * 4})


@pytest.fixture
def calibration(monkeypatch):
    # Camera at Z=100 cm, looking downward; normalized K.
    values = (np.eye(3), np.array([np.pi, 0., 0.]), np.array([[0.], [0.], [100.]]))
    monkeypatch.setattr(adapter, "load_calibration", lambda *args: values)
    return values


def adapt(ledger, manifest):
    return adapter.adapt(ledger, manifest, "C1", "development", Path("unused"))


def test_one_detection_one_prediction_and_no_silent_loss(ledger, manifest, calibration):
    selected = ledger[ledger.camera_id.eq("C1") & ledger.frame_name.eq("00000100")]
    result = adapt(ledger, manifest)
    assert len(result) == len(selected) == 2  # duplicated detector IDs/points retained
    assert result.source_row.tolist() == [0, 2]
    assert result.frame_index.tolist() == [0, 0]
    assert list(result.columns) == adapter.OUTPUT_COLUMNS


def test_prediction_id_deterministic_and_identity_independent(ledger, manifest, calibration):
    result = adapt(ledger, manifest)
    assert result.prediction_id.tolist() == ["C1:00000100:0:0", "C1:00000100:0:2"]
    ledger["track_id"] = [99, 98, 97, 96]
    ledger["global_id"] = 100
    ledger["matched_gt"] = 0
    ledger["crop_status"] = "too_small"
    ledger["crop_path"] = ""
    pd.testing.assert_frame_equal(result, adapt(ledger, manifest))


def test_adapter_camera_and_split_filtering(ledger, manifest, calibration):
    result = adapt(ledger, manifest)
    assert result.camera_id.tolist() == ["C1", "C1"]
    assert result.frame_name.tolist() == ["00000100", "00000100"]


def test_adapter_frame_name_validation_before_filtering(ledger, manifest, calibration):
    ledger.loc[1, "frame_name"] = "unknown"  # other camera must still be checked
    with pytest.raises(ValueError, match="Unknown frame_name"):
        adapt(ledger, manifest)


def test_adapter_frame_index_mismatch_rejected(ledger, manifest, calibration):
    ledger.loc[3, "frame_index"] = 0  # other split must still be checked
    with pytest.raises(ValueError, match="frame_index"):
        adapt(ledger, manifest)


def test_adapter_no_implicit_legacy_timestamp(ledger, manifest, calibration):
    ledger = ledger.drop(columns="frame_name").assign(frame=100)
    with pytest.raises(ValueError, match="frame_name"):
        adapt(ledger, manifest)


def test_adapter_optional_frame_index_derived(ledger, manifest, calibration):
    assert adapt(ledger.drop(columns="frame_index"), manifest).frame_index.tolist() == [0, 0]


def test_projection_in_metres_and_shared_implementation(ledger, manifest, calibration):
    result = adapt(ledger, manifest)
    assert result[["x_m", "y_m"]].to_numpy() == pytest.approx(np.array([[1.5, -2.5], [1.5, -2.5]]))
    assert adapter.image_point_to_ground is ground.image_point_to_ground is image_point_to_ground
    expected = validator.image_point_to_ground(1.5, 2.5, *calibration)
    assert result.iloc[0][["x_m", "y_m"]].to_numpy(dtype=float) == pytest.approx(expected)


def test_shared_calibration_loader():
    from mct_research.wildtrack_projection import load_calibration

    assert adapter.load_calibration is ground.load_calibration is load_calibration


def test_outside_aoi_projection_preserved(ledger, manifest, calibration, monkeypatch):
    monkeypatch.setattr(adapter, "image_point_to_ground", lambda *args: np.array([100., 200.]))
    result = adapt(ledger, manifest)
    assert len(result) == 2
    assert result.x_m.eq(100).all() and result.y_m.eq(200).all()


@pytest.mark.parametrize("point", [[np.nan, 0], [0, np.inf]])
def test_nonfinite_projection_rejected(ledger, manifest, calibration, monkeypatch, point):
    monkeypatch.setattr(adapter, "image_point_to_ground", lambda *args: np.array(point))
    with pytest.raises(ValueError, match="projection"):
        adapt(ledger, manifest)


def test_nonfinite_foot_rejected(ledger, manifest, calibration):
    ledger.loc[0, "foot_u"] = np.inf
    with pytest.raises(ValueError, match="foot coordinates"):
        adapt(ledger, manifest)


def test_empty_camera_has_header_and_no_loss(ledger, manifest, calibration):
    result = adapt(ledger[ledger.camera_id.eq("C3")], manifest)
    assert result.empty and list(result.columns) == adapter.OUTPUT_COLUMNS


@pytest.mark.parametrize("camera", [f"C{i}" for i in range(1, 8)])
def test_single_camera_visibility_and_pair_or_unchanged(camera):
    view = int(camera[1:]) - 1
    person = {"views": [{"viewNum": view, "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 20}]}
    assert evaluation_visible(person, camera)
    assert evaluator.camera_universe([camera]) == camera
    other = "C2" if camera != "C2" else "C1"
    assert not evaluation_visible(person, other)
    assert evaluation_visible(person, "C1+C3") == (camera in ("C1", "C3"))
    assert evaluation_visible(person, "C1+C6") == (camera in ("C1", "C6"))


def test_evaluator_single_camera_gt_not_pair_universe(tmp_path):
    path = tmp_path / "00000100.json"
    path.write_text(json.dumps([{"personID": 1, "positionID": 0, "views": [
        {"viewNum": 0, "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 20}]}]))
    frames = pd.DataFrame({"frame_name": ["00000100"], "frame_ordinal": [0],
                           "split": ["development"], "annotation_path": [str(path)]})
    points = pd.DataFrame({"frame_name": ["00000100"], "x_m": [-3.], "y_m": [-9.]})
    c1, _, _ = evaluator.evaluate(frames, points, "development", ["C1"])
    c3, _, _ = evaluator.evaluate(frames, points, "development", ["C3"])
    pair, _, _ = evaluator.evaluate(frames, points, "development", ["C1", "C3"])
    assert (c1.iloc[0].TP, c3.iloc[0].gt_count, c3.iloc[0].FP, pair.iloc[0].TP) == (1, 0, 1, 1)


def test_adapter_cli_provenance_and_no_partial_output(tmp_path, monkeypatch, calibration):
    rows = []
    for i in range(400):
        name = str(100 + 5 * i).zfill(8)
        annotation, image = tmp_path / (name + ".json"), tmp_path / (name + ".png")
        annotation.write_text("[]")
        image.touch()
        rows.append({"protocol_id": PROTOCOL_ID, "frame_name": name, "frame_ordinal": i,
                     "split": "development" if i < 320 else "validation" if i < 360 else "test",
                     "annotation_path": str(annotation), "C1_image_path": str(image)})
    manifest_path, ledger_path = tmp_path / "manifest.csv", tmp_path / "detections.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    detections = pd.DataFrame({"frame_name": ["00000100"], "camera_id": ["C1"],
                               "detection_id": [0], "foot_u": [1.5], "foot_v": [2.5]})
    detections.to_csv(ledger_path, index=False)
    cal = tmp_path / "calibrations"
    for folder, name in (("intrinsic_zero", "intr_CVLab1.xml"), ("extrinsic", "extr_CVLab1.xml")):
        (cal / folder).mkdir(parents=True)
        (cal / folder / name).write_text("synthetic calibration hashed; loading mocked")
    output = tmp_path / "output"
    argv = ["adapt", "--manifest", str(manifest_path), "--detections", str(ledger_path),
            "--camera", "C1", "--split", "development", "--calibrations", str(cal), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    adapter.main()
    exported = pd.read_csv(output / "predictions.csv", dtype={"frame_name": str})
    assert len(exported) == 1 and exported.frame_name.iloc[0] == "00000100"
    metadata = json.loads((output / "measurement_protocol.json").read_text())
    assert metadata["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert metadata["input_ledger_sha256"] == hashlib.sha256(ledger_path.read_bytes()).hexdigest()
    assert metadata["selected_input_count"] == metadata["output_count"] == 1
    assert not metadata["aoi_filter_applied"] and len(metadata["calibration_files_sha256"]) == 2
    with pytest.raises(FileExistsError):
        adapter.main()  # existing results never overwritten
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(tmp_path / "bad_output")])
    monkeypatch.setattr(adapter, "image_point_to_ground", lambda *args: np.array([np.nan, 0]))
    with pytest.raises(ValueError, match="projection"):
        adapter.main()
    assert not (tmp_path / "bad_output").exists()
