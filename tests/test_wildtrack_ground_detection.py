"""Synthetic detection regressions: no dataset or model execution required."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from mct_research.wildtrack_integrity import PROTOCOL_ID
from mct_research.wildtrack_matching import threshold_aware_assignment

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("ground_detection", SCRIPTS / "evaluate_wildtrack_ground_detection.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


def person(position=0, visible=(0,), person_id=1):
    return {"personID": person_id, "positionID": position, "views": [
        {"viewNum": i, "xmin": 0 if i in visible else -1,
         "ymin": 0 if i in visible else -1, "xmax": 10 if i in visible else -1,
         "ymax": 20 if i in visible else -1} for i in range(7)]}


@pytest.fixture
def frames(tmp_path):
    rows = []
    for ordinal, name in enumerate(("00000100", "00000105")):
        annotation = tmp_path / (name + ".json")
        annotation.write_text(json.dumps([person()]), encoding="utf-8")
        rows.append({"frame_name": name, "frame_ordinal": ordinal, "split": "development",
                     "annotation_path": str(annotation)})
    return pd.DataFrame(rows)


def predictions(*points):
    return pd.DataFrame(points, columns=["frame_name", "x_m", "y_m"])


def run(frames, rows, cameras=None):
    return evaluator.evaluate(frames, rows, "development", cameras or ["C1", "C3"])


def test_ground_detection_perfect_match(frames):
    summary, per_frame, matches = run(frames.iloc[:1], predictions(("00000100", -3., -9.)))
    row = summary.iloc[0]
    assert (row.TP, row.FP, row.FN) == (1, 0, 0)
    assert (row.precision, row.recall, row.MODA, row.MODP) == (1, 1, 1, 1)
    assert per_frame.frame_name.tolist() == ["00000100"]
    assert matches.distance_m.tolist() == [0.]


def test_ground_detection_empty_prediction_frame(frames):
    summary, per_frame, _ = run(frames, predictions(("00000100", -3., -9.)))
    row = summary.iloc[0]
    assert (row.frames, row.TP, row.FP, row.FN) == (2, 1, 0, 1)
    assert row.recall == row.MODA == 0.5
    assert per_frame.fn.tolist() == [0, 1]


def test_ground_detection_extra_prediction(frames):
    # Even byte-for-byte duplicate predictions remain two hypotheses.
    rows = predictions(("00000100", -3., -9.), ("00000100", -3., -9.))
    rows["global_id"] = [1, 1]
    summary, _, matches = run(frames.iloc[:1], rows)
    row = summary.iloc[0]
    assert (row.TP, row.FP, row.FN, row.prediction_count) == (1, 1, 0, 2)
    assert row.precision == 0.5
    assert len(matches) == 1


@pytest.mark.parametrize("distance,tp", [(0.499999, 1), (0.5, 0)])
def test_ground_detection_strict_radius(frames, distance, tp):
    summary, _, _ = run(frames.iloc[:1], predictions(("00000100", -3. + distance, -9.)))
    row = summary.iloc[0]
    assert (row.TP, row.FP, row.FN) == (tp, 1 - tp, 1 - tp)


def test_ground_detection_threshold_aware_assignment(frames):
    # Grid GT at (0, 0), (0.5, 0); predictions realize the adversarial matrix.
    Path(frames.iloc[0].annotation_path).write_text(json.dumps([
        person(172920), person(172940, person_id=2)]))
    xy = np.array([[.0199, np.sqrt(.1 ** 2 - .0199 ** 2)],
                   [.23, np.sqrt(.49 ** 2 - .23 ** 2)]])
    distances = np.linalg.norm(xy[:, None, :] - np.array([[0, 0], [.5, 0]])[None, :, :], axis=2)
    assert distances == pytest.approx(np.array([[.1, .49], [.49, .51]]))
    a, b = linear_sum_assignment(distances)
    assert sum(distances[a, b] < .5) == 1
    rows = predictions(*[("00000100", x, y) for x, y in xy])
    summary, _, matches = run(frames.iloc[:1], rows)
    assert (summary.iloc[0].TP, summary.iloc[0].FP, summary.iloc[0].FN) == (2, 0, 0)
    assert set(zip(matches.prediction_row, matches.gt_person_id)) == {(0, 2), (1, 1)}
    assert summary.iloc[0].MODP == pytest.approx(.02)
    assert evaluator.threshold_aware_assignment is threshold_aware_assignment


@pytest.mark.parametrize("x,y", [(-3.012501, -9.), (8.9875, -9.),
                                 (-3., -9.012501), (-3., 26.9875)])
def test_ground_detection_outside_aoi_ignored(frames, x, y):
    summary, _, _ = run(frames.iloc[:1], predictions(("00000100", x, y)))
    row = summary.iloc[0]
    assert (row.prediction_count, row.TP, row.FP, row.FN) == (0, 0, 0, 1)
    assert row.ignored_prediction_count == 1


@pytest.mark.parametrize("x,y", [(-3.0125, -9.), (-3., -9.0125),
                                 (8.987499, -9.), (-3., 26.987499)])
def test_ground_detection_aoi_inclusive_lower_exclusive_upper(frames, x, y):
    Path(frames.iloc[0].annotation_path).write_text("[]")
    summary, _, _ = run(frames.iloc[:1], predictions(("00000100", x, y)))
    assert summary.iloc[0].FP == 1
    assert evaluator.X_MIN == pytest.approx(-3.0125)
    assert evaluator.X_MAX == pytest.approx(8.9875)
    assert evaluator.Y_MIN == pytest.approx(-9.0125)
    assert evaluator.Y_MAX == pytest.approx(26.9875)


def test_ground_detection_unknown_frame_rejected(frames):
    with pytest.raises(ValueError, match="Unknown frame_name"):
        run(frames, predictions(("unknown", -3., -9.)))


@pytest.mark.parametrize("column,value", [("x_m", np.nan), ("x_m", np.inf),
                                         ("y_m", -np.inf), ("y_m", "nan")])
def test_ground_detection_nonfinite_coordinates_rejected(frames, column, value):
    rows = predictions(("00000100", -3., -9.))
    rows[column] = value
    with pytest.raises(ValueError):
        run(frames, rows)


@pytest.mark.parametrize("cameras", [["C1", "C3"], ["C6", "C1"]])
def test_ground_detection_subset_visibility_or(frames, cameras):
    summary, _, _ = run(frames.iloc[:1], predictions(("00000100", -3., -9.)), cameras)
    assert summary.iloc[0].gt_count == 1  # visible only in C1
    assert summary.iloc[0].TP == 1


def test_ground_detection_wt7_and_invisible_subset(frames):
    Path(frames.iloc[0].annotation_path).write_text(json.dumps([person(visible=())]))
    rows = predictions(("00000100", -3., -9.))
    subset, _, _ = run(frames.iloc[:1], rows)
    all_cameras, _, _ = run(frames.iloc[:1], rows, [f"C{i}" for i in range(1, 8)])
    assert (subset.iloc[0].gt_count, subset.iloc[0].FP) == (0, 1)
    assert all_cameras.iloc[0].TP == 1


def test_ground_detection_empty_gt_and_zero_denominators(frames):
    Path(frames.iloc[0].annotation_path).write_text("[]")
    summary, per_frame, matches = run(frames.iloc[:1], predictions())
    row = summary.iloc[0]
    assert (row.TP, row.FP, row.FN) == (0, 0, 0)
    assert all(pd.isna(row[k]) for k in ("precision", "recall", "MODA", "MODP",
                                       "mean_matched_distance_m", "median_matched_distance_m",
                                       "p90_matched_distance_m"))
    assert len(per_frame) == 1 and matches.empty
    assert list(matches.columns) == evaluator.MATCH_COLUMNS


def test_ground_detection_all_rows_validated_before_split(frames):
    frames.loc[1, "split"] = "validation"
    rows = predictions(("00000100", -3., -9.), ("00000105", -3., -9.))
    rows["frame_index"] = [0, 1]
    rows["prediction_id"] = ["chosen", "other"]
    summary, _, matches = run(frames, rows)
    assert summary.iloc[0].frames == 1
    assert matches.prediction_id.tolist() == ["chosen"]
    rows.loc[1, "frame_index"] = 99
    with pytest.raises(ValueError, match="frame_index"):
        run(frames, rows)
    rows.loc[1, "frame_index"] = 1
    rows.loc[1, "x_m"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        run(frames, rows)


def test_ground_detection_cli_outputs_and_provenance(tmp_path, monkeypatch):
    rows = []
    for i in range(400):
        name = str(100 + 5 * i).zfill(8)
        annotation = tmp_path / (name + ".json")
        annotation.write_text(json.dumps([person()] if i in (0, 1) else []))
        image = tmp_path / (name + ".png")
        image.touch()
        rows.append({"protocol_id": PROTOCOL_ID, "frame_name": name, "frame_ordinal": i,
                     "split": "development" if i < 320 else "validation" if i < 360 else "test",
                     "annotation_path": str(annotation), "C1_image_path": str(image),
                     "C3_image_path": str(image)})
    manifest_path, prediction_path, output = tmp_path / "manifest.csv", tmp_path / "predictions.csv", tmp_path / "output"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    predictions(("00000100", -3., -9.)).to_csv(prediction_path, index=False)
    argv = ["evaluate", "--manifest", str(manifest_path), "--predictions", str(prediction_path),
            "--split", "development", "--cameras", "C1", "C3", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    evaluator.main()
    summary = pd.read_csv(output / "summary.csv").iloc[0]
    assert (summary.frames, summary.TP, summary.FP, summary.FN) == (320, 1, 0, 1)
    per_frame = pd.read_csv(output / "per_frame.csv", dtype={"frame_name": str})
    assert len(per_frame) == 320 and per_frame.frame_name.iloc[0] == "00000100"
    metadata = json.loads((output / "measurement_protocol.json").read_text())
    assert metadata["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert metadata["predictions_sha256"] == hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    assert metadata["selected_cameras"] == ["C1", "C3"]
    assert metadata["radius_m"] == .5 and not metadata["independent_test"]
    # Bad input fails before output creation.
    bad_output = tmp_path / "bad_output"
    monkeypatch.setattr(sys, "argv", argv[:-1] + [str(bad_output)])
    predictions(("unknown", -3., -9.)).to_csv(prediction_path, index=False)
    with pytest.raises(ValueError, match="Unknown frame_name"):
        evaluator.main()
    assert not bad_output.exists()
    monkeypatch.setattr(sys, "argv", argv[:5] + argv[7:])
    with pytest.raises(SystemExit):
        evaluator.main()  # --split is required
