import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mct_research.wildtrack_geometry import position_id_to_world_m
from mct_research.wildtrack_visibility import evaluation_visible


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


manifest = script("build_wildtrack_manifest")
ground = script("analyze_wildtrack_detection_ground")
geometry = script("validate_wildtrack_geometry")


@pytest.mark.parametrize("position,expected", [
    (0, (-3.0, -9.0, 0.0)), (479, (8.975, -9.0, 0.0)),
    (480, (-3.0, -8.975, 0.0)), (691199, (8.975, 26.975, 0.0)),
    (456826, (5.65, 14.775, 0.0)),
])
def test_position_id_origin_and_scale(position, expected):
    assert position_id_to_world_m(position) == pytest.approx(expected)


def test_position_id_annotation_origin_not_toolkit_origin():
    from mct_research.wildtrack_geometry import GRID_ORIGIN_Y_M

    assert GRID_ORIGIN_Y_M == -9.0
    assert position_id_to_world_m(0)[1] != pytest.approx(-0.9)


@pytest.mark.parametrize("position", [-1, 691200])
def test_position_id_range_rejected(position):
    with pytest.raises(ValueError):
        position_id_to_world_m(position)


@pytest.mark.parametrize("position", [True, False, 1.0, "1", None])
def test_position_id_type_rejected(position):
    with pytest.raises(ValueError):
        position_id_to_world_m(position)


def test_geometry_scripts_use_canonical_helper():
    assert geometry.position_id_to_world_m is position_id_to_world_m
    assert ground.position_id_to_world_m is position_id_to_world_m


def test_ground_distance_threshold_aware_assignment():
    matches = ground.threshold_aware_assignment(np.array([[0.10, 0.49], [0.49, 0.51]]), 0.5)
    assert {(a, b) for a, b, _ in matches} == {(0, 1), (1, 0)}


@pytest.mark.parametrize("distance,count", [(0.499999, 1), (0.500000, 0)])
def test_ground_radius_is_strict(distance, count):
    assert len(ground.threshold_aware_assignment(np.array([[distance]]), 0.5)) == count


def test_ground_assignment_minimum_distance_and_rectangular():
    matches = ground.threshold_aware_assignment(np.array([[0.1, 0.4, 2], [0.4, 0.2, 2]]), 0.5)
    assert {(a, b) for a, b, _ in matches} == {(0, 0), (1, 1)}
    assert ground.threshold_aware_assignment(np.ones((2, 3)), 0.5) == []


def test_optimal_assignment_separate_radii():
    predictions = pd.DataFrame({"pred_x_m": [0], "pred_y_m": [0]})
    gt = pd.DataFrame({"gt_x_m": [0.5], "gt_y_m": [0]})
    assert ground.optimal_assignment(predictions, gt, 0.5) == []
    assert len(ground.optimal_assignment(predictions, gt, 0.6)) == 1
    assert ground.optimal_assignment(predictions.iloc[:0], gt, 0.5) == []


@pytest.fixture
def dataset(tmp_path):
    annotations = tmp_path / "annotations_positions"
    annotations.mkdir()
    for camera in ("C1", "C3"):
        (tmp_path / "Image_subsets" / camera).mkdir(parents=True)
    # Nonzero starting timestamp ensures no implementation assumes 5 * ordinal.
    for value in range(100, 2100, 5):
        name = str(value).zfill(8)
        (annotations / (name + ".json")).write_text("[]")
        for camera in ("C1", "C3"):
            (tmp_path / "Image_subsets" / camera / (name + ".png")).touch()
    return tmp_path


def test_actual_manifest_count(dataset, tmp_path):
    rows = manifest.build_manifest(dataset, ["C1", "C3"])
    assert len(rows) == 400
    assert rows[0]["frame_name"] == "00000100"
    assert [r["frame_ordinal"] for r in rows] == list(range(400))
    output = tmp_path / "manifest.csv"
    manifest.write_manifest(rows, output)
    with output.open() as file:
        assert len(list(csv.DictReader(file))) == 400
    (dataset / "annotations_positions" / "00000100.json").unlink()
    with pytest.raises(ValueError, match="400"):
        manifest.build_manifest(dataset, ["C1", "C3"])


def test_manifest_temporal_sampling(dataset):
    rows = manifest.build_manifest(dataset, ["C1", "C3"])
    assert all(int(b["frame_name"]) - int(a["frame_name"]) == 5 for a, b in zip(rows, rows[1:]))
    folder = dataset / "annotations_positions"
    (folder / "00000105.json").rename(folder / "00000106.json")
    with pytest.raises(ValueError, match="step"):
        manifest.build_manifest(dataset, ["C1", "C3"])


def test_manifest_missing_camera_image_rejected(dataset):
    (dataset / "Image_subsets" / "C3" / "00000100.png").unlink()
    with pytest.raises(FileNotFoundError):
        manifest.build_manifest(dataset, ["C1", "C3"])


def test_last_40_are_test(dataset):
    rows = manifest.build_manifest(dataset, ["C1", "C3"])
    assert [r["split"] for r in rows] == ["development"] * 320 + ["validation"] * 40 + ["test"] * 40


@pytest.mark.parametrize("visible,expected", [
    ([], (True, False, False, False)),
    ([0], (True, True, True, False)),
    ([2], (True, True, False, False)),
    ([5], (True, False, True, False)),
    ([0, 2], (True, True, True, True)),
])
def test_visibility_universes(visible, expected):
    person = {"views": [{"viewNum": i, "xmin": 0 if i in visible else -1,
                         "ymin": 0 if i in visible else -1,
                         "xmax": 10 if i in visible else -1,
                         "ymax": 20 if i in visible else -1} for i in range(7)]}
    assert tuple(evaluation_visible(person, u) for u in ("WT7", "C1+C3", "C1+C6", "C1↔C3")) == expected


def test_degenerate_bbox_is_invisible():
    person = {"views": [{"viewNum": 0, "xmin": 0, "ymin": 0, "xmax": 0, "ymax": 20}]}
    assert not evaluation_visible(person, "C1+C3")
    assert evaluation_visible(person, "WT7")
    with pytest.raises(ValueError):
        evaluation_visible(person, "unknown")


def test_ground_main_matches_each_radius(monkeypatch, tmp_path, dataset):
    from argparse import Namespace

    manifest_path = tmp_path / "manifest.csv"
    manifest.write_manifest(manifest.build_manifest(dataset, ["C1", "C3"]), manifest_path)
    detections = tmp_path / "detections.csv"
    pd.DataFrame({"frame": [100, 100], "frame_name": ["00000100", "00000100"], "camera_id": ["C1", "C3"],
                  "foot_u": [0, 0], "foot_v": [0, 0],
                  "pred_x_m": [0.4, 0.4], "pred_y_m": [0, 0]}).to_csv(detections, index=False)
    args = Namespace(manifest=manifest_path, split="full_diagnostic", detections=detections, annotations=tmp_path,
                     calibrations=tmp_path, thresholds="0.3,0.5", camera_a="C1",
                     camera_b="C3", output=tmp_path / "output")
    monkeypatch.setattr(ground, "parse_args", lambda: args)
    monkeypatch.setattr(ground, "project_detections", lambda detections, calibrations_root: detections)
    monkeypatch.setattr(ground, "load_gt", lambda **kwargs: pd.DataFrame({
        "person_id": [1], "gt_x_m": [0], "gt_y_m": [0]}))
    ground.main()
    summary = pd.read_csv(args.output / "detection_summary_by_ground_distance.csv")
    total = summary[summary.camera_id == "ALL"].set_index("threshold_m")
    assert total.loc[0.3, "true_positive"] == 0
    assert total.loc[0.5, "true_positive"] == 2
    pairs = pd.read_csv(args.output / "pair_coverage_by_ground_distance.csv").set_index("threshold_m")
    assert pairs.loc[0.3, "both_detected_pairs"] == 0
    assert pairs.loc[0.5, "both_detected_pairs"] == 1
    assignments = pd.read_csv(args.output / "assigned_ground_distances.csv")
    assert assignments.threshold_m.tolist() == [0.5, 0.5]
    assignment_summary = pd.read_csv(args.output / "assigned_ground_distance_summary.csv")
    assert assignment_summary.threshold_m.tolist() == [0.5, 0.5]


def test_geometry_main_uses_xy_from_canonical_xyz(monkeypatch, tmp_path):
    from argparse import Namespace
    import json

    annotations = tmp_path / "annotations"
    annotations.mkdir()
    (annotations / "00000100.json").write_text(json.dumps([
        {"personID": 1, "positionID": 0, "views": [
            {"viewNum": 0, "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 20}]}]))
    args = Namespace(cameras=["C1"], frames=1, output=tmp_path / "output")
    monkeypatch.setattr(geometry, "parse_args", lambda: args)
    monkeypatch.setattr(geometry, "ANNOTATIONS_ROOT", annotations)
    monkeypatch.setattr(geometry, "load_calibration", lambda camera: (None, None, None))
    monkeypatch.setattr(geometry, "image_point_to_ground", lambda **kwargs: np.array([-3.0, -9.0]))
    monkeypatch.setattr(geometry, "world_to_image", lambda **kwargs: np.array([5.0, 20.0]))
    geometry.main()
    rows = pd.read_csv(args.output / "per_detection.csv")
    assert rows.loc[0, "ground_error_m"] == pytest.approx(0)
    assert rows.loc[0, "gt_y_m"] == pytest.approx(-9.0)
