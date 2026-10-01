"""Synthetic integrity regressions; no model weights or WILDTRACK required."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mct_research.wildtrack_integrity import (
    load_manifest, select_frames, select_rows, validate_frame_rows,
    preflight_crops, save_crop,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def script(name, monkeypatch):
    # Model execution is deliberately forbidden. Imports and real data-flow code run.
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected model initialization")

    monkeypatch.setitem(sys.modules, "torchreid.utils", SimpleNamespace(FeatureExtractor=forbidden))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=forbidden))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def cli(module, monkeypatch, manifest, output, *extra):
    monkeypatch.setattr(sys, "argv", [module.__name__, "--manifest", str(manifest),
                                    "--split", "test", "--output", str(output), *map(str, extra)])


@pytest.fixture
def manifest_data(tmp_path):
    rows = []
    for i in range(400):
        name = str(100 + i * 5).zfill(8)
        annotation = tmp_path / "annotations" / (name + ".json")
        annotation.parent.mkdir(exist_ok=True)
        people = [{"personID": 7, "positionID": 0, "views": [
            {"viewNum": camera, "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 20}
            for camera in (0, 2, 5)]}] if i in (0, 360, 361) else []
        annotation.write_text(json.dumps(people), encoding="utf-8")
        row = {"protocol_id": "WILDTRACK_MEASUREMENT_V1", "frame_ordinal": i,
               "frame_name": name, "split": "development" if i < 320 else "validation" if i < 360 else "test",
               "annotation_path": str(annotation)}
        for camera in ("C1", "C3", "C6"):
            image = tmp_path / camera / (name + ".png")
            image.parent.mkdir(exist_ok=True)
            image.touch()
            row[f"{camera}_image_path"] = str(image)
        rows.append(row)
    manifest = pd.DataFrame(rows)
    path = tmp_path / "manifest.csv"
    manifest.to_csv(path, index=False)
    return path, manifest


def observation(manifest, index=360, camera="C1"):
    return {"frame_name": manifest.iloc[index].frame_name, "frame_index": index,
            "frame": int(manifest.iloc[index].frame_name), "camera_id": camera,
            "track_id": 1, "detection_id": 1, "confidence": 0.9,
            "x1": 0, "y1": 0, "x2": 10, "y2": 20, "bbox_width": 10, "bbox_height": 20,
            "foot_u": 5, "foot_v": 20, "ground_x_m": -3.0, "ground_y_m": -9.0,
            "matched_gt": 1, "gt_person_id": 7, "match_iou": 1.0,
            "crop_path": "crop.jpg", "crop_status": "valid"}


@pytest.mark.parametrize("split,count,first", [("development", 320, 0), ("validation", 40, 320),
                                               ("test", 40, 360), ("full_diagnostic", 400, 0)])
def test_manifest_explicit_splits(manifest_data, split, count, first):
    path, _ = manifest_data
    selected = select_frames(load_manifest(path), split)
    assert len(selected) == count
    assert selected.iloc[0].frame_ordinal == first


@pytest.mark.parametrize("bad", [0, 360.5, "360.0", -1])
def test_misaligned_frame_index_rejected(manifest_data, bad):
    _, manifest = manifest_data
    row = observation(manifest)
    row["frame_index"] = bad
    with pytest.raises(ValueError, match="frame_index"):
        validate_frame_rows(pd.DataFrame([row]), manifest)


def test_validate_all_splits_before_filtering(manifest_data):
    _, manifest = manifest_data
    rows = pd.DataFrame([observation(manifest), observation(manifest, 0)])
    selected = select_rows(rows, manifest, select_frames(manifest, "test"), ["C1"])
    assert len(selected) == 1
    rows.loc[1, "frame_name"] = "unknown"
    with pytest.raises(ValueError, match="Unknown frame_name"):
        select_rows(rows, manifest, select_frames(manifest, "test"), ["C1"])


@pytest.mark.parametrize("column,value", [("frame_name", "00000100"), ("frame_ordinal", 0),
                                         ("split", "development"), ("frame_name", "not-a-number")])
def test_invalid_manifest_mapping_rejected(manifest_data, column, value):
    path, manifest = manifest_data
    manifest.loc[361, column] = value
    manifest.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_manifest(path)


@pytest.mark.parametrize("name", ["associate_wildtrack_global_tracks", "associate_wildtrack_global_tracks_strict"])
def test_frame_name_alignment(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    for camera, indices in [("C1", [360, 361, 0]), ("C3", [0, 361, 360])]:
        folder = tmp_path / (camera + "_features")
        folder.mkdir()
        rows = pd.DataFrame([observation(manifest, i, camera) for i in indices])
        rows["embedding_index"] = [0, 1, 2]
        rows.to_csv(folder / "observations.csv", index=False)
        features = {360: [1.0, 0.0], 361: [0.0, 1.0], 0: [1.0, 1.0]}
        np.save(folder / "embeddings.npy", np.array([features[i] for i in indices]))
    output = tmp_path / "association"
    cli(module, monkeypatch, path, output, "--camera-a-dir", tmp_path / "C1_features",
        "--camera-b-dir", tmp_path / "C3_features")
    module.main()
    matches = pd.read_csv(output / "frame_matches.csv", dtype={"frame_name": str})
    assert matches.frame_name.tolist() == manifest.iloc[360:362].frame_name.tolist()
    assert matches.frame_index.tolist() == [360, 361]
    assert len(pd.read_csv(output / "global_observations.csv")) == 4
    # Validation occurs for the complete ledger, including unselected splits.
    ledger = tmp_path / "C3_features" / "observations.csv"
    rows = pd.read_csv(ledger, dtype={"frame_name": str})
    rows.loc[0, "frame_index"] = 99
    rows.to_csv(ledger, index=False)
    with pytest.raises(ValueError, match="frame_index"):
        module.load_camera_data(ledger.parent, "C3", manifest, select_frames(manifest, "test"))


def test_empty_prediction_frame_counts_fn(manifest_data, monkeypatch):
    _, manifest = manifest_data
    module = script("evaluate_wildtrack_tracklets", monkeypatch)
    frames = manifest.iloc[360:362]
    rows = pd.DataFrame([observation(manifest)])
    metrics = []
    for frame in frames.itertuples():
        gt = module.load_gt_for_frame(Path(frame.annotation_path).parent, frame.frame_name, "C1")
        _, metric = module.match_frame(rows[rows.frame_name == frame.frame_name], gt, 0.5)
        metrics.append(metric)
    assert len(metrics) == 2
    assert pd.DataFrame(metrics)[["true_positive", "false_positive", "false_negative"]].sum().tolist() == [1, 0, 1]


@pytest.mark.parametrize("empty", [False, True])
def test_camera_filtering(manifest_data, tmp_path, monkeypatch, empty):
    path, manifest = manifest_data
    module = script("evaluate_wildtrack_tracklets", monkeypatch)
    rows = pd.DataFrame([observation(manifest, 360, "C3"), observation(manifest, 0), observation(manifest)])
    if empty:
        rows = rows.iloc[:2]
    ledger = tmp_path / "observations.csv"
    rows.to_csv(ledger, index=False)
    output = tmp_path / "tracklet_eval"
    cli(module, monkeypatch, path, output, "--observations", ledger, "--camera", "C1", "--thresholds", "0.5")
    module.main()
    summary = pd.read_csv(output / "summary.csv").iloc[0]
    assert summary.frames == 40
    assert summary.true_positive == (0 if empty else 1)
    assert summary.false_positive == 0
    assert summary.false_negative == (2 if empty else 1)
    rows.drop(columns="camera_id").to_csv(ledger, index=False)
    with pytest.raises(ValueError, match="camera_id"):
        module.main()


def test_dataframe_index_reset(manifest_data, tmp_path, monkeypatch):
    path, manifest = manifest_data
    module = script("track_wildtrack_reid_geometry", monkeypatch)
    rows = pd.DataFrame([observation(manifest, 360, "C3"), observation(manifest, 360),
                         observation(manifest, 361)])
    rows.to_csv(tmp_path / "observations.csv", index=False)
    (tmp_path / "crop.jpg").touch()
    weights = tmp_path / "weights"
    weights.touch()
    output = tmp_path / "reid"
    cli(module, monkeypatch, path, output, "--observations", tmp_path / "observations.csv",
        "--camera", "C1", "--crops-root", tmp_path, "--weights", weights)
    monkeypatch.setattr(module, "load_calibration", lambda **kw: (None, None, None))
    monkeypatch.setattr(module, "image_point_to_ground", lambda **kw: np.array([0, 0]))
    monkeypatch.setattr(module, "FeatureExtractor", lambda **kw: object())
    expected = np.array([[1.0, 0.0], [0.0, 1.0]])
    def extract(observations, **kw):
        assert observations.index.tolist() == [0, 1]
        assert observations.frame_index.tolist() == [360, 361]
        return expected
    monkeypatch.setattr(module, "extract_embeddings", extract)
    module.main()
    result = pd.read_csv(output / "observations.csv")
    assert result.camera_id.tolist() == ["C1", "C1"]
    assert result.embedding_index.tolist() == [0, 1]
    assert result.track_id.tolist() == [1, 2]
    np.testing.assert_equal(np.load(output / "embeddings.npy"), expected)


@pytest.mark.parametrize("value,status", [("", "valid"), (np.nan, "valid"), ("nan", "valid"),
                                         ("missing.jpg", "valid"), ("directory", "valid"),
                                         ("crop.jpg", "too_small")])
def test_missing_crop_behavior(tmp_path, value, status):
    (tmp_path / "directory").mkdir()
    (tmp_path / "crop.jpg").touch()
    rows = pd.DataFrame({"crop_path": ["crop.jpg", value], "crop_status": ["valid", status]})
    with pytest.raises(ValueError, match="Crop preflight failed"):
        preflight_crops(rows, tmp_path)


@pytest.mark.parametrize("name", ["track_wildtrack_reid_geometry", "evaluate_wildtrack_yolo_reid_geometry"])
def test_crop_preflight_before_model_and_outputs(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    rows = pd.DataFrame([observation(manifest), observation(manifest, 361)])
    rows.loc[1, "crop_path"] = "missing.jpg"
    (tmp_path / "crop.jpg").touch()
    weights = tmp_path / "weights"
    weights.touch()
    output = tmp_path / "must_not_exist"
    if name.startswith("track"):
        ledger = tmp_path / "observations.csv"
        extra = ["--observations", ledger, "--camera", "C1", "--crops-root", tmp_path]
    else:
        ledger = tmp_path / "detections.csv"
        extra = ["--dataset", tmp_path, "--camera-a", "C1", "--camera-b", "C3"]
    rows.to_csv(ledger, index=False)
    cli(module, monkeypatch, path, output, *extra, "--weights", weights)
    with pytest.raises(ValueError, match="Crop preflight failed"):
        module.main()
    assert not output.exists()


def test_crop_status_and_size_preserved(tmp_path, monkeypatch):
    import cv2
    path = tmp_path / "crop.jpg"
    assert save_crop(np.zeros((16, 7, 3), np.uint8), path, tmp_path, 8, 16) == ("", "too_small")
    assert save_crop(np.zeros((0, 10, 3), np.uint8), path, tmp_path) == ("", "empty")
    assert save_crop(np.zeros((16, 8, 3), np.uint8), path, tmp_path, 8, 16) == ("crop.jpg", "valid")
    monkeypatch.setattr(cv2, "imwrite", lambda *a: False)
    assert save_crop(np.zeros((16, 8, 3), np.uint8), path, tmp_path, 8, 16) == ("", "write_failed")


@pytest.mark.parametrize("name", ["detect_wildtrack_pair", "track_wildtrack_sequence"])
def test_producer_preserves_ledger_on_crop_failure(manifest_data, tmp_path, monkeypatch, name):
    import torch
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    class Boxes:
        xyxy = torch.tensor([[0., 0., 10., 20.]])
        conf = torch.tensor([0.9])
        id = torch.tensor([1])
        def __len__(self):
            return 1
    model = SimpleNamespace(predict=lambda **kw: [SimpleNamespace(boxes=Boxes())],
                            track=lambda **kw: [SimpleNamespace(boxes=Boxes())])
    monkeypatch.setattr(module, "YOLO", lambda *a: model)
    monkeypatch.setattr(module.cv2, "imread", lambda *a: np.zeros((40, 40, 3), np.uint8))
    monkeypatch.setattr(module.cv2, "imwrite", lambda *a: False)
    output = tmp_path / "producer"
    extra = ["--camera", "C1"] if name.startswith("track") else ["--camera-a", "C1", "--camera-b", "C3"]
    cli(module, monkeypatch, path, output, *extra, "--frames", "1")
    module.main()
    filename = "observations.csv" if name.startswith("track") else "detections.csv"
    rows = pd.read_csv(output / filename, dtype={"frame_name": str}, keep_default_na=False)
    assert len(rows) == (1 if name.startswith("track") else 2)
    assert rows.crop_status.eq("write_failed").all()
    assert rows.crop_path.eq("").all()
    assert rows.frame_index.eq(360).all()
    assert rows.frame_name.eq(manifest.iloc[360].frame_name).all()


@pytest.mark.parametrize("name", ["analyze_wildtrack_detection_ground", "analyze_wildtrack_detection_iou"])
def test_diagnostics_include_empty_frames(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    rows = pd.DataFrame([observation(manifest)])
    ledger = tmp_path / "detections.csv"
    rows.to_csv(ledger, index=False)
    if name.endswith("ground"):
        monkeypatch.setattr(module, "project_detections", lambda detections, calibrations_root:
                            detections.assign(pred_x_m=-3.0, pred_y_m=-9.0))
    output = tmp_path / "diagnostics"
    cli(module, monkeypatch, path, output, "--detections", ledger, "--camera-a", "C1",
        "--camera-b", "C3", "--thresholds", "0.5")
    module.main()
    filename = "detection_summary_by_ground_distance.csv" if name.endswith("ground") else "detection_summary_by_iou.csv"
    summary = pd.read_csv(output / filename).set_index("camera_id").loc["C1"]
    assert summary.true_positive == 1
    assert summary.false_positive == 0
    assert summary.false_negative == 1


def test_fixed_evaluator_manifest_and_frozen_parameters(manifest_data, tmp_path, monkeypatch):
    path, manifest = manifest_data
    module = script("evaluate_wildtrack_hungarian_fixed", monkeypatch)
    rows = pd.DataFrame([observation(manifest), observation(manifest, 360, "C3"), observation(manifest, 0)])
    rows["embedding_index"] = [0, 1, 2]
    rows.to_csv(tmp_path / "detections_with_features.csv", index=False)
    np.save(tmp_path / "embeddings.npy", np.tile([1., 0.], (3, 1)))
    output = tmp_path / "fixed"
    cli(module, monkeypatch, path, output, "--features-dir", tmp_path, "--camera-a", "C1", "--camera-b", "C3",
        "--alpha", "0.75", "--geometry-threshold", "2.0", "--acceptance-cost", "0.5")
    module.main()
    summary = pd.read_csv(output / "summary.csv").iloc[0]
    assert (summary.frames, summary.true_positive, summary.false_positive, summary.false_negative) == (40, 1, 0, 1)
    per_frame = pd.read_csv(output / "per_frame.csv", dtype={"frame_name": str})
    assert per_frame.frame_name.tolist() == manifest.iloc[360:].frame_name.tolist()
    args = module.parse_args()
    args.alpha = 0.5
    monkeypatch.setattr(module, "parse_args", lambda: args)
    with pytest.raises(ValueError, match="frozen"):
        module.main()


def test_legacy_evaluate_frames_retains_behavior(manifest_data, monkeypatch):
    _, manifest = manifest_data
    module = script("evaluate_wildtrack_hungarian", monkeypatch)
    rows = pd.DataFrame([observation(manifest), observation(manifest, 360, "C3")])
    rows["embedding_index"] = [0, 1]
    frames = manifest.iloc[360:362]
    kwargs = dict(detections=rows, embeddings=np.tile([1., 0.], (2, 1)),
                  annotations_root=Path(frames.iloc[0].annotation_path).parent,
                  frames=frames.frame_name.map(int).tolist(), camera_a="C1", camera_b="C3",
                  method="fused", geometry_threshold_m=2.0, alpha=0.75, acceptance_cost=0.5)
    legacy, _, _ = module.evaluate_frames(**kwargs)
    current, _, _ = module.evaluate_frames(**kwargs, manifest_frames=frames)
    assert legacy == current
    assert (legacy["frames"], legacy["true_positive"], legacy["false_negative"]) == (2, 1, 1)


def test_yolo_reid_diagnostic_empty_prediction_frame(manifest_data, monkeypatch):
    _, manifest = manifest_data
    module = script("evaluate_wildtrack_yolo_reid_geometry", monkeypatch)
    rows = pd.DataFrame([observation(manifest), observation(manifest, 360, "C3")])
    rows["embedding_index"] = [0, 1]
    queries, summary = module.evaluate_direction(rows, np.tile([1., 0.], (2, 1)), Path("unused"),
                                                 "C1", "C3", [2.0], manifest.iloc[360:362])
    assert len(queries) == 2
    assert queries.both_detected.tolist() == [1, 0]
    assert summary.total_common_gt_queries.eq(2).all()
    assert summary.correct_associations.eq(1).all()


def test_split_is_required(tmp_path):
    import argparse
    from mct_research.wildtrack_integrity import add_manifest_arguments
    parser = argparse.ArgumentParser()
    add_manifest_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--manifest", str(tmp_path / "manifest.csv")])


def test_optional_frame_index_derived_and_legacy_frame_checked(manifest_data):
    _, manifest = manifest_data
    rows = pd.DataFrame([observation(manifest)]).drop(columns="frame_index")
    assert validate_frame_rows(rows, manifest).frame_index.tolist() == [360]
    rows.loc[0, "frame"] = 360
    with pytest.raises(ValueError, match="timestamp"):
        validate_frame_rows(rows, manifest)


@pytest.mark.parametrize("name", ["associate_wildtrack_global_tracks", "associate_wildtrack_global_tracks_strict"])
def test_association_empty_split(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    for camera in ("C1", "C3"):
        folder = tmp_path / (camera + "_features")
        folder.mkdir()
        rows = pd.DataFrame([observation(manifest, 0, camera)])
        rows.to_csv(folder / "observations.csv", index=False)
        np.save(folder / "embeddings.npy", np.array([[1., 0.]]))
    output = tmp_path / "association"
    cli(module, monkeypatch, path, output, "--camera-a-dir", tmp_path / "C1_features",
        "--camera-b-dir", tmp_path / "C3_features")
    module.main()
    assert pd.read_csv(output / "global_observations.csv").empty


@pytest.mark.parametrize("name", ["analyze_wildtrack_detection_ground", "analyze_wildtrack_detection_iou"])
def test_diagnostics_entirely_empty_split(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    ledger = tmp_path / "detections.csv"
    pd.DataFrame([observation(manifest, 0)]).to_csv(ledger, index=False)
    if name.endswith("ground"):
        monkeypatch.setattr(module, "project_detections", lambda detections, calibrations_root:
                            detections.assign(pred_x_m=-3.0, pred_y_m=-9.0))
    output = tmp_path / "diagnostics"
    cli(module, monkeypatch, path, output, "--detections", ledger, "--camera-a", "C1",
        "--camera-b", "C3", "--thresholds", "0.5")
    module.main()
    filename = "detection_summary_by_ground_distance.csv" if name.endswith("ground") else "detection_summary_by_iou.csv"
    summary = pd.read_csv(output / filename).set_index("camera_id").loc["C1"]
    assert (summary.true_positive, summary.false_positive, summary.false_negative) == (0, 0, 2)


@pytest.mark.parametrize("name", ["track_wildtrack_reid_geometry", "evaluate_wildtrack_yolo_reid_geometry"])
def test_feature_stage_empty_split_without_model(manifest_data, tmp_path, monkeypatch, name):
    path, manifest = manifest_data
    module = script(name, monkeypatch)
    rows = pd.DataFrame([observation(manifest, 0)])
    weights = tmp_path / "weights"
    weights.touch()
    output = tmp_path / "empty_features"
    if name.startswith("track"):
        ledger = tmp_path / "observations.csv"
        extra = ["--observations", ledger, "--camera", "C1", "--crops-root", tmp_path]
        monkeypatch.setattr(module, "load_calibration", lambda **kw: (None, None, None))
    else:
        ledger = tmp_path / "detections.csv"
        extra = ["--dataset", tmp_path, "--camera-a", "C1", "--camera-b", "C3"]
    rows.to_csv(ledger, index=False)
    cli(module, monkeypatch, path, output, *extra, "--weights", weights)
    module.main()
    assert np.load(output / "embeddings.npy").shape == (0, 0)
