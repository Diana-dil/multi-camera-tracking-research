import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from mct_research.detection_preview import DetectionPairVideo, render_detection_panel


def test_preview_cleans_up_failed_run(tmp_path):
    destination = tmp_path / 'preview.mp4'
    destination.write_bytes(b'previous complete run')
    with pytest.raises(RuntimeError, match='interrupted'):
        with DetectionPairVideo(destination, 2) as video:
            video.write([np.zeros((620, 960, 3), np.uint8)] * 2)
            raise RuntimeError('interrupted')
    assert destination.read_bytes() == b'previous complete run'
    assert not destination.with_suffix('.partial.mp4').exists()


def test_panel_marks_missed_gt_without_modifying_image():
    image = np.zeros((540, 960, 3), np.uint8)
    gt = [{'person_id': 7, 'bbox': np.array([100, 100, 200, 300])}]
    panel = render_detection_panel(image, 'C3', '00000000', [], [], gt, {})
    assert panel.shape == (620, 960, 3)
    assert panel[180, 100].tolist() == [255, 0, 255]
    assert not image.any()


def test_detector_entry_point_preview_preserves_outputs(tmp_path, monkeypatch):
    """Exercise real IO and matching with deterministic model outputs, without weights."""
    class Tensor:
        def __init__(self, array):
            self.array = np.asarray(array)
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.array

    class Boxes:
        xyxy = Tensor([[10, 10, 40, 70]])
        conf = Tensor([.9])
        def __len__(self):
            return 1

    class Model:
        def __init__(self, name):
            self.calls = 0
        def predict(self, **kwargs):
            self.calls += 1
            return [SimpleNamespace(boxes=Boxes() if self.calls % 2 else None)]

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=Model))
    path = Path(__file__).resolve().parents[1] / 'scripts/detect_wildtrack_pair.py'
    spec = importlib.util.spec_from_file_location('preview_detector_test', path)
    detector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector)
    rows = []
    for i in range(400):
        name = f'{i * 5:08d}'
        annotation = tmp_path / f'{name}.json'
        annotation.write_text(json.dumps([{'personID': 7, 'positionID': 42, 'views': [
            dict(viewNum=c, xmin=10, ymin=10, xmax=40, ymax=70) for c in (0, 2)]}]))
        image = tmp_path / f'{name}.png'
        cv2.imwrite(str(image), np.zeros((80, 100, 3), np.uint8))
        rows.append(dict(protocol_id='WILDTRACK_MEASUREMENT_V1', frame_ordinal=i,
                         frame_name=name, split='development' if i < 320 else 'validation' if i < 360 else 'test',
                         annotation_path=str(annotation), C1_image_path=str(image), C3_image_path=str(image)))
    manifest = tmp_path / 'manifest.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    for preview in (False, True):
        output = tmp_path / str(preview)
        args = ['detect_wildtrack_pair.py', '--manifest', str(manifest), '--split', 'development',
                '--frames', '2', '--camera-a', 'C1', '--camera-b', 'C3', '--output', str(output)]
        if preview:
            args.append('--save-video')
        monkeypatch.setattr(sys, 'argv', args)
        detector.main()
    for filename in ('detections.csv', 'per_frame_detection_metrics.csv', 'detection_summary.csv'):
        assert (tmp_path / 'False' / filename).read_bytes() == (tmp_path / 'True' / filename).read_bytes()
    capture = cv2.VideoCapture(str(tmp_path / 'True' / 'detection_pair.mp4'))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 2
        assert capture.get(cv2.CAP_PROP_FPS) == 2
        ok, frame = capture.read()
        assert ok and frame.shape == (620, 1920, 3)
        # Right-hand C3 panel still contains missed-GT annotations with no detections.
        assert frame[100:610, 960:].max() > 100
    finally:
        capture.release()
    assert not (tmp_path / 'False' / 'detection_pair.mp4').exists()
