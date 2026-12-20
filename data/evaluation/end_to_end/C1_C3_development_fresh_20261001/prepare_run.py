"""Run-specific schema adaptation; no tracking or association algorithm."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from mct_research.wildtrack_integrity import load_manifest, select_frames, select_rows, preflight_crops

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv'
LEDGER = ROOT / 'data/processed/wildtrack_C1_C3_development_measurement_v1/detections.csv'

def main():
    manifest = load_manifest(MANIFEST)
    frames = select_frames(manifest, 'development')
    ledger = pd.read_csv(LEDGER, dtype={'frame_name': str})
    ledger['source_row'] = range(len(ledger))
    selected = select_rows(ledger, manifest, frames, ['C1', 'C3'])
    preflight_crops(selected, LEDGER.parent)
    assert len(selected) == len(ledger), 'Expected development-only C1+C3 ledger'
    assert not selected.duplicated(['camera_id', 'frame_name', 'detection_id']).any()
    columns = ['frame_name', 'frame_index', 'camera_id', 'confidence', 'x1', 'y1', 'x2', 'y2', 'foot_u', 'foot_v', 'crop_path', 'crop_status', 'source_row', 'detection_id']
    adapted = selected[columns].copy()
    adapted['track_id'] = adapted.source_row + 1
    adapted['bbox_width'] = adapted.x2 - adapted.x1
    adapted['bbox_height'] = adapted.y2 - adapted.y1
    assert (adapted.bbox_width > 0).all() and (adapted.bbox_height > 0).all()
    assert adapted.track_id.is_unique and len(adapted) == len(selected)
    for camera, expected in [('C1', 9510), ('C3', 10479)]:
        rows = adapted[adapted.camera_id == camera].reset_index(drop=True)
        assert len(rows) == expected
        folder = OUT / 'inputs' / camera
        folder.mkdir(parents=True, exist_ok=True)
        rows.to_csv(folder / 'observations.csv', index=False)
        print(camera, len(rows), 'valid crops; schema adapter preserves all rows')
    metadata = {'split': 'development', 'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), 'ledger_sha256': hashlib.sha256(LEDGER.read_bytes()).hexdigest(), 'adapter': 'source_row+1 is reference ID only; bbox dimensions derived; GT fields excluded'}
    (OUT / 'input_provenance.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
