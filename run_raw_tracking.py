"""Build independent raw detection inputs and run the existing ReID tracker.

Run from the project root. Uses an existing YOLO CSV; no detector inference.
Detection IDs below are unique row IDs, not baseline track identities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-csv', type=Path, required=True)
    p.add_argument('--dataset-root', type=Path, default=Path('data/raw/WILDTRACK'))
    p.add_argument('--output', type=Path, default=Path('results') / ('raw_input_tracking_' + datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--prepare-only', action='store_true', help='Export inputs without running the ReID model.')
    args = p.parse_args()
    raw = pd.read_csv(args.raw_csv)
    required = {'camera', 'frame', 'confidence', 'x1', 'y1', 'x2', 'y2'}
    if required - set(raw):
        raise ValueError(f'Missing columns: {required-set(raw)}')
    if not 0 < args.conf <= 1:
        raise ValueError('Confidence must be in (0,1].')
    numeric = ['frame', 'confidence', 'x1', 'y1', 'x2', 'y2']
    if not np.isfinite(raw[numeric].to_numpy(float)).all():
        raise ValueError('Input contains missing or non-finite values.')
    if not np.equal(raw.frame, raw.frame.astype(int)).all():
        raise ValueError('Frame names must be integers.')
    raw['frame'] = raw.frame.astype(int)
    script = Path('scripts/track_wildtrack_reid_geometry.py')
    if not args.prepare_only and not script.is_file():
        raise FileNotFoundError(script)
    image_lists = {}
    for camera in ('C1', 'C3'):
        rows = raw[raw.camera == camera]
        if rows.empty:
            raise ValueError(f'No detections for {camera}')
        images = sorted((args.dataset_root / 'Image_subsets' / camera).glob('*.png'))
        image_lists[camera] = {int(ip.stem): (index, ip) for index, ip in enumerate(images)}
        missing = set(rows.frame) - set(image_lists[camera])
        if missing:
            raise FileNotFoundError(f'{camera}: missing images for frames {sorted(missing)[:10]}')
        if not args.prepare_only and set(rows.frame) != set(range(0, 2000, 5)):
            raise ValueError(f'{camera}: expected the full 400-frame cache (0..1995, step 5).')
    args.output.mkdir(parents=True, exist_ok=False)
    counts = {}
    commands = []
    for camera in ('C1', 'C3'):
        folder = args.output / camera / 'input'
        folder.mkdir(parents=True)
        selected = raw[(raw.camera == camera) & (raw.confidence >= args.conf)].copy()
        selected = selected.sort_values('frame', kind='stable').reset_index(drop=True)
        selected['detection_id'] = np.arange(1, len(selected)+1)
        observations = []
        for frame, group in selected.groupby('frame', sort=True):
            frame_index, path = image_lists[camera][int(frame)]
            image = Image.open(path).convert('RGB')
            w, h = image.size
            for row in group.itertuples(index=False):
                x1, y1, x2, y2 = map(float, (row.x1,row.y1,row.x2,row.y2))
                if x2 <= x1 or y2 <= y1 or min(w,x2) <= max(0,x1) or min(h,y2) <= max(0,y1):
                    raise ValueError(f'Invalid box: {camera}, frame {frame}, detection {row.detection_id}')
                # Integer bounds are only for the image crop; preserve detector floats for geometry.
                left, top = max(0,int(np.floor(x1))), max(0,int(np.floor(y1)))
                right, bottom = min(w,int(np.ceil(x2))), min(h,int(np.ceil(y2)))
                relative = Path('crops') / f'{int(frame):08d}' / f'detection_{row.detection_id:06d}.png'
                destination = folder / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                image.crop((left,top,right,bottom)).save(destination)
                observations.append(dict(camera_id=camera, frame_index=frame_index,
                    frame_name=f'{int(frame):08d}', track_id=int(row.detection_id),
                    confidence=float(row.confidence), x1=x1,y1=y1,x2=x2,y2=y2,
                    bbox_width=x2-x1,bbox_height=y2-y1,foot_u=(x1+x2)/2,foot_v=y2,
                    crop_path=relative.as_posix()))
            image.close()
        output_csv = folder / 'observations.csv'
        pd.DataFrame(observations).to_csv(output_csv,index=False)
        counts[camera] = len(observations)
        if len(observations) != len(selected):
            raise AssertionError('Detections were lost during export.')
        print(f'{camera}: exported {len(observations)} raw detections',flush=True)
        commands.append([sys.executable,str(script),'--observations',str(output_csv),
            '--crops-root',str(folder),'--camera',camera,
            '--calibrations',str(args.dataset_root/'calibrations'),
            '--alpha','0.75','--max-distance-per-frame','2.0','--max-gap','3',
            '--acceptance-cost','0.50','--embedding-momentum','0.80',
            '--output',str(args.output/camera/'tracked')])
    metadata = dict(raw_csv=str(args.raw_csv),raw_sha256=hashlib.sha256(args.raw_csv.read_bytes()).hexdigest(),
        confidence=args.conf,exported=counts,source_ids='Unique detection row IDs, not baseline tracks.',
        coordinates='Original detector float boxes; integer bounds only for PNG crops.',
        tracker_settings=dict(alpha=.75,max_distance_per_frame=2,max_gap=3,acceptance_cost=.5,embedding_momentum=.8),
        commands=commands)
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    if not args.prepare_only:
        for command in commands:
            subprocess.run(command,check=True)
        for camera in ('C1','C3'):
            tracked=pd.read_csv(args.output/camera/'tracked'/'observations.csv')
            if len(tracked) != counts[camera]:
                raise AssertionError(f'{camera}: tracker output count differs from exported detections.')
            print(f'{camera}: tracked observations={len(tracked)}, tracks={tracked.track_id.nunique()}',flush=True)
    print('Results:',args.output,flush=True)


if __name__ == '__main__':
    main()
