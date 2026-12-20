"""Check original ByteTrack and ReID/geometry baselines on identical cached YOLO detections.
Run from the Windows project root. No detector/ReID inference or downloads.
GT is used only for evaluation; installed ByteTrack defaults are recorded, not tuned.
"""
import argparse
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BOX = ["x1", "y1", "x2", "y2"]
MATCH_COLUMNS = ["frame_name", "gt_id", "track_id", "embedding_index", "iou"]
RUNS = ["bytetrack_conf025", "bytetrack_conf010", "custom_conf010"]

def solve(cost):
    n,m=cost.shape
    a=np.full((n+m,n+m),1e6,dtype=np.float64)
    a[:n,:m]=cost
    for i in range(n):a[i,m+i]=.25
    for j in range(m):a[n+j,j]=.25
    a[n:,m:]=0
    r,c=linear_sum_assignment(a)
    return [(int(i),int(j)) for i,j in zip(r,c) if i<n and j<m and cost[i,j]<=.5]

def replay(d,e):
    if len(d)!=len(e) or not np.isfinite(e).all():raise ValueError('Invalid features')
    if not np.array_equal(d.embedding_index.to_numpy(),np.arange(len(d))):raise ValueError('Feature row order differs')
    xy=d[['ground_x_m','ground_y_m']].to_numpy(float)
    if not np.isfinite(xy).all():raise ValueError('Non-finite ground coordinates')
    ids=np.full(len(d),-1,dtype=int);active={};next_id=1
    for frame,indices in d.groupby('frame_index',sort=True).groups.items():
        indices=np.asarray(indices);points=xy[indices];features=e[indices]
        active={tid:t for tid,t in active.items() if frame-t['frame']<=3}
        items=list(active.items());pairs=[]
        if items:
            gaps=np.array([frame-t['frame'] for _,t in items],dtype=float)
            last=np.stack([t['xy'] for _,t in items])
            distances=np.linalg.norm(last[:,None,:]-points[None,:,:],axis=2)
            similarities=np.stack([t['embedding'] for _,t in items])@features.T
            geometry=distances/(2*gaps[:,None])
            cost=.75*(1-similarities)+.25*geometry
            cost[distances>2*gaps[:,None]]=1e6
            pairs=solve(cost)
        assigned=set()
        for i,j in pairs:
            tid,t=items[i];gap=frame-t['frame']
            emb=.8*t['embedding']+.2*features[j];norm=np.linalg.norm(emb)
            if norm>1e-12:emb=emb/norm
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=emb)
            ids[indices[j]]=tid;assigned.add(j)
        for j,index in enumerate(indices):
            if j in assigned:continue
            tid=next_id;next_id+=1
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=features[j].copy())
            ids[index]=tid
    assert np.all(ids>=0)
    return ids

def pairwise_iou(a,b):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
    area_a=np.maximum(0,a[:,2:]-a[:,:2]).prod(axis=1)
    area_b=np.maximum(0,b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(1e-12,area_a[:,None]+area_b[None,:]-inter)

def gt_boxes(root,cam,frame):
    people=json.loads((root/'annotations_positions'/f'{frame:08d}.json').read_text(encoding='utf-8'))
    ids=[];boxes=[]
    for person in people:
        view=next((v for v in person['views'] if int(v['viewNum'])==int(cam[1:])-1),None)
        if view is None:continue
        box=[float(view[k]) for k in ['xmin','ymin','xmax','ymax']]
        if box[0]<0 or box[1]<0 or box[2]<=box[0] or box[3]<=box[1]:continue
        ids.append(int(person['personID']));boxes.append(box)
    return ids,np.asarray(boxes).reshape(-1,4)

def match_gt(iou):
    if not iou.size:return []
    score=np.where(iou>=.5,min(iou.shape)+1+iou,0)
    r,c=linear_sum_assignment(-score)
    return [(int(i),int(j)) for i,j in zip(r,c) if iou[i,j]>=.5]

def metrics(matches):
    if matches.empty:return dict(gt_matches=0,weighted_purity=float('nan'),fragmentations=0,diagnostic_id_changes=0)
    counts=matches.groupby(['track_id','gt_id']).size()
    purity=float(counts.groupby(level=0).max().sum()/len(matches))
    fragments=int((matches.groupby('gt_id').track_id.nunique()-1).sum())
    changes=0
    for _,x in matches.groupby('gt_id'):
        ids=x.sort_values('frame_name').track_id.to_numpy();changes+=int((ids[1:]!=ids[:-1]).sum())
    return dict(gt_matches=len(matches),weighted_purity=purity,fragmentations=fragments,diagnostic_id_changes=changes)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare_cache(root, cam, frames):
    paths = dict(input=root / cam / 'input' / 'observations.csv',
                 tracked=root / cam / 'tracked' / 'observations.csv',
                 embeddings=root / cam / 'tracked' / 'embeddings.npy')
    raw = pd.read_csv(paths['input']).reset_index(drop=True)
    d = pd.read_csv(paths['tracked']).reset_index(drop=True)
    e = np.load(paths['embeddings'], allow_pickle=False)
    required = ['camera_id', 'frame_index', 'frame_name', 'confidence'] + BOX
    for label, table in [('input', raw), ('tracked', d)]:
        if not set(required).issubset(table.columns) or set(table.camera_id) != {cam}:
            raise ValueError(f'{cam}: wrong columns or camera in {label}')
        if not np.isfinite(table[required[1:]].to_numpy(float)).all():
            raise ValueError(f'{cam}: non-finite detections in {label}')
        if ((table.confidence < .1) | (table.confidence > 1)).any():
            raise ValueError(f'{cam}: expected the full confidence=0.10 cache')
        if ((table.x2 <= table.x1) | (table.y2 <= table.y1)).any():
            raise ValueError(f'{cam}: invalid boxes')
        if not np.array_equal(table.frame_name, table.frame_index * 5):
            raise ValueError(f'{cam}: expected WILDTRACK frame_name = 5 * frame_index')
        if not np.equal(table.frame_index, np.floor(table.frame_index)).all():
            raise ValueError(f'{cam}: non-integer frame indices')
        if ((table.frame_index < 0) | (table.frame_index >= 400)).any():
            raise ValueError(f'{cam}: unexpected sequence range')
        if not table.frame_index.is_monotonic_increasing:
            raise ValueError(f'{cam}: rows must be in original chronological order')
    if len(raw) != len(d) or not np.allclose(raw[required[1:]], d[required[1:]], rtol=0, atol=1e-6):
        raise ValueError(f'{cam}: raw input and cached ReID rows differ')
    if e.ndim != 2 or e.shape != (len(d), 512) or not np.isfinite(e).all():
        raise ValueError(f'{cam}: invalid OSNet feature array')
    if not np.allclose(np.linalg.norm(e, axis=1), 1, atol=.005):
        raise ValueError(f'{cam}: cached embeddings must be normalized')
    if d.duplicated(['frame_index', 'track_id']).any():
        raise ValueError(f'{cam}: repeated original track ID within a frame')
    original_ids = replay(d, e)
    if not np.array_equal(original_ids, d.track_id.to_numpy()):
        raise ValueError(f'{cam}: original custom tracker replay differs; check source cache/settings')
    selected = d[d.frame_index < frames].copy().reset_index(drop=True)
    # A prefix retains original embedding_index values and original custom IDs.
    if not np.array_equal(selected.embedding_index, np.arange(len(selected))):
        raise ValueError(f'{cam}: unexpected source feature order')
    info = dict(rows_total=len(d), rows_selected=len(selected),
                custom_replay_exact=True,
                files={k: dict(path=str(v.resolve()), sha256=sha256(v)) for k, v in paths.items()})
    return selected, info


def load_bytetrack():
    import ultralytics
    import yaml
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils.checks import check_yaml
    path = Path(check_yaml('bytetrack.yaml'))
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if cfg.get('tracker_type') != 'bytetrack':
        raise ValueError('Resolved YAML is not a ByteTrack configuration')
    for key in ['track_low_thresh', 'track_high_thresh', 'new_track_thresh', 'track_buffer', 'match_thresh']:
        if key not in cfg:
            raise ValueError('Missing ByteTrack setting: ' + key)
    if float(cfg['track_low_thresh']) < .1 - 1e-8:
        raise ValueError('Installed ByteTrack requires detections below 0.10. This cache is incomplete for its settings.')
    if float(cfg['track_high_thresh']) <= .1:
        raise ValueError('Unexpected ByteTrack high threshold; inspect installed YAML')
    module_path = Path(inspect.getfile(BYTETracker))
    info = dict(ultralytics_version=ultralytics.__version__, yaml_path=str(path.resolve()),
                yaml_sha256=sha256(path), resolved_yaml=cfg,
                module_path=str(module_path.resolve()), module_sha256=sha256(module_path),
                constructor_signature=str(inspect.signature(BYTETracker)),
                update_signature=str(inspect.signature(BYTETracker.update)),
                constructor_arguments='args=resolved YAML; other parameters use installed defaults')
    return BYTETracker, Boxes, cfg, info


def byte_run(d, frames, shape, threshold, tracker_cls, boxes_cls, cfg):
    tracker = tracker_cls(args=SimpleNamespace(**cfg))
    rows = []
    groups = {int(f): group for f, group in d.groupby('frame_index', sort=True)}
    for frame_index in range(frames):
        part = groups.get(frame_index, d.iloc[:0])
        part = part[part.confidence >= threshold]
        values = np.column_stack((part[BOX].to_numpy(), part.confidence.to_numpy(), np.zeros(len(part)))).astype(np.float32)
        result = np.asarray(tracker.update(boxes_cls(values, orig_shape=shape).numpy()))
        if result.size == 0:
            continue
        if result.ndim != 2 or result.shape[1] != 8 or not np.isfinite(result).all():
            raise RuntimeError('Unsupported ByteTrack output: expected [xyxy, id, conf, class, input_index]')
        local = result[:, 7].astype(int)
        tids = result[:, 4].astype(int)
        if (not np.array_equal(local, result[:, 7]) or not np.array_equal(tids, result[:, 4])
                or (local < 0).any() or (local >= len(part)).any() or (tids <= 0).any()
                or len(np.unique(local)) != len(local) or len(np.unique(tids)) != len(tids)):
            raise RuntimeError('Invalid ByteTrack input-row mapping or track IDs')
        source = part.iloc[local]
        if not np.allclose(result[:, 5], source.confidence, rtol=0, atol=1e-5) or (result[:, 6] != 0).any():
            raise RuntimeError('ByteTrack output no longer maps to original detection rows')
        if ((result[:, 2] <= result[:, 0]) | (result[:, 3] <= result[:, 1])).any():
            raise RuntimeError('Invalid ByteTrack output boxes')
        for output, (_, original) in zip(result, source.iterrows()):
            row = dict(camera_id=original.camera_id, frame_index=frame_index,
                       frame_name=frame_index * 5, track_id=int(output[4]),
                       confidence=float(output[5]), embedding_index=int(original.embedding_index))
            row.update(zip(BOX, map(float, output[:4])))
            row.update({'source_' + key: float(original[key]) for key in BOX})
            rows.append(row)
        if (frame_index + 1) % 100 == 0:
            print(f'ByteTrack conf={threshold:.2f}: {frame_index + 1}/{frames}', flush=True)
    columns = ['camera_id', 'frame_index', 'frame_name', 'track_id', 'confidence', 'embedding_index'] + BOX + ['source_' + k for k in BOX]
    result = pd.DataFrame(rows, columns=columns)
    info = dict(max_frames_lost=getattr(tracker, 'max_time_lost', None),
                frame_updates=int(getattr(tracker, 'frame_id', frames)),
                input_rows=int((d.confidence >= threshold).sum()), output_rows=len(result))
    if info['frame_updates'] != frames:
        raise RuntimeError('ByteTrack did not advance once per source frame')
    return result, info


def evaluate(d, gt):
    rows = []
    duplicate_frames = 0
    groups = {int(f): group for f, group in d.groupby('frame_name', sort=True)}
    for frame, (people, boxes) in gt.items():
        part = groups.get(frame, d.iloc[:0])
        overlap = pairwise_iou(boxes, part[BOX].to_numpy(float))
        if overlap.size:
            best = overlap.argmax(axis=0)
            duplicate_frames += sum(int(((overlap[k] >= .5) & (best == k)).sum() > 1) for k in range(len(people)))
        for i, j in match_gt(overlap):
            row = part.iloc[j]
            rows.append(dict(frame_name=frame, gt_id=people[i], track_id=int(row.track_id),
                             embedding_index=int(row.embedding_index), iou=float(overlap[i, j])))
    matches = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    total = sum(len(people) for people, boxes in gt.values())
    summary = metrics(matches)
    summary.update(gt=total, gt_recall=len(matches) / total if total else float('nan'),
                   frames=len(gt), observations=len(d), tracks=int(d.track_id.nunique()),
                   gt_frames_with_multiple_best_candidates=int(duplicate_frames))
    return matches, summary


def same_detection_comparison(raw, byte, custom, gt):
    if byte.embedding_index.duplicated().any() or custom.embedding_index.duplicated().any():
        raise ValueError('A source detection was returned more than once')
    common = set(byte.embedding_index.astype(int)) & set(custom.embedding_index.astype(int))
    selected = raw[raw.embedding_index.isin(common)].copy()
    # Match each shared RAW detector box once, then compare IDs on exactly those pairs.
    base, summary = evaluate(selected, gt)
    tables = {}
    for name, output in [('bytetrack_conf010', byte), ('custom_conf010', custom)]:
        lookup = output.set_index('embedding_index').track_id
        matches = base.copy()
        matches['track_id'] = matches.embedding_index.map(lookup).astype(int)
        stats = metrics(matches)
        stats.update(gt=summary['gt'], gt_recall=summary['gt_recall'], frames=len(gt),
                     observations=len(selected), tracks=int(lookup.loc[selected.embedding_index].nunique()))
        tables[name] = (matches, stats)
    return tables


def make_video(root, cam, folder, outputs, matches, gt):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    width = 960
    writer = None
    grouped = {name: {int(f): x for f, x in table.groupby('frame_name')} for name, table in outputs.items()}
    lookups = {name: {(int(r.frame_name), int(r.embedding_index)): int(r.gt_id) for r in table.itertuples()} for name, table in matches.items()}
    try:
        for step, (frame, (people, boxes)) in enumerate(gt.items()):
            with Image.open(root / 'Image_subsets' / cam / f'{frame:08d}.png') as source:
                scale = width / source.width
                height = round(source.height * scale)
                background = source.convert('RGB').resize((width, height))
            canvas = Image.new('RGB', (width * 3, height + 110), (18, 18, 18))
            for panel, name in enumerate(RUNS):
                image = Image.new('RGB', (width, height + 60), (18, 18, 18))
                image.paste(background, (0, 60))
                draw = ImageDraw.Draw(image)
                part = grouped[name].get(frame, outputs[name].iloc[:0])
                draw.text((8, 5), f'{cam} frame={frame:08d} | {name}', font=font, fill='white')
                draw.text((8, 28), f'boxes={len(part)}', font=font, fill='white')
                def rect(b):
                    return (round(b[0]*scale), 60+round(b[1]*scale), round(b[2]*scale), 60+round(b[3]*scale))
                for person, b in zip(people, boxes):
                    r = rect(b)
                    draw.rectangle(r, outline='cyan', width=1)
                    draw.text((max(0, r[0]), max(60, r[3]-17)), f'G{person}', font=font, fill='cyan')
                for row in part.itertuples():
                    r = rect([getattr(row, k) for k in BOX])
                    tid = int(row.track_id)
                    color = tuple(int(v) for v in np.random.default_rng(tid).integers(100, 256, 3))
                    draw.rectangle(r, outline=color, width=2)
                    person = lookups[name].get((frame, int(row.embedding_index)), '?')
                    text = f'T{tid} G{person} c{row.confidence:.2f}'
                    x = min(max(0, r[0]), width-235)
                    y = max(60, min(r[1]-19, height+40))
                    draw.rectangle((x, y, x+draw.textlength(text, font=font)+4, y+19), fill='black')
                    draw.text((x+2, y), text, font=font, fill=color)
                canvas.paste(image, (panel*width, 0))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, height+65), 'Cyan = GT; colored = tracker output. Track IDs are independent across panels.', font=font, fill='white')
            draw.text((8, height+87), 'G? = unmatched at IoU 0.5; may be a real person outside annotated coverage.', font=font, fill='white')
            if writer is None:
                writer = cv2.VideoWriter(str(folder / 'comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 2.0, canvas.size)
                if not writer.isOpened():
                    raise RuntimeError('MP4 writer unavailable')
            writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            if frame in {0, 30, 40, 80, 700, 705, 710}:
                canvas.save(folder / f'frame_{frame:08d}.jpg', quality=95)
            if (step+1) % 50 == 0:
                print(f'{cam}: video {step+1}/{len(gt)}', flush=True)
    finally:
        if writer is not None:
            writer.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, default=Path('results/raw_input_tracking_20260930_121407'))
    p.add_argument('--dataset-root', type=Path, default=Path('data/raw/WILDTRACK'))
    p.add_argument('--frames', type=int, default=400, help='Prefix length, 1..400; default evaluates the full sequence')
    p.add_argument('--video', action='store_true')
    p.add_argument('--output', type=Path, default=Path('results') / ('baseline_check_' + datetime.now().strftime('%Y%m%d_%H%M%S')))
    a = p.parse_args()
    if not 1 <= a.frames <= 400:
        p.error('--frames must be between 1 and 400')
    if a.output.exists():
        raise FileExistsError(a.output)
    tracker_cls, boxes_cls, cfg, byte_info = load_bytetrack()
    metadata_path = a.run_root / 'metadata.json'
    source_metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig')) if metadata_path.exists() else None
    if source_metadata is not None and abs(float(source_metadata.get('confidence', -1)) - .1) > 1e-8:
        raise ValueError('Source metadata does not describe confidence=0.10 detections')
    config = dict(source=str(a.run_root.resolve()), dataset=str(a.dataset_root.resolve()), frames=a.frames,
                  source_metadata=source_metadata, source_metadata_sha256=sha256(metadata_path) if metadata_path.exists() else None,
                  script_sha256=sha256(__file__), bytetrack=byte_info, cameras={},
                  sampled_fps=2, frame_name_step=5, iou_threshold=.5,
                  custom=dict(alpha=.75, max_distance_per_step_m=2, max_gap_steps=3, acceptance_cost=.5, embedding_momentum=.8),
                  gt_used_for_tracking=False, detector_inference=False, reid_inference=False,
                  comparison='Common raw cache: ByteTrack .10 vs original custom .10; ByteTrack .25 is an input-cutoff control',
                  same_detections='Intersection of source rows returned by ByteTrack .10 and custom .10; raw boxes matched to GT once')
    config['local_source_scripts'] = {str(path): sha256(path) for path in [Path('scripts/track_wildtrack_sequence.py'), Path('scripts/track_wildtrack_reid_geometry.py')] if path.exists()}
    prepared = {}
    from PIL import Image
    if a.video:
        import cv2  # Fail before tracking if rendering dependencies are missing.
    for cam in ['C1', 'C3']:
        print(cam + ': validating input cache and replaying original custom tracker', flush=True)
        d, info = prepare_cache(a.run_root, cam, a.frames)
        gt = {f * 5: gt_boxes(a.dataset_root, cam, f * 5) for f in range(a.frames)}
        image_root = a.dataset_root / 'Image_subsets' / cam
        with Image.open(image_root / '00000000.png') as image:
            shape = (image.height, image.width)
        if a.video:
            missing = [f for f in gt if not (image_root / f'{f:08d}.png').exists()]
            if missing:
                raise FileNotFoundError(f'{cam}: missing source frames: {missing[:5]}')
        prepared[cam] = (d, gt, shape)
        info['image_shape'] = shape
        config['cameras'][cam] = info
        print(cam + ': original custom IDs reproduced exactly; raw input rows verified', flush=True)
    a.output.mkdir(parents=True)
    (a.output / 'resolved_bytetrack.yaml').write_text(json.dumps(cfg, indent=2), encoding='utf-8')  # JSON is valid YAML.
    summaries, coverage, frame_counts = [], [], []
    def save_config():
        (a.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    save_config()
    for cam, (d, gt, shape) in prepared.items():
        folder = a.output / cam
        folder.mkdir()
        outputs, matches = {}, {}
        for name, threshold in [('bytetrack_conf025', .25), ('bytetrack_conf010', .1)]:
            print(cam + ': running ' + name, flush=True)
            outputs[name], details = byte_run(d, a.frames, shape, threshold, tracker_cls, boxes_cls, cfg)
            config['cameras'][cam][name] = details
        # Replay was checked against the stored IDs before writing any results.
        outputs['custom_conf010'] = d[['camera_id', 'frame_index', 'frame_name', 'track_id', 'confidence', 'embedding_index'] + BOX].copy()
        for name, table in outputs.items():
            run_folder = folder / name
            run_folder.mkdir()
            table.to_csv(run_folder / 'observations.csv', index=False)
            matches[name], stats = evaluate(table, gt)
            matches[name].to_csv(run_folder / 'gt_matches.csv', index=False)
            summaries.append(dict(camera=cam, run=name, scope='native_boxes', **stats))
            coverage.append(dict(camera=cam, run=name, input_rows=int((d.confidence >= (.25 if name.endswith('025') else .1)).sum()), **{k: stats[k] for k in ['frames', 'gt', 'observations', 'gt_matches', 'gt_recall']}))
        for name, (shared_matches, stats) in same_detection_comparison(d, outputs['bytetrack_conf010'], outputs['custom_conf010'], gt).items():
            shared_matches.to_csv(folder / name / 'same_detection_gt_matches.csv', index=False)
            summaries.append(dict(camera=cam, run=name, scope='same_detections', **stats))
        for threshold in [.1, .25]:
            pool = d[d.confidence >= threshold]
            _, stats = evaluate(pool, gt)
            coverage.append(dict(camera=cam, run=f'raw_pool_conf{threshold:.2f}', input_rows=len(pool), **{k: stats[k] for k in ['frames', 'gt', 'observations', 'gt_matches', 'gt_recall']}))
        for f in gt:
            record = dict(camera=cam, frame_name=f, gt=len(gt[f][0]), raw_conf010=int((d.frame_name == f).sum()), raw_conf025=int(((d.frame_name == f) & (d.confidence >= .25)).sum()))
            record.update({name: int((table.frame_name == f).sum()) for name, table in outputs.items()})
            frame_counts.append(record)
        # Keep completed tables even if the optional video codec fails later.
        pd.DataFrame(summaries).to_csv(a.output / 'summary.csv', index=False)
        pd.DataFrame(coverage).to_csv(a.output / 'coverage.csv', index=False)
        pd.DataFrame(frame_counts).to_csv(a.output / 'frame_counts.csv', index=False)
        save_config()
    (a.output / 'README.txt').write_text(
        'Baseline check, not a tuned model or an exact reproduction of model.track().\n'
        'ByteTrack .10 and original custom .10 consume the same cached detections independently.\n'
        'ByteTrack .25 uses a confidence-filtered subset to check the original input cutoff.\n'
        'Installed ByteTrack YAML and constructor defaults are preserved and recorded.\n'
        'ByteTrack receives every source frame, including frames with zero detections.\n'
        'Original custom IDs must be reproduced exactly from cached OSNet features before proceeding.\n'
        'native_boxes: evaluate each tracker returned box; ByteTrack may smooth boxes or omit detections.\n'
        'same_detections: identical returned source rows and raw detector boxes; GT matched once, then IDs compared.\n'
        'This second scope isolates ID assignment on the shared subset; omitted detections are reported separately.\n'
        'GT: valid unmodified WILDTRACK boxes; maximum valid match count, then IoU, threshold 0.5.\n'
        'All requested source frames count toward recall, including zero-output frames.\n'
        'Weighted purity is 0..1. Fragmentations count extra IDs per GT person.\n'
        'Diagnostic ID changes include gaps and matching ambiguity; these are not official MOT metrics.\n'
        'Unmatched predictions may be real persons outside annotated coverage; no FP/precision claim is made.\n'
        'This is a single-camera association check for C1 and C3, not cross-camera identity evaluation.\n'
        'The cached detector/ReID preprocessing is held fixed. Inference and training are not repeated.\n'
        'Videos show ByteTrack .25 / ByteTrack .10 / custom .10 with independent track ID numbers.\n', encoding='utf-8')
    if a.video:
        for cam, (d, gt, shape) in prepared.items():
            folder = a.output / cam
            outputs = {name: pd.read_csv(folder / name / 'observations.csv') for name in RUNS}
            matches = {name: pd.read_csv(folder / name / 'gt_matches.csv') for name in RUNS}
            make_video(a.dataset_root, cam, folder, outputs, matches, gt)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print('Results:', a.output, flush=True)
    print('Share summary.csv, coverage.csv and config.json from this folder.', flush=True)


if __name__ == '__main__':
    main()
