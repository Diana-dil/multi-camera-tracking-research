"""Repair the verified ByteTrack low-confidence bug in the supplied Ultralytics 8.4.72.
Makes a timestamped backup, tests with installed dependencies, then re-runs the common-input check.
Run from the project root. No YOLO/ReID inference, downloads, or threshold tuning.
"""
import argparse
from datetime import datetime
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

ORIGINAL_SHA256 = '00c7c1ff8b1076fc89347071519ae0b06a30bfce00dded94826620e068b1928f'
FIXED_SHA256 = '32cb8b7f50122dbc48bde794210b33d64eaa12d3120d2f7583b385d919894857'
OLD_LOW = '            if self.args.fuse_score:\n                dists = matching.fuse_score(dists, detections_second)\n'
NEW_LOW = '            # MCT fix: weak detections use IoU-only matching, without confidence fusion.\n'
OLD_MAP = '        detections_second = self.init_track(results_low, self._input_for(img, feats, mask_low))\n\n        unconfirmed, tracked_stracks = self._split_tracked()\n'
NEW_MAP = '        detections_second = self.init_track(results_low, self._input_for(img, feats, mask_low))\n        # MCT fix: preserve indices in the full input, including low-confidence rows.\n        for tracks, mask in ((detections, mask_high), (detections_second, mask_low)):\n            for track, source_index in zip(tracks, np.flatnonzero(mask)):\n                track.idx = int(source_index)\n\n        unconfirmed, tracked_stracks = self._split_tracked()\n'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def patch_source(source):
    if source.count(OLD_LOW) != 1 or source.count(OLD_MAP) != 1:
        raise RuntimeError('Source structure differs from the reviewed byte_tracker.py; nothing changed.')
    patched = source.replace(OLD_LOW, NEW_LOW).replace(OLD_MAP, NEW_MAP)
    compile(patched, 'byte_tracker.py', 'exec')
    if digest(patched.encode('utf-8')) != FIXED_SHA256:
        raise RuntimeError('Unexpected patch result; nothing changed.')
    return patched


def source_module(source, suffix):
    # Test the actual source with the installed matching, Kalman and track-pool helpers.
    # A separate module lets both versions run before altering the package file.
    module = ModuleType('ultralytics.trackers._mct_byte_test_' + suffix)
    module.__package__ = 'ultralytics.trackers'
    exec(compile(source, '<ByteTrack ' + suffix + '>', 'exec'), module.__dict__)
    return module


def check_low_conf_behavior(original, corrected):
    import numpy as np
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.utils import matching
    cfg = dict(track_high_thresh=.25, track_low_thresh=.1, new_track_thresh=.25,
               track_buffer=30, match_thresh=.8, fuse_score=True)
    cost = matching.fuse_score(np.zeros((1, 1)), [SimpleNamespace(score=.2)])
    if not np.allclose(cost, [[.8]]):
        raise RuntimeError('Installed matching.fuse_score differs from the reviewed formula; nothing changed.')
    def run(module):
        tracker = module.BYTETracker(args=SimpleNamespace(**cfg))
        first = np.asarray(tracker.update(Boxes(np.array([[100, 100, 150, 250, .9, 0]], dtype=np.float32), (1080, 1920)).numpy()))
        if first.shape != (1, 8):
            raise RuntimeError('Synthetic initial track failed; nothing changed.')
        tid = int(first[0, 4])
        # A distant strong detection precedes the weak continuation. Its position
        # ensures that subset-local index 0 cannot be mistaken for full input index 1.
        second = np.asarray(tracker.update(Boxes(np.array([
            [1000, 700, 1050, 850, .95, 0],
            [100, 100, 150, 250, .2, 0],
        ], dtype=np.float32), (1080, 1920)).numpy()))
        return tid, second
    old_tid, old_result = run(source_module(original, 'original'))
    new_tid, new_result = run(source_module(corrected, 'corrected'))
    if len(old_result) != 0:
        raise RuntimeError('Reviewed original bug was not reproduced; nothing changed.')
    if (new_result.shape != (1, 8) or int(new_result[0, 4]) != new_tid
            or not np.isclose(new_result[0, 5], .2) or int(new_result[0, 7]) != 1):
        raise RuntimeError('Fixed tracker did not preserve the weak detection ID/source row; nothing changed.')
    print('Self-test passed: original loses the track at confidence .20; fixed keeps its ID and source row.', flush=True)


def install_patch(path, patched):
    backup = path.with_name(path.name + '.mct_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    # Exclusive creation preserves every previous backup.
    with backup.open('xb') as f:
        f.write(path.read_bytes())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='mct_byte_', suffix='.tmp', delete=False) as f:
            temporary = Path(f.name)
            f.write(patched.encode('utf-8'))
        shutil.copymode(path, temporary)
        os.replace(temporary, path)
        temporary = None
        if digest(path.read_bytes()) != FIXED_SHA256:
            raise RuntimeError('Installed file checksum differs from the tested patch')
    except Exception:
        shutil.copyfile(backup, path)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print('Patched:', path, flush=True)
    print('Original backup:', backup, flush=True)
    return backup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, default=Path('results/raw_input_tracking_20260930_121407'))
    p.add_argument('--dataset-root', type=Path, default=Path('data/raw/WILDTRACK'))
    p.add_argument('--video', action='store_true', help='Also create comparison videos during the repeated baseline check')
    p.add_argument('--patch-only', action='store_true', help='Test and apply the patch without running the full check')
    a = p.parse_args()
    checker = Path(__file__).resolve().parent / 'check_tracking_baselines.py'
    if not a.patch_only and not checker.is_file():
        raise FileNotFoundError('Place fix_bytetrack_low_conf.py next to the previously supplied check_tracking_baselines.py')
    if not a.patch_only:
        for cam in ['C1', 'C3']:
            for relative in ['input/observations.csv', 'tracked/observations.csv', 'tracked/embeddings.npy']:
                required = a.run_root / cam / relative
                if not required.is_file():
                    raise FileNotFoundError(required)
        if not (a.dataset_root / 'annotations_positions' / '00000000.json').is_file():
            raise FileNotFoundError('WILDTRACK annotations not found at ' + str(a.dataset_root))
    from ultralytics.trackers import byte_tracker
    path = Path(inspect.getfile(byte_tracker.BYTETracker)).resolve()
    data = path.read_bytes()
    current_hash = digest(data)
    if current_hash not in {ORIGINAL_SHA256, FIXED_SHA256}:
        raise RuntimeError('Installed byte_tracker.py differs from the file you uploaded. No files changed.\nPath: ' + str(path) + '\nSHA256: ' + current_hash)
    source = data.decode('utf-8')
    if current_hash == ORIGINAL_SHA256:
        original, corrected = source, patch_source(source)
    else:
        corrected = source
        original = source.replace(NEW_LOW, OLD_LOW).replace(NEW_MAP, OLD_MAP)
        if digest(original.encode('utf-8')) != ORIGINAL_SHA256:
            raise RuntimeError('Cannot reconstruct the reviewed original; nothing changed.')
    check_low_conf_behavior(original, corrected)
    if current_hash == ORIGINAL_SHA256:
        install_patch(path, corrected)
    else:
        print('This exact patch is already installed; no files changed.', flush=True)
    if a.patch_only:
        return
    # Start a fresh process so Python imports the newly installed module.
    command = [sys.executable, str(checker), '--run-root', str(a.run_root),
               '--dataset-root', str(a.dataset_root)]
    if a.video:
        command.append('--video')
    print('Re-running the common-input baseline check with unchanged YAML thresholds and cached detections.', flush=True)
    print('The package fix remains installed if a later data/video check fails.', flush=True)
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
