# Confidence-aware local tracking on C1 and C3

`scripts/track_wildtrack_reid_geometry.py` accepts detector `detections.csv`
using the schema adaptation from the frozen baseline's `prepare_run.py`.
It derives reference IDs and box dimensions and removes detector GT diagnostic
columns. Original row positions are retained in `source_row`.

Enable `--new-track-confidence 0.25` to use two-stage matching.

- Detections at or above 0.25 are assigned first using the existing appearance and geometry cost.
- Remaining tracks can accept weaker detections only when observed on the immediately preceding manifest frame.
- Weak detections must satisfy the existing geometry gate and acceptance cost.
- Unmatched weak detections cannot start tracks.
- Weak matches update position and last observation time while preserving the stored appearance descriptor.

The option defaults to disabled. Rejected observations are written to
`rejected_detections.csv`; `input_embedding_index` refers to their original input
ordering. The accepted `observations.csv` and `embeddings.npy` share contiguous
`embedding_index` values. The config records input, accepted and rejected counts.

## One paired development check

Use the same 40 C1/C3 development timestamps for the reference (detector confidence
0.25) and candidate (0.10). Both local tracking runs use a birth threshold of 0.25.
The thresholds below are candidate settings awaiting fresh inference validation.
Run from the repository root in the existing Python environment. Each output
folder should be separate from earlier runs.

```powershell
$manifest = 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv'
foreach ($confidence in @('0.25', '0.10')) {
    $runFolder = "results/industrial_mtmct/confidence_check_$confidence"
    python scripts/detect_wildtrack_pair.py `
        --camera-a C1 --camera-b C3 --manifest $manifest `
        --split development --frames 40 --model yolo11n.pt `
        --imgsz 1280 --conf $confidence --iou 0.70 --save-video `
        --output "$runFolder/detector"
    if ($LASTEXITCODE -ne 0) { throw 'Detector failed' }
    foreach ($camera in @('C1', 'C3')) {
        python scripts/track_wildtrack_reid_geometry.py `
            --observations "$runFolder/detector/detections.csv" `
            --crops-root "$runFolder/detector" --camera $camera `
            --manifest $manifest --split development `
            --new-track-confidence 0.25 `
            --output "$runFolder/$camera"
        if ($LASTEXITCODE -ne 0) { throw "Local tracking failed for $camera" }
    }
}
```

The detector videos show raw detections and image-space GT misses. They do not
show accepted local tracks. Evaluate the local `observations.csv` on these same
40 timestamps before judging recovery or ID continuity, then pass accepted local
outputs and embeddings to the existing cross-camera association stage.
The local CLI visits all development timestamps; frames without input observations
produce no output rows and cannot create predicted-only observations.

## Verification

Regression tests cover strong-first assignment, empty inputs, weak rejection,
recent continuation, expiration, appearance preservation, direct detector input,
GT-column removal, invalid confidence and observation/embedding alignment after
split selection.

A replay using cached development coordinates and ReID embeddings compared the
original tracker with the new 0.25 birth-threshold mode. All output observation
columns and embeddings matched on C1 (9,510 observations, 843 tracks) and C3
(10,479 observations, 873 tracks). Cached confidences are all above 0.25, so this
checks compatibility only. YOLO and ReID inference were not executed during that
replay. Additional recall and identity quality from detections below 0.25 remain
unmeasured.
