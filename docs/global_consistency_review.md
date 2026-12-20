# Review of global ID spatial consistency

This diagnostic reads saved `global_observations.csv` only. It measures every cross-camera distance for each `(frame_name, global_id)` and flags distances strictly greater than a configurable threshold (default 2 m, matching the saved association gate for review purposes). It does not classify flags as ground-truth ID errors. Local tracking and foot-point projection can also cause disagreement.

## Run from the repository root (PowerShell)

```powershell
python scripts/diagnose_wildtrack_global_consistency.py `
  --observations data/evaluation/end_to_end/C1_C3_development_fresh_20261001/global/global_observations.csv `
  --output results/industrial_mtmct/baseline_consistency_v1
```

Use a new output directory for each run; existing directories are never overwritten. No images, calibration files, models, GPU or ground-truth labels are loaded. All supplied observations are included, with no AOI filtering. Run on one saved experiment/split at a time. Missing coordinates and duplicate camera-time identities fail explicitly.

Outputs:

- `summary.json`: counts, threshold and input SHA-256.
- `pair_distances.csv`: all simultaneous cross-camera pairs.
- `flagged_pairs.csv`: flagged pairs, sorted by decreasing distance.
- `review_observations.csv`: original observations, including bboxes and local IDs, for the 20 most separated flagged groups. All cameras for a selected group are retained.

For more than two cameras, pair counts and group counts differ. The script reports both. The top-20 review intentionally targets spatial outliers; it is not a representative accuracy sample. Inspect random ordinary cases and ID fragmentation separately.

Existing demonstrations for initial visual review:

```powershell
Invoke-Item data/demo/presentation_20261001/01_full_system.mp4
Invoke-Item data/demo/presentation_20261001/03_failure_example.png
```

Record what is visible before choosing an algorithm change. Distinguish missed/incorrect detections, broken local tracks, inaccurate projected feet and incorrect global merging. Do not repair IDs in cached baseline outputs.

The diagnostic tests cover three-camera counting, the strict threshold boundary, invalid coordinates, same-camera ID collisions, singleton/empty inputs, ID separation, original-row lineage and output overwrite prevention.
