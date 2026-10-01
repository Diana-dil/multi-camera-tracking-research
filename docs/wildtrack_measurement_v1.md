# WILDTRACK_MEASUREMENT_V1 — Phase 4A

Canonical geometry is defined in `src/mct_research/wildtrack_geometry.py`.
Integer annotation position IDs cover 0..691199; the origin is (-3.0, -9.0) m,
the grid is 480 by 1440 with 0.025 m spacing, and z is zero.

```python
col = position_id % 480
row = position_id // 480
x_m = -3.0 + 0.025 * col
y_m = -9.0 + 0.025 * row
z_m = 0.0
```

The distributed dataset `README.txt` states this annotation origin, and
`rectangles.pom` independently records `ORIGINE_X -3.0`, `ORIGINE_Y -9.0`.
The official toolkit's `intersecting_area.py` contains `_grid_origin =
(-300, -90, 0)` cm for its demonstration grid. This must not be treated as
the annotation `positionID` enumeration origin. This implementation/documentation
inconsistency was resolved empirically using the distributed dataset: on the
same first 20 frames, C1/C3 mean ground errors are approximately 0.121/0.093 m
with the annotation origin, versus 7.997/8.153 m with Y origin -0.9 m.
The original Phase 4A origin assumption was wrong and is superseded here.

Derived half-cell AOI bounds in this research contract are x in
[-3.0125, 8.9875) m and y in [-9.0125, 26.9875) m (upper bounds exclusive).
These are our derived grid bounds, not an official WILDTRACK polygon.

GT represents the cylinder ground-center at the occupied grid point. Bbox
bottom-center is only a proxy for that point; remaining ground discrepancy
must not be interpreted as pure calibration error.

Ground matching accepts only distance < radius. It maximizes valid match
cardinality, then minimizes total distance. Each radius has its own assignment;
assignment outputs and summaries include threshold_m.

The manifest builder reads actual annotation stems as frame_name timestamps,
requires 400 annotations with numeric step 5 and all selected camera PNGs,
and assigns ordinals 0..399. Rows 0:320 are development, 320:360 validation,
and 360:400 frozen test. The 320/40 subdivision is a research contract,
not an official WILDTRACK split. Missing required files cause an error.

Visibility is specified in `src/mct_research/wildtrack_visibility.py`.
Its input must already consist of valid GT persons inside AOI; it does not
perform AOI filtering. WT7 includes all of them. C1+C3 and C1+C6 use OR
of valid camera bboxes; C1↔C3 consistency uses AND. A -1 bbox denotes
per-camera invisibility, not global ignore.

Existing geometry-validation and ground-analysis outputs computed with Y origin
-0.9 m or unthresholded assignment are legacy/invalidated for future scientific
interpretation. Using Y origin -9.0 m does not by itself invalidate an earlier
output; its matching and frame policies still require separate review. Files
remain preserved, and invalidated diagnostics require future recomputation.
No stored results, frozen test results, or model/association parameters are
changed here.

## Phase 4B: frame, camera and crop integrity

Active entry points require both `--manifest PATH` and an explicit `--split`:

- `development`: ordinals 0..319;
- `validation`: ordinals 320..359;
- `test`: ordinals 360..399, frozen and never used for tuning;
- `full_diagnostic`: all 400 frames, never an independent test result.

The full manifest is validated before selection. All input ledger frame names
are validated before camera/split filtering, including rows outside the selected
split. The selected manifest is never intersected with predictions to construct
the evaluation universe. Frames with no predictions still load GT and contribute
false negatives under each diagnostic's existing metric definition.

`frame_name` is read as a string and matched exactly, retaining leading zeros.
New active ledgers require this column; a legacy numeric `frame` column alone
is insufficient. When present, `frame_index` must equal the manifest ordinal;
otherwise the ordinal is derived from the manifest. A legacy `frame` column,
when present, must agree with the numeric timestamp. Multiple persons per frame
are normal; duplicate manifest keys or conflicting name/ordinal mappings fail.
Annotation/image paths come from the manifest. Existing annotation-directory
CLI options are retained for compatibility but do not override manifest paths.

Both global association scripts synchronize on `frame_name` within the selected
split. CSV row order does not establish synchronization. Embedding indices retain
their relationship to the input feature array when rows are filtered. Tracker
producers retain their existing `--frames` prefix limit within the chosen split;
this limit never reduces an evaluator's selected frame universe.

Producers preserve detection/observation rows when a crop cannot be made and
write `crop_status`: `valid`, `empty`, `too_small`, or `write_failed`. Existing
minimum crop dimensions are unchanged. `valid` requires a regular file.
Feature consumers preflight all required crops in the selected camera/split
before model creation or outputs. Empty/NaN paths, directories, absent files,
and non-valid statuses cause an error. Older ledgers without `crop_status` may
be read only if every required crop path passes the same regular-file check.
Preflight does not alter image preprocessing. Rows in other valid manifest splits
are excluded from the feature task after frame mapping validation.

Each active CLI writes `measurement_protocol.json` recording manifest, split,
role and whether the split is test. This metadata does not designate a primary
thesis result or introduce a new evaluator.

### Hungarian entry-point roles

- `evaluate_wildtrack_hungarian.py`: `legacy_tuning_driver`. The sweep,
  `choose_best()` and legacy CLI semantics are preserved. Do not run it on the
  frozen test under this protocol or use its outputs as primary thesis results.
- `evaluate_wildtrack_hungarian_fixed.py`:
  `active_fixed_diagnostic_evaluator`. It requires frozen alpha 0.75,
  geometry threshold 2.0 m, acceptance cost 0.5 and an explicit manifest split.
  The shared `evaluate_frames()` has an opt-in manifest argument; its historical
  invocation retains the original frame list and loading behavior.

Migration of tuning to development/validation parameter selection is a separate
phase. Oracle and historical GT-crop/retrieval evaluators are outside Phase 4B.

Legacy outputs that omitted empty frames, mixed cameras, synchronized mismatched
indices, or lost crop-less detections require recomputation before protocol use.
No historical result files are rewritten by this migration.

## Phase 4C: ground-plane detection

`scripts/evaluate_wildtrack_ground_detection.py` requires `--manifest`,
`--predictions`, an explicit `--split`, `--cameras` and `--output`.
Supported scopes are single-camera C1..C7, C1+C3, C1+C6 and WT7 (all seven
cameras). GT uses the
canonical annotation grid: subsets include valid AOI persons visible in either
selected camera (OR); WT7 includes all valid AOI persons as specified above.
AND visibility is not used for detection.

Predictions must already contain one ground point per hypothesized person per
timestamp, with `frame_name`, `x_m`, `y_m` (metres). IDs and confidence do not
affect detection matching. Every CSV row remains a separate prediction, including
identical rows. The zero-based input data-row number is retained in matches.
All frame mappings and finite coordinates are validated before split filtering;
optional `frame_index` must agree with manifest ordinals. Every selected manifest
frame is evaluated, including empty GT/prediction frames.

The AOI gate is WILDTRACK_MEASUREMENT_V1 contract completion, not an official
authors-defined polygon. It uses the half-cell bounds stated above. Predictions
outside this support are ignored, not FP; `prediction_count` counts only in-scope
rows, and `ignored_prediction_count` reports excluded rows in the selected split.

The shared threshold-aware matcher uses strict distance < r with r = 0.5 m:
maximize cardinality, then minimize summed Euclidean distance. TP is matched pairs,
FP unmatched in-scope predictions, and FN unmatched GT. Aggregate metrics use
pooled counts and distances, not a mean of per-frame metrics:

- precision = TP / (TP + FP)
- recall = TP / (TP + FN)
- MODA = 1 - (FP + FN) / gt_count
- MODP = 1 - sum(match_distance_m) / (0.5 * TP)

A zero denominator yields NaN. MODA is not clipped. Mean, median and p90 matched
distances are diagnostics, not official benchmark metrics. These formulas define
this protocol's detection evaluator; old IoU/pair F1 is not this metric.

Outputs are `summary.csv`, `per_frame.csv`, `matches.csv` (headers retained when
empty), and `measurement_protocol.json`, including cameras, split, radius, AOI
policy and SHA256 of manifest/predictions. No fusion/adapter is implicit: per-camera
observation ledgers require an explicit person-hypothesis export before evaluation.
This phase adds no identity metrics, model execution or parameter tuning.

## Phase 4D1: per-camera detector + geometry diagnostic

`scripts/adapt_wildtrack_per_camera_ground.py` requires `--manifest`,
`--detections`, `--camera`, an explicit `--split`, and a new `--output` directory.
`--calibrations` defaults to `data/raw/WILDTRACK/calibrations`.
Input uses the current detector's exact fields: `frame_name`, `camera_id`,
`detection_id`, `foot_u`, `foot_v`; optional `frame_index` is manifest-validated.
Legacy `frame`-only ledgers are rejected. Every input frame mapping is validated
before camera/split filtering. Extra GT/crop/confidence/identity fields do not
affect export; crop creation is not required for projection.

The existing calibration and inverse projection code is shared in
`src/mct_research/wildtrack_projection.py`, unchanged from the ground diagnostic.
It uses `intrinsic_zero`, camera extrinsics in centimetres, intersects Z=0 and
returns metres. Non-finite feet/projections cause a hard error before output.

`predictions.csv` contains `frame_name`, `frame_index`, `camera_id`, `prediction_id`,
`x_m`, `y_m`, plus `source_detection_id` and zero-based input `source_row`.
Prediction ID is `camera:frame_name:detection_id:source_row`, deterministic for
the input ledger and retaining duplicated rows as distinct hypotheses.
Selected input row count equals output row count. No grouping, deduplication,
GT-based selection, identity use or AOI filtering occurs in the adapter.
Out-of-support points remain auditable and are ignored only by the evaluator.

The ground evaluator now accepts one explicit C1..C7 camera. Its GT universe is
valid AOI persons with a valid bbox in that exact camera. Pair OR and WT7
semantics remain unchanged. Per-camera results measure detector + projection,
not fused multi-camera detection or cross-camera association quality.

`measurement_protocol.json` records adapter/protocol ID, camera/split, manifest
and input hashes, calibration source and file hashes, units, row counts and ID
mapping. Existing output directories are not overwritten. This adapter does
not certify historical ledgers as fresh contract-valid detector outputs.
