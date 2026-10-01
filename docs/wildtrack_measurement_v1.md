# WILDTRACK_MEASUREMENT_V1 — Phase 4A

Canonical geometry is defined in `src/mct_research/wildtrack_geometry.py`.
Integer position IDs cover 0..691199; the origin is (-3.0, -0.9) m,
the grid is 480 by 1440 with 0.025 m spacing, and z is zero.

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

Existing geometry-validation and ground-analysis outputs computed with the
old Y origin or unthresholded assignment are legacy/invalidated for future
scientific interpretation. Their files remain preserved. These corrections
require future recomputation before interpreting those diagnostics. No stored
results, frozen test results, or model/association parameters are changed here.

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
