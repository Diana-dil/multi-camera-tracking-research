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
