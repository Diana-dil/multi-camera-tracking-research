# Industrial MTMCT — research start

## Objective

Develop and evaluate a sequential multi-camera person tracker for calibrated overlapping views, including people with similar clothing. Start with WILDTRACK; validate on an additional uniform scenario if data are available, then consider an authorized industrial pilot.

## Frozen reference

Branch origin: `fix/wildtrack-measurement-v1`, commit `f868346c7eb9932ee336e8e4e77f7c5b82822fa9`. Keep both historical branches unchanged.

The existing development run is `data/evaluation/end_to_end/C1_C3_development_fresh_20261001/`. See its RUN_REPORT.md for exact commands. It uses cached YOLO detections and a custom local ReID/geometry tracker; it is not a new YOLO or ByteTrack run. 320 development timestamps; 19,989 observations. The existing global association is offline tracklet aggregation. Do not confuse its pooled image-space diagnostic with official ground-plane tracking metrics.

## Map of existing components

| Role | Actual files / functions | Decision |
|---|---|---|
| Detection | scripts/detect_wildtrack_pair.py | Keep detector and saved observations as fixed baseline input initially |
| Standard local trackers | scripts/track_wildtrack_sequence.py | Keep ByteTrack and BoT-SORT as baselines |
| Custom local tracker and embeddings | scripts/track_wildtrack_reid_geometry.py | Keep as comparator; inspect failure cases |
| Data and synchronization | src/mct_research/wildtrack_integrity.py | Reuse |
| Geometry | src/mct_research/wildtrack_geometry.py, wildtrack_projection.py, wildtrack_visibility.py | Reuse validated coordinate convention; investigate uncertainty separately |
| Offline cross-camera association | scripts/associate_wildtrack_global_tracks.py: match_frame, aggregate_tracklet_edges, create_global_mapping | Freeze as comparator; do not modify for first online experiment |
| Ground observation adapter | scripts/adapt_wildtrack_per_camera_ground.py | Reuse where inputs are compatible |
| Ground detection evaluation | scripts/evaluate_wildtrack_ground_detection.py | Reuse; add global trajectory evaluation separately |
| Visualisation | scripts/visualize_wildtrack_global_tracks.py | Inspect existing demo before changing algorithm |

## Session 1: baseline review

1. Confirm working tree is clean before changing branches. Never discard local modifications.
2. Use the existing local Python environment; run `python scripts/check_environment.py` and `python -m pytest -q`.
3. Inspect `data/demo/presentation_20261001/01_full_system.mp4`, `02_focus_success_clean.mp4` and `03_failure_example.png`. These are saved outputs, not newly executed inference.
4. Classify visible errors by detector, local tracking, projection, appearance, global association or evaluation. Record camera, timestamp, local/global ID and observed symptom.
5. Verify availability of raw frames, calibrations, crops and weights before fresh inference.

The baseline snapshot passed 132 tests in an independent inspection environment on 2026-12-20 (one pytest deprecation warning); this is not a claim of a complete inference run on the user's PC.

## Next implementation milestones

- Define an observation contract with camera, timestamp, local ID, bbox, metric ground point, confidence and optional appearance embedding.
- Prototype a sequential global tracker on identical cached development observations. Only information available at or before the current timestamp may influence its output. Keep source-row lineage and distinguish predicted-only states from observed measurements.
- Enforce one observation per camera per global identity per timestamp; prevent physically inconsistent multi-view clusters and allow unmatched observations.
- Compare geometry-only and appearance+geometry variants before adding motion and adaptive weights. Add one change per experiment.
- Export global trajectories and implement validated ground-plane tracking evaluation; report image diagnostics separately.
- Use validation for choosing parameters; freeze before final test. Earlier runs used all 400 WILDTRACK timestamps; disclose that historical exposure.
- Progress from C1+C3 to more cameras, then a separate uniform dataset. No claims of industrial robustness or real-time throughput before measurement.

## Research references

- OCMCTrack, CVPRW 2024: https://openaccess.thecvf.com/content/CVPR2024W/AICity/papers/Specker_OCMCTrack_Online_Multi-Target_Multi-Camera_Tracking_with_Corrective_Matching_Cascade_CVPRW_2024_paper.pdf
- LMGP, CVPR 2022: https://arxiv.org/abs/2111.11892
- EPFL Soldiers Tracking: https://www.epfl.ch/labs/cvlab/data/soldiers-tracking/ (download and annotation adapter not yet verified)
- TrackEval: https://github.com/JonathonLuiten/TrackEval

No algorithm changes in this first commit. Existing outputs are reference artifacts, not new experiment results.
