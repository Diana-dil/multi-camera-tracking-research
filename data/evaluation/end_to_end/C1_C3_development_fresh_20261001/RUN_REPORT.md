# Fresh C1+C3 development baseline, 2026-10-01

Only 320 development timestamps. No detector rerun, no validation/test annotation or image reads, no tuning. Production source unchanged.

## Executed pipeline

1. `.venv/Scripts/python.exe data/evaluation/end_to_end/C1_C3_development_fresh_20261001/prepare_run.py`
2. For C1, then C3: `.venv/Scripts/python.exe -u scripts/track_wildtrack_reid_geometry.py --observations data/evaluation/end_to_end/C1_C3_development_fresh_20261001/inputs/<camera>/observations.csv --crops-root data/processed/wildtrack_C1_C3_development_measurement_v1 --camera <camera> --manifest data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv --split development --alpha 0.75 --max-distance-per-frame 2.0 --acceptance-cost 0.5 --output data/evaluation/end_to_end/C1_C3_development_fresh_20261001/<camera>`
3. `.venv/Scripts/python.exe -u scripts/associate_wildtrack_global_tracks.py --camera-a-dir data/evaluation/end_to_end/C1_C3_development_fresh_20261001/C1 --camera-b-dir data/evaluation/end_to_end/C1_C3_development_fresh_20261001/C3 --camera-a C1 --camera-b C3 --manifest data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv --split development --alpha 0.75 --geometry-threshold 2.0 --acceptance-cost 0.5 --min-votes 2 --min-support-ratio 0.30 --max-same-camera-overlap 0 --output data/evaluation/end_to_end/C1_C3_development_fresh_20261001/global`
4. `.venv/Scripts/python.exe data/evaluation/end_to_end/C1_C3_development_fresh_20261001/identity_diagnostic.py`

Tracking uses existing `osnet_ain_x1_0` weights on CUDA, batch size 64, max gap 3, embedding momentum 0.8. Exact weights path is recorded in both camera config.json files. The existing local ReID/geometry tracker creates local IDs directly; ByteTrack/YOLO stages were not run. Input track_id=source_row+1 is a reference value only, never a tracking assignment; GT fields are excluded from model inputs.

## Counts and identity diagnostic

All 19,989 source rows retained: C1 9,510; C3 10,479. Local tracks: C1 843, C3 873, combined 1,716. Global IDs 1,515; cross-camera IDs 175. Accepted tracklet edges 201; frame-level association matches 2,798.

| System | IDP | IDR | IDF1 | IDTP | IDFP | IDFN |
|---|---:|---:|---:|---:|---:|---:|
| Camera-namespaced local IDs | 0.203362 | 0.332298 | 0.252312 | 4065 | 15924 | 8168 |
| Appearance + geometry global IDs | 0.274851 | 0.449113 | 0.341009 | 5494 | 14495 | 6739 |

Uses existing `mct_research.evaluation.evaluate_tracking`. Each camera-time is an isolated image matching slot (`2*frame_ordinal + camera_offset`), with shared GT person IDs across cameras. 640 slots verified; 12,233 valid GT camera observations; 19,989 predictions. Bbox IoU >= 0.5; all predictions included, no ground-AOI exclusion. Identity Hungarian mapping maximizes counts over the existing per-frame image matches. These are pooled camera-observation research diagnostics, not certified official benchmark IDF1. Existing evaluator's MOTA/switch statistics across artificial camera slots are not meaningful and are not reported, although they are retained in raw metrics JSON.

## Cross-camera diagnostic

GT visible both: 4,323 person-timestamps, 232 distinct people. Image-detectable both: 2,352. Same global ID: 1,443; different: 909. Conditional same-ID rate among jointly detected GT: 61.3520%.

System same-global-ID C1/C3 pairs: 2,367. A pair is TP only if both observations image-match the same GT person; other system pairs are FP. Thus TP 1,443, FP 924, FN 2,880. Precision=1443/2367=60.9632%, recall=1443/4323=33.3796%, F1=2*1443/(2367+4323)=43.1390%. This is an explicit pair consistency diagnostic, not XC-IDF1. Person-timestamps rather than unique person counts are the denominators.

## Validation and limitations

Full crop preflight passed. Source row lineage, canonical frame mapping, finite ground coordinates and uniqueness of global ID per camera-time checked. Synthetic camera-slot/local-ID adapter regression passed. `git diff --check` passed. No changes to tracked production files or old CSVs; no commit.

Runtime notices: torchreid Cython rank evaluator unavailable (Python fallback); pretrained classification head weights discarded (feature extraction backbone loaded successfully). No runtime failures.

One next experiment, not executed: rerun only association with alpha=1.0 on cached fresh local observations/embeddings, retaining the identical 2 m hard geometry gate, acceptance 0.5 and tracklet gates. This is appearance-only cost under a fixed geometry gate, not unconstrained appearance-only association; it requires confirmation.
