# YOLO11 and YOLO26 on two WILDTRACK cameras

The trial uses the first 40 development timestamps (00000000 through 00000195,
step 5), C1 and C3. There are 1,433 GT camera observations. All three models use
pretrained COCO weights, imgsz=1280, batch=1, FP32 CPU execution, two PyTorch threads
and one-to-many inference with NMS IoU=0.70. Matching uses the existing detector
matcher at IoU >= 0.5. Input hashes, model hashes and software versions are saved.

## Results at confidence 0.25

| Model | Matched | Unmatched predictions | Missed GT | Median predict wall time per image |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 922 | 1,569 | 511 | 158.3 ms |
| YOLO26n | 909 | 1,340 | 524 | 147.5 ms |
| YOLO26s | 906 | 1,457 | 527 | 446.5 ms |

The larger YOLO26s model has no observed advantage over YOLO26n at this operating
point on this short sample. On the explored threshold grid, YOLO26n at 0.20 yields
933 matches, 1,518 unmatched predictions and 500 misses. This makes YOLO26n a
candidate for validation. The 0.20 threshold was inspected on development data.
Validation results are recorded below.

Unmatched predictions can include real people outside the annotated area and
localization mismatch. These counts require visual interpretation. Ground-plane
benchmark scores and identity tracking need separate measurement. The speed
numbers include preprocessing, forward inference and postprocessing in
model.predict after three warmup calls. Disk IO, matching and visualization are
outside the timed interval. The machine is an Intel Xeon Platinum 8573C CPU.
Timing includes ordinary shared-environment load variation. RTX 4050 throughput
requires measurement on that GPU.

## Reproduction

Use the existing project environment with Ultralytics 8.4.72 and the pretrained
weights available locally. Run from the repository root.

```powershell
python scripts/compare_wildtrack_detectors.py `
  --manifest data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv `
  --split development --frames 40 --imgsz 1280 --threads 2 --device cpu `
  --weights models/yolo11n.pt models/yolo26n.pt models/yolo26s.pt `
  --output results/industrial_mtmct/detector_yolo26_pair40_repeat
```

The script also accepts a relocated manifest excerpt retaining canonical frame
names, ordinals and splits. This execution used such a 40-row excerpt.
The destination must be new to preserve prior run outputs.

The results are stored in data/evaluation/detector_yolo26_pair40_v1. `summary.json`
records provenance and aggregate metrics. `comparison.csv` contains per-camera
counts at the predefined thresholds. Each model folder contains `detections.csv` with floating-point
boxes before diagnostic confidence filtering. `all_timings.csv` retains every
measured image latency. Confidence filtering from the common 0.05 prediction
ledger reproduces the previous YOLO11n counts at 0.25 exactly.

The shared preview shows all models at confidence 0.25. Green marks matched
predictions, orange marks unmatched predictions, and magenta marks missed GT.
Playback is 2 FPS and is independent of inference throughput.


## Fixed operating points on validation

All 40 validation timestamps, frame names 00001600 through 00001795 (step 5),
were compared using the same two views, weights, image size and NMS policy.
The thresholds were fixed from development before this run.

| Model and confidence | Matched | Unmatched predictions | Missed GT |
| --- | ---: | ---: | ---: |
| YOLO11n, 0.25 | 889 | 1,488 | 281 |
| YOLO26n, 0.20 | 900 | 1,366 | 270 |

There are 1,170 GT camera observations. C1 gains five matches and removes 162
unmatched predictions. C3 gains six matches and adds 40 unmatched predictions.
Median predict wall time on the same CPU was 188.4 ms for YOLO11n and 185.0 ms
for YOLO26n. Shared-machine timing variation applies.

Detection coverage across views exposes a tradeoff. Among 514 person-timestamps
annotated in both views, at least one matched detection is present in 483 cases
for YOLO11n and 477 for YOLO26n. Complete image-match misses across both views
increase from 31 to 37. The candidate recovers five such cases and loses eleven.
Simultaneous matches in both views increase from 285 to 304.

These results support further case review before adopting a common detector
replacement across C1 and C3. The eleven lost-coverage cases and their
per-camera box-overlap diagnostics are preserved for review. A low IoU can
reflect localization mismatch rather than absence of a person detection.

Artifacts are under data/evaluation/detector_yolo26_validation40_v1.
The fixed_comparison.json file includes the frozen settings, input and weight
hashes, matched observations and two-camera coverage counts. Per-model
detections.csv files retain the raw prediction ledgers. The diagnostic runner
also generated its usual threshold grid, while the comparison above uses only
the two preselected operating points. No validation-driven threshold change
was applied. These validation timestamps have historical exposure through
earlier project diagnostics. Global ID behavior requires a subsequent
tracking and association check.

The validation preview uses 0.25 for YOLO11n and 0.20 for YOLO26n, with both
camera panels shown for each model.


## Review of the eleven additional losses of any-view image matching

The audit groups the eleven lost person-timestamps (four distinct GT identities)
by evidence in the saved YOLO26n prediction ledger.

| Diagnostic evidence in at least one view | Person-timestamps |
| --- | ---: |
| Candidate with IoU >= 0.5 present below confidence 0.20 | 5 |
| Active candidate overlaps target at IoU >= 0.5, assigned to another GT by one-to-one matching | 5 |
| Best active overlap in the 0.45 to 0.50 interval | 1 |

The categories are ordered in the table generated by the audit code, with
assignment competition taking precedence over the confidence and overlap
categories. They describe image-matching failures. Physical occlusion,
annotation geometry and detector localization can contribute simultaneously.
In particular, an overlapping candidate already assigned to another GT is
evidence of ambiguous matching in a crowded scene. Its existence alone does
not establish that two people were separately detected.

Four representative camera-pair crops were visually inspected across all
categories. In these crowded groups, predictions and neighboring GT boxes
overlap substantially. The stored count of misses in both views refers to
the lack of one-to-one GT image matches. It should not be equated to an
unverified physical disappearance of every affected person from detection.

scripts/audit_wildtrack_detector_losses.py reproduces the review from the
frozen ledgers, manifest and changed_two_camera_coverage.csv. GT determines
the review crop only. No detector inference or model training uses these
GT-defined crops. The matching radius and confidence operating points are
inputs to the review through the existing comparison settings.

Reproduction from the repository root:

```powershell
python scripts/audit_wildtrack_detector_losses.py `
  --comparison-dir data/evaluation/detector_yolo26_validation40_v1 `
  --manifest data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv `
  --output results/industrial_mtmct/detector_yolo26_loss_review_repeat
```

Per-camera evidence, source hashes and case counts are saved under
data/evaluation/detector_yolo26_loss_review_v1. Regression checks cover a
high-overlap prediction assigned to neighboring GT, rejected low-confidence
candidates, and borderline localization. Both tests passed.
