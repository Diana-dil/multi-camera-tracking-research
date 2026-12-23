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
Validation remains pending.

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
