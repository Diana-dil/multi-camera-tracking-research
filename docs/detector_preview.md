# Two-camera detector preview

Run from the repository root in the existing Python environment. This executes YOLO
on the selected development frames and writes synchronized C1/C3 panels.

```powershell
python scripts/detect_wildtrack_pair.py `
  --camera-a C1 --camera-b C3 `
  --manifest data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv `
  --split development --frames 40 `
  --model yolo11n.pt --imgsz 1280 --conf 0.25 --iou 0.70 `
  --save-video --video-fps 2 `
  --output results/industrial_mtmct/detector_preview_C1_C3
```

Open `results/industrial_mtmct/detector_preview_C1_C3/detection_pair.mp4`.
The 40 synchronized timestamps produce 20 seconds of playback at 2 FPS.
Playback FPS is independent of inference throughput.

Green boxes are predictions matched to GT by the existing one-to-one IoU matcher.
Orange boxes are unmatched predictions. They can include real people outside the
annotated area or boxes with insufficient overlap. Magenta boxes are unmatched GT
boxes labelled with the annotation person ID. The default matching threshold is
IoU >= 0.5. A missed GT box can reflect localization or occlusion as well as absence
of a prediction. These are image-space diagnostics.

The preview uses raw detector outputs before tracking. GT is used only for
diagnostics after inference. The CSV outputs and crops remain available for later
tracking. The video includes both cameras even if either has zero detections.
It is published after the selected images have been processed successfully.

Compare future detector changes on these same frames, model input size and IoU
matching threshold. Record the saved config.json and per-camera detection_summary.csv
alongside the video. A preview alone does not establish improved detection quality.
