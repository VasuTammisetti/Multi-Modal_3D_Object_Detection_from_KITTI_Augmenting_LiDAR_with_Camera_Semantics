# Results of the thesis run

These are the files the notebook saved in the thesis run (cells 6 to 14), as packed and downloaded by cell 15, together with the frame split and the output of `fusion_metrics.py`. Frame numbers are indices of the KITTI object detection training set.

| File | Content |
|---|---|
| `val_frames.txt` | The 43 test frames (KITTI validation split) |
| `train_frames.txt` | The 58 training-split frames, used only for the camera training check |
| `ap_results.json` | KITTI AP (easy, moderate, hard) for 3D, BEV and 2D boxes per class, for LiDAR only and the four gate settings |
| `lidar_only/`, `yolov8n_hard/`, `yolov8n_soft/`, `yolov8s_hard/`, `yolov8s_soft/` | The `eval_results.txt` of each setting, as written by the PointPillars evaluation code |
| `counts.json` | Ground truth, true positives and false positives per class at a score of at least 0.5, the gate behaviour per camera, and the median times per frame |
| `per_frame.csv` | Per frame and camera, the correct and false LiDAR detections that the gate keeps and removes |
| `fusion_metrics.json` | Output of `fusion_metrics.py`: FRR, SCS, PC and CMP per camera, and the checks behind them |
| `lidar_only.pkl` | PointPillars detections per frame (KITTI format) and inference times |
| `camera.pkl` | YOLOv8n and YOLOv8s boxes per frame (x1, y1, x2, y2, confidence, COCO class) and inference times |
| `gates.pkl` | Gate decisions per frame and camera, and the gated detection sets |
| `counts.pkl` | Ground-truth match status of every LiDAR detection, and the ground-truth objects found per class and distance |
| `val_infos.pkl` | KITTI labels, calibration and image sizes of the 43 test frames, as prepared by the PointPillars preprocessing. KITTI data, under CC BY-NC-SA 3.0 |

The pickles hold only NumPy arrays and plain Python containers. `fusion_metrics.py` loads them with a restricted unpickler that refuses anything else.

The camera training check (cells 16 to 20) ran after cell 15 had packed these files, so its results are not in this folder. They are printed in the notebook, in the output of cell 19.
