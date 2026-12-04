# Multi-Modal 3D Object Detection from KITTI: Augmenting LiDAR with Camera Semantics

This repository holds the code and results of Chapter 7 of my PhD thesis, *Meta Learning for Real-Time Perception in ADAS: Few-Shot Object Detection and Domain Adaptation for Autonomous Driving* (University of Granada, 2026).

PointPillars finds 3D objects in the LiDAR scan and YOLOv8 finds 2D objects in the camera image. A late-fusion gate then projects the centre of each 3D box into the image and keeps the box only if a camera box of the matching class contains that point. The notebook runs the whole study on Google Colab with one T4 GPU and scores it against the KITTI labels.

## Contents

| Path | What it is |
|---|---|
| [`Multi‑Modal_3D_Object_Detection_from_KITTI_Augmenting_LiDAR_with_Camera_Semantics.ipynb`](Multi%E2%80%91Modal_3D_Object_Detection_from_KITTI_Augmenting_LiDAR_with_Camera_Semantics.ipynb) | The notebook behind every result in the chapter, saved with the outputs of the thesis run ([open in Colab](https://colab.research.google.com/github/VasuTammisetti/Multi-Modal_3D_Object_Detection_from_KITTI_Augmenting_LiDAR_with_Camera_Semantics/blob/main/Multi%E2%80%91Modal_3D_Object_Detection_from_KITTI_Augmenting_LiDAR_with_Camera_Semantics.ipynb)) |
| [`fusion_metrics.py`](fusion_metrics.py) | Computes the four fusion metrics (FRR, SCS, PC, CMP) from the saved results. Needs only NumPy and runs on a CPU |
| [`results/`](results) | What the notebook saved: detections, gate decisions, ground-truth matches, KITTI AP, the frame split and the output of `fusion_metrics.py` ([file list](results/README.md)) |
| [`figures/`](figures) | Four of the 86 per-frame figures the notebook draws |

## Setup

- **Data.** Frames 000000 to 000100 of the KITTI object detection training set (images, LiDAR scans and calibration), packed as `sensorfusion.zip` on [Zenodo](https://zenodo.org/records/19111017). The notebook downloads the KITTI labels itself (cell 2).
- **Split.** KITTI's labelled training set is split in the usual way into 3,712 training and 3,769 validation frames. 43 of the 101 frames are in the validation split and are the test frames ([`results/val_frames.txt`](results/val_frames.txt)). The other 58 ([`results/train_frames.txt`](results/train_frames.txt)) are used only for the camera training check below. The test frames hold 91 cars, 22 pedestrians and 4 cyclists that count for scoring.
- **LiDAR branch.** PointPillars in the PyTorch implementation [zhulf0804/PointPillars](https://github.com/zhulf0804/PointPillars) (commit `620e6b0`), with its released KITTI checkpoint `pretrained/epoch_160.pth` and no further training. The checkpoint was trained on the 3,712 training frames, so it has never seen the test frames.
- **Camera branch.** YOLOv8n and YOLOv8s with their COCO weights, used as released. COCO car, bus and truck count as Car, person as Pedestrian, and bicycle and motorcycle as Cyclist.
- **Gate.** The centre of each 3D box is projected into the image with the KITTI calibration (P2 · R0_rect · Tr_velo_to_cam). The hard gate keeps a box only if a camera box of the same class contains that point. The soft gate keeps every box but halves the score of the unconfirmed ones. The factor 0.5 was fixed before any result was seen.
- **Scoring.** KITTI average precision for 3D, BEV and 2D boxes with the evaluation code of the PointPillars implementation (IoU 0.7 for cars, 0.5 for pedestrians and cyclists). Counts, precision and recall at a detection score of 0.5, with KITTI's ignore rules for DontCare regions, objects beyond the hard level, and the neighbouring classes Van and Person_sitting.

## Results on the 43 test frames

Fusion metrics on the 141 LiDAR detections with a score of at least 0.5 (`python fusion_metrics.py results`):

| Camera | FRR (kept) | SCS | PC | CMP (median IoU) | Rejected: no camera box | Rejected: other class |
|---|---|---|---|---|---|---|
| YOLOv8n | 80% (113) | 97% | 96% | 89% (0.80) | 25 | 3 |
| YOLOv8s | 85% (120) | 97% | 96% | 88% (0.79) | 17 | 4 |

FRR is the share of LiDAR detections the gate keeps. SCS is how often the two detectors agree on the class when a camera box of a mapped class covers the projected centre. PC is the share of detections whose centre projects into the image, so that the gate can check them at all. CMP is the share of kept detections whose projected 3D box overlaps the confirming camera box with an IoU of at least 0.5.

Accuracy against the KITTI labels (moderate 3D AP, and true and false positives, precision and recall at a score of at least 0.5):

| Configuration | Car AP | Car TP/FP | Car P | Car R | Ped. AP | Ped. TP/FP | Ped. P | Ped. R | Cyclist TP |
|---|---|---|---|---|---|---|---|---|---|
| LiDAR only | 73.0 | 68/33 | 0.67 | 0.75 | 29.6 | 15/8 | 0.65 | 0.68 | 3 |
| YOLOv8n gate | 73.7 | 67/25 | 0.73 | 0.74 | 24.3 | 10/2 | 0.83 | 0.45 | 1 |
| YOLOv8s gate | 73.5 | 68/27 | 0.72 | 0.75 | 24.6 | 13/2 | 0.87 | 0.59 | 0 |

- For cars the gate removes 8 (YOLOv8n) or 6 (YOLOv8s) false detections and at most one correct one, so precision rises while recall stays the same.
- For pedestrians it trades recall for precision. Whatever the camera misses, the gate removes, and the larger camera model, which misses fewer pedestrians, loses fewer correct detections.
- The soft gate keeps pedestrian AP close to the LiDAR-only value (28.5 with YOLOv8n, 30.8 with YOLOv8s) and leaves car AP unchanged.
- Cyclists show the limit of the class mapping. COCO describes a cyclist as a person and a bicycle, KITTI as one object, and YOLOv8s confirms none of the three cyclists that PointPillars finds.

Median time per frame on the T4: PointPillars 40.8 ms, YOLOv8n 7.8 ms, YOLOv8s 9.2 ms, gate 0.1 ms.

![KITTI frame 000001 with YOLOv8s](figures/yolov8s_000001.png)

Frame 000001 with YOLOv8s. The LiDAR detector reports two cars that do not exist, one beside the tram tracks on the left at about 39 m and one at the guardrail on the right at about 28 m. No camera box covers either, and the gate removes both. Green: ground truth. Blue: LiDAR boxes the camera confirms. Red, dashed: LiDAR boxes the gate removes. Orange: camera boxes.

![KITTI frame 000015 with YOLOv8n](figures/yolov8n_000015.png)
![KITTI frame 000015 with YOLOv8s](figures/yolov8s_000015.png)

Frame 000015 with YOLOv8n (first) and YOLOv8s (second). Both remove two false pedestrian detections, at the café sign and at the shop front on the right. With YOLOv8n, the gate also removes two real pedestrians at about 24 m, because the smaller camera model did not detect them. YOLOv8s detects them, and they are kept.

![KITTI frame 000076 with YOLOv8s](figures/yolov8s_000076.png)

Frame 000076 with YOLOv8s, a pedestrian street. Most pedestrians are confirmed, but the gate removes two real pedestrians for which the camera reported no person, and the cyclist on the left, whose projected 3D centre falls inside the rider's person box rather than the bicycle box. It also removes one false pedestrian detection.

## Camera training check

The chapter asks whether meta-learning could help the camera branch find more of the scarce classes, and whether that gain would carry through the gate into the 3D output. Cells 16 to 20 run a first check on the 58 training-split frames. Starting from the COCO-trained YOLOv8s with a new three-class output layer, the camera is trained in two ways at equal training budget, with seeds 0, 1 and 2: standard Ultralytics fine-tuning, and a first-order MAML stage (inner loop on the detection head only, as in ANIL) followed by the same fine-tuning.

The two methods gave the same result within the spread between seeds. Averaged over the seeds, moderate 3D AP through the soft gate was 74.1 (standard) and 73.8 (MAML) for cars, and 26.2 and 25.9 for pedestrians. On their own, both trained cameras found fewer of the test pedestrians than the COCO model (21% and 14%, against 64%). The check has a known weakness: only the Car output inherited COCO's weights, so Pedestrian and Cyclist had to be learned almost from scratch from a few examples. The question therefore stays open, and the chapter describes what a proper test would need.

## Running it

1. Open the notebook in Google Colab with a T4 GPU.
2. Download `sensorfusion.zip` from [Zenodo](https://zenodo.org/records/19111017) and upload it to `/content`.
3. Run the cells in order. Cell 15 downloads `ch7_data.zip` (the files in `results/`) and `ch7_figures.zip` (the 86 figures). The camera training check (cells 16 to 20) is the slow part and took about 37 minutes for the three seeds.
4. To recompute the fusion metrics from the saved results on any machine: `python fusion_metrics.py results`.

Cell 4 clones PointPillars at commit `620e6b0` and makes three small source edits before building its two CUDA extensions (an unused header include removed, two assertion macros renamed), so that they compile with current PyTorch. The edits do not change the computation. Cell 8 installs the newest Ultralytics release, while the thesis run used 8.4.225. Install that version to repeat the run exactly.

Recorded environment: Google Colab, Tesla T4, Python 3.13.16, PyTorch 2.14.1 with CUDA 13.0, Ultralytics 8.4.225.

## Limits

The 43 test frames are consecutive and few. The pedestrian and cyclist results rest on 22 and 4 objects, so they show how the gate behaves rather than how well it would do on the full validation split.

## Licence

The code in this repository is under the MIT licence (see [LICENSE](LICENSE)). The KITTI data, the Zenodo archive and the files derived from KITTI (`results/val_infos.pkl` holds the labels and calibration of the 43 test frames) are under the KITTI licence, Creative Commons Attribution-NonCommercial-ShareAlike 3.0. Please cite Geiger, Lenz and Urtasun, *Are we ready for autonomous driving? The KITTI vision benchmark suite* (CVPR 2012), when you use them. PointPillars and Ultralytics come with their own licences.

## Acknowledgements

This work is part of my PhD at the University of Granada, done in collaboration with Infineon Technologies AG. Thanks to the authors of the KITTI benchmark, the PyTorch PointPillars implementation and Ultralytics YOLOv8.
