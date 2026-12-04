"""Fusion metrics of Chapter 7 (FRR, SCS, PC, CMP), computed from the saved results.

The notebook writes its detections, gate decisions and ground-truth matches to
results/. This script reads those files and prints, for each camera, the four
fusion metrics of the gate-metrics table in the chapter, together with the
checks the text around that table relies on:

  FRR  Fusion Retention Rate: share of LiDAR detections the gate keeps
  SCS  Semantic Consistency Score: among detections whose projected centre lies
       inside a camera box of a mapped class, the share where one of those boxes
       has the same class
  PC   Projection Coverage: share of detections whose projected centre lies in
       front of the camera and inside the image
  CMP  Cross-Modal Precision: share of kept detections whose projected 3D box
       (the 2D box around its eight projected corners, clipped to the image)
       overlaps the confirming camera box with IoU >= 0.5, and the median IoU

All numbers use the LiDAR detections with a score of at least 0.5, the same
operating point as the counts in the notebook. The script needs only NumPy and
runs on a CPU in a few seconds.

    python fusion_metrics.py              # reads ./results
    python fusion_metrics.py path/to/results
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCORE_THR = 0.5
COCO2KITTI = {2: 'Car', 5: 'Car', 7: 'Car', 0: 'Pedestrian', 1: 'Cyclist', 3: 'Cyclist'}
BANDS = ((0, 20), (20, 40), (40, 1000))
CAMERAS = ('yolov8n', 'yolov8s')

# The pickles hold only NumPy arrays and plain Python containers. Loading is
# restricted to those types, so a changed file cannot run code on load.
_ALLOWED = {
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer'),
    ('collections', 'OrderedDict'), ('builtins', 'tuple'), ('builtins', 'list'),
    ('builtins', 'dict'), ('builtins', 'set'), ('builtins', 'frozenset'),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refusing to load {module}.{name}')


def load(path):
    with open(path, 'rb') as f:
        return _SafeUnpickler(f).load()


def names(det):
    return np.asarray(det['name']).astype(str)


def iou_2d(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-9)


def project_centres(det, P2):
    """Image position and depth of each 3D box centre, as in the gate of the notebook."""
    loc, dims = det['location'], det['dimensions']
    c = np.stack([loc[:, 0], loc[:, 1] - dims[:, 1] / 2, loc[:, 2], np.ones(len(loc))], 1) @ P2.T
    return c[:, 0] / c[:, 2], c[:, 1] / c[:, 2], c[:, 2]


def band_of(z):
    for lo, hi in BANDS:
        if lo <= z < hi:
            return f'{lo}-{hi} m' if hi < 1000 else f'>= {lo} m'
    return 'other'


def main(res_dir):
    res = Path(res_dir)
    vi = load(res / 'val_infos.pkl')
    infos, val_ids = vi['val_infos'], vi['val_ids']
    lidar = load(res / 'lidar_only.pkl')['dets']
    cam_dets = load(res / 'camera.pkl')['dets']
    saved_flags = load(res / 'gates.pkl')['flags']
    status = load(res / 'counts.pkl')['status_lidar']  # 'tp', 'fp', 'ignored' or 'low' per LiDAR box

    report = {}
    for cam in CAMERAS:
        n = kept = no_box = other = in_image = 0
        flag_mismatches = 0
        ious, low, outside = [], [], []
        band_all, band_kept = Counter(), Counter()
        car_by_overlap = Counter()
        for i in val_ids:
            d, info = lidar[i], infos[i]
            P2 = info['calib']['P2'].astype(np.float64)
            H, W = info['image']['image_shape'][:2]
            u, v, depth = project_centres(d, P2)
            dn = names(d)
            boxes = cam_dets[cam][i]

            any_in = np.zeros(len(u), bool)
            same = np.zeros(len(u), bool)
            for x1, y1, x2, y2, conf, cls in boxes:
                k = COCO2KITTI.get(int(cls))
                if k is None:
                    continue
                inside = (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
                any_in |= inside
                same |= inside & (dn == k)
            f_any, f_same = saved_flags[cam][i]
            flag_mismatches += int((np.asarray(f_any) != any_in).sum() + (np.asarray(f_same) != same).sum())

            for j in np.where(d['score'] >= SCORE_THR)[0]:
                n += 1
                z = float(d['location'][j, 2])
                band_all[band_of(z)] += 1
                if depth[j] > 0 and 0 <= u[j] < W and 0 <= v[j] < H:
                    in_image += 1
                else:
                    side = 'left of the image' if u[j] < 0 else ('right of the image' if u[j] >= W else 'above or below it')
                    outside.append(dict(frame=int(i), cls=str(dn[j]), status=str(status[i][j]), z_m=round(z, 2),
                                        u_px=round(float(u[j]), 1), side=side))
                if not same[j]:
                    if any_in[j]:
                        other += 1
                    else:
                        no_box += 1
                    continue
                kept += 1
                band_kept[band_of(z)] += 1
                own = d['bbox'][j]
                confirming = [r for r in boxes if COCO2KITTI.get(int(r[5])) == dn[j]
                              and r[0] <= u[j] <= r[2] and r[1] <= v[j] <= r[3]]
                best = max(confirming, key=lambda r: iou_2d(own, r[:4]))
                best_iou = iou_2d(own, best[:4])
                ious.append(best_iou)
                if dn[j] == 'Car':
                    car_by_overlap[('high' if best_iou >= 0.5 else 'low', str(status[i][j]))] += 1
                if best_iou < 0.5:
                    neighbours = [k for k in range(len(dn)) if k != j and d['score'][k] >= SCORE_THR
                                  and iou_2d(d['bbox'][k], best[:4]) >= 0.5]
                    low.append(dict(
                        frame=int(i), cls=str(dn[j]), status=str(status[i][j]), z_m=round(z, 1), iou=round(float(best_iou), 2),
                        width_ratio=round(float((own[2] - own[0]) / max(best[2] - best[0], 1e-6)), 2),
                        height_ratio=round(float((own[3] - own[1]) / max(best[3] - best[1], 1e-6)), 2),
                        at_border=bool(own[0] <= 1 or own[2] >= W - 1 or own[1] <= 1 or own[3] >= H - 1),
                        camera_box_fits_other_lidar_box=bool(neighbours)))
        ious = np.array(ious)
        report[cam] = dict(
            boxes=n, kept=kept, FRR=kept / n, SCS=kept / (kept + other), PC=in_image / n,
            CMP=float((ious >= 0.5).mean()), CMP_median_iou=float(np.median(ious)),
            rejected_no_camera_box=no_box, rejected_other_class=other,
            kept_by_range={b: f'{band_kept[b]}/{band_all[b]}' for b in map(band_of, (lo for lo, hi in BANDS))},
            car_confirmations_by_overlap={f'{o} overlap': {s: car_by_overlap[(o, s)] for s in ('tp', 'fp', 'ignored')}
                                          for o in ('high', 'low')},
            low_overlap_confirmations=low, centre_outside_image=outside,
            gate_flags_match_notebook=(flag_mismatches == 0))

    print(f'Fusion metrics on the LiDAR detections with score >= {SCORE_THR} in {len(val_ids)} frames\n')
    print(f"{'camera':<9}{'boxes':>6}{'FRR':>12}{'SCS':>7}{'PC':>7}{'CMP':>14}{'no camera box':>15}{'other class':>13}")
    for cam, r in report.items():
        print(f"{cam:<9}{r['boxes']:>6}{r['FRR']:>7.0%} ({r['kept']}){r['SCS']:>7.0%}{r['PC']:>7.0%}"
              f"{r['CMP']:>7.0%} ({r['CMP_median_iou']:.2f}){r['rejected_no_camera_box']:>15}{r['rejected_other_class']:>13}")
    for cam, r in report.items():
        print(f'\n{cam}')
        print('  kept by range (kept/checked):', r['kept_by_range'])
        print('  car confirmations by overlap with the camera box:', r['car_confirmations_by_overlap'])
        print('  confirmations with IoU < 0.5:')
        for row in r['low_overlap_confirmations']:
            print('   ', row)
        print('  detections whose centre falls outside the image:')
        for row in r['centre_outside_image']:
            print('   ', row)
        print('  gate decisions match the notebook:', r['gate_flags_match_notebook'])
    out = res / 'fusion_metrics.json'
    with open(out, 'w') as f:
        json.dump(report, f, indent=1)
    print(f'\nwritten: {out}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results')
