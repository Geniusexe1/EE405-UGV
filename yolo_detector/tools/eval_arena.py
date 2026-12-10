#!/usr/bin/env python3
"""Score a cube model on the real robot-camera frames in ~/datasets/ee405_cubes/eval_arena.

    python3 eval_arena.py <model.pt> [--conf 0.25] [--show]

TRUTH below was written by looking at each frame (2026-12-10): the fully visible cubes per frame, by colour.
Cubes cut off by the image edge are neither required nor counted as false alarms.
Reports: cubes found with the right YOLO class (before the HSV colour override), mean confidence of those,
wrong-class hits, false alarms (button, gripper, background), and how many pass the robot's keypoint/PnP check.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

# index in sorted file order -> list of fully visible cubes; 'edge' = a cube cut by the border is also there
TRUTH = {0: ['blue'], 1: ['edge'], 2: [], 3: [], 4: ['red'], 5: ['red'], 6: ['blue'], 7: ['edge'], 8: [], 9: [],
         10: ['red'], 11: ['red'], 12: ['red', 'blue'], 13: ['edge'], 14: ['red', 'blue'], 15: ['edge'],
         16: ['blue'], 17: [], 18: ['edge'], 19: [], 20: [], 21: [], 22: ['red'], 23: [], 24: ['red'], 25: ['edge']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--dir', default=os.path.expanduser('~/datasets/ee405_cubes/eval_arena'))
    ap.add_argument('--show', action='store_true')
    a = ap.parse_args()
    from ultralytics import YOLO
    sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/yolo_detector'))
    m = YOLO(a.model)
    files = sorted(glob.glob(os.path.join(a.dir, '*.jpg')))
    want = found = wrong = false_alarm = pnp_ok = 0
    confs = []
    K = np.array([[364.903, 0., 319.560], [0., 365.013, 180.165], [0., 0., 1.]])
    s = 0.015
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
    for i, f in enumerate(files):
        img = cv2.imread(f)
        h, w = img.shape[:2]
        r = m(img, verbose=False, conf=a.conf)[0]
        dets = []
        if r.boxes is not None and len(r.boxes):
            for b, c, p, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                  r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy()):
                cut = b[0] < 4 or b[1] < 4 or b[2] > w - 5 or b[3] > h - 5
                ok = False
                if len(k) == 4 and (k > 0).all():
                    ip = k[[0, 2, 1, 3]].astype(np.float32)
                    good, rv, tv = cv2.solvePnP(obj, ip, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
                    if good:
                        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                        ok = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - ip, axis=1))) < 4.0
                dets.append({'color': r.names[int(c)].split('_')[0].lower(), 'conf': float(p), 'cut': cut, 'pnp': ok})
        truth = [t for t in TRUTH.get(i, []) if t != 'edge']
        has_edge = 'edge' in TRUTH.get(i, [])
        full = [d for d in dets if not d['cut']]
        line = []
        left = list(full)
        for t in truth:
            want += 1
            hit = next((d for d in sorted(left, key=lambda d: -d['conf']) if d['color'] == t), None)
            if hit:
                found += 1
                confs.append(hit['conf'])
                pnp_ok += hit['pnp']
                left.remove(hit)
                line.append(f'{t} {hit["conf"]:.2f}{"" if hit["pnp"] else " (bad keypoints)"}')
            else:
                line.append(f'{t} MISSED')
        for d in left:                       # extra full detections: wrong class of a real cube, or a false alarm
            if len(truth) > 0 and len(full) - len(left) < len(truth):
                wrong += 1
                line.append(f'wrong class {d["color"]} {d["conf"]:.2f}')
            else:
                false_alarm += 1
                line.append(f'FALSE {d["color"]} {d["conf"]:.2f}')
        if not has_edge:
            false_alarm += sum(1 for d in dets if d['cut'])
        if a.show:
            print(f'{i:2d} {os.path.basename(f)[-10:-4]}: ' + (', '.join(line) or '-'))
    print(f'{os.path.basename(a.model)}: found {found}/{want} cubes with the right class '
          f'(mean conf {np.mean(confs) if confs else 0:.2f}, min {min(confs) if confs else 0:.2f}), '
          f'{pnp_ok}/{found} with usable keypoints, {wrong} wrong-class, {false_alarm} false alarms')


if __name__ == '__main__':
    main()
