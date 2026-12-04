#!/usr/bin/env python3
"""Offline benchmark of the vlm_detector Gemini call (no ROS needed).

  PYTHONPATH=~/ros2_ws/src/demo_mission python3 vlm_bench.py --models gemini-3.5-flash gemini-3.5-flash-lite \
      --thinking minimal --reps 2 img1.jpg img2.jpg ...
  python3 vlm_bench.py --synthetic OUT_DIR   # writes synthetic arena-like scenes + gt.json, then benchmarks them

For an image X.jpg a ground-truth file X.gt.json ([{"label": "pic_apple"|"hole"|"button", "box_2d": [...]}])
is used if present: prints label hits and IoU. Never prints the API key.
"""
import argparse
import glob
import json
import os
import statistics
import sys

import cv2
import numpy as np

from demo_mission.vlm_detector import gemini_detect, to_label


def iou(a, b):
    y0, x0 = max(a[0], b[0]), max(a[1], b[1])
    y1, x1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def make_synthetic(out_dir, sources):
    """640x360 'floor' scenes: one picture card (from a source photo), a dark hole, a round button,
    a few R/G/B cubes. Writes scene_N.jpg + scene_N.gt.json, returns the image paths."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    for n, (src, name) in enumerate(sources):
        W, H = 640, 360
        img = np.full((H, W, 3), (165, 170, 175), np.uint8)
        img = (img + rng.normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
        gt = []
        pic = cv2.imread(src)
        ph = 120
        pw = int(pic.shape[1] * ph / pic.shape[0])
        pw = min(pw, 200)
        pic = cv2.resize(pic, (pw, ph))
        px, py = int(rng.integers(20, W - pw - 20)), int(rng.integers(15, 60))
        cv2.rectangle(img, (px - 6, py - 6), (px + pw + 6, py + ph + 6), (250, 250, 250), -1)
        img[py:py + ph, px:px + pw] = pic
        gt.append({'label': f'pic_{name}', 'box_2d': [(py - 6) / H * 1000, (px - 6) / W * 1000,
                                                       (py + ph + 6) / H * 1000, (px + pw + 6) / W * 1000]})
        # hole: dark ellipse with a rim, somewhere left/right of the picture in the lower half
        hx, hy = int(rng.integers(80, 250)), int(rng.integers(230, 310))
        cv2.ellipse(img, (hx, hy), (45, 22), 0, 0, 360, (90, 90, 90), -1)
        cv2.ellipse(img, (hx, hy), (38, 17), 0, 0, 360, (15, 15, 15), -1)
        gt.append({'label': 'hole', 'box_2d': [(hy - 22) / H * 1000, (hx - 45) / W * 1000,
                                               (hy + 22) / H * 1000, (hx + 45) / W * 1000]})
        # button: grey base + red cap
        bx, by = int(rng.integers(400, 580)), int(rng.integers(230, 310))
        cv2.rectangle(img, (bx - 28, by - 22), (bx + 28, by + 22), (60, 60, 60), -1)
        cv2.ellipse(img, (bx, by), (18, 12), 0, 0, 360, (30, 30, 210), -1)
        cv2.ellipse(img, (bx - 5, by - 4), (6, 3), 0, 0, 360, (140, 140, 255), -1)
        gt.append({'label': 'button', 'box_2d': [(by - 22) / H * 1000, (bx - 28) / W * 1000,
                                                 (by + 22) / H * 1000, (bx + 28) / W * 1000]})
        for col in [(200, 40, 30), (40, 160, 40), (30, 30, 200)]:  # B, G, R cubes (BGR)
            cx, cy = int(rng.integers(260, 380)), int(rng.integers(220, 330))
            cv2.rectangle(img, (cx - 12, cy - 12), (cx + 12, cy + 12), col, -1)
        p = os.path.join(out_dir, f'scene_{n}_{name}.jpg')
        cv2.imwrite(p, img)
        json.dump(gt, open(p[:-4] + '.gt.json', 'w'))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='*')
    ap.add_argument('--models', nargs='+', default=['gemini-3.5-flash', 'gemini-3.5-flash-lite'])
    ap.add_argument('--thinking', default='minimal')
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--synthetic', default='')
    ap.add_argument('--sources', nargs='*', default=[], help='photo.jpg:name pairs for --synthetic')
    a = ap.parse_args()
    key = os.environ.get('API_KEY', '')
    if not key:
        sys.exit('API_KEY not set')
    imgs = list(a.images)
    if a.synthetic:
        imgs += make_synthetic(a.synthetic, [s.rsplit(':', 1) for s in a.sources])
    imgs = [p for i in imgs for p in sorted(glob.glob(i))]
    for model in a.models:
        lat, hits, total, ious = [], 0, 0, []
        for p in imgs:
            jpg = open(p, 'rb').read()
            if not p.lower().endswith(('.jpg', '.jpeg')):
                jpg = cv2.imencode('.jpg', cv2.imread(p))[1].tobytes()
            gtp = p.rsplit('.', 1)[0] + '.gt.json'
            gt = json.load(open(gtp)) if os.path.exists(gtp) else None
            for _ in range(a.reps):
                try:
                    dets, raw, dt = gemini_detect(jpg, model, key, thinking=a.thinking or None)
                except RuntimeError as e:
                    print(f'{model:28s} {os.path.basename(p):28s} ERROR {e}')
                    continue
                lat.append(dt)
                got = [(to_label(d), [round(b) for b in d['box_2d']], round(d['confidence'], 2)) for d in dets]
                line = f'{model:28s} {os.path.basename(p):28s} {dt:5.2f}s {got}'
                if gt:
                    for g in gt:
                        total += 1
                        cand = [d for d in dets if to_label(d) == g['label']
                                or (g['label'].startswith('pic_') and d['label'] == 'picture')]
                        if any(to_label(d) == g['label'] for d in cand):
                            hits += 1
                        if cand:
                            ious.append(max(iou(d['box_2d'], g['box_2d']) for d in cand))
                        else:
                            ious.append(0.0)
                print(line, flush=True)
        if lat:
            s = f'== {model}: n={len(lat)} latency median {statistics.median(lat):.2f}s max {max(lat):.2f}s'
            if total:
                s += f' | label acc {hits}/{total} | mean IoU {statistics.mean(ious):.2f}'
            print(s, flush=True)


if __name__ == '__main__':
    main()
