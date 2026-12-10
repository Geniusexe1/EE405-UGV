#!/usr/bin/env python3
"""Synthetic training images for the cube detector, in the ROBOT'S view of the ARENA.

    python3 make_synthetic_arena.py <out_dir> [--n 1500] [--seed 0] [--preview 12]

Why: best.pt was trained on phone video of a grey floor. On the white arena desks through the arm camera
it finds about half the cubes, mixes colours up and calls the red button a cube (tools/eval_arena.py).

How: real robot-camera frames of the arena (~/datasets/ee405_cubes/eval_arena, from ~/vlm_debug/frames) are
the backgrounds, with the real cubes painted out. 3 cm cubes are then drawn on the desk plane with the real
camera geometry (demo_mission.arm: arm pose of the 'wide' / 'near' scan looks, camera intrinsics), in the
colours measured from real arena cubes, with shading per face, a soft shadow, stacks of 2 and 3, blur, noise,
dim / warm lighting. Labels are exact: box + the 4 top-face corners in the order the robot code expects
(left, right, top, bottom = leftmost corner first, then clockwise on screen; classes 0 Blue, 1 Green, 2 Red).
The button and the gripper stay in the backgrounds unlabelled, and unlabelled coloured non-cube shapes are
added, so the model learns that "something red" is not a cube.

Output: <out>/images/{train,val}/*.jpg, <out>/labels/{train,val}/*.txt, <out>/preview.jpg
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/demo_mission'))
from demo_mission import arm  # noqa: E402

W, H = arm.CAM_W, arm.CAM_H
CS = 0.03
DESK_Z = 0.165
CLASSES = {'blue': 0, 'green': 1, 'red': 2}          # = best.pt names
# BGR of the lit (top) face, measured on real arena frames (red, blue); green from the phone set scaled the same way
BASE = {'red': (28, 54, 140), 'blue': (160, 118, 58), 'green': (78, 128, 44)}
KINV = np.linalg.inv(arm.CAM_K)
POSES = {'wide': [500, 765, 15, 220, 500], 'near': [500, 400, 300, 80, 500], 'far': [500, 360, 355, 90, 500],
         'near_left': [667, 400, 300, 80, 500], 'near_right': [333, 400, 300, 80, 500]}
# eval_arena frames by look (index in sorted order), see tools/eval_arena.py
BG_WIDE = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 22]
BG_NEAR = [1, 3, 5, 7, 9, 11, 13, 15, 18, 21, 24, 25]
BG_HIGH = [17, 20, 23]


def paint_out_cubes(img, wide):
    """Remove the real cubes from a background frame (the button and gripper stay)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    Hh, S, V = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    sat = (S > 95) & (V > 45)
    mask = np.zeros(img.shape[:2], np.uint8)
    for hue, max_area in ((((Hh <= 20) | (Hh >= 160)), 7500 if wide else 26000), ((Hh >= 95) & (Hh < 140), 10 ** 9),
                          ((Hh > 35) & (Hh < 95), 0)):
        n, lab, st, _ = cv2.connectedComponentsWithStats((hue & sat).astype(np.uint8))
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if a < 150 or a > max_area:
                continue
            if wide and y + h < 150:                     # above the desk: the picture on the wall
                continue
            mask[lab == j] = 255
    if not mask.any():
        return img
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    out = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)
    blur = cv2.GaussianBlur(out, (0, 0), 6)              # the desk is smooth: hide the inpainting texture
    m3 = cv2.GaussianBlur(mask, (0, 0), 4)[..., None] / 255.0
    return (out * (1 - m3) + blur * m3).astype(np.uint8)


def order(q):
    """Team convention (tools/autolabel.py): leftmost corner first, then clockwise on screen -> [left, right, top, bottom]."""
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(q[:, 0].argmin()), axis=0)
    return [q[0], q[2], q[1], q[3]]


class Scene:
    def __init__(self, bg, C, rng, ss=3):
        self.rng, self.C, self.ss = rng, C, ss
        self.Ci = np.linalg.inv(C)
        self.img = cv2.resize(bg, (W * ss, H * ss), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        self.occ = np.zeros((H * ss, W * ss), np.int32)      # id of the cube drawn at each pixel
        self.cubes = []

    def proj(self, p):
        pc = self.Ci @ np.append(np.asarray(p, float), 1.0)
        if pc[2] <= 0.04:
            return None
        uv = (arm.CAM_K @ pc[:3])[:2] / pc[2]
        return uv

    def corners(self, x, y, z0, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        base = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
                ((-CS / 2, -CS / 2), (CS / 2, -CS / 2), (CS / 2, CS / 2), (-CS / 2, CS / 2))]
        lo = [self.proj((bx, by, z0)) for bx, by in base]
        hi = [self.proj((bx, by, z0 + CS)) for bx, by in base]
        if any(p is None for p in lo + hi):
            return None
        return np.array(lo), np.array(hi), base

    def fits(self, lo, hi, margin=8):
        pts = np.vstack([lo, hi])
        return (pts[:, 0].min() > margin and pts[:, 0].max() < W - margin and
                pts[:, 1].min() > margin and pts[:, 1].max() < H - margin)

    def shadow(self, base, z0):
        rng, ss = self.rng, self.ss
        off = rng.normal(0, 0.006, 2)
        pts = [self.proj((bx + off[0], by + off[1], z0)) for bx, by in base]
        if any(p is None for p in pts):
            return
        m = np.zeros(self.occ.shape, np.float32)
        cv2.fillConvexPoly(m, (np.array(pts) * ss).astype(np.int32), 1.0)
        k = int(rng.uniform(6, 20) * ss) | 1
        m = cv2.GaussianBlur(cv2.dilate(m, np.ones((int(4 * ss), int(4 * ss)))), (k, k), 0)
        self.img *= (1 - rng.uniform(0.12, 0.4) * m)[..., None]

    def draw(self, color, x, y, level, yaw, gain):
        rng, ss = self.rng, self.ss
        z0 = DESK_Z + (level - 1) * CS
        cr = self.corners(x, y, z0, yaw)
        if cr is None:
            return False
        lo, hi, base = cr
        if not self.fits(lo, hi):
            return False
        if level == 1:
            self.shadow(base, z0)
        cam = self.C[:3, 3]
        col = np.array(BASE[color], np.float32) * gain
        col = col * rng.uniform(0.9, 1.1, 3)
        cid = len(self.cubes) + 1
        layer = np.zeros_like(self.img)
        alpha = np.zeros(self.occ.shape, np.float32)
        # side faces: draw the ones whose outward normal points at the camera, far ones first
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            mid = np.array([(base[i][0] + base[j][0]) / 2, (base[i][1] + base[j][1]) / 2, z0 + CS / 2])
            nrm = np.array([mid[0] - x, mid[1] - y, 0.0])
            if np.dot(nrm, cam - mid) > 0:
                faces.append((np.linalg.norm(cam - mid), np.array([lo[i], lo[j], hi[j], hi[i]]), rng.uniform(0.5, 0.86)))
        faces.sort(key=lambda f: -f[0])
        faces.append((0, hi, 1.0))                       # top face last (the camera is always above)
        for _, poly, shade in faces:
            p = (poly * ss).astype(np.int32)
            c = col * shade
            cv2.fillConvexPoly(layer, p, tuple(float(v) for v in c), lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(alpha, p, 1.0, lineType=cv2.LINE_AA)
        # a little texture / gradient so faces are not perfectly flat
        gy = np.linspace(rng.uniform(0.93, 1.0), rng.uniform(1.0, 1.08), self.occ.shape[0], dtype=np.float32)[:, None]
        layer *= gy[..., None]
        layer += rng.normal(0, 2.5, layer.shape).astype(np.float32) * alpha[..., None]
        if rng.random() < 0.5:                           # soft highlight on the top face
            hl = np.zeros(self.occ.shape, np.float32)
            c0 = (hi.mean(0) + rng.normal(0, 4, 2)) * ss
            cv2.circle(hl, tuple(int(v) for v in c0), int(rng.uniform(4, 12) * ss), 1.0, -1)
            hl = cv2.GaussianBlur(hl, (0, 0), 5 * ss) * alpha
            layer += hl[..., None] * rng.uniform(10, 40)
        a3 = alpha[..., None]
        self.img = self.img * (1 - a3) + layer * a3
        self.occ[alpha > 0.5] = cid
        self.cubes.append({'id': cid, 'color': color, 'lo': lo, 'hi': hi, 'px': int((alpha > 0.5).sum())})
        return True

    def distractor(self):
        """Unlabelled coloured shape that is NOT a cube (flat patch / disc / long bar)."""
        rng, ss = self.rng, self.ss
        col = np.array(BASE[rng.choice(list(BASE))], np.float32) * rng.uniform(0.6, 1.4)
        m = np.zeros(self.occ.shape, np.float32)
        cx, cy = rng.uniform(40, W - 40) * ss, rng.uniform(H * 0.35, H - 30) * ss
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.ellipse(m, (int(cx), int(cy)), (int(rng.uniform(25, 80) * ss), int(rng.uniform(20, 60) * ss)),
                        float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA)
        elif kind == 1:
            w_, h_ = rng.uniform(70, 160) * ss, rng.uniform(8, 18) * ss
            box = cv2.boxPoints(((cx, cy), (w_, h_), float(rng.uniform(0, 180))))
            cv2.fillConvexPoly(m, box.astype(np.int32), 1.0, cv2.LINE_AA)
        else:
            cv2.circle(m, (int(cx), int(cy)), int(rng.uniform(4, 9) * ss), 1.0, -1, cv2.LINE_AA)
        if (self.occ[m > 0.5] > 0).any():
            return
        self.img = self.img * (1 - m[..., None]) + col * m[..., None]
        self.occ[m > 0.5] = -1

    def finish(self):
        rng, ss = self.rng, self.ss
        img = cv2.resize(np.clip(self.img, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA)
        occ = self.occ[ss // 2::ss, ss // 2::ss]
        labels = []
        for c in self.cubes:
            vis = int((self.occ == c['id']).sum())
            if c['px'] == 0 or vis / c['px'] < 0.3:
                continue                                 # almost completely hidden under / behind another cube
            pts = np.vstack([c['lo'], c['hi']])
            x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
            kps = []
            for p in order(c['hi'].copy()):
                u, v = int(round(p[0])), int(round(p[1]))
                near = occ[max(0, v - 1):v + 2, max(0, u - 1):u + 2]
                kps.append((p[0], p[1], 2 if (near == c['id']).any() else 1))
            labels.append((CLASSES[c['color']], x0, y0, x1, y1, kps))
        # camera / lighting look
        f = img.astype(np.float32)
        f *= rng.uniform(0.62, 1.2)                                        # room brightness
        f *= np.array([rng.uniform(0.9, 1.08), 1.0, rng.uniform(0.92, 1.1)])  # white balance (cool .. warm)
        f = 255.0 * np.power(np.clip(f, 0, 255) / 255.0, rng.uniform(0.85, 1.2))
        if rng.random() < 0.7:
            f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.3))
        f += rng.normal(0, rng.uniform(1.5, 5.0), f.shape)
        img = np.clip(f, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
        return cv2.imdecode(enc, 1), labels


def desk_texture(blank_frames, rng):
    """A plain desk-top background for close-up views (no real frame exists for those camera poses)."""
    bg = blank_frames[rng.integers(len(blank_frames))].copy()
    if rng.random() < 0.5:
        bg = cv2.flip(bg, int(rng.integers(-1, 2)))
    return cv2.GaussianBlur(bg, (0, 0), rng.uniform(1.0, 3.0))


def make(rng, bgs, kind):
    if kind == 'wide':
        bg, pose = bgs['wide'][rng.integers(len(bgs['wide']))], 'wide'
        C = arm.fk(arm.pulses_to_q(POSES[pose]), 'cam')
    elif kind == 'near':
        bg, pose = bgs['near'][rng.integers(len(bgs['near']))], 'near'
        C = arm.fk(arm.pulses_to_q(POSES[pose]), 'cam')
    elif kind == 'high':
        return bgs['high'][rng.integers(len(bgs['high']))].copy(), []
    else:                                                # close-up / far / side looks over the plain desk
        bg = desk_texture(bgs['blank'], rng)
        q = None
        if rng.random() < 0.6:
            tgt = np.array([rng.uniform(0.2, 0.34), rng.uniform(-0.13, 0.13), DESK_Z + rng.choice([0.015, 0.045, 0.075])])
            q = arm.closeup_pose(tgt)
        if q is None:
            q = arm.pulses_to_q(POSES[rng.choice(['far', 'near_left', 'near_right', 'near'])])
        C = arm.fk(q, 'cam')
    sc = Scene(bg, C, rng)
    gain = rng.uniform(0.7, 1.35)
    n_groups = int(rng.choice([0, 1, 1, 2, 2, 3], p=[0.06, 0.3, 0.2, 0.2, 0.14, 0.1]))
    colours = list(rng.permutation(['red', 'green', 'blue']))
    spots, groups = [], []
    for _ in range(n_groups):
        if not colours:
            break
        for _try in range(40):
            # a spot the camera really sees: pick a pixel, follow its ray down to the desk top
            u, v = rng.uniform(45, W - 45), rng.uniform(45, H - 35)
            hit = arm.ray_floor_hit(C, KINV @ np.array([u, v, 1.0]), DESK_Z)
            if hit is None:
                continue
            x, y = float(hit[0]), float(hit[1])
            if kind == 'wide' and not (0.195 < x < 0.375 and abs(y) < 0.15):
                continue                                 # on the desk top only (the wide look also sees floor and wall)
            if not (0.10 < x < 0.50 and abs(y) < 0.30):
                continue
            if all(np.hypot(x - sx, y - sy) > 0.036 for sx, sy in spots):
                break
        else:
            continue
        levels = int(rng.choice([1, 2, 3], p=[0.62, 0.27, 0.11]))
        levels = min(levels, len(colours))
        stack = [(colours.pop(), x + rng.normal(0, 0.002) * lv, y + rng.normal(0, 0.002) * lv, lv + 1,
                  rng.uniform(-np.pi / 4, np.pi / 4)) for lv in range(levels)]
        spots.append((x, y))
        groups.append(stack)
    # painter's order: stacks far from the camera first, within a stack bottom first
    cam = C[:3, 3]
    groups.sort(key=lambda g: -np.hypot(g[0][1] - cam[0], g[0][2] - cam[1]))
    for g in groups:
        for color, x, y, lv, yaw in g:
            if not sc.draw(color, x, y, lv, yaw, gain):
                break                                    # does not fit in the image: leave the rest of the stack out
    for _ in range(int(rng.choice([0, 0, 1, 2]))):
        sc.distractor()
    return sc.finish()


def write(out, split, name, img, labels):
    cv2.imwrite(os.path.join(out, 'images', split, name + '.jpg'), img)
    with open(os.path.join(out, 'labels', split, name + '.txt'), 'w') as f:
        for cid, x0, y0, x1, y1, kps in labels:
            row = [cid, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
            for u, v, vis in kps:
                row += [min(max(u / W, 0), 1), min(max(v / H, 0), 1), vis]
            f.write(' '.join(str(v) if isinstance(v, (int, np.integer)) else f'{v:.6f}' for v in row) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--preview', type=int, default=12)
    ap.add_argument('--frames', default=os.path.expanduser('~/datasets/ee405_cubes/eval_arena'))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    files = sorted(glob.glob(os.path.join(a.frames, '*.jpg')))
    frames = [cv2.imread(f) for f in files]
    bgs = {'wide': [paint_out_cubes(frames[i], True) for i in BG_WIDE if i < len(frames)],
           'near': [paint_out_cubes(frames[i], False) for i in BG_NEAR if i < len(frames)],
           'high': [frames[i] for i in BG_HIGH if i < len(frames)]}
    bgs['blank'] = [paint_out_cubes(frames[i], False) for i in (3, 9, 21) if i < len(frames)]
    for s in ('train', 'val'):
        os.makedirs(os.path.join(a.out, 'images', s), exist_ok=True)
        os.makedirs(os.path.join(a.out, 'labels', s), exist_ok=True)
    kinds = ['wide'] * 37 + ['near'] * 30 + ['close'] * 30 + ['high'] * 3
    prev = []
    for i in range(a.n):
        kind = kinds[int(rng.integers(len(kinds)))]
        img, labels = make(rng, bgs, kind)
        split = 'val' if i % 10 == 0 else 'train'
        write(a.out, split, f'syn_{kind}_{i:05d}', img, labels)
        if len(prev) < a.preview:
            vis = img.copy()
            for cid, x0, y0, x1, y1, kps in labels:
                cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), (255, 255, 255), 1)
                for k, (u, v, vv) in zip('LRTB', kps):
                    cv2.circle(vis, (int(u), int(v)), 3, (0, 255, 255) if vv == 2 else (0, 0, 0), -1)
                    cv2.putText(vis, k, (int(u) + 4, int(v) - 3), 0, 0.4, (0, 0, 0), 1)
            prev.append(vis)
    while len(prev) % 4:
        prev.append(np.zeros_like(prev[0]))
    cv2.imwrite(os.path.join(a.out, 'preview.jpg'), np.vstack([np.hstack(prev[i:i + 4]) for i in range(0, len(prev), 4)]))
    print(f'{a.n} images -> {a.out}')


if __name__ == '__main__':
    main()
