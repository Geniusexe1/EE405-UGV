#!/usr/bin/env python3
"""Do a model's 4 keypoints on the REAL arena frames describe the cube's real top face?

    python3 check_keypoints.py <model.pt>

For every confident, uncut detection in ~/datasets/ee405_cubes/eval_arena (wide / near scan looks, arm pose
known) the keypoints go through the robot's own PnP (yolo_pose.py convention) and are compared with an
independent measurement from the colour blob (demo_mission.skills_impl: _cv_top_center / _cv_yaw):
position on the desk and yaw. Prints the differences; large ones mean wrong corners.
"""
import glob
import math
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/demo_mission'))
from demo_mission import arm  # noqa: E402
from demo_mission import skills_impl as si  # noqa: E402

WIDE = [0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 22]
POSE = {'wide': [500, 765, 15, 220, 500], 'near': [500, 400, 300, 80, 500]}
DESK = 0.165


def main():
    from ultralytics import YOLO
    m = YOLO(sys.argv[1])
    man = object.__new__(si.Manipulation)
    man.p = dict(si.PARAMS)
    man.p['floor_z'] = DESK                      # real desk top (cube bottoms)
    s = 0.015
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)
    files = sorted(glob.glob(os.path.expanduser('~/datasets/ee405_cubes/eval_arena/*.jpg')))
    dpos, dyaw, n = [], [], 0
    for i, f in enumerate(files):
        if i in (17, 20, 23):
            continue
        img = cv2.imread(f)
        h, w = img.shape[:2]
        q = arm.pulses_to_q(POSE['wide' if i in WIDE else 'near'])
        C = arm.fk(q, 'cam')
        man.io = SimpleNamespace(joints=lambda q=q: q)
        r = m(img, verbose=False, conf=0.3)[0]
        if r.boxes is None or not len(r.boxes):
            continue
        for b, c, p, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                              r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy()):
            if b[0] < 6 or b[1] < 6 or b[2] > w - 7 or b[3] > h - 7 or not (k > 0).all():
                continue
            color = r.names[int(c)].split('_')[0].lower()
            ip = k[[0, 2, 1, 3]].astype(np.float32)
            ok, rv, tv = cv2.solvePnP(obj, ip, arm.CAM_K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            pb = (C @ np.append(tv.reshape(3), 1.0))[:3]            # top-face centre in the base frame
            level = int(np.clip(round((pb[2] - DESK) / 0.03), 1, 3))
            # keypoint centre ray onto the cube-top plane = what the skills use
            hit = arm.ray_floor_hit(C, np.linalg.inv(arm.CAM_K) @ np.array([*k.mean(0), 1.0]), DESK + level * 0.03)
            R, _ = cv2.Rodrigues(rv)
            xb = C[:3, :3] @ R[:, 0]
            yaw_k = (math.atan2(xb[1], xb[0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4
            guess = np.array([hit[0], hit[1], DESK + (level - 0.5) * 0.03]) if hit is not None else pb
            yaw_i, _ = man._cv_yaw(guess, color, level, frame=img)
            pc, why = man._cv_top_center(guess, color, level, yaw=yaw_i, frame=img)
            n += 1
            line = f'{i:2d} {color:5s} conf {p:.2f} level {level}: '
            if pc is not None and hit is not None:
                d = float(np.linalg.norm(np.asarray(hit[:2]) - pc)) * 1000
                dpos.append(d)
                line += f'position {d:4.1f} mm from the image estimate'
            else:
                line += f'no image position ({why})'
            if yaw_i is not None:
                dy = abs(((math.degrees(yaw_k - yaw_i) + 45) % 90) - 45)
                dyaw.append(dy)
                line += f', yaw {dy:4.1f} deg apart'
            print(line)
    if dpos:
        print(f'{os.path.basename(sys.argv[1])}: {n} cubes; position vs image: median {np.median(dpos):.1f} mm, '
              f'max {max(dpos):.1f}; yaw vs image: median {np.median(dyaw):.1f} deg, max {max(dyaw):.1f} '
              f'({sum(1 for v in dyaw if v > 15)} of {len(dyaw)} more than 15 deg apart)')


if __name__ == '__main__':
    main()
