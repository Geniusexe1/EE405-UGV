#!/usr/bin/env python3
"""Convert config/arm_calib.yaml to a corrected camera position, WITHOUT redoing the calibration on the robot.

    python3 recalib_camera.py            # to arm.CAM_FIX_REAL; the old file is kept as arm_calib.yaml.bak_cam<old>

Every calibration point's "real" xy was measured by the camera from the close-up pose over the hover point, as
the point where the cube's line of sight meets the cube-top plane. That pose can be recomputed (closeup_pose is
deterministic), so: old xy -> the pixel the cube was seen at (old camera model) -> xy with the new camera model.
Heights (z) were jogged by hand and do not change."""
import os
import shutil
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from demo_mission import arm  # noqa: E402

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'arm_calib.yaml')
CS, GH, FLOOR_OFF = 0.03, 0.0225, 0.007


def main():
    d = yaml.safe_load(open(PATH))
    old = [float(v) for v in d.get('cam_fix', [0.0, 0.0, 0.0, 0.0])]
    new = list(arm.CAM_FIX_REAL)
    if max(abs(a - b) for a, b in zip(old, new)) < 1e-4:
        print('already at this camera position')
        return
    table = float(d['table_height'])
    fz = table + FLOOR_OFF
    Kinv = np.linalg.inv(arm.CAM_K)
    out, moved = [], []
    for p in d['points']:
        x, y, zc, rx, ry, rz = [float(v) for v in p]
        lv = int(round((rz - fz - GH) / CS)) + 1
        plane = table + lv * CS                                  # the cube top the camera looked at
        arm.set_cam_fix(old)
        q = arm.closeup_pose(np.array([x, y, fz + (lv - 1) * CS]))
        if q is None:
            print(f'  ({x}, {y}, level {lv}): no close-up pose, point kept unchanged')
            out.append(p)
            continue
        u, v, _ = arm.project(q, [rx, ry, plane])
        arm.set_cam_fix(new)
        hit = arm.ray_floor_hit(arm.fk(q, 'cam'), Kinv @ np.array([u, v, 1.0]), plane)
        out.append([x, y, zc, round(float(hit[0]), 4), round(float(hit[1]), 4), rz])
        moved.append((lv, x, y, (hit[0] - rx) * 1000, (hit[1] - ry) * 1000, (hit[0] - x) * 1000, (hit[1] - y) * 1000))
    for lv, x, y, dx, dy, ex, ey in moved:
        print(f'  level {lv} at ({x:.2f}, {y:+.2f}): measured spot moves ({dx:+5.1f}, {dy:+5.1f}) mm; '
              f'arm now lands ({ex:+5.1f}, {ey:+5.1f}) mm from the command')
    bak = PATH + '.bak_urdf_cam' if not any(old) else PATH + '.bak_cam_prev'
    shutil.copy(PATH, bak)
    d['points'], d['cam_fix'] = out, new
    d['note'] = d.get('note', '') + f' | xy converted from camera correction {old} to {new} by recalib_camera.py (no new measurement).'
    text = yaml.safe_dump(d)
    with open(PATH, 'w') as f:
        f.write(text)
    print(f'{len(moved)} points converted, backup {bak}')


if __name__ == '__main__':
    main()
