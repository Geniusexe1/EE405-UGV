#!/usr/bin/env python3
"""Make the ICP fine-dock reference scans for the SIM (no ROS needed): the simulated lidar is raycast from
each zone pose of arena_zones.yaml (map frame == sim world), filtered like the vendor laser filter
(/scan: lidar angles -1.6..1.6 rad blanked, < 0.2 m dropped), converted to base_footprint points exactly like
zone_recorder (scan_to_points, max 3 m, 1 cm voxel) and saved as <out>/<zone>.npy (float32 Nx2).

    ros2 run team5_sim make_zone_scans [--out DIR] [--scans 8] [--compare]
--compare: ICP each sim reference against the REAL one in demo_mission/config/zone_scans (fidelity check).
"""
import argparse
import math
import os

import numpy as np

from team5_sim.world import Arena

LIDAR_TF = (0.0900034859353204, 0.0, math.pi)   # base_footprint -> lidar_frame (URDF)


def scan_to_points(r, a, lidar_tf, max_range=3.0, range_min=0.15, range_max=12.0):
    ok = np.isfinite(r) & (r > range_min) & (r < min(range_max, max_range))
    r, a = r[ok], a[ok]
    lx, ly, lyaw = lidar_tf
    return np.stack([lx + r * np.cos(a + lyaw), ly + r * np.sin(a + lyaw)], axis=1)


def voxel_downsample(pts, cell=0.01):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / cell).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def sim_scan(arena, x, y, yaw, rng, noise=0.005, n=1080):
    inc = 2 * math.pi / n
    a = -math.pi + np.arange(n) * inc
    lx, ly = x + LIDAR_TF[0] * math.cos(yaw), y + LIDAR_TF[0] * math.sin(yaw)
    r = arena.raycast(lx, ly, yaw + math.pi + a)
    r = r + rng.normal(0, noise, n) * np.isfinite(r)
    robot_a = np.arctan2(np.sin(a + math.pi), np.cos(a + math.pi))
    r[np.abs(robot_a) > math.radians(105)] = np.inf     # cage
    r[(r < 0.15) | (r > 12.0)] = np.inf
    # vendor laser filter (/scan)
    r[(a > -1.6) & (a < 1.6)] = np.inf
    r[r < 0.2] = -np.inf
    return r, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/ros2_ws/src/team5_sim/config/zone_scans_sim'))
    ap.add_argument('--scans', type=int, default=8)
    ap.add_argument('--config', default=None)
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--table-height', type=float, default=None,
                    help='only matters for tables >= lidar_z (0.157 m): they are then seen by the lidar')
    args = ap.parse_args()
    arena = Arena(args.config, table_height=args.table_height)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for zone, z in arena.zones.items():
        pts = []
        for _ in range(args.scans):
            r, a = sim_scan(arena, float(z['x']), float(z['y']), float(z['yaw']), rng)
            pts.append(scan_to_points(r, a, LIDAR_TF))
        P = voxel_downsample(np.vstack(pts), 0.01).astype(np.float32)
        np.save(os.path.join(args.out, f'{zone}.npy'), P)
        msg = f'{zone}: {len(P)} points -> {args.out}/{zone}.npy'
        if args.compare:
            real = os.path.expanduser(f'~/ros2_ws/src/demo_mission/config/zone_scans/{zone}.npy')
            if os.path.exists(real):
                try:
                    from demo_mission.common import icp_2d
                    R = np.load(real).astype(float)
                    x, y, th, rmse, frac = icp_2d(R, P.astype(float))
                    msg += (f' | real ref vs sim ref: offset ({x * 100:+.1f}, {y * 100:+.1f}) cm, '
                            f'{math.degrees(th):+.2f} deg, rmse {rmse * 1000:.1f} mm, {frac:.0%} inliers')
                except Exception as e:
                    msg += f' | compare failed: {e}'
        print(msg)


if __name__ == '__main__':
    main()
