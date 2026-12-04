"""Shared helpers for demo_mission nodes."""
import json

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

# QoS for "latest state" topics (e.g. /world_model/items): late joiners still get the last message.
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


def dumps(obj):
    return json.dumps(obj, separators=(',', ':'))


# ---------------- lidar helpers (zone_recorder + skill_server fine docking) ----------------
import math as _math

import numpy as _np


def scan_to_points(scan, lidar_tf, max_range=3.0):
    """LaserScan -> Nx2 points in base_footprint. lidar_tf = (x, y, yaw) of lidar in base."""
    r = _np.asarray(scan.ranges, dtype=float)
    a = scan.angle_min + _np.arange(len(r)) * scan.angle_increment
    ok = _np.isfinite(r) & (r > scan.range_min) & (r < min(scan.range_max, max_range))
    r, a = r[ok], a[ok]
    lx, ly, lyaw = lidar_tf
    return _np.stack([lx + r * _np.cos(a + lyaw), ly + r * _np.sin(a + lyaw)], axis=1)


def voxel_downsample(pts, cell=0.01):
    if len(pts) == 0:
        return pts
    keys = _np.floor(pts / cell).astype(_np.int64)
    _, idx = _np.unique(keys, axis=0, return_index=True)
    return pts[_np.sort(idx)]


def icp_2d(src, ref, iters=30, max_dists=(0.15, 0.08, 0.04, 0.02)):
    """Find (x, y, th) such that ref ~= R(th) @ src + [x, y].

    src = points seen now (current robot frame), ref = points saved at the zone (zone frame).
    The returned (x, y, th) is therefore the current robot pose expressed in the zone frame.
    Returns (x, y, th, rmse, inlier_fraction).
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(ref)
    x = y = th = 0.0
    rmse, frac = float('inf'), 0.0
    per = max(1, iters // len(max_dists))
    for md in max_dists:
        for _ in range(per):
            c, s = _math.cos(th), _math.sin(th)
            p = src @ _np.array([[c, s], [-s, c]]) + [x, y]
            d, j = tree.query(p, distance_upper_bound=md)
            m = _np.isfinite(d)
            if m.sum() < 20:
                return x, y, th, float('inf'), 0.0
            a, b = p[m], ref[j[m]]
            ca, cb = a.mean(0), b.mean(0)
            H = (a - ca).T @ (b - cb)
            dth = _math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            c2, s2 = _math.cos(dth), _math.sin(dth)
            R2 = _np.array([[c2, -s2], [s2, c2]])
            t2 = cb - R2 @ ca
            # compose: new = R2 @ (R @ src + t) + t2
            th += dth
            x, y = (R2 @ _np.array([x, y]) + t2)
            rmse, frac = float(_np.sqrt(_np.mean(d[m] ** 2))), float(m.mean())
    return float(x), float(y), float(th), rmse, frac
