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


def find_opening(pts, hl=0.16, hw=0.125, y_pref=0.0, depth=0.85, side=0.75, min_width=None):
    """The opening the robot should drive through, from lidar points in the ROBOT frame (x forward, y left).
    Everything up to `depth` ahead is projected onto the sideways axis; the free stretches between obstacles
    are the openings; the one whose middle is nearest to y_pref (where the route goes) is taken.
    Returns None (nothing ahead: open floor) or a dict:
      y      sideways offset of the opening's middle (m, + = left)   -> slide by this
      width  free width (m; inf when one side is open floor)
      turn   turn that makes the robot cross the opening squarely (rad, + = left; 0 when not measurable)
      drive  how far to drive so that the robot's rear is 25 cm past the far edge (m): room to turn afterwards
             without the rear corner near the obstacle, which the lidar cannot see beside / behind the robot
    """
    import math
    import numpy as np
    pts = np.asarray(pts, float).reshape(-1, 2)
    m = (pts[:, 0] > hl - 0.05) & (pts[:, 0] < depth) & (np.abs(pts[:, 1]) < side)
    p = pts[m]
    if len(p) < 3:
        return None
    min_width = 2 * hw + 0.02 if min_width is None else min_width
    ys = np.sort(p[:, 1])
    bounds = np.concatenate([[-side], ys, [side]])
    best = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < min_width:
            continue
        open_r, open_l = a <= -side + 1e-9, b >= side - 1e-9
        if open_r and open_l:
            continue
        if open_r:                       # nothing on the right: pass the left obstacle with 8 cm to spare
            c, wdt = b - hw - 0.08, float('inf')
        elif open_l:
            c, wdt = a + hw + 0.08, float('inf')
        else:
            c, wdt = 0.5 * (a + b), b - a
        if best is None or abs(c - y_pref) < abs(best[0] - y_pref):
            best = (c, wdt, a, b, open_r, open_l)
    if best is None:
        return {'y': 0.0, 'width': 0.0, 'turn': 0.0, 'drive': 0.0, 'near': 0.0}
    c, wdt, a, b, open_r, open_l = best
    xr = None if open_r else float(p[(p[:, 1] <= a + 1e-9) & (p[:, 1] > a - 0.04)][:, 0].min())
    xl = None if open_l else float(p[(p[:, 1] >= b - 1e-9) & (p[:, 1] < b + 0.04)][:, 0].min())
    turn = 0.0
    if xr is not None and xl is not None and abs(xl - xr) < 0.25:
        turn = max(-0.35, min(0.35, math.atan2(xr - xl, b - a)))
    far = max(v for v in (xr, xl) if v is not None)
    near = min(v for v in (xr, xl) if v is not None)
    return {'y': float(c), 'width': float(wdt), 'turn': float(turn), 'drive': float(far + hl + 0.25), 'near': float(near)}


def small_obstacles(pts, walls, min_wall=0.13, link=0.07, max_extent=0.24, min_pts=4):
    """Lidar points (map frame, Nx2) that no wall of the saved map explains (further than min_wall from every
    occupied map cell `walls`, Mx2), grouped into clusters (points closer than `link` belong together); only
    clusters of at least min_pts points and at most max_extent across are returned: something small standing
    free on the floor, like the 16.5 x 8 cm obstacle. Returns a list of point arrays."""
    import numpy as np
    pts = np.asarray(pts, float).reshape(-1, 2)
    walls = np.asarray(walls, float).reshape(-1, 2)
    if len(pts) == 0:
        return []
    if len(walls):
        d = np.full(len(pts), np.inf)
        for i in range(0, len(walls), 400):
            w = walls[i:i + 400]
            d = np.minimum(d, np.hypot(pts[:, None, 0] - w[None, :, 0], pts[:, None, 1] - w[None, :, 1]).min(axis=1))
        pts = pts[d > min_wall]
    out, left = [], list(range(len(pts)))
    while left:
        grp, todo = [left.pop()], None
        todo = [grp[0]]
        while todo:
            i = todo.pop()
            near = [j for j in left if abs(pts[j, 0] - pts[i, 0]) < link and abs(pts[j, 1] - pts[i, 1]) < link
                    and np.hypot(pts[j, 0] - pts[i, 0], pts[j, 1] - pts[i, 1]) < link]
            for j in near:
                left.remove(j)
            grp += near
            todo += near
        c = pts[grp]
        if len(c) >= min_pts and np.hypot(np.ptp(c[:, 0]), np.ptp(c[:, 1])) <= max_extent:
            out.append(c)
    return out

