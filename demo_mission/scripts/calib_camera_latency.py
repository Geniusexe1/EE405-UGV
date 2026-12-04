#!/usr/bin/env python3
"""Measure the depth camera's timestamp offset against the saved (lidar-built) map.

While the robot rotates, a wrong image timestamp rotates the camera's view of the walls.
This records ~12 s of depth frames, then for each candidate time shift dt projects the camera's
"slit" points into the map using TF at (stamp + dt) and measures how far they land from the map
walls. The dt with the smallest error is the correction for depth_obstacles (param time_offset).

Usage (navigation running, AMCL localised, arm in the 'nav' pose, open space behind the robot):
    python3 ~/ros2_ws/src/demo_mission/scripts/calib_camera_latency.py
    -> during the 12 s, spin the robot back and forth (teleop 'a'/'d'), a few full turns.
"""
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial import cKDTree
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.expanduser('~/ros2_ws/src/demo_mission'))
from demo_mission.depth_obstacles import quat_to_R  # noqa: E402

MAP = os.path.expanduser('~/ros2_ws/src/slam/maps/arena')
SECONDS = 12.0
STEP = 4
SLIT = (math.radians(-3.0), math.radians(6.0))


def load_map_tree():
    m = yaml.safe_load(open(MAP + '.yaml'))
    img = cv2.imread(MAP + '.pgm', -1)
    h = img.shape[0]
    rows, cols = np.nonzero(img < 100)
    res = m['resolution']
    ox, oy = m['origin'][:2]
    return cKDTree(np.stack([ox + (cols + 0.5) * res, oy + (h - 1 - rows + 0.5) * res], 1))


def main():
    tree = load_map_tree()
    rclpy.init()
    n = Node('calib_camera_latency')
    tf = Buffer(cache_time=Duration(seconds=60))
    TransformListener(tf, n)
    frames, info = [], []
    n.create_subscription(CameraInfo, '/depth_cam/depth/camera_info', lambda m: info.append(m), qos_profile_sensor_data)

    def depth_cb(m):
        if len(frames) and (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) - frames[-1][0] < 0.1:
            return  # ~10 Hz is plenty
        d = np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.width)[::STEP, ::STEP].astype(np.float32) * 1e-3
        frames.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.header.frame_id, d, m.width, m.height))

    n.create_subscription(Image, '/depth_cam/depth/image_raw', depth_cb, qos_profile_sensor_data)
    print('warming up TF...')
    t0 = time.time()
    while time.time() - t0 < 2.0:
        rclpy.spin_once(n, timeout_sec=0.05)
    frames.clear()
    print(f'RECORDING {SECONDS:.0f} s: spin the robot now (a few turns both ways)')
    t0 = time.time()
    while time.time() - t0 < SECONDS:
        rclpy.spin_once(n, timeout_sec=0.02)
    print(f'{len(frames)} frames; evaluating...')
    if not info or not frames:
        sys.exit('no camera data')
    K = np.array(info[-1].k).reshape(3, 3)
    w, h = frames[0][3], frames[0][4]
    v, u = np.mgrid[0:h:STEP, 0:w:STEP].astype(np.float32)
    gx, gy = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]

    # yaw rate per frame (to report and to weight: only rotating frames carry timing information)
    def yaw_at(t):
        tr = tf.lookup_transform('map', 'base_footprint', Time(seconds=t))
        q = tr.transform.rotation
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    dts = np.round(np.arange(-0.25, 0.101, 0.01), 3)
    results = {dt: [] for dt in dts}
    rates = []
    for stamp, frame, d, _, _ in frames:
        try:
            wz = (yaw_at(stamp + 0.05) - yaw_at(stamp - 0.05))
            wz = math.atan2(math.sin(wz), math.cos(wz)) / 0.1
        except Exception:
            continue
        rates.append(abs(wz))
        for dt in dts:
            try:
                tr = tf.lookup_transform('map', frame, Time(seconds=stamp + float(dt)))
            except Exception:
                continue
            R = quat_to_R(tr.transform.rotation)
            T = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])
            elev = np.arcsin(np.clip((R[2, 0] * gx + R[2, 1] * gy + R[2, 2]) / np.sqrt(gx * gx + gy * gy + 1), -1, 1))
            ok = (d > 0.25) & (d < 2.5) & (elev > SLIT[0]) & (elev < SLIT[1])
            if ok.sum() < 30:
                continue
            z = d[ok]
            p = np.stack([gx[ok] * z, gy[ok] * z, z], 1) @ R.T + T
            dist, _ = tree.query(p[:, :2])
            results[dt].append((abs(wz), float(np.median(np.minimum(dist, 0.3)))))
    rates = np.array(rates)
    print(f'yaw rate during recording: median {np.median(rates):.2f}, max {rates.max():.2f} rad/s')
    best, best_err = None, 1e9
    for dt in dts:
        r = np.array(results[dt])
        if len(r) == 0:
            continue
        moving = r[r[:, 0] > 0.2]
        err = float(np.mean(moving[:, 1])) if len(moving) >= 5 else float('nan')
        still = r[r[:, 0] <= 0.2]
        e_still = float(np.mean(still[:, 1])) if len(still) else float('nan')
        mark = ''
        if err == err and err < best_err:
            best, best_err = dt, err
        print(f'  dt {dt * 1000:+5.0f} ms: wall error while turning {err * 100:5.2f} cm ({len(moving)} frames), still {e_still * 100:5.2f} cm{mark}')
    if best is None:
        sys.exit('not enough turning frames: spin faster/longer (> 0.2 rad/s)')
    print(f'\nBEST time_offset = {best * 1000:+.0f} ms (wall error {best_err * 100:.2f} cm while turning)')
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
