#!/usr/bin/env python3
"""Record zone waypoints from the robot's localized pose.

Run with Nav2/AMCL localised on the arena map:
    ros2 launch navigation navigation.launch.py map:=arena
    ros2 run demo_mission zone_recorder

Drive (or 2D-Pose-Estimate) the robot to each zone's VIEWING pose (facing the
picture/items), then type 1/2/3/h + Enter. Each key saves the current
/amcl_pose to the zones file (x, y, yaw), and that change is written to disk
right away. It also saves ~1 s of lidar scans (in the robot frame) to config/zone_scans/<zone>.npy;
skill_server uses that reference scan to dock to the exact physical spot (scan matching),
independent of AMCL error. Keep the robot still while recording.

For 1r/2r/3r PARK THE ROBOT EXACTLY WHERE IT SHOULD STAND at the rotated desk (parallel, 1-2 cm from the desk
edge) and have the mission layer running: the level camera's wall distance from that spot is saved too
(zones[zone]['alt']['wall']) and goto drives in until it reads the same.

Two desk layouts per zone: 1/2/3 = the normal desk, 1r/2r/3r = the desk ROTATED for the hole box
(saved as zones[zone]['alt'] + zone_scans/<zone>_alt.npy). Record both for every zone that can get the
box: goto then docks to whichever layout the lidar sees.
"""
import math
import os
import threading

import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

from demo_mission.common import scan_to_points, voxel_downsample

DEFAULT_ZONES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arena_zones.yaml')
SCANS_DIR = os.path.join(os.path.dirname(DEFAULT_ZONES_FILE), 'zone_scans')
KEYS = {'1': 'zone_1', '2': 'zone_2', '3': 'zone_3', 'h': 'home'}


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def load_zones(path):
    if os.path.exists(path):
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return data.get('zones', {}) or {}
    return {}


def save_zones(path, zones):
    with open(path, 'w') as f:
        yaml.safe_dump({'frame_id': 'map', 'zones': zones}, f, sort_keys=True)


class ZoneRecorder(Node):
    def __init__(self):
        super().__init__('zone_recorder')
        self.declare_parameter('zones_file', DEFAULT_ZONES_FILE)
        self.path = self.get_parameter('zones_file').value
        self.zones = load_zones(self.path)
        self.pose = None
        self.lock = threading.Lock()
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.pose_cb, 10)
        self.scans = []
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.get_logger().info(f'zones file: {self.path} (loaded {list(self.zones)})')

    def pose_cb(self, msg):
        with self.lock:
            self.pose = msg.pose.pose

    def scan_cb(self, m):
        with self.lock:
            self.scans.append((time.monotonic(), m))
            self.scans = self.scans[-30:]

    def record_scan(self, name, seconds=1.2):
        t0 = time.monotonic()
        time.sleep(seconds)
        with self.lock:
            scans = [m for t, m in self.scans if t >= t0]
        if not scans:
            print('!! no /scan received: reference scan NOT saved')
            return
        tr = self.tf.lookup_transform('base_footprint', scans[0].header.frame_id, Time())
        q = tr.transform.rotation
        lidar_tf = (tr.transform.translation.x, tr.transform.translation.y, yaw_from_quat(q))
        pts = voxel_downsample(np.vstack([scan_to_points(m, lidar_tf) for m in scans]), 0.01)
        os.makedirs(SCANS_DIR, exist_ok=True)
        np.save(os.path.join(SCANS_DIR, f'{name}.npy'), pts.astype(np.float32))
        print(f'   reference scan: {len(scans)} scans, {len(pts)} points -> zone_scans/{name}.npy')

    def record(self, name, alt=False):
        # The robot's map pose from TF (map <- base_footprint = AMCL + odometry, always current). /amcl_pose is
        # only sent when AMCL updates, and a recorder started later never got it: 2026-12-12 "no /amcl_pose yet"
        # with the robot localised and navigation running.
        try:
            tr = self.tf.lookup_transform('map', 'base_footprint', Time())
            pose = {'x': round(tr.transform.translation.x, 3), 'y': round(tr.transform.translation.y, 3),
                    'yaw': round(yaw_from_quat(tr.transform.rotation), 3)}
        except Exception:  # noqa: BLE001
            with self.lock:
                p = self.pose
            if p is None:
                print('!! no map position: is navigation running, and has the robot been localised (2D Pose Estimate)?')
                return
            pose = {'x': round(p.position.x, 3), 'y': round(p.position.y, 3),
                    'yaw': round(yaw_from_quat(p.orientation), 3)}
        if alt:
            if name not in self.zones:
                print(f'!! record the normal layout of {name} first')
                return
            self.zones[name]['alt'] = pose
        else:
            self.zones[name] = dict(pose, **{k: v for k, v in self.zones.get(name, {}).items() if k in ('alt', 'wall')})
        save_zones(self.path, self.zones)
        print(f'saved {name}{" (box layout)" if alt else ""}: {pose}  (hold still...)')
        self.record_scan(name + ('_alt' if alt else ''))
        if alt:
            self.record_wall(name)

    def record_wall(self, name=None):
        """Rotated desk: also store what the CAMERA reads, level at the wall, from this exact spot. goto then
        drives in until the camera reads the same distance (the lidar is blind that close to the desk).
        Needs skill_server (the mission launch) running: it moves the arm and reads the depth image."""
        import json
        from interfaces.srv import SetString
        cli = self.create_client(SetString, '/skill/scan_zone')
        if not cli.wait_for_service(timeout_sec=3.0):
            print('!! wall reading NOT saved: /skill/scan_zone is not there. Start the mission layer '
                  '(ros2 launch demo_mission mission.launch.py) and press the key again.')
            return
        print('   arm goes level to read the wall distance (hold still ~5 s)...')
        fut = cli.call_async(SetString.Request(data='wall_record'))
        t_end = time.monotonic() + 25.0
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.1)
        r = fut.result() if fut.done() else None
        if r is None or not r.success:
            print(f'!! wall reading NOT saved: {r.message if r else "no answer"}')
            return
        d = json.loads(r.message)
        if name is None:      # key w: the reading alone, for every zone (no map position needed: robot just put there)
            for z in self.zones:
                if z.startswith('zone_'):
                    self.zones[z]['wall'] = float(d['wall'])
        else:
            self.zones[name]['alt']['wall'] = float(d['wall'])
        save_zones(self.path, self.zones)
        gap = d.get('desk_gap')
        print(f'   wall reading: {d["wall"] * 100:.1f} cm (robot centre -> wall, camera level)'
              + (f'; lidar sees the desk {gap * 100:.1f} cm ahead of the robot front' if gap is not None else '')
              + ' -> saved; goto will stop at this reading')


def main():
    rclpy.init()
    node = ZoneRecorder()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print('Keys: 1/2/3 = zone_1..3, 1r/2r/3r = same zone with the desk rotated for the box, w = ONLY the camera\'s wall reading '
          'at a rotated desk (robot may simply be put there), h = home, p = print, q = quit')
    try:
        while rclpy.ok():
            k = input('> ').strip().lower()
            if k in KEYS:
                node.record(KEYS[k])
            elif len(k) == 2 and k[1] == 'r' and k[0] in '123':
                node.record(KEYS[k[0]], alt=True)
            elif k == 'w':
                node.record_wall()
            elif k == 'p':
                print(yaml.safe_dump(node.zones, sort_keys=True) or '(none)')
            elif k == 'q':
                break
    except (EOFError, KeyboardInterrupt):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
