#!/usr/bin/env python3
"""Collect training frames for the cube detector FROM THE ROBOT'S OWN CAMERA, in the arena.

The cube model (yolo_detector/checkpoints/best.pt) was trained on phone video of a grey floor in
daylight. On the white desks under the arena lights it is unsure (confidence 0.4, red called green).
This saves what the arm camera really sees, with the arm pose of every frame, so the frames can be
labelled automatically from the known geometry (tools/label_arena_frames.py) and the model retrained.

Run with navigation + YOLO + mission.launch up, NO mission running, the robot docked at a zone:
    ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"
    python3 ~/ros2_ws/src/demo_mission/scripts/collect_cube_frames.py --rounds 8

Each round: arrange the cubes on the desk (new places, new angles, some stacks of 2 and 3, some
touching, sometimes only one or two cubes), take your HANDS OUT, press Enter. The arm then does one
scan (6 look poses) and a frame is saved every time the picture stands still. Do it at all three
zones and, if you can, once with the room lights as they will be at the demo and once dimmer.
~8 rounds per zone = ~150 frames, about 15 minutes in total.

Frames: ~/datasets/ee405_cubes/arena/<session>/NNNN.jpg + NNNN.json (arm joints, zone, table height).
"""
import argparse
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from interfaces.srv import SetString
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState

JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']


class Collector(Node):
    def __init__(self, out, zone, table, still_s=0.5, min_change=6.0):
        super().__init__('cube_frame_collector')
        self.out, self.zone, self.table = out, zone, table
        self.still_s, self.min_change = still_s, min_change
        self.bridge = CvBridge()
        self.q = None
        self.prev = None            # last frame seen (small, grey)
        self.prev_t = 0.0
        self.still_since = None
        self.last_saved = None      # small grey copy of the last saved frame
        self.n = len([f for f in os.listdir(out) if f.endswith('.jpg')])
        self.active = False
        self.lock = threading.Lock()
        self.create_subscription(JointState, '/controller_manager/joint_states', self.js_cb, 10)
        self.create_subscription(Image, '/depth_cam/rgb/image_raw', self.img_cb, qos_profile_sensor_data)

    def js_cb(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            self.q = [float(d[j]) for j in JOINTS]

    def img_cb(self, m):
        now = time.monotonic()
        if not self.active or now - self.prev_t < 0.12:      # ~8 Hz is plenty
            return
        self.prev_t = now
        img = self.bridge.imgmsg_to_cv2(m, 'bgr8')
        small = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        moving = self.prev is None or float(np.mean(np.abs(small - self.prev))) > 1.2
        self.prev = small
        if moving:
            self.still_since = None
            return
        if self.still_since is None:
            self.still_since = now
            return
        if now - self.still_since < self.still_s or self.q is None:
            return
        if self.last_saved is not None and float(np.mean(np.abs(small - self.last_saved))) < self.min_change:
            return                                           # same view as the last saved frame
        with self.lock:
            name = f'{self.n:04d}'
            cv2.imwrite(os.path.join(self.out, name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(self.out, name + '.json'), 'w') as f:
                json.dump({'q': self.q, 'zone': self.zone, 'table_height': self.table, 't': time.time()}, f)
            self.n += 1
            self.last_saved = small
        print(f'   saved {name}.jpg', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--zone', default='', help='zone name, only stored with the frames')
    ap.add_argument('--table', type=float, default=0.165)
    ap.add_argument('--out', default=os.path.expanduser('~/datasets/ee405_cubes/arena'))
    ap.add_argument('--session', default=time.strftime('%m%d_%H%M'))
    a = ap.parse_args()
    out = os.path.join(a.out, a.session)
    os.makedirs(out, exist_ok=True)
    rclpy.init()
    node = Collector(out, a.zone, a.table)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    scan = node.create_client(SetString, '/skill/scan_zone')
    if not scan.wait_for_service(timeout_sec=5.0):
        sys.exit('/skill/scan_zone not available: start mission.launch.py (no mission running)')
    print(f'frames go to {out}')
    try:
        for r in range(1, a.rounds + 1):
            k = input(f'\nround {r}/{a.rounds}: arrange the cubes, hands out, Enter (q = stop): ').strip().lower()
            if k == 'q':
                break
            n0 = node.n
            node.last_saved = None
            node.active = True
            fut = scan.call_async(SetString.Request(data=''))
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 150:
                time.sleep(0.1)
            node.active = False
            res = fut.result() if fut.done() else None
            print(f'   scan: {res.message[:110] if res else "no answer"}\n   {node.n - n0} frames this round, '
                  f'{node.n} in total')
    except (EOFError, KeyboardInterrupt):
        pass
    print(f'\ndone: {node.n} frames in {out}')
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
