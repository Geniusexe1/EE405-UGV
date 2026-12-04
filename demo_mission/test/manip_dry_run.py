#!/usr/bin/env python3
"""End-to-end DRY RUN of demo_mission.skills_impl.Manipulation (no servo commands are published).

Runs on an isolated ROS domain (77) so nothing reaches the real robot graph. Simulates:
  * TF map -> base_footprint (robot at map (1.0, 2.0), yaw 90 deg)
  * /yolo_detector/cubes: projects simulated cubes into the camera of the simulated arm pose
    (with 3 mm noise), in depth_cam_color_optical_frame
  * /world_model/items (latched) and /vlm/detect (returns one button)
and then calls scan_zone, pick, place_on (cube / next_to / zone / hole), press_button.

Run:
  cd ~/ros2_ws/src && source ~/ros2_ws/install/setup.zsh && \
  ROS_DOMAIN_ID=77 PYTHONPATH=$PWD/demo_mission:$PYTHONPATH python3 demo_mission/test/manip_dry_run.py
"""
import json
import math
import os
import threading
import time

assert os.environ.get('ROS_DOMAIN_ID') == '77', 'run with ROS_DOMAIN_ID=77 (isolated from the robot)'

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from interfaces.srv import SetString
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster

from demo_mission import arm
from demo_mission.common import LATCHED, dumps
from demo_mission.skills_impl import Manipulation

RX, RY, RYAW = 1.0, 2.0, math.pi / 2
# simulated cubes, BASE frame centres (on the floor)
CUBES = {'red': [0.24, 0.05], 'blue': [0.30, -0.12], 'green': [0.21, 0.15]}
PIC = [0.33, 0.12]       # picture "horse" (base frame)
BUTTON = [0.27, -0.02]
HOLE = [0.36, 0.0]


def b2m(p):
    c, s = math.cos(RYAW), math.sin(RYAW)
    return [RX + c * p[0] - s * p[1], RY + s * p[0] + c * p[1]]


class Sim(Node):
    def __init__(self):
        super().__init__('skill_server')   # same name as the real node: Manipulation lives on it
        self.docked_at = 'zone_1'
        tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = 'map', 'base_footprint'
        t.transform.translation.x, t.transform.translation.y = RX, RY
        t.transform.rotation.z, t.transform.rotation.w = math.sin(RYAW / 2), math.cos(RYAW / 2)
        tf.sendTransform(t)
        self.cubes_pub = self.create_publisher(String, '/yolo_detector/cubes', 10)
        self.wm_pub = self.create_publisher(String, '/world_model/items', LATCHED)
        self.create_service(SetString, '/vlm/detect', self.vlm_cb)
        self.manip = None
        self.rng = np.random.default_rng(1)
        self.create_timer(0.1, self.publish_cubes)
        self.vlm_calls = 0

    def vlm_cb(self, req, res):
        self.vlm_calls += 1
        bm = b2m(BUTTON)
        res.success = True
        res.message = dumps([{'label': 'button', 'zone': req.data, 'x': bm[0] + 0.01, 'y': bm[1], 'z': 0.025,
                              'conf': 0.8, 'source': 'vlm'}])
        return res

    def publish_cubes(self):
        if self.manip is None:
            return
        q = self.manip.io.joints()
        C = arm.fk(q, 'cam')
        Ci = np.linalg.inv(C)
        out = []
        for col, (x, y) in CUBES.items():
            if self.manip.holding == col:
                continue
            top = np.array([x, y, 0.007 + 0.03, 1.0])
            pc = (Ci @ top)[:3] + self.rng.normal(0, 0.003, 3)
            if pc[2] < 0.08:
                continue
            u, v = (arm.CAM_K @ pc)[:2] / pc[2]
            if 8 < u < arm.CAM_W - 8 and 8 < v < arm.CAM_H - 8:
                out.append({'color': col, 'x': pc[0], 'y': pc[1], 'z': pc[2], 'conf': 0.9,
                            'frame': 'depth_cam_color_optical_frame', 'stamp': time.time()})
        self.cubes_pub.publish(String(data=json.dumps(out)))

    def publish_world(self, extra_scan):
        items = list(extra_scan)
        for lab, p, z in (('pic_horse', PIC, 0.0), ('button', BUTTON, 0.025), ('hole', HOLE, 0.0)):
            m = b2m(p)
            items.append({'label': lab, 'zone': 'zone_1', 'x': m[0], 'y': m[1], 'z': z, 'conf': 0.8})
        for i, it in enumerate(items):
            it['id'] = i
        self.wm_pub.publish(String(data=dumps({'items': items, 'zones': {'zone_1': {'picture': 'horse'}}})))


def main():
    rclpy.init()
    node = Sim()
    node.manip = Manipulation(node, dry_run=True)
    ex = MultiThreadedExecutor(4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    time.sleep(1.0)
    m = node.manip
    fails = 0

    def run(name, fn, *a, expect=True):
        nonlocal fails
        t0 = time.time()
        ok, msg = fn(*a)
        good = ok == expect
        fails += not good
        print(f'{"PASS" if good else "FAIL"} {name}: {ok} ({time.time() - t0:.1f}s) {msg}\n')
        return ok, msg

    # scan: capture published detections
    got = []
    node.create_subscription(String, '/world_model/detections', lambda s: got.append(json.loads(s.data)), 10)
    run('scan_zone', m.scan_zone, '')
    time.sleep(0.3)
    scan = [d for batch in got for d in batch if d['source'] == 'yolo']
    for d in scan:
        col = d['label'][5:]
        truth = b2m(CUBES[col])
        print(f'   {d["label"]}: error {math.hypot(d["x"] - truth[0], d["y"] - truth[1]) * 1000:.1f} mm')
    if len(scan) != 3:
        print('FAIL scan found', len(scan), 'cubes')
        fails += 1
    node.publish_world(scan)
    time.sleep(0.5)

    run('place without cube', m.place_on, 'zone_1', expect=False)
    run('pick purple', m.pick, 'purple', expect=False)
    run('pick red', m.pick, 'red')
    run('pick while holding', m.pick, 'blue', expect=False)
    run('place red on red', m.place_on, 'cube_red', expect=False)
    run('place red on blue (stack)', m.place_on, 'cube_blue')
    m.sim_grip_closed_reading = 548       # simulate a miss
    run('pick green (simulated miss)', m.pick, 'green', expect=False)
    m.sim_grip_closed_reading = 514
    run('pick green', m.pick, 'green')
    run('place next_to:horse', m.place_on, 'next_to:horse')
    run('pick green again', m.pick, 'green')
    run('place zone_2 from zone_1', m.place_on, 'zone_2', expect=False)
    run('place zone_1', m.place_on, 'zone_1')
    run('pick green 3', m.pick, 'green')
    run('place hole', m.place_on, 'hole')
    run('press_button', m.press_button, '')
    run('arm_default', m.arm_default)
    print(f'vlm calls: {node.vlm_calls}')
    print('ALL PASS' if fails == 0 else f'{fails} FAILURES')
    ex.shutdown()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
