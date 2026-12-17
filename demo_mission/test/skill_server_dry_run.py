#!/usr/bin/env python3
"""DRY RUN of the real skill_server node (goto + Manipulation wiring, /skill/stop, arm-state rules, towers).

Nothing moves: skill_server runs with manip_dry_run:=true (arm commands are logged, not published) on the
isolated ROS domain 77. A sim node provides: TF map -> base_footprint, an empty /map, a fake Nav2
navigate_to_pose action server (cancellable), simulated /yolo_detector/cubes (projected into the camera of
the simulated arm pose; cubes under another cube are hidden), a tiny world model (/world_model/items latched,
/world_model/detections, /world_model/remove) and /vlm/detect (one button).

Run:
  cd ~/ros2_ws/src && source ~/ros2_ws/install/setup.zsh && \\
  ROS_DOMAIN_ID=77 PYTHONPATH=$PWD/demo_mission:$PYTHONPATH python3 demo_mission/test/skill_server_dry_run.py
  (TABLE_H=0.10 in front: same test with the items on a 10 cm table, skill_server table_height:=0.10)
"""
import json
import math
import os
import sys
import tempfile
import threading
import time

assert os.environ.get('ROS_DOMAIN_ID') == '77', 'run with ROS_DOMAIN_ID=77 (isolated from the robot)'

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from interfaces.srv import SetString
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster

from demo_mission import arm
from demo_mission.common import LATCHED, dumps

RX, RY, RYAW = 1.0, 2.0, math.pi / 2
TH = float(os.environ.get('TABLE_H', '0'))   # TABLE_H=0.10: items on a 10 cm table
FZ, CS = 0.007 + TH, 0.03
# simulated cubes: base-frame centre (x, y, z)
CUBES = {'red': [0.25, 0.02, FZ + CS / 2], 'blue': [0.30, -0.12, FZ + CS / 2], 'green': [0.21, 0.15, FZ + CS / 2]}
BUTTON = [0.27, -0.10]

ZONES = tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False)
ZONES.write(f'zones:\n  zone_t: {{x: {RX}, y: {RY}, yaw: {RYAW}}}\n')   # no zone_scans/zone_t.npy -> no fine dock
ZONES.close()


def b2m(p):
    c, s = math.cos(RYAW), math.sin(RYAW)
    return [RX + c * p[0] - s * p[1], RY + s * p[0] + c * p[1]]


def m2b(p):
    c, s = math.cos(RYAW), math.sin(RYAW)
    dx, dy = p[0] - RX, p[1] - RY
    return [c * dx + s * dy, -s * dx + c * dy]


class Sim(Node):
    def __init__(self):
        super().__init__('skill_sim')
        cb = ReentrantCallbackGroup()
        tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = 'map', 'base_footprint'
        t.transform.translation.x, t.transform.translation.y = RX, RY
        t.transform.rotation.z, t.transform.rotation.w = math.sin(RYAW / 2), math.cos(RYAW / 2)
        tf.sendTransform(t)
        m = OccupancyGrid()
        m.header.frame_id = 'map'
        m.info.resolution, m.info.width, m.info.height = 0.05, 20, 20
        m.data = [0] * 400
        self.create_publisher(OccupancyGrid, '/map', LATCHED).publish(m)
        self.nav_time = 1.0
        self.nav_cancelled = 0
        ActionServer(self, NavigateToPose, 'navigate_to_pose', self.nav_exec, callback_group=cb,
                     cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.cubes_pub = self.create_publisher(String, '/yolo_detector/cubes', 10)
        self.wm_pub = self.create_publisher(String, '/world_model/items', LATCHED)
        self.items = {}          # label -> item (one cube per colour)
        self.next_id = 0
        self.create_subscription(String, '/world_model/detections', self.det_cb, 10, callback_group=cb)
        self.create_service(SetString, '/world_model/remove', self.remove_cb, callback_group=cb)
        self.create_service(SetString, '/vlm/detect', self.vlm_cb, callback_group=cb)
        self.manip = None
        self.held = None
        self.rng = np.random.default_rng(1)
        self.create_timer(0.1, self.publish_cubes, callback_group=cb)
        for lab, p, z in (('button', BUTTON, 0.025 + TH),):
            self.add({'label': lab, 'zone': 'zone_t', 'x': b2m(p)[0], 'y': b2m(p)[1], 'z': z, 'conf': 0.8})

    # ---- fake Nav2 ----
    def nav_exec(self, gh):
        t_end = time.time() + self.nav_time
        fb = NavigateToPose.Feedback()
        while time.time() < t_end:
            if gh.is_cancel_requested:
                self.nav_cancelled += 1
                gh.canceled()
                return NavigateToPose.Result()
            fb.distance_remaining = 0.5
            gh.publish_feedback(fb)
            time.sleep(0.05)
        gh.succeed()
        return NavigateToPose.Result()

    # ---- tiny world model ----
    def add(self, d):
        d = dict(d, id=self.next_id)
        self.next_id += 1
        self.items[d['label']] = d
        self.wm_pub.publish(String(data=dumps({'items': list(self.items.values()), 'zones': {}})))

    def det_cb(self, msg):
        for d in json.loads(msg.data):
            self.add(d)
            if d.get('source') == 'place' and d['label'].startswith('cube_'):
                col = d['label'][5:]
                b = m2b([d['x'], d['y']])
                CUBES[col] = [b[0], b[1], d['z']]     # the sim cube lands where skills_impl says it put it
                self.held = None

    def remove_cb(self, req, res):
        n = [k for k, v in self.items.items() if k == req.data or f'id:{v["id"]}' == req.data]
        for k in n:
            self.items.pop(k)
        if req.data.startswith('cube_'):
            self.held = req.data[5:]
        self.wm_pub.publish(String(data=dumps({'items': list(self.items.values()), 'zones': {}})))
        res.success, res.message = True, f'removed {len(n)}'
        return res

    def vlm_cb(self, req, res):
        self.__dict__.setdefault('vlm_reqs', []).append(req.data)
        if 'glance' in req.data:
            res.success, res.message = True, '{}' if 'glance_wait' in req.data else 'picture taken'
            return res
        bm = b2m(BUTTON)
        res.success = True
        res.message = dumps([{'label': 'button', 'zone': req.data, 'x': bm[0], 'y': bm[1], 'z': 0.025 + TH,
                              'conf': 0.8, 'source': 'vlm'}])
        return res

    def publish_cubes(self):
        if self.manip is None:
            return
        C = arm.fk(self.manip.io.joints(), 'cam')
        Ci = np.linalg.inv(C)
        out = []
        for col, (x, y, z) in list(CUBES.items()):
            if self.held == col or self.manip.holding == col:
                continue
            if any(o != col and math.hypot(p[0] - x, p[1] - y) < 0.02 and p[2] > z + 0.01
                   for o, p in CUBES.items()):
                continue                             # hidden under another cube
            top = np.array([x, y, z + CS / 2, 1.0])
            pc = (Ci @ top)[:3] + self.rng.normal(0, 0.002, 3)
            if pc[2] < 0.08:
                continue
            u, v = (arm.CAM_K @ pc)[:2] / pc[2]
            if 8 < u < arm.CAM_W - 8 and 8 < v < arm.CAM_H - 8:
                out.append({'color': col, 'x': pc[0], 'y': pc[1], 'z': pc[2], 'conf': 0.9,
                            'frame': 'depth_cam_color_optical_frame', 'stamp': time.time()})
        self.cubes_pub.publish(String(data=json.dumps(out)))


def main():
    rclpy.init(args=['--ros-args', '-p', 'manip_dry_run:=true', '-p', f'zones_file:={ZONES.name}',
                     '-p', 'skill_wait_s:=1.0', '-p', f'table_height:={TH}', '-p', 'reach_dr:=0.0', '-p', 'arm_calib_file:=none'])
    from demo_mission.skill_server import SkillServer
    srv = SkillServer()
    sim = Sim()
    sim.manip = srv.manip
    for n, th in ((srv, 8), (sim, 4)):
        ex = MultiThreadedExecutor(th)
        ex.add_node(n)
        threading.Thread(target=ex.spin, daemon=True).start()
    cli_node = rclpy.create_node('skill_test_client')
    cex = MultiThreadedExecutor(2)
    cex.add_node(cli_node)
    threading.Thread(target=cex.spin, daemon=True).start()
    clients = {}

    def call_async(name, data=''):
        if name not in clients:
            clients[name] = cli_node.create_client(Trigger if name == 'stop' else SetString, f'/skill/{name}')
            assert clients[name].wait_for_service(timeout_sec=5.0), name
        req = Trigger.Request() if name == 'stop' else SetString.Request(data=data)
        return clients[name].call_async(req)

    def wait(fut, timeout=120.0):
        t_end = time.time() + timeout
        while not fut.done() and time.time() < t_end:
            time.sleep(0.02)
        return fut.result()

    fails = 0

    def check(label, cond, extra=''):
        nonlocal fails
        fails += not cond
        print(f'{"PASS" if cond else "FAIL"} {label} {extra}', flush=True)

    def run(name, data='', expect=True, max_s=None):
        t0 = time.time()
        r = wait(call_async(name, data))
        dt = time.time() - t0
        ok = r is not None and r.success == expect and (max_s is None or dt <= max_s)
        check(f'{name}({data!r}) expect {expect}:', ok,
              f'-> {r.success if r else None} ({dt:.1f}s) {r.message if r else "timeout"} | arm_state={srv.arm_state}')
        return r

    time.sleep(1.5)
    # ---- quick exploration: view pose (no docking), one picture read in the background ----
    r = run('goto', 'zone_t view front')
    check('view pose: camera aimed, not docked', srv.arm_state == 'view' and srv.docked_at is None and srv.at_zone is None,
          f'{srv.arm_state} {srv.docked_at} {srv.at_zone}')
    run('scan_zone', 'glance zone_t', max_s=4.0)
    check('glance asked the VLM for a background picture', 'zone_t glance' in getattr(sim, 'vlm_reqs', []),
          str(getattr(sim, 'vlm_reqs', [])))
    check('glance leaves the arm aimed', srv.arm_state == 'view', srv.arm_state)
    run('scan_zone', 'glance_wait')

    # ---- goto + arm state ----
    run('goto', 'zone_t')
    check('arm default after goto', srv.arm_state == 'default', srv.arm_state)
    check('at_zone set', srv.at_zone == 'zone_t', srv.at_zone)

    # ---- stop during goto (fake Nav2 takes 30 s) ----
    sim.nav_time = 30.0
    fut = call_async('goto', 'zone_t')
    time.sleep(1.5)
    t0 = time.time()
    s = wait(call_async('stop'), 5.0)
    check('/skill/stop served while goto runs', s is not None and s.success, s.message if s else 'no reply')
    r = wait(fut, 10.0)
    check('goto aborted quickly', r is not None and not r.success and 'stopped' in r.message
          and time.time() - t0 < 2.0, f'{r.message if r else None} {time.time() - t0:.2f}s')
    time.sleep(0.3)
    check('Nav2 goal cancelled', sim.nav_cancelled >= 1, sim.nav_cancelled)
    sim.nav_time = 1.0
    run('goto', 'zone_t')                 # abort flag cleared for the next skill

    # ---- busy + stop during a manipulation skill ----
    fut = call_async('scan_zone')
    time.sleep(1.0)
    run('pick', 'red', expect=False, max_s=3.0)           # busy (skill_wait_s 1.0)
    time.sleep(4.0)                                       # scan is now in a look pose away from default
    t0 = time.time()
    wait(call_async('stop'), 5.0)
    r = wait(fut, 10.0)
    check('scan_zone aborted quickly', r is not None and not r.success and 'stopped' in r.message
          and time.time() - t0 < 2.0, f'{r.message if r else None} {time.time() - t0:.2f}s')
    check('arm state unknown after abort (arm left mid-scan)', srv.arm_state == 'manip'
          and not srv.manip.at_default(), srv.arm_state)
    run('goto', 'zone_t')
    check('goto returned arm to default (collision-checked)', srv.arm_state == 'default'
          and srv.manip.at_default(), srv.arm_state)

    # ---- scan + 3-cube tower: red bottom, blue, green top ----
    run('scan_zone')
    time.sleep(0.5)
    check('3 cubes in world model', all(f'cube_{c}' in sim.items for c in CUBES), list(sim.items))
    r = run('scan_zone', 'quick', max_s=18.0)      # task scan: rest pose + two table looks, one Gemini call
    check('quick scan still finds the 3 cubes', r is not None and all(c in r.message for c in ('cube_red', 'cube_blue', 'cube_green')), r.message[:120] if r else '')
    red0 = list(CUBES['red'])
    run('pick', 'blue')
    run('place_on', 'cube_red')
    time.sleep(0.5)
    b = CUBES['blue']
    check('blue on red: level 2', abs(b[2] - (FZ + 1.5 * CS)) < 0.003 and math.hypot(b[0] - red0[0], b[1] - red0[1]) < 0.01,
          f'blue {np.round(b, 3)} red {np.round(red0, 3)}')
    run('pick', 'red', expect=False)                      # blue is on top
    run('place_on', 'cube_red', expect=False)             # not holding
    run('pick', 'green')
    run('place_on', 'cube_red', expect=False)             # red has blue on top
    run('place_on', 'cube_blue')
    time.sleep(0.5)
    g = CUBES['green']
    check('green on blue: level 3', abs(g[2] - (FZ + 2.5 * CS)) < 0.003 and math.hypot(g[0] - red0[0], g[1] - red0[1]) < 0.015,
          f'green {np.round(g, 3)}')
    run('pick', 'blue', expect=False)                     # green is on top
    # re-scan: the visible top cube must keep its level-3 z (stack hint), not be re-placed on the floor
    run('scan_zone')
    time.sleep(0.5)
    gi = sim.items.get('cube_green', {})
    check('re-scan keeps green at level 3', abs((gi.get('z') or 0) - (FZ + 2.5 * CS)) < 0.005,
          f'z={gi.get("z")}')
    # un-stack the top cube and put it on the floor
    run('pick', 'green')
    run('place_on', 'zone_t')
    run('press_button')
    run('arm_default')
    check('final arm state default', srv.arm_state == 'default', srv.arm_state)
    print('ALL PASS' if fails == 0 else f'{fails} FAILURES', flush=True)
    os.unlink(ZONES.name)
    rclpy.try_shutdown()
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
