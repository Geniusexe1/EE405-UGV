#!/usr/bin/env python3
"""sim_robot: replaces the JetRover hardware bring-up (controller/odom_publisher+EKF, lidar driver, Dabai
camera, servo_controller, ros_robot_controller) with a Python simulation of the demo arena.

  sub  /controller/cmd_vel (uncapped), /cmd_vel (app topic: capped 0.2 m/s / 0.5 rad/s like the driver)
       Commands are LATCHED like the real driver (no timeout): the base keeps the last command.
  pub  /odom + TF odom->base_footprint     open-loop: integrates the COMMANDED velocity (x, y) with an
                                           IMU-like yaw (true yaw + small gyro drift), like odom_raw + EKF
  pub  /scan_raw (lidar_frame, 1080 beams, ~7.6 Hz, rear +-105..180 deg blind) -> laser_filters -> /scan
  sub  /servo_controller (servo_controller_msgs/ServosPosition)  servos 1-5, 9, gripper 10, linear moves
  pub  /controller_manager/joint_states    COMMANDED positions (jump at command time, like the real one)
  srv  /ros_robot_controller/bus_servo/get_state  TRUE (interpolated) positions; gripper ~514 on a cube,
                                                  ~548 closed on nothing
  sub  /ros_robot_controller/bus_servo/set_state (torque etc. ignored)
  pub  /depth_cam/rgb/image_raw (rgb8), /depth_cam/depth/image_raw (16UC1 mm, registered), camera_infos,
       frame depth_cam_color_optical_frame, rendered from the TRUE robot + arm pose
  pub  /yolo_detector/cubes (param gt_cubes): ground-truth cube detections in the yolo JSON format
  pub  /sim/state (JSON, 2 Hz, latched)    truth: robot pose, localisation error, cubes, button, events
  srv  /sim/reset (interfaces/SetString)   data "" | "<seed>" | {"seed": N, "table_height": h, "robot": bool}
"""
import array
import json
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from interfaces.srv import SetString
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

from ros_robot_controller_msgs.msg import BusServoState, SetBusServoState
from ros_robot_controller_msgs.srv import GetBusServoState
from servo_controller_msgs.msg import ServosPosition

from team5_sim.render import Renderer
from team5_sim.scene import cube_polys, static_polys
from team5_sim.urdf_fk import T_CAMLINK_OPTICAL, UrdfChain, _rpy
from team5_sim.world import Arena, Items

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
TICK = math.radians(240.0) / 1000.0
K_WHEEL = (0.216 + 0.195) / 2          # controller/mecanum.py (wheelbase + track) / 2
FOOT_HL, FOOT_HW = 0.16, 0.125         # measured 32 x 25 cm
SERVO_INIT = {1: 500, 2: 500, 3: 500, 4: 500, 5: 500, 9: 500, 10: 700}   # servo_controller.yaml 'init'
JOINT_NAMES = {1: 'joint1', 2: 'joint2', 3: 'joint3', 4: 'joint4', 5: 'joint5', 9: 'w_joint', 10: 'r_joint'}
STARTUP = {1: 500, 2: 765, 3: 15, 4: 220, 5: 500, 9: 500, 10: 500}       # init_pose.yaml (Team5, 3 s)
T_TCP = np.eye(4)
T_TCP[2, 3] = 0.113                    # link5 -> closed-gripper fingertip (arm.py TCP_OFF)


def yaw_q(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def T2(x, y, yaw, z=0.0):
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


class Servo:
    def __init__(self, p):
        self.start = self.cur = self.target = float(p)
        self.t0, self.dur = 0.0, 0.0

    def command(self, p, dur, now):
        self.start, self.target = self.cur, float(min(1000, max(0, p)))
        self.t0, self.dur = now, max(0.02, min(30.0, dur))

    def update(self, now):
        a = 1.0 if self.dur <= 0 else min(1.0, (now - self.t0) / self.dur)
        self.cur = self.start + a * (self.target - self.start)


class SimRobot(Node):
    def __init__(self):
        super().__init__('sim_robot')
        p = self.declare_parameter
        self.seed = int(p('seed', 0).value)
        th = float(p('table_height', -1.0).value)             # < 0: from sim_world.yaml
        cfg = p('world_config', '').value or None
        self.cam_rate = float(p('camera_rate', 4.0).value)
        self.lidar_rate = float(p('lidar_rate', 7.6).value)
        self.gt_cubes = bool(p('gt_cubes', True).value)
        self.slip = float(p('slip_noise', 0.02).value)       # relative velocity noise (true vs commanded)
        self.gyro_drift = float(p('gyro_drift', 0.00005).value)  # rad/s, odom yaw drift
        self.wheel_max = float(p('wheel_max', 0.54).value)
        self.wz_max = float(p('wz_max', 1.1).value)
        self.accel = float(p('accel', 1.2).value)
        self.lidar_noise = float(p('lidar_noise', 0.005).value)
        self.grasp_xy = float(p('grasp_xy_tol', 0.02).value)
        self.grasp_misalign = math.radians(float(p('grasp_max_misalign_deg', 35.0).value))
        self.gt_px_noise = float(p('gt_px_noise', 1.5).value)   # px, ground-truth cube detections
        self.cmd_timeout = float(p('cmd_timeout', 0.0).value)  # 0 = latched like the real driver
        self.start = (float(p('start_x', 0.0).value), float(p('start_y', 0.0).value),
                      float(p('start_yaw', 0.0).value))
        K = p('camera_k', [362.1, 362.1, 319.3, 178.6]).value
        self.K = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1.0]])
        self.W, self.H = 640, 360

        self.arena = Arena(cfg, table_height=th)
        self.items = Items(self.arena, self.seed)
        self.chain = UrdfChain()
        self.renderer = Renderer(self.K, self.W, self.H)
        self.static = static_polys(self.arena, self.items)
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(self.seed + 1000)

        # base state
        self.pose = list(self.start)                 # true (x, y, yaw) in map
        self.odom = [0.0, 0.0, 0.0]
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_time = 0.0
        self.wheels = np.zeros(4)
        self.t_start = time.monotonic()
        # arm
        self.servos = {i: Servo(SERVO_INIT[i]) for i in SERVO_INIT}
        now = time.monotonic()
        for i, v in STARTUP.items():            # the arm is already in the startup pose
            self.servos[i] = Servo(v)
        self.held = None                         # (color, T_tcp_cube)
        self.prev_grip = self.servos[10].cur
        self.collisions = []
        self.events = []
        self._in_collision = False
        self._arm_contact = False
        self._contact_max = 0.0

        cb = ReentrantCallbackGroup()
        self.tfb = TransformBroadcaster(self)
        self.stb = StaticTransformBroadcaster(self)
        self._static_tf()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.js_pub = self.create_publisher(JointState, '/controller_manager/joint_states', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan_raw', 10)
        self.rgb_pub = self.create_publisher(Image, '/depth_cam/rgb/image_raw', 2)
        self.depth_pub = self.create_publisher(Image, '/depth_cam/depth/image_raw', 2)
        self.rgb_info_pub = self.create_publisher(CameraInfo, '/depth_cam/rgb/camera_info', 2)
        self.depth_info_pub = self.create_publisher(CameraInfo, '/depth_cam/depth/camera_info', 2)
        self.cubes_pub = self.create_publisher(String, '/yolo_detector/cubes', 10) if self.gt_cubes else None
        self.state_pub = self.create_publisher(String, '/sim/state', LATCHED)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self.create_subscription(Twist, '/controller/cmd_vel', self._cmd_cb, 10, callback_group=cb)
        self.create_subscription(Twist, '/cmd_vel', self._app_cmd_cb, 10, callback_group=cb)
        self.create_subscription(ServosPosition, '/servo_controller', self._servo_cb, 10, callback_group=cb)
        self.create_subscription(SetBusServoState, '/ros_robot_controller/bus_servo/set_state',
                                 self._set_state_cb, 10, callback_group=cb)
        self.create_service(GetBusServoState, '/ros_robot_controller/bus_servo/get_state', self._get_state_cb,
                            callback_group=cb)
        self.create_service(Trigger, '/ros_robot_controller/init_finish', self._ok_cb, callback_group=cb)
        self.create_service(Trigger, '/controller_manager/init_finish', self._ok_cb, callback_group=cb)
        self.create_service(SetString, '/sim/reset', self._reset_cb, callback_group=cb)
        self.create_timer(0.5, self._publish_state, callback_group=cb)

        self.running = True
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._physics_loop, self._lidar_loop,
                                                                          self._camera_loop)]
        for t in self.threads:
            t.start()
        self.get_logger().info(f'sim ready: seed {self.seed}, table_height {self.arena.table_h:.3f} m, '
                               f'camera {self.cam_rate} Hz, gt_cubes {self.gt_cubes}; world: '
                               f'{json.dumps(self.items.state())}')

    # ------------------------------------------------------------------ TF / helpers
    def _static_tf(self):
        tfs = []

        def mk(parent, child, T):
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = parent, child
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, T[:3, 3])
            R = T[:3, :3]
            w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
            if w > 1e-6:
                x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
            else:
                from scipy.spatial.transform import Rotation
                x, y, z, w = Rotation.from_matrix(R).as_quat()
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = \
                float(x), float(y), float(z), float(w)
            return t
        I = np.eye(4)
        tfs.append(mk('depth_cam_link', 'depth_cam_color_frame', I))
        tfs.append(mk('depth_cam_color_frame', 'depth_cam_color_optical_frame', T_CAMLINK_OPTICAL))
        tfs.append(mk('depth_cam_link', 'depth_cam_depth_frame', I))
        tfs.append(mk('depth_cam_depth_frame', 'depth_cam_depth_optical_frame', T_CAMLINK_OPTICAL))
        self.stb.sendTransform(tfs)

    def q_true(self):
        return {JOINT_NAMES[i]: (500.0 - self.servos[i].cur) * TICK for i in (1, 2, 3, 4, 5)}

    def T_map_base(self):
        return T2(self.pose[0], self.pose[1], self.pose[2])

    def tcp_map(self):
        return self.T_map_base() @ self.chain.fk('link5', self.q_true()) @ T_TCP

    def log_event(self, msg, level='info', collision=False):
        t = round(time.monotonic() - self.t_start, 2)
        e = {'t': t, 'event': msg}
        self.events.append(e)
        self.events = self.events[-60:]
        if collision:
            self.collisions.append(e)
            self.get_logger().error('!!!!!!!! SIM COLLISION: ' + msg + ' !!!!!!!!')
        else:
            getattr(self.get_logger(), level)('[sim] ' + msg)

    # ------------------------------------------------------------------ callbacks
    def _cmd_cb(self, m):
        with self.lock:
            self.cmd = (m.linear.x, m.linear.y, m.angular.z)
            self.cmd_time = time.monotonic()

    def _app_cmd_cb(self, m):
        c = lambda v, lim: max(-lim, min(lim, v))
        with self.lock:
            self.cmd = (c(m.linear.x, 0.2), c(m.linear.y, 0.2), c(m.angular.z, 0.5))
            self.cmd_time = time.monotonic()

    def _servo_cb(self, m):
        now = time.monotonic()
        with self.lock:
            for s in m.position:
                if s.id not in self.servos:
                    continue
                v = float(s.position)
                if m.position_unit in ('rad', 'deg'):
                    rad = math.radians(v) if m.position_unit == 'deg' else v
                    init = SERVO_INIT[s.id]
                    v = init - rad / TICK if s.id != 9 else init + rad / TICK
                self.servos[s.id].command(v, m.duration, now)

    def _set_state_cb(self, m):
        now = time.monotonic()
        with self.lock:
            for st in m.state:
                if len(st.present_id) >= 2 and len(st.position) >= 2 and st.position[0]:
                    i = int(st.present_id[1])
                    if i in self.servos:
                        self.servos[i].command(st.position[1], m.duration, now)

    def _ok_cb(self, req, res):
        res.success = True
        return res

    def gripper_reading(self):
        g = self.servos[10].cur
        if self.held is not None:
            return int(round(min(g, 514) + self.rng.normal(0, 1)))
        return int(round(min(g, 548) + (self.rng.normal(0, 1) if g > 540 else 0)))

    def _get_state_cb(self, req, res):
        with self.lock:
            for c in req.cmd:
                d = BusServoState()
                if c.get_id:
                    d.present_id = [int(c.id)]
                if c.get_position and c.id in self.servos:
                    v = self.gripper_reading() if c.id == 10 else int(round(self.servos[c.id].cur))
                    d.position = [int(min(1000, max(0, v)))]
                res.state.append(d)
        res.success = True
        return res

    def _reset_cb(self, req, res):
        arg = req.data.strip()
        opts = {}
        try:
            if arg.startswith('{'):
                opts = json.loads(arg)
            elif arg:
                opts = {'seed': int(arg)}
        except ValueError as e:
            res.success, res.message = False, f'bad reset arg: {e}'
            return res
        with self.lock:
            if 'table_height' in opts:
                self.arena = Arena(None, table_height=float(opts['table_height']))
            self.seed = int(opts.get('seed', self.seed))
            self.items = Items(self.arena, self.seed)
            self.static = static_polys(self.arena, self.items)
            self.held = None
            self.collisions, self.events = [], []
            if opts.get('robot'):
                self.pose = list(self.start)
                self.odom = [0.0, 0.0, 0.0]
                self.cmd = (0.0, 0.0, 0.0)
                self.wheels[:] = 0
                self.t_start = time.monotonic()
        if opts.get('robot'):
            self._send_initialpose()
        st = self.items.state()
        self.get_logger().info(f'[sim] reset: {json.dumps(st)}')
        res.success, res.message = True, json.dumps(st)
        return res

    def _send_initialpose(self):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = self.start[0], self.start[1]
        q = yaw_q(self.start[2])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = q[2], q[3]
        m.pose.covariance[0] = m.pose.covariance[7] = 0.01
        m.pose.covariance[35] = 0.01
        self.init_pub.publish(m)

    # ------------------------------------------------------------------ physics (50 Hz)
    def footprint_hits(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        if not hasattr(self, '_fp'):
            u = np.arange(-FOOT_HL, FOOT_HL + 1e-9, 0.01)
            v = np.arange(-FOOT_HW, FOOT_HW + 1e-9, 0.01)
            per = np.vstack([np.c_[u, np.full_like(u, -FOOT_HW)], np.c_[u, np.full_like(u, FOOT_HW)],
                             np.c_[np.full_like(v, -FOOT_HL), v], np.c_[np.full_like(v, FOOT_HL), v]])
            self._fp = per
        P = self._fp
        X = x + c * P[:, 0] - s * P[:, 1]
        Y = y + s * P[:, 0] + c * P[:, 1]
        hit = self.arena.solid_at(X, Y)
        return hit.any(), (P[hit] if hit.any() else None)

    def step_base(self, dt, now):
        vx, vy, wz = self.cmd
        if self.cmd_timeout > 0 and now - self.cmd_time > self.cmd_timeout:
            vx = vy = wz = 0.0
        k = K_WHEEL
        target = np.array([vx - vy - k * wz, vx + vy - k * wz, vx + vy + k * wz, vx - vy + k * wz])
        target = np.clip(target, -self.wheel_max, self.wheel_max)           # firmware clips per wheel
        dv = np.clip(target - self.wheels, -self.accel * dt, self.accel * dt)
        self.wheels += dv
        m = self.wheels
        avx = m.mean()
        avy = (-m[0] + m[1] + m[2] - m[3]) / 4
        awz = (-m[0] - m[1] + m[2] + m[3]) / (4 * k)
        awz = max(-self.wz_max, min(self.wz_max, awz))
        if self.slip > 0 and (abs(avx) + abs(avy) + abs(awz)) > 1e-4:
            avx *= 1 + self.rng.normal(0, self.slip)
            avy *= 1 + self.rng.normal(0, self.slip)
            awz *= 1 + self.rng.normal(0, self.slip)
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        nx, ny, nyaw = x + (c * avx - s * avy) * dt, y + (s * avx + c * avy) * dt, wrap(yaw + awz * dt)
        moving = abs(avx) + abs(avy) + abs(awz) > 1e-5
        if moving:
            hit, pts = self.footprint_hits(nx, ny, nyaw)
            if hit:
                self.wheels[:] = 0.0
                if not self._in_collision:
                    self._in_collision = True
                    where = pts.mean(axis=0)
                    self.log_event(f'robot body hit an obstacle at true pose ({x:.3f}, {y:.3f}, '
                                   f'{math.degrees(yaw):.1f} deg), contact at body ({where[0]:+.2f}, '
                                   f'{where[1]:+.2f}), cmd ({vx:.2f}, {vy:.2f}, {wz:.2f})', collision=True)
            else:
                self._in_collision = False
                self.pose = [nx, ny, nyaw]
        # odometry: commanded velocity integrated with an IMU-like yaw
        oyaw = wrap(self.pose[2] - self.start[2] + self.gyro_drift * (now - self.t_start))
        self.odom[0] += (math.cos(oyaw) * vx - math.sin(oyaw) * vy) * dt
        self.odom[1] += (math.sin(oyaw) * vx + math.cos(oyaw) * vy) * dt
        self.odom[2] = oyaw
        return vx, vy, wz

    def step_manip(self, now):
        it = self.items
        cs = it.cs
        g = self.servos[10]
        if self.held is not None:
            g.cur = min(g.cur, 514.0) if g.target >= 514 else g.cur
        else:
            g.cur = min(g.cur, 548.0)
        Tt = self.tcp_map()
        tcp = Tt[:3, 3]
        tyaw = math.atan2(Tt[1, 1], Tt[0, 1])              # finger closing axis (link5 y) in the map
        # carried cube follows the gripper
        if self.held is not None:
            col, Tc = self.held
            cb = it.cubes[col]
            Pc = Tt @ Tc
            cb['p'] = Pc[:3, 3].copy()
            cb['yaw'] = math.atan2(Pc[1, 0], Pc[0, 0])
            if g.cur < 470:                                    # opened: release, falls straight down
                self.held = None
                what = it.drop(col, t=round(now - self.t_start, 2))
                self.events.extend([e for e in it.events[-1:]])
                self.get_logger().info(f'[sim] {it.events[-1]["event"]}')
                if what == 'button' and not it.button['pressed']:
                    pass
            else:
                z, what = it.surface_z(cb['p'][0], cb['p'][1], exclude=col)
                if cb['p'][2] - cs / 2 < z - 0.006 and not self._arm_contact:
                    self._arm_contact = True
                    self.log_event(f'carried {col} cube pushed {100 * (z - cb["p"][2] + cs / 2):.1f} cm into {what}',
                                   collision=True)
        elif self.prev_grip < 480 <= g.cur:                     # fingers closing through cube width
            best = None
            for col, cb in it.cubes.items():
                if cb['in_hole'] or cb['attached']:
                    continue
                dxy = math.hypot(tcp[0] - cb['p'][0], tcp[1] - cb['p'][1])
                dz = tcp[2] - (cb['p'][2] - cs / 2)
                if dxy < self.grasp_xy and -0.004 < dz < cs + 0.004:
                    if best is None or dxy < best[0]:
                        best = (dxy, col, dz)
            if best is not None:
                dxy, col, dz = best
                cb = it.cubes[col]
                mis = (tyaw - cb['yaw'] + math.pi / 4) % (math.pi / 2) - math.pi / 4
                if abs(mis) > self.grasp_misalign:
                    self.log_event(f'grasp of {col} failed: gripper {math.degrees(mis):.0f} deg off the cube faces')
                else:
                    Pc = np.eye(4)
                    Pc[:3, 3] = cb['p']
                    c_, s_ = math.cos(cb['yaw']), math.sin(cb['yaw'])
                    Pc[:2, :2] = [[c_, -s_], [s_, c_]]
                    self.held = (col, np.linalg.inv(Tt) @ Pc)
                    cb['attached'] = True
                    cb['on'] = 'gripper'
                    self.log_event(f'grasped {col} cube (tcp {dxy * 1000:.0f} mm from centre, {dz * 1000:.0f} mm '
                                   f'above its bottom, {math.degrees(mis):.0f} deg)')
                    it.settle_above(col, t=round(now - self.t_start, 2))
            else:
                near = min(((math.hypot(tcp[0] - cb['p'][0], tcp[1] - cb['p'][1]), c2)
                            for c2, cb in it.cubes.items() if not cb['in_hole']), default=(9, None))
                self.log_event(f'gripper closed on nothing (tcp ({tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}); '
                               f'nearest cube {near[1]} {near[0] * 100:.1f} cm away)')
        self.prev_grip = g.cur
        # fingertip vs the world (button press, collisions)
        b = it.button
        rb = math.hypot(tcp[0] - b['cx'], tcp[1] - b['cy'])
        if rb <= b['radius'] + 0.006 and tcp[2] < b['z_top'] - 0.003 and not b['pressed']:
            b['pressed'] = True
            self.static = static_polys(self.arena, it)
            self.log_event(f'BUTTON PRESSED (tcp {rb * 1000:.0f} mm from centre, '
                           f'{(b["z_top"] - tcp[2]) * 1000:.0f} mm below the top)')
        z, what = it.surface_z(tcp[0], tcp[1], exclude=self.held[0] if self.held else None)
        grasping = what.startswith('cube_') and g.cur < 480
        depth = 0.0
        if tcp[2] < z - 0.005 and not grasping and what not in ('button', 'hole'):
            depth, where = z - tcp[2], what
        elif tcp[2] < b['z_base'] - 0.006 and rb < b['base'] / 2:
            depth, where = b['z_base'] - tcp[2], 'the button base'
        if depth > 0:
            if not self._arm_contact:
                self._arm_contact = True
                self._contact_max = 0.0
                self.log_event(f'fingertip inside {where}', collision=True)
            if depth > self._contact_max + 0.002:      # keep the deepest point of this contact
                self._contact_max = depth
                self.collisions[-1]['event'] = (f'fingertip {100 * depth:.1f} cm inside {where} at '
                                                f'({tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f})')
        elif self.held is None or tcp[2] > z + 0.01:
            self._arm_contact = False

    def _physics_loop(self):
        dt = 0.02
        last = time.monotonic()
        while self.running and rclpy.ok():
            now = time.monotonic()
            h = now - last
            last = now
            try:
                with self.lock:
                    cmd = self.step_base(min(h, 0.1), now)
                    for s in self.servos.values():
                        s.update(now)
                    self.step_manip(now)
                    odom = list(self.odom)
                    js = {i: self.servos[i].target for i in self.servos}
                self._publish_odom(odom, cmd)
                self._publish_js(js)
            except Exception as e:      # never die silently
                self.get_logger().error(f'physics: {type(e).__name__}: {e}', throttle_duration_sec=2.0)
            time.sleep(max(0.0, dt - (time.monotonic() - now)))

    def _publish_odom(self, odom, cmd):
        stamp = self.get_clock().now().to_msg()
        q = yaw_q(odom[2])
        m = Odometry()
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, 'odom', 'base_footprint'
        m.pose.pose.position.x, m.pose.pose.position.y = odom[0], odom[1]
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = q[2], q[3]
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.angular.z = map(float, cmd)
        self.odom_pub.publish(m)
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, 'odom', 'base_footprint'
        t.transform.translation.x, t.transform.translation.y = odom[0], odom[1]
        t.transform.rotation.z, t.transform.rotation.w = q[2], q[3]
        self.tfb.sendTransform(t)

    def _publish_js(self, js):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'base_footprint'
        for i in (1, 2, 3, 4, 5, 10, 9):
            m.name.append(JOINT_NAMES[i])
            p = min(1000.0, max(0.0, js[i]))
            m.position.append((SERVO_INIT[i] - p) * TICK if i != 9 else (p - SERVO_INIT[i]) * TICK)
        self.js_pub.publish(m)

    # ------------------------------------------------------------------ lidar (~7.6 Hz)
    def _lidar_loop(self):
        n = 1080
        inc = 2 * math.pi / n
        a = -math.pi + np.arange(n) * inc                       # lidar_frame angles
        robot_a = np.arctan2(np.sin(a + math.pi), np.cos(a + math.pi))
        cage = np.abs(robot_a) > math.radians(105)
        period = 1.0 / self.lidar_rate
        while self.running and rclpy.ok():
            t0 = time.monotonic()
            try:
                with self.lock:
                    x, y, yaw = self.pose
                lx, ly = x + 0.09 * math.cos(yaw), y + 0.09 * math.sin(yaw)
                r = self.arena.raycast(lx, ly, yaw + math.pi + a)
                r = r + self.rng.normal(0, self.lidar_noise, n) * np.isfinite(r)
                r[cage] = np.inf
                r[(r < 0.15) | (r > 12.0)] = np.inf
                m = LaserScan()
                m.header.stamp = self.get_clock().now().to_msg()
                m.header.frame_id = 'lidar_frame'
                m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi - inc, inc
                m.scan_time = period
                m.time_increment = period / n
                m.range_min, m.range_max = 0.15, 12.0
                m.ranges = array.array('f', r.astype(np.float32).tobytes())
                m.intensities = array.array('f', np.where(np.isfinite(r), 47.0, 0.0).astype(np.float32).tobytes())
                self.scan_pub.publish(m)
            except Exception as e:
                self.get_logger().error(f'lidar: {type(e).__name__}: {e}', throttle_duration_sec=2.0)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    # ------------------------------------------------------------------ camera
    def camera_info(self, stamp):
        ci = CameraInfo()
        ci.header.stamp, ci.header.frame_id = stamp, 'depth_cam_color_optical_frame'
        ci.width, ci.height = self.W, self.H
        ci.distortion_model = 'plumb_bob'
        ci.d = [0.0] * 5
        ci.k = [float(v) for v in self.K.flatten()]
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.p = [float(v) for v in (self.K[0, 0], 0.0, self.K[0, 2], 0.0, 0.0, self.K[1, 1], self.K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0)]
        return ci

    def T_map_cam(self):
        return self.T_map_base() @ self.chain.fk('depth_cam_link', self.q_true()) @ T_CAMLINK_OPTICAL

    def _camera_loop(self):
        period = 1.0 / max(0.1, self.cam_rate)
        self._cam_t = []
        while self.running and rclpy.ok():
            t0 = time.monotonic()
            try:
                with self.lock:
                    Tc = self.T_map_cam()
                    polys = self.static + cube_polys(self.items)
                    cubes = {c: dict(cb, p=cb['p'].copy()) for c, cb in self.items.cubes.items()}
                stamp = self.get_clock().now().to_msg()
                t1 = time.monotonic()
                rgb, depth = self.renderer.render(Tc, polys)
                t2 = time.monotonic()
                dmm = Renderer.depth_to_mm(depth)
                im = Image()
                im.header.stamp, im.header.frame_id = stamp, 'depth_cam_color_optical_frame'
                im.height, im.width, im.encoding, im.step = self.H, self.W, 'rgb8', self.W * 3
                im.data = array.array('B', rgb.tobytes())   # array.array: no per-element check
                dm = Image()
                dm.header = im.header
                dm.height, dm.width, dm.encoding, dm.step = self.H, self.W, '16UC1', self.W * 2
                dm.data = array.array('B', dmm.tobytes())
                self.rgb_pub.publish(im)
                self.depth_pub.publish(dm)
                ci = self.camera_info(stamp)
                self.rgb_info_pub.publish(ci)
                self.depth_info_pub.publish(ci)
                if self.cubes_pub is not None:
                    self.cubes_pub.publish(String(data=json.dumps(self.gt_detect(Tc, depth, cubes, stamp))))
                self._cam_t.append((t2 - t1, time.monotonic() - t0))
                if len(self._cam_t) >= 40:
                    a = np.mean(self._cam_t, axis=0)
                    self.get_logger().info(f'[sim] camera: render {a[0] * 1000:.0f} ms, frame total {a[1] * 1000:.0f} ms '
                                           f'(target {period * 1000:.0f} ms)')
                    self._cam_t = []
            except Exception as e:
                self.get_logger().error(f'camera: {type(e).__name__}: {e}', throttle_duration_sec=2.0)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def gt_detect(self, Tc, depth, cubes, stamp):
        """Cubes visible in the rendered frame -> yolo JSON (centre of the top face, optical frame)."""
        out = []
        Ti = np.linalg.inv(Tc)
        cs = self.items.cs
        for col, cb in cubes.items():
            if cb['in_hole'] or cb['attached']:
                continue
            top = np.append(cb['p'] + [0, 0, cs / 2], 1.0)
            pc = (Ti @ top)[:3]
            if pc[2] < 0.12:
                continue
            u = self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]
            v = self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]
            if not (8 <= u < self.W - 8 and 8 <= v < self.H - 8):
                continue
            if self.K[0, 0] * cs / pc[2] < 8:                 # < 8 px: too small for YOLO
                continue
            dr = depth[int(v), int(u)]
            if not (abs(dr - pc[2]) < 0.012):                 # occluded
                continue
            un, vn = u + self.rng.normal(0, self.gt_px_noise), v + self.rng.normal(0, self.gt_px_noise)
            zn = pc[2] * (1 + self.rng.normal(0, 0.03))
            x = (un - self.K[0, 2]) / self.K[0, 0] * zn
            y = (vn - self.K[1, 2]) / self.K[1, 1] * zn
            # cube orientation in the optical frame (like the real yolo node's 'quat'), yaw noise ~3 deg
            yaw = float(cb.get('yaw', 0.0)) + self.rng.normal(0, math.radians(3.0))
            cy_, sy_ = math.cos(yaw), math.sin(yaw)
            Rc = Ti[:3, :3] @ np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
            qw = math.sqrt(max(0.0, 1 + Rc[0, 0] + Rc[1, 1] + Rc[2, 2])) / 2
            qx = math.copysign(math.sqrt(max(0.0, 1 + Rc[0, 0] - Rc[1, 1] - Rc[2, 2])) / 2, Rc[2, 1] - Rc[1, 2])
            qy = math.copysign(math.sqrt(max(0.0, 1 - Rc[0, 0] + Rc[1, 1] - Rc[2, 2])) / 2, Rc[0, 2] - Rc[2, 0])
            qz = math.copysign(math.sqrt(max(0.0, 1 - Rc[0, 0] - Rc[1, 1] + Rc[2, 2])) / 2, Rc[1, 0] - Rc[0, 1])
            out.append({'color': col, 'conf': round(float(0.85 + 0.1 * self.rng.random()), 3),
                        'x': round(float(x), 4), 'y': round(float(y), 4), 'z': round(float(zn), 4),
                        'u': round(float(un), 1), 'v': round(float(vn), 1), 'yolo_color': col,
                        'quat': [round(qx, 5), round(qy, 5), round(qz, 5), round(qw, 5)],
                        'frame': 'depth_cam_color_optical_frame',
                        'stamp': stamp.sec + stamp.nanosec * 1e-9, 'source': 'sim_gt'})
        return out

    # ------------------------------------------------------------------ /sim/state
    def _publish_state(self):
        with self.lock:
            st = self.items.state()
            x, y, yaw = self.pose
            st['robot'] = {'x': round(x, 4), 'y': round(y, 4), 'yaw': round(yaw, 4),
                           'odom': [round(v, 4) for v in self.odom], 'cmd': [round(v, 3) for v in self.cmd]}
            st['arm'] = {i: round(self.servos[i].cur, 1) for i in (1, 2, 3, 4, 5)}
            st['gripper'] = {'cmd': round(self.servos[10].target, 1), 'read': self.gripper_reading(),
                             'holding': self.held[0] if self.held else None}
            tcp = self.tcp_map()[:3, 3]
            st['tcp'] = [round(float(v), 4) for v in tcp]
            st['collisions'] = list(self.collisions)
            st['n_collisions'] = len(self.collisions)
            st['events'] = (self.events + [e for e in self.items.events if e not in self.events])[-25:]
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', Time())
            q = t.transform.rotation
            eyaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            ex, ey = t.transform.translation.x - x, t.transform.translation.y - y
            st['localization'] = {'est': [round(t.transform.translation.x, 4), round(t.transform.translation.y, 4),
                                          round(eyaw, 4)],
                                  'err_xy_cm': round(100 * math.hypot(ex, ey), 2),
                                  'err_yaw_deg': round(math.degrees(wrap(eyaw - yaw)), 2)}
        except Exception:
            st['localization'] = None
        st['t'] = round(time.monotonic() - self.t_start, 2)
        self.state_pub.publish(String(data=json.dumps(st)))

    def destroy_node(self):
        self.running = False
        super().destroy_node()


def main():
    rclpy.init()
    node = SimRobot()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    node.running = False
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
