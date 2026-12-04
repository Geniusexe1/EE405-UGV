#!/usr/bin/env python3
"""Skill server: every robot skill the planner can call is a service here.

All skills use interfaces/srv/SetString (request: data, response: success + message):
    /skill/goto          data = "zone_1" | "zone_2" | "zone_3" | "home"
    /skill/scan_zone     data = "" (current zone)                  TODO (Member B)
    /skill/pick          data = "red" | "green" | "blue"           TODO (Member B)
    /skill/place_on      data = "cube_red" | "hole" | "next_to:horse" | "zone_2"   TODO (Member B)
    /skill/press_button  data = ""                                 TODO (Member B)

goto is two-stage, because zone poses are ~0-4 cm from the zone items and Nav2's wall buffer
(inflation) would never let the robot get there:
    1. Nav2 drives to a STAGING pose: the closest pose with the zone's yaw whose footprint is
       >= stage_clearance from obstacles on the static map.
    2. DOCK: skill_server creeps in a straight line to the zone pose (AMCL, ~cm accuracy),
       publishing /controller/cmd_vel itself, checking the lidar against footprint + final_margin.
    3. FINE DOCK: scan-match the live lidar to the reference scan saved by zone_recorder
       (config/zone_scans/<zone>.npy) and nudge (move-stop-measure) until within ~5 mm of the
       physical spot where the zone was recorded. Independent of AMCL/map error.
The next goto first UNDOCKS (creeps back to the current zone's staging pose), so Nav2 never
starts inside its own buffer.

Try it:
    ros2 service call /skill/goto interfaces/srv/SetString "{data: zone_1}"
"""
import math
import os
import threading
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from interfaces.srv import SetString
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

from servo_controller_msgs.msg import ServoPosition, ServosPosition

from demo_mission.common import LATCHED, icp_2d, scan_to_points, voxel_downsample

ARM_POSES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arm_poses.yaml')
DEFAULT_ARM_POSE = {'id1': 500, 'id2': 765, 'id3': 15, 'id4': 220, 'id5': 500}  # vendor startup pose

DEFAULT_ZONES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arena_zones.yaml')
SCANS_DIR = os.path.join(os.path.dirname(DEFAULT_ZONES_FILE), 'zone_scans')


def wait_future(future, timeout):
    """Wait for a future from inside a callback (we run a MultiThreadedExecutor)."""
    ev = threading.Event()
    future.add_done_callback(lambda _: ev.set())
    return ev.wait(timeout)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def rect_clearance(px, py, hl, hw):
    """Distance from points (robot frame) to an axis-aligned rectangle; negative inside."""
    ex = np.abs(px) - hl
    ey = np.abs(py) - hw
    outside = np.hypot(np.maximum(ex, 0), np.maximum(ey, 0))
    inside = np.minimum(np.maximum(ex, ey), 0)
    return outside + inside


class SkillServer(Node):
    def __init__(self):
        super().__init__('skill_server')
        p = self.declare_parameter
        p('zones_file', DEFAULT_ZONES_FILE)
        p('nav_timeout', 120.0)
        self.hl = p('footprint_half_length', 0.16).value    # measured 32 x 25 cm
        self.hw = p('footprint_half_width', 0.125).value
        self.stage_clearance = p('stage_clearance', 0.10).value  # m, body-to-obstacle for Nav2 goal
        # m, lidar buffer while docking. NOTE: lidar range_min 0.15 m -> blind < ~7.5 cm in front of
        # the body and < ~2.5 cm at the sides, so this only catches obstacles further out.
        self.final_margin = p('final_margin', 0.01).value
        self.dock_tol = p('dock_xy_tolerance', 0.01).value  # approaching from behind, so this is how early it stops
        self.dock_yaw_tol = p('dock_yaw_tolerance', 0.10).value
        self.dock_speed = p('dock_speed', 0.15).value
        self.dock_slow_speed = p('dock_slow_speed', 0.08).value  # within 10 cm
        self.dock_min_speed = p('dock_min_speed', 0.05).value    # below this the motors may stall
        self.dock_timeout = p('dock_timeout', 20.0).value
        self.fine_tol = p('fine_xy_tolerance', 0.005).value      # m
        self.fine_yaw_tol = p('fine_yaw_tolerance', 0.01).value  # rad (~0.6 deg)
        self.fine_max_offset = p('fine_max_offset', 0.15).value  # refuse if scan match says further
        self.fine_iters = p('fine_max_iterations', 15).value
        # AMCL can be a few cm off and the lidar is blind < 7.5 cm in front: the coarse dock stops
        # this far short of the AMCL target and the scan-matched fine dock does the rest.
        self.coarse_standoff = p('coarse_standoff', 0.04).value
        self.fine_speed = p('fine_speed', 0.04).value          # m/s per pulse (raised if it stalls)
        self.fine_max_step = p('fine_max_step', 0.02).value    # m, never command more per pulse

        cb = ReentrantCallbackGroup()
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=cb)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.map = None
        self.scan = None
        self.scan_time = 0.0
        self.lidar_tf = None  # (x, y, yaw) of lidar in base_footprint
        self.docked_at = None  # zone name we are currently docked in
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, LATCHED, callback_group=cb)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, qos_profile_sensor_data,
                                 callback_group=cb)
        self.cmd = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        self.arm_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
        self.drive_pose = p('drive_arm_pose', 'nav').value    # from config/arm_poses.yaml
        self.zone_pose = p('zone_arm_pose', 'default').value  # vendor startup pose
        self.arm_move_s = p('arm_move_s', 2.5).value
        self.arm_state = None  # unknown at start: the first goto always sends the pose
        self.arm_done_at = 0.0
        self.arm_near_dist = p('arm_switch_distance', 0.6).value  # m before staging: arm -> zone pose

        skills = {
            'goto': self.goto,
            'scan_zone': self.not_implemented,
            'pick': self.not_implemented,
            'place_on': self.not_implemented,
            'press_button': self.not_implemented,
        }
        for name, fn in skills.items():
            self.create_service(SetString, f'/skill/{name}',
                                lambda req, res, fn=fn, name=name: self._wrap(name, fn, req, res),
                                callback_group=cb)
        self.get_logger().info(f'skills ready: {list(skills)}')

    def _wrap(self, name, fn, req, res):
        self.get_logger().info(f'[{name}] {req.data!r}')
        try:
            res.success, res.message = fn(req.data.strip())
        except Exception as e:  # never kill the server on a bad call
            self.stop()
            res.success, res.message = False, f'{type(e).__name__}: {e}'
        self.get_logger().info(f'[{name}] -> {res.success} {res.message}')
        return res

    def not_implemented(self, arg):
        return False, 'not implemented yet'

    # ---------------- sensors ----------------
    def _map_cb(self, m):
        a = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        rows, cols = np.nonzero(a >= 65)
        res = m.info.resolution
        o = m.info.origin.position
        self.map = (o.x + (cols + 0.5) * res, o.y + (rows + 0.5) * res, res)
        self.get_logger().info(f'map: {len(rows)} occupied cells')

    def _scan_cb(self, m):
        self.scan = m
        self.scan_time = time.monotonic()

    def robot_pose(self):
        t = self.tf.lookup_transform('map', 'base_footprint', Time())
        tr = t.transform.translation
        return tr.x, tr.y, yaw_of(t.transform.rotation)

    def scan_points_base(self):
        """Current lidar hits in base_footprint (x, y)."""
        if self.scan is None:
            return None
        if self.lidar_tf is None:
            t = self.tf.lookup_transform('base_footprint', self.scan.header.frame_id, Time())
            self.lidar_tf = (t.transform.translation.x, t.transform.translation.y,
                             yaw_of(t.transform.rotation))
        m = self.scan
        r = np.asarray(m.ranges, dtype=float)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < min(m.range_max, 2.0))
        r, a = r[ok], a[ok]
        lx, ly, lyaw = self.lidar_tf
        x = lx + r * np.cos(a + lyaw)
        y = ly + r * np.sin(a + lyaw)
        return x, y

    def stop(self):
        for _ in range(3):
            self.cmd.publish(Twist())
            time.sleep(0.02)

    # ---------------- staging pose from static map ----------------
    def map_clearance(self, x, y, yaw):
        mx, my, res = self.map
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = mx - x, my - y
        near = (np.abs(dx) < 1.0) & (np.abs(dy) < 1.0)
        dx, dy = dx[near], dy[near]
        if len(dx) == 0:
            return 1.0
        px, py = c * dx + s * dy, -s * dx + c * dy
        return float(np.min(rect_clearance(px, py, self.hl, self.hw))) - res / 2

    def staging_pose(self, z):
        """Closest pose (same yaw) whose footprint is >= stage_clearance from map obstacles."""
        x0, y0, yaw = float(z['x']), float(z['y']), float(z['yaw'])
        if self.map is None:
            raise RuntimeError('no /map received yet')
        if self.map_clearance(x0, y0, yaw) >= self.stage_clearance:
            return x0, y0, yaw, False
        best = None
        for r in np.arange(0.02, 0.61, 0.02):
            for th in np.linspace(-math.pi, math.pi, 48, endpoint=False):
                x, y = x0 + r * math.cos(th), y0 + r * math.sin(th)
                if self.map_clearance(x, y, yaw) >= self.stage_clearance:
                    best = (x, y)
                    break
            if best:
                break
        if best is None:
            raise RuntimeError('no staging pose within 0.6 m with enough clearance')
        return best[0], best[1], yaw, True

    # ---------------- Nav2 ----------------
    def nav_to(self, x, y, yaw, near_cb=None, near_dist=0.6):
        if not self.nav.wait_for_server(timeout_sec=5.0):
            return False, 'navigate_to_pose action server not available (is navigation running?)'
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z = math.sin(yaw / 2.0)
        ps.pose.orientation.w = math.cos(yaw / 2.0)
        goal.pose = ps
        fired = []

        def feedback(fb):
            d = fb.feedback.distance_remaining
            if near_cb is not None and not fired and 0.0 < d < near_dist:
                fired.append(d)
                near_cb()

        send = self.nav.send_goal_async(goal, feedback_callback=feedback)
        if not wait_future(send, 10.0) or not send.result().accepted:
            return False, 'goal rejected'
        handle = send.result()
        result = handle.get_result_async()
        timeout = self.get_parameter('nav_timeout').value
        if not wait_future(result, timeout):
            handle.cancel_goal_async()
            return False, f'nav timeout after {timeout:.0f}s'
        status = result.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            return True, 'ok'
        return False, f'navigation ended with status {status}'

    # ---------------- straight-line creep with 1 cm lidar buffer ----------------
    def creep_to(self, gx, gy, gyaw):
        t0 = time.time()
        dt_pred = 0.3
        while rclpy.ok():
            if time.time() - t0 > self.dock_timeout:
                self.stop()
                return False, 'dock timeout'
            x, y, yaw = self.robot_pose()
            ex, ey, eyaw = gx - x, gy - y, wrap(gyaw - yaw)
            d = math.hypot(ex, ey)
            if d < self.dock_tol and abs(eyaw) < self.dock_yaw_tol:
                self.stop()
                return True, f'{d * 100:.1f} cm, {math.degrees(eyaw):.0f} deg off'
            # goal error in robot frame
            c, s = math.cos(yaw), math.sin(yaw)
            bx, by = c * ex + s * ey, -s * ex + c * ey
            vmax = self.dock_slow_speed if d < 0.10 else self.dock_speed
            v = 0.0 if d < self.dock_tol else min(vmax, max(self.dock_min_speed, 1.0 * d))
            vx, vy = (bx / d * v, by / d * v) if d > 1e-6 else (0.0, 0.0)
            wz = max(-0.4, min(0.4, 1.5 * eyaw)) if abs(eyaw) >= self.dock_yaw_tol * 0.5 else 0.0
            # lidar check: predicted pose after dt_pred, footprint + final_margin
            pts = self.scan_points_base()
            if pts is not None:
                px, py = pts
                cur = rect_clearance(px, py, self.hl, self.hw)
                body = cur > 0.0  # points inside the footprint are the robot itself
                if body.any():
                    px, py, cur = px[body], py[body], cur[body]
                    th = wz * dt_pred
                    tx, ty = vx * dt_pred, vy * dt_pred
                    # points in the predicted robot frame
                    qx, qy = px - tx, py - ty
                    cq, sq = math.cos(-th), math.sin(-th)
                    qx, qy = cq * qx - sq * qy, sq * qx + cq * qy
                    nxt = rect_clearance(qx, qy, self.hl, self.hw)
                    bad = (nxt < self.final_margin) & (nxt < cur - 1e-3)
                    if bad.any():
                        self.stop()
                        return False, (f'blocked {d * 100:.1f} cm from target '
                                       f'(obstacle {np.min(nxt[bad]) * 100:.1f} cm from body)')
            tw = Twist()
            tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
            self.cmd.publish(tw)
            time.sleep(0.05)
        self.stop()
        return False, 'shutdown'

    # ---------------- fine dock: scan matching to the recorded reference scan ----------------
    def fresh_points(self, n=2, settle=0.25):
        """Points from n scans that started after the robot stopped (base frame)."""
        t0 = time.monotonic() + settle
        scans, last = [], None
        deadline = t0 + 3.0
        while len(scans) < n and time.monotonic() < deadline:
            time.sleep(0.02)
            m = self.scan
            if m is not None and self.scan_time > t0 and m is not last:
                scans.append(m)
                last = m
        if not scans:
            return None
        if self.lidar_tf is None:
            self.scan_points_base()
        return voxel_downsample(np.vstack([scan_to_points(m, self.lidar_tf) for m in scans]), 0.01)

    def fine_dock(self, zone):
        path = os.path.join(SCANS_DIR, f'{zone}.npy')
        if not os.path.exists(path):
            return True, 'no reference scan (re-record zone for mm docking)'
        ref = np.load(path).astype(float)
        gain, last_d = 1.0, None
        for it in range(int(self.fine_iters)):
            cur = self.fresh_points()
            if cur is None:
                return False, 'fine dock: no scan'
            x, y, th, rmse, frac = icp_2d(cur, ref)
            if rmse > 0.03 or frac < 0.5:
                return False, f'fine dock: poor scan match (rmse {rmse * 100:.1f} cm, {frac:.0%} inliers)'
            # robot is at (x, y, th) in the zone frame; target is the zone origin
            c, s = math.cos(th), math.sin(th)
            ex, ey = c * -x + s * -y, -s * -x + c * -y
            d, eyaw = math.hypot(ex, ey), -th
            self.get_logger().info(f'[fine] it {it}: {d * 1000:.1f} mm, {math.degrees(eyaw):.2f} deg '
                                   f'(rmse {rmse * 1000:.1f} mm, {frac:.0%})')
            if d > self.fine_max_offset:
                return False, f'fine dock: scan match says {d * 100:.0f} cm away (wrong spot?)'
            if d < self.fine_tol and abs(eyaw) < self.fine_yaw_tol:
                return True, f'fine {d * 1000:.0f} mm, {math.degrees(eyaw):.1f} deg in {it} steps'
            # stall handling: if the last pulse barely moved us, go faster (same distance, shorter time)
            if last_d is not None and d > 0.9 * last_d:
                gain = min(2.0, gain * 1.4)
            else:
                gain = 1.0
            last_d = d
            # one short pulse covering at most min(error, fine_max_step): never overshoots on purpose
            step = min(d, self.fine_max_step)
            v = self.fine_speed * gain
            T = max(step / v if d >= self.fine_tol else 0.0, abs(eyaw) / 0.3 if abs(eyaw) >= self.fine_yaw_tol else 0.0, 0.05)
            vx, vy = (ex / d * step / T, ey / d * step / T) if d >= self.fine_tol else (0.0, 0.0)
            wz = eyaw / T if abs(eyaw) >= self.fine_yaw_tol else 0.0
            tw = Twist()
            tw.linear.x, tw.linear.y, tw.angular.z = float(vx), float(vy), float(wz)
            t_end = time.monotonic() + T
            while time.monotonic() < t_end:
                self.cmd.publish(tw)
                time.sleep(0.05)
            self.stop()
        return False, f'fine dock: not converged after {self.fine_iters} steps (last {last_d * 1000:.0f} mm)'

    # ---------------- goto ----------------
    def load_zones(self):
        path = self.get_parameter('zones_file').value
        with open(path) as f:
            return (yaml.safe_load(f) or {}).get('zones', {}) or {}

    # ---------------- arm poses (through /servo_controller, so TF stays in sync) ----------------
    def arm_to(self, name, wait=True):
        if name == self.arm_state:
            return True, 'arm already in ' + name
        if name == 'default':
            servos = DEFAULT_ARM_POSE
        else:
            try:
                servos = (yaml.safe_load(open(ARM_POSES_FILE)) or {})[name]['servos']
            except Exception as e:
                return False, f'arm pose {name!r} not found in {ARM_POSES_FILE}: {e}'
        msg = ServosPosition()
        msg.duration = float(self.arm_move_s)
        msg.position_unit = 'pulse'
        for i in range(1, 6):   # servos 1-5 only: never the gripper (a held cube stays held)
            p = int(servos[f'id{i}'])
            if not 0 <= p <= 1000:
                return False, f'arm pose {name} servo {i}={p} outside 0..1000'
            msg.position.append(ServoPosition(id=i, position=float(p)))
        self.arm_pub.publish(msg)
        self.get_logger().info(f'[arm] -> {name} ({self.arm_move_s:.1f} s{"" if wait else ", robot keeps moving"})')
        self.arm_state = name
        self.arm_done_at = time.time() + self.arm_move_s + 0.3
        if wait:
            self.arm_wait()
        return True, 'arm ' + name

    def arm_wait(self):
        """Block until the last arm move has finished (no-op if it already has)."""
        left = self.arm_done_at - time.time()
        if left > 0:
            time.sleep(left)
        return max(0.0, left)

    def goto(self, zone):
        zones = self.load_zones()  # re-read each call so re-recorded zones apply immediately
        if zone not in zones:
            return False, f'unknown zone {zone!r}; known: {sorted(zones)}'
        t0 = time.time()
        steps = []

        # arm to the driving pose: camera looks backward, covering the lidar's blind rear
        # (sweep checked collision-free with arm.path_free; never > 3 mm past the front edge)
        ok, msg = self.arm_to(self.drive_pose, wait=False)   # swings while we undock / drive off
        if not ok:
            return False, msg

        # 0. undock from the zone we're in, so Nav2 doesn't start inside its buffer
        if self.docked_at and self.docked_at in zones and self.docked_at != zone:
            sx, sy, syaw, staged = self.staging_pose(zones[self.docked_at])
            if staged:
                ok, msg = self.creep_to(sx, sy, syaw)
                steps.append(f'undock {self.docked_at}: {msg}')
                if not ok:
                    return False, '; '.join(steps)
        self.docked_at = None

        # 1. Nav2 to the staging pose (or straight to the zone if it is already clear)
        z = zones[zone]
        sx, sy, syaw, staged = self.staging_pose(z)
        if staged:
            self.get_logger().info(
                f'[goto] staging {math.hypot(sx - z["x"], sy - z["y"]) * 100:.0f} cm from {zone}')
        # arm back to the zone pose WHILE approaching (camera obstacles pause by themselves once the
        # arm leaves 'nav'); started arm_switch_distance before the staging pose, so no stop for it
        ok, msg = self.nav_to(sx, sy, syaw, near_cb=lambda: self.arm_to(self.zone_pose, wait=False),
                              near_dist=self.arm_near_dist)
        if not ok:
            return False, f'nav to {"staging of " if staged else ""}{zone}: {msg}'
        steps.append(f'nav {time.time() - t0:.1f}s')
        self.arm_to(self.zone_pose, wait=False)   # no-op if already triggered (short trips)

        # 2. dock: final straight approach with a 1 cm lidar buffer
        if staged:
            # stop coarse_standoff short of the AMCL target along the approach line
            zx, zy = float(z['x']), float(z['y'])
            ax, ay = zx - sx, zy - sy
            al = math.hypot(ax, ay)
            back = min(self.coarse_standoff, al)
            cx, cy = (zx - ax / al * back, zy - ay / al * back) if al > 1e-6 else (zx, zy)
            ok, msg = self.creep_to(cx, cy, float(z['yaw']))
            steps.append(f'dock: {msg}')
            if not ok:
                return False, f'{zone}: ' + '; '.join(steps)
            self.docked_at = zone
        # 3. fine dock: scan matching to the reference scan (mm, independent of AMCL).
        # The reference scans were recorded in the zone arm pose: make sure it has arrived.
        waited = self.arm_wait()
        if waited > 0.05:
            steps.append(f'waited {waited:.1f}s for arm')
        ok, msg = self.fine_dock(zone)
        steps.append(msg)
        if not ok:
            return False, f'{zone}: ' + '; '.join(steps)
        return True, f'reached {zone} in {time.time() - t0:.1f}s (' + '; '.join(steps) + ')'


def main():
    rclpy.init()
    node = SkillServer()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    try:
        node.stop()          # may fail if Ctrl+C already shut ROS down
    except Exception:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
