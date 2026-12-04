#!/usr/bin/env python3
"""Measure the JetRover's real top speed / acceleration.

Odometry on this robot is integrated from the *commanded* cmd_vel (no encoders),
so Nav2 limits above what the motors can deliver make odometry lie. This script
commands steps of increasing speed and measures what really happened:
  x / y : lidar distance to the wall ahead (x) or to the left (y)
  yaw   : IMU gyro z

Usage (navigation or slam launch running, so /scan, /imu and the base are up;
Nav2 must NOT be driving):
  python3 speed_test.py x     # face the far wall along the long axis, >= 2.5 m free ahead
  python3 speed_test.py y     # >= 1.3 m free on the robot's LEFT
  python3 speed_test.py yaw   # 0.5 m clear all around
Ctrl+C stops the robot at any time.
"""
import math
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import Buffer, TransformListener

TESTS = {
    # axis: (speeds to try, run time cap s, max travel m)
    'x': ([0.4, 0.6, 0.8, 1.0, 1.2, 1.5], 1.6, 1.5),
    'y': ([0.3, 0.45, 0.6, 0.8, 1.0], 1.2, 0.8),
    'yaw': ([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], 2.0, None),
}
STOP_DIST = 0.40  # m, abort if the wall gets this close in the travel direction
RETURN_SPEED = 0.25


class SpeedTest(Node):
    def __init__(self):
        super().__init__('speed_test')
        self.pub = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        self.scan = None
        self.gyro = []  # (t, wz)
        self.create_subscription(LaserScan, '/scan', self._scan, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu', self._imu, qos_profile_sensor_data)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.lidar_yaw = None
        self.imu_R = None  # IMU is mounted upside down; rotate gyro into base frame

    def _scan(self, m):
        self.scan = (time.monotonic(), m)

    def _imu(self, m):
        if self.imu_R is None:
            try:
                q = self.tf.lookup_transform('base_footprint', m.header.frame_id, rclpy.time.Time()).transform.rotation
                x, y, z, w = q.x, q.y, q.z, q.w
                # rotation matrix imu->base; we only need its last row (base z)
                self.imu_R = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
            except Exception:
                return
        av = m.angular_velocity
        self.gyro.append((time.monotonic(), float(self.imu_R @ np.array([av.x, av.y, av.z]))))
        if len(self.gyro) > 2000:
            self.gyro = self.gyro[-1000:]

    def spin_for(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.01)

    def send(self, vx=0.0, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pub.publish(t)

    def stop(self):
        for _ in range(5):
            self.send()
            self.spin_for(0.02)

    def range_at(self, base_angle, half_width=math.radians(4)):
        """Median lidar range in the robot-frame direction base_angle (rad)."""
        if self.scan is None or self.lidar_yaw is None:
            return None
        _, m = self.scan
        a = math.atan2(math.sin(base_angle - self.lidar_yaw), math.cos(base_angle - self.lidar_yaw))
        angles = m.angle_min + np.arange(len(m.ranges)) * m.angle_increment
        d = np.abs(np.arctan2(np.sin(angles - a), np.cos(angles - a)))
        r = np.asarray(m.ranges)[d < half_width]
        r = r[np.isfinite(r) & (r > m.range_min) & (r < m.range_max)]
        return float(np.median(r)) if len(r) >= 2 else None

    def wait_ready(self):
        while rclpy.ok() and (self.scan is None or self.lidar_yaw is None or self.imu_R is None):
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.lidar_yaw is None:
                try:
                    tr = self.tf.lookup_transform('base_footprint', self.scan[1].header.frame_id if self.scan else 'lidar_frame', rclpy.time.Time())
                    q = tr.transform.rotation
                    self.lidar_yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                except Exception:
                    pass
        print(f'lidar yaw in base frame: {math.degrees(self.lidar_yaw):.0f} deg, IMU z -> base z factor {self.imu_R[2]:+.2f}')

    # ---------- linear (x forward, or y left) ----------
    def linear_run(self, axis, v, t_cap, max_travel):
        ang = 0.0 if axis == 'x' else math.pi / 2  # wall we drive towards
        d0 = self.range_at(ang)
        if d0 is None:
            print('  no lidar reading in travel direction, abort'); return None
        T = min(t_cap, max_travel / v)
        if d0 - v * T - 0.25 < STOP_DIST:
            print(f'  only {d0:.2f} m free, need {v*T + STOP_DIST + 0.25:.2f} m for {v} m/s: stopping test here')
            return None
        samples = []
        last_stamp = None
        t0 = time.monotonic()
        aborted = False
        while time.monotonic() - t0 < T:
            self.send(vx=v if axis == 'x' else 0.0, vy=v if axis == 'y' else 0.0)
            self.spin_for(0.05)
            if self.scan[0] != last_stamp:
                last_stamp = self.scan[0]
                r = self.range_at(ang)
                if r is not None:
                    samples.append((self.scan[0] - t0, d0 - r))
                    if r < STOP_DIST:
                        aborted = True
                        break
        cmd_time = time.monotonic() - t0
        self.stop()
        self.spin_for(1.0)
        d_end = self.range_at(ang)
        travelled = d0 - d_end
        # steady-state speed: slope over the 2nd half of the commanded window
        s = np.array([p for p in samples if cmd_time * 0.5 <= p[0] <= cmd_time])
        steady = float(np.polyfit(s[:, 0], s[:, 1], 1)[0]) if len(s) >= 3 else float('nan')
        # time to reach 90% of steady speed, from distance-vs-time
        t90 = float('nan')
        if len(samples) >= 4 and steady == steady:
            arr = np.array(samples)
            vel = np.diff(arr[:, 1]) / np.diff(arr[:, 0])
            idx = np.where(vel >= 0.9 * steady)[0]
            if len(idx):
                t90 = float(arr[idx[0] + 1, 0])
        res = dict(cmd=v, steady=steady, ratio=steady / v, travelled=travelled,
                   commanded=v * cmd_time, t90=t90, aborted=aborted)
        print(f'  cmd {v:.2f} m/s -> steady {steady:.2f} m/s ({100*steady/v:.0f}%), '
              f'travelled {travelled:.2f} m vs commanded {v*cmd_time:.2f} m, '
              f'~90% speed after {t90:.2f} s' + ('  [ABORTED: too close]' if aborted else ''))
        # drive back to the start
        t0 = time.monotonic()
        while rclpy.ok() and time.monotonic() - t0 < 15:
            r = self.range_at(ang)
            if r is not None and r >= d0 - 0.02:
                break
            back = self.range_at(ang + math.pi)
            if back is not None and back < STOP_DIST:
                print('  wall behind, stopped return early'); break
            self.send(vx=-RETURN_SPEED if axis == 'x' else 0.0, vy=-RETURN_SPEED if axis == 'y' else 0.0)
            self.spin_for(0.05)
        self.stop()
        self.spin_for(0.8)
        return res

    # ---------- rotation ----------
    def yaw_run(self, w, T):
        self.gyro.clear()
        t0 = time.monotonic()
        while time.monotonic() - t0 < T:
            self.send(wz=w)
            self.spin_for(0.05)
        self.stop()
        g = [(t - t0, z) for t, z in self.gyro if t >= t0]
        self.spin_for(0.5)
        g = np.array(g)
        steady = float(np.mean(g[g[:, 0] >= T * 0.5, 1])) if len(g) else float('nan')
        idx = np.where(g[:, 1] * np.sign(w) >= 0.9 * abs(steady))[0] if len(g) else []
        t90 = float(g[idx[0], 0]) if len(idx) else float('nan')
        print(f'  cmd {w:.2f} rad/s -> steady {steady:.2f} rad/s ({100*steady/w:.0f}%), ~90% after {t90:.2f} s')
        # undo the rotation
        self.yaw_back(steady * T)
        return dict(cmd=w, steady=steady, ratio=steady / w, t90=t90)

    def yaw_back(self, angle):
        """Rotate back by roughly -angle using gyro integration."""
        self.gyro.clear()
        acc, last = 0.0, None
        t0 = time.monotonic()
        while rclpy.ok() and abs(acc) < abs(angle) % (2 * math.pi) and time.monotonic() - t0 < 10:
            self.send(wz=-1.0 * np.sign(angle))
            self.spin_for(0.02)
            for t, z in self.gyro:
                if last is not None and t > last:
                    acc += z * (t - last)
                last = t if last is None or t > last else last
            self.gyro.clear()
        self.stop()
        self.spin_for(0.5)


def main():
    axis = sys.argv[1] if len(sys.argv) > 1 else 'x'
    if axis not in TESTS:
        sys.exit(__doc__)
    speeds, t_cap, max_travel = TESTS[axis]
    rclpy.init()
    n = SpeedTest()
    results = []
    try:
        n.wait_ready()
        print(f'Testing {axis}. Ctrl+C to stop the robot.')
        for v in speeds:
            r = n.yaw_run(v, t_cap) if axis == 'yaw' else n.linear_run(axis, v, t_cap, max_travel)
            if r is None:
                break
            results.append(r)
            if r['ratio'] < 0.85:
                print('  motors saturated (<85% of command); stopping here.')
                break
    except KeyboardInterrupt:
        pass
    finally:
        n.stop()
        if results:
            ok = [r for r in results if r['ratio'] >= 0.9]
            unit = 'rad/s' if axis == 'yaw' else 'm/s'
            print('\nSUMMARY', axis)
            for r in results:
                print(f"  cmd {r['cmd']:.2f} -> real {r['steady']:.2f} {unit} ({100*r['ratio']:.0f}%), t90 {r['t90']:.2f} s")
            top = max(r['steady'] for r in results)
            print(f'  highest real speed seen: {top:.2f} {unit}')
            if ok:
                print(f"  highest command tracked >=90%: {max(r['cmd'] for r in ok):.2f} {unit}")
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
