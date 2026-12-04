"""Scale Nav2 velocity commands to what the mecanum wheels can do, and slow down near the goal.

Why: the vendor driver caps /cmd_vel at 0.2 m/s / 0.5 rad/s (it treats it as the phone app),
and odometry is integrated from the *commanded* velocity (no encoders). MPPI treats vx, vy, wz
as independent, but each wheel needs |vx| + |vy| + k*|wz| and the motors cap near 0.54 m/s
(measured with scripts/speed_test.py). A command over the cap gets clipped per wheel by the
firmware, so the robot moves slower (and in a different direction) than odometry believes.

1. Wheel limit: scale the whole Twist by one factor so no wheel exceeds wheel_max and
   |wz| <= wz_max. Direction is kept, the command is feasible, odometry stays honest.
2. Goal approach: goal = last pose of /plan, robot = TF map->base_footprint.
   Within slow_radius the linear speed is capped at approach_speed. Outside it a braking curve
   v <= sqrt(approach_speed^2 + 2*approach_decel*(d - slow_radius)) makes sure the robot can
   actually be at approach_speed when it crosses slow_radius.

  sub: cmd_vel_nav_smoothed  (velocity_smoother output, remapped in navigation_base.launch.py)
       plan                  (nav_msgs/Path from the planner)
  pub: /controller/cmd_vel   (uncapped driver input)
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
import time

import numpy as np
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


class WheelLimiter(Node):
    def __init__(self):
        super().__init__('wheel_limiter')
        p = self.declare_parameter
        self.wheel_max = p('wheel_max', 0.52).value          # m/s per wheel; measured ceiling 0.54
        self.wz_max = p('wz_max', 1.0).value                 # rad/s; measured ceiling ~1.1
        self.k = p('half_wheelbase_plus_track', (0.216 + 0.195) / 2).value  # controller/mecanum.py
        self.slow_radius = p('slow_radius', 0.10).value      # m
        self.approach_speed = p('approach_speed', 0.08).value  # m/s inside slow_radius
        self.approach_decel = p('approach_decel', 1.0).value   # m/s^2 for the braking curve
        self.global_frame = p('global_frame', 'map').value
        self.base_frame = p('base_frame', 'base_footprint').value

        # --- gap assist (live lidar, not the map: AMCL/odom + cell rounding eat a 5 cm margin) ---
        self.half_len = p('half_length', 0.16).value          # robot 32 x 25 cm
        self.half_wid = p('half_width', 0.125).value
        self.gap_clear = p('gap_side_clearance', 0.08).value  # gap if left+right spare < 2x this
        self.gap_speed = p('gap_speed', 0.12).value           # m/s linear cap inside a gap
        self.gap_wz = p('gap_wz', 0.3).value                  # rad/s cap inside a gap
        self.center_gain = p('gap_center_gain', 2.0).value    # vy per metre of left/right imbalance
        self.center_max = p('gap_center_max', 0.06).value     # m/s
        self.side_stop = p('side_stop', 0.015).value          # never move sideways toward < 1.5 cm
        self.sides = None   # (clear_left, clear_right, t)

        self.goal = None
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        self.create_subscription(Twist, 'cmd_vel_nav_smoothed', self.cb, 1)
        self.create_subscription(Path, 'plan', self.plan_cb, 1)
        # /scan_raw: the vendor filter on /scan drops everything < 0.2 m, i.e. exactly the gap walls
        self.lidar_tf = None
        self.create_subscription(LaserScan, '/scan_raw', self.scan_cb, qos_profile_sensor_data)
        self.in_gap = False
        self.n_scaled = 0
        self.get_logger().info(
            f'wheel_max {self.wheel_max} m/s, wz_max {self.wz_max} rad/s, '
            f'{self.approach_speed} m/s within {self.slow_radius} m of goal')

    def scan_cb(self, m):
        if self.lidar_tf is None:
            try:
                t = self.tf.lookup_transform(self.base_frame, m.header.frame_id, Time())
            except Exception:
                return
            q = t.transform.rotation
            self.lidar_tf = (t.transform.translation.x, t.transform.translation.y,
                             math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        lx, ly, lyaw = self.lidar_tf
        r = np.asarray(m.ranges, dtype=np.float32)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > m.range_min) & (r < 1.0)
        x = lx + r[ok] * np.cos(a[ok] + lyaw)
        y = ly + r[ok] * np.sin(a[ok] + lyaw)
        # points beside the body (plus 10 cm ahead/behind), outside the footprint
        band = (np.abs(x) < self.half_len + 0.10) & (np.abs(y) > self.half_wid)
        left, right = y[band & (y > 0)], y[band & (y < 0)]
        cl = float(left.min() - self.half_wid) if len(left) else 9.0
        cr = float(-right.max() - self.half_wid) if len(right) else 9.0
        self.sides = (cl, cr, time.monotonic())

    def plan_cb(self, m):
        if m.poses:
            g = m.poses[-1].pose.position
            self.goal = (g.x, g.y)

    def goal_dist(self):
        if self.goal is None:
            return None
        try:
            t = self.tf.lookup_transform(self.global_frame, self.base_frame, Time(),
                                         timeout=Duration(seconds=0.0))
        except Exception:
            return None
        return math.hypot(self.goal[0] - t.transform.translation.x,
                          self.goal[1] - t.transform.translation.y)

    def cb(self, m):
        vx, vy, wz = m.linear.x, m.linear.y, m.angular.z
        reason = ''
        # 1. wheel limit
        wheel = abs(vx) + abs(vy) + self.k * abs(wz)
        s = 1.0
        if wheel > self.wheel_max:
            s = self.wheel_max / wheel
            reason = f'wheel {wheel:.2f}'
        if abs(wz) * s > self.wz_max:
            s = self.wz_max / abs(wz)
            reason = f'wz {wz:.2f}'
        vx, vy, wz = vx * s, vy * s, wz * s
        # 2. goal approach (linear only; rotation untouched)
        d = self.goal_dist()
        v = math.hypot(vx, vy)
        if d is not None and v > 1e-6:
            if d <= self.slow_radius:
                cap = self.approach_speed
            else:
                cap = math.sqrt(self.approach_speed ** 2
                                + 2.0 * self.approach_decel * (d - self.slow_radius))
            if v > cap:
                vx, vy = vx * cap / v, vy * cap / v
                reason += f' goal {d:.3f} m cap {cap:.2f}'
        # 3. gap assist: obstacles close on BOTH sides -> slow, centre on the live lidar, and never
        #    slide toward a side that is almost touching
        if self.sides is not None and time.monotonic() - self.sides[2] < 0.5:
            cl, cr, _ = self.sides
            gap = cl + cr < 2 * self.gap_clear   # total spare width (gap minus robot width) < 16 cm
            if gap != self.in_gap:
                self.get_logger().info(f'gap assist {"ON" if gap else "off"} (left {cl * 100:.1f} cm, right {cr * 100:.1f} cm)')
                self.in_gap = gap
            moving = math.hypot(vx, vy) > 1e-3 or abs(wz) > 1e-3
            if gap and moving:
                v = math.hypot(vx, vy)
                if v > self.gap_speed:
                    vx, vy = vx * self.gap_speed / v, vy * self.gap_speed / v
                wz = max(-self.gap_wz, min(self.gap_wz, wz))
                # +y = left: move toward the side with more room
                vy += max(-self.center_max, min(self.center_max, self.center_gain * (cl - cr) / 2.0))
                reason += f' gap L{cl * 100:.0f}/R{cr * 100:.0f} cm'
            if vy > 0 and cl < self.side_stop:
                vy = 0.0
                reason += ' left blocked'
            if vy < 0 and cr < self.side_stop:
                vy = 0.0
                reason += ' right blocked'
        if reason:
            self.n_scaled += 1
            if self.n_scaled % 40 == 1:
                self.get_logger().info(
                    f'limited ({m.linear.x:.2f}, {m.linear.y:.2f}, {m.angular.z:.2f}) -> '
                    f'({vx:.2f}, {vy:.2f}, {wz:.2f}):{reason}')
        out = Twist()
        out.linear.x, out.linear.y, out.angular.z = vx, vy, wz
        self.pub.publish(out)


def main():
    rclpy.init()
    n = WheelLimiter()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.pub.publish(Twist())
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
