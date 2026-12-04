"""Last stage before the motors: wheel limits, slow goal approach, and GAP MODE.

Why: the vendor driver caps /cmd_vel at 0.2 m/s / 0.5 rad/s (it treats it as the phone app),
and odometry is integrated from the *commanded* velocity (no encoders). MPPI treats vx, vy, wz
as independent, but each wheel needs |vx| + |vy| + k*|wz| and the motors cap near 0.54 m/s
(measured with scripts/speed_test.py). A command over the cap gets clipped per wheel by the
firmware, so the robot moves slower (and in a different direction) than odometry believes.

1. Wheel limit: scale the whole Twist by one factor so no wheel exceeds wheel_max and
   |wz| <= wz_max. Direction is kept, the command is feasible, odometry stays honest.
2. Goal approach: goal = last pose of /plan, robot = TF map->base_footprint.
   Within slow_radius the linear speed is capped at approach_speed, with a braking curve before it.
3. GAP MODE (live lidar, not the map: AMCL/odom + cell rounding eat the ~5 cm per side a 35 cm
   gap leaves the 25 cm-wide robot). While Nav2 drives forward, if the lidar sees obstacles on BOTH
   sides 0.17-0.55 m ahead with an opening narrower than gap_trigger_width:
     ALIGN  stop forward motion, slide + rotate until centred on the opening and square to it
     DRIVE  straight through at gap_speed, still centring on the live edges / side clearances
     EXIT   when nothing is ahead or beside any more, exit_dist further, then back to Nav2
   An opening <= robot width + min_margin is refused (robot holds, Nav2 can replan).
   Nav2's commands are ignored while gap mode runs.
4. Always: never slide sideways toward a side closer than side_stop.

  sub: cmd_vel_nav_smoothed  (velocity_smoother output, remapped in navigation_base.launch.py)
       plan                  (nav_msgs/Path from the planner)
       /scan_raw             (unfiltered: the vendor /scan filter drops everything < 0.2 m)
  pub: /controller/cmd_vel   (uncapped driver input)
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def clip(v, lim):
    return max(-lim, min(lim, v))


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

        # --- gap mode ---
        self.half_len = p('half_length', 0.16).value          # robot 32 x 25 cm
        self.half_wid = p('half_width', 0.125).value
        self.gap_enable = p('gap_mode', True).value
        self.win = (p('gap_window_near', 0.17).value, p('gap_window_far', 0.55).value)  # m ahead
        self.trigger_w = p('gap_trigger_width', 0.48).value   # openings narrower than this -> gap mode
        self.min_margin = p('gap_min_margin', 0.03).value     # opening must be > 2*half_wid + this
        self.align_tol = p('gap_align_tol', 0.015).value      # m centring before driving
        self.align_ang = math.radians(p('gap_align_deg', 3.0).value)
        self.gap_speed = p('gap_speed', 0.10).value           # m/s through the gap
        self.exit_dist = p('gap_exit_dist', 0.25).value       # m driven after the gap is behind
        self.gap_timeout = p('gap_timeout', 20.0).value
        self.side_stop = p('side_stop', 0.015).value          # never slide toward < 1.5 cm

        self.front = None   # (width, centre_y, heading_err, t) of the opening ahead, or None
        self.sides = None   # (clear_left, clear_right, t)
        self.state, self.t_state, self.t_exit = 'NAV', 0.0, None

        self.goal = None
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        self.create_subscription(Twist, 'cmd_vel_nav_smoothed', self.cb, 1)
        self.create_subscription(Path, 'plan', self.plan_cb, 1)
        self.lidar_tf = None
        self.create_subscription(LaserScan, '/scan_raw', self.scan_cb, qos_profile_sensor_data)
        self.n_scaled = 0
        self.get_logger().info(
            f'wheel_max {self.wheel_max} m/s, wz_max {self.wz_max} rad/s, '
            f'{self.approach_speed} m/s within {self.slow_radius} m of goal; gap mode '
            f'{"ON" if self.gap_enable else "off"} (< {self.trigger_w * 100:.0f} cm)')

    # ---------------- lidar ----------------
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
        ok = np.isfinite(r) & (r > m.range_min) & (r < 1.2)
        x = lx + r[ok] * np.cos(a[ok] + lyaw)
        y = ly + r[ok] * np.sin(a[ok] + lyaw)
        now = time.monotonic()
        # beside the body: clearance from the footprint sides
        band = (np.abs(x) < self.half_len + 0.10) & (np.abs(y) > self.half_wid)
        left, right = y[band & (y > 0)], y[band & (y < 0)]
        cl = float(left.min() - self.half_wid) if len(left) else 9.0
        cr = float(-right.max() - self.half_wid) if len(right) else 9.0
        self.sides = (cl, cr, now)
        # ahead: the opening the robot is heading into (edges = nearest points left/right of centre)
        w0, w1 = self.win
        ah = (x > w0) & (x < w1) & (np.abs(y) < 0.40)
        xl, yl = x[ah & (y > 0)], y[ah & (y > 0)]
        xr, yr = x[ah & (y <= 0)], y[ah & (y <= 0)]
        if len(yl) and len(yr):
            il, ir = int(np.argmin(yl)), int(np.argmax(yr))
            pl, pr = (xl[il], yl[il]), (xr[ir], yr[ir])
            width = pl[1] - pr[1]
            centre = (pl[1] + pr[1]) / 2.0
            # drive direction = normal of the edge-to-edge segment (pointing away from the robot)
            vx, vy = pl[0] - pr[0], pl[1] - pr[1]
            herr = math.atan2(-vx, vy)          # 0 when the edges are side by side
            self.front = (float(width), float(centre), float(herr), now)
        else:
            self.front = None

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

    # ---------------- gap mode ----------------
    def set_state(self, s, why=''):
        if s != self.state:
            self.get_logger().info(f'gap mode {self.state} -> {s} {why}')
        self.state, self.t_state = s, time.monotonic()
        if s != 'EXIT':
            self.t_exit = None

    def gap_cmd(self, vx_nav, vy_nav):
        """Return (vx, vy, wz) while gap mode is active, or None to let Nav2 drive."""
        now = time.monotonic()
        fresh = lambda t: t is not None and now - t[-1] < 0.5   # noqa: E731
        front = self.front if fresh(self.front) else None
        sides = self.sides if fresh(self.sides) else None
        need = 2 * self.half_wid + self.min_margin

        if self.state == 'NAV':
            forward = vx_nav > 0.02 and vx_nav > abs(vy_nav)
            if not (self.gap_enable and forward and front and front[0] < self.trigger_w):
                return None
            if front[0] <= need:
                self.get_logger().warn(f'gap {front[0] * 100:.0f} cm too narrow (need > {need * 100:.0f} cm): holding',
                                       throttle_duration_sec=2)
                return (0.0, 0.0, 0.0)
            self.set_state('ALIGN', f'(opening {front[0] * 100:.1f} cm, off-centre {front[1] * 100:+.1f} cm, '
                                    f'{math.degrees(front[2]):+.1f} deg)')
        if now - self.t_state > self.gap_timeout:
            self.set_state('NAV', '(timeout)')
            return None

        if self.state == 'ALIGN':
            if front is None:            # lost the edges: just go on carefully
                self.set_state('DRIVE', '(edges lost while aligning)')
            else:
                w, c, h, _ = front
                if abs(c) < self.align_tol and abs(h) < self.align_ang:
                    self.set_state('DRIVE', f'(centred {c * 100:+.1f} cm, {math.degrees(h):+.1f} deg)')
                else:
                    return (0.0, clip(1.5 * c, 0.06), clip(1.5 * h, 0.3))

        if self.state == 'DRIVE':
            vy, wz = 0.0, 0.0
            beside = sides and sides[0] + sides[1] < 2 * 0.08
            if front is not None and front[0] < self.trigger_w:
                vy, wz = clip(1.5 * front[1], 0.04), clip(1.0 * front[2], 0.2)
            elif beside:
                vy = clip(1.5 * (sides[0] - sides[1]) / 2.0, 0.04)
            else:
                self.set_state('EXIT', '(gap behind)')
                self.t_exit = now
            if self.state == 'DRIVE':
                return (self.gap_speed, vy, wz)

        if self.state == 'EXIT':
            if now - self.t_exit < self.exit_dist / self.gap_speed:
                return (self.gap_speed, 0.0, 0.0)
            self.set_state('NAV', '(through)')
        return None

    # ---------------- main ----------------
    def cb(self, m):
        vx, vy, wz = m.linear.x, m.linear.y, m.angular.z
        reason = ''
        gap = self.gap_cmd(vx, vy)
        if gap is not None:
            vx, vy, wz = gap
            reason = f' gap {self.state}'
        else:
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
        # 4. never slide toward a side that is almost touching
        if self.sides is not None and time.monotonic() - self.sides[2] < 0.5:
            cl, cr, _ = self.sides
            if vy > 0 and cl < self.side_stop:
                vy, reason = 0.0, reason + ' left blocked'
            if vy < 0 and cr < self.side_stop:
                vy, reason = 0.0, reason + ' right blocked'
        if reason:
            self.n_scaled += 1
            if self.n_scaled % 40 == 1:
                self.get_logger().info(
                    f'limited ({m.linear.x:.2f}, {m.linear.y:.2f}, {m.angular.z:.2f}) -> '
                    f'({vx:.2f}, {vy:.2f}, {wz:.2f}):{reason}')
        out = Twist()
        out.linear.x, out.linear.y, out.angular.z = float(vx), float(vy), float(wz)
        self.pub.publish(out)


def main():
    rclpy.init()
    n = WheelLimiter()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            n.pub.publish(Twist())
        except Exception:
            pass
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
