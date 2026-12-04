"""Depth camera -> light obstacle point cloud for the Nav2 costmaps.

The lidar is 16 cm up (misses cubes and low objects) and blind within ~7.5 cm of the body.
The Orbbec depth camera is on the arm, so its pose comes from TF (joint states).

Per depth frame (throttled to `rate` Hz):
  - decimate the depth image by `step` (640x400 -> 160x100 = 16k points),
  - unproject with camera_info, transform to base_footprint (TF at the image stamp),
  - drop points outside [min_range, max_range], above max_height, and inside the robot body,
  - publish sensor_msgs/PointCloud2 in base_footprint on /depth_obstacles/points.
Floor points are KEPT: the costmap uses them only for clearing (separate observation source with
min_obstacle_height below the floor), and marks only points above the floor threshold.
"""
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
import math
import os
import time

import yaml
from nav_msgs.msg import OccupancyGrid
from scipy.spatial import cKDTree
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField

from demo_mission.common import LATCHED
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener


RAD_PER_TICK = 240 / 360 * 2 * math.pi / 1000


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class DepthObstacles(Node):
    def __init__(self):
        super().__init__('depth_obstacles')
        p = self.declare_parameter
        self.depth_topic = p('depth_topic', '/depth_cam/depth/image_raw').value
        self.info_topic = p('info_topic', '/depth_cam/depth/camera_info').value
        self.base = p('base_frame', 'base_footprint').value
        self.step = int(p('step', 4).value)
        self.rate = float(p('rate', 8.0).value)
        self.min_range = p('min_range', 0.25).value   # Dabai depth is invalid closer than ~0.2-0.3 m
        self.max_range = p('max_range', 2.5).value
        self.max_height = p('max_height', 0.5).value        # above this: not an obstacle for us
        self.body = p('body_box', [-0.21, 0.21, -0.16, 0.16]).value  # x0,x1,y0,y1 to drop (footprint+4 cm)
        self.body_top = p('body_top', 0.55).value            # arm/gripper can be in view up to here
        # Elevation band (robot frame) of view rays kept. Asymmetric: TF tilt is only good to ~3 deg,
        # so the lower edge must stay shallow enough that the floor is beyond max_range even then
        # (from 0.30 m: -3 deg - 3 deg error -> floor at 2.85 m > 2.5 m).
        self.slit_lo = math.radians(p('slit_min_deg', -3.0).value)
        self.slit_hi = math.radians(p('slit_max_deg', 6.0).value)
        # Only the 'nav' arm pose is TF-verified (camera backward). In other poses (startup: camera
        # 30 deg down at the floor with a ~8 deg TF pitch error; zones; picking) the floor or the arm's
        # own work would be marked as obstacles, so we publish nothing unless the arm is in 'nav'.
        self.require_pose = p('require_pose', 'nav').value      # '' = always publish
        self.pose_tol = p('pose_tolerance_rad', 0.06).value      # ~14 servo pulses
        self.pose_q = self._load_pose_q(self.require_pose) if self.require_pose else None
        self.in_pose = self.pose_q is None
        self.pose_raw = False
        self.pose_since = 0.0
        self.settle_s = p('settle_s', 3.5).value            # s in 'nav' (commanded) before camera ON
        # extra buffer for camera obstacles only (inflation is shared with the walls): each marked
        # point is padded by this radius in the cloud itself
        mz = p('mark_height', 0.17).value                   # m; <= 0: keep real heights
        self.mark_z = mz if mz > 0 else None
        self.pad = p('obstacle_pad', 0.0).value   # 0: padding made real gaps unpassable
        # Measured with scripts/calib_camera_latency.py: TF at (stamp + 80 ms) matches the map best.
        self.time_offset = p('time_offset', 0.08).value
        # The lidar + saved map are ground truth for the arena walls. The camera only reports NEW
        # obstacles: points within wall_margin of an occupied cell on /map are dropped. Otherwise a
        # few cm of camera error piles up into tilted "ghost walls" the lidar can't clear (they sit
        # above its scan plane).
        self.wall_margin = p('wall_margin', 0.12).value      # m; 0 = keep wall points
        self.map_frame = p('map_frame', 'map').value
        self.walls = None
        self.K = None
        self.grid = None
        self.last_pub = 0.0
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointCloud2, '/depth_obstacles/points', 2)        # marking
        self.pub_clear = self.create_publisher(PointCloud2, '/depth_obstacles/clear', 2)   # clearing only
        if self.wall_margin > 0:
            self.create_subscription(OccupancyGrid, '/map', self.map_cb, LATCHED)
        if self.pose_q is not None:
            self.create_subscription(JointState, '/controller_manager/joint_states', self.joints_cb, 10)
        self.create_subscription(CameraInfo, self.info_topic, self.info_cb, qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data)
        self.n = 0
        self.get_logger().info(f'{self.depth_topic} -> /depth_obstacles/points (step {self.step}, {self.rate} Hz)')

    def map_cb(self, m):
        a = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        rows, cols = np.nonzero(a >= 65)
        res, o = m.info.resolution, m.info.origin.position
        self.walls = cKDTree(np.stack([o.x + (cols + 0.5) * res, o.y + (rows + 0.5) * res], 1))
        self.get_logger().info(f'map: {len(rows)} wall cells; camera points within {self.wall_margin} m of them are dropped')

    def _load_pose_q(self, name):
        path = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arm_poses.yaml')
        try:
            servos = (yaml.safe_load(open(path)) or {})[name]['servos']
        except Exception as e:
            self.get_logger().error(f'arm pose {name!r} not in {path} ({e}): camera obstacles DISABLED')
            return {}
        # servo_controller: all arm joints flipped, init 500 (see scripts/record_arm_pose.py)
        return {f'joint{i}': (500 - servos[f'id{i}']) * RAD_PER_TICK for i in range(1, 6)}

    def joints_cb(self, m):
        # joint_states is the COMMANDED pose: it jumps to 'nav' the moment the command is sent, while
        # the real arm is still swinging (TF wrong -> smeared fake obstacles). So the camera only goes
        # ON after the commanded pose has been 'nav' for settle_s (arm move 2.5 s + settling).
        js = dict(zip(m.name, m.position))
        ok = bool(self.pose_q) and all(abs(js.get(j, 99.0) - q) < self.pose_tol for j, q in self.pose_q.items())
        now = time.monotonic()
        if ok and not self.pose_raw:
            self.pose_since = now
        self.pose_raw = ok
        on = ok and now - self.pose_since >= self.settle_s
        if on != self.in_pose:
            self.get_logger().info('arm %s %r pose: camera obstacles %s' % (
                'settled in' if on else 'not in', self.require_pose, 'ON' if on else 'PAUSED'))
        self.in_pose = on

    def info_cb(self, m):
        if self.K is None:
            self.K = np.array(m.k).reshape(3, 3)
            self.info_wh = (m.width, m.height)
            self.get_logger().info(f'camera_info {m.width}x{m.height} fx {self.K[0, 0]:.1f}')

    def depth_cb(self, m):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.K is None or now - self.last_pub < 1.0 / self.rate:
            return
        if not self.in_pose:
            # The costmap keeps re-applying the LAST cloud it got; send empty ones so stale marks stop.
            self.last_pub = now
            self._publish(np.zeros((0, 3), np.float32), m.header.stamp)
            self._publish(np.zeros((0, 3), np.float32), m.header.stamp, self.pub_clear)
            return
        if m.encoding not in ('16UC1', 'mono16', '32FC1'):
            self.get_logger().warn(f'unsupported depth encoding {m.encoding}', throttle_duration_sec=10)
            return
        try:
            tr = self.tf.lookup_transform(self.base, m.header.frame_id, Time.from_msg(m.header.stamp),
                                          timeout=Duration(seconds=0.05))
        except Exception:
            try:
                tr = self.tf.lookup_transform(self.base, m.header.frame_id, Time())
            except Exception as e:
                self.get_logger().warn(f'TF {m.header.frame_id}->{self.base}: {e}', throttle_duration_sec=5)
                return
        self.last_pub = now
        s = self.step
        if m.encoding == '32FC1':
            d = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)[::s, ::s].astype(np.float32)
        else:
            d = np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.width)[::s, ::s].astype(np.float32) * 1e-3
        # scale intrinsics if depth resolution differs from camera_info
        kx = m.width / self.info_wh[0]
        ky = m.height / self.info_wh[1]
        fx, fy = self.K[0, 0] * kx, self.K[1, 1] * ky
        cx, cy = self.K[0, 2] * kx, self.K[1, 2] * ky
        if self.grid is None or self.grid[0].shape != d.shape:
            v, u = np.mgrid[0:m.height:s, 0:m.width:s].astype(np.float32)
            self.grid = ((u - cx) / fx, (v - cy) / fy)
        gx, gy = self.grid
        R = quat_to_R(tr.transform.rotation)
        t = tr.transform.translation
        # "slit": keep only pixels whose view ray is within +-slit_deg of horizontal in the robot frame.
        # The floor needs rays >25 deg down from 30 cm, so it can never enter, even with a few degrees
        # of TF error; anything taller than ~20 cm that crosses the slit is seen.
        elev = np.arcsin(np.clip((R[2, 0] * gx + R[2, 1] * gy + R[2, 2]) / np.sqrt(gx * gx + gy * gy + 1.0), -1, 1))
        slit = (d > self.min_range) & (elev > self.slit_lo) & (elev < self.slit_hi)
        # clearing cloud: EVERY slit ray with a real return, walls included, capped at max_range
        # (a ray that sees further than max_range still proves the cells up to max_range are free).
        # Pixels with no depth (0) are NOT used: they can mean "closer than min_range".
        zc = np.minimum(d[slit], self.max_range)
        pcc = np.stack([gx[slit] * zc, gy[slit] * zc, zc], axis=1) @ R.T + [t.x, t.y, t.z]
        ok = slit & (d < self.max_range)
        z = d[ok]
        pc = np.stack([gx[ok] * z, gy[ok] * z, z], axis=1)          # camera optical frame
        pb = pc @ R.T + [t.x, t.y, t.z]                                # base_footprint
        x0, x1, y0, y1 = self.body
        body = (pb[:, 0] > x0) & (pb[:, 0] < x1) & (pb[:, 1] > y0) & (pb[:, 1] < y1) & (pb[:, 2] < self.body_top)
        keep = ~body & (pb[:, 2] < self.max_height)
        pb = pb[keep].astype(np.float32)
        # corrected capture time: the costmap looks up map<-base at the cloud stamp
        stamp = (Time.from_msg(m.header.stamp) + Duration(seconds=self.time_offset)).to_msg()
        if self.walls is not None and len(pb):
            try:
                try:
                    mb = self.tf.lookup_transform(self.map_frame, self.base, Time.from_msg(stamp))
                except Exception:
                    # map->odom (AMCL) is often ~1 s behind; the newest pose is fine for a 12 cm margin
                    mb = self.tf.lookup_transform(self.map_frame, self.base, Time())
                Rm = quat_to_R(mb.transform.rotation)
                tm = mb.transform.translation
                pm = pb[:, :2] @ Rm[:2, :2].T + [tm.x, tm.y]
                dist, _ = self.walls.query(pm, distance_upper_bound=self.wall_margin)
                pb = pb[~np.isfinite(dist) | (dist >= self.wall_margin)]
            except Exception as e:
                self.get_logger().warn(f'wall filter skipped (TF map): {e}', throttle_duration_sec=10)
        if self.mark_z is not None and len(pb):
            # Put camera marks AT the lidar's scan height: the voxel layer only lets a sensor clear
            # voxels its own rays cross, and the lidar's rays (z ~0.16) passed under camera marks at
            # 20-50 cm. Stale camera marks then narrowed gaps the lidar could see were free. At this
            # height the lidar clears them as soon as it looks there (obstacles are tall anyway).
            pb = pb.copy()
            pb[:, 2] = self.mark_z
        if self.pad > 0 and len(pb):
            # thin to one point per 3 cm cell (x, y, 10 cm height band), then add a ring at pad radius
            key = np.floor(pb / [0.03, 0.03, 0.10]).astype(np.int64)
            _, idx = np.unique(key, axis=0, return_index=True)
            core = pb[idx]
            ring = [core]
            for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                for r in (self.pad * 0.5, self.pad):
                    ring.append(core + np.array([r * math.cos(a), r * math.sin(a), 0.0], np.float32))
            pb = np.vstack(ring).astype(np.float32)
        self._publish(pb, stamp)
        self._publish(pcc.astype(np.float32), stamp, self.pub_clear)
        self.n += 1
        if self.n % 80 == 1:
            lo = float(pb[:, 2].min()) if len(pb) else float('nan')
            self.get_logger().info(f'{len(pb)} pts, lowest {lo:.2f} m, camera at z {t.z:.2f} m')

    def _publish(self, pb, stamp, pub=None):
        msg = PointCloud2()
        msg.header = Header(stamp=stamp, frame_id=self.base)
        msg.height, msg.width = 1, len(pb)
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate('xyz')]
        msg.is_bigendian, msg.point_step, msg.row_step = False, 12, 12 * len(pb)
        msg.is_dense = True
        msg.data = pb.tobytes()
        (pub or self.pub).publish(msg)


def main():
    rclpy.init()
    n = DepthObstacles()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
