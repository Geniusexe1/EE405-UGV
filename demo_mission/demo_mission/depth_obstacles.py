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
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener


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
        self.K = None
        self.grid = None
        self.last_pub = 0.0
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointCloud2, '/depth_obstacles/points', 2)
        self.create_subscription(CameraInfo, self.info_topic, self.info_cb, qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self.depth_cb, qos_profile_sensor_data)
        self.n = 0
        self.get_logger().info(f'{self.depth_topic} -> /depth_obstacles/points (step {self.step}, {self.rate} Hz)')

    def info_cb(self, m):
        if self.K is None:
            self.K = np.array(m.k).reshape(3, 3)
            self.info_wh = (m.width, m.height)
            self.get_logger().info(f'camera_info {m.width}x{m.height} fx {self.K[0, 0]:.1f}')

    def depth_cb(self, m):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.K is None or now - self.last_pub < 1.0 / self.rate:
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
        ok = (d > self.min_range) & (d < self.max_range)
        z = d[ok]
        pc = np.stack([gx[ok] * z, gy[ok] * z, z], axis=1)          # camera optical frame
        R = quat_to_R(tr.transform.rotation)
        t = tr.transform.translation
        pb = pc @ R.T + [t.x, t.y, t.z]                                # base_footprint
        x0, x1, y0, y1 = self.body
        body = (pb[:, 0] > x0) & (pb[:, 0] < x1) & (pb[:, 1] > y0) & (pb[:, 1] < y1) & (pb[:, 2] < self.body_top)
        keep = ~body & (pb[:, 2] < self.max_height)
        pb = pb[keep].astype(np.float32)
        msg = PointCloud2()
        msg.header = Header(stamp=m.header.stamp, frame_id=self.base)
        msg.height, msg.width = 1, len(pb)
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate('xyz')]
        msg.is_bigendian, msg.point_step, msg.row_step = False, 12, 12 * len(pb)
        msg.is_dense = True
        msg.data = pb.tobytes()
        self.pub.publish(msg)
        self.n += 1
        if self.n % 80 == 1:
            above = int((pb[:, 2] > 0.03).sum())
            self.get_logger().info(f'{len(pb)} pts ({above} above 3 cm), camera at z {t.z:.2f} m')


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
