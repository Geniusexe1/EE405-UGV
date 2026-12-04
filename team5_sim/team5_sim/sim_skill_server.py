#!/usr/bin/env python3
"""demo_mission skill_server, unchanged, but with the ICP fine-dock reference scans taken from the SIM
directory (team5_sim/config/zone_scans_sim, made by `ros2 run team5_sim make_zone_scans`).

Newer skill_server versions have a 'scans_dir' parameter (set from the launch file); older ones only had the
module constant SCANS_DIR, which this wrapper also patches. It refuses to run on ROS_DOMAIN_ID 11.
Node name stays 'skill_server' (same services, same parameters)."""
import os

import rclpy
from rclpy.executors import MultiThreadedExecutor

import demo_mission.skill_server as ss

DEFAULT_SIM_SCANS = os.path.expanduser('~/ros2_ws/src/team5_sim/config/zone_scans_sim')


class SimSkillServer(ss.SkillServer):
    def __init__(self):
        if os.environ.get('ROS_DOMAIN_ID', '') in ('11', ''):
            raise RuntimeError('refusing to run the SIM skill_server on ROS_DOMAIN_ID 11 (the real robot)')
        super().__init__()
        if self.has_parameter('scans_dir'):
            d = os.path.expanduser(self.get_parameter('scans_dir').value)
            if os.path.abspath(d) == os.path.abspath(os.path.expanduser(ss.SCANS_DIR)):   # not overridden
                from rclpy.parameter import Parameter
                d = DEFAULT_SIM_SCANS
                self.set_parameters([Parameter('scans_dir', Parameter.Type.STRING, d)])
        else:
            d = os.path.expanduser(self.declare_parameter('scans_dir', DEFAULT_SIM_SCANS).value)
        ss.SCANS_DIR = d
        n = len([f for f in os.listdir(d) if f.endswith('.npy')]) if os.path.isdir(d) else 0
        self.get_logger().info(f'[team5_sim] fine-dock reference scans from {d} ({n} zones)')


def main():
    rclpy.init()
    node = SimSkillServer()
    ex = MultiThreadedExecutor(num_threads=8)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    try:
        node.stop()
    except Exception:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
