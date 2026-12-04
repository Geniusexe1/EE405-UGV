#!/usr/bin/env python3
"""Command a named arm pose from demo_mission/config/arm_poses.yaml through /servo_controller.

    python3 ~/ros2_ws/src/demo_mission/scripts/arm_pose.py nav        # camera facing backward (driving)
    python3 ~/ros2_ws/src/demo_mission/scripts/arm_pose.py default    # vendor startup pose (at zones)
    python3 ~/ros2_ws/src/demo_mission/scripts/arm_pose.py nav 3.0    # slower (seconds)

Only servos 1-5 move; the gripper (10) is never touched. Going through /servo_controller keeps
/controller_manager/joint_states (and so the camera TF) in sync with the arm.
"""
import os
import sys
import time

import rclpy
import yaml
from rclpy.node import Node
from servo_controller_msgs.msg import ServoPosition, ServosPosition

POSES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arm_poses.yaml')
DEFAULT_POSE = {'id1': 500, 'id2': 765, 'id3': 15, 'id4': 220, 'id5': 500}  # vendor "init" action


def load_pose(name):
    poses = yaml.safe_load(open(POSES_FILE)) if os.path.exists(POSES_FILE) else {}
    if name in (poses or {}):
        return poses[name]['servos']
    if name == 'default':
        return DEFAULT_POSE
    sys.exit(f'unknown pose {name!r}; known: {sorted(poses or {})} + default')


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'default'
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    servos = load_pose(name)
    pairs = [(i, int(servos[f'id{i}'])) for i in range(1, 6)]
    if any(not 0 <= p <= 1000 for _, p in pairs):
        sys.exit(f'pose {name} has a servo outside 0..1000: {pairs}')
    rclpy.init()
    n = Node('arm_pose_cmd')
    pub = n.create_publisher(ServosPosition, '/servo_controller', 1)
    t0 = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t0 < 5:
        time.sleep(0.1)
    if pub.get_subscription_count() == 0:
        sys.exit('/servo_controller has no subscriber: is navigation (controller) running?')
    msg = ServosPosition()
    msg.duration = duration
    msg.position_unit = 'pulse'
    for i, p in pairs:
        msg.position.append(ServoPosition(id=i, position=float(p)))
    pub.publish(msg)
    print(f'sent {name}: {pairs} over {duration:.1f} s')
    time.sleep(duration + 0.3)
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
