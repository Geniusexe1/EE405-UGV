#!/usr/bin/env python3
"""Pose the arm by hand and save it as a named pose in demo_mission/config/arm_poses.yaml.

Usage (navigation or ros_robot_controller running):
    python3 ~/ros2_ws/src/demo_mission/scripts/record_arm_pose.py nav            # releases servo 4
    python3 ~/ros2_ws/src/demo_mission/scripts/record_arm_pose.py nav 2 3 4      # releases 2, 3, 4

1. HOLD THE ARM, press Enter: torque OFF on the chosen servos (others keep holding).
2. Move it. The live camera tilt is printed (0 deg = level, + = looking down).
3. Press Enter: torque ON (holds where it is), servos 1-5 + gripper are read and saved.
Ctrl+C at any time re-locks the servos.
"""
import math
import os
import select
import sys
import time

import rclpy
import yaml
from rclpy.node import Node
from ros_robot_controller_msgs.msg import BusServoState, SetBusServoState
from ros_robot_controller_msgs.srv import GetBusServoState
from ros_robot_controller_msgs.msg import GetBusServoCmd

POSES_FILE = os.path.expanduser('~/ros2_ws/src/demo_mission/config/arm_poses.yaml')
RAD_PER_TICK = 240 / 360 * 2 * math.pi / 1000   # servo_controller: all arm joints flipped, init 500
TORQUE_OFF, TORQUE_ON = 1, 0                     # inverted on this board (see VENDOR_CHANGES.md)
READ_IDS = [1, 2, 3, 4, 5, 10]


def joint_rad(pulse):
    return (500 - pulse) * RAD_PER_TICK


class Rec(Node):
    def __init__(self):
        super().__init__('record_arm_pose')
        self.pub = self.create_publisher(SetBusServoState, '/ros_robot_controller/bus_servo/set_state', 10)
        self.cli = self.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state')
        if not self.cli.wait_for_service(timeout_sec=5.0):
            sys.exit('bus_servo/get_state not available: is navigation / ros_robot_controller running?')

    def torque(self, ids, on):
        msg = SetBusServoState()
        for sid in ids:
            s = BusServoState()
            s.present_id = [1, sid]
            s.enable_torque = [1, TORQUE_ON if on else TORQUE_OFF]
            msg.state.append(s)
        for _ in range(3):
            self.pub.publish(msg)
            time.sleep(0.1)

    def read(self, ids=READ_IDS, tries=5):
        for _ in range(tries):
            r = self._read(ids)
            if r:
                return r
            time.sleep(0.2)
        return None

    def _read(self, ids):
        req = GetBusServoState.Request()
        for i in ids:
            c = GetBusServoCmd()
            c.id, c.get_position = i, 1
            req.cmd.append(c)
        f = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=2.0)
        r = f.result()
        if r is None or not r.success:
            return None
        out = {}
        for i, st in zip(ids, r.state):
            if len(st.position) == 0:   # board didn't answer for this servo
                return None
            out[i] = int(st.position[0])
        return out


def enter_pressed():
    return select.select([sys.stdin], [], [], 0)[0] and sys.stdin.readline() is not None


def main():
    args = [a for a in sys.argv[1:] if a != '--save-only']
    save_only = '--save-only' in sys.argv
    name = args[0] if args else 'nav'
    release = [int(a) for a in args[1:]] or [4]
    rclpy.init()
    n = Rec()
    time.sleep(0.5)
    if save_only:
        return save(n, name)
    input(f'HOLD THE ARM, then Enter to release servo(s) {release} ... ')
    n.torque(release, False)
    print('Released. Move it; Enter to lock + save, Ctrl+C to lock without saving.')
    try:
        while True:
            p = n.read([2, 3, 4])
            if p:
                tilt = math.degrees(joint_rad(p[2]) + joint_rad(p[3]) + joint_rad(p[4]) - math.pi / 2)
                stops = [k for k, v in p.items() if v <= 5 or v >= 995]
                warn = f'  !! servo {stops} AT END STOP: move back' if stops else ''
                print(f'\r  camera tilt {tilt:+6.1f} deg (0 = level, + = down)   '
                      f's2 {p[2]:4d} s3 {p[3]:4d} s4 {p[4]:4d}{warn}          ', end='', flush=True)
            if enter_pressed():
                break
            time.sleep(0.15)
    except KeyboardInterrupt:
        n.torque(release, True)
        print('\nlocked, not saved')
        return
    n.torque(release, True)
    time.sleep(0.3)
    save(n, name)


def save(n, name):
    p = n.read()
    if p is None:
        sys.exit('could not read servos: run again with --save-only')
    tilt = math.degrees(joint_rad(p[2]) + joint_rad(p[3]) + joint_rad(p[4]) - math.pi / 2)
    poses = {}
    if os.path.exists(POSES_FILE):
        poses = yaml.safe_load(open(POSES_FILE)) or {}
    poses[name] = {'servos': {f'id{k}': v for k, v in p.items()}, 'camera_tilt_deg': round(tilt, 1)}
    with open(POSES_FILE, 'w') as f:
        yaml.safe_dump(poses, f, sort_keys=True)
    print(f'\nlocked. saved {name}: {poses[name]} -> {POSES_FILE}')
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
