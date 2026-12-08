#!/usr/bin/env python3
"""20-second wrist test: does the real wrist (servo 5) turn the way the software thinks?

Run with navigation up, NO mission running, the arm free to move in front of the robot (a desk in front is
fine, the gripper stays 10 cm above it; keep hands away):
    python3 ~/ros2_ws/src/demo_mission/scripts/wrist_test.py            # at a desk (table 0.165)
    python3 ~/ros2_ws/src/demo_mission/scripts/wrist_test.py --table 0  # over the floor

It moves the gripper to a hover point straight ahead, pointing down:
  step 1: wrist at 0   -> LOOK FROM ABOVE: the two fingers must be square to the arm
                          (the line through both fingertips exactly across OR exactly along the arm).
  step 2: wrist to +30 -> the gripper must have turned 30 deg COUNTER-CLOCKWISE seen from above
                          (the way a clock hand goes from 12 to 11).
Then it goes back to the resting pose. Tell Claude / set in the launch:
  step 2 turned CLOCKWISE          ->  wrist_sign:=-1.0
  step 1 not square, off by N deg  ->  wrist_offset_deg:=N  (counter-clockwise positive)
    ros2 launch demo_mission mission.launch.py wrist_sign:=-1.0
"""
import argparse
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from servo_controller_msgs.msg import ServoPosition, ServosPosition

from demo_mission import arm

DEFAULT = [500, 765, 15, 220, 500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', type=float, default=0.165)
    ap.add_argument('--deg', type=float, default=30.0)
    a = ap.parse_args()
    p = np.array([0.25, 0.0, a.table + 0.10])
    q0, t0 = arm.ik_down(p, yaw=0.0)
    q1, _ = arm.ik_down(p, yaw=np.radians(a.deg))
    if q0 is None or q1 is None:
        sys.exit(f'hover pose not reachable: {t0}')
    rclpy.init()
    n = Node('wrist_test')
    pub = n.create_publisher(ServosPosition, '/servo_controller', 1)
    t = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t < 5:
        time.sleep(0.1)
    if pub.get_subscription_count() == 0:
        sys.exit('/servo_controller has no subscriber: is navigation (controller) running?')

    def go(pulses, dur):
        m = ServosPosition()
        m.duration, m.position_unit = dur, 'pulse'
        for i, pu in zip(range(1, 6), pulses):
            m.position.append(ServoPosition(id=i, position=float(pu)))
        pub.publish(m)
        time.sleep(dur + 0.3)

    pu0, pu1 = arm.q_to_pulses(q0), arm.q_to_pulses(q1)
    print(f'hover 25 cm ahead, 10 cm above the surface; wrist servo pulse {pu0[4]} -> {pu1[4]}')
    go(pu0, 2.5)
    input('STEP 1: look from above. Are the fingers SQUARE to the arm? (remember the answer) Enter to go on... ')
    go(pu1, 1.5)
    input(f'STEP 2: the wrist was told +{a.deg:.0f} deg. Seen from ABOVE, did the gripper turn COUNTER-CLOCKWISE '
          f'(correct) or CLOCKWISE (wrong)? Enter to go back... ')
    go(pu0, 1.5)
    go(DEFAULT, 2.5)
    print('done. clockwise -> wrist_sign:=-1.0 ; not square in step 1 -> wrist_offset_deg:=<deg, ccw +>')
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
