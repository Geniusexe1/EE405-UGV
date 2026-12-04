"""Measure the reachable end-effector (TCP) workspace by moving the arm by hand.

Usage (ros_robot_controller must be running, teleop script must NOT be running):
    cd ~/ros2_ws/src/manipulation_experiment
    python3 measure_workspace.py

1. Hold the arm, press Enter -> torque of servos 1-5 is turned OFF.
2. Move the gripper to every extreme you want to allow (far/near, left/right, low/high).
3. Press Ctrl+C -> torque is turned back ON (arm holds its current pose) and limits are printed.
Samples are saved to results/workspace_samples.npz.
"""
import os
import signal
import sys
import time

import numpy as np
import rclpy
from ros_robot_controller_msgs.msg import SetBusServoState, BusServoState

from manipulation.utils.grasping_base import GraspingNodeBase
from manipulation.utils.kinematics_utils import pulse2angle
from manipulation.kinematics import forward_kinematics

ARM_SERVO_IDS = [1, 2, 3, 4, 5]

# On this board the driver's enable_torque value is inverted (verified on the robot 2026-11-27):
# sending 0 LOCKS the servos, sending 1 RELEASES them.
TORQUE_OFF_VALUE = 1
TORQUE_ON_VALUE = 0


def set_torque(node, pub, enable):
    msg = SetBusServoState()
    for sid in ARM_SERVO_IDS:
        s = BusServoState()
        s.present_id = [1, sid]
        s.enable_torque = [1, TORQUE_ON_VALUE if enable else TORQUE_OFF_VALUE]
        msg.state.append(s)
    for _ in range(3):  # repeat in case a message is dropped
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.1)
        time.sleep(0.1)


def main():
    # --no-torque: don't touch torque at all (release/lock the arm with the desktop arm app instead)
    manage_torque = "--no-torque" not in sys.argv

    node = GraspingNodeBase('measure_workspace')
    torque_pub = node.create_publisher(SetBusServoState, '/ros_robot_controller/bus_servo/set_state', 10)
    time.sleep(0.5)  # let the publisher connect

    if manage_torque:
        input("HOLD THE ARM, then press Enter to turn servo torque OFF (1-5)... ")
        set_torque(node, torque_pub, False)
        print("Torque OFF. Move the gripper to its extremes. Ctrl+C when done.\n")
    else:
        print("Not touching torque. Release the arm with the desktop app, move it to its extremes, Ctrl+C when done.\n")

    # Our own Ctrl+C handler: rclpy's default one shuts ROS down immediately, which made the
    # torque re-lock and the final save fail. Here Ctrl+C just ends the loop.
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "workspace_samples.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def save():
        if xyzs:
            np.savez(out, xyz=np.array(xyzs), pulses=np.array(pulses))

    pulses, xyzs = [], []
    while not stop["flag"]:
        p = np.asarray(node.get_joint_positions_pulse(), dtype=np.int64)
        q = pulse2angle(p).astype(np.float32)
        xyz = np.asarray(forward_kinematics(q, 'tcp'))[:3, 3]
        pulses.append(p)
        xyzs.append(xyz)
        if len(xyzs) % 20 == 0:
            save()  # save every ~2 s so nothing is lost if the script dies
        lo, hi = np.min(xyzs, axis=0), np.max(xyzs, axis=0)
        print(f"\rxyz=[{xyz[0]:+.3f} {xyz[1]:+.3f} {xyz[2]:+.3f}]  "
              f"min=[{lo[0]:+.3f} {lo[1]:+.3f} {lo[2]:+.3f}]  "
              f"max=[{hi[0]:+.3f} {hi[1]:+.3f} {hi[2]:+.3f}]  pulses={p.tolist()}   ",
              end="", flush=True)
        time.sleep(0.1)

    save()
    if xyzs:
        x, pl = np.array(xyzs), np.array(pulses)
        print(f"\n\nSamples: {len(x)}  -> saved to {out}")
        print(f"TCP xyz min: {np.round(x.min(axis=0), 3)}")
        print(f"TCP xyz max: {np.round(x.max(axis=0), 3)}")
        print(f"Pulse min:   {pl.min(axis=0)}")
        print(f"Pulse max:   {pl.max(axis=0)}")

    if manage_torque:
        print("\nTurning torque back ON (arm holds current pose)...")
        set_torque(node, torque_pub, True)
    else:
        print("\nTorque untouched - the arm is still limp, keep holding it!")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
