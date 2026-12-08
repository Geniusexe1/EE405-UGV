#!/usr/bin/env python3
"""10-second arm health check. READ-ONLY: moves nothing.

Run with navigation up and the arm in its normal resting pose (robot at home, or docked at a zone):
    python3 ~/ros2_ws/src/demo_mission/scripts/arm_check.py              # at home: camera sees the FLOOR
    python3 ~/ros2_ws/src/demo_mission/scripts/arm_check.py --table 0.165  # docked at a desk: camera sees the DESK

It answers "is the arm where the software thinks it is?":
  1. battery voltage (servos get weaker and the arm sags when it is low);
  2. each arm servo: commanded pulse vs the pulse it really reads, its supply voltage and temperature;
  3. the height of the floor / desk as the arm camera sees it through the arm model. It must come out at
     0 mm (floor) or the table height. If it is off by more than ~1 cm, or tilted, the arm (so also the
     camera and the gripper) is NOT where the model says: bent bracket, slipped servo horn, sag.
     Then every pick will miss, and config/arm_calib.yaml has to be redone (scripts/arm_calib.py).
"""
import argparse
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import UInt16

from demo_mission import arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', type=float, default=0.0, help='height of the surface in view (m): 0 = floor')
    a = ap.parse_args()
    rclpy.init()
    n = rclpy.create_node('arm_check')
    d = {}
    n.create_subscription(Image, '/depth_cam/depth/image_raw', lambda m: d.__setitem__('img', m), qos_profile_sensor_data)
    n.create_subscription(CameraInfo, '/depth_cam/depth/camera_info', lambda m: d.__setitem__('K', m),
                          qos_profile_sensor_data)
    n.create_subscription(JointState, '/controller_manager/joint_states', lambda m: d.__setitem__('js', m), 10)
    n.create_subscription(UInt16, '/ros_robot_controller/battery', lambda m: d.__setitem__('bat', m), 10)
    t0 = time.time()
    while time.time() - t0 < 12 and len(d) < 4:
        rclpy.spin_once(n, timeout_sec=0.2)
    bad = []

    # 1. battery
    if 'bat' in d:
        v = d['bat'].data / 1000.0
        note = 'OK' if v >= 11.4 else 'LOW: charge before calibrating or a demo run' if v >= 10.8 else 'VERY LOW'
        print(f'battery: {v:.2f} V  ({note}; a full 3S pack is 12.6 V)')
        if v < 11.4:
            bad.append(f'battery {v:.2f} V')
    else:
        print('battery: no reading')

    # 2. servos: commanded vs real
    cmd = None
    if 'js' in d:
        js = dict(zip(d['js'].name, d['js'].position))
        names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5']
        if all(k in js for k in names):
            cmd = np.array([js[k] for k in names])
    try:
        from ros_robot_controller_msgs.msg import GetBusServoCmd
        from ros_robot_controller_msgs.srv import GetBusServoState
        cli = n.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state')
        if cli.wait_for_service(timeout_sec=5.0):
            want = None if cmd is None else arm.q_to_pulses(cmd) if hasattr(arm, 'q_to_pulses') else None
            for i, sid in enumerate((1, 2, 3, 4, 5, 10)):
                req = GetBusServoState.Request()
                req.cmd = [GetBusServoCmd(id=sid, get_position=1, get_voltage=1, get_temperature=1)]
                f = cli.call_async(req)
                rclpy.spin_until_future_complete(n, f, timeout_sec=3.0)
                r = f.result()
                if not r or not r.state:
                    print(f'servo {sid}: no reply')
                    continue
                st = r.state[0]
                pos = st.position[0] if len(st.position) else None
                mv = st.voltage[0] if len(st.voltage) else None
                tc = st.temperature[0] if len(st.temperature) else None
                line = f'servo {sid}: reads {pos}'
                if want is not None and i < 5 and pos is not None:
                    diff = int(pos) - int(round(want[i]))
                    line += f', commanded {int(round(want[i]))} ({diff:+d})'
                    if abs(diff) > 10:
                        line += '  <-- not reaching its target'
                        bad.append(f'servo {sid} is {diff:+d} pulses off its target')
                line += f', {mv / 1000.0:.1f} V' if mv else ''
                line += f', {tc} C' if tc is not None else ''
                if tc is not None and tc >= 60:
                    bad.append(f'servo {sid} hot ({tc} C)')
                print(line)
        else:
            print('servos: /ros_robot_controller/bus_servo/get_state not available')
    except Exception as e:  # noqa: BLE001
        print(f'servos: could not read ({e})')

    # 3. surface height through the arm model
    if cmd is None or 'img' not in d or 'K' not in d:
        print('camera check: missing ' + ', '.join(k for k in ('js', 'img', 'K') if k not in d)
              + ' (is navigation running?)')
        sys.exit(1)
    m = d['img']
    img = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).astype(float) * 1e-3
    K = np.array(d['K'].k).reshape(3, 3)
    C = arm.fk(cmd, 'cam')
    vv, uu = np.mgrid[0:img.shape[0]:2, 0:img.shape[1]:2]
    z = img[::2, ::2]
    ok = (z > 0.25) & (z < 1.0)
    P = C @ np.stack([(uu[ok] - K[0, 2]) / K[0, 0] * z[ok], (vv[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok],
                      np.ones(int(ok.sum()))])
    print(f'camera (per the arm model) at x {C[0, 3] * 100:.1f} cm, height {C[2, 3] * 100:.1f} cm; '
          f'surface expected at {a.table * 1000:.0f} mm:')
    hs = []
    for x0 in (0.26, 0.30, 0.34, 0.40, 0.46, 0.52):
        s = (np.abs(P[0] - x0) < 0.015) & (np.abs(P[1]) < 0.06) & (np.abs(P[2] - a.table) < 0.08)
        if s.sum() > 40:
            h = float(np.median(P[2][s]))
            hs.append((x0, h))
            print(f'   {x0 * 100:.0f} cm ahead: {h * 1000:6.1f} mm  ({(h - a.table) * 1000:+.1f} mm)')
    if len(hs) < 2:
        print('   surface not in view (arm not in its resting pose, or wrong --table?)')
        sys.exit(1)
    err = np.array([h - a.table for _, h in hs])
    slope = np.polyfit([x for x, _ in hs], [h for _, h in hs], 1)[0]
    print(f'   mean error {err.mean() * 1000:+.1f} mm, tilt {np.degrees(np.arctan(slope)):+.1f} deg')
    if abs(err.mean()) > 0.010 or abs(np.degrees(np.arctan(slope))) > 2.5:
        bad.append(f'camera sees the surface {err.mean() * 1000:+.0f} mm off, tilted {np.degrees(np.arctan(slope)):+.1f} deg')
    print()
    if bad:
        print('PROBLEM: ' + '; '.join(bad))
        print('The arm is not where the software thinks. Charge the battery if it is low, check the arm for a bent\n'
              'bracket / loose servo horn, then redo the arm calibration:  python3 scripts/arm_calib.py')
    else:
        print('OK: battery, servos and arm geometry look normal.')
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
