#!/usr/bin/env python3
"""Arm calibration at the zone desk (robot docked, skill_server running, YOLO running, no mission).

For each grid point the arm hovers its CLOSED gripper where it thinks (x, y) is, 6 mm above a cube's top.
You slide a cube so it is centred under the fingertips and press Enter; the arm lifts and the close-up
camera measures where the cube really is. At the end the points are saved to config/arm_calib.yaml and
skill_server uses them for every pick / place / press (restart not needed).

    python3 ~/ros2_ws/src/demo_mission/scripts/arm_calib.py            # default 3x3 grid
    python3 arm_calib.py --xs 0.20 0.27 0.34 --ys -0.10 0 0.10
Keys at each point: Enter = measure, s = skip point, q = stop (saves if >= 3 points).
"""
import argparse
import sys

import rclpy
from interfaces.srv import SetString


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xs', type=float, nargs='+', default=[0.20, 0.27, 0.34], help='m forward of robot centre')
    ap.add_argument('--ys', type=float, nargs='+', default=[0.10, 0.0, -0.10], help='m left of robot centre')
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node('arm_calib_cli')
    cli = node.create_client(SetString, '/skill/arm_calib')
    if not cli.wait_for_service(timeout_sec=5.0):
        sys.exit('/skill/arm_calib not available: start skill_server (new build)')

    def call(s, timeout=60.0):
        fut = cli.call_async(SetString.Request(data=s))
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
        r = fut.result()
        if r is None:
            return False, 'timeout'
        print(('  OK  ' if r.success else '  FAIL ') + r.message)
        return r.success, r.message

    call('clear')
    pts = [(x, y) for x in a.xs for y in a.ys]
    n = 0
    for i, (x, y) in enumerate(pts, 1):
        print(f'\n[{i}/{len(pts)}] hover at {x * 100:.0f} cm forward, {y * 100:+.0f} cm left')
        ok, _ = call(f'hover {x} {y}')
        if not ok:
            continue
        k = input('  slide a cube centred under the fingers (don\'t touch the arm), Enter = measure, s = skip, q = stop: ').strip().lower()
        if k == 'q':
            break
        if k == 's':
            continue
        print('  hands off: arm moves')
        ok, _ = call('measure')
        n += ok
    if n >= 3:
        call('save')
    else:
        print(f'only {n} points measured: nothing saved')
    fut = node.create_client(SetString, '/skill/arm_default').call_async(SetString.Request(data=''))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=20.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
