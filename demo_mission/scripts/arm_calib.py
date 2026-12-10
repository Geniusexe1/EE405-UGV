#!/usr/bin/env python3
"""3-level arm calibration at the zone desk (robot docked, skill_server + YOLO running, no mission).

For each level L (1, 2, 3 cubes high) and each point:
  1. the gripper, open just wider than a cube, hovers ~10 mm above where it would GRAB the top cube of
     an L-cube stack;
  2. put your L-cube stack in so the top cube sits centred between the fingers; jog the arm
     (u/d = 2 mm, U/D = 5 mm, each + Enter) until it is at the height you'd want it to close at
     (closing there would grip the top cube centred: the 2026-12-05 run used 5-10 mm below its top);
     o/c opens/closes the gripper. The z labels assume grasp_height in skills_impl (0.0225): keep them equal;
  3. Enter on an empty line: hands off, the gripper opens, the arm lifts and the close-up camera
     measures where the stack is.
At the end the points go to config/arm_calib.yaml and skill_server uses them at once for every
pick / place / press (3D: forward, sideways AND height, incl. the sag when the arm is stretched out).

    python3 ~/ros2_ws/src/demo_mission/scripts/arm_calib.py                # levels 1 2 3, 5 points each
    python3 arm_calib.py --levels 2 3                                       # only some levels
    python3 arm_calib.py --resume            # after a crash: keeps the points already measured (config/arm_calib_partial.yaml)
Keys: u d U D = jog, o c = gripper wider / narrower, Enter = measure, s = skip point, r = re-hover, q = finish (saves if >= 4 points).
"""
import argparse
import json
import sys

import rclpy
from interfaces.srv import SetString

POINTS = [(0.22, 0.08), (0.22, -0.08), (0.26, 0.0), (0.30, 0.08), (0.30, -0.08)]
JOG = {'u': 2, 'd': -2, 'U': 5, 'D': -5}
GRIP = {'o': -20, 'c': 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--resume', action='store_true', help='continue a crashed run (skips measured points)')
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node('arm_calib_cli')
    cli = node.create_client(SetString, '/skill/arm_calib')
    if not cli.wait_for_service(timeout_sec=5.0):
        sys.exit('/skill/arm_calib not available: restart skill_server (new build)')

    def call(s, timeout=60.0):
        fut = cli.call_async(SetString.Request(data=s))
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout)
        r = fut.result()
        if r is None:
            print('  FAIL timeout')
            return False, 'timeout'
        print(('  OK   ' if r.success else '  FAIL ') + r.message)
        return r.success, r.message

    # the camera measure needs the cube detector: check BEFORE the user jogs 15 points for nothing
    if node.count_publishers('/yolo_detector/cubes') == 0:
        import time
        time.sleep(1.5)                      # discovery
    if node.count_publishers('/yolo_detector/cubes') == 0:
        sys.exit('The cube detector is NOT running (nothing publishes /yolo_detector/cubes).\n'
                 'Start it first:  ros2 launch yolo_detector pose_estimation.launch.py')
    done = []
    if a.resume:
        ok, msg = call('resume')
        if not ok:
            sys.exit('nothing to resume')
        done = [tuple(d) for d in json.loads(msg)]
        print(f'resumed {len(done)} points')
    else:
        call('clear')
    n, stop, fails = len(done), False, 0
    for lv in a.levels:
        if stop:
            break
        todo = [(x, y) for x, y in POINTS if (round(x, 3), round(y, 3), lv) not in done]
        if not todo:
            continue
        input(f'\n=== LEVEL {lv}: build a stack of {lv} cube(s), keep it nearby, Enter to start ===')
        for i, (x, y) in enumerate(todo, 1):
            print(f'\n[level {lv}, point {i}/{len(todo)}] {x * 100:.0f} cm forward, {y * 100:+.0f} cm left')
            ok, _ = call(f'hover {x} {y} {lv}')
            if not ok:
                continue
            while True:
                k = input('  u/d = 2 mm, U/D = 5 mm, o/c = gripper | Enter = measure (top cube centred between '
                          'the fingers, at grab height) | s = skip, r = re-hover, q = finish: ').strip()
                if k in JOG:
                    call(f'jog {JOG[k]}')
                elif k in GRIP:
                    call(f'grip {GRIP[k]}')
                elif k == 'r':
                    call(f'hover {x} {y} {lv}')
                elif k in ('s', 'q', ''):
                    break
                else:
                    print('  ?')
            if k == 'q':
                stop = True
                break
            if k == 's':
                continue
            print('  hands off: arm moves')
            ok, msg = call('measure')
            n += ok
            fails = 0 if ok else fails + 1
            if fails >= 2:
                print('\n!! 2 measures in a row saw no cube. Stopping here so you do not jog more points for nothing.'
                      '\n   Check: is the stack in view and lit? `ros2 topic echo /yolo_detector/cubes --once` must show'
                      ' the cube.\n   Continue later with: arm_calib.py --resume')
                stop = True
                break
    if n >= 4:
        call('save')
    else:
        print(f'only {n} points measured: nothing saved (old calibration kept)')
    fut = node.create_client(SetString, '/skill/arm_default').call_async(SetString.Request(data=''))
    rclpy.spin_until_future_complete(node, fut, timeout_sec=20.0)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
