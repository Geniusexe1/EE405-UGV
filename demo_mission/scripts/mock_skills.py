#!/usr/bin/env python3
"""Mock skill server + mock world model for testing mission_manager / llm_planner WITHOUT the robot.

Serves <prefix>/{goto,scan_zone,pick,place_on,press_button} (default prefix /mock/skill, so it can never be
confused with the real /skill/*), /world_model/items (latched, zone items revealed when that zone is scanned)
and /world_model/reset. Skills check preconditions (right zone, gripper state, target present) and fail like
the real robot would, so a bad plan shows up as a failed step. Logs /tts/say.

REFUSES to run on ROS_DOMAIN_ID 11 (the real robot). Use a private domain:
  export ROS_DOMAIN_ID=42
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 mock_skills.py [--ros-args -p fail_pick_times:=1 -p time_scale:=0.2]
Params: world_file (mock_world.json), prefix (/mock/skill), time_scale (1.0 -> goto 3 s, pick 2 s ...),
        fail_pick_times (0: first N picks fail), unreachable_zone ("" e.g. zone_2), hang_skill ("" e.g. pick),
        prescanned (false: world model starts empty and fills as zones are scanned)
NOTE: services share one callback group, so hang_skill also blocks the other mock services (on purpose: worst case).
"""
import json
import os
import sys
import time

if os.environ.get('ROS_DOMAIN_ID', '0') == '11':
    sys.exit('mock_skills: refusing to run on ROS_DOMAIN_ID=11 (real robot). export ROS_DOMAIN_ID=42')

import rclpy  # noqa: E402
from interfaces.srv import SetString  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from demo_mission.common import LATCHED  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DURATION = {'goto': 3.0, 'scan_zone': 2.0, 'pick': 2.0, 'place_on': 2.0, 'press_button': 1.0}


class MockSkills(Node):
    def __init__(self):
        super().__init__('mock_skills')
        p = self.declare_parameter
        self.truth = json.load(open(p('world_file', os.path.join(HERE, 'mock_world.json')).value))
        prefix = p('prefix', '/mock/skill').value.rstrip('/')
        if prefix == '/skill':
            raise SystemExit('mock_skills: prefix /skill is reserved for the real skill_server')
        self.scale = float(p('time_scale', 1.0).value)
        self.fail_picks = int(p('fail_pick_times', 0).value)
        self.unreachable = p('unreachable_zone', '').value
        self.hang = p('hang_skill', '').value
        self.zone, self.held, self.scanned, self.log = 'home', None, set(), []
        if p('prescanned', False).value:      # publish the full world at start (for skip_explore tests)
            self.scanned = set(self.truth['zones'])
        self.cubes = {it['label'][5:]: it['zone'] for it in self.truth['items'] if it['label'].startswith('cube_')}
        self.pub = self.create_publisher(String, '/world_model/items', LATCHED)
        self.create_service(Trigger, '/world_model/reset', self.reset_cb)
        self.create_subscription(String, '/tts/say', lambda m: self.get_logger().info(f'  TTS> {m.data}'), 10)
        for s in DURATION:
            self.create_service(SetString, f'{prefix}/{s}', lambda req, res, s=s: self.skill(s, req, res))
        self.publish()
        self.get_logger().info(f'mock skills at {prefix}/*, world={list(self.truth["zones"].items())}')

    def publish(self):
        items = [it for it in self.truth['items'] if it['zone'] in self.scanned]
        zones = {z: v for z, v in self.truth['zones'].items() if z in self.scanned}
        self.pub.publish(String(data=json.dumps({'items': items, 'zones': zones})))

    def reset_cb(self, req, res):
        # a reset starts a new mission: also restore the arena (cubes back in place, gripper empty)
        self.scanned.clear()
        self.held = None
        self.cubes = {it['label'][5:]: it['zone'] for it in self.truth['items'] if it['label'].startswith('cube_')}
        self.publish()
        res.success, res.message = True, 'reset'
        self.get_logger().info('world model reset')
        return res

    def has(self, label, zone):
        return any(it['label'] == label and it['zone'] == zone for it in self.truth['items'])

    def skill(self, s, req, res):
        a = req.data
        self.log.append(f'{s}({a})')
        if s == self.hang:
            self.get_logger().warn(f'{s}({a}) HANGING (hang_skill)')
            time.sleep(3600)
        time.sleep(DURATION[s] * self.scale)
        ok, msg = True, 'ok'
        if s == 'goto':
            if a not in ('zone_1', 'zone_2', 'zone_3', 'home'):
                ok, msg = False, f'unknown zone {a}'
            elif a == self.unreachable:
                ok, msg = False, 'nav2 aborted (mock unreachable)'
            else:
                self.zone = a
        elif s == 'scan_zone':
            if self.zone == 'home':
                ok, msg = False, 'not in a zone'
            else:
                self.scanned.add(self.zone)
                self.publish()
                msg = f'scanned {self.zone}'
        elif s == 'pick':
            if self.held:
                ok, msg = False, f'already holding {self.held}'
            elif self.cubes.get(a) != self.zone:
                ok, msg = False, f'no {a} cube in {self.zone}'
            elif self.fail_picks > 0:
                self.fail_picks -= 1
                ok, msg = False, 'grasp missed (mock injected failure)'
            else:
                self.held, self.cubes[a] = a, 'gripper'
        elif s == 'place_on':
            if not self.held:
                ok, msg = False, 'gripper empty'
            elif a.startswith('cube_') and self.cubes.get(a[5:]) != self.zone:
                ok, msg = False, f'no {a} in {self.zone}'
            elif a == 'hole' and not self.has('hole', self.zone):
                ok, msg = False, f'no hole in {self.zone}'
            elif a.startswith('next_to:') and not self.has('pic_' + a[8:], self.zone):
                ok, msg = False, f'no picture {a[8:]} in {self.zone}'
            elif a.startswith('zone_') and a != self.zone:
                ok, msg = False, f'robot is in {self.zone}, not {a}'
            else:
                self.cubes[self.held] = 'hole' if a == 'hole' else self.zone
                self.held = None
        elif s == 'press_button':
            if not self.has('button', self.zone):
                ok, msg = False, f'no button in {self.zone}'
        self.get_logger().info(f'{s}({a}) -> {"OK" if ok else "FAIL"} {msg}  [zone={self.zone} held={self.held}]')
        res.success, res.message = ok, msg
        return res


def main():
    rclpy.init()
    node = MockSkills()
    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(f'skill call log: {node.log}')


if __name__ == '__main__':
    main()
