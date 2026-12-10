#!/usr/bin/env python3
"""Mock skill server + mock world model for testing mission_manager / llm_planner WITHOUT the robot.

Serves <prefix>/{goto,scan_zone,pick,place_on,press_button} (default prefix /mock/skill, so it can never be
confused with the real /skill/*), <prefix>/stop (Trigger, aborts the running/hanging skill),
/world_model/items (latched, zone items revealed when that zone is scanned) and /world_model/reset.
Skills check preconditions (right zone, gripper state, target present) and fail like the real robot would,
so a bad plan shows up as a failed step.
mock_tts (true): plays tts_node: /tts/say -> wait the speaking time -> /tts/done, and logs OVERLAP errors if a
new text arrives while still "speaking". asr_text ("" = off): serves /asr/listen returning that text.

REFUSES to run on ROS_DOMAIN_ID 11 (the real robot). Use a private domain:
  export ROS_DOMAIN_ID=42
  PYTHONPATH=~/ros2_ws/src/demo_mission python3 mock_skills.py [--ros-args -p fail_pick_times:=1 -p time_scale:=0.2]
Params: world_file (mock_world.json), prefix (/mock/skill), time_scale (1.0 -> goto 3 s, pick 2 s ...),
        fail_pick_times (0: first N picks fail), fail_stack_times (0: first N stacks fall off), unreachable_zone ("" e.g. zone_2), hang_skill ("" e.g. pick),
        prescanned (false: world model starts empty and fills as zones are scanned),
        mock_tts (true), tts_scale (1.0: speaking time multiplier), asr_text ("")
NOTE: skill services share one callback group, so hang_skill also blocks the other skills (on purpose: worst
case); stop / tts / asr have their own group. The hang ends on <prefix>/stop.
"""
import json
import os
import sys
import threading
import time

if os.environ.get('ROS_DOMAIN_ID', '0') == '11':
    sys.exit('mock_skills: refusing to run on ROS_DOMAIN_ID=11 (real robot). export ROS_DOMAIN_ID=42')

import rclpy  # noqa: E402
from interfaces.srv import SetString  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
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
        self.fail_stacks = int(p('fail_stack_times', 0).value)   # first N stacks fall: cube ends on the desk
        self.lost_targets = int(p('lost_target_times', 0).value)  # first N place_on cube_X: 'not confirmed', cube stays in the gripper
        self.unreachable = p('unreachable_zone', '').value
        self.hang = p('hang_skill', '').value
        self.zone, self.held, self.scanned, self.log = 'home', None, set(), []
        if p('prescanned', False).value:      # publish the full world at start (for skip_explore tests)
            self.scanned = set(self.truth['zones'])
        self.cubes = {it['label'][5:]: it['zone'] for it in self.truth['items'] if it['label'].startswith('cube_')}
        self.on = {}          # bottom colour -> colour on top
        self.pub = self.create_publisher(String, '/world_model/items', LATCHED)
        self.create_service(Trigger, '/world_model/reset', self.reset_cb)
        self.stop_evt = threading.Event()
        self.n_stops, self.tts_overlaps, self.tts_busy_until = 0, 0, 0.0
        other = ReentrantCallbackGroup()
        skills = MutuallyExclusiveCallbackGroup()
        for s in DURATION:
            self.create_service(SetString, f'{prefix}/{s}', lambda req, res, s=s: self.skill(s, req, res),
                                callback_group=skills)
        self.create_service(Trigger, f'{prefix}/stop', self.stop_cb, callback_group=other)
        self.tts_scale = float(p('tts_scale', 1.0).value)
        if p('mock_tts', True).value:
            self.done_pub = self.create_publisher(Bool, '/tts/done', 10)
            self.create_subscription(String, '/tts/say', self.tts_cb, 10, callback_group=other)
        else:
            self.create_subscription(String, '/tts/say', lambda m: self.get_logger().info(f'  TTS> {m.data}'), 10)
        self.asr_text = p('asr_text', '').value
        if self.asr_text:
            self.create_service(Trigger, '/asr/listen', self.asr_cb, callback_group=other)
            self.cmd_pub = self.create_publisher(String, '/mission/command', 10)   # like the real asr_node
        self.publish()
        self.get_logger().info(f'mock skills at {prefix}/*, world={list(self.truth["zones"].items())}')

    def publish(self):
        # cubes where they are NOW (the real world model follows picks / places / rescans; a static list made
        # the re-plan after a recovery start from stale positions)
        items, base = [], {}
        for it in self.truth['items']:
            if not it['label'].startswith('cube_'):
                if it['zone'] in self.scanned:
                    items.append(it)
                continue
            zone = self.cubes.get(it['label'][5:])
            if zone in self.scanned:
                cur = dict(it, zone=zone)
                if zone != it['zone']:                      # moved: its own spot on that desk
                    cur.update(x=float(zone[-1]) + 0.37 + 0.11 * len(base), y=0.37)
                base[it['label'][5:]] = cur
        for bottom, top in self.on.items():                 # stacked: same xy, one cube higher
            if bottom in base and top in base:
                base[top].update(x=base[bottom]['x'], y=base[bottom]['y'], z=float(base[bottom].get('z') or 0.0) + 0.03)
        items += list(base.values())
        zones = {z: v for z, v in self.truth['zones'].items() if z in self.scanned}
        self.pub.publish(String(data=json.dumps({'items': items, 'zones': zones})))

    def reset_cb(self, req, res):
        # a reset starts a new mission: also restore the arena (cubes back in place, gripper empty)
        self.scanned.clear()
        self.held = None
        self.cubes = {it['label'][5:]: it['zone'] for it in self.truth['items'] if it['label'].startswith('cube_')}
        self.on = {}          # bottom colour -> colour on top
        self.publish()
        res.success, res.message = True, 'reset'
        self.get_logger().info('world model reset')
        return res

    def stop_cb(self, req, res):
        self.n_stops += 1
        self.stop_evt.set()
        self.get_logger().warn(f'STOP called (#{self.n_stops})')
        res.success, res.message = True, 'mock robot stopped'
        return res

    def tts_cb(self, msg):
        now = time.time()
        if now < self.tts_busy_until:
            self.tts_overlaps += 1
            self.get_logger().error(f'  TTS OVERLAP #{self.tts_overlaps}: {msg.data!r} while still speaking')
        dur = (0.5 + 0.45 * len(msg.data.split())) * self.tts_scale
        self.tts_busy_until = now + dur
        self.get_logger().info(f'  TTS> {msg.data}  ({dur:.1f}s)')
        time.sleep(dur)
        self.done_pub.publish(Bool(data=True))

    def asr_cb(self, req, res):
        time.sleep(2.0 * self.scale)
        self.cmd_pub.publish(String(data=self.asr_text))
        res.success, res.message = True, self.asr_text
        self.get_logger().info(f'/asr/listen -> {self.asr_text!r}')
        return res

    def has(self, label, zone):
        return any(it['label'] == label and it['zone'] == zone for it in self.truth['items'])

    def skill(self, s, req, res):
        a = req.data
        self.log.append(f'{s}({a})')
        self.stop_evt.clear()
        if s == self.hang:
            self.get_logger().warn(f'{s}({a}) HANGING (hang_skill) until {s} is stopped')
            self.stop_evt.wait(3600)
        else:
            self.stop_evt.wait(DURATION[s] * self.scale)
        ok, msg = True, 'ok'
        if self.stop_evt.is_set():
            ok, msg = False, 'stopped'
        elif s == 'goto':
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
            elif a in self.on:
                ok, msg = False, f'the {self.on[a]} cube is on top of {a}'
            elif self.fail_picks > 0:
                self.fail_picks -= 1
                ok, msg = False, 'grasp missed (mock injected failure)'
            else:
                self.held, self.cubes[a] = a, 'gripper'
                self.on = {k: v for k, v in self.on.items() if v != a}
        elif s == 'place_on':
            if not self.held:
                ok, msg = False, 'gripper empty'
            elif a.startswith('cube_') and self.cubes.get(a[5:]) != self.zone:
                ok, msg = False, f'no {a} in {self.zone}'
            elif a.startswith('cube_') and a[5:] in self.on:
                ok, msg = False, f'{a} already has the {self.on[a[5:]]} cube on top (mock: it would fall)'
            elif a == 'hole' and not self.has('hole', self.zone):
                ok, msg = False, f'no hole in {self.zone}'
            elif a.startswith('next_to:') and not self.has('pic_' + a[8:], self.zone):
                ok, msg = False, f'no picture {a[8:]} in {self.zone}'
            elif a.startswith('zone_') and a != self.zone:
                ok, msg = False, f'robot is in {self.zone}, not {a}'
            elif a.startswith('cube_') and self.lost_targets > 0:
                self.lost_targets -= 1          # like hardware 2026-12-10: target cube not seen, still holding
                ok, msg = False, f'{a} not confirmed: close-up had 16 cube detections, none near the estimate (mock)'
            elif a.startswith('cube_') and self.fail_stacks > 0:
                self.fail_stacks -= 1          # like the real skill: released, looked, the cube is not on top
                self.cubes[self.held] = self.zone
                ok, msg = False, f'stack NOT verified: {self.held} is not on {a} (mock)'
                self.held = None
            else:
                self.cubes[self.held] = 'hole' if a == 'hole' else self.zone
                if a.startswith('cube_'):
                    self.on[a[5:]] = self.held
                self.held = None
        elif s == 'press_button':
            if not self.has('button', self.zone):
                ok, msg = False, f'no button in {self.zone}'
        if s in ('pick', 'place_on'):
            self.publish()
        self.get_logger().info(f'{s}({a}) -> {"OK" if ok else "FAIL"} {msg}  [zone={self.zone} held={self.held} '
                               f'stacks={self.on}]')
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
        node.get_logger().info(f'skill call log: {node.log}  stops={node.n_stops} '
                               f'tts_overlaps={node.tts_overlaps}')


if __name__ == '__main__':
    main()
