#!/usr/bin/env python3
"""Mission manager (owner: Member C).

State machine: IDLE -> EXPLORING -> PLANNING -> EXECUTING -> DONE | FAILED | CANCELLED  (then ready again)

  EXPLORING  /world_model/reset, then for each zone: goto(zone) + scan_zone()   (scripted, no LLM)
  PLANNING   /llm_planner/plan  data={"command", "world", "robot_zone"}
  EXECUTING  each plan step via <skill_prefix>/<skill> (SetString); say/done handled locally

Interfaces (frozen, see NODE_MAP.md):
  sub  /mission/command     std_msgs/String   raw command text (from asr_node or typed)
  sub  /world_model/items   std_msgs/String   JSON world model (latched)
  pub  /tts/say             std_msgs/String   text to speak
  pub  /mission/state       std_msgs/String   JSON {"state","command","step","n_steps","current","plan","detail","robot_zone","t"} (latched)
  srv  /mission/cancel      std_srvs/Trigger  stop after the current skill returns
  cli  <skill_prefix>/*     interfaces/srv/SetString   (skill_prefix default /skill)
  cli  /llm_planner/plan    interfaces/srv/SetString
  cli  /world_model/reset   std_srvs/Trigger

Parameters:
  dry_run (false)        print skill calls instead of calling them (planner is still called)
  skip_explore (false)   plan from the current world model (no reset, no goto/scan)
  skill_prefix (/skill)  e.g. /mock/skill to test against scripts/mock_skills.py
  zones ([zone_1, zone_2, zone_3]), start_zone ("") robot zone if skip_explore
  timeout_<skill>        per-skill timeouts [s]; plan_timeout [s]
  max_retries (1)        retries per failed skill (a failed pick does scan_zone before retrying)
  speak_progress (true), return_home (false), world_settle_s (1.0)

Test: ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack blue on red'}"
"""
import json
import threading
import time

import rclpy
from interfaces.srv import SetString
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from demo_mission.common import LATCHED

ROBOT_SKILLS = ['goto', 'scan_zone', 'pick', 'place_on', 'press_button']
DEFAULT_TIMEOUTS = {'goto': 120.0, 'scan_zone': 90.0, 'pick': 90.0, 'place_on': 90.0, 'press_button': 60.0}


class Cancelled(Exception):
    pass


class MissionFailed(Exception):
    pass


def _spoken(target):
    """place_on target -> words: 'on the red cube', 'in the hole', 'next to the horse', 'in zone 2'."""
    if target.startswith('cube_'):
        return f'on the {target[5:]} cube'
    if target.startswith('next_to:'):
        return f'next to the {target[8:].replace("_", " ")}'
    if target.startswith('zone_'):
        return f'in zone {target[5:]}'
    return f'in the {target}'


class MissionManager(Node):
    def __init__(self):
        super().__init__('mission_manager')
        p = self.declare_parameter
        self.dry_run = p('dry_run', False).value
        self.skip_explore = p('skip_explore', False).value
        self.prefix = p('skill_prefix', '/skill').value.rstrip('/')
        self.zones = list(p('zones', ['zone_1', 'zone_2', 'zone_3']).value)
        self.start_zone = p('start_zone', '').value
        self.timeouts = {k: float(p(f'timeout_{k}', v).value) for k, v in DEFAULT_TIMEOUTS.items()}
        self.plan_timeout = float(p('plan_timeout', 300.0).value)
        self.max_retries = int(p('max_retries', 1).value)
        self.speak_progress = p('speak_progress', True).value
        self.return_home = p('return_home', False).value
        self.world_settle_s = float(p('world_settle_s', 1.0).value)

        cbg = ReentrantCallbackGroup()
        self.world, self.world_stamp = {}, 0.0
        self.say_pub = self.create_publisher(String, '/tts/say', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', LATCHED)
        self.create_subscription(String, '/world_model/items', self.world_cb, LATCHED, callback_group=cbg)
        self.create_subscription(String, '/mission/command', self.command_cb, 10, callback_group=cbg)
        self.create_service(Trigger, '/mission/cancel', self.cancel_cb, callback_group=cbg)
        self.skill_cli = {s: self.create_client(SetString, f'{self.prefix}/{s}', callback_group=cbg)
                          for s in ROBOT_SKILLS}
        self.plan_cli = self.create_client(SetString, '/llm_planner/plan', callback_group=cbg)
        self.reset_cli = self.create_client(Trigger, '/world_model/reset', callback_group=cbg)

        self.lock = threading.Lock()
        self.busy = False
        self.cancel_evt = threading.Event()
        self.robot_zone = self.start_zone or None
        self.status = {'state': 'IDLE', 'command': '', 'step': 0, 'n_steps': 0, 'current': '', 'plan': [],
                       'detail': '', 'robot_zone': self.robot_zone}
        self.set_state('IDLE')
        self.get_logger().info(f'mission_manager ready (dry_run={self.dry_run}, skip_explore={self.skip_explore}, '
                               f'skills at {self.prefix}/*)')

    # ------------------------------------------------------------------ io
    def set_state(self, state=None, **kw):
        if state:
            self.status['state'] = state
        self.status.update(kw, robot_zone=self.robot_zone, t=round(time.time(), 2))
        self.state_pub.publish(String(data=json.dumps(self.status)))
        if state:
            self.get_logger().info(f'[{state}] {self.status.get("detail", "")}')

    def say(self, text):
        if text:
            self.get_logger().info(f'SAY: {text}')
            self.say_pub.publish(String(data=text))

    def world_cb(self, msg):
        try:
            self.world = json.loads(msg.data) if msg.data.strip() else {}
            self.world_stamp = time.time()
        except json.JSONDecodeError as e:
            self.get_logger().warn(f'bad /world_model/items JSON: {e}')

    def cancel_cb(self, req, res):
        if not self.busy:
            res.success, res.message = False, 'no mission running'
        else:
            self.cancel_evt.set()
            res.success, res.message = True, 'cancel requested; stopping after the current skill returns'
        self.get_logger().warn(res.message)
        return res

    def command_cb(self, msg):
        cmd = msg.data.strip()
        if not cmd:
            return
        with self.lock:
            if self.busy:
                self.get_logger().warn(f'busy ({self.status["state"]}), ignoring command {cmd!r}')
                self.say('I am busy with the current task.')
                return
            self.busy = True
            self.cancel_evt.clear()
        threading.Thread(target=self.run_mission, args=(cmd,), daemon=True).start()

    # ------------------------------------------------------------------ service calls
    def _call(self, client, req, timeout, what):
        """Blocking call from the worker thread. Returns the response or raises MissionFailed."""
        if not client.wait_for_service(timeout_sec=3.0):
            raise MissionFailed(f'service {client.srv_name} not available')
        done = threading.Event()
        fut = client.call_async(req)
        fut.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            client.remove_pending_request(fut)
            raise TimeoutError(f'{what} timed out after {timeout:.0f}s')
        if fut.exception() is not None:
            raise MissionFailed(f'{what} raised {fut.exception()}')
        return fut.result()

    def call_skill(self, skill, arg=''):
        """One skill call (no retry). Returns (ok, message)."""
        what = f'{skill}({arg})'
        self.set_state(current=what)
        if self.dry_run:
            self.get_logger().info(f'DRY-RUN would call {self.prefix}/{skill} data={arg!r}')
            ok, msg = True, 'dry-run'
        else:
            t = time.time()
            try:
                r = self._call(self.skill_cli[skill], SetString.Request(data=arg), self.timeouts[skill], what)
                ok, msg = r.success, r.message
            except (TimeoutError, MissionFailed) as e:
                ok, msg = False, str(e)
            self.get_logger().info(f'{what} -> ok={ok} ({time.time() - t:.1f}s) {msg}')
        if ok and skill == 'goto':
            self.robot_zone = arg
        return ok, msg

    def run_skill(self, skill, arg=''):
        """Skill with retry policy. Raises MissionFailed / Cancelled."""
        if self.cancel_evt.is_set():
            raise Cancelled()
        ok, msg = self.call_skill(skill, arg)
        for i in range(self.max_retries):
            if ok:
                break
            if self.cancel_evt.is_set():
                raise Cancelled()
            self.get_logger().warn(f'{skill}({arg}) failed: {msg} -> retry {i + 1}/{self.max_retries}')
            if skill == 'pick':
                self.say(f'Missed the {arg} cube, looking again.')
                self.call_skill('scan_zone', '')      # refresh the cube pose, then retry
            elif skill == 'goto':
                self.robot_zone = None
            ok, msg = self.call_skill(skill, arg)
        if not ok:
            raise MissionFailed(f'{skill}({arg}) failed: {msg}')
        return msg

    # ------------------------------------------------------------------ mission
    def run_mission(self, cmd):
        self.status.update(command=cmd, step=0, n_steps=0, current='', plan=[], detail='')
        try:
            self.say(f'Okay: {cmd}')
            if not self.skip_explore:
                self.explore()
            plan, say = self.make_plan(cmd)
            self.execute(plan, say)
            if self.return_home and self.robot_zone != 'home':
                self.run_skill('goto', 'home')
            self.set_state('DONE', detail='task complete', current='')
            self.say('Task complete.')
        except Cancelled:
            self.set_state('CANCELLED', detail='cancelled by request', current='')
            self.say('Mission cancelled.')
        except MissionFailed as e:
            self.set_state('FAILED', detail=str(e), current='')
            self.get_logger().error(f'mission failed: {e}')
        except Exception as e:  # noqa: BLE001  never leave the manager stuck in busy
            self.set_state('FAILED', detail=f'internal error: {e!r}', current='')
            self.get_logger().error(f'mission crashed: {e!r}')
            self.say('Sorry, something went wrong.')
        finally:
            with self.lock:
                self.busy = False

    def explore(self):
        self.set_state('EXPLORING', detail='resetting world model')
        self.say('Exploring the arena.')
        if self.dry_run:
            self.get_logger().info('DRY-RUN would call /world_model/reset')
        else:
            try:
                self._call(self.reset_cli, Trigger.Request(), 5.0, 'world_model reset')
            except (TimeoutError, MissionFailed) as e:
                self.get_logger().warn(f'world model reset failed: {e} (continuing)')
        reached = []
        for z in self.zones:
            self.set_state(detail=f'exploring {z}')
            try:
                self.run_skill('goto', z)
            except MissionFailed as e:      # skip an unreachable zone, plan with the rest
                self.get_logger().error(str(e))
                self.say(f'I could not reach zone {z[-1]}, skipping it.')
                continue
            try:
                self.run_skill('scan_zone', '')
                reached.append(z)
            except MissionFailed as e:
                self.get_logger().error(str(e))
                self.say(f'Scanning zone {z[-1]} failed.')
        if not reached and not self.dry_run:
            raise MissionFailed('could not explore any zone')
        time.sleep(self.world_settle_s)    # let the last detections reach /world_model/items

    def make_plan(self, cmd):
        n = len((self.world or {}).get('items', []))
        self.set_state('PLANNING', detail=f'planning with {n} world items')
        self.say('Let me think.')
        req = SetString.Request(data=json.dumps({'command': cmd, 'world': self.world or {},
                                                 'robot_zone': self.robot_zone or 'home'}))
        t = time.time()
        try:
            r = self._call(self.plan_cli, req, self.plan_timeout, 'planner')
        except (TimeoutError, MissionFailed) as e:
            self.say('Sorry, the planner is not responding.')
            raise MissionFailed(str(e))
        try:
            out = json.loads(r.message)
        except json.JSONDecodeError:
            out = {'plan': [], 'say': '', 'error': r.message}
        self.get_logger().info(f'planner ({time.time() - t:.1f}s, ok={r.success}): {r.message}')
        if not r.success or not out.get('plan'):
            self.say(out.get('say') or 'Sorry, I could not make a plan.')
            raise MissionFailed(f'planning failed: {out.get("error", r.message)}')
        if self.cancel_evt.is_set():
            raise Cancelled()
        return out['plan'], out.get('say', '')

    def execute(self, plan, say):
        self.set_state('EXECUTING', plan=plan, n_steps=len(plan), detail=say)
        self.say(say)
        for i, s in enumerate(plan, 1):
            skill, arg = s.get('skill', ''), s.get('arg', '')
            self.set_state(step=i, current=f'{skill}({arg})', detail=f'step {i}/{len(plan)}')
            if skill == 'say':
                self.say(arg)
            elif skill == 'done':
                break
            elif skill in ROBOT_SKILLS:
                if self.speak_progress:
                    self.say({'goto': f'Going to zone {arg[-1]}.' if arg.startswith('zone_') else 'Going home.',
                              'pick': f'Picking the {arg} cube.',
                              'place_on': f'Placing it {_spoken(arg)}.',
                              'press_button': 'Pressing the button.',
                              'scan_zone': 'Looking around.'}[skill])
                try:
                    self.run_skill(skill, arg)
                except MissionFailed:
                    self.say(f'Sorry, I could not {skill.replace("_", " ")} {arg}.'.replace(' .', '.'))
                    raise
            else:
                raise MissionFailed(f'unknown skill in plan: {skill}')


def main():
    rclpy.init()
    node = MissionManager()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
