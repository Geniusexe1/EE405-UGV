#!/usr/bin/env python3
"""Mission manager (owner: Member C).

State machine: IDLE -> EXPLORING -> PLANNING -> EXECUTING -> DONE | FAILED | CANCELLED  (then ready again)

  EXPLORING  /world_model/reset, then for each zone: goto(zone) + scan_zone()   (scripted, no LLM)
  PLANNING   /llm_planner/plan  data={"command", "world", "robot_zone"}
  EXECUTING  each plan step via <skill_prefix>/<skill> (SetString); say/done handled locally

Interfaces (frozen, see NODE_MAP.md):
  sub  /mission/command     std_msgs/String   raw command text (from asr_node or typed) -> starts a mission
  sub  /world_model/items   std_msgs/String   JSON world model (latched)
  pub  /tts/say             std_msgs/String   text to speak, ONE AT A TIME (queued here, next one after /tts/done)
  sub  /tts/done            std_msgs/Bool     tts_node finished an utterance (timeout if tts_node is absent)
  pub  /mission/state       std_msgs/String   JSON {"state","command","step","n_steps","current","plan","detail","robot_zone","t"} (latched)
  srv  /mission/start       std_srvs/Trigger  use_asr:=true -> LISTENING: /asr/listen gives the command, mission starts;
                                              message = the command heard. use_asr:=false -> starts `default_command`
  srv  /mission/cancel      std_srvs/Trigger  cancel: calls <skill_prefix>/stop at once, aborts the running skill
  cli  <skill_prefix>/*     interfaces/srv/SetString   (skill_prefix default /skill)
  cli  <skill_prefix>/stop  std_srvs/Trigger  stop the robot; called on cancel and on a skill timeout (optional)
  cli  /asr/listen          std_srvs/Trigger  record + transcribe one utterance (only with use_asr)
  cli  /llm_planner/plan    interfaces/srv/SetString
  cli  /world_model/reset   std_srvs/Trigger

Parameters:
  dry_run (false)        print skill calls instead of calling them (planner is still called)
  skip_explore (false)   plan from the current world model (no reset, no goto/scan)
  skill_prefix (/skill)  e.g. /mock/skill to test against scripts/mock_skills.py
  zones ([zone_1, zone_2, zone_3]), start_zone ("") robot zone if skip_explore
  timeout_<skill>        per-skill timeouts [s]; plan_timeout [s]
  max_retries (1)        retries per failed skill (a failed pick does scan_zone before retrying)
  speak_progress (true), return_home (true: also after a failed mission), place_retries (2), replans (2: after a
  failed step put the held cube down, scan, plan the command again), world_settle_s (1.0)
  use_asr (false)        /mission/start listens via /asr/listen; asr_timeout (40 s), asr_attempts (2)
  default_command ("")   command for /mission/start when use_asr is false
  tts_timeout_s (4.0)    extra wait for /tts/done on top of the estimated speaking time (0.45 s/word)
  stop_grace_s (10.0)    after cancel/stop, how long to wait for the running skill to return

Test: ros2 topic pub --once /mission/command std_msgs/String "{data: 'stack blue on red'}"
"""
import json
import re
import threading
import time

import rclpy
from interfaces.srv import SetString
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from demo_mission.common import LATCHED

ROBOT_SKILLS = ['goto', 'scan_zone', 'pick', 'place_on', 'press_button']
# place_on 240 s: an insertion into the hole takes ~55 s and a wedged cube is pulled out and inserted again, up to
# twice (12-12: the 90 s limit stopped the second insertion just as the cube was lined up to 0.1 mm)
DEFAULT_TIMEOUTS = {'goto': 240.0, 'scan_zone': 90.0, 'pick': 90.0, 'place_on': 240.0, 'press_button': 60.0}


class Cancelled(Exception):
    pass


class MissionFailed(Exception):
    pass


def speech_time(text):
    """Rough speaking time [s] of `text` at piper's default speed."""
    return 0.5 + 0.45 * len(text.split())


class Speaker:
    """Queues /tts/say so utterances never overlap: the next text is published only after /tts/done
    (or a timeout, so a missing tts_node never blocks anything). After 2 timeouts in a row tts_node is
    treated as absent (no waiting) until a /tts/done arrives again."""

    def __init__(self, node, extra_timeout=4.0, max_queue=10):
        self.node, self.extra, self.max_queue = node, extra_timeout, max_queue
        self.pub = node.create_publisher(String, '/tts/say', 10)
        self.q, self.cv = [], threading.Condition()
        self.done_evt = threading.Event()
        self.speaking = False
        self.misses = 0
        threading.Thread(target=self._worker, daemon=True).start()

    def done_cb(self, _msg):
        if self.misses >= 2:
            self.node.get_logger().info('tts_node is back (/tts/done received)')
        self.misses = 0
        self.done_evt.set()

    def say(self, text, wait=False, timeout=None):
        with self.cv:
            if len(self.q) >= self.max_queue:
                self.node.get_logger().warn(f'speech queue full, dropped: {self.q.pop(0)!r}')
            self.q.append(text)
            self.cv.notify_all()
        if wait:
            self.wait_idle(timeout)

    def flush(self):
        """Drop everything not yet sent (e.g. progress messages after a cancel)."""
        with self.cv:
            self.q.clear()

    def wait_idle(self, timeout=None):
        t_end = time.time() + (timeout if timeout is not None else 60.0)
        with self.cv:
            while (self.q or self.speaking) and time.time() < t_end:
                self.cv.wait(0.1)
        return not (self.q or self.speaking)

    def _worker(self):
        while rclpy.ok():
            with self.cv:
                while not self.q:
                    self.cv.wait(0.5)
                    if not rclpy.ok():
                        return
                text = self.q.pop(0)
                self.speaking = True
            try:
                self.done_evt.clear()
                self.pub.publish(String(data=text))
                if self.misses < 2:
                    if self.done_evt.wait(speech_time(text) + self.extra):
                        self.misses = 0
                    else:
                        self.misses += 1
                        self.node.get_logger().warn(
                            f'no /tts/done for {text!r}' + (' -> assuming tts_node is absent, not waiting'
                                                           if self.misses >= 2 else ''))
            finally:
                with self.cv:
                    self.speaking = False
                    self.cv.notify_all()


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
        self.return_home = p('return_home', True).value    # back to the start pose after EVERY mission (user 12-08)
        self.place_retries = int(p('place_retries', 2).value)   # re-stack attempts when a stack is not verified
        self.replans = int(p('replans', 3).value)   # after a failed step: put the cube down, look again, plan again
        # quick exploration (user 2026-12-11): one picture per zone from ~30 cm back, read by Gemini while the
        # robot drives on; a zone gets its close scan (positions) only when the plan first works there
        self.quick_explore = p('quick_explore', True).value
        self.scanned = set()        # zones that had a close scan_zone in this mission
        self.placed_zones = set()   # zones where this mission put a cube down
        self.held = None            # colour of the last cube picked (for the re-stack recovery)
        self.world_settle_s = float(p('world_settle_s', 1.0).value)
        self.use_asr = p('use_asr', False).value
        self.asr_timeout = float(p('asr_timeout', 40.0).value)
        self.asr_attempts = int(p('asr_attempts', 2).value)
        self.default_command = p('default_command', '').value
        self.stop_grace_s = float(p('stop_grace_s', 10.0).value)

        cbg = ReentrantCallbackGroup()
        self.world, self.world_stamp = {}, 0.0
        self.speaker = Speaker(self, float(p('tts_timeout_s', 4.0).value))
        self.state_pub = self.create_publisher(String, '/mission/state', LATCHED)
        self.create_subscription(String, '/world_model/items', self.world_cb, LATCHED, callback_group=cbg)
        self.create_subscription(String, '/mission/command', self.command_cb, 10, callback_group=cbg)
        self.create_subscription(Bool, '/tts/done', self.speaker.done_cb, 10, callback_group=cbg)
        self.create_service(Trigger, '/mission/cancel', self.cancel_cb, callback_group=cbg)
        self.create_service(Trigger, '/mission/start', self.start_cb, callback_group=cbg)
        self.skill_cli = {s: self.create_client(SetString, f'{self.prefix}/{s}', callback_group=cbg)
                          for s in ROBOT_SKILLS}
        self.stop_cli = self.create_client(Trigger, f'{self.prefix}/stop', callback_group=cbg)
        self.asr_cli = self.create_client(Trigger, '/asr/listen', callback_group=cbg)
        self.ignore_cmd = ('', 0.0)    # (text, until): asr_node also publishes what /asr/listen heard
        self.plan_cli = self.create_client(SetString, '/llm_planner/plan', callback_group=cbg)
        self.reset_cli = self.create_client(Trigger, '/world_model/reset', callback_group=cbg)
        self.remove_cli = self.create_client(SetString, '/world_model/remove', callback_group=cbg)

        self.lock = threading.Lock()
        self.busy = False
        self.cancel_evt = threading.Event()
        self.robot_zone = self.start_zone or None
        self.status = {'state': 'IDLE', 'command': '', 'step': 0, 'n_steps': 0, 'current': '', 'plan': [],
                       'detail': '', 'robot_zone': self.robot_zone}
        self.set_state('IDLE')
        self.get_logger().info(f'mission_manager ready (dry_run={self.dry_run}, skip_explore={self.skip_explore}, '
                               f'use_asr={self.use_asr}, skills at {self.prefix}/*)')

    # ------------------------------------------------------------------ io
    def set_state(self, state=None, **kw):
        if state:
            self.status['state'] = state
        self.status.update(kw, robot_zone=self.robot_zone, t=round(time.time(), 2))
        self.state_pub.publish(String(data=json.dumps(self.status)))
        if state:
            self.get_logger().info(f'[{state}] {self.status.get("detail", "")}')

    def say(self, text, wait=False):
        if text:
            self.get_logger().info(f'SAY: {text}')
            self.speaker.say(text, wait=wait)

    def stop_robot(self, why, wait=0.0):
        """Call <prefix>/stop if skill_server offers it (tolerated if absent). wait>0: wait for the answer."""
        if self.dry_run:
            return
        if not self.stop_cli.service_is_ready():
            self.get_logger().warn(f'{self.prefix}/stop not available ({why}); cannot stop the robot actively')
            return
        self.get_logger().warn(f'calling {self.prefix}/stop ({why})')
        fut = self.stop_cli.call_async(Trigger.Request())
        if wait > 0:
            done = threading.Event()
            fut.add_done_callback(lambda _f: done.set())
            if done.wait(wait) and fut.exception() is None:
                self.get_logger().info(f'stop -> {fut.result().message}')
            else:
                self.get_logger().warn('stop did not answer')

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
            self.speaker.flush()
            self.stop_robot('cancel')
            res.success, res.message = True, 'cancel requested; robot stop sent, aborting the current skill'
        self.get_logger().warn(res.message)
        return res

    def _claim(self):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            self.cancel_evt.clear()
            return True

    def command_cb(self, msg):
        cmd = msg.data.strip()
        if not cmd:
            return
        text, until = self.ignore_cmd
        if self.status['state'] == 'LISTENING' or (cmd == text and time.time() < until):
            self.get_logger().info(f'/mission/command {cmd!r} ignored (already taken from /asr/listen)')
            return
        if not self._claim():
            self.get_logger().warn(f'busy ({self.status["state"]}), ignoring command {cmd!r}')
            self.say('I am busy with the current task.')
            return
        threading.Thread(target=self.run_mission, args=(cmd,), daemon=True).start()

    def start_cb(self, req, res):
        """/mission/start: get the command by voice (use_asr) or use default_command, then run the mission."""
        if not self._claim():
            res.success, res.message = False, f'busy ({self.status["state"]})'
            return res
        cmd = ''
        try:
            if self.use_asr:
                cmd = self.listen()
            else:
                cmd = self.default_command.strip()
                if not cmd:
                    res.success, res.message = False, ('use_asr is false and no default_command set: '
                                                       'publish /mission/command instead')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'listen failed: {e!r}')
        if not cmd:
            with self.lock:
                self.busy = False
            if self.status['state'] == 'LISTENING':
                self.set_state('IDLE', detail='no command heard', current='')
            if not res.message:
                res.success, res.message = False, 'no command heard'
            return res
        threading.Thread(target=self.run_mission, args=(cmd,), daemon=True).start()
        res.success, res.message = True, cmd
        return res

    def listen(self):
        """Ask asr_node for one utterance. Returns the command text or ''."""
        self.status.update(command='', step=0, n_steps=0, plan=[])
        self.set_state('LISTENING', detail='waiting for a voice command', current='')
        if not self.asr_cli.wait_for_service(timeout_sec=2.0):
            self.say('My microphone is not ready.')
            self.get_logger().error('/asr/listen not available (start with asr:=true)')
            return ''
        for attempt in range(self.asr_attempts):
            # finish speaking first: asr_node mutes the mic while we talk
            self.say('I am listening.' if attempt == 0 else 'Sorry, I did not catch that. Please say it again.',
                     wait=True)
            if self.cancel_evt.is_set():
                return ''
            try:
                r = self._call(self.asr_cli, Trigger.Request(), self.asr_timeout, 'asr listen')
            except (TimeoutError, MissionFailed) as e:
                self.get_logger().warn(f'asr: {e}')
                continue
            text = (r.message or '').strip() if r.success else ''
            self.get_logger().info(f'asr heard: {text!r} (ok={r.success}, {r.message!r})')
            if text:
                self.ignore_cmd = (text, time.time() + 5.0)
                return text
        self.say('I did not hear a command.')
        return ''

    # ------------------------------------------------------------------ service calls
    def _call(self, client, req, timeout, what, abortable=True, grace=0.0):
        """Blocking call from the worker thread. Returns the response or raises MissionFailed."""
        if not client.wait_for_service(timeout_sec=3.0):
            raise MissionFailed(f'service {client.srv_name} not available')
        done = threading.Event()
        fut = client.call_async(req)
        fut.add_done_callback(lambda _f: done.set())
        t_end = time.time() + timeout
        while not done.wait(0.1):
            if self.cancel_evt.is_set() and abortable:
                # cancel_cb already sent <prefix>/stop: give the skill a moment to return cleanly
                if grace > 0:
                    done.wait(grace)
                if not done.is_set():
                    client.remove_pending_request(fut)
                raise Cancelled()
            if time.time() > t_end:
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
                r = self._call(self.skill_cli[skill], SetString.Request(data=arg), self.timeouts[skill], what,
                               grace=self.stop_grace_s)
                ok, msg = r.success, r.message
            except TimeoutError as e:
                ok, msg = False, str(e)
                self.stop_robot(f'{what} timed out', wait=3.0)
            except MissionFailed as e:
                ok, msg = False, str(e)
            self.get_logger().info(f'{what} -> ok={ok} ({time.time() - t:.1f}s) {msg}')
        if ok and skill == 'goto':
            self.robot_zone = None if ' view' in arg else arg
        if ok and skill == 'scan_zone' and self.robot_zone and not arg.startswith('glance'):
            self.scanned.add(self.robot_zone)
        return ok, msg

    def run_skill(self, skill, arg=''):
        """Skill with retry policy. Raises MissionFailed / Cancelled."""
        if self.cancel_evt.is_set():
            raise Cancelled()
        ok, msg = self.call_skill(skill, arg)
        # a stack that did not hold (skill_server looked and the cube is not on the target): the cube lies
        # somewhere on the desk -> scan, pick it up again, stack again
        n = 0
        while (not ok and skill == 'place_on' and 'NOT verified' in msg and self.held and n < self.place_retries):
            if self.cancel_evt.is_set():
                raise Cancelled()
            n += 1
            self.get_logger().warn(f'place_on({arg}) failed: {msg} -> re-stack {n}/{self.place_retries}')
            self.say(f'The {self.held} cube did not stay on top. Trying again.')
            self.call_skill('scan_zone', 'quick')
            ok, msg = self.call_skill('pick', self.held)
            if not ok:
                self.call_skill('scan_zone', 'detail')
                ok, msg = self.call_skill('pick', self.held)
            if not ok:
                raise MissionFailed(f'place_on({arg}): could not pick the {self.held} cube up again: {msg}')
            ok, msg = self.call_skill('place_on', arg)
        if not ok and skill == 'place_on' and 'NOT verified' in msg:
            raise MissionFailed(f'{skill}({arg}) failed: {msg}')
        for i in range(self.max_retries):
            if ok:
                break
            if self.cancel_evt.is_set():
                raise Cancelled()
            self.get_logger().warn(f'{skill}({arg}) failed: {msg} -> retry {i + 1}/{self.max_retries}')
            if skill == 'pick':
                self.say(f'Missed the {arg} cube, looking again.')
                self.call_skill('scan_zone', 'detail')     # missed: the three-way look at the table, then retry
            elif skill == 'goto':
                self.robot_zone = None
            ok, msg = self.call_skill(skill, arg)
        # THE MISSION COMES FIRST (user 2026-12-17): before giving a step up, start over from somewhere better.
        if not ok and skill == 'goto' and arg != 'home' and ' view' not in arg and not self.dry_run:
            # could not get there: the map position may have drifted. Home has its own laser reference: go there,
            # get re-anchored, try again (twice)
            for n in range(2):
                if self.cancel_evt.is_set():
                    raise Cancelled()
                self.get_logger().warn(f'goto({arg}) failed ({msg[:100]}) -> home first, then again ({n + 1}/2)')
                self.say('I will start again from home.')
                self.call_skill('goto', 'home')
                ok, msg = self.call_skill('goto', arg)
                if ok:
                    break
        if not ok and skill == 'pick' and self.robot_zone and self.robot_zone.startswith('zone_') and not self.dry_run:
            # still no grip: back off, dock afresh, look at everything again, pick once more
            zone = self.robot_zone
            self.get_logger().warn(f'pick({arg}) failed ({msg[:100]}) -> backing off, docking again, detailed scan')
            self.say(f'Let me look at the {arg} cube from further back.')
            if self.call_skill('goto', f'{zone} view')[0] and self.call_skill('goto', zone)[0]:
                self.call_skill('scan_zone', 'detail')
                ok, msg = self.call_skill('pick', arg)
        if not ok:
            raise MissionFailed(f'{skill}({arg}) failed: {msg}')
        if skill == 'pick':
            self.held = arg
        elif skill == 'place_on':
            self.held = None
            if self.robot_zone:
                self.placed_zones.add(self.robot_zone)
        return msg

    # ------------------------------------------------------------------ mission
    def run_mission(self, cmd):
        self.status.update(command=cmd, step=0, n_steps=0, current='', plan=[], detail='')
        self.cmd_resolved = None
        try:
            self.say(f'Okay: {cmd}')
            if not self.skip_explore:
                self.explore()
            plan, say = self.make_plan(cmd)
            for attempt in range(self.replans + 1):
                try:
                    self.execute(plan, say)
                    break
                except MissionFailed as e:
                    # A step failed for good (e.g. the cube to stack on is not where the plan thought).
                    # Do not give up holding a cube: put it down here, look at this zone again and plan the
                    # WHOLE command again from what is really there (user, 2026-12-10).
                    if attempt >= self.replans or self.dry_run:
                        raise
                    self.get_logger().warn(f'step failed ({e}) -> recovery {attempt + 1}/{self.replans}: '
                                           f'put down, scan, re-plan')
                    self.set_state(detail=f'recovering: {str(e)[:80]}')
                    self.say('That did not work. Let me look again and re-plan.')
                    was_held, put_zone = self.held, None
                    if self.held and self.robot_zone and self.robot_zone.startswith('zone_'):
                        ok, msg = self.call_skill('place_on', self.robot_zone)
                        self.get_logger().info(f'recovery: put the {self.held} cube down -> {ok} {msg[:120]}')
                        if ok:
                            self.held, put_zone = None, self.robot_zone
                    if self.robot_zone and self.robot_zone.startswith('zone_'):
                        self.call_skill('scan_zone', 'quick')
                    time.sleep(self.world_settle_s)
                    # FIRST recovery: keep the plan and go on from the step that failed (user, 2026-12-18: a re-plan
                    # must keep its context. "Swap blue and red" planned afresh half-way through means something
                    # else: the cubes are no longer where the command found them). A plan from scratch only when
                    # the same plan fails a second time.
                    rest = list(getattr(self, 'plan_now', None) or [])[getattr(self, 'plan_pos', 0):]
                    if attempt == 0 and rest:
                        first = rest[0]
                        if put_zone and first.get('skill') == 'place_on' and first.get('arg') == put_zone:
                            rest = rest[1:]                    # the recovery has just done that very step
                        elif put_zone and was_held:
                            rest = [{'skill': 'pick', 'arg': was_held}] + rest
                        plan, say = rest, 'I will go on with my plan.'
                        self.get_logger().info('recovery: going on with the same plan: '
                                               + ', '.join(f"{s_.get('skill')} {s_.get('arg', '')}".strip() for s_ in plan))
                    else:
                        plan, say = self.make_plan(cmd)
            self.go_home()
            self.set_state('DONE', detail='task complete', current='')
            self.say('Task complete.')
        except Cancelled:
            self.speaker.flush()
            self.set_state('CANCELLED', detail='cancelled by request', current='')
            self.say('Mission cancelled.')
        except MissionFailed as e:
            self.set_state('FAILED', detail=str(e), current='')
            self.get_logger().error(f'mission failed: {e}')
            try:                    # whatever went wrong: end at the start position
                self.go_home()
            except (MissionFailed, Cancelled) as e2:
                self.get_logger().error(f'could not return home: {e2}')
            self.set_state('FAILED', detail=str(e), current='')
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
                self._call(self.reset_cli, Trigger.Request(), 5.0, 'world_model reset', abortable=False)
            except (TimeoutError, MissionFailed) as e:
                self.get_logger().warn(f'world model reset failed: {e} (continuing)')
        self.scanned, self.placed_zones = set(), set()
        todo = list(self.zones)
        if self.quick_explore and not self.dry_run:
            todo = self.explore_quick()
        reached = [z for z in self.zones if z not in todo]

        def visit(z):
            self.set_state(detail=f'exploring {z}')
            try:
                self.run_skill('goto', z)
            except MissionFailed as e:      # unreachable for now: the second pass below tries again
                self.get_logger().error(str(e))
                return False
            try:
                msg = self.run_skill('scan_zone', 'explore')   # first look: at most one cube per desk
                # the looks that can name the picture ('high' = whole sheet, 'wide') both failed (API 503 /
                # timeout): the picture is missing and "next to the X" becomes impossible: look again
                for _ in range(2):
                    bad = r': (vlm failed|vlm timeout|/vlm/detect not available)'
                    if not (re.search('wide' + bad, msg or '') and re.search('high' + bad, msg or '')):
                        break
                    self.get_logger().warn(f'{z}: picture look failed ({msg[:80]}...) -> scanning again')
                    self.say('Looking again.')
                    msg = self.run_skill('scan_zone', 'explore')
                return True
            except MissionFailed as e:
                self.get_logger().error(str(e))
                self.say(f'Scanning zone {z[-1]} failed.')
                return False

        for z in todo:
            if visit(z):
                reached.append(z)
        # a zone missed in the first pass (lidar stall, blocked path...) gets ONE more try before planning:
        # planning with a third of the arena unknown just produces "there is no apple picture" (2026-12-10)
        for z in [z for z in self.zones if z not in reached]:
            if self.cancel_evt.is_set():
                raise Cancelled()
            self.say(f'Trying zone {z[-1]} again.')
            time.sleep(3.0)
            if visit(z):
                reached.append(z)
            else:
                self.say(f'I could not reach zone {z[-1]}, skipping it.')
        if not reached and not self.dry_run:
            raise MissionFailed('could not explore any zone')
        time.sleep(self.world_settle_s)    # let the last detections reach /world_model/items

    def explore_quick(self):
        """One picture per zone from the view pose, read in the background while the robot drives to the next.
        Returns the zones that still need the full visit (picture not taken / not read / no zone picture found).
        (A "cube colour missing -> look closer" rule sent the robot back to two zones on 2026-12-11: the arena
        held one cube. A desk without a cube is normal.)"""
        snapped, rear = [], []
        for z in self.zones:
            if self.cancel_evt.is_set():
                raise Cancelled()
            self.set_state(detail=f'quick look at {z}')
            ok, msg = self.call_skill('goto', f'{z} view')
            if ok and 'REAR camera' in msg:
                rear.append(z)
            if ok:
                ok, msg = self.call_skill('scan_zone', f'glance {z}')
            if ok:
                snapped.append(z)
            else:
                self.get_logger().warn(f'quick look at {z} failed ({msg[:120]}): full visit later')
        res = {}
        if snapped:
            self.set_state(detail='waiting for the pictures to be read')
            ok, msg = self.call_skill('scan_zone', 'glance_wait')
            try:
                res = json.loads(msg) if ok else {}
            except ValueError:
                res = {}
        # The rear camera sits low (30 cm) and sees a box top almost edge-on: if no picture shows the hole, the
        # zones seen from behind are looked at again from the front (the arena always has one hole).
        # ... only when the command is about the hole (12-12: the re-look cost 30 s in a run), nearest zone
        # first (the robot stands at the last one), and it stops at the first zone that shows the hole.
        has_hole = lambda: any('hole' in (r or {}).get('labels', []) for r in res.values() if isinstance(r, dict))  # noqa: E731
        if rear and not has_hole() and 'hole' in str(self.status.get('command', '')).lower():
            self.get_logger().warn(f'no hole in any picture: looking at {rear} again with the front camera')
            for z in reversed(rear):
                ok, msg = self.call_skill('goto', f'{z} view front')
                if ok:
                    ok, msg = self.call_skill('scan_zone', f'glance {z}')
                if ok:
                    ok, msg = self.call_skill('scan_zone', 'glance_wait')
                    try:
                        res.update(json.loads(msg) if ok else {})
                    except ValueError:
                        pass
                if has_hole():
                    break
        need = [z for z in self.zones
                if z not in snapped or not (res.get(z) or {}).get('ok') or not (res.get(z) or {}).get('picture')]
        self.get_logger().info(f'quick exploration: {json.dumps(res)[:600]} -> full visit needed: {need or "none"}')
        if need:
            self.say('Taking a closer look at zone ' + ' and '.join(z[-1] for z in need) + '.')
        time.sleep(self.world_settle_s)
        return need

    def ensure_scanned(self, zone, rest):
        """After a goto: the first time the plan WORKS at a zone it only saw from afar, scan it up close
        (cube / button / hole positions, hole box or plain desk). Cubes the picture claimed but the close
        scan does not find are dropped from the world model."""
        if self.dry_run or not zone.startswith('zone_') or zone in self.scanned:
            return
        nxt = next((s.get('skill') for s in rest if s.get('skill') != 'say'), '')
        if nxt not in ('pick', 'place_on', 'press_button'):
            return
        self.say('Looking closer.')
        self.set_state(current='scan_zone()', detail=f'first close look at {zone}')
        # 'explore' = at most one cube on this desk (true until we put one there ourselves)
        self.run_skill('scan_zone', 'quick' if zone in self.placed_zones else 'explore quick')
        self.scanned.add(zone)
        time.sleep(self.world_settle_s)

        def missing():
            return [str(it.get('label')) for it in (self.world or {}).get('items', [])
                    if it.get('zone') == zone and str(it.get('label', '')).startswith('cube_') and it.get('x') is None
                    and str(it.get('label'))[5:] != self.held]
        # the picture showed a cube here and the close look does not find it: do not drop it yet (user 12-17).
        # 1. all five looks; 2. back off, dock afresh, all five looks again
        if missing():
            self.get_logger().warn(f'{missing()} seen in the picture of {zone}, not in the close look: detailed scan')
            self.say('Looking more carefully.')
            self.call_skill('scan_zone', 'detail')
            time.sleep(self.world_settle_s)
        if missing():
            self.get_logger().warn(f'{missing()} still not found: backing off and docking again')
            self.say('Let me look from further back.')
            if self.call_skill('goto', f'{zone} view')[0] and self.call_skill('goto', zone)[0]:
                self.call_skill('scan_zone', 'detail')
                time.sleep(self.world_settle_s)
        for it in list((self.world or {}).get('items', [])):
            lab = str(it.get('label', ''))
            if it.get('zone') == zone and lab.startswith('cube_') and it.get('x') is None and lab[5:] != self.held:
                self.get_logger().warn(f'{lab} was in the picture of {zone} but the close scan does not find it: dropped')
                try:
                    self._call(self.remove_cli, SetString.Request(data=f'{zone}:{lab}'), 5.0, 'world_model remove',
                               abortable=False)
                except (TimeoutError, MissionFailed) as e:
                    self.get_logger().warn(f'world model remove failed: {e}')

    def make_plan(self, cmd):
        n = len((self.world or {}).get('items', []))
        self.set_state('PLANNING', detail=f'planning with {n} world items')
        self.say('Let me think.')
        # re-plans use the command as it was understood the FIRST time ("the cube at the bird" = the green cube):
        # once that cube has been carried away, "the cube at the bird" no longer means anything (12-17)
        cmd = getattr(self, 'cmd_resolved', None) or cmd
        # A cube IN THE GRIPPER is in no zone of the world model. 2026-12-18 11:39: the put-down failed, the re-plan
        # answered "there is no blue cube" and the robot went home holding it. The planner is told the cube stands
        # where the robot is; the plan's opening "pick <that cube>" is then dropped (it is already in the hand).
        world, held = self.world or {}, None
        if self.held and (self.robot_zone or '').startswith('zone_'):
            held = self.held
            world = dict(world)
            world['items'] = [it for it in world.get('items', []) if it.get('label') != f'cube_{held}'] \
                + [{'label': f'cube_{held}', 'zone': self.robot_zone, 'source': 'held'}]
            self.get_logger().info(f'planning with the {held} cube in the gripper (counted as standing in {self.robot_zone})')
        req = SetString.Request(data=json.dumps({'command': cmd, 'world': world,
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
        if out.get('resolved'):
            self.cmd_resolved = out['resolved']
        plan = out['plan']
        if held:
            k = next((i for i, s_ in enumerate(plan) if s_.get('skill') == 'pick'), None)
            lead = plan[:k] if k is not None else []
            if k is not None and plan[k].get('arg') == held and all(
                    s_.get('skill') in ('say', 'scan_zone') or (s_.get('skill') == 'goto' and s_.get('arg') == self.robot_zone)
                    for s_ in lead):
                plan = [s_ for s_ in lead if s_.get('skill') == 'say'] + plan[k + 1:]
                self.get_logger().info(f'plan continues with the {held} cube already in the gripper: '
                                       + ', '.join(f"{s_.get('skill')} {s_.get('arg', '')}".strip() for s_ in plan))
            else:
                # the plan does not start with the held cube: it has to be put down first, wherever the robot is
                plan = [{'skill': 'place_on', 'arg': self.robot_zone}] + plan
                self.get_logger().warn(f'the plan does not start with the held {held} cube: putting it down first')
        return plan, out.get('say', '')

    def go_home(self):
        if self.return_home and self.robot_zone != 'home' and not self.dry_run:
            self.set_state(current='goto(home)', detail='returning to the start position')
            self.say('Going back to the start.')
            self.run_skill('goto', 'home')

    def execute(self, plan, say):
        self.set_state('EXECUTING', plan=plan, n_steps=len(plan), detail=say)
        self.say(say)
        for i, s in enumerate(plan, 1):
            skill, arg = s.get('skill', ''), s.get('arg', '')
            self.plan_now, self.plan_pos = plan, i - 1          # for the recovery: where the plan stood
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
                    if skill == 'scan_zone' and not arg:
                        arg = 'quick'          # two looks at the table, no wall picture (user 2026-12-11)
                    self.run_skill(skill, arg)
                    if skill == 'goto':
                        self.ensure_scanned(arg, plan[i:])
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
