#!/usr/bin/env python3
"""HTTP bridge for a control panel on the user's PC (the robot runs headless; the PC needs NO ROS).

Start on the robot (once, e.g. over SSH; it stays up):   ~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh
Then everything goes through   http://<robot ip>:8770   (JSON; CORS open so a local web page can call it).
Every request needs the token from ~/panel_logs/token: header `X-Panel-Token: <token>` or `?token=<token>`.

  GET  /status              battery, map pose, mission state (what it is doing), what is running, speech, world
  GET  /logs?after=N        what the robot is "thinking": log lines of planner / mission / skills / vision since N
  GET  /camera.jpg          the arm camera right now
  GET  /map.png             the arena map (see "map" in /status for metres <-> pixels)
  POST /command  {"text": "stack blue on red"}             start a mission with this command
  POST /stop                                               cancel the mission, stop the skills, zero the wheels
  POST /mode {"obstacle": true|false}                      line-up + crawl at narrow openings on (careful) / off (fast); obstacle memory stays on in both; live + saved; "obstacle_mode" in /status
  POST /initialpose {"zone": "home"} or {"x":..,"y":..,"yaw":..}    tell the robot where it is on the map
  POST /up   {"what": "all" | "nav" | "yolo" | "ollama" | "mission"}   start that part of the stack
  POST /down {"what": "all" | "nav" | "yolo" | "mission"}              stop it (only what this bridge started): SIGINT, SIGTERM after 5 s, SIGKILL after 10 s
  POST /force_stop {"what": "all" | "nav" | "yolo" | "mission"}        kill every matching process, also ones started by hand -> {"ok": true, "killed": [pids]}
  POST /restart {"what": "all" | "nav" | "yolo" | "mission"}           stop, wait until gone (up to 15 s), start again
  POST /skill {"name": "goto", "arg": "zone_1"}            one skill by hand (goto, scan_zone, pick, place_on, ...)
  GET  /stats                                              per-module CPU/RAM, GPU, temperatures, disk, battery (sampled every 2 s)
  POST /teleop {"vx","vy","wz"}                            drive (clamped; zeroed after 0.4 s without a message; 409 during a mission or for 0.5 s after /stop)
  GET  /arm/poses | POST /arm/pose {"name","seconds"} | POST /arm/jog {"id","delta"} | GET /servos
  GET  /bag/topics | POST /bag/start {"topics","name"} | GET /bag/status | POST /bag/stop | GET /bag/list | POST /bag/delete {"name"}
  GET  /zones | GET /zone_img?file=<name>|last|last_boxes  newest picture per zone + the last vision answer (boxes)
  POST /up {"what": "slam"} | /down slam                   remap the arena (409 while navigation runs; navigation 409 while mapping runs)
  GET  /live_map.png | GET /live_map_meta                  the map being built right now (subscribed only while asked for)
  POST /map/save {"name": "arena"}                         back up the old map, run map_saver_cli, reload /map.png
  POST /zones/session {"on": true|false} | GET /zones/session | POST /zones/record {"key": "1|2|3|h|1r|2r|3r|w"}   zone_recorder
(exact JSON shapes: PANEL_BRIDGE_CHANGES.md)

Full description for whoever builds the panel: demo_mission/PC_PANEL_GUIDE.md
"""
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from interfaces.srv import SetString
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import String, UInt16
from std_srvs.srv import Trigger

import panel_extras

try:                                                  # arm: only needed for the arm endpoints, the bridge runs without
    from ros_robot_controller_msgs.msg import GetBusServoCmd
    from ros_robot_controller_msgs.srv import GetBusServoState
    from servo_controller_msgs.msg import ServoPosition, ServosPosition
except ImportError:                                   # pragma: no cover
    ServosPosition = None

PORT = 8770
SRC = os.path.expanduser('~/ros2_ws/src')
LOG_DIR = os.path.expanduser('~/panel_logs')
MODE_FILE = os.path.join(LOG_DIR, 'obstacle_mode')      # 'on' / 'off'; mission.launch.py reads it
ZONES = os.path.join(SRC, 'demo_mission/config/arena_zones.yaml')
ARM_POSES = os.path.join(SRC, 'demo_mission/config/arm_poses.yaml')
VLM_DEBUG = os.path.expanduser('~/vlm_debug')
BAGS_DIR = os.path.expanduser('~/bags')
MAPS_DIR = os.path.join(SRC, 'slam/maps')
MAP_YAML = os.path.join(MAPS_DIR, 'arena.yaml')
# what "bring up" means. `ready` = a ROS node that exists once that part is usable.
PARTS = {
    'nav': {'cmd': 'ros2 launch navigation navigation.launch.py map:=arena', 'ready': 'amcl',
            'label': 'navigation (also: motors, lidar, camera, arm start pose)'},
    'slam': {'cmd': 'ros2 launch slam slam.launch.py', 'ready': 'slam_toolbox',
             'label': 'mapping (also: motors, lidar) -- never together with navigation'},
    'yolo': {'cmd': 'ros2 launch yolo_detector pose_estimation.launch.py', 'ready': 'yolo_pose_node',
             'label': 'cube detector'},
    'mission': {'cmd': 'ros2 launch demo_mission mission.launch.py asr:=true', 'ready': 'mission_manager',
                'label': 'mission layer (skills, world model, vision, planner, speech)'},
}
OLLAMA = os.path.join(SRC, 'demo_mission/scripts/start_ollama.sh') + ' --warm'
THINK_NODES = ('llm_planner', 'mission_manager', 'skill_server', 'vlm_detector', 'world_model_node', 'asr_node')
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SAVE_MAP = ("ros2 run nav2_map_server map_saver_cli -f {path} --ros-args -p map_subscribe_transient_local:=true -p save_map_timeout:=20.0")


class Bridge(Node):
    def __init__(self):
        super().__init__('panel_bridge')
        self.lock = threading.Lock()
        self.logs, self.seq = [], 0                 # [(seq, t, source, text)]
        self.state, self.world, self.said, self.heard = {}, [], '', ''
        self.battery, self.frame, self.procs = None, None, {}
        self.inflight = panel_extras.InFlight()             # one stop / restart at a time per part
        self.cmd_pub = self.create_publisher(String, '/mission/command', 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self.vel_pub = self.create_publisher(Twist, '/controller/cmd_vel', 1)
        # teleop: the gate clamps and zeroes the wheels 0.4 s after the last message; its watchdog thread (50 ms steps,
        # asleep unless somebody is driving) stops the wheels within ~0.45 s
        self.teleop = panel_extras.TeleopGate(self._publish_twist).start_watchdog()
        # arm: last commanded pulse per servo (also from other nodes, e.g. skills), commands out on /servo_controller
        self.arm_cmd, self.arm_lock = {}, threading.Lock()
        self.servo_pub = self.servo_cli = None
        if ServosPosition is not None:
            self.servo_pub = self.create_publisher(ServosPosition, '/servo_controller', 1)
            self.create_subscription(ServosPosition, '/servo_controller', self._servo_cmd, 10)
            self.servo_cli = self.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state')
        self.servo_lock = threading.Lock()
        # stats (a thread, reads /proc only) and rosbag recording
        self.stats = panel_extras.StatsSampler(period=2.0, battery_fn=lambda: self.battery).start()
        self.bags = panel_extras.BagRecorder(BAGS_DIR, panel_extras.BagGuard(max_mb=500, min_free_mb=400),
                                             log=lambda t: self.add_log('panel', t), log_path=f'{LOG_DIR}/bag.log')
        self.create_subscription(String, '/mission/state', self._state, LATCHED)
        self.create_subscription(String, '/world_model/items', self._world, LATCHED)
        self.create_subscription(String, '/tts/say', lambda m: self._say(m.data), 10)
        self.create_subscription(String, '/asr/text', lambda m: setattr(self, 'heard', m.data), 10)
        self.create_subscription(UInt16, '/ros_robot_controller/battery', lambda m: setattr(self, 'battery', m.data / 1000.0), 5)
        self.create_subscription(Log, '/rosout', self._rosout, 100)
        # the camera (0.7 MB per frame, 30 per second) is subscribed ONLY while somebody is asking for pictures:
        # the robot has no memory or CPU to spare, the heavy work belongs on the PC
        self.cam_sub, self.cam_used = None, 0.0
        self.create_timer(2.0, self._cam_idle)
        # map position from AMCL's own pose topic (a few messages while moving), NOT a TF listener: /tf is hundreds
        # of messages per second and cost 27 % of a core and 20 MB here
        self._pose = None
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._amcl, LATCHED)
        # live map while mapping: /map is subscribed ONLY while somebody asks for it (dropped after 6 s idle, like the camera)
        self.map_sub, self.map_used, self.map_msg, self._map_png = None, 0.0, None, (None, None)
        # zone recorder (a subprocess fed through stdin) and the map saver: one key / one save at a time
        self.recorder = panel_extras.RecorderSession(log=lambda t: self.add_log('panel', f'zone recorder: {t}'))
        self.rec_lock, self.save_lock = threading.Lock(), threading.Lock()
        self.cancel = self.create_client(Trigger, '/mission/cancel')
        self.skill_stop = self.create_client(Trigger, '/skill/stop')
        os.makedirs(LOG_DIR, exist_ok=True)

    # ---- camera on demand ----
    def camera_frame(self, wait=2.5):
        self.cam_used = time.time()
        if self.cam_sub is None:
            self.frame = None
            self.cam_sub = self.create_subscription(Image, '/depth_cam/rgb/image_raw',
                                                    lambda m: setattr(self, 'frame', m), qos_profile_sensor_data)
        t0 = time.time()
        while self.frame is None and time.time() - t0 < wait:
            time.sleep(0.05)
        return self.frame

    def _cam_idle(self):
        if self.cam_sub is not None and time.time() - self.cam_used > 6.0:
            self.destroy_subscription(self.cam_sub)
            self.cam_sub, self.frame = None, None
        if self.map_sub is not None and time.time() - self.map_used > 6.0:
            self.destroy_subscription(self.map_sub)
            self.map_sub, self.map_msg, self._map_png = None, None, (None, None)

    # ---- the map being built (slam_toolbox publishes /map latched) ----
    def live_map(self, wait=2.5):
        """(png bytes, meta dict) of /map right now, or None if nothing is publishing it."""
        self.map_used = time.time()
        if self.map_sub is None:
            self.map_msg = None
            self.map_sub = self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'map_msg', m), LATCHED)
        t0 = time.time()
        while self.map_msg is None and time.time() - t0 < wait:
            time.sleep(0.05)
        m = self.map_msg
        if m is None:
            return None
        if self._map_png[0] is not m:                         # render once per map message
            i = m.info
            png = panel_extras.grid_png(m.data, i.width, i.height)
            meta = {'resolution': i.resolution, 'origin': [i.origin.position.x, i.origin.position.y],
                    'width': i.width, 'height': i.height, 'pose': None, 't': round(time.time(), 2),
                    'note': 'pixel (px, py) from the TOP-left  <->  map x = origin[0] + px * resolution, y = origin[1] + (height - py) * resolution'}
            self._map_png = (m, (png, meta))
        return self._map_png[1]

    def active_parts(self):
        """Parts that are ready or still starting (a process we started is alive)."""
        names = set(self.get_node_names())
        return {k for k, p in PARTS.items()
                if p['ready'] in names or (self.procs.get(k) is not None and self.procs[k].poll() is None)}

    # ---- save the map (mapping must be running) ----
    def save_map(self, name, on_saved=None):
        """Back up <name>.pgm/.yaml, run map_saver_cli. Returns (http code, body)."""
        if not panel_extras.valid_map_name(name):
            return 400, {'error': 'name must be letters, digits, _ and - only'}
        if PARTS['slam']['ready'] not in set(self.get_node_names()):
            return 409, {'error': 'mapping is not running: start mapping first'}
        if not self.save_lock.acquire(blocking=False):
            return 409, {'error': 'a map is being saved right now'}
        try:
            stamp = panel_extras.backup_stamp()
            pairs = panel_extras.backup_pairs(MAPS_DIR, name, stamp)
            for src, dst in pairs:
                shutil.copy2(src, dst)
            path = os.path.join(MAPS_DIR, name)
            t0 = time.time() - 1
            self.add_log('panel', f'saving the map as {name} (old one backed up: {[os.path.basename(d) for _, d in pairs] or "none"})')
            try:
                r = subprocess.run(['zsh', '-ic', SAVE_MAP.format(path=path)], capture_output=True, text=True, timeout=45,
                                   stdin=subprocess.DEVNULL)
                out, rc = (r.stdout + r.stderr)[-600:], r.returncode
            except subprocess.TimeoutExpired:
                out, rc = 'map_saver_cli did not finish within 45 s', -1
            files = [f'{name}.{e}' for e in ('pgm', 'yaml')
                     if os.path.exists(f'{path}.{e}') and os.path.getmtime(f'{path}.{e}') >= t0]
            if rc != 0 or len(files) < 2:
                for src, dst in pairs:                         # put the old map back
                    shutil.copy2(dst, src)
                self.add_log('panel', f'saving the map failed: {out.strip()[-200:]}')
                return 500, {'error': 'the map was not saved (the old one is untouched): ' + (out.strip()[-200:] or f'exit {rc}')}
            if on_saved:
                on_saved(name)
            self.add_log('panel', f'map saved: {files}')
            return 200, {'ok': True, 'files': files, 'backup': [os.path.basename(d) for _, d in pairs]}
        finally:
            self.save_lock.release()

    # ---- zone recorder ----
    def zone_session(self, on):
        """Returns (http code, body)."""
        if not on:
            self.recorder.stop()
            return 200, {'ok': True, 'on': False}
        why = panel_extras.zone_session_conflict('amcl' in set(self.get_node_names()))
        if why:
            return 409, {'error': why}
        started = self.recorder.start()
        self.add_log('panel', 'zone recorder ' + ('started' if started else 'already running'))
        return 200, {'ok': True, 'on': True, 'started': started}

    def zone_record(self, key):
        if not panel_extras.valid_zone_key(key):
            return 400, {'error': 'key must be one of ' + ', '.join(panel_extras.ZONE_KEYS)}
        if not self.recorder.alive():
            return 409, {'error': 'no recording session: start one first'}
        if not self.rec_lock.acquire(blocking=False):
            return 409, {'error': 'the recorder is still busy with the last key'}
        try:
            self.add_log('panel', f'zone recorder key {key}')
            done, lines = self.recorder.send(key)
        except (RuntimeError, OSError) as e:
            return 409, {'error': f'the recorder is not running: {e}'}
        finally:
            self.rec_lock.release()
        failed = any(ln.startswith('!!') for ln in lines)
        return 200, {'ok': done and not failed, 'done': done, 'key': key, 'lines': lines}

    # ---- incoming ----
    def add_log(self, source, text):
        with self.lock:
            self.seq += 1
            self.logs.append((self.seq, round(time.time(), 2), source, text[:1500]))
            del self.logs[:-1500]

    def _rosout(self, m):
        if m.name in THINK_NODES or m.level >= 40:           # our nodes, plus errors from anywhere
            self.add_log(m.name, m.msg)

    def _state(self, m):
        self.state = panel_extras.parse_state(m.data)
        if panel_extras.mission_active(self.state):
            self.teleop.halt()                                # the mission drives now: no stale teleop watchdog zeros

    def _world(self, m):
        try:
            self.world = json.loads(m.data)
        except ValueError:
            self.world = []

    def _say(self, text):
        self.said = text
        self.add_log('robot says', text)

    # ---- helpers ----
    def _amcl(self, m):
        q, p = m.pose.pose.orientation, m.pose.pose.position
        self._pose = {'x': round(p.x, 3), 'y': round(p.y, 3),
                      'yaw': round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), 3)}

    def pose(self):
        return self._pose

    def running(self):
        names = set(self.get_node_names())
        out = {}
        for k, p in PARTS.items():
            pr = self.procs.get(k)
            alive = pr is not None and pr.poll() is None
            out[k] = {'label': p['label'], 'ready': p['ready'] in names, 'started_by_panel': alive}
        try:
            import urllib.request
            with urllib.request.urlopen('http://127.0.0.1:11434/api/ps', timeout=1.5) as r:
                ms = json.loads(r.read()).get('models', [])
            out['ollama'] = {'label': 'planner model (ollama)', 'ready': True,
                             'loaded': [m.get('name') for m in ms]}
        except Exception:  # noqa: BLE001
            out['ollama'] = {'label': 'planner model (ollama)', 'ready': False, 'loaded': []}
        return out

    def start(self, what):
        if what == 'ollama':
            subprocess.Popen(['zsh', '-ic', OLLAMA], stdout=open(f'{LOG_DIR}/ollama.log', 'a'), stderr=subprocess.STDOUT,
                             start_new_session=True)
            self.add_log('panel', 'starting the planner model (ollama)')
            return 'starting ollama'
        p = PARTS[what]
        if p['ready'] in set(self.get_node_names()):
            return f'{what} is already running'
        why = panel_extras.part_conflict(what, self.active_parts() - {what})
        if why:
            return why
        # A part this bridge started and that is still alive is NOT started again, even if its nodes have not
        # shown up yet. 2026-12-17: "bring up" came twice within 10 s, the cube detector and the WHOLE mission
        # layer were started twice, and two mission managers / two skill servers fought over the robot
        # ("busy: goto still running", every Nav2 goal aborted by the other copy's goal).
        old = self.procs.get(what)
        if old is not None and old.poll() is None:
            return f'{what} is already starting'
        log = open(f'{LOG_DIR}/{what}.log', 'a')
        log.write(f'\n===== {time.strftime("%F %T")} {p["cmd"]}\n')
        log.flush()
        # zsh -ic: same environment as a terminal on the robot (ROS setup, ROS_DOMAIN_ID, API_KEY from ~/.zshrc)
        self.procs[what] = subprocess.Popen(['zsh', '-ic', 'exec ' + p['cmd']], stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        self.add_log('panel', f'starting {what}: {p["cmd"]}')
        return f'starting {what}'

    def stop_part(self, what):
        busy = self.inflight.claim([what], 'stopping')
        if busy:
            return busy
        pr = self.procs.get(what)
        if pr is None or pr.poll() is not None:
            # not started by THIS bridge (started in a terminal, or the bridge restarted since): stop it by name
            if not panel_extras.find_part_pids(what, set()):
                self.inflight.release([what])
                return f'{what} is not running'

            def by_name():
                try:
                    self.force_stop_part(what)
                finally:
                    self.inflight.release([what])
            threading.Thread(target=by_name, daemon=True).start()
            self.add_log('panel', f'stopping {what} (it was started outside the panel)')
            return f'stopping {what}'
        # SIGINT, SIGTERM after 5 s, SIGKILL after 10 s, in a background thread; only OUR process group
        panel_extras.stop_group(pr.pid, lambda t: self.add_log('panel', f'{what}: {t}'),
                                on_done=lambda: self.inflight.release([what]))
        self.add_log('panel', f'stopping {what}')
        return f'stopping {what}'

    def force_stop_part(self, what):
        """Kill every process of a part (also ones started by hand in a terminal). Returns the killed pids."""
        killed = []
        for k in (('mission', 'yolo', 'nav', 'slam') if what == 'all' else (what,)):
            killed += panel_extras.force_stop(k, log=lambda t: self.add_log('panel', t))
        self.add_log('panel', f'force stop {what}: killed {killed or "nothing"}')
        return killed

    def restart(self, what):
        """Stop (politely if the panel started it, else by force), wait until gone (<= 15 s), start again.

        Returns (ok, message); ok is False when a stop/restart of one of these parts is already under way.
        """
        parts = ['mission', 'yolo', 'nav'] if what == 'all' else [what]
        busy = self.inflight.claim(parts, 'restarting')
        if busy:
            return False, busy

        def gone():
            names = set(self.get_node_names())
            return all(not panel_extras.find_part_pids(k) and PARTS[k]['ready'] not in names for k in parts)

        def run():
            try:
                for k in parts:
                    pr = self.procs.get(k)
                    if pr is not None and pr.poll() is None:
                        # polite escalation (SIGINT/SIGTERM/SIGKILL); we already hold the claim for this part
                        panel_extras.stop_group(pr.pid, lambda t, k=k: self.add_log('panel', f'{k}: {t}'))
                    else:
                        panel_extras.force_stop(k, log=lambda t: self.add_log('panel', t))
                t0 = time.time()
                while not gone() and time.time() - t0 < 15:
                    time.sleep(0.5)
                if not gone():
                    self.add_log('panel', f'restart {what}: still running after 15 s, forcing')
                    self.force_stop_part(what)
                    time.sleep(1.0)
                self.add_log('panel', f'restart {what}: ' + (self.up_all() if what == 'all' else self.start(what)))
            except Exception as e:  # noqa: BLE001
                self.add_log('panel', f'restart {what} failed: {type(e).__name__}: {e}')
            finally:
                self.inflight.release(parts)
        threading.Thread(target=run, daemon=True).start()
        return True, f'restarting {what}'

    def up_all(self):
        t = getattr(self, '_up_thread', None)
        if t is not None and t.is_alive():
            return 'already bringing the stack up: wait about a minute'

        def run():
            self.start('nav')
            t0 = time.time()
            while 'amcl' not in set(self.get_node_names()) and time.time() - t0 < 90:
                time.sleep(1.0)
            time.sleep(8.0)                                   # camera + arm start pose
            self.start('yolo')
            self.start('ollama')
            time.sleep(6.0)
            self.start('mission')
        self._up_thread = threading.Thread(target=run, daemon=True)
        self._up_thread.start()
        return 'starting navigation, then the cube detector, the planner model and the mission layer (about 1 minute)'

    # ---- teleop / arm / recording ----
    def _publish_twist(self, vx, vy, wz):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = vx, vy, wz
        self.vel_pub.publish(m)

    def mission_busy(self):
        return panel_extras.mission_active(self.state)

    def _servo_cmd(self, m):
        with self.arm_lock:
            for sp in m.position:
                self.arm_cmd[int(sp.id)] = float(sp.position)

    def _send_servos(self, pairs, seconds):
        msg = ServosPosition()
        msg.duration = float(seconds)
        msg.position_unit = 'pulse'
        for i, pos in pairs:
            msg.position.append(ServoPosition(id=int(i), position=float(pos)))
        self.servo_pub.publish(msg)
        with self.arm_lock:
            for i, pos in pairs:
                self.arm_cmd[int(i)] = float(pos)

    def _servo_state(self, sid, timeout=1.5):
        """(position, volts, temp C) of one servo from the bus, each None if not answered."""
        req = GetBusServoState.Request()
        req.cmd = [GetBusServoCmd(id=sid, get_position=1, get_voltage=1, get_temperature=1)]
        fut = self.servo_cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            time.sleep(0.02)
        r = fut.result() if fut.done() else None
        if not r or not r.state:
            return None, None, None
        st = r.state[0]
        pos = float(st.position[0]) if len(st.position) else None
        mv = st.voltage[0] if len(st.voltage) else None
        tc = st.temperature[0] if len(st.temperature) else None
        return pos, (round(mv / 1000.0, 2) if mv else None), (int(tc) if tc is not None else None)

    def arm_available(self):
        """None if the arm can be commanded, else the reason (for a clean JSON error)."""
        if self.servo_pub is None:
            return 'servo message types are not installed on this robot'
        if self.servo_pub.get_subscription_count() <= 1:        # 1 = our own subscription that tracks commands
            return '/servo_controller has no listener: is navigation (the arm controller) running?'
        return None

    def arm_jog(self, sid, delta):
        with self.arm_lock:
            cur = self.arm_cmd.get(sid)
        if cur is None:                                   # never commanded since we started: ask the servo itself
            if self.servo_cli.service_is_ready():
                with self.servo_lock:
                    cur = self._servo_state(sid)[0]
            if cur is None:
                return None
        target = panel_extras.jog_target(cur, delta)
        self._send_servos([(sid, target)], 0.5)
        return target

    def servos(self):
        if self.servo_cli is None or not self.servo_cli.service_is_ready():
            return None
        out = []
        with self.servo_lock:                              # one request at a time on the shared bus
            for sid in panel_extras.JOG_IDS:
                pos, volts, temp = self._servo_state(sid)
                with self.arm_lock:
                    cmd = self.arm_cmd.get(sid)
                out.append({'id': sid, 'commanded': cmd, 'actual': pos, 'voltage_v': volts, 'temp_c': temp})
        return out

    def stop_everything_moving(self):
        """The red button: cancel the mission, stop the skills, zero the wheels. Never moves the arm."""
        done = []
        for cli, name in ((self.cancel, 'mission cancelled'), (self.skill_stop, 'skills stopped')):
            if cli.service_is_ready():
                cli.call_async(Trigger.Request())
                done.append(name)
        self.teleop.stopped()                                 # halt + refuse stragglers for 0.5 s
        for _ in range(10):
            self.vel_pub.publish(Twist())
            time.sleep(0.03)
        done.append('wheels zeroed')
        self.add_log('panel', 'STOP: ' + ', '.join(done))
        return ', '.join(done)

    # ---- line-up + crawl switch: careful version / fast version (obstacle memory on in both) ----
    def obstacle_mode(self):
        try:
            return open(MODE_FILE).read().strip() != 'off'
        except OSError:
            return True

    def set_obstacle_mode(self, on):
        """Saved in ~/panel_logs/obstacle_mode (mission.launch.py reads it at every start) and, when the skill
        server is running, switched live through its parameter."""
        on = bool(on)
        with open(MODE_FILE, 'w') as f:
            f.write('on' if on else 'off')
        live = False
        if 'skill_server' in set(self.get_node_names()):
            from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
            from rcl_interfaces.srv import SetParameters
            if getattr(self, '_mode_cli', None) is None:
                self._mode_cli = self.create_client(SetParameters, '/skill_server/set_parameters')
            if self._mode_cli.wait_for_service(timeout_sec=2.0):
                self._mode_cli.call_async(SetParameters.Request(parameters=[Parameter(
                    name='obstacle_mode', value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=on))]))
                live = True
        self.add_log('panel', f'line-up and crawl {"ON (careful)" if on else "OFF (fast)"}'
                     + (', applied to the running mission layer' if live else ', used at the next mission-layer start'))
        return {'obstacle_mode': on, 'applied_live': live}

    def set_pose(self, body):
        if body.get('zone'):
            z = (yaml.safe_load(open(ZONES)) or {}).get('zones', {}).get(body['zone'])
            if not z:
                return None
            x, y, yaw = float(z['x']), float(z['y']), float(z['yaw'])
        else:
            x, y, yaw = float(body['x']), float(body['y']), float(body.get('yaw', 0.0))
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        m.pose.covariance[0] = m.pose.covariance[7] = 0.05 ** 2
        m.pose.covariance[35] = math.radians(5) ** 2
        for _ in range(3):
            self.pose_pub.publish(m)
            time.sleep(0.1)
        self.add_log('panel', f'map position set to ({x:.2f}, {y:.2f}), heading {math.degrees(yaw):.0f} deg')
        return {'x': x, 'y': y, 'yaw': yaw}

    def skill(self, name, arg):
        cli = self.create_client(SetString, f'/skill/{name}')
        if not cli.wait_for_service(1.0):
            return {'ok': False, 'message': f'/skill/{name} is not there (mission layer running?)'}
        fut = cli.call_async(SetString.Request(data=str(arg)))
        self.add_log('panel', f'skill {name}("{arg}")')
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 240:
            time.sleep(0.1)
        if not fut.done():
            return {'ok': False, 'message': 'no answer after 4 minutes'}
        r = fut.result()
        return {'ok': bool(r.success), 'message': r.message}


png_bytes = panel_extras.png_bytes


def map_png():
    meta = yaml.safe_load(open(MAP_YAML))
    with open(os.path.join(os.path.dirname(MAP_YAML), meta['image']), 'rb') as f:      # binary PGM (P5)
        tok, data = [], f.read()
    pos = 0
    while len(tok) < 4:                                                                # magic, width, height, maxval
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':
            pos = data.index(b'\n', pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tok.append(data[pos:end])
        pos = end
    w, h = int(tok[1]), int(tok[2])
    pix = data[pos + 1:pos + 1 + w * h]
    return png_bytes(pix, w, h, 1), {
        'resolution': meta['resolution'], 'origin': meta['origin'][:2], 'width': w, 'height': h,
        'note': 'pixel (px, py) from the TOP-left  <->  map x = origin[0] + px * resolution, y = origin[1] + (height - py) * resolution'}


def camera_jpeg(m):
    """JPEG of a sensor_msgs/Image (rgb8) with Pillow (small); PNG through zlib if Pillow is missing."""
    try:
        import io

        from PIL import Image as PImage
        buf = io.BytesIO()
        PImage.frombytes('RGB', (m.width, m.height), bytes(m.data)).save(buf, 'JPEG', quality=80)
        return buf.getvalue(), 'image/jpeg'
    except ImportError:
        return png_bytes(bytes(m.data), m.width, m.height, 3), 'image/png'


class MapCache:
    """The arena map PNG + meta of /map.png and /status; reload() after a new map was saved."""

    def __init__(self):
        self.png, self.meta = map_png()

    def reload(self):
        self.png, self.meta = map_png()


def serve(node, host, token):
    maps = MapCache()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Panel-Token')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send(204, b'')

        def allowed(self):
            # every request needs the token (header X-Panel-Token, or ?token=... for <img> tags)
            got = self.headers.get('X-Panel-Token') or parse_qs(urlparse(self.path).query).get('token', [''])[0]
            if token and got != token:
                self.send(401, {'error': 'missing or wrong token (see ~/panel_logs/token on the robot)'})
                return False
            return True

        def do_GET(self):
            if not self.allowed():
                return
            u = urlparse(self.path)
            if u.path == '/status':
                zones = (yaml.safe_load(open(ZONES)) or {}).get('zones', {})
                return self.send(200, {
                    'time': round(time.time(), 2), 'battery_v': node.battery, 'pose': node.pose(),
                    'mission': node.state, 'running': node.running(), 'robot_said': node.said, 'robot_heard': node.heard,
                    'world': node.world, 'log_seq': node.seq, 'map': maps.meta,
                    'zones': {k: panel_extras.zone_pose(v) for k, v in zones.items()},
                    'obstacle_mode': node.obstacle_mode()})
            if u.path == '/logs':
                after = int(parse_qs(u.query).get('after', ['0'])[0])
                with node.lock:
                    rows = [r for r in node.logs if r[0] > after][-500:]
                return self.send(200, {'seq': node.seq, 'lines': [{'seq': s, 't': t, 'from': src, 'text': txt}
                                                                 for s, t, src, txt in rows]})
            if u.path == '/camera.jpg':
                m = node.camera_frame()
                if m is None:
                    return self.send(503, {'error': 'no camera frame (navigation running?)'})
                return self.send(200, *camera_jpeg(m))
            if u.path == '/map.png':
                return self.send(200, maps.png, 'image/png')
            if u.path in ('/live_map.png', '/live_map_meta'):
                lm = node.live_map()
                if lm is None:
                    return self.send(503, {'error': 'no /map yet: is mapping running?'})
                return self.send(200, lm[0], 'image/png') if u.path == '/live_map.png' else self.send(200, lm[1])
            if u.path == '/zones/session':
                return self.send(200, {'on': node.recorder.alive(), 'lines': node.recorder.lines(50)})
            if u.path == '/stats':
                return self.send(200, node.stats.latest())
            if u.path == '/zones':
                return self.send(200, panel_extras.zones_summary(VLM_DEBUG))
            if u.path == '/zone_img':
                return self.send(*panel_extras.zone_img_response(parse_qs(u.query).get('file', [None])[0],
                                                                 VLM_DEBUG))
            if u.path == '/bag/topics':
                return self.send(200, [{'name': n, 'type': (t[0] if t else '')}
                                       for n, t in sorted(node.get_topic_names_and_types())])
            if u.path == '/bag/status':
                return self.send(200, node.bags.status())
            if u.path == '/bag/list':
                return self.send(200, node.bags.list_bags())
            if u.path == '/arm/poses':
                return self.send(200, panel_extras.pose_names(panel_extras.load_poses(ARM_POSES)))
            if u.path == '/servos':
                try:
                    rows = node.servos()
                except Exception as e:  # noqa: BLE001
                    return self.send(503, {'error': f'could not read the servos: {type(e).__name__}: {e}'})
                if rows is None:
                    return self.send(503, {'error': '/ros_robot_controller/bus_servo/get_state is not available: is navigation running?'})
                return self.send(200, rows)
            self.send(404, {'error': 'see the docstring of panel_bridge.py for the endpoints'})

        def do_POST(self):
            if not self.allowed():
                return
            u = urlparse(self.path)
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}') if n else {}
            except ValueError:
                return self.send(400, {'error': 'body must be JSON'})
            try:
                if u.path == '/command':
                    text = str(body.get('text', '')).strip()
                    if not text:
                        return self.send(400, {'error': 'give {"text": "..."}'})
                    if 'mission_manager' not in set(node.get_node_names()):
                        return self.send(409, {'error': 'the mission layer is not running: POST /up {"what": "all"} first'})
                    node.teleop.halt()
                    node.cmd_pub.publish(String(data=text))
                    node.add_log('panel', f'command: {text}')
                    return self.send(200, {'ok': True, 'sent': text})
                if u.path == '/stop':
                    return self.send(200, {'ok': True, 'did': node.stop_everything_moving()})
                if u.path == '/mode':
                    if 'obstacle' not in body:
                        return self.send(400, {'error': 'body must be {"obstacle": true|false}'})
                    return self.send(200, dict(node.set_obstacle_mode(body['obstacle']), ok=True))
                if u.path == '/initialpose':
                    r = node.set_pose(body)
                    return self.send(200 if r else 400, {'ok': bool(r), 'pose': r} if r else {'error': 'unknown zone'})
                if u.path in ('/up', '/down'):
                    what = body.get('what', 'all')
                    if u.path == '/up':
                        why = panel_extras.part_conflict(what, node.active_parts())
                        if why:
                            return self.send(409, {'error': why})
                        msg = node.up_all() if what == 'all' else node.start(what) if what in list(PARTS) + ['ollama'] else None
                    else:
                        msg = '; '.join(node.stop_part(k) for k in ('mission', 'yolo', 'nav', 'slam')) if what == 'all' else \
                            node.stop_part(what) if what in PARTS else None
                    return self.send(200, {'ok': True, 'did': msg}) if msg else self.send(400, {'error': f'unknown part {what}'})
                if u.path in ('/force_stop', '/restart'):
                    what = body.get('what', 'all')
                    if what != 'all' and what not in PARTS:
                        return self.send(400, {'error': f'unknown part {what}'})
                    if u.path == '/restart':
                        why = panel_extras.part_conflict(what, node.active_parts() - ({'nav'} if what == 'nav' else set()))
                        if why:
                            return self.send(409, {'error': why})
                    if u.path == '/force_stop':
                        return self.send(200, {'ok': True, 'killed': node.force_stop_part(what)})
                    ok, msg = node.restart(what)
                    return self.send(200 if ok else 409, {'ok': True, 'did': msg} if ok else {'error': msg})
                if u.path == '/teleop':
                    if node.mission_busy():
                        return self.send(409, {'error': 'a mission is running: press STOP first'})
                    try:
                        vx, vy, wz = node.teleop.command(body.get('vx', 0), body.get('vy', 0), body.get('wz', 0))
                    except panel_extras.JustStopped as e:
                        return self.send(409, {'error': str(e)})
                    except ValueError as e:
                        return self.send(400, {'error': str(e)})
                    return self.send(200, {'ok': True, 'vx': vx, 'vy': vy, 'wz': wz})
                if u.path in ('/arm/pose', '/arm/jog'):
                    if node.mission_busy():
                        return self.send(409, {'error': 'a mission is running: press STOP first'})
                    why = node.arm_available()
                    if why:
                        return self.send(503, {'error': why})
                    try:
                        if u.path == '/arm/pose':
                            poses = panel_extras.load_poses(ARM_POSES)
                            name = str(body.get('name', ''))
                            if name not in panel_extras.pose_names(poses):
                                return self.send(400, {'error': f'unknown pose {name!r}', 'poses': panel_extras.pose_names(poses)})
                            secs = panel_extras.move_seconds(body.get('seconds'))
                            pairs = panel_extras.pose_targets(poses, name)
                            node._send_servos(pairs, secs)
                            node.add_log('panel', f'arm pose {name} ({secs:.1f} s)')
                            return self.send(200, {'ok': True, 'name': name, 'seconds': secs, 'servos': dict(pairs)})
                        sid = body.get('id')
                        if isinstance(sid, bool) or sid not in panel_extras.JOG_IDS:
                            return self.send(400, {'error': 'id must be 1-5 or 10'})
                        target = node.arm_jog(int(sid), body.get('delta'))
                    except ValueError as e:
                        return self.send(400, {'error': str(e)})
                    if target is None:
                        return self.send(503, {'error': f'servo {sid}: position unknown (not commanded yet and not readable)'})
                    return self.send(200, {'ok': True, 'id': int(sid), 'position': target})
                if u.path in ('/bag/start', '/bag/stop', '/bag/delete'):
                    try:
                        if u.path == '/bag/start':
                            return self.send(200, {'ok': True, 'name': node.bags.start(body.get('topics'), body.get('name', ''))})
                        if u.path == '/bag/stop':
                            node.bags.stop('stopped')
                            return self.send(200, {'ok': True})
                        node.bags.delete(body.get('name'))
                        return self.send(200, {'ok': True})
                    except panel_extras.BagError as e:
                        return self.send(e.code, {'error': str(e)})
                if u.path == '/map/save':
                    code, resp = node.save_map(body.get('name', 'arena'), lambda n: maps.reload() if n == 'arena' else None)
                    return self.send(code, resp)
                if u.path == '/zones/session':
                    code, resp = node.zone_session(bool(body.get('on')))
                    return self.send(code, resp)
                if u.path == '/zones/record':
                    code, resp = node.zone_record(body.get('key'))
                    return self.send(code, resp)
                if u.path == '/skill':
                    return self.send(200, node.skill(str(body.get('name', '')), body.get('arg', '')))
            except Exception as e:  # noqa: BLE001
                return self.send(500, {'error': f'{type(e).__name__}: {e}'})
            self.send(404, {'error': 'unknown endpoint'})

    srv = ThreadingHTTPServer((host, PORT), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 = reachable from the PC (start_panel_bridge.sh does this)')
    a, _ = ap.parse_known_args()
    tokf = os.path.join(LOG_DIR, 'token')
    token = open(tokf).read().strip() if os.path.exists(tokf) else ''
    if a.host != '127.0.0.1' and not token:
        raise SystemExit('no token file ~/panel_logs/token: start with start_panel_bridge.sh')
    # our own signal handling (rclpy would shut its context down first, and then nothing could be published any more)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    node = Bridge()
    srv = serve(node, a.host, token)
    node.get_logger().info(f'panel bridge on http://{a.host}:{PORT}' + (' (token required)' if token else ''))
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.5)
    finally:
        node.get_logger().info('panel bridge exiting')
        srv.shutdown()                                        # free the port first (a new bridge may be starting)
        srv.server_close()
        try:
            node.recorder.stop()
            panel_extras.graceful_exit(node.teleop, node.bags)    # zero the wheels, close the recording
        finally:
            node.stats.stop()
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == '__main__':
    main()
