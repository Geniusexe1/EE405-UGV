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
  POST /initialpose {"zone": "home"} or {"x":..,"y":..,"yaw":..}    tell the robot where it is on the map
  POST /up   {"what": "all" | "nav" | "yolo" | "ollama" | "mission"}   start that part of the stack
  POST /down {"what": "all" | "nav" | "yolo" | "mission"}              stop it (only what this bridge started)
  POST /skill {"name": "goto", "arg": "zone_1"}            one skill by hand (goto, scan_zone, pick, place_on, ...)

Full description for whoever builds the panel: demo_mission/PC_PANEL_GUIDE.md
"""
import json
import math
import os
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
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String, UInt16
from std_srvs.srv import Trigger

PORT = 8770
SRC = os.path.expanduser('~/ros2_ws/src')
LOG_DIR = os.path.expanduser('~/panel_logs')
ZONES = os.path.join(SRC, 'demo_mission/config/arena_zones.yaml')
MAP_YAML = os.path.join(SRC, 'slam/maps/arena.yaml')
# what "bring up" means. `ready` = a ROS node that exists once that part is usable.
PARTS = {
    'nav': {'cmd': 'ros2 launch navigation navigation.launch.py map:=arena', 'ready': 'amcl',
            'label': 'navigation (also: motors, lidar, camera, arm start pose)'},
    'yolo': {'cmd': 'ros2 launch yolo_detector pose_estimation.launch.py', 'ready': 'yolo_pose_node',
             'label': 'cube detector'},
    'mission': {'cmd': 'ros2 launch demo_mission mission.launch.py asr:=true', 'ready': 'mission_manager',
                'label': 'mission layer (skills, world model, vision, planner, speech)'},
}
OLLAMA = os.path.join(SRC, 'demo_mission/scripts/start_ollama.sh') + ' --warm'
THINK_NODES = ('llm_planner', 'mission_manager', 'skill_server', 'vlm_detector', 'world_model_node', 'asr_node')
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Bridge(Node):
    def __init__(self):
        super().__init__('panel_bridge')
        self.lock = threading.Lock()
        self.logs, self.seq = [], 0                 # [(seq, t, source, text)]
        self.state, self.world, self.said, self.heard = {}, [], '', ''
        self.battery, self.frame, self.procs = None, None, {}
        self.cmd_pub = self.create_publisher(String, '/mission/command', 10)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 1)
        self.vel_pub = self.create_publisher(Twist, '/controller/cmd_vel', 1)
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
        try:
            self.state = json.loads(m.data)
        except ValueError:
            self.state = {'state': m.data}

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
        log = open(f'{LOG_DIR}/{what}.log', 'a')
        log.write(f'\n===== {time.strftime("%F %T")} {p["cmd"]}\n')
        log.flush()
        # zsh -ic: same environment as a terminal on the robot (ROS setup, ROS_DOMAIN_ID, API_KEY from ~/.zshrc)
        self.procs[what] = subprocess.Popen(['zsh', '-ic', 'exec ' + p['cmd']], stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        self.add_log('panel', f'starting {what}: {p["cmd"]}')
        return f'starting {what}'

    def stop_part(self, what):
        pr = self.procs.get(what)
        if pr is None or pr.poll() is not None:
            return f'{what}: not started by the panel (stop it where it was started)'
        os.killpg(pr.pid, signal.SIGINT)                      # like Ctrl+C in its terminal; only OUR process group

        def reap():
            try:
                pr.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(pr.pid, signal.SIGKILL)
        threading.Thread(target=reap, daemon=True).start()
        self.add_log('panel', f'stopping {what}')
        return f'stopping {what}'

    def up_all(self):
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
        threading.Thread(target=run, daemon=True).start()
        return 'starting navigation, then the cube detector, the planner model and the mission layer (about 1 minute)'

    def stop_everything_moving(self):
        """The red button: cancel the mission, stop the skills, zero the wheels. Never moves the arm."""
        done = []
        for cli, name in ((self.cancel, 'mission cancelled'), (self.skill_stop, 'skills stopped')):
            if cli.service_is_ready():
                cli.call_async(Trigger.Request())
                done.append(name)
        for _ in range(10):
            self.vel_pub.publish(Twist())
            time.sleep(0.03)
        done.append('wheels zeroed')
        self.add_log('panel', 'STOP: ' + ', '.join(done))
        return ', '.join(done)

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


def png_bytes(rows, width, height, channels):
    """Minimal PNG writer (zlib only). OpenCV would add ~190 MB to this process on the Jetson, for two pictures."""
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    stride = width * channels
    raw = b''.join(b'\x00' + rows[y * stride:(y + 1) * stride] for y in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2 if channels == 3 else 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))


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


def serve(node, host, token):
    png, map_meta = map_png()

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
                    'world': node.world, 'log_seq': node.seq, 'map': map_meta,
                    'zones': {k: {'x': v['x'], 'y': v['y'], 'yaw': v['yaw']} for k, v in zones.items()}})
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
                return self.send(200, png, 'image/png')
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
                    node.cmd_pub.publish(String(data=text))
                    node.add_log('panel', f'command: {text}')
                    return self.send(200, {'ok': True, 'sent': text})
                if u.path == '/stop':
                    return self.send(200, {'ok': True, 'did': node.stop_everything_moving()})
                if u.path == '/initialpose':
                    r = node.set_pose(body)
                    return self.send(200 if r else 400, {'ok': bool(r), 'pose': r} if r else {'error': 'unknown zone'})
                if u.path in ('/up', '/down'):
                    what = body.get('what', 'all')
                    if u.path == '/up':
                        msg = node.up_all() if what == 'all' else node.start(what) if what in list(PARTS) + ['ollama'] else None
                    else:
                        msg = '; '.join(node.stop_part(k) for k in ('mission', 'yolo', 'nav')) if what == 'all' else \
                            node.stop_part(what) if what in PARTS else None
                    return self.send(200, {'ok': True, 'did': msg}) if msg else self.send(400, {'error': f'unknown part {what}'})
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
    rclpy.init()
    node = Bridge()
    serve(node, a.host, token)
    node.get_logger().info(f'panel bridge on http://{a.host}:{PORT}' + (' (token required)' if token else ''))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
