#!/usr/bin/env python3
"""Fake robot for testing the panel with the robot off: same endpoints as panel_bridge.py (port 8770, token
"test") built from replies recorded on the real robot (samples/), plus a fake mission that walks through a plan
and replays real mission log lines. Also fakes the speech endpoint on 8766 (always 'nothing new').
Includes the v2 endpoints (stats, zones, zone_img, bag/*, teleop, arm/*, servos, force_stop, restart) with the
reply shapes of robot/scripts/PANEL_BRIDGE_CHANGES.md.

Standalone:  py -3 test/fake_bridge.py        (records every action request in calls.jsonl)
In tests:    fb = FakeBridge(); port = fb.start(); ...; fb.restart_bridge(); fb.stop()
"""
import copy
import json
import struct
import zlib
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samples')
TOKEN = 'test'
CALLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calls.jsonl')
ACTIVE = ('EXPLORING', 'PLANNING', 'EXECUTING')
MODULES = ('nav', 'yolo', 'vision', 'planner', 'ollama', 'mission', 'speech', 'bridge', 'other_ros')
LOG_SRC = [re.sub(r'^\[\w+\] \[[\d.]+\] \[(\w+)\]: ', r'\1\t', ln.strip())
           for ln in open(os.path.join(S, 'ros_log_sample.txt'), encoding='utf-8') if ln.startswith('[')]


def _base_status():
    st = json.load(open(os.path.join(S, 'status.json')))
    st['battery_v'] = 11.9
    st['world']['items'] += [{'label': 'cube_red', 'zone': 'zone_2', 'x': 1.80, 'y': 1.39, 'z': 0.19},
                             {'label': 'cube_blue', 'zone': 'zone_2', 'x': 1.90, 'y': 1.30, 'z': 0.19},
                             {'label': 'cube_green', 'zone': 'zone_3', 'x': 0.40, 'y': -1.60, 'z': 0.19}]
    return st


class FakeBridge:
    def __init__(self, token=TOKEN, calls_file=None):
        self.token = token
        self.calls_file = calls_file
        self.lock = threading.Lock()
        self.status = _base_status()
        self.logs, self.seq = [], 0
        self.requests = []          # (method, path, token_header) of every request
        self.calls = []             # (path, body) of every POST
        self.skill_seconds = 2.0    # how long POST /skill blocks (a real skill takes 5-60 s)
        self.delay = {}             # path -> seconds to sleep before answering (to simulate a slow robot)
        self.bag = {'recording': False, 'name': None, 'seconds': 0, 'size_mb': 0, 'topics': [],
                    'stopped_reason': None}
        self.teleop = None
        self.slam_on = False        # fake mapping part
        self.nav_on = True
        self.slam_t0 = 0.0
        self.recorder_on = False
        self.rec_lines = []
        self.rec_zones = {}         # what the fake recorder "saved" (also written into status zones)
        self.map_saved = []         # names saved through /map/save
        self.srv = None
        self.port = None

    # ---- lifecycle -------------------------------------------------------
    def start(self, host='127.0.0.1', port=0):
        self.srv = ThreadingHTTPServer((host, port), self._handler())
        self.srv.daemon_threads = True
        self.port = self.srv.server_port
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self.port

    def stop(self):
        if self.srv:
            self.srv.shutdown()
            self.srv.server_close()
            self.srv = None

    def restart_bridge(self):
        """Simulate a bridge restart: log counter starts again from 0, the mission is gone."""
        with self.lock:
            self.logs, self.seq = [], 0
        self.status['mission'].update(state='IDLE', command='', step=0, n_steps=0, plan=[], current='')

    # ---- state helpers ---------------------------------------------------
    def add(self, src, text):
        with self.lock:
            self.seq += 1
            self.logs.append({'seq': self.seq, 't': time.time(), 'from': src, 'text': text})

    def fake_mission(self, text):
        plan = [{'skill': 'goto', 'arg': 'zone_2'}, {'skill': 'pick', 'arg': 'blue'},
                {'skill': 'place_on', 'arg': 'cube_red'}, {'skill': 'goto', 'arg': 'home'}]
        st = self.status
        m = st['mission']
        m.update(state='EXPLORING', command=text, step=0, n_steps=0, plan=[], current='scan_zone()')
        self.add('mission_manager', '[EXPLORING] ' + text)
        time.sleep(2)
        m.update(state='PLANNING', current='')
        self.add('llm_planner', '[ollama] round 1 attempt 1 (6.1s): {"plan": ["goto zone_2", "pick blue", ...]}')
        time.sleep(2)
        m.update(state='EXECUTING', plan=plan, n_steps=len(plan))
        st['robot_said'] = 'I will put blue on red.'
        self.add('robot says', 'I will put blue on red.')
        for i, p in enumerate(plan, 1):
            if m['state'] != 'EXECUTING':
                return
            m.update(step=i, current=f'{p["skill"]}({p["arg"]})')
            st['pose'] = {'x': 0.2 + 0.3 * i, 'y': 1.3, 'yaw': 0.1 * i}
            for ln in LOG_SRC[(i - 1) * 4:i * 4]:
                src, _, t = ln.partition('\t')
                self.add(src, t)
            time.sleep(2)
        m.update(state='DONE', current='')
        self.add('mission_manager', '[DONE] task complete')

    def stats(self):
        mods = {n: {'cpu': round(3.0 + i, 1), 'ram_mb': round(200.0 + 40 * i, 1), 'procs': 1 + i % 3}
                for i, n in enumerate(MODULES)}
        return {'t': time.time(), 'modules': mods, 'cpu_total': 31.5, 'ram_used_mb': 3900.0,
                'ram_total_mb': 7600.0, 'gpu': 12.0, 'temps': {'cpu': 51.0, 'gpu': 49.5, 'soc': 50.0},
                'disk_free_mb': 21000, 'battery_v': self.status.get('battery_v')}

    def zones(self):
        t = int(time.time()) - 30
        zones = {f'zone_{i}': {'file': f'{t + i}_zone_{i}.jpg', 't': t + i, 'kind': 'scan'} for i in (1, 2, 3)}
        # zone_2 and zone_3: a newer quick-look picture beats the full scan, as on the robot
        for i in (2, 3):
            zones[f'zone_{i}'] = {'file': f'{t + 10 + i}_zone_{i}_glance.jpg', 't': t + 10 + i, 'kind': 'glance'}
        return {'zones': zones,
                'last': {'zone': 'zone_1', 't': t, 'model': 'fake-vlm', 'latency_s': 4.2,
                         'detections': [{'label': 'pic_horse', 'conf': 0.99, 'box_2d': [100, 200, 600, 700]}]}}

    # ---- arena remap / zone recorder -------------------------------------
    def live_map_png(self):
        """A 120x90 grey map that grows from the middle with the time since mapping started."""
        w, h = 120, 90
        r = min(1.0, (time.time() - self.slam_t0) / 20.0)
        rows = bytearray()
        for y in range(h):
            rows.append(0)
            for x in range(w):
                dx, dy = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
                d = max(abs(dx), abs(dy))
                if d > r * 0.9:
                    rows.append(205)
                elif d > r * 0.9 - 0.04:
                    rows.append(0)
                else:
                    rows.append(254)

        def chunk(tag, data):
            return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
        return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(bytes(rows), 1)) + chunk(b'IEND', b''))

    def sync_running(self):
        r = self.status.setdefault('running', {})
        r['slam'] = {'label': 'mapping (also: motors, lidar) -- never together with navigation',
                     'ready': self.slam_on, 'started_by_panel': self.slam_on}
        if 'nav' in r:
            r['nav']['ready'] = self.nav_on
            r['nav']['started_by_panel'] = self.nav_on

    def record_key(self, key):
        names = {'1': 'zone_1', '2': 'zone_2', '3': 'zone_3', 'h': 'home'}
        pose = dict(self.status.get('pose') or {'x': 0.0, 'y': 0.0, 'yaw': 0.0})
        pose = {k: round(float(pose[k]), 3) for k in ('x', 'y', 'yaw')}
        zones = self.status['zones']
        if key in names:
            z = names[key]
            zones[z] = dict(pose)
            return [f'saved {z}: {pose}  (hold still...)', f'   reference scan: 12 scans, 840 points -> zone_scans/{z}.npy']
        if key == 'w':
            return ['   arm goes level to read the wall distance (hold still ~5 s)...',
                    '   wall reading: 21.5 cm (robot centre -> wall, camera level) -> saved; goto will stop at this reading']
        z = names[key[0]]
        if z not in zones:
            return [f'!! record the normal layout of {z} first']
        zones[z] = dict(zones[z], alt=pose)
        return [f'saved {z} (box layout): {pose}  (hold still...)', f'   reference scan: 12 scans, 800 points -> zone_scans/{z}_alt.npy',
                '   arm goes level to read the wall distance (hold still ~5 s)...',
                '   wall reading: 21.5 cm (robot centre -> wall, camera level) -> saved; goto will stop at this reading']

    # ---- HTTP ------------------------------------------------------------
    def _handler(self):
        fb = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype='application/json', headers=None):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                try:
                    self.send_response(code)
                    self.send_header('Content-Type', ctype)
                    self.send_header('Content-Length', str(len(data)))
                    for k, v in (headers or {}).items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            def ok_token(self):
                got = self.headers.get('X-Panel-Token') or parse_qs(urlparse(self.path).query).get('token', [''])[0]
                fb.requests.append((self.command, urlparse(self.path).path, got))
                if got != fb.token:
                    self.send(401, {'error': 'missing or wrong token'})
                    return False
                return True

            def do_GET(self):
                if not self.ok_token():
                    return
                u = urlparse(self.path)
                q = parse_qs(u.query)
                time.sleep(fb.delay.get(u.path, 0))
                st = fb.status
                if u.path == '/status':
                    fb.sync_running()
                    st['log_seq'] = fb.seq
                    st['time'] = time.time()
                    return self.send(200, st)
                if u.path == '/logs':
                    after = int(q.get('after', ['0'])[0])
                    with fb.lock:
                        return self.send(200, {'seq': fb.seq, 'lines': [ln for ln in fb.logs if ln['seq'] > after][-500:]})
                if u.path == '/camera.jpg':
                    return self.send(200, open(os.path.join(S, 'camera.jpg'), 'rb').read(), 'image/jpeg')
                if u.path == '/map.png':
                    return self.send(200, open(os.path.join(S, 'map.png'), 'rb').read(), 'image/png')
                if u.path == '/stats':
                    return self.send(200, fb.stats())
                if u.path == '/zones':
                    return self.send(200, fb.zones())
                if u.path == '/zone_img':
                    f = q.get('file', [''])[0]
                    if not re.match(r'^(\d+_(zone_\d|nozone)(_[a-z]+)?\.jpg|last|last_boxes)$', f):
                        return self.send(400, {'error': 'bad file'})
                    return self.send(200, open(os.path.join(S, 'camera.jpg'), 'rb').read(), 'image/jpeg')
                if u.path == '/bag/topics':
                    return self.send(200, [{'name': '/rosout', 'type': 'rcl_interfaces/msg/Log'},
                                           {'name': '/odom', 'type': 'nav_msgs/msg/Odometry'}])
                if u.path == '/bag/status':
                    return self.send(200, fb.bag)
                if u.path == '/bag/list':
                    return self.send(200, [{'name': '20261211_120000', 'size_mb': 12.5, 't': time.time() - 3600}])
                if u.path == '/arm/poses':
                    return self.send(200, ['default', 'nav', 'carry'])
                if u.path in ('/live_map.png', '/live_map_meta'):
                    if not fb.slam_on:
                        return self.send(503, {'error': 'no /map yet: is mapping running?'})
                    if u.path == '/live_map.png':
                        return self.send(200, fb.live_map_png(), 'image/png')
                    return self.send(200, {'resolution': 0.05, 'origin': [-3.0, -2.25], 'width': 120, 'height': 90, 'pose': None})
                if u.path == '/zones/session':
                    return self.send(200, {'on': fb.recorder_on, 'lines': fb.rec_lines[-50:]})
                if u.path == '/servos':
                    return self.send(200, [{'id': i, 'commanded': 500, 'actual': 498, 'voltage_v': 7.4, 'temp_c': 35}
                                           for i in (1, 2, 3, 4, 5, 10)])
                self.send(404, {'error': 'unknown'})

            def do_POST(self):
                if not self.ok_token():
                    return
                u = urlparse(self.path)
                n = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(n) or b'{}') if n else {}
                fb.calls.append((u.path, body))
                if fb.calls_file:
                    with open(fb.calls_file, 'a') as f:
                        f.write(json.dumps({'path': u.path, 'body': body}) + '\n')
                time.sleep(fb.delay.get(u.path, 0))
                st = fb.status
                if u.path != '/teleop':
                    fb.add('panel', f'{u.path} {body}')
                if u.path == '/command':
                    threading.Thread(target=fb.fake_mission, args=(body['text'],), daemon=True).start()
                    return self.send(200, {'ok': True, 'sent': body['text']})
                if u.path == '/stop':
                    st['mission'].update(state='CANCELLED', current='')
                    return self.send(200, {'ok': True, 'did': 'mission cancelled, skills stopped, wheels zeroed'})
                if u.path == '/initialpose':
                    z = st['zones'].get(body.get('zone')) if body.get('zone') else body
                    st['pose'] = {'x': z['x'], 'y': z['y'], 'yaw': z.get('yaw', 0)}
                    return self.send(200, {'ok': True, 'pose': st['pose']})
                if u.path in ('/up', '/down') and body.get('what') in ('slam', 'nav', 'all'):
                    w, on = body.get('what'), u.path == '/up'
                    if on and w == 'slam' and fb.nav_on:
                        return self.send(409, {'error': 'navigation is running: stop navigation first'})
                    if on and w in ('nav', 'all') and fb.slam_on:
                        return self.send(409, {'error': 'mapping is running: stop mapping first'})
                    if w == 'slam':
                        fb.slam_on = on
                        fb.slam_t0 = time.time()
                    if w == 'nav':
                        fb.nav_on = on
                        if not on:
                            fb.recorder_on = False
                    fb.sync_running()
                    return self.send(200, {'ok': True, 'did': f'{u.path[1:]} {w}'})
                if u.path == '/map/save':
                    name = str(body.get('name', 'arena'))
                    if not re.match(r'^[\w-]+$', name):
                        return self.send(400, {'error': 'bad name'})
                    if not fb.slam_on:
                        return self.send(409, {'error': 'mapping is not running: start mapping first'})
                    time.sleep(fb.delay.get('/map/save', 0.8))
                    fb.map_saved.append(name)
                    return self.send(200, {'ok': True, 'files': [f'{name}.pgm', f'{name}.yaml'],
                                           'backup': [f'{name}.20261217_120000.bak.pgm', f'{name}.20261217_120000.bak.yaml']})
                if u.path == '/zones/session':
                    if body.get('on'):
                        if not fb.nav_on:
                            return self.send(409, {'error': 'navigation is not running (or not localised): start navigation before recording zones'})
                        if not fb.recorder_on:
                            fb.rec_lines = ['fake recorder up']
                        fb.recorder_on = True
                    else:
                        fb.recorder_on = False
                    return self.send(200, {'ok': True, 'on': fb.recorder_on})
                if u.path == '/zones/record':
                    key = body.get('key')
                    if key not in ('1', '2', '3', 'h', '1r', '2r', '3r', 'w'):
                        return self.send(400, {'error': 'bad key'})
                    if not fb.recorder_on:
                        return self.send(409, {'error': 'no recording session: start one first'})
                    time.sleep(fb.delay.get('/zones/record', 0.3))
                    lines = fb.record_key(key)
                    fb.rec_lines += lines
                    return self.send(200, {'ok': not any(ln.startswith('!!') for ln in lines), 'done': True, 'key': key, 'lines': lines})
                if u.path in ('/up', '/down'):
                    return self.send(200, {'ok': True, 'did': f'{u.path[1:]} {body.get("what")}'})
                if u.path == '/force_stop':
                    return self.send(200, {'ok': True, 'killed': [4242]})
                if u.path == '/restart':
                    return self.send(200, {'ok': True, 'did': f'restart {body.get("what")}'})
                if u.path == '/skill':
                    time.sleep(fb.skill_seconds)
                    if body.get('name') == 'pick' and body.get('arg') == 'yellow':
                        return self.send(200, {'ok': False, 'message': 'pick(yellow): no yellow cube in the world model'})
                    return self.send(200, {'ok': True, 'message': f'{body["name"]}({body["arg"]}) done (fake)'})
                if u.path == '/teleop':
                    if st['mission']['state'] in ACTIVE:
                        return self.send(409, {'error': 'mission is running'})
                    clamp = lambda v, lim: max(-lim, min(lim, float(body.get(v, 0))))
                    fb.teleop = {'vx': clamp('vx', 0.3), 'vy': clamp('vy', 0.3), 'wz': clamp('wz', 1.0)}
                    p = st.get('pose')
                    if p and fb.teleop['vx']:                       # driving moves the fake robot a little
                        p['x'] = round(p['x'] + fb.teleop['vx'] * 0.1, 3)
                    return self.send(200, dict(ok=True, **fb.teleop))
                if u.path == '/arm/pose':
                    if st['mission']['state'] in ACTIVE:
                        return self.send(409, {'error': 'mission is running'})
                    if body.get('name') not in ('default', 'nav', 'carry'):
                        return self.send(400, {'error': 'unknown pose', 'poses': ['default', 'nav', 'carry']})
                    return self.send(200, {'ok': True, 'name': body['name'], 'seconds': body.get('seconds', 2.0),
                                           'servos': {str(i): 500 for i in range(1, 6)}})
                if u.path == '/arm/jog':
                    if st['mission']['state'] in ACTIVE:
                        return self.send(409, {'error': 'mission is running'})
                    return self.send(200, {'ok': True, 'id': body.get('id'),
                                           'position': max(50, min(950, 500 + int(body.get('delta', 0))))})
                if u.path == '/bag/start':
                    if fb.bag['recording']:
                        return self.send(409, {'error': 'already recording'})
                    fb.bag.update(recording=True, name=time.strftime('%Y%m%d_%H%M%S') + ('_' + body['name'] if body.get('name') else ''),
                                  seconds=0, size_mb=0, topics=body.get('topics', []), stopped_reason=None)
                    return self.send(200, {'ok': True, 'name': fb.bag['name']})
                if u.path == '/bag/stop':
                    if not fb.bag['recording']:
                        return self.send(409, {'error': 'not recording'})
                    fb.bag.update(recording=False, stopped_reason='stopped')
                    return self.send(200, {'ok': True})
                if u.path == '/bag/delete':
                    if not re.match(r'^[\w-]+$', str(body.get('name', ''))):
                        return self.send(400, {'error': 'bad name'})
                    return self.send(200, {'ok': True})
                self.send(404, {'error': 'unknown endpoint'})

        return H


def start_speech(port=8766, host='127.0.0.1'):
    """The speech endpoint: always 'nothing new'."""
    class Sp(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(204)
            self.send_header('X-TTS-Seq', '0')
            self.end_headers()
    srv = ThreadingHTTPServer((host, port), Sp)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == '__main__':
    fb = FakeBridge(calls_file=CALLS)
    fb.start(port=8770)
    start_speech(8766)
    fb.add('panel', 'fake bridge up')
    print('fake bridge on 127.0.0.1:8770 (token "test") and :8766', flush=True)
    while True:
        time.sleep(1)
