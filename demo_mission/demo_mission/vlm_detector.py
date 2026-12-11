#!/usr/bin/env python3
"""VLM detector (owner: Member B).

On /vlm/detect: takes a fresh /depth_cam/rgb/image_raw frame (+ the registered depth frame closest in
time), asks Gemini **Flash** (the only online model allowed) for the zone's picture, hole and button
with 2D boxes, back-projects each box with depth + camera_info, transforms the point to `map` with TF
(at the image timestamp) and publishes the result on /world_model/detections.

Interfaces (frozen, see NODE_MAP.md):
  srv  /vlm/detect               interfaces/srv/SetString  data = zone name ("zone_2" or "")
                                 -> success, message = JSON list of detections (same as published)
  pub  /world_model/detections   std_msgs/String  [{"label": "pic_horse"|"hole"|"button", "zone": "zone_2",
                                   "x","y","z" (map, m; null if depth/TF failed), "conf", "source": "vlm",
                                   extra: "box_2d" [ymin,xmin,ymax,xmax] 0-1000, "cam" [x,y,z] optical frame,
                                   "depth_src": "box_median"|"nearest"|"none"}]
Env: API_KEY (Gemini key, in ~/.zshrc - never commit / log it).
Params: gemini_model, gemini_model_lite, use_lite, thinking, timeout_s, target_frame, debug_dir, ...
Debug: last image + raw response + overlay saved in debug_dir (default ~/vlm_debug, NOT the repo); every
request frame is kept in debug_dir/frames (param archive).
"""
import base64
import collections
import json
import os
import re
import time

import cv2
import numpy as np
import requests

GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'

PROMPT = """You are the vision module of a small mobile robot in a demo arena. The image comes from the
robot's arm camera, looking at one zone of the arena. Find these objects if they are clearly visible:
1. "picture": a printed picture / photo / drawing of ONE thing, e.g. on a card, paper or board.
   It is ALWAYS one of: horse, apple, cat, bicycle, cow, bird, zebra, dog, airplane. Put the matching
   word from that list in "name" (exactly as written). If it is clearly none of them, skip it.
   Text-only signs, labels, posters with text, screens and windows are NOT pictures.
2. "hole": a hole / opening / slot / cup / box opening on or near the floor where a small cube could be
   dropped in.
3. "button": a push button (e.g. a big round button or a switch on a box).
Ignore the small red / green / blue cubes, the robot itself, furniture, shelves and the room.
Return ONLY a JSON list, one entry per object actually visible (an empty list [] if none):
[{"label": "picture"|"hole"|"button", "name": "<noun for a picture, else empty>",
  "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.0-1.0}]
box_2d is normalised to 0-1000. Be conservative: do not report anything you are not sure about."""

# One picture of a whole zone from ~30 cm back (mission_manager quick exploration, user 2026-12-11): WHAT is
# on this desk, cubes included. No positions are taken from it (the robot is not docked): labels + zone only.
PROMPT_GLANCE = """You are the vision module of a small mobile robot in a demo arena. The image comes from the
robot's camera, looking at ONE small desk in front of a wall. Report every one of these that is clearly visible:
1. "picture": a printed picture of ONE thing on a sheet of paper at the wall behind the desk. It is ALWAYS one
   of: horse, apple, cat, bicycle, cow, bird, zebra, dog, airplane. Put that word in "name".
2. "cube": a small (3 cm) plain coloured cube standing on the desk or on a box on the desk. "name" is its
   colour: red, green or blue. There are at most a few; report each one.
3. "button": a big round red push button (about 8 cm wide, on a base). It is NOT a cube.
4. "hole": a white box lying on the desk with a square black opening in its top, where a cube can be dropped in.
Ignore the robot itself, the desk, walls, cables and anything outside this desk.
Return ONLY a JSON list, one entry per object actually visible (an empty list [] if none):
[{"label": "picture"|"cube"|"button"|"hole", "name": "<picture word or cube colour, else empty>",
  "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.0-1.0}]
box_2d is normalised to 0-1000. Be conservative: do not report anything you are not sure about."""

# the 9 possible arena pictures (user, 2026-12-04); anything else is dropped, a few synonyms are mapped
PICTURE_NAMES = ('horse', 'apple', 'cat', 'bicycle', 'cow', 'bird', 'zebra', 'dog', 'airplane')
PICTURE_SYNONYMS = {'pony': 'horse', 'stallion': 'horse', 'mare': 'horse', 'foal': 'horse', 'bike': 'bicycle',
                    'cycle': 'bicycle', 'plane': 'airplane', 'aeroplane': 'airplane', 'jet': 'airplane',
                    'aircraft': 'airplane', 'puppy': 'dog', 'kitten': 'cat', 'kitty': 'cat', 'calf': 'cow',
                    'cattle': 'cow', 'bull': 'cow', 'ox': 'cow', 'sparrow': 'bird', 'parrot': 'bird',
                    'pigeon': 'bird', 'chick': 'bird'}

# picture names that mean "not a real picture" (signs, paper, ...); such detections are dropped
BAD_PICTURE_NAMES = {'paper', 'sign', 'text', 'label', 'document', 'poster', 'screen', 'window', 'unknown',
                     'picture', 'image', 'photo', 'card', 'board', 'notice', 'page', 'sheet', 'frame'}


# ------------------------------------------------------------------ pure helpers (no ROS, testable)
def gemini_detect(jpeg_bytes, model, api_key, prompt=PROMPT, timeout=20.0, thinking=None, cubes=False):
    """Call Gemini generateContent with one JPEG. Returns (list_of_dicts, raw_text, latency_s).
    Raises RuntimeError on HTTP / parse errors (message never contains the key)."""
    body = {
        'contents': [{'parts': [
            {'inline_data': {'mime_type': 'image/jpeg', 'data': base64.b64encode(jpeg_bytes).decode()}},
            {'text': prompt}]}],
        'generationConfig': {'responseMimeType': 'application/json', 'temperature': 0.1},
    }
    if thinking not in (None, ''):  # "minimal"/"low"/... for gemini-3.x, an int budget (e.g. 0) for 2.5
        body['generationConfig']['thinkingConfig'] = (
            {'thinkingBudget': int(thinking)} if str(thinking).lstrip('-').isdigit()
            else {'thinkingLevel': str(thinking)})
    t0 = time.time()
    try:
        r = requests.post(GEMINI_URL.format(model=model), json=body, timeout=timeout,
                          headers={'x-goog-api-key': api_key, 'Content-Type': 'application/json'})
    except requests.RequestException as e:
        raise RuntimeError(f'network error: {type(e).__name__}') from None
    dt = time.time() - t0
    if r.status_code != 200:
        try:
            msg = r.json().get('error', {}).get('message', '')[:200]
        except ValueError:
            msg = r.text[:200]
        raise RuntimeError(f'HTTP {r.status_code}: {msg}')
    data = r.json()
    try:
        parts = data['candidates'][0]['content']['parts']
        text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    except (KeyError, IndexError):
        raise RuntimeError(f'no candidates: {json.dumps(data)[:200]}') from None
    return parse_detections(text, cubes), text, dt


def parse_detections(text, cubes=False):
    """Gemini text -> list of {"label","name","box_2d","confidence"} (bad entries dropped).
    cubes: also accept {"label": "cube", "name": red|green|blue} (the glance prompt)."""
    t = text.strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t)
    try:
        obj = json.loads(t)
    except ValueError:
        m = re.search(r'\[.*\]', t, re.S)
        if not m:
            raise RuntimeError(f'unparseable response: {t[:120]}') from None
        try:
            obj = json.loads(m.group(0))
        except ValueError as e:   # same error type as other Gemini failures -> fallback model retries
            raise RuntimeError(f'unparseable response ({e}): {t[:120]}') from None
    if isinstance(obj, dict):
        obj = obj.get('objects') or obj.get('detections') or [obj]
    out = []
    for o in obj if isinstance(obj, list) else []:
        if not isinstance(o, dict):
            continue
        label = str(o.get('label', '')).lower().strip()
        box = o.get('box_2d')
        if label not in ('picture', 'hole', 'button') + (('cube',) if cubes else ()) \
                or not isinstance(box, list) or len(box) != 4:
            continue
        try:
            box = [max(0.0, min(1000.0, float(b))) for b in box]
        except (TypeError, ValueError):
            continue
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        name = re.sub(r'[^a-z_]', '', str(o.get('name', '')).lower().strip().replace(' ', '_'))
        if label == 'picture':
            name = PICTURE_SYNONYMS.get(name, name)
            if name.endswith('s') and name[:-1] in PICTURE_NAMES:
                name = name[:-1]
            if not name or name in BAD_PICTURE_NAMES or name not in PICTURE_NAMES:
                continue
        if label == 'cube' and name not in ('red', 'green', 'blue'):
            continue
        try:
            conf = float(o.get('confidence', 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        out.append({'label': label, 'name': name, 'box_2d': box, 'confidence': max(0.0, min(1.0, conf))})
    return out


def box_to_pixels(box, w, h):
    ymin, xmin, ymax, xmax = box
    return xmin / 1000.0 * w, ymin / 1000.0 * h, xmax / 1000.0 * w, ymax / 1000.0 * h


def depth_in_box(depth_m, box, shrink=0.5, search_px=40):
    """depth_m: HxW float metres (0/nan invalid). Returns (u, v, d, how).
    Median of valid depth in the central `shrink` part of the box, at the box centre; else nearest
    valid pixel to the centre within the box + search_px; else (u, v, None, 'none')."""
    h, w = depth_m.shape[:2]
    x0, y0, x1, y1 = box_to_pixels(box, w, h)
    u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) * shrink / 2.0, (y1 - y0) * shrink / 2.0
    a0, a1 = int(max(0, u - hw)), int(min(w, u + hw + 1))
    b0, b1 = int(max(0, v - hh)), int(min(h, v + hh + 1))
    patch = depth_m[b0:b1, a0:a1]
    good = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 8.0)]
    if good.size >= 5:
        return u, v, float(np.median(good)), 'box_median'
    a0, a1 = int(max(0, x0 - search_px)), int(min(w, x1 + search_px + 1))
    b0, b1 = int(max(0, y0 - search_px)), int(min(h, y1 + search_px + 1))
    patch = depth_m[b0:b1, a0:a1]
    ys, xs = np.nonzero(np.isfinite(patch) & (patch > 0.05) & (patch < 8.0))
    if len(xs):
        i = int(np.argmin((xs + a0 - u) ** 2 + (ys + b0 - v) ** 2))
        return u, v, float(patch[ys[i], xs[i]]), 'nearest'
    return u, v, None, 'none'


def backproject(u, v, d, K):
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    return np.array([(u - cx) / fx * d, (v - cy) / fy * d, d])


def depth_to_metres(img, encoding):
    if encoding in ('16UC1', 'mono16'):
        return img.astype(np.float32) / 1000.0
    return img.astype(np.float32)


def hedged_detect(jpeg, models, call, stagger=2.5, deadline=22.0, log=None):
    """Ask several models, staggered, and return the FIRST good answer: (dets, raw, dt, model).
    models are tried in the given order: the first starts now, the next after `stagger` s or as soon as
    one before it has failed (a 503 answers in ~1 s). One overloaded model then costs seconds, not a whole
    timeout each (hardware 12-08: 3 models x 10 s timeouts in a row, zone scans took 60 s and lost the picture).
    call(jpeg, model) -> (dets, raw, dt) or raises RuntimeError. Raises RuntimeError if none answers in time."""
    import queue
    import threading
    q = queue.Queue()

    def work(m):
        try:
            q.put((m, call(jpeg, m), None))
        except Exception as e:  # noqa: BLE001
            q.put((m, None, str(e)))

    t0, started, done, errs = time.time(), 0, 0, []
    next_start = 0.0
    while time.time() - t0 < deadline:
        if started < len(models) and time.time() - t0 >= next_start:
            threading.Thread(target=work, args=(models[started],), daemon=True).start()
            started += 1
            next_start = time.time() - t0 + stagger
        try:
            m, res, err = q.get(timeout=0.1)
        except queue.Empty:
            if done == len(models):
                break
            continue
        done += 1
        if err is None:
            return res[0], res[1], res[2], m
        errs.append(f'{m}: {err}')
        if log:
            log(f'gemini failed: {m}: {err}')
        next_start = 0.0                     # one failed: start the next model right away
        if done == len(models):
            break
    raise RuntimeError('; '.join(errs[-3:]) or f'no model answered within {deadline:.0f} s')


# COCO class names that are arena pictures (stock YOLO knows all nine)
def local_pictures(bgr, model, min_conf=0.5, imgsz=640):
    """Pictures found WITHOUT the network by a stock COCO YOLO model: list like parse_detections()."""
    r = model.predict(bgr, imgsz=imgsz, conf=min_conf, device='cpu', verbose=False)[0]
    h, w = bgr.shape[:2]
    best = {}
    for c, pr, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
        name = PICTURE_SYNONYMS.get(r.names[int(c)], r.names[int(c)])
        if name not in PICTURE_NAMES:
            continue
        x0, y0, x1, y1 = (float(v) for v in b)
        if y0 < 0.02 * h or x0 < 0.01 * w or x1 > 0.99 * w:
            # the picture is cut off by the image border: with only part of the animal in view this model
            # mixes them up (lower half of the dog -> "cat", of the cow -> "horse"). No answer beats a wrong one.
            continue
        det = {'label': 'picture', 'name': name, 'confidence': float(pr),
               'box_2d': [y0 / h * 1000, x0 / w * 1000, y1 / h * 1000, x1 / w * 1000]}
        if name not in best or det['confidence'] > best[name]['confidence']:
            best[name] = det
    # one picture per zone: only the most confident one
    return sorted(best.values(), key=lambda d: -d['confidence'])[:1]


def to_label(det):
    if det['label'] == 'cube':
        return f"cube_{det['name']}"
    return f"pic_{det['name']}" if det['label'] == 'picture' else det['label']


def glance_items(raw_dets, zone, min_conf=0.5):
    """Detections of one glance picture -> (world-model detections WITHOUT positions, notes).
    One picture and (arena rule: at most one cube per desk at the start) one cube are kept: the most confident.
    The hole box covers its whole desk, so a cube seen together with a hole stands ON the box."""
    dets = sorted((d for d in raw_dets if d['confidence'] >= min_conf), key=lambda d: -d['confidence'])
    notes, out, seen = [], [], set()
    hole = any(d['label'] == 'hole' for d in dets)
    for d in dets:
        if d['label'] in seen:
            if d['label'] in ('picture', 'cube'):
                notes.append(f"also saw {to_label(d)} ({d['confidence']:.2f}): ignored")
            continue
        seen.add(d['label'])
        it = {'label': to_label(d), 'zone': zone, 'x': None, 'y': None, 'z': None,
              'conf': round(d['confidence'], 3), 'source': 'glance', 'box_2d': [round(b) for b in d['box_2d']]}
        if d['label'] == 'cube':
            it['on_box'] = hole
        out.append(it)
    return out, notes


def apply_tf(tf, p):
    """geometry_msgs/TransformStamped applied to a 3-vector."""
    t, q = tf.transform.translation, tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(p, float) + np.array([t.x, t.y, t.z])


# ------------------------------------------------------------------ ROS node
def main():
    import rclpy
    import tf2_ros
    from cv_bridge import CvBridge
    from interfaces.srv import SetString
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.duration import Duration
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    from demo_mission.common import dumps

    class VlmDetector(Node):
        def __init__(self):
            super().__init__('vlm_detector')
            p = self.declare_parameter
            p('gemini_model', 'gemini-3.5-flash-lite')
            p('gemini_model_lite', 'gemini-3.1-flash-lite')
            p('use_lite', False)              # true -> only gemini_model_lite
            # tried in order after gemini_model fails (503 "high demand", timeout, network)
            p('fallback_models', ['gemini-3-flash-preview', 'gemini-flash-lite-latest', 'gemini-3.5-flash',
                                  'gemini-3.1-flash-lite'])
            p('stagger_s', 2.5)               # start the next model this long after the previous one
            p('deadline_s', 22.0)             # give up on Gemini for this look after this long
            # all Gemini models failed: find the zone PICTURE with the stock COCO YOLO on the robot
            # (no network; button and hole are not found this way). '' = off
            p('local_model', '~/ros2_ws/src/yolo_detector/checkpoints/yolov8s.pt')
            p('local_min_conf', 0.5)
            p('glance_wait_s', 45.0)          # "glance_wait": longest wait for the pictures still being read
            p('archive', 80)                  # keep this many request frames in debug_dir/frames (0 = off)
            p('thinking', 'minimal')          # thinkingLevel for 3.x; dropped automatically if rejected
            p('timeout_s', 10.0)              # per Gemini request
            p('target_frame', 'map')
            p('tf_timeout_s', 1.0)
            p('min_conf', 0.5)
            p('frame_timeout_s', 3.0)         # wait this long for a fresh rgb+depth pair
            p('jpeg_quality', 90)
            p('debug_dir', '~/vlm_debug')        # NOT /tmp: a reboot must not wipe the test frames
            p('rgb_topic', '/depth_cam/rgb/image_raw')
            p('depth_topic', '/depth_cam/depth/image_raw')
            p('info_topic', '/depth_cam/rgb/camera_info')
            self.g = lambda n: self.get_parameter(n).value
            self.bridge = CvBridge()
            self.K = None
            self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
            self.sub_cb = ReentrantCallbackGroup()
            self.pub = self.create_publisher(String, '/world_model/detections', 10)
            self.create_service(SetString, '/vlm/detect', self.detect_cb,
                                callback_group=MutuallyExclusiveCallbackGroup())
            self.glances = {}                 # zone -> None while Gemini reads its picture, then the result
            self.rank = {}                    # model -> time of its last good answer (best first next time)
            self.local = None
            self.n_req = 0
            self.api_key = os.environ.get('API_KEY', '')
            if not self.api_key:
                self.get_logger().error('env API_KEY not set -> /vlm/detect will fail')
            self._ddir = os.path.expanduser(self.g('debug_dir'))
            os.makedirs(self._ddir, exist_ok=True)
            self._make_subs()
            self.get_logger().info(f'vlm_detector ready (models {self.models()})')

        def models(self):
            if self.g('use_lite'):
                return [self.g('gemini_model_lite')]
            out = []
            for m in [self.g('gemini_model')] + list(self.g('fallback_models')):
                if m and m not in out:
                    out.append(m)
            return out

        def _make_subs(self):
            # raw=True: frames stay serialized (cheap); only the ones used for a request get decoded.
            # Decoding every 30 Hz rgb + depth frame in Python cost ~40 % CPU (2026-12-05).
            self._bufs = None
            self._subs = [
                self.create_subscription(Image, self.g('rgb_topic'), lambda m: self._on('rgb', m),
                                         qos_profile_sensor_data, callback_group=self.sub_cb, raw=True),
                self.create_subscription(Image, self.g('depth_topic'), lambda m: self._on('depth', m),
                                         qos_profile_sensor_data, callback_group=self.sub_cb, raw=True),
                self.create_subscription(CameraInfo, self.g('info_topic'), self._on_info,
                                         qos_profile_sensor_data, callback_group=self.sub_cb)]

        def _on_info(self, m):
            if self.K is None:
                self.K = list(m.k)

        def _on(self, kind, m):
            buf = self._bufs
            if buf is not None:
                buf[kind].append(m)

        def grab(self):
            """Frames newer than the request (taken after the arm stopped). Returns (rgb, depth or None).
            The subscriptions are permanent: destroying them per request raced with the multithreaded
            executor (InvalidHandle crash on the robot, 2026-12-04). Between requests frames are dropped."""
            from rclpy.serialization import deserialize_message
            rgbs, depths = collections.deque(maxlen=3), collections.deque(maxlen=6)
            self._bufs = {'rgb': rgbs, 'depth': depths}
            ns = lambda m: Time.from_msg(m.header.stamp).nanoseconds  # noqa: E731
            best = None
            deadline = time.time() + self.g('frame_timeout_s')
            try:
                while time.time() < deadline:
                    time.sleep(0.03)
                    if rgbs and depths and self.K is not None:
                        r = deserialize_message(rgbs[-1], Image)
                        ds = [deserialize_message(x, Image) for x in list(depths)]
                        d = min(ds, key=lambda m: abs(ns(m) - ns(r)))
                        best = (r, d)
                        if abs(ns(d) - ns(r)) < 0.05e9:
                            break
            finally:
                self._bufs = None
            if best is None and rgbs:
                rgbs = collections.deque([deserialize_message(x, Image) for x in list(rgbs)])
            if best is None:
                if rgbs:
                    self.get_logger().warn('no depth/camera_info -> detections without xyz')
                    return rgbs[-1], None
                return None, None
            if abs(ns(best[1]) - ns(best[0])) > 0.1e9:
                self.get_logger().warn(f'rgb/depth {abs(ns(best[1]) - ns(best[0])) / 1e9:.2f}s apart')
            return best

        def _call(self, jpeg, m, prompt=PROMPT, cubes=False):
            last = None
            for thinking in ([self.g('thinking')] if self.g('thinking') else []) + [None]:
                try:
                    return gemini_detect(jpeg, m, self.api_key, prompt=prompt, timeout=self.g('timeout_s'),
                                         thinking=thinking, cubes=cubes)
                except RuntimeError as e:
                    last = e
                    if 'HTTP 400' not in str(e) or thinking is None:  # 400 -> retry w/o thinkingConfig
                        break
            raise last

        def ask(self, jpeg, prompt=PROMPT, cubes=False):
            # models that answered recently go first (which ones are overloaded changes by the hour)
            order = sorted(self.models(), key=lambda m: -self.rank.get(m, 0.0))
            dets, raw, dt, m = hedged_detect(jpeg, order, lambda j, mm: self._call(j, mm, prompt, cubes),
                                             self.g('stagger_s'), self.g('deadline_s'),
                                             self.get_logger().warn)
            self.rank[m] = time.time()
            return dets, raw, dt, m

        def ask_local(self, img):
            """Zone picture from the stock COCO YOLO (CPU). Loaded on first use (~15 s once)."""
            path = os.path.expanduser(self.g('local_model') or '')
            if not path or not os.path.exists(path):
                raise RuntimeError('no local picture model')
            t0 = time.time()
            if self.local is None:
                from ultralytics import YOLO
                self.local = YOLO(path)
            dets = local_pictures(img, self.local, self.g('local_min_conf'))
            return dets, 'local COCO YOLO', time.time() - t0, 'local-yolo'

        def detect_cb(self, req, res):
            t_req = time.time()
            parts = req.data.split()
            if 'glance_wait' in parts:
                res.success, res.message = True, dumps(self.glance_wait())
                return res
            if 'glance' in parts:
                try:
                    res.success, res.message = True, self.glance(parts[0] if parts[0] != 'glance' else '',
                                                                 rot180='rot180' in parts)
                except Exception as e:  # noqa: BLE001
                    self.get_logger().error(f'/vlm/detect glance failed: {e}')
                    res.success, res.message = False, f'error: {e}'
                return res
            zone = parts[0] if parts and parts[0] != 'pictures' else ''
            only_pictures = 'pictures' in parts      # "<zone> pictures": the high look at the picture sheet
            try:
                dets = self.detect(zone, t_req, only_pictures)
                res.success, res.message = True, dumps(dets)
            except Exception as e:  # noqa: BLE001 - always answer the service
                self.get_logger().error(f'/vlm/detect failed: {e}')
                res.success, res.message = False, f'error: {e}'
            return res

        # ---- glance: snap now, read later (the robot drives on meanwhile) ----
        def glance(self, zone, rot180=False):
            """Take ONE frame now and return at once; Gemini reads it in a thread and the result (labels + zone,
            no positions) goes to /world_model/detections when it arrives. "glance_wait" collects the results."""
            import threading
            if not self.api_key:
                raise RuntimeError('API_KEY not set')
            rgb, _ = self.grab()
            if rgb is None:
                raise RuntimeError(f"no image on {self.g('rgb_topic')}")
            img = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            if rot180:      # taken with the rear-facing driving pose: that camera hangs upside down
                img = cv2.rotate(img, cv2.ROTATE_180)
            _, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(self.g('jpeg_quality'))])
            self.archive(img, (zone or 'nozone') + '_glance')
            self.glances[zone] = None
            threading.Thread(target=self._glance_job, args=(zone, img, jpg.tobytes()), daemon=True).start()
            return f'picture of {zone or "this place"} taken; reading it in the background'

        def _glance_job(self, zone, img, jpeg):
            t0 = time.time()
            try:
                try:
                    raw_dets, raw, dt, model = self.ask(jpeg, PROMPT_GLANCE, cubes=True)
                except RuntimeError as e:   # Gemini down: at least the picture, from the local detector
                    self.get_logger().warn(f'glance {zone}: all Gemini models failed ({str(e)[:160]}) -> local pictures')
                    raw_dets, raw, dt, model = self.ask_local(img)
                out, notes = glance_items(raw_dets, zone, self.g('min_conf'))
                self.get_logger().info(f'glance zone={zone!r} model={model} {time.time() - t0:.1f}s -> '
                                       f'{[(d["label"], d["conf"]) for d in out]} {notes or ""}')
                if out:
                    self.pub.publish(String(data=dumps(out)))
                self.save_debug(img, raw, out, model, dt)
                labels = [d['label'] for d in out]
                result = {'ok': True, 'labels': labels, 'model': model, 's': round(time.time() - t0, 1),
                          'picture': next((lb[4:] for lb in labels if lb.startswith('pic_')), ''),
                          'gemini': model != 'local-yolo', 'notes': notes}
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'glance {zone} failed: {e}')
                result = {'ok': False, 'error': str(e)[:200]}
            self.glances[zone] = result

        def glance_wait(self):
            """Block until every glance picture has been read (or glance_wait_s); {zone: result}, then forgotten."""
            t_end = time.time() + float(self.g('glance_wait_s'))
            while time.time() < t_end and any(v is None for v in list(self.glances.values())):
                time.sleep(0.1)
            out = {z: (v if v is not None else {'ok': False, 'error': 'still not read'})
                   for z, v in list(self.glances.items())}
            self.glances = {z: v for z, v in self.glances.items() if v is None}
            return out

        def detect(self, zone, t_req, only_pictures=False):
            if not self.api_key:
                raise RuntimeError('API_KEY not set')
            rgb, depth = self.grab()
            if rgb is None:
                raise RuntimeError(f"no image on {self.g('rgb_topic')}")
            t_img = time.time()
            img = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            h, w = img.shape[:2]
            _, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(self.g('jpeg_quality'))])
            self.archive(img, zone)
            try:
                raw_dets, raw, dt, model = self.ask(jpg.tobytes())
            except RuntimeError as e:
                # Gemini is down: at least find the zone's picture locally (button / hole need Gemini)
                self.get_logger().warn(f'all Gemini models failed ({str(e)[:160]}) -> local picture detector')
                try:
                    raw_dets, raw, dt, model = self.ask_local(img)
                except Exception as e2:  # noqa: BLE001
                    raise RuntimeError(f'{e}; local: {e2}') from None
            if only_pictures:
                raw_dets = [d for d in raw_dets if d['label'] == 'picture']
            depth_m = None
            if depth is not None:
                d = self.bridge.imgmsg_to_cv2(depth, 'passthrough')
                depth_m = depth_to_metres(d, depth.encoding)
                if depth_m.shape[:2] != (h, w):  # should not happen with HW D2C alignment
                    depth_m = cv2.resize(depth_m, (w, h), interpolation=cv2.INTER_NEAREST)
            tf = None
            frame = rgb.header.frame_id
            if raw_dets:  # TF lookup after the Gemini call: by now TF at the image stamp has arrived
                try:
                    tf = self.tf_buffer.lookup_transform(self.g('target_frame'), frame, Time.from_msg(rgb.header.stamp),
                                                         Duration(seconds=self.g('tf_timeout_s')))
                except Exception as e:  # noqa: BLE001
                    try:  # robot + arm are still during a scan -> latest TF is a fine fallback
                        tf = self.tf_buffer.lookup_transform(self.g('target_frame'), frame, Time())
                        self.get_logger().warn(f'TF at image stamp failed ({type(e).__name__}), using latest')
                    except Exception as e2:  # noqa: BLE001
                        self.get_logger().error(f"TF {self.g('target_frame')} <- {frame} failed: {e2}")
            out = []
            for det in raw_dets:
                if det['confidence'] < self.g('min_conf'):
                    continue
                item = {'label': to_label(det), 'zone': zone, 'x': None, 'y': None, 'z': None,
                        'conf': round(det['confidence'], 3), 'source': 'vlm',
                        'box_2d': [round(b) for b in det['box_2d']], 'cam': None, 'depth_src': 'none'}
                if depth_m is not None and self.K is not None:
                    u, v, dd, how = depth_in_box(depth_m, det['box_2d'])
                    item['depth_src'] = how
                    if dd is not None:
                        pc = backproject(u, v, dd, self.K)
                        item['cam'] = [round(float(c), 4) for c in pc]
                        if tf is not None:
                            pm = apply_tf(tf, pc)
                            item['x'], item['y'], item['z'] = (round(float(c), 4) for c in pm)
                out.append(item)
            self.get_logger().info(
                f'/vlm/detect zone={zone!r} model={model} frame {t_img - t_req:.2f}s gemini {dt:.2f}s '
                f'total {time.time() - t_req:.2f}s -> {[(d["label"], d["conf"]) for d in out]} '
                f'(raw {len(raw_dets)})')
            self.save_debug(img, raw, out, model, dt)
            self.pub.publish(String(data=dumps(out)))
            return out

        def archive(self, img, zone):
            """Keep the request frames (debug_dir/frames/NNNN_zone.jpg): offline tests of prompts / detectors."""
            n = int(self.g('archive'))
            if n <= 0:
                return
            try:
                d = os.path.join(self._ddir, 'frames')
                os.makedirs(d, exist_ok=True)
                self.n_req += 1
                cv2.imwrite(os.path.join(d, f'{int(time.time())}_{zone or "nozone"}.jpg'), img)
                old = sorted(os.listdir(d))[:-n]
                for f in old:
                    os.remove(os.path.join(d, f))
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'frame archive failed: {e}')

        def save_debug(self, img, raw, dets, model, dt):
            try:
                ddir = self._ddir
                vis = img.copy()
                h, w = vis.shape[:2]
                for d in dets:
                    x0, y0, x1, y1 = (int(c) for c in box_to_pixels(d['box_2d'], w, h))
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
                    cv2.putText(vis, f"{d['label']} {d['conf']:.2f}", (x0, max(12, y0 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imwrite(os.path.join(ddir, 'last.jpg'), img)
                cv2.imwrite(os.path.join(ddir, 'last_boxes.jpg'), vis)
                with open(os.path.join(ddir, 'last_response.json'), 'w') as f:
                    json.dump({'model': model, 'latency_s': round(dt, 3), 'raw': raw, 'detections': dets}, f,
                              indent=1)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'debug save failed: {e}')

    rclpy.init()
    node = VlmDetector()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
