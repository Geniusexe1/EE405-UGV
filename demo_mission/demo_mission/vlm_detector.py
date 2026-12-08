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
Debug: last image + raw response + overlay saved in debug_dir (default /tmp/vlm_debug, NOT the repo).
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
def gemini_detect(jpeg_bytes, model, api_key, prompt=PROMPT, timeout=20.0, thinking=None):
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
    return parse_detections(text), text, dt


def parse_detections(text):
    """Gemini text -> list of {"label","name","box_2d","confidence"} (bad entries dropped)."""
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
        if label not in ('picture', 'hole', 'button') or not isinstance(box, list) or len(box) != 4:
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


def to_label(det):
    return f"pic_{det['name']}" if det['label'] == 'picture' else det['label']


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
            p('fallback_models', ['gemini-3.5-flash', 'gemini-3.1-flash-lite'])
            p('thinking', 'minimal')          # thinkingLevel for 3.x; dropped automatically if rejected
            p('timeout_s', 10.0)              # per Gemini request
            p('target_frame', 'map')
            p('tf_timeout_s', 1.0)
            p('min_conf', 0.5)
            p('frame_timeout_s', 3.0)         # wait this long for a fresh rgb+depth pair
            p('jpeg_quality', 90)
            p('debug_dir', '/tmp/vlm_debug')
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
            self.api_key = os.environ.get('API_KEY', '')
            if not self.api_key:
                self.get_logger().error('env API_KEY not set -> /vlm/detect will fail')
            os.makedirs(self.g('debug_dir'), exist_ok=True)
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

        def ask(self, jpeg):
            err = None
            for m in self.models():
                for thinking in ([self.g('thinking')] if self.g('thinking') else []) + [None]:
                    try:
                        dets, raw, dt = gemini_detect(jpeg, m, self.api_key, timeout=self.g('timeout_s'),
                                                      thinking=thinking)
                        return dets, raw, dt, m
                    except RuntimeError as e:
                        err = f'{m}: {e}'
                        self.get_logger().warn(f'gemini failed: {err}')
                        if 'HTTP 400' not in str(e) or thinking is None:  # 400 -> retry w/o thinkingConfig
                            break
            raise RuntimeError(err)

        def detect_cb(self, req, res):
            t_req = time.time()
            zone = req.data.strip()
            try:
                dets = self.detect(zone, t_req)
                res.success, res.message = True, dumps(dets)
            except Exception as e:  # noqa: BLE001 - always answer the service
                self.get_logger().error(f'/vlm/detect failed: {e}')
                res.success, res.message = False, f'error: {e}'
            return res

        def detect(self, zone, t_req):
            if not self.api_key:
                raise RuntimeError('API_KEY not set')
            rgb, depth = self.grab()
            if rgb is None:
                raise RuntimeError(f"no image on {self.g('rgb_topic')}")
            t_img = time.time()
            img = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            h, w = img.shape[:2]
            _, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, int(self.g('jpeg_quality'))])
            raw_dets, raw, dt, model = self.ask(jpg.tobytes())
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

        def save_debug(self, img, raw, dets, model, dt):
            try:
                ddir = self.g('debug_dir')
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
