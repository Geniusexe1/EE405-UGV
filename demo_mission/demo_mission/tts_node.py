#!/usr/bin/env python3
"""TTS node (owner: Member C): /tts/say -> piper (local, en_US-lessac-medium) -> speaker.

Interfaces (frozen, see NODE_MAP.md):
  sub  /tts/say   std_msgs/String  text to speak (QUEUED: utterances never overlap)
  pub  /tts/done  std_msgs/Bool    True after EACH utterance finished playing (or was skipped/dropped)

One persistent `piper --json-input` process keeps the voice loaded (saves ~0.5 s per utterance);
synthesis is ~0.16x real time on the Orin CPU. Each wav is played with paplay (PulseAudio default
sink, so a USB speaker plugged in later works once it is the default sink) or aplay -D <device>.
If piper or the player fails, the node keeps running: it logs a warning, waits the (estimated)
speaking time and still publishes /tts/done, so mission_manager never hangs on TTS.

Params:
  piper_bin    ~/third_party_ros2/piper_tts/piper/piper
  voice        ~/third_party_ros2/piper_tts/voices/en_US-lessac-medium.onnx
  speed        1.0      (>1 = faster; piper length_scale = 1/speed)
  player       auto     auto | paplay | aplay | none   (auto = paplay if a pulse server answers, else aplay)
  device       ''       paplay sink name / aplay ALSA device ('' = default)
  volume       1.0      paplay only (0..1.5)
  max_queue    20       oldest pending message is dropped beyond this
  http_port    8766     serve the speech to a remote PC (0 = off), bind http_host 0.0.0.0:
                          GET /tts/latest?after=N&wait=S  -> the OLDEST kept utterance with seq > N (last 10 kept; long-poll
                          up to S s, else 204). Headers X-TTS-Seq, X-TTS-Text (url-quoted). Used by
                          scripts/pc_mic_client.py --play-tts (the robot itself has no audible speaker).

Run (without colcon build):
  PYTHONPATH=~/ros2_ws/src/demo_mission:$PYTHONPATH python3 ~/ros2_ws/src/demo_mission/demo_mission/tts_node.py
  ros2 topic pub --once /tts/say std_msgs/String "{data: 'Exploring zone one.'}"
"""
import collections
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave

PIPER_DIR = os.path.expanduser('~/third_party_ros2/piper_tts')


def estimate_duration(text, speed=1.0):
    """Rough speaking time (lessac-medium: ~2.7 words/s + 0.3 s per sentence)."""
    words = len(re.findall(r'\w+', text))
    sentences = max(1, len(re.findall(r'[.!?]+', text)))
    return (words / 2.7 + 0.3 * sentences) / max(speed, 0.1)


def wav_duration(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / float(w.getframerate())


class Piper:
    """Persistent piper process: one JSON line in -> one finished wav path out."""

    def __init__(self, exe, voice, speed=1.0):
        self.exe, self.voice, self.speed = exe, voice, speed
        self.dir = tempfile.mkdtemp(prefix='tts_')
        self.proc = None
        self.n = 0

    def start(self):
        for f in (self.exe, self.voice, self.voice + '.json'):
            if not os.path.exists(f):
                raise FileNotFoundError(f)
        cmd = [self.exe, '-m', self.voice, '--json-input', '--output_dir', self.dir,
               '--length_scale', f'{1.0 / max(self.speed, 0.1):.3f}', '-q']
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                     cwd=os.path.dirname(self.exe), start_new_session=True)

    def synth(self, text, timeout=30.0):
        """Returns the path of a wav file (caller deletes it)."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.n += 1
        out = os.path.join(self.dir, f'u{self.n}.wav')
        self.proc.stdin.write(json.dumps({'text': text, 'output_file': out}) + '\n')
        self.proc.stdin.flush()
        result = {}  # piper prints the path once the file is written
        t = threading.Thread(target=lambda: result.setdefault('line', self.proc.stdout.readline()),
                             daemon=True)
        t.start()
        t.join(timeout)
        line = result.get('line', '')
        if not line:
            self.close()  # hung or died: restart on the next call
            raise RuntimeError('piper produced no output')
        path = line.strip()
        if not os.path.exists(path):
            raise RuntimeError(f'piper output missing: {path}')
        return path

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=2)
        self.proc = None


def pulse_ok():
    if not shutil.which('pactl'):
        return False
    try:
        return subprocess.run(['pactl', 'info'], capture_output=True, timeout=3).returncode == 0
    except Exception:
        return False


def make_http_server(host, port, node):
    """GET /tts/latest?after=N&wait=S: oldest kept WAV with seq > N (long-poll), else 204.
    after=-1 (default) = just the newest one."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, quote, urlparse

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            url = urlparse(self.path)
            if url.path != '/tts/latest':
                self.send_response(404)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            q = parse_qs(url.query)
            try:
                after = int(q.get('after', ['-1'])[0])
                wait = min(30.0, max(0.0, float(q.get('wait', ['0'])[0])))
            except ValueError:
                after, wait = -1, 0.0
            with node.latest_cv:
                node.latest_cv.wait_for(lambda: node.seq > after or node.stop, timeout=wait)
                items = [h for h in node.history if h[0] > after]
                if after < 0:
                    items = items[-1:]
                cur = node.seq
            if not items:
                self.send_response(204)
                self.send_header('X-TTS-Seq', str(cur))
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            seq, data, text = items[0]
            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('X-TTS-Seq', str(seq))
            self.send_header('X-TTS-Text', quote(text))
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Bool, String

    class TtsNode(Node):
        def __init__(self):
            super().__init__('tts_node')
            p = self.declare_parameter
            piper_bin = os.path.expanduser(p('piper_bin', os.path.join(PIPER_DIR, 'piper', 'piper')).value)
            voice = os.path.expanduser(p('voice', os.path.join(PIPER_DIR, 'voices',
                                                               'en_US-lessac-medium.onnx')).value)
            self.speed = float(p('speed', 1.0).value)
            p('persona', 'plain')    # plain | yo | jamaican | pirate | sassy (live: ros2 param set /tts_node persona yo)
            player = p('player', 'auto').value
            self.device = p('device', '').value
            self.volume = float(p('volume', 1.0).value)
            self.q = queue.Queue(maxsize=int(p('max_queue', 20).value))
            self.player = ('paplay' if pulse_ok() else 'aplay') if player == 'auto' else player
            self.warned_player = False

            self.piper = Piper(piper_bin, voice, self.speed)
            try:
                self.piper.start()
            except Exception as e:
                self.piper = None
                self.get_logger().warn(f'piper unavailable ({e}): only logging text + waiting est. time')

            self.done_pub = self.create_publisher(Bool, '/tts/done', 10)
            self.create_subscription(String, '/tts/say', self.say_cb, 10)
            self.stop = False
            self.seq = 0
            self.history = collections.deque(maxlen=10)  # (seq, wav bytes, text) for remote playback
            self.latest_cv = threading.Condition()
            threading.Thread(target=self._worker, daemon=True).start()
            port = int(p('http_port', 8766).value)
            self.httpd = None
            if port:
                self.httpd = make_http_server(p('http_host', '0.0.0.0').value, port, self)
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
                self.get_logger().info(f'HTTP: GET :{port}/tts/latest (remote playback)')
            self.get_logger().info(f'tts_node ready: voice={os.path.basename(voice)} speed={self.speed} '
                                   f'player={self.player} device={self.device or "default"}')

        def say_cb(self, msg):
            text = msg.data.strip()
            if not text:
                self.done_pub.publish(Bool(data=True))
                return
            try:                       # persona: the sentence is reworded, the voice stays (see tts_persona.py)
                from demo_mission.tts_persona import style
                self._said = getattr(self, '_said', 0) + 1
                text = style(text, str(self.get_parameter('persona').value), self._said) or text
            except Exception as e:  # noqa: BLE001  a joke must never silence the robot
                self.get_logger().warn(f'persona: {e}', throttle_duration_sec=30.0)
            try:
                self.q.put_nowait(text)
            except queue.Full:
                dropped = self.q.get_nowait()
                self.get_logger().warn(f'tts queue full, dropped: "{dropped}"')
                self.done_pub.publish(Bool(data=True))  # keep say/done counts matched
                self.q.put_nowait(text)

        def play(self, path):
            if self.player == 'none':
                return False
            if self.player == 'paplay':
                cmd = ['paplay', f'--volume={int(65536 * self.volume)}']
                if self.device:
                    cmd.append(f'--device={self.device}')
            else:
                cmd = ['aplay', '-q'] + (['-D', self.device] if self.device else [])
            cmd.append(path)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=wav_duration(path) + 10)
                if r.returncode == 0:
                    return True
                err = r.stderr.strip()[-200:]
            except Exception as e:
                err = str(e)
            if not self.warned_player:
                self.get_logger().warn(f'{self.player} failed ({err}); continuing without sound')
                self.warned_player = True
            return False

        def speak(self, text):
            t0 = time.monotonic()
            path = None
            if self.piper:
                try:
                    path = self.piper.synth(text)
                except Exception as e:
                    self.get_logger().warn(f'piper failed: {e}')
            t_syn = time.monotonic() - t0
            if path:
                dur = wav_duration(path)
                self.get_logger().info(f'SAY ({t_syn:.2f}s synth, {dur:.1f}s audio): {text}')
                with open(path, 'rb') as f:
                    data = f.read()
                with self.latest_cv:
                    self.seq += 1
                    self.history.append((self.seq, data, text))
                    self.latest_cv.notify_all()
                t1 = time.monotonic()
                ok = self.play(path)
                os.unlink(path)
                if not ok:  # no audio device: wait as if we had spoken (keeps timing realistic)
                    time.sleep(max(0.0, dur - (time.monotonic() - t1)))
            else:
                dur = estimate_duration(text, self.speed)
                self.get_logger().info(f'SAY (no tts, ~{dur:.1f}s): {text}')
                time.sleep(dur)

        def _worker(self):
            while not self.stop:
                try:
                    text = self.q.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    self.speak(text)
                except Exception as e:
                    self.get_logger().error(f'tts error: {e}')
                self.done_pub.publish(Bool(data=True))

        def shutdown(self):
            self.stop = True
            if self.httpd:
                self.httpd.shutdown()
            if self.piper:
                self.piper.close()

    rclpy.init()
    node = TtsNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
