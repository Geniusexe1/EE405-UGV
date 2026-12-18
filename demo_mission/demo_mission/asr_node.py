#!/usr/bin/env python3
"""ASR node (owner: Member C): microphone -> whisper.cpp (local) -> /mission/command.

Interfaces (see NODE_MAP.md):
  pub  /mission/command  std_msgs/String  transcript of a command (frozen interface)
  pub  /asr/text         std_msgs/String  every transcript (raw text), also logged
  pub  /asr/result       std_msgs/String  JSON {"text", "normalized", "backend", "audio_s", "latency_s"}
  srv  /asr/listen       std_srvs/Trigger record ONE utterance (VAD), transcribe, publish; message = text
  sub  /tts/say, /tts/done                 mic is muted while the robot itself is speaking
  HTTP (param http_port, default 8765, 0 = off; binds http_host 0.0.0.0) for a mic on another PC:
    POST /transcribe   body = a WAV file (raw body, or multipart field 'file'); any rate / channels /
                       16-bit, 24-bit, 32-bit or float (resampled to 16 kHz mono). Query ?publish=0 = only
                       transcribe. Same pipeline + topics as a local utterance. Returns JSON
                       {"text", "normalized", "backend", "audio_s", "latency_s", "published", "error"?}
    GET  /health       {"ok": true, "backend": ...}
    Client: scripts/pc_mic_client.py (sounddevice + numpy + requests; Windows/macOS/Linux, no ROS).

Backends (param `backend`):
  whisper_server (default) - whisper.cpp `whisper-server` child process, model stays loaded (GPU)
  whisper_cli              - runs `whisper-cli` per utterance (reloads the model every time; slow)
  gemini                   - Gemini Flash audio transcription (online; key from env API_KEY)
`gemini_fallback:=true` re-tries with Gemini when the local result is empty / has no domain word.

Local audio comes from `arecord` (ALSA). `audio_device:=auto` picks the first USB / mic-array capture
card from `arecord -l` (iFlytek / WonderEcho / any USB mic); if there is none the local mic is disabled
(the robot has no mic: use the HTTP path) and /asr/listen fails with "no local mic". `default` forces
PulseAudio's default source.

Run (without colcon build):
  PYTHONPATH=~/ros2_ws/src/demo_mission:$PYTHONPATH python3 ~/ros2_ws/src/demo_mission/demo_mission/asr_node.py
  ros2 service call /asr/listen std_srvs/srv/Trigger {}
  ... --ros-args -p continuous:=true      # always listening, VAD-segmented
"""
import base64
import io
import json
import os
import queue
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import wave

import numpy as np

WHISPER_DIR = os.path.expanduser('~/third_party_ros2/whisper.cpp')
SR = 16000
FRAME = 480  # 30 ms @ 16 kHz

COLORS = ['red', 'green', 'blue']
# The 9 arena pictures (Zone_Figures.pdf, 2026-12-08). The first 9 go into the whisper prompt, so these
# MUST be the real ones: the old list had elephant/giraffe/lion and no apple/bicycle/airplane/zebra.
DEFAULT_PICTURES = ['horse', 'apple', 'cat', 'bicycle', 'cow', 'bird', 'zebra', 'dog', 'airplane']
DOMAIN_WORDS = set(COLORS + ['cube', 'cubes', 'block', 'stack', 'place', 'put', 'pick', 'next', 'hole',
                             'button', 'press', 'push', 'zone', 'go', 'move', 'on', 'top'])

HALLUCINATIONS = {'', 'you', 'thank you', 'thanks for watching', 'thank you for watching', 'bye',
                  'the end', 'so', 'okay', 'oh'}


def build_prompt(pictures):
    # Whisper "initial prompt": a plausible previous sentence biases spelling/vocabulary.
    return ('Robot commands: stack blue on red, place the green cube next to the '
            + ', '.join(pictures[:9]) + '. Put the red cube in the hole. Press the button. '
            'Go to zone one, zone two, zone three. Pick the blue cube. Swap the red cube with the blue cube. '
            'Swap the cube at the cat with the green cube.')


# ----------------------------------------------------------------------------- text utilities
NUM = {'one': '1', 'won': '1', 'two': '2', 'to': '2', 'too': '2', 'three': '3', 'tree': '3',
       'free': '3', 'first': '1', 'second': '2', 'third': '3', '1': '1', '2': '2', '3': '3'}
FIXES = [  # common whisper confusions in this domain
    # 2026-12-18: "Swap the cube at the airplane with the red cube" came out as "Walk the cube ... with the red cube".
    # A clause that starts with one of these and goes on "... cube ... with/and ..." is a swap.
    (r'(^|[,.;]\s*|\b(?:then|and then)\s+)(?:walk|swab|swamp|swipe|swat|swop|slap|stop|what|swapped|swaps)\b'
     r'(?=[^,.;]*\b(?:cube|red|green|blue)\b[^,.;]*\b(?:with|and)\b[^,.;]*\b(?:cube|red|green|blue)\b)', r'\1swap'),
    (r'\b(read|rad|rid)\b(?=\s+(cube|block|one)\b)', 'red'),
    (r'\bblew\b', 'blue'), (r'\bgrey?n\b', 'green'),
    (r'\bq(?:ue)?be?s?\b|\bcubic\b|\bkube\b|\bcoob\b', 'cube'),
    (r'\b(red|green|blue)\s+(?:queues?|cues?|cubed|cub|tube)\b', r'\1 cube'),   # only right after a colour
    (r'\b(stuck|sack|snack|stag)\b', 'stack'), (r'\bwhole\b', 'hole'),
    (r'\bzones\b', 'zone'),
    (r'\bzebr[oe]s?\b|\bzeebra\b', 'zebra'), (r'\baero ?plane\b|\bair plane\b', 'airplane'),
]


def fix_words(text):
    """Apply FIXES (case-insensitive) but keep the sentence as is: 'Sack blue on red' -> 'stack blue on red'.
    This is what goes to /mission/command (unless publish_normalized).
    Zone numbers become digits ('zone three' / 'zone number two' / 'zone to' -> 'zone 3' / 'zone 2'):
    whisper writes them as words and the planner's command parser only reads digits (selftest 12-10:
    'bring the red cube to zone three' was not understood)."""
    for pat, rep in FIXES:
        text = re.sub(pat, rep, text, flags=re.I)
    text = re.sub(r'\b(zone)[\s_-]*(?:number\s+)?(one|won|two|too|to|three|tree|free|first|second|third)\b'
                  r'(?!\s+(?:the|a|an)\b)',
                  lambda m: f'{m.group(1)} {NUM[m.group(2).lower()]}', text, flags=re.I)
    return text


def clean_transcript(text):
    """Strip whisper artefacts ([BLANK_AUDIO], (music), leading '-') and whitespace."""
    t = re.sub(r'\[[^\]]*\]|\([^)]*\)|\*[^*]*\*', ' ', text or '')
    t = re.sub(r'\s+', ' ', t).strip().lstrip('-').strip()
    return t


def normalize(text):
    """'Stack Blue on Red, then go to zone two.' -> 'stack blue on red, then go to zone_2.'"""
    t = text.lower()
    for pat, rep in FIXES:
        t = re.sub(pat, rep, t)
    t = re.sub(r'\bzone\s*(?:number\s*)?(\w+)', lambda m: 'zone_' + NUM[m.group(1)]
               if m.group(1) in NUM else m.group(0), t)
    t = re.sub(r'\bnext to\b', 'next_to', t)
    return re.sub(r'\s+', ' ', t).strip()


def has_domain_word(text, pictures=()):
    words = set(re.findall(r'[a-z]+', text.lower()))
    return bool(words & (DOMAIN_WORDS | set(pictures)))


def is_hallucination(text):
    return re.sub(r'[^a-z ]', '', text.lower()).strip() in HALLUCINATIONS


def pcm_to_wav_bytes(pcm, sr=SR):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def read_wav(path):
    """Any wav -> int16 mono 16 kHz numpy (uses sox for resampling if needed)."""
    with wave.open(path, 'rb') as w:
        ok = w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        if ok:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    out = subprocess.run(['sox', path, '-t', 'raw', '-r', str(SR), '-c', '1', '-b', '16', '-e', 'signed',
                          '-'], check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.int16)


def wav_bytes_to_pcm(data):
    """WAV file bytes (any rate/channels/format) -> int16 mono 16 kHz numpy. Raises ValueError."""
    if len(data) < 44 or data[:4] not in (b'RIFF', b'RF64') or data[8:12] != b'WAVE':
        raise ValueError('not a WAV file')
    try:
        with wave.open(io.BytesIO(data), 'rb') as w:
            if w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2:
                return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    except (wave.Error, EOFError):
        pass  # e.g. float / extensible format: let sox handle it
    r = subprocess.run(['sox', '-t', 'wav', '-', '-t', 'raw', '-r', str(SR), '-c', '1', '-b', '16',
                        '-e', 'signed', '-'], input=data, capture_output=True, timeout=30)
    if r.returncode != 0:
        raise ValueError('cannot decode WAV: ' + r.stderr.decode(errors='ignore').strip()[-200:])
    return np.frombuffer(r.stdout[:len(r.stdout) // 2 * 2], dtype=np.int16)


# ----------------------------------------------------------------------------- audio input
def find_capture_device(fallback='default'):
    """First non-Jetson capture card from `arecord -l` (USB mic / mic array), else `fallback`."""
    try:
        out = subprocess.run(['arecord', '-l'], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return fallback
    for m in re.finditer(r'^card (\d+): (\S+) \[([^\]]*)\], device (\d+):', out, re.M):
        card, cid, name, dev = m.groups()
        if cid in ('APE', 'HDA') or 'tegra' in name.lower():
            continue
        return f'plughw:CARD={cid},DEV={dev}'
    return fallback


class Mic:
    """`arecord` subprocess -> queue of 30 ms int16 frames (16 kHz mono via ALSA plug / pulse)."""

    def __init__(self, device='default', gain=1.0):
        self.device, self.gain = device, gain
        self.proc = None
        self.q = queue.Queue(maxsize=2000)
        self.thread = None

    def start(self):
        if self.proc:
            return
        cmd = ['arecord', '-q', '-D', self.device, '-f', 'S16_LE', '-r', str(SR), '-c', '1', '-t', 'raw']
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.thread = threading.Thread(target=self._reader, args=(self.proc,), daemon=True)
        self.thread.start()

    def _reader(self, proc):
        nbytes = FRAME * 2
        while True:
            data = proc.stdout.read(nbytes)
            if not data or len(data) < nbytes:
                break
            f = np.frombuffer(data, dtype=np.int16)
            if self.gain != 1.0:
                f = np.clip(f.astype(np.float32) * self.gain, -32768, 32767).astype(np.int16)
            try:
                self.q.put_nowait(f)
            except queue.Full:  # nobody is listening: drop the oldest frame, keep the newest
                try:
                    self.q.get_nowait()
                    self.q.put_nowait(f)
                except (queue.Empty, queue.Full):
                    pass

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            err = self.proc.stderr.read().decode(errors='ignore').strip() if self.proc.stderr else ''
            self.proc = None
            return err
        return ''

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def flush(self):
        while not self.q.empty():
            self.q.get_nowait()

    def get(self, timeout=1.0):
        return self.q.get(timeout=timeout)


def rms_db(frame):
    x = frame.astype(np.float32)
    return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-3) - 90.3  # dBFS


def speech_seconds(pcm, margin_db=5.0, min_db=-55.0):
    """Seconds of 30 ms frames louder than max(noise floor + margin, min_db). The floor is the 10th
    percentile frame level. Used to skip silent clips: whisper hallucinates its prompt on silence."""
    n = len(pcm) // FRAME
    if n == 0:
        return 0.0
    db = np.array([rms_db(pcm[i * FRAME:(i + 1) * FRAME]) for i in range(n)])
    floor = np.percentile(db, 10)
    return float(np.sum(db > max(floor + margin_db, min_db))) * FRAME / SR


class EnergyVAD:
    """Adaptive energy VAD: speech = frame > noise_floor + margin_db (and > min_db)."""

    def __init__(self, margin_db=12.0, min_db=-50.0, start_frames=4, end_silence_s=0.8,
                 preroll_s=0.3, max_utt_s=12.0, min_utt_s=0.4):
        self.margin_db, self.min_db = margin_db, min_db
        self.start_frames = start_frames
        self.end_frames = int(end_silence_s * SR / FRAME)
        self.pre = int(preroll_s * SR / FRAME)
        self.max_frames = int(max_utt_s * SR / FRAME)
        self.min_frames = int(min_utt_s * SR / FRAME)
        self.noise = -60.0

    def is_speech(self, db):
        return db > max(self.noise + self.margin_db, self.min_db)

    def update_noise(self, db):
        # Track floor: falls fast, rises slowly (so speech doesn't raise it much).
        a = 0.2 if db < self.noise else 0.01
        self.noise = (1 - a) * self.noise + a * db

    def record_utterance(self, get_frame, start_timeout_s=8.0, should_stop=lambda: False):
        """Blocks until one utterance is captured. Returns int16 array or None on timeout."""
        ring, utt = [], []
        run, silence, in_speech = 0, 0, False
        t0 = time.monotonic()
        while not should_stop():
            try:
                f = get_frame()
            except queue.Empty:
                if not in_speech and start_timeout_s and time.monotonic() - t0 > start_timeout_s:
                    return None
                continue
            db = rms_db(f)
            if not in_speech:
                ring.append(f)
                ring = ring[-(self.pre + self.start_frames):]
                if self.is_speech(db):
                    run += 1
                    if run >= self.start_frames:
                        in_speech, utt, silence = True, list(ring), 0
                else:
                    run = 0
                    self.update_noise(db)
                if not in_speech and start_timeout_s and time.monotonic() - t0 > start_timeout_s:
                    return None
            else:
                utt.append(f)
                silence = 0 if self.is_speech(db) else silence + 1
                if silence >= self.end_frames or len(utt) >= self.max_frames:
                    if len(utt) - silence < self.min_frames:  # too short: a click/bump, keep waiting
                        in_speech, run, ring = False, 0, []
                        continue
                    return np.concatenate(utt)
        return None


# ----------------------------------------------------------------------------- transcribers
class WhisperServer:
    """Keeps whisper.cpp `whisper-server` running as a child; POST wav -> text."""

    def __init__(self, model_path, whisper_dir=WHISPER_DIR, port=8178, threads=4, use_gpu=True,
                 prompt='', log=print):
        self.url = f'http://127.0.0.1:{port}/inference'
        self.prompt, self.log = prompt, log
        exe = os.path.join(whisper_dir, 'build', 'bin', 'whisper-server')
        if not os.path.exists(exe):
            raise FileNotFoundError(exe)
        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)
        if self._port_open(port):
            log(f'whisper-server already listening on :{port}, reusing it')
            self.proc = None
        else:
            cmd = [exe, '-m', model_path, '--host', '127.0.0.1', '--port', str(port), '-t', str(threads),
                   '-l', 'en', '-nt', '-bs', '5', '-bo', '5']
            if not use_gpu:
                cmd.append('-ng')
            env = dict(os.environ)
            env['LD_LIBRARY_PATH'] = os.path.join(whisper_dir, 'build', 'src') + ':' + os.path.join(
                whisper_dir, 'build', 'ggml', 'src') + ':' + env.get('LD_LIBRARY_PATH', '')
            self.logf = tempfile.NamedTemporaryFile(prefix='whisper_server_', suffix='.log', delete=False)
            self.proc = subprocess.Popen(cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=env,
                                         start_new_session=True)
            t0 = time.time()
            while not self._port_open(port):
                if self.proc.poll() is not None:
                    raise RuntimeError(f'whisper-server exited, see {self.logf.name}')
                if time.time() - t0 > 60:
                    raise RuntimeError('whisper-server did not start in 60 s')
                time.sleep(0.2)
            log(f'whisper-server pid {self.proc.pid} up in {time.time() - t0:.1f}s (log {self.logf.name})')
            self.warmup()

    @staticmethod
    def _port_open(port):
        with socket.socket() as s:
            s.settimeout(0.2)
            return s.connect_ex(('127.0.0.1', port)) == 0

    def warmup(self):
        self.transcribe(np.zeros(SR, dtype=np.int16))

    def transcribe(self, pcm):
        import requests
        files = {'file': ('a.wav', pcm_to_wav_bytes(pcm), 'audio/wav')}
        data = {'response_format': 'json', 'temperature': '0.0', 'temperature_inc': '0.2',
                'language': 'en', 'no_timestamps': 'true', 'prompt': self.prompt}
        r = requests.post(self.url, files=files, data=data, timeout=60)
        r.raise_for_status()
        return r.json().get('text', '')

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class WhisperCli:
    """Runs `whisper-cli` once per utterance (no server; reloads the model each call)."""

    def __init__(self, model_path, whisper_dir=WHISPER_DIR, threads=4, use_gpu=True, prompt='', **_):
        self.exe = os.path.join(whisper_dir, 'build', 'bin', 'whisper-cli')
        self.model, self.threads, self.use_gpu, self.prompt = model_path, threads, use_gpu, prompt

    def transcribe(self, pcm):
        with tempfile.NamedTemporaryFile(suffix='.wav') as f:
            f.write(pcm_to_wav_bytes(pcm))
            f.flush()
            cmd = [self.exe, '-m', self.model, '-f', f.name, '-t', str(self.threads), '-l', 'en', '-nt',
                   '-np', '-bs', '5', '-bo', '5', '--prompt', self.prompt]
            if not self.use_gpu:
                cmd.append('-ng')
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return out.stdout.strip()

    def close(self):
        pass


class GeminiTranscriber:
    """Gemini Flash audio -> text (REST). Key from env API_KEY (never logged)."""

    def __init__(self, model='gemini-flash-lite-latest', pictures=(), **_):
        self.model = model
        self.key = os.environ.get('API_KEY', '')
        if not self.key:
            raise RuntimeError('env API_KEY not set')
        self.instr = ('Transcribe this spoken English robot command verbatim. Output only the transcript, '
                      'no quotes. Vocabulary: red, green, blue cube; stack; place; put; next to; hole; '
                      'button; press; zone one/two/three; pictures such as ' + ', '.join(pictures) + '.')

    def transcribe(self, pcm):
        import requests
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent'
        body = {'contents': [{'parts': [
            {'text': self.instr},
            {'inline_data': {'mime_type': 'audio/wav',
                             'data': base64.b64encode(pcm_to_wav_bytes(pcm)).decode()}}]}],
            'generationConfig': {'temperature': 0.0}}
        r = requests.post(url, json=body, headers={'x-goog-api-key': self.key}, timeout=30)
        r.raise_for_status()
        parts = r.json()['candidates'][0]['content']['parts']
        return ' '.join(p.get('text', '') for p in parts).strip().strip('"')

    def close(self):
        pass


def make_transcriber(backend, model='base.en', whisper_dir=WHISPER_DIR, threads=4, use_gpu=True,
                     port=8178, pictures=DEFAULT_PICTURES, gemini_model='gemini-flash-lite-latest', log=print):
    prompt = build_prompt(list(pictures))
    model_path = model if model.endswith('.bin') else os.path.join(whisper_dir, 'models', f'ggml-{model}.bin')
    if backend == 'whisper_server':
        return WhisperServer(model_path, whisper_dir, port, threads, use_gpu, prompt, log)
    if backend == 'whisper_cli':
        return WhisperCli(model_path, whisper_dir, threads, use_gpu, prompt)
    if backend == 'gemini':
        return GeminiTranscriber(gemini_model, pictures)
    raise ValueError(f'unknown backend {backend}')


# ----------------------------------------------------------------------------- HTTP (remote mic)
MAX_UPLOAD = 20 * 1024 * 1024  # bytes (~10 min of 16 kHz mono)
MIN_AUDIO_S = 0.3


def extract_upload(body, content_type):
    """Raw WAV body, or the first file part of a multipart/form-data body (curl -F file=@a.wav)."""
    if content_type.startswith('multipart/'):
        from email.parser import BytesParser
        from email.policy import HTTP
        msg = BytesParser(policy=HTTP).parsebytes(
            b'Content-Type: ' + content_type.encode() + b'\r\n\r\n' + body)
        for part in msg.iter_parts():
            data = part.get_payload(decode=True)
            if data:
                return data
        return b''
    return body


def make_http_server(host, port, node):
    """ThreadingHTTPServer: POST /transcribe (WAV) -> node.process(); GET /health."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):  # quiet: the node logs each transcript itself
            pass

        def reply(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if urlparse(self.path).path == '/health':
                self.reply(200, {'ok': True, 'backend': node.backend})
            else:
                self.reply(404, {'error': 'use POST /transcribe or GET /health'})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != '/transcribe':
                return self.reply(404, {'error': 'use POST /transcribe'})
            n = int(self.headers.get('Content-Length') or 0)
            if n <= 0:
                return self.reply(400, {'error': 'empty body: send a WAV file'})
            if n > MAX_UPLOAD:
                return self.reply(413, {'error': f'upload > {MAX_UPLOAD} bytes'})
            body = self.rfile.read(n)
            try:
                pcm = wav_bytes_to_pcm(extract_upload(body, self.headers.get('Content-Type', '')))
            except Exception as e:
                return self.reply(400, {'error': str(e)})
            if len(pcm) < MIN_AUDIO_S * SR:
                return self.reply(422, {'error': f'audio too short ({len(pcm) / SR:.2f}s)', 'text': ''})
            publish = parse_qs(url.query).get('publish', ['1'])[0] not in ('0', 'false', 'no')
            info = {}
            try:
                node.process(pcm, publish=publish, source=f'http {self.client_address[0]}', info=info)
            except Exception as e:
                return self.reply(500, {'error': f'{type(e).__name__}: {e}'})
            self.reply(200, info)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv


# ----------------------------------------------------------------------------- ROS node
def main():
    import rclpy
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger

    class AsrNode(Node):
        def __init__(self):
            super().__init__('asr_node')
            p = self.declare_parameter
            self.backend = p('backend', 'whisper_server').value     # whisper_server|whisper_cli|gemini
            model = p('model', 'base.en').value                    # base.en | tiny.en | /path/to.bin
            whisper_dir = os.path.expanduser(p('whisper_dir', WHISPER_DIR).value)
            threads = p('threads', 4).value
            use_gpu = p('use_gpu', True).value
            port = p('server_port', 8178).value
            self.gemini_fallback = p('gemini_fallback', False).value
            gemini_model = p('gemini_model', 'gemini-flash-lite-latest').value
            self.pictures = list(p('picture_names', DEFAULT_PICTURES).value)
            dev = p('audio_device', 'auto').value                  # auto | default | plughw:CARD=X,DEV=0
            gain = float(p('gain', 1.0).value)
            self.continuous = p('continuous', False).value
            # keep arecord running between /asr/listen calls (opening the device takes ~0.5-1 s, which
            # would cut the first words); false = release the mic after each request
            self.keep_mic_open = p('keep_mic_open', True).value
            self.listen_timeout = float(p('listen_timeout', 8.0).value)   # s to wait for speech start
            self.require_keyword = p('require_keyword', True).value  # only publish commands w/ domain words
            self.wake_word = p('wake_word', '').value.lower()        # e.g. 'robot'; '' = none
            self.publish_normalized = p('publish_normalized', False).value
            self.save_dir = os.path.expanduser(p('save_audio_dir', '').value)  # '' = don't save
            self.vad = EnergyVAD(margin_db=p('vad_margin_db', 12.0).value,
                                 min_db=p('vad_min_db', -50.0).value,
                                 end_silence_s=p('vad_end_silence', 0.8).value,
                                 max_utt_s=p('max_utterance', 12.0).value)

            self.min_speech_s = float(p('min_speech_s', 0.25).value)  # quieter clips are not transcribed
            http_port = int(p('http_port', 8765).value)             # remote mic (PC client); 0 = off
            http_host = p('http_host', '0.0.0.0').value

            self.device = find_capture_device(fallback=None) if dev == 'auto' else dev
            self.mic = Mic(self.device, gain) if self.device else None
            if self.mic and (self.keep_mic_open or self.continuous):
                self.mic.start()
            self.get_logger().info(f'local audio device: {self.device or "NONE (no USB mic found)"}')
            try:
                self.engine = make_transcriber(self.backend, model, whisper_dir, threads, use_gpu, port,
                                               self.pictures, gemini_model, log=self.get_logger().info)
            except Exception as e:
                if self.backend == 'gemini':
                    raise
                self.get_logger().error(f'{self.backend} unavailable ({e}); falling back to gemini')
                self.backend = 'gemini'
                self.engine = make_transcriber('gemini', gemini_model=gemini_model, pictures=self.pictures)
            self.engine_lock = threading.Lock()  # one transcription at a time (local mic + HTTP)
            self.gemini = None
            if self.gemini_fallback and self.backend != 'gemini':
                try:
                    self.gemini = GeminiTranscriber(gemini_model, self.pictures)
                except Exception as e:
                    self.get_logger().warn(f'gemini fallback disabled: {e}')

            self.cmd_pub = self.create_publisher(String, '/mission/command', 10)
            self.text_pub = self.create_publisher(String, '/asr/text', 10)
            self.res_pub = self.create_publisher(String, '/asr/result', 10)
            self.lock = threading.Lock()  # one recording at a time
            self.tts_busy_until = 0.0
            cb = ReentrantCallbackGroup()
            self.create_subscription(String, '/tts/say', self._tts_say, 10, callback_group=cb)
            self.create_subscription(Bool, '/tts/done', self._tts_done, 10, callback_group=cb)
            self.create_service(Trigger, '/asr/listen', self.listen_srv,
                                callback_group=MutuallyExclusiveCallbackGroup())
            self.stop = False
            if self.continuous and self.mic:
                threading.Thread(target=self._loop, daemon=True).start()
            self.httpd = None
            if http_port:
                self.httpd = make_http_server(http_host, http_port, self)
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
                self.get_logger().info(f'HTTP: POST http://{http_host}:{http_port}/transcribe (WAV)')
            self.get_logger().info(f'asr_node ready: backend={self.backend} model={model} '
                                   f'continuous={self.continuous}  (call /asr/listen to record one command)')

        # --- robot speaking -> mute mic (avoid transcribing our own TTS)
        def _tts_say(self, _msg):
            self.tts_busy_until = time.monotonic() + 30.0

        def _tts_done(self, _msg):
            self.tts_busy_until = time.monotonic() + 0.4

        def _tts_busy(self):
            return time.monotonic() < self.tts_busy_until

        # --- recording
        def record_one(self, timeout):
            if not self.mic.alive():
                self.mic.stop()
                self.mic.start()
                time.sleep(0.05)
            self.mic.flush()
            pcm = self.vad.record_utterance(lambda: self.mic.get(0.5), start_timeout_s=timeout,
                                            should_stop=lambda: self.stop or self._tts_busy())
            if pcm is None and not self.mic.alive():
                err = self.mic.stop()
                self.get_logger().error(f'arecord on {self.device} died: {err[-300:]}')
            return pcm

        def _keep_clip(self, pcm, source):
            """Every clip that gets transcribed is kept as a WAV in ~/asr_debug (last 40): when a command comes out
            short, LISTEN to it: are the first words in the audio (whisper lost them) or not (the PC started
            recording late)?"""
            try:
                d = os.path.expanduser('~/asr_debug')
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, time.strftime('%m%d_%H%M%S') + '.wav'), 'wb') as f:
                    f.write(pcm_to_wav_bytes(np.asarray(pcm, dtype=np.int16)))
                for old in sorted(os.listdir(d))[:-40]:
                    os.remove(os.path.join(d, old))
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'asr clip not saved: {e}')

        def process(self, pcm, publish=True, source='mic', info=None):
            """Transcribe + publish. `info` (dict) gets backend/latency/normalized/published."""
            info = {} if info is None else info
            t0 = time.monotonic()
            backend = self.backend
            sp = speech_seconds(pcm)
            if sp < self.min_speech_s:
                self.get_logger().info(f'ASR [{source}]: {len(pcm) / SR:.1f}s clip has only {sp:.2f}s of '
                                       'speech-level audio -> ignored (silence)')
                info.update(text='', normalized='', backend='none', audio_s=round(len(pcm) / SR, 2),
                            latency_s=0.0, published=False, error='no speech (too quiet)')
                return ''
            self._keep_clip(pcm, source)
            # Half a second of silence before and after the clip: whisper tends to DROP THE FIRST WORD(S) of audio
            # that starts in the middle of speech (12-12 / 12-17: "Apple to the horse and then ...", "On top of the
            # cube at the bird ..."), and a push-to-talk clip starts exactly like that.
            pad = np.zeros(int(0.5 * SR), dtype=np.int16)
            pcm = np.concatenate([pad, np.asarray(pcm, dtype=np.int16), pad])
            with self.engine_lock:
                try:
                    raw = clean_transcript(self.engine.transcribe(pcm))
                except Exception as e:
                    self.get_logger().error(f'{self.backend} failed: {e}')
                    raw = ''
                if self.gemini and (not raw or is_hallucination(raw)
                                    or not has_domain_word(raw, self.pictures)):
                    try:
                        g = clean_transcript(self.gemini.transcribe(pcm))
                        if g:
                            raw, backend = g, 'gemini'
                    except Exception as e:
                        self.get_logger().warn(f'gemini fallback failed: {type(e).__name__}')
            dt = time.monotonic() - t0
            if is_hallucination(raw):
                raw = ''
            norm = normalize(raw)
            info.update(text=raw, normalized=norm, command=fix_words(raw), backend=backend,
                        audio_s=round(len(pcm) / SR, 2), latency_s=round(dt, 2), published=False)
            self.get_logger().info(f'ASR [{source}, {backend} {len(pcm) / SR:.1f}s audio, {dt:.2f}s]: "{raw}"')
            if self.save_dir:
                os.makedirs(self.save_dir, exist_ok=True)
                with open(os.path.join(self.save_dir, time.strftime('%H%M%S') + '.wav'), 'wb') as f:
                    f.write(pcm_to_wav_bytes(pcm))
            self.text_pub.publish(String(data=raw))
            self.res_pub.publish(String(data=json.dumps({
                'text': raw, 'normalized': norm, 'backend': backend,
                'audio_s': round(len(pcm) / SR, 2), 'latency_s': round(dt, 2)})))
            if publish and raw:
                cmd = norm if self.publish_normalized else fix_words(raw)
                if self.wake_word:
                    if not norm.startswith(self.wake_word):
                        self.get_logger().info('no wake word -> not a command')
                        return raw
                    cmd = re.sub(r'^\W*' + re.escape(self.wake_word) + r'\W*', '', cmd, flags=re.I)
                if self.require_keyword and not has_domain_word(cmd, self.pictures):
                    self.get_logger().info('no domain word -> not published to /mission/command')
                    return raw
                self.cmd_pub.publish(String(data=cmd))
                info['published'] = True
                self.get_logger().info(f'/mission/command <- "{cmd}"')
            return raw

        def listen_srv(self, _req, res):
            if not self.lock.acquire(blocking=False):
                res.success, res.message = False, 'busy (continuous mode or another listen)'
                return res
            if not self.mic:
                self.lock.release()
                res.success, res.message = False, 'no local mic (use the HTTP client)'
                return res
            try:
                self.get_logger().info('listening...')
                pcm = self.record_one(self.listen_timeout)
                if pcm is None:
                    res.success, res.message = False, 'no speech detected'
                else:
                    text = self.process(pcm)
                    res.success, res.message = bool(text), text
            finally:
                if not (self.continuous or self.keep_mic_open):
                    self.mic.stop()  # release the device between requests
                self.lock.release()
            return res

        def _loop(self):
            while rclpy.ok() and not self.stop:
                if self._tts_busy():
                    time.sleep(0.1)
                    continue
                with self.lock:
                    pcm = self.record_one(0)  # 0 = wait forever (until stop / tts)
                if pcm is not None and not self._tts_busy():
                    self.process(pcm)
                elif pcm is None and not self.mic.alive():
                    time.sleep(2.0)  # mic unplugged? retry

        def shutdown(self):
            self.stop = True
            if self.httpd:
                self.httpd.shutdown()
            if self.mic:
                self.mic.stop()
            self.engine.close()

    rclpy.init()
    node = AsrNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
