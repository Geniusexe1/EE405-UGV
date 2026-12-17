#!/usr/bin/env python3
"""Remote microphone for the robot (runs on YOUR PC: Windows / macOS / Linux, no ROS needed).

Records a spoken command, sends it as WAV to the robot's asr_node (POST http://<robot>:8765/transcribe),
which transcribes it (local whisper / Gemini fallback) and publishes it to /mission/command.

Install:  python3 -m pip install sounddevice numpy requests      (Linux may also need: libportaudio2)
Run:
  python3 pc_mic_client.py --robot 10.249.39.111                  # push-to-talk: Enter = start, Enter = stop
  python3 pc_mic_client.py --robot 10.249.39.111 --vad            # hands-free: speak, stops on silence
  python3 pc_mic_client.py --robot 10.249.39.111 --play-tts       # also play the robot's speech on this PC
  python3 pc_mic_client.py --list-devices                         # pick an input with --device <index>
  python3 pc_mic_client.py --robot 10.249.39.111 --wav test.wav   # send a file (test, no mic)
  python3 pc_mic_client.py --robot 10.249.39.111 --check          # connection test only: ASR + robot speech
  --no-publish: only transcribe, don't send to the mission.   Ctrl+C quits.
"""
import argparse
import io
import sys
import threading
import time
import wave

try:
    import numpy as np
    import requests
except ImportError as e:
    sys.exit(f'missing package ({e.name}). Install with:\n  python3 -m pip install sounddevice numpy requests')


def need_sd():
    try:
        import sounddevice as sd
        return sd
    except (ImportError, OSError) as e:
        sys.exit(f'sounddevice unavailable ({e}). Install with:\n  python3 -m pip install sounddevice numpy '
                 'requests\n(Linux: also `sudo apt install libportaudio2`)')


def to_wav(pcm, sr):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


class Recorder:
    """sounddevice InputStream (mono int16 at the device's default rate) -> list of blocks."""

    def __init__(self, device=None):
        self.sd = need_sd()
        info = self.sd.query_devices(device, 'input')
        self.device, self.sr = device, int(info['default_samplerate'])
        self.name = info['name']
        self.blocks, self.active = [], False
        # PRE-ROLL: the microphone is always open and the last 1.0 s is kept, so a clip starts BEFORE the key press.
        # Without it the first word or two were lost whenever the user began to speak as he pressed (12-17).
        import collections
        self.pre = collections.deque(maxlen=max(1, int(1.0 / 0.03)))
        self.stream = self.sd.InputStream(samplerate=self.sr, channels=1, dtype='int16', device=device,
                                          blocksize=int(self.sr * 0.03), callback=self._cb)
        self.stream.start()
        self.cv = threading.Condition()

    def _cb(self, data, frames, t, status):
        with self.cv:
            if self.active:
                self.blocks.append(data[:, 0].copy())
                self.cv.notify()
            else:
                self.pre.append(data[:, 0].copy())

    def begin(self, preroll=True):
        with self.cv:
            self.blocks, self.active = (list(self.pre) if preroll else []), True
            self.pre.clear()

    def end(self):
        with self.cv:
            self.active = False
            return np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.int16)

    def next_block(self, timeout=1.0):
        with self.cv:
            if not self.blocks:
                self.cv.wait(timeout)
            return self.blocks.pop(0) if self.blocks else None

    def record_vad(self, margin_db=12.0, end_silence=0.8, max_s=15.0, start_timeout=30.0):
        """Energy VAD: calibrate noise 0.5 s, start after 4 loud blocks, stop after `end_silence` s quiet."""
        def db(x):
            x = x.astype(np.float32)
            return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-3) - 90.3

        with self.cv:
            self.blocks, self.active = [], True
        noise, run, utt, quiet, started = -60.0, 0, [], 0, False
        pre, t0, n_cal = [], time.monotonic(), 0
        end_blocks, max_blocks = int(end_silence / 0.03), int(max_s / 0.03)
        while True:
            b = self.next_block()
            if b is None:
                continue
            d = db(b)
            if not started:
                pre = (pre + [b])[-14:]  # ~0.4 s pre-roll
                n_cal += 1
                if n_cal <= 15:  # first ~0.5 s: noise floor
                    noise = d if n_cal == 1 else 0.8 * noise + 0.2 * d
                    continue
                if d > max(noise + margin_db, -50.0):
                    run += 1
                    if run >= 4:
                        started, utt = True, list(pre)
                        print('  ... speech', flush=True)
                else:
                    run = 0
                    noise = 0.99 * noise + 0.01 * d if d > noise else 0.8 * noise + 0.2 * d
                if time.monotonic() - t0 > start_timeout:
                    self.active = False
                    return None
            else:
                utt.append(b)
                quiet = 0 if d > max(noise + margin_db, -50.0) else quiet + 1
                if quiet >= end_blocks or len(utt) >= max_blocks:
                    self.active = False
                    return np.concatenate(utt)


def send(robot, port, wav_bytes, publish=True, timeout=60):
    url = f'http://{robot}:{port}/transcribe' + ('' if publish else '?publish=0')
    t = time.monotonic()
    r = requests.post(url, data=wav_bytes, headers={'Content-Type': 'audio/wav'}, timeout=timeout)
    dt = time.monotonic() - t
    try:
        j = r.json()
    except ValueError:
        j = {'error': r.text[:200]}
    if r.status_code != 200:
        print(f'  robot: HTTP {r.status_code}: {j.get("error")}')
        return j
    if j.get('error'):
        print(f'  robot: {j["error"]} (speak louder / closer, or check --list-devices)')
        return j
    sent = 'sent to mission' if j.get('published') else 'NOT a command (not published)'
    print(f'  "{j.get("text", "")}"   [{j.get("backend")}, asr {j.get("latency_s")} s, round trip {dt:.2f} s, '
          f'{sent}]')
    cmd = j.get('command')
    if cmd and cmd != j.get('text'):
        print(f'  robot reads it as: "{cmd}"')
    return j


def tts_player(robot, port, stop):
    """Long-poll the robot's tts_node and play each utterance here."""
    sd = need_sd()
    base = f'http://{robot}:{port}/tts/latest'
    seq = None
    while not stop.is_set():
        try:
            if seq is None:  # start from "now": don't replay old speech
                r = requests.get(base, params={'after': 1 << 30, 'wait': 0}, timeout=5)
                seq = int(r.headers.get('X-TTS-Seq', 0))
                continue
            r = requests.get(base, params={'after': seq, 'wait': 20}, timeout=30)
            if r.status_code == 200:
                seq = int(r.headers['X-TTS-Seq'])
                with wave.open(io.BytesIO(r.content), 'rb') as w:
                    sr, ch = w.getframerate(), w.getnchannels()
                    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch)
                from urllib.parse import unquote
                print(f'  robot says: {unquote(r.headers.get("X-TTS-Text", ""))}', flush=True)
                sd.play(a, sr)
                sd.wait()
            elif r.status_code == 204:
                seq = min(seq, int(r.headers.get('X-TTS-Seq', seq)))  # tts_node restarted -> seq reset
        except requests.RequestException:
            time.sleep(2.0)  # robot/tts_node not up (yet)


def check(robot, port, tts_port):
    """Connection test without a microphone: asr_node health, a silent clip through /transcribe, and the
    robot-speech endpoint used by --play-tts. Returns True if everything answered."""
    ok = True
    try:
        h = requests.get(f'http://{robot}:{port}/health', timeout=5).json()
        print(f'[ok]   speech recognition: http://{robot}:{port}  (backend {h.get("backend")})')
    except Exception as e:
        print(f'[FAIL] speech recognition: http://{robot}:{port}/health -> {type(e).__name__}. On the robot: '
              f'ros2 launch demo_mission mission.launch.py asr:=true ; same network? firewall?')
        return False
    try:
        r = requests.post(f'http://{robot}:{port}/transcribe?publish=0', data=to_wav(np.zeros(16000, np.int16), 16000),
                          headers={'Content-Type': 'audio/wav'}, timeout=30)
        j = r.json()
        print(f'[ok]   upload works (1 s of silence -> "{j.get("text", "")}" {j.get("error", "")})')
    except Exception as e:
        ok = False
        print(f'[FAIL] upload: {type(e).__name__}: {e}')
    try:
        r = requests.get(f'http://{robot}:{tts_port}/tts/latest', params={'after': -1, 'wait': 0}, timeout=5)
        if r.status_code == 200:
            with wave.open(io.BytesIO(r.content), 'rb') as w:
                dur = w.getnframes() / w.getframerate()
            from urllib.parse import unquote
            print(f'[ok]   robot speech: last sentence "{unquote(r.headers.get("X-TTS-Text", ""))}" ({dur:.1f} s of audio)')
        else:
            print(f'[ok]   robot speech endpoint answers (HTTP {r.status_code}: nothing spoken yet)')
    except Exception as e:
        ok = False
        print(f'[FAIL] robot speech: http://{robot}:{tts_port}/tts/latest -> {type(e).__name__} (is tts_node running?)')
    try:
        sd = need_sd()
        info = sd.query_devices(None, 'input')
        print(f'[ok]   microphone on this PC: {info["name"]} @ {int(info["default_samplerate"])} Hz')
    except SystemExit as e:
        ok = False
        print(f'[FAIL] microphone: {e}')
    except Exception as e:
        ok = False
        print(f'[FAIL] microphone: {type(e).__name__}: {e} (try --list-devices)')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robot', help='robot IP / hostname')
    ap.add_argument('--port', type=int, default=8765, help='asr_node http_port (default 8765)')
    ap.add_argument('--tts-port', type=int, default=8766, help='tts_node http_port (default 8766)')
    ap.add_argument('--device', type=int, default=None, help='input device index (see --list-devices)')
    ap.add_argument('--list-devices', action='store_true')
    ap.add_argument('--vad', action='store_true', help='hands-free: record until ~0.8 s of silence')
    ap.add_argument('--wav', nargs='+', help='send these WAV files instead of recording')
    ap.add_argument('--play-tts', action='store_true', help="play the robot's speech on this PC")
    ap.add_argument('--no-publish', action='store_true', help='only transcribe (test)')
    ap.add_argument('--check', action='store_true', help='test the connection (ASR, robot speech, mic) and exit')
    a = ap.parse_args()

    if a.list_devices:
        sd = need_sd()
        print(sd.query_devices())
        print(f'default input: {sd.default.device[0]}')
        return
    if not a.robot:
        ap.error('--robot <ip> is required')

    if a.check:
        sys.exit(0 if check(a.robot, a.port, a.tts_port) else 1)

    try:
        h = requests.get(f'http://{a.robot}:{a.port}/health', timeout=5).json()
        print(f'robot asr_node OK (backend {h.get("backend")})')
    except Exception as e:
        print(f'WARNING: cannot reach http://{a.robot}:{a.port}/health ({type(e).__name__}); is asr_node running?')

    if a.wav:
        for f in a.wav:
            print(f)
            with open(f, 'rb') as fh:
                send(a.robot, a.port, fh.read(), not a.no_publish)
        return

    stop = threading.Event()
    if a.play_tts:
        threading.Thread(target=tts_player, args=(a.robot, a.tts_port, stop), daemon=True).start()
    rec = Recorder(a.device)
    print(f'mic: {rec.name} @ {rec.sr} Hz')
    try:
        while True:
            if a.vad:
                print('listening... speak a command (Ctrl+C quits)', flush=True)
                pcm = rec.record_vad()
                if pcm is None:
                    continue
            else:
                input('press Enter to START talking (Ctrl+C quits) ')
                rec.begin()
                input('  recording... press Enter to STOP ')
                pcm = rec.end()
            dur = len(pcm) / rec.sr
            if dur < 0.4:
                print(f'  too short ({dur:.2f} s), not sent')
                continue
            print(f'  sending {dur:.1f} s ...', flush=True)
            try:
                send(a.robot, a.port, to_wav(pcm, rec.sr), not a.no_publish)
            except requests.RequestException as e:
                print(f'  robot unreachable: {type(e).__name__}: {e}')
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        stop.set()
        rec.stream.stop()


if __name__ == '__main__':
    main()
