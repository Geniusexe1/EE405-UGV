#!/usr/bin/env python3
"""Voice path self-test WITHOUT a microphone and WITHOUT the robot moving.

Speaks the demo commands with a text-to-speech voice (piper, on the robot), in several voices, speeds and
with lab-like degradations (background noise, quiet, far/roomy laptop mic), sends every clip to the
running asr_node exactly like scripts/pc_mic_client.py does (WAV, 44.1 kHz mono int16, POST /transcribe)
and checks that the robot would UNDERSTAND THE SAME TASK: the planner's command parser must give the same
actions for the transcript as for the text that was spoken. Wrong words that do not change the task
("the" dropped, "cube" -> "cubes") do not count as failures.

    # asr_node must be running (mission.launch.py asr:=true, or alone on a private ROS domain):
    python3 ~/ros2_ws/src/demo_mission/scripts/asr_selftest.py                 # full table (~5 min)
    python3 asr_selftest.py --quick                                           # one voice, clean only
    python3 asr_selftest.py --online                                          # + 4 online accents (US, GB, AU, IN)
    python3 asr_selftest.py --port 8875 --only noisy -v                       # other port / one variant

It always sends ?publish=0: nothing reaches /mission/command, the robot does not start a mission.
Clips are cached in --cache (default /tmp/asr_selftest); delete the folder to re-synthesise.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import wave

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))

from demo_mission.asr_node import fix_words  # noqa: E402
from demo_mission.llm_planner import WorldIndex, missing_things, parse_actions  # noqa: E402
from demo_mission.planner_examples import world_json  # noqa: E402
from plan_eval import CASES, W  # noqa: E402

PIPER_DIR = os.path.expanduser('~/third_party_ros2/piper_tts')
EXTRA = [('today', 'Stack blue on red, then place green cube next to the horse')]   # the example command from the task description

# name -> (voice file stem, speed, degradation)
VARIANTS = [
    ('lessac', 'en_US-lessac-medium', 1.0, 'clean'),
    ('lessac slow', 'en_US-lessac-medium', 0.8, 'clean'),
    ('lessac fast', 'en_US-lessac-medium', 1.25, 'clean'),
    ('lessac noisy', 'en_US-lessac-medium', 1.0, 'noisy'),
    ('lessac quiet', 'en_US-lessac-medium', 1.0, 'quiet'),
    ('lessac room', 'en_US-lessac-medium', 1.0, 'room'),
    ('lessac fast room+noise', 'en_US-lessac-medium', 1.2, 'room+noisy'),
    # --online: other speakers / accents from an online text-to-speech service (only the command text is sent)
    ('online US', 'online:en-US', 1.0, 'clean'),
    ('online GB', 'online:en-GB', 1.0, 'clean'),
    ('online AU', 'online:en-AU', 1.0, 'clean'),
    ('online IN', 'online:en-IN', 1.0, 'clean'),
    ('online GB noisy', 'online:en-GB', 1.0, 'noisy'),
    ('online IN room+noise', 'online:en-IN', 1.0, 'room+noisy'),
    # extra piper voices, only if present in piper_tts/voices. NOTE: en_GB-alan / en_US-amy downloaded on
    # 2026-12-10 needed their multi-letter phonemes removed to load in this old piper, so they mispronounce
    # ow / ay / oh sounds ("cow" -> "kayre"): failures of these two say little about the recogniser.
    ('alan (GB, degraded)', 'en_GB-alan-medium', 1.0, 'clean'),
    ('amy (US, degraded)', 'en_US-amy-medium', 1.0, 'clean'),
]


def synth_online(text, lang, path):
    """Online text-to-speech (Google Translate's speech endpoint) -> WAV. Sends ONLY the command text."""
    try:
        r = requests.get('https://translate.google.com/translate_tts', timeout=20, headers={'User-Agent': 'Mozilla/5.0'},
                         params={'ie': 'UTF-8', 'client': 'tw-ob', 'tl': lang, 'q': text})
        if r.status_code != 200 or len(r.content) < 1000:
            return False
        p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', 'pipe:0', '-ar', '22050', '-ac', '1', path],
                           input=r.content, capture_output=True, timeout=30)
        return p.returncode == 0 and os.path.exists(path)
    except Exception:
        return False


def synth(text, voice, speed, path):
    """piper -> WAV file (voice's own rate, mono int16)."""
    if voice.startswith('online:'):
        return synth_online(text, voice.split(':', 1)[1], path)
    model = os.path.join(PIPER_DIR, 'voices', voice + '.onnx')
    if not os.path.exists(model):
        return False
    exe = os.path.join(PIPER_DIR, 'piper', 'piper')
    r = subprocess.run([exe, '-m', model, '--output_file', path, '--length_scale', f'{1.0 / speed:.3f}', '-q'],
                       input=text, text=True, capture_output=True, cwd=os.path.dirname(exe), timeout=120)
    return r.returncode == 0 and os.path.exists(path)


def load(path, sr=44100):
    """WAV -> float mono at sr (what a PC sound card delivers)."""
    out = subprocess.run(['sox', path, '-t', 'raw', '-r', str(sr), '-c', '1', '-b', '16', '-e', 'signed', '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0


def degrade(x, kind, seed, sr=44100):
    """Lab-like input: 'noisy' = fan/room noise 12 dB under the speech, 'quiet' = -20 dB (far from the mic),
    'room' = small-room echo + laptop-mic band (200-5000 Hz)."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([np.zeros(int(0.35 * sr), np.float32), x, np.zeros(int(0.35 * sr), np.float32)])
    if 'room' in kind:
        raw = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
        out = subprocess.run(['sox', '-t', 'raw', '-r', str(sr), '-c', '1', '-b', '16', '-e', 'signed', '-',
                              '-t', 'raw', '-', 'highpass', '200', 'lowpass', '5000', 'reverb', '35', '50', '40'],
                             input=raw, check=True, capture_output=True).stdout
        x = np.frombuffer(out[:len(out) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    if 'noisy' in kind:
        n = rng.normal(0, 1, len(x)).astype(np.float32)
        n = np.cumsum(n)                              # brown-ish: fan / ventilation rumble ...
        n -= np.convolve(n, np.ones(2000) / 2000, 'same')
        n = n / (np.std(n) + 1e-9) * 0.7 + rng.normal(0, 0.3, len(x)).astype(np.float32)   # ... plus hiss
        speech = np.sqrt(np.mean(x[np.abs(x) > 0.02] ** 2) + 1e-9)
        x = x + n / np.std(n) * speech * 10 ** (-12 / 20)
    if 'quiet' in kind:
        x = x * 10 ** (-20 / 20) + rng.normal(0, 0.0008, len(x)).astype(np.float32)
    return x


def to_wav(x, sr=44100):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def same_task(spoken, heard, world):
    """The robot would do the same thing: same parsed actions and the same missing things."""
    return (parse_actions(spoken, world) == parse_actions(heard, world)
            and missing_things(spoken, world) == missing_things(heard, world))


TEXT_CASES = [   # (what whisper wrote, what must go to /mission/command) : no audio, no server needed
    ('Bring the red cube to zone three and press the button.', 'Bring the red cube to zone 3 and press the button.'),
    ('Go to zone number two.', 'Go to zone 2.'),
    ('put the blue cube in zone to', 'put the blue cube in zone 2'),
    ('move it to zone to the left', 'move it to zone to the left'),          # not a number: untouched
    ('Stack the read cube on the blue cube', 'Stack the red cube on the blue cube'),
    ('I read a book', 'I read a book'),                                       # 'read' only before cube/block/one
    ('put the green queue in the whole', 'put the green cube in the hole'),
    ('sack blew on red', 'stack blue on red'),
    ('Stack blue on red, then place green cube next to the horse.',
     'Stack blue on red, then place green cube next to the horse.'),          # correct text stays as it is
    ('press the button twice', 'press the button twice'),
    ('Put red next to the zebro.', 'Put red next to the zebra.'),
    ('put green next to the aeroplane', 'put green next to the airplane'),
]


def text_checks():
    bad = [(a, fix_words(a), b) for a, b in TEXT_CASES if fix_words(a) != b]
    for a, got, want in bad:
        print(f'  word-fix FAIL: "{a}" -> "{got}" (want "{want}")')
    print(f'word fixes: {len(TEXT_CASES) - len(bad)}/{len(TEXT_CASES)} ok')
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text-only', action='store_true', help='only the word-fix checks (no audio, no asr_node)')
    ap.add_argument('--robot', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--cache', default='/tmp/asr_selftest')
    ap.add_argument('--quick', action='store_true', help='first variant only')
    ap.add_argument('--online', action='store_true', help='also test online voices / accents (needs internet)')
    ap.add_argument('--only', default='', help='variants whose name contains this text')
    ap.add_argument('-v', action='store_true', help='print every transcript')
    a = ap.parse_args()
    text_ok = text_checks()
    if a.text_only:
        return 0 if text_ok else 1
    url = f'http://{a.robot}:{a.port}'
    try:
        print('asr_node:', requests.get(url + '/health', timeout=5).json())
    except Exception as e:
        sys.exit(f'cannot reach {url}/health ({type(e).__name__}): start asr_node first '
                 '(ros2 launch demo_mission mission.launch.py asr:=true)')
    os.makedirs(a.cache, exist_ok=True)
    cmds = [(wk, cmd) for wk, _, cmd, _ in CASES] + EXTRA
    variants = [v for v in VARIANTS if a.only in v[0] and (a.online or not v[1].startswith('online:'))]
    variants = variants[:1 if a.quick else None]
    table, fails, lat = [], [], []
    for vi, (vname, voice, speed, kind) in enumerate(variants):
        ok = n = 0
        for ci, (wk, cmd) in enumerate(cmds):
            key = hashlib.md5(f'{voice}|{speed}|{cmd}'.encode()).hexdigest()[:12]
            raw = os.path.join(a.cache, key + '.wav')
            if not os.path.exists(raw) and not synth(cmd, voice, speed, raw):
                break                                   # voice not installed
            x = load(raw)
            if kind != 'clean':
                x = degrade(x, kind, seed=vi * 1000 + ci)
            t0 = time.time()
            r = requests.post(url + '/transcribe?publish=0', data=to_wav(x),
                              headers={'Content-Type': 'audio/wav'}, timeout=90)
            j = r.json() if r.headers.get('Content-Type', '').startswith('application/json') else {}
            heard = fix_words(j.get('text', '') or '')     # what asr_node puts on /mission/command
            world = WorldIndex(world_json(W[wk]))
            good = bool(heard) and same_task(cmd, heard, world)
            n += 1
            ok += good
            lat.append(time.time() - t0)
            if not good:
                fails.append((vname, cmd, heard or f'({j.get("error", "empty")})'))
            if a.v:
                print(f'  {"ok  " if good else "FAIL"} [{vname}] "{cmd}" -> "{heard}"')
        if n:
            table.append((vname, ok, n))
            print(f'{vname:24s} {ok:2d}/{n}  understood', flush=True)
        else:
            print(f'{vname:24s} voice {voice} not available: skipped')
    tot_ok, tot = sum(t[1] for t in table), sum(t[2] for t in table)
    print(f'\nTOTAL {tot_ok}/{tot} commands understood as spoken; round trip mean {np.mean(lat):.2f} s, '
          f'max {np.max(lat):.2f} s')
    if fails:
        print('\nNOT understood:')
        for vname, cmd, heard in fails:
            print(f'  [{vname}] said:  {cmd}\n  {" " * (len(vname) + 2)} heard: {heard}')
    return 0 if tot_ok == tot and text_ok else 1


if __name__ == '__main__':
    sys.exit(main())
