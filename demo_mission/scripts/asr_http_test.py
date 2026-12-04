#!/usr/bin/env python3
"""Loopback test of asr_node's HTTP endpoint (run on the robot while asr_node is running).

  python3 asr_http_test.py [--url http://127.0.0.1:8765] [--refs sentences.txt] wav1 wav2 ...

Checks: /health, each wav (WER if --refs), 3 concurrent requests, 44.1 kHz stereo + float32 input,
multipart upload, empty body, too-short clip, non-WAV body, unknown path.
"""
import argparse
import io
import os
import sys
import threading
import time
import wave

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asr_test import wer  # noqa: E402


def wav(pcm, sr, ch=1, width=2):
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setnchannels(ch)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return b.getvalue()


def float_wav(x, sr):
    """IEEE float32 WAV (format tag 3), which python's wave module can't read."""
    data = x.astype('<f4').tobytes()
    import struct
    fmt = struct.pack('<HHIIHH', 3, 1, sr, sr * 4, 4, 32)
    return (b'RIFF' + struct.pack('<I', 4 + 8 + len(fmt) + 8 + len(data)) + b'WAVE'
            + b'fmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(data)) + data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wavs', nargs='+')
    ap.add_argument('--url', default='http://127.0.0.1:8765')
    ap.add_argument('--refs')
    ap.add_argument('--publish', type=int, default=1)
    a = ap.parse_args()
    url = a.url + '/transcribe' + ('' if a.publish else '?publish=0')
    refs = open(a.refs).read().splitlines() if a.refs else []
    ok = True

    def check(name, cond, extra=''):
        nonlocal ok
        ok &= bool(cond)
        print(f'{"PASS" if cond else "FAIL"}  {name} {extra}')

    r = requests.get(a.url + '/health', timeout=5)
    check('health', r.status_code == 200 and r.json().get('ok'), r.text)

    def post(data, ctype='audio/wav'):
        t = time.monotonic()
        r = requests.post(url, data=data, headers={'Content-Type': ctype}, timeout=120)
        return r, time.monotonic() - t

    errs = []
    for i, f in enumerate(a.wavs):
        r, dt = post(open(f, 'rb').read())
        j = r.json()
        line = f'{os.path.basename(f):20s} {j.get("audio_s")}s asr {j.get("latency_s")}s rtt {dt:.2f}s ' \
               f'[{j.get("backend")}] pub={j.get("published")} "{j.get("text")}"'
        ref = refs[i % len(refs)] if refs else None
        if ref:
            e = wer(ref, j.get('text', ''))
            errs.append(e)
            line += f' WER={e:.2f}'
        check('file', r.status_code == 200, line)
    if errs:
        print(f'mean WER {np.mean(errs):.3f}')

    # concurrent requests: all must succeed (served one at a time by the engine lock)
    data = open(a.wavs[0], 'rb').read()
    res = [None] * 3
    t0 = time.monotonic()

    def worker(k):
        res[k] = post(data)
    th = [threading.Thread(target=worker, args=(k,)) for k in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    check('3 concurrent', all(x and x[0].status_code == 200 and x[0].json().get('text') for x in res),
          f'total {time.monotonic() - t0:.2f}s, each ' + ', '.join(f'{x[1]:.2f}s' for x in res))

    # 44.1 kHz stereo int16 and float32 mono 48 kHz (resampled by sox on the robot)
    with wave.open(a.wavs[0], 'rb') as w:
        sr0 = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    t = np.arange(int(len(pcm) * 44100 / sr0)) * sr0 / 44100
    p44 = np.interp(t, np.arange(len(pcm)), pcm).astype(np.int16)
    r, _ = post(wav(np.stack([p44, p44], 1), 44100, ch=2))
    check('44.1k stereo', r.status_code == 200 and r.json().get('text'), f'"{r.json().get("text")}"')
    t = np.arange(int(len(pcm) * 48000 / sr0)) * sr0 / 48000
    r, _ = post(float_wav(np.interp(t, np.arange(len(pcm)), pcm) / 32768.0, 48000))
    check('48k float32', r.status_code == 200 and r.json().get('text'), f'"{r.json().get("text")}"')

    r = requests.post(url, files={'file': ('a.wav', data, 'audio/wav')}, timeout=120)
    check('multipart', r.status_code == 200 and r.json().get('text'), f'"{r.json().get("text")}"')

    r, _ = post(b'')
    check('empty body -> 400', r.status_code == 400, r.text)
    r, _ = post(wav(np.zeros(1600, np.int16), 16000))
    check('0.1 s clip -> 422', r.status_code == 422, r.text)
    r, _ = post(b'hello this is not a wav file at all, definitely not' * 3)
    check('not wav -> 400', r.status_code == 400, r.text)
    r, _ = post(wav((np.random.randn(16000 * 2) * 30).astype(np.int16), 16000))
    check('2 s near-silence -> 200, not published', r.status_code == 200 and not r.json().get('published'),
          r.text)
    r = requests.get(a.url + '/nope', timeout=5)
    check('unknown path -> 404', r.status_code == 404)
    print('ALL PASS' if ok else 'SOME FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
