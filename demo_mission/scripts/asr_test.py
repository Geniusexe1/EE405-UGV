#!/usr/bin/env python3
"""ASR CLI test (no ROS needed): transcribe wav file(s) or a live recording, print text + latency.

  python3 asr_test.py file1.wav [file2.wav ...]          # wav files (any rate; resampled with sox)
  python3 asr_test.py --record 5                         # record 5 s from the mic, then transcribe
  python3 asr_test.py --vad                              # record one utterance (energy VAD)
  options: --backend whisper_server|whisper_cli|gemini  --model base.en|tiny.en  --cpu
           --device plughw:CARD=X,DEV=0  --ref "expected text" (per file: use a .txt next to the wav)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from demo_mission.asr_node import (SR, EnergyVAD, Mic, clean_transcript, find_capture_device,  # noqa: E402
                                   make_transcriber, normalize, read_wav)
import numpy as np  # noqa: E402


def mem_available_mb():
    for ln in open('/proc/meminfo'):
        if ln.startswith('MemAvailable'):
            return int(ln.split()[1]) / 1024
    return 0.0


def wer(ref, hyp):
    import re
    r = re.findall(r"[a-z0-9']+", ref.lower())
    h = re.findall(r"[a-z0-9']+", hyp.lower())
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return d[len(h)] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wavs', nargs='*')
    ap.add_argument('--record', type=float, default=0)
    ap.add_argument('--vad', action='store_true')
    ap.add_argument('--backend', default='whisper_server')
    ap.add_argument('--model', default='base.en')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--port', type=int, default=8179)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--refs', help='text file, one reference sentence per wav (same order)')
    a = ap.parse_args()

    avail0 = mem_available_mb()
    t0 = time.monotonic()
    eng = make_transcriber(a.backend, a.model, threads=a.threads, use_gpu=not a.cpu, port=a.port)
    print(f'[{a.backend} {a.model} {"cpu" if a.cpu else "gpu"}] ready in {time.monotonic() - t0:.1f}s')

    clips = [(w, read_wav(w)) for w in a.wavs]
    if a.record or a.vad:
        dev = find_capture_device() if a.device == 'auto' else a.device
        mic = Mic(dev)
        mic.start()
        print(f'recording from {dev} ...', flush=True)
        if a.vad:
            pcm = EnergyVAD().record_utterance(lambda: mic.get(0.5), start_timeout_s=15)
        else:
            frames, n = [], int(a.record * SR / 480)
            while len(frames) < n:
                frames.append(mic.get(2.0))
            pcm = np.concatenate(frames)
        err = mic.stop()
        if pcm is None:
            sys.exit(f'no audio/speech captured. arecord: {err}')
        clips.append(('mic', pcm))

    refs = open(a.refs).read().splitlines() if a.refs else []
    tot_w, tot_lat, tot_aud = [], 0.0, 0.0
    try:
        for i, (name, pcm) in enumerate(clips):
            t = time.monotonic()
            text = clean_transcript(eng.transcribe(pcm))
            dt = time.monotonic() - t
            tot_lat += dt
            tot_aud += len(pcm) / SR
            line = f'{os.path.basename(name):18s} {len(pcm) / SR:4.1f}s audio  {dt:5.2f}s  "{text}"'
            if i < len(refs):
                e = wer(refs[i], text)
                tot_w.append(e)
                line += f'  WER={e:.2f}'
            print(line)
            print(f'{"":18s} normalized: {normalize(text)}')
        if clips:
            print(f'TOTAL {tot_aud:.1f}s audio, {tot_lat:.2f}s compute (RTF {tot_lat / max(tot_aud, 1e-6):.3f})'
                  + (f', mean WER {np.mean(tot_w):.3f}' if tot_w else ''))
        proc = getattr(eng, 'proc', None)
        if proc:  # whisper-server child: peak RSS (CUDA buffers on Jetson are partly outside RSS)
            hwm = [ln for ln in open(f'/proc/{proc.pid}/status') if ln.startswith(('VmHWM', 'VmRSS'))]
            print('whisper-server ' + ', '.join(' '.join(ln.split()) for ln in hwm)
                  + f'; system MemAvailable drop {avail0 - mem_available_mb():.0f} MB')
    finally:
        eng.close()


if __name__ == '__main__':
    main()
