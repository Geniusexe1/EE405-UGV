"""Robot speech on the laptop, and push-to-talk.

* `Speech` is a background thread that long-polls the robot's speech node (http://<robot>:8766/tts/latest) and
  plays each new sentence through the laptop speakers. It starts from "now" (old speech is never replayed) and
  can be muted from the page. When a sentence is about to play it calls `on_say(text)`.
* `transcribe()` sends a WAV recorded by the page (push-to-talk) to the robot's speech recogniser (:8765).

Ported from the v1 tkinter panel (robot_panel.py tts_loop, mic_up). All blocking work happens in the thread.
"""
import io
import logging
import threading
import urllib.parse
import wave

import aiohttp

log = logging.getLogger('panel.speech')
TTS_PORT, ASR_PORT = 8766, 8765


class SpeechError(Exception):
    """A plain-English reason, safe to show on the page."""


class SoundPlayer:
    """Plays WAV bytes through the default sound card (sounddevice + numpy, imported late)."""

    def __init__(self):
        self.error = None

    def play(self, wav):
        try:
            import numpy as np
            import sounddevice as sd
        except (ImportError, OSError) as e:
            self.error = f'{type(e).__name__}: {e}'
            raise
        with wave.open(io.BytesIO(wav), 'rb') as w:
            rate, ch = w.getframerate(), w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch)
        sd.play(data, rate)
        sd.wait()

    def stop(self):
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:                                    # noqa: BLE001
            pass


class Speech:
    def __init__(self, host_fn=lambda: '', active_fn=lambda: True, text_fn=lambda: '', on_say=None, on_error=None,
                 on_state=None, player=None, tts_port=TTS_PORT, wait=20, idle=1.0, retry=3.0, autostart=True):
        self.host_fn, self.active_fn, self.text_fn = host_fn, active_fn, text_fn
        self.on_say, self.on_error, self.on_state = on_say, on_error, on_state
        self.player = player or SoundPlayer()
        self.tts_port, self.wait, self.idle, self.retry = tts_port, wait, idle, retry
        self.autostart = autostart
        self.enabled = True
        self.playing = False
        self.broken = None                                   # why the sound card cannot be used, if so
        self._stop = threading.Event()
        self._thread = None

    # ---- control (called from the event loop) ---------------------------------------------------------------
    def set_enabled(self, on):
        self.enabled = bool(on)
        if not self.enabled:
            try:
                self.player.stop()                           # cut off a sentence that is playing right now
            except Exception:                                # noqa: BLE001
                pass

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name='robot-speech', daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        try:
            self.player.stop()
        except Exception:                                    # noqa: BLE001
            pass

    # ---- the loop (its own thread) ---------------------------------------------------------------------------
    def _get(self, host, after, wait):
        import requests                                      # a thread, so blocking is fine; imported late
        return requests.get(f'http://{host}:{self.tts_port}/tts/latest', params={'after': after, 'wait': wait},
                            timeout=wait + 10)

    def _loop(self):
        import requests
        seq = None
        while not self._stop.is_set():
            host = self.host_fn()
            if not (self.enabled and host and self.active_fn()):
                seq = None                                   # when it comes back, start from "now" again
                self._stop.wait(self.idle)
                continue
            try:
                if seq is None:                              # start from "now": do not replay old speech
                    r = self._get(host, 1 << 30, 0)
                    if r.status_code not in (200, 204):      # an error page has no sequence number: try again later
                        self._stop.wait(self.retry)
                        continue
                    seq = int(r.headers.get('X-TTS-Seq', 0))
                    continue
                r = self._get(host, seq, self.wait)
                if r.status_code == 200:
                    seq = int(r.headers['X-TTS-Seq'])
                    if self.enabled:
                        self._say(r)
                elif r.status_code == 204:
                    seq = min(seq, int(r.headers.get('X-TTS-Seq', seq)))     # the speech node restarted
                else:
                    self._stop.wait(self.retry)
            except (requests.RequestException, ValueError, KeyError, wave.Error, OSError):
                self._stop.wait(self.retry)                  # speech node not up (mission layer off)
            except Exception:                                # noqa: BLE001  (never let the thread die)
                log.exception('speech loop')
                self._stop.wait(self.retry)

    def _say(self, r):
        text = urllib.parse.unquote(r.headers.get('X-TTS-Text', '')) or str(self.text_fn() or '')
        if self.on_say:
            try:
                self.on_say(text)
            except Exception:                                # noqa: BLE001
                log.exception('on_say')
        self.playing = True
        try:
            self.player.play(r.content)
        except Exception as e:                               # noqa: BLE001  (PortAudioError, no device, bad WAV, ...)
            self._no_audio(e)
        finally:
            self.playing = False

    def _no_audio(self, e):
        """Playing failed (typically sounddevice.PortAudioError: no output device). Say so once and switch speech off,
        instead of failing on every sentence."""
        first = not self.broken
        if first:
            self.broken = f'{type(e).__name__}: {e}'
            log.warning('robot speech cannot play: %s', self.broken)
        self.enabled = False
        if first and self.on_error:
            self.on_error('No audio output found — robot speech is off')
        if self.on_state:
            try:
                self.on_state()
            except Exception:                                # noqa: BLE001
                log.exception('on_state')


# ---- push-to-talk ---------------------------------------------------------------------------------------------
async def transcribe(host, wav, port=ASR_PORT, timeout=60):
    """POST a WAV to the robot's recogniser -> {'text', 'command', 'message'}. Raises SpeechError."""
    url = f'http://{host}:{port}/transcribe'
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
            async with s.post(url, data=wav, headers={'Content-Type': 'audio/wav'}) as r:
                try:
                    j = await r.json(content_type=None)
                except ValueError:
                    j = None
                status = r.status
    except (aiohttp.ClientError, OSError, TimeoutError) as e:
        raise SpeechError(f'the robot did not answer on :{port} ({type(e).__name__}). Is the mission layer with speech running?') from None
    if not isinstance(j, dict):
        raise SpeechError(f'the robot answered with something unexpected (HTTP {status})')
    if j.get('error') or status >= 400:
        raise SpeechError(str(j.get('error') or f'HTTP {status}'))
    text, command = str(j.get('text') or '').strip(), str(j.get('command') or '').strip()
    if not text:
        message = 'The robot heard nothing. Hold the button while you speak.'
    elif command:
        message = f'You said “{text}”. Command: “{command}”.'
    else:
        message = f'You said “{text}”. That is not a command.'
    return {'text': text, 'command': command, 'message': message}
