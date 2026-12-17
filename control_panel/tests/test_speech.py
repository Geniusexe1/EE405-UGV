"""Robot speech (laptop playback) and push-to-talk, against fake :8766 / :8765 handlers. No sound card is used."""
import asyncio
import io
import os
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from aiohttp import web

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_server import FakePlayer, bridge, collect, make, wait_for  # noqa: E402,F401  (fixtures)
from panel.speech import Speech, SpeechError, transcribe  # noqa: E402


def wav_bytes(seconds=0.1, rate=16000):
    b = io.BytesIO()
    with wave.open(b, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x10\x00' * int(seconds * rate))
    return b.getvalue()


class FakeTTS:
    """:8766 stand-in. Sentences are queued with say(); it follows the real /tts/latest?after=&wait= contract:
    200 + WAV + X-TTS-Seq when something newer than `after` exists, else 204 (after `wait` seconds, capped here)."""

    def __init__(self):
        self.sentences, self.requests, self.cv = [], [], threading.Condition()
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                after, wait = int(q['after'][0]), min(float(q.get('wait', ['0'])[0]), 0.3)
                fake.requests.append((after, wait))
                with fake.cv:
                    fake.cv.wait_for(lambda: len(fake.sentences) > after, timeout=wait)
                    seq = len(fake.sentences)
                    new = fake.sentences[after] if seq > after else None
                self.send_response(200 if new else 204)
                self.send_header('X-TTS-Seq', str(seq))
                if new:
                    self.send_header('Content-Type', 'audio/wav')
                    self.send_header('Content-Length', str(len(new)))
                else:
                    self.send_header('Content-Length', '0')
                self.end_headers()
                if new:
                    self.wfile.write(new)
        self.srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.srv.daemon_threads = True
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def say(self, wav=None):
        with self.cv:
            self.sentences.append(wav or wav_bytes())
            self.cv.notify_all()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def tts():
    t = FakeTTS()
    yield t
    t.close()


def until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def make_speech(tts, **kw):
    said, player = [], FakePlayer()
    kw.setdefault('host_fn', lambda: '127.0.0.1')
    sp = Speech(tts_port=tts.port, player=player, on_say=said.append, text_fn=lambda: 'status text', idle=0.05, retry=0.1, wait=1, **kw)
    return sp, player, said


def test_plays_new_sentences_and_starts_from_now(tts):
    tts.say(wav_bytes(0.05))                                       # old speech from before the panel started
    sp, player, said = make_speech(tts)
    sp.start()
    try:
        assert until(lambda: tts.requests)                         # it asked where "now" is...
        assert tts.requests[0][0] == 1 << 30 and tts.requests[0][1] == 0
        time.sleep(0.3)
        assert player.played == [] and said == []                  # ...and did not replay the old sentence
        w1, w2 = wav_bytes(0.11), wav_bytes(0.12)
        tts.say(w1)
        assert until(lambda: len(player.played) == 1)
        tts.say(w2)
        assert until(lambda: len(player.played) == 2)
        assert player.played == [w1, w2]                           # in order, once each
        assert said == ['status text', 'status text']              # text for the page (from the status when no header)
        afters = [a for a, _ in tts.requests[1:]]
        assert afters[:1] == [1] and 2 in afters                   # it follows X-TTS-Seq
    finally:
        sp.stop()


def test_mute_stops_playback_and_resumes_from_now(tts):
    sp, player, said = make_speech(tts)
    sp.start()
    try:
        assert until(lambda: tts.requests)
        sp.set_enabled(False)
        assert player.stops >= 1                                   # a sentence in progress is cut off
        tts.say()
        time.sleep(0.4)
        assert player.played == [] and said == []                  # muted: nothing plays, no text
        sp.set_enabled(True)
        time.sleep(0.4)
        assert player.played == []                                 # what was said while muted is not replayed
        tts.say()
        assert until(lambda: len(player.played) == 1)
    finally:
        sp.stop()


def test_waits_while_robot_not_connected_and_survives_a_dead_node():
    sp = Speech(host_fn=lambda: '127.0.0.1', active_fn=lambda: False, player=FakePlayer(), tts_port=1, idle=0.05, retry=0.05, wait=0)
    sp.start()
    time.sleep(0.2)
    assert sp._thread.is_alive()                                   # not connected: idle, no requests, no crash
    sp.active_fn = lambda: True                                    # connected but nothing listens on the speech port
    time.sleep(0.4)
    assert sp._thread.is_alive()
    sp.stop()
    sp._thread.join(2)
    assert not sp._thread.is_alive()


def test_player_failure_switches_speech_off_with_one_toast(tts):
    class PortAudioError(Exception):               # what sounddevice raises when there is no output device
        pass

    class Broken(FakePlayer):
        def play(self, wav):
            raise PortAudioError('Error querying device -1')
    errors, states = [], []
    sp = Speech(host_fn=lambda: '127.0.0.1', player=Broken(), tts_port=tts.port, on_error=errors.append,
                on_state=lambda: states.append(sp.enabled), idle=0.05, retry=0.1, wait=1)
    sp.start()
    try:
        assert until(lambda: tts.requests)
        tts.say()
        assert until(lambda: sp.broken)
        assert sp.enabled is False and states == [False]
        assert errors == ['No audio output found — robot speech is off']
        tts.say()                                  # off: a second sentence neither plays nor toasts again
        time.sleep(0.5)
        assert len(errors) == 1 and sp._thread.is_alive()
    finally:
        sp.stop()


def test_start_from_now_probe_needs_200_or_204(tts):
    calls = []
    sp = Speech(host_fn=lambda: '127.0.0.1', player=FakePlayer(), tts_port=tts.port, idle=0.05, retry=0.05, wait=1)

    class R:
        def __init__(self, code, seq):
            self.status_code, self.headers, self.content = code, {'X-TTS-Seq': str(seq)}, b''
    answers = [R(500, 99), R(404, 99), R(204, 3)]

    def get(host, after, wait):
        calls.append(after)
        return answers.pop(0) if answers else R(204, 3)
    sp._get = get
    sp.start()
    try:
        assert until(lambda: len(calls) >= 5)
        assert calls[:3] == [1 << 30] * 3          # an error page is not taken as "now": the probe is repeated
        assert calls[3] == 3                       # only the 204 gave a sequence number
    finally:
        sp.stop()


def test_node_restart_resets_the_counter(tts):
    sp, player, said = make_speech(tts)
    sp.start()
    try:
        assert until(lambda: tts.requests)
        tts.say()
        assert until(lambda: len(player.played) == 1)
        with tts.cv:
            tts.sentences.clear()                                  # the speech node restarted: its counter is 0 again
        time.sleep(0.5)
        tts.say()
        assert until(lambda: len(player.played) == 2)              # the next sentence still plays
    finally:
        sp.stop()


# ---- push-to-talk --------------------------------------------------------------------------------------------------
async def asr_server(aiohttp_server, reply, status=200):
    seen = []

    async def handler(request):
        seen.append((request.content_type, await request.read()))
        if isinstance(reply, Exception):
            raise reply
        return web.json_response(reply, status=status)
    app = web.Application()
    app.router.add_post('/transcribe', handler)
    return await aiohttp_server(app), seen


async def test_transcribe_command(aiohttp_server):
    srv, seen = await asr_server(aiohttp_server, {'text': 'press the red button', 'command': 'press the red button'})
    wav = wav_bytes()
    r = await transcribe('127.0.0.1', wav, port=srv.port)
    assert r['text'] == 'press the red button' and r['command'] == 'press the red button' and 'Command' in r['message']
    assert seen == [('audio/wav', wav)]


async def test_transcribe_not_a_command_empty_error_and_unreachable(aiohttp_server):
    srv, _ = await asr_server(aiohttp_server, {'text': 'hello there'})
    r = await transcribe('127.0.0.1', wav_bytes(), port=srv.port)
    assert 'not a command' in r['message'] and r['command'] == ''
    srv, _ = await asr_server(aiohttp_server, {'text': ''})
    assert 'heard nothing' in (await transcribe('127.0.0.1', wav_bytes(), port=srv.port))['message']
    srv, _ = await asr_server(aiohttp_server, {'error': 'model busy'}, status=500)
    with pytest.raises(SpeechError, match='model busy'):
        await transcribe('127.0.0.1', wav_bytes(), port=srv.port)
    with pytest.raises(SpeechError, match='did not answer'):
        await transcribe('127.0.0.1', wav_bytes(), port=1, timeout=3)


# ---- server routes --------------------------------------------------------------------------------------------------
async def test_speech_toggle_route_and_state_broadcast(make):
    speech = Speech(autostart=False, player=FakePlayer())
    c = await make(speech=speech)
    assert (await (await c.get('/local/speech')).json())['enabled'] is True
    ws = await c.ws_connect('/ws')
    r = await c.post('/local/speech', json={'enabled': False})
    assert (await r.json()) == {'ok': True, 'enabled': False, 'broken': None}
    assert speech.enabled is False and speech.player.stops == 1
    m = await wait_for(ws, lambda m: m['type'] == 'speech_state')
    assert m['enabled'] is False
    assert (await c.post('/local/speech', json={'enabled': 'no'})).status == 400    # a real boolean only
    assert (await (await c.get('/local/config')).json())['speech'] == {'enabled': False, 'broken': None}
    await ws.close()


async def test_speech_text_reaches_pages(make, tts):
    speech = Speech(tts_port=tts.port, player=FakePlayer(), idle=0.05, retry=0.1, wait=1, autostart=False)
    c = await make(speech=speech)
    ws = await c.ws_connect('/ws')
    speech.start()
    try:
        assert await asyncio.to_thread(until, lambda: tts.requests)
        tts.say()
        m = await wait_for(ws, lambda m: m['type'] == 'speech')
        assert 'text' in m
        assert until(lambda: len(speech.player.played) == 1)
    finally:
        speech.stop()
        await ws.close()


async def test_talk_forwards_audio_and_toasts(make, aiohttp_server):
    srv, seen = await asr_server(aiohttp_server, {'text': 'go to zone two', 'command': 'go to zone two'})
    c = await make(asr_port=srv.port)
    ws = await c.ws_connect('/ws')
    wav = wav_bytes(0.5)
    r = await c.post('/local/talk', data=wav, headers={'Content-Type': 'audio/wav'})
    assert r.status == 200
    j = await r.json()
    assert j['ok'] and j['text'] == 'go to zone two' and j['command'] == 'go to zone two'
    assert seen == [('audio/wav', wav)]
    t = await wait_for(ws, lambda m: m['type'] == 'toast' and 'zone two' in m['text'])
    assert t['kind'] == 'ok'
    await ws.close()


async def test_talk_rejects_non_wav_and_reports_robot_down(make):
    c = await make(asr_port=1)
    r = await c.post('/local/talk', data=b'not audio', headers={'Content-Type': 'audio/wav'})
    assert r.status == 400
    r = await c.post('/local/talk', data=b'', headers={'Content-Type': 'audio/wav'})
    assert r.status == 400
    r = await c.post('/local/talk', data=wav_bytes(), headers={'Content-Type': 'audio/wav'})
    assert r.status == 502 and 'did not answer' in (await r.json())['error']
