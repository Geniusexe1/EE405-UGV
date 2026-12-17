import asyncio
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'test'))
from fake_bridge import FakeBridge  # noqa: E402
from fake_ssh import FakeSSH  # noqa: E402

import server  # noqa: E402
from panel.speech import Speech  # noqa: E402


class FakePlayer:
    """Stands in for the sound card: remembers what it was asked to play, plays nothing."""
    def __init__(self):
        self.played, self.stops = [], 0

    def play(self, wav):
        self.played.append(wav)

    def stop(self):
        self.stops += 1

FAST = dict(status=0.05, logs=0.05, stats=0.1, zones=0.2)


@pytest.fixture
def bridge():
    fb = FakeBridge()
    fb.start()
    yield fb
    fb.stop()


@pytest.fixture
def make(aiohttp_client, bridge, tmp_path, monkeypatch):
    monkeypatch.setenv('ROBOT_PANEL_CFG', str(tmp_path / 'cfg.json'))

    async def _make(token='test', **kw):
        kw.setdefault('ssh', FakeSSH())                # never a real SSH connection from the tests
        opened = []
        kw.setdefault('opener', opened.append)         # never open an Explorer window from the tests
        kw.setdefault('speech', Speech(autostart=False, player=FakePlayer()))   # nor a sound card
        app = server.make_app(host='127.0.0.1', token=token, bridge_port=bridge.port,
                              root=str(tmp_path), intervals=FAST, **kw)
        c = await aiohttp_client(app)
        c.opened = opened
        return c

    return _make


async def collect(ws, seconds, kinds=None):
    """Messages received in the next `seconds`."""
    out, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            m = await ws.receive_json(timeout=max(0.01, end - time.monotonic()))
        except asyncio.TimeoutError:
            break
        if not kinds or m['type'] in kinds:
            out.append(m)
    return out


async def wait_for(ws, pred, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        m = await ws.receive_json(timeout=max(0.01, end - time.monotonic()))
        if pred(m):
            return m
    raise AssertionError('timed out')


async def test_proxy_adds_token(make, bridge):
    c = await make()
    r = await c.get('/api/status')                     # the page sends no token
    assert r.status == 200
    assert (await r.json())['battery_v'] == 11.9
    r = await c.post('/api/command', json={'text': 'press the button'})
    assert r.status == 200 and (await r.json())['ok'] is True
    assert ('/command', {'text': 'press the button'}) in bridge.calls
    r = await c.get('/api/status?token=evil')          # a token from the page is never forwarded
    assert r.status == 200
    assert {tok for _, p, tok in bridge.requests if p in ('/status', '/command')} == {'test'}
    r = await c.get('/api/map.png')                    # binary + content type pass through
    assert r.status == 200 and r.headers['Content-Type'] == 'image/png'
    assert (await r.read())[:4] == b'\x89PNG'
    r = await c.get('/api/nope')
    assert r.status == 404
    r = await c.get('/img/camera')
    assert r.status == 200 and r.headers['Content-Type'] == 'image/jpeg'
    r = await c.get('/img/zone/1796929340_zone_1.jpg')
    assert r.status == 200 and r.headers['Content-Type'] == 'image/jpeg'
    r = await c.get('/img/zone/..%2Fetc')
    assert r.status == 400


async def test_log_seq_reset(make, bridge):
    c = await make()
    ws = await c.ws_connect('/ws')
    for i in range(1, 6):
        bridge.add('mission_manager', f'before {i}')
    got = await collect(ws, 1.0, {'log'})
    texts = [ln['text'] for m in got for ln in m['lines']]
    assert [t for t in texts if t.startswith('before')] == [f'before {i}' for i in range(1, 6)]
    bridge.restart_bridge()                            # counter restarts from 0
    for i in range(1, 8):                              # ... and passes the old number before the next poll
        bridge.add('mission_manager', f'after {i}')
    await asyncio.sleep(0.05)
    bridge.add('mission_manager', 'after 8')
    got += await collect(ws, 1.5, {'log'})
    lines = [ln for m in got for ln in m['lines']]
    texts = [ln['text'] for ln in lines]
    assert len(texts) == len(set(texts)), 'duplicate log lines'
    assert [t for t in texts if t.startswith('after')] == [f'after {i}' for i in range(1, 9)]
    seqs = [ln['seq'] for ln in lines]
    assert seqs == sorted(set(seqs)), 'page-visible seq must keep growing'
    assert all('human' in ln and ln['level'] in ('info', 'warn', 'error') for ln in lines)
    bridge.add('mission_manager', 'after 9')           # and it keeps going afterwards
    more = await collect(ws, 1.0, {'log'})
    assert [ln['text'] for m in more for ln in m['lines']] == ['after 9']


async def test_snapshot_on_connect(make, bridge):
    c = await make()
    bridge.add('mission_manager', '[DONE] task complete')
    await asyncio.sleep(0.6)                           # let the pollers fill the caches
    ws = await c.ws_connect('/ws')
    got = await collect(ws, 0.3)
    kinds = [m['type'] for m in got]
    for k in ('conn', 'status', 'log', 'stats', 'zones'):
        assert k in kinds, k
    conn = next(m for m in got if m['type'] == 'conn')
    assert conn['state'] == 'connected' and conn['host'] == '127.0.0.1'
    status = next(m for m in got if m['type'] == 'status')
    assert set(status['human']) == {'steps', 'caption', 'sub'}
    assert status['world']['zones'] == {'zone_1': {'picture': 'horse'}}
    log = next(m for m in got if m['type'] == 'log')
    assert any(ln['human'] == 'Mission complete' for ln in log['lines'])
    stats = next(m for m in got if m['type'] == 'stats')
    assert 'modules' in stats and 'summary' in stats
    zones = next(m for m in got if m['type'] == 'zones')
    assert 'zone_1' in zones['zones']


async def test_reconnecting_then_connected(make, bridge):
    c = await make()
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'connected')
    port = bridge.port
    bridge.stop()
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'reconnecting')
    bridge.start(port=port)
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'connected')


async def test_no_token_and_connect(make, bridge):
    c = await make(token='wrong')
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'no_token')
    r = await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'x'})
    assert r.status == 502 and 'refused the password' in (await r.json())['error']
    r = await c.post('/api/connect', json={'host': '127.0.0.1', 'token': 'test'})
    assert r.status == 200
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'connected')
    import json
    with open(os.environ['ROBOT_PANEL_CFG']) as f:
        assert json.load(f) == {'robot': '127.0.0.1', 'token': 'test'}
    r = await c.get('/local/config')
    assert 'token' not in (await r.json()) or (await r.json())['token'] in (None, '')


async def test_stop_not_queued_behind_slow_requests(make, bridge):
    c = await make()
    bridge.delay['/skill'] = 3
    slow = [asyncio.ensure_future(c.post('/api/skill', json={'name': 'goto', 'arg': 'home'})) for _ in range(6)]
    await asyncio.sleep(0.3)
    t = time.monotonic()
    r = await c.post('/api/stop', json={})
    assert r.status == 200
    assert time.monotonic() - t < 1.0
    for s in slow:
        s.cancel()


async def test_teleop_is_proxied_and_clamped(make, bridge):
    c = await make()
    r = await c.post('/api/teleop', json={'vx': 2.0, 'vy': 0, 'wz': 0})
    assert (await r.json())['vx'] == 0.3


async def test_foreign_origin_rejected(make):
    c = await make()
    r = await c.post('/api/stop', json={}, headers={'Origin': 'http://evil.example'})
    assert r.status == 403
    r = await c.post('/api/stop', json={}, headers={'Host': 'evil.example'})
    assert r.status == 403


async def test_static_placeholder(make):
    c = await make()
    r = await c.get('/')
    assert r.status == 200 and 'Panel' in await r.text()


class StalledWs:
    """A page that never reads: send_json never finishes."""
    closed = False

    async def send_json(self, m):
        await asyncio.Event().wait()

    async def close(self):
        self.closed = True


async def test_stalled_client_does_not_block_stop_or_others(make, bridge):
    c = await make(queue_max=5)
    hub = c.server.app[server.HUB]
    stalled = StalledWs()
    hub.add_client(stalled)
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'status')
    t = time.monotonic()
    r = await c.post('/api/stop', json={})
    assert r.status == 200 and time.monotonic() - t < 1.0
    await wait_for(ws, lambda m: m['type'] == 'toast' and m['text'] == 'Stop sent')
    for _ in range(3):                                 # healthy page keeps getting status while the other is stuck
        await wait_for(ws, lambda m: m['type'] == 'status', 2)
    await asyncio.sleep(0.5)                           # queue of 5 overflowed: the stuck page is disconnected
    assert len(hub.clients) == 1 and stalled.closed


async def test_stop_unreachable_toasts_error(make, bridge):
    c = await make()
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'connected')
    bridge.stop()
    r = await c.post('/api/stop', json={})
    assert r.status == 502
    m = await wait_for(ws, lambda m: m['type'] == 'toast')
    assert m['kind'] == 'err' and 'Stop failed' in m['text']


async def test_recorder_disk_error_keeps_live_feed(make, bridge, monkeypatch):
    from panel.recorder import Recorder

    def boom(self, t):
        raise PermissionError('stats.csv is open in Excel')
    monkeypatch.setattr(Recorder, '_dir', boom)
    c = await make()
    ws = await c.ws_connect('/ws')
    bridge.add('mission_manager', 'still alive')
    kinds = {m['type'] for m in await collect(ws, 1.0)}
    assert {'status', 'stats', 'log'} <= kinds
    bridge.status['mission'].update(state='DONE', command='x')   # a finished mission cannot be written either
    bridge.status['mission'].update(state='EXPLORING')
    await asyncio.sleep(0.3)
    bridge.status['mission'].update(state='DONE')
    assert any(m['type'] == 'status' for m in await collect(ws, 0.5))


async def test_snapshot_has_no_gap_or_duplicate(make, bridge):
    c = await make()
    hub = c.server.app[server.HUB]
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'status')
    for i in range(30):
        bridge.add('mission_manager', f'line {i}')
        if i % 10 == 0:
            await asyncio.sleep(0.07)
    ws2 = await c.ws_connect('/ws')                    # joins while lines are still arriving
    for i in range(30, 60):
        bridge.add('mission_manager', f'line {i}')
        await asyncio.sleep(0.01)
    got = await collect(ws2, 1.0, {'log'})
    texts = [ln['text'] for m in got for ln in m['lines'] if ln['text'].startswith('line ')]
    assert texts == [f'line {i}' for i in range(60)]


async def test_shutdown_closes_open_pages_fast(make):
    c = await make()
    app = c.server.app
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'conn')
    t = time.monotonic()
    await asyncio.wait_for(app.shutdown(), 5)
    assert time.monotonic() - t < 4
    assert not app[server.HUB].clients


async def test_api_only_get_and_post_and_clean_paths(make, bridge):
    c = await make()
    assert (await c.delete('/api/status')).status == 405
    assert (await c.put('/api/command', json={})).status == 405
    for bad in ('/api/status%3Fx=1', '/api/status%23x', '/api/..%2fstatus', '/api/a..b'):
        r = await c.get(bad)
        assert r.status == 400, bad
    assert (await c.get('/api/status')).status == 200
    assert (await c.get('/api/logs?after=0')).status == 200


# ---- SSH: connect with the password, bridge restart, whitelisted runs, copy a bag to the laptop -------------------
async def test_connect_with_password_keeps_it_in_memory_only(make, bridge, caplog, tmp_path):
    caplog.set_level('DEBUG')
    c = await make(token='')
    app = c.server.app
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'no_token')
    assert (await (await c.get('/local/config')).json())['ssh'] is False
    r = await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})
    assert r.status == 200, await r.text()
    body = await r.json()
    assert body['ok'] is True and body['ssh'] is True and 'ubuntu' not in json.dumps(body)
    await wait_for(ws, lambda m: m['type'] == 'conn' and m['state'] == 'connected')
    assert app[server.SSH].calls == [('start', '127.0.0.1')]
    with open(os.environ['ROBOT_PANEL_CFG']) as f:
        assert json.load(f) == {'robot': '127.0.0.1', 'token': 'test'}        # never the password
    cfg = await (await c.get('/local/config')).json()
    assert cfg['ssh'] is True and 'ubuntu' not in json.dumps(cfg)
    assert 'ubuntu' not in caplog.text
    for root, _, files in os.walk(tmp_path):                                  # nothing on disk has it either
        for fn in files:
            with open(os.path.join(root, fn), 'rb') as f:
                assert b'ubuntu' not in f.read(), fn
    # a different robot address: the password is for the old one, so it is dropped
    r = await c.post('/api/connect', json={'host': '10.0.0.9', 'token': 'abc'})
    assert r.status == 200
    assert (await (await c.get('/local/config')).json())['ssh'] is False


async def test_bridge_restart_needs_password(make, bridge):
    c = await make()
    r = await c.post('/api/bridge/restart', json={})
    assert r.status == 409 and 'password' in (await r.json())['error']
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    r = await c.post('/api/bridge/restart', json={})
    assert r.status == 200 and (await r.json())['ok'] is True
    assert ('restart', '127.0.0.1') in c.server.app[server.SSH].calls
    assert not any(p == '/bridge/restart' for p, _ in bridge.calls)           # handled here, not proxied


async def run_ws(c, name):
    ws = await c.ws_connect('/ws/run/' + name)
    msgs = []
    async for m in ws:
        msgs.append(json.loads(m.data))
    return msgs


async def test_run_whitelist_rejects_unknown_over_http(make):
    c = await make()
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    for bad in ('rm%20-rf', 'arm_calib', 'ARM_CHECK', '..%2Farm_check'):
        r = await c.get('/ws/run/' + bad)
        assert r.status == 404, bad
    assert not [x for x in c.server.app[server.SSH].calls if x[0] == 'run']


async def test_run_streams_lines_and_exit(make, bridge):
    c = await make()
    msgs = await run_ws(c, 'arm_check')                                       # no password yet
    assert msgs[-1]['type'] == 'error' and 'password' in msgs[-1]['text']
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    msgs = await run_ws(c, 'arm_check')
    assert msgs[0]['type'] == 'start' and 'arm_check.py' in msgs[0]['cmd']
    lines = [m['text'] for m in msgs if m['type'] == 'line']
    assert lines[0].startswith('arm check') and lines[-1].startswith('OK')
    assert msgs[-1] == {'type': 'exit', 'code': 0, 'stopped': False}


async def test_run_stop_and_one_at_a_time(make, bridge):
    ssh = FakeSSH(delay=0.1)
    c = await make(ssh=ssh)
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    ws = await c.ws_connect('/ws/run/camera_latency')
    await wait_for(ws, lambda m: m['type'] == 'line')
    busy = await run_ws(c, 'arm_check')                                       # a second run is refused
    assert busy[-1]['type'] == 'error' and 'already running' in busy[-1]['text']
    await ws.send_json({'type': 'stop'})
    m = await wait_for(ws, lambda m: m['type'] == 'exit')
    assert m['stopped'] is True and m['code'] == 130
    assert ssh.runs[0].stopped


async def test_run_arm_check_refused_during_mission(make, bridge):
    c = await make()
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    bridge.status['mission'].update(state='EXECUTING')
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'status' and m['mission']['state'] == 'EXECUTING')
    msgs = await run_ws(c, 'arm_check')
    assert msgs[-1]['type'] == 'error' and 'mission' in msgs[-1]['text']


async def test_copy_bag_validates_name_and_copies(make, bridge, tmp_path):
    c = await make()
    for bad in ('../x', 'a/b', '', 'x;rm -rf ~', '.git', None, 5):
        r = await c.post('/local/bag/copy', json={'name': bad})
        assert r.status == 400, bad
    r = await c.post('/local/bag/copy', json={'name': '20261211_120000'})
    assert r.status == 409                                                    # needs the SSH password
    ws = await c.ws_connect('/ws')
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    r = await c.post('/local/bag/copy', json={'name': '20261211_120000'})
    assert r.status == 202
    r2 = await c.post('/local/bag/copy', json={'name': '20261211_120000'})
    assert r2.status == 409                                                   # already copying that one
    m = await wait_for(ws, lambda m: m['type'] == 'toast', 5)
    assert m['kind'] == 'ok' and '20261211_120000' in m['text']
    assert os.path.exists(tmp_path / 'recordings' / '20261211_120000' / 'metadata.yaml')


async def test_bridge_restart_asks_before_stopping_a_mission_or_recording(make, bridge):
    c = await make()
    ssh_fake = c.server.app[server.SSH]
    ws = await c.ws_connect('/ws')
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    await wait_for(ws, lambda m: m['type'] == 'status')
    restarts = lambda: [x for x in ssh_fake.calls if x[0] == 'restart']  # noqa: E731

    # a mission is running: refused with the reason, nothing restarted
    bridge.status['mission'].update(state='EXECUTING')
    await wait_for(ws, lambda m: m['type'] == 'status' and m['mission']['state'] == 'EXECUTING')
    r = await c.post('/api/bridge/restart', json={})
    body = await r.json()
    assert r.status == 409 and body['force_needed'] is True and 'mission' in body['error']
    assert not restarts()
    r = await c.post('/api/bridge/restart', json={'force': 'yes'})          # only the real boolean forces
    assert r.status == 409 and not restarts()
    r = await c.post('/api/bridge/restart', json={'force': True})
    assert r.status == 200 and len(restarts()) == 1

    # a recording is running (no mission)
    bridge.status['mission'].update(state='IDLE')
    await wait_for(ws, lambda m: m['type'] == 'status' and m['mission']['state'] == 'IDLE')
    bridge.bag.update(recording=True, name='x')
    r = await c.post('/api/bridge/restart', json={})
    body = await r.json()
    assert r.status == 409 and body['force_needed'] is True and 'recording' in body['error']
    assert len(restarts()) == 1
    assert (await c.post('/api/bridge/restart', json={'force': True})).status == 200 and len(restarts()) == 2

    # nothing running: restarts straight away, also with an empty body
    bridge.bag.update(recording=False)
    r = await c.post('/api/bridge/restart')
    assert r.status == 200 and len(restarts()) == 3


async def test_connect_and_restart_unexpected_ssh_errors_are_generic(make, caplog):
    class Boom(FakeSSH):
        async def start_bridge(self, host, password):
            raise RuntimeError('kaboom secret-pw-123')

        async def restart_bridge(self, host, password):
            raise OSError('winerror secret-pw-123')

    caplog.set_level('DEBUG')
    c = await make(ssh=Boom())
    r = await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'secret-pw-123'})
    assert r.status == 502 and 'secret-pw-123' not in await r.text()
    c.server.app[server.CREDS].set('127.0.0.1', 'secret-pw-123')
    r = await c.post('/api/bridge/restart', json={})
    assert r.status == 502 and 'secret-pw-123' not in await r.text()
    assert 'secret-pw-123' not in caplog.text


async def test_run_stop_message_is_parsed_as_json(make):
    c = await make()
    assert (await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})).status == 200
    ws = await c.ws_connect('/ws/run/camera_latency')
    await ws.receive_json()                                                  # start
    await ws.send_str('{"type": "note", "text": "please \\"stop\\" soon"}')  # contains "stop" but is not a stop
    await ws.send_str('not json "stop"')
    await asyncio.sleep(0.3)
    assert not c.server.app[server.SSH].runs[0].stopped
    await ws.send_json({'type': 'stop'})
    msgs = [json.loads(m.data) async for m in ws]
    assert msgs[-1]['type'] == 'exit' and msgs[-1]['stopped'] is True


def test_pyw_logging_rotates_and_silences_access_log(tmp_path):
    import logging
    from logging.handlers import RotatingFileHandler
    import server as srv
    root = logging.getLogger()
    saved = (root.handlers[:], root.level, logging.getLogger('aiohttp.access').level)
    root.handlers.clear()
    try:
        h = srv.setup_logging(True, root=str(tmp_path))
        assert isinstance(h, RotatingFileHandler) and h.maxBytes == 1_000_000 and h.backupCount == 3
        assert h.baseFilename == str(tmp_path / 'logs' / 'panel.log')
        assert logging.getLogger('aiohttp.access').level == logging.WARNING
        logging.getLogger('panel.test').info('hello')
        h.flush()
        assert 'hello' in (tmp_path / 'logs' / 'panel.log').read_text(encoding='utf-8')
    finally:
        for x in root.handlers[:]:
            root.removeHandler(x)
            x.close()
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
        logging.getLogger('aiohttp.access').setLevel(saved[2])


# ---- /skill: long timeout, /stop stays fast; /local/quit --------------------------------------------------------
async def test_skill_uses_its_own_long_timeout(make, bridge):
    c = await make(bridge_timeout=0.4, skill_timeout=6.0)        # normal requests give up after 0.4 s, skills after 6 s
    bridge.skill_seconds = 1.2
    t0 = time.monotonic()
    r = await c.post('/api/skill', json={'name': 'goto', 'arg': 'zone_2'})
    assert r.status == 200 and (await r.json())['ok'] is True
    assert time.monotonic() - t0 > 1.0                           # it really waited longer than the normal timeout
    bridge.delay['/bag/list'] = 1.0
    r = await c.get('/api/bag/list')                              # ... which a normal request would not have survived
    assert r.status == 502


async def test_skill_timeout_is_still_a_timeout(make, bridge):
    c = await make(skill_timeout=0.3)
    bridge.skill_seconds = 1.5
    r = await c.post('/api/skill', json={'name': 'goto', 'arg': 'home'})
    assert r.status == 502 and 'not reachable' in (await r.json())['error']


async def test_stop_is_answered_while_a_skill_is_pending(make, bridge):
    c = await make(skill_timeout=10.0)
    bridge.skill_seconds = 2.5
    skill = asyncio.ensure_future(c.post('/api/skill', json={'name': 'scan_zone', 'arg': ''}))
    await asyncio.sleep(0.5)
    assert not skill.done()
    t0 = time.monotonic()
    r = await c.post('/api/stop', json={})
    assert r.status == 200 and time.monotonic() - t0 < 1.0       # did not wait for the skill
    assert ('/stop', {}) in bridge.calls and not skill.done()
    r = await skill
    assert (await r.json())['ok'] is True


async def test_local_quit_closes_pages_and_calls_quit_fn(make, bridge):
    quits = []
    c = await make(quit_fn=lambda: quits.append(1), quit_delay=0.1)
    ws = await c.ws_connect('/ws')
    await wait_for(ws, lambda m: m['type'] == 'status')
    calls_before = list(bridge.calls)
    r = await c.post('/local/quit', json={})
    assert r.status == 200 and (await r.json())['ok'] is True
    got = await collect(ws, 1.0, ('quit', 'toast'))
    assert [m['type'] for m in got][:2] == ['quit', 'toast'] and got[1]['text'] == 'Panel closed'
    assert quits == [1]
    assert bridge.calls == calls_before                           # nothing was sent to the robot (no /stop, no /down)
    assert ('/stop', {}) not in bridge.calls


async def test_local_quit_refuses_other_web_sites(make):
    quits = []
    c = await make(quit_fn=lambda: quits.append(1), quit_delay=0.05)
    for h in ({'Origin': 'http://evil.example'}, {'Host': 'evil.example'}):
        r = await c.post('/local/quit', json={}, headers=h)
        assert r.status == 403
    await asyncio.sleep(0.3)
    assert quits == []


def test_local_quit_really_stops_the_server(tmp_path):
    """Start the real server.py, POST /local/quit the way "Close panel.bat" does, and see the process end by itself."""
    import socket
    import subprocess
    with socket.socket() as sk:
        sk.bind(('127.0.0.1', 0))
        port = sk.getsockname()[1]
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'robot': '127.0.0.1', 'token': 'test'}))
    env = dict(os.environ, ROBOT_PANEL_CFG=str(cfg))
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    proc = subprocess.Popen([sys.executable, os.path.join(root, 'server.py'), '--robot', '127.0.0.1', '--port', str(port),
                             '--no-browser'], env=env, cwd=str(tmp_path), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        import urllib.request
        end = time.monotonic() + 15
        while time.monotonic() < end:
            try:
                urllib.request.urlopen(f'http://localhost:{port}/local/config', timeout=1).read()
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise AssertionError('server did not start')
        req = urllib.request.Request(f'http://localhost:{port}/local/quit', method='POST', data=b'')
        assert json.loads(urllib.request.urlopen(req, timeout=5).read())['ok'] is True
        assert proc.wait(timeout=15) is not None                  # it ends on its own
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
