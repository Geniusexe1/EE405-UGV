"""Terminal panes: the shell pump (no network) and /ws/term against FakeSSH."""
import asyncio
import json
import os
import sys
import threading
import time

import pytest
from aiohttp import WSMsgType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'test'))
from test_server import bridge, make  # noqa: E402,F401  (fixtures)
from fake_ssh import FakeShell, FakeSSH  # noqa: E402
from panel import ssh as sshmod, term  # noqa: E402


async def collect_text(pump, want, timeout=3.0):
    """Read from a pump until `want` appears in what came out."""
    got = b''
    async def go():
        nonlocal got
        async for ch in pump.chunks():
            got += ch
            if want in got:
                return
    try:
        await asyncio.wait_for(go(), timeout)
    except asyncio.TimeoutError:
        pass
    return got


def test_clamp_size():
    assert term.clamp_size('120', '40') == (120, 40)
    assert term.clamp_size('x', None) == (80, 24)
    assert term.clamp_size('9999', '9999') == (500, 200)
    assert term.clamp_size('1', '0') == (10, 2)


async def test_pump_echoes_and_resizes_without_blocking_the_loop():
    sh = FakeShell(80, 24)
    pump = term.ShellPump(sh)
    assert b'$ ' in await collect_text(pump, b'$ ')
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1
    t = asyncio.ensure_future(ticker())
    pump.write(b'ls\r')
    out = await collect_text(pump, b'ls\r\n')
    pump.resize(132, 43)
    await asyncio.sleep(0.2)
    t.cancel()
    assert b'ls\r\n' in out and sh.sent == [b'ls\r'] and sh.resizes == [(132, 43)]
    assert ticks > 5                                               # the loop kept running
    pump.close()


async def test_pump_ends_when_the_shell_ends_and_closes_once():
    sh = FakeShell(80, 24)
    pump = term.ShellPump(sh)
    pump.write(b'exit\r')
    out = await asyncio.wait_for(collect_text(pump, b'never'), 3)
    assert b'logout' in out                                        # chunks() ended by itself at EOF
    pump.close()
    pump.close()                                                   # twice is fine
    await asyncio.sleep(0.1)
    assert sh.closed


async def test_pump_close_unblocks_a_stuck_reader_and_ends_chunks():
    class Stuck:
        def __init__(self):
            self.ev = threading.Event()
            self.closed = False

        def recv(self, n):
            self.ev.wait(5)
            return b''

        def send(self, d):
            pass

        def resize(self, c, r):
            pass

        def close(self):
            self.closed = True                                     # a dead link: recv() does NOT return
    sh = Stuck()
    pump = term.ShellPump(sh)
    asyncio.get_running_loop().call_later(0.1, pump.close)
    t0 = time.monotonic()
    async for _ in pump.chunks():
        pass
    assert time.monotonic() - t0 < 1.5
    await asyncio.sleep(0.1)
    assert sh.closed
    sh.ev.set()


async def test_pump_flow_control_keeps_memory_bounded():
    class Flood:
        def __init__(self):
            self.sent = 0

        def recv(self, n):
            self.sent += 32768
            return b'x' * 32768

        def send(self, d):
            pass

        def resize(self, c, r):
            pass

        def close(self):
            pass
    sh = Flood()
    pump = term.ShellPump(sh)
    await asyncio.sleep(0.5)                                       # nobody reads: the reader must wait, not balloon
    assert sh.sent <= term.HIGH_WATER + 2 * 32768
    n = 0
    async for ch in pump.chunks():
        n += len(ch)
        if n > 3 * term.HIGH_WATER:
            break
    pump.close()


# ---- the PtyShell wrapper (paramiko channel stub) ------------------------------------------------------------
def test_pty_shell_maps_to_channel_calls():
    calls = []

    class Chan:
        def recv(self, n): calls.append(('recv', n)); return b'abc'
        def sendall(self, d): calls.append(('sendall', d))
        def resize_pty(self, width, height): calls.append(('resize', width, height))
        def close(self): calls.append(('chan.close',))

    class Client:
        def close(self): calls.append(('client.close',))
    sh = sshmod.PtyShell(Client(), Chan())
    assert sh.recv(10) == b'abc'
    sh.send(b'x')
    sh.resize(100, 30)
    sh.close()
    assert calls == [('recv', 10), ('sendall', b'x'), ('resize', 100, 30), ('chan.close',), ('client.close',)]


# ---- /ws/term ---------------------------------------------------------------------------------------------------------
async def connect_pw(c):
    r = await c.post('/api/connect', json={'host': '127.0.0.1', 'password': 'test-pass'})
    assert r.status == 200


async def read_until(ws, want, timeout=3.0):
    got = b''
    end = time.monotonic() + timeout
    while want not in got and time.monotonic() < end:
        try:
            m = await ws.receive(timeout=max(0.01, end - time.monotonic()))
        except asyncio.TimeoutError:
            break
        if m.type == WSMsgType.BINARY:
            got += m.data
        elif m.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING):
            break
    return got


async def first_json(ws):
    m = await ws.receive(timeout=3)
    assert m.type == WSMsgType.TEXT
    return json.loads(m.data)


async def test_term_needs_the_password(make):
    ssh = FakeSSH()
    c = await make(ssh=ssh)
    ws = await c.ws_connect('/ws/term?cols=100&rows=30')
    m = await first_json(ws)
    assert m['type'] == 'error' and 'password' in m['text']
    assert (await ws.receive(timeout=3)).type in (WSMsgType.CLOSE, WSMsgType.CLOSED)
    assert ssh.shells == []


async def test_term_echoes_what_is_typed_and_resizes(make):
    ssh = FakeSSH()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ws = await c.ws_connect('/ws/term?cols=100&rows=30')
    assert (await first_json(ws))['type'] == 'ready'
    assert b'$ ' in await read_until(ws, b'$ ')
    assert ssh.shells[0].size == (100, 30)                         # started with the pane's size
    await ws.send_bytes(b'ros2 topic list')                        # typed, NO Enter
    out = await read_until(ws, b'topic list')
    assert b'ros2 topic list' in out and b'\r\n' not in out
    await ws.send_bytes(b'\r')
    assert b'$ ' in await read_until(ws, b'$ ')
    await ws.send_str(json.dumps({'type': 'resize', 'cols': 150, 'rows': 50}))
    await ws.send_str(json.dumps({'type': 'resize', 'cols': 'x'}))     # garbage is ignored
    await ws.send_str('not json')
    for _ in range(50):
        if ssh.shells[0].resizes:
            break
        await asyncio.sleep(0.05)
    assert ssh.shells[0].resizes == [(150, 50)]
    await ws.close()


async def test_closing_the_pane_closes_the_channel(make):
    ssh = FakeSSH()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ws = await c.ws_connect('/ws/term')
    assert (await first_json(ws))['type'] == 'ready'
    await ws.close()
    for _ in range(60):
        if ssh.shells[0].closed:
            break
        await asyncio.sleep(0.05)
    assert ssh.shells[0].closed


async def test_shell_ending_tells_the_page(make):
    ssh = FakeSSH()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ws = await c.ws_connect('/ws/term')
    assert (await first_json(ws))['type'] == 'ready'
    await ws.send_bytes(b'exit\r')
    seen = []
    end = time.monotonic() + 3
    while time.monotonic() < end:
        m = await ws.receive(timeout=max(0.01, end - time.monotonic()))
        if m.type == WSMsgType.TEXT:
            seen.append(json.loads(m.data))
        if m.type in (WSMsgType.CLOSE, WSMsgType.CLOSED):
            break
    assert {'type': 'exit'} in seen


async def test_wrong_password_and_too_many_panes(make, monkeypatch):
    ssh = FakeSSH()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ssh.password = 'changed'                                       # robot password changed since: login now fails
    ws = await c.ws_connect('/ws/term')
    m = await first_json(ws)
    assert m['type'] == 'error' and 'refused the password' in m['text'] and 'changed' not in m['text']
    ssh.password = 'test-pass'
    monkeypatch.setattr(term, 'MAX_TERMS', 2)
    import server
    monkeypatch.setattr(server.termmod, 'MAX_TERMS', 2)
    a = await c.ws_connect('/ws/term')
    b = await c.ws_connect('/ws/term')
    assert (await first_json(a))['type'] == 'ready' and (await first_json(b))['type'] == 'ready'
    third = await c.ws_connect('/ws/term')
    m = await first_json(third)
    assert m['type'] == 'error' and 'too many' in m['text'].lower()
    await a.close()
    await b.close()


async def test_term_blocking_login_does_not_freeze_the_loop(make):
    class Slow(FakeSSH):
        def open_shell(self, host, password, cols=80, rows=24):
            time.sleep(0.6)                                        # a slow SSH login (blocking, like paramiko)
            return super().open_shell(host, password, cols, rows)
    ssh = Slow()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ws_task = asyncio.ensure_future(c.ws_connect('/ws/term'))
    await asyncio.sleep(0.05)
    t0 = time.monotonic()
    r = await c.get('/local/config')                               # answered while the login is still in progress
    assert r.status == 200 and time.monotonic() - t0 < 0.3
    ws = await ws_task
    assert (await first_json(ws))['type'] == 'ready'
    await ws.close()


async def test_login_finishing_after_the_page_left_closes_the_shell(make):
    class Slow(FakeSSH):
        def open_shell(self, host, password, cols=80, rows=24):
            time.sleep(0.5)
            return super().open_shell(host, password, cols, rows)
    ssh = Slow()
    c = await make(ssh=ssh)
    await connect_pw(c)
    ws = await c.ws_connect('/ws/term')
    await ws.close()                                               # leave before the login is done
    for _ in range(60):
        if ssh.shells and ssh.shells[0].closed:
            break
        await asyncio.sleep(0.05)
    assert ssh.shells and ssh.shells[0].closed
