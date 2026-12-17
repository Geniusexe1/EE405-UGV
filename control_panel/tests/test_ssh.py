import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from panel import ssh  # noqa: E402


def test_token_parse():
    assert ssh.parse_token('bridge started (PID 4242)\naddresses: 10.249.39.150 172.17.0.1   port 8770   '
                           'token 0123abcd4567ef89\n') == '0123abcd4567ef89'
    assert ssh.parse_token('bridge already running (PID 12) on port 8770, token deadbeefcafe0011') == \
        'deadbeefcafe0011'
    assert ssh.parse_token('bridge FAILED to start, see ~/panel_logs/bridge.log') is None
    assert ssh.parse_token('token abc') is None                     # too short / not hex
    assert ssh.parse_token('') is None
    assert ssh.mask('x token 0123abcd4567ef89 y', '0123abcd4567ef89') == 'x token •••• y'


def test_run_whitelist_rejects_unknown():
    for bad in ('rm -rf ~', 'arm_check; reboot', '', '../arm_check', 'ARM_CHECK'):
        with pytest.raises(ValueError):
            ssh.command_for(bad)
    cmd = ssh.command_for('arm_check')
    assert 'scripts/arm_check.py' in cmd and '--table' not in cmd
    assert '--table 0.165' in ssh.command_for('arm_check_table')
    assert 'calib_camera_latency.py' in ssh.command_for('camera_latency')
    assert 'asr_selftest.py' in ssh.command_for('asr_selftest')
    assert cmd.startswith("zsh -ic '") and cmd.endswith("'")       # needs the ROS env, like the start script
    assert set(ssh.RUNS) >= {'arm_check', 'arm_check_table', 'camera_latency', 'asr_selftest'}
    assert 'arm_calib.py' in ssh.GUIDED_CALIB and 'arm_calib' not in ssh.RUNS   # typed in a console, never run here


def test_bag_name_validation():
    for good in ('20261211_120000', '20261211_120000_demo-1'):
        assert ssh.valid_bag_name(good)
    for bad in ('', '..', '../x', 'a/b', 'a b', 'x;rm', '.hidden', 'a\\b', 'é' * 300):
        assert not ssh.valid_bag_name(bad)


def test_token_parse_takes_the_last_match():
    out = ('bridge stopped (was token 1111aaaa2222bbbb)\n'
           'bridge started (PID 9)   port 8770   token 3333cccc4444dddd\n')
    assert ssh.parse_token(out) == '3333cccc4444dddd'


# ---- RemoteRun.stop() must never block (it is called on the asyncio event loop) ----------------------------------
import asyncio  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402


class _Chan:
    def __init__(self):
        self.closed, self.sent = False, []

    def get_pty(self, **kw): pass
    def exec_command(self, cmd): pass
    def send(self, b): self.sent.append(b)
    def close(self): self.closed = True
    def recv(self, n): return b''
    def exit_status_ready(self): return True
    def recv_exit_status(self): return 0


class _Transport:
    """open_session blocks (a hung link) until `release` is set, like a robot that stopped answering."""
    def __init__(self):
        self.entered, self.release, self.timeout, self.chan = threading.Event(), threading.Event(), 'unset', _Chan()

    def open_session(self, timeout=None):
        self.timeout = timeout
        self.entered.set()
        self.release.wait(10)
        return self.chan


class _Client:
    def __init__(self, tr): self.tr, self.closed = tr, False
    def get_transport(self): return self.tr
    def close(self): self.closed = True


class _HangingSSH:
    def __init__(self):
        self.tr = _Transport()
        self.client = _Client(self.tr)

    def connect(self, host, password):
        return self.client


def test_remote_run_stop_returns_at_once_while_the_channel_opens():
    fake = _HangingSSH()
    run = ssh.RemoteRun(fake, 'h', 'pw', 'cmd')
    items = []
    t = threading.Thread(target=run._work, args=(items.append,), daemon=True)
    t.start()
    assert fake.tr.entered.wait(2)                       # the worker is stuck inside open_session
    t0 = time.perf_counter()
    run.stop()
    assert time.perf_counter() - t0 < 0.2                # the old code waited here until open_session returned
    assert run.stopped
    fake.tr.release.set()                                # the link comes back: the worker must notice and clean up
    t.join(3)
    assert not t.is_alive()
    assert items[-1] == ('end', None)
    assert fake.tr.timeout == ssh.OPEN_TIMEOUT and ssh.OPEN_TIMEOUT <= 10   # open_session has a timeout
    assert fake.tr.chan.closed and fake.client.closed


async def test_remote_run_stop_does_not_freeze_the_event_loop():
    fake = _HangingSSH()
    run = ssh.RemoteRun(fake, 'h', 'pw', 'cmd')

    async def consume():
        return [x async for x in run.lines()]
    task = asyncio.ensure_future(consume())
    await asyncio.to_thread(fake.tr.entered.wait, 2)
    t0 = time.perf_counter()
    run.stop()
    assert time.perf_counter() - t0 < 0.2
    fake.tr.release.set()
    assert await asyncio.wait_for(task, 3) == []
