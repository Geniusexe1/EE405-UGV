"""Stand-in for panel.ssh.RobotSSH: no network. Used by the tests and for checking the page with the fake bridge.

It knows one password ("test-pass" unless told otherwise), hands out the fake bridge's token, "runs" the check
scripts by printing canned lines and "copies" bags by writing two small files.
"""
import asyncio
import os
import queue
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from panel.ssh import SSHError, valid_bag_name  # noqa: E402

CANNED = {
    'arm_check': ['arm check: reading battery and servos (moves nothing)', 'battery 11.9 V',
                  'servo 1  commanded 500  actual 498  err -2  7.4 V  35 C', 'servo 2  commanded 620  actual 617  err -3  7.4 V  36 C',
                  'servo 3  commanded 180  actual 186  err +6  7.3 V  38 C', 'servo 4  commanded 400  actual 401  err +1  7.4 V  34 C',
                  'servo 5  commanded 500  actual 500  err 0  7.4 V  33 C', 'floor height seen by the arm camera: +3 mm (tilt 0.4 deg)',
                  'OK: the arm is where the model says'],
}


class FakeRun:
    def __init__(self, name, cmd, delay, fail):
        self.name, self.cmd, self.delay, self.fail = name, cmd, delay, fail
        self.code, self.stopped = None, False

    async def lines(self):
        lines = CANNED.get(self.name) or [f'{self.name}: step {i} of 40' for i in range(1, 41)]
        for ln in lines:
            if self.stopped:
                yield 'line', '^C'
                self.code = 130
                return
            await asyncio.sleep(self.delay)
            yield 'line', ln
        if self.fail:
            yield 'error', self.fail
            return
        self.code = 0

    def stop(self):
        self.stopped = True


CR, CRLF = bytes([13]), bytes([13, 10])


class FakeShell:
    """A terminal pane's shell: shows a prompt, echoes what is typed (CR -> CRLF) and answers each line with the
    prompt again. `exit` ends it. Same blocking interface as panel.ssh.PtyShell."""

    def __init__(self, cols, rows):
        self.size, self.sent, self.resizes, self.closed = (cols, rows), [], [], False
        self._q = queue.Queue()
        self._q.put(b'ubuntu@robot:~$ ')

    def recv(self, n):
        data = self._q.get()
        if data is None:
            self._q.put(None)                               # every later recv ends too
            return b''
        return data

    def send(self, data):
        if self.closed:
            raise OSError('closed')
        self.sent.append(data)
        out = data.replace(CR, CRLF)
        if CR in data:
            if b'exit' in b''.join(self.sent[-6:]):
                self._q.put(out + b'logout' + CRLF)
                self._q.put(None)
                return
            out += b'ubuntu@robot:~$ '
        self._q.put(out)

    def resize(self, cols, rows):
        self.size = (cols, rows)
        self.resizes.append((cols, rows))

    def close(self):
        self.closed = True
        self._q.put(None)


class FakeSSH:
    def __init__(self, password='test-pass', token='test', delay=0.05):
        self.password, self.token, self.delay = password, token, delay
        self.calls = []                 # (what, host): the password is never recorded
        self.runs = []
        self.fail_run = None
        self.shells = []

    def _check(self, password):
        if password != self.password:
            raise SSHError('the robot refused the password for ubuntu@robot')

    async def start_bridge(self, host, password):
        self.calls.append(('start', host))
        await asyncio.sleep(0.05)
        self._check(password)
        return self.token

    async def restart_bridge(self, host, password):
        self.calls.append(('restart', host))
        await asyncio.sleep(0.05)
        self._check(password)
        return self.token

    def run(self, host, password, cmd):
        self.calls.append(('run', host))
        name = next((n for script, n in (('arm_check.py', 'arm_check'), ('calib_camera_latency.py', 'camera_latency'),
                                         ('asr_selftest.py', 'asr_selftest')) if script in cmd), 'run')
        r = FakeRun(name, cmd, self.delay, self.fail_run)
        self.runs.append(r)
        return r

    def open_shell(self, host, password, cols=80, rows=24):
        """Blocking, like the real one (the server calls it in a thread)."""
        self.calls.append(('shell', host))
        self._check(password)
        sh = FakeShell(cols, rows)
        self.shells.append(sh)
        return sh

    async def copy_bag(self, host, password, name, dest_root):
        self.calls.append(('copy', host))
        if not valid_bag_name(name):
            raise ValueError('bad bag name')
        self._check(password)
        await asyncio.sleep(0.3)
        d = os.path.join(dest_root, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'metadata.yaml'), 'w') as f:
            f.write('rosbag2_bagfile_information: {}\n')
        with open(os.path.join(d, name + '_0.mcap'), 'wb') as f:
            f.write(b'\0' * 2048)
        return 2, 2048 + 32
