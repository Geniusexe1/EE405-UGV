"""SSH to the robot (paramiko): start / restart the panel bridge, run whitelisted check scripts, copy bags.

The caller passes the SSH password in for each call. This module never stores it, logs it or puts it in an
error message. Every paramiko call is blocking, so the async helpers run it in a worker thread.
Host keys: trust on first use, kept in `known_hosts` (a different key later is refused with a clear message).
"""
import asyncio
import os
import posixpath
import re
import shutil
import socket
import stat
import threading

USER = 'ubuntu'
SCRIPTS = '~/ros2_ws/src/demo_mission/scripts'
START_SCRIPT = SCRIPTS + '/start_panel_bridge.sh'
GUIDED_CALIB = 'python3 ~/ros2_ws/src/demo_mission/scripts/arm_calib.py'
TOKEN_RE = re.compile(r'token\s+([0-9a-f]{8,})')            # same as the v1 tkinter panel
BAG_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,120}')
OPEN_TIMEOUT = 10.0                                         # s to open the channel on the robot
MARK = '__panel_run__'                                      # printed after the login banner of `zsh -i`
ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Za-z0-9]|\x1b[=>]')

# The only commands /ws/run/<name> can start (run from ~/ros2_ws/src/demo_mission with the ROS env).
RUNS = {
    'arm_check': 'python3 -u scripts/arm_check.py',
    'arm_check_table': 'python3 -u scripts/arm_check.py --table 0.165',
    'camera_latency': 'python3 -u scripts/calib_camera_latency.py',
    'asr_selftest': 'python3 -u scripts/asr_selftest.py --quick',
    'asr_selftest_full': 'python3 -u scripts/asr_selftest.py',
}


class SSHError(Exception):
    """A plain-English reason, safe to show on the page (never contains the password)."""


def parse_token(text):
    """The LAST token in the output (a restart prints the old bridge's line before the new one)."""
    found = TOKEN_RE.findall(text or '')
    return found[-1] if found else None


def mask(text, token):
    return text.replace(token, '••••') if token else text


def valid_bag_name(name):
    return isinstance(name, str) and BAG_NAME_RE.fullmatch(name) is not None


def command_for(name):
    """Whitelisted run name -> the exact remote command line. Anything else is a ValueError."""
    if not isinstance(name, str) or name not in RUNS:
        raise ValueError(f'unknown run {name!r}')
    return ("zsh -ic 'source ~/ros2_ws/install/setup.zsh >/dev/null 2>&1; cd ~/ros2_ws/src/demo_mission && echo "
            + MARK + " && exec " + RUNS[name] + "'")


def clean_line(raw):
    """Bytes from a pty line -> text: no colour codes, and a progress line keeps only its last redraw."""
    text = ANSI_RE.sub('', raw.decode('utf-8', 'replace'))
    if '\r' in text:
        text = text.rstrip('\r').rsplit('\r', 1)[-1]
    return text


class RemoteRun:
    """One remote command on a pseudo terminal. `async for kind, text in run.lines()` gives ('line', text) and
    ('error', reason); afterwards `code` is the exit status (None if it was cut off). `stop()` sends Ctrl-C,
    then hangs up after 3 s (SIGHUP to whatever is left)."""

    def __init__(self, ssh, host, password, cmd):
        self._ssh, self._host, self._pw, self.cmd = ssh, host, password, cmd
        self.code = None
        self.stopped = False
        self._chan = self._client = None
        self._lock = threading.Lock()                       # guards the fields only: never held across network I/O
        self._done = threading.Event()

    def _work(self, put):
        try:
            client = self._ssh.connect(self._host, self._pw)
            self._pw = None                                 # not needed any more
            with self._lock:
                self._client = client
                if self.stopped:
                    return
            # the blocking channel setup runs OUTSIDE the lock: stop() (called on the event loop) must never wait
            # for it. stop() closes the client, which makes these calls fail at once.
            chan = client.get_transport().open_session(timeout=OPEN_TIMEOUT)
            try:
                chan.get_pty(term='dumb', width=160, height=48)
                chan.exec_command(self.cmd)
            except BaseException:
                chan.close()
                raise
            with self._lock:
                late = self.stopped
                if not late:
                    self._chan = chan
            if late:                                        # stopped while the channel was being set up
                chan.close()
                return
            buf = b''
            quiet = MARK in self.cmd                        # hide the robot's .zshrc banner until the marker
            mark = MARK.encode()

            def emit(raw):
                nonlocal quiet
                if quiet:
                    quiet = raw.strip() != mark
                    return
                put(('line', clean_line(raw)))
            while True:
                data = chan.recv(4096)
                if not data:
                    break
                buf += data
                *done, buf = re.split(rb'\r?\n', buf)
                for ln in done:
                    emit(ln)
                if len(buf) > 65536:                        # no newline for a long time: flush anyway
                    emit(buf)
                    buf = b''
            if buf:
                emit(buf)
            if chan.exit_status_ready() or not self.stopped:
                self.code = chan.recv_exit_status()
        except SSHError as e:
            put(('error', str(e)))
        except Exception as e:                              # noqa: BLE001 (shown on the page, then logged)
            if not self.stopped:
                put(('error', f'the run broke off ({type(e).__name__}: {e})'))
        finally:
            self._done.set()
            self._hangup()
            put(('end', None))

    async def lines(self):
        loop = asyncio.get_running_loop()
        q = asyncio.Queue()
        threading.Thread(target=self._work, args=(lambda item: loop.call_soon_threadsafe(q.put_nowait, item),),
                         daemon=True).start()
        while True:
            kind, text = await q.get()
            if kind == 'end':
                return
            yield kind, text

    def stop(self):
        """Ask the script to stop. Returns at once (safe on the event loop): the Ctrl-C and the later hang-up
        happen on a daemon thread, because a dead link can make them block."""
        with self._lock:
            if self.stopped:
                return
            self.stopped = True
            chan = self._chan
        threading.Thread(target=self._stop_work, args=(chan,), daemon=True).start()

    def _stop_work(self, chan):
        if chan is not None:
            try:
                chan.send(b'\x03')                          # Ctrl-C on the pty = SIGINT to the script
            except Exception:                               # noqa: BLE001
                pass
            if self._done.wait(3.0):                        # it ended by itself
                return
        self._hangup()                                      # no channel yet, or it ignored Ctrl-C: SIGHUP / abort

    def _hangup(self):
        with self._lock:
            chan, client, self._chan, self._client = self._chan, self._client, None, None
        for x in (chan, client):
            try:
                if x is not None:
                    x.close()
            except Exception:                               # noqa: BLE001
                pass


class PtyShell:
    """An interactive login shell on a pseudo terminal (one terminal pane). Every call blocks, so panel.term's
    ShellPump runs them on threads. close() from another thread makes a blocked recv() return."""

    def __init__(self, client, chan):
        self.client, self.chan = client, chan

    def recv(self, n):
        return self.chan.recv(n)                            # b'' when the shell has ended

    def send(self, data):
        self.chan.sendall(data)

    def resize(self, cols, rows):
        self.chan.resize_pty(width=cols, height=rows)

    def close(self):
        for x in (self.chan, self.client):
            try:
                x.close()
            except Exception:                               # noqa: BLE001
                pass


class RobotSSH:
    def __init__(self, known_hosts=None, user=USER, port=22, timeout=10.0):
        self.known_hosts, self.user, self.port, self.timeout = known_hosts, user, port, timeout

    # ---- blocking core ----------------------------------------------------------------------------------
    def connect(self, host, password):
        import paramiko                                     # imported late: the panel runs without it (token only)
        c = paramiko.SSHClient()
        if self.known_hosts and os.path.exists(self.known_hosts):
            try:
                c.load_host_keys(self.known_hosts)
            except (OSError, paramiko.SSHException):
                pass
        c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(host, self.port, username=self.user, password=password, timeout=self.timeout,
                      banner_timeout=self.timeout, auth_timeout=self.timeout, look_for_keys=False,
                      allow_agent=False)
        except paramiko.BadHostKeyException:
            c.close()
            raise SSHError(f'the robot at {host} shows a different SSH key than last time. If it was reinstalled, '
                           f'delete its line in {self.known_hosts} and connect again.') from None
        except paramiko.AuthenticationException:
            c.close()
            raise SSHError(f'the robot refused the password for {self.user}@{host}') from None
        except (socket.timeout, TimeoutError):
            c.close()
            raise SSHError(f'no answer from {host} on SSH: is the robot on, and is this its address?') from None
        except (OSError, paramiko.SSHException) as e:
            c.close()
            raise SSHError(f'SSH to {host} failed: {e}') from None
        if self.known_hosts:
            try:
                c.save_host_keys(self.known_hosts)
            except OSError:
                pass
        return c

    def exec_text(self, host, password, cmd, timeout=45.0):
        """-> (exit code, stdout + stderr text)."""
        c = self.connect(host, password)
        try:
            _, out, err = c.exec_command(cmd, timeout=timeout)
            text = out.read().decode('utf-8', 'replace') + err.read().decode('utf-8', 'replace')
            return out.channel.recv_exit_status(), text
        except (socket.timeout, TimeoutError):
            raise SSHError(f'the robot did not finish "{cmd.split()[0]}" within {int(timeout)} s') from None
        finally:
            c.close()

    def _bridge(self, host, password, cmd):
        _, text = self.exec_text(host, password, cmd)
        token = parse_token(text)
        if not token:
            tail = ' '.join(text.strip().splitlines()[-3:])[-300:]
            raise SSHError('the bridge did not start' + (f': {tail}' if tail else ''))
        return token

    def open_shell(self, host, password, cols=80, rows=24):
        """Blocking: log in and start an interactive shell (xterm-256color) -> PtyShell."""
        c = self.connect(host, password)
        try:
            t = c.get_transport()
            t.set_keepalive(30)
            chan = t.open_session(timeout=OPEN_TIMEOUT)
            chan.get_pty(term='xterm-256color', width=cols, height=rows)
            chan.invoke_shell()
            chan.settimeout(None)
        except Exception as e:                              # noqa: BLE001
            c.close()
            raise SSHError(f'could not open a terminal on the robot ({type(e).__name__})') from None
        return PtyShell(c, chan)

    def get_dir(self, host, password, remote, local):
        """Copy a remote directory (relative to the robot home) into `local` (made fresh). -> (files, bytes)."""
        c = self.connect(host, password)
        part = local + '.partial'
        shutil.rmtree(part, ignore_errors=True)
        n = size = 0
        try:
            sftp = c.open_sftp()
            sftp.get_channel().settimeout(30)               # a dead link must not hang the copy for ever

            def walk(r, dst):
                nonlocal n, size
                os.makedirs(dst, exist_ok=True)
                for a in sftp.listdir_attr(r):
                    name = a.filename
                    if name in ('.', '..') or not re.fullmatch(r'[\w.\-]+', name):
                        continue                            # never write outside the target folder
                    if stat.S_ISDIR(a.st_mode or 0):
                        walk(posixpath.join(r, name), os.path.join(dst, name))
                    elif stat.S_ISREG(a.st_mode or 0):
                        sftp.get(posixpath.join(r, name), os.path.join(dst, name))
                        n, size = n + 1, size + (a.st_size or 0)
            try:
                walk(remote, part)
            except FileNotFoundError:
                raise SSHError(f'{remote} is not on the robot any more') from None
            except OSError as e:
                raise SSHError(f'copy failed: {e}') from None
            shutil.rmtree(local, ignore_errors=True)
            os.replace(part, local)
            return n, size
        finally:
            shutil.rmtree(part, ignore_errors=True)
            c.close()

    # ---- async API (what server.py uses) -----------------------------------------------------------------
    async def start_bridge(self, host, password):
        """Start the bridge if it is not running (idempotent) -> its token."""
        return await asyncio.to_thread(self._bridge, host, password, START_SCRIPT + ' </dev/null')

    async def restart_bridge(self, host, password):
        return await asyncio.to_thread(self._bridge, host, password,
                                       f'{START_SCRIPT} stop; sleep 2; {START_SCRIPT} </dev/null')

    def run(self, host, password, cmd):
        return RemoteRun(self, host, password, cmd)

    async def copy_bag(self, host, password, name, dest_root):
        if not valid_bag_name(name):
            raise ValueError('bad bag name')
        return await asyncio.to_thread(self.get_dir, host, password, 'bags/' + name, os.path.join(dest_root, name))
