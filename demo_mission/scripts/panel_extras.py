"""Helpers for panel_bridge.py: process control (stop, force stop), stats sampler, teleop watchdog, arm helpers,
rosbag recording, zone pictures.

Kept separate (and free of rclpy) so it can be tested with plain pytest on the robot.
Only psutil (and PyYAML for the arm poses) is used; no heavy imports.
"""
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time

import psutil

# cmdline substrings that identify the processes of each part of the stack (also when started by hand in a terminal)
PART_PATTERNS = {
    'nav': ['navigation.launch.py', 'nav2', 'amcl', 'controller_server', 'ros_robot_controller', 'lidar', 'depth_cam'],
    'yolo': ['pose_estimation.launch.py', 'yolo_pose_node'],
    # mapping: slam.launch.py also starts the base (controller, lidar, camera), like navigation does
    'slam': ['slam.launch.py', 'slam_toolbox', 'ros_robot_controller', 'lidar', 'depth_cam'],
    'mission': ['mission.launch.py', 'mission_manager', 'skill_server', 'world_model_node', 'vlm_detector',
                'llm_planner', 'tts_node', 'asr_node', 'whisper'],
}

TERM_AFTER = 5.0       # SIGINT, then SIGTERM after 5 s ...
KILL_AFTER = 10.0      # ... and SIGKILL after 10 s
FORCE_GRACE = 3.0      # force stop: SIGINT, wait 3 s, SIGKILL the survivors

# Programs that merely MENTION a node name (editors, grep, ssh sessions, test runners ...): never signalled
NEVER_KILL = frozenset({
    'grep', 'egrep', 'fgrep', 'rg', 'ag', 'vim', 'vi', 'nvim', 'nano', 'emacs', 'code', 'ssh', 'sshd', 'scp', 'sftp',
    'sftp-server', 'tail', 'head', 'less', 'more', 'cat', 'sed', 'awk', 'git', 'pytest', 'py.test', 'pgrep', 'pkill',
    'ps', 'watch', 'tmux', 'screen', 'find', 'xargs', 'plink', 'pscp'})
ARGV_WINDOW = 6        # the executable / script / launch file is among the first few arguments, never deep in a line


def _matches(cmdline, pats):
    """True if a process IS one of the parts, not merely mentions it.

    A pattern must be contained in the basename of argv[0] or of one of the next arguments (script path, node
    executable, `ros2 launch <pkg> <file>`). Options (-x) and arguments with spaces (`bash -c '...'` scripts) never count,
    and programs in NEVER_KILL (grep, vim, ssh ...) never match whatever they are given.
    """
    argv = list(cmdline or [])[:ARGV_WINDOW]
    if any(os.path.basename(a) in NEVER_KILL for a in argv[:3]):
        return False
    for a in argv:
        if a.startswith('-') or any(c.isspace() for c in a):
            continue
        base = os.path.basename(a)
        if any(x in base for x in pats):
            return True
    return False


class InFlight:
    """Per-part 'a stop/restart is already under way' guard, checked and set atomically."""

    def __init__(self):
        self._lock = threading.Lock()
        self._busy = {}

    def claim(self, parts, state):
        """Mark all `parts` busy with `state`. Returns None when claimed, else 'already <state> <part>' (nothing claimed)."""
        with self._lock:
            for k in parts:
                if k in self._busy:
                    return f'already {self._busy[k]} {k}'
            for k in parts:
                self._busy[k] = state
        return None

    def release(self, parts):
        with self._lock:
            for k in parts:
                self._busy.pop(k, None)


def _alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _group_pids(pgid):
    """Live (non-zombie) processes in process group `pgid`."""
    out = []
    for p in psutil.process_iter(['pid']):
        try:
            if os.getpgid(p.pid) == pgid and p.status() != psutil.STATUS_ZOMBIE:
                out.append(p.pid)
        except (psutil.Error, OSError):
            pass
    return out


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_group(pgid, log, on_done=None, term_after=None, kill_after=None):
    """Stop a whole process group in the background: SIGINT, SIGTERM after 5 s, SIGKILL after 10 s (defaults;
    `term_after` / `kill_after` give slower programs, e.g. a bag recorder that must close its file, more time).

    Returns at once; `log(str)` is called as each step is taken, `on_done()` (optional) once it is over.
    Only the given process group is signalled; pgid <= 1 or this process's own group is refused.
    """
    if pgid <= 1 or pgid == os.getpgrp():
        log(f'refusing to stop process group {pgid} (init or our own group)')
        if on_done:
            on_done()
        return

    def run():
        try:
            t0 = time.time()
            _signal_group(pgid, signal.SIGINT)                 # like Ctrl+C in its terminal
            log(f'group {pgid}: SIGINT')
            steps = ((term_after or TERM_AFTER, signal.SIGTERM, 'SIGTERM'), (kill_after or KILL_AFTER, signal.SIGKILL, 'SIGKILL'))
            for after, sig, name in steps:
                while time.time() - t0 < after:
                    if not _group_pids(pgid):
                        log(f'group {pgid}: stopped after {time.time() - t0:.1f} s')
                        return
                    time.sleep(0.1)
                if not _group_pids(pgid):
                    break
                _signal_group(pgid, sig)
                log(f'group {pgid}: still running after {after:.0f} s, sent {name}')
            end = time.time() + 2.0
            while _group_pids(pgid) and time.time() < end:
                time.sleep(0.1)
            log(f'group {pgid}: ' + ('stopped' if not _group_pids(pgid) else 'STILL RUNNING after SIGKILL'))
        finally:
            if on_done:
                on_done()

    threading.Thread(target=run, daemon=True).start()


def _protected():
    """Pids that must never be signalled: us, our ancestors (the shell / ssh session we were started from)."""
    out = {os.getpid()}
    try:
        out |= {a.pid for a in psutil.Process().parents()}
    except psutil.Error:
        pass
    return out


def find_part_pids(part, exclude=frozenset()):
    """PIDs of the processes that ARE `part` (see _matches). Never us, our ancestors, our session, `exclude`, zombies."""
    pats = PART_PATTERNS.get(part) or []
    if not pats:
        return []
    skip = set(exclude) | _protected()
    try:
        my_sid = os.getsid(0)
    except OSError:
        my_sid = None
    out = []
    for p in psutil.process_iter(['pid', 'cmdline', 'status']):
        try:
            if p.info['pid'] in skip or p.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            if my_sid is not None and os.getsid(p.info['pid']) == my_sid:
                continue
            if _matches(p.info['cmdline'], pats):
                out.append(p.info['pid'])
        except (psutil.Error, OSError):
            pass
    return sorted(out)


def force_stop(part, log=None):
    """Kill every matching process of `part`, also ones started by hand: SIGINT, 3 s, SIGKILL survivors.

    Returns the pids that are really gone afterwards; processes that could not be killed are logged, not returned.
    """
    pids = find_part_pids(part)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass
    end = time.time() + FORCE_GRACE
    while time.time() < end and any(_alive(p) for p in pids):
        time.sleep(0.05)
    for pid in pids:
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    end = time.time() + 1.0                                    # SIGKILL cannot be ignored: give the kernel a moment
    while time.time() < end and any(_alive(p) for p in pids):
        time.sleep(0.02)
    survivors = [p for p in pids if _alive(p)]
    if survivors and log:
        log(f'force stop {part}: could not kill {survivors}')
    return [p for p in pids if p not in survivors]


# ====================================================================== Task 2: stats sampler
MODULES = ('nav', 'yolo', 'vision', 'planner', 'ollama', 'mission', 'speech', 'bridge', 'other_ros')
# first match wins; nav / yolo reuse the part patterns (copied at import, so tests may patch PART_PATTERNS freely)
_MODULE_PATTERNS = (
    ('bridge', ['panel_bridge']),
    ('vision', ['vlm_detector']),
    ('planner', ['llm_planner']),
    ('ollama', ['ollama']),
    ('speech', ['tts_node', 'asr_node', 'whisper']),
    ('mission', ['mission.launch.py', 'mission_manager', 'skill_server', 'world_model']),
    ('yolo', list(PART_PATTERNS['yolo'])),
    ('nav', list(PART_PATTERNS['nav'])),
)
YOUNG_S = 30.0         # a process younger than this is classified again each sample (`zsh -ic exec ...` changes its cmdline)
GPU_LOAD = '/sys/devices/platform/gpu.0/load'
THERMAL_GLOB = '/sys/devices/virtual/thermal/thermal_zone*'
_TEMP_ZONES = {'cpu-thermal': 'cpu', 'gpu-thermal': 'gpu', 'soc0-thermal': 'soc'}
MB = 1024 * 1024


def classify(cmdline):
    """Which module of the stack a command line belongs to (one of MODULES), or None (bash, editors, desktop ...)."""
    argv = list(cmdline or [])
    if not argv:
        return None
    for name, pats in _MODULE_PATTERNS:
        if _matches(argv, pats):
            return name
    if os.path.basename(argv[0]) in NEVER_KILL:
        return None
    if any(a.startswith('/opt/ros/') or '/ros2_ws/install/' in a or a == '--ros-args' for a in argv):
        return 'other_ros'
    return None


def _read(path):
    with open(path) as f:
        return f.read().strip()


class StatsSampler:
    """Background thread: per-module CPU / RAM, GPU, temperatures, disk. Cheap: Process objects are cached by pid.

    `battery_fn()` (optional) returns the battery voltage; readings that are not available are None.
    """

    def __init__(self, period=2.0, battery_fn=None):
        self.period = period
        self.battery_fn = battery_fn
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._procs = {}                 # pid -> (psutil.Process, module or None)
        self._latest = {}
        self._zones = None               # [(key, temp file)] found on first use
        self._last_temp = {}

    # ---- thread ----
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name='stats')
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _run(self):
        while True:
            try:
                self.sample()
            except Exception:  # noqa: BLE001  (never let the sampler die)
                pass
            if self._stop.wait(self.period):
                return

    def latest(self):
        with self._lock:
            return json.loads(json.dumps(self._latest))

    # ---- sampling ----
    def _classified(self, pid, now):
        ent = self._procs.get(pid)
        if ent is not None:
            p, mod, born = ent
            if mod is None and now - born > YOUNG_S:
                return p, None
            if mod is not None:
                return p, mod
        try:
            if ent is None:
                p = psutil.Process(pid)
                born = p.create_time()
            mod = classify(p.cmdline())
            if mod:
                p.cpu_percent(None)                      # baseline for the next sample
        except psutil.Error:
            self._procs.pop(pid, None)
            return None, None
        self._procs[pid] = (p, mod, born)
        return p, mod

    def sample(self):
        now = time.time()
        pids = psutil.pids()
        live = set(pids)
        for pid in [k for k in self._procs if k not in live]:
            del self._procs[pid]
        mods = {m: {'cpu': 0.0, 'ram_mb': 0.0, 'procs': 0} for m in MODULES}
        for pid in pids:
            p, mod = self._classified(pid, now)
            if not mod:
                continue
            try:
                with p.oneshot():                            # one read of /proc/<pid>/stat for all of the below
                    if not p.is_running():                   # pid reused by another process: classify it again
                        del self._procs[pid]
                        continue
                    cpu, rss = p.cpu_percent(None), p.memory_info().rss
            except psutil.Error:
                continue
            m = mods[mod]
            m['cpu'] += cpu
            m['ram_mb'] += rss / MB
            m['procs'] += 1
        for m in mods.values():
            m['cpu'], m['ram_mb'] = round(m['cpu'], 1), round(m['ram_mb'], 1)
        vm = psutil.virtual_memory()
        try:
            battery = self.battery_fn() if self.battery_fn else None
        except Exception:  # noqa: BLE001
            battery = None
        data = {'t': round(now, 2), 'modules': mods, 'cpu_total': round(psutil.cpu_percent(None), 1),
                'ram_used_mb': round((vm.total - vm.available) / MB, 1), 'ram_total_mb': round(vm.total / MB, 1),
                'gpu': self._gpu(), 'temps': self._temps(), 'disk_free_mb': int(shutil.disk_usage('/').free / MB),
                'battery_v': None if battery is None else round(float(battery), 2)}
        with self._lock:
            self._latest = data
        return data

    def _gpu(self):
        try:
            return round(float(_read(GPU_LOAD)) / 10.0, 1)
        except (OSError, ValueError):
            return None

    def _temps(self):
        if self._zones is None:
            import glob
            self._zones = []
            for z in sorted(glob.glob(THERMAL_GLOB)):
                try:
                    key = _TEMP_ZONES.get(_read(os.path.join(z, 'type')))
                except OSError:
                    continue
                if key:
                    self._zones.append((key, os.path.join(z, 'temp')))
        out = {'cpu': None, 'gpu': None, 'soc': None}
        for key, path in self._zones:
            try:
                out[key] = round(float(_read(path)) / 1000.0, 1)
                self._last_temp[key] = out[key]
            except (OSError, ValueError):                 # some zones answer EAGAIN now and then: keep the last value
                out[key] = self._last_temp.get(key)
        return out


# ====================================================================== Task 3: teleop watchdog + arm helpers
LIMITS = {'vx': 0.30, 'vy': 0.30, 'wz': 1.0}
TELEOP_TIMEOUT = 0.4
ACTIVE_STATES = frozenset({'EXPLORING', 'PLANNING', 'EXECUTING'})


def parse_state(data):
    """The mission state topic payload as a dict: only a JSON object is kept, anything else (plain text, a JSON string,
    a list, a number) becomes {'state': <the text>} so the code that reads .get() never raises."""
    try:
        st = json.loads(data)
    except (ValueError, TypeError):
        st = None
    return st if isinstance(st, dict) else {'state': data if isinstance(data, str) else str(data)}


def mission_active(state):
    """True while a mission is running (teleop and arm moves are refused then). `state` = the bridge's mission dict."""
    return str((state or {}).get('state', '')).upper() in ACTIVE_STATES


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f'not a number: {v!r}')
    try:
        f = float(v)                                     # 10**400 does not fit a float: OverflowError
    except OverflowError:
        raise ValueError('number too large') from None
    if not math.isfinite(f):
        raise ValueError(f'not a finite number: {v!r}')
    return f


def _clamp(v, lim):
    return max(-lim, min(lim, v))


class JustStopped(Exception):
    """A non-zero drive command arrived right after STOP (a straggler from the browser): refused (HTTP 409)."""


STOP_HOLDOFF = 0.5      # s after /stop during which non-zero /teleop is refused


class TeleopGate:
    """Clamps drive commands and zeroes the wheels when the commands stop coming (a closed browser tab must not drive on).

    `publish(vx, vy, wz)` sends the Twist (injected: no ROS here); `now()` is the clock. Call `tick()` from a fast timer.
    The gate only ever publishes after it was given a command, so it never fights navigation on the same topic.
    """

    def __init__(self, publish, now=time.monotonic, timeout=TELEOP_TIMEOUT, holdoff=STOP_HOLDOFF):
        self._publish, self._now, self.timeout, self.holdoff = publish, now, timeout, holdoff
        self._lock = threading.Lock()
        self._active, self._last = False, 0.0
        self._stopped_at = None
        self._wake, self._thread = threading.Event(), None

    def command(self, vx, vy, wz):
        v = (_clamp(_num(vx), LIMITS['vx']), _clamp(_num(vy), LIMITS['vy']), _clamp(_num(wz), LIMITS['wz']))
        with self._lock:
            if any(v) and self._stopped_at is not None and self._now() - self._stopped_at < self.holdoff:
                raise JustStopped('just stopped: wait a moment before driving again')
            self._publish(*v)
            self._active = any(v)
            self._last = self._now()
            if self._active:
                self._wake.set()
        return v

    def start_watchdog(self, interval=0.05):
        """Run tick() every `interval` s in a thread that sleeps (no CPU at all) while nothing is being driven.

        A permanent 20 Hz ROS timer cost 4 % of a core in the bridge, more than its whole idle budget.
        """
        def run():
            while True:
                self._wake.wait()
                time.sleep(interval)
                self.tick()
                with self._lock:
                    if not self._active:
                        self._wake.clear()
        if self._thread is None:
            self._thread = threading.Thread(target=run, daemon=True, name='teleop-watchdog')
            self._thread.start()
        return self

    def tick(self):
        """Watchdog: after `timeout` s of silence publish zero 3 times and go idle. True if it did."""
        with self._lock:
            if not self._active or self._now() - self._last <= self.timeout:
                return False
            for _ in range(3):
                self._publish(0.0, 0.0, 0.0)
            self._active = False
            return True

    def halt(self):
        """The caller already zeroed the wheels (STOP) or somebody else drives now: just forget the pending watchdog."""
        with self._lock:
            self._active = False

    def stopped(self):
        """STOP was pressed: forget the watchdog and refuse non-zero commands for `holdoff` s (requests the browser had
        already sent can arrive after /stop and would re-arm the wheels). All-zero commands are still accepted."""
        with self._lock:
            self._active = False
            self._stopped_at = self._now()

    def stop(self):
        """Bridge is exiting (the watchdog thread dies with it): if the wheels may still be driven by us, zero them."""
        with self._lock:
            was, self._active = self._active, False
            if was:
                for _ in range(5):
                    self._publish(0.0, 0.0, 0.0)
                    time.sleep(0.02)
        return was


ARM_IDS = (1, 2, 3, 4, 5)
JOG_IDS = (1, 2, 3, 4, 5, 10)
JOG_MIN, JOG_MAX = 50, 950
DEFAULT_POSE = {'id1': 500, 'id2': 765, 'id3': 15, 'id4': 220, 'id5': 500}      # vendor "init" action, as arm_pose.py


def load_poses(path):
    """{pose name: {'id1': pulse, ...}} from arm_poses.yaml (+ 'default' as arm_pose.py has it). Missing file -> only default."""
    poses = {}
    try:
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        for name, v in raw.items():
            servos = (v or {}).get('servos') if isinstance(v, dict) else None
            if isinstance(servos, dict) and servos:
                poses[str(name)] = {str(k): x for k, x in servos.items()}
    except Exception:  # noqa: BLE001  (missing / broken file: only the default pose is offered)
        pass
    poses.setdefault('default', dict(DEFAULT_POSE))
    return poses


def pose_names(poses):
    """Names the panel may offer: poses that are complete and inside 0..1000 for servos 1-5."""
    out = []
    for n in sorted(poses):
        try:
            pose_targets(poses, n)
            out.append(n)
        except (KeyError, ValueError):
            pass
    return out


def pose_targets(poses, name):
    """[(servo id, pulse)] for servos 1-5 only (the gripper, 10, is never moved by a pose). KeyError / ValueError if bad."""
    servos = poses[name]
    pairs = []
    for i in ARM_IDS:
        v = servos[f'id{i}']
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1000:
            raise ValueError(f'pose {name!r}: servo {i} = {v!r} is outside 0..1000')
        pairs.append((i, float(v)))
    return pairs


JOG_MAX_DELTA = 100


def jog_target(current, delta):
    """Servo pulse after a jog: |delta| is capped at 100; inside 50..950 the result is clamped to it; a servo that already
    sits outside (e.g. the `nav` pose has servo 3 at 985) may move inwards or stay, never jump or go further out."""
    cur = _num(current)
    d = max(-JOG_MAX_DELTA, min(JOG_MAX_DELTA, _num(delta)))
    if cur > JOG_MAX:
        t = min(cur, cur + d)
    elif cur < JOG_MIN:
        t = max(cur, cur + d)
    else:
        t = max(JOG_MIN, min(JOG_MAX, cur + d))
    return int(round(t))


def move_seconds(v, default=2.0, lo=0.3, hi=10.0):
    if v is None:
        return default
    return max(lo, min(hi, _num(v)))


# ====================================================================== Task 4: rosbag recording
BAG_TERM_AFTER, BAG_KILL_AFTER = 15.0, 25.0     # a recorder gets 15 s to close its bag, not the 5 s of a node


class BagError(Exception):
    """A refused recording request; `code` is the HTTP status."""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class BagGuard:
    def __init__(self, max_mb=500, min_free_mb=400):
        self.max_mb, self.min_free_mb = max_mb, min_free_mb

    def check(self, size_mb, free_mb):
        """None while all is well, else the (plain English) reason the recording must stop."""
        if free_mb < self.min_free_mb:
            return f'robot disk almost full ({free_mb:.0f} MB free)'
        if size_mb >= self.max_mb:
            return f'bag reached {self.max_mb} MB'
        return None


def valid_bag_name(name):
    return isinstance(name, str) and re.fullmatch(r'[\w-]+', name, re.ASCII) is not None


def valid_topic(t):
    return isinstance(t, str) and re.fullmatch(r'(/[A-Za-z0-9_]+)+', t) is not None


def bag_command(path, topics):
    """argv for the recorder: zsh -ic like the parts (ROS environment), exec so the pid is the recorder's."""
    return ['zsh', '-ic', 'exec ros2 bag record -o ' + ' '.join(shlex.quote(x) for x in [path, *topics])]


def _dir_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / MB


def _free_mb_default():
    return shutil.disk_usage('/').free / MB


class BagRecorder:
    """One `ros2 bag record` at a time, in its own process group; stops itself when BagGuard says so."""

    def __init__(self, bags_dir, guard=None, free_mb=_free_mb_default, cmd_builder=bag_command, poll=1.0, log=None,
                 log_path=None):
        self.dir, self.guard, self.free_mb, self.cmd_builder = bags_dir, guard or BagGuard(), free_mb, cmd_builder
        self.poll, self.log, self.log_path = poll, log or (lambda s: None), log_path
        self._lock = threading.Lock()
        self._proc, self._name, self._topics = None, None, []
        self._t0, self._t1, self._size, self._reason, self._recording = 0.0, 0.0, 0, None, False
        self._gen = 0

    def busy(self):
        """A recorder process is still alive (also while it finalizes after a stop)."""
        p = self._proc
        return p is not None and p.poll() is None

    def start(self, topics, name=''):
        if not isinstance(topics, list) or not topics or len(topics) > 60 or not all(valid_topic(t) for t in topics):
            raise BagError(400, 'give "topics": a list of topic names like "/rosout"')
        if name in (None, ''):
            name = ''
        elif not valid_bag_name(name):
            raise BagError(400, 'name may only contain letters, digits, _ and -')
        with self._lock:
            if self.busy():
                raise BagError(409, 'already recording' if self._recording else 'the previous recording is still finishing')
            free = self.free_mb()
            if free < self.guard.min_free_mb:
                raise BagError(409, self.guard.check(0, free))
            full = time.strftime('%Y%m%d_%H%M%S') + (f'_{name}' if name else '')
            os.makedirs(self.dir, exist_ok=True)
            path = os.path.join(self.dir, full)
            out = open(self.log_path, 'a') if self.log_path else subprocess.DEVNULL
            try:
                self._proc = subprocess.Popen(self.cmd_builder(path, topics), stdout=out, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, start_new_session=True)
            finally:
                if self.log_path:
                    out.close()
            self._name, self._topics, self._path = full, list(topics), path
            self._t0, self._t1, self._size, self._reason, self._recording = time.time(), 0.0, 0, None, True
            self._gen += 1
            threading.Thread(target=self._watch, args=(self._gen, self._proc), daemon=True, name='bagwatch').start()
        self.log(f'recording {full}: {" ".join(topics)}')
        return full

    def _end(self, reason):
        """Mark the recording over (once)."""
        if self._recording:
            self._recording, self._reason, self._t1 = False, reason, time.time()

    def stop(self, reason='stopped'):
        with self._lock:
            if not self._recording:
                raise BagError(409, 'not recording')
            self._end(reason)
            proc = self._proc
        self.log(f'recording {self._name} stopping: {reason}')
        # SIGINT lets rosbag2 close the bag cleanly; give it time before SIGTERM / SIGKILL
        stop_group(proc.pid, lambda t: self.log(f'bag: {t}'), term_after=BAG_TERM_AFTER, kill_after=BAG_KILL_AFTER)

    def _watch(self, gen, proc):
        fails = 0
        while True:
            time.sleep(self.poll)
            try:
                with self._lock:
                    if gen != self._gen:
                        return
                    if self._recording:
                        self._size = _dir_mb(self._path)
                    rc = proc.poll()
                    if rc is not None:
                        if self._recording:
                            self._end(f'recorder exited (code {rc})')
                        self._size = _dir_mb(self._path)
                        return
                    reason = self.guard.check(self._size, self.free_mb()) if self._recording else None
                fails = 0
                if reason:
                    try:
                        self.stop(reason)
                    except BagError:
                        pass
            except Exception as e:  # noqa: BLE001  (the guard thread must never die silently)
                fails += 1
                self.log(f'bag monitor error ({fails}): {type(e).__name__}: {e}')
                if fails >= 3:                                   # cannot check the limits: do not record unguarded
                    try:
                        self.stop('recording monitor failed')
                    except BagError:
                        pass
                    return

    def status(self):
        with self._lock:
            if self._name is None:
                return {'recording': False, 'name': None, 'seconds': 0, 'size_mb': 0, 'topics': [], 'stopped_reason': None}
            end = time.time() if self._recording else self._t1
            return {'recording': self._recording, 'name': self._name, 'seconds': round(end - self._t0, 1),
                    'size_mb': round(self._size, 1), 'topics': list(self._topics), 'stopped_reason': self._reason}

    def list_bags(self):
        out = []
        try:
            names = os.listdir(self.dir)
        except OSError:
            return out
        for n in names:
            p = os.path.join(self.dir, n)
            if valid_bag_name(n) and os.path.isdir(p) and not os.path.islink(p):
                out.append({'name': n, 'size_mb': round(_dir_mb(p), 1), 't': int(os.path.getmtime(p))})
        return sorted(out, key=lambda b: -b['t'])

    def delete(self, name):
        if not valid_bag_name(name):
            raise BagError(400, 'bad bag name')
        p = os.path.join(self.dir, name)
        if self.busy() and name == self._name:
            raise BagError(409, 'that bag is being recorded: stop first')
        if os.path.islink(p) or not os.path.isdir(p):
            raise BagError(404, f'no bag {name}')
        shutil.rmtree(p)

    def shutdown(self, grace=5.0):
        """Bridge exit / tests: SIGINT the recorder's group so rosbag2 closes the bag (metadata.yaml), wait `grace` s,
        SIGKILL what is left. Without this the recorder (own session) would go on writing with nobody checking the limits."""
        with self._lock:
            self._gen += 1                                       # the watcher thread ends
            proc = self._proc
            self._end('bridge exiting')
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.log(f'bag: recorder still running after {grace:.0f} s, SIGKILL')
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()


def graceful_exit(teleop=None, bags=None, grace=5.0):
    """What the bridge does when it ends: zero the wheels if we were driving, close the recording properly."""
    if teleop is not None:
        teleop.stop()
    if bags is not None:
        bags.shutdown(grace)


# ====================================================================== Task 5: zone pictures
FRAME_RE = re.compile(r'(\d+)_(zone_\d|nozone)(?:_([a-z]+))?\.jpg', re.ASCII)   # optional suffix: _glance = quick look


def latest_per_zone(names):
    """{zone: {'file', 't', 'kind'}} with the newest `<unix>_<zone>[_glance].jpg` per zone (quick-look and full-scan
    pictures of one zone compete on time); kind is 'glance' or 'scan'. Other names are ignored."""
    out = {}
    for n in names:
        m = FRAME_RE.fullmatch(n) if isinstance(n, str) else None
        if not m:
            continue
        t, zone, kind = int(m.group(1)), m.group(2), ('glance' if m.group(3) == 'glance' else 'scan')
        if zone not in out or (t, kind == 'glance') > (out[zone]['t'], out[zone]['kind'] == 'glance'):
            out[zone] = {'file': n, 't': t, 'kind': kind}
    return out


def zones_summary(root):
    """Body of GET /zones: newest picture per zone + the last vision answer (boxes are 0-1000: ymin, xmin, ymax, xmax)."""
    try:
        zones = latest_per_zone(os.listdir(os.path.join(root, 'frames')))
    except OSError:
        zones = {}
    last = None
    try:
        path = os.path.join(root, 'last_response.json')
        with open(path) as f:
            resp = json.load(f)
        dets = [d for d in resp.get('detections') or [] if isinstance(d, dict)]
        zone = next((d['zone'] for d in dets if d.get('zone')), None)
        if zone is None and zones:
            zone = max(zones, key=lambda z: zones[z]['t'])
        last = {'zone': zone, 't': int(os.path.getmtime(path)), 'model': resp.get('model'),
                'latency_s': resp.get('latency_s'),
                'detections': [{'label': d.get('label'), 'conf': d.get('conf'), 'box_2d': d.get('box_2d')} for d in dets]}
    except (OSError, ValueError, AttributeError, TypeError):
        last = None
    return {'zones': zones, 'last': last}


def zone_img_response(file, root):
    """(status, body, content type) for GET /zone_img?file=...  Only `last`, `last_boxes` and frame names are allowed."""
    if file == 'last':
        path = os.path.join(root, 'last.jpg')
    elif file == 'last_boxes':
        path = os.path.join(root, 'last_boxes.jpg')
    elif isinstance(file, str) and FRAME_RE.fullmatch(file):
        path = os.path.join(root, 'frames', file)
    else:
        return 400, {'error': 'file must be last, last_boxes or <unix time>_<zone>[_glance].jpg'}, 'application/json'
    try:
        with open(path, 'rb') as f:
            return 200, f.read(), 'image/jpeg'
    except OSError:
        return 404, {'error': 'no such picture'}, 'application/json'


# ====================================================================== Task 6: remap the arena + record zone poses
def png_bytes(rows, width, height, channels):
    """Minimal PNG writer (zlib only). OpenCV would add ~190 MB to the bridge process on the Jetson."""
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    stride = width * channels
    raw = b''.join(b'\x00' + rows[y * stride:(y + 1) * stride] for y in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2 if channels == 3 else 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))


ZONE_KEYS = ('1', '2', '3', 'h', '1r', '2r', '3r', 'w')
MAP_NAME_RE = re.compile(r'[\w-]+', re.ASCII)


def valid_zone_key(key):
    return isinstance(key, str) and key in ZONE_KEYS


def zone_key_timeout(key):
    """Seconds to wait for the recorder's answer: the rotated-desk keys and w also move the arm and read the wall."""
    return 10.0 if key.endswith('r') or key == 'w' else 5.0


def valid_map_name(name):
    return isinstance(name, str) and len(name) <= 64 and MAP_NAME_RE.fullmatch(name) is not None


def backup_pairs(maps_dir, name, stamp):
    """[(source, backup)] for the existing <name>.pgm / <name>.yaml: backup is <name>.<stamp>.bak.<ext>."""
    out = []
    for ext in ('pgm', 'yaml'):
        src = os.path.join(maps_dir, f'{name}.{ext}')
        if os.path.exists(src):
            out.append((src, os.path.join(maps_dir, f'{name}.{stamp}.bak.{ext}')))
    return out


def backup_stamp(now=None):
    return time.strftime('%Y%m%d_%H%M%S', time.localtime(now))


def part_conflict(what, active):
    """Why `what` ('nav', 'slam', 'all') may not start now, else None. `active` = parts that are running or starting.
    Mapping and navigation both start the base and the lidar: never together."""
    if what in ('nav', 'all') and 'slam' in active:
        return 'mapping is running: stop mapping first (navigation and mapping both use the motors and the lidar)'
    if what == 'slam' and 'nav' in active:
        return 'navigation is running: stop navigation first (navigation and mapping both use the motors and the lidar)'
    return None


def zone_session_conflict(nav_ready):
    return None if nav_ready else 'navigation is not running (or not localised): start navigation before recording zones'


_GRAY = bytearray([205] * 256)             # index = occupancy byte as unsigned (-1 -> 255): unknown = mid grey
_GRAY[0] = 254                              # free = white
for _v in range(1, 101):
    _GRAY[_v] = int(254 * (100 - _v) / 100)  # 100 = occupied = black
_GRAY = bytes(_GRAY)


def grid_bytes(data):
    """Raw occupancy bytes (two's complement) from an OccupancyGrid.data (array('b'), numpy int8, list, bytes)."""
    if hasattr(data, 'tobytes'):
        return data.tobytes()
    return bytes(int(v) & 0xff for v in data)


def grid_gray(data, width, height):
    """Grey pixels, top row first (the grid's row 0 is the BOTTOM), unknown 205, free 254, occupied 0."""
    raw = grid_bytes(data)
    if width <= 0 or height <= 0 or len(raw) < width * height:
        raise ValueError('occupancy grid is empty or truncated')
    g = raw[:width * height].translate(_GRAY)
    return b''.join(g[y * width:(y + 1) * width] for y in range(height - 1, -1, -1))


def grid_png(data, width, height):
    return png_bytes(grid_gray(data, width, height), width, height, 1)


class RecorderSession:
    """`ros2 run demo_mission zone_recorder` as a subprocess whose stdin the panel writes keys to.

    The recorder prints with print() and waits with input('> '): the reader thread splits its output into lines and
    knows it is idle again when the output ends with the '> ' prompt. Started with PYTHONUNBUFFERED=1 (piped stdout
    is block-buffered otherwise). argv is injectable for tests.
    """
    DEFAULT_ARGV = ['zsh', '-ic', 'exec ros2 run demo_mission zone_recorder']

    def __init__(self, argv=None, log=None):
        self.argv = list(argv or self.DEFAULT_ARGV)
        self.log = log or (lambda t: None)
        self.proc = None
        self._lines = []
        self._cond = threading.Condition()
        self._idle = False
        self._seq = 0

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.alive():
            return False
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        self._lines, self._idle = [], False
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        return True

    def _add(self, text):
        text = text.replace('\r', '')
        while text.startswith('> '):
            text = text[2:]
        if text.strip():
            self._seq += 1
            self._lines.append((self._seq, text.rstrip()[:400]))
            del self._lines[:-200]

    def _read(self, proc):
        tail = b''
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                chunk = b''
            with self._cond:
                if not chunk:
                    if tail:
                        self._add(tail.decode('utf-8', 'replace'))
                    self._idle = False
                    self._cond.notify_all()
                    return
                tail += chunk
                *done, tail = tail.split(b'\n')
                for ln in done:
                    self._add(ln.decode('utf-8', 'replace'))
                self._idle = tail.decode('utf-8', 'replace').rstrip() == '>'
                self._cond.notify_all()

    def wait_idle(self, timeout):
        end = time.time() + timeout
        with self._cond:
            while not self._idle and self.alive() and time.time() < end:
                self._cond.wait(0.1)
            return self._idle

    def send(self, key, timeout=None):
        """Write `key` to the recorder, return (done, [lines it printed for it]). done is False on timeout."""
        if not valid_zone_key(key):
            raise ValueError('unknown key')
        if not self.alive():
            raise RuntimeError('the recorder is not running')
        with self._cond:
            mark = self._seq
            self._idle = False
        self.proc.stdin.write((key + '\n').encode())
        self.proc.stdin.flush()
        done = self.wait_idle(timeout or zone_key_timeout(key))
        with self._cond:
            return done, [t for s, t in self._lines if s > mark]

    def lines(self, n=50):
        with self._cond:
            return [t for s, t in self._lines[-n:]]

    def stop(self):
        """Ask politely ('q', end of input), then stop_group (SIGINT, SIGTERM, SIGKILL) for whatever is left."""
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            p.stdin.write(b'q\n')
            p.stdin.flush()
            p.stdin.close()
        except (OSError, ValueError):
            pass
        stop_group(p.pid, self.log)


def zone_pose(z):
    """A zone for /status: x, y, yaw, plus the rotated-desk pose `alt` ({x, y, yaw}) and the `wall` reading when recorded."""
    out = {'x': z['x'], 'y': z['y'], 'yaw': z['yaw']}
    alt = z.get('alt')
    if isinstance(alt, dict) and all(k in alt for k in ('x', 'y', 'yaw')):
        out['alt'] = {'x': alt['x'], 'y': alt['y'], 'yaw': alt['yaw']}
    return out
