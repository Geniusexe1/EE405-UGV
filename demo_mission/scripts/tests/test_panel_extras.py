"""Tests for panel_extras (run ON THE ROBOT: cd <scripts dir> && python3 -m pytest tests/test_panel_extras.py -q).

SAFETY: PART_PATTERNS is monkeypatched to a unique dummy token in every test that can kill something,
so these tests can never match (or kill) real robot processes.
"""
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import psutil
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import panel_extras  # noqa: E402

DUMMY = 'sdd_dummy_proc_xyz'
SLEEPER = ['python3', '-c', 'import time;time.sleep(60)']
STUBBORN = ('import signal,sys,time;'
            'signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);'
            'print("ready",flush=True);time.sleep(60)')


@pytest.fixture(autouse=True)
def dummy_patterns(monkeypatch):
    monkeypatch.setattr(panel_extras, 'PART_PATTERNS', {'mission': [DUMMY], 'nav': ['sdd_dummy_other_abc']})


@pytest.fixture
def spawned():
    procs = []
    yield procs
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.kill()
        p.wait()


def spawn(spawned, args, **kw):
    p = subprocess.Popen(args, start_new_session=True, **kw)
    spawned.append(p)
    return p


def gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_default_patterns_cover_brief():
    import importlib
    real = importlib.reload(panel_extras).PART_PATTERNS
    assert set(real) == {'nav', 'yolo', 'mission', 'slam'}
    assert 'slam.launch.py' in real['slam'] and 'slam_toolbox' in real['slam']
    assert 'navigation.launch.py' in real['nav'] and 'depth_cam' in real['nav']
    assert real['yolo'] == ['pose_estimation.launch.py', 'yolo_pose_node']
    assert 'mission_manager' in real['mission'] and 'whisper' in real['mission']


def test_force_stop_matches_cmdline(spawned):
    p = spawn(spawned, SLEEPER + [DUMMY])
    time.sleep(0.5)
    found = panel_extras.find_part_pids('mission')
    assert p.pid in found
    assert os.getpid() not in found
    assert panel_extras.find_part_pids('nav') == []         # other part's patterns do not match
    t0 = time.time()
    killed = panel_extras.force_stop('mission')
    assert time.time() - t0 < 3.0
    assert p.pid in killed
    assert gone(p.pid)
    assert p.wait(timeout=1) == -signal.SIGINT               # a polite SIGINT was enough


def test_find_never_lists_bridge_itself(monkeypatch):
    monkeypatch.setattr(panel_extras, 'PART_PATTERNS', {'mission': ['pytest', 'python']})
    me = os.getpid()
    assert me not in panel_extras.find_part_pids('mission')
    assert me not in panel_extras.find_part_pids('mission', exclude={12345})


def test_find_respects_exclude(spawned):
    p = spawn(spawned, SLEEPER + [DUMMY])
    time.sleep(0.5)
    assert p.pid in panel_extras.find_part_pids('mission')
    assert p.pid not in panel_extras.find_part_pids('mission', exclude={p.pid})


def test_force_stop_sigkills_survivors(spawned):
    p = spawn(spawned, ['python3', '-c', STUBBORN, DUMMY], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == 'ready'
    t0 = time.time()
    killed = panel_extras.force_stop('mission')
    assert p.pid in killed
    assert 2.5 < time.time() - t0 < 5.0                      # SIGINT, 3 s grace, SIGKILL
    assert gone(p.pid)
    assert p.wait(timeout=1) == -signal.SIGKILL


def test_force_stop_nothing_running_and_unknown_part():
    assert panel_extras.force_stop('mission') == []
    assert panel_extras.find_part_pids('no_such_part') == []


def test_stop_group_polite_child_dies_fast(spawned):
    p = spawn(spawned, SLEEPER)
    time.sleep(0.5)
    lines = []
    panel_extras.stop_group(p.pid, lines.append)
    assert p.wait(timeout=3) == -signal.SIGINT
    time.sleep(0.5)
    assert not any('SIGKILL' in s or 'SIGTERM' in s for s in lines)


def test_stop_group_escalates(spawned):
    p = spawn(spawned, ['python3', '-c', STUBBORN], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == 'ready'
    lines = []
    t0 = time.time()
    panel_extras.stop_group(p.pid, lines.append)
    assert time.time() - t0 < 1.0                            # returns at once (background thread)
    while not gone(p.pid) and time.time() - t0 < 14:
        time.sleep(0.1)
    took = time.time() - t0
    assert gone(p.pid)
    assert took <= 11.0, took
    assert took >= 9.5, took                                 # ignored SIGINT + SIGTERM, so it needed SIGKILL
    assert p.wait(timeout=1) == -signal.SIGKILL
    text = ' '.join(lines)
    assert 'SIGINT' in text and 'SIGTERM' in text and 'SIGKILL' in text


def test_stop_group_kills_whole_group(spawned):
    # shell leader with a stubborn child in the same group (like zsh -ic exec ros2 launch ... and its nodes)
    p = spawn(spawned, ['bash', '-c', 'python3 -c \'%s\' & wait' % STUBBORN.replace('print("ready",flush=True);', '')],
              stdout=subprocess.DEVNULL)
    time.sleep(1.0)
    kids = [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
    assert kids
    panel_extras.stop_group(p.pid, lambda s: None)
    t0 = time.time()
    while not all(gone(k) for k in kids) and time.time() - t0 < 12:
        time.sleep(0.2)
    assert all(gone(k) for k in kids)


# ---- review fixes ----
PY = '/usr/bin/python3'
SLEEP_CODE = 'import time;time.sleep(60)'


def test_mentions_are_not_matched(spawned):
    """grep / vim / bash -c / ssh sessions that merely MENTION a node name are not the node."""
    real = spawn(spawned, ['/x/lib/pkg/' + DUMMY, '-c', SLEEP_CODE], executable=PY)
    grep = spawn(spawned, ['grep', '-c', SLEEP_CODE, DUMMY], executable=PY)
    vim = spawn(spawned, ['vim', '-c', SLEEP_CODE, DUMMY + '.py'], executable=PY)
    tail = spawn(spawned, ['tail', '-c', SLEEP_CODE, '/x/' + DUMMY + '.log'], executable=PY)
    wrapper = spawn(spawned, ['bash', '-c', 'sleep 60; echo ' + DUMMY])
    ssh = spawn(spawned, ['ssh', '-c', SLEEP_CODE, 'robot', DUMMY], executable=PY)
    optonly = spawn(spawned, ['python3', '-c', SLEEP_CODE, '--name=' + DUMMY], executable=PY)
    time.sleep(0.7)
    found = panel_extras.find_part_pids('mission')
    assert real.pid in found
    for name, q in (('grep', grep), ('vim', vim), ('tail', tail), ('bash -c', wrapper), ('ssh', ssh), ('option', optonly)):
        assert q.pid not in found, name
    killed = panel_extras.force_stop('mission')
    assert killed == [real.pid]
    for q in (grep, vim, tail, wrapper, ssh, optonly):
        assert q.poll() is None                              # untouched


def test_ros_style_and_launch_cmdlines_match(spawned):
    launch = spawn(spawned, ['python3', '-c', SLEEP_CODE, 'launch', 'pkg', DUMMY + '.launch.py', 'map:=arena'], executable=PY)
    node = spawn(spawned, ['/ws/lib/pkg/' + DUMMY, '-c', SLEEP_CODE, '--ros-args', '-r', '__node:=x'], executable=PY)
    time.sleep(0.5)
    found = panel_extras.find_part_pids('mission')
    assert launch.pid in found and node.pid in found


def test_excludes_ancestors_and_own_session(spawned):
    # grandchild runs find_part_pids; its parent (matches the pattern) is an ancestor and must not be listed
    child = ('import os,sys;sys.path.insert(0,sys.argv[2]);import panel_extras as e;'
             'e.PART_PATTERNS={"mission":[sys.argv[1]]};print(os.getppid(),e.find_part_pids("mission"))')
    parent = ('import subprocess,sys;'
              'print(subprocess.run([sys.executable,"-c",sys.argv[3],sys.argv[1],sys.argv[2]],capture_output=True,text=True).stdout)')
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sibling = spawn(spawned, SLEEPER + [DUMMY])
    time.sleep(0.3)
    out = subprocess.run(['python3', '-c', parent, DUMMY, here, child], capture_output=True, text=True, start_new_session=True)
    ppid, listed = out.stdout.strip().split(' ', 1)
    assert str(sibling.pid) in listed                         # a real stand-in is found ...
    assert ppid not in listed.strip('[]').split(', ')         # ... the ancestor (it matches too) is not
    # same session as us (the test runner) is protected
    mine = subprocess.Popen(SLEEPER + [DUMMY])
    spawned.append(mine)
    time.sleep(0.4)
    assert os.getsid(mine.pid) == os.getsid(0)
    assert mine.pid not in panel_extras.find_part_pids('mission')


def test_force_stop_reports_only_really_dead(spawned, monkeypatch):
    a = spawn(spawned, SLEEPER + [DUMMY])
    b = spawn(spawned, SLEEPER + [DUMMY])
    time.sleep(0.5)
    real_kill = os.kill

    def fake_kill(pid, sig):
        if pid == b.pid:
            raise PermissionError(1, 'Operation not permitted')   # b "belongs to another user"
        return real_kill(pid, sig)
    lines = []
    with monkeypatch.context() as m:                          # undone before the fixture cleans up
        m.setattr(panel_extras.os, 'kill', fake_kill)
        killed = panel_extras.force_stop('mission', log=lines.append)
    assert killed == [a.pid]
    assert any(str(b.pid) in s for s in lines)
    assert b.poll() is None


def test_stop_group_refuses_init_and_own_group():
    for bad in (0, 1, -5, os.getpgrp()):
        lines, done = [], []
        panel_extras.stop_group(bad, lines.append, on_done=lambda: done.append(1))
        assert lines and 'refus' in lines[0]
        assert done == [1]                                    # the in-flight guard is still released


def test_stop_group_on_done_called(spawned):
    p = spawn(spawned, SLEEPER)
    time.sleep(0.4)
    done = threading.Event()
    panel_extras.stop_group(p.pid, lambda s: None, on_done=done.set)
    assert done.wait(5)
    assert gone(p.pid)


def test_inflight_guard_is_atomic():
    g = panel_extras.InFlight()
    assert g.claim(['nav'], 'stopping') is None
    assert g.claim(['nav'], 'restarting') == 'already stopping nav'
    assert g.claim(['yolo', 'nav'], 'restarting') == 'already stopping nav'
    assert g.claim(['yolo'], 'restarting') is None            # the failed all-or-nothing claim took nothing
    g.release(['nav'])
    assert g.claim(['nav'], 'restarting') is None
    # many threads race for the same part: exactly one wins
    h, wins = panel_extras.InFlight(), []
    barrier = threading.Barrier(16)

    def go():
        barrier.wait()
        if h.claim(['mission'], 'stopping') is None:
            wins.append(1)
    ts = [threading.Thread(target=go) for _ in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(wins) == 1


# ---------------------------------------------------------------- Task 2: stats sampler
CLASSIFY_TABLE = [
    (['python3', '/home/ubuntu/ros2_ws/src/demo_mission/scripts/panel_bridge.py', '--host', '0.0.0.0'], 'bridge'),
    (['/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/vlm_detector', '--ros-args'], 'vision'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/llm_planner', '--ros-args'], 'planner'),
    (['/usr/local/bin/ollama', 'serve'], 'ollama'),
    (['/usr/local/bin/ollama', 'runner', '--model', '/usr/share/ollama/blobs/sha256-abc', '--port', '41633'], 'ollama'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/tts_node'], 'speech'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/asr_node'], 'speech'),
    (['python3', '/home/ubuntu/whisper_server.py'], 'speech'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/mission_manager', '--ros-args'], 'mission'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/skill_server'], 'mission'),
    (['python3', '/home/ubuntu/ros2_ws/install/demo_mission/lib/demo_mission/world_model_node'], 'mission'),
    (['python3', '/opt/ros/humble/bin/ros2', 'launch', 'demo_mission', 'mission.launch.py', 'asr:=true'], 'mission'),
    (['/opt/ros/humble/lib/nav2_amcl/amcl', '--ros-args', '-r', '__node:=amcl'], 'nav'),
    (['python3', '/opt/ros/humble/bin/ros2', 'launch', 'navigation', 'navigation.launch.py', 'map:=arena'], 'nav'),
    (['/home/ubuntu/ros2_ws/install/ros_robot_controller/lib/ros_robot_controller/ros_robot_controller'], 'nav'),
    (['python3', '/opt/ros/humble/bin/ros2', 'launch', 'yolo_detector', 'pose_estimation.launch.py'], 'yolo'),
    (['python3', '/home/ubuntu/ros2_ws/install/yolo_detector/lib/yolo_detector/yolo_pose_node'], 'yolo'),
    (['/opt/ros/humble/lib/robot_state_publisher/robot_state_publisher', '--ros-args'], 'other_ros'),
    (['/usr/bin/python3', '/opt/ros/humble/bin/_ros2_daemon', '--rmw-implementation', 'rmw_fastrtps_cpp'], 'other_ros'),
    (['bash'], None),
    (['-bash'], None),
    ([], None),
    (None, None),
    (['/usr/share/code/code', '--type=renderer'], None),
    (['grep', '-r', 'mission_manager', '.'], None),
    (['python3', '-m', 'pytest', 'tests/test_panel_extras.py'], None),
]


@pytest.mark.parametrize('cmdline,want', CLASSIFY_TABLE)
def test_classify_known_cmdlines(cmdline, want):
    assert panel_extras.classify(cmdline) == want


def _numbers_ok(d, path=''):
    for k, v in d.items():
        if isinstance(v, dict):
            _numbers_ok(v, path + k + '.')
        elif v is not None:                          # None = reading not available on this machine
            assert isinstance(v, (int, float)) and v >= 0, f'{path}{k} = {v!r}'


def test_sampler_shape():
    s = panel_extras.StatsSampler(period=1.0, battery_fn=lambda: 7.9)
    s.start()
    try:
        time.sleep(2.4)                              # two periods
        d = s.latest()
    finally:
        s.stop()
    assert set(d) == {'t', 'modules', 'cpu_total', 'ram_used_mb', 'ram_total_mb', 'gpu', 'temps', 'disk_free_mb', 'battery_v'}
    assert set(d['modules']) == set(panel_extras.MODULES) == {'nav', 'yolo', 'vision', 'planner', 'ollama', 'mission',
                                                              'speech', 'bridge', 'other_ros'}
    for m in d['modules'].values():
        assert set(m) == {'cpu', 'ram_mb', 'procs'}
    assert set(d['temps']) == {'cpu', 'gpu', 'soc'}
    _numbers_ok(d)
    assert d['ram_total_mb'] > 0 and d['ram_used_mb'] > 0 and d['disk_free_mb'] > 0
    assert d['battery_v'] == 7.9
    assert abs(d['t'] - time.time()) < 5
    json.dumps(d)                                    # must be JSON-serialisable


def test_sampler_values_when_sources_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_extras, 'GPU_LOAD', str(tmp_path / 'nope'))
    monkeypatch.setattr(panel_extras, 'THERMAL_GLOB', str(tmp_path / 'none*'))
    s = panel_extras.StatsSampler(period=1.0)
    s.sample()
    d = s.latest()
    assert d['gpu'] is None and d['battery_v'] is None
    assert d['temps'] == {'cpu': None, 'gpu': None, 'soc': None}
    json.dumps(d)


def test_sampler_reads_gpu_and_temps(tmp_path, monkeypatch):
    (tmp_path / 'load').write_text('441\n')
    for i, (typ, t) in enumerate([('cpu-thermal', 49375), ('gpu-thermal', 48125), ('soc0-thermal', 47281), ('tj-thermal', 99000)]):
        z = tmp_path / f'thermal_zone{i}'
        z.mkdir()
        (z / 'type').write_text(typ + '\n')
        (z / 'temp').write_text(f'{t}\n')
    monkeypatch.setattr(panel_extras, 'GPU_LOAD', str(tmp_path / 'load'))
    monkeypatch.setattr(panel_extras, 'THERMAL_GLOB', str(tmp_path / 'thermal_zone*'))
    s = panel_extras.StatsSampler(period=1.0)
    s.sample()
    d = s.latest()
    assert d['gpu'] == 44.1
    assert d['temps'] == {'cpu': 49.4, 'gpu': 48.1, 'soc': 47.3}


def test_sampler_counts_a_module(spawned):
    p = spawn(spawned, ['python3', '-c', 'import time;time.sleep(30)', 'vlm_detector_sdd'])
    s = panel_extras.StatsSampler(period=1.0)
    s.sample()
    time.sleep(0.6)
    s.sample()
    v = s.latest()['modules']['vision']
    assert v['procs'] >= 1 and v['ram_mb'] > 1
    assert p.pid in s._procs


def test_sampler_reclassifies_after_exec(spawned, tmp_path):
    """`zsh -ic exec ros2 launch ...` changes its command line after it starts: young processes are looked at again."""
    script = tmp_path / 'vlm_detector_sdd.py'
    script.write_text('import time;time.sleep(30)\n')
    p = spawn(spawned, ['sh', '-c', f'sleep 1.0; exec python3 {script}'])
    s = panel_extras.StatsSampler(period=1.0)
    s.sample()
    assert s._procs[p.pid][1] is None                     # still the shell: nothing to count
    assert wait_for(lambda: (s.sample(), s._procs.get(p.pid, (None, None))[1])[1] == 'vision', timeout=6.0)


def test_sampler_own_cpu_under_3_percent():
    me = psutil.Process()
    s = panel_extras.StatsSampler(period=2.0)
    s.start()
    try:
        time.sleep(0.5)
        me.cpu_percent(None)
        time.sleep(10.0)
        used = me.cpu_percent(None)
    finally:
        s.stop()
    assert used < 3.0, f'sampler used {used:.1f} % of a core'


# ---------------------------------------------------------------- Task 3: teleop watchdog + arm helpers
class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Recorder:
    def __init__(self):
        self.msgs = []

    def __call__(self, vx, vy, wz):
        self.msgs.append((vx, vy, wz))


def test_teleop_clamps():
    rec = Recorder()
    g = panel_extras.TeleopGate(rec, now=Clock())
    assert g.command(2.0, -2.0, 5.0) == (0.30, -0.30, 1.0)
    assert rec.msgs[-1] == (0.30, -0.30, 1.0)
    assert g.command(-9, 0.1, -9) == (-0.30, 0.1, -1.0)
    assert rec.msgs[-1] == (-0.30, 0.1, -1.0)


def test_teleop_watchdog_zeroes():
    rec = Recorder()
    g = panel_extras.TeleopGate(rec)                       # real clock
    g.command(0.15, 0.0, 0.5)
    time.sleep(0.2)
    g.tick()
    assert rec.msgs == [(0.15, 0.0, 0.5)]                  # still inside the 0.4 s window
    time.sleep(0.3)                                        # 0.5 s of silence
    g.tick()
    assert rec.msgs[-1] == (0.0, 0.0, 0.0)
    assert rec.msgs[1:] == [(0.0, 0.0, 0.0)] * 3           # zero published 3 times
    g.tick()
    assert len(rec.msgs) == 4                              # ... and then silence (never fights nav2)


def test_teleop_watchdog_fake_clock_and_keepalive():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    g.command(0.1, 0, 0)
    for _ in range(6):                                     # keep-alive every 0.2 s keeps it moving
        clk.t += 0.2
        g.tick()
        g.command(0.1, 0, 0)
    assert all(m == (0.1, 0, 0) for m in rec.msgs)
    clk.t += 0.39
    assert g.tick() is False
    clk.t += 0.02
    assert g.tick() is True and rec.msgs[-1] == (0.0, 0.0, 0.0)


def test_teleop_watchdog_thread_zeroes_and_sleeps():
    rec = Recorder()
    g = panel_extras.TeleopGate(rec).start_watchdog()
    g.command(0.2, 0.0, 0.0)
    time.sleep(0.2)
    assert rec.msgs == [(0.2, 0.0, 0.0)]
    time.sleep(0.5)                                         # no message for 0.7 s: the thread zeroed the wheels
    assert rec.msgs[1:] == [(0.0, 0.0, 0.0)] * 3
    n = len(rec.msgs)
    time.sleep(0.3)
    assert len(rec.msgs) == n
    g.command(0.1, 0.0, 0.0)                                # and it wakes up again for the next drive
    time.sleep(0.7)
    assert rec.msgs[-1] == (0.0, 0.0, 0.0) and len(rec.msgs) == n + 1 + 3


def test_teleop_zero_command_stops_once_and_goes_idle():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    g.command(0.2, 0, 0)
    g.command(0, 0, 0)
    assert rec.msgs[-1] == (0.0, 0.0, 0.0) and len(rec.msgs) == 2
    clk.t += 5
    assert g.tick() is False and len(rec.msgs) == 2


def test_teleop_never_publishes_while_idle():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    clk.t += 10
    g.tick()
    g.halt()
    assert rec.msgs == []


def test_teleop_halt_cancels_pending_watchdog():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    g.command(0.2, 0, 0)
    g.halt()
    clk.t += 1
    assert g.tick() is False and len(rec.msgs) == 1


@pytest.mark.parametrize('bad', [(float('nan'), 0, 0), (0, float('inf'), 0), ('x', 0, 0), (None, 0, 0)])
def test_teleop_rejects_bad_numbers(bad):
    rec = Recorder()
    g = panel_extras.TeleopGate(rec, now=Clock())
    with pytest.raises(ValueError):
        g.command(*bad)
    assert rec.msgs == []


def test_teleop_refused_for_half_a_second_after_stop():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    g.command(0.2, 0, 0)
    g.stopped()
    n = len(rec.msgs)
    clk.t += 0.1                                           # a straggler from the browser, 0.1 s after STOP
    with pytest.raises(panel_extras.JustStopped):
        g.command(0.2, 0, 0)
    assert len(rec.msgs) == n                              # nothing published, wheels not re-armed
    assert g.command(0, 0, 0) == (0.0, 0.0, 0.0)           # a zero is always fine
    assert g.tick() is False                               # and the gate is not active
    clk.t += 0.45                                          # 0.55 s after STOP
    assert g.command(0.2, 0, 0) == (0.2, 0.0, 0.0)
    assert rec.msgs[-1] == (0.2, 0.0, 0.0)


def test_teleop_never_stopped_is_not_refused():
    g = panel_extras.TeleopGate(Recorder(), now=Clock())
    assert g.command(0.1, 0, 0) == (0.1, 0.0, 0.0)


@pytest.mark.parametrize('payload', ['"hello"', '[1, 2]', '42', 'null', 'IDLE', '', '{"state": "IDLE"}x'])
def test_state_non_dict_payload_does_not_raise(payload):
    st = panel_extras.parse_state(payload)
    assert isinstance(st, dict)
    assert st == {'state': payload}
    assert panel_extras.mission_active(st) is False


def test_state_dict_payload_is_kept():
    st = panel_extras.parse_state('{"state": "EXECUTING", "n": 2}')
    assert st == {'state': 'EXECUTING', 'n': 2} and panel_extras.mission_active(st)


def test_mission_active_blocks_teleop():
    for s in ('EXPLORING', 'PLANNING', 'EXECUTING', 'executing'):
        assert panel_extras.mission_active({'state': s})
    for s in ('IDLE', 'LISTENING', 'DONE', 'FAILED', 'CANCELLED', ''):
        assert not panel_extras.mission_active({'state': s})
    assert not panel_extras.mission_active({})
    assert not panel_extras.mission_active(None)


POSES_YAML = """
nav:
  camera_tilt_deg: -182.9
  servos: {id1: 501, id10: 506, id2: 367, id3: 985, id4: 535, id5: 498}
look:
  servos: {id1: 500, id2: 600, id3: 500, id4: 500, id5: 500}
broken:
  servos: {id1: 5000, id2: 600, id3: 500, id4: 500, id5: 500}
empty: {}
"""


def test_arm_poses_names_and_targets(tmp_path):
    f = tmp_path / 'arm_poses.yaml'
    f.write_text(POSES_YAML)
    poses = panel_extras.load_poses(str(f))
    names = panel_extras.pose_names(poses)
    assert 'nav' in names and 'look' in names and 'default' in names       # default = vendor start pose, as arm_pose.py
    assert 'empty' not in names and 'broken' not in names
    t = panel_extras.pose_targets(poses, 'nav')
    assert t == [(1, 501.0), (2, 367.0), (3, 985.0), (4, 535.0), (5, 498.0)]    # ids 1-5 only: never the gripper (10)
    assert [i for i, _ in panel_extras.pose_targets(poses, 'default')] == [1, 2, 3, 4, 5]
    with pytest.raises(KeyError):
        panel_extras.pose_targets(poses, 'nope')
    with pytest.raises(ValueError):
        panel_extras.pose_targets(poses, 'broken')


def test_arm_poses_missing_file(tmp_path):
    assert panel_extras.pose_names(panel_extras.load_poses(str(tmp_path / 'none.yaml'))) == ['default']


def test_jog_target_clamps():
    assert panel_extras.jog_target(500, 20) == 520
    assert panel_extras.jog_target(500, -30) == 470
    assert panel_extras.jog_target(940, 50) == 950
    assert panel_extras.jog_target(60, -50) == 50
    with pytest.raises(ValueError):
        panel_extras.jog_target(500, float('nan'))


def test_jog_delta_is_capped():
    assert panel_extras.jog_target(500, 5000) == 600
    assert panel_extras.jog_target(500, -5000) == 400


def test_jog_outside_range_never_jumps():
    j = panel_extras.jog_target
    assert j(985, 5) == 985 and j(985, 0) == 985            # nav pose has servo 3 at 985: not pulled to 950
    assert j(985, 30) == 985                                # no further out
    assert j(985, -30) == 955                               # inwards by the asked amount only
    assert j(985, -100) == 885
    assert j(20, -10) == 20 and j(20, 30) == 50
    assert j(20, 100) == 120


@pytest.mark.parametrize('huge', [10 ** 400, -10 ** 400])
def test_huge_numbers_are_value_errors(huge):
    with pytest.raises(ValueError):
        panel_extras.jog_target(500, huge)
    rec = Recorder()
    g = panel_extras.TeleopGate(rec, now=Clock())
    with pytest.raises(ValueError):
        g.command(huge, 0, 0)
    assert rec.msgs == []


def test_teleop_stop_zeroes_only_if_driving():
    clk, rec = Clock(), Recorder()
    g = panel_extras.TeleopGate(rec, now=clk)
    assert g.stop() is False and rec.msgs == []              # idle: nothing published
    g.command(0.2, 0, 0)
    assert g.stop() is True
    assert rec.msgs[1:] == [(0.0, 0.0, 0.0)] * 5
    assert g.stop() is False and len(rec.msgs) == 6


def test_seconds_clamped():
    assert panel_extras.move_seconds(None) == 2.0
    assert panel_extras.move_seconds(0) == 0.3
    assert panel_extras.move_seconds(99) == 10.0
    assert panel_extras.move_seconds(1.5) == 1.5


# ---------------------------------------------------------------- Task 4: rosbag recording
def test_bag_guard_stops_on_low_disk():
    g = panel_extras.BagGuard(max_mb=500, min_free_mb=400)
    assert g.check(10, 300) == 'robot disk almost full (300 MB free)'
    assert g.check(10, 400) is None


def test_bag_guard_size():
    g = panel_extras.BagGuard(max_mb=500, min_free_mb=400)
    assert g.check(510, 5000) == 'bag reached 500 MB'
    assert g.check(499, 5000) is None
    assert g.check(510, 100).startswith('robot disk almost full')      # the disk comes first


def test_bag_name_validation():
    ok = panel_extras.valid_bag_name
    assert ok('run_1') and ok('a-b_C9') and ok('20261211_101500_test')
    for bad in ('', '..', '../token', 'a/b', 'a b', 'a.b', 'x\n', 'a;rm', '$(x)', 'é', '/etc'):
        assert not ok(bad), bad
    assert not ok(None) and not ok(5)


def test_bag_topic_validation():
    ok = panel_extras.valid_topic
    assert ok('/rosout') and ok('/controller/cmd_vel') and ok('/depth_cam/rgb/image_raw')
    for bad in ('', 'rosout', '/a b', '/a;b', '/$(x)', '/a\n', '--all', '/..', None, 5):
        assert not ok(bad), bad


def make_recorder(tmp_path, free=lambda: 5000.0, guard=None, **kw):
    seen = []
    cmd = lambda path, topics: ['python3', '-c', 'import os,sys,time;os.makedirs(sys.argv[1]);open(os.path.join(sys.argv[1],"a.db3"),"wb").write(b"x"*1048576);time.sleep(60)', path]  # noqa: E731
    rec = panel_extras.BagRecorder(str(tmp_path / 'bags'), guard or panel_extras.BagGuard(), free_mb=free, cmd_builder=cmd,
                                   poll=0.1, log=seen.append, **kw)
    return rec, seen


def wait_for(cond, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def test_bag_recorder_lifecycle(tmp_path):
    rec, _ = make_recorder(tmp_path)
    try:
        st = rec.status()
        assert st == {'recording': False, 'name': None, 'seconds': 0, 'size_mb': 0, 'topics': [], 'stopped_reason': None}
        name = rec.start(['/rosout', '/tf'], 'unit')
        assert re.fullmatch(r'\d{8}_\d{6}_unit', name)
        assert wait_for(lambda: rec.status()['size_mb'] >= 1.0)
        st = rec.status()
        assert st['recording'] is True and st['name'] == name and st['topics'] == ['/rosout', '/tf']
        assert st['stopped_reason'] is None and st['seconds'] >= 0
        with pytest.raises(panel_extras.BagError) as e:
            rec.start(['/rosout'], 'again')
        assert e.value.code == 409
        assert [b['name'] for b in rec.list_bags()] == [name]
        rec.stop()
        assert wait_for(lambda: not rec.busy())
        st = rec.status()
        assert st['recording'] is False and st['name'] == name and st['stopped_reason'] == 'stopped'
        assert st['size_mb'] >= 1.0
        with pytest.raises(panel_extras.BagError):
            rec.stop()                                      # nothing running
        rec.delete(name)
        assert rec.list_bags() == []
    finally:
        rec.shutdown()


def test_bag_recorder_stops_itself_on_low_disk(tmp_path):
    free = {'v': 5000.0}
    rec, logs = make_recorder(tmp_path, free=lambda: free['v'])
    try:
        rec.start(['/rosout'], 'disk')
        assert wait_for(lambda: rec.status()['recording'])
        free['v'] = 300.0
        assert wait_for(lambda: not rec.status()['recording'])
        assert rec.status()['stopped_reason'] == 'robot disk almost full (300 MB free)'
        assert wait_for(lambda: not rec.busy())
    finally:
        rec.shutdown()


def test_bag_recorder_stops_itself_on_size(tmp_path):
    rec, _ = make_recorder(tmp_path, guard=panel_extras.BagGuard(max_mb=1, min_free_mb=400))
    try:
        rec.start(['/rosout'], 'big')
        assert wait_for(lambda: not rec.status()['recording'])
        assert rec.status()['stopped_reason'] == 'bag reached 1 MB'
    finally:
        rec.shutdown()


def test_bag_recorder_reports_crash(tmp_path):
    cmd = lambda path, topics: ['python3', '-c', 'import sys;sys.exit(3)']  # noqa: E731
    rec = panel_extras.BagRecorder(str(tmp_path / 'bags'), panel_extras.BagGuard(), free_mb=lambda: 5000.0,
                                   cmd_builder=cmd, poll=0.1)
    try:
        rec.start(['/rosout'], 'crash')
        assert wait_for(lambda: not rec.status()['recording'])
        assert rec.status()['stopped_reason'] == 'recorder exited (code 3)'
    finally:
        rec.shutdown()


def test_bag_recorder_refuses_bad_input_and_low_disk(tmp_path):
    rec, _ = make_recorder(tmp_path, free=lambda: 300.0)
    with pytest.raises(panel_extras.BagError) as e:
        rec.start(['/rosout'], 'x')
    assert e.value.code == 409 and '300 MB free' in str(e.value)
    rec2, _ = make_recorder(tmp_path)
    for topics, name in (([], 'x'), (['rosout'], 'x'), (['/a'], '../x'), (['/a;b'], 'x'), ('/a', 'x')):
        with pytest.raises(panel_extras.BagError) as e:
            rec2.start(topics, name)
        assert e.value.code == 400, (topics, name)
    assert not os.path.exists(tmp_path / 'bags') or os.listdir(tmp_path / 'bags') == []


def test_bag_delete_is_confined(tmp_path):
    rec, _ = make_recorder(tmp_path)
    (tmp_path / 'bags' / 'old_one').mkdir(parents=True)
    (tmp_path / 'bags' / 'old_one' / 'a.db3').write_bytes(b'x' * 2048)
    (tmp_path / 'token').write_text('secret')
    (tmp_path / 'bags' / 'afile').write_text('not a bag')
    assert [b['name'] for b in rec.list_bags()] == ['old_one']
    for bad in ('../token', '..', 'a/b', '', 'afile', 'missing'):
        with pytest.raises(panel_extras.BagError):
            rec.delete(bad)
    assert (tmp_path / 'token').exists() and (tmp_path / 'bags' / 'afile').exists()
    rec.delete('old_one')
    assert not (tmp_path / 'bags' / 'old_one').exists()


def test_bag_cannot_delete_the_active_recording(tmp_path):
    rec, _ = make_recorder(tmp_path)
    try:
        name = rec.start(['/rosout'], 'live')
        with pytest.raises(panel_extras.BagError) as e:
            rec.delete(name)
        assert e.value.code == 409
    finally:
        rec.shutdown()


def test_default_bag_command_shape():
    argv = panel_extras.bag_command('/home/u/bags/20260101_000000_x', ['/rosout', '/tf'])
    assert argv[:2] == ['zsh', '-ic']
    assert argv[2] == 'exec ros2 bag record -o /home/u/bags/20260101_000000_x /rosout /tf'


# ---------------------------------------------------------------- Task 5: zone pictures
def test_latest_per_zone():
    names = ['1796925716_zone_1.jpg', '1796925836_zone_1.jpg', '1796925831_zone_1.jpg', '1796925900_zone_3.jpg',
             '1796925700_zone_2.jpg', '1796925999_nozone.jpg', 'notes.txt', '../x_zone_1.jpg', 'last.jpg',
             '17969_zone_12.jpg', 'abc_zone_1.jpg']
    got = panel_extras.latest_per_zone(names)
    assert got == {'zone_1': {'file': '1796925836_zone_1.jpg', 't': 1796925836, 'kind': 'scan'},
                   'zone_2': {'file': '1796925700_zone_2.jpg', 't': 1796925700, 'kind': 'scan'},
                   'zone_3': {'file': '1796925900_zone_3.jpg', 't': 1796925900, 'kind': 'scan'},
                   'nozone': {'file': '1796925999_nozone.jpg', 't': 1796925999, 'kind': 'scan'}}
    assert panel_extras.latest_per_zone([]) == {}


def test_latest_per_zone_glance_competes_with_scan_on_time():
    names = ['100_zone_1.jpg', '200_zone_1_glance.jpg', '150_zone_1.jpg',          # glance is newest
             '300_zone_2.jpg', '250_zone_2_glance.jpg',                             # scan is newest
             '400_zone_3_glance.jpg', '400_nozone_glance.jpg', '500_nozone.jpg']
    got = panel_extras.latest_per_zone(names)
    assert got['zone_1'] == {'file': '200_zone_1_glance.jpg', 't': 200, 'kind': 'glance'}
    assert got['zone_2'] == {'file': '300_zone_2.jpg', 't': 300, 'kind': 'scan'}
    assert got['zone_3'] == {'file': '400_zone_3_glance.jpg', 't': 400, 'kind': 'glance'}
    assert got['nozone'] == {'file': '500_nozone.jpg', 't': 500, 'kind': 'scan'}
    assert panel_extras.latest_per_zone(['5_zone_1_glance.jpg', '5_zone_1.jpg'])['zone_1']['kind'] == 'glance'   # tie is stable


def test_latest_per_zone_ignores_bad_suffixes():
    names = ['100_zone_1_Glance.jpg', '100_zone_1_gl4nce.jpg', '100_zone_1_.jpg', '100_zone_1_glance_x.jpg',
             '100_zone_1.glance.jpg', '100_zone_1_\u00e9.jpg', '100_zone_1_glance.jpg\n', '100_zone_1_glance.png',
             '../100_zone_1_glance.jpg', '100_zone_1_../glance.jpg']
    assert panel_extras.latest_per_zone(names) == {}
    assert panel_extras.latest_per_zone([None, 5, b'100_zone_1_glance.jpg']) == {}


def make_vlm_dir(tmp_path):
    root = tmp_path / 'vlm_debug'
    (root / 'frames').mkdir(parents=True)
    (root / 'frames' / '1796925836_zone_1.jpg').write_bytes(b'\xff\xd8frame1')
    (root / 'frames' / '1796925900_zone_3.jpg').write_bytes(b'\xff\xd8frame3')
    (root / 'frames' / '1796925850_zone_1_glance.jpg').write_bytes(b'\xff\xd8glance1')
    (root / 'frames' / '1796925800_zone_3_glance.jpg').write_bytes(b'\xff\xd8glance3')
    (root / 'last.jpg').write_bytes(b'\xff\xd8last')
    (root / 'last_boxes.jpg').write_bytes(b'\xff\xd8boxes')
    (root / 'last_response.json').write_text(json.dumps({
        'model': 'gemini-x', 'latency_s': 3.2, 'raw': '[...]',
        'detections': [{'label': 'pic_cat', 'zone': 'zone_3', 'conf': 0.85, 'box_2d': [0, 465, 122, 750], 'x': 1.0},
                       {'label': 'hole', 'zone': 'zone_3', 'conf': 0.95, 'box_2d': [273, 650, 353, 725]}]}))
    token = tmp_path / 'token'
    token.write_text('secret')
    return str(root)


def test_zone_img_rejects_traversal(tmp_path):
    root = make_vlm_dir(tmp_path)
    for bad in ('../token', '../../token', '..', '', 'frames/1796925836_zone_1.jpg', '1796925836_zone_1.jpg/../../token',
                '1796925836_zone_1.jpg\n', '1796925836_zone_1.png', 'last.jpg', '/etc/passwd', '1_zone_1.jpg%00', None,
                '../token_zone_1_glance.jpg', '1796925836_zone_1_glance/../../token.jpg', '1796925836_zone_1_../token.jpg',
                '1796925836_zone_1_glance.jpg/../../token', '1796925836_zone_1_glance.jpg\n',
                'frames/1796925836_zone_1_glance.jpg', '1796925836_zone_1_glance.png', '1796925836_zone_1_glance.jpg%00',
                '1796925836_zone_1_Glance.jpg', '..\\1796925836_zone_1_glance.jpg', '1796925836_zone_1_glänce.jpg'):
        code, body, *_ = panel_extras.zone_img_response(bad, root)
        assert code == 400, bad
        assert isinstance(body, dict) and 'error' in body


def test_zone_img_serves_frames_and_last(tmp_path):
    root = make_vlm_dir(tmp_path)
    assert panel_extras.zone_img_response('1796925836_zone_1.jpg', root) == (200, b'\xff\xd8frame1', 'image/jpeg')
    assert panel_extras.zone_img_response('1796925850_zone_1_glance.jpg', root) == (200, b'\xff\xd8glance1', 'image/jpeg')
    assert panel_extras.zone_img_response('last', root) == (200, b'\xff\xd8last', 'image/jpeg')
    assert panel_extras.zone_img_response('last_boxes', root) == (200, b'\xff\xd8boxes', 'image/jpeg')
    code, body, *_ = panel_extras.zone_img_response('1796925111_zone_2.jpg', root)
    assert code == 404 and 'error' in body


def test_zones_summary(tmp_path):
    root = make_vlm_dir(tmp_path)
    z = panel_extras.zones_summary(root)
    assert z['zones'] == {'zone_1': {'file': '1796925850_zone_1_glance.jpg', 't': 1796925850, 'kind': 'glance'},
                          'zone_3': {'file': '1796925900_zone_3.jpg', 't': 1796925900, 'kind': 'scan'}}
    last = z['last']
    assert set(last) == {'zone', 't', 'model', 'latency_s', 'detections'}
    assert last['zone'] == 'zone_3' and last['model'] == 'gemini-x' and last['latency_s'] == 3.2
    assert abs(last['t'] - time.time()) < 60
    assert last['detections'] == [{'label': 'pic_cat', 'conf': 0.85, 'box_2d': [0, 465, 122, 750]},
                                  {'label': 'hole', 'conf': 0.95, 'box_2d': [273, 650, 353, 725]}]
    json.dumps(z)


def test_zones_summary_zone_falls_back_to_newest_frame(tmp_path):
    root = make_vlm_dir(tmp_path)
    resp = json.loads(open(root + '/last_response.json').read())
    for d in resp['detections']:
        d.pop('zone', None)
    open(root + '/last_response.json', 'w').write(json.dumps(resp))
    assert panel_extras.zones_summary(root)['last']['zone'] == 'zone_3'          # newest frame


def test_zones_summary_missing_or_broken(tmp_path):
    assert panel_extras.zones_summary(str(tmp_path / 'nothing')) == {'zones': {}, 'last': None}
    root = make_vlm_dir(tmp_path)
    open(root + '/last_response.json', 'w').write('{broken')
    z = panel_extras.zones_summary(root)
    assert z['last'] is None and 'zone_1' in z['zones']


# ---------------------------------------------------------------- review fixes: exit behaviour, bag grace, watcher
def test_bag_shutdown_lets_the_recorder_close_its_bag(tmp_path):
    """SIGINT, not SIGKILL: a recorder that finalizes on SIGINT leaves its 'metadata.yaml' behind."""
    script = ";".join(["import os,signal,sys,time", "d=sys.argv[1]", "os.makedirs(d)",
                        "fin=lambda *a:(open(os.path.join(d,'metadata.yaml'),'w').write('ok'),sys.exit(0))",
                        "signal.signal(signal.SIGINT,fin)", "time.sleep(60)"])
    cmd = lambda path, topics: ['python3', '-c', script, path]  # noqa: E731
    rec = panel_extras.BagRecorder(str(tmp_path / 'bags'), panel_extras.BagGuard(), free_mb=lambda: 5000.0, cmd_builder=cmd, poll=0.1)
    name = rec.start(['/rosout'], 'exit')
    assert wait_for(lambda: os.path.isdir(tmp_path / 'bags' / name))
    time.sleep(0.3)
    t0 = time.time()
    rec.shutdown()
    assert time.time() - t0 < 3
    assert (tmp_path / 'bags' / name / 'metadata.yaml').exists()
    assert not rec.busy()
    st = rec.status()
    assert st['recording'] is False and st['stopped_reason'] == 'bridge exiting'


def test_bag_shutdown_kills_after_grace(tmp_path):
    script = ('import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);print("ready",flush=True);time.sleep(60)')
    cmd = lambda path, topics: ['python3', '-c', script]  # noqa: E731
    logs = []
    rec = panel_extras.BagRecorder(str(tmp_path / 'bags'), panel_extras.BagGuard(), free_mb=lambda: 5000.0, cmd_builder=cmd,
                                   poll=0.1, log=logs.append)
    rec.start(['/rosout'], 'stubborn')
    time.sleep(0.5)
    t0 = time.time()
    rec.shutdown(grace=0.6)
    assert 0.5 < time.time() - t0 < 4
    assert not rec.busy()
    assert any('SIGKILL' in l for l in logs)


def test_bag_shutdown_without_recording_is_harmless(tmp_path):
    rec, _ = make_recorder(tmp_path)
    rec.shutdown()
    rec.shutdown()


def test_graceful_exit_zeroes_wheels_and_stops_recording(tmp_path):
    rec, _ = make_recorder(tmp_path)
    pub = Recorder()
    g = panel_extras.TeleopGate(pub, now=Clock())
    g.command(0.2, 0, 0.5)
    rec.start(['/rosout'], 'bye')
    time.sleep(0.4)
    panel_extras.graceful_exit(g, rec, grace=3)
    assert pub.msgs[-1] == (0.0, 0.0, 0.0)
    assert not rec.busy()


def test_bag_stop_gives_the_recorder_time_before_sigterm(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(panel_extras, 'stop_group', lambda pgid, log, **kw: calls.append(kw))
    rec, _ = make_recorder(tmp_path)
    try:
        rec.start(['/rosout'], 'grace')
        rec.stop()
    finally:
        rec.shutdown()
    assert calls == [{'term_after': 15.0, 'kill_after': 25.0}]


def test_stop_group_custom_escalation_times(spawned):
    p = spawn(spawned, ['python3', '-c', STUBBORN], stdout=subprocess.PIPE)
    assert p.stdout.readline().strip() == b'ready'
    logs = []
    t0 = time.time()
    done = threading.Event()
    panel_extras.stop_group(p.pid, logs.append, on_done=done.set, term_after=1.0, kill_after=2.0)
    assert done.wait(8)
    assert gone(p.pid) and 1.5 < time.time() - t0 < 5
    assert any('SIGTERM' in l for l in logs) and any('SIGKILL' in l for l in logs)


def test_bag_watcher_survives_errors_and_stops_unguarded_recording(tmp_path):
    state = {'n': 0}

    def flaky():
        state['n'] += 1
        if state['n'] == 2:                                   # call 1 is start(), 2 the first guard check
            raise OSError('disk gone for a moment')
        return 5000.0
    rec, logs = make_recorder(tmp_path, free=flaky)
    try:
        rec.start(['/rosout'], 'flaky')
        time.sleep(0.8)
        assert rec.status()['recording'] is True               # one error does not end the guard
        assert any('bag monitor error' in l for l in logs)
    finally:
        rec.shutdown()
    broken, logs2 = make_recorder(tmp_path / 'b', free=lambda: 1 / 0)
    try:
        broken.free_mb = lambda: 5000.0                        # let start() pass, then break the guard
        broken.start(['/rosout'], 'broken')
        broken.free_mb = lambda: 1 / 0
        assert wait_for(lambda: not broken.status()['recording'])
        assert broken.status()['stopped_reason'] == 'recording monitor failed'
    finally:
        broken.shutdown()
