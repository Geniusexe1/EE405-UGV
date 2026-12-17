import csv
import json
import os
import time

from panel.recorder import COLUMNS, MODULES, Recorder

PLAN = [{'skill': 'goto', 'arg': 'zone_2'}, {'skill': 'pick', 'arg': 'blue'},
        {'skill': 'place_on', 'arg': 'cube_red'}]


def st(state, step=0, plan=(), command='stack blue on red'):
    return {'mission': {'state': state, 'command': command, 'step': step, 'n_steps': len(plan),
                        'plan': list(plan), 'current': '', 'detail': ''}}


def read_missions(root, t):
    day = time.strftime('%Y-%m-%d', time.localtime(t))
    with open(os.path.join(root, 'sessions', day, 'missions.jsonl'), encoding='utf-8') as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def test_recorder_mission_summary(tmp_path):
    r = Recorder(str(tmp_path))
    t0 = 1_000_000.0
    r.on_status(st('IDLE'), t0)
    r.on_status(st('EXPLORING'), t0 + 1)
    r.on_status(st('PLANNING'), t0 + 5)
    r.on_status(st('EXECUTING', 1, PLAN), t0 + 11)
    r.on_status(st('EXECUTING', 1, PLAN), t0 + 12)
    r.on_status(st('EXECUTING', 2, PLAN), t0 + 31)
    r.on_line('re-stack 1/2')
    r.on_status(st('EXECUTING', 3, PLAN), t0 + 40)
    r.on_status(st('DONE', 3, PLAN), t0 + 60)
    r.on_status(st('DONE', 3, PLAN), t0 + 61)          # repeated DONE must not record twice
    m = read_missions(str(tmp_path), t0)
    assert len(m) == 1
    m = m[0]
    assert m['command'] == 'stack blue on red'
    assert m['result'] == 'DONE'
    assert m['started'] == t0 + 1 and m['ended'] == t0 + 60
    assert m['plan_s'] == 6.0                           # PLANNING at +5 -> EXECUTING at +11
    assert [s['title'] for s in m['steps']] == ['Drive to zone 2', 'Pick up the blue cube',
                                                'Put it on the red cube']
    assert [s['seconds'] for s in m['steps']] == [20.0, 9.0, 20.0]
    assert all(s['ok'] for s in m['steps'])
    assert m['retries'] == 1
    s = r.summary()
    assert s['count'] == 1 and s['success_rate'] == 1.0
    assert s['mean_plan_s'] == 6.0 and s['mean_mission_s'] == 59.0


def test_recorder_failed_and_cancelled(tmp_path):
    r = Recorder(str(tmp_path))
    t0 = 2_000_000.0
    r.on_status(st('EXPLORING'), t0)
    r.on_status(st('PLANNING'), t0 + 2)
    r.on_status(st('EXECUTING', 1, PLAN), t0 + 4)
    r.on_status(st('EXECUTING', 2, PLAN), t0 + 14)
    r.on_status(st('FAILED', 2, PLAN), t0 + 20)
    r.on_status(st('EXECUTING', 1, PLAN, 'again'), t0 + 30)       # a new mission without IDLE in between
    r.on_status(st('CANCELLED', 1, PLAN, 'again'), t0 + 35)
    ms = read_missions(str(tmp_path), t0)
    assert [m['result'] for m in ms] == ['FAILED', 'CANCELLED']
    assert [s['ok'] for s in ms[0]['steps']] == [True, False]
    assert ms[1]['command'] == 'again'
    s = r.summary()
    assert s['count'] == 2 and s['success_rate'] == 0.0


def test_summary_empty(tmp_path):
    s = Recorder(str(tmp_path)).summary()
    assert s['count'] == 0 and s['success_rate'] is None
    assert s['mean_plan_s'] is None and s['mean_mission_s'] is None and s['modules'] == {}


def test_stats_csv_columns(tmp_path):
    r = Recorder(str(tmp_path))
    row = {'t': 1_000_000.5, 'cpu_total': 31.5, 'ram_used_mb': 3900.0, 'ram_total_mb': 7600.0, 'gpu': None,
           'temps': {'cpu': 51.0, 'gpu': 49.5, 'soc': 50.0}, 'disk_free_mb': 21000, 'battery_v': 11.9,
           'modules': {'nav': {'cpu': 10.0, 'ram_mb': 300.0, 'procs': 4},
                       'ollama': {'cpu': 2.0, 'ram_mb': 1500.0, 'procs': 1}}}
    now = 1_700_000_000.0                              # laptop clock; the robot's own clock is far off
    r.stats_row(row, now)
    r.stats_row(dict(row, t=1_000_002.5), now + 2)
    day = time.strftime('%Y-%m-%d', time.localtime(now))
    path = os.path.join(str(tmp_path), 'sessions', day, 'stats.csv')
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
        f.seek(0)
        header = next(csv.reader(f))
    assert header == COLUMNS                           # one header only, then data rows
    assert len(rows) == 2
    assert rows[0]['t'] == str(now) and rows[0]['robot_t'] == '1000000.5'
    assert rows[0]['time'] == time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))
    assert rows[0]['cpu_total'] == '31.5' and rows[0]['gpu'] == ''
    assert rows[0]['temp_cpu'] == '51.0' and rows[0]['battery_v'] == '11.9'
    assert rows[0]['nav_cpu'] == '10.0' and rows[0]['ollama_ram_mb'] == '1500.0' and rows[0]['nav_procs'] == '4'
    assert rows[0]['yolo_cpu'] == ''                   # module absent -> empty cell
    assert all(f'{m}_cpu' in COLUMNS for m in MODULES)
    s = r.summary()
    assert s['modules']['nav'] == {'cpu': 10.0, 'ram_mb': 300.0}
    assert 'yolo' not in s['modules']
