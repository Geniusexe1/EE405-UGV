"""Stats + mission recording to disk.

<root>/sessions/<YYYY-MM-DD>/stats.csv     one row per /stats sample (columns: COLUMNS)
<root>/sessions/<YYYY-MM-DD>/missions.jsonl one line per finished mission:
    {command, started, ended, result, plan_s, steps:[{title,seconds,ok}], retries}
"""
import csv
import json
import os
import re
import time

from panel import humanize

MODULES = ('nav', 'yolo', 'vision', 'planner', 'ollama', 'mission', 'speech', 'bridge', 'other_ros')
COLUMNS = (['time', 't', 'robot_t', 'cpu_total', 'ram_used_mb', 'ram_total_mb', 'gpu', 'temp_cpu', 'temp_gpu', 'temp_soc',
            'disk_free_mb', 'battery_v'] +
           [f'{m}_{k}' for m in MODULES for k in ('cpu', 'ram_mb', 'procs')])
ACTIVE = ('EXPLORING', 'PLANNING', 'EXECUTING')
END = ('DONE', 'FAILED', 'CANCELLED')
DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')
_RETRY = re.compile(r're-stack \d+/\d+')


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


class Recorder:
    def __init__(self, root):
        self.root = root
        self.missions = []                 # finished missions of this run
        self._cur = None                   # mission being tracked
        self._mod = {}                     # module -> [cpu_sum, cpu_n, ram_sum, ram_n]

    # ---- files -----------------------------------------------------------
    def _dir(self, t):
        d = os.path.join(self.root, 'sessions', time.strftime('%Y-%m-%d', time.localtime(t)))
        os.makedirs(d, exist_ok=True)
        return d

    # ---- stats -----------------------------------------------------------
    def stats_row(self, s, now=None):
        t = now or time.time()                              # laptop clock for the file name and time columns
        temps = s.get('temps') if isinstance(s.get('temps'), dict) else {}
        mods = s.get('modules') if isinstance(s.get('modules'), dict) else {}
        row = {'time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t)), 't': round(t, 2), 'robot_t': _num(s.get('t'))}
        for k in ('cpu_total', 'ram_used_mb', 'ram_total_mb', 'gpu', 'disk_free_mb', 'battery_v'):
            row[k] = s.get(k)
        for k in ('cpu', 'gpu', 'soc'):
            row['temp_' + k] = temps.get(k)
        for m in MODULES:
            v = mods.get(m) if isinstance(mods.get(m), dict) else {}
            for k in ('cpu', 'ram_mb', 'procs'):
                row[f'{m}_{k}'] = v.get(k)
            acc = self._mod.setdefault(m, [0.0, 0, 0.0, 0])
            if _num(v.get('cpu')) is not None:
                acc[0] += v['cpu']
                acc[1] += 1
            if _num(v.get('ram_mb')) is not None:
                acc[2] += v['ram_mb']
                acc[3] += 1
        path = os.path.join(self._dir(t), 'stats.csv')
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if new:
                w.writerow(COLUMNS)
            w.writerow(['' if row.get(c) is None else row[c] for c in COLUMNS])

    # ---- missions --------------------------------------------------------
    def on_line(self, text):
        """A ROS log line; counts retries (re-stack n/m) of the running mission."""
        if self._cur is not None and _RETRY.search(str(text or '')):
            self._cur['retries'] += 1

    def on_status(self, status, now):
        m = status.get('mission') if isinstance(status, dict) else None
        if not isinstance(m, dict):
            return
        state = str(m.get('state') or '').upper()
        cur = self._cur
        if cur is not None and state == 'EXPLORING' and cur['state'] in ('PLANNING', 'EXECUTING'):
            self._finish('CANCELLED', now)                  # a new command replaced the running one
            cur = None
        if cur is None:
            if state not in ACTIVE:
                return
            cur = self._cur = {'command': '', 'started': now, 'state': state, 'plan_t0': None, 'exec_t0': None,
                               'plan': [], 'step': 0, 'step_t0': None, 'steps': [], 'retries': 0}
        if m.get('command'):
            cur['command'] = str(m['command'])
        if isinstance(m.get('plan'), list) and m['plan']:
            cur['plan'] = m['plan']
        cur['state'] = state if state in ACTIVE else cur['state']
        if state == 'PLANNING' and cur['plan_t0'] is None:
            cur['plan_t0'] = now
        if state == 'EXECUTING':
            step = _int(m.get('step'))
            if cur['exec_t0'] is None:
                cur['exec_t0'] = now
            if step != cur['step']:
                self._close_step(cur, now, True)
                cur['step'], cur['step_t0'] = step, now
        if state in END:
            self._finish(state, now)
        elif state not in ACTIVE:
            self._finish('CANCELLED', now)                  # IDLE etc. while a mission was running

    @staticmethod
    def _close_step(cur, now, ok):
        n = cur['step']
        if n < 1 or cur['step_t0'] is None:
            return
        plan = cur['plan']
        if n <= len(plan):
            title = humanize.step_title(*humanize._split_item(plan[n - 1]))
        else:
            title = 'Step %d' % n
        cur['steps'].append({'title': title, 'seconds': round(now - cur['step_t0'], 2), 'ok': ok})
        cur['step_t0'] = None

    def _finish(self, result, now):
        cur, self._cur = self._cur, None
        self._close_step(cur, now, result == 'DONE')
        if cur['exec_t0'] is not None:
            plan_s = cur['exec_t0'] - (cur['plan_t0'] if cur['plan_t0'] is not None else cur['started'])
        elif cur['plan_t0'] is not None:
            plan_s = now - cur['plan_t0']
        else:
            plan_s = 0.0
        rec = {'command': cur['command'], 'started': cur['started'], 'ended': now, 'result': result,
               'plan_s': round(plan_s, 2), 'steps': cur['steps'], 'retries': cur['retries']}
        self.missions.append(rec)
        with open(os.path.join(self._dir(now), 'missions.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')

    # ---- reading the files back (Stats tab "load a session", export for the slides) ------------------------
    def session_dates(self):
        base = os.path.join(self.root, 'sessions')
        try:
            names = sorted(os.listdir(base))
        except OSError:
            return []
        return [n for n in names if DATE_RE.fullmatch(n) and os.path.isfile(os.path.join(base, n, 'stats.csv'))]

    def _days(self, date, since):
        """Session folders to read: one named day, or every day from `since` up to today."""
        if since is None:
            return [date or time.strftime('%Y-%m-%d')]
        day, last = time.localtime(since), time.strftime('%Y-%m-%d')
        out = []
        for i in range(31):                                  # never more than a month back
            d = time.strftime('%Y-%m-%d', time.localtime(time.mktime(day) + i * 86400))
            out.append(d)
            if d >= last:
                break
        return out

    def read_stats(self, date=None, since=None):
        """stats.csv rows as dicts of text (the CSV columns), oldest first; `since` = laptop epoch seconds."""
        rows = []
        for d in self._days(date, since):
            path = os.path.join(self.root, 'sessions', d, 'stats.csv')
            try:
                with open(path, newline='', encoding='utf-8') as f:
                    for r in csv.DictReader(f):
                        t = _float(r.get('t'))
                        if t is not None and (since is None or t >= since):
                            rows.append(r)
            except OSError:
                continue
        return rows

    def read_missions(self, date=None, since=None):
        out = []
        for d in self._days(date, since):
            try:
                with open(os.path.join(self.root, 'sessions', d, 'missions.jsonl'), encoding='utf-8') as f:
                    for line in f:
                        try:
                            m = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(m, dict) and (since is None or (_float(m.get('ended')) or 0) >= since):
                            out.append(m)
            except OSError:
                continue
        return out

    # ---- summary ---------------------------------------------------------
    def summary(self):
        ms = self.missions
        mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
        mods = {}
        for name, (cs, cn, rs, rn) in self._mod.items():
            if cn or rn:
                mods[name] = {'cpu': round(cs / cn, 2) if cn else None, 'ram_mb': round(rs / rn, 2) if rn else None}
        return {'count': len(ms),
                'success_rate': round(sum(m['result'] == 'DONE' for m in ms) / len(ms), 3) if ms else None,
                'mean_plan_s': mean([m['plan_s'] for m in ms]),
                'mean_mission_s': mean([m['ended'] - m['started'] for m in ms]),
                'modules': mods}
