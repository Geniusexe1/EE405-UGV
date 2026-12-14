"""Export for the slides: exports/<YYYYmmdd_HHMMSS>/{<chart>.png, summary.md, missions.csv, stats.csv}.

The page renders each chart to a PNG (Chart.js toBase64Image) and posts them; the numbers come from the session
files the recorder already wrote, so the export matches what the charts show.
"""
import base64
import binascii
import csv
import os
import re
import time

from panel.recorder import COLUMNS, MODULES

NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,60}')
MAX_PNG = 25 * 1024 * 1024
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
RESERVED = {'con', 'prn', 'aux', 'nul', 'summary', 'missions', 'stats'} | {f'com{i}' for i in range(10)} | {f'lpt{i}' for i in range(10)}
PART_NAMES = {'nav': 'Navigation', 'yolo': 'Person and pose detection', 'vision': 'Vision model', 'planner': 'Planner',
              'ollama': 'Ollama (language model server)', 'mission': 'Mission manager', 'speech': 'Speech',
              'bridge': 'Panel bridge', 'other_ros': 'Other ROS processes'}
MISSION_COLUMNS = ['started', 'command', 'result', 'plan_s', 'total_s', 'retries', 'steps', 'slowest_step', 'slowest_s']


def safe_name(name):
    """A chart name that is safe to use as a file name (no path, no dots, no Windows device names)."""
    if not isinstance(name, str) or not NAME_RE.fullmatch(name) or name.lower() in RESERVED:
        raise ValueError(f'bad chart name {name!r}')
    return name


def png_bytes(value):
    """A data URL or plain base64 string -> PNG bytes. Anything that is not a PNG is a ValueError."""
    if not isinstance(value, str):
        raise ValueError('a picture must be a base64 string')
    if value.startswith('data:'):
        head, _, value = value.partition(',')
        if not head.startswith('data:image/png') or ';base64' not in head:
            raise ValueError('only PNG pictures are accepted')
    if len(value) > MAX_PNG * 4 // 3 + 8:
        raise ValueError('picture too large')
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError('picture is not valid base64') from None
    if not data.startswith(PNG_MAGIC):
        raise ValueError('that is not a PNG picture')
    return data


def new_folder(root, now=None):
    base = os.path.join(root, 'exports', time.strftime('%Y%m%d_%H%M%S', time.localtime(now or time.time())))
    path, n = base, 1
    while os.path.exists(path):                              # two exports in the same second
        n += 1
        path = f'{base}_{n}'
    os.makedirs(path)
    return path


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _fmt(v, digits=1, unit=''):
    return '–' if v is None else f'{v:.{digits}f}{unit}'


def mission_row(m):
    steps = m.get('steps') or []
    slow = max(steps, key=lambda s: s.get('seconds') or 0, default=None)
    return {'started': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(m.get('started') or 0)),
            'command': m.get('command', ''), 'result': m.get('result', ''), 'plan_s': m.get('plan_s'),
            'total_s': round((m.get('ended') or 0) - (m.get('started') or 0), 1), 'retries': m.get('retries', 0),
            'steps': len(steps), 'slowest_step': slow.get('title', '') if slow else '', 'slowest_s': slow.get('seconds') if slow else ''}


def summary_markdown(stats, missions, charts, now):
    """Plain-English summary of the period for the slides notes."""
    lines = ['# Robot run summary', '', f'Exported {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))}.']
    if stats:
        t0, t1 = _f(stats[0].get('t')), _f(stats[-1].get('t'))
        span = f'{time.strftime("%H:%M:%S", time.localtime(t0))} to {time.strftime("%H:%M:%S", time.localtime(t1))}' if t0 and t1 else ''
        lines.append(f'Period: {span} ({len(stats)} samples, about {_fmt(((t1 or 0) - (t0 or 0)) / 60, 1)} min).')
    lines += ['', '## Missions', '']
    if missions:
        done = sum(m.get('result') == 'DONE' for m in missions)
        mean_plan = _mean([_f(m.get('plan_s')) for m in missions])
        mean_total = _mean([(m.get('ended') or 0) - (m.get('started') or 0) for m in missions])
        lines += [f'{len(missions)} mission{"s" if len(missions) != 1 else ""}, {round(100 * done / len(missions))}% succeeded. '
                  f'Mean planning time {_fmt(mean_plan, 1, " s")}, mean mission time {_fmt(mean_total, 0, " s")}.', '',
                  '| Started | Command | Result | Planning (s) | Total (s) | Retries |', '|---|---|---|---|---|---|']
        for m in missions:
            r = mission_row(m)
            lines.append(f'| {r["started"]} | {str(r["command"]).replace("|", "/")} | {r["result"].capitalize()} | {r["plan_s"]} | {r["total_s"]} | {r["retries"]} |')
    else:
        lines.append('No missions finished in this period.')
    lines += ['', '## Load on the robot (average and peak)', '']
    if stats:
        lines += ['| Part | CPU avg (%) | CPU peak (%) | Memory avg (MB) | Memory peak (MB) |', '|---|---|---|---|---|']
        for m in MODULES:
            cpu, ram = [_f(r.get(f'{m}_cpu')) for r in stats], [_f(r.get(f'{m}_ram_mb')) for r in stats]
            if any(x is not None for x in cpu + ram):
                mx = lambda xs: max((x for x in xs if x is not None), default=None)
                lines.append(f'| {PART_NAMES.get(m, m)} | {_fmt(_mean(cpu))} | {_fmt(mx(cpu))} | {_fmt(_mean(ram), 0)} | {_fmt(mx(ram), 0)} |')
        col = lambda k: [_f(r.get(k)) for r in stats]
        mx = lambda k: max((x for x in col(k) if x is not None), default=None)
        mn = lambda k: min((x for x in col(k) if x is not None), default=None)
        lines += ['', f'- Whole robot CPU: average {_fmt(_mean(col("cpu_total")))} %, peak {_fmt(mx("cpu_total"))} %.',
                  f'- Memory used: peak {_fmt(mx("ram_used_mb"), 0)} MB of {_fmt(mx("ram_total_mb"), 0)} MB.',
                  f'- GPU load: average {_fmt(_mean(col("gpu")))} %, peak {_fmt(mx("gpu"))} %.',
                  f'- Hottest: CPU {_fmt(mx("temp_cpu"), 0, " °C")}, GPU {_fmt(mx("temp_gpu"), 0, " °C")}, SoC {_fmt(mx("temp_soc"), 0, " °C")}.',
                  f'- Battery: from {_fmt(col("battery_v")[0], 1, " V")} to {_fmt(col("battery_v")[-1], 1, " V")} (lowest {_fmt(mn("battery_v"), 1, " V")}).']
    else:
        lines.append('No samples were recorded in this period.')
    if charts:
        lines += ['', '## Charts', '']
        lines += [f'![{n.replace("_", " ")}]({n}.png)' for n in charts]
    return '\n'.join(lines) + '\n'


def write_export(root, charts, stats, missions, now=None):
    """charts: {name: png bytes}; stats: list of CSV-column dicts; missions: list of mission records.
    -> (folder, [file names]). Validates everything first so a bad request writes nothing."""
    now = now or time.time()
    for n in charts:
        safe_name(n)
    folder = new_folder(root, now)
    names = []

    for n, data in charts.items():
        with open(os.path.join(folder, n + '.png'), 'wb') as f:
            f.write(data)
        names.append(n + '.png')
    with open(os.path.join(folder, 'stats.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS), extrasaction='ignore')
        w.writeheader()
        w.writerows(stats)
    with open(os.path.join(folder, 'missions.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=MISSION_COLUMNS)
        w.writeheader()
        w.writerows(mission_row(m) for m in missions)
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(summary_markdown(stats, missions, list(charts), now))
    names += ['stats.csv', 'missions.csv', 'summary.md']
    return folder, sorted(names)


def open_folder(path):
    """Show the folder in the file manager (Windows Explorer here). Never raises."""
    try:
        if hasattr(os, 'startfile'):
            os.startfile(path)                                # noqa: S606  (Windows only)
    except OSError:
        pass
