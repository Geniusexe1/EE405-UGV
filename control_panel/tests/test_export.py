"""Stats export for the slides: /local/export writes exports/<time>/{*.png, summary.md, missions.csv, stats.csv}."""
import base64
import csv
import json
import os
import struct
import sys
import time
import zlib

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_server import bridge, make  # noqa: E402,F401  (fixtures)
from panel import export  # noqa: E402
from panel.recorder import COLUMNS  # noqa: E402
import server  # noqa: E402


def tiny_png(w=4, h=3):
    def chunk(kind, data):
        c = struct.pack('>I', len(data)) + kind + data
        return c + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    raw = b''.join(b'\x00' + b'\x20\x60\xe0' * w for _ in range(h))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def data_url(png):
    return 'data:image/png;base64,' + base64.b64encode(png).decode()


def fill(rec, n=5, t0=None):
    """Put n stats rows (2 s apart, ending now) and two finished missions into a recorder."""
    t0 = t0 or time.time() - 2 * n
    for i in range(n):
        rec.stats_row({'t': 100 + i, 'cpu_total': 30 + i, 'ram_used_mb': 3900, 'ram_total_mb': 7600, 'gpu': 10,
                       'temps': {'cpu': 50 + i, 'gpu': 48, 'soc': 49}, 'disk_free_mb': 21000, 'battery_v': 11.9 - i / 10,
                       'modules': {'nav': {'cpu': 12.5, 'ram_mb': 800, 'procs': 4}, 'yolo': {'cpu': 20, 'ram_mb': 600, 'procs': 1}}},
                      t0 + 2 * i)
    now = time.time()
    for k, (res, cmd) in enumerate((('DONE', 'press the button'), ('FAILED', 'stack the cubes'))):
        rec.missions.append({'command': cmd, 'started': now - 100 + 40 * k, 'ended': now - 70 + 40 * k, 'result': res,
                             'plan_s': 4.2 + k, 'steps': [{'title': 'Go to the desk', 'seconds': 11.0, 'ok': True}], 'retries': k})
        with open(os.path.join(rec._dir(now), 'missions.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec.missions[-1]) + '\n')
    return rec


def test_png_bytes_checks_what_it_gets():
    png = tiny_png()
    assert export.png_bytes(data_url(png)) == png
    assert export.png_bytes(base64.b64encode(png).decode()) == png
    for bad in ('', 'not base64 !!', base64.b64encode(b'<html>nope</html>').decode(), None, 5, 'data:image/png;base64,'):
        with pytest.raises(ValueError):
            export.png_bytes(bad)


def test_chart_names_are_file_safe():
    assert export.safe_name('ram_by_part') == 'ram_by_part'
    for bad in ('../x', 'a/b', 'a.png', '', 'x' * 61, None, 'con'):
        with pytest.raises(ValueError):
            export.safe_name(bad)


async def test_export_writes_files(make, bridge, tmp_path):
    c = await make()
    fill(c.server.app[server.RECORDER])
    png = tiny_png()
    r = await c.post('/local/export', json={'charts': {'ram_by_part': data_url(png), 'cpu_by_part': base64.b64encode(png).decode()}})
    assert r.status == 200, await r.text()
    body = await r.json()
    folder = body['folder']
    assert os.path.isdir(folder) and os.path.dirname(folder) == str(tmp_path / 'exports')
    assert len(os.path.basename(folder)) == 15 and os.path.basename(folder)[8] == '_'          # YYYYmmdd_HHMMSS
    names = sorted(os.listdir(folder))
    assert names == ['cpu_by_part.png', 'missions.csv', 'ram_by_part.png', 'stats.csv', 'summary.md']
    assert sorted(body['files']) == names
    assert open(os.path.join(folder, 'ram_by_part.png'), 'rb').read() == png
    assert c.opened == [folder]                                    # the folder was opened (faked here)

    with open(os.path.join(folder, 'stats.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and list(rows[0].keys()) == list(COLUMNS)
    with open(os.path.join(folder, 'missions.csv'), newline='', encoding='utf-8') as f:
        ms = list(csv.DictReader(f))
    assert [m['result'] for m in ms] == ['DONE', 'FAILED']
    assert ms[0]['command'] == 'press the button' and float(ms[0]['plan_s']) == 4.2
    md = open(os.path.join(folder, 'summary.md'), encoding='utf-8').read()
    assert '# ' in md and 'press the button' in md and 'Navigation' in md and 'ram_by_part.png' in md
    assert '50%' in md                                             # 1 of 2 missions succeeded


async def test_export_rejects_bad_input(make, tmp_path):
    c = await make()
    png = data_url(tiny_png())
    for body in ({'charts': {'../evil': png}}, {'charts': {'ok': 'not a png'}}, {'charts': 'x'}, {'charts': {}}, {}, []):
        r = await c.post('/local/export', json=body)
        assert r.status == 400, body
    r = await c.post('/local/export', data=b'{nope', headers={'Content-Type': 'application/json'})
    assert r.status == 400
    assert not os.path.exists(tmp_path / 'exports') or not os.listdir(tmp_path / 'exports')   # nothing half-written
    assert c.opened == []


async def test_export_is_a_local_route_not_proxied(make, bridge):
    c = await make()
    n = len(bridge.requests)
    await c.post('/local/export', json={'charts': {'a': data_url(tiny_png())}})
    assert not [p for _, p, _ in bridge.requests[n:] if 'export' in p]
    r = await c.get('/api/export')                                  # the proxy has no such robot route
    assert r.status == 404


async def test_export_only_the_period_asked_for(make, tmp_path):
    c = await make()
    fill(c.server.app[server.RECORDER], n=10)
    since = time.time() - 9                                        # roughly the last 4-5 rows
    r = await c.post('/local/export', json={'charts': {'a': data_url(tiny_png())}, 'since': since})
    folder = (await r.json())['folder']
    with open(os.path.join(folder, 'stats.csv'), newline='', encoding='utf-8') as f:
        n = len(list(csv.DictReader(f)))
    assert 3 <= n <= 6


async def test_session_route_returns_rows_and_missions(make, tmp_path):
    c = await make()
    fill(c.server.app[server.RECORDER], n=6)
    r = await c.get('/local/session')
    assert r.status == 200
    d = await r.json()
    assert d['columns'] == list(COLUMNS) and len(d['rows']) == 6
    i = d['columns'].index('cpu_total')
    assert [row[i] for row in d['rows']] == [30, 31, 32, 33, 34, 35]
    assert [m['command'] for m in d['missions']] == ['press the button', 'stack the cubes']
    assert time.strftime('%Y-%m-%d') in d['dates']
    r = await c.get('/local/session?date=../../etc')
    assert r.status == 400
    r = await c.get('/local/session?date=1999-01-01')
    assert r.status == 200 and (await r.json())['rows'] == []
    r = await c.get('/local/session?minutes=0.05')                 # only the newest rows
    assert 1 <= len((await r.json())['rows']) < 6


async def test_export_of_a_recorded_day(make, tmp_path):
    c = await make()
    fill(c.server.app[server.RECORDER], n=4)
    day = time.strftime('%Y-%m-%d')
    r = await c.post('/local/export', json={'charts': {'a': data_url(tiny_png())}, 'date': day})
    assert r.status == 200
    with open(os.path.join((await r.json())['folder'], 'stats.csv'), newline='', encoding='utf-8') as f:
        assert len(list(csv.DictReader(f))) == 4
    r = await c.post('/local/export', json={'charts': {'a': data_url(tiny_png())}, 'date': '1999-01-01'})
    assert r.status == 200                                          # an empty day still exports (headers only)
    r = await c.post('/local/export', json={'charts': {'a': data_url(tiny_png())}, 'date': '../x'})
    assert r.status == 400
