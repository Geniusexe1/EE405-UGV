#!/usr/bin/env python3
"""Team 5 robot panel server (laptop): http://localhost:8800

Serves web/, proxies the robot bridge (adds the token), pushes status/logs/stats/zones to every page over one
WebSocket (/ws) and records stats + mission summaries under sessions/.
Run:  py -3 server.py [--robot 10.249.39.150] [--port 8800] [--no-browser]
"""
import argparse
import asyncio
import collections
import json
import logging
import os
import sys
import time
import webbrowser

from aiohttp import WSMsgType, web

from panel import export as exportmod, humanize, speech as speechmod, ssh as sshmod, term as termmod
from panel.bridge_client import BridgeAuthError, BridgeClient, BridgeError, BridgeUnreachable
from panel.recorder import DATE_RE, Recorder

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROBOT = '10.249.39.150'
INTERVALS = dict(status=1.0, logs=1.0, stats=2.0, zones=5.0)       # seconds: 1 Hz, 1 Hz, 0.5 Hz, 0.2 Hz
LOG_KEEP = 500
log = logging.getLogger('panel')
HUB, RECORDER, WEB = web.AppKey('hub', object), web.AppKey('recorder', object), web.AppKey('web', str)
SSH, CREDS, ROOT = web.AppKey('ssh', object), web.AppKey('creds', object), web.AppKey('root', str)
SPEECH, TERMS, OPENER, ASR_PORT = (web.AppKey('speech', object), web.AppKey('terms', object), web.AppKey('opener', object),
                                   web.AppKey('asr_port', int))
QUIT_FN, QUIT_DELAY = web.AppKey('quit_fn', object), web.AppKey('quit_delay', float)
SESSION_POINTS = 3000                                # most points /local/session returns (it thins out a long day)


# ---- config file (same format as the v1 tkinter panel) ---------------------------------------------------------
def cfg_path():
    return os.environ.get('ROBOT_PANEL_CFG') or os.path.join(os.path.expanduser('~'), '.robot_panel.json')


def load_cfg():
    try:
        with open(cfg_path()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_cfg(cfg):
    try:
        with open(cfg_path(), 'w') as f:
            json.dump(cfg, f)
    except OSError:
        pass


def known_hosts_path():
    return os.path.join(os.path.dirname(os.path.abspath(cfg_path())), '.robot_panel_known_hosts')


class Creds:
    """The SSH password, in memory only, for one robot address. Never saved, logged, or sent to a page."""
    __slots__ = ('host', '_pw', 'run', 'run_job', 'copying')

    def __init__(self):
        self.host, self._pw, self.run, self.run_job, self.copying = None, None, None, None, set()

    def set(self, host, pw):
        self.host, self._pw = host, pw

    def get(self, host):
        return self._pw if self._pw and host == self.host else None

    def __repr__(self):
        return f'Creds(host={self.host!r}, password={"<set>" if self._pw else None})'


# ---- hub: caches + WebSocket fan-out + pollers ---------------------------------------------------------------
class Client:
    """One connected page: a bounded outbox drained by its own sender task, so a stalled tab cannot hold anything up."""

    def __init__(self, ws, maxsize):
        self.ws, self.q, self.task = ws, asyncio.Queue(maxsize=maxsize), None


class Hub:
    def __init__(self, client, recorder, intervals, queue_max=200):
        self.client, self.rec, self.intervals = client, recorder, intervals
        self.clients = set()
        self.queue_max = queue_max
        self._bg = set()                    # fire-and-forget tasks (toasts, closes), kept so they are not collected
        self._rec_failed = set()
        self.conn = 'reconnecting' if client.token else 'no_token'
        self.status_msg = self.stats_msg = self.zones_msg = None
        self.logs = collections.deque(maxlen=LOG_KEEP)
        self.seq = 0                        # page-visible line number: only ever grows, survives bridge restarts
        self.bridge_seq, self.last_line = 0, None
        self.tasks = []

    # -- sending
    def conn_msg(self):
        return {'type': 'conn', 'state': self.conn, 'host': self.client.host}

    def snapshot(self):
        msgs = [self.conn_msg()]
        if self.status_msg:
            msgs.append(self.status_msg)
        if self.logs:
            msgs.append({'type': 'log', 'lines': list(self.logs)})
        msgs += [m for m in (self.stats_msg, self.zones_msg) if m]
        return msgs

    def spawn(self, coro):
        t = asyncio.ensure_future(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    def add_client(self, ws):
        """Register a page and queue its snapshot in one step (no await between: no gap, no duplicate)."""
        c = Client(ws, self.queue_max)
        for m in self.snapshot():
            c.q.put_nowait(m)
        self.clients.add(c)
        c.task = asyncio.ensure_future(self._sender(c))
        return c

    def remove_client(self, c):
        self.clients.discard(c)
        if c.task is not None and c.task is not asyncio.current_task():
            c.task.cancel()

    async def _sender(self, c):
        try:
            while True:
                await c.ws.send_json(await c.q.get())
        except asyncio.CancelledError:
            raise
        except Exception:
            self.drop(c)

    def drop(self, c):
        """Disconnect a page that is gone or too slow; it reconnects and gets a fresh snapshot."""
        self.remove_client(c)
        self.spawn(self._close_ws(c.ws))

    @staticmethod
    async def _close_ws(ws):
        try:
            await asyncio.wait_for(ws.close(), 2)
        except Exception:
            pass

    async def broadcast(self, msg):
        """Never waits for a page: queues the message for every client."""
        for c in list(self.clients):
            try:
                c.q.put_nowait(msg)
            except asyncio.QueueFull:
                log.warning('a page is not reading: disconnecting it')
                self.drop(c)

    def safe_rec(self, fn, *args):
        """Recorder calls touch the disk (a file open in Excel raises): log once, never break the live feed."""
        try:
            return fn(*args)
        except Exception as e:
            if fn.__name__ not in self._rec_failed:
                self._rec_failed.add(fn.__name__)
                log.warning('recorder %s failed (%s: %s); live feed continues', fn.__name__, type(e).__name__, e)
            return None

    async def toast(self, kind, text):
        await self.broadcast({'type': 'toast', 'kind': kind, 'text': text})

    async def set_conn(self, state):
        if state != self.conn:
            self.conn = state
            await self.broadcast(self.conn_msg())

    def retarget(self, host, token):
        self.client.set_target(host, token)
        self.bridge_seq, self.last_line = 0, None
        self.conn = 'reconnecting' if token else 'no_token'

    # -- pollers
    async def poll_status(self):
        st = await self.client.get_json('/status')
        human = {'steps': humanize.steps(st.get('mission')), 'sub': ''}
        human['caption'], human['sub'] = humanize.caption(st.get('mission'), st.get('robot_said'))
        self.status_msg = dict(st, type='status', human=human)
        await self.set_conn('connected')
        await self.broadcast(self.status_msg)
        self.safe_rec(self.rec.on_status, st, time.time())

    async def poll_logs(self):
        lines = []
        for _ in range(2):
            # ask again for our newest known line: it proves the bridge is the same one (same seq, t, text); a
            # restarted bridge starts counting at 0 again and may already be past our number
            after = max(0, self.bridge_seq - 1) if self.last_line else 0
            data = await self.client.get_json('/logs', {'after': after})
            lines, seq = data.get('lines') or [], data.get('seq') or 0
            if not self.last_line:
                break
            anchor = next((ln for ln in lines if ln.get('seq') == self.bridge_seq), None)
            same = anchor is not None and (anchor.get('t'), anchor.get('text')) == self.last_line
            flood = anchor is None and len(lines) >= 500 and seq > self.bridge_seq
            if (same or flood) and seq >= self.bridge_seq:
                lines = [ln for ln in lines if ln.get('seq', 0) > self.bridge_seq]
                break
            log.info('bridge log counter went back (restart): starting over')
            self.bridge_seq, self.last_line = 0, None
            self.seq += 1
            lines = None
            await self._emit_logs([{'seq': self.seq, 't': time.time(), 'from': 'panel',
                                    'text': 'robot bridge restarted', 'human': 'Robot bridge restarted',
                                    'level': 'warn'}])
        if lines is None:
            return
        out = []
        for ln in lines:
            self.seq += 1
            text, src = str(ln.get('text', '')), str(ln.get('from', ''))
            self.safe_rec(self.rec.on_line, text)
            out.append(dict({'seq': self.seq, 'bridge_seq': ln.get('seq'), 't': ln.get('t'), 'from': src,
                             'text': text}, **humanize.line(src, text)))
        if lines:
            self.bridge_seq, self.last_line = lines[-1].get('seq', 0), (lines[-1].get('t'), lines[-1].get('text'))
        await self._emit_logs(out)

    async def _emit_logs(self, out):
        if out:
            self.logs.extend(out)
            await self.broadcast({'type': 'log', 'lines': out})

    async def poll_stats(self):
        st = await self.client.get_json('/stats')
        self.safe_rec(self.rec.stats_row, st, time.time())
        self.stats_msg = dict(st, type='stats', summary=self.safe_rec(self.rec.summary))
        await self.broadcast(self.stats_msg)

    async def poll_zones(self):
        self.zones_msg = dict(await self.client.get_json('/zones'), type='zones')
        await self.broadcast(self.zones_msg)

    async def loop(self, name, fn):
        while True:
            t0 = time.monotonic()
            try:
                if not self.client.token:
                    await self.set_conn('no_token')
                elif name == 'status' or self.conn == 'connected':
                    await fn()
            except asyncio.CancelledError:
                raise
            except BridgeAuthError:
                await self.set_conn('no_token')
            except BridgeUnreachable as e:
                if name == 'status':
                    await self.set_conn('reconnecting')
                else:
                    log.debug('%s: %s', name, e)
            except BridgeError as e:                    # e.g. an older bridge without /stats
                log.warning('%s: %s', name, e)
            except Exception:
                log.exception('%s poll failed', name)
            await asyncio.sleep(max(0.01, self.intervals[name] - (time.monotonic() - t0)))

    def start(self):
        for name, fn in (('status', self.poll_status), ('logs', self.poll_logs), ('stats', self.poll_stats),
                         ('zones', self.poll_zones)):
            self.tasks.append(asyncio.ensure_future(self.loop(name, fn)))

    async def stop(self):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.client.close()

    async def close_clients(self):
        clients, self.clients = list(self.clients), set()
        for c in clients:
            if c.task:
                c.task.cancel()
        await asyncio.gather(*[self._close_ws(c.ws) for c in clients])


# ---- handlers ---------------------------------------------------------------------------------------------------
def _local_host(value):
    host = value.split('//')[-1].split('/')[0]
    host = host.rsplit(':', 1)[0] if not host.startswith('[') else host.split(']')[0] + ']'
    return host in ('localhost', '127.0.0.1', '[::1]')


@web.middleware
async def local_only(request, handler):
    """Refuse other web sites (Origin) and DNS-rebinding names (Host): this server can drive a robot."""
    if not _local_host(request.headers.get('Host', '')) or \
            (request.headers.get('Origin') and not _local_host(request.headers['Origin'])):
        return web.json_response({'error': 'local access only'}, status=403)
    return await handler(request)


async def ws_handler(request):
    hub = request.app[HUB]
    ws = web.WebSocketResponse(heartbeat=20, timeout=2.0)
    await ws.prepare(request)
    c = hub.add_client(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.ERROR:
                break
    finally:
        hub.remove_client(c)
    return ws


async def api_connect(request):
    hub = request.app[HUB]
    try:
        body = await request.json()
    except ValueError:
        return web.json_response({'error': 'bad JSON'}, status=400)
    host = str(body.get('host') or hub.client.host).strip()
    token = str(body.get('token') or '').strip()
    password = body.get('password')
    creds = request.app[CREDS]
    if password and isinstance(password, str):
        # start the bridge over SSH (idempotent) and read its token; the password stays in this process only
        try:
            token = await request.app[SSH].start_bridge(host, password)
        except sshmod.SSHError as e:
            return web.json_response({'error': str(e)}, status=502)
        except Exception as e:                       # noqa: BLE001  (never echo e: keep the password out of anything shown)
            log.warning('connect to %s failed: %s', host, type(e).__name__)
            return web.json_response({'error': SSH_BROKE}, status=502)
        creds.set(host, password)
        log.info('bridge on %s started or found over SSH', host)
    elif not token:
        return web.json_response({'error': 'give the SSH password (or a token)'}, status=400)
    hub.retarget(host, token)
    save_cfg({'robot': host, 'token': token})
    await hub.broadcast(hub.conn_msg())
    return web.json_response({'ok': True, 'host': host, 'ssh': bool(creds.get(host))})


NEED_PW = 'Connect with the SSH password first (the panel keeps it in memory only while it runs).'
SSH_BROKE = 'The SSH connection to the robot failed unexpectedly. Check the robot is on and try again.'


async def restart_blockers(hub):
    """What a bridge restart would cut off: a mission, a recording. -> list of plain-English reasons."""
    why = []
    if mission_active(hub):
        why.append('a mission is running (it would be cancelled)')
    try:
        bag = await hub.client.get_json('/bag/status')
        if isinstance(bag, dict) and bag.get('recording'):
            why.append('a bag recording is running (it would be stopped)')
    except (BridgeError, BridgeUnreachable):
        pass                                         # bridge not answering: there is nothing to cut off
    return why


async def api_bridge_restart(request):
    """Stop and start the robot bridge over SSH. Refused with 409 {force_needed: true} while a mission or a
    recording is running, unless the body has {"force": true} (the page shows the reason first)."""
    hub, creds = request.app[HUB], request.app[CREDS]
    host = hub.client.host
    pw = creds.get(host)
    if not pw:
        return web.json_response({'error': NEED_PW}, status=409)
    try:
        body = await request.json()
    except ValueError:
        body = {}
    force = isinstance(body, dict) and body.get('force') is True
    if not force:
        why = await restart_blockers(hub)
        if why:
            return web.json_response({'error': 'Restarting the bridge now would stop it: ' + ' and '.join(why) + '.',
                                      'force_needed': True, 'reasons': why}, status=409)
    try:
        token = await request.app[SSH].restart_bridge(host, pw)
    except sshmod.SSHError as e:
        return web.json_response({'error': str(e)}, status=502)
    except Exception as e:                           # noqa: BLE001
        log.warning('bridge restart on %s failed: %s', host, type(e).__name__)
        return web.json_response({'error': SSH_BROKE}, status=502)
    log.info('bridge on %s restarted over SSH%s', host, ' (forced)' if force else '')
    hub.retarget(host, token)
    save_cfg({'robot': host, 'token': token})
    await hub.broadcast(hub.conn_msg())
    return web.json_response({'ok': True, 'host': host})


def mission_active(hub):
    m = (hub.status_msg or {}).get('mission') or {}
    return str(m.get('state', '')).upper() in ('EXPLORING', 'PLANNING', 'EXECUTING')


async def ws_run(request):
    """Run one whitelisted check script on the robot and stream its output: {type: start|line|error|exit}.
    The page sends {"type": "stop"} (or closes the socket) to stop it."""
    name = request.match_info['name']
    try:
        cmd = sshmod.command_for(name)
    except ValueError:
        return web.json_response({'error': 'unknown run'}, status=404)
    hub, creds = request.app[HUB], request.app[CREDS]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    pw = creds.get(hub.client.host)
    reason = (NEED_PW if not pw else
              f'{creds.run} is already running: stop it first.' if creds.run else
              'A mission is running: the arm check waits until it ends.' if name.startswith('arm_check') and
              mission_active(hub) else None)
    if reason:
        await ws.send_json({'type': 'error', 'text': reason})
        await ws.close()
        return ws
    creds.run = name
    run = request.app[SSH].run(hub.client.host, pw, cmd)
    creds.run_job = (run, ws)
    log.info('run %s started on %s', name, hub.client.host)

    async def reader():
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                m = json.loads(msg.data)
            except ValueError:
                continue
            if isinstance(m, dict) and m.get('type') == 'stop':
                run.stop()
        run.stop()                                   # page closed or went away: stop the script too
    rd = asyncio.ensure_future(reader())
    try:
        await ws.send_json({'type': 'start', 'name': name, 'cmd': sshmod.RUNS[name]})
        async for kind, text in run.lines():
            if ws.closed:
                break
            await ws.send_json({'type': kind, 'text': text})
        if not ws.closed:
            await ws.send_json({'type': 'exit', 'code': run.code, 'stopped': bool(run.stopped)})
    except (ConnectionResetError, RuntimeError):
        pass
    finally:
        run.stop()
        creds.run, creds.run_job = None, None
        rd.cancel()
        log.info('run %s ended (code %s)', name, run.code)
        await ws.close()
    return ws


async def local_bag_copy(request):
    """Copy ~/bags/<name> from the robot into recordings/<name>/ (SFTP, in the background; toasts when done)."""
    hub, creds = request.app[HUB], request.app[CREDS]
    try:
        name = (await request.json()).get('name')
    except (ValueError, AttributeError):
        return web.json_response({'error': 'bad JSON'}, status=400)
    if not sshmod.valid_bag_name(name):
        return web.json_response({'error': 'bad bag name'}, status=400)
    host = hub.client.host
    pw = creds.get(host)
    if not pw:
        return web.json_response({'error': NEED_PW}, status=409)
    if name in creds.copying:
        return web.json_response({'error': f'{name} is already being copied'}, status=409)
    dest_root = os.path.join(request.app[ROOT], 'recordings')
    creds.copying.add(name)

    async def job():
        try:
            n, size = await request.app[SSH].copy_bag(host, pw, name, dest_root)
            await hub.broadcast({'type': 'copy', 'name': name, 'state': 'done', 'files': n, 'size_mb': size / 1e6})
            amount = f'{size / 1e6:.1f} MB' if size >= 1e5 else f'{max(1, round(size / 1e3))} kB'
            await hub.toast('ok', f'Copied {name} to the laptop: recordings\\{name} ({amount})')
        except Exception as e:                       # noqa: BLE001
            msg = str(e) if isinstance(e, sshmod.SSHError) else f'{type(e).__name__}: {e}'
            log.warning('copy of %s failed: %s', name, msg)
            await hub.broadcast({'type': 'copy', 'name': name, 'state': 'failed', 'error': msg})
            await hub.toast('err', f'Copy of {name} failed: {msg}')
        finally:
            creds.copying.discard(name)
    hub.spawn(job())
    return web.json_response({'ok': True, 'name': name, 'dest': os.path.join(dest_root, name)}, status=202)


# ---- Task 10: stats export + session, terminals, speech ---------------------------------------------------------
def speech_info(app):
    sp = app[SPEECH]
    return {'enabled': sp.enabled, 'broken': sp.broken}


def _number(text):
    """A CSV cell -> int / float / None (empty); anything else stays text."""
    if text is None or text == '':
        return None
    try:
        f = float(text)
    except ValueError:
        return text
    return int(f) if f.is_integer() and '.' not in text and 'e' not in text.lower() else f


async def local_export(request):
    """Write exports/<time>/{<chart>.png, summary.md, missions.csv, stats.csv} and open the folder.
    Body: {"charts": {name: PNG as base64 or data URL}, "since": laptop epoch seconds | "date": "YYYY-MM-DD" (optional)}."""
    try:
        body = await request.json()
    except ValueError:
        return web.json_response({'error': 'bad JSON'}, status=400)
    pics = body.get('charts') if isinstance(body, dict) else None
    if not isinstance(pics, dict) or not pics or len(pics) > 20:
        return web.json_response({'error': 'send 1 to 20 chart pictures'}, status=400)
    since = body.get('since')
    if since is not None and (isinstance(since, bool) or not isinstance(since, (int, float)) or not 0 < since < time.time() + 3600):
        return web.json_response({'error': 'bad "since"'}, status=400)
    date = body.get('date')
    if date is not None and not (isinstance(date, str) and DATE_RE.fullmatch(date)):
        return web.json_response({'error': 'bad "date"'}, status=400)
    try:
        charts = {exportmod.safe_name(n): exportmod.png_bytes(v) for n, v in pics.items()}
    except ValueError as e:
        return web.json_response({'error': str(e)}, status=400)
    rec, root = request.app[RECORDER], request.app[ROOT]

    def work():
        folder, names = exportmod.write_export(root, charts, rec.read_stats(date=date, since=since),
                                          rec.read_missions(date=date, since=since))
        request.app[OPENER](folder)
        return folder, names
    try:
        folder, names = await asyncio.to_thread(work)
    except OSError as e:
        log.warning('export failed: %s', e)
        return web.json_response({'error': f'could not write the export: {e.strerror or type(e).__name__}'}, status=500)
    log.info('exported %d pictures to %s', len(charts), folder)
    return web.json_response({'ok': True, 'folder': folder, 'files': names})


async def local_session(request):
    """A recorded day for the Stats tab: ?date=YYYY-MM-DD (default today) &minutes=N (the newest N minutes, default 120)."""
    date = request.query.get('date') or None
    if date is not None and not DATE_RE.fullmatch(date):
        return web.json_response({'error': 'date must look like 2026-12-11'}, status=400)
    try:
        minutes = max(0.01, min(1440.0, float(request.query.get('minutes') or 120)))
    except ValueError:
        return web.json_response({'error': 'bad minutes'}, status=400)
    rec = request.app[RECORDER]
    from panel.recorder import COLUMNS

    def work():
        rows = rec.read_stats(date=date)
        if rows:
            tmax = float(rows[-1]['t'])
            rows = [r for r in rows if float(r['t']) >= tmax - minutes * 60]
        if len(rows) > SESSION_POINTS:
            step = len(rows) / SESSION_POINTS
            rows = [rows[int(i * step)] for i in range(SESSION_POINTS)]
        return ([[_number(r.get(c)) if c != 'time' else r.get(c) for c in COLUMNS] for r in rows],
                rec.read_missions(date=date), rec.session_dates())
    rows, missions, dates = await asyncio.to_thread(work)
    return web.json_response({'date': date or time.strftime('%Y-%m-%d'), 'columns': list(COLUMNS), 'rows': rows,
                              'missions': missions, 'dates': dates})


async def local_speech_get(request):
    return web.json_response(speech_info(request.app))


async def local_speech_set(request):
    """Mute / unmute the robot's voice on this laptop: {"enabled": true|false} (a real boolean)."""
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get('enabled'), bool):
        return web.json_response({'error': 'send {"enabled": true or false}'}, status=400)
    sp = request.app[SPEECH]
    sp.set_enabled(body['enabled'])
    info = speech_info(request.app)
    await request.app[HUB].broadcast(dict(info, type='speech_state'))
    return web.json_response(dict(info, ok=True))


MAX_WAV = 12 * 1024 * 1024


async def local_talk(request):
    """Push-to-talk: the page's WAV recording goes to the robot's speech recogniser; the answer is toasted."""
    wav = await request.read()
    if len(wav) < 44 or wav[:4] != b'RIFF' or wav[8:12] != b'WAVE' or len(wav) > MAX_WAV:
        return web.json_response({'error': 'that is not a WAV recording'}, status=400)
    hub = request.app[HUB]
    try:
        r = await speechmod.transcribe(hub.client.host, wav, port=request.app[ASR_PORT])
    except speechmod.SpeechError as e:
        await hub.toast('err', f'Speech: {e}')
        return web.json_response({'error': str(e)}, status=502)
    await hub.toast('ok' if r['text'] else 'err', r['message'])
    return web.json_response(dict(r, ok=True))


async def ws_term(request):
    """One terminal pane. Page -> server: binary = keystrokes, text = JSON {"type":"resize","cols","rows"}.
    Server -> page: binary = terminal output; text = JSON {"type": "ready" | "error" | "exit"}."""
    app, hub, creds = request.app, request.app[HUB], request.app[CREDS]
    cols, rows = termmod.clamp_size(request.query.get('cols'), request.query.get('rows'))
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
    await ws.prepare(request)
    host = hub.client.host
    pw = creds.get(host)
    reason = (NEED_PW if not pw else
              f'Too many terminals are open ({termmod.MAX_TERMS}). Close one first.' if len(app[TERMS]) >= termmod.MAX_TERMS
              else None)
    if reason:
        await ws.send_json({'type': 'error', 'text': reason})
        await ws.close()
        return ws
    app[TERMS].add(ws)                                    # counted while the login is in progress too
    pump = None
    try:
        opening = asyncio.ensure_future(asyncio.to_thread(app[SSH].open_shell, host, pw, cols, rows))
        try:
            shell = await asyncio.shield(opening)
        except asyncio.CancelledError:                    # the page left during the login: close the shell when it arrives
            opening.add_done_callback(lambda f: f.exception() is None and f.result().close())
            raise
        except sshmod.SSHError as e:
            await ws.send_json({'type': 'error', 'text': str(e)})
            return ws
        except Exception as e:                            # noqa: BLE001
            log.warning('terminal on %s failed: %s', host, type(e).__name__)
            await ws.send_json({'type': 'error', 'text': SSH_BROKE})
            return ws
        pump = termmod.ShellPump(shell)
        if ws.closed:                                     # left while we were logging in
            return ws
        await ws.send_json({'type': 'ready'})
        log.info('terminal opened on %s (%d open)', host, len(app[TERMS]))

        async def reader():
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    pump.write(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        m = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(m, dict) and m.get('type') == 'resize' and                             all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) for k in ('cols', 'rows')):
                        pump.resize(*termmod.clamp_size(m['cols'], m['rows']))
            pump.close()                                  # page closed: close the channel
        rd = asyncio.ensure_future(reader())
        try:
            async for chunk in pump.chunks():
                await ws.send_bytes(chunk)
            if not ws.closed:
                await ws.send_json({'type': 'exit'})
        except (ConnectionResetError, RuntimeError):
            pass
        finally:
            rd.cancel()
    finally:
        if pump:
            pump.close()
        app[TERMS].discard(ws)
        await ws.close()
    return ws


async def proxy(request, path, query=None):
    hub = request.app[HUB]
    body = await request.read() if request.can_read_body else None
    if query is None:                               # a token typed in the page is never forwarded
        query = [(k, v) for k, v in request.query.items() if k != 'token']
    try:
        status, ctype, data = await hub.client.raw(request.method, path, query, body)
    except BridgeUnreachable as e:
        if path == '/stop':
            hub.spawn(hub.toast('err', 'Stop failed: robot not reachable'))
        return web.json_response({'error': 'robot not reachable: ' + str(e)}, status=502)
    if status == 401:
        hub.spawn(hub.set_conn('no_token'))
    if path == '/stop':
        hub.spawn(hub.toast('ok' if status == 200 else 'err', 'Stop sent' if status == 200 else 'Stop failed'))
    return web.Response(status=status, body=data, headers={'Content-Type': ctype, 'Cache-Control': 'no-store'})


async def api_proxy(request):
    path = request.match_info['path']                  # already percent-decoded
    if any(ch in path for ch in '?#') or '..' in path:
        return web.json_response({'error': 'bad path'}, status=400)
    return await proxy(request, '/' + path)


async def img_zone(request):
    return await proxy(request, '/zone_img', [('file', request.match_info['file'])])


async def img_camera(request):
    return await proxy(request, '/camera.jpg', [])


async def local_summary(request):
    return web.json_response(request.app[RECORDER].summary())


async def local_config(request):
    c = request.app[HUB].client
    creds = request.app[CREDS]
    return web.json_response({'robot': c.host, 'has_token': bool(c.token), 'conn': request.app[HUB].conn,
                              'ssh': bool(creds.get(c.host)), 'run': creds.run, 'copying': sorted(creds.copying),
                              'guided_calib': sshmod.GUIDED_CALIB, 'speech': speech_info(request.app)})


def graceful_exit():
    """Same path as Ctrl+C: web.run_app catches GracefulExit, runs on_shutdown/on_cleanup, and returns."""
    raise web.GracefulExit()


async def local_quit(request):
    """Close this panel (the server on the laptop). Nothing is sent to the robot: it keeps doing what it was doing."""
    app = request.app
    hub = app[HUB]
    log.info('panel quit requested from the page')
    await hub.broadcast({'type': 'quit'})
    await hub.toast('ok', 'Panel closed')
    asyncio.get_running_loop().call_later(app[QUIT_DELAY], app[QUIT_FN])   # lets the pages receive the message first
    return web.json_response({'ok': True})


async def index(request):
    return web.FileResponse(os.path.join(request.app[WEB], 'index.html'))


def ensure_web(path):
    index_html = os.path.join(path, 'index.html')
    if not os.path.exists(index_html):
        os.makedirs(path, exist_ok=True)
        with open(index_html, 'w', encoding='utf-8') as f:
            f.write('<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><title>Robot panel</title></head>\n'
                    '<body><p>Panel loading</p></body></html>\n')


def make_app(host='', token='', bridge_port=8770, root=HERE, intervals=None, web_dir=None, queue_max=200, ssh=None,
             speech=None, opener=None, asr_port=speechmod.ASR_PORT, quit_fn=None, quit_delay=0.4,
             bridge_timeout=60.0, skill_timeout=300.0):
    app = web.Application(middlewares=[local_only], client_max_size=16 * 1024 * 1024)   # chart pictures, mic recordings
    recorder = Recorder(root)
    hub = Hub(BridgeClient(host, token, bridge_port, bridge_timeout, skill_timeout), recorder, dict(INTERVALS, **(intervals or {})), queue_max)
    app[HUB], app[RECORDER] = hub, recorder
    app[SSH] = ssh or sshmod.RobotSSH(known_hosts=known_hosts_path())
    app[CREDS], app[ROOT] = Creds(), root
    app[SPEECH] = speech or speechmod.Speech()
    app[TERMS], app[OPENER], app[ASR_PORT] = set(), opener or exportmod.open_folder, asr_port
    app[QUIT_FN], app[QUIT_DELAY] = quit_fn or graceful_exit, quit_delay
    app[WEB] = web_dir or os.path.join(HERE, 'web')
    ensure_web(app[WEB])
    app.router.add_get('/ws', ws_handler)
    app.router.add_get('/ws/run/{name}', ws_run)
    app.router.add_get('/ws/term', ws_term)
    app.router.add_post('/api/connect', api_connect)
    app.router.add_post('/api/bridge/restart', api_bridge_restart)
    app.router.add_post('/local/bag/copy', local_bag_copy)
    app.router.add_get('/api/{path:.+}', api_proxy)
    app.router.add_post('/api/{path:.+}', api_proxy)
    app.router.add_get('/img/zone/{file}', img_zone)
    app.router.add_get('/img/camera', img_camera)
    app.router.add_get('/local/summary', local_summary)
    app.router.add_get('/local/config', local_config)
    app.router.add_post('/local/export', local_export)
    app.router.add_get('/local/session', local_session)
    app.router.add_get('/local/speech', local_speech_get)
    app.router.add_post('/local/speech', local_speech_set)
    app.router.add_post('/local/talk', local_talk)
    app.router.add_post('/local/quit', local_quit)
    app.router.add_get('/', index)
    app.router.add_static('/', app[WEB])

    async def on_startup(app):
        hub.start()
        loop, sp = asyncio.get_running_loop(), app[SPEECH]

        def from_thread(msg):                             # the speech thread tells the pages without blocking itself
            try:
                asyncio.run_coroutine_threadsafe(hub.broadcast(msg), loop)
            except RuntimeError:
                pass
        sp.host_fn = lambda: hub.client.host
        sp.active_fn = lambda: hub.conn == 'connected'
        sp.text_fn = lambda: str((hub.status_msg or {}).get('robot_said') or '').strip()
        sp.on_say = lambda text: from_thread({'type': 'speech', 'text': text})
        sp.on_error = lambda text: from_thread({'type': 'toast', 'kind': 'err', 'text': text})
        sp.on_state = lambda: from_thread(dict(speech_info(app), type='speech_state'))      # it switched itself off
        if sp.autostart:
            sp.start()

    async def on_shutdown(app):                       # before aiohttp waits for open WebSocket handlers
        if app[CREDS].run_job:                        # a check script still streaming: stop it, close its page
            run, ws = app[CREDS].run_job
            run.stop()
            await Hub._close_ws(ws)
        app[SPEECH].stop()
        await asyncio.gather(*[Hub._close_ws(w) for w in list(app[TERMS])])   # each pane closes its channel
        await hub.close_clients()

    async def on_cleanup(app):
        await hub.stop()

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)
    return app


def port_in_use(port):
    import socket
    with socket.socket() as sk:
        sk.settimeout(0.5)
        return sk.connect_ex(('127.0.0.1', port)) == 0


def setup_logging(under_pyw, root=None):
    """Console logging normally. Under pyw (no console): logs/panel.log, rotating (1 MB x 3 files), so it never grows
    without bound; the aiohttp access log is off there (see main) because it would write a line per request."""
    fmt = '%(asctime)s %(levelname)s %(message)s'
    if not under_pyw:
        logging.basicConfig(level=logging.INFO, format=fmt)
        return None
    from logging.handlers import RotatingFileHandler
    folder = os.path.join(root or HERE, 'logs')
    os.makedirs(folder, exist_ok=True)
    h = RotatingFileHandler(os.path.join(folder, 'panel.log'), maxBytes=1_000_000, backupCount=3, encoding='utf-8')
    h.setFormatter(logging.Formatter(fmt))
    logging.basicConfig(level=logging.INFO, handlers=[h])
    logging.getLogger('aiohttp.access').setLevel(logging.WARNING)
    return h


def main():
    ap = argparse.ArgumentParser(description='Team 5 robot panel server')
    ap.add_argument('--robot', help='robot address (default: last used)')
    ap.add_argument('--token', help='bridge token (default: last used)')
    ap.add_argument('--port', type=int, default=8800)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    under_pyw = sys.stdout is None or sys.stderr is None       # started by pyw (Robot Panel.bat): no console, so log to a file
    setup_logging(under_pyw)
    if port_in_use(args.port):                                 # a panel is already running: just show it
        log.info('panel already running on port %d: opening the browser', args.port)
        if not args.no_browser:
            webbrowser.open(f'http://localhost:{args.port}/')
        return
    cfg = load_cfg()
    app = make_app(host=args.robot or cfg.get('robot') or DEFAULT_ROBOT, token=args.token or cfg.get('token', ''))
    if not args.no_browser:
        async def open_browser(app):
            asyncio.get_running_loop().call_later(0.5, webbrowser.open, f'http://localhost:{args.port}/')
        app.on_startup.append(open_browser)
    web.run_app(app, host='127.0.0.1', port=args.port, access_log=None if under_pyw else web.access_logger,
                print=lambda s: print(f'panel on http://localhost:{args.port}/') if sys.stdout else None)


if __name__ == '__main__':
    main()
