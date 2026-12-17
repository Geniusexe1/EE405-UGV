#!/usr/bin/env python3
"""Team 5 robot control panel (PC side, no ROS). Talks to panel_bridge.py on the robot (HTTP :8770),
plays the robot's speech (:8766) and sends push-to-talk audio (:8765).

  py -3 robot_panel.py                       normal use
  py -3 robot_panel.py --robot 127.0.0.1     e.g. against fake_bridge.py for testing

Settings (robot address + bridge token, never the SSH password) are kept in %USERPROFILE%\\.robot_panel.json.
Log history is written to logs\\ next to this file.
"""
import argparse
import io
import json
import math
import os
import queue
import re
import subprocess
import threading
import time
import tkinter as tk
import wave
from tkinter import messagebox, ttk
from urllib.parse import unquote

import requests

try:
    from PIL import Image, ImageTk
except ImportError:                      # camera view needs Pillow; everything else works without it
    Image = ImageTk = None

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.environ.get('ROBOT_PANEL_CFG') or os.path.join(os.path.expanduser('~'), '.robot_panel.json')
BRIDGE_PORT, TTS_PORT, ASR_PORT = 8770, 8766, 8765
START_SCRIPT = '~/ros2_ws/src/demo_mission/scripts/start_panel_bridge.sh'

STATE_COLORS = {'IDLE': '#8a8f98', 'LISTENING': '#4aa3df', 'EXPLORING': '#e0a526', 'PLANNING': '#b07cdb',
                'EXECUTING': '#2f9e5b', 'DONE': '#2f9e5b', 'FAILED': '#d64545', 'CANCELLED': '#d68a45'}
SOURCE_COLORS = {'llm_planner': '#b07cdb', 'mission_manager': '#4aa3df', 'skill_server': '#2f9e5b',
                 'vlm_detector': '#e0a526', 'world_model_node': '#c98b5a', 'asr_node': '#5ac9c4',
                 'robot says': '#f2f2f2', 'panel': '#9aa0a6', 'error': '#ff6b6b'}
CUBE_COLORS = {'red': '#e04848', 'green': '#3cb371', 'blue': '#4a7fe0'}
PARTS = [('nav', 'Navigation'), ('yolo', 'Cube detector'), ('ollama', 'Planner model'), ('mission', 'Mission layer')]
SKILLS = {'goto': ['zone_1', 'zone_2', 'zone_3', 'home'], 'scan_zone': [''], 'pick': ['red', 'green', 'blue'],
          'place_on': ['cube_red', 'cube_green', 'cube_blue', 'hole', 'next_to:horse', 'zone_1', 'zone_2', 'zone_3'],
          'press_button': [''], 'arm_default': ['']}
PRESETS = ['stack blue on red', 'put the green cube next to the horse', 'put red in the hole',
           'press the button', 'take the tower apart']
BG, PANEL, FG, MUTED = '#1e2127', '#272b33', '#e6e6e6', '#9aa0a6'


def load_cfg():
    try:
        with open(CFG) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_cfg(cfg):
    try:
        with open(CFG, 'w') as f:
            json.dump(cfg, f)
    except OSError:
        pass


class Bridge:
    """Thin HTTP client. Every call raises on network problems; callers run it off the UI thread."""

    def __init__(self):
        self.host, self.token = '', ''
        self.s = requests.Session()

    def url(self, path, port=BRIDGE_PORT):
        return f'http://{self.host}:{port}{path}'

    def get(self, path, timeout=3, **params):
        r = self.s.get(self.url(path), params=params, headers={'X-Panel-Token': self.token}, timeout=timeout)
        return r

    def post(self, path, body=None, timeout=10):
        return self.s.post(self.url(path), json=body or {}, headers={'X-Panel-Token': self.token}, timeout=timeout)


class Panel:
    def __init__(self, root, args):
        self.root, self.cfg = root, load_cfg()
        self.b = Bridge()
        self.b.host = args.robot or self.cfg.get('robot', '10.249.39.150')
        self.b.token = args.token or self.cfg.get('token', '')
        self.q = queue.Queue()                 # (callable,) jobs for the UI thread
        self.stop_evt = threading.Event()
        self.status, self.connected, self.log_after = {}, False, 0
        self.all_logs = []                     # (seq, t, src, text) kept for the whole session
        self.map_img = self.map_photo = None
        self.map_meta, self.scale = None, 6
        self.cam_on, self.cam_photo = tk.BooleanVar(value=False), None
        self.tts_on = tk.BooleanVar(value=True)
        self.pose_mode, self.pose_start = False, None
        self.filters = {}
        os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
        self.logfile = open(os.path.join(HERE, 'logs', time.strftime('panel_%Y%m%d_%H%M%S.log')), 'a', encoding='utf-8')
        self.recorder = None

        self.build()
        threading.Thread(target=self.poll_status, daemon=True).start()
        threading.Thread(target=self.poll_logs, daemon=True).start()
        threading.Thread(target=self.poll_camera, daemon=True).start()
        threading.Thread(target=self.tts_loop, daemon=True).start()
        self.root.after(50, self.pump)
        self.root.protocol('WM_DELETE_WINDOW', self.close)

    # ------------------------------------------------------------------ UI
    def build(self):
        r = self.root
        r.title('Team 5 Robot Panel')
        r.configure(bg=BG)
        r.geometry('1500x950')
        try:
            r.state('zoomed')                  # maximised on Windows
        except tk.TclError:
            pass
        self.scale = max(5, round(5 * r.winfo_fpixels('1i') / 96))   # map pixels per cell, follows screen scaling
        st = ttk.Style(r)
        st.theme_use('clam')
        st.configure('.', background=BG, foreground=FG, fieldbackground=PANEL)
        st.configure('TFrame', background=BG)
        st.configure('Card.TFrame', background=PANEL)
        st.configure('TLabel', background=BG, foreground=FG)
        st.configure('Card.TLabel', background=PANEL, foreground=FG)
        st.configure('Muted.TLabel', background=PANEL, foreground=MUTED)
        st.configure('TButton', background='#3a3f4a', foreground=FG, padding=6)
        st.map('TButton', background=[('active', '#4a505c'), ('disabled', '#2a2e35')])
        st.configure('Big.TButton', font=('Segoe UI', 11, 'bold'), padding=10)
        st.configure('TCheckbutton', background=PANEL, foreground=FG)
        st.map('TCheckbutton', background=[('active', PANEL)])
        st.configure('TEntry', fieldbackground='#14161a', foreground=FG, insertcolor=FG)
        st.configure('TCombobox', fieldbackground='#14161a', foreground=FG, background='#3a3f4a', arrowcolor=FG)
        st.map('TCombobox', fieldbackground=[('readonly', '#14161a')], foreground=[('readonly', FG)],
               selectbackground=[('readonly', '#14161a')], selectforeground=[('readonly', FG)])
        r.option_add('*TCombobox*Listbox.background', '#14161a')
        r.option_add('*TCombobox*Listbox.foreground', FG)

        # top bar ---------------------------------------------------------
        top = tk.Frame(r, bg=PANEL, padx=10, pady=8)
        top.pack(fill='x')
        # STOP is packed FIRST so it keeps its place even when the window is too narrow for everything else
        stop = tk.Button(top, text='STOP', command=self.do_stop, bg='#c62828', fg='white', activebackground='#e53935',
                         activeforeground='white', font=('Segoe UI', 22, 'bold'), width=8, relief='flat', bd=0)
        stop.pack(side='right', padx=4)
        r.bind_all('<Escape>', lambda e: self.do_stop())
        tk.Label(top, text='Esc = STOP', bg=PANEL, fg=MUTED).pack(side='right', padx=6)
        tk.Label(top, text='Robot', bg=PANEL, fg=MUTED).pack(side='left')
        self.ip_var = tk.StringVar(value=self.b.host)
        ttk.Entry(top, textvariable=self.ip_var, width=15).pack(side='left', padx=4)
        ttk.Button(top, text='Connect…', command=self.connect_dialog).pack(side='left', padx=4)
        self.conn_lbl = tk.Label(top, text='● not connected', bg=PANEL, fg='#d64545', font=('Segoe UI', 10, 'bold'))
        self.conn_lbl.pack(side='left', padx=10)
        self.batt_lbl = tk.Label(top, text='battery –', bg=PANEL, fg=FG, font=('Segoe UI', 12, 'bold'))
        self.batt_lbl.pack(side='left', padx=16)
        self.state_lbl = tk.Label(top, text='—', bg=PANEL, fg=MUTED, font=('Segoe UI', 24, 'bold'), width=11)
        self.state_lbl.pack(side='left', padx=16)

        body = ttk.Frame(r)
        body.pack(fill='both', expand=True, padx=8, pady=6)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # left: bring-up ------------------------------------------------------
        left = ttk.Frame(body, style='Card.TFrame', padding=10)
        left.grid(row=0, column=0, sticky='ns', padx=(0, 6))
        ttk.Label(left, text='Robot software', style='Card.TLabel', font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        ttk.Button(left, text='▶  Start everything', style='Big.TButton',
                   command=lambda: self.act_up_down('/up', 'all')).pack(fill='x', pady=(8, 4))
        ttk.Button(left, text='■  Stop everything', style='Big.TButton',
                   command=lambda: self.act_up_down('/down', 'all', confirm=True)).pack(fill='x', pady=4)
        self.lights = {}
        for key, name in PARTS:
            f = tk.Frame(left, bg=PANEL)
            f.pack(fill='x', pady=3)
            dot = tk.Label(f, text='●', bg=PANEL, fg='#555', font=('Segoe UI', 14))
            dot.pack(side='left')
            tk.Label(f, text=name, bg=PANEL, fg=FG, width=13, anchor='w').pack(side='left')
            ttk.Button(f, text='start', width=5, command=lambda k=key: self.act_up_down('/up', k)).pack(side='left')
            if key != 'ollama':
                ttk.Button(f, text='stop', width=5,
                           command=lambda k=key: self.act_up_down('/down', k, confirm=True)).pack(side='left', padx=2)
            self.lights[key] = dot
        self.parts_note = ttk.Label(left, text='', style='Muted.TLabel', wraplength=230, justify='left')
        self.parts_note.pack(anchor='w', pady=(2, 8))

        ttk.Separator(left).pack(fill='x', pady=6)
        ttk.Label(left, text='Map position', style='Card.TLabel', font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        ttk.Button(left, text='📍  I am at the start spot', style='Big.TButton',
                   command=lambda: self.set_pose({'zone': 'home'}, 'the start spot (home)')).pack(fill='x', pady=(8, 4))
        self.pose_btn = ttk.Button(left, text='Set position on the map…', command=self.toggle_pose_mode)
        self.pose_btn.pack(fill='x', pady=4)
        zf = tk.Frame(left, bg=PANEL)
        zf.pack(fill='x', pady=2)
        for z in ('zone_1', 'zone_2', 'zone_3'):
            ttk.Button(zf, text=z.replace('_', ' '), width=7,
                       command=lambda z=z: self.set_pose({'zone': z}, z)).pack(side='left', padx=1)
        self.pose_lbl = ttk.Label(left, text='pose: –', style='Muted.TLabel')
        self.pose_lbl.pack(anchor='w', pady=4)

        ttk.Separator(left).pack(fill='x', pady=6)
        ttk.Label(left, text='One skill by hand', style='Card.TLabel', font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        self.skill_var = tk.StringVar(value='goto')
        self.arg_var = tk.StringVar(value='zone_1')
        cb = ttk.Combobox(left, textvariable=self.skill_var, values=list(SKILLS), state='readonly', width=24)
        cb.pack(fill='x', pady=(6, 2))
        self.arg_cb = ttk.Combobox(left, textvariable=self.arg_var, values=SKILLS['goto'], width=24)
        self.arg_cb.pack(fill='x', pady=2)
        cb.bind('<<ComboboxSelected>>', self.skill_changed)
        self.skill_btn = ttk.Button(left, text='Run skill', command=self.run_skill)
        self.skill_btn.pack(fill='x', pady=4)

        ttk.Separator(left).pack(fill='x', pady=6)
        ttk.Checkbutton(left, text='Play robot speech here', variable=self.tts_on).pack(anchor='w')
        self.mic_btn = tk.Button(left, text='🎤  Hold to talk', bg='#3a3f4a', fg=FG, relief='flat',
                                 activebackground='#2f9e5b', font=('Segoe UI', 10, 'bold'), pady=6)
        self.mic_btn.pack(fill='x', pady=6)
        self.mic_btn.bind('<ButtonPress-1>', self.mic_down)
        self.mic_btn.bind('<ButtonRelease-1>', self.mic_up)

        # centre: command + plan --------------------------------------------
        mid = ttk.Frame(body, style='Card.TFrame', padding=10)
        mid.grid(row=0, column=1, sticky='nsew', padx=6)
        ttk.Label(mid, text='Command', style='Card.TLabel', font=('Segoe UI', 11, 'bold')).pack(anchor='w')
        cf = tk.Frame(mid, bg=PANEL)
        cf.pack(fill='x', pady=6)
        self.cmd_var = tk.StringVar()
        e = ttk.Entry(cf, textvariable=self.cmd_var, font=('Segoe UI', 13))
        e.pack(side='left', fill='x', expand=True)
        e.bind('<Return>', lambda ev: self.send_command())
        ttk.Button(cf, text='Send', style='Big.TButton', command=self.send_command).pack(side='left', padx=(6, 0))
        pf = tk.Frame(mid, bg=PANEL)
        pf.pack(fill='x')
        for p in PRESETS:
            ttk.Button(pf, text=p, command=lambda p=p: self.cmd_var.set(p)).pack(side='left', padx=2, pady=2)

        self.heard_lbl = ttk.Label(mid, text='', style='Muted.TLabel', wraplength=600)
        self.heard_lbl.pack(anchor='w', pady=(10, 0))
        self.said_lbl = tk.Label(mid, text='', bg=PANEL, fg=FG, font=('Segoe UI', 13, 'italic'), wraplength=600,
                                 justify='left', anchor='w')
        self.said_lbl.pack(anchor='w', fill='x', pady=4)

        ttk.Label(mid, text='What it is doing', style='Card.TLabel', font=('Segoe UI', 11, 'bold')).pack(anchor='w',
                                                                                                         pady=(10, 0))
        self.mission_cmd_lbl = ttk.Label(mid, text='', style='Card.TLabel', font=('Segoe UI', 11))
        self.mission_cmd_lbl.pack(anchor='w')
        self.current_lbl = tk.Label(mid, text='', bg=PANEL, fg='#2f9e5b', font=('Segoe UI', 16, 'bold'), anchor='w')
        self.current_lbl.pack(anchor='w', fill='x')
        self.detail_lbl = ttk.Label(mid, text='', style='Muted.TLabel', wraplength=600)
        self.detail_lbl.pack(anchor='w')
        self.plan_box = tk.Listbox(mid, bg='#14161a', fg=FG, font=('Consolas', 12), height=12, bd=0,
                                   highlightthickness=0, selectbackground='#2f9e5b', activestyle='none')
        self.plan_box.pack(fill='both', expand=True, pady=6)

        # right: map + camera -----------------------------------------------
        right = ttk.Frame(body, style='Card.TFrame', padding=10)
        right.grid(row=0, column=2, sticky='ns', padx=(6, 0))
        self.map_title = ttk.Label(right, text='Map', style='Card.TLabel', font=('Segoe UI', 11, 'bold'))
        self.map_title.pack(anchor='w')
        self.map_cv = tk.Canvas(right, width=49 * self.scale, height=77 * self.scale, bg='#14161a',
                                highlightthickness=0)
        self.map_cv.pack(pady=6)
        self.map_cv.bind('<ButtonPress-1>', self.map_press)
        self.map_cv.bind('<B1-Motion>', self.map_drag)
        self.map_cv.bind('<ButtonRelease-1>', self.map_release)
        ttk.Checkbutton(right, text='Camera view', variable=self.cam_on).pack(anchor='w')
        self.cam_lbl = tk.Label(right, bg='#14161a', fg=MUTED, text='camera off', width=40, height=8)
        self.cam_lbl.pack(pady=4)

        # bottom: log ---------------------------------------------------------
        bot = ttk.Frame(r, style='Card.TFrame', padding=(10, 6))
        bot.pack(fill='both', expand=False, padx=8, pady=(0, 8))
        hf = tk.Frame(bot, bg=PANEL)
        hf.pack(fill='x')
        tk.Label(hf, text='What it is thinking', bg=PANEL, fg=FG, font=('Segoe UI', 11, 'bold')).pack(side='left')
        for src, col in SOURCE_COLORS.items():
            v = tk.BooleanVar(value=True)
            self.filters[src] = v
            tk.Checkbutton(hf, text=src, variable=v, command=self.refilter, bg=PANEL, fg=col, selectcolor='#14161a',
                           activebackground=PANEL, activeforeground=col).pack(side='left', padx=2)
        self.follow = tk.BooleanVar(value=True)
        tk.Checkbutton(hf, text='follow', variable=self.follow, bg=PANEL, fg=MUTED, selectcolor='#14161a',
                       activebackground=PANEL).pack(side='right')
        lf = tk.Frame(bot, bg=PANEL)
        lf.pack(fill='both', expand=True)
        self.log = tk.Text(lf, height=11, bg='#14161a', fg=FG, font=('Consolas', 10), bd=0, wrap='word',
                           highlightthickness=0)
        sb = ttk.Scrollbar(lf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set, state='disabled')
        sb.pack(side='right', fill='y')
        self.log.pack(side='left', fill='both', expand=True)
        for src, col in SOURCE_COLORS.items():
            self.log.tag_configure(src, foreground=col)
        self.log.tag_configure('time', foreground='#5c6370')
        self.draw_map()

    # ------------------------------------------------------------ threading
    def ui(self, fn, *a):
        self.q.put((fn, a))

    def pump(self):
        # background threads must not touch Tk variables: mirror them into plain attributes here
        self.host_now = self.ip_var.get().strip() or self.b.host
        self.cam_now, self.tts_now = self.cam_on.get(), self.tts_on.get()
        try:
            while True:
                fn, a = self.q.get_nowait()
                try:
                    fn(*a)
                except Exception as e:  # noqa: BLE001
                    print('ui error:', type(e).__name__, e)
        except queue.Empty:
            pass
        if not self.stop_evt.is_set():
            self.root.after(50, self.pump)

    def bg(self, fn, *a):
        threading.Thread(target=fn, args=a, daemon=True).start()

    # ------------------------------------------------------------ connect
    def connect_dialog(self):
        host = self.ip_var.get().strip()
        d = tk.Toplevel(self.root, bg=PANEL, padx=14, pady=12)
        d.title('Connect to the robot')
        d.transient(self.root)
        tk.Label(d, text=f'Start the bridge on {host} over SSH (user ubuntu) and fetch its token.',
                 bg=PANEL, fg=FG).grid(row=0, column=0, columnspan=2, sticky='w')
        tk.Label(d, text='SSH password (not saved)', bg=PANEL, fg=MUTED).grid(row=1, column=0, sticky='w', pady=6)
        pw = ttk.Entry(d, show='•', width=24)
        pw.grid(row=1, column=1, pady=6)
        tk.Label(d, text='…or paste a token', bg=PANEL, fg=MUTED).grid(row=2, column=0, sticky='w')
        tok = ttk.Entry(d, width=24)
        tok.grid(row=2, column=1)
        msg = tk.Label(d, text='', bg=PANEL, fg=MUTED, wraplength=380, justify='left')
        msg.grid(row=4, column=0, columnspan=2, sticky='w', pady=6)

        def go():
            self.b.host = self.ip_var.get().strip()
            if tok.get().strip():
                self.set_token(tok.get().strip())
                d.destroy()
                return
            msg.config(text='starting the bridge over SSH …', fg=MUTED)
            self.bg(self.ssh_start, pw.get(), lambda ok, text: self.ui(done, ok, text))

        def done(ok, text):
            if ok:
                d.destroy()
            else:
                msg.config(text=text, fg='#ff6b6b')
        ttk.Button(d, text='Connect', command=go).grid(row=3, column=1, sticky='e', pady=6)
        pw.focus_set()
        pw.bind('<Return>', lambda e: go())

    def ssh_start(self, password, cb):
        cmd = ['plink', '-batch', '-ssh']
        if password:
            cmd += ['-pw', password]
        cmd += [f'ubuntu@{self.b.host}', START_SCRIPT]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=40,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            text = (out.stdout or '') + (out.stderr or '')
        except FileNotFoundError:
            return cb(False, 'plink (PuTTY) not found. Paste the token instead: run the start script on the robot.')
        except subprocess.TimeoutExpired:
            return cb(False, 'SSH timed out: robot off, or a different address?')
        m = re.search(r'token\s+([0-9a-f]{8,})', text)
        if not m:
            hint = ' (first time: run  plink ubuntu@<ip>  once in a terminal and accept the host key)' \
                if 'host key' in text.lower() else ''
            return cb(False, 'no token in the reply' + hint + ':\n' + text.strip()[-400:])
        self.ui(self.set_token, m.group(1))
        self.ui(self.add_line, 0, time.time(), 'panel', text.strip().splitlines()[-1].replace(m.group(1), '••••'))
        cb(True, '')

    def set_token(self, token):
        self.b.token = token
        self.cfg.update(robot=self.b.host, token=token)
        save_cfg(self.cfg)
        self.map_meta = None                  # fetch the map again
        self.log_after = 0

    # ------------------------------------------------------------ polling
    def poll_status(self):
        while not self.stop_evt.is_set():
            self.b.host = getattr(self, 'host_now', self.b.host)
            try:
                r = self.b.get('/status')
                if r.status_code == 401:
                    self.ui(self.set_conn, False, 'wrong token: Connect…')
                elif r.ok:
                    st = r.json()
                    if self.map_meta is None and st.get('map'):
                        self.fetch_map(st['map'])
                    self.ui(self.show_status, st)
                    self.ui(self.set_conn, True, '')
                else:
                    self.ui(self.set_conn, False, f'HTTP {r.status_code}')
            except requests.RequestException:
                self.ui(self.set_conn, False, 'robot not reachable')
            time.sleep(1.0)

    def poll_logs(self):
        while not self.stop_evt.is_set():
            if self.connected:
                try:
                    r = self.b.get('/logs', after=self.log_after)
                    if r.ok:
                        j = r.json()
                        if j['seq'] < self.log_after:          # bridge restarted: its counter started again
                            self.log_after = 0
                            continue
                        for ln in j['lines']:
                            self.ui(self.add_line, ln['seq'], ln['t'], ln['from'], ln['text'])
                        self.log_after = j['seq']
                except (requests.RequestException, ValueError, KeyError):
                    pass
            time.sleep(1.0)

    def poll_camera(self):
        while not self.stop_evt.is_set():
            if getattr(self, 'cam_now', False) and self.connected and Image:
                try:
                    r = self.b.get('/camera.jpg', timeout=5)
                    if r.ok and r.headers.get('Content-Type', '').startswith('image'):
                        img = Image.open(io.BytesIO(r.content))
                        img.thumbnail((400, 225))
                        self.ui(self.show_cam, img)
                    else:
                        self.ui(self.cam_lbl.config, {'text': 'no camera picture (navigation not running?)',
                                                      'image': ''})
                except (requests.RequestException, OSError):
                    pass
                time.sleep(0.8)
            else:
                if self.cam_photo is not None:
                    self.ui(self.hide_cam)
                time.sleep(0.4)

    def fetch_map(self, meta):
        try:
            r = self.b.get('/map.png')
            if r.ok and Image:
                self.map_img = Image.open(io.BytesIO(r.content)).convert('RGB')
                self.map_meta = meta
                self.ui(self.draw_map)
        except (requests.RequestException, OSError):
            pass

    # ------------------------------------------------------------ show
    def set_conn(self, ok, why):
        was = self.connected
        self.connected = ok
        if ok:
            self.conn_lbl.config(text=f'● connected  {self.b.host}', fg='#2f9e5b')
        else:
            self.conn_lbl.config(text=f'● {why}', fg='#d64545')
            if was:
                self.add_line(0, time.time(), 'error', f'lost the robot: {why}')

    def show_status(self, st):
        self.status = st
        b = st.get('battery_v')
        if b is None:
            self.batt_lbl.config(text='battery –', fg=MUTED)
        else:
            self.batt_lbl.config(text=f'battery {b:.2f} V' + ('  LOW, charge it!' if b < 10.5 else ''),
                                 fg='#ff5252' if b < 10.5 else ('#e0a526' if b < 11.3 else '#2f9e5b'))
        m = st.get('mission') or {}
        state = m.get('state') or '—'
        self.state_lbl.config(text=state, fg=STATE_COLORS.get(state, MUTED))
        run = st.get('running') or {}
        notes = []
        for key, _ in PARTS:
            p = run.get(key) or {}
            col = '#2f9e5b' if p.get('ready') else '#555'
            self.lights[key].config(fg=col)
            if key == 'ollama' and p.get('ready'):
                notes.append('model: ' + (', '.join(p.get('loaded') or []) or 'not loaded yet (first plan +20 s)'))
            if p.get('ready') and not p.get('started_by_panel') and key != 'ollama':
                notes.append(f'{key}: started in a terminal (stop it there)')
        self.parts_note.config(text='\n'.join(notes))
        pose = st.get('pose')
        self.pose_lbl.config(text='pose: –  (navigation not running)' if not pose else
                             f'pose: x {pose["x"]:.2f}  y {pose["y"]:.2f}  heading {math.degrees(pose["yaw"]):.0f}°')
        heard = st.get('robot_heard')
        self.heard_lbl.config(text=f'heard: "{heard}"' if heard else '')
        said = st.get('robot_said')
        self.said_lbl.config(text=f'🤖 "{said}"' if said else '')
        self.mission_cmd_lbl.config(text=f'command: {m["command"]}' if m.get('command') else 'no mission')
        n, step = m.get('n_steps') or 0, m.get('step') or 0
        cur = m.get('current') or ''
        active = state in ('EXPLORING', 'PLANNING', 'EXECUTING')
        self.current_lbl.config(text=(f'step {step}/{n}:  {cur}' if n and active else cur if active else ''))
        self.detail_lbl.config(text=m.get('detail') or '')
        plan = m.get('plan') or []
        items = []
        for i, p in enumerate(plan, 1):
            if isinstance(p, dict):
                a = p.get('arg', '')
                items.append(f'{i:>2}. {p.get("skill", "?")}({a})')
            else:
                items.append(f'{i:>2}. {p}')
        if list(self.plan_box.get(0, 'end')) != items:
            self.plan_box.delete(0, 'end')
            for it in items:
                self.plan_box.insert('end', it)
        self.plan_box.selection_clear(0, 'end')
        for i in range(len(items)):
            self.plan_box.itemconfig(i, fg=(MUTED if i < step - 1 else FG))
        if 0 < step <= len(items) and state in ('EXECUTING', 'PLANNING'):
            self.plan_box.selection_set(step - 1)
            self.plan_box.see(step - 1)
        self.draw_map()

    def add_line(self, seq, t, src, text):
        self.all_logs.append((seq, t, src, text))
        stamp = time.strftime('%H:%M:%S', time.localtime(t))
        self.logfile.write(f'{stamp} [{src}] {text}\n')
        self.logfile.flush()
        if self.filters[self.src_tag(src)].get():
            self.write_line(stamp, src, text)

    @staticmethod
    def src_tag(src):
        return src if src in SOURCE_COLORS else 'error'

    def write_line(self, stamp, src, text):
        self.log.configure(state='normal')
        self.log.insert('end', stamp + ' ', 'time')
        self.log.insert('end', f'{src:>16}  {text}\n', self.src_tag(src))
        if int(self.log.index('end-1c').split('.')[0]) > 4000:
            self.log.delete('1.0', '500.0')
        self.log.configure(state='disabled')
        if self.follow.get():
            self.log.see('end')

    def refilter(self):
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')
        for seq, t, src, text in self.all_logs[-3000:]:
            if self.filters[self.src_tag(src)].get():
                self.write_line(time.strftime('%H:%M:%S', time.localtime(t)), src, text)

    def show_cam(self, img):
        if not self.cam_on.get():
            return
        self.cam_photo = ImageTk.PhotoImage(img)
        self.cam_lbl.config(image=self.cam_photo, text='', width=img.width, height=img.height)

    def hide_cam(self):
        self.cam_photo = None
        self.cam_lbl.config(image='', text='camera off', width=40, height=8)

    # ------------------------------------------------------------ map
    def m2c(self, x, y):
        mm = self.map_meta
        px = (x - mm['origin'][0]) / mm['resolution']
        py = mm['height'] - (y - mm['origin'][1]) / mm['resolution']
        return px * self.scale, py * self.scale

    def c2m(self, cx, cy):
        mm = self.map_meta
        return (mm['origin'][0] + cx / self.scale * mm['resolution'],
                mm['origin'][1] + (mm['height'] - cy / self.scale) * mm['resolution'])

    def draw_map(self):
        cv = self.map_cv
        cv.delete('all')
        if not self.map_meta or self.map_img is None:
            cv.create_text(150, 200, text='map appears once\nconnected', fill=MUTED, justify='center')
            return
        mm = self.map_meta
        w, h = mm['width'] * self.scale, mm['height'] * self.scale
        if self.map_photo is None or cv.winfo_reqwidth() != w:
            cv.config(width=w, height=h)
            self.map_photo = ImageTk.PhotoImage(self.map_img.resize((w, h), Image.NEAREST))
        cv.create_image(0, 0, anchor='nw', image=self.map_photo)
        st = self.status
        for name, z in (st.get('zones') or {}).items():
            x, y = self.m2c(z['x'], z['y'])
            cv.create_rectangle(x - 14, y - 14, x + 14, y + 14, outline='#e0a526', dash=(3, 2))
            cv.create_text(x, y - 22, text=name.replace('zone_', 'Z'), fill='#e0a526', font=('Segoe UI', 9, 'bold'))
        world = st.get('world') or []
        if isinstance(world, dict):
            world = world.get('items') or []
        for it in world:
            if not isinstance(it, dict) or it.get('x') is None:
                continue
            x, y = self.m2c(it['x'], it['y'])
            lab = it.get('label', '')
            col = next((c for k, c in CUBE_COLORS.items() if k in lab), None)
            if lab.startswith('cube') and col:
                cv.create_rectangle(x - 5, y - 5, x + 5, y + 5, fill=col, outline='white')
            else:
                cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill='#c98b5a', outline='')
                cv.create_text(x + 5, y, text=lab.replace('pic_', ''), anchor='w', fill='#c98b5a',
                               font=('Segoe UI', 8))
        pose = st.get('pose')
        if pose:
            x, y = self.m2c(pose['x'], pose['y'])
            yaw = pose['yaw']
            r = 12
            cv.create_oval(x - r, y - r, x + r, y + r, outline='#4aa3df', width=2)
            cv.create_line(x, y, x + 22 * math.cos(yaw), y - 22 * math.sin(yaw), fill='#4aa3df', width=3,
                           arrow='last')
        if self.pose_start:
            x0, y0, x1, y1 = self.pose_start
            cv.create_oval(x0 - 12, y0 - 12, x0 + 12, y0 + 12, outline='#ff5252', width=2)
            cv.create_line(x0, y0, x1, y1, fill='#ff5252', width=3, arrow='last')

    def toggle_pose_mode(self):
        self.pose_mode = not self.pose_mode
        self.pose_btn.config(text='Cancel (click + drag on the map)' if self.pose_mode else 'Set position on the map…')
        self.map_title.config(text='Map — press where the robot is, drag toward where it faces' if self.pose_mode
                              else 'Map')
        self.map_cv.config(cursor='crosshair' if self.pose_mode else '')

    def map_press(self, e):
        if self.pose_mode and self.map_meta:
            self.pose_start = [e.x, e.y, e.x, e.y]
            self.draw_map()

    def map_drag(self, e):
        if self.pose_start:
            self.pose_start[2:] = [e.x, e.y]
            self.draw_map()

    def map_release(self, e):
        if not self.pose_start:
            return
        x0, y0, x1, y1 = self.pose_start
        x, y = self.c2m(x0, y0)
        yaw = math.atan2(-(y1 - y0), x1 - x0) if math.hypot(x1 - x0, y1 - y0) > 8 else 0.0
        self.pose_start = None
        self.toggle_pose_mode()
        self.set_pose({'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3)},
                      f'x {x:.2f}, y {y:.2f}, heading {math.degrees(yaw):.0f}°')
        self.draw_map()

    # ------------------------------------------------------------ actions
    def request(self, method, path, body=None, label='', timeout=15):
        """Run an action off the UI thread and log the outcome."""
        def run():
            try:
                r = (self.b.post(path, body, timeout=timeout) if method == 'POST' else self.b.get(path))
                try:
                    j = r.json()
                except ValueError:
                    j = {'error': r.text[:200]}
                if r.ok and j.get('ok', True):
                    self.ui(self.add_line, 0, time.time(), 'panel',
                            f'{label}: ' + str(j.get('did') or j.get('message') or j.get('sent') or j.get('pose') or 'ok'))
                else:
                    self.ui(self.add_line, 0, time.time(), 'error',
                            f'{label} failed: HTTP {r.status_code} {j.get("error") or j.get("message") or ""}')
            except requests.RequestException as e:
                self.ui(self.add_line, 0, time.time(), 'error', f'{label} failed: robot not reachable ({type(e).__name__})')
        self.bg(run)

    def do_stop(self):
        self.add_line(0, time.time(), 'panel', 'STOP pressed')
        self.request('POST', '/stop', label='STOP', timeout=5)

    def act_up_down(self, path, what, confirm=False):
        run = (self.status.get('running') or {})
        if path == '/up' and what == 'all' and all((run.get(k) or {}).get('ready') for k, _ in PARTS):
            self.add_line(0, time.time(), 'panel', 'everything is already up')
            return
        if confirm and not messagebox.askyesno('Stop', f'Stop {"everything" if what == "all" else what}?\n'
                                               'Only parts the panel started can be stopped.'):
            return
        self.request('POST', path, {'what': what}, label=f'{path[1:]} {what}')

    def set_pose(self, body, text):
        if not messagebox.askyesno('Map position', f'Tell the robot it is at {text}?'):
            return
        self.request('POST', '/initialpose', body, label='set position')

    def send_command(self):
        text = self.cmd_var.get().strip()
        if not text:
            return
        self.request('POST', '/command', {'text': text}, label='command')
        self.cmd_var.set('')

    def skill_changed(self, _e=None):
        vals = SKILLS[self.skill_var.get()]
        self.arg_cb.config(values=vals)
        self.arg_var.set(vals[0])

    def run_skill(self):
        name, arg = self.skill_var.get(), self.arg_var.get().strip()
        self.skill_btn.config(state='disabled', text=f'running {name}…')

        def run():
            try:
                r = self.b.post('/skill', {'name': name, 'arg': arg}, timeout=260)
                j = r.json()
                self.ui(self.add_line, 0, time.time(), 'panel' if j.get('ok') else 'error',
                        f'skill {name}({arg}) -> ok={j.get("ok")} {j.get("message") or j.get("error") or ""}')
            except (requests.RequestException, ValueError) as e:
                self.ui(self.add_line, 0, time.time(), 'error', f'skill {name} failed: {type(e).__name__}')
            self.ui(self.skill_btn.config, {'state': 'normal', 'text': 'Run skill'})
        self.bg(run)

    # ------------------------------------------------------------ speech
    def tts_loop(self):
        seq = None
        try:
            import numpy as np
            import sounddevice as sd
        except (ImportError, OSError) as e:
            self.ui(self.add_line, 0, time.time(), 'error', f'robot speech disabled: {e}')
            return
        base = None
        while not self.stop_evt.is_set():
            if not (getattr(self, 'tts_now', False) and self.connected):
                time.sleep(1.0)
                seq = None
                continue
            base = f'http://{self.b.host}:{TTS_PORT}/tts/latest'
            try:
                if seq is None:                   # start from "now": do not replay old speech
                    r = requests.get(base, params={'after': 1 << 30, 'wait': 0}, timeout=5)
                    seq = int(r.headers.get('X-TTS-Seq', 0))
                    continue
                r = requests.get(base, params={'after': seq, 'wait': 20}, timeout=30)
                if r.status_code == 200:
                    seq = int(r.headers['X-TTS-Seq'])
                    with wave.open(io.BytesIO(r.content), 'rb') as w:
                        sr, ch = w.getframerate(), w.getnchannels()
                        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, ch)
                    if self.tts_now:
                        sd.play(a, sr)
                        sd.wait()
                elif r.status_code == 204:
                    seq = min(seq, int(r.headers.get('X-TTS-Seq', seq)))   # tts node restarted
            except (requests.RequestException, ValueError, wave.Error, OSError):
                time.sleep(3.0)                   # speech node not up (mission layer off)

    def mic_down(self, _e):
        try:
            import numpy as np
            import sounddevice as sd
            info = sd.query_devices(None, 'input')
            self.mic_sr = int(info['default_samplerate'])
            self.mic_blocks = []
            self.recorder = sd.InputStream(samplerate=self.mic_sr, channels=1, dtype='int16',
                                           callback=lambda d, f, t, s: self.mic_blocks.append(d[:, 0].copy()))
            self.recorder.start()
            self._np = np
            self.mic_btn.config(text='🎤  listening… release to send', bg='#2f9e5b')
        except Exception as e:  # noqa: BLE001
            self.recorder = None
            self.add_line(0, time.time(), 'error', f'microphone: {type(e).__name__}: {e}')

    def mic_up(self, _e):
        if self.recorder is None:
            return
        self.recorder.stop()
        self.recorder.close()
        self.recorder = None
        self.mic_btn.config(text='🎤  Hold to talk', bg='#3a3f4a')
        np = self._np
        pcm = np.concatenate(self.mic_blocks) if self.mic_blocks else np.zeros(0, np.int16)
        if len(pcm) / self.mic_sr < 0.4:
            self.add_line(0, time.time(), 'panel', 'too short, hold the button while you speak')
            return
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.mic_sr)
            w.writeframes(pcm.astype(np.int16).tobytes())

        def send():
            try:
                r = requests.post(f'http://{self.b.host}:{ASR_PORT}/transcribe', data=buf.getvalue(),
                                  headers={'Content-Type': 'audio/wav'}, timeout=60)
                j = r.json()
                if j.get('error') or not r.ok:
                    self.ui(self.add_line, 0, time.time(), 'error', f'speech: {j.get("error") or r.status_code}')
                else:
                    self.ui(self.add_line, 0, time.time(), 'panel',
                            f'you said: "{j.get("text", "")}"' + (f' -> command "{j["command"]}"' if j.get('command')
                                                                  else ' (not a command)'))
            except (requests.RequestException, ValueError) as e:
                self.ui(self.add_line, 0, time.time(), 'error',
                        f'speech: robot not reachable on :{ASR_PORT} ({type(e).__name__}); mission layer up?')
        self.bg(send)

    def close(self):
        self.stop_evt.set()
        self.cfg['robot'] = self.ip_var.get().strip()
        save_cfg(self.cfg)
        self.logfile.close()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', help='robot address (default: last used, else 10.249.39.150)')
    ap.add_argument('--token', help='bridge token (default: last used)')
    a = ap.parse_args()
    root = tk.Tk()
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    Panel(root, a)
    root.mainloop()


if __name__ == '__main__':
    main()
