"""Functional test: drive the panel against fake_bridge.py (start that first). Window stays hidden."""
import json, os, sys, time, tkinter as tk
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.environ['ROBOT_PANEL_CFG'] = os.path.join(os.path.dirname(__file__), 'cfg.json')
import robot_panel as rp
from tkinter import messagebox
messagebox.askyesno = lambda *a, **k: True
CALLS = os.path.join(os.path.dirname(__file__), 'calls.jsonl')
open(CALLS, 'w').close()
from ctypes import windll; windll.shcore.SetProcessDpiAwareness(1)
root = tk.Tk(); root.withdraw()
p = rp.Panel(root, type('A', (), {'robot': '127.0.0.1', 'token': 'test'})())
def spin(s):
    t = time.time()
    while time.time() - t < s: root.update(); time.sleep(0.02)
fails = []
def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name); cond or fails.append(name)
spin(3)
check('connected', p.connected)
check('battery shown', '11.90' in p.batt_lbl.cget('text'))
check('map loaded', p.map_meta is not None and p.map_meta['width'] == 49)
check('zones drawn', len(p.map_cv.find_all()) > 8)
check('logs arrive', any('fake bridge up' in l[3] for l in p.all_logs))
p.set_pose({'zone': 'home'}, 'home'); spin(2.5)
check('home pose', p.status['pose'] == {'x': 0.0, 'y': 0.0, 'yaw': 0.0})
p.cmd_var.set('stack blue on red'); p.send_command(); spin(7)
check('mission executing', p.state_lbl.cget('text') == 'EXECUTING')
check('plan listed', p.plan_box.size() == 4)
check('current step shown', 'step' in p.current_lbl.cget('text'))
p.do_stop(); spin(2)
check('stop -> CANCELLED', p.state_lbl.cget('text') == 'CANCELLED')
p.act_up_down('/up', 'all'); p.skill_var.set('pick'); p.skill_changed(); p.run_skill(); spin(2.5)
p.cam_on.set(True); spin(2.5)
check('camera picture', p.cam_photo is not None)
# map click: press at a point, drag right = heading 0
p.toggle_pose_mode(); x, y = p.m2c(0.5, 0.5)
ev = type('E', (), {'x': int(x), 'y': int(y)}); p.map_press(ev); ev.x += 40; p.map_drag(ev); p.map_release(ev); spin(2)
calls = [json.loads(l) for l in open(CALLS)]
paths = [c['path'] for c in calls]
check('sent all actions', paths == ['/initialpose', '/command', '/stop', '/skill', '/initialpose'] and any('already up' in l[3] for l in p.all_logs))
mp = calls[-1]['body']
check('map click pose ~(0.5,0.5,0)', abs(mp['x'] - 0.5) < 0.06 and abs(mp['y'] - 0.5) < 0.06 and abs(mp['yaw']) < 0.05)
check('skill ok logged', any('pick(red) -> ok=True' in l[3] for l in p.all_logs))
p.b.token = 'wrong'; spin(2)
check('wrong token detected', 'wrong token' in p.conn_lbl.cget('text'))
p.b.token = 'test'
root.deiconify(); root.state('zoomed'); p.cam_on.set(True); spin(3)
try:
    from PIL import ImageGrab
    ImageGrab.grab(bbox=(root.winfo_rootx(), root.winfo_rooty(), root.winfo_rootx() + root.winfo_width(),
                         root.winfo_rooty() + root.winfo_height())).save(os.path.join(os.path.dirname(__file__), 'screenshot.png'))
except Exception as e: print('screenshot failed', e)
p.close()
print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}')
