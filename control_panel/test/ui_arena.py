"""Playwright walkthrough of the Arena tab against the fake bridge (starts and stops its own processes).
Run:  py -3 test/ui_arena.py      -> docs/screens/arena_1920.png (+ arena_map_1920.png mid-way)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHOTS = os.path.join(ROOT, 'docs', 'screens')
PORT = 8801


def wait_http(url, headers=None, tries=60):
    for _ in range(tries):
        try:
            urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=1)
            return
        except Exception:
            time.sleep(0.25)
    raise SystemExit('not up: ' + url)


def main():
    cfg = os.path.join(tempfile.mkdtemp(), 'cfg.json')
    json.dump({'robot': '127.0.0.1', 'token': 'test'}, open(cfg, 'w'))
    env = dict(os.environ, ROBOT_PANEL_CFG=cfg)
    procs = [subprocess.Popen([sys.executable, os.path.join(HERE, 'fake_bridge.py')], cwd=ROOT),
             ]
    try:
        wait_http('http://127.0.0.1:8770/status', {'X-Panel-Token': 'test'})
        procs.append(subprocess.Popen([sys.executable, os.path.join(ROOT, 'server.py'), '--robot', '127.0.0.1', '--no-browser',
                                       '--port', str(PORT)], cwd=ROOT, env=env))
        wait_http(f'http://127.0.0.1:{PORT}/')
        run()
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(5)
            except Exception:
                p.kill()


def step_is(page, n):
    expect(page.locator(f'.ar-step[data-step="{n}"]')).to_have_class(__import__('re').compile(r'\bnow\b'), timeout=8000)


def run():
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel='msedge')
        page = br.new_page(viewport={'width': 1920, 'height': 1080})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('console', lambda m: errors.append(m.text) if m.type == 'error' and '503' not in m.text else None)
        page.goto(f'http://127.0.0.1:{PORT}/#arena')
        expect(page.locator('#panel-arena')).to_be_visible()
        page.wait_for_function("document.querySelector('.ar-step')", timeout=8000)
        # ---- remap walkthrough
        step_is(page, 1)
        page.get_by_role('button', name='Stop navigation').click()
        step_is(page, 2)
        page.get_by_role('button', name='Start mapping').click()
        step_is(page, 3)
        expect(page.locator('.ar-livewrap.has')).to_be_visible(timeout=8000)
        w1 = page.evaluate("document.querySelector('.ar-live').src")
        page.wait_for_timeout(2300)
        assert page.evaluate("document.querySelector('.ar-live').src") != w1, 'live map did not refresh'
        page.get_by_role('button', name='Open the Drive tab').click()
        expect(page.locator('#panel-drive')).to_be_visible()
        page.keyboard.press('8')
        expect(page.locator('#panel-arena')).to_be_visible()
        page.get_by_role('button', name='Save as arena').click()
        expect(page.get_by_text('Replace the arena map? The old one is backed up.')).to_be_visible()
        page.screenshot(path=os.path.join(SHOTS, 'arena_map_1920.png'))
        page.get_by_role('button', name='Cancel').first.click()
        expect(page.get_by_text('Replace the arena map?')).to_be_hidden()
        page.get_by_role('button', name='Save as arena').click()
        page.get_by_role('button', name='Replace the map').click()
        expect(page.locator('.ar-note.ok')).to_contain_text('arena.pgm and arena.yaml', timeout=8000)
        expect(page.locator('.ar-note.ok')).to_contain_text('backed up')
        step_is(page, 5)
        page.get_by_role('button', name='5a  Stop mapping').click()
        expect(page.get_by_role('button', name='5b  Start navigation')).to_be_enabled(timeout=8000)
        page.get_by_role('button', name='5b  Start navigation').click()
        expect(page.get_by_role('button', name='5c  Set start position')).to_be_enabled(timeout=8000)
        page.get_by_role('button', name='5c  Set start position').click()
        expect(page.locator('.ar-step[data-step="5"] .ar-hint')).to_contain_text('All done', timeout=8000)
        # ---- zone recording
        assert page.get_by_role('button', name='Zone 1').first.is_disabled()
        page.get_by_role('button', name='Start recording session').click()
        expect(page.get_by_role('button', name='End session')).to_be_visible(timeout=8000)
        key = lambda k: page.locator(f'.arkey[data-key="{k}"]')
        expect(key('1')).to_be_enabled(timeout=8000)
        drive = lambda: urllib.request.urlopen(urllib.request.Request(
            'http://127.0.0.1:8770/teleop', json.dumps({'vx': 0.3}).encode(), {'X-Panel-Token': 'test', 'Content-Type': 'application/json'}))
        for _ in range(3):
            drive()
        key('1').click()
        expect(page.locator('.ar-saved li b').first).to_have_text('Zone 1', timeout=8000)
        expect(page.locator('.ar-saved li').first).to_contain_text('→')
        expect(page.locator('.ar-out')).to_contain_text('saved zone_1')
        key('2').click()
        expect(page.locator('.ar-saved li')).to_have_count(2, timeout=8000)
        key('1r').click()
        expect(page.locator('.ar-out')).to_contain_text('box layout', timeout=8000)
        key('3r').click()                                         # zone_3 normal layout missing? the fake knows zone_3 from the sample
        expect(page.locator('.ar-saved li')).to_have_count(4, timeout=8000)
        key('w').click()
        expect(page.locator('.ar-out')).to_contain_text('wall reading', timeout=8000)
        page.wait_for_timeout(700)
        page.screenshot(path=os.path.join(SHOTS, 'arena_1920.png'))
        page.get_by_role('button', name='End session').click()
        expect(page.get_by_role('button', name='Start recording session')).to_be_visible(timeout=8000)
        assert errors == [], errors
        print('arena walkthrough OK')
        br.close()


if __name__ == '__main__':
    main()
