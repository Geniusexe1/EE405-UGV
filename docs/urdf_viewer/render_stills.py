"""Render the 24 slide stills (1920x1080) into ./renders. Server must run on :8899.
usage: python render_stills.py [scene ...]"""
import sys, io
from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright
CLEAN="--clean" in sys.argv
scenes=[int(a) for a in sys.argv[1:] if a.isdigit()] or (range(1,13) if CLEAN else range(1,7))
ARGS=["--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist"]
def shot(s,mode,theme):
    out=f'renders_clean/scene{s}_{mode}.png' if CLEAN else f'renders/scene{s}_{mode}_{theme}.png'
    for attempt in range(4):
        with sync_playwright() as p:
            b=p.chromium.launch(args=ARGS)
            try:
                pg=b.new_page(viewport={'width':1920,'height':1080})
                pg.goto(f'http://localhost:8899/docs/urdf_viewer/index.html?scene={s}&mode={mode}&theme={theme}&still=1'+('&clean=1' if CLEAN else ''))
                pg.wait_for_function('window.__ready',timeout=180000); pg.wait_for_timeout(1200)
                if pg.evaluate('!!window.__lost'): print('  context lost, retry'); continue
                png=pg.screenshot()
                im=Image.open(io.BytesIO(png)).convert('L').crop((0,0,1920,800))
                if ImageStat.Stat(im).stddev[0]<6: print('  blank, retry'); continue
                open(out,'wb').write(png); return True
            finally:
                b.close()
    return False
SINGLE={10}
for s in scenes:
    for mode in (('after',) if s in SINGLE else ('before','after')):
        for theme in (('dark',) if CLEAN else ('dark','light')):
            print(s,mode,theme,shot(s,mode,theme),flush=True)
