"""Render GIF clips (960x540, 8 fps, clean dark) by seeking the animation deterministically.
usage: python render_clips.py [scene ...]   (server must run on :8899)  -> clips/scene<N>_<mode>.gif"""
import sys, io, time
from PIL import Image
from playwright.sync_api import sync_playwright
ARGS=["--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist"]
SINGLE={10}; SPEED={9:2.0,10:3.0}       # time-lapse factor for the long sequences
SCENES=[int(a) for a in sys.argv[1:]] or [1,3,4,5,6,7,8,9,10,11,12]
FPS=8
def clip(s,mode,colors=96):
    for attempt in range(3):
        with sync_playwright() as p:
            b=p.chromium.launch(args=ARGS)
            try:
                pg=b.new_page(viewport={'width':960,'height':540}); t0=time.time()
                pg.goto(f'http://localhost:8899/docs/urdf_viewer/index.html?scene={s}&mode={mode}&clip=1&clean=1')
                pg.wait_for_function('window.__ready',timeout=180000); pg.wait_for_timeout(500)
                dur=pg.evaluate('window.__dur()'); sp=SPEED.get(s,1.0); total=dur*sp if False else dur
                n=int((dur+.5)/sp*FPS); frames=[]
                for i in range(n):
                    pg.evaluate(f'window.__seek({i*sp/FPS})')
                    frames.append(Image.open(io.BytesIO(pg.screenshot())).convert('RGB'))
                if pg.evaluate('!!window.__lost'): print('  lost, retry'); continue
                q=[f.quantize(colors=colors,dither=Image.NONE) for f in frames]
                name='sequence' if s in SINGLE else mode
                path=f'clips/scene{s}_{name}.gif'
                q[0].save(path,save_all=True,append_images=q[1:],duration=int(1000/FPS),loop=0,optimize=True,disposal=1)
                import os; sz=os.path.getsize(path)/1e6
                print(f'scene {s} {mode}: {len(frames)} frames, {sz:.1f} MB, {time.time()-t0:.0f}s',flush=True)
                if sz>6 and colors>24: colors=max(24,int(colors*.6)); print('  too big, retry with',colors,'colors'); continue
                return
            finally: b.close()
for s in SCENES:
    for m in (['after'] if s in SINGLE else ['before','after']): clip(s,m)
