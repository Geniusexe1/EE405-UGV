"""Arena + items -> renderer polygons."""
import math
import os

import cv2
import numpy as np

from team5_sim.render import box, poly, prism
from team5_sim.world import COLORS, share_dir

WALL = (222, 216, 202)
TABLE_TOP = (176, 128, 80)
TABLE_SIDE = (130, 92, 58)
HOLE = (22, 20, 20)
BUTTON = (215, 25, 25)
BUTTON_BASE = (45, 45, 48)
_tex_cache = {}


def picture_texture(name, px=256):
    """Picture card: the Noto emoji on white with a thin dark frame (RGB)."""
    key = (name, px)
    if key in _tex_cache:
        return _tex_cache[key]
    path = os.path.join(share_dir(), 'assets', 'pictures', f'{name}.png')
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'pictures', f'{name}.png')
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    card = np.full((px, px, 3), 250, np.uint8)
    if im is not None:
        inner = int(px * 0.84)
        im = cv2.resize(im, (inner, inner), interpolation=cv2.INTER_AREA)
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        rgb = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
        o = (px - inner) // 2
        card[o:o + inner, o:o + inner] = (rgb * a + card[o:o + inner, o:o + inner] * (1 - a)).astype(np.uint8)
    cv2.rectangle(card, (1, 1), (px - 2, px - 2), (40, 40, 40), max(2, px // 64))
    _tex_cache[key] = card
    return card


def static_polys(arena, items):
    out = []
    wh = float(arena.cfg['wall_height'])
    for (x0, x1, y0, y1) in arena.wall_boxes():
        out += box((x0 + x1) / 2, (y0 + y1) / 2, 0.0, wh, (x1 - x0) / 2, (y1 - y0) / 2, 0.0, WALL)
    h = arena.table_h
    ho = items.hole
    for z, (x0, x1, y0, y1) in arena.tables.items():
        top = max(h, 0.0005)
        if h > 0.005:
            out += [p for p in box((x0 + x1) / 2, (y0 + y1) / 2, 0.0, top, (x1 - x0) / 2, (y1 - y0) / 2, 0.0,
                                   TABLE_SIDE) if p['n'][2] < 0.5]       # sides only; top below
        if ho is not None and ho['zone'] == z:
            s = ho['size'] / 2
            hx0, hx1, hy0, hy1 = ho['cx'] - s, ho['cx'] + s, ho['cy'] - s, ho['cy'] + s
            rects = [(x0, hx0, y0, y1), (hx1, x1, y0, y1), (hx0, hx1, y0, hy0), (hx0, hx1, hy1, y1)]
            for (a0, a1, b0, b1) in rects:
                if a1 - a0 > 1e-4 and b1 - b0 > 1e-4:
                    out.append(poly([[a0, b0, top], [a1, b0, top], [a1, b1, top], [a0, b1, top]], TABLE_TOP, [0, 0, 1]))
            if h >= float(items.c['hole_depth']):
                zb = h - float(items.c['hole_depth'])
                out.append(poly([[hx0, hy0, zb], [hx1, hy0, zb], [hx1, hy1, zb], [hx0, hy1, zb]], HOLE, [0, 0, 1]))
                # inner walls, facing into the hole
                for (a, b, n) in [((hx0, hy0), (hx0, hy1), (1, 0, 0)), ((hx1, hy1), (hx1, hy0), (-1, 0, 0)),
                                  ((hx1, hy0), (hx0, hy0), (0, 1, 0)), ((hx0, hy1), (hx1, hy1), (0, -1, 0))]:
                    out.append(poly([[*a, zb], [*b, zb], [*b, top], [*a, top]], (40, 34, 30), n))
            else:   # table on/near the floor: the opening is a dark patch (no pit in the floor)
                out.append(poly([[hx0, hy0, top + 0.0005], [hx1, hy0, top + 0.0005], [hx1, hy1, top + 0.0005],
                                 [hx0, hy1, top + 0.0005]], HOLE, [0, 0, 1]))
        else:
            out.append(poly([[x0, y0, top], [x1, y0, top], [x1, y1, top], [x0, y1, top]], TABLE_TOP, [0, 0, 1]))
    # pictures: vertical cards (textured front, grey back) on a small dark stand
    for z, pic in items.pictures.items():
        c, n, s = pic['c'], np.array([*pic['n'], 0.0]), pic['size']
        right = np.array([-n[1], n[0], 0.0])
        up = np.array([0, 0, 1.0])
        tl = c - right * s / 2 + up * s / 2
        tr = c + right * s / 2 + up * s / 2
        br = c + right * s / 2 - up * s / 2
        bl = c - right * s / 2 - up * s / 2
        out.append(poly([tl, tr, br, bl], (250, 250, 250), n, tex=picture_texture(pic['name'])))
        back = [p - n * 0.004 for p in (tr, tl, bl, br)]
        out.append(poly(back, (90, 90, 90), -n))
    # button: dark base + red cap
    b = items.button
    out += box(b['cx'], b['cy'], b['z_base'] - float(items.c['button']['base_height']), b['z_base'],
               b['base'] / 2, b['base'] / 2, b['yaw'], BUTTON_BASE)
    out += prism(b['cx'], b['cy'], b['z_base'], b['z_top'] - (0.004 if b['pressed'] else 0.0), b['radius'],
                 BUTTON, top_color=(230, 40, 40))
    return out


def cube_polys(items):
    out = []
    cs = items.cs
    for col, cb in items.cubes.items():
        if cb['in_hole'] and items.a.table_h < float(items.c['hole_depth']):
            continue
        p = cb['p']
        out += box(p[0], p[1], p[2] - cs / 2, p[2] + cs / 2, cs / 2, cs / 2, cb['yaw'], COLORS[col],
                   bottom=cb['attached'], tag=col)
    return out
