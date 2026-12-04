"""Simulated demo arena: static geometry from the saved map, random items, simple manipulation rules.

No ROS in here (testable on its own). Map frame == world frame.
"""
import math
import os

import cv2
import numpy as np
import yaml
from scipy import ndimage

COLORS = {'red': (200, 30, 35), 'green': (40, 160, 60), 'blue': (35, 70, 200)}
PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def share_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory('team5_sim')
    except Exception:
        return os.path.join(PKG_DIR, '..')


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Arena:
    """Static arena: occupancy from the map (lidar truth), tables, zones."""

    def __init__(self, cfg_path=None, table_height=None):
        cfg_path = cfg_path or os.path.join(share_dir(), 'config', 'sim_world.yaml')
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        if table_height is not None and table_height >= 0:
            self.cfg['table_height'] = float(table_height)
        self.table_h = float(self.cfg['table_height'])
        mp = os.path.expanduser(self.cfg['map'])
        with open(mp) as f:
            mcfg = yaml.safe_load(f)
        img = cv2.imread(os.path.join(os.path.dirname(mp), mcfg['image']), cv2.IMREAD_UNCHANGED)
        self.res = float(mcfg['resolution'])
        self.ox, self.oy = float(mcfg['origin'][0]), float(mcfg['origin'][1])
        img = img[::-1]                                     # row 0 = lowest y
        occ_t = mcfg.get('occupied_thresh', 0.65)
        p = (255 - img.astype(float)) / 255.0               # negate: 0 -> occupied prob 1
        self.occ = p > occ_t                                # occupied cells (walls + table blobs)
        self.unknown = (p >= mcfg.get('free_thresh', 0.25)) & ~self.occ
        self.H, self.W = self.occ.shape
        with open(os.path.expanduser(self.cfg['zones_file'])) as f:
            self.zones = (yaml.safe_load(f) or {}).get('zones', {})
        self.tables = {}
        for z, t in (self.cfg.get('tables') or {}).items():
            self.tables[z] = (float(t['x'][0]), float(t['x'][1]), float(t['y'][0]), float(t['y'][1]))
        # stale map blobs (not seen by the real lidar at the zones) are removed for lidar / collision / camera
        self.occ_live = self.occ.copy()
        ii, jj = np.nonzero(self.occ)
        cx, cy = self.ox + (jj + 0.5) * self.res, self.oy + (ii + 0.5) * self.res
        for r in (self.cfg.get('lidar_clear') or {}).values():
            m = (cx >= r['x'][0]) & (cx <= r['x'][1]) & (cy >= r['y'][0]) & (cy <= r['y'][1])
            self.occ_live[ii[m], jj[m]] = False
        # fine rasters (1 cm) for lidar sphere tracing and robot collision
        self.fres = 0.01
        f = int(round(self.res / self.fres))
        lidar_occ = np.kron(self.occ_live, np.ones((f, f), bool))
        solid = np.kron(self.occ_live | self.unknown, np.ones((f, f), bool))
        tall = self.table_h >= float(self.cfg.get('lidar_z', 0.157))
        blocks = self.table_h > float(self.cfg.get('ground_clearance', 0.03))
        for (x0, x1, y0, y1) in self.tables.values():
            i0, i1 = int((y0 - self.oy) / self.fres), int(math.ceil((y1 - self.oy) / self.fres))
            j0, j1 = int((x0 - self.ox) / self.fres), int(math.ceil((x1 - self.ox) / self.fres))
            if blocks:
                solid[max(i0, 0):i1, max(j0, 0):j1] = True
            if tall:
                lidar_occ[max(i0, 0):i1, max(j0, 0):j1] = True
        self.fine_occ = lidar_occ
        self.lidar_edt = ndimage.distance_transform_edt(~lidar_occ).astype(np.float32) * self.fres
        self.solid = solid                                  # robot body may not overlap these

    # ---------------- queries ----------------
    def table_of(self, x, y, margin=0.0):
        for z, (x0, x1, y0, y1) in self.tables.items():
            if x0 - margin <= x <= x1 + margin and y0 - margin <= y <= y1 + margin:
                return z
        return None

    def solid_at(self, xs, ys):
        i = np.floor((np.asarray(ys) - self.oy) / self.fres).astype(int)
        j = np.floor((np.asarray(xs) - self.ox) / self.fres).astype(int)
        inside = (i >= 0) & (i < self.solid.shape[0]) & (j >= 0) & (j < self.solid.shape[1])
        out = np.ones(i.shape, bool)                        # outside the map = solid
        out[inside] = self.solid[i[inside], j[inside]]
        return out

    def raycast(self, ox, oy, angles, max_range=12.0):
        """2D rays from (ox, oy) against the map's occupied cells (sphere tracing on a 1 cm EDT)."""
        n = len(angles)
        dx, dy = np.cos(angles), np.sin(angles)
        t = np.zeros(n)
        hit = np.zeros(n, bool)
        alive = np.ones(n, bool)
        E = self.lidar_edt
        Hf, Wf = E.shape
        for _ in range(300):
            x, y = ox + t * dx, oy + t * dy
            i = np.floor((y - self.oy) / self.fres).astype(int)
            j = np.floor((x - self.ox) / self.fres).astype(int)
            out = (i < 0) | (i >= Hf) | (j < 0) | (j >= Wf)
            alive &= ~out
            d = np.zeros(n)
            ok = alive
            d[ok] = E[i[ok], j[ok]]
            newhit = ok & (d <= 0.0)
            hit |= newhit
            alive &= ~newhit
            t = np.where(alive, t + np.maximum(d - 0.5 * self.fres, 0.5 * self.fres), t)
            alive &= t < max_range
            if not alive.any():
                break
        r = np.where(hit, t, np.inf)
        return r

    # map cells -> merged wall boxes for the renderer (excluding table blobs)
    def wall_boxes(self):
        """Live occupied cells (stale zone blobs removed) merged into rectangles."""
        occ = self.occ_live.copy()
        boxes = []
        used = np.zeros_like(occ)
        for i in range(self.H):
            j = 0
            while j < self.W:
                if occ[i, j] and not used[i, j]:
                    j1 = j
                    while j1 + 1 < self.W and occ[i, j1 + 1] and not used[i, j1 + 1]:
                        j1 += 1
                    i1 = i
                    while i1 + 1 < self.H and occ[i1 + 1, j:j1 + 1].all() and not used[i1 + 1, j:j1 + 1].any():
                        i1 += 1
                    used[i:i1 + 1, j:j1 + 1] = True
                    boxes.append((self.ox + j * self.res, self.ox + (j1 + 1) * self.res,
                                  self.oy + i * self.res, self.oy + (i1 + 1) * self.res))
                    j = j1 + 1
                else:
                    j += 1
        return boxes

    def zone_frame(self, zone):
        z = self.zones[zone]
        return float(z['x']), float(z['y']), float(z['yaw'])


class Items:
    """Dynamic items: cubes, button, hole, pictures. Positions in map frame."""

    def __init__(self, arena, seed=0, cfg_overrides=None):
        self.a = arena
        c = dict(arena.cfg)
        c.update(cfg_overrides or {})
        self.c = c
        self.cs = float(c['cube_size'])
        self.seed = seed
        self.events = []
        for attempt in range(50):          # a crowded draw (e.g. hole + button in the small zone_2) -> redraw
            self.rng = np.random.default_rng(seed if attempt == 0 else [seed, attempt])
            try:
                self._generate(arena, c)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f'cannot place the items for seed {seed}')

    def _generate(self, arena, c):
        rng = self.rng
        zones = [z for z in arena.tables]
        pics = list(rng.choice(c['pictures'], size=len(zones), replace=False))
        self.pictures = {}      # zone -> dict(name, centre xyz, normal(2), size)
        self.cubes = {}         # color -> dict(p xyz centre, yaw, attached, in_hole, on, zone)
        self.hole = None        # dict(zone, cx, cy, size, z)
        self.button = None      # dict(zone, cx, cy, z_top, radius, pressed)
        h = arena.table_h
        hole_zone = str(rng.choice(zones))
        button_zone = str(rng.choice(zones))
        occupied = {z: [] for z in zones}   # (x, y, radius) map frame
        for z, name in zip(zones, pics):
            zx, zy, zyaw = arena.zone_frame(z)
            # picture at the far edge of the table, facing the zone pose
            x0, x1, y0, y1 = arena.tables[z]
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            loc = (corners - [zx, zy]) @ rot2(zyaw)      # zone frame
            far = loc[:, 0].max() - 0.015
            ylo, yhi = loc[:, 1].min(), loc[:, 1].max()
            half = float(c['picture_size']) / 2
            lim = max(0.0, min(0.07, (yhi - ylo) / 2 - half - 0.01))
            py = (ylo + yhi) / 2 + rng.uniform(-lim, lim)
            pc = np.array([zx, zy]) + rot2(zyaw) @ [far, py]
            normal = -rot2(zyaw)[:, 0]                   # facing the robot
            self.pictures[z] = {'name': str(name), 'c': np.array([pc[0], pc[1], h + half]),
                                'n': normal, 'size': 2 * half}
            occupied[z].append((pc[0], pc[1], 0.06))
        # hole: the whole table in that zone; opening centred in the reachable part
        z = hole_zone
        zx, zy, zyaw = arena.zone_frame(z)
        x0, x1, y0, y1 = arena.tables[z]
        cen = (np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - [zx, zy]) @ rot2(zyaw)
        hx = float(np.clip(cen[0], 0.26, 0.32))
        hy = float(np.clip(cen[1], -0.05, 0.05))
        hc = np.array([zx, zy]) + rot2(zyaw) @ [hx, hy]
        # map-axis aligned (zone yaws are ~0 / ~pi), so the table top splits into 4 rectangles around it
        self.hole = {'zone': z, 'cx': float(hc[0]), 'cy': float(hc[1]), 'size': float(c['hole_size']),
                     'yaw': 0.0, 'z': h}
        occupied[z].append((hc[0], hc[1], float(c['hole_size']) * 0.75))
        # button
        b = c['button']
        p = self._sample(button_zone, occupied, 0.06)
        self.button = {'zone': button_zone, 'cx': p[0], 'cy': p[1], 'radius': float(b['radius']),
                       'z_base': h + float(b['base_height']), 'z_top': h + float(b['base_height']) + float(b['height']),
                       'base': float(b['base']), 'pressed': False, 'yaw': float(rng.uniform(-0.3, 0.3))}
        occupied[button_zone].append((p[0], p[1], 0.05))
        # cubes: each in a random zone
        for col in ('red', 'green', 'blue'):
            z = str(rng.choice(zones))
            p = self._sample(z, occupied, 0.025)
            zyaw = arena.zone_frame(z)[2]
            yaw = zyaw + math.radians(rng.uniform(-1, 1) * float(c['cube_yaw_max_deg']))
            self.cubes[col] = {'p': np.array([p[0], p[1], h + self.cs / 2]), 'yaw': yaw, 'attached': False,
                               'in_hole': False, 'on': 'table' if h > 0 else 'floor', 'zone': z}
            occupied[z].append((p[0], p[1], 0.025))

    def _sample(self, zone, occupied, radius):
        a, c = self.a, self.c
        zx, zy, zyaw = a.zone_frame(zone)
        x0, x1, y0, y1 = a.tables[zone]
        sep = float(c['item_min_sep'])
        for it in range(2000):
            lx = self.rng.uniform(*c['reach_x'])
            ly = self.rng.uniform(*c['reach_y'])
            p = np.array([zx, zy]) + rot2(zyaw) @ [lx, ly]
            m = 0.025
            if not (x0 + m <= p[0] <= x1 - m and y0 + m <= p[1] <= y1 - m):
                continue
            s = sep if it < 1500 else sep * 0.7
            if all(math.hypot(p[0] - ox, p[1] - oy) >= max(s, r + radius) for ox, oy, r in occupied[zone]):
                return float(p[0]), float(p[1])
        raise RuntimeError(f'cannot place item in {zone}')

    # ---------------- physics helpers ----------------
    def in_hole_xy(self, x, y, inset=0.0):
        h = self.hole
        if h is None:
            return False
        d = rot2(-h['yaw']) @ [x - h['cx'], y - h['cy']]
        s = h['size'] / 2 - inset
        return abs(d[0]) <= s and abs(d[1]) <= s

    def surface_z(self, x, y, exclude=None):
        """Height of the highest support under (x, y) and what it is."""
        best, what = 0.0, 'floor'
        if self.a.table_of(x, y) is not None:
            if self.in_hole_xy(x, y):
                best, what = self.a.table_h - float(self.c['hole_depth']), 'hole'
            else:
                best, what = self.a.table_h, 'table'
        b = self.button
        if math.hypot(x - b['cx'], y - b['cy']) <= b['base'] / 2 * 1.2:
            top = b['z_top'] if math.hypot(x - b['cx'], y - b['cy']) <= b['radius'] else b['z_base']
            if top > best:
                best, what = top, 'button'
        for col, cb in self.cubes.items():
            if col == exclude or cb['attached'] or cb['in_hole']:
                continue
            d = rot2(-cb['yaw']) @ [x - cb['p'][0], y - cb['p'][1]]
            if abs(d[0]) <= self.cs / 2 and abs(d[1]) <= self.cs / 2:
                top = cb['p'][2] + self.cs / 2
                if top > best:
                    best, what = top, f'cube_{col}'
        return best, what

    def drop(self, col, t=None):
        """Release cube ``col`` where it is: it falls straight down onto whatever is below."""
        cb = self.cubes[col]
        cb['attached'] = False
        x, y = float(cb['p'][0]), float(cb['p'][1])
        if self.a.table_of(x, y) is not None and self.in_hole_xy(x, y, inset=self.cs * 0.25):
            cb['in_hole'] = True
            cb['on'] = 'hole'
            cb['p'][2] = self.a.table_h - float(self.c['hole_depth']) + self.cs / 2
            self.events.append({'t': t, 'event': f'{col} cube dropped into the hole'})
            return 'hole'
        # support = highest thing under the cube's centre (and a cube must hold at least its centre)
        z, what = self.surface_z(x, y, exclude=col)
        fall = cb['p'][2] - self.cs / 2 - z
        cb['p'][2] = z + self.cs / 2
        cb['on'] = what
        self.events.append({'t': t, 'event': f'{col} cube released, fell {fall * 100:.1f} cm onto {what}'})
        return what

    def settle_above(self, col, t=None):
        """Cube ``col`` was removed: cubes resting on it fall."""
        for c2, cb in self.cubes.items():
            if cb['on'] == f'cube_{col}' and not cb['attached']:
                self.drop(c2, t)

    def zone_of(self, x, y):
        best, bd = None, 1e9
        for z, (x0, x1, y0, y1) in self.a.tables.items():
            d = math.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2)
            if d < bd:
                best, bd = z, d
        return best if bd < 0.6 else None

    def state(self):
        cubes = {}
        for col, cb in self.cubes.items():
            p = cb['p']
            cubes[col] = {'x': round(float(p[0]), 4), 'y': round(float(p[1]), 4), 'z': round(float(p[2]), 4),
                          'attached': cb['attached'], 'in_hole': cb['in_hole'], 'on': cb['on'],
                          'zone': self.zone_of(p[0], p[1]) if not cb['attached'] else None}
        # stacks bottom -> top
        stacks = []
        for col, cb in self.cubes.items():
            if cb['on'].startswith('cube_') or cb['attached'] or cb['in_hole']:
                continue
            s = [col]
            while True:
                above = [c2 for c2, o in self.cubes.items() if o['on'] == f'cube_{s[-1]}' and not o['attached']]
                if not above:
                    break
                s.append(above[0])
            if len(s) > 1:
                stacks.append(s)
        return {'seed': self.seed, 'table_height': self.a.table_h, 'cubes': cubes, 'stacks': stacks,
                'button': {'zone': self.button['zone'], 'x': round(self.button['cx'], 4),
                           'y': round(self.button['cy'], 4), 'z_top': round(self.button['z_top'], 4),
                           'pressed': self.button['pressed']},
                'hole': {'zone': self.hole['zone'], 'x': round(self.hole['cx'], 4), 'y': round(self.hole['cy'], 4),
                         'size': self.hole['size']},
                'pictures': {z: {'name': p['name'], 'x': round(float(p['c'][0]), 4), 'y': round(float(p['c'][1]), 4),
                                 'z': round(float(p['c'][2]), 4)} for z, p in self.pictures.items()}}
