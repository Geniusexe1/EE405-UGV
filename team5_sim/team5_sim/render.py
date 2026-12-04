"""Tiny numpy/OpenCV rasteriser: convex planar polygons + analytic floor, z-buffer, flat shading,
textured quads (pictures). Produces an RGB image and an aligned metric depth image (pinhole K)."""
import math

import cv2
import numpy as np

LIGHT = np.array([-0.35, 0.25, 0.9])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
NEAR = 0.03


def shade(color, n):
    f = 0.55 + 0.45 * max(0.0, float(np.dot(n, LIGHT)))
    return np.clip(np.asarray(color, float) * f, 0, 255)


def poly(v, color, n=None, tex=None, cull=True, tag=None):
    v = np.asarray(v, float)
    if n is None:
        n = np.cross(v[1] - v[0], v[2] - v[0])
        n = n / (np.linalg.norm(n) + 1e-12)
    return {'v': v, 'col': np.asarray(color, float), 'n': np.asarray(n, float), 'tex': tex, 'cull': cull,
            'tag': tag}


def box(cx, cy, z0, z1, hx, hy, yaw, color, top_color=None, bottom=False, tag=None):
    """Polygons of an oriented box (outward normals, CCW seen from outside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    xy = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ R.T + [cx, cy]
    out = []
    lo = np.c_[xy, np.full(4, z0)]
    hi = np.c_[xy, np.full(4, z1)]
    out.append(poly(hi, top_color if top_color is not None else color, [0, 0, 1], tag=tag))
    if bottom:
        out.append(poly(lo[::-1], color, [0, 0, -1], tag=tag))
    for k in range(4):
        a, b = k, (k + 1) % 4
        e = xy[b] - xy[a]
        n = np.array([e[1], -e[0], 0.0])
        n /= np.linalg.norm(n) + 1e-12
        out.append(poly([lo[a], lo[b], hi[b], hi[a]], color, n, tag=tag))
    return out


def prism(cx, cy, z0, z1, r, color, n_sides=16, top_color=None):
    a = np.linspace(0, 2 * math.pi, n_sides, endpoint=False)
    xy = np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]
    out = [poly(np.c_[xy, np.full(n_sides, z1)], top_color if top_color is not None else color, [0, 0, 1])]
    for k in range(n_sides):
        b = (k + 1) % n_sides
        m = a[k] + math.pi / n_sides
        n = np.array([math.cos(m), math.sin(m), 0.0])
        out.append(poly([[*xy[k], z0], [*xy[b], z0], [*xy[b], z1], [*xy[k], z1]], color, n))
    return out


def clip_near(vc, near=NEAR):
    """Sutherland-Hodgman clip of a camera-frame polygon against z >= near."""
    out = []
    n = len(vc)
    for i in range(n):
        a, b = vc[i], vc[(i + 1) % n]
        ia, ib = a[2] >= near, b[2] >= near
        if ia:
            out.append(a)
        if ia != ib:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out) if len(out) >= 3 else None


class Renderer:
    def __init__(self, K, width, height):
        self.K = np.asarray(K, float)
        self.W, self.H = int(width), int(height)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        u, v = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        self.rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)  # z = 1
        self.sky = np.array([205, 208, 212], float)

    def render(self, T_map_cam, polys, floor=True, noise=2.0, blur=True):
        R, o = T_map_cam[:3, :3], T_map_cam[:3, 3]
        H, W = self.H, self.W
        rgb = np.empty((H, W, 3), np.float32)
        rgb[:] = self.sky
        depth = np.full((H, W), np.inf, np.float32)
        if floor:
            dz = self.rays @ R[2, :]                      # world z of each ray direction
            with np.errstate(divide='ignore', invalid='ignore'):
                t = np.where(dz < -1e-6, -o[2] / dz, np.inf)
            ok = np.isfinite(t) & (t > NEAR)
            depth[ok] = t[ok]
            dx = self.rays @ R[0, :]
            dy = self.rays @ R[1, :]
            wx, wy = o[0] + t * dx, o[1] + t * dy
            chk = ((np.floor(wx / 0.5) + np.floor(wy / 0.5)) % 2)
            base = np.array([150, 148, 140], np.float32)
            fl = base[None, None, :] * (0.93 + 0.07 * chk[..., None]) * (0.55 + 0.45 * LIGHT[2])
            rgb[ok] = fl[ok]
        Rt = R.T
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        for p in polys:
            vc = (p['v'] - o) @ R                          # = R^T (v - o)
            if (vc[:, 2] < NEAR).all():
                continue
            nc = Rt @ p['n']
            dc = float(nc @ vc[0])
            if p['cull'] and dc >= -1e-9:                  # back face (camera at the origin)
                continue
            if abs(dc) < 1e-9:
                continue
            full = (vc[:, 2] >= NEAR).all()
            vcl = vc if full else clip_near(vc)
            if vcl is None:
                continue
            uv = np.c_[fx * vcl[:, 0] / vcl[:, 2] + cx, fy * vcl[:, 1] / vcl[:, 2] + cy]
            x0 = max(int(math.floor(uv[:, 0].min())), 0)
            x1 = min(int(math.ceil(uv[:, 0].max())) + 1, W)
            y0 = max(int(math.floor(uv[:, 1].min())), 0)
            y1 = min(int(math.ceil(uv[:, 1].max())) + 1, H)
            if x0 >= x1 or y0 >= y1:
                continue
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            pts = np.round((uv - [x0, y0]) * 16).astype(np.int32)
            cv2.fillConvexPoly(mask, pts, 1, lineType=cv2.LINE_8, shift=4)
            sub = self.rays[y0:y1, x0:x1]
            den = sub @ nc
            with np.errstate(divide='ignore', invalid='ignore'):
                z = dc / den
            dsub = depth[y0:y1, x0:x1]
            upd = (mask > 0) & (z > NEAR) & (z < dsub)
            if not upd.any():
                continue
            dsub[upd] = z[upd]
            if p['tex'] is not None and full and len(vc) == 4:
                tex = p['tex']
                th, tw = tex.shape[:2]
                src = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
                Hm = cv2.getPerspectiveTransform(src, np.float32(uv - [x0, y0]))
                warped = cv2.warpPerspective(tex, Hm, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA,
                                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                f = 0.65 + 0.35 * max(0.0, float(np.dot(p['n'], LIGHT))) + 0.1
                rgb[y0:y1, x0:x1][upd] = np.clip(warped[upd] * f, 0, 255)
            else:
                rgb[y0:y1, x0:x1][upd] = shade(p['col'], p['n'])
        if blur:
            rgb = cv2.GaussianBlur(rgb, (3, 3), 0.6)
        if noise > 0:
            rgb += np.random.normal(0, noise, rgb.shape).astype(np.float32)
        return np.clip(rgb, 0, 255).astype(np.uint8), depth

    @staticmethod
    def depth_to_mm(depth, dmin=0.2, dmax=10.0, rel_noise=0.002):
        d = depth.copy()
        ok = np.isfinite(d) & (d >= dmin) & (d <= dmax)
        if rel_noise > 0:
            d[ok] *= 1.0 + np.random.normal(0, rel_noise, ok.sum()).astype(np.float32)
        out = np.zeros(d.shape, np.uint16)
        out[ok] = np.round(d[ok] * 1000.0).astype(np.uint16)
        return out
