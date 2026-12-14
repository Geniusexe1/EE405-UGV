// Arena map on a canvas: walls from the bridge's /map.png (drawn as crisp filled cells), zones, world items,
// robot pose + heading + trail, the current goal. Click-drag on the map to say where the robot is (inline confirm).
//
// Map meta (status.map): resolution, origin, width, height.
// pixel (px, py) from the TOP-left  <->  x = origin[0] + px * res,  y = origin[1] + (height - py) * res

const INK = '#1d2329', SUB = '#5b6470', LAMP = '#2f6fed';
const CUBE = { red: '#e04848', blue: '#2f6fed', green: '#2fa866', yellow: '#e6b800', orange: '#f07c1f', purple: '#8a5cd6', white: '#f4f4f4', black: '#222' };

/** plan item -> {skill, arg}: {"skill","arg"}, "goto(zone_2)" or "goto zone_2" */
export function splitStep(item) {
  if (item && typeof item === 'object') return { skill: String(item.skill || ''), arg: String(item.arg ?? '').trim() };
  const m = /^\s*(\w+)\s*(?:\(([^)]*)\)|\s+(.*))?\s*$/.exec(String(item || ''));
  return m ? { skill: m[1], arg: String(m[2] ?? m[3] ?? '').trim() } : { skill: '', arg: '' };
}

export function itemName(label) {
  const l = String(label || '');
  if (l.startsWith('cube_')) return l.slice(5) + ' cube';
  if (l.startsWith('pic_')) return l.slice(4) + ' picture';
  if (l === 'hole') return 'hole box';
  return l.replace(/_/g, ' ');
}

function halo(g, text, x, y) {
  const fill = g.fillStyle;
  g.save();
  g.strokeStyle = 'rgba(255,255,255,.92)'; g.lineWidth = 3.5; g.lineJoin = 'round';
  g.strokeText(text, x, y);
  g.restore();
  g.fillStyle = fill;
  g.fillText(text, x, y);
}

export class ArenaMap {
  /** @param {HTMLCanvasElement} canvas  @param {{onPose:(p)=>void}} opts */
  constructor(canvas, opts = {}) {
    this.cv = canvas;
    this.g = canvas.getContext('2d');
    this.opts = opts;
    this.meta = null;
    this.cells = null;          // offscreen canvas, one pixel per map cell
    this.cellsKey = '';
    this.status = null;
    this.trail = [];
    this.drag = null;           // {x,y,yaw,moved} while choosing a pose
    this.pending = null;        // chosen pose waiting for confirm
    this.view = null;
    this.compact = false;
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement);
    canvas.addEventListener('pointerdown', (e) => this.down(e));
    canvas.addEventListener('pointermove', (e) => this.move(e));
    canvas.addEventListener('pointerup', (e) => this.up(e));
    canvas.addEventListener('pointercancel', () => { this.drag = null; this.draw(); });
    if (document.fonts) document.fonts.ready.then(() => this.draw());
  }

  resetTrail() { this.trail = []; this.draw(); }

  update(status) {
    this.status = status;
    const m = status && status.map;
    if (m && m.width && m.height) {
      this.meta = m;
      const key = `${m.width}x${m.height}@${m.resolution}`;
      if (key !== this.cellsKey && !this.loading) this.loadCells(key);
    }
    const p = status && status.pose;
    if (p && Number.isFinite(p.x)) {
      const last = this.trail[this.trail.length - 1];
      if (!last || Math.hypot(last.x - p.x, last.y - p.y) > 0.02) {
        this.trail.push({ x: p.x, y: p.y });
        if (this.trail.length > 400) this.trail.shift();
      }
    }
    this.draw();
  }

  async loadCells(key) {
    this.loading = true;
    try {
      const img = new Image();
      img.src = '/api/map.png?v=' + encodeURIComponent(key);
      await img.decode();
      const W = img.naturalWidth, H = img.naturalHeight;
      const src = document.createElement('canvas');
      src.width = W; src.height = H;
      const sg = src.getContext('2d');
      sg.drawImage(img, 0, 0);
      const px = sg.getImageData(0, 0, W, H);
      const out = sg.createImageData(W, H);
      for (let i = 0; i < W * H; i++) {
        const v = px.data[i * 4];
        let c;
        if (v < 100) c = [29, 35, 41, 255];             // wall: ink
        else if (v < 230) c = [214, 219, 225, 255];     // unknown: case grey
        else c = [255, 255, 255, 255];                  // free floor
        out.data.set(c, i * 4);
      }
      sg.putImageData(out, 0, 0);
      this.cells = src;
      this.cellsKey = key;
    } catch {
      this.cells = null;                                // draw without walls; retried on the next status
    } finally {
      this.loading = false;
    }
    this.draw();
  }

  // world <-> canvas (CSS px)
  layout() {
    const box = this.cv.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(50, Math.floor(box.width)), ch = Math.max(50, Math.floor(box.height));
    if (this.cv.width !== cw * dpr || this.cv.height !== ch * dpr) {
      this.cv.width = cw * dpr; this.cv.height = ch * dpr;
      this.cv.style.width = cw + 'px'; this.cv.style.height = ch + 'px';
    }
    const m = this.meta || { width: 49, height: 77, resolution: 0.05, origin: [-0.259, -1.93] };
    const pad = 14;
    const s = Math.min((cw - 2 * pad) / m.width, (ch - 2 * pad - 6) / m.height);
    const ox = (cw - m.width * s) / 2, oy = (ch - m.height * s) / 2;
    this.view = { s, ox, oy, m, cw, ch, dpr };
    return this.view;
  }
  toPx(x, y) {
    const { s, ox, oy, m } = this.view;
    return [ox + ((x - m.origin[0]) / m.resolution) * s, oy + (m.height - (y - m.origin[1]) / m.resolution) * s];
  }
  toWorld(cx, cy) {
    const { s, ox, oy, m } = this.view;
    return [m.origin[0] + ((cx - ox) / s) * m.resolution, m.origin[1] + (m.height - (cy - oy) / s) * m.resolution];
  }

  draw() {
    if (!this.cv.isConnected || this.cv.parentElement.offsetParent === null) return;
    const { s, ox, oy, m, cw, ch, dpr } = this.layout();
    const g = this.g;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, cw, ch);
    // floor + walls
    g.fillStyle = '#ffffff';
    g.fillRect(ox, oy, m.width * s, m.height * s);
    if (this.cells) {
      g.imageSmoothingEnabled = false;
      g.drawImage(this.cells, ox, oy, m.width * s, m.height * s);
    }
    // a light 0.5 m grid
    g.strokeStyle = 'rgba(29,35,41,.06)'; g.lineWidth = 1;
    const step = 0.5 / m.resolution * s;
    g.beginPath();
    for (let x = ox; x <= ox + m.width * s + 0.1; x += step) { g.moveTo(x, oy); g.lineTo(x, oy + m.height * s); }
    for (let y = oy + m.height * s; y >= oy - 0.1; y -= step) { g.moveTo(ox, y); g.lineTo(ox + m.width * s, y); }
    g.stroke();

    const st = this.status || {};
    const mission = st.mission || {};
    const goal = this.goalZone(mission);

    // zones
    const zones = st.zones || {};
    const zr = Math.max(10, s * 3);
    for (const [name, z] of Object.entries(zones)) {
      if (!Number.isFinite(z.x)) continue;
      const [px, py] = this.toPx(z.x, z.y);
      const hot = name === goal;
      g.save();
      g.strokeStyle = hot ? LAMP : 'rgba(47,111,237,.55)';
      g.fillStyle = hot ? 'rgba(47,111,237,.12)' : 'rgba(47,111,237,.04)';
      g.lineWidth = hot ? 2 : 1.25;
      g.setLineDash(hot ? [] : [4, 3]);
      g.beginPath(); g.roundRect(px - zr, py - zr, 2 * zr, 2 * zr, 4); g.fill(); g.stroke();
      g.restore();
      g.fillStyle = hot ? LAMP : SUB;
      g.font = `600 ${this.fs(11)}px Archivo, "Segoe UI", sans-serif`;
      const label = name === 'home' ? 'start' : name.replace('zone_', 'zone ');
      g.textBaseline = 'bottom';
      halo(g, label, Math.max(2, Math.min(px - zr, cw - g.measureText(label).width - 2)), py - zr - 3);
    }

    // trail
    if (this.trail.length > 1) {
      g.strokeStyle = 'rgba(91,100,112,.55)'; g.lineWidth = 2.5; g.lineJoin = 'round'; g.lineCap = 'round';
      g.beginPath();
      this.trail.forEach((p, i) => { const [x, y] = this.toPx(p.x, p.y); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
    }

    // goal line
    const pose = st.pose;
    if (goal && zones[goal] && pose && Number.isFinite(pose.x)) {
      const [rx, ry] = this.toPx(pose.x, pose.y), [gx, gy] = this.toPx(zones[goal].x, zones[goal].y);
      g.strokeStyle = LAMP; g.lineWidth = 2; g.setLineDash([3, 5]);
      g.beginPath(); g.moveTo(rx, ry); g.lineTo(gx, gy); g.stroke(); g.setLineDash([]);
    }

    // world items
    const items = (st.world && st.world.items) || [];
    const ir = Math.max(4, s * 0.8);
    g.textBaseline = 'middle';
    for (const it of items) {
      if (!Number.isFinite(it.x)) continue;
      const [px, py] = this.toPx(it.x, it.y);
      const l = String(it.label || '');
      if (l.startsWith('cube_')) {
        g.fillStyle = CUBE[l.slice(5)] || '#999'; g.strokeStyle = INK; g.lineWidth = 1.5;
        g.fillRect(px - ir, py - ir, 2 * ir, 2 * ir); g.strokeRect(px - ir, py - ir, 2 * ir, 2 * ir);
      } else if (l === 'hole') {
        g.strokeStyle = INK; g.lineWidth = 2; g.fillStyle = '#fff';
        g.beginPath(); g.arc(px, py, ir * 0.9, 0, 7); g.fill(); g.stroke();
        g.fillStyle = INK; g.beginPath(); g.arc(px, py, ir * 0.35, 0, 7); g.fill();
      } else if (l === 'button') {
        g.fillStyle = '#e8590c'; g.strokeStyle = INK; g.lineWidth = 1.5;
        g.beginPath(); g.arc(px, py, ir * 0.8, 0, 7); g.fill(); g.stroke();
      } else {
        g.fillStyle = SUB; g.beginPath(); g.arc(px, py, ir * 0.55, 0, 7); g.fill();
      }
      if (!this.compact) {
        g.fillStyle = SUB; g.font = `500 ${this.fs(10.5)}px Archivo, "Segoe UI", sans-serif`;
        const t = l.startsWith('pic_') ? l.slice(4) : '';   // cubes, hole and button read by their shape
        if (t) {
          const w = g.measureText(t).width;
          const left = px + ir + 3 + w > cw - 2;
          halo(g, t, left ? px - ir - 3 - w : px + ir + 3, py);
        }
      }
    }

    // robot
    if (pose && Number.isFinite(pose.x)) this.robot(pose.x, pose.y, pose.yaw || 0, LAMP, 1);
    // pose being chosen
    const cand = this.drag || this.pending;
    if (cand) this.robot(cand.x, cand.y, cand.yaw, '#e8590c', 0.85, true);
  }

  fs(n) { return Math.round(Math.max(9, Math.min(13, n * (this.view.s / 7))) * 10) / 10; }

  robot(x, y, yaw, color, alpha, ghost) {
    const g = this.g, s = this.view.s;
    const [rx, ry] = this.toPx(x, y);
    const R = Math.max(8, s * 2.4);
    g.save();
    g.globalAlpha = 0.18 * alpha; g.fillStyle = color;
    g.beginPath(); g.arc(rx, ry, R * 1.8, 0, 7); g.fill();
    g.globalAlpha = alpha;
    g.beginPath(); g.arc(rx, ry, R, 0, 7);
    if (ghost) { g.setLineDash([3, 3]); g.strokeStyle = color; g.lineWidth = 2; g.stroke(); g.setLineDash([]); } else { g.fill(); }
    g.strokeStyle = ghost ? color : '#ffffff'; g.lineWidth = 2.5; g.lineCap = 'round';
    g.beginPath(); g.moveTo(rx, ry); g.lineTo(rx + R * 1.7 * Math.cos(yaw), ry - R * 1.7 * Math.sin(yaw)); g.stroke();
    if (!ghost) {
      g.strokeStyle = color; g.lineWidth = 2.5;
      g.beginPath(); g.moveTo(rx + R * Math.cos(yaw), ry - R * Math.sin(yaw));
      g.lineTo(rx + R * 1.7 * Math.cos(yaw), ry - R * 1.7 * Math.sin(yaw)); g.stroke();
    }
    g.restore();
  }

  goalZone(mission) {
    if (String(mission.state || '').toUpperCase() !== 'EXECUTING') return null;
    const plan = mission.plan || [];
    const cur = plan[(Number(mission.step) || 0) - 1];
    const { skill, arg } = splitStep(cur);
    return skill === 'goto' ? arg : null;
  }

  // ---- choosing a pose
  pt(e) { const r = this.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  clamp(x, y) {                                     // keep a chosen pose on the map
    const { m } = this.view;
    const x0 = m.origin[0], y0 = m.origin[1], x1 = x0 + m.width * m.resolution, y1 = y0 + m.height * m.resolution;
    return [Math.min(x1, Math.max(x0, x)), Math.min(y1, Math.max(y0, y))];
  }
  down(e) {
    if (!this.view || e.button !== 0) return;
    const [cx, cy] = this.pt(e);
    const [x, y] = this.clamp(...this.toWorld(cx, cy));
    const yaw = (this.status && this.status.pose && this.status.pose.yaw) || 0;
    this.drag = { x, y, yaw, cx, cy, moved: false };
    this.cv.setPointerCapture(e.pointerId);
    this.draw();
  }
  move(e) {
    if (!this.drag) return;
    const [cx, cy] = this.pt(e);
    const dx = cx - this.drag.cx, dy = cy - this.drag.cy;
    if (Math.hypot(dx, dy) > 6) { this.drag.moved = true; this.drag.yaw = Math.atan2(-dy, dx); }
    this.draw();
  }
  up() {
    if (!this.drag) return;
    const { x, y, yaw } = this.drag;
    this.drag = null;
    this.pending = { x, y, yaw };
    this.draw();
    this.opts.onPose?.(this.pending);
  }
  clearPending() { this.pending = null; this.draw(); }
}
