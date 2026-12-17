// Drive tab: hold-to-drive (WASD/QE, arrow keys, on-screen pad) with speed sliders, and the arm: named poses,
// jog per servo, live servo table. Teleop sends POST /api/teleop every 100 ms while something is held; letting go,
// leaving the window or tab, or losing the server sends ONE zero. The robot also zeroes by itself after 0.4 s.
import { ACTIVE, api, currentTab, el, missionState, on, registerTab, state, toast, typing } from './app.js';
import { buildSkillsCard } from './skills.js';

const LIN = { min: 0.05, max: 0.30, step: 0.01, def: 0.15 };     // m/s   (robot clamps at 0.30)
const ANG = { min: 0.1, max: 1.0, step: 0.05, def: 0.5 };        // rad/s (robot clamps at 1.0)
const PERIOD = 100;
const ZERO_AGAIN = 150;           // ms: the second zero after a release
const DIRS = { fwd: [1, 0, 0], back: [-1, 0, 0], left: [0, 1, 0], right: [0, -1, 0], ccw: [0, 0, 1], cw: [0, 0, -1] };
const KEYMAP = { KeyW: 'fwd', ArrowUp: 'fwd', KeyS: 'back', ArrowDown: 'back', KeyA: 'left', ArrowLeft: 'left',
  KeyD: 'right', ArrowRight: 'right', KeyQ: 'ccw', KeyE: 'cw' };
const PAD = [
  { dir: 'ccw', key: 'Q', label: 'Turn left', ico: 'ccw' }, { dir: 'fwd', key: 'W', label: 'Forward', ico: 'up' },
  { dir: 'cw', key: 'E', label: 'Turn right', ico: 'cw' }, { dir: 'left', key: 'A', label: 'Left', ico: 'left' },
  null, { dir: 'right', key: 'D', label: 'Right', ico: 'right' }, null,
  { dir: 'back', key: 'S', label: 'Back', ico: 'down' }, null,
];
const SERVOS = [
  { id: 1, name: 'Base turn' }, { id: 2, name: 'Shoulder' }, { id: 3, name: 'Elbow' },
  { id: 4, name: 'Wrist' }, { id: 5, name: 'Wrist roll' }, { id: 10, name: 'Gripper', minus: 'Open', plus: 'Close' },
];
const STEPS = [5, 10, 25];

const ui = {};
const noCapture = new Set();     // pointer ids pressed on a pad key where setPointerCapture failed
const held = new Map();          // source ("k:KeyW", "p:3", "b:fwd") -> dir
let lin = LIN.def, ang = ANG.def;
let timer = null, moving = false, inflight = 0;
const flying = new Set();        // AbortControllers of non-zero /teleop requests still in flight
let zeroTimer = null;
let refused = null;              // reason text from a 409
let lastErr = null;
let sentTimes = [];
let shown = false;
let jogStep = 10;
let servoTimer = null, servoBusy = false, servosAt = 0;
let poses = null, armMsg = null, armBusy = false;

// ---------------------------------------------------------------------------------------------------------------
// teleop
function command() {
  let x = 0, y = 0, z = 0;
  for (const d of new Set(held.values())) { const v = DIRS[d]; x += v[0]; y += v[1]; z += v[2]; }
  const c = (v) => Math.max(-1, Math.min(1, v));
  return { vx: +(c(x) * lin).toFixed(3), vy: +(c(y) * lin).toFixed(3), wz: +(c(z) * ang).toFixed(3) };
}
const isZero = (c) => !c.vx && !c.vy && !c.wz;

function post(body, keepalive = false, signal) {
  return fetch('/api/teleop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), cache: 'no-store', keepalive, signal });
}

async function send(c) {
  if (inflight >= 2) return;                       // a slow link: skip a tick rather than queue a backlog
  inflight++;
  const ctl = new AbortController();
  flying.add(ctl);
  if (!isZero(c)) moving = true;
  try {
    const r = await post(c, false, ctl.signal);
    let d = null;
    try { d = await r.json(); } catch { /* ignore */ }
    if (r.status === 409) {
      refused = sentence(d?.error || 'the robot refused manual driving');
      stopLoop();                                  // no zero needed: nothing was accepted
      moving = false;
    } else if (!r.ok) {
      lastErr = r.status === 502 ? 'Robot not reachable.' : sentence(d?.error || 'error ' + r.status);
    } else {
      lastErr = null; refused = null;
      sentTimes.push(performance.now());
    }
  } catch (e) {
    if (e?.name !== 'AbortError') lastErr = 'The panel server is not answering.';   // an abort is us letting go
  } finally {
    flying.delete(ctl);
    inflight--;
    render();
  }
}

/** The release zero. A non-zero request still in flight could reach the robot AFTER it, so: abort those first, then
 *  send the zero, and send a second zero 150 ms later in case an aborted one had already left the browser. */
function sendZero(keepalive = false) {
  moving = false;
  for (const ctl of flying) ctl.abort();
  flying.clear();
  const zero = () => post({ vx: 0, vy: 0, wz: 0 }, keepalive).catch(() => { /* the robot zeroes by itself after 0.4 s */ });
  zero();
  clearTimeout(zeroTimer);
  if (!keepalive) zeroTimer = setTimeout(() => { if (!timer && !held.size) zero(); }, ZERO_AGAIN);
}

/** STOP was pressed. The robot zeroes the wheels itself, but a non-zero /teleop already in flight could reach it after
 *  /stop: abort those, drop the pending second zero, and send exactly one zero (the robot also refuses non-zero
 *  /teleop for 0.5 s after /stop). */
function haltForStop() {
  stopLoop();
  moving = false;
  for (const ctl of flying) ctl.abort();
  flying.clear();
  clearTimeout(zeroTimer);
  zeroTimer = null;
  post({ vx: 0, vy: 0, wz: 0 }).catch(() => { /* the robot zeroes by itself */ });
  render();
}

function tick() {
  if (!held.size) { halt(); return; }
  send(command());
}

function press(src, dir) {
  if (held.get(src) === dir) return;
  held.set(src, dir);
  if (!timer) {
    refused = null;
    tick();
    timer = setInterval(tick, PERIOD);
  }
  render();
}

function release(src) {
  if (!held.has(src)) return;
  held.delete(src);
  if (!held.size) halt(); else render();
}

function stopLoop() {
  clearInterval(timer);
  timer = null;
  held.clear();
}

/** Let go of everything; one zero if the robot may be moving. */
function halt() {
  const was = moving;
  stopLoop();
  if (was) sendZero();
  render();
}

// ---------------------------------------------------------------------------------------------------------------
// arm
async function loadPoses() {
  const r = await api('arm/poses', undefined, { quiet: true });
  if (r.ok && Array.isArray(r.data)) { poses = r.data; renderPoses(); }
  else if (r.status === 503) setArmMsg(r.data?.error);
}

const PAUSED_TEXT = 'Paused during a mission';
function servosPaused() {
  if (!ACTIVE.has(missionState())) return false;
  ui.table?.classList.add('stale');
  if (ui.armAge) ui.armAge.textContent = PAUSED_TEXT;
  return true;
}

async function pollServos() {
  if (!shown || document.hidden || servoBusy || state.conn !== 'connected') return;
  if (servosPaused()) return;                      // the arm is busy with the mission: do not add 1 Hz bus reads on top
  servoBusy = true;
  try {
    const r = await api('servos', undefined, { quiet: true });
    if (r.ok && Array.isArray(r.data)) {
      servosAt = Date.now();
      if (armMsg?.kind === 'down') setArmMsg(null);
      renderServos(r.data);
    } else if (r.status === 503) {
      setArmMsg(r.data?.error);
      renderServos(null);
    }
  } finally { servoBusy = false; }
}

function setArmMsg(err, kind = 'down') {
  armMsg = err === null ? null : { kind, text: err ? sentence(err) : '' };
  renderArmMsg();
}

async function armPost(path, body, okText) {
  if (armBusy) return;
  armBusy = true; renderArmBusy();
  const r = await api(path, body, { quiet: true });
  armBusy = false; renderArmBusy();
  if (r.ok) {
    if (armMsg) setArmMsg(null);
    if (okText) toast('ok', okText(r.data));
    pollServos();
    return r.data;
  }
  if (r.status === 503) setArmMsg(r.data?.error);
  else if (r.status === 409) setArmMsg(r.data?.error || 'a mission is running', 'busy');
  else toast('err', 'Arm: ' + (r.data?.error || (r.status === 502 ? 'robot not reachable' : 'error ' + r.status)));
  return null;
}

async function jog(id, sign) {
  const d = await armPost('arm/jog', { id, delta: sign * jogStep });
  if (d && ui.cmd[id]) ui.cmd[id].textContent = d.position;
}

// ---------------------------------------------------------------------------------------------------------------
// DOM
const SVGNS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
const ICONS = {
  up: 'M12 4 L19 13 H14.5 V20 H9.5 V13 H5 Z', down: 'M12 20 L19 11 H14.5 V4 H9.5 V11 H5 Z',
  left: 'M4 12 L13 5 V9.5 H20 V14.5 H13 V19 Z', right: 'M20 12 L11 5 V9.5 H4 V14.5 H11 V19 Z',
  ccw: 'M7.2 9.2 A7 7 0 1 1 6.3 15.6 L9 14.2 A4 4 0 1 0 9.9 10.6 L12 12.5 H4.5 V5 Z',
  cw: 'M16.8 9.2 A7 7 0 1 0 17.7 15.6 L15 14.2 A4 4 0 1 1 14.1 10.6 L12 12.5 H19.5 V5 Z',
};

function padKey(p) {
  const b = el('button', { class: 'dkey', type: 'button', 'data-dir': p.dir, 'aria-label': `${p.label} (${p.key}), hold`, title: `${p.label}: hold ${p.key}` },
    svg('svg', { viewBox: '0 0 24 24', class: 'dico', 'aria-hidden': 'true' }, svg('path', { d: ICONS[p.ico] })),
    el('span', { class: 'dlbl', text: p.label }), el('kbd', { text: p.key }));
  const src = (e) => 'p:' + e.pointerId;
  b.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    let captured = false;
    try { b.setPointerCapture(e.pointerId); captured = b.hasPointerCapture(e.pointerId); } catch { /* ignore */ }
    if (!captured) noCapture.add(e.pointerId);
    press(src(e), p.dir);
  });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, (e) => { noCapture.delete(e.pointerId); release(src(e)); });
  // without capture the pointer can leave the button and the up event goes elsewhere: leaving = letting go
  b.addEventListener('pointerleave', (e) => { if (noCapture.has(e.pointerId)) { noCapture.delete(e.pointerId); release(src(e)); } });
  b.addEventListener('contextmenu', (e) => e.preventDefault());
  // keyboard users: hold Space or Enter on a focused pad key
  b.addEventListener('keydown', (e) => {
    if (e.key !== ' ' && e.key !== 'Enter') return;
    e.preventDefault(); e.stopPropagation();
    if (!e.repeat) press('b:' + p.dir, p.dir);
  });
  b.addEventListener('keyup', (e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); release('b:' + p.dir); } });
  b.addEventListener('blur', () => release('b:' + p.dir));
  return b;
}

function vectorView() {
  const wheel = (x, y, flip) => svg('g', { transform: `translate(${x} ${y})` },
    svg('rect', { x: -5, y: -9, width: 10, height: 18, rx: 2.5, class: 'v-wheel' }),
    ...[-5, 0, 5].map((o) => svg('line', { x1: -4, y1: o + (flip ? 3 : -3), x2: 4, y2: o + (flip ? -3 : 3), class: 'v-roller' })));
  ui.vArrow = svg('g', { class: 'v-arrow' }, svg('line', { x1: 0, y1: 0, x2: 0, y2: 0 }), svg('path', { d: 'M0 0' }));
  ui.vTurn = svg('g', { class: 'v-turn' }, svg('path', { d: '' }), svg('path', { d: '', class: 'v-head' }));
  return svg('svg', { viewBox: '-60 -60 120 120', class: 'vview', role: 'img', 'aria-label': 'Current drive command' },
    svg('circle', { r: 52, class: 'v-ring' }),
    svg('line', { x1: -52, y1: 0, x2: 52, y2: 0, class: 'v-axis' }), svg('line', { x1: 0, y1: -52, x2: 0, y2: 52, class: 'v-axis' }),
    svg('g', { class: 'v-bot' },
      svg('rect', { x: -15, y: -21, width: 30, height: 42, rx: 6, class: 'v-body' }),
      wheel(-19, -13, false), wheel(19, -13, true), wheel(-19, 13, true), wheel(19, 13, false),
      svg('path', { d: 'M-6 -14 L0 -20 L6 -14 Z', class: 'v-nose' })),
    ui.vTurn, ui.vArrow);
}

function slider(id, label, cfg, get, set, unit) {
  const out = el('output', { for: id });
  const input = el('input', { type: 'range', id, min: cfg.min, max: cfg.max, step: cfg.step, value: get() });
  const upd = () => {
    out.textContent = `${get().toFixed(2)} ${unit}`;
    input.style.setProperty('--p', ((get() - cfg.min) / (cfg.max - cfg.min)) * 100 + '%');
  };
  input.addEventListener('input', () => { set(Number(input.value)); upd(); render(); });
  upd();
  return el('div', { class: 'slider' },
    el('div', { class: 'slider-h' }, el('label', { for: id, text: label }), out), input,
    el('div', { class: 'slider-s' }, el('span', { text: cfg.min.toFixed(2) }), el('span', { text: `max ${cfg.max.toFixed(2)} ${unit}` })));
}

function build(panel) {
  ui.keys = {};
  const pad = el('div', { class: 'pad', role: 'group', 'aria-label': 'Drive pad' });
  for (const p of PAD) {
    if (!p) { pad.append(el('div', { class: 'pad-gap' })); continue; }
    const b = padKey(p); ui.keys[p.dir] = b; pad.append(b);
  }
  pad.children[4].replaceWith(ui.vwrap = el('div', { class: 'pad-mid' }, vectorView()));

  ui.lcdWord = el('span', { class: 'dlcd-word' });
  ui.lcdSub = el('small');
  ui.rd = { vx: el('b'), vy: el('b'), wz: el('b') };
  ui.rate = el('span', { class: 'drate' });
  ui.note = el('div', { class: 'dnote', role: 'status', 'aria-live': 'polite', hidden: true });

  const base = el('section', { class: 'panel dpanel base' },
    el('div', { class: 'ph' }, el('h3', { text: 'Wheels' }),
      el('span', { class: 'ph-hint', text: 'W S forward/back · A D sideways · Q E turn · arrow keys too' })),
    el('div', { class: 'base-body' },
      pad,
      el('div', { class: 'dside' },
        el('div', { class: 'dlcd', id: 'dlcd' }, ui.lcdWord, ui.lcdSub,
          el('div', { class: 'dlcd-row' },
            el('span', {}, 'Forward', ui.rd.vx), el('span', {}, 'Sideways', ui.rd.vy), el('span', {}, 'Turn', ui.rd.wz))),
        ui.note,
        slider('d-lin', 'Speed', LIN, () => lin, (v) => { lin = v; }, 'm/s'),
        slider('d-ang', 'Turn speed', ANG, () => ang, (v) => { ang = v; }, 'rad/s'),
        el('div', { class: 'dfoot' }, el('i', { class: 'lamp-s' }),
          el('span', { text: 'The robot stops by itself 0.4 s after the last message. Esc = STOP.' }), ui.rate))));

  // arm
  ui.poses = el('div', { class: 'poses' });
  ui.stepBtns = STEPS.map((s) => el('button', { class: 'seg', type: 'button', 'aria-pressed': String(s === jogStep), text: String(s),
    onclick: () => { jogStep = s; ui.stepBtns.forEach((b) => b.setAttribute('aria-pressed', String(b.textContent === String(s)))); } }));
  ui.cmd = {}; ui.act = {}; ui.diff = {}; ui.volt = {}; ui.temp = {}; ui.jogBtns = [];
  const body = el('tbody');
  for (const s of SERVOS) {
    const minus = el('button', { class: 'jog', type: 'button', 'aria-label': `${s.name}: ${s.minus || 'down'}`, title: s.minus ? `${s.minus} a little` : 'Jog down', onclick: () => jog(s.id, -1) }, s.minus ? el('span', { text: s.minus }) : '−');
    const plus = el('button', { class: 'jog', type: 'button', 'aria-label': `${s.name}: ${s.plus || 'up'}`, title: s.plus ? `${s.plus} a little` : 'Jog up', onclick: () => jog(s.id, 1) }, s.plus ? el('span', { text: s.plus }) : '+');
    ui.jogBtns.push(minus, plus);
    body.append(el('tr', { 'data-id': s.id },
      el('th', { scope: 'row' }, el('span', { class: 'sid', text: String(s.id) }), el('span', { text: s.name })),
      ui.cmd[s.id] = el('td', { class: 'num', text: '–' }), ui.act[s.id] = el('td', { class: 'num', text: '–' }),
      ui.diff[s.id] = el('td', { class: 'num diff', text: '–' }), ui.volt[s.id] = el('td', { class: 'num', text: '–' }),
      ui.temp[s.id] = el('td', { class: 'num', text: '–' }),
      el('td', { class: 'jogs' }, minus, plus)));
  }
  ui.table = el('table', { class: 'servos' },
    el('thead', {}, el('tr', {}, ...['Servo', 'Commanded', 'Actual', 'Off by', 'Voltage', 'Temp', 'Jog'].map((t, i) => el('th', { scope: 'col', class: i && i < 6 ? 'num' : null, text: t })))),
    body);
  ui.armMsg = el('div', { class: 'armmsg', role: 'status', hidden: true });
  ui.armAge = el('span', { class: 'ph-hint' });
  const arm = el('section', { class: 'panel dpanel arm' },
    el('div', { class: 'ph' }, el('h3', { text: 'Arm', title: 'Poses move servos 1-5 in 2 s and the gripper keeps its position. Jog moves one servo by the step from its last commanded position, in 0.5 s. While a mission runs the robot refuses arm moves and driving.' }), ui.armAge),
    el('div', { class: 'arm-row' }, el('span', { class: 'arm-k', text: 'Poses' }), ui.poses,
      el('span', { class: 'arm-k arm-k2', text: 'Jog step' }),
      el('div', { class: 'segs', role: 'group', 'aria-label': 'Jog step in servo pulses' }, ...ui.stepBtns),
      el('span', { class: 'arm-unit', text: 'pulses', title: '0–1000 range; the robot keeps 50–950' })),
    ui.armMsg,
    el('div', { class: 'servo-wrap' }, ui.table),
    el('div', { class: 'arm-legend' },
      el('span', {}, el('i', { class: 'ok' }), 'Off by ≤ 10: fine'), el('span', {}, el('i', { class: 'mid' }), '11–25: load or play'),
      el('span', {}, el('i', { class: 'bad' }), '> 25 or ≥ 60 °C: straining, slipped or hot')),
    el('div', { class: 'arm-tip' },
      el('b', { text: 'Poses' }), el('span', { text: 'Move servos 1–5 in 2 s. The gripper keeps its position.' }),
      el('b', { text: 'Jog' }), el('span', { text: 'Moves one servo by the step from its last commanded position, in 0.5 s.' }),
      el('b', { text: 'Mission' }), el('span', { text: 'While a mission runs the robot refuses arm moves and driving.' })));

  panel.append(el('div', { class: 'drive' }, base, el('div', { class: 'dcol' }, arm, buildSkillsCard())));
  renderPoses();
}

// ---------------------------------------------------------------------------------------------------------------
// render
function sentence(s) { s = String(s || '').trim(); return s ? s.charAt(0).toUpperCase() + s.slice(1).replace(/([^.!?])$/, '$1.') : ''; }

function render() {
  if (!ui.lcdWord) return;
  const c = held.size ? command() : { vx: 0, vy: 0, wz: 0 };
  const offline = state.conn !== 'connected';
  const mission = ACTIVE.has(missionState());
  let s, word, sub;
  if (offline) { s = 'offline'; word = 'Offline'; sub = 'The robot is not connected.'; }
  else if (refused) { s = 'refused'; word = 'Refused'; sub = 'The robot said no (see below).'; }
  else if (timer) { s = 'drive'; word = 'Driving'; sub = 'Let go to stop.'; }
  else { s = 'idle'; word = 'Hold to drive'; sub = mission ? 'A mission is running: the robot will refuse.' : 'Hold a key or a pad button.'; }
  const lcd = document.getElementById('dlcd');
  lcd.dataset.state = s;
  ui.lcdWord.textContent = word;
  ui.lcdSub.textContent = sub;
  ui.rd.vx.textContent = fmt(c.vx, 'm/s');
  ui.rd.vy.textContent = fmt(c.vy, 'm/s');
  ui.rd.wz.textContent = fmt(c.wz, 'rad/s');
  const now = performance.now();
  sentTimes = sentTimes.filter((t) => now - t < 1000);
  ui.rate.textContent = timer ? `${sentTimes.length} msg/s` : '';
  const active = new Set(held.values());
  for (const [dir, b] of Object.entries(ui.keys)) b.classList.toggle('on', active.has(dir));
  // note: 409 reason > errors > mission running
  const note = refused ? { k: 'warn', t: refused + ' Press STOP to end the mission, then drive.' }
    : lastErr && timer ? { k: 'err', t: lastErr }
      : mission ? { k: 'warn', t: 'A mission is running. Driving by hand and arm moves are refused until it ends.' } : null;
  ui.note.hidden = !note;
  if (note) { ui.note.className = 'dnote ' + note.k; ui.note.textContent = note.t; }
  drawVector(c);
  renderArmBusy();
}

function fmt(v) { return `${v >= 0 ? '' : '−'}${Math.abs(v).toFixed(2)}`; }

function drawVector(c) {
  const len = Math.hypot(c.vx, c.vy);
  const [line, head] = ui.vArrow.children;
  ui.vArrow.classList.toggle('on', len > 0);
  if (len > 0) {
    const r = 38 + 18 * Math.min(1, len / LIN.max);       // the arrow starts at the robot's edge, grows with speed
    const ux = -c.vy / len, uy = -c.vx / len;             // screen: up = forward, left = +vy
    const r0 = 24 / Math.max(Math.abs(ux) * 1.15, Math.abs(uy), 0.75);
    const x = ux * r, y = uy * r;
    line.setAttribute('x1', ux * Math.min(r0, 28)); line.setAttribute('y1', uy * Math.min(r0, 28));
    line.setAttribute('x2', x - ux * 6); line.setAttribute('y2', y - uy * 6);
    const px = -uy, py = ux;
    head.setAttribute('d', `M${x} ${y} L${x - ux * 11 + px * 6} ${y - uy * 11 + py * 6} L${x - ux * 11 - px * 6} ${y - uy * 11 - py * 6} Z`);
  }
  const [arc, ahead] = ui.vTurn.children;
  ui.vTurn.classList.toggle('on', !!c.wz);
  if (c.wz) {
    const R = 40, span = 0.6 + 1.6 * Math.min(1, Math.abs(c.wz) / ANG.max);   // radians of arc
    const a0 = -Math.PI / 2, dir = c.wz > 0 ? -1 : 1;                          // ccw on screen = turning left
    const a1 = a0 + dir * span;
    const p = (a) => [R * Math.cos(a), R * Math.sin(a)];
    const [x0, y0] = p(a0), [x1, y1] = p(a1);
    arc.setAttribute('d', `M${x0} ${y0} A${R} ${R} 0 0 ${dir > 0 ? 1 : 0} ${x1} ${y1}`);
    const tx = -Math.sin(a1) * dir, ty = Math.cos(a1) * dir;                     // tangent at the end
    const nx = Math.cos(a1), ny = Math.sin(a1);
    ahead.setAttribute('d', `M${x1 + tx * 7} ${y1 + ty * 7} L${x1 + nx * 5} ${y1 + ny * 5} L${x1 - nx * 5} ${y1 - ny * 5} Z`);
  }
}

function renderPoses() {
  if (!ui.poses) return;
  if (!poses) { ui.poses.replaceChildren(el('span', { class: 'arm-unit', text: state.conn === 'connected' ? 'Loading…' : 'Robot not connected' })); return; }
  if (!poses.length) { ui.poses.replaceChildren(el('span', { class: 'arm-unit', text: 'No poses in config/arm_poses.yaml' })); return; }
  ui.poses.replaceChildren(...poses.map((name) => el('button', {
    class: 'pose', type: 'button', text: poseName(name), title: `Move servos 1–5 to “${name}” in 2 s (the gripper stays)`,
    onclick: () => armPost('arm/pose', { name, seconds: 2.0 }, () => `Arm moving to “${poseName(name)}”`),
  })));
  renderArmBusy();
}
function poseName(n) { n = String(n).replace(/_/g, ' '); return n.charAt(0).toUpperCase() + n.slice(1); }

function renderArmBusy() {
  const off = armBusy || state.conn !== 'connected' || armMsg?.kind === 'down';
  for (const b of [...(ui.jogBtns || []), ...(ui.poses?.querySelectorAll('button') || [])]) b.disabled = off;
}

function renderArmMsg() {
  if (!ui.armMsg) return;
  ui.armMsg.hidden = !armMsg;
  if (!armMsg) { renderArmBusy(); return; }
  ui.armMsg.className = 'armmsg ' + armMsg.kind;
  ui.armMsg.replaceChildren(
    el('b', { text: armMsg.kind === 'down' ? 'The arm controller is not running.' : 'The robot refused the arm move.' }),
    el('span', { text: armMsg.kind === 'down' ? ' Servos can’t be read or moved. Start Navigation on the Mission tab (it brings up the servo controller).' : ' ' + armMsg.text }),
    ...(armMsg.kind === 'down' && armMsg.text ? [el('small', { text: 'Robot: ' + armMsg.text })] : []));
  renderArmBusy();
}

function renderServos(list) {
  const byId = new Map((list || []).map((s) => [Number(s.id), s]));
  for (const s of SERVOS) {
    const v = byId.get(s.id) || {};
    const n = (x) => (x == null ? '–' : String(x));
    ui.cmd[s.id].textContent = n(v.commanded);
    ui.act[s.id].textContent = n(v.actual);
    const diff = v.commanded != null && v.actual != null ? v.actual - v.commanded : null;
    ui.diff[s.id].textContent = diff == null ? '–' : (diff > 0 ? '+' : diff < 0 ? '−' : '') + Math.abs(diff);
    ui.diff[s.id].dataset.level = diff == null ? '' : Math.abs(diff) > 25 ? 'bad' : Math.abs(diff) > 10 ? 'mid' : 'ok';
    ui.volt[s.id].textContent = v.voltage_v == null ? '–' : Number(v.voltage_v).toFixed(1) + ' V';
    ui.temp[s.id].textContent = v.temp_c == null ? '–' : Math.round(v.temp_c) + ' °C';
    ui.temp[s.id].dataset.level = v.temp_c == null ? '' : v.temp_c >= 60 ? 'bad' : v.temp_c >= 50 ? 'mid' : '';
  }
  ui.table.classList.toggle('stale', !list);
  ui.armAge.textContent = list ? 'Live · updated every second' : '';
}

// ---------------------------------------------------------------------------------------------------------------
// keys + lifecycle
const MODS = new Set(['Control', 'Alt', 'Meta', 'ContextMenu', 'OS']);
function releaseKeys() {
  for (const src of [...held.keys()]) if (src.startsWith('k:') || src.startsWith('b:')) held.delete(src);
  if (!held.size) halt(); else render();
}

function onKey(e, down) {
  // A shortcut (Ctrl/Alt/Win + key: Ctrl+W, Alt+Tab, Win+D, the context menu key...) can swallow the keyup of the
  // key being held. Treat any modifier as "let go": stop at once.
  if (down && (e.ctrlKey || e.metaKey || e.altKey || MODS.has(e.key))) { if (timer || moving) releaseKeys(); return; }
  if (!down && MODS.has(e.key)) { if (timer || moving) releaseKeys(); return; }
  const dir = KEYMAP[e.code];
  if (!dir) return;
  if (!down) { if (held.has('k:' + e.code)) { e.preventDefault(); release('k:' + e.code); } return; }
  if (currentTab() !== 'drive' || (typing(e.target) && e.target.type !== 'range')) return;
  e.preventDefault();
  e.stopPropagation();                             // arrow keys drive here, they do not move along the tab bar
  if (!e.repeat) press('k:' + e.code, dir);
}

registerTab('drive', {
  mount(panel) {
    build(panel);
    addEventListener('keydown', (e) => onKey(e, true), true);
    addEventListener('keyup', (e) => onKey(e, false), true);
    addEventListener('blur', () => { if (timer || moving) halt(); });
    addEventListener('contextmenu', () => { if (timer || moving) releaseKeys(); }, true);   // its keyups go to the menu
    document.addEventListener('focusin', (e) => { if ((timer || moving) && typing(e.target)) releaseKeys(); });
    // a pad pointer released anywhere (even outside the button or the window) lets go
    for (const ev of ['pointerup', 'pointercancel']) addEventListener(ev, (e) => { noCapture.delete(e.pointerId); release('p:' + e.pointerId); }, true);
    document.addEventListener('visibilitychange', () => { if (document.hidden && (timer || moving)) halt(); });
    addEventListener('pagehide', () => { if (timer || moving) { stopLoop(); sendZero(true); } });
    on('conn', (m) => {
      if (m.state !== 'connected' && (timer || moving)) halt();
      if (m.state === 'connected' && shown && !poses) loadPoses();
      render(); renderPoses();
    });
    on('stop', haltForStop);
    on('status', () => {
      if (!shown) return;
      render();
      if (servosPaused()) return;
      if (ui.armAge?.textContent === PAUSED_TEXT) pollServos();    // the mission ended: resume at once
    });
    render();
  },
  show() {
    shown = true;
    render();
    if (state.conn === 'connected') loadPoses();
    pollServos();
    clearInterval(servoTimer);
    servoTimer = setInterval(pollServos, 1000);
  },
  hide() {
    shown = false;
    if (timer || moving) halt();
    clearInterval(servoTimer);
    servoTimer = null;
  },
});
