// Team 5 robot panel: page shell.
// WebSocket client (auto reconnect), tiny state store, tab registry, keyboard, toasts, banners, STOP, header gauges.
// Tab modules (mission.js, log.js, later drive.js, record.js, ...) import from here and call registerTab().

// ---------------------------------------------------------------------------------------------------------------
// store
export const state = {
  status: null,          // last {"type":"status", ...} from the server (bridge /status + "human")
  conn: 'connecting',    // connected | reconnecting | no_token | connecting | server_down
  host: '',
  stats: null,
  zones: null,
  logs: [],              // log lines of this page session (deduped by seq), newest 20000
  logTotal: 0,           // how many lines this page session has seen
  planSeconds: null,     // newest "Planned N steps in X s"
  missionStart: null,    // laptop ms when the current mission started
  missionEnd: null,
  bag: null,
  presentation: false,
};
const subs = {};
export function on(type, fn) { (subs[type] ||= []).push(fn); }
export function hasListeners(type) { return !!subs[type]?.length; }
export function emit(type, data) {
  for (const fn of subs[type] || []) {
    try { fn(data); } catch (e) { console.warn('panel:', type, 'handler failed', e); }
  }
}

const $ = (id) => document.getElementById(id);
export const ACTIVE = new Set(['EXPLORING', 'PLANNING', 'EXECUTING']);
export function missionState() { return String(state.status?.mission?.state || 'IDLE').toUpperCase(); }

export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k);
  return e;
}

export function store(key, value) {           // per-viewer conveniences only; never required
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem('panel.' + key));
    localStorage.setItem('panel.' + key, JSON.stringify(value));
  } catch { /* private window etc. */ }
  return undefined;
}

// ---------------------------------------------------------------------------------------------------------------
// toasts + API helper
let lastToast = { text: '', t: 0 };
export function toast(kind, text) {
  if (!text) return;
  const now = Date.now();
  if (text === lastToast.text && now - lastToast.t < 1500) return;
  lastToast = { text, t: now };
  const box = $('toasts');
  const t = el('div', { class: 'toast ' + (kind === 'err' ? 'err' : 'ok'), role: kind === 'err' ? 'alert' : 'status' },
    el('i', { class: 'lamp' }), el('span', { text }));
  box.append(t);
  while (box.children.length > 4) box.firstChild.remove();
  setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 300); }, kind === 'err' ? 7000 : 3800);
}

function errText(data, status) {
  if (data && typeof data === 'object') return data.error || data.message || ('error ' + status);
  return status === 502 ? 'robot not reachable' : 'error ' + status;
}

/** POST (or GET when body === undefined and opts.method != 'POST') to the bridge via the server proxy. */
export async function api(path, body, opts = {}) {
  const method = opts.method || (body === undefined ? 'GET' : 'POST');
  let res, data = null;
  try {
    res = await fetch('/api/' + path, {
      method, headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined, cache: 'no-store',
    });
  } catch (e) {
    if (!opts.quiet) toast('err', (opts.fail || 'Could not reach the panel server') + '.');
    return { ok: false, status: 0, data: null };
  }
  try { data = await res.json(); } catch { data = null; }
  const ok = res.ok && !(data && data.ok === false);
  if (!opts.quiet) {
    if (ok && opts.ok) toast('ok', typeof opts.ok === 'function' ? opts.ok(data) : opts.ok);
    if (!ok) toast('err', `${opts.fail || 'Failed'}: ${errText(data, res.status)}`);
  }
  return { ok, status: res.status, data };
}

// ---------------------------------------------------------------------------------------------------------------
// STOP: always visible, no dialog. The server toasts the result ("Stop sent" / "Stop failed").
export async function stopRobot() {
  const b = $('stop');
  b.classList.remove('hit'); void b.offsetWidth; b.classList.add('hit');
  emit('stop');
  try {
    await fetch('/api/stop', { method: 'POST', cache: 'no-store' });
  } catch {
    toast('err', 'Stop failed: the panel server is not running.');
  }
}

// ---------------------------------------------------------------------------------------------------------------
// tabs
const TAB_DEFS = [
  { id: 'mission', label: 'Mission' },
  { id: 'drive', label: 'Drive', dev: true, soon: 'Drive the robot by hand with WASD or the on-screen pad, move the arm to named poses and run single skills.' },
  { id: 'calibrate', label: 'Calibrate', dev: true, soon: 'Check the arm: commanded versus real servo positions, voltages, temperatures and a camera latency test.' },
  { id: 'record', label: 'Record', dev: true, soon: 'Record ROS bags with topic presets. Camera topics stay off by default and recording stops itself at 500 MB.' },
  { id: 'stats', label: 'Stats' },
  { id: 'console', label: 'Console', dev: true },
  { id: 'log', label: 'Log' },
  { id: 'arena', label: 'Arena', dev: true },
];
const MODULES = ['./mission.js', './drive.js', './calibrate.js', './record.js', './stats.js', './console.js', './connect.js', './speech.js', './log.js', './arena.js', './quit.js'];

const tabs = new Map();     // id -> {def, btn, panel, mod}
let current = null;

export function registerTab(id, mod) {
  const t = tabs.get(id);
  if (!t) { console.warn('panel: unknown tab', id); return; }
  t.mod = mod;
  t.panel.replaceChildren();
  t.panel.classList.remove('soon');
  try { mod.mount?.(t.panel); } catch (e) { console.warn('panel: mount failed', id, e); }
  if (current === id) mod.show?.();
}

function buildTabs() {
  const bar = $('tabs'), panels = $('tabpanels');
  TAB_DEFS.forEach((def, i) => {
    const btn = el('button', {
      class: 'tab' + (def.dev ? ' dev' : ''), role: 'tab', id: 'tab-' + def.id, type: 'button',
      'aria-controls': 'panel-' + def.id, 'aria-selected': 'false', tabindex: '-1',
      title: `${def.label} (${i + 1})`, onclick: () => showTab(def.id),
    }, el('span', { text: def.label }), el('kbd', { text: String(i + 1) }));
    const panel = el('section', {
      class: 'tabpanel soon', id: 'panel-' + def.id, role: 'tabpanel', 'aria-labelledby': 'tab-' + def.id, hidden: true,
    });
    if (def.soon) {
      panel.append(el('div', { class: 'soon-card' },
        el('div', { class: 'soon-k', text: 'Coming next' }),
        el('h2', { text: def.label }),
        el('p', { text: def.soon })));
    }
    bar.append(btn);
    panels.append(panel);
    tabs.set(def.id, { def, btn, panel, mod: null });
  });
  bar.addEventListener('keydown', (e) => {          // arrow keys move along the tab list
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const vis = visibleTabs();
    const i = vis.indexOf(current);
    const next = vis[(i + (e.key === 'ArrowRight' ? 1 : vis.length - 1)) % vis.length];
    showTab(next);
    tabs.get(next).btn.focus();
    e.preventDefault();
  });
}

function visibleTabs() {
  return TAB_DEFS.filter((d) => !(state.presentation && d.dev)).map((d) => d.id);
}

export function showTab(id) {
  if (!tabs.has(id) || id === current) return;
  if (state.presentation && tabs.get(id).def.dev) return;
  const prev = current && tabs.get(current);
  if (prev) {
    prev.btn.setAttribute('aria-selected', 'false');
    prev.btn.tabIndex = -1;
    prev.panel.hidden = true;
    try { prev.mod?.hide?.(); } catch (e) { console.warn(e); }
  }
  current = id;
  const t = tabs.get(id);
  t.btn.setAttribute('aria-selected', 'true');
  t.btn.tabIndex = 0;
  t.panel.hidden = false;
  document.body.dataset.tab = id;
  store('tab', id);
  try { history.replaceState(null, '', '#' + id); } catch { /* ignore */ }
  try { t.mod?.show?.(); } catch (e) { console.warn(e); }
  emit('tab', id);
}
export function currentTab() { return current; }

function setPresentation(on) {
  state.presentation = !!on;
  document.body.classList.toggle('present', state.presentation);
  $('present').setAttribute('aria-pressed', String(state.presentation));
  store('present', state.presentation);
  if (state.presentation && current && tabs.get(current).def.dev) showTab('mission');
  emit('presentation', state.presentation);
}

// ---------------------------------------------------------------------------------------------------------------
// keyboard
export function typing(target) {
  if (!target || !(target instanceof Element)) return false;
  return target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName) || !!target.closest('.xterm');
}

const INTERACTIVE = 'button, a[href], summary, label, [role="button"], [role="menuitem"], [role="tab"], [role="checkbox"], [tabindex]:not([tabindex="-1"])';
function interactive(target) {
  return target instanceof Element && target !== document.body && !!target.closest(INTERACTIVE);
}

let talking = false;
function keydown(e) {
  if (closed) return;
  if (e.key === 'Escape') {
    // in a terminal pane Esc belongs to the shell: there it is Shift+Esc (console.js stops xterm from eating it)
    if (e.target instanceof Element && e.target.closest('.xterm') && !e.shiftKey) return;
    e.preventDefault();
    if (e.repeat) return;                      // a held Esc sends one stop, not a stream
    stopRobot();
    emit('escape');
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (typing(e.target)) return;
  if (e.key === ' ' || e.code === 'Space') {
    if (interactive(e.target)) return;         // Space keeps activating focused buttons, chips, menu items, links
    e.preventDefault();
    if (!e.repeat && !talking) { talking = true; emit('talk', true); }
    return;
  }
  if (e.key === '/') { e.preventDefault(); showTab('mission'); emit('focus-command'); return; }
  if (e.key === 'p' || e.key === 'P') { e.preventDefault(); setPresentation(!state.presentation); return; }
  if (/^[1-8]$/.test(e.key)) {
    const def = TAB_DEFS[Number(e.key) - 1];
    if (def) { e.preventDefault(); showTab(def.id); }
  }
}
function keyup(e) {
  if ((e.key === ' ' || e.code === 'Space') && talking) { talking = false; emit('talk', false); }
}
// Push-to-talk: Space or the mic button emits 'talk' (true while held); speech.js records and sends it.
on('talk', (down) => document.body.classList.toggle('talking', down));

// ---------------------------------------------------------------------------------------------------------------
// banners (connection, token, battery)
const banners = new Map();
function banner(key, kind, content) {
  const box = $('banners');
  let b = banners.get(key);
  if (!content) { if (b) { b.remove(); banners.delete(key); } return; }
  if (!b) {
    b = el('div', { class: 'banner', 'data-key': key });
    banners.set(key, b);
    box.append(b);
  }
  b.className = 'banner ' + kind;
  if (b._content !== content) {
    b._content = content;
    b.replaceChildren(...(Array.isArray(content) ? content : [el('span', { text: content })]));
  }
}

let reconnectContent = null, reconnectHost = null;
function reconnectBanner() {
  if (!reconnectContent || reconnectHost !== state.host) {
    reconnectHost = state.host;
    reconnectContent = [el('i', { class: 'lamp' }),
      el('span', { text: `Robot not reachable${state.host ? ' at ' + state.host : ''}. Reconnecting… check the robot is on and the bridge is running.` }),
      el('div', { class: 'banner-form' }, el('button', { type: 'button', text: 'Connect…', onclick: () => emit('connect:open') }))];
  }
  return reconnectContent;
}

let tokenForm = null;
function tokenBanner() {
  if (!tokenForm) {
    const input = el('input', { type: 'password', placeholder: 'I have a token', 'aria-label': 'Bridge token', autocomplete: 'off' });
    const go = async (e) => {
      e.preventDefault();
      const token = input.value.trim();
      if (!token) { input.focus(); return; }
      const r = await api('connect', { host: state.host, token }, { ok: 'Token saved. Connecting…', fail: 'Could not save the token' });
      if (r.ok) input.value = '';
    };
    tokenForm = [
      el('i', { class: 'lamp' }),
      el('span', { text: 'Connect to the robot: enter its address and password. (Or, if you have a token, paste it here.)' }),
      el('form', { class: 'banner-form', onsubmit: go }, input, el('button', { type: 'submit', class: 'alt', text: 'Use token' }),
        el('button', { type: 'button', text: 'Connect with password…', onclick: () => emit('connect:open') })),
    ];
  }
  return tokenForm;
}

function renderConn() {
  const s = state.conn;
  const box = $('conn');
  box.dataset.state = s;
  const names = { connected: 'Live', reconnecting: 'Reconnecting', no_token: 'Not connected', connecting: 'Connecting', server_down: 'Panel offline' };
  $('conn-state').textContent = names[s] || s;
  $('conn-host').textContent = state.host || '';
  document.body.dataset.conn = s;
  if (s === 'server_down') {
    banner('conn', 'err', [el('i', { class: 'lamp' }), el('span', { text: 'The panel server is not answering. Start “Robot Panel.bat” again; this page reconnects by itself.' })]);
  } else if (s === 'reconnecting') {
    banner('conn', 'warn', reconnectBanner());
  } else if (s === 'no_token') {
    banner('conn', 'warn', tokenBanner());
  } else {
    banner('conn', null, null);
  }
  if (s !== 'connected') {
    $('lcd-state').textContent = s === 'no_token' ? 'Not connected' : 'Offline';
    $('lcd-sub').textContent = s === 'no_token' ? 'Connect to the robot: enter its address and password' : 'Waiting for the robot';
    document.getElementById('lcd').dataset.state = 'OFFLINE';
  }
}

// ---------------------------------------------------------------------------------------------------------------
// header: LCD state, battery, plan time, mission clock, recording
const STATE_WORD = { IDLE: 'Ready', EXPLORING: 'Exploring', PLANNING: 'Planning', EXECUTING: 'Executing',
  DONE: 'Done', FAILED: 'Failed', CANCELLED: 'Cancelled' };
export function stateWord(s) { return STATE_WORD[s] || (s ? s.charAt(0) + s.slice(1).toLowerCase() : 'Ready'); }

let prevState = null;
function renderHeader() {
  const st = state.status;
  if (!st) return;
  const ms = missionState();
  // mission clock: starts when a mission leaves idle, freezes when it ends
  if (ACTIVE.has(ms) && !ACTIVE.has(prevState || 'IDLE')) { state.missionStart = Date.now(); state.missionEnd = null; emit('mission-start'); }
  if (!ACTIVE.has(ms) && ACTIVE.has(prevState || 'IDLE')) { state.missionEnd = Date.now(); emit('mission-end', ms); }
  prevState = ms;

  if (state.conn === 'connected') {
    const lcd = $('lcd');
    lcd.dataset.state = ms;
    $('lcd-state').textContent = stateWord(ms);
    const m = st.mission || {};
    const sub = m.command ? m.command : (ms === 'IDLE' ? 'Waiting for a command' : '');
    const n = Number(m.n_steps) || 0, k = Number(m.step) || 0;
    $('lcd-sub').textContent = (ms === 'EXECUTING' && n ? `Step ${k} of ${n} · ` : '') + sub;
  }

  const v = Number(st.battery_v);
  const g = $('g-batt');
  if (Number.isFinite(v) && v > 0) {
    $('g-batt-v').textContent = v.toFixed(1) + ' V';
    const lvl = v < 10.5 ? 'low' : v < 11.3 ? 'mid' : 'ok';
    g.dataset.level = lvl;
    // 3S pack: 10.5 V empty ... 12.6 V full
    $('g-batt-bar').style.width = Math.max(4, Math.min(100, ((v - 10.2) / (12.6 - 10.2)) * 100)) + '%';
    banner('batt', 'err', lvl === 'low' ? [el('i', { class: 'lamp' }), el('span', { text: `Battery low: ${v.toFixed(1)} V. Charge or swap it before the next run; motors get weak below 10.5 V.` })] : null);
  } else {
    $('g-batt-v').textContent = '–';
    g.dataset.level = '';
  }
}

function tickClock() {
  const out = $('g-mtime');
  if (!state.missionStart) { out.textContent = '00:00'; return; }
  const ms = (state.missionEnd || Date.now()) - state.missionStart;
  const s = Math.max(0, Math.floor(ms / 1000));
  out.textContent = String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
  out.parentElement.classList.toggle('running', !state.missionEnd);
}

function renderPlanTime() { $('g-plan').textContent = state.planSeconds != null ? state.planSeconds.toFixed(1) + ' s' : '–'; }

async function pollBag() {
  if (state.conn !== 'connected' || document.hidden) return;
  try {
    const r = await fetch('/api/bag/status', { cache: 'no-store' });
    if (!r.ok) return;
    setBagStatus(await r.json());
  } catch { /* ignore */ }
}

/** New /bag/status (from the 5 s poll here or the Record tab's 1 s poll): header gauge + 'bag' event. */
export function setBagStatus(b) {
  state.bag = b || {};
  $('g-rec').classList.toggle('on', !!state.bag.recording);
  $('g-rec-v').textContent = state.bag.recording ? `● ${Math.round(state.bag.size_mb || 0)} MB` : 'off';
  emit('bag', state.bag);
}

// ---------------------------------------------------------------------------------------------------------------
// WebSocket
let maxSeq = 0, freshSocket = false, ws = null, retry = 0;

function handle(msg) {
  switch (msg.type) {
    case 'conn':
      state.conn = msg.state; state.host = msg.host || state.host;
      renderConn(); emit('conn', msg); break;
    case 'status':
      state.status = msg;
      renderHeader(); emit('status', msg); break;
    case 'log': {
      let lines = msg.lines || [];
      if (freshSocket) {
        freshSocket = false;
        const top = lines.length ? lines[lines.length - 1].seq : 0;
        if (top < maxSeq) maxSeq = 0;            // the server restarted: its numbering began again
      }
      lines = lines.filter((ln) => ln.seq > maxSeq);
      if (!lines.length) break;
      maxSeq = lines[lines.length - 1].seq;
      for (const ln of lines) {
        const m = /^Planned \d+ steps? in ([\d.]+) s/.exec(ln.human || '');
        if (m) state.planSeconds = parseFloat(m[1]);
      }
      state.logs.push(...lines);
      state.logTotal += lines.length;
      if (state.logs.length > 20000) state.logs.splice(0, state.logs.length - 20000);
      renderPlanTime();
      emit('log', lines);
      break;
    }
    case 'stats': state.stats = msg; emit('stats', msg); break;
    case 'zones': state.zones = msg; emit('zones', msg); break;
    case 'toast': toast(msg.kind, msg.text); break;
    case 'quit': showClosed(); break;
    default: emit(msg.type, msg);
  }
}

/** The panel server was closed on purpose (Quit panel): no reconnect banner, no retries, a full-screen note instead. */
let closed = false;
export function showClosed() {
  if (closed) return;
  closed = true;
  document.body.append(el('div', { class: 'closed', role: 'alertdialog', 'aria-modal': 'true', 'aria-label': 'Panel closed' },
    el('div', { class: 'closed-box' },
      el('h1', { text: 'Panel closed' }),
      el('p', { text: 'Double-click Robot Panel to open it again.' }),
      el('small', { text: 'The robot is still running. Nothing was stopped.' }))));
  document.getElementById('app')?.setAttribute('inert', '');
  try { ws?.close(); } catch { /* ignore */ }
}

function connect() {
  if (closed) return;
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  ws.onopen = () => { freshSocket = true; };
  ws.onmessage = (ev) => {
    retry = 0;                                 // the server really answers: reset the backoff (not on open)
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    handle(msg);
  };
  ws.onclose = () => {
    if (closed) return;
    state.conn = 'server_down'; renderConn(); emit('conn', { state: 'server_down' });
    setTimeout(connect, Math.min(5000, 500 * 2 ** retry++));
  };
  ws.onerror = () => { /* onclose follows */ };
}

// ---------------------------------------------------------------------------------------------------------------
// boot
async function boot() {
  buildTabs();
  $('stop').addEventListener('click', stopRobot);
  $('present').addEventListener('click', () => setPresentation(!state.presentation));
  addEventListener('keydown', keydown);
  addEventListener('keyup', keyup);
  addEventListener('blur', () => { if (talking) { talking = false; emit('talk', false); } });
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) document.body.classList.add('reduced');
  const q = new URLSearchParams(location.search);           // ?present=1 and #log style links work too
  setPresentation(q.has('present') ? q.get('present') !== '0' : !!store('present'));
  const want = location.hash.slice(1) || store('tab');
  showTab(tabs.has(want) && !(state.presentation && tabs.get(want).def.dev) ? want : 'mission');
  renderConn();
  setInterval(tickClock, 500);
  setInterval(pollBag, 5000);
  on('conn', (m) => { if (m.state === 'connected') pollBag(); });
  for (const path of MODULES) {
    try { await import(path); } catch (e) { console.warn('panel: could not load', path, e); }
  }
  connect();
}
boot();
