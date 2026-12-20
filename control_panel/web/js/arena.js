// Arena tab: (1) map the arena again (stop navigation, start mapping, drive around, save, go back to navigation)
// and (2) record the zone poses with the robot's zone_recorder. The robot refuses to map and navigate at the same
// time (both use the motors and the lidar), so the first card walks through it in order and shows where you are.
import { api, el, on, registerTab, showTab, state, toast } from './app.js';
import { ArenaMap } from './map.js';
import { backupNote, fmtChange, keyLabel, mapStep, zoneOf } from './arena_logic.js';

const ui = {};
let shown = false;
let saved = null;            // {files, backup} after "Save as arena", until the flow is finished
let finished = false;        // start position set after a remap
let confirmSave = false;
let busy = '';               // name of the request in flight
let map = null;
let poseWanted = null;
let session = { on: false, lines: [] };
let sessionTimer = null, liveTimer = null, liveLoading = false;
let recBusy = '';            // key being recorded
const results = {};          // key -> {lines, change, ok}
let lastKey = '';

const running = (k) => state.status?.running?.[k] || {};
const navReady = () => !!running('nav').ready;
const slamReady = () => !!running('slam').ready;
const offline = () => state.conn !== 'connected';

// ---------------------------------------------------------------------------------------------------------------
// map the arena
function curStep() {
  return mapStep({ nav: navReady(), slam: slamReady(), saved: !!saved, finished });
}

async function call(name, path, body, opts) {
  busy = name; render();
  const r = await api(path, body, opts);
  busy = ''; render();
  return r;
}

async function stopNav() { await call('stopnav', 'down', { what: 'nav' }, { ok: 'Stopping navigation…', fail: 'Could not stop navigation' }); }
async function forceNav() { await call('stopnav', 'force_stop', { what: 'nav' }, { ok: 'Navigation was force-stopped.', fail: 'Could not force-stop navigation' }); }
async function startSlam() {
  const r = await call('slam', 'up', { what: 'slam' }, { ok: 'Starting mapping. It takes about 20 seconds.', fail: 'Could not start mapping' });
  if (r.ok) { saved = null; finished = false; liveTick(); }
}
async function saveMap() {
  confirmSave = false;
  const r = await call('save', 'map/save', { name: 'arena' }, { fail: 'The map was not saved' });
  if (r.ok) {
    saved = { files: r.data.files || [], backup: r.data.backup || [] };
    toast('ok', 'Map saved as arena.');
  }
}
async function stopSlam() { await call('stopslam', 'down', { what: 'slam' }, { ok: 'Stopping mapping…', fail: 'Could not stop mapping' }); }
async function startNav() { await call('startnav', 'up', { what: 'nav' }, { ok: 'Starting navigation. It takes about 40 seconds.', fail: 'Could not start navigation' }); }
async function setStart() {
  const r = await call('pose', 'initialpose', { zone: 'home' }, { ok: 'Position set to the start spot.', fail: 'Could not set the position' });
  if (r.ok) { finished = true; map?.resetTrail(); render(); }
}
function again() { saved = null; finished = false; render(); }

// live map, about once a second, only while this tab is open and mapping is running
function liveTick() {
  clearTimeout(liveTimer);
  if (!shown) return;
  if (slamReady() && !liveLoading) {
    liveLoading = true;
    ui.live.onload = () => { liveLoading = false; ui.liveWrap.classList.add('has'); };
    ui.live.onerror = () => { liveLoading = false; ui.liveWrap.classList.remove('has'); };
    ui.live.src = '/api/live_map.png?t=' + Date.now();
  } else if (!slamReady()) {
    ui.liveWrap.classList.remove('has');
  }
  liveTimer = setTimeout(liveTick, 1000);
}

function stepRow(n, title, body) {
  const row = el('li', { class: 'ar-step', 'data-step': String(n) },
    el('i', { class: 'ar-lamp', 'aria-hidden': 'true' }),
    el('div', { class: 'ar-sb' }, el('div', { class: 'ar-st' }, el('span', { class: 'ar-n', text: 'Step ' + n }), el('b', { text: title })), body));
  return row;
}

function buildMapCard() {
  ui.b = {
    stop: el('button', { type: 'button', class: 'btn primary', text: 'Stop navigation', onclick: stopNav }),
    force: el('button', { type: 'button', class: 'btn small', text: 'Force stop', title: 'Kills navigation even if it was not started from this panel', onclick: forceNav }),
    slam: el('button', { type: 'button', class: 'btn primary', text: 'Start mapping', onclick: startSlam }),
    drive: el('button', { type: 'button', class: 'btn', text: 'Open the Drive tab', onclick: () => showTab('drive') }),
    save: el('button', { type: 'button', class: 'btn primary', text: 'Save as arena', onclick: () => { confirmSave = true; render(); } }),
    yes: el('button', { type: 'button', class: 'btn danger small', text: 'Replace the map', onclick: saveMap }),
    no: el('button', { type: 'button', class: 'btn small', text: 'Cancel', onclick: () => { confirmSave = false; render(); } }),
    stopSlam: el('button', { type: 'button', class: 'btn', text: '5a  Stop mapping', onclick: stopSlam }),
    startNav: el('button', { type: 'button', class: 'btn', text: '5b  Start navigation', onclick: startNav }),
    setStart: el('button', { type: 'button', class: 'btn primary', text: '5c  Set start position', onclick: setStart }),
    again: el('button', { type: 'button', class: 'btn small', text: 'Map again', onclick: again }),
  };
  ui.confirmBox = el('div', { class: 'sk-confirm ar-confirm', role: 'alertdialog', 'aria-label': 'Replace the arena map', hidden: true },
    el('span', { text: 'Replace the arena map? The old one is backed up.' }), ui.b.no, ui.b.yes);
  ui.saveNote = el('div', { class: 'ar-note ok', role: 'status', hidden: true });
  ui.hint = {};
  const h = (n) => (ui.hint[n] = el('div', { class: 'ar-hint', role: 'status' }));
  ui.live = el('img', { class: 'ar-live', alt: 'The map being built' });
  ui.liveWrap = el('div', { class: 'ar-livewrap' }, ui.live, el('div', { class: 'ar-wait', text: 'The live map shows here once mapping runs.' }));
  ui.steps = el('ol', { class: 'ar-steps' },
    stepRow(1, 'Stop navigation', el('div', {}, el('div', { class: 'ar-btns' }, ui.b.stop, ui.b.force), h(1))),
    stepRow(2, 'Start mapping', el('div', {}, el('div', { class: 'ar-btns' }, ui.b.slam), h(2))),
    stepRow(3, 'Drive around slowly', el('div', {}, el('div', { class: 'ar-btns' }, ui.b.drive), h(3), ui.liveWrap)),
    stepRow(4, 'Save as arena', el('div', {}, el('div', { class: 'ar-btns' }, ui.b.save), ui.confirmBox, ui.saveNote, h(4))),
    stepRow(5, 'Stop mapping and start navigation again', el('div', {}, el('div', { class: 'ar-btns' }, ui.b.stopSlam, ui.b.startNav, ui.b.setStart, ui.b.again), h(5))));
  return el('section', { class: 'panel dpanel ar-card', id: 'ar-map', 'aria-label': 'Map the arena' },
    el('div', { class: 'ph' }, el('h3', { text: 'Map the arena' }), el('span', { class: 'ph-hint', text: 'Navigation and mapping can not run together.' })),
    ui.steps);
}

function renderMap() {
  const cur = curStep();
  const rows = ui.steps.children;
  for (const row of rows) {
    const n = Number(row.dataset.step);
    row.classList.toggle('now', n === cur.step);
    row.classList.toggle('done', n < cur.step || cur.step === 6);
  }
  const off = offline();
  const nav = navReady(), slam = slamReady();
  const b = ui.b;
  b.stop.disabled = off || !nav || !!busy;
  b.force.hidden = !(nav && !running('nav').started_by_panel);
  b.force.disabled = off || !!busy;
  b.slam.disabled = off || nav || slam || !!busy;
  b.drive.disabled = off || !slam;
  b.save.disabled = off || !slam || !!busy || confirmSave;
  ui.confirmBox.hidden = !confirmSave;
  ui.saveNote.hidden = !saved;
  if (saved) ui.saveNote.textContent = 'Saved ' + (saved.files.join(' and ') || 'the map') + backupNote(saved.backup);
  b.stopSlam.disabled = off || !slam || !!busy;
  b.startNav.disabled = off || slam || nav || !!busy;
  b.setStart.disabled = off || !nav || !!busy;
  b.again.hidden = !finished;
  ui.hint[1].textContent = nav ? (running('nav').started_by_panel ? 'Navigation is running. Stopping takes a few seconds.' : 'Navigation was started by hand. Use Force stop if Stop does nothing.') : 'Navigation is off.';
  ui.hint[2].textContent = slam ? 'Mapping is running.' : nav ? 'Stop navigation first.' : 'Starts the motors, the lidar and the map builder.';
  ui.hint[3].textContent = slam ? 'Drive slowly and keep the lidar facing the walls. Go along every wall once. The map below updates every second.' : 'Start mapping first.';
  ui.hint[4].textContent = slam ? 'Save when the whole arena is on the map.' : '';
  ui.hint[5].textContent = cur.step === 6 ? 'All done. The new map is in use.' :
    slam ? 'After saving, stop mapping.' : nav ? (saved ? 'Tell the robot where it stands: put it on the start spot first.' : '') : saved ? 'Mapping is off. Start navigation again.' : '';
}

// ---------------------------------------------------------------------------------------------------------------
// record zones
const KEYS = [
  { key: 'h', title: 'Home', hint: 'The start spot' },
  { key: '1', title: 'Zone 1', hint: 'Face the picture' },
  { key: '2', title: 'Zone 2', hint: 'Face the picture' },
  { key: '3', title: 'Zone 3', hint: 'Face the picture' },
];
const ROT = [
  { key: '1r', title: 'Zone 1', hint: 'Rotated desk' },
  { key: '2r', title: 'Zone 2', hint: 'Rotated desk' },
  { key: '3r', title: 'Zone 3', hint: 'Rotated desk' },
  { key: 'w', title: 'Wall only', hint: 'Just the wall reading' },
];

async function pollSession() {
  const r = await api('zones/session', undefined, { quiet: true });
  if (r.ok && r.data) { session = { on: !!r.data.on, lines: r.data.lines || [] }; renderZones(); }
}
async function sessionOn(on) {
  const r = await call('session', 'zones/session', { on }, { fail: on ? 'Could not start the session' : 'Could not end the session' });
  if (r.ok) { session.on = on; if (!on) recBusy = ''; await pollSession(); }
}
async function record(key) {
  const before = zoneOf(state.status?.zones, key);
  recBusy = key; lastKey = key; renderZones();
  const r = await api('zones/record', { key }, { quiet: true });
  recBusy = '';
  const lines = r.data?.lines || (r.data?.error ? ['!! ' + r.data.error] : ['!! No answer from the robot.']);
  let after = before;
  if (r.ok) {
    const s = await api('status', undefined, { quiet: true });
    if (s.ok) after = zoneOf(s.data?.zones, key);
  }
  results[key] = { lines, ok: r.ok, change: r.ok ? fmtChange(before, after, key) : '' };
  if (r.ok) toast('ok', `${keyLabel(key)} saved.`); else toast('err', `${keyLabel(key)} not saved: ${lines.find((l) => l.startsWith('!!'))?.replace(/^!!\s*/, '') || r.data?.error || 'see the output'}`);
  await pollSession();
  renderZones();
}

function keyBtn(k) {
  const b = el('button', { type: 'button', class: 'key arkey', 'data-key': k.key, onclick: () => record(k.key) },
    el('i', { class: 'lmp' }), el('div', { class: 'n', text: 'Key ' + k.key }), el('div', { class: 't', text: k.title }), el('div', { class: 'd', text: k.hint }));
  ui.keys[k.key] = b;
  return b;
}

async function sendPose() {
  const p = poseWanted;
  poseWanted = null; ui.confirm.hidden = true; map.clearPending();
  if (!p) return;
  await api('initialpose', { x: +p.x.toFixed(3), y: +p.y.toFixed(3), yaw: +p.yaw.toFixed(3) }, { ok: 'Position set.', fail: 'Could not set the position' });
  map.resetTrail();
}
function askPose(p) {
  poseWanted = p;
  const deg = Math.round((p.yaw * 180) / Math.PI);
  ui.confirmText.textContent = `Set the robot at x ${p.x.toFixed(2)} m, y ${p.y.toFixed(2)} m, facing ${deg}°?`;
  ui.confirm.hidden = false;
}

function buildZoneCard() {
  ui.keys = {};
  ui.canvas = el('canvas', { 'aria-label': 'Arena map with the recorded zones', role: 'img' });
  ui.confirmText = el('span');
  ui.confirm = el('div', { class: 'sk-confirm ar-confirm', role: 'alertdialog', hidden: true }, ui.confirmText,
    el('button', { type: 'button', class: 'btn small', text: 'Cancel', onclick: () => { poseWanted = null; ui.confirm.hidden = true; map.clearPending(); } }),
    el('button', { type: 'button', class: 'btn primary small', text: 'Set position', onclick: sendPose }));
  ui.pose = el('div', { class: 'ar-pose', role: 'status' });
  ui.start = el('button', { type: 'button', class: 'btn primary', text: 'Start recording session', onclick: () => sessionOn(true) });
  ui.end = el('button', { type: 'button', class: 'btn', text: 'End session', onclick: () => sessionOn(false) });
  ui.sessHint = el('div', { class: 'ar-hint', role: 'status' });
  ui.how = el('div', { class: 'ar-how', text: 'Drive to the zone’s viewing pose facing the picture, keep the robot still, then press.' });
  ui.out = el('pre', { class: 'ar-out', 'aria-label': 'What the recorder printed', role: 'log' });
  ui.saved = el('ul', { class: 'ar-saved', 'aria-label': 'Saved values' });
  const keys = el('div', { class: 'ar-keys', role: 'group', 'aria-label': 'Record a pose' }, KEYS.map(keyBtn));
  const rot = el('div', { class: 'ar-keys', role: 'group', 'aria-label': 'Rotated desk' }, ROT.map(keyBtn));
  return el('section', { class: 'panel dpanel ar-card', id: 'ar-zones', 'aria-label': 'Record zones' },
    el('div', { class: 'ph' }, el('h3', { text: 'Record zones' }), el('span', { class: 'ph-hint', text: 'Saved to the robot as soon as you press a key.' })),
    el('div', { class: 'ar-zone-top' },
      el('div', { class: 'map-panel ar-mappanel' }, el('div', { class: 'map-box' }, ui.canvas), ui.confirm),
      el('div', { class: 'ar-zone-side' }, ui.pose, el('div', { class: 'ar-btns' }, ui.start, ui.end), ui.sessHint, ui.how)),
    el('div', { class: 'ar-h', text: 'Normal desk' }), keys,
    el('div', { class: 'ar-h', text: 'Rotated desk for the hole box (needs the mission layer; park exactly where the robot should stand)' }), rot,
    el('div', { class: 'ar-h', text: 'What the recorder said' }), ui.out,
    el('div', { class: 'ar-h', text: 'Saved values (before → after)' }), ui.saved);
}

function renderZones() {
  const nav = navReady(), on_ = session.on, off = offline();
  ui.start.hidden = on_; ui.end.hidden = !on_;
  ui.start.disabled = off || !nav || !!busy;
  ui.end.disabled = off || !!busy;
  ui.sessHint.textContent = on_ ? 'Session is on. Press a key when the robot is in place.' :
    !nav ? 'Navigation is not running. Start it (step 5 on the left, or the Mission tab), then set the start position.' :
      'Start a session, then drive the robot to each place.';
  const p = state.status?.pose;
  ui.pose.textContent = p && Number.isFinite(p.x) ? `Robot now: x ${p.x.toFixed(2)} m, y ${p.y.toFixed(2)} m, facing ${Math.round((p.yaw * 180) / Math.PI)}°` : 'Robot position: unknown';
  for (const [k, b] of Object.entries(ui.keys)) {
    b.disabled = !on_ || !!recBusy || off;
    b.classList.toggle('now', recBusy === k);
    const r = results[k];
    b.classList.toggle('done', !!r?.ok && recBusy !== k);
    b.classList.toggle('failed', !!r && !r.ok && recBusy !== k);
    b.title = k === lastKey && recBusy ? 'Recording…' : '';
  }
  const shownLines = lastKey && results[lastKey] ? results[lastKey].lines : session.lines.slice(-12);
  const txt = recBusy ? `Recording ${keyLabel(recBusy)}… keep the robot still.` : shownLines.join('\n') || 'Nothing yet.';
  if (ui.out.textContent !== txt) { ui.out.textContent = txt; ui.out.scrollTop = ui.out.scrollHeight; }
  ui.out.classList.toggle('bad', !recBusy && !!lastKey && !!results[lastKey] && !results[lastKey].ok);
  const rows = Object.entries(results).filter(([, r]) => r.ok && r.change).map(([k, r]) => el('li', {}, el('b', { text: keyLabel(k) }), el('span', { text: r.change })));
  const key = rows.map((r) => r.textContent).join('|');
  if (ui.saved.dataset.key !== key) { ui.saved.dataset.key = key; ui.saved.replaceChildren(...(rows.length ? rows : [el('li', { class: 'empty', text: 'Nothing recorded in this session yet.' })])); }
}

function render() {
  if (!ui.steps) return;
  renderMap();
  renderZones();
}

registerTab('arena', {
  mount(panel) {
    panel.append(el('div', { class: 'arena' }, buildMapCard(), buildZoneCard()));
    map = new ArenaMap(ui.canvas, { onPose: askPose });
    on('status', () => { if (shown) { map.update(state.status); render(); } });
    on('conn', () => render());
    render();
  },
  show() {
    shown = true;
    map?.update(state.status);
    render();
    liveTick();
    pollSession();
    clearInterval(sessionTimer);
    sessionTimer = setInterval(pollSession, 2500);
  },
  hide() {
    shown = false;
    clearTimeout(liveTimer); clearInterval(sessionTimer);
  },
});
