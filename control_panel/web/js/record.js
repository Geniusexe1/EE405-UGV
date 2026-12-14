// Record tab: pick topics (grouped by prefix, presets), record a ROS bag on the robot, watch size / time / free
// disk, stop, list bags, delete (inline confirm) and copy one to the laptop (server pulls it over SFTP into
// recordings/<name>/ and toasts when it is done). The robot stops a recording itself at 500 MB or < 400 MB free.
import { api, el, emit, on, registerTab, setBagStatus, state, toast } from './app.js';

const NAV = ['/scan', '/odom', '/tf', '/tf_static', '/amcl_pose', '/plan', '/cmd_vel', '/controller/cmd_vel'];
const MISSION = ['/mission/state', '/mission/command', '/world_model/items', '/tts/say', '/asr/text', '/rosout'];
const ARM = ['/servo_controller', '/controller_manager/joint_states', '/ros_robot_controller/battery'];
const PRESETS = [
  { id: 'nav', name: 'Navigation', topics: NAV },
  { id: 'mission', name: 'Mission', topics: MISSION },
  { id: 'arm', name: 'Arm', topics: ARM },
  { id: 'debug', name: 'Debug', topics: [...NAV, ...MISSION, ...ARM], note: 'Navigation + Mission + Arm' },
  { id: 'camera', name: 'Camera', topics: ['/depth_cam/rgb/image_raw'], camera: true },
];
const MAX_MB = 500, MIN_FREE_MB = 400;
const NAME_RE = /^[\w-]*$/;
const isCamera = (name, type = '') => /image|camera|depth_cam|compressed|points/i.test(name) || /Image|PointCloud/.test(type);

const ui = {};
const sel = new Set(NAV);          // camera topics are never ticked by default
let topics = [];                   // [{name, type, seen}]
let filter = '';
let bag = null;                    // /bag/status
let bags = null;                   // /bag/list
let shown = false, statusTimer = null, wasRecording = false, starting = false;
const confirming = new Set();
const copying = new Map();         // name -> 'busy' | 'done'

// ---------------------------------------------------------------------------------------------------------------
// data
async function loadTopics() {
  const r = await api('bag/topics', undefined, { quiet: true });
  const seen = r.ok && Array.isArray(r.data) ? r.data : [];
  const map = new Map(seen.map((t) => [t.name, { name: t.name, type: t.type || '', seen: true }]));
  for (const p of PRESETS) for (const n of p.topics) if (!map.has(n)) map.set(n, { name: n, type: '', seen: false });
  topics = [...map.values()].sort((a, b) => a.name.localeCompare(b.name));
  ui.topicsNote.textContent = r.ok ? `${seen.length} topics on the robot now` : 'Robot not reachable: showing the preset topics';
  renderTopics();
}

async function loadBags() {
  const r = await api('bag/list', undefined, { quiet: true });
  if (r.ok && Array.isArray(r.data)) bags = r.data;
  renderBags();
}

async function pollStatus() {
  if (!shown || document.hidden || state.conn !== 'connected') return;
  const r = await api('bag/status', undefined, { quiet: true });
  if (!r.ok || !r.data) return;
  setBagStatus(r.data);                            // header gauge too; comes back here through 'bag'
}

function setBag(b) {
  bag = b;
  if (wasRecording && !b.recording) loadBags();
  wasRecording = !!b.recording;
  renderRecorder();
  renderBags();
}

async function start() {
  const name = ui.name.value.trim();
  if (!NAME_RE.test(name)) { ui.name.focus(); toast('err', 'Name: letters, digits, _ and - only.'); return; }
  if (!sel.size) { toast('err', 'Tick at least one topic.'); return; }
  starting = true; renderRecorder();
  const r = await api('bag/start', { topics: [...sel].sort(), ...(name ? { name } : {}) },
    { ok: (d) => `Recording ${d?.name || ''}`.trim(), fail: 'Could not start recording' });
  starting = false;
  if (r.ok) ui.name.value = '';
  await pollStatus();
  renderRecorder();
}

async function stop() {
  starting = true; renderRecorder();
  await api('bag/stop', {}, { ok: 'Recording stopped', fail: 'Could not stop' });
  starting = false;
  await pollStatus();
  loadBags();
}

async function del(name) {
  confirming.delete(name);
  const r = await api('bag/delete', { name }, { ok: `Deleted ${name}`, fail: 'Could not delete' });
  if (r.ok && bags) bags = bags.filter((b) => b.name !== name);
  renderBags();
}

async function copy(name) {
  if (!state.ssh) { toast('err', 'Copying needs the SSH password: connect with it first.'); emit('connect:open'); return; }
  copying.set(name, 'busy'); renderBags();
  let r;
  try {
    r = await fetch('/local/bag/copy', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) });
  } catch { r = null; }
  if (!r || r.status !== 202) {
    let d = null; try { d = await r.json(); } catch { /* ignore */ }
    copying.delete(name);
    toast('err', `Copy of ${name} failed: ${d?.error || 'panel server not answering'}`);
    renderBags();
  } else {
    toast('ok', `Copying ${name} to the laptop…`);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// DOM
function build(panel) {
  ui.presets = el('div', { class: 'rpresets', role: 'group', 'aria-label': 'Topic presets' },
    ...PRESETS.map((p) => el('button', { class: 'rpreset' + (p.camera ? ' cam' : ''), type: 'button', 'data-id': p.id, 'aria-pressed': 'false',
      title: (p.note ? p.note + ': ' : '') + p.topics.join(' '), onclick: () => togglePreset(p) },
    el('i'), el('span', { text: p.name }), el('small', { text: String(new Set(p.topics).size) }))));
  ui.search = el('input', { class: 'rsearch', type: 'search', placeholder: 'Filter topics', 'aria-label': 'Filter topics',
    oninput: () => { filter = ui.search.value.trim().toLowerCase(); renderTopics(); } });
  ui.topicsNote = el('span', { class: 'ph-hint' });
  ui.camWarn = el('div', { class: 'rwarn', role: 'note', hidden: true },
    el('b', { text: 'Camera topics are big.' }),
    el('span', { text: ` A camera stream can fill the ${MAX_MB} MB limit in well under a minute, and the robot then stops the recording by itself. Record camera only for short clips.` }));
  ui.list = el('div', { class: 'rtopics', role: 'group', 'aria-label': 'Topics' });
  ui.selCount = el('span', { class: 'rsel' });
  const left = el('section', { class: 'panel rpanel topics' },
    el('div', { class: 'ph' }, el('h3', { text: 'Topics' }), ui.topicsNote,
      el('button', { class: 'btn small', type: 'button', text: 'Refresh', onclick: loadTopics })),
    el('div', { class: 'rbar' }, ui.presets, ui.search),
    ui.camWarn,
    ui.list,
    el('div', { class: 'rfoot' }, ui.selCount,
      el('button', { class: 'linkbtn', type: 'button', text: 'Clear all', onclick: () => { sel.clear(); renderTopics(); } })));

  // recorder instrument
  ui.recLamp = el('i', { class: 'rec-lamp' });
  ui.recWord = el('span', { class: 'rec-word' });
  ui.recName = el('small', { class: 'rec-name' });
  ui.time = el('b'); ui.size = el('b'); ui.free = el('b');
  ui.sizeBar = el('i');
  ui.reason = el('div', { class: 'rreason', role: 'status', hidden: true });
  ui.name = el('input', { class: 'rname', id: 'r-name', placeholder: 'optional, e.g. demo_run', maxlength: 60, autocomplete: 'off', spellcheck: 'false',
    oninput: () => ui.name.classList.toggle('bad', !NAME_RE.test(ui.name.value.trim())) });
  ui.startBtn = el('button', { class: 'recbtn', type: 'button', onclick: start }, el('i'), el('span', { text: 'Start recording' }));
  ui.stopBtn = el('button', { class: 'recbtn stopb', type: 'button', onclick: stop, hidden: true }, el('i'), el('span', { text: 'Stop recording' }));
  const rec = el('section', { class: 'panel rpanel recorder' },
    el('div', { class: 'ph' }, el('h3', { text: 'Recorder' }), el('span', { class: 'ph-hint', text: 'Bags go to ~/bags on the robot' })),
    el('div', { class: 'rlcd', id: 'rlcd' }, el('div', { class: 'rlcd-top' }, ui.recLamp, ui.recWord, ui.recName),
      el('div', { class: 'rmeters' },
        el('div', { class: 'rmeter' }, el('span', { text: 'Time' }), ui.time),
        el('div', { class: 'rmeter' }, el('span', { text: `Size · stops at ${MAX_MB} MB` }), ui.size, el('i', { class: 'rbar-t' }, ui.sizeBar)),
        el('div', { class: 'rmeter' }, el('span', { text: `Robot free disk · stops < ${MIN_FREE_MB} MB` }), ui.free))),
    ui.reason,
    el('div', { class: 'rstart' },
      el('div', { class: 'rname-f' }, el('label', { for: 'r-name', text: 'Name' }), ui.name),
      ui.startBtn, ui.stopBtn));

  ui.bagList = el('ul', { class: 'baglist' });
  ui.bagNote = el('span', { class: 'ph-hint' });
  const list = el('section', { class: 'panel rpanel bags' },
    el('div', { class: 'ph' }, el('h3', { text: 'Bags on the robot' }), ui.bagNote,
      el('button', { class: 'btn small', type: 'button', text: 'Refresh', onclick: loadBags })),
    el('div', { class: 'bagscroll' }, ui.bagList));

  panel.append(el('div', { class: 'record' }, left, el('div', { class: 'rright' }, rec, list)));
}

function togglePreset(p) {
  const all = p.topics.every((t) => sel.has(t));
  for (const t of p.topics) { if (all) sel.delete(t); else sel.add(t); }
  if (!all) for (const t of p.topics) if (!topics.some((x) => x.name === t)) topics.push({ name: t, type: '', seen: false });
  renderTopics();
}

function groupOf(name) {
  const parts = name.split('/').filter(Boolean);
  return parts.length > 1 ? '/' + parts[0] : 'Top level';
}

function renderTopics() {
  if (!ui.list) return;
  const shownTopics = topics.filter((t) => !filter || t.name.toLowerCase().includes(filter));
  const groups = new Map();
  for (const t of shownTopics) { const g = groupOf(t.name); if (!groups.has(g)) groups.set(g, []); groups.get(g).push(t); }
  const order = [...groups.keys()].sort((a, b) => (a === 'Top level' ? -1 : b === 'Top level' ? 1 : a.localeCompare(b)));
  const frag = [];
  for (const g of order) {
    const ts = groups.get(g);
    const n = ts.filter((t) => sel.has(t.name)).length;
    const all = el('input', { type: 'checkbox', 'aria-label': `All of ${g}` });
    all.checked = n === ts.length; all.indeterminate = n > 0 && n < ts.length;
    all.addEventListener('change', () => { for (const t of ts) { if (all.checked) sel.add(t.name); else sel.delete(t.name); } renderTopics(); });
    frag.push(el('div', { class: 'rgroup' },
      el('label', { class: 'rgroup-h' }, all, el('b', { text: g }), el('small', { text: `${n} / ${ts.length}` })),
      el('div', { class: 'rgroup-b' }, ...ts.map((t) => {
        const cb = el('input', { type: 'checkbox' });
        cb.checked = sel.has(t.name);
        cb.addEventListener('change', () => { if (cb.checked) sel.add(t.name); else sel.delete(t.name); renderTopics(); });
        const cam = isCamera(t.name, t.type);
        return el('label', { class: 'rtopic' + (cb.checked ? ' on' : '') + (t.seen ? '' : ' unseen'), title: t.type || (t.seen ? '' : 'Not published on the robot right now') },
          cb, el('span', { class: 'tn', text: t.name }),
          cam ? el('em', { class: 'tag cam', text: 'camera' }) : null,
          t.seen ? el('small', { text: (t.type || '').replace('/msg/', '/') }) : el('em', { class: 'tag', text: 'not seen' }));
      }))));
  }
  if (!frag.length) frag.push(el('p', { class: 'rempty', text: filter ? 'No topic matches the filter.' : 'No topics yet.' }));
  const top = ui.list.scrollTop;
  ui.list.replaceChildren(...frag);
  ui.list.scrollTop = top;
  for (const b of ui.presets.children) {
    const p = PRESETS.find((x) => x.id === b.dataset.id);
    b.setAttribute('aria-pressed', String(p.topics.every((t) => sel.has(t))));
  }
  const cams = [...sel].filter((t) => isCamera(t, topics.find((x) => x.name === t)?.type));
  ui.camWarn.hidden = !cams.length;
  ui.selCount.textContent = `${sel.size} topic${sel.size === 1 ? '' : 's'} selected` + (cams.length ? ` · ${cams.length} camera` : '');
  renderRecorder();
}

function mmss(s) { s = Math.max(0, Math.floor(Number(s) || 0)); return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }
function mb(v) { v = Number(v) || 0; return v >= 1000 ? (v / 1000).toFixed(1) + ' GB' : (v >= 10 ? Math.round(v) : v.toFixed(1)) + ' MB'; }

function renderRecorder() {
  if (!ui.recWord) return;
  const b = bag || {};
  const on = !!b.recording;
  const off = state.conn !== 'connected';
  document.getElementById('rlcd').dataset.state = off ? 'off' : on ? 'rec' : 'idle';
  ui.recWord.textContent = off ? 'Offline' : on ? 'Recording' : 'Ready';
  ui.recName.textContent = on ? b.name || '' : off ? 'Robot not connected' : `${sel.size} topics ticked`;
  ui.time.textContent = on ? mmss(b.seconds) : '00:00';
  const size = on ? Number(b.size_mb) || 0 : 0;
  ui.size.textContent = on ? mb(size) : '–';
  ui.sizeBar.style.width = Math.min(100, (size / MAX_MB) * 100) + '%';
  ui.sizeBar.dataset.level = size > MAX_MB * 0.8 ? 'bad' : size > MAX_MB * 0.5 ? 'mid' : '';
  const free = state.stats?.disk_free_mb;
  ui.free.textContent = free == null ? '–' : mb(free);
  ui.free.dataset.level = free == null ? '' : free < MIN_FREE_MB * 2 ? 'bad' : free < 2000 ? 'mid' : '';
  ui.startBtn.hidden = on; ui.stopBtn.hidden = !on;
  ui.startBtn.disabled = starting || off || !sel.size;
  ui.stopBtn.disabled = starting || off;
  ui.startBtn.title = !sel.size ? 'Tick at least one topic' : `Record ${sel.size} topics`;
  const why = !on && b.stopped_reason && b.stopped_reason !== 'stopped' ? b.stopped_reason : null;
  ui.reason.hidden = !why;
  if (why) ui.reason.replaceChildren(el('b', { text: 'The robot stopped the last recording itself: ' }), el('span', { text: why + '.' }));
}

function when(t) {
  const d = new Date((Number(t) || 0) * 1000);
  const today = new Date().toDateString() === d.toDateString();
  return (today ? 'Today ' : d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + ' ') + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
}

function renderBags() {
  if (!ui.bagList) return;
  if (bags == null) { ui.bagList.replaceChildren(el('li', { class: 'rempty', text: state.conn === 'connected' ? 'Loading…' : 'Robot not connected.' })); ui.bagNote.textContent = ''; return; }
  const total = bags.reduce((s, b) => s + (Number(b.size_mb) || 0), 0);
  ui.bagNote.textContent = bags.length ? `${bags.length} bag${bags.length === 1 ? '' : 's'} · ${mb(total)}` : '';
  if (!bags.length) { ui.bagList.replaceChildren(el('li', { class: 'rempty', text: 'No bags yet. Tick topics and press Start recording.' })); return; }
  ui.bagList.replaceChildren(...bags.map((b) => {
    const active = bag?.recording && bag.name === b.name;
    const cp = copying.get(b.name);
    let actions;
    if (confirming.has(b.name)) {
      actions = el('div', { class: 'bag-a confirm-del', role: 'group', 'aria-label': `Delete ${b.name}?` },
        el('span', { text: 'Delete for good?' }),
        el('button', { class: 'btn small danger', type: 'button', text: 'Delete', onclick: () => del(b.name) }),
        el('button', { class: 'btn small', type: 'button', text: 'Keep', onclick: () => { confirming.delete(b.name); renderBags(); } }));
    } else {
      actions = el('div', { class: 'bag-a' },
        el('button', { class: 'btn small' + (cp === 'done' ? ' done' : ''), type: 'button', disabled: cp === 'busy' || active,
          title: state.ssh ? `Copy to recordings\\${b.name} on this laptop` : 'Needs the SSH password (Connect)',
          text: cp === 'busy' ? 'Copying…' : cp === 'done' ? 'Copied ✓' : 'Copy to laptop', onclick: () => copy(b.name) }),
        el('button', { class: 'btn small ghost-danger', type: 'button', disabled: active, text: 'Delete',
          title: active ? 'Stop the recording first' : 'Delete this bag on the robot',
          onclick: () => { confirming.add(b.name); renderBags(); } }));
    }
    return el('li', { class: 'bag' + (active ? ' live' : '') },
      el('i', { class: 'bag-ico' }),
      el('div', { class: 'bag-n' }, el('b', { text: b.name }), el('small', { text: when(b.t) + (active ? ' · recording now' : '') })),
      el('span', { class: 'bag-s', text: mb(b.size_mb) }),
      actions);
  }));
}

registerTab('record', {
  mount(panel) {
    build(panel);
    on('bag', (b) => { if (b) setBag(b); });
    on('stats', () => { if (shown) renderRecorder(); });
    on('ssh', () => renderBags());
    on('copy', (m) => {
      if (m.state === 'done') copying.set(m.name, 'done'); else copying.delete(m.name);
      renderBags();
    });
    on('conn', (m) => {
      if (m.state === 'connected' && shown) { loadTopics(); loadBags(); pollStatus(); }
      renderRecorder();
    });
    renderTopics();
    renderBags();
  },
  show() {
    shown = true;
    if (state.conn === 'connected') { loadTopics(); loadBags(); }
    pollStatus();
    clearInterval(statusTimer);
    statusTimer = setInterval(pollStatus, 1000);
    renderRecorder();
  },
  hide() { shown = false; clearInterval(statusTimer); statusTimer = null; },
});
