// Mission tab: lit step keys + progress line, the broadcast hero (zone frame / live camera, vision boxes, lower-third
// caption, what the robot said), the arena map, zone camera screens, part lamps and the command bar.
import { ACTIVE, api, el, emit, missionState, on, registerTab, showTab, state, stateWord, store, toast } from './app.js';
import { ArenaMap, itemName } from './map.js';

const PARTS = [
  { id: 'nav', name: 'Navigation', short: 'Nav' },
  { id: 'yolo', name: 'Cube detector', short: 'Cubes' },
  { id: 'ollama', name: 'Planner model', short: 'Planner' },
  { id: 'mission', name: 'Mission layer', short: 'Mission' },
];
const PRESETS = ['Stack blue on red', 'Put green in the hole', 'Put red next to the horse picture', 'Press the button', 'Go back to the start'];
const ZONES = ['zone_1', 'zone_2', 'zone_3'];

const ui = {};
let map;
let heroMode = store('heroMode') || 'auto';     // auto | live | zone_1..3
if (heroMode === 'live') heroMode = 'auto';      // never start the camera poll by itself
let details = false;
const stepClock = { key: '', start: {}, dur: {} };
const partPending = {};                          // part -> {kind, t}
let camTimer = null, camGen = 0, camUrl = null;
let tabVisible = false;

// -------------------------------------------------------------------------------------------------------------
// DOM
function build(panel) {
  ui.seq = el('div', { class: 'seq', id: 'seq', role: 'list', 'aria-label': 'Mission steps' });
  ui.fill = el('div', { class: 'fill' });
  ui.track = el('div', { class: 'track', 'aria-hidden': 'true' }, ui.fill);

  // hero
  ui.heroBg = el('div', { class: 'hero-bg' });
  ui.heroImg = el('img', { alt: '', decoding: 'async' });
  ui.boxes = el('div', { class: 'boxes' });
  ui.frame = el('div', { class: 'hero-frame' }, ui.heroImg, ui.boxes);
  ui.empty = el('div', { class: 'hero-empty' },
    el('div', { class: 'hero-empty-k', text: 'Arm camera' }),
    el('div', { class: 'hero-empty-t', text: 'No pictures yet' }),
    el('div', { class: 'hero-empty-s', text: 'Zone pictures appear here as soon as the robot looks at a zone. Press “Live camera” to watch now.' }));
  ui.src = el('div', { class: 'hero-src' });
  ui.btnAuto = el('button', { type: 'button', class: 'hbtn', 'aria-pressed': 'false', title: 'Follow the newest picture', onclick: () => setHeroMode('auto') }, 'Newest');
  ui.btnLive = el('button', { type: 'button', class: 'hbtn live', 'aria-pressed': 'false', title: 'Arm camera, about 2 pictures a second', onclick: () => setHeroMode(heroMode === 'live' ? 'auto' : 'live') }, el('i'), 'Live camera');
  ui.btnDetails = el('button', { type: 'button', class: 'hbtn', 'aria-pressed': 'false', title: 'Raw answer of the vision model', onclick: () => toggleDetails() }, 'Details');
  ui.k = el('div', { class: 'k' });
  ui.caption = el('h2', { class: 'caption' });
  ui.sub = el('p', { class: 'sub' });
  ui.said = el('p', { class: 'said' });
  ui.lower = el('div', { class: 'lower' }, ui.k, ui.caption, ui.sub, ui.said);
  ui.detailsPre = el('pre');
  ui.details = el('div', { class: 'details', hidden: true },
    el('div', { class: 'details-h' }, el('b', { text: 'Last vision answer' }), el('span', { class: 'details-meta' })), ui.detailsPre);
  ui.hero = el('div', { class: 'hero', id: 'hero' },
    ui.heroBg, ui.frame, ui.empty,
    el('div', { class: 'hero-tl' }, el('span', { class: 'onair' }, el('i'), 'Live'), ui.src),
    el('div', { class: 'hero-tr' }, ui.btnAuto, ui.btnLive, ui.btnDetails),
    ui.lower, ui.details);

  // map
  ui.canvas = el('canvas', { 'aria-label': 'Arena map. Drag on it to set where the robot is.', role: 'img' });
  ui.confirmText = el('span');
  ui.confirmWarn = el('span', { class: 'confirm-warn', role: 'alert', hidden: true,
    text: 'The robot is on a mission: moving its map position now can send it the wrong way.' });
  ui.confirm = el('div', { class: 'confirm', hidden: true, role: 'group', 'aria-label': 'Confirm robot position' },
    ui.confirmWarn, ui.confirmText,
    el('div', { class: 'confirm-b' },
      el('button', { type: 'button', class: 'btn primary', onclick: () => sendPose() }, 'Set position'),
      el('button', { type: 'button', class: 'btn', onclick: () => cancelPose() }, 'Cancel')));
  const mapPanel = el('div', { class: 'panel map-panel' },
    el('div', { class: 'ph' }, el('h3', { text: 'Arena map' }),
      el('button', { type: 'button', class: 'btn small', title: 'Tell the robot it stands on the start spot', onclick: () => atStart() }, 'I am at the start spot')),
    el('div', { class: 'map-box' }, ui.canvas),
    ui.confirm,
    el('div', { class: 'hint', text: 'Drag on the map to set where the robot stands and which way it faces' }));

  // zone screens
  ui.screens = {};
  const bank = el('div', { class: 'bank' });
  for (const z of ZONES) {
    const img = el('img', { alt: '', decoding: 'async', hidden: true });
    const ph = el('div', { class: 'ph-img', text: 'Not seen yet' });
    const cap = el('div', { class: 'cap' });
    const scr = el('button', { type: 'button', class: 'scr', title: `Show ${z.replace('_', ' ')} on the big screen`, onclick: () => setHeroMode(heroMode === z ? 'auto' : z) },
      el('div', { class: 'scr-glass' }, img, ph, el('i', { class: 'scr-lamp' })), cap);
    ui.screens[z] = { scr, img, ph, cap, file: null };
    img.addEventListener('error', () => {           // robot offline or picture gone: placeholder, retry on next update
      img.hidden = true; ph.hidden = false; ph.textContent = 'Picture not available'; ui.screens[z].file = null;
    });
    bank.append(scr);
  }
  const cams = el('div', { class: 'panel cams' }, el('div', { class: 'ph' }, el('h3', { text: 'Zone cameras' })), bank);

  // parts
  ui.parts = {};
  const partsRow = el('div', { class: 'parts-row' });
  for (const p of PARTS) {
    const lamp = el('i', { class: 'plamp' });
    const note = el('small');
    const b = el('button', { type: 'button', class: 'part', 'aria-haspopup': 'menu', 'aria-expanded': 'false', onclick: (e) => openMenu(p, b, e) },
      lamp, el('span', { class: 'pname', text: p.short }), note);
    ui.parts[p.id] = { b, lamp, note };
    partsRow.append(b);
  }
  const allBtn = el('button', { type: 'button', class: 'part all', 'aria-haspopup': 'menu', 'aria-expanded': 'false', title: 'Start or stop every part' }, el('span', { class: 'pname', text: 'All' }));
  allBtn.addEventListener('click', (e) => openMenu({ id: 'all', name: 'All parts' }, allBtn, e));
  partsRow.append(allBtn);
  ui.menu = el('div', { class: 'menu', role: 'menu', hidden: true });
  const parts = el('div', { class: 'panel parts' }, partsRow, ui.menu);

  const side = el('aside', { class: 'side' }, mapPanel, cams, parts);

  // command bar
  ui.input = el('input', {
    class: 'cmd-in', id: 'cmd', type: 'text', autocomplete: 'off', spellcheck: 'false', 'aria-label': 'Command for the robot',
    placeholder: 'Tell the robot what to do, for example “stack blue on red”',
  });
  ui.send = el('button', { type: 'submit', class: 'btn primary send' }, 'Send');
  ui.mic = el('button', { type: 'button', class: 'mic', title: 'Push to talk: hold Space or this button while you speak', 'aria-label': 'Push to talk' },
    el('i', { class: 'mic-ico' }), el('span', { text: 'Hold Space to talk' }));
  ui.mic.addEventListener('pointerdown', () => emit('talk', true));
  for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) ui.mic.addEventListener(ev, () => document.body.classList.contains('talking') && emit('talk', false));
  const chips = el('div', { class: 'presets', role: 'group', 'aria-label': 'Preset commands' },
    PRESETS.map((t) => el('button', { type: 'button', class: 'chip', onclick: () => { ui.input.value = t; ui.input.focus(); } }, t)));
  ui.form = el('form', { class: 'cmdbar', onsubmit: (e) => { e.preventDefault(); sendCommand(); } },
    el('div', { class: 'cmd-field' }, el('span', { class: 'cmd-k', 'aria-hidden': 'true', text: '/' }), ui.input, ui.send), chips,
    el('button', { type: 'button', class: 'btn small one-skill', title: 'Open the Drive tab and run a single skill by hand (go to, pick, place...)',
      onclick: () => { showTab('drive'); emit('skills:focus'); } }, 'Run one skill'),
    ui.mic);
  ui.input.addEventListener('keydown', historyKeys);

  panel.append(el('div', { class: 'mission' },
    el('div', { class: 'seq-wrap' }, ui.seq, ui.track),
    el('div', { class: 'stage' }, ui.hero, side),
    ui.form));

  map = new ArenaMap(ui.canvas, { onPose: askPose });
  new ResizeObserver(() => fitFrame()).observe(ui.hero);
  ui.heroImg.addEventListener('load', () => { fitFrame(); ui.hero.classList.add('has-img'); });
  ui.heroImg.addEventListener('error', () => { if (heroMode !== 'live') { ui.hero.classList.remove('has-img'); ui.heroImg.dataset.url = 'failed'; } });
  document.addEventListener('click', (e) => { if (!ui.menu.hidden && !e.target.closest('.menu, .part')) closeMenu(); });
  setHeroMode(heroMode, true);
}

// -------------------------------------------------------------------------------------------------------------
// steps
function renderSteps() {
  const st = state.status;
  const ms = missionState();
  const human = (st && st.human) || {};
  let steps = human.steps || [];
  const key = (st?.mission?.command || '') + '|' + steps.map((s) => s.title).join('|');
  if (key !== stepClock.key) { stepClock.key = key; stepClock.start = {}; stepClock.dur = {}; }
  const now = Date.now();
  for (const s of steps) {
    if (s.state === 'now' && !stepClock.start[s.n]) stepClock.start[s.n] = now;
    if (s.state === 'done' && stepClock.start[s.n] && !stepClock.dur[s.n]) stepClock.dur[s.n] = (now - stepClock.start[s.n]) / 1000;
  }

  // specs first; the DOM is rebuilt only when something other than the "N s so far" counter changed
  let specs;
  if (!steps.length && (ms === 'EXPLORING' || ms === 'PLANNING')) {
    // before there is a plan: show the three phases so viewers still see where it is
    specs = [
      { n: 'Phase 1', title: 'Look around the arena', state: ms === 'EXPLORING' ? 'now' : 'done', detail: ms === 'EXPLORING' ? 'checking every zone' : '' },
      { n: 'Phase 2', title: 'Work out a plan', state: ms === 'PLANNING' ? 'now' : 'next', detail: ms === 'PLANNING' ? 'the planner model is thinking' : '' },
      { n: 'Phase 3', title: 'Carry out the plan', state: 'next', detail: '' },
    ];
    setFill(ms === 'EXPLORING' ? 1 / 6 : 3 / 6);
  } else if (!steps.length) {
    const msg = ms === 'CANCELLED' ? 'Mission cancelled. Type a new command below or pick a preset.'
      : ms === 'FAILED' ? 'The mission failed before it had a plan. Check the log tab, then try again.'
        : state.conn === 'connected' ? 'No mission yet. Type a command below or pick a preset.' : 'Waiting for the robot…';
    specs = [{ n: 'Plan', title: msg, state: 'idle', detail: '' }];
    setFill(0);
  } else {
    specs = steps.map((s) => {
      let d = s.detail || '', live = false;
      if (s.state === 'done' && stepClock.dur[s.n]) d = stepClock.dur[s.n].toFixed(1) + ' s';
      if (s.state === 'now' && !d && stepClock.start[s.n]) { d = Math.round((now - stepClock.start[s.n]) / 1000) + ' s so far'; live = true; }
      return { n: `Step ${s.n}` + (s.state === 'now' ? ' · now' : s.state === 'failed' ? ' · failed' : ''), title: s.title, detail: d, state: s.state, live };
    });
    const done = steps.filter((s) => s.state === 'done').length;
    const cur = steps.some((s) => s.state === 'now' || s.state === 'failed') ? 0.5 : 0;
    setFill((done + cur) / steps.length);
  }
  const sig = JSON.stringify(specs.map((k) => [k.n, k.title, k.state, k.live ? 'live' : k.detail]));
  if (sig === ui.seq.dataset.sig) {
    const liveSpec = specs.find((k) => k.live);
    const liveEl = ui.seq.querySelector('.d.live');
    if (liveSpec && liveEl && liveEl.textContent !== liveSpec.detail) liveEl.textContent = liveSpec.detail;
    return;
  }
  ui.seq.dataset.sig = sig;
  ui.seq.replaceChildren(...specs.map((k) => key3(k.n, k.title, k.detail, k.state, k.live)));
  ui.seq.style.setProperty('--n', String(specs.length));
  ui.seq.dataset.many = String(specs.length > 7);
}

function clock(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
}

function key3(n, title, detail, st, live) {
  return el('div', { class: 'key ' + st, role: 'listitem', 'aria-current': st === 'now' ? 'step' : null, title },
    el('i', { class: 'lmp' }), el('div', { class: 'n', text: n }), el('div', { class: 't', text: title }),
    detail ? el('div', { class: 'd' + (live ? ' live' : ''), text: detail }) : null);
}
function setFill(f) { ui.fill.style.width = (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%'; }

// -------------------------------------------------------------------------------------------------------------
// hero caption
function renderCaption() {
  const st = state.status;
  const ms = missionState();
  const human = (st && st.human) || {};
  const m = (st && st.mission) || {};
  const said = String(st?.robot_said || '').trim();
  const steps = human.steps || [];
  const n = steps.length, cur = steps.findIndex((s) => s.state === 'now');

  let k = '';
  if (state.conn !== 'connected') k = 'Robot offline';
  else if (ms === 'EXECUTING' && n) k = `Step ${Number(m.step) || cur + 1} of ${n} · now`;
  else if (ms === 'EXPLORING') k = 'Phase 1 of 3 · exploring';
  else if (ms === 'PLANNING') k = 'Phase 2 of 3 · planning';
  else if (ms === 'DONE') k = state.missionStart && state.missionEnd ? 'Finished in ' + clock(state.missionEnd - state.missionStart) : 'Finished';
  else if (ms === 'FAILED') k = 'Mission failed';
  else if (ms === 'CANCELLED') k = 'Stopped';
  else k = 'Standing by';
  ui.k.textContent = k;
  ui.hero.dataset.state = state.conn === 'connected' ? ms : 'OFFLINE';

  const caption = state.conn === 'connected' ? (human.caption || stateWord(ms)) : 'Waiting for the robot';
  if (ui.caption.textContent !== caption) {
    ui.caption.textContent = caption;
    ui.caption.classList.remove('swap'); void ui.caption.offsetWidth; ui.caption.classList.add('swap');
  }
  let sub = state.conn === 'connected' ? (human.sub || '') : 'The panel reconnects by itself as soon as the robot answers.';
  if (said && sub === said) {
    const next = steps.find((s) => s.state === 'next');
    sub = ms === 'EXECUTING' && next ? 'Next: ' + next.title.charAt(0).toLowerCase() + next.title.slice(1) : (m.command ? `Command: ${m.command}` : '');
  }
  if (m.command && sub === m.command) sub = `Command: “${m.command}”`;
  ui.sub.textContent = sub;
  ui.sub.hidden = !sub;
  ui.said.replaceChildren();
  if (said) ui.said.append(el('i', { class: 'spk', 'aria-hidden': 'true' }), el('span', { text: 'Robot said ' }), el('b', { text: `“${said}”` }));
  ui.said.hidden = !said;
}

// -------------------------------------------------------------------------------------------------------------
// hero picture
function zonesMsg() { return state.zones || {}; }
function zoneFrames() { return zonesMsg().zones || {}; }

function pickHeroZone() {
  if (heroMode.startsWith('zone_')) return heroMode;
  const frames = zoneFrames();
  const last = zonesMsg().last;
  if (last && last.zone && frames[last.zone]) return last.zone;
  let best = null;
  for (const [z, f] of Object.entries(frames)) if (f && f.file && (!best || f.t > frames[best].t)) best = z;
  return best;
}

function ago(t) {
  if (!t) return '';
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 10) return 'just now';
  if (s < 60) return Math.round(s) + ' s ago';
  if (s < 3600) return Math.round(s / 60) + ' min ago';
  return Math.round(s / 3600) + ' h ago';
}

/** "quick look" (the new fast exploration) or "full scan"; empty when the robot does not say (older bridge). */
function kindWord(f) { return f && f.kind === 'glance' ? 'quick look' : f && f.kind === 'scan' ? 'full scan' : ''; }

function renderHero() {
  ui.btnAuto.setAttribute('aria-pressed', String(heroMode === 'auto'));
  ui.btnLive.setAttribute('aria-pressed', String(heroMode === 'live'));
  ui.hero.classList.toggle('is-live', heroMode === 'live');
  for (const [z, s] of Object.entries(ui.screens)) s.scr.classList.toggle('on-hero', heroMode === z || (heroMode === 'auto' && pickHeroZone() === z));
  if (heroMode === 'live') {
    ui.src.textContent = 'Arm camera';
    ui.boxes.replaceChildren();
    ui.boxes.dataset.key = '';
    return;
  }
  const z = pickHeroZone();
  const f = z && zoneFrames()[z];
  if (!f || !f.file) {
    ui.hero.classList.remove('has-img');
    ui.heroImg.removeAttribute('src');
    ui.boxes.replaceChildren();
    ui.boxes.dataset.key = '';
    ui.src.textContent = heroMode === 'auto' ? 'Zone pictures' : z.replace('_', ' ') + ' · not seen yet';
    return;
  }
  const url = '/img/zone/' + encodeURIComponent(f.file);
  if (ui.heroImg.dataset.url !== url && (ui.heroImg.dataset.url !== 'failed' || state.conn === 'connected')) {
    ui.heroImg.dataset.url = url;
    ui.heroImg.src = url;
    ui.heroBg.style.backgroundImage = `url("${url}")`;
  }
  const last = zonesMsg().last;
  const zname = z.replace('zone_', 'Zone ');
  let src = `${zname} · ${[kindWord(f), ago(f.t)].filter(Boolean).join(' · ')}`;
  if (last && last.zone === z && last.model) src += ` · ${last.model}${last.latency_s ? ' ' + Number(last.latency_s).toFixed(1) + ' s' : ''}`;
  ui.src.textContent = heroMode === 'auto' ? src : src + ' · pinned';
  // vision boxes belong to the last vision answer: only on that zone's picture
  const dets = last && last.zone === z ? last.detections || [] : [];
  const bkey = f.file + JSON.stringify(dets);
  if (ui.boxes.dataset.key === bkey) return;
  ui.boxes.dataset.key = bkey;
  ui.boxes.replaceChildren(...dets.filter((d) => Array.isArray(d.box_2d) && d.box_2d.length === 4).map((d) => {
    const [y0, x0, y1, x1] = d.box_2d.map(Number);
    const conf = Number(d.conf);
    return el('div', {
      class: 'box', style: `left:${x0 / 10}%;top:${y0 / 10}%;width:${(x1 - x0) / 10}%;height:${(y1 - y0) / 10}%`,
    }, el('span', { text: itemName(d.label) + (Number.isFinite(conf) ? ' ' + conf.toFixed(2) : '') }));
  }));
}

function fitFrame() {
  const img = ui.heroImg;
  const W = img.naturalWidth, H = img.naturalHeight;
  if (!W || !H) return;
  const r = ui.hero.getBoundingClientRect();
  // fill the screen (cover) when that crops at most a quarter of the picture, else show it whole (contain);
  // the boxes live in the same frame, so they stay on their objects either way
  const contain = Math.min(r.width / W, r.height / H), cover = Math.max(r.width / W, r.height / H);
  const s = contain / cover >= 0.75 ? cover : contain;
  const w = W * s, h = H * s;
  Object.assign(ui.frame.style, { width: w + 'px', height: h + 'px', left: (r.width - w) / 2 + 'px', top: (r.height - h) / 2 + 'px' });
}

function setHeroMode(mode, quiet) {
  heroMode = mode;
  if (mode !== 'live') store('heroMode', mode);
  stopCamera();
  if (mode === 'live') startCamera();
  renderHero();
  if (!quiet && mode.startsWith('zone_')) toast('ok', `Showing ${mode.replace('_', ' ')} on the big screen. Press “Newest” to follow the robot again.`);
}

// live camera: at most 2 pictures a second, one request at a time, only while the toggle is on and the tab visible.
// Exactly one loop: every start/stop bumps camGen and an older loop exits at its next check (also after an await).
function startCamera() {
  const gen = ++camGen;
  clearTimeout(camTimer);
  const alive = () => gen === camGen && heroMode === 'live';
  const tick = async () => {
    if (!alive()) return;
    if (!document.hidden && !ui.hero.closest('[hidden]')) {
      try {
        const r = await fetch('/img/camera?t=' + Date.now(), { cache: 'no-store' });
        if (!alive()) return;
        if (r.ok) {
          const blob = await r.blob();
          if (!alive()) return;
          const url = URL.createObjectURL(blob);
          const old = camUrl;
          camUrl = url;
          ui.heroImg.dataset.url = '';
          ui.heroImg.src = url;
          ui.heroBg.style.backgroundImage = `url("${url}")`;
          ui.hero.classList.add('has-img');
          if (old) setTimeout(() => URL.revokeObjectURL(old), 1500);
          ui.src.textContent = 'Arm camera · ' + new Date().toLocaleTimeString([], { hour12: false });
        } else {
          ui.src.textContent = 'Arm camera · no picture';
        }
      } catch {
        if (!alive()) return;
        ui.src.textContent = 'Arm camera · no picture';
      }
    }
    if (alive()) camTimer = setTimeout(tick, 600);
  };
  tick();
}
function stopCamera() {
  camGen++;
  clearTimeout(camTimer);
  camTimer = null;
  if (ui.heroImg && ui.heroImg.dataset.url === '') {
    ui.heroImg.removeAttribute('src'); ui.heroBg.style.backgroundImage = ''; ui.hero.classList.remove('has-img');
  }
  if (camUrl) { const old = camUrl; camUrl = null; setTimeout(() => URL.revokeObjectURL(old), 0); }
}

function toggleDetails(force) {
  details = force ?? !details;
  ui.details.hidden = !details;
  ui.btnDetails.setAttribute('aria-pressed', String(details));
  renderDetails();
}
function renderDetails() {
  if (!details) return;
  const last = zonesMsg().last;
  ui.details.querySelector('.details-meta').textContent = last ? `${(last.zone || 'no zone').replace('_', ' ')} · ${ago(last.t)}` : '';
  ui.detailsPre.textContent = last ? JSON.stringify(last, null, 2) : 'No vision answer yet.';
}

// -------------------------------------------------------------------------------------------------------------
// zone screens
function zoneSummary(z) {
  const items = (state.status?.world?.items || []).filter((it) => it.zone === z);
  const pic = state.status?.world?.zones?.[z]?.picture;
  const names = items.map((it) => itemName(it.label));
  if (pic && !items.some((it) => it.label === 'pic_' + pic)) names.unshift(pic + ' picture');
  return [...new Set(names)].join(', ');
}

function renderScreens() {
  const frames = zoneFrames();
  const here = state.status?.mission?.robot_zone;
  for (const z of ZONES) {
    const s = ui.screens[z];
    const f = frames[z];
    if (f && f.file && s.file !== f.file && state.conn === 'connected') {
      s.file = f.file;
      s.img.src = '/img/zone/' + encodeURIComponent(f.file);
      s.img.alt = `Latest picture of ${z.replace('_', ' ')}`;
      s.img.hidden = false;
      s.ph.hidden = true;
    }
    const what = zoneSummary(z) || (f ? 'nothing found yet' : 'not seen yet');
    s.cap.replaceChildren(el('b', { text: z.replace('zone_', 'Zone ') }), el('span', { text: ' · ' + what }),
      el('small', { text: f ? [kindWord(f), ago(f.t)].filter(Boolean).join(' · ') : '' }));
    s.scr.title = `${z.replace('zone_', 'Zone ')}${f && kindWord(f) ? ' (' + kindWord(f) + ')' : ''}: ${what}. Click to show it on the big screen.`;
    s.scr.classList.toggle('robot-here', here === z);
  }
}

// -------------------------------------------------------------------------------------------------------------
// parts
function renderParts() {
  const run = state.status?.running || {};
  const now = Date.now();
  for (const p of PARTS) {
    const r = run[p.id] || {};
    const u = ui.parts[p.id];
    const pend = partPending[p.id];
    if (pend && (now - pend.t > 30000 || (pend.kind === 'up' && r.ready) || ((pend.kind === 'down' || pend.kind === 'force') && !r.ready))) delete partPending[p.id];
    const busy = partPending[p.id];
    const st = state.conn !== 'connected' ? 'unknown' : busy ? 'busy' : r.ready ? 'on' : 'off';
    u.b.dataset.state = st;
    const terminal = r.ready && r.started_by_panel === false;
    u.note.textContent = busy ? ({ up: 'starting', down: 'stopping', restart: 'restarting', force: 'stopping' }[busy.kind]) : st === 'on' ? (terminal ? 'terminal' : 'ready') : st === 'off' ? 'off' : '–';
    u.b.title = `${p.name}${r.label ? ' (' + r.label + ')' : ''}: ${st === 'on' ? 'running' : st === 'off' ? 'not running' : st === 'busy' ? u.note.textContent : 'unknown'}` +
      (terminal ? '. Started in a terminal, not by the panel: stop uses force stop.' : '');
  }
}

let menuFor = null;
function openMenu(p, anchor, e) {
  e.stopPropagation();
  if (menuFor === p.id && !ui.menu.hidden) { closeMenu(); return; }
  closeMenu();
  menuFor = p.id;
  const r = (state.status?.running || {})[p.id] || {};
  const terminal = r.ready && r.started_by_panel === false;
  const items = [];
  const head = el('div', { class: 'menu-h' }, el('b', { text: p.name }),
    p.id !== 'all' ? el('span', { text: r.ready ? 'running' : 'not running' }) : null);
  items.push(head);
  if (r.label) items.push(el('div', { class: 'menu-note', text: r.label.charAt(0).toUpperCase() + r.label.slice(1) }));
  if (terminal) items.push(el('div', { class: 'menu-note warn', text: 'Started in a terminal, not by the panel. “Stop” can only stop what the panel started: use force stop.' }));
  const act = (label, kind, path, cls) => el('button', { type: 'button', role: 'menuitem', class: 'menu-i ' + (cls || ''), onclick: () => partAction(p, kind, path) }, label);
  items.push(act('Start', 'up', 'up'));
  if (p.id !== 'ollama') {
    items.push(act('Stop', 'down', 'down'));
    items.push(act('Restart', 'restart', 'restart'));
    items.push(act('Force stop', 'force', 'force_stop', 'danger'));
  }
  ui.menu.replaceChildren(...items);
  ui.menu.hidden = false;
  anchor.setAttribute('aria-expanded', 'true');
  const pr = anchor.parentElement.getBoundingClientRect(), ar = anchor.getBoundingClientRect();
  ui.menu.style.left = Math.max(0, Math.min(ar.left - pr.left, pr.width - 220)) + 'px';
  ui.menu.querySelector('.menu-i')?.focus();
}
function closeMenu() {
  ui.menu.hidden = true;
  menuFor = null;
  ui.form.closest('.mission')?.querySelectorAll('.part[aria-expanded="true"]').forEach((b) => b.setAttribute('aria-expanded', 'false'));
}

async function partAction(p, kind, path) {
  closeMenu();
  const verbs = { up: 'Starting', down: 'Stopping', restart: 'Restarting', force: 'Force stopping' };
  const targets = p.id === 'all' ? PARTS.filter((x) => kind === 'up' || x.id !== 'ollama').map((x) => x.id) : [p.id];
  for (const t of targets) partPending[t] = { kind, t: Date.now() };
  renderParts();
  const r = await api(path, { what: p.id }, {
    fail: `${verbs[kind]} ${p.name.toLowerCase()} failed`,
    ok: (d) => kind === 'force' ? `${p.name}: stopped ${(d && d.killed ? d.killed.length : 0)} process${d && d.killed && d.killed.length === 1 ? '' : 'es'}.` : `${verbs[kind]} ${p.name.toLowerCase()}…`,
  });
  if (!r.ok) { for (const t of targets) delete partPending[t]; renderParts(); }
}

// -------------------------------------------------------------------------------------------------------------
// map pose
let poseWanted = null;
function askPose(p) {
  poseWanted = p;
  const deg = Math.round((p.yaw * 180) / Math.PI);
  const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  ui.confirmText.textContent = `Set the robot at x ${f2(p.x)} m, y ${f2(p.y)} m, facing ${deg === 0 ? 0 : deg}°?`;
  const busy = ACTIVE.has(missionState());
  ui.confirmWarn.hidden = !busy;
  ui.confirm.classList.toggle('warn', busy);
  ui.confirm.hidden = false;
  ui.confirm.querySelector('.primary').focus();
}
function cancelPose() { poseWanted = null; ui.confirm.hidden = true; map.clearPending(); }
async function sendPose() {
  const p = poseWanted;
  if (!p) return;
  cancelPose();
  await api('initialpose', { x: +p.x.toFixed(3), y: +p.y.toFixed(3), yaw: +p.yaw.toFixed(3) }, { ok: 'Position set. The robot now knows where it stands.', fail: 'Could not set the position' });
  map.resetTrail();
}
async function atStart() {
  await api('initialpose', { zone: 'home' }, { ok: 'Position set to the start spot.', fail: 'Could not set the position' });
  map.resetTrail();
}

// -------------------------------------------------------------------------------------------------------------
// commands
let hist = store('history') || [];
let histAt = -1, histDraft = '';
async function sendCommand() {
  const text = ui.input.value.trim();
  if (!text) { ui.input.focus(); return; }
  hist = [text, ...hist.filter((h) => h !== text)].slice(0, 50);
  store('history', hist);
  histAt = -1;
  ui.send.disabled = true;
  const r = await api('command', { text }, { ok: `Sent: “${text}”`, fail: 'The robot did not take the command' });
  ui.send.disabled = false;
  if (r.ok) { ui.input.value = ''; map.resetTrail(); }
}
function historyKeys(e) {
  if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    if (!hist.length) return;
    e.preventDefault();
    if (histAt === -1) histDraft = ui.input.value;
    histAt = e.key === 'ArrowUp' ? Math.min(hist.length - 1, histAt + 1) : Math.max(-1, histAt - 1);
    ui.input.value = histAt === -1 ? histDraft : hist[histAt];
    ui.input.setSelectionRange(ui.input.value.length, ui.input.value.length);
  } else if (e.key === 'Enter') {
    // handled by the form submit
  } else if (histAt !== -1 && e.key.length === 1) {
    histAt = -1;
  }
}

// -------------------------------------------------------------------------------------------------------------
function renderAll() {
  renderSteps();
  renderCaption();
  renderHero();
  renderScreens();
  renderParts();
  map.update(state.status);
}

registerTab('mission', {
  mount(panel) {
    build(panel);
    on('status', () => { renderSteps(); renderCaption(); renderScreens(); renderParts(); renderHero(); map.update(state.status); });
    on('zones', () => { renderHero(); renderScreens(); renderDetails(); });
    on('conn', () => { renderCaption(); renderParts(); renderSteps(); });
    on('mission-start', () => map.resetTrail());
    on('focus-command', () => { ui.input.focus(); ui.input.select(); });
    on('escape', () => { closeMenu(); if (!ui.confirm.hidden) cancelPose(); });
    on('presentation', () => { map.compact = false; requestAnimationFrame(() => { map.draw(); fitFrame(); }); });
    // clocks and "N s ago" labels: only while the Mission tab is on screen
    setInterval(() => { if (tabVisible && !document.hidden && state.status) { renderSteps(); renderScreens(); if (heroMode !== 'live') renderHero(); } }, 1000);
    renderAll();
  },
  show() {
    tabVisible = true;
    if (!map) return;
    renderAll();
    requestAnimationFrame(() => { map.draw(); fitFrame(); });
    if (heroMode === 'live') startCamera();       // restarts the single loop (bumps camGen)
  },
  hide() { tabVisible = false; if (heroMode === 'live') { camGen++; clearTimeout(camTimer); } },   // pause; show() restarts it
});
