// Skills card (Drive tab): run ONE skill by hand, the same skills the mission planner uses.
// POST /api/skill {"name","arg"} blocks until the skill is done (up to 4 minutes), so this card keeps its own
// "running" state, shows the elapsed seconds, and the global STOP (Esc / the big button) cancels the skill.
import { ACTIVE, api, el, missionState, on, state, stateWord, store } from './app.js';

const ZONES = ['zone_1', 'zone_2', 'zone_3'];
const CUBES = ['red', 'green', 'blue'];
const zoneName = (z) => String(z).replace('_', ' ');
const zoneLabel = (z) => 'Zone ' + String(z).replace('zone_', '');

// id, key title, key hint, whether the skill needs an argument
const SKILLS = [
  { id: 'goto', title: 'Go to', hint: 'Drive to a zone', needs: true },
  { id: 'scan_zone', title: 'Look around', hint: 'Scan or quick look', needs: false },
  { id: 'pick', title: 'Pick up', hint: 'Grab a cube', needs: true },
  { id: 'place_on', title: 'Place on', hint: 'Cube, hole or picture', needs: true },
  { id: 'press_button', title: 'Press button', hint: 'No argument', none: true },
  { id: 'arm_default', title: 'Arm default', hint: 'Fold the arm up', none: true },
];
const BY_ID = Object.fromEntries(SKILLS.map((s) => [s.id, s]));

/** The pictures the world model knows right now (status.world), e.g. ["horse", "cat"]. */
function pictures() {
  const w = state.status?.world || {};
  const out = [];
  for (const it of w.items || []) {
    const m = /^pic_(.+)$/.exec(String(it.label || ''));
    if (m) out.push(m[1]);
  }
  for (const z of Object.values(w.zones || {})) if (z && z.picture) out.push(String(z.picture));
  return [...new Set(out)];
}

/** Argument chips for a skill: [{ value, label }]. */
function chipsFor(id) {
  switch (id) {
    case 'goto': return [...ZONES.map((z) => ({ value: z, label: zoneLabel(z) })), { value: 'home', label: 'Start spot' }];
    case 'scan_zone': return [{ value: '', label: 'Full scan' },
      ...ZONES.map((z) => ({ value: 'glance ' + z, label: 'Quick look ' + zoneName(z).replace('zone ', '') })),
      { value: 'glance_wait', label: 'Wait for quick looks' }];
    case 'pick': return CUBES.map((c) => ({ value: c, label: c.charAt(0).toUpperCase() + c.slice(1), swatch: c }));
    case 'place_on': return [...CUBES.map((c) => ({ value: 'cube_' + c, label: c.charAt(0).toUpperCase() + c.slice(1) + ' cube', swatch: c })),
      { value: 'hole', label: 'The hole' },
      ...pictures().map((p) => ({ value: 'next_to:' + p, label: 'Next to the ' + p })),
      ...ZONES.map((z) => ({ value: z, label: zoneLabel(z) }))];
    default: return [];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// plain-English wording (same style as panel/humanize.py)
const cube = (a) => String(a).replace(/^cube_/, '');
function titleOf(name, arg) {                 // "Driving to zone 2"
  arg = String(arg || '').trim();
  switch (name) {
    case 'goto': return arg === 'home' ? 'Driving back to the start' : 'Driving to ' + zoneName(arg);
    case 'pick': return 'Picking up the ' + cube(arg) + ' cube';
    case 'place_on':
      if (arg === 'hole') return 'Dropping it in the hole';
      if (arg.startsWith('next_to:')) return 'Putting it next to the ' + arg.slice(8) + ' picture';
      if (arg.startsWith('zone_')) return 'Putting it down in ' + zoneName(arg);
      if (arg.startsWith('cube_')) return 'Putting it on the ' + cube(arg) + ' cube';
      return 'Putting it on ' + zoneName(arg);
    case 'press_button': return 'Pressing the button';
    case 'arm_default': return 'Moving the arm to its default pose';
    case 'scan_zone':
      if (arg === 'glance_wait') return 'Waiting for the quick looks';
      if (arg.startsWith('glance')) return 'Taking a quick look' + (arg.length > 6 ? ' at ' + zoneName(arg.slice(6).trim()) : '');
      return 'Scanning the zone';
    default: return (name + ' ' + arg).trim();
  }
}

/** What happened, in a sentence. On failure the robot's own message is shown as it came. */
export function describe(name, arg, ok, message, secs) {
  arg = String(arg || '').trim();
  const t = secs.toFixed(1);
  if (!ok) return String(message || 'The skill failed.').trim();
  switch (name) {
    case 'goto': return `Reached ${arg === 'home' ? 'the start' : zoneName(arg)} in ${t} s`;
    case 'pick': return `Picked up ${cube(arg)} in ${t} s`;
    case 'place_on':
      if (arg === 'hole') return `Dropped it in the hole in ${t} s`;
      if (arg.startsWith('next_to:')) return `Placed it next to the ${arg.slice(8)} picture in ${t} s`;
      if (arg.startsWith('zone_')) return `Put it down in ${zoneName(arg)} in ${t} s`;
      if (arg.startsWith('cube_')) return `Placed it on the ${cube(arg)} cube in ${t} s`;
      return `Placed it on ${zoneName(arg)} in ${t} s`;
    case 'press_button': return `Pressed the button in ${t} s`;
    case 'arm_default': return `Arm is in its default pose after ${t} s`;
    case 'scan_zone':
      if (arg === 'glance_wait') return `Quick looks finished in ${t} s`;
      if (arg.startsWith('glance')) return `Quick look${arg.length > 6 ? ' at ' + zoneName(arg.slice(6).trim()) : ''} done in ${t} s`;
      return `Full scan done in ${t} s`;
    default: return `${titleOf(name, arg)} done in ${t} s`;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// state
const ui = {};
let sel = 'goto', arg = 'zone_1';
let run = null;                       // { name, arg, t0, stopped } while a skill runs
let confirming = false;               // the "a mission is running" confirm step
let result = null;                    // { ok, text, secs } of the last run
let hist = [];
let tickTimer = null;

try { const h = store('skillhist'); if (Array.isArray(h)) hist = h.filter((x) => x && typeof x.text === 'string').slice(0, 10); } catch { /* ignore */ }

const missionActive = () => ACTIVE.has(missionState());
const needsArg = () => !!BY_ID[sel]?.needs;
const argOk = () => !needsArg() || arg.trim() !== '';

function pick(id) {
  if (run || id === sel) return;
  sel = id;
  const c = chipsFor(id);
  arg = id === 'scan_zone' ? '' : (c[0] ? c[0].value : '');
  if (ui.arg) ui.arg.value = arg;
  confirming = false;
  render();
}

function setArg(v, fromText) {
  if (run) return;
  arg = v;
  if (!fromText && ui.arg) ui.arg.value = v;
  confirming = false;
  render();
}

// ---------------------------------------------------------------------------------------------------------------
// running
function onRun() {
  if (run || state.conn !== 'connected' || !argOk()) return;
  if (missionActive() && !confirming) { confirming = true; render(); ui.confirmGo?.focus(); return; }
  start();
}

async function start() {
  const name = sel, a = BY_ID[name].none ? '' : arg.trim();
  confirming = false;
  run = { name, arg: a, t0: performance.now(), stopped: false };
  result = null;
  clearInterval(tickTimer);
  tickTimer = setInterval(renderRun, 200);
  render();
  const r = await api('skill', { name, arg: a }, { quiet: true });
  clearInterval(tickTimer);
  const secs = (performance.now() - run.t0) / 1000;
  const stopped = run.stopped;
  run = null;
  const ok = r.ok;
  const message = r.data?.message || r.data?.error || (r.status === 0 ? 'The panel server did not answer.' : 'No answer from the robot.');
  let text = describe(name, a, ok, message, secs);
  if (!ok && stopped) text = 'Stopped: ' + text;
  result = { ok, text, secs };
  hist.unshift({ t: Date.now(), ok, text, name, arg: a });
  hist.length = Math.min(hist.length, 10);
  store('skillhist', hist);
  render();
}

// ---------------------------------------------------------------------------------------------------------------
// render
const clock = (t) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });

function renderRun() {
  if (!ui.runLine) return;
  if (!run) return;
  const s = Math.floor((performance.now() - run.t0) / 1000);
  ui.runLine.textContent = `${titleOf(run.name, run.arg)}… ${s} s`;
}

function render() {
  if (!ui.card) return;
  const running = !!run, offline = state.conn !== 'connected', active = missionActive();
  ui.card.classList.toggle('running', running);
  for (const [id, b] of Object.entries(ui.keys)) {
    b.classList.toggle('now', id === sel);
    b.setAttribute('aria-pressed', String(id === sel));
    b.disabled = running && id !== sel;
  }
  // arguments
  const skill = BY_ID[sel];
  ui.argRow.hidden = !!skill.none;
  if (!skill.none) {
    const chips = chipsFor(sel);
    const key = sel + '|' + chips.map((c) => c.value).join('~');
    if (ui.chips.dataset.key !== key) {
      ui.chips.dataset.key = key;
      ui.chips.replaceChildren(...chips.map((c) => el('button', { type: 'button', class: 'chip sk-chip', 'data-value': c.value, onclick: () => setArg(c.value) },
        c.swatch ? el('i', { class: 'sw ' + c.swatch }) : null, c.label)));
    }
    for (const b of ui.chips.children) {
      const on_ = b.dataset.value === arg.trim() || (b.dataset.value === arg);
      b.setAttribute('aria-pressed', String(on_));
      b.classList.toggle('on', on_);
      b.disabled = running;
    }
    ui.arg.disabled = running;
    ui.arg.placeholder = sel === 'scan_zone' ? 'empty = full scan, or type it' : 'or type it';
  }
  ui.none.hidden = !skill.none;
  // warning + confirm
  ui.warn.hidden = !active;
  if (active) ui.warn.textContent = `A mission is running (${stateWord(missionState()).toLowerCase()}). A skill run by hand can fight with it. Press STOP first, or confirm below.`;
  ui.confirm.hidden = !(confirming && active && !running);
  if (!active) confirming = false;
  // run button + status
  ui.run.disabled = running || offline || !argOk() || confirming;
  ui.run.textContent = running ? 'Running…' : 'Run';
  ui.hint.textContent = running ? (run.stopped ? 'Stop sent. Waiting for the robot to end the skill.' : 'Press STOP (or Esc) to cancel it.')
    : offline ? 'The robot is not connected.' : !argOk() ? 'Pick or type an argument first.' : '';
  ui.hint.classList.toggle('stop', running);
  ui.runLine.hidden = !running;
  if (running) renderRun();
  ui.result.hidden = running || !result;
  if (result) {
    ui.result.className = 'sk-result ' + (result.ok ? 'ok' : 'bad');
    ui.result.replaceChildren(el('b', { text: result.ok ? 'Done' : 'Failed' }), el('span', { text: result.ok ? result.text + '.' : result.text }));
  }
  // history
  const hkey = hist.map((h) => h.t).join(',');
  if (ui.hist.dataset.key !== hkey) ui.hist.dataset.key = hkey, ui.hist.replaceChildren(...(hist.length ? hist.map((h) => el('li', { class: h.ok ? 'ok' : 'bad' },
    el('time', { text: clock(h.t) }), el('i', { class: 'sk-lamp', 'aria-hidden': 'true' }),
    el('b', { text: h.ok ? 'OK' : 'Failed' }), el('span', { text: h.text }))) : [el('li', { class: 'empty', text: 'Nothing run yet.' })]));
}

export function buildSkillsCard() {
  ui.keys = {};
  const keys = el('div', { class: 'sk-keys', role: 'group', 'aria-label': 'Skill' },
    SKILLS.map((s) => (ui.keys[s.id] = el('button', { type: 'button', class: 'key skkey', 'aria-pressed': 'false', onclick: () => pick(s.id) },
      el('i', { class: 'lmp' }), el('div', { class: 'n', text: s.id }), el('div', { class: 't', text: s.title }), el('div', { class: 'd', text: s.hint })))));
  ui.chips = el('div', { class: 'sk-chips', role: 'group', 'aria-label': 'Argument' });
  ui.arg = el('input', { class: 'sk-arg', type: 'text', autocomplete: 'off', spellcheck: 'false', 'aria-label': 'Argument (free text)', value: arg,
    oninput: () => setArg(ui.arg.value, true) });
  ui.argRow = el('div', { class: 'sk-args' }, ui.chips, ui.arg);
  ui.none = el('div', { class: 'sk-none', text: 'This skill takes no argument.', hidden: true });
  ui.warn = el('div', { class: 'dnote warn', role: 'status', hidden: true });
  ui.confirmGo = el('button', { type: 'button', class: 'btn danger small', text: 'Run anyway', onclick: () => { start(); } });
  ui.confirm = el('div', { class: 'sk-confirm', role: 'alertdialog', 'aria-label': 'Run while a mission is running', hidden: true },
    el('span', { text: 'Run this skill while the mission is running?' }),
    el('button', { type: 'button', class: 'btn small', text: 'Cancel', onclick: () => { confirming = false; render(); } }), ui.confirmGo);
  ui.run = el('button', { type: 'button', class: 'btn primary sk-run', text: 'Run', onclick: onRun });
  ui.hint = el('span', { class: 'sk-hint', role: 'status', 'aria-live': 'polite' });
  ui.runLine = el('div', { class: 'sk-running', role: 'status', hidden: true });
  ui.result = el('div', { class: 'sk-result', role: 'status', hidden: true });
  ui.hist = el('ul', { class: 'sk-hist', 'aria-label': 'Last 10 runs' });
  ui.card = el('section', { class: 'panel dpanel skills', id: 'skills', 'aria-label': 'Skills' },
    el('div', { class: 'ph' }, el('h3', { text: 'Skills' }), el('span', { class: 'ph-hint', text: 'Run one skill by hand. STOP cancels it.' })),
    keys, ui.argRow, ui.none, ui.warn,
    el('div', { class: 'sk-go' }, ui.run, ui.confirm, ui.hint),
    ui.runLine, ui.result,
    el('div', { class: 'sk-h', text: 'Last runs' }), ui.hist);
  render();
  return ui.card;
}

export function focusSkills() {
  if (!ui.card) return;
  requestAnimationFrame(() => {
    ui.card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    ui.card.classList.remove('ping'); void ui.card.offsetWidth; ui.card.classList.add('ping');
    (ui.keys[sel] || ui.run).focus({ preventScroll: true });
  });
}

on('skills:focus', focusSkills);
on('status', () => { if (ui.card) render(); });
on('conn', () => { if (ui.card) render(); });
on('stop', () => { if (run) { run.stopped = true; render(); } });
