// Console tab: terminals to the robot inside the page, like Terminator. Several tabs; each tab can be split right or
// down into panes; every pane is an xterm.js terminal on its own WebSocket (/ws/term) to an SSH shell on the robot.
// Needs the SSH password (connect dialog). Esc goes to the shell inside a pane; Shift+Esc is STOP there.
// 'console:type' (e.g. from Calibrate) shows this tab and types a command into a pane WITHOUT pressing Enter.
import { el, emit, on, registerTab, showTab, state, toast } from './app.js';

const QUICK = [
  { label: 'ROS topics', cmd: 'ros2 topic list' },
  { label: 'htop', cmd: 'htop' },
  { label: 'Bridge log', cmd: 'tail -f ~/panel_logs/bridge.log' },
  { label: 'Mission log', cmd: 'tail -f ~/panel_logs/mission.log' },
];
const MAX_PANES = 8;                         // the server allows 8 SSH shells at once
const THEME = { background: '#100e17', foreground: '#d9e7ea', cursor: '#47d7e5', cursorAccent: '#100e17', selectionBackground: 'rgba(71,215,229,.30)',
  black: '#2b2836', brightBlack: '#6f6a82' };
const ICON = {
  right: '<svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M8 2.5v11" stroke="currentColor" stroke-width="1.5"/></svg>',
  down: '<svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M1.5 8h13" stroke="currentColor" stroke-width="1.5"/></svg>',
  close: '<svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true"><path d="M3.5 3.5l9 9m0-9l-9 9" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
};
function svg(k) { const s = document.createElement('span'); s.className = 'ico'; s.innerHTML = ICON[k]; return s; }

const ui = {};
const tabs = [];                 // {id, title, body, btn, root}
let active = null;               // the tab shown
let activePane = null;           // the pane that has focus
let tabSerial = 0, pendingType = null, shown = false;
const enc = new TextEncoder();

const paneCount = () => tabs.reduce((n, t) => n + panesOf(t.root).length, 0);
function panesOf(node) { return !node ? [] : node.kind === 'pane' ? [node] : [...panesOf(node.a), ...panesOf(node.b)]; }
const tabOf = (node) => { while (node.parent) node = node.parent; return tabs.find((t) => t.root === node); };

// ---------------------------------------------------------------------------------------------------------------
// panes
function makePane(title, input = '') {
  const p = { kind: 'pane', parent: null, title, ready: false, ended: false, queue: input, ws: null };
  p.lamp = el('i', { class: 'plamp' });
  p.titleEl = el('b', { text: title });
  p.stateEl = el('span', { class: 'pstate' });
  const btn = (kind, label, fn) => el('button', { class: 'pbtn', type: 'button', title: label, 'aria-label': label, onclick: (e) => { e.stopPropagation(); fn(); } }, svg(kind));
  p.head = el('div', { class: 'phead' }, p.lamp, p.titleEl, p.stateEl,
    el('div', { class: 'pbtns' }, btn('right', 'Split to the right', () => splitPane(p, 'row')), btn('down', 'Split downwards', () => splitPane(p, 'col')), btn('close', 'Close this pane', () => closePane(p))));
  p.host = el('div', { class: 'xhost' });
  p.over = el('div', { class: 'pover', hidden: true });
  p.el = el('div', { class: 'pane', 'data-state': 'connecting' }, p.head, el('div', { class: 'pbody' }, p.host, p.over));
  p.el.addEventListener('pointerdown', () => setActive(p), true);

  const term = p.term = new Terminal({ fontFamily: "'Cascadia Mono', Consolas, ui-monospace, monospace", fontSize: 14, cursorBlink: true,
    scrollback: 5000, theme: THEME, allowProposedApi: false });
  p.fit = new FitAddon.FitAddon();
  term.loadAddon(p.fit);
  term.attachCustomKeyEventHandler((e) => {
    if (e.type === 'keydown' && e.key === 'Escape' && e.shiftKey) return false;            // Shift+Esc = STOP (app.js)
    if (e.type === 'keydown' && e.ctrlKey && e.shiftKey && e.code === 'KeyC') {              // copy the selection
      const sel = term.getSelection();
      if (sel) try { navigator.clipboard.writeText(sel); } catch { /* ignore */ }
      return false;
    }
    return true;
  });
  term.onData((d) => { if (p.ws && p.ws.readyState === 1 && p.ready) p.ws.send(enc.encode(d)); });
  term.onBinary((d) => { if (p.ws && p.ws.readyState === 1 && p.ready) p.ws.send(Uint8Array.from(d, (c) => c.charCodeAt(0))); });
  term.onResize(({ cols, rows }) => { if (p.ws && p.ws.readyState === 1) p.ws.send(JSON.stringify({ type: 'resize', cols, rows })); });
  p.ro = new ResizeObserver(() => { cancelAnimationFrame(p.raf); p.raf = requestAnimationFrame(() => fitPane(p)); });
  p.opened = false;
  return p;
}

function fitPane(p) {
  if (!p.opened || !p.host.offsetWidth || !p.host.offsetHeight) return;
  try { p.fit.fit(); } catch { /* not laid out yet */ }
}

function openTerm(p) {                       // xterm needs real size: call once the pane is in the page and visible
  if (p.opened) return;
  p.opened = true;
  p.term.open(p.host);
  p.term.textarea?.addEventListener('focus', () => setActive(p));
  p.ro.observe(p.host);
  fitPane(p);
  connect(p);
}

function setState(p, st, text = '') {
  p.el.dataset.state = st;
  p.stateEl.textContent = st === 'connecting' ? 'Connecting…' : st === 'live' ? '' : text || 'Ended';
}

function showOver(p, title, text, withReopen) {
  p.over.replaceChildren(el('div', { class: 'pover-t', text: title }), text ? el('div', { class: 'pover-s', text }) : null,
    el('div', { class: 'pover-a' },
      withReopen ? el('button', { class: 'tbtn', type: 'button', text: 'Reopen', onclick: () => connect(p) }) : null,
      el('button', { class: 'tbtn', type: 'button', text: 'Close pane', onclick: () => closePane(p) })));
  p.over.hidden = false;
}

function connect(p) {
  if (p.ws) { try { p.ws.close(); } catch { /* ignore */ } }
  p.ready = false; p.ended = false;
  p.over.hidden = true;
  setState(p, 'connecting');
  const ws = p.ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/term?cols=${p.term.cols}&rows=${p.term.rows}`);
  ws.binaryType = 'arraybuffer';
  ws.onmessage = (ev) => {
    if (ws !== p.ws) return;
    if (typeof ev.data !== 'string') { p.term.write(new Uint8Array(ev.data)); return; }
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.type === 'ready') {
      p.ready = true;
      setState(p, 'live');
      ws.send(JSON.stringify({ type: 'resize', cols: p.term.cols, rows: p.term.rows }));
      if (p.queue) { ws.send(enc.encode(p.queue)); p.queue = ''; }
      if (activePane === p) p.term.focus();
    } else if (m.type === 'error') {
      p.ended = true; setState(p, 'ended', 'Not connected');
      showOver(p, 'Could not open the terminal', m.text, true);
    } else if (m.type === 'exit') {
      p.ended = true; p.ready = false; setState(p, 'ended', 'Session ended');
      showOver(p, 'The shell ended', 'Reopen starts a fresh shell on the robot.', true);
    }
  };
  ws.onclose = () => {
    if (ws !== p.ws || p.ended) return;
    p.ended = true; p.ready = false; setState(p, 'ended', 'Connection lost');
    showOver(p, 'Connection lost', 'The panel server or the robot stopped answering.', true);
  };
}

function setActive(p) {
  if (activePane === p) return;
  activePane?.el.classList.remove('active');
  activePane = p;
  p.el.classList.add('active');
}

// ---------------------------------------------------------------------------------------------------------------
// layout tree
function flexOf(split) {
  const r = split.ratio * 100;
  split.a.el.style.flex = `0 0 calc(${r}% - 3px)`;
  split.b.el.style.flex = '1 1 0';
}

function replaceNode(old, neu) {
  const par = old.parent;
  neu.parent = par;
  if (!par) {
    const t = tabs.find((x) => x.root === old);
    t.root = neu;
    t.body.replaceChildren(neu.el);
    neu.el.style.flex = '';
    return;
  }
  par.el.replaceChild(neu.el, old.el);
  if (par.a === old) par.a = neu; else par.b = neu;
  flexOf(par);
}

function splitPane(p, dir) {
  if (paneCount() >= MAX_PANES) { toast('err', `That is the limit: ${MAX_PANES} terminals at once.`); return; }
  const t = tabOf(p);
  const n = makePane(`${t.title} · pane ${++t.panes}`);
  const split = { kind: 'split', dir, a: p, b: n, ratio: 0.5, parent: null };
  split.divider = el('div', { class: 'divider', role: 'separator', 'aria-orientation': dir === 'row' ? 'vertical' : 'horizontal' });
  split.el = el('div', { class: 'split ' + dir });
  const slot = el('div');                              // a placeholder keeps p's place while it moves into the split
  p.el.replaceWith(slot);
  split.el.append(p.el, split.divider, n.el);
  slot.replaceWith(split.el);
  split.parent = p.parent; p.parent = split; n.parent = split;
  if (!split.parent) { const t = tabs.find((x) => x.root === p); t.root = split; }
  else { const g = split.parent; if (g.a === p) g.a = split; else g.b = split; flexOf(g); }
  dragger(split);
  flexOf(split);
  openTerm(n);
  setActive(n);
  n.term.focus();
  requestAnimationFrame(() => panesOf(split).forEach(fitPane));
}

function dragger(split) {
  split.divider.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    split.divider.setPointerCapture(e.pointerId);
    const rect = split.el.getBoundingClientRect();
    const move = (ev) => {
      const r = split.dir === 'row' ? (ev.clientX - rect.left) / rect.width : (ev.clientY - rect.top) / rect.height;
      split.ratio = Math.max(0.12, Math.min(0.88, r));
      flexOf(split);
    };
    const up = () => { split.divider.removeEventListener('pointermove', move); split.divider.removeEventListener('pointerup', up); panesOf(split).forEach(fitPane); };
    split.divider.addEventListener('pointermove', move);
    split.divider.addEventListener('pointerup', up);
  });
}

function destroyPane(p) {
  cancelAnimationFrame(p.raf);
  p.ro.disconnect();
  const ws = p.ws; p.ws = null; p.ended = true;
  try { ws?.close(); } catch { /* ignore */ }         // the server closes the SSH channel when the socket closes
  try { p.term.dispose(); } catch { /* ignore */ }
  if (activePane === p) activePane = null;
}

function closePane(p) {
  const t = tabOf(p);
  destroyPane(p);
  const par = p.parent;
  if (!par) { closeTab(t); return; }
  const sib = par.a === p ? par.b : par.a;
  sib.parent = par.parent;
  par.el.replaceWith(sib.el);
  if (!par.parent) t.root = sib;
  else { const g = par.parent; if (g.a === par) g.a = sib; else g.b = sib; flexOf(g); }
  if (!par.parent) sib.el.style.flex = '';
  const next = panesOf(sib)[0];
  setActive(next);
  next.term.focus();
  requestAnimationFrame(() => panesOf(t.root).forEach(fitPane));
}

// ---------------------------------------------------------------------------------------------------------------
// tabs
function newTab(title, input = '') {
  if (paneCount() >= MAX_PANES) { toast('err', `That is the limit: ${MAX_PANES} terminals at once. Close one first.`); return null; }
  const id = ++tabSerial;
  const name = title || 'Terminal ' + id;
  const p = makePane(name, input);
  const t = { id, title: name, root: p, panes: 1 };
  t.body = el('div', { class: 'ctab-body', hidden: true }, p.el);
  t.label = el('span', { class: 'ctab-l', text: t.title });
  t.btn = el('div', { class: 'ctab', role: 'tab', 'aria-selected': 'false' },
    el('button', { class: 'ctab-b', type: 'button', onclick: () => selectTab(t) }, el('i', { class: 'plamp' }), t.label),
    el('button', { class: 'ctab-x', type: 'button', title: 'Close this tab', 'aria-label': 'Close ' + t.title, onclick: () => closeTab(t) }, svg('close')));
  p.parent = null;
  tabs.push(t);
  ui.strip.insertBefore(t.btn, ui.plus);
  ui.stage.append(t.body);
  selectTab(t);
  return { tab: t, pane: p };
}

function selectTab(t) {
  active = t;
  for (const x of tabs) { x.body.hidden = x !== t; x.btn.setAttribute('aria-selected', String(x === t)); }
  render();
  requestAnimationFrame(() => {                         // now it has a size
    panesOf(t.root).forEach((p) => { openTerm(p); fitPane(p); });
    const p = activePane && panesOf(t.root).includes(activePane) ? activePane : panesOf(t.root)[0];
    setActive(p);
    if (shown) p.term.focus();
  });
}

function closeTab(t) {
  panesOf(t.root).forEach(destroyPane);
  const i = tabs.indexOf(t);
  tabs.splice(i, 1);
  t.btn.remove(); t.body.remove();
  if (active === t) { active = null; activePane = null; if (tabs.length) selectTab(tabs[Math.min(i, tabs.length - 1)]); }
  render();
}

// ---------------------------------------------------------------------------------------------------------------
// page
function render() {
  if (!ui.stage) return;
  const have = tabs.length > 0;
  ui.cardNo.hidden = have || !!state.ssh;
  ui.cardNone.hidden = have || !state.ssh;
  ui.stage.classList.toggle('empty', !have);
  const ok = !!state.ssh;
  ui.plus.disabled = !ok;
  for (const b of ui.quick) b.disabled = !ok;
  ui.bar.dataset.ssh = String(ok);
}

function quick(q) {
  const made = newTab(q.label, q.cmd + '\r');           // read-only commands: typed with Enter, in their own tab
  if (made) toast('ok', `Opened “${q.label}” in a new terminal tab.`);
}

function typeText(text) {
  showTab('console');
  if (!state.ssh) { pendingType = text; render(); toast('err', 'Connect with your robot password first. The command will be typed in once the terminal opens.'); return; }
  pendingType = null;
  let p = activePane && !activePane.ended && tabOf(activePane) === active ? activePane : null;
  if (!p) p = newTab(null, text)?.pane;
  else { p.queue += text; if (p.ready) { p.ws.send(enc.encode(p.queue)); p.queue = ''; } p.term.focus(); }
  if (p) toast('ok', 'Typed into the terminal. Press Enter there to run it.');
}

function build(panel) {
  ui.plus = el('button', { class: 'ctab-plus', type: 'button', title: 'New terminal tab', 'aria-label': 'New terminal tab', text: '+', onclick: () => newTab() });
  ui.strip = el('div', { class: 'ctabs', role: 'tablist' }, ui.plus);
  ui.quick = QUICK.map((q) => el('button', { class: 'tbtn', type: 'button', title: q.cmd, text: q.label, onclick: () => quick(q) }));
  ui.bar = el('div', { class: 'cbar' }, ui.strip,
    el('div', { class: 'cquick' }, el('span', { class: 'cq-k', text: 'Run in a new tab' }), ...ui.quick),
    el('span', { class: 'chint' }, el('kbd', { text: 'Shift+Esc' }), ' = STOP here'));
  ui.cardNo = el('div', { class: 'cdcard' },
    el('div', { class: 'cd-k', text: 'Console' }),
    el('h2', { text: 'Connect with your robot password first' }),
    el('p', { text: 'Terminals open an SSH shell on the robot. The password stays in the panel server’s memory while it runs and is never saved.' }),
    el('button', { class: 'btn primary', type: 'button', text: 'Connect…', onclick: () => emit('connect:open') }));
  ui.cardNone = el('div', { class: 'cdcard', hidden: true },
    el('div', { class: 'cd-k', text: 'Console' }),
    el('h2', { text: 'No terminal open' }),
    el('p', { text: 'Open one, then split it right or down with the buttons on each pane.' }),
    el('button', { class: 'btn primary', type: 'button', text: 'Open a terminal', onclick: () => newTab() }));
  ui.stage = el('div', { class: 'cstage' }, ui.cardNo, ui.cardNone);
  panel.append(el('div', { class: 'console' }, ui.bar, ui.stage));
}

registerTab('console', {
  mount(panel) {
    if (typeof Terminal === 'undefined' || typeof FitAddon === 'undefined') {
      panel.append(el('div', { class: 'sx-empty' }, el('b', { text: 'Terminals could not load' }), el('span', { text: 'web/vendor/xterm.min.js is missing.' })));
      return;
    }
    build(panel);
    on('ssh', () => {
      render();
      if (state.ssh && pendingType != null) typeText(pendingType);
      else if (state.ssh && shown && !tabs.length) newTab();
    });
    on('console:type', typeText);
    on('presentation', () => active && requestAnimationFrame(() => panesOf(active.root).forEach(fitPane)));
    render();
  },
  show() {
    shown = true;
    if (!ui.stage) return;
    render();
    if (state.ssh && !tabs.length) newTab();
    else if (active) selectTab(active);
  },
  hide() { shown = false; },
});
