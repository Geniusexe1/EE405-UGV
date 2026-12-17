// Robot connection dialog (top bar): robot address + SSH password -> the server starts the bridge over SSH and
// keeps the password in its memory only (never saved, never sent back). Also: paste a token, restart the bridge.
// Publishes state.ssh (true when the server holds a password for the current robot) and emits 'ssh'.
import { api, el, emit, on, state, toast } from './app.js';

const ui = {};
let open = false, busy = false;
let autoOpened = false;               // the dialog opens by itself once per stretch without a token
let confirming = null;                 // null | 'ask' | 'force' (the restart confirm step)

async function refreshSsh() {
  try {
    const r = await fetch('/local/config', { cache: 'no-store' });
    const c = await r.json();
    const was = state.ssh;
    state.ssh = !!c.ssh;
    state.guidedCalib = c.guided_calib || state.guidedCalib;
    if (!ui.host.matches(':focus') && c.robot) ui.host.value = c.robot;
    if (was !== state.ssh) emit('ssh', state.ssh);
    if (c.has_token === false) autoOpen(); else if (c.has_token) autoOpened = false;
  } catch { /* server down: the banner says so */ }
  render();
}

function build() {
  const conn = document.getElementById('conn');
  ui.btn = conn;
  ui.host = el('input', { class: 'cx-in', id: 'cx-host', autocomplete: 'off', spellcheck: 'false', inputmode: 'decimal', placeholder: '10.249.39.150' });
  ui.pw = el('input', { class: 'cx-in', id: 'cx-pw', type: 'password', autocomplete: 'off', placeholder: 'Robot password' });
  ui.go = el('button', { class: 'btn primary', type: 'submit', text: 'Connect' });
  ui.err = el('div', { class: 'cx-err', role: 'alert', hidden: true });
  ui.token = el('input', { class: 'cx-in', type: 'password', autocomplete: 'off', placeholder: 'Bridge token', 'aria-label': 'Bridge token' });
  ui.sshLamp = el('i', { class: 'cx-lamp' });
  ui.sshText = el('span');
  ui.restart = el('button', { class: 'btn', type: 'button', text: 'Restart bridge', onclick: () => ask('ask') });
  ui.cText = el('p', { class: 'cx-confirm-t' });
  ui.cGo = el('button', { class: 'btn danger', type: 'button', onclick: () => restart(confirming === 'force') });
  ui.cNo = el('button', { class: 'btn', type: 'button', text: 'Cancel', onclick: () => ask(null) });
  ui.confirm = el('div', { class: 'cx-confirm', role: 'alertdialog', 'aria-label': 'Confirm restart', hidden: true },
    ui.cText, el('div', { class: 'cx-row' }, ui.cNo, ui.cGo));
  ui.state = el('div', { class: 'cx-state' });

  const form = el('form', { class: 'cx-form', onsubmit: connect },
    el('label', { for: 'cx-host', text: 'Robot address' }), ui.host,
    el('label', { for: 'cx-pw', text: 'Robot password' }), ui.pw,
    el('p', { class: 'cx-note', text: 'Starts the robot bridge over SSH (user ubuntu) if it is not running, and reads its token. The password stays in the panel server’s memory until you close it. It is never saved.' }),
    ui.err,
    el('div', { class: 'cx-row' }, ui.go));
  const tokenForm = el('form', { class: 'cx-token', onsubmit: saveToken }, ui.token, el('button', { class: 'btn small', type: 'submit', text: 'Save token' }));
  ui.box = el('div', { class: 'cx', id: 'cx', role: 'dialog', 'aria-modal': 'false', 'aria-label': 'Robot connection', hidden: true },
    el('div', { class: 'cx-h' }, el('h2', { text: 'Connect to the robot' }),
      el('button', { class: 'cx-x', type: 'button', 'aria-label': 'Close', text: '×', onclick: () => toggle(false) })),
    ui.state,
    form,
    el('details', { class: 'cx-more' }, el('summary', { text: 'I have a token' }),
      el('p', { class: 'cx-note', text: 'Copy it from ~/panel_logs/token on the robot and paste it here. Without the password, checks, copying bags and Restart bridge are not available.' }),
      tokenForm),
    ui.confirm,
    el('div', { class: 'cx-foot' },
      el('div', { class: 'cx-ssh' }, ui.sshLamp, ui.sshText),
      ui.restart));
  document.body.append(ui.box);
  conn.addEventListener('click', () => toggle(!open));
  document.addEventListener('pointerdown', (e) => {
    if (open && !ui.box.contains(e.target) && !conn.contains(e.target)) toggle(false);
  });
}

function render() {
  const names = { connected: 'Live', reconnecting: 'Not reachable', no_token: 'Not connected', connecting: 'Connecting', server_down: 'Panel server offline' };
  ui.state.dataset.state = state.conn;
  ui.state.replaceChildren(el('i', { class: 'cx-lamp' }),
    el('b', { text: names[state.conn] || state.conn }), el('span', { text: state.host ? ' · ' + state.host : '' }));
  ui.sshLamp.classList.toggle('on', !!state.ssh);
  ui.sshText.textContent = state.ssh ? 'SSH password held in memory' : 'No SSH password given';
  ui.restart.disabled = !state.ssh || !!busy || !!confirming;
  ui.confirm.hidden = !confirming;
  ui.cGo.disabled = !!busy;
  ui.cGo.textContent = busy === 'restart' ? 'Restarting…' : confirming === 'force' ? 'Restart anyway' : 'Restart';
  ui.cNo.disabled = busy === 'restart';
  ui.restart.title = state.ssh ? 'Stop and start the bridge on the robot (driving and any recording stop)' : 'Connect with the SSH password first';
  ui.go.disabled = busy;
  ui.go.textContent = busy === 'connect' ? 'Connecting…' : 'Connect';
  ui.restart.textContent = busy === 'restart' ? 'Restarting…' : 'Restart bridge';
}

function showErr(text) {
  ui.err.hidden = !text;
  ui.err.textContent = text || '';
}

/** No token yet (first run): show the dialog by itself, password first. Once; closing it keeps it closed until a token
 *  has worked and gone missing again. */
function autoOpen() {
  if (autoOpened) return;
  autoOpened = true;
  if (!open) toggle(true);
}

function toggle(want) {
  open = !!want;
  ui.box.hidden = !open;
  ui.btn.setAttribute('aria-expanded', String(open));
  if (!open) confirming = null;
  if (open) {
    showErr('');
    refreshSsh();
    if (!ui.host.value) ui.host.value = state.host || '';
    requestAnimationFrame(() => (ui.host.value ? ui.pw : ui.host).focus());
  }
}

async function connect(e) {
  e.preventDefault();
  const host = ui.host.value.trim(), password = ui.pw.value;
  if (!host) { ui.host.focus(); return; }
  if (!password) { ui.pw.focus(); showErr('Type the robot password (or open “I have a token” below).'); return; }
  busy = 'connect'; showErr(''); render();
  const r = await api('connect', { host, password }, { quiet: true });
  busy = false;
  ui.pw.value = '';
  if (r.ok) {
    toast('ok', `Bridge running on ${host}. Connecting…`);
    await refreshSsh();
    toggle(false);
  } else {
    showErr(r.data?.error ? cap(r.data.error) + '.' : 'Could not reach the panel server.');
    render();
    ui.pw.focus();
  }
}

async function saveToken(e) {
  e.preventDefault();
  const token = ui.token.value.trim();
  if (!token) { ui.token.focus(); return; }
  const r = await api('connect', { host: ui.host.value.trim() || state.host, token }, { ok: 'Token saved. Connecting…', fail: 'Could not save the token' });
  if (r.ok) { ui.token.value = ''; await refreshSsh(); toggle(false); }
}

/** Step 1 of a restart: ask. (`how` = 'ask', or null to cancel.) The first ask says what a restart does; if the
 *  server then refuses because a mission or recording is running, the reason is shown before "Restart anyway". */
function ask(how, reason) {
  confirming = how;
  ui.cText.textContent = how === 'force'
    ? reason + ' Restart anyway?'
    : 'This stops any recording and mission, then restarts the robot bridge.';
  ui.confirm.dataset.kind = how || '';
  showErr('');
  render();
  if (how) ui.cGo.focus();
}

async function restart(force) {
  busy = 'restart'; showErr(''); render();
  const r = await api('bridge/restart', force ? { force: true } : {}, { quiet: true });
  busy = false;
  if (r.ok) {
    confirming = null;
    toast('ok', 'Bridge restarted. Reconnecting…');
    toggle(false);
  } else if (r.status === 409 && r.data?.force_needed) {
    ask('force', cap(r.data.error) + '.');            // show why first; the forced restart is only offered now
    return;
  } else {
    confirming = null;
    showErr(cap(r.data?.error || 'restart failed') + '.');
  }
  render();
}

function cap(s) { s = String(s || ''); return s.charAt(0).toUpperCase() + s.slice(1).replace(/\.$/, ''); }

build();
on('connect:open', () => toggle(true));
on('escape', () => { if (open) toggle(false); });
on('conn', (m) => {
  if (m?.state === 'no_token') autoOpen();
  else if (m?.state === 'connected') autoOpened = false;
  render(); refreshSsh();
});
refreshSsh();
