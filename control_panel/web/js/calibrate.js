// Calibrate tab: run the whitelisted check scripts on the robot over SSH and stream their output, line by line,
// into a terminal-style panel (WebSocket /ws/run/<name>). Stop sends Ctrl-C (then hangs up). The guided arm
// calibration is interactive, so it goes to the Console tab (Task 10) with the command typed in, not run.
import { ACTIVE, el, emit, hasListeners, missionState, on, registerTab, showTab, state, toast } from './app.js';

const GUIDED = 'python3 ~/ros2_ws/src/demo_mission/scripts/arm_calib.py';
const RUNS = [
  { id: 'arm_check', title: 'Arm check', time: '~10 s', safe: 'Moves nothing', arm: true,
    text: 'Battery, then every servo: commanded versus real position, voltage and temperature. Then the floor height as the arm camera sees it through the arm model (should be 0 mm).',
    need: 'Navigation running, robot at home, arm resting.' },
  { id: 'arm_check_table', title: 'Arm check at a desk', time: '~10 s', safe: 'Moves nothing', arm: true,
    text: 'The same check docked at a zone desk: the camera must see the desk 165 mm above the floor.',
    need: 'Navigation running, robot docked at a zone.' },
  { id: 'camera_latency', title: 'Camera latency', time: '~20 s', safe: 'You drive',
    text: 'Measures the depth camera’s time offset against the map. During the 12 s recording, spin the robot back and forth on the Drive tab (Q / E).',
    need: 'Navigation running and localised, arm in the nav pose, open space around.' },
  { id: 'asr_selftest', title: 'Speech self-test', time: '~1 min', safe: 'Moves nothing',
    text: 'Speaks the demo commands with a synthetic voice and checks the robot understands the same task. Never starts a mission.',
    need: 'asr_node running (mission with speech on).', alt: { id: 'asr_selftest_full', label: 'Full table (~5 min)' } },
];

const ui = {};
let ws = null, running = null, t0 = 0, clock = null, lines = 0, result = null;
const MAX_LINES = 5000;

function canRun(r) {
  if (!state.ssh) return 'Needs the SSH password';
  if (state.conn === 'server_down') return 'Panel server offline';
  if (running) return running === r.id ? 'Running' : 'Another check is running';
  if (r.arm && ACTIVE.has(missionState())) return 'Waits until the mission ends';
  return null;
}

function start(id, title) {
  if (ws) return;
  clear();
  running = id; result = null; t0 = Date.now();
  ui.title.textContent = title;
  addLine('Connecting to the robot over SSH…', 'sys');
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/run/${encodeURIComponent(id)}`);
  ws.onmessage = (ev) => {
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.type === 'start') { ui.body.firstChild?.remove(); lines = Math.max(0, lines - 1); addLine('$ ' + m.cmd, 'cmd'); }
    else if (m.type === 'line') addLine(m.text);
    else if (m.type === 'error') { addLine(cap(m.text), 'err'); result = { kind: 'err', text: 'Could not run' }; }
    else if (m.type === 'exit') {
      result = m.stopped ? { kind: 'warn', text: 'Stopped' } : m.code === 0 ? { kind: 'ok', text: 'Finished · exit 0' } : { kind: 'err', text: `Failed · exit ${m.code ?? '?'}` };
      addLine(m.stopped ? '— stopped —' : `— exit ${m.code ?? '?'} —`, 'sys');
    }
    render();
  };
  ws.onclose = () => {
    ws = null;
    if (!result) { result = { kind: 'err', text: 'Connection lost' }; addLine('The connection to the panel server closed.', 'err'); }
    running = null;
    clearInterval(clock);
    render();
    if (result.kind === 'ok') toast('ok', `${ui.title.textContent}: finished`);
    else if (result.kind === 'err') toast('err', `${ui.title.textContent}: ${result.text.toLowerCase()}`);
  };
  clearInterval(clock);
  clock = setInterval(renderHead, 500);
  render();
}

function stop() {
  if (ws && ws.readyState === WebSocket.OPEN) { ws.send(JSON.stringify({ type: 'stop' })); addLine('Stopping (Ctrl-C)…', 'sys'); }
}

function clear() {
  ui.body.replaceChildren();
  lines = 0;
  if (!running) { result = null; ui.title.textContent = 'Output'; }
  render();
}

function lineKind(t) {
  if (/traceback|error|fail|exception|\bnot\b.*\bwhere\b|!!/i.test(t)) return 'err';
  if (/warn|off by|too (high|low)|check /i.test(t)) return 'warn';
  if (/^\s*(ok|pass|passed)\b|\bOK\b/.test(t)) return 'ok';
  return '';
}

function addLine(text, kind) {
  const follow = ui.scroll.scrollHeight - ui.scroll.scrollTop - ui.scroll.clientHeight < 40;
  ui.body.append(el('div', { class: 'tl ' + (kind || lineKind(text)), text: text || ' ' }));
  if (++lines > MAX_LINES) { ui.body.firstChild.remove(); lines--; }
  if (follow) ui.scroll.scrollTop = ui.scroll.scrollHeight;
  ui.empty.hidden = true;
}

function guided() {
  const cmd = state.guidedCalib || GUIDED;
  if (hasListeners('console:type')) {
    showTab('console');
    emit('console:type', cmd);
    return;
  }
  try { navigator.clipboard?.writeText(cmd); } catch { /* ignore */ }
  toast('ok', `The Console tab is not ready yet. Run this in a terminal on the robot (copied): ${cmd}`);
}

function cap(s) { s = String(s || ''); return s.charAt(0).toUpperCase() + s.slice(1); }

// ---------------------------------------------------------------------------------------------------------------
function build(panel) {
  ui.cards = RUNS.map((r) => {
    const btn = el('button', { class: 'btn primary run', type: 'button', onclick: () => start(r.id, r.title) }, el('i', { class: 'play' }), el('span', { text: 'Run' }));
    const alt = r.alt ? el('button', { class: 'btn small', type: 'button', text: r.alt.label, onclick: () => start(r.alt.id, r.title + ' (full)') }) : null;
    const why = el('small', { class: 'card-why' });
    const card = el('article', { class: 'runcard', 'data-id': r.id },
      el('div', { class: 'card-h' }, el('i', { class: 'card-lamp' }), el('h4', { text: r.title }),
        el('span', { class: 'card-tag' + (r.safe === 'You drive' ? ' moves' : ''), text: r.safe }), el('span', { class: 'card-time', text: r.time })),
      el('p', { text: r.text }),
      el('p', { class: 'card-need' }, el('b', { text: 'Needs: ' }), r.need),
      el('div', { class: 'card-a' }, btn, alt, why));
    return { r, card, btn, alt, why };
  });
  ui.sshCard = el('div', { class: 'sshcard', hidden: true },
    el('i', { class: 'lamp' }),
    el('span', { text: 'Checks run on the robot over SSH. Connect with the SSH password first (it stays in the panel server’s memory only).' }),
    el('button', { class: 'btn small', type: 'button', text: 'Connect…', onclick: () => emit('connect:open') }));
  const guidedCard = el('article', { class: 'runcard guided' },
    el('div', { class: 'card-h' }, el('i', { class: 'card-lamp' }), el('h4', { text: 'Guided arm calibration' }),
      el('span', { class: 'card-tag moves', text: 'Moves the arm' }), el('span', { class: 'card-time', text: '~20 min' })),
    el('p', { text: 'Interactive: you jog the gripper over 1-, 2- and 3-cube stacks at a desk and it fits config/arm_calib.yaml. Opens the Console with the command typed in; press Enter there to start.' }),
    el('div', { class: 'card-a' }, el('button', { class: 'btn', type: 'button', onclick: guided }, el('span', { text: 'Open in Console' }))));

  ui.lamp = el('i', { class: 't-lamp' });
  ui.title = el('b', { text: 'Output' });
  ui.state = el('span', { class: 't-state' });
  ui.stopBtn = el('button', { class: 'tbtn stopb', type: 'button', onclick: stop }, el('i'), el('span', { text: 'Stop' }));
  ui.copyBtn = el('button', { class: 'tbtn', type: 'button', text: 'Copy', title: 'Copy the output', onclick: () => {
    try { navigator.clipboard.writeText([...ui.body.children].map((d) => d.textContent).join('\n')); toast('ok', 'Output copied'); } catch { toast('err', 'Could not copy'); }
  } });
  ui.clearBtn = el('button', { class: 'tbtn', type: 'button', text: 'Clear', onclick: clear });
  ui.body = el('div', { class: 't-body', role: 'log', 'aria-live': 'polite' });
  ui.empty = el('div', { class: 't-empty' }, el('div', { class: 't-empty-k', text: 'Robot terminal' }),
    el('div', { class: 't-empty-t', text: 'Pick a check on the left' }),
    el('div', { class: 't-empty-s', text: 'Its output streams here line by line while it runs on the robot. Stop sends Ctrl-C.' }));
  ui.scroll = el('div', { class: 't-scroll' }, ui.body);
  const term = el('section', { class: 'term' },
    el('div', { class: 't-head' }, ui.lamp, ui.title, ui.state, el('div', { class: 't-btns' }, ui.stopBtn, ui.copyBtn, ui.clearBtn)),
    el('div', { class: 't-wrap' }, ui.scroll, ui.empty));

  panel.append(el('div', { class: 'calib' },
    el('div', { class: 'cards' }, el('div', { class: 'cards-h' }, el('h3', { text: 'Checks on the robot' }), el('span', { class: 'ph-hint', text: 'One at a time' })),
      ui.sshCard, ...ui.cards.map((c) => c.card), guidedCard),
    term));
}

function renderHead() {
  const s = Math.floor((Date.now() - t0) / 1000);
  const t = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  ui.state.textContent = running ? `Running · ${t}` : result ? result.text : '';
}

function render() {
  if (!ui.cards) return;
  ui.sshCard.hidden = !!state.ssh;
  for (const c of ui.cards) {
    const why = canRun(c.r);
    const isRunning = running === c.r.id || running === c.r.alt?.id;
    c.btn.disabled = !!why;
    if (c.alt) c.alt.disabled = !!why;
    c.why.textContent = why && !isRunning ? why : '';
    c.card.classList.toggle('running', isRunning);
  }
  const term = ui.lamp.closest('.term');
  term.dataset.state = running ? 'run' : result ? result.kind : 'idle';
  ui.stopBtn.hidden = !running;
  ui.clearBtn.disabled = !!running;
  renderHead();
}

registerTab('calibrate', {
  mount(panel) {
    build(panel);
    on('ssh', render);
    on('conn', render);
    on('status', () => render());
    render();
  },
  show() { render(); },
  hide() { /* a running check keeps streaming while you look at another tab (camera latency needs Drive) */ },
});
