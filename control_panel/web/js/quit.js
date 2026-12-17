// "Quit panel" (top bar): closes the panel server on this laptop. Nothing is sent to the robot, so a running mission
// or recording keeps going. Two steps: the button opens a small inline confirm, the confirm button quits.
import { el, on, showClosed } from './app.js';

const ui = {};
let open = false, busy = false;

function toggle(want) {
  open = !!want;
  ui.box.hidden = !open;
  ui.btn.setAttribute('aria-expanded', String(open));
  if (open) requestAnimationFrame(() => ui.no.focus());
}

async function quit() {
  if (busy) return;
  busy = true;
  ui.go.disabled = true;
  ui.go.textContent = 'Closing…';
  try {
    const r = await fetch('/local/quit', { method: 'POST', cache: 'no-store' });
    if (!r.ok) throw new Error('status ' + r.status);
    showClosed();
  } catch {
    busy = false;
    ui.go.disabled = false;
    ui.go.textContent = 'Close the panel';
    ui.err.hidden = false;
    ui.err.textContent = 'The panel did not answer. It may already be closed.';
  }
}

function build() {
  ui.btn = document.getElementById('quit');
  ui.err = el('div', { class: 'cx-err', role: 'alert', hidden: true });
  ui.no = el('button', { class: 'btn', type: 'button', text: 'Cancel', onclick: () => { toggle(false); ui.btn.focus(); } });
  ui.go = el('button', { class: 'btn danger', type: 'button', text: 'Close the panel', onclick: quit });
  ui.box = el('div', { class: 'cx quit-box', role: 'alertdialog', 'aria-modal': 'false', 'aria-label': 'Close the panel', hidden: true },
    el('p', { class: 'cx-confirm-t', text: 'Close the panel on this laptop? The robot keeps running.' }),
    el('p', { class: 'cx-note', text: 'A running mission or recording is not touched. To use the panel again, double-click Robot Panel.' }),
    ui.err,
    el('div', { class: 'cx-row', style: 'gap:8px' }, ui.no, ui.go));
  document.body.append(ui.box);
  ui.btn.addEventListener('click', () => toggle(!open));
  document.addEventListener('pointerdown', (e) => {
    if (open && !ui.box.contains(e.target) && !ui.btn.contains(e.target)) toggle(false);
  });
}

build();
on('escape', () => { if (open) toggle(false); });
