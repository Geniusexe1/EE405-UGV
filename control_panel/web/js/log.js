// Log tab: every line the robot reported this session, in plain English, coloured by source, with per-source
// filters. The raw ROS text is on hover (title) and inline with "Show raw text". History stays in memory (app.js).
import { el, on, registerTab, state } from './app.js';

// source name -> group. Order matters: first match wins.
const GROUPS = [
  { id: 'planner', name: 'Planner', test: /planner|ollama|llm/i },
  { id: 'vision', name: 'Vision', test: /vlm|vision|yolo|detector|camera/i },
  { id: 'skills', name: 'Skills', test: /skill/i },
  { id: 'speech', name: 'Speech', test: /says|said|tts|asr|whisper|speech|heard/i },
  { id: 'mission', name: 'Mission', test: /mission|world/i },
  { id: 'nav', name: 'Navigation', test: /nav|amcl|controller|bt_|planner_server|lidar|map/i },
  { id: 'panel', name: 'Panel', test: /panel|bridge/i },
  { id: 'other', name: 'Other', test: /.*/ },
];
export function groupOf(src) { return GROUPS.find((g) => g.test.test(src || '')) || GROUPS[GROUPS.length - 1]; }

const ui = {};
let shown = false, follow = true;
const hidden = new Set();
const counts = {};
const LEVELS = { info: 'Info', warn: 'Warning', error: 'Error' };

function fmtTime(t) {
  const d = new Date((Number(t) || Date.now() / 1000) * 1000);
  return d.toLocaleTimeString([], { hour12: false });
}

function row(ln) {
  const g = groupOf(ln.from);
  const level = LEVELS[ln.level] ? ln.level : 'info';
  const raw = String(ln.text || '');
  const human = String(ln.human || raw);
  return el('li', { class: `ln g-${g.id} lv-${level}`, title: raw !== human ? raw : null, 'data-g': g.id },
    el('time', { text: fmtTime(ln.t) }),
    el('span', { class: 'src', text: g.name, title: ln.from || '' }),
    el('span', { class: 'msg' }, el('span', { class: 'h', text: human }),
      raw !== human ? el('code', { class: 'raw', text: (ln.from ? ln.from + ': ' : '') + raw }) : null));
}

function build(panel) {
  ui.filters = el('div', { class: 'filters', role: 'group', 'aria-label': 'Show sources' });
  ui.raw = el('input', { type: 'checkbox', id: 'log-raw' });
  ui.raw.addEventListener('change', () => ui.list.classList.toggle('show-raw', ui.raw.checked));
  ui.warn = el('input', { type: 'checkbox', id: 'log-warn' });
  ui.warn.addEventListener('change', () => ui.list.classList.toggle('only-warn', ui.warn.checked));
  ui.count = el('span', { class: 'log-count' });
  ui.jump = el('button', { type: 'button', class: 'btn small jump', hidden: true, onclick: () => { follow = true; scrollEnd(); } }, 'Jump to newest');
  ui.list = el('ol', { class: 'loglist', 'aria-live': 'off' });
  ui.scroll = el('div', { class: 'logscroll', tabindex: '0', 'aria-label': 'Robot log' }, ui.list);
  ui.scroll.addEventListener('scroll', () => {
    const atEnd = ui.scroll.scrollHeight - ui.scroll.scrollTop - ui.scroll.clientHeight < 40;
    follow = atEnd;
    ui.jump.hidden = atEnd;
  });
  panel.append(el('div', { class: 'logtab' },
    el('div', { class: 'logbar' },
      el('h2', { text: 'What the robot reported' }),
      ui.filters,
      el('label', { class: 'tog' }, ui.warn, el('span', { text: 'Warnings only' })),
      el('label', { class: 'tog' }, ui.raw, el('span', { text: 'Show raw text' })),
      ui.count),
    el('div', { class: 'logbody' }, ui.scroll, ui.jump)));
  renderFilters();
}

function renderFilters() {
  ui.filters.replaceChildren(...GROUPS.filter((g) => counts[g.id] || g.id === 'mission' || g.id === 'planner').map((g) => {
    const on = !hidden.has(g.id);
    return el('button', {
      type: 'button', class: `fchip g-${g.id}`, 'aria-pressed': String(on), 'data-g': g.id,
      onclick: () => { if (on) hidden.add(g.id); else hidden.delete(g.id); ui.list.classList.toggle('hide-' + g.id, !on); renderFilters(); },
    }, el('i'), g.name, el('small', { text: String(counts[g.id] || 0) }));
  }));
}

function scrollEnd() { ui.scroll.scrollTop = ui.scroll.scrollHeight; ui.jump.hidden = true; }

function append(lines) {
  if (!ui.list || !lines.length) return;
  const frag = document.createDocumentFragment();
  let newGroup = false;
  for (const ln of lines) {
    const g = groupOf(ln.from).id;
    if (!counts[g]) newGroup = true;
    counts[g] = (counts[g] || 0) + 1;
    frag.append(row(ln));
  }
  ui.list.append(frag);
  // keep the DOM light: the history stays in memory (state.logs), the page shows the newest 3000.
  // Chip counts and the line count describe exactly what is shown; the session total is named as such.
  while (ui.list.childElementCount > 3000) {
    const g = ui.list.firstElementChild.dataset.g;
    counts[g] = Math.max(0, (counts[g] || 0) - 1);
    ui.list.firstElementChild.remove();
  }
  const shownN = ui.list.childElementCount, session = state.logTotal || shownN;
  ui.count.textContent = shownN === session ? `${shownN} line${shownN === 1 ? '' : 's'}` : `${shownN} lines shown · ${session} this session`;
  if (newGroup) renderFilters();
  else for (const b of ui.filters.children) b.querySelector('small').textContent = String(counts[b.dataset.g] || 0);
  if (shown && follow) scrollEnd();
  else if (shown) ui.jump.hidden = false;
}

registerTab('log', {
  mount(panel) {
    build(panel);
    on('log', (lines) => append(lines));
    append(state.logs.slice(-3000));
  },
  show() { shown = true; if (follow) requestAnimationFrame(scrollEnd); },
  hide() { shown = false; },
});
