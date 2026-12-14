// Stats tab: live memory / CPU per part of the robot, battery, temperatures and GPU load as Chart.js charts on dark
// screens, a table of finished missions, and "Export for slides" (each chart rendered to a PNG and sent to the
// server, which writes exports/<time>/ with the PNGs, summary.md, missions.csv and stats.csv).
// Data: the server pushes a 'stats' message every 2 s (the robot's /stats). This page keeps the last 30 minutes,
// seeds itself from today's recorded stats.csv on load, and can show any recorded day (/local/session).
import { el, on, registerTab, state, store, toast } from './app.js';

const PARTS = [   // fixed order = fixed colour (validated categorical steps for a dark surface); never re-ordered
  { id: 'nav', name: 'Navigation', color: '#3987e5' },
  { id: 'yolo', name: 'Person detection', color: '#d95926' },
  { id: 'vision', name: 'Vision model', color: '#199e70' },
  { id: 'planner', name: 'Planner', color: '#c98500' },
  { id: 'ollama', name: 'Ollama', color: '#d55181' },
  { id: 'mission', name: 'Mission manager', color: '#0ca30c' },
  { id: 'speech', name: 'Speech', color: '#9085e9' },
  { id: 'bridge', name: 'Panel bridge', color: '#e66767' },
  { id: 'other_ros', name: 'Other ROS', color: '#8b8798' },       // the 9th series is grey, never a new hue
];
const TEMPS = [{ id: 'cpu', name: 'CPU', color: '#3987e5' }, { id: 'gpu', name: 'GPU', color: '#d95926' }, { id: 'soc', name: 'SoC', color: '#199e70' }];
const SURFACE = '#15131c', INK = '#f3f0fa', MUTED = '#9690a8', GRID = 'rgba(255,255,255,.08)', ACCENT = '#47d7e5';
const KEEP_S = 30 * 60;
const RANGES = [{ min: 5, label: '5 min' }, { min: 15, label: '15 min' }, { min: 30, label: '30 min' }];

const ui = {}, charts = {};
let history = [];            // live samples, oldest first: {t (laptop s), cpu, ramUsed, ramTotal, gpu, temps, batt, mods:{id:{cpu,ram,procs}}}
let session = null;          // a loaded recorded day: {date, samples, missions} or null (= live)
let missions = [];           // finished missions of today (live view)
let rangeMin = 15, shown = false, dirty = true, lastDraw = 0, exporting = false;

const finite = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const fmt = (v, d = 0, unit = '') => (v == null ? '–' : v.toFixed(d) + unit);
const hhmm = (t, s = false) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', ...(s ? { second: '2-digit' } : {}), hour12: false });

// ---------------------------------------------------------------------------------------------------------------
// data
function sampleFrom(msg, t) {
  const mods = {};
  for (const p of PARTS) {
    const m = msg.modules?.[p.id];
    mods[p.id] = { cpu: finite(m?.cpu), ram: finite(m?.ram_mb), procs: finite(m?.procs) };
  }
  return { t, cpu: finite(msg.cpu_total), ramUsed: finite(msg.ram_used_mb), ramTotal: finite(msg.ram_total_mb), gpu: finite(msg.gpu),
    temps: { cpu: finite(msg.temps?.cpu), gpu: finite(msg.temps?.gpu), soc: finite(msg.temps?.soc) }, batt: finite(msg.battery_v), mods };
}

function sampleFromRow(cols, row) {          // a /local/session row (columns + values)
  const g = (name) => finite(row[cols.indexOf(name)]);
  const mods = {};
  for (const p of PARTS) mods[p.id] = { cpu: g(p.id + '_cpu'), ram: g(p.id + '_ram_mb'), procs: g(p.id + '_procs') };
  return { t: g('t'), cpu: g('cpu_total'), ramUsed: g('ram_used_mb'), ramTotal: g('ram_total_mb'), gpu: g('gpu'),
    temps: { cpu: g('temp_cpu'), gpu: g('temp_gpu'), soc: g('temp_soc') }, batt: g('battery_v'), mods };
}

function onStats(msg) {
  const t = Date.now() / 1000;
  history.push(sampleFrom(msg, t));
  while (history.length && history[0].t < t - KEEP_S) history.shift();
  dirty = true;
  if (shown) { renderParts(); draw(); }
}

async function fetchSession(date, minutes) {
  const q = new URLSearchParams({ minutes: String(minutes) });
  if (date) q.set('date', date);
  const r = await fetch('/local/session?' + q, { cache: 'no-store' });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  const d = await r.json();
  return { date: d.date, dates: d.dates || [], samples: d.rows.map((row) => sampleFromRow(d.columns, row)).filter((s) => s.t), missions: d.missions || [] };
}

async function seed() {                      // after a page reload the charts are not empty: use today's recorded rows
  try {
    const d = await fetchSession(null, 30);
    const first = history.length ? history[0].t : Infinity;
    history = [...d.samples.filter((s) => s.t < first), ...history];
    missions = d.missions;
    fillDates(d.dates);
    dirty = true;
    renderAll();
  } catch { /* offline: the charts fill as samples arrive */ }
}

async function refreshMissions() {
  if (session) return;
  try { missions = (await fetchSession(null, 0.01)).missions; renderMissions(); } catch { /* ignore */ }
}

async function loadSession(date) {
  ui.load.disabled = true;
  try {
    const d = await fetchSession(date, 24 * 60);
    if (!d.samples.length) { toast('err', `No stats were recorded on ${d.date}.`); return; }
    session = { date: d.date, samples: d.samples, missions: d.missions };
    toast('ok', `Showing ${d.date}: ${d.samples.length} samples`);
  } catch (e) {
    toast('err', 'Could not load that day: ' + e.message);
  } finally { ui.load.disabled = false; }
  dirty = true;
  renderAll();
}

function live() { session = null; dirty = true; renderAll(); }

function fillDates(dates) {
  const cur = ui.dates.value;
  ui.dates.replaceChildren(el('option', { value: '', text: 'Recorded day…' }), ...[...dates].reverse().map((d) => el('option', { value: d, text: d })));
  ui.dates.value = dates.includes(cur) ? cur : '';
}

const samples = () => (session ? session.samples : history);
function window_() {                         // x range of the charts
  if (session) { const s = session.samples; return [s[0].t, s[s.length - 1].t]; }
  const now = Date.now() / 1000;
  return [now - rangeMin * 60, now];
}
function visible() {
  const [a, b] = window_();
  return samples().filter((s) => s.t >= a && s.t <= b + 1);
}

// ---------------------------------------------------------------------------------------------------------------
// charts
const bezel = {            // paints the screen colour behind the plot, so an exported PNG is a complete dark panel
  id: 'bezel',
  beforeDraw(chart) {
    const { ctx, width, height } = chart;
    ctx.save(); ctx.globalCompositeOperation = 'destination-over'; ctx.fillStyle = SURFACE; ctx.fillRect(0, 0, width, height); ctx.restore();
  },
};

function baseOptions(title, yTitle, extra = {}) {
  const font = { family: "Archivo, 'Segoe UI', sans-serif", size: 12 };
  return {
    responsive: true, maintainAspectRatio: false, animation: false, parsing: false, normalized: true, spanGaps: true,
    layout: { padding: { top: 2, right: 6, bottom: 0, left: 2 } },
    interaction: { mode: 'index', intersect: false, axis: 'x' },
    elements: { point: { radius: 0, hoverRadius: 4, hitRadius: 12, hoverBorderWidth: 2, hoverBorderColor: SURFACE }, line: { borderWidth: 2, tension: 0.15 } },
    scales: {
      x: { type: 'linear', ticks: { color: MUTED, font, maxTicksLimit: 7, maxRotation: 0, callback: (v) => hhmm(v) }, grid: { color: GRID }, border: { color: GRID } },
      y: { beginAtZero: true, ticks: { color: MUTED, font, maxTicksLimit: 6 }, grid: { color: GRID }, border: { display: false },
        title: { display: !!yTitle, text: yTitle, color: MUTED, font } },
    },
    plugins: {
      title: { display: true, text: title, align: 'start', color: INK, font: { family: "'Chakra Petch', Archivo, sans-serif", size: 15, weight: 700 }, padding: { top: 2, bottom: 0 } },
      subtitle: { display: true, text: '', align: 'start', color: MUTED, font, padding: { bottom: 6 } },
      legend: { position: 'bottom', align: 'start', labels: { color: '#c9c4d8', boxWidth: 10, boxHeight: 10, usePointStyle: true, pointStyle: 'rectRounded', font, padding: 12 } },
      tooltip: {
        backgroundColor: '#2b2836', titleColor: INK, bodyColor: '#d6d1e4', borderColor: 'rgba(255,255,255,.14)', borderWidth: 1, padding: 10, boxPadding: 4,
        titleFont: { ...font, weight: 700 }, bodyFont: font, itemSort: (a, b) => b.parsed.y - a.parsed.y,
        callbacks: { title: (items) => (items.length ? hhmm(items[0].parsed.x, true) : ''), ...(extra.tooltip || {}) },
      },
    },
    ...(extra.top || {}),
  };
}

function mkChart(key, canvas, config) {
  config.plugins = [bezel];
  charts[key] = new Chart(canvas, config);
}

function build(panel) {
  Chart.defaults.font.family = "Archivo, 'Segoe UI', sans-serif";
  const canvases = {};
  const cell = (key, cls, label) => {
    canvases[key] = el('canvas', { role: 'img', 'aria-label': label });
    return el('figure', { class: 'schart ' + cls }, canvases[key]);
  };

  ui.rangeBtns = RANGES.map((r) => el('button', { class: 'chip', type: 'button', 'aria-pressed': String(r.min === rangeMin), text: r.label,
    onclick: () => { rangeMin = r.min; if (session) live(); else { dirty = true; renderAll(); } } }));
  ui.dates = el('select', { class: 'sel', 'aria-label': 'Recorded day', onchange: () => { ui.load.disabled = !ui.dates.value; } });
  ui.load = el('button', { class: 'btn small', type: 'button', text: 'Show', disabled: true, onclick: () => ui.dates.value && loadSession(ui.dates.value) });
  ui.back = el('button', { class: 'btn small', type: 'button', text: 'Back to live', hidden: true, onclick: live });
  ui.status = el('span', { class: 'sx-status' });
  ui.export = el('button', { class: 'btn primary', type: 'button', onclick: exportSlides }, el('i', { class: 'dl' }), el('span', { text: 'Export for slides' }));
  const bar = el('div', { class: 'sx-bar' },
    el('div', { class: 'chips', role: 'group', 'aria-label': 'Time range' }, ...ui.rangeBtns),
    el('div', { class: 'sx-sess' }, ui.dates, ui.load, ui.back),
    ui.status, ui.export);

  ui.tiles = el('div', { class: 'tiles' });
  ui.mbody = el('tbody');
  ui.mempty = el('p', { class: 'rempty', text: 'No finished missions yet. They appear here when a run ends.' });
  const missionPanel = el('section', { class: 'panel mpanel' },
    el('div', { class: 'ph' }, el('h3', { text: 'Missions' }), el('span', { class: 'ph-hint', id: 'm-hint' })),
    ui.tiles,
    el('div', { class: 'mscroll' }, el('table', { class: 'mtable' },
      el('thead', {}, el('tr', {}, ...['Time', 'Command', 'Result', 'Plan', 'Total', 'Retries'].map((h, i) => el('th', { text: h, class: i > 2 ? 'num' : '' })))),
      ui.mbody), ui.mempty));

  ui.pbody = el('tbody');
  const folded = store('statsParts') ?? window.innerHeight < 860;     // a short screen starts with the numbers folded away
  const partsPanel = el('section', { class: 'panel ppanel' + (folded ? ' folded' : '') },
    el('div', { class: 'ph' }, el('h3', { text: 'Parts now' }), el('span', { class: 'ph-hint', text: 'latest sample' }),
      el('button', { class: 'linkbtn', type: 'button', text: folded ? 'Show' : 'Hide', onclick: (e) => {
        const f = partsPanel.classList.toggle('folded'); e.currentTarget.textContent = f ? 'Show' : 'Hide'; store('statsParts', f); } })),
    el('table', { class: 'ptable' },
      el('thead', {}, el('tr', {}, el('th', { text: 'Part' }), el('th', { class: 'num', text: 'CPU %' }), el('th', { class: 'num', text: 'Memory MB' }), el('th', { class: 'num', text: 'Procs' }))),
      ui.pbody));

  ui.charts = el('div', { class: 'scharts' },
    cell('ram', 'c-ram', 'Memory by part, stacked area'), cell('cpu', 'c-cpu', 'CPU by part, lines'),
    cell('batt', 'c-batt', 'Battery voltage'), cell('temp', 'c-temp', 'Temperatures'), cell('gpu', 'c-gpu', 'GPU load'));
  ui.empty = el('div', { class: 'sx-empty', hidden: true }, el('b', { text: 'Waiting for the robot' }), el('span', { text: 'The charts fill in as the robot reports its load, every 2 seconds. Connect to the robot first if the top bar says it is offline.' }));
  panel.append(el('div', { class: 'stats' }, bar,
    el('div', { class: 'sx-main' }, el('div', { class: 'sx-left' }, ui.charts, ui.empty), el('div', { class: 'sx-right' }, missionPanel, partsPanel))));

  // the charts (canvases must be in the page first)
  const ramTip = { label: (c) => ` ${c.dataset.label}: ${Math.round(c.parsed.y)} MB`, footer: (items) => `Total ${Math.round(items.reduce((a, c) => a + c.parsed.y, 0))} MB` };
  mkChart('ram', canvases.ram, { type: 'line',
    data: { datasets: PARTS.map((p, i) => ({ label: p.name, data: [], borderColor: SURFACE, borderWidth: 1.5, backgroundColor: p.color + 'e6', fill: i === 0 ? 'origin' : '-1', pointHoverBackgroundColor: p.color })) },
    options: baseOptions('Memory by part', 'MB', { tooltip: ramTip, top: {} }) });
  charts.ram.options.scales.y.stacked = true;
  charts.ram.options.elements.line.tension = 0;
  const cpuTip = { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(1)} %` };
  mkChart('cpu', canvases.cpu, { type: 'line',
    data: { datasets: PARTS.map((p) => ({ label: p.name, data: [], borderColor: p.color, backgroundColor: p.color, pointHoverBackgroundColor: p.color })) },
    options: baseOptions('CPU by part', '% of one core', { tooltip: cpuTip }) });
  mkChart('batt', canvases.batt, { type: 'line',
    data: { datasets: [
      { label: 'Battery', data: [], borderColor: ACCENT, backgroundColor: ACCENT, pointHoverBackgroundColor: ACCENT },
      { label: 'Low level (10.5 V)', data: [], borderColor: '#e66767', borderDash: [5, 4], borderWidth: 1.5, pointHoverRadius: 0, pointHitRadius: 0 }] },
    options: baseOptions('Battery', 'volts', { tooltip: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(2)} V`, filter: undefined } }) });
  charts.batt.options.scales.y.beginAtZero = false;
  charts.batt.options.scales.y.suggestedMin = 10; charts.batt.options.scales.y.suggestedMax = 12.8;
  charts.batt.options.plugins.tooltip.filter = (i) => i.datasetIndex === 0;
  mkChart('temp', canvases.temp, { type: 'line',
    data: { datasets: TEMPS.map((p) => ({ label: p.name, data: [], borderColor: p.color, backgroundColor: p.color, pointHoverBackgroundColor: p.color })) },
    options: baseOptions('Temperatures', '°C', { tooltip: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(1)} °C` } }) });
  charts.temp.options.scales.y.beginAtZero = false;
  charts.temp.options.scales.y.suggestedMin = 30;
  mkChart('gpu', canvases.gpu, { type: 'line',
    data: { datasets: [{ label: 'GPU load', data: [], borderColor: ACCENT, backgroundColor: ACCENT, pointHoverBackgroundColor: ACCENT }] },
    options: baseOptions('GPU load', '%', { tooltip: { label: (c) => ` GPU load: ${c.parsed.y.toFixed(0)} %` } }) });
  charts.gpu.options.scales.y.suggestedMax = 100;
  charts.gpu.options.plugins.legend.display = false;       // one series: the title names it
}

// ---------------------------------------------------------------------------------------------------------------
// drawing
function draw(force = false) {
  const now = performance.now();
  if (!shown || (!force && !dirty) || (!force && now - lastDraw < 700)) return;
  lastDraw = now; dirty = false;
  const rows = visible();
  const [a, b] = window_();
  const pts = (fn) => rows.map((s) => ({ x: s.t, y: fn(s) })).filter((p) => p.y != null);
  PARTS.forEach((p, i) => {
    charts.ram.data.datasets[i].data = rows.map((s) => ({ x: s.t, y: s.mods[p.id].ram ?? 0 }));
    charts.cpu.data.datasets[i].data = pts((s) => s.mods[p.id].cpu);
  });
  TEMPS.forEach((p, i) => { charts.temp.data.datasets[i].data = pts((s) => s.temps[p.id]); });
  charts.batt.data.datasets[0].data = pts((s) => s.batt);
  charts.batt.data.datasets[1].data = [{ x: a, y: 10.5 }, { x: b, y: 10.5 }];
  charts.gpu.data.datasets[0].data = pts((s) => s.gpu);
  const last = rows[rows.length - 1];
  const sub = (k, text) => { charts[k].options.plugins.subtitle.text = text; };
  sub('ram', last ? `Now ${fmt(last.ramUsed, 0)} of ${fmt(last.ramTotal, 0)} MB used on the robot` : 'No data yet');
  const busiest = last && PARTS.map((p) => [p, last.mods[p.id].cpu ?? 0]).sort((x, y) => y[1] - x[1])[0];
  sub('cpu', last ? `Whole robot ${fmt(last.cpu, 0)} %${busiest && busiest[1] > 0 ? ` · busiest: ${busiest[0].name} ${busiest[1].toFixed(0)} %` : ''}` : 'No data yet');
  sub('batt', last?.batt != null ? `Now ${last.batt.toFixed(2)} V` : 'No data yet');
  sub('temp', last ? `Now CPU ${fmt(last.temps.cpu, 0)}, GPU ${fmt(last.temps.gpu, 0)}, SoC ${fmt(last.temps.soc, 0)} °C` : 'No data yet');
  sub('gpu', last?.gpu != null ? `Now ${last.gpu.toFixed(0)} %` : 'No data yet');
  for (const c of Object.values(charts)) {
    c.options.scales.x.min = a; c.options.scales.x.max = b;
    c.update('none');
  }
  ui.empty.hidden = rows.length > 0;
}

function renderParts() {
  const last = samples()[samples().length - 1];
  ui.pbody.replaceChildren(...PARTS.map((p) => {
    const m = last?.mods[p.id];
    return el('tr', {}, el('td', {}, el('i', { class: 'swatch', style: `background:${p.color}` }), p.name),
      el('td', { class: 'num', text: fmt(m?.cpu, 1) }), el('td', { class: 'num', text: fmt(m?.ram, 0) }), el('td', { class: 'num', text: fmt(m?.procs, 0) }));
  }));
}

const RESULT = { DONE: ['ok', 'Done'], FAILED: ['bad', 'Failed'], CANCELLED: ['warn', 'Cancelled'] };
function renderMissions() {
  const list = session ? session.missions : missions;
  const n = list.length;
  const done = list.filter((m) => m.result === 'DONE').length;
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const tile = (k, v, u = '') => el('div', { class: 'tile' }, el('span', { text: k }), el('b', {}, v, u ? el('small', { text: u }) : null));
  ui.tiles.replaceChildren(
    tile('Missions', String(n)), tile('Success', n ? Math.round((100 * done) / n) + '%' : '–'),
    tile('Avg plan', fmt(mean(list.map((m) => m.plan_s)), 1), n ? ' s' : ''), tile('Avg time', fmt(mean(list.map((m) => m.ended - m.started)), 0), n ? ' s' : ''));
  document.getElementById('m-hint').textContent = session ? session.date : 'today';
  ui.mempty.hidden = n > 0;
  ui.mbody.replaceChildren(...[...list].reverse().flatMap((m) => {
    const [kind, word] = RESULT[m.result] || ['warn', m.result || '?'];
    const open = ui.mbody.dataset.open === String(m.started);
    const row = el('tr', { class: 'mrow', tabindex: '0', 'aria-expanded': String(open), title: 'Show the steps',
      onclick: () => { ui.mbody.dataset.open = open ? '' : String(m.started); renderMissions(); },
      onkeydown: (e) => { if (e.key === 'Enter') e.currentTarget.click(); } },
    el('td', { text: hhmm(m.started) }), el('td', { class: 'mcmd', text: m.command || '(no command)' }),
    el('td', {}, el('span', { class: 'res ' + kind, text: word })),
    el('td', { class: 'num', text: fmt(m.plan_s, 1, ' s') }), el('td', { class: 'num', text: fmt(m.ended - m.started, 0, ' s') }), el('td', { class: 'num', text: String(m.retries ?? 0) }));
    if (!open) return [row];
    const steps = (m.steps || []).map((s) => el('li', { class: s.ok ? '' : 'bad' }, el('span', { text: s.title }), el('b', { text: fmt(s.seconds, 1, ' s') })));
    return [row, el('tr', { class: 'msteps' }, el('td', { colspan: '6' }, steps.length ? el('ol', {}, ...steps) : el('em', { text: 'No step timings were recorded.' })))];
  }));
}

function renderBar() {
  ui.rangeBtns.forEach((b, i) => { b.setAttribute('aria-pressed', String(!session && RANGES[i].min === rangeMin)); b.disabled = !!session; });
  ui.back.hidden = !session;
  const n = samples().length;
  ui.status.textContent = session ? `Recorded day ${session.date} · ${n} samples` : (n ? `Live · ${n} samples in the last ${Math.min(30, Math.max(1, Math.round((Date.now() / 1000 - history[0].t) / 60)))} min` : 'Live · waiting for data');
  ui.status.dataset.mode = session ? 'session' : 'live';
}

function renderAll() { renderBar(); renderParts(); renderMissions(); draw(true); }

// ---------------------------------------------------------------------------------------------------------------
// export
async function renderPng(chart) {                 // 2x pixels for the slides, then back to normal
  const keep = chart.options.devicePixelRatio;
  chart.options.devicePixelRatio = 2;
  chart.resize();
  const png = chart.toBase64Image('image/png', 1);
  chart.options.devicePixelRatio = keep;
  chart.resize();
  return png;
}

async function exportSlides() {
  if (exporting) return;
  const rows = samples();
  if (!rows.length) { toast('err', 'Nothing to export yet: wait for the first samples.'); return; }
  exporting = true;
  ui.export.disabled = true;
  try {
    draw(true);
    const pics = {};
    for (const [key, name] of [['ram', 'memory_by_part'], ['cpu', 'cpu_by_part'], ['batt', 'battery'], ['temp', 'temperatures'], ['gpu', 'gpu_load']]) pics[name] = await renderPng(charts[key]);
    const body = { charts: pics };
    if (session) body.date = session.date; else body.since = Math.floor(window_()[0]);
    const res = await fetch('/local/export', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const data = await res.json().catch(() => null);
    if (!res.ok) throw new Error(data?.error || 'HTTP ' + res.status);
    toast('ok', `Exported ${data.files.length} files to ${data.folder.split(/[\\/]/).slice(-2).join('\\')}. The folder is open.`);
  } catch (e) {
    toast('err', 'Export failed: ' + (e.message || e));
  } finally {
    exporting = false; ui.export.disabled = false;
    dirty = true; draw(true);
  }
}

// ---------------------------------------------------------------------------------------------------------------
registerTab('stats', {
  mount(panel) {
    if (typeof Chart === 'undefined') { panel.append(el('div', { class: 'sx-empty' }, el('b', { text: 'Charts could not load' }), el('span', { text: 'web/vendor/chart.umd.min.js is missing.' }))); return; }
    build(panel);
    on('stats', onStats);
    on('mission-end', () => setTimeout(refreshMissions, 1500));
    on('presentation', () => { dirty = true; setTimeout(() => draw(true), 50); });
    if (state.stats) onStats(state.stats);
    seed();
    setInterval(() => { if (shown && !session) { dirty = true; renderBar(); draw(); } }, 5000);   // slide the time window
    renderAll();
  },
  show() { shown = true; if (ui.charts) { renderAll(); refreshMissions(); requestAnimationFrame(() => Object.values(charts).forEach((c) => c.resize())); } },
  hide() { shown = false; },
});
