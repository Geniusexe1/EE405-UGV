// Robot speech and push-to-talk.
// * Header button: mute / unmute the robot's voice on this laptop (the server plays it; this only flips a switch).
// * Push-to-talk: while Space (or the mic button on the Mission tab) is held, the microphone is recorded here
//   (getUserMedia works on localhost), encoded as a 16-bit mono WAV and sent to /local/talk. The server forwards it
//   to the robot's speech recogniser and toasts what was heard.
import { emit, on, state, toast } from './app.js';

const MIN_S = 0.4, MAX_S = 30, RATE = 16000;
let btn = null, enabled = true, broken = null;
let stream = null, starting = false, releaseTimer = null, rec = null, wantTalk = false, busy = false, speakTimer = null;

// ---------------------------------------------------------------------------------------------------------------
// mute button
function renderBtn() {
  if (!btn) return;
  btn.setAttribute('aria-pressed', String(enabled));
  btn.dataset.state = broken ? 'broken' : enabled ? 'on' : 'off';
  btn.querySelector('b').textContent = broken ? 'No sound' : enabled ? 'Voice on' : 'Voice off';
  btn.title = broken ? `The robot's voice cannot play on this laptop: ${broken}`
    : enabled ? 'The robot’s voice plays on this laptop. Click to mute.' : 'The robot’s voice is muted here. Click to turn it on.';
}

async function loadState() {
  try {
    const c = await (await fetch('/local/speech', { cache: 'no-store' })).json();
    enabled = !!c.enabled; broken = c.broken || null; renderBtn();
  } catch { /* server down */ }
}

async function toggle() {
  const want = !enabled;
  try {
    const r = await fetch('/local/speech', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: want }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status);
    enabled = d.enabled; broken = d.broken || null; renderBtn();
    toast('ok', enabled ? 'Robot voice on.' : 'Robot voice muted on this laptop.');
  } catch (e) { toast('err', 'Could not change the voice setting: ' + e.message); }
}

// ---------------------------------------------------------------------------------------------------------------
// push-to-talk
function wav(chunks, rate) {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + n * 2, true); str(8, 'WAVE'); str(12, 'fmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (let i = 0; i < c.length; i++, o += 2) v.setInt16(o, Math.max(-1, Math.min(1, c[i])) * 0x7fff, true);
  return new Blob([buf], { type: 'audio/wav' });
}

async function getStream() {
  clearTimeout(releaseTimer);
  if (!stream || stream.getTracks().every((t) => t.readyState === 'ended')) {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true } });
  }
  return stream;
}
function releaseLater() {                       // keep the mic warm for a few seconds so a second press starts instantly
  clearTimeout(releaseTimer);
  releaseTimer = setTimeout(() => { stream?.getTracks().forEach((t) => t.stop()); stream = null; }, 15000);
}

async function startRec() {
  if (rec || busy || starting) return;
  if (!navigator.mediaDevices?.getUserMedia) { toast('err', 'This browser cannot record from the microphone here.'); return; }
  if (state.conn !== 'connected') { toast('err', 'The robot is not connected, so there is nobody to listen.'); return; }
  let s;
  starting = true;
  try { s = await getStream(); } catch (e) {
    starting = false;
    toast('err', e.name === 'NotAllowedError' ? 'Microphone blocked. Allow it in the address bar, then hold Space again.' : 'No microphone found.');
    return;
  }
  starting = false;
  if (!wantTalk) { releaseLater(); return; }    // let go while the permission or the device was still opening
  let ctx;
  try { ctx = new AudioContext({ sampleRate: RATE }); } catch { ctx = new AudioContext(); }
  const src = ctx.createMediaStreamSource(s);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  let n = 0;
  proc.onaudioprocess = (e) => {
    const d = new Float32Array(e.inputBuffer.getChannelData(0));
    chunks.push(d); n += d.length;
    if (n / ctx.sampleRate > MAX_S) emit('talk', false);
  };
  src.connect(proc);
  proc.connect(ctx.destination);                 // a processor only runs while connected; it outputs silence
  rec = { ctx, src, proc, chunks, rate: ctx.sampleRate, t0: performance.now() };
}

async function stopRec() {
  const r = rec;
  if (!r) return;
  rec = null;
  r.src.disconnect(); r.proc.disconnect(); r.proc.onaudioprocess = null;
  r.ctx.close();
  releaseLater();
  const secs = r.chunks.reduce((a, c) => a + c.length, 0) / r.rate;
  if (secs < MIN_S) { toast('err', 'Too short. Hold Space (or the mic button) while you speak.'); return; }
  busy = true;
  try {
    const res = await fetch('/local/talk', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: wav(r.chunks, r.rate) });
    if (!res.ok && res.status !== 502) {       // the server toasts what the robot said (or why it could not); other failures are ours
      const d = await res.json().catch(() => null);
      toast('err', 'Speech: ' + (d?.error || 'HTTP ' + res.status));
    }
  } catch { toast('err', 'Speech: the panel server did not answer.'); }
  busy = false;
}

// ---------------------------------------------------------------------------------------------------------------
function init() {
  btn = document.getElementById('speech');
  btn?.addEventListener('click', toggle);
  renderBtn();
  loadState();
  on('conn', (m) => { if (m.state === 'connected') loadState(); });
  on('speech_state', (m) => { enabled = !!m.enabled; broken = m.broken || null; renderBtn(); });
  on('speech', () => {                          // a sentence is playing: the speaker lights up for a few seconds
    document.body.classList.add('speaking');
    clearTimeout(speakTimer);
    speakTimer = setTimeout(() => document.body.classList.remove('speaking'), 4000);
  });
  on('talk', (down) => {
    wantTalk = down;
    if (down) startRec(); else stopRec();
  });
  addEventListener('pagehide', () => { stream?.getTracks().forEach((t) => t.stop()); });
}
init();
