// Pure helpers of the Arena tab (no DOM), so they can be tested on their own.

const NAMES = { h: 'home', 1: 'zone_1', 2: 'zone_2', 3: 'zone_3' };

/** Which step of "map the arena" the user is on: 1 stop navigation ... 5 back to navigation, 6 = all done. */
export function mapStep({ nav, slam, saved, finished }) {
  if (finished && nav && !slam) return { step: 6 };
  if (slam) return { step: saved ? 5 : 3 };
  if (nav) return { step: saved ? 5 : 1 };
  return { step: saved ? 5 : 2 };
}

export function keyLabel(key) {
  if (key === 'h') return 'Home';
  if (key === 'w') return 'Wall reading';
  if (/^[123]r$/.test(key)) return `Zone ${key[0]} (rotated desk)`;
  return `Zone ${key}`;
}

/** The pose saved for a recorder key in a status.zones object (alt = rotated desk), or null. */
export function zoneOf(zones, key) {
  if (!zones || key === 'w') return null;
  const z = zones[NAMES[key[0]]];
  if (!z) return null;
  const p = key.endsWith('r') ? z.alt : z;
  return p && Number.isFinite(p.x) ? { x: p.x, y: p.y, yaw: p.yaw } : null;
}

const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
const deg = (v) => `${Math.round((v * 180) / Math.PI)}°`;
const txt = (p) => `x ${f2(p.x)} m, y ${f2(p.y)} m, turn ${deg(p.yaw)}`;

/** "x 0.25 → 0.31 m, ..." for the saved-values list. */
export function fmtChange(before, after, key) {
  if (key === 'w' || !after) return key === 'w' ? 'wall distance saved for every zone' : '';
  if (!before) return `new: ${txt(after)}`;
  if (before.x === after.x && before.y === after.y && before.yaw === after.yaw) return `same as before (${txt(after)})`;
  return `x ${f2(before.x)} → ${f2(after.x)} m, y ${f2(before.y)} → ${f2(after.y)} m, turn ${deg(before.yaw)} → ${deg(after.yaw)}`;
}

export function backupNote(backup) {
  const b = (backup || []).filter(Boolean);
  return b.length ? `. The old map is backed up as ${b.join(' and ')}.` : '.';
}
