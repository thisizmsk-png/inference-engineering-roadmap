#!/usr/bin/env node
// Study work-log tracker. Node standard library only, works offline.
//
//   node tools/log.mjs            log today's study (asks questions; first run sets you up)
//   node tools/log.mjs status     streak, never-miss-twice, next day
//   node tools/log.mjs undo       remove your last entry
//   node tools/log.mjs regen      rebuild your PROGRESS.md and heatmap.svg
//   node tools/log.mjs buddies    rebuild logs/README.md comparing every learner
//   node tools/log.mjs import F   merge a log.jsonl downloaded from the learner app
//   node tools/log.mjs help       all flags
//
// Data lives in logs/<handle>/ (profile.json + log.jsonl); the format is logs/schema.json.
// Each learner only ever writes inside their own folder, so forks and shared forks never
// conflict on logs.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { execFileSync } from 'node:child_process';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_ROOT = path.resolve(HERE, '..');

// ---- dates (local calendar dates as YYYY-MM-DD strings; arithmetic in UTC) ----------

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;
export function isDate(s) {
  if (typeof s !== 'string' || !DATE_RE.test(s)) return false;
  const [y, m, d] = s.split('-').map(Number);
  const t = new Date(Date.UTC(y, m - 1, d));
  return t.getUTCFullYear() === y && t.getUTCMonth() === m - 1 && t.getUTCDate() === d;
}
const toUTC = (s) => { const [y, m, d] = s.split('-').map(Number); return Date.UTC(y, m - 1, d); };
const fromUTC = (ms) => new Date(ms).toISOString().slice(0, 10);
export const addDays = (s, n) => fromUTC(toUTC(s) + n * 86400000);
export const daysBetween = (a, b) => Math.round((toUTC(b) - toUTC(a)) / 86400000); // b - a
export const weekdayMon0 = (s) => (new Date(toUTC(s)).getUTCDay() + 6) % 7; // Monday = 0
export const mondayOf = (s) => addDays(s, -weekdayMon0(s));
export function localToday() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

// ---- course data ---------------------------------------------------------------------

export function normId(v) {
  const s = String(v ?? '').trim();
  if (/^r\d+$/i.test(s)) return 'R' + parseInt(s.slice(1), 10);
  if (/^d?(ay)?-?\d+$/i.test(s)) return String(parseInt(s.replace(/\D/g, ''), 10));
  return s;
}
export const isDayId = (id) => /^(R([1-9]|10)|[1-9][0-9]?|1[0-7][0-9]|180)$/.test(id);

function parseScalar(v) {
  v = v.trim();
  if (/^\[.*\]$/.test(v)) { const i = v.slice(1, -1).trim(); return i ? i.split(',').map(parseScalar) : []; }
  if (/^".*"$/.test(v)) return v.slice(1, -1);
  if (/^-?\d+$/.test(v)) return parseInt(v, 10);
  return v;
}
export function parseFrontMatter(text) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  if (lines[0] !== '---') return { data: {}, body: text };
  const data = {};
  let i = 1;
  for (; i < lines.length && lines[i] !== '---'; i++) {
    const m = lines[i].match(/^([A-Za-z_][\w-]*):\s*(.*?)\s*$/);
    if (m) data[m[1]] = parseScalar(m[2]);
  }
  return { data, body: lines.slice(i + 1).join('\n') };
}

function walk(dir, acc = []) {
  if (!fs.existsSync(dir)) return acc;
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.name.startsWith('.')) continue;
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, acc); else if (e.name.endsWith('.md')) acc.push(p);
  }
  return acc.sort();
}

// Used when a day file does not exist yet (content still being written) or OUTLINE.md moves.
const FALLBACK_PHASES = [
  { phase: 1, from: 1, to: 28, title: 'CPU performance foundations' },
  { phase: 2, from: 29, to: 63, title: 'Linux, concurrency, PyTorch and the transformer' },
  { phase: 3, from: 64, to: 91, title: 'Inference arithmetic and quantization' },
  { phase: 4, from: 92, to: 126, title: 'GPU kernels' },
  { phase: 5, from: 127, to: 154, title: 'Serving' },
  { phase: 6, from: 155, to: 180, title: 'Scale, capstone and the SDE-2 transition' },
];
// OUTLINE.md weekly rhythm: Day 1 is a Monday; Mon-Fri 90, Sat 210, Sun 180 minutes.
const plannedMinutes = (n) => [90, 90, 90, 90, 90, 210, 180][(n - 1) % 7];

function readOutline(root) {
  const out = { phases: [], spine: {} };
  const f = path.join(root, 'OUTLINE.md');
  if (!fs.existsSync(f)) return out;
  for (const line of fs.readFileSync(f, 'utf8').split('\n')) {
    let m = line.match(/^\|\s*(\d)\s*\|\s*\d+[–-]\d+\s*\|\s*(\d+)[–-](\d+)\s*\|/);
    if (m) out.phases.push({ phase: +m[1], from: +m[2], to: +m[3] });
    m = line.match(/^\|\s*(P\d+)\s*·\s*([^|]+?)\s*\|[^|]*\|\s*([^|]+?)\s*\|/);
    if (m) {
      const cell = m[3];
      const r = cell.match(/^(\d+)\s*[–-]\s*(\d+)$/);
      const days = r ? [r[2]] : (cell.match(/\d+/g) || []);
      out.spine[m[1]] = { title: m[2], days: days.map(String) };
    }
  }
  return out;
}

/** Load the course from days/, projects/ and OUTLINE.md, filling gaps for days not written yet. */
export function loadCourse(root = DEFAULT_ROOT) {
  const byId = new Map();
  const phaseTitles = { 0: 'Ramp-up' };
  for (const file of walk(path.join(root, 'days'))) {
    const text = fs.readFileSync(file, 'utf8');
    const { data, body } = parseFrontMatter(text);
    const rel = path.relative(root, file).split(path.sep).join('/');
    if (path.basename(file) === 'README.md') {
      if (data.phase !== undefined && data.title) phaseTitles[data.phase] = data.phase === 0 ? 'Ramp-up' : data.title;
      continue;
    }
    if (data.id === undefined) continue;
    const id = normId(data.id);
    const milestones = [];
    const sec = body.match(/\n## Project milestone\n([\s\S]*?)(?=\n## |$)/);
    if (sec) {
      for (const m of sec[1].matchAll(/projects\/(P\d+)-[^)#\s]*\.md#milestone-(\d+)/g)) {
        if (!milestones.some((x) => x.project === m[1] && x.n === +m[2])) milestones.push({ project: m[1], n: +m[2] });
      }
    }
    byId.set(id, {
      id, path: rel, phase: +data.phase || 0, week: +data.week || 0, title: String(data.title || ''),
      minutes: +data.minutes || 0, minMinutes: +data.min_minutes || 0,
      project: data.project || null, tags: Array.isArray(data.tags) ? data.tags.map(String) : [], milestones,
    });
  }
  const outline = readOutline(root);
  const phases = outline.phases.length === 6 ? outline.phases : FALLBACK_PHASES;
  for (const p of FALLBACK_PHASES) if (!phaseTitles[p.phase]) phaseTitles[p.phase] = p.title;
  const items = [];
  for (let r = 1; r <= 10; r++) {
    const id = 'R' + r;
    items.push(byId.get(id) || { id, path: null, phase: 0, week: 0, title: '', minutes: 60, minMinutes: 15, project: null, tags: [], milestones: [] });
  }
  for (let n = 1; n <= 180; n++) {
    const id = String(n);
    const ph = (phases.find((p) => n >= p.from && n <= p.to) || {}).phase || 6;
    items.push(byId.get(id) || { id, path: null, phase: ph, week: Math.ceil(n / 7), title: '', minutes: plannedMinutes(n), minMinutes: 20, project: null, tags: [], milestones: [] });
  }

  // Projects and milestone due days: from day files first, OUTLINE.md's project spine as fallback.
  const projects = [];
  const projFiles = fs.existsSync(path.join(root, 'projects')) ? fs.readdirSync(path.join(root, 'projects')).filter((f) => /^P\d+-.*\.md$/.test(f)).sort() : [];
  const pids = new Set([...projFiles.map((f) => f.match(/^(P\d+)/)[1]), ...Object.keys(outline.spine)]);
  const order = new Map(items.map((it, i) => [it.id, i]));
  for (const pid of [...pids].sort((a, b) => +a.slice(1) - +b.slice(1))) {
    const file = projFiles.find((f) => f.startsWith(pid + '-'));
    let title = outline.spine[pid]?.title || '';
    let count = 0;
    if (file) {
      const t = fs.readFileSync(path.join(root, 'projects', file), 'utf8');
      title = parseFrontMatter(t).data.title || title;
      count = (t.match(/^## Milestone \d+/gm) || []).length;
    }
    const due = new Map();
    for (const it of items) for (const m of it.milestones) {
      if (m.project === pid && (!due.has(m.n) || order.get(it.id) < order.get(due.get(m.n)))) due.set(m.n, it.id);
    }
    const spineDays = outline.spine[pid]?.days || [];
    const n = Math.max(count, due.size, spineDays.length);
    const milestones = [];
    for (let k = 1; k <= n; k++) {
      // OUTLINE.md's "Milestone days" column is authoritative; day files fill in the rest.
      const day = (spineDays.length === n ? spineDays[k - 1] : null) || due.get(k) || spineDays[k - 1] || null;
      milestones.push({ n: k, day, anchor: file ? `projects/${file}#milestone-${k}` : null });
    }
    projects.push({ id: pid, title, path: file ? `projects/${file}` : null, milestones });
  }
  return { items, phaseTitles, projects };
}

export const courseItems = (course, includeRampUp = true) =>
  includeRampUp ? course.items : course.items.filter((it) => it.phase !== 0);

// ---- log entries ---------------------------------------------------------------------

export const OUTCOMES = ['full', 'mvd', 'missed'];
const RANK = { missed: 0, mvd: 1, full: 2 };

/** Returns a list of problems; empty means valid against logs/schema.json. */
export function validateEntry(e) {
  const p = [];
  if (!e || typeof e !== 'object' || Array.isArray(e)) return ['not an object'];
  if (e.v !== 1) p.push('v must be 1');
  if (!isDate(e.date)) p.push('date must be YYYY-MM-DD');
  if (!OUTCOMES.includes(e.outcome)) p.push('outcome must be full, mvd or missed');
  if (e.outcome !== 'missed' && !isDayId(String(e.day ?? ''))) p.push('day must be R1..R10 or 1..180');
  if (e.minutes !== undefined && !(Number.isInteger(e.minutes) && e.minutes >= 0 && e.minutes <= 1440)) p.push('minutes must be 0..1440');
  if (e.confidence != null && !(Number.isInteger(e.confidence) && e.confidence >= 1 && e.confidence <= 5)) p.push('confidence must be 1..5');
  if (e.selfCheck != null) {
    const s = e.selfCheck;
    if (!(Number.isInteger(s.correct) && Number.isInteger(s.total) && s.total >= 1 && s.total <= 20 && s.correct >= 0 && s.correct <= s.total)) p.push('selfCheck must be {correct, total} with 0 <= correct <= total');
  }
  return p;
}

export function parseLog(text) {
  const entries = [];
  const errors = [];
  text.split('\n').forEach((line, i) => {
    if (!line.trim()) return;
    let e;
    try { e = JSON.parse(line); } catch { errors.push(`line ${i + 1}: not valid JSON`); return; }
    if (e && e.day != null) e.day = normId(e.day);
    const p = validateEntry(e);
    if (p.length) errors.push(`line ${i + 1}: ${p.join('; ')}`); else entries.push(e);
  });
  return { entries, errors };
}

export const serializeEntry = (e) => JSON.stringify(e);

/** Best outcome per date: full > mvd > missed. */
export function dateOutcomes(entries) {
  const m = new Map();
  for (const e of entries) if (!m.has(e.date) || RANK[e.outcome] > RANK[m.get(e.date)]) m.set(e.date, e.outcome);
  return m;
}
const studiedOn = (m, d) => { const o = m.get(d); return o === 'full' || o === 'mvd'; };

/** Current and longest streak of consecutive dates with a full or minimum viable day.
 *  An unlogged today does not break the streak yet. */
export function streaks(entries, today) {
  const m = dateOutcomes(entries);
  let current = 0;
  let d = studiedOn(m, today) ? today : addDays(today, -1);
  while (studiedOn(m, d)) { current++; d = addDays(d, -1); }
  const dates = [...m.keys()].filter((k) => studiedOn(m, k) && k <= today).sort();
  let longest = 0, run = 0, prev = null;
  for (const k of dates) { run = prev && daysBetween(prev, k) === 1 ? run + 1 : 1; longest = Math.max(longest, run); prev = k; }
  return { current, longest };
}

/** Never-miss-twice status for today, plus how often two or more days in a row were missed. */
export function neverMissTwice(entries, today, startDate) {
  const m = dateOutcomes(entries);
  let doubleMisses = 0, gap = 0;
  if (startDate && startDate <= today) {
    for (let d = startDate; d < today; d = addDays(d, 1)) {
      if (studiedOn(m, d)) { if (gap >= 2) doubleMisses++; gap = 0; } else gap++;
    }
    if (gap >= 2) doubleMisses++;
  }
  const y = addDays(today, -1), y2 = addDays(today, -2);
  const before = (d) => !startDate || d < startDate;
  let status;
  if (startDate && today < startDate) status = 'not-started';
  else if (studiedOn(m, today)) status = 'logged-today';
  else if (before(y)) status = 'first-day';
  else if (studiedOn(m, y)) status = 'on-track';
  else if (studiedOn(m, y2) || before(y2)) status = 'missed-one';
  else status = 'restart';
  return { status, doubleMisses };
}
export const NMT_TEXT = {
  'not-started': 'Not started yet.',
  'first-day': 'First day. Log today to start your streak.',
  'logged-today': 'Logged today. Done for the day.',
  'on-track': 'On track: you studied yesterday. Log today to keep it going.',
  'missed-one': 'Missed yesterday. Do not miss twice: today, at least the minimum viable day.',
  restart: 'Missed two or more days. Restart small today: the minimum viable day counts.',
};

export const doneSet = (entries) => new Set(entries.filter((e) => e.outcome === 'full').map((e) => e.day));

/** First course item, in order, without a full-day entry. Null when everything is done. */
export function nextDay(items, entries) {
  const done = doneSet(entries);
  return items.find((it) => !done.has(it.id)) || null;
}

/** Calendar cells, Monday-aligned weeks, from the start date to the later of today and the
 *  planned end of the course. state: full | mvd | missed | future | outside. */
export function heatmapCells(entries, startDate, today, totalDays) {
  const m = dateOutcomes(entries);
  const planEnd = addDays(startDate, Math.max(totalDays, 1) - 1);
  const end = today > planEnd ? today : planEnd;
  const first = mondayOf(startDate);
  const last = addDays(mondayOf(end), 6);
  const weeks = [];
  for (let w = first; w <= last; w = addDays(w, 7)) {
    const col = [];
    for (let i = 0; i < 7; i++) {
      const date = addDays(w, i);
      let state;
      if (date < startDate || date > end) state = 'outside';
      else if (m.get(date) === 'full' || m.get(date) === 'mvd') state = m.get(date);
      else if (date < today) state = 'missed';
      else state = date === today && m.get(date) === 'missed' ? 'missed' : 'future';
      col.push({ date, state, today: date === today });
    }
    weeks.push(col);
  }
  return weeks;
}

const GRID_CHAR = { full: '■', mvd: '▣', missed: '×', future: '·', outside: ' ' };
export function unicodeGrid(weeks) {
  const labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
  let monthRow = '    ';
  let lastMonth = -1;
  for (const col of weeks) {
    const mo = +col[0].date.slice(5, 7) - 1;
    if (mo !== lastMonth && monthRow.length <= 4 + weeks.indexOf(col) * 2) { monthRow = monthRow.padEnd(4 + weeks.indexOf(col) * 2) + MONTHS[mo]; lastMonth = mo; }
  }
  const rows = [monthRow.trimEnd()];
  for (let r = 0; r < 7; r++) rows.push(labels[r] + ' ' + weeks.map((c) => GRID_CHAR[c[r].state]).join(' ').trimEnd());
  return rows.join('\n');
}

const COLORS = { full: '#1a7f37', mvd: '#8fd19e', missed: '#f2c4c4', future: '#ffffff', outside: 'none' };
const xmlEsc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
export function heatmapSVG(weeks, handle) {
  const cell = 12, gap = 3, left = 34, top = 22, step = cell + gap;
  const width = left + weeks.length * step + 10;
  const height = top + 7 * step + 34;
  const counts = { full: 0, mvd: 0, missed: 0 };
  const out = [];
  let lastMonth = -1;
  weeks.forEach((col, w) => {
    const mo = +col[0].date.slice(5, 7) - 1;
    if (mo !== lastMonth) { out.push(`<text x="${left + w * step}" y="14">${MONTHS[mo]}</text>`); lastMonth = mo; }
    col.forEach((c, r) => {
      if (c.state === 'outside') return;
      if (counts[c.state] !== undefined) counts[c.state]++;
      const label = { full: 'full day', mvd: 'minimum viable day', missed: 'missed', future: 'upcoming' }[c.state];
      out.push(`<rect x="${left + w * step}" y="${top + r * step}" width="${cell}" height="${cell}" rx="2" fill="${COLORS[c.state]}" stroke="${c.today ? '#1f2328' : '#d0d7de'}" stroke-width="${c.today ? 2 : 1}"><title>${c.date}: ${label}${c.today ? ' (today)' : ''}</title></rect>`);
    });
  });
  ['Mon', '', 'Wed', '', 'Fri', '', 'Sun'].forEach((l, r) => l && out.push(`<text x="0" y="${top + r * step + 10}">${l}</text>`));
  const ly = top + 7 * step + 14;
  const legend = [['full', 'Full day'], ['mvd', 'Minimum viable'], ['missed', 'Missed'], ['future', 'Upcoming']];
  let lx = left;
  for (const [k, t] of legend) {
    out.push(`<rect x="${lx}" y="${ly}" width="${cell}" height="${cell}" rx="2" fill="${COLORS[k]}" stroke="#d0d7de"/><text x="${lx + cell + 4}" y="${ly + 10}">${t}</text>`);
    lx += cell + 10 + t.length * 6.2;
  }
  const desc = `Study calendar for ${handle}: ${counts.full} full days, ${counts.mvd} minimum viable days, ${counts.missed} missed days.`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${Math.max(width, lx + 10)}" height="${height}" viewBox="0 0 ${Math.max(width, lx + 10)} ${height}" role="img" aria-labelledby="t d">
<title id="t">Study calendar</title><desc id="d">${xmlEsc(desc)}</desc>
<rect width="100%" height="100%" rx="6" fill="#ffffff"/>
<g font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="10" fill="#57606a">
${out.join('\n')}
</g>
</svg>
`;
}

// ---- stats ---------------------------------------------------------------------------

export function computeStats(course, profile, entries, today) {
  const items = courseItems(course, profile.includeRampUp !== false);
  const byId = new Map(course.items.map((it) => [it.id, it]));
  const done = doneSet(entries);
  const doneItems = items.filter((it) => done.has(it.id));
  const mvdOpen = new Set(entries.filter((e) => e.outcome === 'mvd' && !done.has(e.day)).map((e) => e.day));
  const loggedMin = entries.reduce((s, e) => s + (e.minutes || 0), 0);
  const plannedDoneMin = doneItems.reduce((s, it) => s + it.minutes, 0);
  const plannedTotalMin = items.reduce((s, it) => s + it.minutes, 0);
  const expected = Math.max(0, Math.min(items.length, daysBetween(profile.startDate, today) + 1));
  const weekStart = mondayOf(today);
  const om = dateOutcomes(entries);
  const week = { studied: 0, elapsed: weekdayMon0(today) + 1, minutes: 0 };
  for (let d = weekStart; d <= today; d = addDays(d, 1)) if (studiedOn(om, d) && d >= profile.startDate) week.studied++;
  for (const e of entries) if (e.date >= weekStart && e.date <= today) week.minutes += e.minutes || 0;
  // Study days = dates logged full or minimum viable (best outcome per date).
  // Days completed = course days with a full session; a minimum viable day never completes one.
  const studyDays = { total: 0, full: 0, mvd: 0 };
  for (const [d, o] of om) if (d <= today && (o === 'full' || o === 'mvd')) { studyDays.total++; studyDays[o]++; }

  const phases = [];
  for (const it of items) {
    let p = phases.find((x) => x.phase === it.phase);
    if (!p) { p = { phase: it.phase, title: course.phaseTitles[it.phase] || `Phase ${it.phase}`, total: 0, done: 0 }; phases.push(p); }
    p.total++; if (done.has(it.id)) p.done++;
  }

  const order = new Map(items.map((it, i) => [it.id, i]));
  const nxt = nextDay(items, entries);
  const projects = course.projects.map((p) => ({
    ...p,
    milestones: p.milestones.map((ms) => {
      let status = 'upcoming';
      if (ms.day && done.has(ms.day)) status = 'done';
      else if (ms.day && order.has(ms.day) && order.get(ms.day) < expected) status = 'behind plan';
      return { ...ms, status };
    }),
  }));
  for (const p of projects) { const n = p.milestones.find((m) => m.status !== 'done'); if (n && n.status === 'upcoming' && nxt && n.day === nxt.id) n.status = 'next'; }

  // Weak topics: the latest rated entry per day, flagged when confidence <= 2 or self-check < 60%.
  const latest = new Map();
  for (const e of entries) if (e.day && (e.confidence != null || e.selfCheck)) latest.set(e.day, e);
  const weak = [];
  for (const [day, e] of latest) {
    const ratio = e.selfCheck ? e.selfCheck.correct / e.selfCheck.total : null;
    if ((e.confidence != null && e.confidence <= 2) || (ratio != null && ratio < 0.6)) {
      weak.push({ day, item: byId.get(day), confidence: e.confidence ?? null, selfCheck: e.selfCheck || null, score: Math.min(e.confidence != null ? (e.confidence - 1) / 4 : 1, ratio ?? 1), blockers: e.blockers || '' });
    }
  }
  weak.sort((a, b) => a.score - b.score || (order.get(a.day) ?? 0) - (order.get(b.day) ?? 0));
  const tagCount = new Map();
  for (const w of weak) for (const t of w.item?.tags || []) tagCount.set(t, (tagCount.get(t) || 0) + 1);

  const sorted = entries.map((e, i) => [e, i]).sort((a, b) => (a[0].date < b[0].date ? -1 : a[0].date > b[0].date ? 1 : a[1] - b[1])).map((x) => x[0]);
  return {
    handle: profile.handle, today, profile, items, total: items.length, doneCount: doneItems.length, mvdOpen: mvdOpen.size, studyDays,
    streak: streaks(entries, today), nmt: neverMissTwice(entries, today, profile.startDate),
    loggedMin, plannedDoneMin, plannedTotalMin, expected, week, phases, projects, weak,
    weakTags: [...tagCount].sort((a, b) => b[1] - a[1]).slice(0, 6), next: nxt,
    lastDate: sorted.length ? sorted[sorted.length - 1].date : null, recent: sorted.slice(-10).reverse(),
    heat: heatmapCells(entries, profile.startDate, today, items.length),
  };
}

// ---- rendering -----------------------------------------------------------------------

const hours = (min) => (min / 60).toFixed(1).replace(/\.0$/, '') + ' h';
const cellEsc = (s) => String(s ?? '').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ').trim();
export function bar(done, total, width = 20) {
  const n = total ? Math.round((done / total) * width) : 0;
  return '█'.repeat(n) + '░'.repeat(width - n);
}
const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;
export function dayLabel(it) { return it ? `Day ${it.id}${it.title ? ' · ' + it.title : ''}` : ''; }
function dayLink(it, fromDir, root, text) {
  const label = text || dayLabel(it);
  if (!it?.path) return label;
  const rel = path.relative(fromDir, path.join(root, it.path)).split(path.sep).join('/');
  return `[${label}](${rel})`;
}
function builtCell(s) {
  if (!s) return '';
  if (/^https:\/\/\S+$/.test(s)) return `[link](${s})`;
  return '`' + s.replace(/`/g, "'") + '`';
}
const OUTCOME_TEXT = { full: 'Full day', mvd: 'Minimum viable', missed: 'Missed' };

export const studyDaysText = (d) => `${d.total} (${d.full} full, ${d.mvd} minimum viable): every date you logged F or M`;
export function paceText(s) {
  const delta = s.doneCount - s.expected;
  if (s.today < s.profile.startDate) return `Starts ${s.profile.startDate}.`;
  if (delta === 0) return 'On the calendar from your start date.';
  return delta > 0
    ? `${plural(delta, 'day')} ahead of the calendar from your start date.`
    : `${plural(-delta, 'day')} behind the calendar from your start date. The day numbers are a sequence, not dates: use flex days, or push the calendar.`;
}

export function renderProgress(s, outDir, root) {
  const p = s.profile;
  const L = [];
  L.push(`# Study log · ${s.handle}`, '');
  L.push(`Generated by \`node tools/log.mjs regen\` as of ${s.today}. Do not edit this file; your entries live in [log.jsonl](log.jsonl).`, '');
  if (s.next) L.push(`**Next:** ${dayLink(s.next, outDir, root)} (${s.next.minutes} min; minimum viable day ${s.next.minMinutes} min)`, '');
  else L.push('**Next:** nothing. You finished the course.', '');
  const habit = [p.studyTime && `at ${p.studyTime}`, p.studyPlace && `at ${p.studyPlace}`].filter(Boolean).join(', ');
  L.push('| | |', '|---|---|');
  L.push(`| Current streak | ${plural(s.streak.current, 'day')} (longest ${s.streak.longest}) |`);
  L.push(`| Never miss twice | ${NMT_TEXT[s.nmt.status]}${s.nmt.doubleMisses ? ` Double misses so far: ${s.nmt.doubleMisses}.` : ''} |`);
  L.push(`| Days completed | **${s.doneCount} of ${s.total}** (${Math.round((100 * s.doneCount) / s.total)}%), full days only${s.mvdOpen ? `; ${plural(s.mvdOpen, 'course day')} so far had only a minimum viable day` : ''} |`);
  L.push(`| Study days | ${studyDaysText(s.studyDays)} |`);
  L.push(`| Pace | ${paceText(s)} |`);
  L.push(`| Hours logged | ${hours(s.loggedMin)} logged; the days you finished were planned at ${hours(s.plannedDoneMin)}; whole course about ${hours(s.plannedTotalMin)} |`);
  L.push(`| This week | ${s.week.studied} study ${s.week.studied === 1 ? 'day' : 'days'} of ${s.week.elapsed} so far, ${hours(s.week.minutes)} |`);
  if (habit || p.cue) L.push(`| Study habit | ${cellEsc([habit, p.cue].filter(Boolean).join('. '))} |`);
  L.push('');
  L.push('## Calendar', '');
  L.push(`![Study calendar: filled squares are full days, light squares minimum viable days, pink squares missed days](heatmap.svg)`, '');
  L.push('Text version (■ full · ▣ minimum viable · × missed · upcoming):', '');
  L.push('```text', unicodeGrid(s.heat), '```', '');
  L.push('## Phases', '');
  L.push('| Phase | Progress | Done |', '|---|---|---|');
  for (const ph of s.phases) L.push(`| ${ph.phase === 0 ? 'Ramp-up' : `${ph.phase} · ${cellEsc(ph.title)}`} | \`${bar(ph.done, ph.total)}\` | ${ph.done}/${ph.total} |`);
  L.push('');
  L.push('## Project milestones', '');
  L.push('| Project | Milestone | Day | Status |', '|---|---|---|---|');
  const byId = new Map(s.items.map((it) => [it.id, it]));
  for (const pr of s.projects) {
    pr.milestones.forEach((ms, i) => {
      const proj = i === 0 ? (pr.path ? `[${pr.id} · ${cellEsc(pr.title)}](${rel(outDir, root, pr.path)})` : `${pr.id} · ${cellEsc(pr.title)}`) : '';
      const msTxt = ms.anchor ? `[Milestone ${ms.n}](${rel(outDir, root, ms.anchor)})` : `Milestone ${ms.n}`;
      const day = ms.day ? dayLink(byId.get(ms.day) || { id: ms.day }, outDir, root, `Day ${ms.day}`) : '';
      L.push(`| ${proj} | ${msTxt} | ${day} | ${ms.status} |`);
    });
  }
  L.push('');
  L.push('## Weak topics to review', '');
  if (!s.weak.length) L.push('Nothing flagged. Days are flagged when confidence is 2 or less, or the self-check is under 60%.');
  else {
    L.push('Flagged when confidence is 2 or less, or the self-check is under 60%. Re-do the self-check; a better rating on a later entry clears the flag.', '');
    for (const w of s.weak.slice(0, 10)) {
      const bits = [w.confidence != null && `confidence ${w.confidence}/5`, w.selfCheck && `self-check ${w.selfCheck.correct}/${w.selfCheck.total}`].filter(Boolean).join(', ');
      L.push(`- ${dayLink(w.item || { id: w.day }, outDir, root)}: ${bits}${w.blockers ? `. Blocker: ${w.blockers.replace(/\s+/g, ' ')}` : ''}`);
    }
    if (s.weakTags.length) L.push('', `Topics that come up most: ${s.weakTags.map(([t, n]) => `${t} (${n})`).join(', ')}.`);
  }
  L.push('');
  L.push('## Recent log', '');
  if (!s.recent.length) L.push('No entries yet. Run `node tools/log.mjs`.');
  else {
    L.push('| Date | Day | Outcome | Min | Built | Conf. | Self-check | Blockers |', '|---|---|---|---|---|---|---|---|');
    for (const e of s.recent) {
      L.push(`| ${e.date} | ${e.day ? dayLink(byId.get(e.day) || { id: e.day }, outDir, root, `Day ${e.day}`) : ''} | ${OUTCOME_TEXT[e.outcome]} | ${e.minutes ?? ''} | ${cellEsc(builtCell(e.built))} | ${e.confidence ?? ''} | ${e.selfCheck ? `${e.selfCheck.correct}/${e.selfCheck.total}` : ''} | ${cellEsc(e.blockers)} |`);
    }
  }
  L.push('');
  return L.join('\n');
}
function rel(fromDir, root, target) {
  const [p, hash] = target.split('#');
  return path.relative(fromDir, path.join(root, p)).split(path.sep).join('/') + (hash ? '#' + hash : '');
}

export function renderBuddies(stats, outDir, root) {
  const L = ['# Study buddies', ''];
  L.push(`Generated by \`node tools/log.mjs buddies\` as of ${stats[0]?.today || localToday()}. This page is for accountability, not a leaderboard: learners are listed by name, and the useful question is who could use a nudge today.`, '');
  if (!stats.length) {
    L.push('No learners yet. Run `node tools/log.mjs` to create your folder, then run `node tools/log.mjs buddies` again.', '');
  } else {
    L.push('| Learner | Streak | Never miss twice | Days completed | Study days this week | Last logged | Next |', '|---|---|---|---|---|---|---|');
    for (const s of stats) {
      const short = { 'not-started': 'not started', 'first-day': 'first day', 'logged-today': 'logged today', 'on-track': 'on track', 'missed-one': 'missed yesterday', restart: 'restarting' }[s.nmt.status];
      L.push(`| [${s.handle}](${s.handle}/PROGRESS.md) | ${plural(s.streak.current, 'day')} | ${short} | \`${bar(s.doneCount, s.total, 10)}\` ${s.doneCount}/${s.total} | ${s.week.studied} of ${s.week.elapsed}, ${hours(s.week.minutes)} | ${s.lastDate || '—'} | ${s.next ? dayLink(s.next, outDir, root, `Day ${s.next.id}`) : 'finished'} |`);
    }
    L.push('');
    const nudge = stats.filter((s) => s.nmt.status === 'missed-one' || s.nmt.status === 'restart');
    L.push('## Check in on', '');
    L.push(nudge.length
      ? nudge.map((s) => `- **${s.handle}**: ${s.nmt.status === 'missed-one' ? 'missed yesterday. A minimum viable day today keeps the chain.' : `last studied ${s.lastDate || 'never'}. Offer to do a minimum viable day together.`}`).join('\n')
      : 'Everyone studied yesterday or today.');
    L.push('');
    const blockers = stats.flatMap((s) => s.recent.filter((e) => e.blockers && daysBetween(e.date, s.today) <= 7).map((e) => `- **${s.handle}**, Day ${e.day ?? '—'} (${e.date}): ${e.blockers.replace(/\s+/g, ' ')}`));
    if (blockers.length) L.push('## Blockers from the last 7 days', '', 'Someone else may have solved these already.', '', ...blockers, '');
  }
  L.push('## Join', '');
  L.push('Run `node tools/log.mjs` once; it asks for your GitHub handle and creates `logs/<handle>/`. See [FORKING.md](../FORKING.md) for the daily ritual and how to study with a friend.', '');
  return L.join('\n');
}

// ---- files ---------------------------------------------------------------------------

export const HANDLE_RE = /^[a-z0-9](?:[a-z0-9-]{0,38})$/;
function writeAtomic(file, text) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, text);
  fs.renameSync(tmp, file);
}
// Privacy: by default the study habit (time, place, cue) and free text (blockers, notes)
// stay in logs/<handle>/private.local.json, which logs/.gitignore keeps out of git.
// profile.share.habit / profile.share.text opt in to writing them to committed files.
export const PRIVATE_FILE = 'private.local.json';
const HABIT_KEYS = ['studyTime', 'studyPlace', 'cue'];
const TEXT_KEYS = ['blockers', 'notes'];
export const shareOf = (profile) => ({ habit: profile?.share?.habit === true, text: profile?.share?.text === true });
function readPrivate(dir) {
  const f = path.join(dir, PRIVATE_FILE);
  try { const p = JSON.parse(fs.readFileSync(f, 'utf8')); return { habit: p.habit || {}, text: p.text || {} }; } catch { return { habit: {}, text: {} }; }
}
const writePrivate = (dir, priv) => writeAtomic(path.join(dir, PRIVATE_FILE), JSON.stringify(priv, null, 2) + '\n');
const textKey = (e) => `${e.loggedAt || ''}|${e.date}|${e.day ?? ''}|${e.outcome}`;

/** Returns the learner with private details merged in (for the terminal), plus a public view
 *  (what committed files may show). */
export function readLearner(logsDir, handle) {
  const dir = path.join(logsDir, handle);
  const pf = path.join(dir, 'profile.json');
  if (!fs.existsSync(pf)) return null;
  const stored = JSON.parse(fs.readFileSync(pf, 'utf8'));
  const lf = path.join(dir, 'log.jsonl');
  const { entries: raw, errors } = fs.existsSync(lf) ? parseLog(fs.readFileSync(lf, 'utf8')) : { entries: [], errors: [] };
  const share = shareOf(stored);
  const priv = readPrivate(dir);
  const profile = { ...stored };
  for (const k of HABIT_KEYS) if (!profile[k] && priv.habit[k]) profile[k] = priv.habit[k];
  const entries = raw.map((e) => {
    const t = priv.text[textKey(e)];
    if (!t) return e;
    const m = { ...e };
    for (const k of TEXT_KEYS) if (!m[k] && t[k]) m[k] = t[k];
    return m;
  });
  const publicProfile = { ...stored };
  if (!share.habit) for (const k of HABIT_KEYS) delete publicProfile[k];
  const publicEntries = share.text ? raw : raw.map((e) => { const m = { ...e }; if (m.blockers) m.blockers = ''; delete m.notes; return m; });
  return { dir, profile, entries, publicProfile, publicEntries, share, errors };
}
export function listHandles(logsDir) {
  if (!fs.existsSync(logsDir)) return [];
  return fs.readdirSync(logsDir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && HANDLE_RE.test(d.name) && fs.existsSync(path.join(logsDir, d.name, 'profile.json')))
    .map((d) => d.name).sort();
}
/** Appends one session. Several sessions on one date (a catch-up) are separate lines.
 *  Unless the learner shares text, blockers and notes go to the private file instead. */
export function appendEntry(logsDir, handle, entry, share = { text: false }) {
  const dir = path.join(logsDir, handle);
  const f = path.join(dir, 'log.jsonl');
  fs.mkdirSync(dir, { recursive: true });
  let line = entry;
  if (!share.text && TEXT_KEYS.some((k) => entry[k])) {
    line = { ...entry, loggedAt: entry.loggedAt || new Date().toISOString() };
    const priv = readPrivate(dir);
    priv.text[textKey(line)] = Object.fromEntries(TEXT_KEYS.filter((k) => line[k]).map((k) => [k, line[k]]));
    writePrivate(dir, priv);
    line = { ...line, blockers: '' };
    delete line.notes;
  }
  let prefix = '';
  if (fs.existsSync(f)) { const t = fs.readFileSync(f, 'utf8'); if (t && !t.endsWith('\n')) prefix = '\n'; }
  fs.appendFileSync(f, prefix + serializeEntry(line) + '\n');
  return line;
}
export function regen(root, logsDir, handle, todayOverride) {
  const L = readLearner(logsDir, handle);
  if (!L) throw new Error(`no learner "${handle}" in ${logsDir}`);
  const course = loadCourse(root);
  const today = todayOverride || L.profile.frozenAt || localToday();
  // Committed files only ever see the public view.
  const pub = computeStats(course, L.publicProfile, L.publicEntries, today);
  writeAtomic(path.join(L.dir, 'PROGRESS.md'), renderProgress(pub, L.dir, root));
  writeAtomic(path.join(L.dir, 'heatmap.svg'), heatmapSVG(pub.heat, handle));
  return { stats: computeStats(course, L.profile, L.entries, today), errors: L.errors };
}

/** Commits the upstream branch has that HEAD lacks (0 when not a git repo or no upstream). */
export function gitBehind(cwd, run = (args) => execFileSync('git', args, { cwd, stdio: ['ignore', 'pipe', 'ignore'] }).toString()) {
  try { return parseInt(run(['rev-list', '--count', 'HEAD..@{upstream}']).trim(), 10) || 0; } catch { return 0; }
}
export function buddies(root, logsDir, { includeExamples = false, today } = {}) {
  const course = loadCourse(root);
  const all = listHandles(logsDir).map((h) => readLearner(logsDir, h));
  const real = all.filter((l) => !l.profile.example);
  const chosen = includeExamples || !real.length ? all : real;
  const stats = chosen.map((l) => computeStats(course, l.publicProfile, l.publicEntries, today || l.profile.frozenAt || localToday()));
  const out = path.join(logsDir, 'README.md');
  writeAtomic(out, renderBuddies(stats, logsDir, root));
  return { file: out, stats };
}

// ---- CLI -----------------------------------------------------------------------------

const HELP = `Study work-log tracker (Node standard library only, offline)

  node tools/log.mjs [add] [flags]   log a study session (asks questions in a terminal)
  node tools/log.mjs init  [flags]   set up your folder: handle, start date, study time/place
  node tools/log.mjs status          streak, never-miss-twice, next day
  node tools/log.mjs undo [--yes]    remove your last entry
  node tools/log.mjs regen [--all]   rebuild PROGRESS.md + heatmap.svg (yours, or everyone's)
  node tools/log.mjs buddies         rebuild logs/README.md comparing every learner
  node tools/log.mjs import FILE     merge a log.jsonl downloaded from the learner app

Entry flags (any of them, or --yes, skips the questions):
  --date YYYY-MM-DD   default today          --day ID       default: next unfinished day
  --outcome full|mvd|missed  default full    --minutes N    default: the day's planned minutes
  --built TEXT        artifact path or URL   --blockers TEXT
  --confidence 1-5                           --selfcheck 3/4
  --notes TEXT
Learner flags:
  --handle NAME   (or IERM_HANDLE, or the logs/.me file written by init)
  --start YYYY-MM-DD  --no-rampup  --time HH:MM  --place TEXT  --cue TEXT
  --share-habit   commit your study time/place/cue (default: kept in private.local.json)
  --share-text    commit blockers and notes (default: kept in private.local.json)
  --no-share      turn both back off (applies to entries logged from now on)
Where:
  --dir PATH      logs folder (default logs/; use logs/private to keep logs out of git)
  --today DATE    pretend today is DATE        --examples   include sample learners in buddies
  --force         buddies: write even when your branch is behind its remote
`;

export function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) { args._.push(a); continue; }
    const [k, inline] = a.slice(2).split(/=(.*)/s);
    if (['yes', 'all', 'examples', 'no-rampup', 'help', 'share-habit', 'share-text', 'no-share', 'force'].includes(k)) args[k] = true;
    else args[k] = inline !== undefined ? inline : argv[++i];
  }
  return args;
}

class CliError extends Error {}
function fail(msg) { throw new CliError(msg); }

export function buildEntry(input, ctx) {
  const outcome = input.outcome || 'full';
  if (!OUTCOMES.includes(outcome)) fail(`--outcome must be one of ${OUTCOMES.join(', ')}`);
  const date = input.date || ctx.today;
  if (!isDate(date)) fail(`--date must be a real date YYYY-MM-DD, got "${date}"`);
  if (date > ctx.today) fail(`--date ${date} is in the future`);
  let day = input.day != null && input.day !== '' ? normId(input.day) : (outcome === 'missed' ? null : ctx.suggested?.id);
  if (outcome !== 'missed' && !day) fail('no day to log: the course is finished, or pass --day');
  if (day && !isDayId(day)) fail(`--day must be R1..R10 or 1..180, got "${input.day}"`);
  const item = day ? ctx.course.items.find((it) => it.id === day) : null;
  let minutes = input.minutes != null && input.minutes !== '' ? Number(input.minutes) : (outcome === 'full' ? item?.minutes : outcome === 'mvd' ? item?.minMinutes : 0) ?? 0;
  if (!Number.isInteger(minutes) || minutes < 0 || minutes > 1440) fail('--minutes must be a whole number 0..1440');
  let confidence = input.confidence != null && input.confidence !== '' ? Number(input.confidence) : null;
  if (confidence !== null && !(Number.isInteger(confidence) && confidence >= 1 && confidence <= 5)) fail('--confidence must be 1..5');
  let selfCheck = null;
  if (input.selfcheck != null && input.selfcheck !== '') {
    const m = String(input.selfcheck).match(/^\s*(\d+)\s*\/\s*(\d+)\s*$/);
    if (!m || +m[2] < 1 || +m[1] > +m[2] || +m[2] > 20) fail('--selfcheck must look like 3/4');
    selfCheck = { correct: +m[1], total: +m[2] };
  }
  const e = { v: 1, date, day: day || null, outcome, minutes, built: String(input.built || '').trim(), blockers: String(input.blockers || '').trim(), confidence, selfCheck };
  if (input.notes) e.notes = String(input.notes).trim();
  e.source = 'cli';
  e.loggedAt = ctx.now || new Date().toISOString();
  return e;
}

async function makeAsker(interactive) {
  if (!interactive) return null;
  const { createInterface } = await import('node:readline/promises');
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  const ask = async (q, def) => {
    const a = (await rl.question(`${q}${def !== undefined && def !== '' ? ` [${def}]` : ''}: `)).trim();
    return a === '' ? (def ?? '') : a;
  };
  ask.close = () => rl.close();
  return ask;
}

function resolveHandle(args, logsDir) {
  const h = args.handle || process.env.IERM_HANDLE || (fs.existsSync(path.join(logsDir, '.me')) ? fs.readFileSync(path.join(logsDir, '.me'), 'utf8').trim() : '');
  if (h) return h.toLowerCase();
  const real = listHandles(logsDir).filter((x) => !readLearner(logsDir, x).profile.example);
  return real.length === 1 ? real[0] : '';
}

export function publicWarning(root, logsDir) {
  const rel = path.relative(root, logsDir).split(path.sep).join('/');
  if (rel.startsWith('..') || path.isAbsolute(rel) || rel === 'logs/private' || rel.startsWith('logs/private/')) {
    return `Your log is kept in ${logsDir}, outside git. Nothing is published.`;
  }
  return [
    'Before you start: if your fork is public, everything you commit under logs/<handle>/ is public,',
    'including the dates you studied, minutes and confidence ratings, and it stays in git history.',
    'By default your study time, place and cue, and your blockers and notes, stay in a',
    `git-ignored file (${PRIVATE_FILE}). To keep the whole log off GitHub, stop now and run`,
    'node tools/log.mjs init --dir logs/private (see FORKING.md, "Privacy first").',
  ].join('\n');
}

async function initLearner(args, logsDir, today, ask, root = DEFAULT_ROOT) {
  console.log(publicWarning(root, logsDir));
  let handle = (args.handle || process.env.IERM_HANDLE || '').toLowerCase();
  if (!handle && ask) handle = (await ask('Your GitHub handle (used as your folder name)')).toLowerCase();
  if (!HANDLE_RE.test(handle)) fail(`handle must be a GitHub-style name (letters, digits, hyphens), got "${handle}". Pass --handle.`);
  const existing = readLearner(logsDir, handle);
  let start = args.start || existing?.profile.startDate || today;
  let rampUp = args['no-rampup'] ? false : (existing?.profile.includeRampUp ?? true);
  let time = args.time ?? existing?.profile.studyTime ?? '';
  let place = args.place ?? existing?.profile.studyPlace ?? '';
  let cue = args.cue ?? existing?.profile.cue ?? '';
  const prev = existing ? existing.share : { habit: false, text: false };
  let shareHabit = args['share-habit'] ? true : args['no-share'] ? false : prev.habit;
  let shareText = args['share-text'] ? true : args['no-share'] ? false : prev.text;
  if (ask) {
    console.log('\nPick one fixed time and one place for study before Day R1 (see HABIT-TRACKER.md). Write them down here.');
    start = await ask('Start date (your first course day)', start);
    rampUp = !/^n/i.test(await ask('Doing the ten ramp-up days R1-R10 first? (y/n)', rampUp ? 'y' : 'n'));
    time = await ask('Fixed study time, e.g. 06:30', time);
    place = await ask('Fixed study place, e.g. kitchen table', place);
    cue = await ask('Cue: "After I ..., I study." (e.g. "After I pour my coffee")', cue);
    shareHabit = /^y/i.test(await ask('Show your study time, place and cue in your committed PROGRESS.md? (y/n)', shareHabit ? 'y' : 'n'));
    shareText = /^y/i.test(await ask('Commit your blockers and notes so study buddies can see them? (y/n)', shareText ? 'y' : 'n'));
  }
  if (!isDate(start)) fail(`start date must be YYYY-MM-DD, got "${start}"`);
  const dir = path.join(logsDir, handle);
  const base = { ...(existing ? JSON.parse(fs.readFileSync(path.join(dir, 'profile.json'), 'utf8')) : {}) };
  for (const k of HABIT_KEYS) delete base[k];
  const profile = { ...base, v: 1, handle, startDate: start, includeRampUp: rampUp, share: { habit: shareHabit, text: shareText } };
  const habit = { studyTime: time, studyPlace: place, cue };
  if (shareHabit) Object.assign(profile, habit);
  fs.mkdirSync(dir, { recursive: true });
  const priv = readPrivate(dir);
  priv.habit = shareHabit ? {} : habit;
  writePrivate(dir, priv);
  writeAtomic(path.join(dir, 'profile.json'), JSON.stringify(profile, null, 2) + '\n');
  if (!fs.existsSync(path.join(logsDir, handle, 'log.jsonl'))) fs.writeFileSync(path.join(logsDir, handle, 'log.jsonl'), '');
  fs.writeFileSync(path.join(logsDir, '.me'), handle + '\n');
  console.log(`Set up ${path.join(logsDir, handle)}/ (this clone now logs as "${handle}").`);
  return handle;
}

function printStatus(s, root) {
  console.log(`${s.handle} as of ${s.today}`);
  console.log(`  Streak:            ${plural(s.streak.current, 'day')} (longest ${s.streak.longest})`);
  console.log(`  Never miss twice:  ${NMT_TEXT[s.nmt.status]}`);
  console.log(`  Days completed:    ${s.doneCount} of ${s.total}  ${bar(s.doneCount, s.total)}  (full days only)`);
  console.log(`  Study days:        ${studyDaysText(s.studyDays)}`);
  console.log(`  Pace:              ${paceText(s)}`);
  console.log(`  This week:         ${s.week.studied} study ${s.week.studied === 1 ? 'day' : 'days'} of ${s.week.elapsed}, ${hours(s.week.minutes)}`);
  if (s.next) console.log(`  Next:              ${dayLabel(s.next)}${s.next.path ? `\n                     ${s.next.path}` : ''}`);
  if (s.weak.length) console.log(`  Review soon:       ${s.weak.slice(0, 3).map((w) => 'Day ' + w.day).join(', ')}`);
}

export async function main(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const cmd = args._[0] || 'add';
  if (args.help || cmd === 'help') { console.log(HELP); return 0; }
  const root = path.resolve(args.root || DEFAULT_ROOT);
  const logsDir = path.resolve(root, args.dir || process.env.IERM_LOG_DIR || 'logs');
  const today = args.today || process.env.IERM_TODAY || localToday();
  if (!isDate(today)) fail(`--today must be YYYY-MM-DD`);
  const interactive = process.stdin.isTTY && process.stdout.isTTY && !args.yes;

  if (cmd === 'buddies') {
    const behind = fs.existsSync(logsDir) ? gitBehind(logsDir) : 0;
    if (behind && !args.force) fail(`your branch is ${plural(behind, 'commit')} behind its remote. Run git pull --rebase first, so the buddy page includes everyone's latest log (or pass --force).`);
    const r = buddies(root, logsDir, { includeExamples: !!args.examples, today: args.today || process.env.IERM_TODAY });
    console.log(`Wrote ${path.relative(process.cwd(), r.file)} (${plural(r.stats.length, 'learner')}).`);
    return 0;
  }
  if (cmd === 'regen' && args.all) {
    for (const h of listHandles(logsDir)) { const r = regen(root, logsDir, h, args.today || process.env.IERM_TODAY); r.errors.forEach((e) => console.warn(`warning: ${h}/log.jsonl ${e}`)); console.log(`Rebuilt ${h}`); }
    return 0;
  }
  if (cmd === 'init') {
    const ask = await makeAsker(interactive);
    try { const h = await initLearner(args, logsDir, today, ask, root); regen(root, logsDir, h, today); } finally { ask?.close(); }
    return 0;
  }

  let handle = resolveHandle(args, logsDir);
  if (cmd !== 'add' && (!handle || !readLearner(logsDir, handle))) fail('no learner set up yet. Run `node tools/log.mjs init` (or pass --handle).');

  if (cmd === 'status') { printStatus(regen(root, logsDir, handle, today).stats, root); return 0; }
  if (cmd === 'regen') {
    const r = regen(root, logsDir, handle, today);
    r.errors.forEach((e) => console.warn(`warning: log.jsonl ${e} (line skipped)`));
    console.log(`Rebuilt ${path.relative(process.cwd(), path.join(logsDir, handle, 'PROGRESS.md'))}`);
    return 0;
  }
  if (cmd === 'undo') {
    const f = path.join(logsDir, handle, 'log.jsonl');
    const lines = fs.readFileSync(f, 'utf8').split('\n').filter((l) => l.trim());
    if (!lines.length) fail('nothing to undo: your log is empty.');
    const last = lines[lines.length - 1];
    console.log(`Last entry: ${last}`);
    if (interactive) {
      const ask = await makeAsker(true);
      const a = await ask('Remove it? (y/n)', 'n'); ask.close();
      if (!/^y/i.test(a)) { console.log('Kept.'); return 0; }
    } else if (!args.yes) fail('pass --yes to remove the last entry without a prompt.');
    writeAtomic(f, lines.slice(0, -1).join('\n') + (lines.length > 1 ? '\n' : ''));
    try {
      const dir = path.join(logsDir, handle);
      const priv = readPrivate(dir);
      const k = textKey(JSON.parse(last));
      if (priv.text[k]) { delete priv.text[k]; writePrivate(dir, priv); }
    } catch { /* last line was not valid JSON; nothing private to remove */ }
    regen(root, logsDir, handle, today);
    console.log('Removed. PROGRESS.md rebuilt.');
    return 0;
  }
  if (cmd === 'import') {
    const src = args._[1];
    if (!src || !fs.existsSync(src)) fail('usage: node tools/log.mjs import path/to/log.jsonl');
    const { entries, errors } = parseLog(fs.readFileSync(src, 'utf8'));
    errors.forEach((e) => console.warn(`skipped ${e}`));
    const L = readLearner(logsDir, handle);
    const key = (e) => `${e.date}|${e.day}|${e.outcome}`;
    const have = new Set(L.entries.map(key));
    const fresh = entries.filter((e) => !have.has(key(e)) && have.add(key(e)));
    fresh.sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0)).forEach((e) => appendEntry(logsDir, handle, { ...e, source: e.source || 'app' }, L.share));
    regen(root, logsDir, handle, today);
    console.log(`Imported ${plural(fresh.length, 'new entry', 'new entries')} (${entries.length - fresh.length} already present).`);
    return 0;
  }
  if (cmd !== 'add') fail(`unknown command "${cmd}". Try: node tools/log.mjs help`);

  // add
  const entryFlags = ['date', 'day', 'outcome', 'minutes', 'built', 'blockers', 'confidence', 'selfcheck', 'notes'];
  const scripted = !interactive || entryFlags.some((k) => args[k] !== undefined);
  const ask = scripted ? null : await makeAsker(true);
  try {
    if (!handle || !readLearner(logsDir, handle)) {
      if (!ask && !args.handle) fail('no learner set up yet. Run `node tools/log.mjs init --handle NAME --start YYYY-MM-DD` first.');
      if (ask) console.log('First run: let us set up your log.');
      handle = await initLearner(args, logsDir, today, ask, root);
    }
    const L = readLearner(logsDir, handle);
    L.errors.forEach((e) => console.warn(`warning: log.jsonl ${e} (line skipped)`));
    const course = loadCourse(root);
    const items = courseItems(course, L.profile.includeRampUp !== false);
    const ctx = { course, today, suggested: nextDay(items, L.entries) };
    const input = Object.fromEntries(entryFlags.filter((k) => args[k] !== undefined).map((k) => [k, args[k]]));
    if (ask) {
      const s = computeStats(course, L.profile, L.entries, today);
      console.log(`\n${handle}: streak ${s.streak.current}. ${NMT_TEXT[s.nmt.status]}`);
      input.date = await ask('Date', today);
      const o = (await ask('Outcome: f = full day, m = minimum viable day, x = missed', 'f')).toLowerCase();
      input.outcome = o.startsWith('m') ? 'mvd' : o.startsWith('x') || o.startsWith('missed') ? 'missed' : 'full';
      if (input.outcome !== 'missed') {
        input.day = await ask(`Day id${ctx.suggested ? ` (next unfinished: ${dayLabel(ctx.suggested)})` : ''}`, ctx.suggested?.id || '');
        const it = course.items.find((x) => x.id === normId(input.day));
        input.minutes = await ask('Minutes studied', String(input.outcome === 'full' ? it?.minutes ?? '' : it?.minMinutes ?? ''));
        input.built = await ask('What you built (path in your lab repo, or a link)', '');
        input.blockers = await ask('Blockers (blank if none)', '');
        input.confidence = await ask('Confidence 1-5 (1 lost, 5 could teach it; blank to skip)', '');
        input.selfcheck = await ask('Self-check right/total from memory, e.g. 3/4 (blank to skip)', '');
      } else {
        input.minutes = '0';
        input.blockers = await ask('What got in the way? (optional)', '');
      }
    }
    const entry = buildEntry(input, ctx);
    appendEntry(logsDir, handle, entry, L.share);
    const { stats } = regen(root, logsDir, handle, today);
    console.log(`\nLogged ${entry.outcome === 'missed' ? 'a missed day' : `Day ${entry.day} (${OUTCOME_TEXT[entry.outcome].toLowerCase()})`} for ${entry.date}. Streak: ${plural(stats.streak.current, 'day')}.`);
    if (stats.next) console.log(`Next: ${dayLabel(stats.next)}`);
    const relDir = path.relative(root, path.join(logsDir, handle)).split(path.sep).join('/');
    if (!relDir.startsWith('..') && !relDir.startsWith('logs/private')) {
      console.log(`\nSave it:  git add ${relDir} && git commit -m "log: ${entry.date} ${entry.day ? 'day ' + entry.day : 'missed'}" && git push`);
    }
  } finally { ask?.close(); }
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().then((code) => process.exit(code), (err) => {
    if (err instanceof CliError) { console.error(`log.mjs: ${err.message}`); process.exit(2); }
    if (err?.code === 'ABORT_ERR') { console.error('\nCancelled. Nothing was changed.'); process.exit(130); }
    console.error(err); process.exit(1);
  });
}
