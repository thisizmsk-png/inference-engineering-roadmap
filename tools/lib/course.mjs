// Load and parse the course content according to FORMAT.md.
// Pure Node standard library. Collects problems instead of throwing, so the checker can
// report everything at once.

import fs from 'node:fs';
import path from 'node:path';
import { createSlugger, inlineToText } from './md.mjs';

export const SECTION_ORDER = [
  'Outcome',
  'Before you start',
  'Recall',
  'Steps',
  'Exercise',
  'Minimum viable day',
  'Self-check',
  'Project milestone',
  'Sources',
  'Carry forward',
];
export const REQUIRED_SECTIONS = ['Outcome', 'Recall', 'Steps', 'Exercise', 'Minimum viable day', 'Self-check', 'Sources', 'Carry forward'];
export const MARKERS = ['nav:top', 'nav:bottom', 'phase-days', 'start-here'];

export const toPosix = (p) => p.split(path.sep).join('/');

export function walk(dir, filter = () => true, acc = []) {
  if (!fs.existsSync(dir)) return acc;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name.startsWith('.') || ent.name === 'node_modules') continue;
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) walk(p, filter, acc);
    else if (filter(p)) acc.push(p);
  }
  return acc.sort();
}

// ---- front matter -------------------------------------------------------------------

function parseScalar(v) {
  v = v.trim();
  if (v === '') return '';
  if (/^\[.*\]$/.test(v)) {
    const inner = v.slice(1, -1).trim();
    return inner === '' ? [] : inner.split(',').map((x) => parseScalar(x));
  }
  if (/^".*"$/.test(v)) return v.slice(1, -1).replace(/\\"/g, '"');
  if (/^'.*'$/.test(v)) return v.slice(1, -1);
  if (/^-?\d+$/.test(v)) return parseInt(v, 10);
  if (v === 'true' || v === 'false') return v === 'true';
  return v;
}

export function parseFrontMatter(text) {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  if (lines[0] !== '---') return { data: null, body: lines.join('\n'), bodyLine: 1, errors: [] };
  const data = {};
  const errors = [];
  let i = 1;
  for (; i < lines.length && lines[i] !== '---'; i++) {
    const l = lines[i];
    if (/^\s*(#.*)?$/.test(l)) continue;
    const m = l.match(/^([A-Za-z_][\w-]*):\s*(.*?)\s*(?:#.*)?$/);
    if (!m) { errors.push({ line: i + 1, msg: `front matter line not "key: value": ${l}` }); continue; }
    data[m[1]] = parseScalar(m[2]);
  }
  if (i >= lines.length) errors.push({ line: 1, msg: 'front matter has no closing ---' });
  return { data, body: lines.slice(i + 1).join('\n'), bodyLine: i + 2, errors };
}

// ---- ids ----------------------------------------------------------------------------

export function normId(v) {
  const s = String(v).trim();
  if (/^R\d+$/i.test(s)) return 'R' + parseInt(s.slice(1), 10);
  if (/^\d+$/.test(s)) return String(parseInt(s, 10));
  return s;
}
export const isRamp = (id) => /^R\d+$/.test(id);
export function orderKey(id) {
  return isRamp(id) ? parseInt(id.slice(1), 10) - 1000 : parseInt(id, 10);
}
export const dayLabel = (id) => `Day ${id}`;

// ---- markdown structure helpers ------------------------------------------------------

// Split a Markdown body into H2 sections, ignoring headings inside code fences.
export function splitSections(body, bodyLine = 1) {
  const lines = body.split('\n');
  const pre = [];
  const sections = [];
  let cur = null;
  let fence = null;
  let h1 = null;
  lines.forEach((l, k) => {
    const fm = l.match(/^\s*(`{3,}|~{3,})/); // includes fences indented under list items
    if (fm) {
      if (!fence) fence = fm[1][0];
      else if (l.trim().startsWith(fence)) fence = null;
    }
    if (!fence) {
      const h = l.match(/^(#{1,2})\s+(.*?)\s*#*\s*$/);
      if (h && h[1] === '#' && !h1 && !cur) { h1 = { text: h[2], line: bodyLine + k }; pre.push(l); return; }
      if (h && h[1] === '##') {
        cur = { title: h[2], line: bodyLine + k, lines: [] };
        sections.push(cur);
        return;
      }
    }
    (cur ? cur.lines : pre).push(l);
  });
  return { h1, pre, sections };
}

// Collect headings (with GitHub slugs) and explicit ids of a Markdown file, for anchor checks.
export function collectAnchors(text) {
  const slug = createSlugger();
  const anchors = new Set();
  let fence = null;
  for (const l of text.split('\n')) {
    const fm = l.match(/^\s*(`{3,}|~{3,})/); // includes fences indented under list items
    if (fm) {
      if (!fence) { fence = fm[1][0]; continue; }
      if (l.trim().startsWith(fence)) { fence = null; continue; }
    }
    if (fence) continue;
    const h = l.match(/^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (h) anchors.add(slug(inlineToText(h[2])));
    for (const m of l.matchAll(/<a\s+(?:id|name)="([^"]+)"/g)) anchors.add(m[1]);
  }
  return anchors;
}

// Top-level list items of a block of lines: [{first, rest: [lines dedented], line}]
function topLevelItems(lines, startLine) {
  const items = [];
  let cur = null;
  lines.forEach((l, k) => {
    const m = l.match(/^[-*+]\s+(.*)$/);
    if (m) {
      cur = { first: m[1], rest: [], line: startLine + k };
      items.push(cur);
    } else if (cur) {
      // Strip only the item's content indent ("- " is 2 wide) so nested lists keep their depth.
      if (/^\s*$/.test(l) || /^\s{2,}/.test(l)) cur.rest.push(l.replace(/^ {1,2}/, ''));
      else cur = null; // a non-indented, non-item line ends the list
    }
  });
  items.forEach((it) => { while (it.rest.length && /^\s*$/.test(it.rest[it.rest.length - 1])) it.rest.pop(); });
  return items;
}

const STEP_RE = /^\[( |x|X)\]\s+\*\*Step\s+(\d+)\s*[·\-–—:|]\s*(\d+)\s*min(?:utes)?\.?\*\*\s*(.*)$/;
const Q_RE = /^\*\*Q(\d+)\.\*\*\s*(.*)$/;

export function parseSteps(section) {
  const problems = [];
  const steps = [];
  for (const it of topLevelItems(section.lines, section.line + 1)) {
    const m = it.first.match(STEP_RE);
    if (!m) { problems.push({ line: it.line, msg: `step does not match "- [ ] **Step N · M min** text": ${it.first.slice(0, 60)}` }); continue; }
    // lead: the step sentence (first line plus lazy continuation); body: the nested read-along part.
    let k = 0;
    while (k < it.rest.length && !/^\s*$/.test(it.rest[k]) && !/^\s*([-*+]\s|\d{1,9}[.)]\s|`{3,}|~{3,})/.test(it.rest[k])) k++;
    const lead = [m[4], ...it.rest.slice(0, k)].join('\n');
    const body = it.rest.slice(k).join('\n').replace(/^\s*\n/, '');
    steps.push({ n: +m[2], minutes: +m[3], md: [m[4], ...it.rest].join('\n'), lead, body, line: it.line });
  }
  return { steps, problems };
}

export function parseSelfCheck(section) {
  const problems = [];
  const checks = [];
  const L = section.lines;
  let k = 0;
  while (k < L.length) {
    const m = L[k].match(Q_RE);
    if (!m) {
      if (/^\*\*Q/.test(L[k])) problems.push({ line: section.line + 1 + k, msg: 'question must start with "**Q<n>.**"' });
      k++;
      continue;
    }
    const q = { n: +m[1], line: section.line + 1 + k, qmd: [m[2]], amd: [] };
    k++;
    while (k < L.length && !/^\s*<details/i.test(L[k]) && !Q_RE.test(L[k])) { q.qmd.push(L[k]); k++; }
    if (k >= L.length || !/^\s*<details/i.test(L[k])) {
      problems.push({ line: q.line, msg: `Q${q.n} has no <details> answer block` });
    } else {
      k++;
      if (k < L.length && /^\s*<summary>/i.test(L[k])) k++;
      else problems.push({ line: q.line, msg: `Q${q.n} answer is missing <summary>Answer</summary>` });
      if (k < L.length && !/^\s*$/.test(L[k])) problems.push({ line: section.line + 1 + k, msg: `Q${q.n}: leave a blank line after <summary> so GitHub renders the answer` });
      while (k < L.length && !/^\s*<\/details>/i.test(L[k])) { q.amd.push(L[k]); k++; }
      if (k >= L.length) problems.push({ line: q.line, msg: `Q${q.n} <details> is never closed` });
      k++;
    }
    q.qmd = q.qmd.join('\n').trim();
    q.amd = q.amd.join('\n').trim();
    if (!q.amd) problems.push({ line: q.line, msg: `Q${q.n} has an empty answer` });
    checks.push(q);
  }
  return { checks, problems };
}

// ---- links and step resources ------------------------------------------------------------

const MD_LINK = /(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g;

// Inline links in a Markdown fragment, ignoring images and code spans.
export function mdLinks(src) {
  // Locate links on a copy with code spans blanked (so `[x](y)` in code is ignored), but take
  // the text from the original so link text may contain code spans.
  const orig = String(src);
  const clean = orig.replace(/(`+)[\s\S]*?\1/g, (m) => ' '.repeat(m.length));
  return [...clean.matchAll(MD_LINK)].filter((m) => !m[1]).map((m) => {
    const open = m.index + 1;
    const close = m.index + 1 + m[2].length; // same length in both strings
    return { text: orig.slice(open, close), url: m[3], index: m.index };
  });
}

export const isExternalUrl = (u) => /^[a-z][a-z0-9+.-]*:/i.test(u);

// Host + path, lowercased, without query, fragment or trailing slash: the identity of a source.
export function urlKey(u) {
  try {
    const x = new URL(u);
    return `${x.host}${x.pathname}`.replace(/\/+$/, '').toLowerCase();
  } catch { return String(u).toLowerCase(); }
}

// The work's name in a Sources entry: link text up to the first comma, section sign, colon or bracket.
export function sourceName(text) {
  return inlineToText(text).split(/[,§:;(\[|"“]/)[0].trim();
}

// Links that count as a step's materials: external pages and repository files that are not
// course pages (days, glossary, course map, phase overviews). isCoursePage(url) decides the latter.
// action is the short phrase in front of the link ("Work through", "Read §2.4 of"), or ''.
export function stepResources(stepMd, isCoursePage = () => false) {
  const out = [];
  const seen = new Set(); // one entry per page per step; later links to sections of it stay inline
  for (const l of mdLinks(stepMd)) {
    const external = isExternalUrl(l.url);
    if (!external && (l.url.startsWith('#') || isCoursePage(l.url))) continue;
    const key = external ? urlKey(l.url) : l.url.split('#')[0];
    if (seen.has(key)) continue;
    seen.add(key);
    const before = inlineToText(stepMd.slice(0, l.index)).split(/[.;:!?]\s|\bthen\b|\band\b|,\s/i).pop().trim();
    const words = before ? before.split(/\s+/) : [];
    const action = words.length >= 1 && words.length <= 6 ? before[0].toUpperCase() + before.slice(1) : '';
    out.push({ text: l.text, label: inlineToText(l.text), url: l.url, external, action });
  }
  return out;
}

// ---- markers ---------------------------------------------------------------------------

export function findMarkers(text) {
  const found = {};
  const problems = [];
  const lines = text.split('\n');
  for (const name of MARKERS) {
    const s = [];
    const e = [];
    lines.forEach((l, k) => {
      if (l.trim() === `<!-- ${name}:start -->`) s.push(k);
      if (l.trim() === `<!-- ${name}:end -->`) e.push(k);
    });
    if (!s.length && !e.length) continue;
    if (s.length !== 1 || e.length !== 1 || e[0] < s[0]) {
      problems.push({ line: (s[0] ?? e[0]) + 1, msg: `marker pair ${name} must appear exactly once, start before end` });
      continue;
    }
    found[name] = { start: s[0], end: e[0] };
  }
  return { found, problems };
}

export function replaceMarker(text, name, content) {
  const lines = text.split('\n');
  const s = lines.findIndex((l) => l.trim() === `<!-- ${name}:start -->`);
  const e = lines.findIndex((l) => l.trim() === `<!-- ${name}:end -->`);
  if (s < 0 || e < s) return text;
  const inner = content.trim() ? ['', content.trim(), ''] : [];
  return [...lines.slice(0, s + 1), ...inner, ...lines.slice(e)].join('\n');
}

// Remove generated marker content (used for search text and section parsing).
export function stripMarkerContent(text) {
  let out = text;
  for (const name of MARKERS) out = replaceMarker(out, name, '');
  return out;
}

// ---- loading ---------------------------------------------------------------------------

export function loadCourse(root) {
  const problems = []; // {file, line, msg, level: 'error'|'warn'}
  const add = (file, line, msg, level = 'error') => problems.push({ file: toPosix(path.relative(root, file)), line, msg, level });
  const rel = (f) => toPosix(path.relative(root, f));

  const daysDir = path.join(root, 'days');
  const mdFiles = walk(daysDir, (p) => p.endsWith('.md'));
  const days = [];
  const phases = [];

  for (const file of mdFiles) {
    const text = fs.readFileSync(file, 'utf8');
    const fmr = parseFrontMatter(text);
    fmr.errors.forEach((e) => add(file, e.line, e.msg));
    const isReadme = path.basename(file).toLowerCase() === 'readme.md';
    if (isReadme) {
      if (!fmr.data) { add(file, 1, 'phase README needs front matter (phase, title, weeks)'); continue; }
      const d = fmr.data;
      if (!Number.isInteger(d.phase)) add(file, 1, 'phase README: "phase" must be an integer');
      if (!d.title) add(file, 1, 'phase README: "title" is required');
      const { h1 } = splitSections(fmr.body, fmr.bodyLine);
      const want = `Phase ${d.phase} · ${d.title}`;
      if (!h1) add(file, fmr.bodyLine, `phase README needs an H1 "# ${want}"`);
      else if (inlineToText(h1.text) !== want) add(file, h1.line, `H1 should be "# ${want}"`);
      phases.push({ n: d.phase, title: String(d.title || ''), weeks: Array.isArray(d.weeks) ? d.weeks : [], file, path: rel(file), text, body: fmr.body, bodyLine: fmr.bodyLine });
      continue;
    }
    if (!fmr.data || fmr.data.id === undefined) { add(file, 1, 'day file needs front matter with an id (see FORMAT.md §2)'); continue; }
    days.push(parseDay(file, text, fmr, add, rel));
  }

  // projects
  const projects = [];
  for (const file of walk(path.join(root, 'projects'), (p) => /\.md$/.test(p) && !/readme\.md$/i.test(p))) {
    const text = fs.readFileSync(file, 'utf8');
    const fmr = parseFrontMatter(text);
    fmr.errors.forEach((e) => add(file, e.line, e.msg));
    const d = fmr.data || {};
    if (!d.id || !/^P\d+$/.test(String(d.id))) { add(file, 1, 'project needs front matter id: P<n>'); continue; }
    const { h1, pre, sections } = splitSections(fmr.body, fmr.bodyLine);
    const want = `${d.id} · ${d.title}`;
    if (!h1 || inlineToText(h1.text) !== want) add(file, h1 ? h1.line : fmr.bodyLine, `H1 should be "# ${want}"`);
    const acc = sections.filter((s) => s.title === 'Acceptance criteria');
    if (acc.length !== 1) add(file, fmr.bodyLine, 'project needs exactly one "## Acceptance criteria" section');
    const criteria = acc.length
      ? topLevelItems(acc[0].lines, acc[0].line + 1).map((it) => {
          const m = it.first.match(/^\[( |x|X)\]\s+(.*)$/);
          if (!m) add(file, it.line, 'acceptance criteria must be task-list items "- [ ] …"');
          return { md: [m ? m[2] : it.first, ...it.rest].join('\n'), line: it.line };
        })
      : [];
    if (acc.length && !criteria.length) add(file, acc[0].line, 'acceptance criteria list is empty');
    // CPU alternates: a table in "## CPU-only path" whose first header cell names the criterion
    // ("GPU criterion" or "Criterion"), one row per criterion in the same order. A row whose
    // alternate cell is empty or "none" maps no alternate. Only mapped criteria can take CPU credit.
    const cpuAlt = [];
    const cpu = sections.find((s) => s.title === 'CPU-only path');
    if (cpu) {
      const cells = (l) => l.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
      const at = cpu.lines.findIndex((l) => /^\s*\|/.test(l) && /criterion/i.test(cells(l)[0] || ''));
      if (at >= 0) {
        const rows = [];
        for (let k = at + 2; k < cpu.lines.length && /^\s*\|/.test(cpu.lines[k]); k++) rows.push(cells(cpu.lines[k]));
        if (rows.length !== criteria.length) add(file, cpu.line + 1 + at, `CPU-only table has ${rows.length} row(s) but there are ${criteria.length} acceptance criteria; give one row per criterion, in order ("none" where there is no alternate)`);
        rows.forEach((r, i) => { if (i < criteria.length && r[1] && !/^(none|n\/a|-)$/i.test(r[1])) cpuAlt.push(i); });
      }
    }
    projects.push({
      id: String(d.id), title: String(d.title || ''), phase: d.phase, weeks: Array.isArray(d.weeks) ? d.weeks : [],
      file, path: rel(file), text, pre: pre.filter((l) => !/^#\s/.test(l)), sections: sections.filter((s) => s.title !== 'Acceptance criteria'), criteria, cpuAlt,
    });
  }

  // glossary
  const glossary = [];
  const gfile = path.join(root, 'GLOSSARY.md');
  if (fs.existsSync(gfile)) {
    const text = fs.readFileSync(gfile, 'utf8');
    const slug = createSlugger();
    const lines = text.split('\n');
    let cur = null;
    lines.forEach((l, k) => {
      const h = l.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
      if (h) {
        const s = slug(inlineToText(h[2]));
        cur = h[1] === '###' ? { term: inlineToText(h[2]), slug: s, md: [], line: k + 1 } : null;
        if (cur) glossary.push(cur);
        return;
      }
      if (cur) cur.md.push(l);
    });
    glossary.forEach((g) => {
      g.md = g.md.join('\n').trim();
      if (!g.md) add(gfile, g.line, `glossary entry "${g.term}" has no definition`);
    });
  }

  days.sort((a, b) => orderKey(a.id) - orderKey(b.id));
  phases.sort((a, b) => a.n - b.n);
  projects.sort((a, b) => parseInt(a.id.slice(1), 10) - parseInt(b.id.slice(1), 10));
  return { root, days, phases, projects, glossary, problems, add };
}

function parseDay(file, text, fmr, add, rel) {
  const d = fmr.data;
  const id = normId(d.id);
  const day = {
    id, file, path: rel(file), text,
    phase: d.phase, week: d.week, title: String(d.title ?? ''), minutes: d.minutes, minMinutes: d.min_minutes,
    buildsOn: (Array.isArray(d.builds_on) ? d.builds_on : d.builds_on === undefined ? null : [d.builds_on])?.map(normId) ?? null,
    project: d.project ? String(d.project) : null,
    tags: Array.isArray(d.tags) ? d.tags.map(String) : [],
    sections: {}, steps: [], checks: [], recall: [], h1: null,
  };

  if (!/^(R([1-9]|10)|[1-9]\d?|1[0-7]\d|180)$/.test(id)) add(file, 1, `id "${d.id}" must be R1–R10 or 1–180`);
  if (!Number.isInteger(day.phase)) add(file, 1, '"phase" must be an integer');
  if (!Number.isInteger(day.week)) add(file, 1, '"week" must be an integer');
  if (isRamp(id) && (day.phase !== 0 || day.week !== 0)) add(file, 1, 'ramp-up days use phase: 0 and week: 0');
  if (!isRamp(id) && Number.isInteger(day.week) && (day.week < 1 || day.week > 26)) add(file, 1, 'course weeks run 1–26');
  if (!day.title) add(file, 1, '"title" is required');
  if (/[.]$/.test(day.title)) add(file, 1, 'title should not end with a full stop', 'warn');
  if (!Number.isInteger(day.minutes) || day.minutes <= 0) add(file, 1, '"minutes" must be a positive integer');
  if (!Number.isInteger(day.minMinutes) || day.minMinutes <= 0) add(file, 1, '"min_minutes" must be a positive integer');
  else if (Number.isInteger(day.minutes) && day.minMinutes > day.minutes) add(file, 1, '"min_minutes" is longer than the full day');
  if (day.buildsOn === null) add(file, 1, '"builds_on" is required (use [] for none)');
  if (day.project && !/^P\d+$/.test(day.project)) add(file, 1, '"project" must look like P1');
  for (const k of Object.keys(d)) {
    if (!['id', 'phase', 'week', 'title', 'minutes', 'min_minutes', 'builds_on', 'project', 'tags'].includes(k)) add(file, 1, `unknown front matter key "${k}"`, 'warn');
  }

  const body = stripMarkerContent(fmr.body);
  const { h1, sections } = splitSections(body, fmr.bodyLine);
  // note: line numbers after generated nav blocks are approximate; recompute from the raw body
  const rawSplit = splitSections(fmr.body, fmr.bodyLine);
  sections.forEach((s, k) => { if (rawSplit.sections[k]) s.line = rawSplit.sections[k].line; });

  day.h1 = h1;
  const want = `Day ${id} · ${day.title}`;
  if (!h1) add(file, fmr.bodyLine, `missing H1 "# ${want}"`);
  else if (inlineToText(h1.text) !== want) add(file, h1.line, `H1 should be exactly "# ${want}"`);

  // section names and order
  let last = -1;
  const seen = new Set();
  for (const s of sections) {
    const idx = SECTION_ORDER.indexOf(s.title);
    if (idx < 0) { add(file, s.line, `unexpected H2 "${s.title}" (allowed: ${SECTION_ORDER.join(', ')})`); continue; }
    if (seen.has(s.title)) add(file, s.line, `duplicate section "${s.title}"`);
    if (idx < last) add(file, s.line, `section "${s.title}" is out of order`);
    last = Math.max(last, idx);
    seen.add(s.title);
    day.sections[s.title] = s;
    if (!s.lines.join('').trim()) add(file, s.line, `section "${s.title}" is empty`);
  }
  for (const r of REQUIRED_SECTIONS) if (!seen.has(r)) add(file, fmr.bodyLine, `missing section "## ${r}"`);
  if (day.project && !seen.has('Project milestone')) add(file, fmr.bodyLine, 'front matter has "project" but there is no "## Project milestone" section');
  if (!day.project && seen.has('Project milestone')) add(file, day.sections['Project milestone'].line, '"## Project milestone" present but front matter has no "project"', 'warn');

  if (day.sections.Steps) {
    const { steps, problems } = parseSteps(day.sections.Steps);
    problems.forEach((p) => add(file, p.line, p.msg));
    day.steps = steps;
    steps.forEach((s, k) => { if (s.n !== k + 1) add(file, s.line, `step numbers must run 1, 2, 3…; found ${s.n} at position ${k + 1}`); });
    if (steps.length && (steps.length < 3 || steps.length > 7)) add(file, day.sections.Steps.line, `${steps.length} steps; FORMAT.md asks for 3–7`, 'warn');
    const sum = steps.reduce((a, s) => a + s.minutes, 0);
    if (steps.length && Number.isInteger(day.minutes) && Math.abs(sum - day.minutes) > day.minutes * 0.1) {
      add(file, day.sections.Steps.line, `step minutes add up to ${sum}, front matter says ${day.minutes} (±10% allowed)`);
    }
    if (!steps.length) add(file, day.sections.Steps.line, 'no steps found');
  }
  if (day.sections['Self-check']) {
    const { checks, problems } = parseSelfCheck(day.sections['Self-check']);
    problems.forEach((p) => add(file, p.line, p.msg));
    day.checks = checks;
    checks.forEach((c, k) => { if (c.n !== k + 1) add(file, c.line, `questions must be numbered Q1, Q2…; found Q${c.n}`); });
    if (!checks.length) add(file, day.sections['Self-check'].line, 'no "**Q1.**" questions found');
    else if (checks.length > 5) add(file, day.sections['Self-check'].line, `${checks.length} questions; FORMAT.md asks for 3–5`, 'warn');
    else if (checks.length < 3 && !isRamp(id)) add(file, day.sections['Self-check'].line, `${checks.length} questions; FORMAT.md asks for 3–5`, 'warn');
  }

  if (day.sections.Recall) {
    const sec = day.sections.Recall;
    const hasQ = sec.lines.some((l) => /^\*\*Q\d+\.\*\*/.test(l));
    if (!(id === 'R1' && !hasQ)) {
      const { checks, problems } = parseSelfCheck(sec);
      problems.forEach((p) => add(file, p.line, `Recall: ${p.msg}`));
      day.recall = checks;
      checks.forEach((c, k) => { if (c.n !== k + 1) add(file, c.line, `Recall questions must be numbered Q1, Q2; found Q${c.n}`); });
      if (checks.length !== 2) add(file, sec.line, `Recall has ${checks.length} question(s); FORMAT.md asks for exactly 2`, checks.length ? 'warn' : 'error');
    }
  }

  // markers
  const mk = findMarkers(text);
  mk.problems.forEach((p) => add(file, p.line, p.msg));
  for (const name of ['nav:top', 'nav:bottom']) if (!mk.found[name]) add(file, 1, `missing marker pair <!-- ${name}:start --> / <!-- ${name}:end -->`);

  return day;
}
