#!/usr/bin/env node
// Validate the course against FORMAT.md. Node standard library only. Exit code 1 on errors.
//
//   node tools/check.mjs                 check content, links, continuity, generated files, site/
//   node tools/check.mjs --partial       missing days are warnings (while the course is being written)
//   node tools/check.mjs --root <dir>    check another content root (e.g. tools/fixtures/sample)
//   node tools/check.mjs --site <dir>    check another site directory
//   node tools/check.mjs --quiet         print errors only

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadCourse, walk, toPosix, collectAnchors, isRamp, orderKey, parseFrontMatter, findMarkers, mdLinks, isExternalUrl, urlKey, sourceName } from './lib/course.mjs';
import { inlineToText } from './lib/md.mjs';
import { build } from './build.mjs';
import { contrastReport } from './lib/contrast.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');

const args = { root: repo, site: null, partial: false, quiet: false };
for (let k = 2; k < process.argv.length; k++) {
  const v = process.argv[k];
  if (v === '--partial') args.partial = true;
  else if (v === '--quiet') args.quiet = true;
  else if (v === '--root') args.root = path.resolve(process.argv[++k]);
  else if (v === '--site') args.site = path.resolve(process.argv[++k]);
  else { console.error(`unknown argument ${v}`); process.exit(2); }
}
args.site = args.site || path.join(repo, 'site');

const course = loadCourse(args.root);
const problems = course.problems;
const add = (file, line, msg, level = 'error') => problems.push({ file: toPosix(path.relative(args.root, file)) || file, line, msg, level });
const R = (f) => path.join(args.root, f);

// ---- continuity and cross-references -----------------------------------------------------

const expected = [...Array.from({ length: 10 }, (_, k) => `R${k + 1}`), ...Array.from({ length: 180 }, (_, k) => String(k + 1))];
const seen = new Map();
for (const d of course.days) {
  if (seen.has(d.id)) add(d.file, 1, `duplicate id ${d.id} (also in ${seen.get(d.id).path})`);
  else seen.set(d.id, d);
}
const missing = expected.filter((id) => !seen.has(id));
if (missing.length) {
  const show = missing.length > 12 ? `${missing.slice(0, 12).join(', ')} … (${missing.length} total)` : missing.join(', ');
  problems.push({ file: 'days/', line: 0, msg: `missing day ids: ${show}`, level: args.partial ? 'warn' : 'error' });
}

const phaseNs = new Set(course.phases.map((p) => p.n));
const projIds = new Set(course.projects.map((p) => p.id));

// Only items under "## Acceptance criteria" become the app's checkable criteria. A checkbox item
// anywhere else in a project file would silently drop out of the app, so flag it.
for (const p of course.projects) {
  for (const s of p.sections) {
    let fence = null;
    s.lines.forEach((l, k) => {
      const fm = l.match(/^\s*(`{3,}|~{3,})/);
      if (fm) { fence = fence ? (l.trim().startsWith(fence) ? null : fence) : fm[1][0]; return; }
      if (!fence && /^\s*[-*+]\s+\[[ xX]\]\s/.test(l)) {
        add(p.file, s.line + 1 + k, `checkbox item under "## ${s.title}"; acceptance criteria must sit under "## Acceptance criteria" or the app will not show them`);
      }
    });
  }
}
let prev = null;
for (const d of course.days) {
  for (const b of d.buildsOn || []) {
    const t = seen.get(b);
    if (!t) add(d.file, 1, `builds_on refers to unknown day ${b}`);
    else if (orderKey(b) >= orderKey(d.id)) add(d.file, 1, `builds_on ${b} is not an earlier day`);
  }
  if (Number.isInteger(d.phase) && !phaseNs.has(d.phase)) add(d.file, 1, `phase ${d.phase} has no days/<dir>/README.md overview`);
  if (d.project && !projIds.has(d.project)) add(d.file, 1, `project ${d.project} has no file in projects/`);
  if (prev) {
    if (d.phase < prev.phase) add(d.file, 1, `phase ${d.phase} comes after phase ${prev.phase} (Day ${prev.id}); phases must not go backwards`);
    if (!isRamp(d.id) && !isRamp(prev.id) && d.week < prev.week) add(d.file, 1, `week ${d.week} comes after week ${prev.week} (Day ${prev.id})`);
    if (!isRamp(d.id) && !isRamp(prev.id) && d.week > prev.week + 1) add(d.file, 1, `jumps from week ${prev.week} to ${d.week}`, 'warn');
  }
  // Carry forward must link to the next day in course order.
  if (d.sections['Carry forward']) {
    const sec = d.sections['Carry forward'];
    const next = course.days[course.days.indexOf(d) + 1];
    const targets = [...sec.lines.join('\n').matchAll(/\]\(([^)#\s]+)(?:#[^)]*)?\)/g)].map((m) => path.resolve(path.dirname(d.file), decodeURIComponent(m[1])));
    if (next && !targets.includes(next.file)) add(d.file, sec.line, `Carry forward must link to the next day, ${next.path}`);
    if (!next && !targets.length) add(d.file, sec.line, 'Carry forward on the last day should link to the course map or capstone', 'warn');
  }
  prev = d;
}
// Week length: about 7 days per course week.
const weekCounts = new Map();
course.days.filter((d) => !isRamp(d.id)).forEach((d) => weekCounts.set(d.week, (weekCounts.get(d.week) || 0) + 1));
for (const [w, n] of weekCounts) if (n > 7) problems.push({ file: 'days/', line: 0, msg: `week ${w} has ${n} days (more than 7)`, level: 'warn' });

// Generated blocks up to date (this is what guarantees prev/next continuity on GitHub).
if (course.days.length) {
  const { writes } = build({ root: args.root, site: args.site, dry: true, quiet: true, siteOnly: false });
  for (const [f] of writes) {
    const rel = toPosix(path.relative(args.root, f));
    const isSiteData = path.resolve(f) === path.join(args.site, 'data', 'course.js');
    if (isSiteData && args.site !== path.join(args.root, 'site')) continue;
    add(f, 0, isSiteData
      ? 'site/data/course.js is out of date; run node tools/build.mjs'
      : `generated nav/map blocks are out of date in ${rel}; run node tools/build.mjs`);
  }
}

// ---- Steps carry their own materials (FORMAT.md §3, "Materials in steps") -------------------

const resLevel = args.partial ? 'warn' : 'error';
const exemptDate = new Map(); // file -> Set(line): access dates live in Sources, not on these lines
const RES_VERB = /(?:^|[.;:!?(]\s*|\bthen\s+|\band\s+|\bfirst\s+)(read|re-read|reread|watch(?!\s+(?:for|out)\b)|work through|skim|study|listen to|go through|follow along with)\s+([^.;:!?]*)/gi;
const OWN_WORK = /^(your|my|own|back|over|aloud|it|this|that|them|these|those|what|how|why|each|every|both|all|any|today|yesterday|tomorrow|again|the (exercise|self-check|outcome|steps?|answers?|output|results?|errors?|warnings?|diff|log|notes?|code|source|profile|report|assembly|disassembly|recall|questions?|trace|table|numbers?|summary|plan|brief|milestone|acceptance|program|file|function|kernel|benchmark|test|tests|commit|message|man page))\b/i;
const STOP = new Set(['with', 'from', 'into', 'your', 'that', 'this', 'what', 'about', 'guide', 'docs', 'documentation', 'chapter', 'section', 'part', 'edition', 'reference', 'manual', 'paper', 'blog', 'post', 'book', 'course', 'lecture', 'notes', 'page', 'pages', 'introduction', 'overview']);
const plainOf = (s) => inlineToText(s).toLowerCase().replace(/[^a-z0-9+#]+/g, ' ').trim();
const nameBigrams = (name) => {
  const w = plainOf(name).split(' ').filter(Boolean);
  const out = [];
  for (let k = 0; k + 1 < w.length; k++) {
    if (w[k].length >= 4 && w[k + 1].length >= 4 && !STOP.has(w[k]) && !STOP.has(w[k + 1])) out.push(`${w[k]} ${w[k + 1]}`);
  }
  return out;
};
const hostOf = (u) => { try { return new URL(u).host.toLowerCase(); } catch { return ''; } };

for (const d of course.days) {
  const ex = new Set();
  exemptDate.set(d.file, ex);
  const mk = findMarkers(d.text).found['nav:top'];
  if (mk) for (let k = mk.start; k <= mk.end; k++) ex.add(k + 1);
  const sec = d.sections.Steps;
  if (!sec) continue;
  for (let k = 1; k <= sec.lines.length; k++) ex.add(sec.line + k);

  const sources = d.sections.Sources
    ? mdLinks(d.sections.Sources.lines.join('\n')).filter((l) => isExternalUrl(l.url)).map((l) => ({ ...l, key: urlKey(l.url), host: hostOf(l.url), name: sourceName(l.text) }))
    : [];
  const sourceKeys = new Set(sources.map((s) => s.key));
  for (const s of d.steps) {
    const links = mdLinks(s.md).filter((l) => !/GLOSSARY\.md/.test(l.url));
    const ext = links.filter((l) => isExternalUrl(l.url));
    for (const l of ext) {
      if (!sourceKeys.has(urlKey(l.url))) add(d.file, s.line, `Step ${s.n} links ${l.url} but Sources does not list it; add it there with "accessed YYYY-MM-DD"`, resLevel);
    }
    const plain = inlineToText(s.md.replace(/`[^`]*`/g, ' '));
    if (!links.length) {
      for (const m of plain.matchAll(RES_VERB)) {
        if (OWN_WORK.test(m[2].trim())) continue;
        add(d.file, s.line, `Step ${s.n} says "${m[1]} ${m[2].trim().split(/\s+/).slice(0, 5).join(' ')}" but links nothing; link the material inline with a precise pointer`, resLevel);
        break;
      }
    }
    const text = ` ${plainOf(s.md)} `;
    for (const src of sources) {
      const hit = nameBigrams(src.name).find((b) => text.includes(` ${b} `));
      if (hit && !ext.some((l) => hostOf(l.url) === src.host)) {
        add(d.file, s.line, `Step ${s.n} names "${src.name}" (listed in Sources) without linking it inline`, resLevel);
        break;
      }
    }
  }
}

// ---- Markdown hygiene: links, anchors, sources, raw HTML ----------------------------------

const anchorCache = new Map();
const anchorsOf = (f) => {
  if (!anchorCache.has(f)) anchorCache.set(f, collectAnchors(fs.readFileSync(f, 'utf8')));
  return anchorCache.get(f);
};

const mdFiles = walk(args.root, (p) => p.endsWith('.md')).filter((p) => {
  const rel = toPosix(path.relative(args.root, p));
  return !rel.startsWith('site/') && !rel.startsWith('tools/') && !rel.startsWith('node_modules/');
});
const dayFiles = new Set(course.days.map((d) => d.file));
const LINK = /(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g;
// Pages known to have moved (they now return 404). The checker runs offline, so it cannot test
// external links itself; when a link check finds a moved page, add it here so it never comes back.
const MOVED = [
  { from: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide', to: 'https://docs.nvidia.com/cuda/cuda-programming-guide/' },
];
const EMOJI = /\p{Extended_Pictographic}/u;

for (const f of mdFiles) {
  const text = fs.readFileSync(f, 'utf8');
  const lines = text.split('\n');
  const strictSources = dayFiles.has(f) || toPosix(path.relative(args.root, f)).startsWith('projects/');
  const fmEnd = text.startsWith('---\n') ? parseFrontMatter(text).bodyLine - 1 : 0;
  let fence = null;
  let inComment = false;
  lines.forEach((raw, k) => {
    const ln = k + 1;
    if (ln <= fmEnd) return;
    const fm = raw.match(/^\s*(`{3,}|~{3,})/); // fences may be indented under a list item (step bodies)
    if (fm) {
      if (!fence) { fence = fm[1][0]; return; }
      if (raw.trim().startsWith(fence)) { fence = null; return; }
    }
    if (fence) return;
    if (inComment) { if (raw.includes('-->')) inComment = false; return; }
    if (/^\s*<!--/.test(raw) && !raw.includes('-->')) { inComment = true; return; }
    const line = raw.replace(/<!--.*?-->/g, '').replace(/(`+)[\s\S]*?\1/g, '``');

    if (/^#{1,6}\s/.test(line) && EMOJI.test(line)) add(f, ln, 'emoji in a heading');
    for (const m of line.matchAll(/<\/?([a-zA-Z][\w-]*)[^>]*>/g)) {
      if (!['details', 'summary', 'br', 'a', 'kbd', 'sub', 'sup'].includes(m[1].toLowerCase())) add(f, ln, `raw HTML <${m[1]}> is not allowed (FORMAT.md §8)`);
      else if (m[1].toLowerCase() === 'a' && !/^<\/?a(\s+(id|name)="[^"]*")?\s*>$/.test(m[0])) add(f, ln, 'raw <a> may only carry an id or name attribute');
    }
    for (const m of line.matchAll(LINK)) {
      const [, bang, , url] = m;
      if (/^mailto:/i.test(url)) { add(f, ln, 'mailto links are not allowed in the course'); continue; }
      if (/^[a-z][a-z0-9+.-]*:/i.test(url)) {
        if (bang) add(f, ln, `image loads from outside the repository: ${url}`);
        if (!/^https:\/\//i.test(url)) add(f, ln, `external link must use https: ${url}`);
        const moved = MOVED.find((x) => url.toLowerCase().startsWith(x.from.toLowerCase()));
        if (moved) add(f, ln, `link to a page that has moved: ${url}; use the page under ${moved.to}`);
        if (strictSources && !exemptDate.get(f)?.has(ln) && !/accessed \d{4}-\d{2}-\d{2}/.test(line)) add(f, ln, `external link without "accessed YYYY-MM-DD": ${url}`, dayFiles.has(f) ? 'error' : 'warn');
        continue;
      }
      const [p, hash] = url.split('#');
      const target = p ? path.resolve(path.dirname(f), decodeURIComponent(p)) : f;
      if (!target.startsWith(args.root)) { add(f, ln, `link leaves the repository: ${url}`); continue; }
      if (!fs.existsSync(target)) { add(f, ln, `broken link: ${url}`); continue; }
      if (hash && target.endsWith('.md') && !anchorsOf(target).has(hash)) add(f, ln, `missing anchor #${hash} in ${toPosix(path.relative(args.root, target))}`);
    }
    // bare external URLs in prose (GitHub autolinks them)
    const bare = line.replace(LINK, '').match(/\bhttps?:\/\/\S+/g) || [];
    for (const u of bare) if (strictSources && !exemptDate.get(f)?.has(ln) && !/accessed \d{4}-\d{2}-\d{2}/.test(line)) add(f, ln, `external URL without "accessed YYYY-MM-DD": ${u}`, dayFiles.has(f) ? 'error' : 'warn');
  });
}

// ---- site/: offline, no external requests ---------------------------------------------------

if (fs.existsSync(args.site)) {
  const siteFiles = walk(args.site, (p) => /\.(html|css|js|mjs|json|svg)$/.test(p));
  const reqPatterns = [
    [/<(script|img|iframe|source|video|audio|embed|object)\b[^>]*\s(src|data|srcset)\s*=\s*["']?(https?:)?\/\//i, 'element loads a remote resource'],
    [/<link\b[^>]*href\s*=\s*["']?(https?:)?\/\//i, '<link> to a remote resource'],
    [/@import\s+(url\()?\s*["']?(https?:)?\/\//i, 'CSS @import of a remote resource'],
    [/url\(\s*["']?(https?:)?\/\//i, 'CSS url() to a remote resource'],
    [/\bfetch\s*\(/, 'fetch() call'],
    [/\bXMLHttpRequest\b/, 'XMLHttpRequest'],
    [/\bWebSocket\b/, 'WebSocket'],
    [/\bEventSource\b/, 'EventSource'],
    [/\bsendBeacon\b/, 'navigator.sendBeacon'],
    [/\bimport\s*\(\s*["'`](https?:)?\/\//, 'dynamic import from the network'],
    [/rel\s*=\s*["']?(preconnect|dns-prefetch|prefetch|preload)/i, 'resource hint'],
    [/<(script|iframe)\b/i, null], // checked separately below for course data
  ];
  for (const f of siteFiles) {
    const text = fs.readFileSync(f, 'utf8');
    const isData = toPosix(path.relative(args.site, f)).startsWith('data/');
    reqPatterns.forEach(([re, msg]) => {
      if (!msg) {
        if (isData && re.test(text)) add(f, 0, 'course data contains a <script> or <iframe> tag');
        return;
      }
      if (isData && (msg.endsWith('call') || msg === 'XMLHttpRequest' || msg === 'WebSocket' || msg === 'EventSource' || msg === 'navigator.sendBeacon')) return; // prose may mention these words
      const m = text.match(re);
      if (m) {
        const line = text.slice(0, m.index).split('\n').length;
        add(f, line, `no network requests allowed in site/: ${msg}`);
      }
    });
    if (/\.html$/.test(f)) {
      for (const m of text.matchAll(/\s(?:src|href)\s*=\s*["']([^"'#][^"']*)["']/g)) {
        const u = m[1];
        if (/^[a-z][a-z0-9+.-]*:/i.test(u) || u.startsWith('/')) {
          if (/^https?:|^\/\//.test(u) || u.startsWith('/')) add(f, text.slice(0, m.index).split('\n').length, `site must use relative paths only: ${u}`);
          continue;
        }
        if (!fs.existsSync(path.resolve(path.dirname(f), u.split('?')[0]))) add(f, text.slice(0, m.index).split('\n').length, `missing file: ${u}`);
      }
    }
  }
  const cssFile = path.join(args.site, 'css', 'app.css');
  if (fs.existsSync(cssFile)) {
    for (const r of contrastReport(fs.readFileSync(cssFile, 'utf8'))) {
      if (!r.ok) add(cssFile, 0, `contrast ${r.ratio.toFixed(2)}:1 < ${r.min}:1 for ${r.fg} on ${r.bg} (${r.theme})`);
    }
  }
} else {
  problems.push({ file: 'site/', line: 0, msg: 'site/ directory not found', level: 'warn' });
}

// ---- report ---------------------------------------------------------------------------------

const errors = problems.filter((p) => p.level === 'error');
const warns = problems.filter((p) => p.level !== 'error');
const fmt = (p) => `${p.level === 'error' ? 'error' : 'warn '} ${p.file}${p.line ? `:${p.line}` : ''}  ${p.msg}`;
const sorted = (xs) => xs.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line);
sorted(errors).forEach((p) => console.log(fmt(p)));
if (!args.quiet) sorted(warns).forEach((p) => console.log(fmt(p)));
console.log(`\n${course.days.length} days, ${course.phases.length} phases, ${course.projects.length} projects, ${course.glossary.length} glossary terms, ${mdFiles.length} Markdown files checked.`);
console.log(`${errors.length} error(s), ${warns.length} warning(s).`);
process.exit(errors.length ? 1 : 0);
