#!/usr/bin/env node
// Build step for the course. Node standard library only.
//
//   node tools/build.mjs                 write nav blocks, COURSE-MAP.md, site/data/course.js
//   node tools/build.mjs --dry           show what would change, write nothing
//   node tools/build.mjs --site-only     only write site/data/course.js
//   node tools/build.mjs --root <dir>    build from another content root (e.g. the fixtures)
//   node tools/build.mjs --site <dir>    write site data into another site directory
//
// The generator only writes between marker comments (FORMAT.md §7) and to COURSE-MAP.md.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadCourse, replaceMarker, findMarkers, isRamp, toPosix, stripMarkerContent, stepResources } from './lib/course.mjs';
import { renderMarkdown, renderInline, escapeHtml, githubSlug, createSlugger } from './lib/md.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');

export function parseArgs(argv) {
  const a = { root: repo, site: null, dry: false, siteOnly: false, quiet: false };
  for (let k = 0; k < argv.length; k++) {
    const v = argv[k];
    if (v === '--dry') a.dry = true;
    else if (v === '--site-only') a.siteOnly = true;
    else if (v === '--quiet') a.quiet = true;
    else if (v === '--root') a.root = path.resolve(argv[++k]);
    else if (v === '--site') a.site = path.resolve(argv[++k]);
    else if (v === '-h' || v === '--help') { console.log(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1, 11).join('\n')); process.exit(0); }
    else { console.error(`unknown argument ${v}`); process.exit(2); }
  }
  a.site = a.site || path.join(a.root, 'site');
  return a;
}

// ---------------------------------------------------------------------------------------
// Markdown navigation (layer A)

const relTo = (fromFile, toFile) => {
  const r = toPosix(path.relative(path.dirname(fromFile), toFile));
  return r || path.basename(toFile);
};
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const mdEsc = (s) => String(s).replace(/([\[\]|*_`])/g, '\\$1');

export function dayName(d) { return `Day ${d.id} · ${d.title}`; }

function phaseHeading(p) { return `Phase ${p.n} · ${p.title}`; }

export function courseIndex(course) {
  const byId = new Map(course.days.map((d) => [d.id, d]));
  const phaseByN = new Map(course.phases.map((p) => [p.n, p]));
  const projById = new Map(course.projects.map((p) => [p.id, p]));
  course.days.forEach((d, k) => { d.idx = k; d.prev = course.days[k - 1] || null; d.next = course.days[k + 1] || null; });
  return { byId, phaseByN, projById };
}

// Anchors in COURSE-MAP.md, computed with the same slugger GitHub uses.
function mapAnchors(course) {
  const slug = createSlugger();
  ['Course map', 'Start here', 'Phases at a glance'].forEach(slug);
  const out = { phase: new Map(), week: new Map() };
  for (const p of course.phases) {
    out.phase.set(p.n, slug(phaseHeading(p)));
    const weeks = [...new Set(course.days.filter((d) => d.phase === p.n).map((d) => d.week))].sort((a, b) => a - b);
    for (const w of weeks) if (w > 0) out.week.set(w, slug(`Week ${w}`));
  }
  slug('Projects');
  return out;
}

// A repository link is a course page (not "material") when it points at Markdown outside exercises/.
export function coursePageTest(d) {
  return (url) => {
    const p = url.split('#')[0];
    if (!p) return true;
    const abs = toPosix(path.resolve(path.dirname(d.file), decodeURIComponent(p)));
    return abs.endsWith('.md') && !abs.includes('/exercises/');
  };
}

// "Today's materials": every resource the steps link, so a reader can open them from the top.
function materials(d) {
  const lines = [];
  for (const s of d.steps) {
    for (const r of stepResources(s.md, coursePageTest(d))) {
      lines.push(`- **Step ${s.n}** · ${r.action || 'Open'} [${r.text}](${r.url}) · ${s.minutes} min`);
    }
  }
  if (!lines.length) return '**Today\'s materials:** nothing to open outside this page; everything is in the steps.';
  return ['**Today\'s materials** (each one is also linked in its step):', '', ...lines].join('\n');
}

function dayNav(course, idx, anchors, d) {
  const { phaseByN, byId, projById } = idx;
  const mapFile = path.join(course.root, 'COURSE-MAP.md');
  const phase = phaseByN.get(d.phase);
  const total = course.days.filter((x) => isRamp(x.id) === isRamp(d.id)).length;
  const pos = course.days.filter((x) => isRamp(x.id) === isRamp(d.id)).indexOf(d) + 1;
  const crumbs = [`[Course map](${relTo(d.file, mapFile)})`];
  if (phase) crumbs.push(`[${mdEsc(phaseHeading(phase))}](${relTo(d.file, phase.file)})`);
  if (d.week > 0) crumbs.push(`[Week ${d.week}](${relTo(d.file, mapFile)}#${anchors.week.get(d.week)})`);
  crumbs.push(isRamp(d.id) ? `Ramp-up day ${pos} of ${total}` : `Day ${pos} of ${total}`);

  const link = (x) => `[${mdEsc(dayName(x))}](${relTo(d.file, x.file)})`;
  const builds = (d.buildsOn || []).map((b) => byId.get(b)).filter(Boolean);
  const facts = [`**Time:** ${d.minutes} min (minimum viable day: ${d.minMinutes} min)`];
  if (builds.length) facts.push(`**Builds on:** ${builds.map((b) => `[Day ${b.id}](${relTo(d.file, b.file)})`).join(', ')}`);
  const proj = d.project && projById.get(d.project);
  if (proj) facts.push(`**Project:** [${mdEsc(`${proj.id} · ${proj.title}`)}](${relTo(d.file, proj.file)})`);

  const sections = ['Outcome', 'Before you start', 'Recall', 'Steps', 'Exercise', 'Minimum viable day', 'Self-check', 'Project milestone', 'Sources', 'Carry forward']
    .filter((s) => d.sections[s])
    .map((s) => `[${s}](#${githubSlug(s)})`);

  const pn = [];
  pn.push(d.prev ? `← Previous: ${link(d.prev)}` : '← Previous: none, this is the first day');
  pn.push(d.next ? `Next: ${link(d.next)} →` : 'Next: none, this is the last day');

  const top = [
    crumbs.join(' › '),
    '',
    facts.join(' · '),
    '',
    `On this page: ${sections.join(' · ')}`,
    '',
    pn.join(' · '),
    '',
    materials(d),
  ].join('\n');

  const bottom = [
    '---',
    '',
    [
      d.prev ? `← Previous: ${link(d.prev)}` : null,
      phase ? `Up: [${mdEsc(phaseHeading(phase))}](${relTo(d.file, phase.file)})` : `Up: [Course map](${relTo(d.file, mapFile)})`,
      d.next ? `Next: ${link(d.next)} →` : null,
    ].filter(Boolean).join(' · '),
  ].join('\n');
  return { top, bottom };
}

function dayTable(course, idx, fromFile, days) {
  const rows = days.map((d) => {
    const proj = d.project && idx.projById.get(d.project);
    return `| [Day ${d.id}](${relTo(fromFile, d.file)}) | ${mdEsc(d.title)} | ${d.minutes} min | ${proj ? `[${proj.id}](${relTo(fromFile, proj.file)})` : ''} |`;
  });
  return ['| Day | Title | Time | Project |', '|---|---|--:|---|', ...rows].join('\n');
}

function phaseDays(course, idx, phase) {
  const days = course.days.filter((d) => d.phase === phase.n);
  if (!days.length) return '_No days in this phase yet._';
  const weeks = [...new Set(days.map((d) => d.week))].sort((a, b) => a - b);
  if (weeks.length === 1 && weeks[0] === 0) return dayTable(course, idx, phase.file, days);
  return weeks.map((w) => `**Week ${w}**\n\n${dayTable(course, idx, phase.file, days.filter((d) => d.week === w))}`).join('\n\n');
}

function startHere(course, fromFile) {
  const first = course.days.slice(0, 3);
  if (!first.length) return '';
  const mapFile = path.join(course.root, 'COURSE-MAP.md');
  const steps = first.map((d, k) => `${k + 1}. [${mdEsc(dayName(d))}](${relTo(fromFile, d.file)}) (${d.minutes} min)`);
  return [
    `**Start here.** Open [${mdEsc(dayName(course.days[0]))}](${relTo(fromFile, course.days[0].file)}) and follow its steps in order. Every day ends with a *Next* link, so you never have to choose what to study.`,
    '',
    ...steps,
    `${first.length + 1}. Keep following *Next*. The whole plan is in the [course map](${relTo(fromFile, mapFile)}).`,
    '',
    `To track progress, streaks and reviews offline, open [site/index.html](${relTo(fromFile, path.join(course.root, 'site/index.html'))}) in a browser. Nothing leaves your machine.`,
  ].join('\n');
}

function courseMap(course, idx) {
  const mapFile = path.join(course.root, 'COURSE-MAP.md');
  const ramp = course.days.filter((d) => isRamp(d.id));
  const main = course.days.filter((d) => !isRamp(d.id));
  const hours = (days) => Math.round(days.reduce((a, d) => a + (d.minutes || 0), 0) / 60);
  const out = [
    '# Course map',
    '',
    '<!-- Generated by tools/build.mjs from the day files. Do not edit by hand. -->',
    '',
    `${ramp.length ? `A ${ramp.length}-day ramp-up, then ` : ''}${main.length} days in ${plural(course.phases.filter((p) => p.n > 0).length, 'phase')}, about ${hours(course.days)} hours in total. Each row links to a day page; each day page links to the next.`,
    '',
    '## Start here',
    '',
    startHere(course, mapFile),
    '',
    '## Phases at a glance',
    '',
    '| Phase | Weeks | Days | Time |',
    '|---|---|---|--:|',
    ...course.phases.map((p) => {
      const ds = course.days.filter((d) => d.phase === p.n);
      const weeks = [...new Set(ds.map((d) => d.week))].filter((w) => w > 0);
      const lo = Math.min(...weeks); const hi = Math.max(...weeks);
      const wk = weeks.length ? (lo === hi ? `${lo}` : `${lo}–${hi}`) : '—';
      const range = ds.length ? `${ds[0].id}–${ds[ds.length - 1].id}` : '—';
      return `| [${mdEsc(phaseHeading(p))}](#${githubSlug(phaseHeading(p))}) | ${wk} | ${range} | ${hours(ds)} h |`;
    }),
    '',
  ];
  for (const p of course.phases) {
    out.push(`## ${phaseHeading(p)}`, '', `[Phase overview](${relTo(mapFile, p.file)})`, '');
    const ds = course.days.filter((d) => d.phase === p.n);
    const weeks = [...new Set(ds.map((d) => d.week))].sort((a, b) => a - b);
    for (const w of weeks) {
      if (w > 0) out.push(`### Week ${w}`, '');
      const rows = ds.filter((d) => d.week === w);
      out.push('| Day | Title | Time | Builds on | Project |', '|---|---|--:|---|---|');
      for (const d of rows) {
        const proj = d.project && idx.projById.get(d.project);
        const builds = (d.buildsOn || []).map((b) => idx.byId.get(b)).filter(Boolean).map((b) => `[${b.id}](${relTo(mapFile, b.file)})`).join(', ');
        out.push(`| [Day ${d.id}](${relTo(mapFile, d.file)}) | ${mdEsc(d.title)} | ${d.minutes} min | ${builds} | ${proj ? `[${proj.id}](${relTo(mapFile, proj.file)})` : ''} |`);
      }
      out.push('');
    }
  }
  if (course.projects.length) {
    out.push('## Projects', '', '| Project | Phase | Weeks |', '|---|---|---|');
    for (const p of course.projects) {
      out.push(`| [${mdEsc(`${p.id} · ${p.title}`)}](${relTo(mapFile, p.file)}) | ${p.phase ?? ''} | ${p.weeks.length ? p.weeks.join('–') : ''} |`);
    }
    out.push('');
  }
  return out.join('\n');
}

// ---------------------------------------------------------------------------------------
// Site data (layer B)

function makeLinker(course, idx, siteDir, srcFile, glossarySlugs) {
  const rootFromSite = toPosix(path.relative(siteDir, course.root)) || '.';
  const byPath = new Map();
  course.days.forEach((d) => byPath.set(d.path, `#/day/${d.id}`));
  course.projects.forEach((p) => byPath.set(p.path, `#/project/${p.id}`));
  course.phases.forEach((p) => byPath.set(p.path, `#/map/phase-${p.n}`));
  byPath.set('COURSE-MAP.md', '#/map');
  byPath.set('GLOSSARY.md', '#/glossary');
  const srcRel = toPosix(path.relative(course.root, srcFile));
  const selfRoute = byPath.get(srcRel);

  return (url, info = {}) => {
    if (/^[a-z][a-z0-9+.-]*:/i.test(url)) return { href: url };
    const [p, hash] = url.split('#');
    if (!p) return { href: selfRoute ? `${selfRoute}/${hash}` : `#${hash}` };
    const target = toPosix(path.normalize(path.join(path.dirname(srcRel), decodeURIComponent(p))));
    if (target === 'GLOSSARY.md' && hash && glossarySlugs.has(hash) && !info.image) {
      return { html: `<button type="button" class="term" data-term="${escapeHtml(hash)}" aria-expanded="false">${info.textHtml}</button>` };
    }
    const route = byPath.get(target);
    if (route) return { href: hash ? `${route}/${hash}` : route };
    return { href: `${rootFromSite}/${target}${hash ? `#${hash}` : ''}` };
  };
}

const textOf = (html) => html.replace(/<[^>]+>/g, ' ').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();

function siteData(course, idx, siteDir) {
  const gloss = new Set(course.glossary.map((g) => g.slug));
  const md = (src, file, opts = {}) => renderMarkdown(src, { link: makeLinker(course, idx, siteDir, file, gloss), ...opts });
  const inl = (src, file) => renderInline(src, { link: makeLinker(course, idx, siteDir, file, gloss) });
  const sectionKeys = { 'Before you start': 'before', Exercise: 'exercise', 'Minimum viable day': 'mvd', 'Project milestone': 'milestone', Sources: 'sources', 'Carry forward': 'carry' };

  const days = course.days.map((d) => {
    const slug = createSlugger();
    ['outcome', 'recall', 'carry-forward', 'steps', 'exercise', 'minimum-viable-day', 'self-check', 'project-milestone', 'sources', 'before-you-start', 'notes'].forEach(slug);
    const sec = (name) => d.sections[name] ? md(d.sections[name].lines.join('\n'), d.file, { slugger: slug }) : '';
    const sections = {};
    for (const [name, key] of Object.entries(sectionKeys)) if (d.sections[name]) sections[key] = sec(name);
    const linker = makeLinker(course, idx, siteDir, d.file, gloss);
    const steps = d.steps.map((s) => ({
      n: s.n, minutes: s.minutes, html: md(s.lead, d.file).replace(/^<p>([\s\S]*?)<\/p>$/, '$1'),
      body: s.body.trim() ? md(s.body, d.file) : '',
      resources: stepResources(s.md, coursePageTest(d)).map((r) => ({
        href: linker(r.url, { textHtml: '' }).href || r.url, label: r.label, action: r.action, external: r.external,
      })),
    }));
    // A trailing "([Day N](…))" names the day a recall question comes from; the app shows it as "From Day N".
    const qa = (c) => {
      const m = c.qmd.match(/\s*\(\s*\[Day\s+([^\]]+?)\]\([^)]*\)\s*\)\s*\.?\s*$/);
      const from = m && idx.byId.has(m[1].trim()) ? m[1].trim() : null;
      const qmd = from ? c.qmd.slice(0, m.index) : c.qmd;
      return { n: c.n, q: md(qmd, d.file).replace(/^<p>([\s\S]*?)<\/p>$/, '$1'), a: md(c.amd, d.file), from };
    };
    const checks = d.checks.map(qa);
    const recall = d.recall.map(qa);
    if (!recall.length && d.sections.Recall) sections.recallNote = sec('Recall');
    const outcome = sec('Outcome');
    const text = textOf([d.title, outcome, ...steps.map((s) => s.html), ...Object.values(sections), ...checks.map((c) => `${c.q} ${c.a}`), ...recall.map((c) => `${c.q} ${c.a}`), d.tags.join(' ')].join(' '));
    return {
      id: d.id, phase: d.phase, week: d.week, title: d.title, titleHtml: inl(d.title, d.file), minutes: d.minutes, minMinutes: d.minMinutes,
      buildsOn: d.buildsOn || [], project: d.project, tags: d.tags, path: d.path,
      outcome, recall, steps, checks, sections, text,
    };
  });

  const phases = course.phases.map((p) => {
    const body = stripMarkerContent(p.body).split('\n').filter((l) => !/^#\s/.test(l)).join('\n');
    return { n: p.n, title: p.title, weeks: p.weeks, path: p.path, intro: md(body, p.file, {}) };
  });
  // A phase whose README has not been written yet still appears, titled from its number.
  for (const n of new Set(course.days.map((d) => d.phase).filter(Number.isInteger))) {
    if (!phases.some((p) => p.n === n)) phases.push({ n, title: n === 0 ? 'Ramp-up' : '', weeks: [], path: null, intro: '' });
  }
  phases.sort((a, b) => a.n - b.n);

  const projects = course.projects.map((p) => {
    const slug = createSlugger();
    slug('acceptance-criteria');
    const brief = md(p.pre.join('\n'), p.file, {});
    const sections = p.sections.map((s) => ({ id: slug(s.title), title: s.title, html: md(s.lines.join('\n'), p.file, { slugger: slug }) }));
    return {
      id: p.id, title: p.title, phase: p.phase, weeks: p.weeks, path: p.path, brief, sections,
      criteria: p.criteria.map((c) => md(c.md, p.file).replace(/^<p>([\s\S]*?)<\/p>$/, '$1')),
      // A "CPU-only path" section offers alternates for GPU criteria; the app labels that credit,
      // and only for the criteria its table maps (cpuAlt: zero-based criterion indices).
      cpuPath: (sections.find((s) => s.title === 'CPU-only path') || {}).id || null,
      cpuAlt: p.cpuAlt,
      text: textOf(`${p.title} ${brief} ${sections.map((s) => s.html).join(' ')}`),
    };
  });

  const glossFile = path.join(course.root, 'GLOSSARY.md');
  const glossary = course.glossary.map((g) => ({ slug: g.slug, term: g.term, html: md(g.md, glossFile), text: textOf(md(g.md, glossFile)) }));

  return { version: 1, title: readTitle(course.root), days, phases, projects, glossary };
}

function readTitle(root) {
  const f = path.join(root, 'README.md');
  if (!fs.existsSync(f)) return 'Inference engineering roadmap';
  const m = fs.readFileSync(f, 'utf8').match(/^#\s+(.+)$/m);
  return m ? m[1].trim() : 'Inference engineering roadmap';
}

// ---------------------------------------------------------------------------------------

export function build(args) {
  const course = loadCourse(args.root);
  const errors = course.problems.filter((p) => p.level === 'error');
  const idx = courseIndex(course);
  const anchors = mapAnchors(course);
  const writes = []; // [file, newText]

  if (!args.siteOnly) {
    for (const d of course.days) {
      const { top, bottom } = dayNav(course, idx, anchors, d);
      let t = d.text;
      const mk = findMarkers(t).found;
      if (mk['nav:top']) t = replaceMarker(t, 'nav:top', top);
      if (mk['nav:bottom']) t = replaceMarker(t, 'nav:bottom', bottom);
      if (t !== d.text) writes.push([d.file, t]);
    }
    for (const p of course.phases) {
      if (!findMarkers(p.text).found['phase-days']) continue;
      const t = replaceMarker(p.text, 'phase-days', phaseDays(course, idx, p));
      if (t !== p.text) writes.push([p.file, t]);
    }
    const readme = path.join(course.root, 'README.md');
    if (fs.existsSync(readme)) {
      const old = fs.readFileSync(readme, 'utf8');
      if (findMarkers(old).found['start-here']) {
        const t = replaceMarker(old, 'start-here', startHere(course, readme));
        if (t !== old) writes.push([readme, t]);
      }
    }
    if (course.days.length) {
      const mapFile = path.join(course.root, 'COURSE-MAP.md');
      const old = fs.existsSync(mapFile) ? fs.readFileSync(mapFile, 'utf8') : '';
      const t = courseMap(course, idx) + '\n';
      if (t !== old) writes.push([mapFile, t]);
    }
  }

  const data = siteData(course, idx, args.site);
  const js = `// Generated by tools/build.mjs. Do not edit.\nwindow.COURSE = ${JSON.stringify(data)};\n`;
  const dataFile = path.join(args.site, 'data', 'course.js');
  const oldJs = fs.existsSync(dataFile) ? fs.readFileSync(dataFile, 'utf8') : '';
  if (js !== oldJs) writes.push([dataFile, js]);

  for (const [f, t] of writes) {
    if (!args.quiet) console.log(`${args.dry ? 'would write' : 'wrote'} ${toPosix(path.relative(process.cwd(), f))}`);
    if (!args.dry) { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, t); }
  }
  if (!args.quiet) {
    console.log(`${course.days.length} days, ${course.phases.length} phases, ${course.projects.length} projects, ${course.glossary.length} glossary terms; ${writes.length} file(s) ${args.dry ? 'would change' : 'changed'}.`);
    if (errors.length) console.log(`${errors.length} content error(s); run node tools/check.mjs for details.`);
  }
  return { course, writes, errors };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  build(parseArgs(process.argv.slice(2)));
}

