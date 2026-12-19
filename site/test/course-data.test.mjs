// Checks that site/data/course.js gives the app everything the Markdown promises.
// Node standard library only:  node --test site/test/course-data.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const ctx = { window: {} };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(ROOT, 'site/data/course.js'), 'utf8'), ctx);
const C = ctx.window.COURSE;

// Checkbox items in a Markdown file, outside code fences.
function checkboxes(file) {
  let fence = null, n = 0;
  for (const l of fs.readFileSync(file, 'utf8').split('\n')) {
    const fm = l.match(/^\s*(`{3,}|~{3,})/);
    if (fm) { fence = fence ? (l.trim().startsWith(fence) ? null : fence) : fm[1][0]; continue; }
    if (!fence && /^\s*[-*+]\s+\[[ xX]\]\s/.test(l)) n++;
  }
  return n;
}

test('every checkbox in a project file is a criterion the app can tick', () => {
  for (const p of C.projects) {
    const file = path.join(ROOT, p.path);
    assert.equal(p.criteria.length, checkboxes(file), `${p.id}: ${checkboxes(file)} checkboxes in ${p.path}, ${p.criteria.length} criteria in the app`);
  }
});

test('P5 exposes all nine acceptance criteria, including the design doc and its peer review', () => {
  const p5 = C.projects.find((p) => p.id === 'P5');
  assert.equal(p5.criteria.length, 9);
  assert.ok(p5.criteria.some((c) => /DESIGN\.md/.test(c) && /goals/.test(c)), 'design-doc criterion');
  assert.ok(p5.criteria.some((c) => /reviewed/.test(c)), 'peer-review criterion');
});

test('projects with a CPU-only path are flagged so the app can label alternate credit', () => {
  const flagged = C.projects.filter((p) => p.cpuPath).map((p) => p.id);
  for (const p of C.projects) {
    const hasSection = /^## CPU-only path\s*$/m.test(fs.readFileSync(path.join(ROOT, p.path), 'utf8'));
    assert.equal(!!p.cpuPath, hasSection, p.id);
  }
  assert.ok(flagged.includes('P4') && flagged.includes('P5'));
});

test('P4 exposes six criteria and its CPU-only table gives one alternate per criterion', () => {
  const p4 = C.projects.find((p) => p.id === 'P4');
  assert.equal(p4.criteria.length, 6);
  const md = fs.readFileSync(path.join(ROOT, p4.path), 'utf8');
  const section = md.split(/^## /m).find((s) => s.startsWith('CPU-only path'));
  assert.ok(section, 'P4 has a CPU-only path section');
  assert.match(section, /alternate credit/i, 'section names the credit as alternate credit');
  const rows = section.split('\n').filter((l) => l.startsWith('|')).slice(2);
  assert.equal(rows.length, p4.criteria.length, 'one CPU alternate row per criterion');
});

test('CPU alternate credit is offered only where the CPU-only table maps an alternate', () => {
  const p4 = C.projects.find((p) => p.id === 'P4');
  assert.deepEqual([...p4.cpuAlt], [0, 1, 2, 3, 4, 5], 'every P4 criterion has a mapped CPU alternate');
  const p5 = C.projects.find((p) => p.id === 'P5');
  const design = p5.criteria.findIndex((c) => /DESIGN\.md/.test(c) && /goals/.test(c));
  const review = p5.criteria.findIndex((c) => /reviewed/.test(c));
  assert.ok(design >= 0 && review >= 0);
  assert.ok(!p5.cpuAlt.includes(design), 'P5 design doc cannot be met on the CPU-only path');
  assert.ok(!p5.cpuAlt.includes(review), 'P5 peer review cannot be met on the CPU-only path');
  for (const p of C.projects) {
    assert.ok(p.cpuAlt.every((i) => Number.isInteger(i) && i >= 0 && i < p.criteria.length), p.id);
    if (!p.cpuPath) assert.equal(p.cpuAlt.length, 0, `${p.id} has no CPU-only path, so no alternates`);
  }
});

test('parser maps table rows to criteria in order, skips "none" rows and flags a row-count mismatch', async () => {
  const { loadCourse } = await import(path.join(ROOT, 'tools/lib/course.mjs'));
  const os = await import('node:os');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ierm-cpualt-'));
  try {
    fs.mkdirSync(path.join(dir, 'days'));
    fs.mkdirSync(path.join(dir, 'projects'));
    const proj = (id, rows) => [
      '---', `id: ${id}`, 'title: Fixture', 'phase: 1', 'weeks: [1]', '---', '', `# ${id} · Fixture`, '',
      '## Acceptance criteria', '', '- [ ] One on a GPU.', '- [ ] Write the design doc.', '- [ ] Two on a GPU.', '',
      '## CPU-only path', '', '| GPU criterion | CPU alternate | Label |', '|---|---|---|', ...rows, '',
    ].join('\n');
    fs.writeFileSync(path.join(dir, 'projects/P8-ok.md'), proj('P8', ['| One | Run it on CPU | measured (CPU) |', '| Design | none | |', '| Two | Estimate it | estimated |']));
    fs.writeFileSync(path.join(dir, 'projects/P9-short.md'), proj('P9', ['| One | Run it on CPU | measured (CPU) |']));
    const c = loadCourse(dir);
    assert.deepEqual(c.projects.find((p) => p.id === 'P8').cpuAlt, [0, 2]);
    assert.ok(c.problems.some((x) => /P9-short\.md$/.test(x.file) && /1 row\(s\) but there are 3/.test(x.msg)), 'row-count mismatch is an error');
    assert.ok(!c.problems.some((x) => /P8-ok\.md$/.test(x.file) && /CPU-only/.test(x.msg)));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
