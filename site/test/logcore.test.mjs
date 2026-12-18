// Tests for site/js/logcore.js, the app's study-log core, including a CLI -> app -> CLI round
// trip through tools/log.mjs. Node standard library only:  node --test site/test/logcore.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const ctx = { window: {} };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(ROOT, 'site/js/logcore.js'), 'utf8'), ctx);
vm.runInContext(fs.readFileSync(path.join(ROOT, 'site/data/course.js'), 'utf8'), ctx);
const L = ctx.window.IERMLog;
const byId = new Map(ctx.window.COURSE.days.map((d) => [d.id, d]));
const day = (id) => byId.get(id) || null;
const plain = (x) => JSON.parse(JSON.stringify(x)); // values from the VM realm -> this realm
const D = '2026-12-01';

test('two lessons on one date stay two sessions (catch-up day)', () => {
  const log = {};
  assert.equal(L.upsertSession(log, D, { day: 'R1', kind: 'full', minutes: 60 }), 'added');
  assert.equal(L.upsertSession(log, D, { day: 'R2', kind: 'full', minutes: 70 }), 'added');
  const s = plain(L.sessionsOf(log, D));
  assert.deepEqual(s.map((x) => [x.day, x.kind, x.minutes]), [['R1', 'full', 60], ['R2', 'full', 70]]);
  const lines = L.exportLines(log, '2026-12-01T20:00:00.000Z').trim().split('\n').map(JSON.parse);
  assert.deepEqual(lines.map((o) => [o.date, o.day, o.outcome, o.minutes]), [[D, 'R1', 'full', 60], [D, 'R2', 'full', 70]]);
});

test('the date entry is the best session; streak readers see it', () => {
  const log = {};
  L.upsertSession(log, D, { day: 'R1', kind: 'mvd', minutes: 15 });
  L.upsertSession(log, D, { day: 'R2', kind: 'full', minutes: 70 });
  assert.equal(log[D].day, 'R2');
  assert.equal(log[D].kind, 'full');
  assert.deepEqual(plain(log[D].more).map((x) => x.day), ['R1']);
  L.removeSession(log, D, 'R2');
  assert.equal(log[D].day, 'R1');
  assert.equal(log[D].more, undefined);
  L.removeSession(log, D, 'R1');
  assert.equal(log[D], undefined);
});

test('same lesson again: better result wins and earlier details survive the upgrade', () => {
  const log = {};
  L.upsertSession(log, D, { day: 'R1', kind: 'mvd', minutes: 15, built: 'lab/r1.md', confidence: 2 });
  assert.equal(L.upsertSession(log, D, { day: 'R1', kind: 'full', minutes: 60, built: '', confidence: null }), 'upgraded');
  const [e] = plain(L.sessionsOf(log, D));
  assert.deepEqual([e.kind, e.minutes, e.built, e.confidence], ['full', 60, 'lab/r1.md', 2]);
  assert.equal(L.upsertSession(log, D, { day: 'R1', kind: 'mvd', minutes: 15, notes: 'late' }), 'kept');
  const [k] = plain(L.sessionsOf(log, D));
  assert.deepEqual([k.kind, k.minutes, k.notes], ['full', 60, 'late']);
});

test('import: one session per date and lesson; bad, missed and hostile lines skipped', () => {
  const log = { [D]: { day: 'R1', kind: 'mvd', minutes: 15 } };
  const text = [
    JSON.stringify({ v: 1, date: D, day: 'R1', outcome: 'full', minutes: 60, built: 'a', confidence: 4, selfCheck: { correct: 3, total: 4 }, source: 'cli', loggedAt: '2026-12-01T10:00:00Z' }),
    JSON.stringify({ v: 1, date: D, day: 'R2', outcome: 'full', minutes: 70, built: 'b', source: 'cli', loggedAt: '2026-12-01T11:00:00Z', more: [{ day: 'R9', kind: 'full' }] }),
    JSON.stringify({ v: 1, date: '2026-12-02', day: null, outcome: 'missed' }),
    JSON.stringify({ v: 1, date: '2026-12-03', day: '999', outcome: 'full' }),
    '{"v":1,"date":"2026-12-04","day":"R3","outcome":"full","__proto__":{"polluted":true}}',
    'not json',
    '',
  ].join('\n');
  const r = plain(L.importText(log, text, day));
  assert.deepEqual([r.added, r.upgraded, r.kept, r.missed, r.bad], [2, 1, 0, 1, 2]);
  assert.deepEqual(plain(L.sessionsOf(log, D)).map((x) => [x.day, x.kind, x.minutes]), [['R1', 'full', 60], ['R2', 'full', 70]]);
  assert.ok(!JSON.stringify(log).includes('R9'), 'a "more" key in a file line is ignored');
  assert.equal({}.polluted, undefined);
  assert.deepEqual(r.full.map((f) => f.day), ['R1', 'R2', 'R3']);
});

test('CLI -> app -> CLI round trip keeps same-date catch-up sessions and their details', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ierm-rt-'));
  const cli = (dir, ...args) => execFileSync(process.execPath, [path.join(ROOT, 'tools/log.mjs'), ...args, '--dir', dir, '--handle', 'rt'], { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  try {
    const a = path.join(tmp, 'a'), b = path.join(tmp, 'b');
    for (const dir of [a, b]) cli(dir, 'init', '--start', '2026-11-30', '--yes');
    cli(a, 'add', '--date', '2026-11-30', '--day', 'R1', '--outcome', 'mvd', '--minutes', '20', '--yes');
    cli(a, 'add', '--date', '2026-12-01', '--day', 'R1', '--outcome', 'full', '--minutes', '55', '--built', 'lab/r1.md', '--confidence', '4', '--selfcheck', '3/4', '--yes');
    cli(a, 'add', '--date', '2026-12-01', '--day', 'R2', '--outcome', 'full', '--minutes', '65', '--built', 'lab/r2/', '--blockers', 'git rebase', '--yes');
    const original = fs.readFileSync(path.join(a, 'rt', 'log.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
    assert.equal(original.length, 3);

    const log = {};
    const r = plain(L.importText(log, original.map((o) => JSON.stringify(o)).join('\n'), day));
    assert.equal(r.added, 3);
    const exported = L.exportLines(log, '2026-12-02T00:00:00.000Z');
    const out = path.join(tmp, 'log.jsonl');
    fs.writeFileSync(out, exported);
    cli(b, 'import', out);
    const back = fs.readFileSync(path.join(b, 'rt', 'log.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);

    const key = (o) => JSON.stringify([o.date, o.day, o.outcome, o.minutes, o.built, o.blockers, o.confidence, o.selfCheck]);
    assert.deepEqual(back.map(key).sort(), original.map(key).sort());
    assert.equal(back.filter((o) => o.date === '2026-12-01').length, 2, 'both catch-up lessons survive');
    const status = cli(b, 'status');
    assert.match(status, /R3/, 'the CLI moves on to R3 after R1 and R2');
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
