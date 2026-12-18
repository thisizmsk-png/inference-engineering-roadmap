// Tests for tools/log.mjs. Run: node --test tools/log.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  addDays, daysBetween, weekdayMon0, isDate, normId, isDayId, streaks, neverMissTwice, nextDay,
  heatmapCells, unicodeGrid, heatmapSVG, parseLog, validateEntry, buildEntry, loadCourse,
  courseItems, computeStats, renderProgress, bar, main, DEFAULT_ROOT, listHandles,
} from './log.mjs';

const E = (date, outcome = 'full', day = '1', extra = {}) => ({ v: 1, date, day: outcome === 'missed' ? null : day, outcome, minutes: 90, ...extra });

test('dates', () => {
  assert.equal(addDays('2026-12-31', 1), '2027-01-01');
  assert.equal(addDays('2028-03-01', -1), '2028-02-29');
  assert.equal(daysBetween('2026-03-07', '2026-03-09'), 2); // across US DST change
  assert.equal(weekdayMon0('2026-12-14'), 0); // Monday
  assert.equal(weekdayMon0('2026-12-20'), 6); // Sunday
  assert.ok(isDate('2026-02-28'));
  assert.ok(!isDate('2026-02-30'));
  assert.ok(!isDate('2026-2-3'));
});

test('day ids normalise and validate', () => {
  assert.equal(normId('r3'), 'R3');
  assert.equal(normId('007'), '7');
  assert.equal(normId('day-12'), '12');
  assert.ok(isDayId('R10') && isDayId('180') && isDayId('1'));
  assert.ok(!isDayId('R11') && !isDayId('181') && !isDayId('0') && !isDayId('R0'));
});

test('streak counts consecutive studied dates, mvd counts, missed and gaps break it', () => {
  const entries = [E('2026-12-10'), E('2026-12-11', 'mvd'), E('2026-12-13'), E('2026-12-14'), E('2026-12-15', 'mvd')];
  assert.deepEqual(streaks(entries, '2026-12-15'), { current: 3, longest: 3 });
  // today not logged yet: streak still alive through yesterday
  assert.equal(streaks(entries, '2026-12-16').current, 3);
  // two days later it is gone
  assert.equal(streaks(entries, '2026-12-17').current, 0);
  // an explicit "missed" entry does not count, even with a later mvd the same date upgrading it
  assert.equal(streaks([E('2026-12-14'), E('2026-12-15', 'missed')], '2026-12-15').current, 1);
  assert.equal(streaks([E('2026-12-14'), E('2026-12-15', 'missed'), E('2026-12-15', 'mvd', '2')], '2026-12-15').current, 2);
  // multiple entries on one date count once
  assert.equal(streaks([E('2026-12-15'), E('2026-12-15', 'full', '2')], '2026-12-15').current, 1);
  assert.deepEqual(streaks([], '2026-12-15'), { current: 0, longest: 0 });
  // future-dated entries are ignored for longest
  assert.equal(streaks([E('2026-12-20'), E('2026-12-21')], '2026-12-15').longest, 0);
});

test('never miss twice', () => {
  const start = '2026-12-10';
  const s = (entries, today) => neverMissTwice(entries, today, start).status;
  assert.equal(s([], '2026-12-09'), 'not-started');
  assert.equal(s([], '2026-12-10'), 'first-day'); // nothing missed yet
  assert.equal(s([], '2026-12-11'), 'missed-one');
  assert.equal(s([], '2026-12-12'), 'restart');
  assert.equal(s([E('2026-12-12')], '2026-12-12'), 'logged-today');
  assert.equal(s([E('2026-12-11')], '2026-12-12'), 'on-track');
  assert.equal(s([E('2026-12-10')], '2026-12-12'), 'missed-one');
  assert.equal(s([E('2026-12-10', 'mvd')], '2026-12-13'), 'restart');
  // double misses are counted as runs of 2+ unstudied days before today
  const r = neverMissTwice([E('2026-12-10'), E('2026-12-13'), E('2026-12-14'), E('2026-12-16')], '2026-12-20', start);
  assert.equal(r.doubleMisses, 2); // 11-12 and 17-19
  assert.equal(neverMissTwice([E('2026-12-10'), E('2026-12-12')], '2026-12-13', start).doubleMisses, 0);
});

test('next day is the first unfinished item in course order; mvd does not finish a day', () => {
  const items = ['R1', 'R2', '1', '2', '3'].map((id) => ({ id }));
  assert.equal(nextDay(items, []).id, 'R1');
  assert.equal(nextDay(items, [E('2026-12-10', 'full', 'R1')]).id, 'R2');
  assert.equal(nextDay(items, [E('2026-12-10', 'full', 'R1'), E('2026-12-11', 'mvd', 'R2')]).id, 'R2');
  // a skipped day is still suggested before later ones
  assert.equal(nextDay(items, ['R1', 'R2', '2'].map((d) => E('2026-12-10', 'full', d))).id, '1');
  assert.equal(nextDay(items, items.map((i) => E('2026-12-10', 'full', i.id))), null);
});

test('heatmap: Monday-aligned weeks, states, today, spans the plan', () => {
  const start = '2026-12-16'; // Wednesday
  const weeks = heatmapCells([E('2026-12-16'), E('2026-12-17', 'mvd')], start, '2026-12-20', 10);
  assert.equal(weeks[0][0].date, '2026-12-14');
  assert.equal(weeks[0][0].state, 'outside'); // before start
  assert.equal(weeks[0][2].state, 'full');
  assert.equal(weeks[0][3].state, 'mvd');
  assert.equal(weeks[0][4].state, 'missed'); // 18th, past, unlogged
  assert.equal(weeks[0][6].state, 'future'); // today, not logged yet
  assert.ok(weeks[0][6].today);
  // plan end = start + 9 = 2026-12-25 (Friday): 2 weeks, cells after it are outside
  assert.equal(weeks.length, 2);
  assert.equal(weeks[1][4].state, 'future');
  assert.equal(weeks[1][5].state, 'outside');
  for (const col of weeks) assert.equal(col.length, 7);
  // today far beyond the plan extends the grid
  assert.equal(heatmapCells([], start, '2027-02-01', 10).at(-1)[0].date, '2027-02-01');
  const grid = unicodeGrid(weeks).split('\n');
  assert.equal(grid.length, 8);
  assert.match(grid[3], /^Wed ■ ·$/);
  const svg = heatmapSVG(weeks, 'example-learner');
  assert.match(svg, /^<svg xmlns="http:\/\/www.w3.org\/2000\/svg"/);
  assert.match(svg, /1 full days, 1 minimum viable days, 2 missed days/);
  assert.match(svg, /2026-12-20: upcoming \(today\)/);
  assert.ok(!/https?:\/\/(?!www\.w3\.org)/.test(svg), 'no external references in the SVG');
});

test('log parsing keeps good lines and reports bad ones', () => {
  const text = [JSON.stringify(E('2026-12-10', 'full', 'r1')), '{oops', JSON.stringify({ v: 1, date: '2026-12-11', outcome: 'full', day: '999' }), '', JSON.stringify(E('2026-12-12', 'missed'))].join('\n');
  const { entries, errors } = parseLog(text);
  assert.equal(entries.length, 2);
  assert.equal(entries[0].day, 'R1');
  assert.equal(errors.length, 2);
  assert.match(errors[0], /line 2/);
  assert.match(errors[1], /line 3: day/);
  assert.deepEqual(validateEntry(E('2026-12-10', 'full', '1', { selfCheck: { correct: 5, total: 4 } })), ['selfCheck must be {correct, total} with 0 <= correct <= total']);
});

test('buildEntry defaults and validation', () => {
  const course = loadCourse(DEFAULT_ROOT);
  const ctx = { course, today: '2026-12-18', suggested: course.items[0], now: 'T' };
  const e = buildEntry({}, ctx);
  assert.deepEqual(e, { v: 1, date: '2026-12-18', day: 'R1', outcome: 'full', minutes: course.items[0].minutes, built: '', blockers: '', confidence: null, selfCheck: null, source: 'cli', loggedAt: 'T' });
  assert.equal(buildEntry({ outcome: 'mvd' }, ctx).minutes, course.items[0].minMinutes);
  assert.equal(buildEntry({ outcome: 'missed' }, ctx).day, null);
  assert.deepEqual(buildEntry({ selfcheck: '3 / 4', confidence: '2' }, ctx).selfCheck, { correct: 3, total: 4 });
  assert.equal(validateEntry(buildEntry({ day: 'day-12' }, ctx)).length, 0);
  assert.throws(() => buildEntry({ date: '2026-12-19' }, ctx), /future/);
  assert.throws(() => buildEntry({ confidence: '6' }, ctx), /1..5/);
  assert.throws(() => buildEntry({ selfcheck: '5/4' }, ctx), /3\/4/);
  assert.throws(() => buildEntry({ day: 'R12' }, ctx), /R1..R10/);
  assert.throws(() => buildEntry({ outcome: 'partial' }, ctx), /outcome/);
});

test('course loads 190 items with phases and P1-P6 milestones', () => {
  const c = loadCourse(DEFAULT_ROOT);
  assert.equal(c.items.length, 190);
  assert.equal(courseItems(c, false).length, 180);
  assert.equal(c.items[0].id, 'R1');
  assert.equal(c.items[10].id, '1');
  assert.equal(c.items.find((i) => i.id === '180').phase, 6);
  assert.deepEqual(c.projects.map((p) => p.id), ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']);
  assert.deepEqual(c.projects[0].milestones.map((m) => m.day), ['6', '13', '20', '27']);
  assert.deepEqual(c.projects[4].milestones.map((m) => m.day), ['132', '139', '146', '153']);
});

test('stats and PROGRESS.md', () => {
  const c = loadCourse(DEFAULT_ROOT);
  const profile = { v: 1, handle: 'example-learner', startDate: '2026-12-14', includeRampUp: false, studyTime: '06:30' };
  const entries = [E('2026-12-14', 'full', '1', { confidence: 2 }), E('2026-12-15', 'full', '2', { selfCheck: { correct: 0, total: 4 } }), E('2026-12-16', 'mvd', '3'), E('2026-12-18', 'full', '3', { confidence: 5 })];
  const s = computeStats(c, profile, entries, '2026-12-18');
  assert.equal(s.total, 180);
  assert.equal(s.doneCount, 3);
  assert.equal(s.next.id, '4');
  assert.equal(s.expected, 5);
  assert.equal(s.week.studied, 4);
  assert.equal(s.streak.current, 1);
  assert.equal(s.nmt.status, 'logged-today');
  assert.deepEqual(s.weak.map((w) => w.day), ['2', '1']);
  assert.equal(s.phases[0].done, 3);
  const md = renderProgress(s, path.join(DEFAULT_ROOT, 'logs', 'example-learner'), DEFAULT_ROOT);
  assert.match(md, /\*\*3 of 180\*\*/);
  assert.match(md, /\*\*Next:\*\* \[Day 4 · [^\]]+\]\(\.\.\/\.\.\/days\/01-cpu-performance\/day-004\.md\)/);
  assert.match(md, /2 days behind/);
  assert.match(md, /!\[Study calendar[^\]]*\]\(heatmap\.svg\)/);
  assert.equal(bar(1, 4, 8), '██░░░░░░');
});

test('CLI round trip: init, add, status, undo, import, buddies', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ierm-log-'));
  const run = (...a) => main(['--dir', dir, '--today', '2026-12-18', '--yes', ...a]);
  const quiet = console.log; console.log = () => {};
  try {
    await run('init', '--handle', 'Example-A', '--start', '2026-12-17');
    assert.deepEqual(listHandles(dir), ['example-a']);
    await run('--date', '2026-12-17', '--handle', 'example-a', '--confidence', '4');
    await run('--handle', 'example-a', '--outcome', 'mvd');
    let lines = fs.readFileSync(path.join(dir, 'example-a', 'log.jsonl'), 'utf8').trim().split('\n');
    assert.equal(lines.length, 2);
    assert.equal(JSON.parse(lines[1]).day, 'R2');
    await run('undo', '--handle', 'example-a');
    lines = fs.readFileSync(path.join(dir, 'example-a', 'log.jsonl'), 'utf8').trim().split('\n');
    assert.equal(lines.length, 1);
    const appFile = path.join(dir, 'app.jsonl');
    fs.writeFileSync(appFile, lines[0] + '\n' + JSON.stringify({ v: 1, date: '2026-12-18', day: 'R2', outcome: 'full', minutes: 60, source: 'app' }) + '\n');
    await run('import', appFile, '--handle', 'example-a');
    lines = fs.readFileSync(path.join(dir, 'example-a', 'log.jsonl'), 'utf8').trim().split('\n');
    assert.equal(lines.length, 2, 'duplicate skipped, new entry added');
    await run('init', '--handle', 'example-b', '--start', '2026-12-15', '--no-rampup');
    await run('buddies');
    const readme = fs.readFileSync(path.join(dir, 'README.md'), 'utf8');
    assert.match(readme, /\[example-a\]\(example-a\/PROGRESS\.md\)/);
    assert.match(readme, /\*\*example-b\*\*: last studied never/);
    assert.ok(fs.existsSync(path.join(dir, 'example-a', 'PROGRESS.md')));
    assert.ok(fs.existsSync(path.join(dir, 'example-a', 'heatmap.svg')));
    await assert.rejects(run('--handle', 'example-a', '--confidence', '9'), /1..5/);
  } finally { console.log = quiet; fs.rmSync(dir, { recursive: true, force: true }); }
});
