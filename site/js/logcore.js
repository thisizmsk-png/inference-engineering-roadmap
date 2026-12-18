// Study-log core shared by the app and its tests: no DOM, no storage, no network.
// The log is an object keyed by local date (YYYY-MM-DD). One date can hold several lessons (a
// catch-up day: R1 and R2). log[date] is the date's best session, which streaks, the calendar
// and Today read; the date's other lessons are in log[date].more.
// Files use the ierm.log.v1 format of logs/schema.json: one JSON object per line, oldest first.
(function (root) {
  'use strict';
  var RANK = { missed: 0, mvd: 1, full: 2 };
  var KNOWN = ['v', 'date', 'day', 'outcome', 'kind', 'minutes', 'built', 'blockers', 'confidence', 'selfCheck', 'notes', 'source', 'loggedAt'];
  var copy = function (x) { var c = Object.assign({}, x); delete c.more; return c; };

  function sessionsOf(log, date) {
    var e = log[date];
    if (!e) return [];
    return [copy(e)].concat(Array.isArray(e.more) ? e.more.map(copy) : []);
  }

  function setSessions(log, date, list) {
    if (!list.length) { delete log[date]; return; }
    var sorted = list.map(function (x, i) { return { x: x, i: i }; }).sort(function (a, b) {
      return ((RANK[b.x.kind] || 0) - (RANK[a.x.kind] || 0)) || (a.i - b.i); // best first, then in order logged
    }).map(function (o) { return copy(o.x); });
    var top = sorted[0];
    if (sorted.length > 1) top.more = sorted.slice(1);
    log[date] = top;
  }

  // Add one lesson's session to a date. The same lesson again keeps the better result; details
  // already recorded (what was built, confidence...) survive an upgrade unless the new one has them.
  function upsertSession(log, date, entry) {
    var list = sessionsOf(log, date);
    var k = -1;
    list.forEach(function (x, i) { if (x.day === entry.day) k = i; });
    var res;
    if (k < 0) { list.push(copy(entry)); res = 'added'; }
    else {
      var old = list[k];
      var better = (RANK[entry.kind] || 0) > (RANK[old.kind] || 0);
      var merged = Object.assign({}, old);
      Object.keys(entry).forEach(function (key) {
        if (key === 'more') return;
        var v = entry[key];
        if (key === 'kind' || key === 'minutes') { if (better) merged[key] = v; return; }
        if (v == null || v === '') return;
        if (better || merged[key] == null || merged[key] === '') merged[key] = v;
      });
      list[k] = merged;
      res = better ? 'upgraded' : 'kept';
    }
    setSessions(log, date, list);
    return res;
  }

  function removeSession(log, date, dayId) {
    setSessions(log, date, sessionsOf(log, date).filter(function (x) { return x.day !== dayId; }));
  }

  // log.jsonl text: one line per lesson, oldest first, trailing newline.
  function exportLines(log, nowIso) {
    var all = [];
    Object.keys(log).filter(function (d) { return log[d]; }).sort().forEach(function (date) {
      sessionsOf(log, date).forEach(function (e, i) { all.push({ date: date, e: e, i: i }); });
    });
    all.sort(function (a, b) {
      if (a.date !== b.date) return a.date < b.date ? -1 : 1;
      var la = String(a.e.loggedAt || ''), lb = String(b.e.loggedAt || '');
      return la !== lb ? (la < lb ? -1 : 1) : a.i - b.i;
    });
    if (!all.length) return '';
    return all.map(function (r) {
      var e = r.e;
      var o = { v: 1, date: r.date, day: e.day, outcome: e.kind, minutes: Math.max(0, Math.round(e.minutes || 0)),
        built: e.built || '', blockers: e.blockers || '', confidence: e.confidence == null ? null : e.confidence,
        selfCheck: e.selfCheck || null };
      if (e.notes) o.notes = e.notes;
      o.source = e.source || 'app';
      o.loggedAt = e.loggedAt || nowIso;
      Object.keys(e).forEach(function (k) { if (KNOWN.indexOf(k) < 0) o[k] = e[k]; }); // keep unknown keys
      return JSON.stringify(o);
    }).join('\n') + '\n';
  }

  // One line -> { date, entry } or a reason string. day(id) returns { id, minutes, minMinutes } or null.
  function parseLine(line, day) {
    var o;
    try { o = JSON.parse(line); } catch (e) { return 'not JSON'; }
    if (!o || typeof o !== 'object' || Array.isArray(o) || o.v !== 1) return 'not a v1 entry';
    if (typeof o.date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.date)) return 'bad date';
    if (!Object.prototype.hasOwnProperty.call(RANK, o.outcome)) return 'bad outcome';
    if (o.outcome === 'missed') return 'missed';
    var d = day(String(o.day));
    if (!d) return 'unknown day';
    var e = { day: d.id, kind: o.outcome,
      minutes: Number.isInteger(o.minutes) && o.minutes >= 0 && o.minutes <= 1440 ? o.minutes : (o.outcome === 'full' ? d.minutes : d.minMinutes) };
    Object.keys(o).forEach(function (k) { if (['v', 'date', 'day', 'outcome', 'minutes', 'kind', 'more', '__proto__'].indexOf(k) < 0) e[k] = o[k]; });
    if (!(Number.isInteger(e.confidence) && e.confidence >= 1 && e.confidence <= 5)) e.confidence = null;
    var sc = e.selfCheck;
    if (!(sc && Number.isInteger(sc.correct) && Number.isInteger(sc.total) && sc.total >= 1 && sc.correct >= 0 && sc.correct <= sc.total)) e.selfCheck = null;
    return { date: o.date, entry: e };
  }

  // Merge log.jsonl text into log. Returns counts and the full lessons (so the caller can mark days done).
  function importText(log, text, day) {
    var r = { added: 0, upgraded: 0, kept: 0, missed: 0, bad: 0, full: [] };
    String(text).replace(/^﻿/, '').split(/\r?\n/).forEach(function (line) {
      if (!line.trim()) return;
      var p = parseLine(line, day);
      if (p === 'missed') { r.missed++; return; }
      if (typeof p === 'string') { r.bad++; return; }
      r[upsertSession(log, p.date, p.entry)]++;
      if (p.entry.kind === 'full') r.full.push({ day: p.entry.day, date: p.date });
    });
    return r;
  }

  root.IERMLog = { RANK: RANK, sessionsOf: sessionsOf, setSessions: setSessions, upsertSession: upsertSession,
    removeSession: removeSession, exportLines: exportLines, parseLine: parseLine, importText: importText };
})(typeof window !== 'undefined' ? window : globalThis);
