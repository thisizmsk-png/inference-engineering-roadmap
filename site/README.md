# Learner app

An offline companion to the course. Open `site/index.html` in a browser, straight from disk.
No server, no account, no network: everything you record stays in this browser's local
storage. The Markdown pages in `days/` remain the source of truth and work without it.

## What it does

- **Today**: the day you are on. A *Today's materials* card at the top opens every link the
  day uses; each step is a card with its own Open button, checkbox and timer, and the step
  you are on is highlighted. A progress bar shows steps and minutes done. A step's read-along
  notes (key ideas, code to try, what to watch for) sit inside its card: open for the step you
  are on, one click away for the others. Every code block has a Copy button.
- **Start session**: a guided mode that walks one screen at a time through the materials,
  recall, each step, the exercise, the self-check and logging the day.
- **I did the minimum viable day**: one tap logs a bad day so the streak survives.
- **Streaks and the never-miss-twice rule**: logging anything keeps the streak; after a missed
  day, Today asks for at least the minimum viable day.
- **Flashcards and Review**: recall and self-check questions are cards. Rate each Easy or Hard;
  Easy pushes it further out (3, 7, 21, then 60 days), Hard brings it back tomorrow.
- **Keyboard**: press `?` for the shortcuts (`j`/`k` steps, `x` tick, `t` timer, `o` open,
  `s` session, `n`/`p` stages). They can be switched off in that list.
- **Course map**: every day as a cell, by phase and week, with status shown by shape and text.
- **Projects**: acceptance criteria you can tick off. Where a project's CPU-only table maps an
  alternate to a criterion, a second box, *Met on the CPU-only path*, labels that credit
  **CPU alternate**; criteria without a mapped alternate (a design doc, a peer review) never get it.
- **Glossary**: linked terms open a short definition in place.
- **Search**: full text across days, projects and the glossary.
- **Progress**: ten-week calendar, log history, back-filling a missed log, export and import
  of everything as JSON, and a light/dark/system theme choice.
- **Work log**: *Download log (log.jsonl)* writes your study log in the format of
  `logs/schema.json`, the same file `node tools/log.mjs` keeps in `logs/<your-handle>/`.
  *Import log.jsonl* merges one back in: per date the best result wins (full day over minimum
  viable day), nothing is removed, and "missed" lines are skipped. A date can hold several
  lessons (a catch-up day doing R1 and R2): each keeps its own line, minutes and details.
  Tests for this logic, including a round trip through the command-line tool:
  `node --test site/test/logcore.test.mjs`.

## Tests

Node tests, from the repository root: `node --test site/test/logcore.test.mjs site/test/course-data.test.mjs`.
Browser tests: serve the repository root (`python3 -m http.server`) and open
`/site/test/scroll-focus.html` (code blocks stay reachable by keyboard after resize and zoom) or
`/site/test/cpu-alt.html` (CPU alternate credit only where it is mapped; clears saved progress
for that origin). Each page prints PASS or FAIL lines.

## Rebuilding the data

`site/data/course.js` is generated from the Markdown. After changing course content, run
from the repository root:

```sh
node tools/build.mjs     # also refreshes nav blocks and COURSE-MAP.md
node tools/check.mjs     # validates content, links and that site/ makes no network requests
```

Both use only the Node standard library.

## Your data

Progress is stored under the key `ierm.progress.v1`. Clearing site data in your browser
erases it, so export a backup from Progress now and then. Browsers keep separate storage for
`file://` pages and for a hosted copy, so use one of them consistently or move your data
with export and import.
