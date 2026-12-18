# Learner app

An offline companion to the course. Open `site/index.html` in a browser, straight from disk.
No server, no account, no network: everything you record stays in this browser's local
storage. The Markdown pages in `days/` remain the source of truth and work without it.

## What it does

- **Today**: the day you are on. A *Today's materials* card at the top opens every link the
  day uses; each step is a card with its own Open button, checkbox and timer, and the step
  you are on is highlighted. A progress bar shows steps and minutes done.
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
- **Projects**: acceptance criteria you can tick off.
- **Glossary**: linked terms open a short definition in place.
- **Search**: full text across days, projects and the glossary.
- **Progress**: ten-week calendar, log history, back-filling a missed log, export and import
  of everything as JSON, and a light/dark/system theme choice.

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
