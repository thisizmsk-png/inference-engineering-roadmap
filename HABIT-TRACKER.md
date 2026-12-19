# Habit tracker

Six months of part-time study is a habit problem before it is a learning problem. This page
gives the rules the course is built around and a paper version of the tracker. The interactive
tracker is [site/index.html](site/index.html) (offline; nothing leaves your machine), and the
command-line log for a fork is described in [FORKING.md](FORKING.md). Use whichever you will
actually open every day.

## The rules

1. **Same time, same place, same cue.** Pick them before Day R1 and write them down
   (`node tools/log.mjs init` asks for them and keeps them private). "After coffee, at the desk,
   I open the day's file" beats "when I have time".
2. **Never miss twice.** A missed day is normal. Two in a row is the start of quitting, so the day
   after a miss is a minimum viable day at the least.
3. **Minimum viable day.** Every day has one, usually 15–30 minutes. Doing it keeps the chain
   alive without pretending you did the full day: log it as **M**, not **F**. It is not a failure.
4. **Flex Friday.** Every second Friday is for catching up, not for getting ahead.
5. **Sunday review.** Look at the week: study days, days completed, hours, what was hard, what to change. Ten
   minutes, written down.
6. **Track outcomes, not intentions.** Log what you finished (full day, minimum viable day or
   missed), not what you planned.

## Paper tracker

Copy one table per week into `ie-lab/notes/habit.md`. Mark each day **F** (full day),
**M** (minimum viable day), **X** (missed) or **—** (planned rest).

| Week | Mon | Tue | Wed | Thu | Fri | Sat (project) | Sun (review) | Hours | Never missed twice? |
|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

Weekly review prompts, one line each:

- Study days (F + M) out of planned, days completed (F only, as `log.mjs` counts them), and hours
  against about 14.
- The step that took longest compared with its minutes, and why.
- One thing to change next week (time, place, cue, or how you start).
- The next project milestone and its date.

## When you fall behind

- **One to three days behind:** do not skip ahead and do not double up on weekdays. Use the
  next flex Friday, then drop stretch goals, never the core milestones.
- **More than a week behind:** move your calendar, not the material. The day numbers are a
  sequence, not dates; shift every remaining day by the gap and keep going.
- **Stuck on one day:** do its minimum viable day, write the question in your notes, and move on.
  Most blockers resolve a few days later, when the next day uses the same idea.
