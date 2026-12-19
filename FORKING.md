# Studying with a friend

This course is easier to finish with someone else doing it at the same time. This page sets
up a fork, a two-minute daily log, and a shared page where you can see each other's
progress. Everything runs offline with Node and needs nothing installed beyond Node 18 or
newer.

**You will need a reviewer.** Two days near the end depend on another person: on Day 154
someone reviews your P5 design doc, and on Day 170 someone reviews your capstone pull
request. Each takes them about an hour. Full P5 and P6 credit needs that review (see
[Peer reviews](#peer-reviews-days-154-and-170)). The reviewer does not have to take the course; a
colleague or mentor who reads code works. Arrange one when you start, not in week 22.
Without one, you can still finish, but those two projects count as provisionally complete.

## 1. Privacy first

Read this before you log anything. **A public fork makes your log public.** Everything you
commit under `logs/<handle>/` is visible to anyone and stays in git history even if you
delete it later. That includes the dates you studied, minutes, what you built, and your
confidence and self-check scores. GitHub does not allow a fork of a public repository to be
private.

The tracker keeps the most personal details out of git by default:

| Detail | Default | To share it |
|---|---|---|
| Study time, place and cue | Kept in `logs/<handle>/private.local.json`, which git ignores | `init --share-habit` |
| Blockers and notes | Kept in `private.local.json`; `log.jsonl` gets an empty string | `init --share-text` |
| Dates, day, minutes, built, confidence, self-check | Committed | Use one of the options below |

`node tools/log.mjs status` on your own machine always shows everything. Running `init` again
changes the sharing choices; the change applies to entries logged from then on.

If you do not want any of your log on GitHub, choose one of these before step 3:

- **Private logs folder.** Run every command with `--dir logs/private`, for example
  `node tools/log.mjs init --dir logs/private`. Git ignores `logs/private/`, so the log
  stays on your machine. Back it up yourself.
- **Logs outside the repository.** Set `IERM_LOG_DIR=$HOME/ie-study-log` in your shell
  profile. Every command then reads and writes there.
- **A private repository instead of a fork.** Create a new private repository, push a clone
  of this course to it, and add your friend as a collaborator. Pull course updates with the
  `upstream` remote from section 7.

Never put secrets, employer details or anything personal in blockers or notes, even private
ones. Use your GitHub handle, not your real name, as the folder name.

## 2. Fork and clone

1. Fork this repository on GitHub, then clone your fork:

   ```sh
   git clone https://github.com/YOUR-HANDLE/inference-engineering-roadmap.git
   cd inference-engineering-roadmap
   ```

2. Decide how you and your friend share logs. Logging never conflicts in either setup,
   because each learner only ever writes inside their own folder, `logs/<handle>/`. The only
   shared file is the buddy page, and section 5 explains how to keep that one clean too.

   | Setup | How | Good when |
   |---|---|---|
   | **One fork each** | Each of you forks; you copy your friend's folder from their fork (section 6) | You want your own copy and your own pace |
   | **One shared fork** | One person forks and adds the other as a collaborator (Settings → Collaborators); both clone it | You want one place to look and one buddy page |

## 3. Set your handle and study habit

```sh
node tools/log.mjs init
```

It first repeats the privacy note from section 1. Then it asks for:

- your GitHub handle, which becomes your folder name
- your start date
- whether you will do the ten ramp-up days first
- the fixed time and place you will study, and a cue ("After I pour my coffee, I study")
- whether to share that habit and your blockers. The default answer is no.

Pick the time and place here, before Day R1, as [HABIT-TRACKER.md](HABIT-TRACKER.md) suggests; writing them down makes the habit stick. A small
`logs/.me` file, which git ignores, remembers who this clone logs as.

## 4. The daily ritual

1. **Study.** Open the next day (the tracker tells you which) and do the steps in order. On
   a bad day, do its *minimum viable day* instead. It still counts.
2. **Log it.**

   ```sh
   node tools/log.mjs
   ```

   It suggests the next unfinished day and asks: full day, minimum viable day, or missed;
   minutes; what you built (a path in your lab repo or a link); blockers; confidence 1–5;
   and how many self-check questions you got right from memory, such as `3/4`. Catching up
   two days in one evening? Log each one; they stay separate entries.
3. **Commit and push to your fork.** The tracker prints the exact line, for example:

   ```sh
   git add logs/your-handle && git commit -m "log: 2027-01-04 day R1" && git push
   ```

   In a shared fork, run `git pull --rebase` before `git push`. That never conflicts, because
   nobody else writes in your folder.

Your `logs/<handle>/PROGRESS.md` is rebuilt every time you log. It shows:

- your streak and never-miss-twice status
- days completed out of 190 (full days only), and study days (every date you logged a full or
  minimum viable day)
- hours logged against the plan
- a bar per phase and a calendar heatmap
- project milestones
- weak topics to revisit
- a link to the next day

[logs/example-learner/PROGRESS.md](logs/example-learner/PROGRESS.md) shows what it looks like. That sample shares everything, because its data is made up.

Other commands:

| Command | What it does |
|---|---|
| `node tools/log.mjs status` | Streak, never-miss-twice, pace and the next day, in the terminal |
| `node tools/log.mjs undo` | Removes your last entry (asks first) |
| `node tools/log.mjs regen` | Rebuilds your PROGRESS.md, for example after editing `log.jsonl` by hand |
| `node tools/log.mjs buddies` | Rebuilds [logs/README.md](logs/README.md), one row per learner (section 5) |
| `node tools/log.mjs import FILE` | Merges a log downloaded from the learner app (sessions already there are skipped) |
| `node tools/log.mjs help` | Every flag, including non-interactive use such as `--outcome mvd --minutes 20` |

Forgot to log yesterday? `node tools/log.mjs --date 2027-01-05` back-fills it.

If you prefer clicking to typing, the learner app (`site/index.html`) records the same
information, and its log export uses the same format as `log.jsonl`
([logs/schema.json](logs/schema.json)). Import that file with `node tools/log.mjs import`, then commit.

## 5. The buddy page

```sh
git pull --rebase
node tools/log.mjs buddies
```

This writes [logs/README.md](logs/README.md). It has:

- one row per learner: streak, never-miss-twice status, days completed, and this week's study days and hours
- a "check in on" list of anyone who missed yesterday
- blockers from the last week, from learners who chose to share them

Learners are listed alphabetically. The page is for checking in on each other, not a
leaderboard. A good habit is to look at it on Sunday, the review day, and message anyone who
missed twice in a row with an offer to do a minimum viable day together.

**One writer.** `logs/README.md` is the only file more than one person could change, so in
a shared fork agree that one person updates it, for example on Sundays. That person always
pulls first. `buddies` refuses to run while your branch is behind its remote, so the page is
always built from everyone's latest logs. Everyone else commits only their own
`logs/<handle>/`. If two people regenerate it anyway and a pull stops on a conflict in
`logs/README.md`, run:

```sh
git checkout --theirs logs/README.md && node tools/log.mjs buddies --force && git add logs/README.md
git rebase --continue      # or git commit, if you used git pull without --rebase
```

The page is rebuilt from the folders every time, so either side's version is fine to start from.

### Peer reviews (Days 154 and 170)

Two days in the course ask you to review your buddy's work and have yours reviewed. P5,
P6 and the [SDE-2 bar](SDE2-LEVEL.md) count these reviews. Your code lives in your lab
repository, `ie-lab/`, not in your fork of this course, so that is where the reviews happen.

- **Day 154:** send your buddy a link to your P5 `DESIGN.md` in your `ie-lab` repository
  and review theirs.
- **Day 170:** open your capstone integration as a pull request in your `ie-lab` repository,
  from a feature branch into its main branch. Add your buddy as a reviewer, or make the
  repository readable and send the link, then review their pull request.

Each review is at least five written comments against
[P6's design-review checklist](projects/P6-capstone.md#design-review-checklist). Answer
every comment, then copy the thread with your answers into the "Review" section of that
project's `DESIGN.md`.

**Record the review status.** Put one line at the top of that "Review" section:

- `Review status: peer-verified by @handle on YYYY-MM-DD` when someone else reviewed it.
- `Review status: provisional (solo) on YYYY-MM-DD` when you used the solo fallback.

**No buddy yet?** Ask on your fork's buddy page, or open an issue in the course repository
saying which day you are on. Until someone answers, follow the solo fallback in
[Day 154, step 6](days/05-serving/day-154.md#steps) or Day 170, step 2. The fallback is
good practice, but it is not a review of your work: it completes the day provisionally,
not the peer-review criterion. Once a reviewer reads your doc or pull request, even weeks later,
answer their comments and change the line to peer-verified. Log the day as usual either
way; the tracker counts days, not review status.

## 6. One fork each: seeing your friend's log

Add your friend's fork as a read-only remote once. Then copy their folder in whenever you
want an up-to-date buddy page:

```sh
git remote add buddy https://github.com/FRIEND-HANDLE/inference-engineering-roadmap.git
git fetch buddy
git restore --source buddy/main -- logs/friend-handle
node tools/log.mjs buddies
git add logs/friend-handle logs/README.md && git commit -m "buddies: sync" && git push
```

You never edit their folder, so the next restore just replaces it. Their private details
never reach you, because they were never committed.

## 7. Getting course updates without conflicts

The course content keeps improving. Pull updates from the original repository whenever you
like. On GitHub, the **Sync fork** button on your fork does this. From the terminal:

```sh
git remote add upstream https://github.com/UPSTREAM-OWNER/inference-engineering-roadmap.git   # once; the repository you forked
git fetch upstream
git merge upstream/main
```

Upstream only changes course files and `logs/example-learner/`. Your `logs/<handle>/` never
exists upstream, so merges do not touch it. Upstream rarely changes `logs/README.md`; if a
merge conflicts there, use the commands at the end of section 5. To keep merges clean:

- Do not edit course files (`days/`, `projects/`, `site/`, `tools/`) in your fork. Keep
  your notes and code in your own lab repository (`ie-lab/`), and link to them from
  the "what I built" field.
- Ticking the step checkboxes in a day file on GitHub *does* edit course files. If you do
  that, expect occasional conflicts on those lines. Resolve them by taking upstream's version
  (`git checkout --theirs days/ && git add days/`). The tracker does not need the checkboxes.

## 8. Optional: logging from your phone

The fork includes a GitHub issue form, **Daily study log**, under the Issues tab, for days
you are away from your laptop. Forks have Issues turned off by default; turn them on under
Settings → General → Features. In a public fork the issue is public, so leave blockers out
unless you want them seen. The issue is only a note. Copy it into the tracker later with
`node tools/log.mjs --date ... --day ...`, then close the issue.
