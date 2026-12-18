# Studying with a friend

This course is easier to finish with someone else doing it at the same time. This page sets
up a fork, a two-minute daily log, and a shared page where you can see each other's
progress. Everything runs offline with Node and needs nothing installed beyond Node 18 or
newer.

## 1. Fork and clone

1. Fork this repository on GitHub, then clone your fork:

   ```sh
   git clone https://github.com/YOUR-HANDLE/inference-engineering-roadmap.git
   cd inference-engineering-roadmap
   ```

2. Decide how you and your friend share logs. Both ways work without merge conflicts,
   because each learner only ever writes inside their own folder, `logs/<handle>/`.

   | Setup | How | Good when |
   |---|---|---|
   | **One fork each** | Each of you forks; you pull your friend's folder from their fork (section 5) | You want your own copy and your own pace |
   | **One shared fork** | One person forks and adds the other as a collaborator (Settings → Collaborators); both clone it | You want one place to look and one buddy page |

## 2. Set your handle and study habit

```sh
node tools/log.mjs init
```

It asks for your GitHub handle (it becomes your folder name), your start date, whether you
will do the ten ramp-up days first, and the fixed time and place you will study, plus a cue
("After I pour my coffee, I study"). Day R1 asks you to pick these; writing them down makes
the habit stick. Your answers go into `logs/<handle>/profile.json`, and a small `logs/.me`
file (ignored by git) remembers who this clone logs as.

## 3. The daily ritual

1. **Study.** Open the next day (the tracker tells you which) and do the steps in order. On
   a bad day, do its *minimum viable day* instead. It still counts.
2. **Log it.**

   ```sh
   node tools/log.mjs
   ```

   It suggests the next unfinished day and asks: full day, minimum viable day, or missed;
   minutes; what you built (a path in your lab repo or a link); blockers; confidence 1–5;
   and how many self-check questions you got right from memory, such as `3/4`.
3. **Commit and push to your fork.** The tracker prints the exact line, for example:

   ```sh
   git add logs/your-handle && git commit -m "log: 2027-01-04 day R1" && git push
   ```

   In a shared fork, run `git pull --rebase` before `git push`. It never conflicts, because
   nobody else writes in your folder.

Your `logs/<handle>/PROGRESS.md` is rebuilt every time you log. It shows your streak, the
never-miss-twice status, days done out of 190, hours logged against the plan, a bar per
phase, a calendar heatmap, project milestones, weak topics to revisit, and a link to the next
day. [logs/example-learner/PROGRESS.md](logs/example-learner/PROGRESS.md) shows what it looks like.

Other commands:

| Command | What it does |
|---|---|
| `node tools/log.mjs status` | Streak, never-miss-twice, pace and the next day, in the terminal |
| `node tools/log.mjs undo` | Removes your last entry (asks first) |
| `node tools/log.mjs regen` | Rebuilds your PROGRESS.md, for example after editing `log.jsonl` by hand |
| `node tools/log.mjs buddies` | Rebuilds [logs/README.md](logs/README.md), one row per learner |
| `node tools/log.mjs import FILE` | Merges a log downloaded from the learner app (duplicates are skipped) |
| `node tools/log.mjs help` | Every flag, including non-interactive use such as `--outcome mvd --minutes 20` |

Forgot to log yesterday? `node tools/log.mjs --date 2027-01-05` back-fills it.

If you prefer clicking to typing, the learner app (`site/index.html`) records the same
information, and its log export uses the same format as `log.jsonl`
([logs/schema.json](logs/schema.json)). Import that file with `node tools/log.mjs import`, then commit.

## 4. The buddy page

```sh
node tools/log.mjs buddies
```

This writes [logs/README.md](logs/README.md): one row per learner with streak,
never-miss-twice status, days done and this week's days and hours, a "check in on" list of
anyone who missed yesterday, and the blockers people logged this week. Learners are listed
alphabetically. It is a page for checking in on each other, not a leaderboard. A good habit is to
look at it on Sunday, the review day, and message anyone who missed twice in a row with an
offer to do a minimum viable day together.

`logs/README.md` is the one file several people regenerate. If it ever conflicts on a pull,
keep either side and run `node tools/log.mjs buddies` again; it is rebuilt from the
folders every time.

## 5. One fork each: seeing your friend's log

Add your friend's fork as a read-only remote once, then copy their folder in whenever you
want an up-to-date buddy page:

```sh
git remote add buddy https://github.com/FRIEND-HANDLE/inference-engineering-roadmap.git
git fetch buddy
git restore --source buddy/main -- logs/friend-handle
node tools/log.mjs buddies
git add logs/friend-handle logs/README.md && git commit -m "buddies: sync" && git push
```

You never edit their folder, so the next restore just replaces it.

## 6. Getting course updates without conflicts

The course content keeps improving. Pull updates from the original repository whenever you
like. On GitHub, the **Sync fork** button on your fork does this. From the terminal:

```sh
git remote add upstream https://github.com/UPSTREAM-OWNER/inference-engineering-roadmap.git   # once; the repository you forked
git fetch upstream
git merge upstream/main
```

Upstream only changes course files and `logs/example-learner/`; your `logs/<handle>/`
never exists upstream, so merges do not touch it. To keep merges clean:

- Do not edit course files (`days/`, `projects/`, `site/`, `tools/`) in your fork. Keep
  your notes and code in your own lab repository (`ie-lab/`), and link to them from
  the "what I built" field.
- Ticking the step checkboxes in a day file on GitHub *does* edit course files. If you do
  that, expect occasional conflicts on those lines, and resolve them by taking upstream's version
  (`git checkout --theirs days/ && git add days/`). The tracker does not need the checkboxes.

## 7. Privacy

**A public fork makes your log public:** dates you studied, minutes, blockers and
confidence ratings, all in git history. Choose one of these if that is not what you want:

- **Private logs folder.** Run every command with `--dir logs/private`, for example
  `node tools/log.mjs --dir logs/private`. `logs/private/` is ignored by git, so the log
  stays on your machine. Back it up yourself.
- **Logs outside the repository.** Set `IERM_LOG_DIR=$HOME/ie-study-log` in your shell
  profile; every command then reads and writes there.
- **A private repository.** GitHub does not allow making a fork of a public repository private. Instead,
  create a new private repository, push a clone of this course to it, and add your friend as
  a collaborator. Pull course updates with the `upstream` remote in section 6.

Never put secrets, employer details or anything personal in blockers or notes. Use
your GitHub handle, not your real name, as the folder name.

## 8. Optional: logging from your phone

The fork includes a GitHub issue form, **Daily study log**, under the Issues tab, for days
you are away from your laptop. Forks have Issues turned off by default; turn them on under
Settings → General → Features. The issue is only a note. Copy it into the tracker later with
`node tools/log.mjs --date ... --day ...`, then close the issue.
