# Content format

This is the contract between the course content (`days/`, `projects/`, `exercises/`, root
Markdown files) and the tools that build the learner app (`site/`) and the navigation blocks.
Every rule below renders cleanly on GitHub as plain Markdown. If a file follows this page,
`node tools/check.mjs` passes and `node tools/build.mjs` can build the site from it.

Run both from the repository root:

```sh
node tools/check.mjs          # validate content, links, anchors, continuity, site/ offline
node tools/build.mjs          # write nav blocks, COURSE-MAP.md and site/data/course.js
node tools/build.mjs --dry    # report what would change, write nothing
```

## 1. Files and identity

| What | Where | Identity |
|---|---|---|
| Ramp-up days | `days/00-ramp-up/R01.md` … `R10.md` | `id: R1` … `R10` |
| Course days | `days/<NN-phase-slug>/day-001.md` … `day-180.md` | `id: 1` … `180` |
| Phase overview | `days/<NN-phase-slug>/README.md` | `phase: <n>` |
| Projects | `projects/P1-<slug>.md` … | `id: P1` … |
| Glossary | `GLOSSARY.md` | one `### Term` per entry |
| Course map | `COURSE-MAP.md` | **generated, do not edit** |

Tools find day files by their `id`, not by name or folder, so files can move. The order of
the course is always R1 … R10, then 1 … 180. No gaps, no duplicates.

## 2. Day front matter

Every day file starts with a YAML block. Only this flat subset is supported: `key: value`
on one line, strings unquoted or in double quotes, lists inline as `[a, b]`. No nesting, no
multi-line values.

```yaml
---
id: 12
phase: 1
week: 2
title: Pointers, arrays and the memory they point at
minutes: 90
min_minutes: 20
builds_on: [10, 11]
project: P1
tags: [c, memory]
---
```

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | `R1`–`R10` or `1`–`180` |
| `phase` | yes | integer; ramp-up is `0` |
| `week` | yes | integer; ramp-up is `0`, course weeks are `1`–`26` |
| `title` | yes | short, sentence case, no trailing full stop, no emoji |
| `minutes` | yes | planned length of the full day |
| `min_minutes` | yes | length of the minimum viable day (normally 15–30) |
| `builds_on` | yes | earlier day ids this day depends on; `[]` for R1 |
| `project` | no | project id this day advances, e.g. `P1` |
| `tags` | no | lowercase topic tags, used by search |

## 3. Day body

After the front matter, in this order:

```markdown
# Day 12 · Pointers, arrays and the memory they point at

<!-- nav:top:start -->
<!-- nav:top:end -->

## Outcome
## Before you start      (optional)
## Recall
## Steps
## Exercise
## Minimum viable day
## Self-check
## Project milestone     (only if `project` is set)
## Sources
## Carry forward

<!-- nav:bottom:start -->
<!-- nav:bottom:end -->
```

- **H1** is exactly `# Day <id> · <title>` (ramp-up: `# Day R3 · <title>`), with a middle dot
  `·` (U+00B7) and the same title as the front matter.
- **The H2 headings are fixed words**, so every day has the same anchors on GitHub and in the
  app: `#outcome`, `#before-you-start`, `#recall`, `#steps`, `#exercise`,
  `#minimum-viable-day`, `#self-check`, `#project-milestone`, `#sources`, `#carry-forward`.
  Every section is required except `Before you start` and `Project milestone`. Use H3 and below freely inside a section.
- Leave the two nav marker pairs **empty**. The generator owns everything between
  `start` and `end` and never touches anything outside them.

### Outcome

One or two sentences, starting with what the learner can do afterwards
("You can explain…", "You have a program that…").

### Recall

Two quick questions on **earlier** days, answered from memory before today's work starts
(retrieval practice). Same syntax as the self-check below: a bold `Q<n>.` paragraph, then the
answer in `<details>`. End each question with a link to the day it comes from. Recall
questions join the app's spaced-review queue together with the self-check.

```markdown
## Recall

**Q1.** What does `-Wall` turn on? ([Day R2](../00-ramp-up/R02.md))

<details>
<summary>Answer</summary>

The common compiler warnings.

</details>

**Q2.** …
```

Day R1 has nothing earlier to recall: its Recall section is one plain sentence instead
(for example "Nothing to recall yet; this is the first day."). Every other day has exactly 2.

### Steps

An ordered sequence of task-list items. Each step starts with a bold label carrying its
number and minutes. Anything indented under a step (sub-bullets, code, links) belongs to it.

```markdown
## Steps

- [ ] **Step 1 · 15 min** Read the chapter on pointer arithmetic in the C reference.
- [ ] **Step 2 · 40 min** Write `walk.c`: allocate an array, print each element's address.
  - Compile with `-Wall -Wextra -g`.
  - Explain the gap between consecutive addresses in one sentence.
- [ ] **Step 3 · 20 min** Do the exercise below.
- [ ] **Step 4 · 15 min** Answer the self-check from memory, then open the answers.
```

- Numbers start at 1 and increase by 1. Minutes are whole numbers.
- Step minutes add up to the front-matter `minutes` (the checker allows ±10%).
- Between 3 and 7 steps. Readers on GitHub tick boxes in their own fork; the app
  tracks the same steps locally.

#### Materials in steps

A learner never scrolls to Sources to find what a step means. Every step that uses something
outside the page links it **inline, in that step**, at the words where it is needed. Sources
stays as the bibliography (with access dates); the step is where the click happens.

1. **Link the material inline.** Link text names the work *and the exact part*: lecture number
   and title, chapter or §, section heading, page range or timestamp.
2. **Link the deepest URL that exists**: the section anchor (`#…`), the chapter's own page, a
   video timestamp (`?t=754` or `&t=754`), or `#page=N` for a PDF.
3. **Say what to do with it and where to stop**: a verb, the scope and a stop point ("read only
   §2.2", "watch 12:30 to 25:00", "type every command as you go", "skip the exercises").
4. **List the same page in Sources.** The step URL's host and path (query and `#fragment`
   ignored) must match a Sources entry, which carries `accessed YYYY-MM-DD`. Do not repeat the
   access date in the step.
5. **Link the repository too**: starter files in `exercises/`, and `[exercise](#exercise)` or
   `[self-check](#self-check)` when a step points at a section of the same day.
6. **Print-only books**: link the publisher's page for the book (also in Sources) and give the
   chapter and pages in the link text.

```markdown
- [ ] **Step 1 · 15 min** Open [The Missing Semester, lecture 1 "Course overview + the shell"](https://missing.csail.mit.edu/2020/course-shell/) and read from [Using the shell](https://missing.csail.mit.edu/2020/course-shell/#using-the-shell) to the end of [Connecting programs](https://missing.csail.mit.edu/2020/course-shell/#connecting-programs), typing every command. Skip the exercises for now.
- [ ] **Step 3 · 10 min** Write a `.gitignore`; for the pattern syntax read [Pro Git §2.2, "Ignoring Files"](https://git-scm.com/book/en/v2/Git-Basics-Recording-Changes-to-the-Repository#_ignoring), only that subsection.
```

Not like this: "Work through the shell lecture of MIT's Missing Semester" with the link only
under Sources, or "Read chapter 4 of the book" with no link.

**Converting an existing day, mechanically:** for each step, find the material it names in
Sources; turn that name into a link with a precise pointer (rules 1 and 2); add the scope and
stop point (rule 3); if the deep URL has a different path from the Sources entry, add it to
Sources as well (rule 4). Then run `node tools/check.mjs --partial`: every step still missing a
link is listed by file and line.

**What the checker flags** (an error, or a warning with `--partial`):

- a step that tells the learner to *read, re-read, watch, work through, skim, study, listen
  to, go through* or *follow along with* something, at the start of a clause, and links
  nothing (your own work is exempt: "re-read your notes", "read the output");
- a step that names a work listed in Sources (for example "Missing Semester", "Best Practices
  Guide") without linking that site inline;
- a step that links an external page Sources does not list.

**What the generator does with it:** `node tools/build.mjs` collects every material the steps
link (one line per page per step) into a **Today's materials** list at the end of the
`nav:top` block, so a reader on GitHub sees all of the day's clickable materials under the
title. The learner app shows the same materials as a card with one-click Open buttons and an
Open button on each step.

#### Read-along step bodies

A step that reads, watches or builds something carries a short body indented under it, so the
learner can follow along without leaving the step. The step line stays one sentence: the verb,
the linked material with its precise pointer, and the stop point (the rules above). The body
adds what to notice, something to type, and the usual mistake.

~~~markdown
- [ ] **Step 2 · 50 min** Write SAXPY with event timing; for the formula read [Best Practices Guide §9.2.2, "Effective Bandwidth Calculation"](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation), that subsection only.
  - **Key ideas**
    - 12 bytes per element: read x, read y, write y.
    - The first launch pays one-off costs; warm up before timing.
  - **Try it:**

    ```cuda
    saxpy<<<grid, block>>>(n, a, x, y);   // warm-up, untimed
    ```
  - **Watch for:** repeated runs change y; check correctness on a separate run.
~~~

- **Labels, in this order, each optional:** `**Key ideas:**` followed by one sentence, or
  `**Key ideas**` followed by 2 to 4 sub-bullets; `**Try it:**` followed by a blank line and one
  fenced code block with a language tag (about 15 lines at most) or one sentence;
  `**Watch for:**` followed by the common mistake in one sentence. Plain sub-bullets (short
  instructions with no label) are still fine.
- **Indentation:** label bullets at 2 spaces, their sub-bullets at 4, and the code fence (both
  fence lines and the code) at 4. Anything less is not part of the step on GitHub.
- **Original words only.** Key ideas are your own summary, never quoted text. Code is your own.
- **Links in the body** follow the same rules as the step line (deep URL, listed in Sources). Put
  the main material on the step line; the body may link a deeper subsection of it.
- **Which steps:** reading, watching and building steps get a body. "Do the [exercise](#exercise)"
  and "[self-check](#self-check)" steps do not need one. The step's minutes include the body.
- **What the tools do:** the checker treats indented code fences as code (so `<<<grid, block>>>`
  and `#include <x>` are fine) and does not read "Watch for" as an instruction to watch
  something. The app shows the body inside the step card, open for the current step and
  collapsed for the others, with a Copy button on each code block.

### Exercise

What to build or solve, and how the learner knows it is done. Optional sub-heading
`### Done when` followed by a task list. Longer starter material lives in `exercises/` and
is linked with a relative link.

### Minimum viable day

What to do on a bad day in `min_minutes` or less: one concrete action that keeps the chain
alive (for example: re-read your notes and answer two self-check questions). Plain prose or
a short list.

### Self-check

The questions that also feed the app's spaced-repetition queue (reviewed after about
1, 3, 7 and 21 days). Three to five per day. Each question is a bold `Q<n>.` paragraph
followed by its answer in a `<details>` block. Keep the blank lines exactly as shown;
GitHub needs them to render Markdown inside `<details>`.

```markdown
## Self-check

**Q1.** Why does `p + 1` advance by four bytes when `p` is an `int *`?

<details>
<summary>Answer</summary>

Pointer arithmetic counts in elements, not bytes. The compiler scales by `sizeof(int)`.

</details>

**Q2.** …
```

### Project milestone

One short paragraph and a relative link to the project section it advances, for example
`[P1 · milestone 2](../../projects/P1-tiny-inference-server.md#milestone-2)`.

### Sources

The bibliography: every work the day uses, including every page a step links inline (see
"Materials in steps"). A list. Every external link carries an access date in the form
`accessed YYYY-MM-DD` on the same line. Books are cited with chapter pointers and no quoted
text. The checker works offline, so it cannot tell whether a page still exists: check new
links in a browser, and when a page moves, add it to `MOVED` in `tools/check.mjs` so the old
address is flagged everywhere.

```markdown
- [CUDA Programming Guide §2.3.4.1, "Coalesced Global Memory Access"](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#writing-cuda-kernels-coalesced-global-memory-access), accessed 2026-12-18
- Book: *Inference Engineering* (Philip Kiely), chapter 4, the part on batching.
```

### Carry forward

The last section. One line that says what today hands to tomorrow and links to the next
day's file. The checker verifies that the link points at the next day in course order (the
last day links to the course map or a capstone page instead).

```markdown
## Carry forward

Tomorrow, [Day 13 · Pointer aliasing](day-013.md), uses today's `walk.c` to show why aliasing blocks vectorisation.
```

## 4. Glossary links

Link a term to its glossary entry the first time it appears on a day:

```markdown
The [KV cache](../../GLOSSARY.md#kv-cache) grows with every generated token.
```

On GitHub this is a normal link. In the app it becomes an inline definition popover.

`GLOSSARY.md` has one H3 per term, followed by a one- to three-sentence definition in
plain prose (no lists). The anchor is GitHub's slug of the heading: lowercase, spaces to
`-`, punctuation dropped (`### KV cache` → `#kv-cache`, `### TTFT (time to first token)` →
`#ttft-time-to-first-token`).

```markdown
### KV cache

Stored key and value tensors from earlier tokens, so each new token attends to them
without recomputing them.
```

## 5. Phase overview (`days/<NN-phase-slug>/README.md`)

```yaml
---
phase: 1
title: C and C++ for systems work
weeks: [1, 4]
---
```

Then `# Phase 1 · C and C++ for systems work`, one paragraph on why the phase exists, and
an empty `<!-- phase-days:start -->` / `<!-- phase-days:end -->` pair; the generator writes
the day table there.

## 6. Projects (`projects/P<n>-<slug>.md`)

```yaml
---
id: P1
title: A tiny inference server
phase: 4
weeks: [14, 16]
---
```

Then `# P1 · A tiny inference server`, a short brief, then any number of
`## Milestone <n>` sections, then exactly one acceptance list. Each criterion must be
checkable by the learner (a test passes, a number is measured, a file exists).

```markdown
## Acceptance criteria

- [ ] `make test` passes with no warnings.
- [ ] p50 and p99 latency for 1, 8 and 32 concurrent requests are recorded in `RESULTS.md`.
```

Optional `## CPU-only path`: how to meet GPU criteria without a GPU. To let learners claim
**alternate credit** for a criterion, give the section a table whose first header cell names the
criterion (`| GPU criterion | CPU alternate | Label |`), with one row per acceptance criterion in
the same order; write `none` in the alternate cell where there is no alternate. The app offers
*Met on the CPU-only path* only on rows with an alternate. Prose without such a table explains the
CPU route but grants no alternate credit. The checker errors when the row count differs from the
number of criteria.

## 7. Marker blocks the generator fills

| Marker pair | Where | Generator writes |
|---|---|---|
| `<!-- nav:top:start -->` / `<!-- nav:top:end -->` | every day, under the H1 | breadcrumb (Course map › Phase › Week), previous / next, time and builds-on, then **Today's materials** |
| `<!-- nav:bottom:start -->` / `<!-- nav:bottom:end -->` | every day, last lines | previous / up / next |
| `<!-- phase-days:start -->` / `<!-- phase-days:end -->` | phase READMEs | table of the phase's days |
| `<!-- start-here:start -->` / `<!-- start-here:end -->` | `README.md` (optional) | the first-week path and a link to the map |

Rules for markers: each on its own line, each pair at most once per file, never nested.
Do not write inside them; the next build overwrites it. Write anything you like outside them.

## 8. Style rules the checker enforces

- No emoji in headings. No raw HTML other than `<details>`, `<summary>` and `<br>`.
- Relative links only for files in this repository; every link and `#anchor` must resolve.
- External links use `https://` and carry `accessed YYYY-MM-DD`. Exception: links inside
  Steps take their date from the matching Sources entry, and the generated blocks copy them.
- Steps link their materials inline ("Materials in steps", §3).
- No images that load from outside the repository.
