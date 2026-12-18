# Contributing

Thank you for helping. The course is only useful if it is correct and followable, so the bar
for changes is the same bar the course sets for its learners: evidence.

## What helps most

1. **Corrections.** A wrong number, a broken command, a claim that disagrees with the primary
   source. Include the source (URL, section and the date you read it).
2. **Followability reports.** A day that took far longer than its minutes, a step that
   assumed something not yet taught, an exercise with no clear "done when". Say which day,
   what you expected and what happened.
3. **Better sources.** A more primary or more current source for an existing claim.
4. **Tested solutions.** Running one of the *untested* PyTorch, CUDA or Triton solutions on
   real hardware and reporting the result (or fixing it).

## Rules for content

- Follow [FORMAT.md](FORMAT.md) for day, phase and project files; run the checker described
  there before opening a change.
- Write original explanations. Do not paste text from books, courses or paywalled articles.
  Link to them with a chapter or section pointer instead.
- Every external link uses `https://` and carries `accessed YYYY-MM-DD` on the same line.
- Keep each day inside its time budget: step minutes must add up to the day's minutes.
- Do not change a day's position in the sequence without updating every `builds_on` that
  points at it.
- Keep code small, standard-library-first and runnable. State the compiler or Python version
  you tested with.
- No personal data, no secrets, no model weights in the repository.

## Licensing of contributions

By contributing you agree that prose you contribute is licensed under CC BY 4.0 and code
under the MIT License, as described in [LICENSE](LICENSE).
