---
name: clarity-review
description: Use after the test suite is green during a timed coding task, to iteratively check the code against a readability/maintainability/defensibility rubric before a live review. Do not use before the implementation works — this skill assumes a passing test suite going in.
---

# Clarity Review

Run this only once the test suite is green. Never run it against a broken
build.

## Procedure

1. Run the test suite. If anything fails, stop and report — do not
   proceed with review.
2. Read the current diff (or, if there's no useful diff, the changed
   files) against the rubric below.
3. Sort findings into two buckets:
   - `mechanical`: naming, comment wording, dead code, formatting,
     obvious duplication.
   - `decision-level`: anything that would change structure, algorithm,
     schema, or add an abstraction.
4. Apply every `mechanical` finding directly.
5. If there are any `decision-level` findings, stop and present them as a
   list — each with the concrete change and why — and wait for an
   explicit yes/no on each before applying anything.
6. Re-run the test suite. If a fix broke something, revert that specific
   fix and report it rather than continuing.
7. Report whether this pass found anything. Zero findings on a pass means
   the loop is converged — say so explicitly so the caller knows to stop.

## Rubric

- **Readability**: would a junior teammate understand this without it
  being explained to them? Check naming, function size, and structure.
- **Comment quality**: comments explain *why* a non-obvious choice was
  made (algorithm, complexity tradeoff, edge case) — not *what* the code
  does.
- **No unexplained magic**: every threshold, chosen data structure, or
  index has a stated reason somewhere nearby.
- **Requirements coverage in tests**: tests demonstrate the stated
  requirements and their edge cases, not just a happy path.
- **No speculative abstraction**: no dead code, unused parameters, or
  structure built for hypothetical future needs.
- **Complexity is statable**: the time/space complexity of each key
  operation can be given in one sentence.

## Stopping conditions

Stop the loop (don't start another pass) when any of these is true:

- A pass found zero findings.
- The user says stop.
- 8 passes have run, or 20 minutes have elapsed since Phase 2 started —
  whichever comes first. Report the current state instead of continuing
  silently.