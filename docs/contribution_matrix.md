# Contribution matrix: inputs for the team

The brief asks for a table in the report with one row per student: BITS ID, the part they owned, files or functions, links to their commits or pull requests, and the timestamps of their part of the video; "contribution is judged by the substance of the work and the evidence behind it". The table is report section 9 (Table 9.1). This file gives the facts the team needs to fill it in. **No commit may be attributed to anyone who did not make it.**

## The commit history of this folder

`git log --format="%h | %an | %ad | %s" --date=short -- .` from this folder, at the time of writing (before the commit of the checklist work):

| Commit | Author | Date | Message |
|---|---|---|---|
| `facafa1` | Subhendu De | 2026-12-09 | add report |
| `8203ac8` | Subhendu De | 2026-12-08 | Docs: tie Task 3-5 code claims to their commits; add report-ready Task 1 section |
| `465e182` | Subhendu De | 2026-12-08 | Task 1: why the requests are representative; fix cross-references to Task 1 in Tasks 2 to 5 |
| `930357a` | Subhendu De | 2026-12-08 | review task 1 |
| `f13839c` | Subhendu De | 2026-12-08 | review task 1 |
| `72679ef` | Subhendu De | 2026-12-08 | Task 6 — Special challenge and own improvement |
| `b029117` | Subhendu De | 2026-12-08 | Task 5 — Model, cost and reliability |
| `1798651` | Subhendu De | 2026-12-07 | Task 5 — Model, cost and reliability |
| `b93d65f` | Subhendu De | 2026-12-07 | Task 5 — Model, cost and reliability |
| `4e9e872` | Subhendu De | 2026-12-07 | add Task 4 |
| `44f54b2` | Subhendu De | 2026-12-06 | add Task 3 — Tools and ReActy |
| `604b1b2` | Subhendu De | 2026-12-06 | add Task 2 — Prompting and structured output |
| `c6bc199` | Subhendu De | 2026-12-05 | add the nlp assignments and conv ai data |
| `b5801a7` | Subhendu De | 2026-11-29 | add the task 1 - design |

All 14 commits are by one member. The repository therefore shows evidence for one row only. Work the other members did outside git (reviews, test runs, analysis, the video) is not visible in it, and each member is marked on their own evidence. Before the submission each member should make their own work visible: their own commits or pull requests for what they built or changed, and review comments on pull requests for what they reviewed. Then the matrix rows can link to them.

## What each row needs

| Column | What to put in it | Where to find it |
|---|---|---|
| Member, BITS ID | Name and BITS ID (check them on the report's first page) | - |
| Part owned: code; testing; review | The task(s) and component the member owned, what they tested, whose work they reviewed | The "What Task N changed in ServiceMate" table of each task write-up lists every file per task |
| Files or functions | The files or functions they wrote or changed | Their own commits (`git log --author="<name>" --stat -- .`) |
| Commits or PRs | Links to their own commits or pull requests on GitHub | `https://github.com/subhendu-de/WILP-AIML/commit/<hash>` |
| Video | The start and end of their share (mm:ss-mm:ss) | The recording ([`demo_plan.md`](demo_plan.md)) |

The split the test plan proposed (section 12) is in Table 9.1 as a starting point; replace it with what each member actually did. Every member must be able to explain and reproduce the work in their row.
