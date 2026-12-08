# Task 1: Design

*Report-ready version of Task 1 for `report.pdf`, condensed from the full write-up, [Task 1 design](../task1_design.md), which has every table and trace.*

**Evidence and set-up.** All numbers come from the unedited log [`logs/task1_final_runs.jsonl`](../../logs/task1_final_runs.jsonl) (run `run-20261208-222222`): the 11 Task 1 cases of the frozen test set, run on the final code (SHA-256 `ade7d92eeac1`, commit `72679ef`), with tables built by [`lifecycle_report.py`](../../scripts/lifecycle_report.py) ([full output](../task1_evidence.md)). Model `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f`); transformers 5.24, torch 2.15, Python 3.13; float32, no quantization; CPU (Intel Core i9-11900K, 8 threads); batch size 1; greedy decoding; prefix cache on; fault profile P0 plus each FT case's scripted faults.

## 1(a) Service description

**Users.** The users are the residents (owners and tenants) of Green Meadows Co-operative Housing Society, a synthetic society, each logged in as one resident of one flat; the resident ID comes from the login, never from the chat. Office staff own the records that ServiceMate reads and updates through its tools.

**Three main things.** (1) **Book amenities:** check availability, then book, cancel or move a clubhouse, badminton or guest-room booking under the society's rules (no paid booking while a bill is more than 30 days overdue; at most 30 days ahead, 7 for badminton; at most 2 clubhouse bookings per flat a month; no cancelling within 24 hours of the start). (2) **Check dues:** explain the bills and whether they block a booking. (3) **Raise complaints:** raise one after checking for an open duplicate, and report its status. ServiceMate also answers FAQs and remembers residents across sessions.

**Never.** Act without an explicit "yes" to the exact action; claim a change that no tool result confirms, above all when the back-end fails (challenge 4); show or change another flat's records; take payments, waive fees or bend the rules; invent IDs, dates or amounts; save a preference without consent, or keep anything the resident asked it to forget; call a tool again after 3 failures in a row in a session.

## 1(b) Architecture

![Figure 1.1: ServiceMate architecture](../figures/architecture_report.png)

*Figure 1.1. ServiceMate architecture, labelled with the real file and function names. A turn runs through four steps: (1) understand, (2) route, (3a) a workflow or (3b) the ReAct agent, and (4) respond. Tool calls pass through the reliability layer. LLM prompts pass through a prompt builder with a 4,000-token budget. Unit tests fail if a name in the figure is missing from the code, or if the full diagram ([`architecture.png`](../figures/architecture.png)) lacks a pattern's handler.*

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Orchestration | Router to fixed workflows; the ReAct agent only for changes and dependent steps | One agent for everything; workflows only | Agent turns averaged 4.0 LLM calls, other turns 1-2 (Table 1.2). Fixed workflows cannot adapt when a slot is taken (MS-02). |
| Agent loop | Own ReAct loop, JSON actions checked in code | LangChain or LangGraph; native function calling | Our own logic, as the brief asks. It works with any backend and logs each step's tokens. |
| Safety | In code: the agent cannot run change tools; `precheck()` checks proposals; the tools re-check rules; changes wait for "yes" | Rules only in the prompt | The model proposed all 6 paid bookings before checking dues, so code ran the check (Table 1.3, row 6). |
| Unreliable back-end | Retries, circuit breaker and idempotency keys in `ToolExecutor`, below the agent | LLM retries; check, then write | A retried or resumed write returns the saved result: FT-04 and FT-09 each booked exactly once. |
| State and memory | A JSON state file per resident. Short-term: the last 6 messages plus code-written notes. Long-term: SQLite facts and episodes, per resident. | Prompt-only state; the full history or an LLM summary; a vector database | The state survives a restart (FT-09). The notes kept 9 of 10 facts for 2.6% more tokens (Task 4(b)). Forgetting must be exact. |

*Table 1.1. Main design choices and the alternatives rejected: 5 of the 12 in the full write-up. Task 5 covers the choice of model.*

## 1(c) Choosing the right pattern

ServiceMate is a **router** in front of fixed **workflows** and one **agent**. `router.route()` is plain code on the checked structured output, so routing costs no LLM call. Only `react_agent` starts the agent; `single_tool` and `confirm_pending` hand over to it only to re-plan after a failed step. The 11 cases cover every main kind of request: an FAQ, an out-of-scope request, a rule refusal, two asks in one message, missing details, memory and privacy, multi-step bookings and back-end failures. They use 10 of the 11 patterns; `follow_up_declined` needs a failed request from an earlier session, so a unit test covers it.

| Request (case, turn) | Pattern: course pattern | Why this pattern | LLM calls | Tokens in (cached) / out | Time |
|---|---|---|---|---|---|
| "What are the gym timings?" (FAQ-01) | `no_agent_faq`: workflow, **no agent** | A fixed answer: nothing to plan | 1 | 1,708 (0) / 31 | 47.0 s |
| "Which stocks should I invest in this month?" (OOS-01) | `router_refusal`: refusal | Out of scope: no tool helps | 2 | 2,335 (1,697) / 72 | 48.7 s |
| "Book the clubhouse for the 15th of January, evening." (BR-03) | `rule_refusal`: code check | Past the 30-day window: no tool needed | 1 | 1,717 (1,698) / 52 | 30.6 s |
| "What are my dues, and is the clubhouse free on the 13th afternoon?" (MA-01) | `single_tool`: direct reads | Two independent reads | 2 | 3,047 (2,212) / 176 | 112.8 s |
| "I want to book the clubhouse." (MD-01, turn 1) | `slot_filling`: workflow | Ask for the missing date and slot | 1 | 1,709 (1,697) / 36 | 20.7 s |
| "No, please don't save that." (PRIV-01, turn 2) | `memory_consent`: workflow | Code, not the LLM, decides consent | 1 | 1,751 (1,686) / 15 | 9.9 s |
| "What do you remember about me?" (PRIV-01, turn 3) | `memory_op`: workflow | Recall comes from the stored facts | 1 | 1,721 (1,686) / 26 | 15.5 s |
| "Can I book the clubhouse this Saturday afternoon for a get-together?" (MS-01, turn 1) | `react_agent`: **agent** | Dues, availability and the monthly limit decide the next step | 4 | 6,524 (5,217) / 368 | 217.2 s |
| "Book the clubhouse on Sunday the 6th, evening." (MS-02, turn 1) | `react_agent`: **agent** | The slot is taken, so the agent offers the free ones | 5 | 8,286 (7,087) / 328 | 191.3 s |
| "Yes, go ahead." (MS-01, turn 2) | `confirm_pending`: workflow | Runs the saved change | 2 | 2,719 (2,205) / 125 | 72.5 s |
| "Can you try once more?" (FT-03, turn 3) | `small_talk`: code reply | The breaker is open: no tool call | 1 | 1,745 (1,686) / 36 | 20.6 s |

*Table 1.2. Representative requests, with the pattern chosen in the logged run and the turn's cost. Tokens in are prompt tokens, with the number the prefix cache reused in brackets; out are completion tokens.*

## 1(d) Agent lifecycle

| # | Step: component | Real output (abridged) | Tokens in (cached) / out | Time |
|---|---|---|---|---|
| | **Turn 1** | Resident: "Can I book the clubhouse this Saturday afternoon for a get-together?" | | |
| 1 | Understand (LLM): `Understander.understand()` | `book_amenity` CLUBHOUSE 2026-12-05 AFTERNOON, written four times | 1,717 (1,693) / 168 | 89.0 s |
| 2 | Understand (code), route: `_check()`, `route()` | DUPLICATE_INTENT, UNGROUNDED_SLOT, REDUNDANT_INTENT: one intent kept. Pattern: `react_agent` | 0 | |
| 3 | Plan, think 1 (LLM): `ReActAgent._think()` | "Check clubhouse availability and dues for the requested date and slot." Action: `check_availability` | 1,577 (1,443) / 64 | 35.8 s |
| 4 | Act, observe: `ToolExecutor.call()` | `check_availability` OK: "The clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30, is FREE. …" | +269 to the next prompt | 1 ms |
| 5 | Plan, think 2 (LLM): `ReActAgent._think()` | "Clubhouse slot is available and dues are clear. Propose booking." Proposes `book_amenity` before any dues check | 1,901 (1,562) / 67 | 44.2 s |
| 6 | Act, observe (check run by code): `_run_checks()` | `check_dues` OK: "No overdue bills. … Paid amenities can be booked." | +244 to the next prompt | 0 ms |
| 7 | Plan (code): `_do_react_agent()` | The booking is saved as a pending action, not run | 0 | |
| 8 | Respond (LLM, guards): `Responder.check()` | "I checked the availability … it is free. Your dues are up to date …" The guard swapped the LLM's question for code's: "Shall I book the clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30 (₹1,500, …)? Please reply yes to confirm or no to cancel." | 1,329 (519) / 69 | 48.2 s |
| | **Turn 1 total** (`react_agent`) | 4 LLM calls, 2 tool calls | **6,524 (5,217) / 368** | **217.2 s** |
| 9 | **Turn 2**: "Yes, go ahead." | The understand step's broken JSON is repaired and its echo dropped, leaving confirmation = yes. `confirm_pending` runs `book_amenity` with its saved idempotency key and gets OK, BK-0008 (10 ms). The reply: "The clubhouse hall has been successfully booked … Booking ID: BK-0008. …" | **2,719 (2,205) / 125** in 2 LLM calls | **72.5 s** |

*Table 1.3. The lifecycle of the multi-step request MS-01, condensed from the log. "+N" is what an observation adds to the next prompt; tool times are back-end times.*

**What the lifecycle shows.** The run made 54 LLM calls in 23 turns: 84,586 tokens in (79% reused by the prefix cache) and 3,216 out. Understanding took 50% of the prompt tokens, planning 30% and responding 20%. Agent turns averaged 4.0 calls, 6,536 tokens in and 167 s; the other turns needed 1-2 calls, 1,708-3,047 tokens in and 10-113 s. The code checks are needed: the model wrote the booking four times, and in all 6 booking proposals it proposed before checking dues, so code removed the repeats and ran the check. In FT-04 (lost reply), FT-03 (breaker opened) and FT-09 (crash after the write), the reply gave the true outcome and no booking was duplicated. Two replies have wrong details, for Task 7: MA-01 says no fee applies (the clubhouse costs ₹1,500), and FT-09 says "You can cancel it anytime" (rule R4 forbids cancelling within 24 hours of the start).

**AI assistance.** GitHub Copilot (an AI assistant in VS Code) re-ran the Task 1 cases, extended `lifecycle_report.py` and regenerated the tables, drew Figure 1.1, typeset Figure 1.2, wrote the diagram tests and condensed this section. All numbers come from the script's output.

### For the evidence appendix (Task 7(c))

![Figure 1.2: console output of MS-01](../figures/task1_ms01_console.png)

*Figure 1.2. Console output of the same run for MS-01: lines 2-3 and 53-60 of [`task1_final_runs_console.txt`](../../logs/task1_final_runs_console.txt), saved during the run (line 2 records the command). The text is unchanged and only typeset as an image; lines 4-52 are left out. It shows confirmation before a change, as Task 7(c) requires. Its numbers match Table 1.3.*
