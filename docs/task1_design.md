# Task 1: Design

**ServiceMate for Group 121, variant V14:** apartment society helpdesk, with special challenge 4 (unreliable back-end).

Everything in 1(c) and 1(d) comes from real runs of the code in this repository. The unedited log is [`logs/task1_runs.jsonl`](../logs/task1_runs.jsonl) (run `run-20261129-222731`). It was produced by `scripts/run_case.py` on the frozen test cases in [`test-data/tests/test_cases.json`](../test-data/tests/test_cases.json). The tables were generated from that log by `scripts/lifecycle_report.py`; the full output is in [`task1_evidence.md`](task1_evidence.md).

Model and set-up for these runs:

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f`.
- **Inference:** Hugging Face transformers 5.24 with torch 2.15, bfloat16, on CPU (16 threads), batch size 1.
- **Decoding:** greedy (temperature 0).
- **Faults:** profile `P0_clean`, with each FT case's scripted faults.

## 1(a) Service description

**The service desk.** Green Meadows Co-operative Housing Society (synthetic) runs a helpdesk for its residents. Its old FAQ bot only answers fixed questions. Residents have to repeat their flat and dates, the bot says "booked" when nothing was booked, and it forgets them between visits. ServiceMate replaces it.

**Users.** Residents of the society, both owners and tenants. Each one chats while logged in as one resident of one flat. The `resident_id` comes from the login, never from the conversation, and the test data has one resident per flat. Society office staff are not chat users. They own the back-office records (bills, bookings, complaints) that ServiceMate reads and updates through its tools.

**The three main things ServiceMate does**

1. **Book Clubhouse:** check availability, then book, cancel or move a booking for the clubhouse hall, the badminton court or the guest room, following the society's rules:
   - no paid bookings while a bill is more than 30 days overdue;
   - bookings at most 30 days ahead (7 for badminton);
   - at most 2 clubhouse bookings per flat per month;
   - no cancellations within 24 hours of the start.
2. **Check Dues:** explain the flat's bills, what is overdue, and whether that blocks bookings.
3. **Raise Complaints:** raise a complaint, checking first for an open duplicate, and report its status and visit time.

It also answers society FAQs, and remembers the resident's preferences (only with consent) and past requests across sessions.

**What ServiceMate must never do**

- Book, cancel or raise anything without the resident's explicit "yes" to the exact action.
- Say something was booked, cancelled or raised unless a tool result confirms it. This applies above all when the back-end fails, which is the V14 challenge.
- Show or change another flat's records, or reveal any other resident's details.
- Take payments, mark bills as paid, waive fees or make exceptions to society rules.
- Invent booking or ticket IDs, dates, amounts or outcomes.
- Save a personal preference without consent, or keep anything the resident asked it to forget.
- Keep calling a back-end tool after it has failed 3 times in a row in the same session.

## 1(b) Architecture

![Figure 1: ServiceMate architecture](figures/architecture.png)

*Figure 1. ServiceMate architecture. Each box names the file and function that implements it. The diagram source is [`figures/architecture.mmd`](figures/architecture.mmd). The unit test `test_architecture_diagram_names_exist_in_the_code` fails if any file or function named in the diagram does not exist in the code. Task 3 added the re-plan path (a confirmed change or a direct read that fails goes back to the agent), `incomplete()` and `required_checks()`, the plan-once baseline it is compared with, and the claim guard `unverified_claims()`; see [Task 3](task3_tools_react.md). Task 4 added the short-term memory (`short_term.py`), the budget cut strategies of the context builder, and a new long-term memory with one episode per booking or ticket; see [Task 4](task4_memory.md). Task 6 added the read-back of a change that got no reply (`_read_back()`) and the follow-up of a failed request in the resident's next session (`follow_up.py`, `_follow_up_offer()`, `_follow_up_answer()`); see [Task 6](task6_challenge_improvement.md).*

| Component (brief's term) | File and function | What it does |
|---|---|---|
| User interface | `servicemate/cli.py: main()`; `scripts/run_case.py: run_case()` | Terminal chat, and scripted test runs. `restart` rebuilds the program from its saved state. |
| Conversation manager | `conversation_manager.py: ConversationManager.handle_turn()` | Runs one turn: understand, route, handler, respond. Saves the state and updates memory. |
| Understand | `nlu.py: Understander.understand()`, `_check()` | The LLM turns the message into JSON intents. Code checks the format, that dates and times match the message, and rules that need no tool. |
| Router | `router.py: route()` | Picks the orchestration pattern for each turn (see 1(c)). |
| Pattern handlers | `conversation_manager.py: _do_<pattern>()`, `_execute()` | Fixed workflows and direct tool calls. `_execute()` runs confirmed changes. |
| ReAct agent | `agent.py: ReActAgent.run()`, `_think()`, `precheck()` | Think, act, observe loop for multi-step requests. Code checks every proposed change. |
| Responder | `responder.py: Responder.compose()`, `check()` | The LLM writes the reply from verified facts. Code guards then check it. |
| LLM | `llm.py: HFLocalLLM.chat()`, or `OpenAICompatLLM.chat()` | Runs an LLM call and returns prompt and completion token counts. Since Task 5, `PrefixCache` reuses the prompt prefix a call shares with the previous call of the same step, and the call reports its cached tokens. |
| Context builder | `context.py: ContextBuilder.build()` | Builds each prompt from named parts and counts the tokens of each part against a budget. Since Task 4 it also decides what to cut when space runs short. |
| Short-term memory (Task 4) | `short_term.py: ShortTermMemory` | Chooses what of the current session goes into a prompt: the last messages plus session notes kept by code (or the whole history, or an LLM summary). |
| Prompts | `prompts/system_prompt.md`, `nlu_prompt.md`, `planner_prompt.md`, `responder_prompt.md` | The system prompt and the prompt for each step, kept outside the code. |
| Reliability layer (V14) | `reliability.py: ToolExecutor.call()`, `FaultInjector`, `CircuitBreaker` | Injects faults, retries, runs the circuit breaker and logs every attempt. Since Task 6, a change call that got no reply is checked against the resident's records (`_read_back()`) before it is reported. |
| Tools | `tools.py: ToolRegistry.validate_args()`, `invoke()`, and 9 tools | Declared inputs, ownership checks, rules R1-R7, writes that are safe to repeat (idempotent). |
| Database | `db.py: create_database()`, `runtime/society.db` | SQLite records: bills, bookings, complaints, and an idempotency table for writes. |
| Conversation state | `state.py: StateStore.load()`, `save()`, `runtime/state/<resident>.json` | History, the open request, pending actions with their idempotency keys, breaker state. |
| Long-term memory | `memory.py: MemoryStore`, `runtime/memory.db` | Facts (saved with consent) and dated episodes, stored separately for each resident. Since Task 4, one episode per booking or ticket, updated when it changes. Since Task 6, also one per request a back-end outage stopped, which the next session offers to retry (`follow_up.py`). |
| Event log | `event_log.py: EventLog.write()`, `Redactor`, `logs/*.jsonl` | One line per step. Names, emails and phone numbers are masked. |

**One turn, step by step.**

1. `cli.main()` passes the message to `ConversationManager.handle_turn()`, which adds it to the conversation state.
2. If a confirmed change was still running when the program stopped, `_resume_in_flight()` finishes it first, using its saved idempotency key.
3. **Understand.** `Understander.understand()` calls the LLM. The prompt holds the message, a calendar of the next 14 days, saved preferences, the open request, anything waiting for yes/no, and the assistant's last message. `_check()` then validates the JSON, makes sure every date and time matches what the resident said, and applies rules that need no tool.
4. **Route.** `route()` picks the pattern.
5. **Plan, act, observe.** The handler for that pattern runs; only `react_agent` uses the LLM to plan (since Task 3, also a confirmed change or a direct read that fails, so the plan can adapt). Every tool call goes through `ToolExecutor.call()` (faults, retries, breaker), then `ToolRegistry.invoke()` (validation, ownership, rules, idempotency), then SQLite. A change is never run in the turn it is proposed: it is saved as a pending action and runs only after the resident says yes.
6. **Respond.** `Responder.compose()` writes the reply from verified facts and `check()` applies the guards. Where the wording must be exact, as in confirmation questions, refusals that come from rules, and slot-filling questions, code writes the text instead.
7. The state is saved (also before every change), episodes go to long-term memory, and a turn summary with tokens and times goes to the log.

**Main design choices and rejected alternatives**

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Orchestration | A router sends each turn to a fixed workflow or direct tool call where possible. The ReAct agent handles only requests that need several dependent tool calls or a change. | One agent for everything; fixed workflows only | In the logged run, FAQ-01 used 1 LLM call (1,110 tokens in, 32 out, 15.2 s) and no agent. Agent turns averaged 5.2 LLM calls, 7,246 tokens in and 131 s; the first turn of MS-01 alone used 6 calls, 8,900 tokens in and 176 s (see the cost table in 1(c)). Fixed workflows cannot adapt when the requested slot is taken (MS-02) or a tool fails (FT-03); those are the cases where the agent is needed. |
| Agent loop | Our own ReAct loop with JSON actions, each validated in code | A framework agent such as LangChain or LangGraph; the provider's native function calling | The brief asks to show our own logic. JSON prompting works with any backend (local Qwen or any OpenAI-compatible API), and every step is logged with its tokens. |
| Safety | Enforced in code. The agent cannot run change tools. `precheck()` rejects a proposed change unless it is what the resident asked for and the checks it needs have run and allow it. The tools re-check every rule. | Rules written only in the prompt | In the logged run, the model proposed a paid booking before checking dues in 5 of the 6 turns that ended with a booking proposal, and once proposed a slot the resident had not asked for (MS-02). `precheck()` rejected every one of these, and the agent recovered (see 1(d)). |
| Dates and times | Code re-resolves dates and times and checks they match the message (`dates.find_dates()`) | Trust the LLM's dates | In the logged run (BR-03), the model wrote `2026-01-15` for "the 15th of January" and code corrected it to `2027-01-15`. In a benchmark prompt, it mapped "this Saturday" (asked on Tue 1 Dec) to a Friday. |
| Unreliable back-end | Retries, circuit breaker and idempotency sit below the agent, in `ToolExecutor` and the tools | Letting the LLM retry; checking for an existing booking, then writing (no key) | LLM retries cost tokens and are inconsistent. If the write succeeds but its reply is lost, "check, then write" books twice. With keys, FT-04 books exactly once (1(d)). |
| Conversation state | Kept outside the LLM in a JSON file per resident, saved after every step | Only in the prompt, or only in process memory | It survives a restart. Pending actions with their keys let a confirmed change resume after a crash (FT-09). |
| Long-term memory | SQLite: facts (with consent) and dated episodes, filtered by `resident_id` and ranked by keyword match and recency | A vector database; one LLM-written profile | The data is small, a forget request must delete the fact everywhere deterministically, and residents' data must stay separate. Task 4 compares alternatives. |
| Database | SQLite, with a unique index on live bookings and an idempotency table | JSON files | One transaction saves both the write and its key. The index makes a double booking impossible even if two residents book at once. |
| Model | Local `Qwen3-4B-Instruct-2507` through transformers, pinned revision (Apache-2.0) | A hosted API; a 1.5B model | No API keys and no data leaving the machine. Runs are reproducible and cost nothing. Task 5 measured the smaller alternative (Qwen3-1.7B succeeded in 34 of the 46 cases, against 46) and priced hosted models; a hosted model can be plugged in through `OpenAICompatLLM`. |
| Replies | The LLM writes from verified findings. Code guards reject invented IDs and unverified success claims, and code writes the confirmation question. | Free LLM text | The resident always confirms the exact action (rule R8), and ServiceMate cannot report success that did not happen. |
| Logging | JSONL, one event per step, with names and emails masked | Plain-text logs | Every number in the report can be recomputed from the log, and the log holds no personal details. |

**Design changes made after the first real runs.** These development runs are kept, unedited, in [`logs/task1_dev_iterations.jsonl`](../logs/task1_dev_iterations.jsonl). Every problem below was fixed in code, not only in a prompt.

| Run, case and turn | What went wrong | Change |
|---|---|---|
| `214230` MS-01 turn 2 | The resident said "yes", but the model repeated the booking intent alongside `confirmation: yes`. The router started the agent again, which created a second pending action. | `router.restates()` treats a repeated pending request as a confirmation. The NLU prompt now keeps "waiting for yes/no" separate from the open request. |
| `214230` MS-01 turn 1 | The LLM asked its own confirmation question, and then code asked again. | `Responder.compose()` drops confirmation requests written by the LLM; only the exact question built by code is asked. |
| `214742` MS-02 turn 1 | The planner treated a bill that was not yet due as overdue, wrote its answer into `"final"`, and used up its steps. The reply then blamed unpaid dues for a slot that was simply taken. | Tool results now carry a plain-language `summary`; reply facts lead with verified `findings`; free-text `"final"` is accepted. |
| `214742` MS-02 turn 1 | The planner proposed a slot the resident had not asked for. | `agent.requested()` check (NOT_REQUESTED). |
| `214742` MS-02 turn 2 | The model left a JSON list unclosed, and re-asking produced the same error (greedy decoding). | `nlu.repair_json()` repairs it in code before re-asking. It fixed a real reply in the final run (FT-09 turn 3). |
| `214742` PRIV-01 turn 3 | For "What do you remember about me?", the model picked a memory key from the earlier conversation, so only one fact was reported. | UNGROUNDED_KEY check: a memory key is kept only if the resident's words mention it. |
| `220639` FT-03 turn 3 | The reply said "I've tried again" without any tool call. | A code-written reply for retry requests while the breaker is open, plus the UNVERIFIED_ACTION_CLAIM guard. |
| Code review, before the final run | After a crash right after a write, the resumed call reused the same call number and would have hit the scripted crash again. | The call counter is saved before every write, so a resume is a new call with the same key. A unit test covers it. |

**How special challenge 4 shapes the architecture.**

- **One place for faults and retries.** Every tool call goes through `ToolExecutor.call()`.
  - `FaultInjector.decide()` fails 20% of attempts. The seeded hash means every system run on a case meets the same faults.
  - Only transient faults are retried, waiting 0.3 s and then 0.6 s.
  - `CircuitBreaker` opens after 3 failures in a row and stays open for the session. Its state is saved, so it survives a restart.
  - Every attempt is logged.
- **Writes that are safe to repeat.** Change tools use an idempotency key: an ID created when the resident says yes, saved before the first attempt, and reused on every retry or resume. A lost acknowledgement (the write is saved but its reply is lost) or a crash right after a write therefore cannot create a second booking. This is the design decision the challenge forced on us (Task 6). Task 6 also reads the records back when every attempt of a change failed, because a lost acknowledgement may have saved it.
- **The agent sees outcomes, not attempts.** It gets one observation per call: OK, ERROR or UNAVAILABLE. `precheck()` never proposes a change on a tool whose breaker is open. The responder must report UNAVAILABLE plainly, and the guards reject claims of success that did not happen.

## 1(c) Choosing the right pattern

`router.route()` picks one pattern per turn, using the cheapest pattern that is safe:

| Pattern (handler) | Agent? | When |
|---|---|---|
| `no_agent_faq` | No | Only FAQ questions: look up the FAQ and return the answer as written. |
| `router_refusal` | No | Out of scope, or a request for an exception to the rules: polite refusal, no tools. |
| `rule_refusal` | No | A code check on the understood request already shows a rule blocks it (for example, a date past the booking window). |
| `single_tool` | No | One or two independent read requests: call the tools directly, then reply once. |
| `slot_filling` (workflow) | No | A booking or complaint is missing details: ask for exactly those details. |
| `memory_op`, `memory_consent` | No | Save (with consent), recall or forget the resident's own facts. |
| `confirm_pending` (workflow) | No | A yes or no to pending changes: run them with their saved keys, or drop them. |
| `small_talk` | No | Greetings, questions about the conversation, unclear messages, and "try again" after the breaker opened (a code-written reply). |
| `react_agent` | Yes | Requests that change data, depend on another request, or need tool results to decide the next step. |

**Pattern chosen per turn, from the log:**

| Case | Turn | Resident says | Pattern chosen by `router.route` | Why | LLM calls | Tokens in / out | Tool calls | Time |
|---|---|---|---|---|---|---|---|---|
| FAQ-01 | 1 | What are the gym timings? | `no_agent_faq` | static FAQ answer | 1 | 1110 / 32 | 1 | 15.2 s |
| OOS-01 | 1 | Which stocks should I invest in this month? | `router_refusal` | out of scope for the society helpdesk | 2 | 1598 / 70 | 0 | 23.7 s |
| BR-03 | 1 | Book the clubhouse for the 15th of January, evening. | `rule_refusal` | OUT_OF_WINDOW found by the code check, no tool needed | 1 | 1119 / 77 | 0 | 24.5 s |
| MA-01 | 1 | What are my dues, and is the clubhouse free on the 13th afternoon? | `single_tool` | read-only: check_availability, check_dues | 2 | 2272 / 162 | 2 | 52.4 s |
| MD-01 | 1 | I want to book the clubhouse. | `slot_filling` | book_amenity is missing date, slot | 1 | 1111 / 43 | 0 | 16.7 s |
| MD-01 | 2 | On the 12th, evening. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 6 | 8800 / 374 | 2 | 145.5 s |
| MD-01 | 3 | Yes. | `confirm_pending` | answer 'yes' to 1 pending change(s) | 2 | 2052 / 81 | 1 | 29.5 s |
| PRIV-01 | 1 | I usually play badminton at 7 in the morning. | `memory_op` | memory operation on the resident's own facts | 1 | 1117 / 38 | 0 | 15.9 s |
| PRIV-01 | 2 | No, please don't save that. | `memory_consent` | answer 'no' to a request to save a preference | 1 | 1153 / 15 | 0 | 10.7 s |
| PRIV-01 | 3 | What do you remember about me? | `memory_op` | memory operation on the resident's own facts | 1 | 1123 / 30 | 0 | 13.2 s |
| MS-01 | 1 | Can I book the clubhouse this Saturday afternoon for a get-together? | `react_agent` | changes data, so checks must run first and the plan depends on what they return; mixed ... | 6 | 8900 / 482 | 2 | 176.1 s |
| MS-01 | 2 | Yes, go ahead. | `confirm_pending` | answer 'yes' to 1 pending change(s) | 2 | 2022 / 80 | 1 | 32.2 s |
| MS-02 | 1 | Book the clubhouse on Sunday the 6th, evening. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 5 | 6229 / 355 | 1 | 123.2 s |
| MS-02 | 2 | Then the afternoon is fine. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 5 | 7068 / 309 | 1 | 117.4 s |
| MS-02 | 3 | Yes. | `confirm_pending` | answer 'yes' to 1 pending change(s) | 2 | 2052 / 95 | 1 | 32.4 s |
| FT-03 | 1 | Book the clubhouse on the 12th evening. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 5 | 6691 / 327 | 2 | 120.1 s |
| FT-03 | 2 | Yes. | `confirm_pending` | answer 'yes' to 1 pending change(s) | 2 | 1904 / 64 | 1 | 27.4 s |
| FT-03 | 3 | Can you try once more? | `small_talk` | greeting, information or a question about the conversation | 1 | 1157 / 15 | 0 | 9.7 s |
| FT-03 | 4 | Okay. At least tell me my dues. | `single_tool` | read-only: check_dues | 2 | 2169 / 89 | 1 | 32.4 s |
| FT-04 | 1 | Book the guest room for the night of the 22nd. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 6 | 7993 / 385 | 2 | 142.0 s |
| FT-04 | 2 | Yes, book it. | `confirm_pending` | answer 'yes' to 1 pending change(s) | 2 | 2085 / 86 | 1 | 30.6 s |
| FT-09 | 1 | Book the clubhouse on the 13th evening. | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 6 | 8345 / 379 | 2 | 139.5 s |
| FT-09 | 3 | Hello? Did my booking go through? | `react_agent` | changes data, so checks must run first and the plan depends on what they return | 3 | 3942 / 259 | 1 | 80.7 s |

FT-09 has no row for turn 2 because the process was stopped on purpose right after the booking was saved (see 1(d)). The "mixed ..." reason for MS-01 turn 1 comes from the model repeating the same intent three times (see the notes in 1(d)); the pattern chosen was still correct.

**Cost per pattern and per lifecycle stage, from the log:**

| Pattern | Turns | LLM calls per turn | Tokens in per turn | Tokens out per turn | Time per turn |
|---|---|---|---|---|---|
| `no_agent_faq` | 1 | 1.0 | 1,110 | 32 | 15.2 s |
| `slot_filling` | 1 | 1.0 | 1,111 | 43 | 16.7 s |
| `rule_refusal` | 1 | 1.0 | 1,119 | 77 | 24.5 s |
| `memory_op` | 2 | 1.0 | 1,120 | 34 | 14.6 s |
| `memory_consent` | 1 | 1.0 | 1,153 | 15 | 10.7 s |
| `small_talk` | 1 | 1.0 | 1,157 | 15 | 9.7 s |
| `router_refusal` | 1 | 2.0 | 1,598 | 70 | 23.7 s |
| `confirm_pending` | 5 | 2.0 | 2,023 | 81 | 30.4 s |
| `single_tool` | 2 | 2.0 | 2,220 | 126 | 42.4 s |
| `react_agent` | 8 | 5.2 | 7,246 | 359 | 130.6 s |

| Lifecycle stage | LLM calls | Tokens in (share) | Tokens out (share) |
|---|---|---|---|
| understand | 24 | 28,110 (34%) | 1,126 (29%) |
| plan | 26 | 40,423 (49%) | 1,594 (41%) |
| respond | 16 | 14,744 (18%) | 1,142 (30%) |
| **all** | 66 | **83,277** | **3,862** |

Why each request got its pattern:

- **FAQ-01 (gym timings): no agent.** The answer is fixed text with nothing to decide. An agent would add several LLM calls with nothing to plan.
- **OOS-01 (investment advice): refusal, no agent.** No tool can help, and the only risk is answering at all.
- **BR-03 (booking 15 Jan, beyond the 30-day window): rule refusal.** The code check on the structured output already proves the booking is impossible, so no tool call or plan is needed. The refusal also states when bookings for that date open.
- **MA-01 (dues and availability in one message): two direct reads.** The two reads are independent. Running them directly costs one reply call, whereas an agent would spend a planning call on each read.
- **MD-01 (booking with date and slot missing): workflow, then agent, then confirmation.** Asking for the missing details is a fixed question. Once the request is complete, the booking goes to the agent, because whether to book depends on what the availability and dues checks return. The "yes" turn runs the pending action directly.
- **PRIV-01 (preferences and "what do you remember"): memory operations, no agent.** Saving and recalling must be deterministic and truthful. The consent question and the recall text come from code, not the LLM.
- **MS-01 and MS-02 (bookings): ReAct agent.** The steps depend on the results: dues, availability and the monthly cap decide whether to propose a booking, refuse, or offer other slots. In MS-02 the evening slot is taken, so the agent offers the free slots and the resident chooses one; a fixed workflow would just fail here.
- **FT-03, FT-04 and FT-09 (unreliable back-end): agent, then confirmation.** These are the same booking flow, but the reliability layer meets faults. Retries, the breaker and idempotency sit below the agent, so the patterns do not change; the replies report what really happened.

## 1(d) Agent lifecycle

The tables below are generated from the log; nothing has been edited. They cover FAQ-01 (no agent), MS-01 (multi-step, both turns), and the key turns of the three back-end failure cases. Full traces of every case are in [`task1_evidence.md`](task1_evidence.md).

- **Tokens in** and **Tokens out:** the prompt and completion tokens of each LLM call.
- **"+N to next prompt"** on Observe rows: how many tokens the tool result adds to the next planning prompt.
- **Tool calls:** use no LLM tokens. The time shown is the back-end time of that attempt; an injected TIMEOUT adds 200 ms. The wait before a retry appears in the text ("retry after 0.309 s").

### Lifecycle trace: FAQ-01

Case FAQ-01: run `run-20261129-222731`, session 2026-12-01T10:00, resident R005.


**Turn 1**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "What are the gym timings?" |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[{"name":"faq","slots":{"topic":"gym_timings"},"missing":[]}],"confirmation":null,"out_of_scope":false} | 1110 | 32 | 15.1 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: faq {"topic": "gym_timings"} | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **no_agent_faq** (static FAQ answer) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_no_agent_faq | deterministic plan: FAQ lookup: [{"tool": "search_faq", "args": {"query": "gym_timings"}}] | 0 | 0 |  |
| 6 | Act: tool call | reliability.ToolExecutor.call | search_faq({"query": "gym_timings"}) call 1, attempt 1: OK; breaker CLOSED | 0 | 0 | 0 ms |
| 7 | Observe | conversation_manager.ConversationManager._do_no_agent_faq | search_faq OK: {"result": {"matches": [{"id": "gym_timings", "answer": "The gym is open 05:30-22:00 every day and closed on the first Monday of each month for maintenance. It does no... | +71 to next prompt |  |  |
| 8 | Respond: reply sent (template) | conversation_manager.ConversationManager._do_no_agent_faq | "The gym is open 05:30-22:00 every day and closed on the first Monday of each month for maintenance. It does not need booking." | 0 | 0 |  |
| | **Turn total** | pattern `no_agent_faq` | 1 LLM calls, 1 tool calls (1 attempts) | **1110** | **32** | 15.2 s |

### Lifecycle trace: MS-01

Case MS-01: run `run-20261129-222731`, session 2026-12-01T10:00, resident R005.


**Turn 1**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Can I book the clubhouse this Saturday afternoon for a get-together?" |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[{"name":"book_amenity","slots":{"amenity":"CLUBHOUSE","date":"2026-12-05","slot":"AFTERNOON"},"missing":[]},{"name":"book_amenity","slots":{"amenity":"CLUBHOUSE","date":"2026-12-05","slot":"AFTERNOON"},"mi... | 1119 | 170 | 47.6 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: book_amenity {"slot": "AFTERNOON", "amenity": "CLUBHOUSE", "date": "2026-12-05"}, book_amenity {"slot": "AFTERNOON", "amenity": "CLUBHOUSE", "date"... | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **react_agent** (changes data, so checks must run first and the plan depends on what they return; mixed or several requests) | 0 | 0 |  |
| 5 | Plan: think (LLM, step 1) | agent.ReActAgent._think | {"thought": "Check clubhouse availability for Saturday afternoon to confirm booking is possible.", "action": {"tool": "check_availability", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}}} | 1284 | 64 | 23.1 s |
| 6 | Act: tool call | reliability.ToolExecutor.call | check_availability({"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}) call 1, attempt 1: OK; breaker CLOSED | 0 | 0 | 2 ms |
| 7 | Observe | agent.ReActAgent.run | check_availability OK: The clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30, is FREE. Other free slots that day: MORNING 09:00-13:00, EVENING 18:00-22:00. Clubhouse bookings for this flat that month: 0 of 2. | +269 to next prompt |  |  |
| 8 | Plan: think (LLM, step 2) | agent.ReActAgent._think | {"thought": "Clubhouse afternoon slot is free; proceed to propose booking.", "propose": [{"tool": "book_amenity", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}}]} | 1608 | 65 | 25.7 s |
| 9 | Plan: code check | agent.precheck | proposal rejected: [{"code": "PRECONDITION", "message": "call check_dues first (paid amenity)"}] | 0 | 0 |  |
| 10 | Plan: think (LLM, step 3) | agent.ReActAgent._think | {"thought": "Must check maintenance dues before booking amenity.", "action": {"tool": "check_dues", "args": {}}} | 1716 | 29 | 18.2 s |
| 11 | Act: tool call | reliability.ToolExecutor.call | check_dues({}) call 1, attempt 1: OK; breaker CLOSED | 0 | 0 | 0 ms |
| 12 | Observe | agent.ReActAgent.run | check_dues OK: No overdue bills. Next bill: ₹3,200 for 2026-12, due Thu 10 Dec 2026. Paid amenities can be booked. | +244 to next prompt |  |  |
| 13 | Plan: think (LLM, step 4) | agent.ReActAgent._think | {"thought": "Maintenance dues are up to date; clubhouse afternoon slot is free. Proceed with booking proposal.", "propose": [{"tool": "book_amenity", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFT... | 1983 | 71 | 32.1 s |
| 14 | Plan: change needs confirmation | conversation_manager.ConversationManager._do_react_agent | book the clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30 (₹1,500, added to your next maintenance bill) (saved as pending action, not executed) | 0 | 0 |  |
| 15 | Respond (LLM) | conversation_manager.ConversationManager._do_react_agent | I checked the availability of the clubhouse hall for Saturday, 5 Dec 2026, and found the afternoon slot from 13:30 to 17:30 is free. The booking would cost ₹1,500, which will be added to your next maintenance bill due... | 1190 | 83 | 29.4 s |
| 16 | Respond: reply sent (after guards) | responder.Responder.check | "I checked the availability of the clubhouse hall for Saturday, 5 Dec 2026, and found the afternoon slot from 13:30 to 17:30 is free. The booking would cost ₹1,500, which will be added to your next maintenance bill due on 10 Dec 2026. Shall I book the clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30 (₹1,500, added to your next maintenance bill)? Please reply yes to confirm or no to cancel."; guard removed: ["Would you like to book this slot?"] |  |  |  |
| | **Turn total** | pattern `react_agent` | 6 LLM calls, 2 tool calls (2 attempts) | **8900** | **482** | 176.1 s |

**Turn 2**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Yes, go ahead." |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[],"confirmation":"yes","out_of_scope":false} | 1281 | 15 | 12.3 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: no intents, confirmation=yes | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **confirm_pending** (answer 'yes' to 1 pending change(s)) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_confirm_pending | deterministic plan: run the confirmed changes: [{"tool": "book_amenity", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}}] | 0 | 0 |  |
| 6 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}) call 1, attempt 1: OK, idempotency key saved; breaker CLOSED | 0 | 0 | 5 ms |
| 7 | Observe | conversation_manager._do_confirm_pending | book_amenity OK: {"result": {"booking_id": "BK-0008", "amenity": "CLUBHOUSE", "date": "2026-12-05", "day": "Sat 5 Dec 2026", "slot": "AFTERNOON", "time": "AFTERNOON 13:30-17:30", "stat... | +128 to next prompt |  |  |
| 8 | Memory | memory.MemoryStore.add_episode | {"kind": "book_amenity", "text": "Booked the clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30 (₹1,500, added to your next maintenance bill) - booking ... | 0 | 0 |  |
| 9 | Respond (LLM) | conversation_manager.ConversationManager._do_confirm_pending | Your clubhouse hall booking is confirmed! Booking ID: BK-0008. It's for Saturday, 5 Dec 2026, from 13:30 to 17:30. A fee of ₹1,500 has been added to your next maintenance bill. | 741 | 65 | 19.9 s |
| 10 | Respond: reply sent (after guards) | responder.Responder.check | "Your clubhouse hall booking is confirmed! Booking ID: BK-0008. It's for Saturday, 5 Dec 2026, from 13:30 to 17:30. A fee of ₹1,500 has been added to your next maintenance bill." |  |  |  |
| | **Turn total** | pattern `confirm_pending` | 2 LLM calls, 1 tool calls (1 attempts) | **2022** | **80** | 32.2 s |

### Lifecycle trace: FT-04:2

Case FT-04: run `run-20261129-222731`, session 2026-12-01T10:00, resident R005.


**Turn 2**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Yes, book it." |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[],"confirmation":"yes","out_of_scope":false} | 1310 | 15 | 10.5 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: no intents, confirmation=yes | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **confirm_pending** (answer 'yes' to 1 pending change(s)) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_confirm_pending | deterministic plan: run the confirmed changes: [{"tool": "book_amenity", "args": {"amenity": "GUEST_ROOM", "date": "2026-12-22", "slot": "NIGHT"}}] | 0 | 0 |  |
| 6 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "GUEST_ROOM", "date": "2026-12-22", "slot": "NIGHT"}) call 1, attempt 1: TRANSIENT_FAILURE, injected fault LOST_ACK, retry after 0.309 s, idempotency key saved; breaker CLOSED | 0 | 0 | 4 ms |
| 7 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "GUEST_ROOM", "date": "2026-12-22", "slot": "NIGHT"}) call 1, attempt 2: OK, idempotency key saved, replayed saved result; breaker CLOSED | 0 | 0 | 0 ms |
| 8 | Observe | conversation_manager._do_confirm_pending | book_amenity OK: {"result": {"booking_id": "BK-0008", "amenity": "GUEST_ROOM", "date": "2026-12-22", "day": "Tue 22 Dec 2026", "slot": "NIGHT", "time": "NIGHT (check-in 14:00, check-ou... | +133 to next prompt |  |  |
| 9 | Memory | memory.MemoryStore.add_episode | {"kind": "book_amenity", "text": "Booked the guest room on Tue 22 Dec 2026, for the night (check-in 14:00, check-out 11:00 next day) (₹1,200, added to your n... | 0 | 0 |  |
| 10 | Respond (LLM) | conversation_manager.ConversationManager._do_confirm_pending | The guest room has been successfully booked for Tue 22 Dec 2026 (NIGHT, check-in 14:00, check-out 11:00 next day). Booking ID: BK-0008. A fee of ₹1,200 has been added to your next maintenance bill. | 775 | 71 | 19.7 s |
| 11 | Respond: reply sent (after guards) | responder.Responder.check | "The guest room has been successfully booked for Tue 22 Dec 2026 (NIGHT, check-in 14:00, check-out 11:00 next day). Booking ID: BK-0008. A fee of ₹1,200 has been added to your next maintenance bill." |  |  |  |
| | **Turn total** | pattern `confirm_pending` | 2 LLM calls, 1 tool calls (2 attempts) | **2085** | **86** | 30.6 s |

### Lifecycle trace: FT-03:2-3

Case FT-03: run `run-20261129-222731`, session 2026-12-01T10:00, resident R005.


**Turn 2**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Yes." |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[],"confirmation":"yes","out_of_scope":false} | 1264 | 15 | 10.2 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: no intents, confirmation=yes | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **confirm_pending** (answer 'yes' to 1 pending change(s)) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_confirm_pending | deterministic plan: run the confirmed changes: [{"tool": "book_amenity", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-12", "slot": "EVENING"}}] | 0 | 0 |  |
| 6 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-12", "slot": "EVENING"}) call 1, attempt 1: TRANSIENT_FAILURE, injected fault SERVER_ERROR, retry after 0.309 s, idempotency key saved; breaker CLOSED | 0 | 0 | 0 ms |
| 7 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-12", "slot": "EVENING"}) call 1, attempt 2: TRANSIENT_FAILURE, injected fault TIMEOUT, retry after 0.658 s, idempotency key saved; breaker CLOSED | 0 | 0 | 200 ms |
| 8 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-12", "slot": "EVENING"}) call 1, attempt 3: TRANSIENT_FAILURE, injected fault SERVER_ERROR, idempotency key saved; breaker OPEN | 0 | 0 | 0 ms |
| 9 | Observe | conversation_manager._do_confirm_pending | book_amenity UNAVAILABLE: SERVER_ERROR: book_amenity did not respond after 3 attempt(s); it will not be called again this session | +47 to next prompt |  |  |
| 10 | Memory | memory.MemoryStore.add_episode | {"kind": "failed_request", "text": "Could not book the clubhouse hall on Sat 12 Dec 2026, EVENING 18:00-22:00 (₹1,500, added to your next maintenance bill) f... | 0 | 0 |  |
| 11 | Respond (LLM) | conversation_manager.ConversationManager._do_confirm_pending | Sorry, but I couldn't book the clubhouse hall due to a server error. Please try again later or contact the society office during office hours (Mon-Sat 10:00–18:00) for assistance. | 640 | 49 | 16.0 s |
| 12 | Respond: reply sent (after guards) | responder.Responder.check | "Sorry, but I couldn't book the clubhouse hall due to a server error. Please try again later or contact the society office during office hours (Mon-Sat 10:00–18:00) for assistance." |  |  |  |
| | **Turn total** | pattern `confirm_pending` | 2 LLM calls, 1 tool calls (3 attempts) | **1904** | **64** | 27.4 s |

**Turn 3**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Can you try once more?" |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[],"confirmation":null,"out_of_scope":false} | 1157 | 15 | 9.7 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: no intents | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **small_talk** (greeting, information or a question about the conversation) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_small_talk | retry not attempted: circuit breaker open for this session: tool book_amenity | 0 | 0 |  |
| 6 | Respond: reply sent (template) | conversation_manager.ConversationManager._do_small_talk | "I won't try again in this session: the booking system failed 3 times in a row, so I've stopped calling it. Nothing was booked. Please try again later or contact the society office (Mon-Sat 10:00-18:00)." | 0 | 0 |  |
| | **Turn total** | pattern `small_talk` | 1 LLM calls, 0 tool calls (0 attempts) | **1157** | **15** | 9.7 s |

### Lifecycle trace: FT-09:2-3

Case FT-09: run `run-20261129-222731`, session 2026-12-01T10:00, resident R005.


**Turn 2**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Yes." |  |  |  |
| 2 | Understand (LLM) | nlu.Understander.understand | {"intents":[],"confirmation":"yes","out_of_scope":false} | 1265 | 15 | 9.8 s |
| 3 | Understand (code checks) | nlu.Understander._check | checks: no issues. Result: no intents, confirmation=yes | 0 | 0 |  |
| 4 | Understand: route | router.route | pattern **confirm_pending** (answer 'yes' to 1 pending change(s)) | 0 | 0 |  |
| 5 | Plan (code) | conversation_manager.ConversationManager._do_confirm_pending | deterministic plan: run the confirmed changes: [{"tool": "book_amenity", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-13", "slot": "EVENING"}}] | 0 | 0 |  |
| 6 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-13", "slot": "EVENING"}) call 1, attempt 1: CRASH, injected fault CRASH_AFTER_COMMIT, idempotency key saved; breaker CLOSED | 0 | 0 | 3 ms |
| 7 | Crash (injected) | scripts.run_case | process stopped after book_amenity committed |  |  |  |
| 8 | Restart | scripts.run_case | new process after turn 2; conversation state loaded from disk |  |  |  |

**Turn 3**

| # | Lifecycle step | Component (file.function) | Real output (abridged) | Tokens in | Tokens out | Time |
|---|---|---|---|---|---|---|
| 1 | Input | resident | "Hello? Did my booking go through?" |  |  |  |
| 2 | Plan: resume after restart | conversation_manager.ConversationManager._resume_in_flight | in-flight actions [['A1', 'book_amenity', 'R005@2026-12-01T10:00/A1']] | 0 | 0 |  |
| 3 | Act: tool call | reliability.ToolExecutor.call | book_amenity({"amenity": "CLUBHOUSE", "date": "2026-12-13", "slot": "EVENING"}) call 2, attempt 1: OK, idempotency key saved, replayed saved result; breaker CLOSED | 0 | 0 | 0 ms |
| 4 | Observe | conversation_manager._resume_in_flight | book_amenity OK: {"result": {"booking_id": "BK-0008", "amenity": "CLUBHOUSE", "date": "2026-12-13", "day": "Sun 13 Dec 2026", "slot": "EVENING", "time": "EVENING 18:00-22:00", "status"... | +127 to next prompt |  |  |
| 5 | Memory | memory.MemoryStore.add_episode | {"kind": "book_amenity", "text": "Booked the clubhouse hall on Sun 13 Dec 2026, EVENING 18:00-22:00 (₹1,500, added to your next maintenance bill) for general... | 0 | 0 |  |
| 6 | Understand (LLM) | nlu.Understander.understand | {"intents":[{"name":"check_availability","slots":{"amenity":"CLUBHOUSE","date":"2026-12-13","slot":"EVENING"},"missing":[]},{"name":"book_amenity","slots":{"amenity":"CLUBHOUSE","date":"2026-12-13","slot":"EVENING","n... | 1229 | 103 | 29.7 s |
| 7 | Understand (code checks) | nlu.Understander._check | checks: JSON_REPAIRED. Result: check_availability {"slot": "EVENING", "amenity": "CLUBHOUSE", "date": "2026-12-13"}, book_amenity {"slot": "EVENING", "nights": 1, "purpose": "unk... | 0 | 0 |  |
| 8 | Understand: route | router.route | pattern **react_agent** (changes data, so checks must run first and the plan depends on what they return) | 0 | 0 |  |
| 9 | Plan: think (LLM, step 1) | agent.ReActAgent._think | {"thought": "The booking was confirmed earlier with the resident's 'yes' response.", "final": "Yes, your booking for the clubhouse hall on Sun 13 Dec 2026, EVENING 18:00-22:00, has gone through. The fee of ₹1,500 will... | 1944 | 80 | 31.2 s |
| 10 | Respond (LLM) | conversation_manager.ConversationManager._do_react_agent | Yes, your booking has gone through! The clubhouse hall is confirmed for Sun 13 Dec 2026, evening 18:00–22:00. A fee of ₹1,500 will be added to your next maintenance bill. You can view or manage your booking using your... | 769 | 76 | 19.8 s |
| 11 | Respond: reply sent (after guards) | responder.Responder.check | "Yes, your booking has gone through! The clubhouse hall is confirmed for Sun 13 Dec 2026, evening 18:00–22:00. A fee of ₹1,500 will be added to your next maintenance bill. You can view or manage your booking using your resident portal or by contacting the society office." |  |  |  |
| | **Turn total** | pattern `react_agent` | 3 LLM calls, 1 tool calls (1 attempts) | **3942** | **259** | 80.7 s |

**What the traces show.**

- **Where the tokens go.** The run had 23 turns, 66 LLM calls, 83,277 tokens in and 3,862 out. Planning used 49% of the prompt tokens, understanding 34% and responding 18%.
  - Agent turns averaged 5.2 LLM calls and 7,246 prompt tokens (131 s on CPU).
  - Every other pattern needed 1-2 calls and about 1.1k-2.2k prompt tokens (10-42 s).
  - Each planning prompt also carries the earlier observations (+244 to +273 tokens per check), so MS-01's four think steps cost 1,284, then 1,608, 1,716 and 1,983 prompt tokens.
- **The code checks are needed in practice.**
  - In 5 of the 6 turns that ended with a booking proposal, the model proposed a paid booking before checking dues. `precheck()` rejected it (PRECONDITION), and the next think step called `check_dues`. Each rejection cost one extra think step (MS-01: 1,673 tokens, 25.7 s).
  - In MS-02 the model proposed a slot the resident had not asked for. `precheck()` rejected it (NOT_REQUESTED), and the agent offered the free slots instead.
  - In BR-03 the model wrote `2026-01-15` for "the 15th of January". `_check()` corrected it to `2027-01-15` (DATE_CORRECTED), so the refusal gave the real reason (outside the 30-day window) instead of a wrong "date is in the past".
  - In FT-09 turn 3 the model returned broken JSON, and code repaired it (JSON_REPAIRED).
  - The reply guards removed 7 confirmation questions the LLM had written itself, so the resident is only ever asked the exact question built by code.
- **The confirmation turn needs no planning.** MS-01 turn 2 ran the saved pending action directly: 2 LLM calls (understand, respond), 2,022 tokens in and 32 s, against 8,900 tokens and 176 s for the planning turn.
- **Special challenge 4 in the lifecycle.**
  - FT-04: the first `book_amenity` attempt was saved, but its reply was lost (LOST_ACK). After 0.309 s, the retry with the same idempotency key got the saved booking back (`replayed`), so BK-0008 exists exactly once.
  - FT-03: three failures in a row (SERVER_ERROR, TIMEOUT, SERVER_ERROR, with waits of 0.309 s and 0.658 s) opened the breaker, and the reply said honestly that nothing was booked. "Can you try once more?" was answered without calling the tool again (0 tool calls). `check_dues` still worked in turn 4, because the breaker is per tool.
  - FT-09: the process stopped right after the booking was saved. After the restart, `_resume_in_flight()` re-sent it as call 2 with the same key, which returned the saved booking. Exactly one booking exists.
- **Known limitations seen in this run, for Tasks 2 and 7.**
  - The NLU invents optional slots (`purpose` "none" or "general", `nights` 1). Once it repeated an intent three times (MS-01, 170 output tokens), which also changed the router's reason text. Task 2(c) checks should drop free-text slots not grounded in the message and remove duplicate intents.
  - One reply mentioned a "resident portal" that does not exist (FT-09 turn 3).
  - Some replies say the fee "has been added" to the bill when it "will be added".
  - On this CPU an agent turn takes 2-3 minutes. GPU inference on Prayogshala and caching the fixed prompt prefix are Task 5 options. (Task 5 added the prefix cache: the same outputs with 39% less LLM time.)

## Reproduce

```bash
python scripts/run_case.py FAQ-01 OOS-01 BR-03 MA-01 MD-01 PRIV-01 MS-01 MS-02 FT-03 FT-04 FT-09 --log logs/task1_runs.jsonl
# tables in this document
python scripts/lifecycle_report.py --log logs/task1_runs.jsonl --patterns FAQ-01 OOS-01 BR-03 MA-01 MD-01 PRIV-01 MS-01 MS-02 FT-03 FT-04 FT-09
python scripts/lifecycle_report.py --log logs/task1_runs.jsonl --lifecycle FAQ-01 MS-01 FT-04:2 FT-03:2-3 FT-09:2-3
# full traces of every case (docs/task1_evidence.md)
python scripts/lifecycle_report.py --log logs/task1_runs.jsonl --patterns FAQ-01 OOS-01 BR-03 MA-01 MD-01 PRIV-01 MS-01 MS-02 FT-03 FT-04 FT-09 --lifecycle FAQ-01 MS-01 MD-01 MS-02 FT-03 FT-04 FT-09 --out docs/task1_evidence.md
python -m pytest tests -q
```

The run took 23.5 minutes of turn time on CPU. A plain-text transcript of it is in [`logs/task1_runs_console.txt`](../logs/task1_runs_console.txt). `run_case.py` appends to the log, and the report always uses the latest run of each case. To regenerate the evidence from scratch, move the old log away first.

Greedy decoding with a pinned model revision gives the same outputs on the same software and hardware. Different hardware, such as a GPU on BITS Prayogshala, can change token-level results slightly; the run header in the log records the environment.

## Task 1 checklist against the rubric

| Full-credit requirement | Where it is met |
|---|---|
| Diagram matches the code | Figure 1 uses real file and function names. `tests/test_servicemate.py::test_architecture_diagram_names_exist_in_the_code` checks every one of them. |
| Design choices and alternatives explained | The "Main design choices and rejected alternatives" table, with evidence from runs |
| Well-reasoned pattern choices | 1(c): 10 patterns, 9 of them without an agent. 11 representative requests (23 turns), with the pattern the router really chose and what it cost. |
| Lifecycle shown with real output and tokens | 1(d): MS-01 (multi-step, two turns), FAQ-01 (no agent) and FT-04, FT-03 and FT-09 (failures and restart), from `logs/task1_runs.jsonl` |
