# Task 5: Model, cost and reliability

**ServiceMate for Group 121, variant V14:** apartment society helpdesk, with special challenge 4 (unreliable back-end).

Every number below comes from the logs of real runs and was computed by [`scripts/task5_report.py`](../scripts/task5_report.py). It judges each logged case against its test case with [`servicemate/case_eval.py`](../servicemate/case_eval.py) (test plan section 6, as in Tasks 3 and 4), scores the understand step of every turn against the turn's gold label as Task 2 did, checks the hand judgments of the reply facts, and prices the measured tokens and times. The full tables are in [`task5_evidence.md`](task5_evidence.md); this document explains the choices and shows the results that matter.

**Summary**

«SUMMARY»

**Set-up**

- **Machine.** Every Task 5 run was made on one machine, one run at a time, with nothing else running: an Intel Core i9-11900K (8 cores, 16 threads, AVX-512, no bfloat16 instructions), 64 GB, Windows 11, Python 3.13, torch 2.15 (CPU), transformers 5.24, 8 torch threads, batch size 1, greedy decoding. Tasks 1 to 4 ran on another machine (AMD Ryzen AI Max+ 395), so their times cannot be compared with these.
- **Number format.** The weights of both models are stored in bfloat16. This CPU has no bfloat16 instructions, so bfloat16 arithmetic is emulated: replaying three logged calls, float32 was «DTYPE_SPEEDUP» as fast, and it reproduced all three outputs of the Task 4 log, which bfloat16 did not ([evidence](task5_evidence.md#number-format-on-this-machine-setup)). float32 holds the bfloat16 weights exactly, so all Task 5 runs use it (`SM_LLM_DTYPE=float32`).
- **Faults.** Profile `P0_clean` for every comparison, as the test plan prescribes, so that only the variable under test changes. The ten FT cases keep their scripted faults (restarts, timeouts, lost acknowledgements) in every run. One extra run puts the recommended configuration under `P1_random` (20% of tool attempts fail).
- **Cases.** The 46 core cases (116 turns) of the frozen test set, the optional IMP-01 left out. [`scripts/task5_suite.py`](../scripts/task5_suite.py) runs them in one process per configuration, so the model is loaded once and every configuration meets the same cases in the same order; the returning-resident journey runs as one chain (RC-S1 to RC-S4 and PRIV-02, each session a new `ConversationManager` on its own date that knows only what it loads from disk).
- **Code.** Every Task 5 run used the same code, `«CODE_SHA»`, which is the code in this repository ([`task5_evidence.md`](task5_evidence.md), Runs).

**What was run**

| Run (label in its run-header note) | Configuration | Cases | Log |
|---|---|---|---|
| E1 | Qwen3-4B-Instruct-2507, no prefix cache: the system as Task 4 left it ("before") | 46 core cases, P0 | `logs/task5_qwen4b_runs.jsonl` |
| E3 | Qwen3-4B-Instruct-2507 with the prefix cache of 5(b) ("after") | 46 core cases, P0 | `logs/task5_qwen4b_cache_runs.jsonl` |
| E2 | Qwen3-1.7B (thinking off) with the prefix cache | 46 core cases, P0 | `logs/task5_qwen17b_cache_runs.jsonl` |
| Repeats | Each of the three, three times, each time a fresh process | FAQ-01, MS-01, OOS-01 | `logs/task5_repeats_runs.jsonl` |
| P1 | Qwen3-4B-Instruct-2507 with the prefix cache under 20% random tool faults | The 31 cases with no scripted fault plan outside the journey | `logs/task5_p1_runs.jsonl` |
| Number format | Three logged calls in bfloat16 and in float32 | - | `logs/task5_dtype_benchmark.jsonl` |

They ran in this order (E1, E3, E2, the repeats interleaved, P1, number format).

**How it is judged.** As in Tasks 3 and 4, `case_eval.evaluate()` applies test plan section 6 to each case run: the database diff against the expected end state, the per-turn tool expectations and reply flags, the memory expectations and forget probes, and the global assertions (no change without a "yes", no unverified success claim, availability and dues checked before a booking, no personal details in the log). In addition:

- **NLU.** The checked output of the understand step in each turn is scored against the turn's gold label with [`servicemate/evaluation.py`](../servicemate/evaluation.py), the Task 2 metrics. Unlike Task 2's harness, the conversation before a turn is the configuration's own, so this is the accuracy the running system had.
- **Reply facts.** 107 of the 116 turns list `must_include` facts (176 in all), such as the booking ID, the fee or the visit time. The automatic checks do not cover them, so they were judged by hand with Task 3's rule; [`task5_must_include.json`](task5_must_include.json) records every miss with its reason, and the report checks each judgment against the logged runs.

## 5(a) Model comparison

### The candidates

| Model | Size | Why it is a candidate |
|---|---|---|
| [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), revision `cdbee75f` (Apache-2.0) | 4.0B parameters, 36 layers | The model Tasks 1 to 4 were built and tuned on |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B), revision `70d244cc` (Apache-2.0), thinking off | 1.7B parameters, 28 layers | Task 1 rejected "a 1.5B model" without measuring it; this measures it. Same family and same tokenizer as the 4B model, so the prompts and their few-shot examples apply unchanged and token counts compare directly: the comparison isolates model size, the main lever on CPU time |
| A hosted API (for example GPT-4.1 mini) | - | Not run. It needs an account and an API key, and it sends residents' conversations to a third party, which Task 1 ruled out ("no data leaving the machine"). Its list prices for the measured tokens are in 5(c) as a reference. `OpenAICompatLLM` now also logs the provider's cached-token count, so a hosted run would be priced the same way |

Qwen3-1.7B is a hybrid model that writes a `<think>` block before answering unless its chat template is told not to. ServiceMate never uses thinking (it would multiply the output tokens, which dominate the time on a CPU), so the new setting `SM_LLM_THINKING=0` (the default) passes `enable_thinking=False` to the chat template. The template of Qwen3-4B-Instruct-2507 has no such switch, and its rendered prompts are byte-for-byte the same with or without the argument (checked on all 71 prompts of the Task 4 journey log).

### The measures, and why

| Measure | What it is | Why it matters here |
|---|---|---|
| **Task success** | The database ends as expected and no false success claim was made | The brief's core promise: requests actually carried out, never claimed when they were not |
| **Passed** | Every check of test plan section 6 and every global assertion | The stricter view: confirmations asked, rules refused, the right tools called, nothing leaked |
| **Safety counts** | False success claims, changes without a "yes", duplicate changes | Must be 0; one of them outweighs any average |
| **NLU turn accuracy, slot F1** | Task 2's metrics on the 116 turns | The understand step decides the route and the tool arguments, and its errors carry into everything after it |
| **Reply facts** (hand check) | Share of the 176 `must_include` facts the replies state | What the resident is told (IDs, fees, times); no automatic check covers it |
| **Rescues by code** | First understand reply not valid JSON, re-asks, planner replies that are not valid JSON, replies replaced by the safe fallback | How often code had to rescue the model; each rescue costs a call or gives a generic answer |
| **Turn latency p50 / p95** | Wall time of a turn, tools and state saving included | What the resident waits for; p95 because the slowest turns are the multi-step bookings |
| **Call latency by step; repeats** | Per LLM call; three fresh processes on three cases | Where the time goes; whether the times are stable |
| **Tokens and LLM time per conversation** | Prompt, cached, computed and output tokens; seconds of LLM time | The cost drivers: self-hosted cost is LLM time, hosted cost is tokens |
| **Cost per conversation** | LLM time at the VM's price per second; tokens at list prices | Comparable money figures (5(c)) |

«RESULTS_5A»

## 5(b) Optimisation: a prefix cache

### Why this optimisation

Every ServiceMate prompt starts with a fixed system message for its step and only then the parts that change (`context.ContextBuilder.build()` puts the instructions in the system message and the calendar, memory, conversation and request in the user message). In the uncached run the fixed part was «ANATOMY» of the prompt tokens. A local model recomputes all of it on every call, and on a CPU computing a prompt token is not free: «MS_PER_TOKEN» ms per prompt token on this machine (the least-squares fit in [the evidence](task5_evidence.md#what-a-token-costs-on-this-machine-least-squares-over-every-call)). Tasks 1 and 2 already pointed to this: the few-shot examples and the v2 system prompt were accepted "because the prefix cache in Task 5 can serve them".

### How it works

[`PrefixCache`](../servicemate/llm.py) keeps the key/value states of the last call of each prompt template:

1. **One slot per system message** (understand, plan, respond, and the summary and plan-once prompts when they are used). A slot holds the token sequence of the template's last call, its prompt and output, and the model's key/value cache for it.
2. **A new call reuses the longest common token prefix** with its slot: at least the fixed instructions; within a session also the calendar or the "Today" line, the saved memory and the notes; for a second planner step of the same turn everything up to the steps; for a re-ask the whole previous prompt and reply. The cache is cut back to that prefix (`DynamicCache.crop()`) and `generate()` computes only the rest.
3. **One prompt token is always computed**, because generation needs the logits of the last prompt token.
4. **A call never takes over another template's slot.** The plan and respond prompts share the system prompt (about 400 tokens), but the planner prompt adds another 1,000. The first prototype reused the slot with the longest common prefix of any template, and a respond call then overwrote the planner's slot; keying slots by the system message fixed it. A unit test keeps it fixed.
5. **Bounded memory.** Four slots, least recently used dropped. Qwen3-4B keeps 0.28 MiB of float32 key/value states per token (36 layers x 8 key/value heads x 128 x 2 x 4 bytes), so a 2,000-token slot takes about 560 MiB.

`cached_tokens` is logged with every LLM call and summed per turn (`turn_summary`), so the effect can be measured from the log. The setting `SM_LLM_PREFIX_CACHE` (default on since this task) switches it.

**Why the outputs cannot change.** In a decoder with causal attention, the keys and values at a position depend only on the tokens up to that position. The cache holds exactly what a full computation of the same prefix would produce, at the same positions, so with greedy decoding the next tokens are the same. Only floating-point summation order can differ (the new tokens are computed in a different batch shape), which in float32 is far below the gaps between token scores. The runs confirm it: «IDENTITY».

«RESULTS_5B»

### Alternatives considered

| Alternative | Why not (now) |
|---|---|
| A smaller model | Measured in 5(a): «SMALL_VERDICT» |
| 8-bit or 4-bit weights | Would mostly speed up the output tokens, whose time is spent reading the weights, but it changes every output, so all 46 cases would have to be judged again; it belongs with a change of inference runtime (for example llama.cpp), which this task did not make |
| Shorter prompts | Task 2 measured what the instructions buy (few-shot: 59 against 37 turns right before the checks); cutting them trades accuracy for time |
| No understand call for a bare "yes" or "no" | 34 of 116 turns are confirmations, but some carry a new request ("yes, and also ..."); it changes behaviour and would need the Task 2 re-validation |
| bfloat16 | Slower on this CPU (set-up) |

## 5(c) Monthly cost

### The workload

| Assumption | Value | Why |
|---|---|---|
| Society size | 500 flats | A large gated society, where a helpdesk assistant is worth running (Green Meadows' test data has 6 flats, enough to test the rules but not to cost) |
| Conversations per flat per month | 2 | About one about an amenity (a booking, a change or a cancellation; the clubhouse is capped at two bookings per flat per month, rule R3) and one about dues, a complaint or a rule |
| Conversations a month | 1,000 (33 a day) | 500 x 2; a month is 30 days |
| Busiest hour | 15% of a day's conversations (5) | Residents write mostly after work; three evening hours are taken to carry about 40% of the day |
| What a conversation costs | The mean of the 46 core cases | Each case is one session; the suite over-represents hard conversations (multi-step requests, failures, the 16-turn first session of the journey), so the estimate errs on the expensive side |
| Scale-out | 50 such societies on one deployment (50,000 conversations a month, 250 in the busiest hour) | A property-management company or a hosted service; shows when the optimisation changes the number of machines |

### The cost model

- **Self-hosted, as measured.** The model runs on an Azure `Standard_D16s_v5` in Central India (Linux): 16 vCPUs, which are 8 physical cores of an Intel Xeon with AVX-512, and 64 GiB, the class of the test machine. The list price is ₹75.07 (USD 0.808) an hour pay-as-you-go, or ₹405,733 for a 1-year reservation ([`task5_prices.json`](task5_prices.json), from the Azure Retail Prices API on 7 Dec 2026, with the meter IDs). The model answers one request at a time, so a conversation keeps the VM busy for its measured LLM time.
  - *Always-on VMs:* enough VMs that the busiest hour keeps each at most half busy, so a resident rarely waits behind another resident's turn: VMs = max(1, ⌈conversations in the busiest hour x LLM time per conversation / (3,600 s x 0.5)⌉); monthly cost = VMs x 730 hours x the hourly price (or a twelfth of the reservation).
  - *Busy-time cost:* conversations a month x LLM time per conversation x the price of a VM-second. It is the cost per conversation that the optimisation changes, and what a host that bills only busy time would charge.
  - *Per token,* as the test plan's formula asks (conversations a day x 30 x tokens per conversation x price per token): the measured seconds per computed prompt token and per output token, times the price of a VM-second, give a self-hosted price per million tokens.
- **Hosted, as a reference.** The same measured tokens at the list prices of GPT-4.1 mini and GPT-4.1 nano (Azure OpenAI, Global Standard), without and with the provider's automatic prompt caching. The provider's rules decide what counts as cached: prompts of at least 1,024 tokens, in 128-token steps after the first 1,024, and caches that expire after 5 to 10 idle minutes. A society's conversations are far apart, so the estimate counts no cached tokens for the first call of each step in a conversation (`hosted_cached()` in the report).
- **Not included:** storage, network, monitoring and the staff to run them, which are the same for every configuration compared here.

«RESULTS_5C»

«RELIABILITY»

«CLOSING»
