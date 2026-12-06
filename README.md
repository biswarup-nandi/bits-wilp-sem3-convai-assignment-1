# ServiceMate: Group 121, variant V14

ServiceMate is a chat assistant for the helpdesk of a housing society. Everything in it is synthetic: "Green Meadows Co-operative Housing Society" is a made-up society. ServiceMate understands a resident's request and acts through tools: it books amenities, checks dues and raises complaints. Every change needs the resident's confirmation first. It remembers the resident across sessions.

- **Domain:** apartment society helpdesk (V14).
- **Special challenge:** 4, an unreliable back-end. Tools fail about 20% of the time. ServiceMate retries after a short wait, stops calling a tool after 3 failures in a row, and tells the resident honestly what happened.

## Layout

| Path | What it holds |
|---|---|
| `servicemate/` | The assistant, one module per architecture component (see [Task 1 design](docs/task1_design.md)) |
| `prompts/` | System prompt and the prompts for the understand, plan and respond steps (the ones the system uses), and the plan-once baseline's planner prompt (Task 3) |
| `prompts/v1/` | The Task 1 versions of the four prompts, kept for the Task 2 comparisons (the planner prompt there is also the one Task 2 used, before Task 3 changed it) |
| `prompts/variants/` | The understand-step prompts compared in Task 2(b): zero-shot, few-shot, few-shot + step-by-step |
| `scripts/run_case.py` | Runs test cases from the frozen test set and logs every step |
| `scripts/lifecycle_report.py` | Builds the lifecycle and pattern tables from a log |
| `scripts/task2_nlu_eval.py` | Task 2: runs the understand step on all 146 labelled turns and scores it |
| `scripts/task2_replay.py` | Task 2: replays logged planner and responder calls with another system prompt or other settings |
| `scripts/task2_report.py` | Task 2: builds every Task 2 table from the logs |
| `scripts/task3_report.py` | Task 3: judges every logged case against its test case and builds every Task 3 table |
| `tests/` | Unit tests (pytest) for the deterministic parts and the turn flow, and `task3_scenarios.json`, three extra Task 3 cases |
| `test-data/` | Test plan, seed database, business rules, FAQ, fault profiles, test cases and their validator |
| `docs/` | Report sections and figures, and `task3_must_include.json` (the Task 3 hand check the report reads) |
| `logs/` | JSONL logs of the reported runs (unedited) |
| `runtime/` | Society database, memory and conversation state. Created on first run and not committed. |

## Setup

You need Python 3.11 or newer (3.13 was used).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # optional: change the model, backend or fault profile
```

The default LLM is `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0), pinned to revision `cdbee75f`. It runs locally with Hugging Face transformers. The first run downloads about 8 GB into the Hugging Face cache. On the CPU used here (16 torch threads), one LLM call took 10-48 s (median 21 s) in the reported run, so an agent turn takes 2-3 minutes. To use a hosted or Ollama model instead, set `SM_LLM_BACKEND=openai`, plus `SM_LLM_BASE_URL`, `SM_LLM_MODEL` and `SM_LLM_API_KEY` in `.env`.

## Run

```bash
# Chat (frozen session date; type 'restart' to restart from saved state, 'quit' to exit)
python -m servicemate --resident R005 --date 2026-12-01T10:00 --trace

# Run test cases and log every step (unreliable back-end on: --profile P1_random)
python scripts/run_case.py FAQ-01 MS-01 FT-04 --log logs/dev_runs.jsonl

# Build lifecycle and pattern tables from a log
python scripts/lifecycle_report.py --log logs/dev_runs.jsonl --lifecycle MS-01 --patterns FAQ-01 MS-01

# Unit tests (no model needed) and the test-data validator, including a personal-data scan of a log
python -m pytest tests -q
python test-data/tests/validate_test_data.py --log logs/task1_runs.jsonl

# Re-render the architecture diagram (needs Node.js; if puppeteer cannot find its Chrome, add -p with a
# puppeteer config whose "executablePath" is a local Chrome or Edge)
npx -y @mermaid-js/mermaid-cli -i docs/figures/architecture.mmd -o docs/figures/architecture.png -b white -s 2
```

`logs/dev_*.jsonl` files are ignored by git. The reported Task 1 evidence is `logs/task1_runs.jsonl`; the exact commands that produced it and its tables are in the Reproduce section of the [Task 1 design](docs/task1_design.md#reproduce). Do not append trial runs to it.

## Task 2 experiments

The prompts in `prompts/` are the ones Task 2 chose: system prompt v2 and the v2 few-shot understand prompt. The [Task 2 write-up](docs/task2_prompting.md) explains the design and results; every table comes from [`docs/task2_evidence.md`](docs/task2_evidence.md), which `scripts/task2_report.py` builds from these logs:

| Log | What produced it |
|---|---|
| `logs/task2_nlu_<approach>.jsonl` | `task2_nlu_eval.py`: the understand step on the 146 labelled turns, one file per prompting approach (the step-by-step run was split over two processes, so it has a second file, `task2_nlu_step_by_step_2.jsonl`), plus `task2_nlu_temperature.jsonl` for sampling |
| `logs/task2_collect_runs.jsonl` | `run_case.py` on 22 more cases with the Task 1 prompts (`prompts/v1`): the planner and responder calls that are replayed |
| `logs/task2_replay.jsonl` | `task2_replay.py`: those calls replayed with the system prompt v1 or v2 and with other temperatures |
| `logs/task2_fix_check_runs.jsonl` | `run_case.py` on the five cases whose problems Task 2 fixed, with the final code and prompts |

```bash
# 2(b): one run per prompting approach (about 1 h each on the CPU used here)
python scripts/task2_nlu_eval.py --prompt prompts/variants/nlu_few_shot.md --tag few_shot --log logs/task2_nlu_few_shot.jsonl
python scripts/task2_nlu_eval.py --list    # every labelled turn with the dialogue state it is given, no LLM
# 2(a): replay the logged planner and responder calls with the new system prompt
python scripts/task2_replay.py --system prompts/system_prompt.md --tag sys_v2
# all Task 2 tables
python scripts/task2_report.py --out docs/task2_evidence.md
```

The complete list of commands, with the settings of each run, is in the Reproduce section of the [Task 2 write-up](docs/task2_prompting.md#reproduce). The scripts skip turns that are already in their log, so an interrupted run can be restarted with the same command.

## Task 3 experiments

The [Task 3 write-up](docs/task3_tools_react.md) explains the tools, the ReAct loop, the plan-once baseline (`--agent baseline`, [`servicemate/baseline.py`](servicemate/baseline.py)) and the failure handling; every table comes from [`docs/task3_evidence.md`](docs/task3_evidence.md), which `scripts/task3_report.py` builds from these logs. `run_case.py` logs the database diff of every case (`case_start`/`case_end`), and [`servicemate/case_eval.py`](servicemate/case_eval.py) checks each case run against its test case (test plan section 6).

| Log | What produced it |
|---|---|
| `logs/task3_before_runs.jsonl` | The Task 2 code on the 11 multi-step cases under P1, before the Task 3 changes |
| `logs/task3_react_runs.jsonl`, `logs/task3_baseline_runs.jsonl` | The ReAct agent and the plan-once baseline on the same cases and X3-03, under P1 |
| `logs/task3_failure_runs.jsonl`, `logs/task3_safety_runs.jsonl`, `logs/task3_scenario_runs.jsonl` | The FT cases (scripted faults), the safety cases (P1) and the move scenarios X3-01 and X3-02 |
| `logs/task3_fix_check_runs.jsonl`, `logs/task3_fix_check_baseline_runs.jsonl` | The cases that the two fixes made after the main runs can reach (X3-03, MS-06, BR-02), run again with the fixed code |

The one judgment made by hand, whether the replies of the multi-step cases contain their `must_include` facts, is recorded in [`docs/task3_must_include.json`](docs/task3_must_include.json); the report checks every entry against the logged runs.

```bash
python scripts/run_case.py MS-01 MS-04 --agent baseline --profile P1_random --log logs/dev_runs.jsonl
python scripts/run_case.py X3-01 --cases-file tests/task3_scenarios.json --log logs/dev_runs.jsonl
python scripts/task3_report.py --out docs/task3_evidence.md
```

The exact commands of the reported runs are in the Reproduce section of the [Task 3 write-up](docs/task3_tools_react.md#reproduce).

Residents R001 to R006 and their test roles are listed in the [test plan](test-data/docs/test_plan.md).
