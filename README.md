# ServiceMate: Group 121, variant V14

ServiceMate is a chat assistant for the helpdesk of a housing society. Everything in it is synthetic: "Green Meadows Co-operative Housing Society" is a made-up society. ServiceMate understands a resident's request and acts through tools: it books amenities, checks dues and raises complaints. Every change needs the resident's confirmation first. It remembers the resident across sessions.

- **Domain:** apartment society helpdesk (V14).
- **Special challenge:** 4, an unreliable back-end. Tools fail about 20% of the time. ServiceMate retries after a short wait, stops calling a tool after 3 failures in a row, and tells the resident honestly what happened.

## Layout

| Path | What it holds |
|---|---|
| `servicemate/` | The assistant, one module per architecture component (see [Task 1 design](docs/task1_design.md)) |
| `prompts/` | System prompt and the prompts for the understand, plan and respond steps |
| `scripts/run_case.py` | Runs test cases from the frozen test set and logs every step |
| `scripts/lifecycle_report.py` | Builds the lifecycle and pattern tables from a log |
| `tests/` | Unit tests (pytest) for the deterministic parts and the turn flow |
| `test-data/` | Test plan, seed database, business rules, FAQ, fault profiles, test cases and their validator |
| `docs/` | Report sections and figures |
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

# Re-render the architecture diagram (needs Node.js)
npx -y @mermaid-js/mermaid-cli -i docs/figures/architecture.mmd -o docs/figures/architecture.png -b white -s 2
```

`logs/dev_*.jsonl` files are ignored by git. The reported Task 1 evidence is `logs/task1_runs.jsonl`; the exact commands that produced it and its tables are in the Reproduce section of the [Task 1 design](docs/task1_design.md#reproduce). Do not append trial runs to it.

Residents R001 to R006 and their test roles are listed in the [test plan](test-data/docs/test_plan.md).
