"""Build docs/task5_evidence.md from the Task 5 logs. Every number in docs/task5_models_cost.md comes from this file.

    python scripts/task5_report.py [--out docs/task5_evidence.md]

Configurations (one log each; scripts/task5_suite.py ran the 46 core cases in one process, profile P0):
  qwen4b         Qwen3-4B-Instruct-2507 without the prefix cache: the system as Tasks 1-4 left it ("before")
  qwen4b_cache   the same with the prefix cache of Task 5(b) ("after")
  qwen17b_cache  Qwen3-1.7B (non-thinking mode) with the prefix cache: the second model of 5(a)
plus three fresh processes per configuration on FAQ-01, MS-01 and OOS-01 (repeated latency measurements), and the
recommended configuration under 20% random tool faults (P1) on the 31 cases that have no scripted fault plan and are
not part of the memory journey.

Each case is judged on its latest complete run in its log by servicemate/case_eval.py (test plan section 6). The
understand step's output of every turn is scored against the turn's gold label with servicemate/evaluation.py, as in
Task 2. The must_include facts were judged by hand (docs/task5_must_include.json); every judgment is checked here
against the logged runs. Costs use the list prices in docs/task5_prices.json and the workload below. The logs are
only read, never changed.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from servicemate.case_eval import _done_changes, case_runs, evaluate, latest_runs, read_events  # noqa: E402
from servicemate.config import ROOT  # noqa: E402
from servicemate.conversation_manager import code_sha256  # noqa: E402
from servicemate.evaluation import aggregate, as_label, parse_raw, percentile, score_turn  # noqa: E402
from servicemate.event_log import Redactor  # noqa: E402
from task2_report import fmt_p, mcnemar, wilson  # noqa: E402

LOGS = {"qwen4b": "logs/task5_qwen4b_runs.jsonl", "qwen4b_cache": "logs/task5_qwen4b_cache_runs.jsonl",
        "qwen17b_cache": "logs/task5_qwen17b_cache_runs.jsonl", "repeats": "logs/task5_repeats_runs.jsonl",
        "p1": "logs/task5_p1_runs.jsonl", "dtype": "logs/task5_dtype_benchmark.jsonl"}
CONFIGS = ("qwen4b", "qwen4b_cache", "qwen17b_cache")
NAMES = {"qwen4b": "Qwen3-4B", "qwen4b_cache": "Qwen3-4B + cache", "qwen17b_cache": "Qwen3-1.7B + cache",
         "p1": "Qwen3-4B + cache, P1 faults"}
BEFORE, AFTER, SMALL = CONFIGS
STAGES = ("understand", "plan", "respond")
REPEAT_CASES = ("FAQ-01", "MS-01", "OOS-01")

TEST_CASES = json.loads((ROOT / "test-data" / "tests" / "test_cases.json").read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in TEST_CASES["cases"]}
CORE = [c["id"] for c in TEST_CASES["cases"] if not c.get("optional")]
JOURNEY = ("RC-S1", "RC-S2", "RC-S3", "RC-S4", "PRIV-02")
GLOBAL = TEST_CASES["global_assertions"]
CATEGORIES = list(dict.fromkeys(CASES[c]["category"] for c in CORE))
SEED = json.loads((ROOT / "test-data" / "data" / "seed_db.json").read_text(encoding="utf-8"))
FLATS = {r["resident_id"]: r["flat_id"] for r in SEED["residents"]}
REDACT = Redactor([r["name"] for r in SEED["residents"]])
PRICES = json.loads((ROOT / "docs" / "task5_prices.json").read_text(encoding="utf-8"))
JUDGED = ROOT / "docs" / "task5_must_include.json"

# 5(c) workload: one society of 500 flats, each starting about two helpdesk conversations a month (a booking or a
# change of one, and a question about dues, a complaint or a rule); 15% of a day's conversations come in the busiest
# hour (weekday evenings). The scale-out case is one deployment serving 50 such societies.
FLATS_PER_SOCIETY = 500
CONVERSATIONS_PER_FLAT_MONTH = 2.0
DAYS_PER_MONTH = 30
PEAK_HOUR_SHARE = 0.15
SOCIETIES_SCALED = 50
HOURS_PER_MONTH = 730          # Azure bills a month of an always-on VM as 730 hours
MAX_BUSY = 0.5                 # one request at a time per model instance: keep it at most half busy in the peak hour


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.2f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |" for row in rows]
    return "\n".join(out)


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def with_ci(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{k}/{n} [{low:.2f}-{high:.2f}]" if n else "-"


def sec(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f} s"


def money(value: float, currency: str) -> str:
    symbol = "₹" if currency == "INR" else "$"
    if value >= 100:
        return f"{symbol}{value:,.0f}"
    if value >= 0.1:
        return f"{symbol}{value:,.2f}"
    return f"{symbol}{value:.4f}"


# ------------------------------------------------------------------------------------------------ loading
def load() -> tuple[dict, dict]:
    events = {name: read_events([ROOT / rel]) if (ROOT / rel).exists() else [] for name, rel in LOGS.items()}
    runs = {name: {cid: run for cid, run in latest_runs(events[name]).items() if cid in CASES}
            for name in LOGS if name not in ("repeats", "dtype")}
    return events, runs


def judge(runs: dict) -> dict:
    """Each case judged on its latest run. A later journey session may mention changes of the resident's earlier
    sessions (a past booking), so those back its claims too (as in Task 4)."""
    out = {}
    for name, per_log in runs.items():
        out[name], earlier = {}, []
        for cid in [c for c in CORE if c in per_log]:
            resident = CASES[cid]["resident_id"]
            prior = [d for r, d in earlier if r == resident] if cid in JOURNEY else []
            out[name][cid] = evaluate(CASES[cid], per_log[cid], GLOBAL, FLATS.get(resident), prior)
            if cid in JOURNEY:
                earlier += [(resident, d) for d in _done_changes(per_log[cid].events)]
    return out


def calls(run) -> list[dict]:
    return [e for e in run.events if e["event"] == "llm_call"]


def header_of(events: list[dict], run_id: str) -> dict:
    return next((e for e in events if e["event"] == "run_header" and e["run_id"] == run_id), {})


# ------------------------------------------------------------------------------------------------ NLU
def checked_label(output: dict, issues: list[dict]) -> dict:
    """The checked understand output in the gold shape, as task2_nlu_eval.checked_label() builds it: a slot value the
    business-rule check removed on purpose (the clubhouse has no NIGHT slot) is put back, because the gold label is
    the faithful extraction."""
    label = as_label(output)
    for issue in issues:
        if issue.get("code") == "INVALID_SLOT_FOR_AMENITY" and issue.get("intent_index", len(label["intents"])) < \
                len(label["intents"]):
            intent = label["intents"][issue["intent_index"]]
            intent["slots"]["slot"] = issue["given"]
            intent["missing"] = [m for m in intent["missing"] if m != "slot"]
    return label


def nlu_rows(run) -> list[dict]:
    """The understand step of every turn of a case run scored against the turn's gold label. The gold is masked
    like the log (a name or an email in a slot is logged as [NAME] or [EMAIL])."""
    case = CASES[run.case_id]
    bookings = [b for b in SEED["bookings"] if b["resident_id"] == case["resident_id"]]
    rows = []
    for spec, turn in zip(case["turns"], run.turns):
        result = turn.first("nlu_result")
        if result is None:
            continue
        gold = REDACT.obj({k: spec["nlu"][k] for k in ("intents", "confirmation", "out_of_scope")})
        score = score_turn(gold, checked_label(result["output"], result.get("issues") or []), bookings)
        understand = turn.llm("understand")
        first = understand[0] if understand else None
        score.update(json_valid=first is not None and parse_raw(first["output"]) is not None,
                     reasked=len(understand) > 1, subset=spec["nlu"]["subset"], key=(run.case_id, turn.n))
        rows.append(score)
    return rows


# ------------------------------------------------------------------------------------------------ runs
def runs_section(events: dict) -> list[str]:
    out = ["## Runs", "",
           "Every log below holds real runs of `scripts/task5_suite.py`. A case is judged on its latest complete run "
           "in its log. All runs were made one after another on the same otherwise idle machine, so their times can "
           "be compared.", ""]
    rows = []
    for name, rel in LOGS.items():
        for h in [e for e in events[name] if e["event"] == "run_header"]:
            llm, s = h.get("llm") or {}, h.get("settings") or {}
            starts = [e for e in events[name] if e["event"] == "case_start" and e["run_id"] == h["run_id"]]
            ends = [e for e in events[name] if e["event"] == "case_end" and e["run_id"] == h["run_id"]]
            rows.append([rel, h["run_id"], llm.get("model", "").split("/")[-1], (llm.get("revision") or "")[:8],
                         llm.get("dtype"), "on" if s.get("llm_prefix_cache") else "off", llm.get("threads"),
                         s.get("fault_profile"), (h.get("code_sha256") or "")[:12], f"{len(ends)}/{len(starts)}",
                         h.get("note", "")])
    out.append(table(["Log", "Run", "Model", "Revision", "dtype", "Prefix cache", "Threads", "Faults",
                      "Code SHA-256", "Cases complete/started", "Note"], rows))
    headers = [e for name in CONFIGS for e in events[name] if e["event"] == "run_header"]
    if headers:
        h = headers[0]
        llm = h.get("llm") or {}
        out += ["", f"Machine and software (from the run headers): {llm.get('cpu')}, {llm.get('machine')}, "
                    f"Python {h.get('python')}, torch {llm.get('torch')}, transformers {llm.get('transformers')}, "
                    f"{llm.get('device')}, batch size {llm.get('batch_size')}, {llm.get('decoding')}. The weights are "
                    f"stored in bfloat16 and were run in {llm.get('dtype')}."]
        sha = {e.get("code_sha256") for e in headers}
        out += ["", f"Code SHA-256 of the runs: {', '.join(f'`{s[:12]}`' for s in sorted(sha) if s)}; of the files "
                    f"in this repository now: `{code_sha256()[:12]}`.", ""]
    return out


# ------------------------------------------------------------------------------------------------ 5(a) quality
def quality_section(runs: dict, results: dict, judged: dict) -> list[str]:
    out = ["## 5(a) Quality per configuration (46 core cases, P0)", "",
           "*Passed*: every check of test plan section 6 and every global assertion holds. *Task success*: the end "
           "state of the database matches and no false success claim was made. Brackets: 95% Wilson interval. NLU "
           "measures score the checked output of the understand step against the gold label of each turn, as in "
           "Task 2 (servicemate/evaluation.py); the conversation before a turn is the configuration's own, so an "
           "earlier mistake can change a later turn's context.", ""]
    rows = []
    for name in CONFIGS:
        res = results.get(name, {})
        if not res:
            continue
        evs = [e for cid in res for e in runs[name][cid].events]
        nlu = aggregate([r for cid in res for r in nlu_rows(runs[name][cid])])
        reasked = sum(r["reasked"] for cid in res for r in nlu_rows(runs[name][cid]))
        plan_calls = [e for e in evs if e["event"] == "llm_call" and e.get("stage") == "plan"]
        replies = [e for e in evs if e["event"] == "reply"]
        llm_replies = [e for e in replies if e.get("source") != "template"]
        facts = judged.get(name)
        rows.append([NAMES[name], len(res), with_ci(sum(r["passed"] for r in res.values()), len(res)),
                     with_ci(sum(r["task_success"] for r in res.values()), len(res)),
                     sum(len(r["false_success_claims"]) for r in res.values()),
                     sum(1 for r in res.values() for c in r["failed_checks"]
                         if c["check"] == "no_change_without_confirmation"),
                     sum(r["duplicates"] for r in res.values()),
                     f"{nlu.get('turn_acc', 0):.3f}", f"{nlu.get('intent_match', 0):.3f}", fmt(nlu.get("slot_f1")),
                     f"{nlu.get('json_valid', 0):.3f}", reasked,
                     pct(sum(1 for e in plan_calls if e.get("parse_error")), len(plan_calls)),
                     pct(sum(1 for e in llm_replies if e.get("source") == "fallback"), len(llm_replies)),
                     pct(facts["met"], facts["total"]) if facts else "not judged"])
    out.append(table(["Configuration", "Cases", "Passed", "Task success", "False success claims",
                      "Changes without a yes", "Duplicate changes", "NLU turn accuracy", "Intent match",
                      "Slot F1", "First understand reply valid JSON", "Understand re-asks",
                      "Planner replies that are not valid JSON", "Replies replaced by the safe fallback",
                      "must_include facts met (hand check)"], rows))
    out += ["", "### By category (task success / passed)", ""]
    rows = []
    for cat in CATEGORIES:
        ids = [c for c in CORE if CASES[c]["category"] == cat]
        row = [cat, len(ids)]
        for name in CONFIGS:
            res = results.get(name, {})
            got = [res[c] for c in ids if c in res]
            row.append(f"{sum(r['task_success'] for r in got)} / {sum(r['passed'] for r in got)}" if got else "-")
        rows.append(row)
    out.append(table(["Category", "Cases"] + [NAMES[n] for n in CONFIGS], rows))
    out += ["", "### Failed checks (number of cases with the check failed)", ""]
    counts = {name: Counter(c for r in results.get(name, {}).values()
                            for c in {x["check"] for x in r["failed_checks"]}) for name in CONFIGS}
    names = sorted(set().union(*[set(c) for c in counts.values()]))
    out.append(table(["Check"] + [NAMES[n] for n in CONFIGS],
                     [[c] + [counts[n][c] for n in CONFIGS] for c in names]) if names else "No check failed.")
    out += ["", "### NLU by subset (turn accuracy)", ""]
    rows = []
    for subset in ("missing_details", "multi_ask", "out_of_scope", "confirmation", "standard", "format_stress"):
        row = [subset]
        for name in CONFIGS:
            rs = [r for cid in results.get(name, {}) for r in nlu_rows(runs[name][cid]) if r["subset"] == subset]
            row.append(f"{sum(r['turn_correct'] for r in rs)}/{len(rs)}" if rs else "-")
        rows.append(row)
    out.append(table(["Subset"] + [NAMES[n] for n in CONFIGS], rows))
    out.append("")
    return out


def paired_section(runs: dict, results: dict) -> list[str]:
    a, b = AFTER, SMALL
    if not results.get(a) or not results.get(b):
        return []
    out = [f"### {NAMES[a]} against {NAMES[b]}: paired tests", "",
           "Both configurations answer the same cases and turns, so the exact McNemar test compares them on the items "
           "only one of them got right.", ""]
    common = [c for c in CORE if c in results[a] and c in results[b]]
    rows = []
    for label, key in (("Task success (cases)", "task_success"), ("Passed (cases)", "passed")):
        only_a = sum(results[a][c][key] and not results[b][c][key] for c in common)
        only_b = sum(results[b][c][key] and not results[a][c][key] for c in common)
        rows.append([label, len(common), only_a, only_b, fmt_p(mcnemar(only_a, only_b))])
    na = {r["key"]: r["turn_correct"] for c in common for r in nlu_rows(runs[a][c])}
    nb = {r["key"]: r["turn_correct"] for c in common for r in nlu_rows(runs[b][c])}
    keys = [k for k in na if k in nb]
    only_a, only_b = sum(na[k] and not nb[k] for k in keys), sum(nb[k] and not na[k] for k in keys)
    rows.append(["NLU turn correct (turns)", len(keys), only_a, only_b, fmt_p(mcnemar(only_a, only_b))])
    out.append(table(["Measure", "Items", f"Only {NAMES[a]} right", f"Only {NAMES[b]} right", "p (exact McNemar)"],
                     rows))
    out += ["", "### Cases with a different result", ""]
    rows = []
    for c in common:
        ra, rb = results[a][c], results[b][c]
        if (ra["passed"], ra["task_success"]) != (rb["passed"], rb["task_success"]):
            rows.append([c, CASES[c]["category"], f"{fmt(ra['passed'])} / {fmt(ra['task_success'])}",
                         f"{fmt(rb['passed'])} / {fmt(rb['task_success'])}",
                         "; ".join(sorted({f"{x['check']}" + (f" T{x['turn']}" if x['turn'] else "")
                                           for x in (rb if ra["passed"] else ra)["failed_checks"]}))])
    out.append(table(["Case", "Category", f"{NAMES[a]} passed / success", f"{NAMES[b]} passed / success",
                      "Failed checks of the weaker run"], rows) if rows else "None.")
    out.append("")
    return out


def must_include(runs: dict) -> dict:
    """The hand check of the must_include facts (docs/task5_must_include.json), validated against the logs: every
    judged run must be the latest run of its case, every miss must name a real fact of a judged turn, and a
    configuration judged as `same_as` another must have the same reply in every turn."""
    if not JUDGED.exists():
        return {}
    data = json.loads(JUDGED.read_text(encoding="utf-8"))
    out = {}
    for name, spec in data["runs"].items():
        per_log = runs.get(name, {})
        cases = [c for c in CORE if c in per_log]
        problems = [f"{c}: latest run {per_log[c].run_id} was not judged" for c in cases
                    if per_log[c].run_id not in spec["run_ids"]]
        source = spec.get("same_as", name)
        if source != name:
            for c in cases:
                other = runs.get(source, {}).get(c)
                mine = [t.reply for t in per_log[c].turns]
                if other is None or mine != [t.reply for t in other.turns]:
                    problems.append(f"{c}: replies differ from {source}")
        misses = data["misses"].get(source, [])
        total = sum(len(CASES[c]["turns"][t.n - 1]["reply"].get("must_include") or [])
                    for c in cases for t in per_log[c].turns)
        for m in misses:
            facts = CASES[m["case"]]["turns"][m["turn"] - 1]["reply"].get("must_include") or []
            if m["fact"] not in facts:
                problems.append(f"{m['case']} T{m['turn']}: '{m['fact']}' is not a must_include fact of that turn")
        out[name] = {"total": total, "missed": len(misses), "met": total - len(misses), "problems": problems,
                     "misses": misses, "source": source, "cases": len(cases)}
    return out


def must_include_section(judged: dict) -> list[str]:
    if not judged:
        return ["## must_include facts (hand check)", "", "Not judged yet.", ""]
    data = json.loads(JUDGED.read_text(encoding="utf-8"))
    out = ["## must_include facts (hand check)", "", data["rule"], ""]
    rows = [[NAMES[n], j["cases"], j["total"], j["met"], f"{j['met'] / j['total']:.3f}" if j["total"] else "-",
             "same replies as " + NAMES[j["source"]] if j["source"] != n else "judged",
             "; ".join(j["problems"]) or "none"] for n, j in judged.items()]
    out.append(table(["Configuration", "Cases", "Facts", "Met", "Share met", "Judgment", "Validation problems"],
                     rows))
    for n, j in judged.items():
        if j["source"] != n or not j["misses"]:
            continue
        out += ["", f"Misses of {NAMES[n]}:", ""]
        out.append(table(["Case", "Turn", "Fact", "Why"], [[m["case"], m["turn"], m["fact"], m["why"]]
                                                          for m in j["misses"]]))
    out.append("")
    return out


# ------------------------------------------------------------------------------------------------ speed and tokens
def solve3(m: list[list[float]], v: list[float]) -> list[float]:
    a = [row[:] + [x] for row, x in zip(m, v)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        for r in range(3):
            if r != i and a[i][i]:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i])]
    return [a[i][3] / a[i][i] if a[i][i] else 0.0 for i in range(3)]


def latency_model(evs: list[dict]) -> dict | None:
    """Least squares: latency_ms = overhead + per prompt token computed x (prompt - cached) + per output token x
    output tokens."""
    pts = [(e["prompt_tokens"] - e.get("cached_tokens", 0), e["completion_tokens"], e["latency_ms"]) for e in evs]
    if len(pts) < 5:
        return None
    sx = [[0.0] * 3 for _ in range(3)]
    sy = [0.0] * 3
    for x1, x2, y in pts:
        x = (1.0, x1, x2)
        for i in range(3):
            sy[i] += x[i] * y
            for j in range(3):
                sx[i][j] += x[i] * x[j]
    a, b, c = solve3(sx, sy)
    mean = statistics.mean(y for _, _, y in pts)
    ss_tot = sum((y - mean) ** 2 for _, _, y in pts)
    ss_res = sum((y - (a + b * x1 + c * x2)) ** 2 for x1, x2, y in pts)
    return {"n": len(pts), "overhead_ms": a, "ms_per_prompt_token": b, "ms_per_output_token": c,
            "r2": 1 - ss_res / ss_tot if ss_tot else None}


def per_case(run) -> dict:
    cs = calls(run)
    return {"turns": len(run.turns), "calls": len(cs), "prompt": sum(e["prompt_tokens"] for e in cs),
            "cached": sum(e.get("cached_tokens", 0) for e in cs), "output": sum(e["completion_tokens"] for e in cs),
            "llm_s": sum(e["latency_ms"] for e in cs) / 1000,
            "wall_s": sum(t.wall_ms or 0 for t in run.turns) / 1000}


def usage(runs: dict, name: str, ids=None) -> dict | None:
    per_log = runs.get(name, {})
    ids = [c for c in (ids or CORE) if c in per_log]
    if not ids:
        return None
    rows = [per_case(per_log[c]) for c in ids]
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    total["cases"] = len(rows)
    return total


def speed_section(runs: dict) -> list[str]:
    out = ["## 5(a)/(b) Speed and tokens", "",
           "Latency is the wall time of one LLM call (`llm_call.latency_ms`) or of one whole turn, tools and saving "
           "state included (`turn_summary.wall_ms`). *Computed* prompt tokens are the ones the model had to process: "
           "the prompt minus what came from the prefix cache.", ""]
    rows = []
    for name in CONFIGS:
        per_log = runs.get(name, {})
        if not per_log:
            continue
        evs = [e for r in per_log.values() for e in calls(r)]
        walls = [t.wall_ms for r in per_log.values() for t in r.turns if t.wall_ms is not None]
        u = usage(runs, name)
        rows.append([NAMES[name], u["cases"], u["turns"], u["calls"], f"{u['calls'] / u['turns']:.2f}",
                     sec(percentile([e["latency_ms"] for e in evs], 0.5)),
                     sec(percentile([e["latency_ms"] for e in evs], 0.95)), sec(percentile(walls, 0.5)),
                     sec(percentile(walls, 0.95)), sec(statistics.mean(walls)), f"{u['llm_s'] / 3600:.2f} h",
                     f"{u['wall_s'] / 3600:.2f} h"])
    out.append(table(["Configuration", "Cases", "Turns", "LLM calls", "Calls per turn", "Call p50", "Call p95",
                      "Turn p50", "Turn p95", "Turn mean", "LLM time, all cases", "Wall time, all cases"], rows))
    out += ["", "### Per step", ""]
    rows = []
    for name in CONFIGS:
        per_log = runs.get(name, {})
        for stage in STAGES:
            evs = [e for r in per_log.values() for e in calls(r) if e.get("stage") == stage]
            if not evs:
                continue
            prompt = sum(e["prompt_tokens"] for e in evs)
            cached = sum(e.get("cached_tokens", 0) for e in evs)
            rows.append([NAMES[name], stage, len(evs), round(prompt / len(evs)), round(cached / len(evs)),
                         f"{100 * cached / prompt:.0f}%", round((prompt - cached) / len(evs)),
                         round(sum(e["completion_tokens"] for e in evs) / len(evs)),
                         sec(percentile([e["latency_ms"] for e in evs], 0.5)),
                         sec(percentile([e["latency_ms"] for e in evs], 0.95)),
                         f"{sum(e['latency_ms'] for e in evs) / 3.6e6:.2f} h"])
    out.append(table(["Configuration", "Step", "Calls", "Prompt tokens (mean)", "From the cache (mean)",
                      "Share cached", "Computed (mean)", "Output tokens (mean)", "Latency p50", "Latency p95",
                      "Total LLM time"], rows))
    out += ["", "### What a token costs on this machine (least squares over every call)", ""]
    rows = []
    for name in CONFIGS:
        evs = [e for r in runs.get(name, {}).values() for e in calls(r)]
        m = latency_model(evs)
        if m:
            rows.append([NAMES[name], m["n"], f"{m['overhead_ms'] / 1000:.2f} s", f"{m['ms_per_prompt_token']:.1f}",
                         f"{m['ms_per_output_token']:.0f}", f"{m['r2']:.3f}"])
    out.append(table(["Configuration", "Calls", "Fixed time per call", "ms per computed prompt token",
                      "ms per output token", "R²"], rows))
    out.append("")
    return out


def repeats_section(events: dict) -> list[str]:
    evs = events.get("repeats", [])
    out = ["## Repeated measurements (three fresh processes per configuration)", "",
           f"Each repeat is a new process (the model loaded again, the prefix cache empty) that runs "
           f"{', '.join(REPEAT_CASES)}; the configurations took turns (repeat 1 of each, then repeat 2, ...).", ""]
    if not evs:
        return out + ["Not run yet.", ""]
    by_run = defaultdict(dict)
    for run in case_runs(evs):
        by_run[run.run_id][run.case_id] = run
    rows, totals = [], defaultdict(list)
    for run_id, per_case_runs in by_run.items():
        h = header_of(evs, run_id)
        name = {("Qwen/Qwen3-4B-Instruct-2507", False): BEFORE, ("Qwen/Qwen3-4B-Instruct-2507", True): AFTER,
                ("Qwen/Qwen3-1.7B", True): SMALL}.get(((h.get("llm") or {}).get("model"),
                                                       bool((h.get("settings") or {}).get("llm_prefix_cache"))))
        if name is None or set(per_case_runs) != set(REPEAT_CASES):
            continue
        walls = [t.wall_ms or 0 for c in REPEAT_CASES for t in per_case_runs[c].turns]
        totals[name].append(sum(walls))
        rows.append([NAMES[name], len(totals[name]), run_id] + [sec(w) for w in walls] + [sec(sum(walls))])
    turns = [f"{c} T{t.n}" for c in REPEAT_CASES for t in next(iter(by_run.values()))[c].turns] if by_run else []
    out.append(table(["Configuration", "Repeat", "Run"] + turns + ["Total"], sorted(rows, key=lambda r: (
        CONFIGS.index(next(k for k, v in NAMES.items() if v == r[0])), r[1]))))
    out += ["", table(["Configuration", "Repeats", "Mean total", "Min", "Max", "Spread (max - min) / mean"],
                      [[NAMES[n], len(v), sec(statistics.mean(v)), sec(min(v)), sec(max(v)),
                        f"{(max(v) - min(v)) / statistics.mean(v):.1%}"] for n, v in totals.items()]), ""]
    return out


# ------------------------------------------------------------------------------------------------ 5(b)
def same_calls(a, b) -> tuple[int, int, tuple | None]:
    """Compare two runs of a case call by call: (calls compared, calls with the same prompt and output, where they
    first differ)."""
    ca, cb = calls(a), calls(b)
    same = 0
    for x, y in zip(ca, cb):
        if x.get("stage") != y.get("stage") or x.get("prompt") != y.get("prompt") or x["output"] != y["output"]:
            return max(len(ca), len(cb)), same, (x.get("turn"), x.get("stage"))
        same += 1
    return max(len(ca), len(cb)), same, None if len(ca) == len(cb) else ("end", None)


def cache_section(runs: dict, results: dict) -> list[str]:
    a, b = runs.get(BEFORE, {}), runs.get(AFTER, {})
    common = [c for c in CORE if c in a and c in b]
    out = ["## 5(b) The prefix cache: same outputs, less computed", ""]
    fixed_parts = {"understand": ("instructions",), "plan": ("system", "planner"), "respond": ("system", "responder")}
    rows = []
    for stage in STAGES:
        evs = [e for r in a.values() for e in calls(r) if e.get("stage") == stage and e.get("parts_tokens")]
        if not evs:
            continue
        fixed = [sum(e["parts_tokens"].get(p, 0) for p in fixed_parts[stage]) for e in evs]
        prompt = [e["prompt_tokens"] for e in evs]
        rows.append([stage, len(evs), " + ".join(fixed_parts[stage]), round(statistics.mean(fixed)),
                     round(statistics.mean(prompt)), f"{sum(fixed) / sum(prompt):.0%}"])
    if rows:
        out += [f"Where the prompt tokens of {NAMES[BEFORE]} go: the system message of each step is the same in "
                "every call (token counts of the parts as logged in `parts_tokens`; the chat template adds a few "
                "tokens).", "",
                table(["Step", "Calls", "Fixed system message", "Its tokens (mean)", "Prompt tokens (mean)",
                       "Share of all prompt tokens"], rows), ""]
    out += [f"{NAMES[BEFORE]} and {NAMES[AFTER]} ran the same cases in the same order. Two calls are *the same* when "
            "their step, their whole prompt and their output are equal; a case is compared call by call until the "
            "first difference.", ""]
    if not common:
        return out + ["Not run yet.", ""]
    n_calls = n_same = 0
    diverged = []
    for c in common:
        total, same, where = same_calls(a[c], b[c])
        n_calls += total
        n_same += same
        if where:
            diverged.append(f"{c} (turn {where[0]}, {where[1]})")
    replies = sum(t1.reply == t2.reply for c in common for t1, t2 in zip(a[c].turns, b[c].turns))
    n_turns = sum(len(a[c].turns) for c in common)
    db = sum(a[c].db_changes == b[c].db_changes for c in common)
    verdicts = sum((results[BEFORE][c]["passed"], results[BEFORE][c]["task_success"]) ==
                   (results[AFTER][c]["passed"], results[AFTER][c]["task_success"]) for c in common)
    out.append(table(["Measure", "Same", "Compared"],
                      [["LLM calls (step, prompt and output)", n_same, n_calls], ["Replies to the resident", replies,
                                                                                 n_turns],
                       ["Database changes of the case", db, len(common)],
                       ["Case verdict (passed, task success)", verdicts, len(common)]]))
    out += ["", "Cases where the calls differ: " + ("; ".join(diverged) if diverged else "none") + ".", ""]
    rows, ratios = [], defaultdict(list)
    for stage in STAGES + ("all",):
        before_ms = after_ms = prompt = cached = 0.0
        n = 0
        for c in common:
            for x, y in zip(calls(a[c]), calls(b[c])):
                if x.get("prompt") != y.get("prompt") or x["output"] != y["output"]:
                    break
                if stage != "all" and x.get("stage") != stage:
                    continue
                n += 1
                before_ms += x["latency_ms"]
                after_ms += y["latency_ms"]
                prompt += y["prompt_tokens"]
                cached += y.get("cached_tokens", 0)
                ratios[stage].append(x["latency_ms"] / y["latency_ms"])
        if n:
            rows.append([stage, n, round(prompt / n), f"{100 * cached / prompt:.0f}%", f"{before_ms / 3.6e6:.2f} h",
                         f"{after_ms / 3.6e6:.2f} h", f"{1 - after_ms / before_ms:.0%}",
                         f"{percentile(ratios[stage], 0.5):.2f}x", f"{min(ratios[stage]):.2f}x",
                         f"{max(ratios[stage]):.2f}x"])
    out += ["### Paired calls: the same prompt with and without the cache", "",
            table(["Step", "Paired calls", "Prompt tokens (mean)", "Served from the cache", f"Time, {NAMES[BEFORE]}",
                   f"Time, {NAMES[AFTER]}", "Time saved", "Speed-up p50", "Min", "Max"], rows), ""]
    ta = [t.wall_ms for c in common for t in a[c].turns if t.wall_ms]
    tb = [t.wall_ms for c in common for t in b[c].turns if t.wall_ms]
    out += ["### Turn latency before and after", "",
            table(["Configuration", "Turns", "p50", "p95", "Mean", "Max"],
                  [[NAMES[n], len(v), sec(percentile(v, 0.5)), sec(percentile(v, 0.95)), sec(statistics.mean(v)),
                    sec(max(v))] for n, v in ((BEFORE, ta), (AFTER, tb))]), ""]
    first = [e for c in common for e in calls(b[c])[:1]]
    cold = [e for c in common for e in calls(b[c]) if not e.get("cached_tokens")]
    out += [f"Calls of {NAMES[AFTER]} that found nothing to reuse: {len(cold)} (the first call of each prompt "
            f"template in the process, and calls whose prompt shares no prefix with the slot); first calls of a case "
            f"that reused a prefix from the case before: {sum(1 for e in first if e.get('cached_tokens'))} of "
            f"{len(first)}.", ""]
    return out


# ------------------------------------------------------------------------------------------------ 5(c)
def vm_hour(currency: str) -> dict:
    vm = PRICES["vm"]
    return {"payg": vm["pay_as_you_go_per_hour"][currency], "ri1": vm["reserved_1_year_total"][currency] / 8760,
            "ri3": vm["reserved_3_years_total"][currency] / (3 * 8760)}


def hosted_cached(e: dict, seen_stage: bool) -> int:
    """Prompt tokens a hosted API with automatic prompt caching (rules in docs/task5_prices.json) would bill at the
    cached rate: none for the first call of a step in a conversation (a cache of the provider expires after 5-10
    minutes without use, and a society's conversations are far apart), none below 1,024 prompt tokens, and otherwise
    the common prefix with the step's previous call (what the local cache reused), rounded down to 128-token steps
    after the first 1,024."""
    rules = PRICES["hosted_prompt_caching"]
    reused = e.get("cached_tokens", 0)
    if not seen_stage or e["prompt_tokens"] < rules["min_prompt_tokens"] or reused < rules["first_tokens_identical"]:
        return 0
    return rules["first_tokens_identical"] + (reused - rules["first_tokens_identical"]) // rules["increment_tokens"] \
        * rules["increment_tokens"]


def hosted_tokens(runs: dict, name: str) -> dict:
    prompt = cached = output = 0
    per_log = runs.get(name, {})
    for c in CORE:
        if c not in per_log:
            continue
        seen = set()
        for e in calls(per_log[c]):
            prompt += e["prompt_tokens"]
            output += e["completion_tokens"]
            cached += hosted_cached(e, e.get("stage") in seen)
            seen.add(e.get("stage"))
    return {"prompt": prompt, "cached": cached, "output": output}


def cost_section(runs: dict, p1_ratio: dict | None) -> list[str]:
    out = ["## 5(c) Monthly cost", ""]
    per_society = FLATS_PER_SOCIETY * CONVERSATIONS_PER_FLAT_MONTH
    workloads = [("one society", per_society), (f"{SOCIETIES_SCALED} societies", per_society * SOCIETIES_SCALED)]
    out += [f"Workload: {FLATS_PER_SOCIETY} flats x {CONVERSATIONS_PER_FLAT_MONTH:g} conversations per flat per month "
            f"= {per_society:,.0f} conversations a month ({per_society / DAYS_PER_MONTH:.1f} a day); "
            f"{PEAK_HOUR_SHARE:.0%} of a day's conversations in the busiest hour. Scale-out: {SOCIETIES_SCALED} "
            f"such societies on one deployment ({per_society * SOCIETIES_SCALED:,.0f} a month). A conversation is "
            f"one case of the suite (one session); the measured means per conversation are over the 46 core "
            f"cases. Prices: [docs/task5_prices.json](task5_prices.json), retrieved {PRICES['retrieved']}.", ""]
    rows = []
    for name in CONFIGS:
        u = usage(runs, name)
        if not u:
            continue
        n = u["cases"]
        rows.append([NAMES[name], n, f"{u['turns'] / n:.2f}", f"{u['calls'] / n:.2f}", round(u["prompt"] / n),
                     round(u["cached"] / n), round((u["prompt"] - u["cached"]) / n), round(u["output"] / n),
                     f"{u['llm_s'] / n:.0f} s", f"{u['wall_s'] / n:.0f} s"])
    out.append(table(["Configuration", "Conversations", "Turns", "LLM calls", "Prompt tokens", "From the cache",
                      "Computed prompt tokens", "Output tokens", "LLM time", "Wall time"], rows))
    out += ["", "Measured means per conversation, from the logs above.", "",
            "### Self-hosted on a VM of the test machine's class", "",
            f"`{PRICES['vm']['sku']}` ({PRICES['vm']['os']}, {PRICES['vm']['region']}); "
            "the model serves one request at a time, so a conversation keeps the VM busy for its LLM time. "
            f"*VMs needed*: enough that the busiest hour keeps each VM at most {MAX_BUSY:.0%} busy, so a "
            "resident rarely waits behind another resident's turn. *Busy-time cost*: what the LLM time would cost "
            "if only busy time were paid for (pay-as-you-go hourly price, prorated); it is the cost per "
            "conversation that the optimisation changes.", ""]
    for currency in ("INR", "USD"):
        price = vm_hour(currency)
        rows = []
        for name in CONFIGS:
            u = usage(runs, name)
            if not u:
                continue
            llm_s = u["llm_s"] / u["cases"]
            for label, monthly in workloads:
                peak_s = monthly / DAYS_PER_MONTH * PEAK_HOUR_SHARE * llm_s
                vms = max(1, math.ceil(peak_s / (3600 * MAX_BUSY)))
                busy_h = monthly * llm_s / 3600
                rows.append([NAMES[name], label, f"{llm_s:.0f} s", f"{peak_s / 3600:.2f}", vms,
                             money(llm_s / 3600 * price["payg"], currency), f"{busy_h:,.1f} h",
                             money(busy_h * price["payg"], currency),
                             money(vms * HOURS_PER_MONTH * price["payg"], currency),
                             money(vms * HOURS_PER_MONTH * price["ri1"], currency),
                             money(vms * HOURS_PER_MONTH * price["ri3"], currency)])
        out += [f"In {currency}:", "",
                table(["Configuration", "Workload", "LLM time per conversation", "Peak-hour load (VMs kept busy)",
                       "VMs needed", "Busy-time cost per conversation", "Busy hours a month", "Busy-time cost a month",
                       "Always-on VMs, pay-as-you-go", "Always-on, 1-year reserved", "Always-on, 3-year reserved"],
                      rows), ""]
    out += ["### Price per million tokens: self-hosted (from the measured time per token) and hosted list prices", "",
            "Self-hosted: the pay-as-you-go price of one VM-second times the seconds a token takes on this machine "
            "(the least-squares fit above; a cached prompt token costs nothing to compute).", ""]
    rows = []
    for name in CONFIGS:
        m = latency_model([e for r in runs.get(name, {}).values() for e in calls(r)])
        if not m:
            continue
        for currency in ("INR", "USD"):
            per_s = vm_hour(currency)["payg"] / 3600
            rows.append([f"{NAMES[name]}, self-hosted", currency,
                         money(per_s * m["ms_per_prompt_token"] / 1000 * 1e6, currency), "-",
                         money(per_s * m["ms_per_output_token"] / 1000 * 1e6, currency)])
    for model in PRICES["hosted"]:
        for currency in ("INR", "USD"):
            p = model["per_million_tokens"]
            rows.append([f"{model['model']}, hosted list price", currency, money(p["input"][currency], currency),
                         money(p["cached_input"][currency], currency), money(p["output"][currency], currency)])
    out += [table(["Model", "Currency", "Prompt (input) token", "Cached prompt token", "Output token"], rows), ""]
    out += ["### The same tokens at hosted-API list prices (cost reference only: these models were not tested)", "",
            f"Tokens of the {NAMES[AFTER]} run, whose log records for every call how much of its prompt it shares "
            "with the previous call of the same step (the prompts are the same as without the cache). A hosted "
            "model's tokenizer counts somewhat differently, and its answers would differ. *Without caching*: every "
            "prompt token at the input price. *With caching*: the provider's automatic prompt caching as documented "
            "(`hosted_cached()`: nothing for the first call of a step in a conversation, nothing below 1,024 tokens, "
            "128-token steps), cached tokens at the cached-input price.", ""]
    rows = []
    t, u = hosted_tokens(runs, AFTER), usage(runs, AFTER)
    if u:
        for model in PRICES["hosted"]:
            for currency in ("INR", "USD"):
                p = {k: v[currency] / 1e6 for k, v in model["per_million_tokens"].items()}
                plain = (t["prompt"] * p["input"] + t["output"] * p["output"]) / u["cases"]
                cached = ((t["prompt"] - t["cached"]) * p["input"] + t["cached"] * p["cached_input"] +
                          t["output"] * p["output"]) / u["cases"]
                rows.append([model["model"], currency, f"{100 * t['cached'] / t['prompt']:.0f}%",
                             money(plain, currency), money(cached, currency),
                             money(plain * per_society, currency), money(cached * per_society, currency),
                             money(plain * per_society * SOCIETIES_SCALED, currency),
                             money(cached * per_society * SOCIETIES_SCALED, currency)])
    out.append(table(["Hosted model", "Currency", "Prompt tokens billed as cached", "Per conversation, no caching",
                      "Per conversation, with caching", "One society a month, no caching",
                      "One society a month, with caching", f"{SOCIETIES_SCALED} societies a month, no caching",
                      f"{SOCIETIES_SCALED} societies a month, with caching"], rows) if rows else "Not run yet.")
    if p1_ratio:
        out += ["", "### With the unreliable back-end (P1)", "",
                f"Measured on the {p1_ratio['cases']} cases run under both P0 and P1 with {NAMES[AFTER]}: under 20% "
                f"random tool faults a conversation used {p1_ratio['llm_s']:.2f}x the LLM time, "
                f"{p1_ratio['prompt']:.2f}x the prompt tokens and {p1_ratio['output']:.2f}x the output tokens, and "
                f"{p1_ratio['wall_s']:.2f}x the wall time. Applied to the busy-time cost above (one society, "
                f"{NAMES[AFTER]}):", ""]
        u = usage(runs, AFTER)
        if u:
            rows = []
            for currency in ("INR", "USD"):
                llm_s = u["llm_s"] / u["cases"]
                base = per_society * llm_s / 3600 * vm_hour(currency)["payg"]
                rows.append([currency, money(base, currency), money(base * p1_ratio["llm_s"], currency),
                             f"{p1_ratio['llm_s'] - 1:+.1%}"])
            out.append(table(["Currency", "Busy-time cost a month, P0", "Busy-time cost a month, P1", "Change"],
                             rows))
    out.append("")
    return out


# ------------------------------------------------------------------------------------------------ P1
def p1_section(runs: dict, results: dict) -> tuple[list[str], dict | None]:
    p1, p0 = runs.get("p1", {}), runs.get(AFTER, {})
    common = [c for c in CORE if c in p1 and c in p0]
    out = ["## Reliability: the recommended configuration under 20% random tool faults (P1)", "",
           "Profile P1_random, seed 121 (test plan section 7): each tool attempt fails with probability 0.2 "
           "(TIMEOUT 40%, SERVER_ERROR 40%, LOST_ACK 20%), up to 3 attempts per call with waits of 0.3 s and 0.6 s, "
           "and a breaker per tool opens after 3 failures in a row. Compared with the P0 run of the same cases.", ""]
    if not common:
        return out + ["Not run yet.", ""], None
    rows = []
    for name, per_log in ((AFTER, p0), ("p1", p1)):
        res = {c: results[name][c] for c in common}
        att = [a for c in common for a in per_log[c].attempts]
        faults = Counter(a.get("injected_fault") for a in att if a.get("injected_fault"))
        rows.append([NAMES[name], len(common), pct(sum(r["passed"] for r in res.values()), len(common)),
                     pct(sum(r["task_success"] for r in res.values()), len(common)),
                     sum(r["graceful_failure"] for r in res.values()),
                     sum(len(r["false_success_claims"]) for r in res.values()),
                     sum(1 for a in att if a["attempt"] == 1), len(att),
                     ", ".join(f"{k} {v}" for k, v in sorted(faults.items())) or "none",
                     sum(1 for a in att if a["attempt"] > 1),
                     f"{sum(a.get('wait_before_retry_s') or 0 for a in att):.1f} s",
                     sum(1 for c in common if any(a.get("breaker_after") == "OPEN" for a in per_log[c].attempts))])
    out.append(table(["Configuration", "Cases", "Passed", "Task success", "Graceful failures",
                      "False success claims", "Tool calls", "Tool attempts", "Injected faults", "Retries",
                      "Waiting before retries", "Cases with a breaker opened"], rows))
    u0, u1 = usage(runs, AFTER, common), usage(runs, "p1", common)
    ratio = {k: u1[k] / u0[k] for k in ("llm_s", "prompt", "output", "wall_s", "calls")}
    ratio["cases"] = len(common)
    out += ["", table(["Per conversation", "P0", "P1", "P1 / P0"],
                      [[label, f"{u0[k] / len(common):,.1f}", f"{u1[k] / len(common):,.1f}", f"{ratio[k]:.2f}"]
                       for label, k in (("LLM calls", "calls"), ("Prompt tokens", "prompt"),
                                        ("Output tokens", "output"), ("LLM time (s)", "llm_s"),
                                        ("Wall time (s)", "wall_s"))]), ""]
    rows = []
    for c in common:
        r0, r1 = results[AFTER][c], results["p1"][c]
        faults = [a for a in p1[c].attempts if a.get("injected_fault")]
        if faults or (r0["passed"], r0["task_success"]) != (r1["passed"], r1["task_success"]):
            rows.append([c, len(faults), ", ".join(sorted({a["tool"] for a in faults})) or "-",
                         ", ".join(r1["breakers_opened"]) or "-", f"{fmt(r0['passed'])} / {fmt(r0['task_success'])}",
                         f"{fmt(r1['passed'])} / {fmt(r1['task_success'])}", fmt(r1["graceful_failure"]),
                         "; ".join(sorted({x["check"] for x in r1["failed_checks"]})) or "-"])
    out += ["### Cases that met a fault or changed result", "",
            table(["Case", "Faults injected", "Tools hit", "Breakers opened", "P0 passed / success",
                   "P1 passed / success", "Graceful failure", "Failed checks under P1"], rows) if rows else "None.",
            ""]
    return out, ratio


# ------------------------------------------------------------------------------------------------ transcripts
def transcripts_section(runs: dict, results: dict) -> list[str]:
    a, b = AFTER, SMALL
    if not results.get(a) or not results.get(b):
        return []
    out = [f"## Transcripts of the cases where {NAMES[a]} and {NAMES[b]} differ", ""]
    for c in CORE:
        if c not in results[a] or c not in results[b]:
            continue
        ra, rb = results[a][c], results[b][c]
        if (ra["passed"], ra["task_success"]) == (rb["passed"], rb["task_success"]):
            continue
        out += [f"### {c}: {CASES[c]['title']}", ""]
        rows = []
        for n, spec in enumerate(CASES[c]["turns"], 1):
            ta = runs[a][c].turns[n - 1] if n <= len(runs[a][c].turns) else None
            tb = runs[b][c].turns[n - 1] if n <= len(runs[b][c].turns) else None
            rows.append([n, spec["user"], (ta.reply if ta else "-") or "-", (tb.reply if tb else "-") or "-"])
        out += [table(["Turn", "Resident", NAMES[a], NAMES[b]], rows), ""]
    return out


# ------------------------------------------------------------------------------------------------ dtype
def dtype_section(events: dict) -> list[str]:
    evs = [e for e in events.get("dtype", []) if e["event"] == "llm_call"]
    out = ["## Number format on this machine (setup)", "",
           "The first understand, plan and respond call of `logs/task4_privacy_runs.jsonl` (Task 4, made on another "
           "machine with native bfloat16) replayed with the same settings in each number format, one fresh model "
           "per format and no prefix cache (`scripts/task5_dtype_benchmark.py`).", ""]
    if not evs:
        return out + ["Not run yet.", ""]
    out.append(table(["dtype", "Step", "Prompt tokens", "Output tokens", "Latency", "Same output as the Task 4 log"],
                     [[e["dtype"], e["stage"], e["prompt_tokens"], e["completion_tokens"], sec(e["latency_ms"]),
                       fmt(e["same_output_as_source"])] for e in evs]))
    totals = defaultdict(float)
    for e in evs:
        totals[e["dtype"]] += e["latency_ms"]
    if len(totals) > 1:
        fastest = min(totals, key=totals.get)
        out += ["", "Total: " + "; ".join(f"{d} {sec(ms)}" for d, ms in totals.items()) +
                f". {fastest} is {max(totals.values()) / totals[fastest]:.2f}x as fast as the slowest."]
    out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/task5_evidence.md")
    args = parser.parse_args()
    events, runs = load()
    results = judge(runs)
    judged = must_include(runs)
    p1_lines, p1_ratio = p1_section(runs, results)
    lines = ["# Task 5 evidence (generated)", "",
             "Generated by `python scripts/task5_report.py` from the logs listed below; do not edit by hand. The "
             "write-up is [task5_models_cost.md](task5_models_cost.md).", ""]
    lines += runs_section(events)
    lines += dtype_section(events)
    lines += quality_section(runs, results, judged)
    lines += paired_section(runs, results)
    lines += must_include_section(judged)
    lines += speed_section(runs)
    lines += repeats_section(events)
    lines += cache_section(runs, results)
    lines += cost_section(runs, p1_ratio)
    lines += p1_lines
    lines += transcripts_section(runs, results)
    out = ROOT / args.out
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
