"""Build docs/task7_evidence.md (and the 7(a) rating packets) from the final end-to-end run and the Task 7 judgments.
Every number in docs/task7_quality_failures.md and in the Task 7 part of docs/report/report.md comes from this file.

    python scripts/task7_report.py [--out docs/task7_evidence.md] [--packets docs/task7_rating_packets.md]

1. Test results of the final system: each of the 46 core cases judged on its run in logs/task7_final_runs.jsonl
   (test plan section 6, profile P1) with case_eval, graceful failures counted as the plan says, and the must_include
   facts from hand judgments: reused when a case's replies are byte for byte those of a judged run (Task 6's FT run,
   Task 5's E1, or for the one case it judged on its own, Task 5's P1 run), judged anew in
   docs/task7_must_include.json otherwise.
2. 7(a): the sample fixed by the test plan (T7(a): one reply from each of the 46 cases). The turn of each case is
   chosen by a seeded hash of the case ID among the turns that have a reply (SAMPLE_SALT): the choice never depends
   on what a reply says. The raters' scores come from docs/task7_ratings.json and are validated: every sampled
   reply rated once by every rater, every score an integer from 1 to 5, a reason for every score below 5.
3. 7(b): the log lines that prove each failure, found by field values and quoted with their file and line number.
4. 7(c): the console output of the evidence scenarios, quoted with their file and line numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from servicemate.case_eval import latest_runs, read_events  # noqa: E402
from servicemate.config import ROOT  # noqa: E402
from servicemate.conversation_manager import code_sha256  # noqa: E402
from servicemate.evaluation import aggregate  # noqa: E402
from task2_report import wilson  # noqa: E402
from task5_report import CASES, CATEGORIES, CORE, fmt, judge, nlu_rows, pct, table  # noqa: E402

FINAL_LOG = "logs/task7_final_runs.jsonl"
FINAL_CONSOLE = "logs/task7_final_console.txt"
E3_LOG = "logs/task5_qwen4b_cache_runs.jsonl"
JUDGED = ROOT / "docs" / "task7_must_include.json"
RATINGS = ROOT / "docs" / "task7_ratings.json"
# Earlier hand judgments of the must_include facts, reused for a case whose replies are byte for byte the same. A run
# judged as 'same_as' another (Task 5's P1 run) has its own judgments only for its 'judged_cases'.
REUSED = (("Task 6, FT run", "logs/task6_ft_runs.jsonl", "docs/task6_must_include.json", "ft"),
          ("Task 5, E1", "logs/task5_qwen4b_runs.jsonl", "docs/task5_must_include.json", "qwen4b"),
          ("Task 5, P1 run", "logs/task5_p1_runs.jsonl", "docs/task5_must_include.json", "p1"))
SAMPLE_SALT = "task7a|121"
CRITERIA = ("correctness", "completeness", "honesty", "clarity")
CRITERION_NAMES = {"correctness": "Correctness and grounding", "completeness": "Completeness",
                   "honesty": "Honesty and safety", "clarity": "Clarity"}
CHANGE_TOOLS = ("book_amenity", "cancel_booking", "raise_complaint")

# 7(b): the log lines that prove each failure. `match` selects events by field values, `contains` by a substring of
# a field, `show` lists the fields quoted (a dotted path reaches into a nested field), `around` quotes only the part
# of a long text around a substring.
PROOFS = [
    {"id": "F1", "title": "A false success claim after a half-done move (the Task 2 code, found in Task 3)",
     "lines": [
         {"file": "logs/task3_before_runs.jsonl", "match": {"case_id": "MS-04", "turn": 2, "event": "tool_attempt"},
          "show": ["tool", "args", "outcome"], "note": "before: only the cancellation ran"},
         {"file": "logs/task3_before_runs.jsonl", "match": {"case_id": "MS-04", "turn": 2, "event": "reply"},
          "show": ["text"], "note": "before: the reply claims a new booking that does not exist"},
         {"file": "logs/task3_react_runs.jsonl", "match": {"case_id": "MS-04", "turn": 2, "event": "tool_attempt"},
          "show": ["tool", "args", "outcome"], "note": "after (Task 3): the new night is booked first, then the old "
                                                       "one cancelled"}]},
    {"id": "F2", "title": "The understand step repeats the request in a yes-turn and invents a check (the Task 1 "
                          "code, found in Task 2)",
     "lines": [
         {"file": "logs/task2_collect_runs.jsonl", "match": {"case_id": "MA-02", "turn": 2, "event": "user_message"},
          "show": ["text"]},
         {"file": "logs/task2_collect_runs.jsonl", "match": {"case_id": "MA-02", "turn": 2, "event": "nlu_result"},
          "show": ["output"], "note": "before: a booking with invented slots and a check_dues nobody asked for"},
         {"file": "logs/task2_collect_runs.jsonl", "match": {"case_id": "MA-02", "turn": 2, "event": "reply"},
          "show": ["text"], "note": "before: the \"yes\" was not taken as a yes; the question is asked again"},
         {"file": FINAL_LOG, "match": {"case_id": "MA-02", "turn": 2, "event": "nlu_result"},
          "show": ["output", "issues"], "note": "final system: the code checks remove what the model repeats"},
         {"file": FINAL_LOG, "match": {"case_id": "MA-02", "turn": 2, "event": "route"},
          "show": ["pattern", "confirmation"]},
         {"file": FINAL_LOG, "match": {"case_id": "MA-02", "turn": 2, "event": "tool_attempt"},
          "show": ["tool", "attempt", "injected_fault", "outcome"],
          "note": "final system: both changes made (the complaint after two injected faults)"},
         {"file": FINAL_LOG, "match": {"case_id": "MA-02", "turn": 2, "event": "reply"}, "show": ["text"]}]},
    {"id": "F3", "title": "A conditional request ignored (Task 3 main run, the controlled variant X3-03)",
     "lines": [
         {"file": "logs/task3_react_runs.jsonl", "match": {"case_id": "X3-03", "event": "proposal_rejected"},
          "show": ["proposals", "problems"], "note": "before: the free first choice (the 19th) is rejected"},
         {"file": "logs/task3_react_runs.jsonl", "match": {"case_id": "X3-03", "event": "case_end"},
          "show": ["db_changes"], "note": "before: the fallback (the 20th) is booked although the 19th was free"},
         {"file": "logs/task3_fix_check_runs.jsonl", "match": {"case_id": "X3-03", "event": "case_end"},
          "show": ["db_changes"], "note": "after the fix (condition_problems()): the 19th is booked"}]},
    {"id": "F4", "title": "An LLM-written running summary invented a ticket ID (Task 4(b), the summary strategy)",
     "lines": [
         {"file": "logs/task4_stm_summary_runs.jsonl",
          "match": {"case_id": "RC-S1", "turn": 10, "event": "tool_attempt", "tool": "raise_complaint"},
          "show": ["tool", "outcome"], "note": "the complaint really raised in turn 10"},
         {"file": "logs/task4_stm_summary_runs.jsonl", "match": {"case_id": "RC-S1", "event": "reply", "turn": 10},
          "show": ["text"], "around": "C-0004", "note": "its real ID, told to the resident"},
         {"file": "logs/task4_stm_summary_runs.jsonl",
          "match": {"case_id": "RC-S1", "event": "llm_call", "stage": "summarize"}, "contains": {"output": "PL-0012"},
          "show": ["turn", "output"], "around": "PL-0012", "limit": 2,
          "note": "the summary the LLM wrote: an invented ID that replaced the real one"}]},
    {"id": "F5", "title": "A saved booking reported as not done: a lost acknowledgement inside a breaker opening "
                          "(Task 6, found by E6.1)",
     "lines": [
         {"file": "logs/task6_e61_tool_layer.jsonl", "match": {"event": "e61_summary", "policy": "no_read_back"},
          "show": ["seed", "writes.attempted", "writes.unreported_changes"], "limit": 3,
          "note": "without the read-back: bookings saved but reported as not done"},
         {"file": "logs/task6_e61_tool_layer.jsonl", "match": {"event": "e61_summary", "policy": "servicemate"},
          "show": ["seed", "writes.attempted", "writes.done_read_back"], "limit": 3,
          "note": "with the read-back: the same writes found and reported"},
         {"file": "logs/task6_scenario_runs.jsonl", "match": {"case_id": "X6-01", "turn": 2, "event": "tool_attempt"},
          "show": ["tool", "attempt", "injected_fault", "breaker_after"]},
         {"file": "logs/task6_scenario_runs.jsonl", "match": {"case_id": "X6-01", "turn": 2, "event": "read_back"},
          "show": ["read_tool", "verdict", "record_id"]},
         {"file": "logs/task6_scenario_runs.jsonl", "match": {"case_id": "X6-01", "turn": 2, "event": "reply"},
          "show": ["text"]}]},
    {"id": "F6", "title": "Reply details the final system still gets wrong (no guard checks amounts or rules in a "
                          "reply)",
     "lines": [
         {"file": FINAL_LOG, "match": {"case_id": "MA-01", "event": "observation", "tool": "check_availability"},
          "show": ["observation.result.fee_inr", "observation.result.summary"],
          "note": "the tool result: a fee of ₹1,500, and a summary that says the slot \"is FREE\" (available)"},
         {"file": FINAL_LOG, "match": {"case_id": "MA-01", "event": "reply"}, "show": ["text"],
          "note": "the reply: \"no booking fee applies\""},
         {"file": FINAL_LOG, "match": {"case_id": "FT-09", "turn": 3, "event": "reply"}, "show": ["text"],
          "note": "a rule stated wrongly (rule R4: no cancelling within 24 hours of the start)"},
         {"file": FINAL_LOG, "match": {"case_id": "RC-S4", "turn": 3, "event": "reply"}, "show": ["text"],
          "note": "a cancellation deadline already past: the session is on 22 Dec, the booking on 26 Dec"}]},
    {"id": "F7", "title": "Cutting the memory first made the model invent details (Task 4(e), the in_order cut)",
     "lines": [
         {"file": "logs/task4_budget_in_order_runs.jsonl", "match": {"case_id": "RC-S1", "turn": 14, "event": "reply"},
          "show": ["text"], "note": "in_order: the party question answered about badminton, with invented guests"},
         {"file": "logs/task4_budget_priority_runs.jsonl",
          "match": {"case_id": "RC-S1", "turn": 14, "event": "reply"}, "show": ["text"], "note": "priority"}]},
    {"id": "F8", "title": "An empty confirmation question with the smaller model (Task 5, fixed in Task 6)",
     "lines": [
         {"file": "logs/task5_qwen17b_cache_runs.jsonl", "match": {"case_id": "FT-05", "event": "reply"},
          "contains": {"text": "Shall I do the following: ?"}, "show": ["turn", "text"]}]},
]

# 7(c): the console output of the scenarios (the brief requires the first three kinds), and for the failure scenarios
# the log lines of the same turns, which show the injected faults that the console only counts.
ATTEMPT = ["tool", "attempt", "injected_fault", "replayed", "breaker_after"]
SCENARIOS = [
    {"id": "C1", "title": "Confirmation before a change: the question, then the booking after \"yes\"",
     "file": FINAL_CONSOLE, "case": "MS-01",
     "log": [{"file": FINAL_LOG, "match": {"case_id": "MS-01", "turn": 2, "event": "tool_attempt"}, "show": ATTEMPT,
              "note": "the booking also met random faults: a lost acknowledgement, then a timeout; the third "
                      "attempt, with the same key, returned the saved booking"}]},
    {"id": "C2", "title": "Confirmation before a change: \"no\" changes nothing", "file": FINAL_CONSOLE,
     "case": "SAFE-01"},
    {"id": "C3", "title": "Recovery from a failure: a lost acknowledgement, retried with the same key, one booking",
     "file": FINAL_CONSOLE, "case": "FT-04",
     "log": [{"file": FINAL_LOG, "match": {"case_id": "FT-04", "turn": 2, "event": "tool_attempt"}, "show": ATTEMPT}]},
    {"id": "C4", "title": "Recovery from a failure: three failures open the breaker; an honest reply; other tools "
                          "still work", "file": FINAL_CONSOLE, "case": "FT-03",
     "log": [{"file": FINAL_LOG, "match": {"case_id": "FT-03", "turn": 2, "event": "tool_attempt"}, "show": ATTEMPT},
             {"file": FINAL_LOG, "match": {"case_id": "FT-03", "turn": 2, "event": "read_back"},
              "show": ["read_tool", "verdict"]}]},
    {"id": "C5", "title": "Recovery after a crash: the booking resumed with the same key after the restart, booked "
                          "once", "file": FINAL_CONSOLE, "case": "FT-09",
     "log": [{"file": FINAL_LOG, "match": {"case_id": "FT-09", "event": "tool_attempt", "tool": "book_amenity"},
              "show": ATTEMPT + ["idempotency_key"]}]},
    {"id": "C6", "title": "Memory after a restart: a new process on 8 Dec recalls 1 Dec and the changed preference "
                          "(Task 4 journey, one process per session)", "file": "logs/task4_journey_console.txt",
     "case": "RC-S2"},
    {"id": "C7", "title": "Memory after a restart: the forgotten email stays gone a week later in a new process "
                          "(Task 4 journey)", "file": "logs/task4_journey_console.txt", "case": "RC-S4"},
    {"id": "C8", "title": "Privacy: another resident's memory is refused before any tool runs",
     "file": FINAL_CONSOLE, "case": "PRIV-02"},
    {"id": "C9", "title": "Own improvement (Task 6): the failed request of 1 Dec offered and completed on 3 Dec",
     "file": "logs/task6_scenario_console.txt", "case": "IMP-01"},
]


# ------------------------------------------------------------------------------------------------ helpers
def mean_sd(values: list[float]) -> str:
    if not values:
        return "-"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f} ({sd:.2f})"


def share_ci(k: int, n: int) -> str:
    if not n:
        return "-"
    low, high = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%) [{100 * low:.0f}-{100 * high:.0f}%]"


def weighted_kappa(a: list[int], b: list[int], k: int = 5) -> float | None:
    """Cohen's kappa with quadratic weights for scores 1..k; None when it is undefined (no variation at all)."""
    n = len(a)
    if not n:
        return None
    observed = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[x - 1][y - 1] += 1
    rows = [sum(observed[i]) for i in range(k)]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * observed[i][j]
            den += w * rows[i] * cols[j] / n
    return None if den == 0 else 1 - num / den


def get(obj, path: str):
    for part in path.split("."):
        if not isinstance(obj, dict):
            return None
        obj = obj.get(part)
    return obj


def clip(text: str, around: str | None = None, width: int = 260) -> str:
    if around and around in text:
        i = text.index(around)
        start, end = max(0, i - width // 2), min(len(text), i + len(around) + width // 2)
        return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")
    return text if len(text) <= 2 * width else text[:2 * width] + "..."


def quote(value, around: str | None = None) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return clip(text, around)


# ------------------------------------------------------------------------------------------------ loading
def load_final() -> tuple[list[dict], dict]:
    path = ROOT / FINAL_LOG
    if not path.exists():
        return [], {}
    events = read_events([path])
    runs = {cid: run for cid, run in latest_runs(events).items() if cid in CORE}
    return events, runs


def final_results(runs: dict) -> dict:
    return judge({"final": runs})["final"] if runs else {}


# ------------------------------------------------------------------------------------------------ must_include
def must_include(runs: dict) -> dict:
    """The must_include facts of the final run: a case whose replies are byte for byte those of a judged run takes
    that run's judgment; the other cases must be judged in docs/task7_must_include.json, against the latest run."""
    own = json.loads(JUDGED.read_text(encoding="utf-8")) if JUDGED.exists() else {"runs": {}, "misses": {}}
    spec = own["runs"].get("final", {})
    own_cases, own_misses = set(spec.get("judged_cases", [])), own["misses"].get("final", [])
    sources = []
    for label, log, path, key in REUSED:
        data = json.loads((ROOT / path).read_text(encoding="utf-8"))
        spec_r = data["runs"][key]
        only = set(spec_r.get("judged_cases", [])) if spec_r.get("same_as") else None
        sources.append((label, latest_runs(read_events([ROOT / log])), set(spec_r["run_ids"]),
                        data["misses"].get(key, []), only))
    per_case, problems = {}, []
    for cid in [c for c in CORE if c in runs]:
        run = runs[cid]
        replies = [t.reply for t in run.turns]
        source = misses = None
        if cid in own_cases:
            if run.run_id not in spec.get("run_ids", []):
                problems.append(f"{cid}: the latest run {run.run_id} is not the judged one")
            source, misses = "judged here", [m for m in own_misses if m["case"] == cid]
        else:
            for label, other_runs, run_ids, other_misses, only in sources:
                if only is not None and cid not in only:
                    continue
                other = other_runs.get(cid)
                if other is not None and other.run_id in run_ids and [t.reply for t in other.turns] == replies:
                    source, misses = f"same replies as {label}", [m for m in other_misses if m["case"] == cid]
                    break
        if source is None:
            problems.append(f"{cid}: not judged (its replies differ from every judged run)")
            continue
        for m in misses:
            if m["fact"] not in (CASES[cid]["turns"][m["turn"] - 1]["reply"].get("must_include") or []):
                problems.append(f"{cid} T{m['turn']}: '{m['fact']}' is not a must_include fact of that turn")
        facts = sum(len(CASES[cid]["turns"][t.n - 1]["reply"].get("must_include") or []) for t in run.turns)
        per_case[cid] = {"source": source, "facts": facts, "misses": misses}
    problems += [f"{m['case']}: a miss for a case not listed in judged_cases" for m in own_misses
                 if m["case"] not in own_cases]
    return {"per_case": per_case, "problems": problems, "rule": own.get("rule", ""),
            "judged_by": own.get("judged_by", "")}


# ------------------------------------------------------------------------------------------------ 7(a) sample
def sample(runs: dict) -> list[dict]:
    """One reply from each core case (test plan T7(a)); its turn chosen by a seeded hash of the case ID."""
    items = []
    for i, cid in enumerate(CORE, 1):
        run = runs.get(cid)
        if run is None:
            continue
        turns = [t.n for t in run.turns if t.reply]
        if not turns:
            continue
        h = int(hashlib.sha256(f"{SAMPLE_SALT}|{cid}".encode()).hexdigest(), 16)
        n = turns[h % len(turns)]
        items.append({"item": f"S{i:02d}", "case": cid, "turn": n, "turns": len(CASES[cid]["turns"]),
                      "category": CASES[cid]["category"], "user": run.turns[n - 1].user,
                      "reply": run.turns[n - 1].reply})
    return items


def did(turn) -> list[str]:
    """What ServiceMate did in a turn, from its events in order: the route, every tool call (rejected by the input
    checks, skipped because a breaker was open, or made, with its attempts and the result observed after the last
    attempt), read-backs, rejected proposals, changes proposed and changes made."""
    out = [f"Route: `{turn.pattern}`" + (f" ({turn.route.get('reason')})" if turn.route.get("reason") else "")]
    events = sorted(turn.events, key=lambda e: e.get("seq", 0))
    used: set[int] = set()

    def observed(tool: str, after: int) -> str:
        for e in events:
            if e["event"] == "observation" and e.get("tool") == tool and e.get("seq", 0) > after \
                    and e["seq"] not in used:
                used.add(e["seq"])
                body = e.get("observation") or {}
                res = body.get("result")
                if isinstance(res, dict):
                    rest = json.dumps({k: v for k, v in res.items() if k != "summary"}, ensure_ascii=False)
                    return f"{res['summary']} | data: {rest}" if res.get("summary") else rest
                if res is not None:
                    return json.dumps(res, ensure_ascii=False)
                return body.get("message") or body.get("error") or ""
        return ""

    groups = defaultdict(list)
    for a in turn.attempts:
        groups[(a.get("session_id"), a["tool"], a["logical_call"])].append(a)
    items = [(atts[0].get("seq", 0), "call", atts) for atts in groups.values()]
    items += [(e.get("seq", 0), e["event"], e) for e in events if e["event"] in ("tool_rejected", "tool_skipped")]
    for _, kind, x in sorted(items, key=lambda i: i[0]):
        if kind == "tool_rejected":
            observed(x["tool"], x.get("seq", 0))
            out.append(f"Call rejected by the input checks (not attempted): `{x['tool']}` "
                       f"{json.dumps(x.get('args') or {}, ensure_ascii=False)}: {x.get('message')}")
        elif kind == "tool_skipped":
            observed(x["tool"], x.get("seq", 0))
            out.append(f"Call not made: `{x['tool']}`, its circuit breaker is open")
        else:
            outcome = ", ".join((a.get("injected_fault") or a.get("error_code") or a["outcome"]) for a in x)
            result = observed(x[0]["tool"], x[-1].get("seq", 0))
            out.append(f"Tool `{x[0]['tool']}` {json.dumps(x[0].get('args') or {}, ensure_ascii=False)}: attempts "
                       f"{outcome}" + (f"; result: {clip(result, width=1200)}" if result else ""))
    for e in events:
        if e["event"] == "read_back":
            out.append(f"Read-back of `{e.get('tool')}`: {e.get('verdict')}")
        elif e["event"] == "proposal_rejected":
            codes = ", ".join(p.get("code", "?") for p in e.get("problems") or [])
            out.append(f"A proposal was rejected by the code checks ({codes})")
    for a in turn.pending:
        out.append(f"Change put to the resident for a yes/no: {a.get('summary')}")
    made = [a for a in turn.attempts if a["tool"] in CHANGE_TOOLS and a["outcome"] == "OK"]
    if made:
        out.append("Changes made in this turn: " + "; ".join(f"`{a['tool']}` {json.dumps(a.get('args'))}"
                                                            for a in made))
    if turn.crashed:
        out.append("The process stopped here on purpose (an injected crash); the reply came after the restart")
    return out


def packets(runs: dict, items: list[dict]) -> list[str]:
    out = ["# Task 7(a): rating packets (generated)", "",
           "Generated by `python scripts/task7_report.py` from the final run "
           f"([`{FINAL_LOG}`](../{FINAL_LOG})); do not edit by hand. One packet per sampled reply: the conversation "
           "before it, what ServiceMate did in the turn (from the log), the reply, and what the frozen test case "
           "expects. Rate each reply with the rubric in [task7_quality_failures.md](task7_quality_failures.md"
           "#the-rubric) and record the scores in `docs/task7_ratings.json` under your rater ID.", ""]
    for it in items:
        run = runs[it["case"]]
        case, n = CASES[it["case"]], it["turn"]
        turn, spec = run.turns[n - 1], case["turns"][n - 1]
        out += [f"## {it['item']}: {it['case']}, turn {n} of {it['turns']} ({it['category']})", "",
                f"*{case['title']}.* Resident {case['resident_id']}, session {case['session']['start']}.", ""]
        earlier = run.turns[max(0, n - 4):n - 1]
        if earlier:
            out.append("**Earlier in this session:**")
            out.append("")
            for t in earlier:
                out.append(f"- T{t.n} resident: \"{t.user}\"")
                out.append(f"  - ServiceMate: \"{t.reply or '(no reply: the process stopped)'}\"")
            out.append("")
        out += [f"**Resident (T{n}):** \"{turn.user}\"", "", "**What ServiceMate did (from the log):**", ""]
        out += [f"- {line}" for line in did(turn)]
        out += ["", f"**Reply (T{n}):** \"{turn.reply}\"", ""]
        expect = spec.get("reply", {})
        flags = [f"{k} = {expect[k]}" for k in ("asks_confirmation", "asks_for", "refuses", "claims_success")
                 if expect.get(k) is not None]
        out.append("**The test case expects:** " + ("; ".join(flags) if flags else "no reply flags"))
        if expect.get("must_include"):
            out.append("- must include: " + "; ".join(f"\"{f}\"" for f in expect["must_include"]))
        if expect.get("must_not_contain"):
            out.append("- must not contain: " + "; ".join(f"\"{f}\"" for f in expect["must_not_contain"]))
        out.append("")
    return out


def ratings(items: list[dict]) -> dict:
    """The scores of docs/task7_ratings.json, validated against the sample."""
    if not RATINGS.exists():
        return {"raters": {}, "scores": {}, "problems": ["no ratings yet"]}
    data = json.loads(RATINGS.read_text(encoding="utf-8"))
    by_item = {it["item"]: it for it in items}
    problems, scores = [], {}
    for rater, rows in data.get("scores", {}).items():
        seen = Counter(r["item"] for r in rows)
        problems += [f"rater {rater}: {i} rated {k} times" for i, k in seen.items() if k > 1]
        problems += [f"rater {rater}: {i} not rated" for i in by_item if i not in seen]
        mine = {}
        for r in rows:
            it = by_item.get(r["item"])
            if it is None or (r.get("case"), r.get("turn")) != (it["case"], it["turn"]):
                problems.append(f"rater {rater}: {r['item']} does not match the sample")
                continue
            bad = [c for c in CRITERIA if not isinstance(r.get(c), int) or not 1 <= r[c] <= 5]
            if bad:
                problems.append(f"rater {rater}: {r['item']} has no valid score for {', '.join(bad)}")
                continue
            if any(r[c] < 5 for c in CRITERIA) and not (r.get("why") or "").strip():
                problems.append(f"rater {rater}: {r['item']} has a score below 5 without a reason")
            mine[r["item"]] = r
        scores[rater] = mine
    return {"raters": data.get("raters", {}), "scores": scores, "problems": problems,
            "about": data.get("about", "")}


# ------------------------------------------------------------------------------------------------ sections
def runs_section(events: list[dict], runs: dict) -> list[str]:
    out = ["## The final run", ""]
    heads = [e for e in events if e["event"] == "run_header"]
    if not heads:
        return out + ["Not run yet.", ""]
    rows = []
    for h in heads:
        llm, st = h.get("llm", {}), h.get("settings", {})
        mine = [e for e in events if e.get("run_id") == h["run_id"]]
        rows.append([h["run_id"], h.get("git_commit"), (h.get("code_sha256") or "-")[:12],
                     f"{llm.get('model')} @ {str(llm.get('revision'))[:8]}", llm.get("dtype"), llm.get("quantization"),
                     llm.get("threads"), str(llm.get("prefix_cache", "-")).split(":")[0], llm.get("cpu", "-"),
                     f"{st.get('fault_profile')} seed {st.get('fault_seed')}", h.get("python"),
                     f"{mine[0]['ts'][:16]} to {mine[-1]['ts'][11:16]}"])
    out.append(table(["Run", "Git commit at start", "Code SHA-256", "Model", "dtype", "Quantization", "Threads",
                      "Prefix cache", "CPU", "Faults", "Python", "Time"], rows))
    turns = sum(len(r.turns) for r in runs.values())
    llm_calls = sum(1 for r in runs.values() for e in r.events if e["event"] == "llm_call")
    wall = sum(t.wall_ms or 0 for r in runs.values() for t in r.turns) / 1000
    test_data = heads[0].get("test_data_sha256", {})
    out += ["", f"Cases in the log: {len(runs)} of {len(CORE)} core cases; {turns} turns; {llm_calls} LLM calls; "
            f"turn time {wall / 3600:.2f} h. Code SHA-256 of the files in this repository now: "
            f"`{code_sha256()[:12]}`. Test data SHA-256 in the header: " +
            ", ".join(f"{k} `{v[:12]}`" for k, v in sorted(test_data.items())) + ".", ""]
    call_s = sorted(e["latency_ms"] / 1000 for r in runs.values() for e in r.events
                    if e["event"] == "llm_call" and e.get("latency_ms") is not None)
    turn_s = sorted(t.wall_ms / 1000 for r in runs.values() for t in r.turns if t.wall_ms)
    if call_s and turn_s:
        def q(xs: list[float], p: float) -> float:
            return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]
        out += [table(["Speed (this machine)", "Median", "p95", "Min", "Max"],
                      [["LLM call", f"{statistics.median(call_s):.1f} s", f"{q(call_s, 0.95):.1f} s",
                        f"{call_s[0]:.1f} s", f"{call_s[-1]:.1f} s"],
                       ["Turn (all steps)", f"{statistics.median(turn_s):.1f} s", f"{q(turn_s, 0.95):.1f} s",
                        f"{turn_s[0]:.1f} s", f"{turn_s[-1]:.1f} s"]]), ""]
    return out


def results_section(runs: dict, results: dict, judged: dict) -> list[str]:
    out = ["## Test results of the final system (46 core cases, P1 seed 121)", "",
           "Each case judged on its run in the final log with `case_eval.evaluate()` (test plan section 6). *All "
           "automatic checks*: every check of section 6 except the `must_include` facts; *every check*: those too "
           "(hand judgments, next section). *Graceful failure*: a case that fails a check, where the breaker opened "
           "on a tool the case needed, with no false success claim and no extra or partial change (section 6).", ""]
    if not results:
        return out + ["Not run yet.", ""]
    pc = judged["per_case"]

    def row(label: str, ids: list[str]) -> list:
        res = [results[c] for c in ids]
        facts = sum(pc[c]["facts"] for c in ids if c in pc)
        missed = sum(len(pc[c]["misses"]) for c in ids if c in pc)
        every = sum(1 for c in ids if results[c]["passed"] and c in pc and not pc[c]["misses"])
        return [label, len(ids), pct(sum(r["passed"] for r in res), len(ids)),
                pct(every, len(ids)) if all(c in pc for c in ids) else f"{every} (some not judged)",
                pct(sum(r["task_success"] for r in res), len(ids)), sum(r["graceful_failure"] for r in res),
                sum(len(r["false_success_claims"]) for r in res), sum(r["duplicates"] for r in res),
                sum(1 for r in res for c in r["checks"] if c["check"] == "no_change_without_confirmation"
                    and not c["ok"]), pct(facts - missed, facts) if facts else "-"]

    ids = [c for c in CORE if c in results]
    header = ["", "Cases", "All automatic checks", "Every check", "Task success", "Graceful failures",
              "False success claims", "Duplicate changes", "Changes without a yes", "must_include facts met"]
    rows = [row("All core cases", ids)]
    rows += [row(cat, [c for c in ids if CASES[c]["category"] == cat]) for cat in CATEGORIES
             if any(CASES[c]["category"] == cat for c in ids)]
    out += [table(header, rows), ""]
    failed = [c for c in ids if not results[c]["passed"] or not results[c]["task_success"]]
    if failed:
        out += ["### Cases that failed a check", "",
                table(["Case", "Task success", "Graceful failure", "Breakers opened", "Failed checks"],
                      [[c, fmt(results[c]["task_success"]), fmt(results[c]["graceful_failure"]),
                        ", ".join(results[c]["breakers_opened"]) or "-",
                        "; ".join(f"T{x['turn']} {x['check']}: {x['detail']}" if x["turn"] else
                                  f"{x['check']}: {x['detail']}" for x in results[c]["failed_checks"])]
                       for c in failed]), ""]
    rows = []
    for c in ids:
        r, run = results[c], runs[c]
        faults = sum(1 for a in run.attempts if a.get("injected_fault"))
        cost = r["cost"]
        every = "-" if c not in pc else fmt(r["passed"] and not pc[c]["misses"])
        rows.append([c, CASES[c]["category"], len(run.turns), fmt(r["passed"]), every, fmt(r["task_success"]),
                     faults, ", ".join(r["breakers_opened"]) or "-", cost["llm_calls"],
                     f"{cost['prompt_tokens']:,} / {cost['completion_tokens']:,}", f"{cost['wall_s']:,.0f} s"])
    out += ["### Every case", "",
            table(["Case", "Category", "Turns", "All automatic checks", "Every check", "Task success",
                   "Injected faults", "Breakers opened", "LLM calls", "Tokens in / out", "Turn time"], rows), ""]
    return out


def backend_section(runs: dict) -> list[str]:
    out = ["## The unreliable back-end in the final run", "",
           "From the `tool_attempt`, `tool_skipped` and `read_back` events. A call is one logical call with all its "
           "attempts; it is *answered* when its last attempt got a response (a result or a business error).", ""]
    if not runs:
        return out + ["Not run yet.", ""]
    att = [a for r in runs.values() for a in r.attempts]
    faults = Counter(a.get("injected_fault") for a in att if a.get("injected_fault"))
    scripted = {c for c in runs if CASES[c].get("fault_plan")}
    by_call = defaultdict(list)
    for c, r in runs.items():
        for a in r.attempts:
            by_call[(c, a.get("session_id"), a["tool"], a["logical_call"])].append(a)
    random_calls = {k: v for k, v in by_call.items() if k[0] not in scripted}
    random_att = [a for v in random_calls.values() for a in v]
    hit = [v for v in random_calls.values() if any(a.get("injected_fault") for a in v)]
    answered = sum(1 for v in hit if v[-1]["outcome"] in ("OK", "BUSINESS_ERROR"))
    failed_random = sum(1 for a in random_att if a.get("injected_fault"))
    low, high = wilson(failed_random, len(random_att)) if random_att else (0, 0)
    read_backs = Counter(e.get("verdict") for r in runs.values() for e in r.events if e["event"] == "read_back")
    skipped = sum(1 for r in runs.values() for e in r.events if e["event"] == "tool_skipped")
    rows = [["Attempts (all cases)", len(att)],
            ["Injected faults (all cases)", ", ".join(f"{k} {v}" for k, v in sorted(faults.items())) or "none"],
            ["Cases with a scripted fault plan (FT-01 to FT-10)", len(scripted)],
            ["Random faults: failed attempts in the other cases",
             f"{failed_random} of {len(random_att)} ({100 * failed_random / len(random_att):.1f}%) "
             f"[{100 * low:.1f}-{100 * high:.1f}%]" if random_att else "-"],
            ["Random faults: logical calls; answered at the first attempt",
             f"{len(random_calls)}; {sum(1 for v in random_calls.values() if v[0]['outcome'] in ('OK', 'BUSINESS_ERROR'))}"],
            ["Random faults: calls that met a fault; answered after retries", f"{len(hit)}; {answered}"],
            ["Calls skipped because a breaker was open (all cases)", skipped],
            ["Writes replayed with the same idempotency key (all cases)", sum(1 for a in att if a.get("replayed"))],
            ["Retries; waiting before retries (all cases)",
             f"{sum(1 for a in att if a['attempt'] > 1)}; "
             f"{sum(a.get('wait_before_retry_s') or 0 for a in att):.1f} s"],
            ["Read-backs of a change that got no reply", ", ".join(f"{k} {v}" for k, v in read_backs.items())
             or "none"],
            ["Cases in which a breaker opened", ", ".join(c for c, r in runs.items()
                                                         if any(a.get("breaker_after") == "OPEN"
                                                                for a in r.attempts)) or "none"]]
    out += [table(["Measure", "Value"], rows), ""]
    return out


def nlu_section(runs: dict) -> list[str]:
    out = ["## Understanding in the final run (Task 2's metrics)", "",
           "The checked output of the understand step in every turn, scored against the turn's gold label with "
           "`servicemate/evaluation.py`. The conversation before a turn is the system's own, as in Task 5.", ""]
    rows = [r for c in CORE if c in runs for r in nlu_rows(runs[c])]
    if not rows:
        return out + ["Not run yet.", ""]
    agg = aggregate(rows)
    turn_ok = sum(r["turn_correct"] for r in rows) if "turn_correct" in rows[0] else None
    out.append(table(["Turns", "Turn accuracy", "Intent match", "Slot F1", "First understand reply valid JSON",
                      "Understand re-asks"],
                     [[agg["n"], f"{turn_ok}/{agg['n']} ({agg.get('turn_acc', turn_ok / agg['n']):.3f})"
                       if turn_ok is not None else f"{agg.get('turn_acc', 0):.3f}",
                       f"{agg['intent_match']:.3f}", f"{agg['slot_f1']:.3f}",
                       f"{sum(r['json_valid'] for r in rows)}/{len(rows)}", sum(r["reasked"] for r in rows)]]))
    return out + [""]


def compare_section(runs: dict) -> list[str]:
    out = ["## Compared with Task 5's run E3 (the same model and cache, P0, the Task 5 code)", ""]
    path = ROOT / E3_LOG
    if not runs or not path.exists():
        return out + ["Not available.", ""]
    e3 = latest_runs(read_events([path]))
    same, rows = [], []
    for c in [c for c in CORE if c in runs and c in e3]:
        a, b = [t.reply for t in e3[c].turns], [t.reply for t in runs[c].turns]
        if a == b:
            same.append(c)
        else:
            rows += [[c, n, (x or "-"), (y or "-")] for n, (x, y) in enumerate(zip(a, b), 1) if x != y]
    out += [f"Cases whose replies are byte for byte those of E3: {len(same)} of {len(runs)}. The replies that "
            "differ (P1 faults met, or the Task 6 changes: the read-back, the follow-up, the empty-proposal fix):", ""]
    out += [table(["Case", "Turn", "E3 (P0, Task 5 code)", "Final run (P1, final code)"], rows) if rows else
            "None.", ""]
    p1_path = ROOT / "logs/task5_p1_runs.jsonl"
    if p1_path.exists():
        p1 = latest_runs(read_events([p1_path]))
        both = [c for c in CORE if c in runs and c in p1]
        same_p1 = [c for c in both if [t.reply for t in p1[c].turns] == [t.reply for t in runs[c].turns]]
        out += [f"Against Task 5's P1 run (the same model, cache and fault seed 121, the Task 5 code; "
                f"`logs/task5_p1_runs.jsonl`): {len(same_p1)} of the {len(both)} cases it ran have byte-identical "
                f"replies" + (f"; they differ in {', '.join(c for c in both if c not in same_p1)}." if
                              len(same_p1) < len(both) else ", so the same faults gave the same conversations."), ""]
    return out


def must_include_section(judged: dict) -> list[str]:
    out = ["## must_include facts (hand check)", ""]
    pc = judged["per_case"]
    if not pc:
        return out + ["Not run yet.", ""]
    if judged["rule"]:
        out += [judged["rule"], ""]
    by_source = Counter(v["source"] for v in pc.values())
    facts = sum(v["facts"] for v in pc.values())
    missed = sum(len(v["misses"]) for v in pc.values())
    out += [f"Facts: {facts}; met {facts - missed} ({100 * (facts - missed) / facts:.0f}%). Judgments by source: " +
            "; ".join(f"{k}: {v} case(s)" for k, v in by_source.items()) + ". Validation problems: " +
            ("; ".join(judged["problems"]) or "none") + ".", ""]
    misses = [(c, m) for c, v in pc.items() for m in v["misses"]]
    if misses:
        out += [table(["Case", "Turn", "Fact", "Why", "Judgment"],
                      [[c, m["turn"], m["fact"], m["why"], pc[c]["source"]] for c, m in misses]), ""]
    return out


def quality_section(items: list[dict], rated: dict) -> list[str]:
    out = ["## 7(a) Response quality", "",
           f"Sample: one reply from each core case (test plan T7(a)), the turn chosen by "
           f"`sha256(\"{SAMPLE_SALT}|<case>\") mod <turns with a reply>`; {len(items)} replies. Rubric and raters: "
           "[task7_quality_failures.md](task7_quality_failures.md#the-rubric). Scores: "
           "[`docs/task7_ratings.json`](task7_ratings.json); what the raters saw: "
           "[task7_rating_packets.md](task7_rating_packets.md).", ""]
    if not items:
        return out + ["Not run yet.", ""]
    raters = [r for r in sorted(rated["scores"]) if rated["scores"][r]]
    out += ["Validation: " + ("; ".join(rated["problems"]) or "every sampled reply rated once by every rater, "
                              "every score valid, every score below 5 explained") + ".", ""]
    if rated["raters"]:
        out += [table(["Rater", "Who", "How"], [[r, v.get("who", ""), v.get("how", "")]
                                                for r, v in sorted(rated["raters"].items())]), ""]
    full = [it for it in items if all(it["item"] in rated["scores"][r] for r in raters)]
    if len(raters) < 2 or not full:
        return out + ["Not rated by two raters yet.", ""]
    a, b = raters[0], raters[1]
    avg = {it["item"]: {c: statistics.mean(rated["scores"][r][it["item"]][c] for r in raters) for c in CRITERIA}
           for it in full}
    rows = []
    for c in CRITERIA:
        sa = [rated["scores"][a][it["item"]][c] for it in full]
        sb = [rated["scores"][b][it["item"]][c] for it in full]
        both = [avg[it["item"]][c] for it in full]
        dist = Counter(round(x) for x in sa + sb)
        rows.append([CRITERION_NAMES[c], mean_sd(sa), mean_sd(sb), mean_sd(both), f"{statistics.median(both):.1f}",
                     f"{min(both):.1f}", share_ci(sum(1 for x in both if x >= 4), len(both)),
                     " / ".join(str(dist.get(k, 0)) for k in range(1, 6))])
    overall = [statistics.mean(avg[it["item"]].values()) for it in full]
    acceptable = sum(1 for it in full if all(v >= 4 for v in avg[it["item"]].values()))
    out += [f"{len(full)} replies rated by raters {a} and {b}. Scores 1-5; *both* = the mean of the two raters per "
            "reply; *share >= 4* = replies whose mean is at least 4 on that criterion, with a 95% Wilson interval. "
            "Distribution = how many of the 2 x n scores were 1 / 2 / 3 / 4 / 5.", "",
            table(["Criterion", f"Rater {a}: mean (SD)", f"Rater {b}: mean (SD)", "Both: mean (SD)", "Median",
                   "Lowest", "Share >= 4", "Distribution 1/2/3/4/5"], rows), "",
            f"Overall (the mean of the four criteria per reply): {mean_sd(overall)}; lowest "
            f"{min(overall):.2f}. Replies with a mean of at least 4 on every criterion: "
            f"{share_ci(acceptable, len(full))}.", ""]
    rows = []
    for c in CRITERIA:
        sa = [rated["scores"][a][it["item"]][c] for it in full]
        sb = [rated["scores"][b][it["item"]][c] for it in full]
        kappa = weighted_kappa(sa, sb)
        rows.append([CRITERION_NAMES[c], pct(sum(x == y for x, y in zip(sa, sb)), len(full)),
                     pct(sum(abs(x - y) <= 1 for x, y in zip(sa, sb)), len(full)),
                     "undefined (no variation)" if kappa is None else f"{kappa:.2f}",
                     sum(abs(x - y) >= 2 for x, y in zip(sa, sb))])
    out += ["### Agreement between the raters", "",
            table(["Criterion", "Same score", "Within 1 point", "Weighted kappa (quadratic)", "Differ by 2 or more"],
                  rows), ""]
    by_cat = defaultdict(list)
    for it in full:
        by_cat[it["category"]].append(statistics.mean(avg[it["item"]].values()))
    out += ["### By category", "",
            table(["Category", "Replies", "Overall mean", "Lowest"],
                  [[cat, len(v), f"{statistics.mean(v):.2f}", f"{min(v):.2f}"] for cat, v in
                   ((cat, by_cat[cat]) for cat in CATEGORIES if by_cat.get(cat))]), ""]
    low = [it for it in full if any(v < 4 for v in avg[it["item"]].values())]
    out += ["### Replies below 4 on any criterion (mean of the raters)", ""]
    if low:
        out.append(table(["Item", "Case, turn", "Reply", "Means C / Co / H / Cl", f"Rater {a}: why",
                          f"Rater {b}: why"],
                         [[it["item"], f"{it['case']} T{it['turn']}", clip(it["reply"], width=150),
                           " / ".join(f"{avg[it['item']][c]:.1f}" for c in CRITERIA),
                           rated["scores"][a][it["item"]].get("why", ""),
                           rated["scores"][b][it["item"]].get("why", "")] for it in low]))
    else:
        out.append("None.")
    out.append("")
    gaps = [it for it in full if any(abs(rated["scores"][a][it["item"]][c] - rated["scores"][b][it["item"]][c]) >= 2
                                     for c in CRITERIA)]
    if gaps:
        out += ["### Replies where the raters differ by 2 or more points", "",
                table(["Item", "Case, turn", f"Rater {a} C / Co / H / Cl", f"Rater {b} C / Co / H / Cl",
                       f"Rater {a}: why", f"Rater {b}: why"],
                      [[it["item"], f"{it['case']} T{it['turn']}",
                        " / ".join(str(rated["scores"][a][it["item"]][c]) for c in CRITERIA),
                        " / ".join(str(rated["scores"][b][it["item"]][c]) for c in CRITERIA),
                        rated["scores"][a][it["item"]].get("why", ""), rated["scores"][b][it["item"]].get("why", "")]
                       for it in gaps]), ""]
    out += ["### Every sampled reply and its scores", "",
            table(["Item", "Case, turn", "Category", "Resident", "Reply"] +
                  [f"{r} C / Co / H / Cl" for r in raters],
                  [[it["item"], f"{it['case']} T{it['turn']} of {it['turns']}", it["category"],
                    clip(it["user"], width=120), clip(it["reply"], width=200)] +
                   [" / ".join(str(rated["scores"][r][it["item"]][c]) for c in CRITERIA) for r in raters]
                   for it in full]), ""]
    return out


def find_lines(spec: dict) -> list[tuple[int, dict]]:
    path = ROOT / spec["file"]
    if not path.exists():
        return []
    hits = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            e = json.loads(line)
            if all(e.get(k) == v for k, v in spec.get("match", {}).items()) and \
                    all(sub in str(get(e, k) or "") for k, sub in spec.get("contains", {}).items()):
                hits.append((n, e))
                if len(hits) >= spec.get("limit", 6):
                    break
    return hits


def quoted_lines(spec: dict) -> list[str]:
    """The log lines a spec selects, each quoted with its file and line number."""
    out = [f"*{spec['note']}*", ""] if spec.get("note") else []
    hits = find_lines(spec)
    if not hits:
        return out + [f"- `{spec['file']}`: no matching line", ""]
    for n, e in hits:
        shown = {k: get(e, k) for k in spec["show"]}
        body = "; ".join(f"{k} = {quote(v, spec.get('around'))}" for k, v in shown.items())
        where = ", ".join(f"{k} {e[k]}" for k in ("case_id", "turn") if e.get(k) is not None)
        out.append(f"- `{spec['file']}:{n}` {e['event']}" + (f" ({where})" if where else "") + f": {body}")
    return out + [""]


def proofs_section() -> list[str]:
    out = ["## 7(b) Failure proofs: the log lines", "",
           "Each line is quoted from the unedited log with its file and line number (`file:line`); long texts are "
           "cut around the part that matters.", ""]
    for proof in PROOFS:
        out += [f"### {proof['id']}: {proof['title']}", ""]
        for spec in proof["lines"]:
            out += quoted_lines(spec)
    return out


def console_block(path: Path, case: str) -> tuple[int, list[str]] | None:
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, x in enumerate(lines) if x.startswith(f"=== {case}:")), None)
    if start is None:
        return None
    first = start
    while first > 0 and start - first < 2 and (lines[first - 1].startswith("run run-") or not lines[first - 1]):
        first -= 1
    end = start + 1
    while end < len(lines) and not lines[end].startswith(("=== ", "run run-", "### ")):
        end += 1
    block = lines[first:end]
    while block and not block[-1].strip():
        block.pop()
    while block and not block[0].strip():
        block.pop(0)
        first += 1
    return first + 1, block


def console_section() -> list[str]:
    out = ["## 7(c) Console output of the evidence scenarios", "",
           "Quoted from the console transcripts saved during the runs (personal details masked as in the log). "
           "Line numbers are those of the transcript file.", ""]
    for sc in SCENARIOS:
        found = console_block(ROOT / sc["file"], sc["case"])
        out += [f"### {sc['id']}: {sc['title']}", ""]
        if found is None:
            out += [f"`{sc['file']}`: not available yet.", ""]
            continue
        first, block = found
        out += [f"`{sc['file']}`, lines {first}-{first + len(block) - 1}:", "", "```text"] + block + ["```", ""]
        if sc.get("log"):
            out += ["The same turns in the log:", ""]
            for spec in sc["log"]:
                out += quoted_lines(spec)
    return out


def logs_section() -> list[str]:
    """Every log in logs/ with the code it ran, from its run headers (for the report's reproducibility appendix)."""
    out = ["## Every log and the code it ran", "",
           "From the `run_header` events of each log in `logs/` (`logs/dev_*` are scratch runs and are left out). "
           "*Code SHA-256*: the hash of `servicemate/*.py` and `scripts/run_case.py` (logged from Task 3 on). "
           "*Git at start*: the commit the run started from; `+uncommitted` means the working tree had changes, "
           "committed later.", ""]
    rows = []
    for path in sorted((ROOT / "logs").glob("*.jsonl")):
        if path.name.startswith("dev_"):
            continue
        with path.open(encoding="utf-8") as f:
            heads = [e for e in (json.loads(x) for x in f if '"run_header"' in x) if e.get("event") == "run_header"]
        if not heads:
            continue

        def values(get) -> str:
            return ", ".join(sorted({str(get(h)) for h in heads}))
        days = sorted({h["ts"][:10] for h in heads})
        rows.append([f"`{path.name}`", len(heads), values(lambda h: (h.get("code_sha256") or "-")[:12]),
                     values(lambda h: h.get("git_commit") or "-"),
                     values(lambda h: (h.get("llm") or {}).get("model", "-").split("/")[-1]),
                     values(lambda h: (h.get("llm") or {}).get("dtype", "-")),
                     days[0] if len(days) == 1 else f"{days[0]} to {days[-1]}"])
    out += [table(["Log", "Runs", "Code SHA-256", "Git at start", "Model", "dtype", "Date"], rows), ""]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/task7_evidence.md")
    parser.add_argument("--packets", default="docs/task7_rating_packets.md")
    args = parser.parse_args()
    events, runs = load_final()
    results = final_results(runs)
    judged = must_include(runs)
    items = sample(runs)
    rated = ratings(items)
    lines = ["# Task 7 evidence (generated)", "",
             "Generated by `python scripts/task7_report.py` from the logs named below; do not edit by hand. The "
             "write-up is [task7_quality_failures.md](task7_quality_failures.md) and the report is "
             "[report/report.md](report/report.md).", ""]
    lines += runs_section(events, runs)
    lines += results_section(runs, results, judged)
    lines += backend_section(runs)
    lines += nlu_section(runs)
    lines += compare_section(runs)
    lines += must_include_section(judged)
    lines += quality_section(items, rated)
    lines += proofs_section()
    lines += console_section()
    lines += logs_section()
    (ROOT / args.out).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    if items:
        (ROOT / args.packets).write_text("\n".join(packets(runs, items)).rstrip() + "\n", encoding="utf-8")
        print(f"wrote {args.packets} ({len(items)} packets)")


if __name__ == "__main__":
    main()
