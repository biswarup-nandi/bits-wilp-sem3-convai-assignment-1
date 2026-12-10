"""Checklist SM-14 and SM-15: would the step-by-step understand prompt, used only for messages that look complex,
beat either prompt alone? An offline evaluation on the logged outputs of Task 2 (no model is run).

    python scripts/task2_selective.py [--out docs/task2_selective.md]

Task 2 ran the v2 few-shot prompt (in use) and the v2 few-shot + step-by-step prompt on all 146 labelled turns, and
task2_report.nlu_rows() rescores every logged output with the current checks. Here a rule that reads only the
resident's message (and the calendar) decides per turn which of the two outputs the router would have received:
step-by-step when the message looks complex, few-shot otherwise. The rule was written from general cues before
any per-turn result of it was computed; the test-plan subsets are used only to score it. Its cost is the logged
latency and tokens of the output it picks. The rule is tuned on these 146 turns at best by its author's reading of
the brief, so the unseen turns of tests/unseen_nlu_turns.json are the fair check (SM-16).
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task2_report import HARDER, mcnemar, nlu_items, nlu_rows, table, wilson  # noqa: E402

from servicemate.dates import find_dates, find_times  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Kinds of request a message can make; two or more different kinds in one message is "more than one request".
REQUEST_KINDS = {
    "book": r"\b(?:book|reserve|get (?:the|a) (?:clubhouse|court|guest room|hall))\b",
    "cancel": r"\bcancel",
    "move": r"\b(?:move|shift|reschedule|postpone|prepone)\b",
    "complaint": r"\b(?:complain\w*|raise|report|leak\w*|broken|not working|fused|stopped working)\b",
    "status": r"\b(?:status|what's happening|update on|any news)\b",
    "dues": r"\b(?:dues|bill|bills|maintenance (?:amount|charges)|owe)\b",
    "availability": r"\b(?:free|available|availability|vacant)\b",
    "info": r"\b(?:how much|what time|timings?|cost|fee|rules?|allowed|capacity|hold)\b",
    "memory": r"\b(?:remember|forget|save my|delete my)\b",
}
CONDITIONAL = re.compile(r"\b(?:if|otherwise|instead|or else|else|unless|in case|failing that)\b", re.I)
CHANGE = re.compile(r"\b(?:book|reserve|cancel|move|shift|reschedule|raise|complain)\w*\b", re.I)
ID = re.compile(r"\b(?:BK|C)-\d{4}\b", re.I)


def kinds(text: str) -> set[str]:
    return {k for k, p in REQUEST_KINDS.items() if re.search(p, text, re.I)}


def looks_complex(text: str, today: date) -> str | None:
    """Why the message looks complex, or None. Only the message and the calendar are read."""
    found = kinds(text)
    if len(found) >= 2:
        return "more than one kind of request"
    if CONDITIONAL.search(text) and CHANGE.search(text):
        return "a conditional change"
    words = re.findall(r"[a-z']+", text.lower())
    if CHANGE.search(text) and not ID.search(text) and not find_dates(text, today) and not find_times(text) \
            and len(words) <= 8:
        return "a short change request without a date, time or ID"
    return None


def unseen_section() -> list[str]:
    """The same three approaches on the unseen turns of tests/unseen_nlu_turns.json (checklist SM-16), from the
    checked scores logged at run time by task2_nlu_eval.py --items-file (logs/unseen_nlu_runs.jsonl)."""
    import json

    log = ROOT / "logs" / "unseen_nlu_runs.jsonl"
    items = {i["id"]: i for i in json.loads((ROOT / "tests" / "unseen_nlu_turns.json").read_text(encoding="utf-8"))
             ["items"]}
    out = ["## On unseen turns (checklist SM-16)", ""]
    if not log.exists():
        return out + ["Not run yet.", ""]
    runs: dict[str, dict] = {"unseen_few_shot": {}, "unseen_step_by_step": {}}
    with log.open(encoding="utf-8") as f:
        for e in map(json.loads, f):
            if e.get("event") == "nlu_eval" and e.get("tag") in runs:
                runs[e["tag"]][e["item"]] = e
    few, sbs = runs["unseen_few_shot"], runs["unseen_step_by_step"]
    turns = [i for i in items if i in few and i in sbs]
    if not turns:
        return out + ["Not run yet.", ""]
    today = date(2026, 12, 1)
    picked = {i: ("step_by_step" if looks_complex(items[i]["user"], today) else "few_shot") for i in turns}

    def get(approach, i):
        approach = picked[i] if approach == "selective" else approach
        return {"few_shot": few, "step_by_step": sbs}[approach][i]

    subsets = ["all"] + sorted({items[i]["nlu"]["subset"] for i in turns})
    rows = []
    for approach, name in (("few_shot", "v2 few-shot (in use)"), ("step_by_step", "v2 few-shot + step-by-step"),
                           ("selective", "selective (the rule above)")):
        cells = [name]
        for s in subsets:
            ids = [i for i in turns if s == "all" or items[i]["nlu"]["subset"] == s]
            right = sum(get(approach, i)["checked_score"]["turn_correct"] for i in ids)
            lo, hi = wilson(right, len(ids))
            cells.append(f"{right}/{len(ids)} ({right / len(ids):.3f} [{lo:.2f}-{hi:.2f}])")
        lat = [get(approach, i)["latency_ms"] / 1000 for i in turns]
        cells.append(f"{statistics.median(lat):.1f} s")
        rows.append(cells)
    b = sum(get("selective", i)["checked_score"]["turn_correct"] and not few[i]["checked_score"]["turn_correct"]
            for i in turns)
    c = sum(few[i]["checked_score"]["turn_correct"] and not get("selective", i)["checked_score"]["turn_correct"]
            for i in turns)
    wrong = [[i, items[i]["nlu"]["subset"], items[i]["user"][:70], "yes" if few[i]["checked_score"]["turn_correct"]
              else "no", "yes" if sbs[i]["checked_score"]["turn_correct"] else "no", picked[i].replace("_", "-"),
              ", ".join(few[i]["checked_score"]["wrong_slots"]) or "-"]
             for i in turns if not (few[i]["checked_score"]["turn_correct"] and sbs[i]["checked_score"]["turn_correct"])]
    out += [f"{len(turns)} unseen labelled turns ([`tests/unseen_nlu_turns.json`](../tests/unseen_nlu_turns.json), "
            "written after Task 7, never used to tune anything), each prompt run once with greedy decoding on this "
            "machine (float32, no prefix cache), through the same `Understander` and checks. Turn accuracy on the "
            "checked output, with 95% Wilson intervals:", "",
            table(["Approach"] + [s.replace("_", " ") for s in subsets] + ["Latency p50"], rows), "",
            f"Selective against few-shot on these turns: {b} turns only selective right, {c} only few-shot right "
            f"(exact McNemar p = {mcnemar(b, c):.2f}). The rule sends "
            f"{sum(1 for i in turns if picked[i] == 'step_by_step')} of the {len(turns)} turns to step-by-step.", "",
            "**Turns at least one prompt got wrong**", "",
            table(["Turn", "Subset", "Message", "Few-shot right", "Step-by-step right", "Selective uses",
                   "Few-shot wrong slots"], wrong) if wrong else "None.", ""]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/task2_selective.md")
    args = parser.parse_args()
    items = nlu_items()
    runs = nlu_rows()
    few, sbs = runs[("few_shot", None)], runs[("step_by_step", None)]
    turns = sorted(set(few) & set(sbs))
    rows, picked = [], {}
    for item_id in turns:
        item = items[item_id]
        why = looks_complex(item.text, item.now.date())
        picked[item_id] = ("step_by_step", why) if why else ("few_shot", None)

    def outcome(approach: str, item_id: str) -> dict:
        if approach == "selective":
            approach = picked[item_id][0]
        return {"few_shot": few, "step_by_step": sbs}[approach][item_id]

    subsets = ["all", "missing_details", "multi_ask", "harder", "other"]

    def in_subset(item_id: str, subset: str) -> bool:
        s = few[item_id]["subset"]
        return subset == "all" or s == subset or (subset == "harder" and s in HARDER) or \
            (subset == "other" and s not in HARDER)

    summary = []
    for approach, name in (("few_shot", "v2 few-shot (in use)"), ("step_by_step", "v2 few-shot + step-by-step"),
                           ("selective", "selective: step-by-step only when the message looks complex")):
        cells = [name]
        for subset in subsets:
            ids = [i for i in turns if in_subset(i, subset)]
            right = sum(outcome(approach, i)["checked_s"]["turn_correct"] for i in ids)
            lo, hi = wilson(right, len(ids))
            cells.append(f"{right}/{len(ids)} ({right / len(ids):.3f} [{lo:.2f}-{hi:.2f}])")
        lat = [outcome(approach, i)["latency_ms"] / 1000 for i in turns]
        out_tok = [outcome(approach, i)["completion_tokens"] for i in turns]
        cells += [f"{statistics.median(lat):.1f} / {statistics.mean(lat):.1f} s", f"{statistics.mean(out_tok):.1f}"]
        summary.append(cells)
    flagged = [i for i in turns if picked[i][0] == "step_by_step"]
    harder = [i for i in turns if few[i]["subset"] in HARDER]
    hit = len(set(flagged) & set(harder))
    pairs = []
    for other in ("few_shot", "step_by_step"):
        for subset in ("all", "harder", "other"):
            ids = [i for i in turns if in_subset(i, subset)]
            b = sum(outcome("selective", i)["checked_s"]["turn_correct"] and
                    not outcome(other, i)["checked_s"]["turn_correct"] for i in ids)
            c = sum(outcome(other, i)["checked_s"]["turn_correct"] and
                    not outcome("selective", i)["checked_s"]["turn_correct"] for i in ids)
            pairs.append([f"selective vs {other.replace('_', '-')}", subset, len(ids), b, c, f"{mcnemar(b, c):.2f}"])
    for item_id in flagged:
        rows.append([item_id, few[item_id]["subset"], picked[item_id][1], items[item_id].text[:70],
                     "yes" if few[item_id]["checked_s"]["turn_correct"] else "no",
                     "yes" if sbs[item_id]["checked_s"]["turn_correct"] else "no"])
    lines = ["# Selective step-by-step for the understand step (generated)", "",
             "Generated by `python scripts/task2_selective.py` from the Task 2 logs (`logs/task2_nlu_few_shot.jsonl`, "
             "`logs/task2_nlu_step_by_step*.jsonl`), every output rescored with the current checks "
             "(`task2_report.nlu_rows()`); do not edit by hand. Checklist SM-14 and SM-15. No model was run: per "
             "turn the rule picks one of the two logged outputs.", "",
             "**The rule** (`looks_complex()`, written before any result of it was computed): step-by-step when the "
             "message names two or more kinds of request, makes a change conditional (if, otherwise, instead, ...), or "
             "is a short change request with no date, time or ID; few-shot otherwise. It reads only the message.", "",
             f"It sends {len(flagged)} of the {len(turns)} turns to step-by-step; {hit} of them are among the "
             f"{len(harder)} harder turns (missing details or more than one request), so it finds {hit} of "
             f"{len(harder)} harder turns and sends {len(flagged) - hit} others.", "",
             table(["Approach", "All turns", "Missing details", "More than one request", "Harder (both)",
                    "Other turns", "Latency p50 / mean", "Output tokens (mean)"], summary), "",
             "Turn accuracy (every field right) on the checked output, with 95% Wilson intervals.", "",
             table(["Comparison", "Turns", "n", "Only selective right", "Only the other right", "Exact McNemar p"],
                   pairs), "",
             "**Turns the rule sends to step-by-step**", "",
             table(["Turn", "Test-plan subset", "Why", "Message", "Few-shot right", "Step-by-step right"], rows), ""]
    lines += unseen_section()
    (ROOT / args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
