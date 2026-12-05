"""ReAct agent: plan -> act -> observe, repeated until the request can be answered or a change must be confirmed.

Each step is one LLM call that returns a thought and either one READ tool call, a proposal of CHANGE tool
calls, or a final decision. Code, not the LLM, enforces the safety rules:
  * change tools are never executed here; they become proposals the resident must confirm;
  * a proposal is rejected unless it matches what the resident asked for and the checks it needs ran and allow
    it (availability, dues, the resident's own booking list, duplicate complaints, circuit breaker);
  * a repeated identical call is not executed again; the earlier observation is returned instead;
  * stopping rules: final decision, proposal accepted, max steps, or the same repeat/rejection twice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from .context import Part
from .dates import fmt_day
from .nlu import extract_json
from .tools import ToolError

PAID = ("CLUBHOUSE", "GUEST_ROOM")
INTERNAL_CODES = ("PRECONDITION", "NOT_REQUESTED", "INVALID")


@dataclass
class AgentResult:
    kind: str  # needs_confirmation | answer | refuse | gave_up
    steps: list[dict] = field(default_factory=list)
    proposals: list[dict] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    blocked: list[dict] = field(default_factory=list)


def record_observation(log, llm, state, outcome, *, component: str, step: int | None = None,
                       note: str | None = None) -> dict:
    """Observe step: the tool outcome becomes an observation in the conversation state and the next prompt."""
    obs = outcome.observation()
    entry = {"turn": state.turn, "tool": outcome.tool, "args": outcome.args,
             **{k: v for k, v in obs.items() if k != "tool"}}
    state.observations.append(entry)
    del state.observations[:-12]
    log.write("observation", stage="observe", component=component, step=step, tool=outcome.tool,
              status=obs["status"], observation=obs, note=note,
              observation_tokens=llm.count_tokens(json.dumps(obs, ensure_ascii=False)))
    return entry


def findings(results: list[dict]) -> list[str]:
    """Plain-language conclusions from tool results, so the reply does not have to interpret raw JSON."""
    out = []
    for r in results:
        if r["status"] == "OK" and r.get("result", {}).get("summary"):
            out.append(r["result"]["summary"])
        elif r["status"] == "ERROR":
            out.append(f"{r['tool']} refused: {r.get('message')}")
        elif r["status"] == "UNAVAILABLE":
            out.append(f"{r['tool']} is not responding (it failed 3 times), so that information or action is not "
                       f"available right now.")
    return list(dict.fromkeys(out))


def latest(results: list[dict], tool: str, **match) -> dict | None:
    for r in reversed(results):
        if r["tool"] == tool and all(r.get("args", {}).get(k) == v for k, v in match.items()):
            return r
    return None


def slot_status(result: dict, slot: str) -> str | None:
    if result.get("requested", {}).get("slot") == slot:
        return result["requested"]["status"]
    for s in result.get("slots", []):
        if s["slot"] == slot:
            return s["status"]
    for key, status in (("free_hours", "FREE"), ("taken_hours", "TAKEN"), ("your_hours", "YOURS")):
        if slot in result.get(key, []):
            return status
    if any(str(s).split(" ")[0] == slot for s in result.get("other_free_slots", [])):
        return "FREE"
    return None


def summarize(tool: str, args: dict, catalog: dict, results: list[dict]) -> str:
    """Canonical description of a change, used in the confirmation question (rule R8: name the exact action)."""
    if tool == "book_amenity":
        a = catalog[args["amenity"]]
        start, end = a["slots"][args["slot"]]
        when = {"GUEST_ROOM": "for the night (check-in 14:00, check-out 11:00 next day)",
                "BADMINTON": f"{start}-{end}"}.get(args["amenity"], f"{args['slot']} {start}-{end}")
        fee = f"₹{a['fee_inr']:,}, added to your next maintenance bill" if a["paid"] else "free of charge"
        return f"book the {a['name'].lower()} on {fmt_day(args['date'])}, {when} ({fee})"
    if tool == "cancel_booking":
        listing = latest(results, "list_my_bookings")
        booking = next((b for b in (listing or {}).get("result", {}).get("bookings", [])
                        if b["booking_id"] == args["booking_id"]), None)
        if booking:
            name = catalog[booking["amenity"]]["name"].lower()
            return f"cancel booking {args['booking_id']} ({name}, {booking['day']}, {booking['slot']} {booking['time']})"
        return f"cancel booking {args['booking_id']}"
    if tool == "raise_complaint":
        where = f" at {args['location']}" if args.get("location") else ""
        return f"raise a {args['category']} complaint{where}: \"{args['description']}\""
    return f"{tool} {json.dumps(args)}"


def requested(tool: str, args: dict, intents: list) -> bool:
    """A change may only be proposed if the resident asked for it; the agent must not choose on their behalf."""
    if tool == "book_amenity":
        for i in intents:
            s = i.slots
            if i.name == "book_amenity" and s.get("amenity") in (None, args["amenity"]) and \
                    s.get("slot") in (None, args["slot"]) and s.get("date"):
                first = date.fromisoformat(s["date"])
                nights = int(s.get("nights") or 1) if args["amenity"] == "GUEST_ROOM" else 1
                if first <= date.fromisoformat(args["date"]) <= first + timedelta(days=nights - 1):
                    return True
            if i.name == "reschedule_booking" and s.get("new_date") in (None, args["date"]) and \
                    s.get("new_slot") in (None, args["slot"]):
                return True
        return False
    if tool == "cancel_booking":
        return any(i.name in ("cancel_booking", "reschedule_booking") for i in intents)
    if tool == "raise_complaint":
        return any(i.name == "raise_complaint" for i in intents)
    return False


def matches_reference(booking: dict, intents: list, bookings: list[dict]) -> bool:
    """A cancellation must be the booking the resident named (by ID, or by amenity and date). Without a reference it
    is only unambiguous when the resident has exactly one upcoming booking."""
    refs = [i.slots.get("booking_ref") for i in intents if i.name in ("cancel_booking", "reschedule_booking")]
    named = [r for r in refs if r]
    if not named:
        upcoming = [b for b in bookings if "cancellable" in b and b.get("status") != "CANCELLED"]
        return len(upcoming) <= 1
    for ref in named:
        if isinstance(ref, str) and ref.strip().upper() == booking["booking_id"]:
            return True
        if isinstance(ref, dict):
            given = {k: v for k, v in ref.items() if k in ("amenity", "date", "slot") and v}
            if given and all(str(booking.get(k, "")).upper() == str(v).upper() for k, v in given.items()):
                return True
    return False


def precheck(tool: str, args: dict, results: list[dict], intents: list,
             unavailable: set[str] = frozenset()) -> list[dict]:
    """Why a proposed change must not be put to the resident (empty list = OK to ask for confirmation).
    PRECONDITION and NOT_REQUESTED are instructions for the planner; the other codes are facts for the reply."""
    def problem(code, message):
        return {"code": code, "message": message}

    if tool in unavailable:
        return [problem("UNAVAILABLE", f"{tool} failed 3 times in a row, so it will not be called again this "
                                       f"session")]
    if not requested(tool, args, intents):
        return [problem("NOT_REQUESTED", f"the resident did not ask for {tool} {json.dumps(args)}; do not choose "
                                         f"for them - finish with final answer and offer the options")]
    problems = []
    if tool == "book_amenity":
        amenity, day, slot = args["amenity"], args["date"], args["slot"]
        avail = latest(results, "check_availability", amenity=amenity, date=day)
        if avail is None:
            problems.append(problem("PRECONDITION", f"call check_availability for {amenity} on {day} first"))
        elif avail["status"] != "OK":
            problems.append(problem("AVAILABILITY_UNKNOWN", f"availability for {amenity} on {day} could not be "
                                                            f"checked, so it cannot be booked now"))
        else:
            res = avail["result"]
            status = slot_status(res, slot)
            if status is None:
                problems.append(problem("PRECONDITION", f"call check_availability for {amenity} on {day} with slot "
                                                        f"{slot}"))
            elif status != "FREE":
                problems.append(problem(f"SLOT_{status}", f"{slot} on {fmt_day(day)} is {status}"))
            if not res["booking_window"]["ok"]:
                problems.append(problem("OUT_OF_WINDOW", f"{fmt_day(day)} is outside the booking window"))
            if amenity == "CLUBHOUSE" and res.get("monthly_used", 0) >= res.get("monthly_cap", 99):
                problems.append(problem("CAP_REACHED", f"the flat already has {res['monthly_used']} clubhouse "
                                                       f"bookings that month (limit {res['monthly_cap']})"))
        if amenity in PAID:
            dues = latest(results, "check_dues")
            if dues is None:
                problems.append(problem("PRECONDITION", "call check_dues first (paid amenity)"))
            elif dues["status"] != "OK":
                problems.append(problem("DUES_UNKNOWN", "dues could not be checked, so a paid booking cannot be made "
                                                        "now"))
            elif dues["result"]["paid_bookings_blocked"]:
                problems.append(problem("DUES_BLOCKED", dues["result"]["summary"]))
    elif tool == "cancel_booking":
        listing = latest(results, "list_my_bookings")
        if listing is None:
            problems.append(problem("PRECONDITION", "call list_my_bookings first"))
        elif listing["status"] != "OK":
            problems.append(problem("BOOKINGS_UNKNOWN", "the booking list could not be loaded, so nothing can be "
                                                        "cancelled now"))
        else:
            bookings = listing["result"]["bookings"]
            booking = next((b for b in bookings if b["booking_id"] == args["booking_id"]), None)
            if booking is None:
                problems.append(problem("NOT_FOUND", f"{args['booking_id']} is not one of this resident's upcoming "
                                                     f"bookings"))
            elif not matches_reference(booking, intents, bookings):
                problems.append(problem("NOT_REQUESTED", f"the resident did not ask to cancel {args['booking_id']}; "
                                                         f"do not choose for them - finish with final answer that "
                                                         f"lists their bookings and asks which one"))
            elif booking.get("cancellable") is False:
                problems.append(problem("CUTOFF", f"{args['booking_id']} cannot be cancelled: "
                                                  f"{booking.get('cancel_note')}"))
    elif tool == "raise_complaint":
        listing = latest(results, "list_my_complaints")
        if listing is None:
            problems.append(problem("PRECONDITION", "call list_my_complaints first (duplicate check)"))
        elif listing["status"] == "ERROR":
            # A rejected call (for example an unknown argument) is not a duplicate check. Only an unavailable
            # service lets the complaint go ahead unchecked, so a real problem is never left unreported.
            problems.append(problem("PRECONDITION", "the duplicate check failed; call list_my_complaints again "
                                                    "with only the 'status' argument"))
        elif listing["status"] == "OK":
            same = [c for c in listing["result"]["complaints"]
                    if c["category"] == args["category"] and c["status"] in ("OPEN", "IN_PROGRESS")]
            if same:
                problems.append(problem("DUPLICATE_OPEN", f"{same[0]['complaint_id']} is already open for "
                                                          f"{args['category']} ({same[0]['description']})"))
    return problems


class ReActAgent:
    def __init__(self, llm, executor, registry, prompts: dict, settings, log, context, catalog: dict):
        self.llm = llm
        self.executor = executor
        self.registry = registry
        self.system = prompts["system_prompt"]
        self.planner = prompts["planner_prompt"].replace("{tools}", registry.describe())
        self.settings = settings
        self.log = log
        self.context = context
        self.catalog = catalog

    def run(self, *, user_text: str, nlu, state, now: datetime, memory_text: str, flat_id: str) -> AgentResult:
        steps: list[dict] = []
        turn_results: list[dict] = []
        blocked: list[dict] = []
        earlier = [o for o in state.observations if o["turn"] < state.turn][-6:]
        made: dict[str, dict] = {}
        repeats: dict[str, int] = {}
        history = "\n".join(f"{m['role']}: {m['text']}" for m in
                            state.last_messages(self.settings.history_window_messages + 1)[:-1]) or "none"

        def result(kind, reason, proposals=()):
            return AgentResult(kind, steps, list(proposals), turn_results, reason, blocked)

        for n in range(1, self.settings.max_agent_steps + 1):
            data, raw = self._think(n, user_text, nlu, now, memory_text, flat_id, history, earlier, steps)
            if data is None:
                steps.append({"step": n, "thought": "", "error": raw})
                continue
            thought = str(data.get("thought", ""))[:300]
            step = {"step": n, "thought": thought}
            if isinstance(data.get("action"), dict):
                tool = data["action"].get("tool")
                spec = self.registry.get(tool)
                if spec is not None and spec.kind == "change":
                    data = {"propose": [data["action"]]}
                else:
                    args = data["action"].get("args") or {}
                    step["action"] = {"tool": tool, "args": args}
                    key = f"{tool}:{json.dumps(args, sort_keys=True)}"
                    if key in made:
                        repeats[key] = repeats.get(key, 0) + 1
                        step["observation"] = {**made[key], "note": "already called; use this result"}
                        self.log.write("observation", stage="observe", component="agent.ReActAgent.run", step=n,
                                       tool=tool, status="REPEAT_BLOCKED", observation=step["observation"],
                                       observation_tokens=0)
                        steps.append(step)
                        if repeats[key] >= 2:
                            return result("answer", "repeated the same call twice")
                        continue
                    outcome = self.executor.call(tool, args, caller="agent.ReActAgent.run")
                    entry = record_observation(self.log, self.llm, state, outcome, component="agent.ReActAgent.run",
                                               step=n)
                    turn_results.append(entry)
                    made[key] = outcome.observation()
                    step["observation"] = made[key]
                    steps.append(step)
                    continue
            if "propose" in data:
                proposals = data["propose"] if isinstance(data["propose"], list) else [data["propose"]]
                accepted, problems = [], []
                unavailable = {t for t in self.registry.names() if self.executor.breaker.is_open(t)}
                for p in proposals:
                    tool = p.get("tool") if isinstance(p, dict) else None
                    spec = self.registry.get(tool)
                    if spec is None or spec.kind != "change":
                        problems.append({"code": "INVALID", "message": f"{tool} is not a CHANGE tool"})
                        continue
                    try:
                        args = self.registry.validate_args(tool, p.get("args"))
                    except ToolError as e:
                        problems.append({"code": "INVALID", "message": f"{tool}: {e.message}"})
                        continue
                    problems += precheck(tool, args, earlier + turn_results, nlu.intents, unavailable)
                    accepted.append({"tool": tool, "args": args})
                step["propose"] = accepted or proposals
                if problems:
                    blocked += [p for p in problems if p["code"] not in INTERNAL_CODES]
                    key = json.dumps(step["propose"], sort_keys=True, default=str)
                    repeats[key] = repeats.get(key, 0) + 1
                    step["observation"] = {"status": "REJECTED", "problems": [p["message"] for p in problems],
                                           "message": "Do not propose this. Fix it, or finish with final answer."}
                    self.log.write("proposal_rejected", stage="plan", component="agent.precheck", step=n,
                                   proposals=step["propose"], problems=problems)
                    steps.append(step)
                    if repeats[key] >= 2:
                        return result("answer", "the same proposal was rejected twice")
                    continue
                for p in accepted:
                    p["summary"] = summarize(p["tool"], p["args"], self.catalog, earlier + turn_results)
                steps.append(step)
                return result("needs_confirmation", "change needs confirmation", accepted)
            final = data.get("final")
            if isinstance(final, str) and final.strip():
                kind = "refuse" if final.strip().lower() == "refuse" else "answer"
                step["final"] = kind
                steps.append(step)
                return result(kind, f"final: {kind}")
            step["observation"] = {"status": "ERROR", "message": "Use one of the allowed JSON forms."}
            steps.append(step)
        return result("gave_up", f"reached {self.settings.max_agent_steps} steps")

    def _think(self, n, user_text, nlu, now, memory_text, flat_id, history, earlier, steps):
        lines = []
        for s in steps:
            parts = [f"{s['step']}. thought: {s.get('thought', '')}"]
            if "action" in s:
                parts.append(f"action: {s['action']['tool']} {json.dumps(s['action']['args'])}")
            if "propose" in s:
                parts.append(f"propose: {json.dumps(s['propose'], ensure_ascii=False)}")
            if "observation" in s:
                parts.append(f"observation: {json.dumps(s['observation'], ensure_ascii=False)}")
            if "error" in s:
                parts.append(f"error: {s['error']}. Reply with one JSON object in an allowed form.")
            lines.append(" | ".join(parts))
        earlier_text = "\n".join(json.dumps({k: v for k, v in o.items() if k != "turn"}, ensure_ascii=False)
                                 for o in earlier) or "none"
        messages, counts, cuts = self.context.build(
            [Part("system", self.system), Part("planner", self.planner)],
            [Part("today", f"{now:%a} {now.date().isoformat()} {now:%H:%M}. Resident's flat: {flat_id}.", "Today"),
             Part("memory", memory_text, "Saved memory", cuttable=True),
             Part("history", history, "Conversation so far", cuttable=True),
             Part("earlier_results", earlier_text, "Tool results from earlier in this session", cuttable=True),
             Part("request", json.dumps(user_text, ensure_ascii=False), "Request"),
             Part("understood", json.dumps(nlu.to_dict()["intents"], ensure_ascii=False), "Understood as"),
             Part("steps", "\n".join(lines) or "none yet", "Steps so far"),
             Part("next", "Next step (one JSON object):")])
        result = self.llm.chat(messages, temperature=self.settings.temperature_plan,
                               max_tokens=self.settings.max_tokens_plan, json_only=True)
        data, error, fixed = extract_json(result.text)
        self.log.write("llm_call", stage="plan", component="agent.ReActAgent._think", step=n, model=result.model,
                       prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                       latency_ms=result.latency_ms, finish_reason=result.finish_reason, parts_tokens=counts,
                       cuts=cuts, output=result.text, parse_error=error, json_repaired=fixed, prompt=messages)
        return data, (error or result.text)
