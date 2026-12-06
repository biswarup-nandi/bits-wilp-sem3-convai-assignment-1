"""Conversation manager: owns a resident's session and runs one turn of the agent lifecycle.

handle_turn(text):
    understand -> nlu.Understander.understand      (LLM + code checks)
    route      -> router.route                     (orchestration pattern for this turn)
    plan/act/observe -> _do_<pattern>()            (ReAct agent, direct read tools or a deterministic workflow;
                                                    every tool call goes through reliability.ToolExecutor)
    respond    -> responder.Responder              (LLM + guards, or a template)
    then the conversation state is saved (state.StateStore) and long-term memory updated (memory.MemoryStore).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from . import __version__
from .agent import ReActAgent, findings, record_observation
from .baseline import PlanOnceAgent
from .claims import unverified_claims
from .config import ROOT, Settings
from .context import ContextBuilder, load_prompts
from .dates import FrozenClock, fmt_day
from .db import connect, create_database
from .event_log import EventLog, Redactor
from .llm import make_llm
from .memory import FACT_LABELS, MemoryStore
from .nlu import Understander
from .reliability import CircuitBreaker, FaultInjector, ToolExecutor
from .responder import ID_PATTERN, Responder
from .router import SLOT_FILLING_INTENTS, restates, route
from .state import AWAITING, EXECUTING, ConversationState, PendingAction, StateStore
from .tools import ToolContext, ToolRegistry

CAPABILITIES = ["book, cancel or move clubhouse hall, badminton court and guest room bookings",
                "explain maintenance dues", "raise complaints and track them", "answer society FAQs"]
EXPLICIT_CONSENT = re.compile(r"\b(remember|save|note (?:that|it|down)|store|keep a note|update (?:it|that|my)|"
                              r"send\b.*\bto my)\b", re.I)
PAST_TENSE = {"book ": "Booked ", "cancel ": "Cancelled ", "raise ": "Raised "}
RETRY_REQUEST = re.compile(r"\b(?:try (?:it )?(?:again|once more|one more time)|retry)\b", re.I)
SYSTEM_NAMES = {"book_amenity": ("booking system", "booked"), "cancel_booking": ("booking system", "cancelled"),
                "raise_complaint": ("complaint system", "raised")}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_run_id() -> str:
    return f"run-{datetime.now():%Y%m%d-%H%M%S}"


def _git_commit() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=ROOT, capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return f"{commit}{'+uncommitted' if dirty else ''}" if commit else None
    except (OSError, subprocess.SubprocessError):
        return None


def make_log(settings: Settings, run_id: str | None = None) -> EventLog:
    seed = load_json(settings.data_dir / "seed_db.json")
    return EventLog(settings.log_path, run_id or new_run_id(), Redactor([r["name"] for r in seed["residents"]]),
                    settings.log_prompts)


def code_sha256() -> str:
    """One hash over the code that runs a turn (case_eval.py only scores logs, so it is left out)."""
    code = hashlib.sha256()
    for path in sorted((ROOT / "servicemate").glob("*.py")) + [ROOT / "scripts" / "run_case.py"]:
        if path.name != "case_eval.py":
            code.update(path.name.encode() + b"\0" + path.read_bytes())
    return code.hexdigest()


def write_run_header(log: EventLog, settings: Settings, llm, note: str = "") -> None:
    files = {"seed_db": settings.data_dir / "seed_db.json", "business_rules": settings.data_dir / "business_rules.json",
             "faq": settings.data_dir / "faq.json", "fault_profiles": settings.tests_dir / "fault_profiles.json",
             "test_cases": settings.tests_dir / "test_cases.json"}
    log.write("run_header", component="conversation_manager.write_run_header", servicemate=__version__,
              git_commit=_git_commit(), code_sha256=code_sha256(), python=sys.version.split()[0],
              llm=llm.describe(), settings=settings.public(),
              test_data_sha256={k: sha256(p) for k, p in files.items() if p.exists()},
              prompts_sha256={p.name: sha256(p) for p in sorted(settings.prompts_dir.glob("*.md"))}, note=note)


def confirmation_question(actions: list[PendingAction]) -> str:
    if len(actions) == 1:
        return f"Shall I {actions[0].summary}? Please reply yes to confirm or no to cancel."
    items = "; ".join(f"{i}) {a.summary}" for i, a in enumerate(actions, 1))
    return f"Shall I do the following: {items}? Please reply yes to confirm all of it or no to cancel."


def _past(summary: str) -> str:
    for verb, done in PAST_TENSE.items():
        if summary.startswith(verb):
            return done + summary[len(verb):]
    return summary


def _next_day(iso: str) -> str:
    return (date.fromisoformat(iso) + timedelta(days=1)).isoformat()


@dataclass
class TurnResult:
    reply: str
    pattern: str
    reason: str
    stats: dict


class ConversationManager:
    def __init__(self, settings: Settings, resident_id: str, session_start: datetime, *, case_id: str = "manual",
                 fault_plan: dict | None = None, llm=None, log: EventLog | None = None, sleep=time.sleep):
        self.settings = settings
        self.clock = FrozenClock(session_start)
        self.rules = load_json(settings.data_dir / "business_rules.json")
        self.faq = load_json(settings.data_dir / "faq.json")["entries"]
        self.fault_profiles = load_json(settings.tests_dir / "fault_profiles.json")
        runtime = settings.runtime_dir
        runtime.mkdir(parents=True, exist_ok=True)
        db_path = runtime / "society.db"
        if not db_path.exists():
            create_database(db_path, settings.data_dir / "seed_db.json", self.rules)
        self.conn = connect(db_path)
        row = self.conn.execute("SELECT flat_id FROM residents WHERE resident_id = ?", (resident_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown resident {resident_id}")
        self.resident_id, self.flat_id = resident_id, row["flat_id"]
        self.catalog = self._catalog()
        self.log = log or make_log(settings)
        self.memory = MemoryStore(runtime / "memory.db")
        self.states = StateStore(runtime / "state")
        self.session_id = f"{resident_id}@{session_start:%Y-%m-%dT%H:%M}"
        loaded = self.states.load(resident_id, self.session_id)
        self.restored = loaded is not None
        self.state = loaded or ConversationState(self.session_id, resident_id, self.flat_id,
                                                 session_start.isoformat(timespec="minutes"))
        self.llm = llm or make_llm(settings)
        self.registry = ToolRegistry(self.rules)
        ctx = ToolContext(self.conn, resident_id, self.flat_id, self.clock, self.rules, self.faq)
        scripted = None if fault_plan is None else fault_plan.get("scripted", [])
        injector = FaultInjector(self.fault_profiles, settings.fault_profile, settings.fault_seed, case_id, scripted)
        threshold = self.fault_profiles["circuit_breaker"]["open_after_consecutive_transient_failures"]
        self.breaker = CircuitBreaker(threshold, self.state.breakers)
        self.executor = ToolExecutor(self.registry, ctx, injector, self.breaker, self.log,
                                     self.fault_profiles["retry_policy"], self.state.tool_calls, sleep=sleep,
                                     seed=settings.fault_seed, persist=self._persist)
        context = ContextBuilder(self.llm, settings.context_budget_tokens, settings.reply_reserve_tokens)
        prompts = load_prompts(settings.prompts_dir)
        self.understander = Understander(self.llm, prompts, settings, self.log, context, self.rules, self.faq)
        agent_class = {"react": ReActAgent, "baseline": PlanOnceAgent}[settings.agent]
        self.agent = agent_class(self.llm, self.executor, self.registry, prompts, settings, self.log, context,
                                 self.catalog)
        self.responder = Responder(self.llm, prompts, settings, self.log, context)
        self.log.bind(case_id=case_id, session_id=self.session_id, resident_id=resident_id,
                      session_date=session_start.isoformat(timespec="minutes"), turn=self.state.turn)
        self.log.write("session_start", component="conversation_manager.ConversationManager.__init__",
                       restored=self.restored, fault_profile=settings.fault_profile,
                       fault_mode="scripted" if scripted is not None else "profile",
                       pending=[(a.action_id, a.tool, a.status) for a in self.state.actions()],
                       breakers=self.breaker.to_dict())

    def _catalog(self) -> dict:
        catalog = {}
        for a in self.conn.execute("SELECT * FROM amenities").fetchall():
            slots = {s["code"]: (s["start"], s["end"]) for s in
                     self.conn.execute("SELECT * FROM amenity_slots WHERE amenity_id = ?", (a["amenity_id"],))}
            catalog[a["amenity_id"]] = {"name": a["name"], "fee_inr": a["fee_inr"], "paid": bool(a["paid"]),
                                        "slots": slots}
        return catalog

    def close(self) -> None:
        self.conn.close()
        self.memory.conn.close()

    # ------------------------------------------------------------------ one turn
    def handle_turn(self, text: str) -> TurnResult:
        st = self.state
        st.turn += 1
        self.log.bind(turn=st.turn)
        self.log.reset_turn()
        self.log.write("user_message", stage="input", component="conversation_manager.ConversationManager.handle_turn",
                       text=text)
        st.history.append({"turn": st.turn, "role": "user", "text": text})
        resumed = self._resume_in_flight()
        nlu = self.understander.understand(text, st, self.clock.now(), self.memory.facts(self.resident_id))
        decision = route(nlu, st)
        self.log.write("route", stage="understand", component="router.route", pattern=decision.pattern,
                       reason=decision.reason, intents=nlu.names(), confirmation=nlu.confirmation,
                       out_of_scope=nlu.out_of_scope)
        reply = getattr(self, f"_do_{decision.pattern}")(text, nlu, resumed)
        st.history.append({"turn": st.turn, "role": "assistant", "text": reply.text})
        self._save("end_of_turn")
        stats = self._turn_stats()
        self.log.write("turn_summary", stage="summary", component="conversation_manager.ConversationManager.handle_turn",
                       pattern=decision.pattern, reply_source=reply.source, **stats)
        return TurnResult(reply.text, decision.pattern, decision.reason, stats)

    def _turn_stats(self) -> dict:
        s = self.log.turn_stats
        return {"llm_calls": s["llm_calls"], "prompt_tokens": s["prompt_tokens"],
                "completion_tokens": s["completion_tokens"],
                "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
                "llm_latency_ms": round(s["llm_latency_ms"], 1), "tool_attempts": s["tool_attempts"],
                "logical_tool_calls": s["logical_tool_calls"],
                "wall_ms": round((time.perf_counter() - s["started"]) * 1000, 1)}

    def _save(self, reason: str) -> None:
        self._persist()
        self.log.write("state_saved", stage="state", component="state.StateStore.save", reason=reason,
                       pending=[(a.action_id, a.tool, a.status) for a in self.state.actions()],
                       frame=self.state.frame, breakers=self.state.breakers)

    def _persist(self) -> None:
        self.state.breakers = self.breaker.to_dict()
        self.states.save(self.state)

    @staticmethod
    def _done_ids(results: list[dict]) -> set[str]:
        return {i for r in results if r["status"] == "DONE" for i in ID_PATTERN.findall(json.dumps(r))}

    def _recent(self) -> list[dict]:
        n = self.settings.history_window_messages
        return self.state.history[-(n + 1):-1]

    # ------------------------------------------------------------------ changes
    def _resume_in_flight(self) -> list[dict]:
        """After a crash, finish confirmed actions that were in flight, reusing their saved idempotency keys. The
        whole confirmed batch is marked in flight before its first change, so a crash between two changes (for
        example after the new booking of a move and before the cancellation) still finishes the rest."""
        in_flight = self.state.actions(EXECUTING)
        if not in_flight:
            return []
        self.log.write("resume", stage="plan", component="conversation_manager.ConversationManager._resume_in_flight",
                       actions=[(a.action_id, a.tool, a.idempotency_key) for a in in_flight])
        return self._execute(in_flight, caller="_resume_in_flight")

    def _previous_ok(self, action: PendingAction) -> bool:
        """Did the action before this one (in the order they were proposed) succeed? Used when a resumed batch
        starts part-way through and its first action depends on one that finished before the crash."""
        actions = self.state.actions()
        index = next((i for i, a in enumerate(actions) if a.action_id == action.action_id), 0)
        return index == 0 or actions[index - 1].status not in ("FAILED", "UNAVAILABLE", "SKIPPED", "DECLINED")

    def _execute(self, actions: list[PendingAction], caller: str) -> list[dict]:
        for a in actions:
            a.idempotency_key = a.idempotency_key or f"{self.session_id}/{a.action_id}"
            a.status = EXECUTING
            self.state.put_action(a)
        self._save("before_change")
        results, previous_ok = [], self._previous_ok(actions[0]) if actions else True
        for a in actions:
            if a.depends_on_previous and not previous_ok:
                a.status, a.result = "SKIPPED", {"reason": "the previous step did not succeed"}
            else:
                outcome = self.executor.call(a.tool, a.args, idempotency_key=a.idempotency_key,
                                             caller=f"conversation_manager.{caller}")
                record_observation(self.log, self.llm, self.state, outcome,
                                   component=f"conversation_manager.{caller}")
                a.status = {"OK": "DONE", "BUSINESS_ERROR": "FAILED"}.get(outcome.status, "UNAVAILABLE")
                a.result = outcome.observation()
                self._remember_action(a, outcome)
                previous_ok = outcome.ok
            self.state.put_action(a)
            results.append(self._action_fact(a))
            self._save("after_change")
        return results

    @staticmethod
    def _action_fact(a: PendingAction) -> dict:
        result = a.result or {}
        return {"action": a.summary, "status": a.status,
                **({"result": result.get("result")} if "result" in result else {}),
                **({"error": result.get("error"), "message": result.get("message")} if "error" in result else {}),
                **({"note": result.get("reason")} if "reason" in result else {})}

    def _remember_action(self, a: PendingAction, outcome) -> None:
        today = self.clock.today()
        purpose = f" for {a.context['purpose']}" if a.context.get("purpose") else ""
        data = outcome.data or {}
        if outcome.ok and a.tool == "book_amenity":
            text = f"{_past(a.summary)}{purpose} - booking {data.get('booking_id')}"
        elif outcome.ok and a.tool == "cancel_booking":
            text = f"{_past(a.summary)}"
        elif outcome.ok and a.tool == "raise_complaint":
            text = f"{_past(a.summary)} - ticket {data.get('complaint_id')}, visit by {data.get('visit_by')}"
        elif outcome.status == "UNAVAILABLE":
            text = f"Could not {a.summary}{purpose}: the service was unavailable (pending follow-up)"
        else:
            return
        kind = "failed_request" if outcome.status == "UNAVAILABLE" else a.tool
        self.memory.add_episode(self.resident_id, today, kind, text, {"action_id": a.action_id})
        self.log.write("memory_write", stage="act", component="memory.MemoryStore.add_episode", kind=kind, text=text)

    def _results_text(self, results: list[dict]) -> str:
        lines = []
        for r in results:
            data = r.get("result") or {}
            if r["status"] == "DONE":
                ref = data.get("booking_id") or data.get("complaint_id")
                visit = f" A visit is due by {data['visit_by']}." if data.get("visit_by") else ""
                lines.append(f"{_past(r['action'])} - reference {ref}.{visit}")
            elif r["status"] == "FAILED":
                lines.append(f"I could not {r['action']}: {r.get('message') or 'the request was refused'}.")
            elif r["status"] == "UNAVAILABLE":
                lines.append(f"I could not {r['action']} because the system is not responding, so nothing was "
                             f"changed for it. Please try again later or contact the society office.")
            elif r["status"] == "SKIPPED":
                lines.append(f"I did not {r['action']} because the previous step did not succeed.")
        return " ".join(lines)

    def _with_resumed(self, text: str, resumed: list[dict]) -> str:
        return f"{self._results_text(resumed)} {text}".strip() if resumed else text

    def _claim_check(self, results: list[dict] = ()):
        """Reply check for turns that ran or resumed changes: every success claim must be backed by a change done in
        this session (or name a record a tool returned in this turn)."""
        done = [{"tool": a.tool, "args": a.args, "result": (a.result or {}).get("result", {})}
                for a in self.state.actions("DONE")]
        known = {i for r in results if r.get("status") == "OK" for i in ID_PATTERN.findall(json.dumps(r.get("result")))}
        today = self.clock.today()
        return lambda text: unverified_claims(text, done, today, known)

    # ------------------------------------------------------------------ pattern handlers
    def _do_confirm_pending(self, text, nlu, resumed):
        awaiting = self.state.actions(AWAITING)
        component = "conversation_manager.ConversationManager._do_confirm_pending"
        if nlu.confirmation == "no":
            for a in awaiting:
                a.status = "DECLINED"
                self.state.put_action(a)
            self.log.write("pending_declined", stage="plan", component=component,
                           actions=[a.action_id for a in awaiting])
            listing = "; ".join(a.summary for a in awaiting)
            return self.responder.template("declined", self._with_resumed(
                f"Okay, I haven't made any changes (not done: {listing}). Anything else I can help with?", resumed),
                component)
        self.log.write("plan", stage="plan", component=component, note="deterministic plan: run the confirmed changes",
                       plan=[{"tool": a.tool, "args": a.args} for a in awaiting])
        results = resumed + self._execute(awaiting, caller="_do_confirm_pending")
        failed = [a for a in self.state.actions("FAILED") if a.action_id in {x.action_id for x in awaiting}]
        if failed and self.agent.adapts:
            # A rule said no at the last moment (for example the slot was taken after the check): re-plan from the
            # error instead of only reporting it, so the reply can offer what is still possible.
            seed = [{"turn": self.state.turn, "tool": a.tool, "args": a.args, **(a.result or {})} for a in failed]
            return self._agent_reply(text, nlu, resumed, seed=seed, executed=results)
        return self.responder.compose(kind="action_result", user_text=text, facts={"actions": results},
                                      history=self._recent(), done_ids=self._done_ids(results),
                                      fallback=self._results_text(results), component=component,
                                      claim_check=self._claim_check())

    def _do_memory_consent(self, text, nlu, resumed):
        request, self.state.consent_request = self.state.consent_request, None
        label = FACT_LABELS.get(request["key"], request["key"])
        if nlu.confirmation == "yes":
            old = self.memory.set_fact(self.resident_id, request["key"], request["value"], self.clock.today())
            self.log.write("memory_write", stage="act", component="memory.MemoryStore.set_fact", key=request["key"],
                           value=request["value"], replaced=old, consent="asked and given")
            message = f"Thanks, I'll remember that your {label} is {request['value']}" + \
                      (f" (instead of {old})." if old else ".")
        else:
            self.log.write("memory_write", stage="act", component="memory.MemoryStore.set_fact", key=request["key"],
                           saved=False, consent="refused")
            message = f"No problem, I haven't saved your {label}."
        return self.responder.template("memory", self._with_resumed(message, resumed),
                                       "conversation_manager.ConversationManager._do_memory_consent")

    def _do_router_refusal(self, text, nlu, resumed):
        exception = "policy_exception" in nlu.names()
        facts = {"why": "ServiceMate cannot make exceptions to society rules, waive fees or mark bills as paid"
                 if exception else "this request is outside the housing-society helpdesk",
                 "can_help_with": CAPABILITIES}
        fallback = ("Sorry, I can't make exceptions to society rules, waive fees or mark bills as paid. The society "
                    "office (Mon-Sat 10:00-18:00) can help with questions about your account." if exception else
                    "Sorry, that's outside what I can help with. I can help with amenity bookings, maintenance dues, "
                    "complaints and society information.")
        return self.responder.compose(kind="refuse", user_text=text, facts=facts, history=self._recent(),
                                      done_ids=self._done_ids(resumed), fallback=fallback, tools_called=bool(resumed),
                                      component="conversation_manager.ConversationManager._do_router_refusal")

    def _do_rule_refusal(self, text, nlu, resumed):
        issue = next(x for x in nlu.issues if x["code"] in ("OUT_OF_WINDOW", "PAST_DATE"))
        self.log.write("plan", stage="plan", component="conversation_manager.ConversationManager._do_rule_refusal",
                       note="code check on the structured output; no tool call needed", issue=issue)
        if issue["code"] == "OUT_OF_WINDOW":
            name = self.catalog[issue["amenity"]]["name"].lower()
            message = (f"Sorry, the {name} can be booked at most {issue['window_days']} days ahead, so "
                       f"{fmt_day(issue['date'])} can't be booked yet. Bookings for that date open on "
                       f"{fmt_day(issue['opens_on'])}.")
        else:
            message = f"{fmt_day(issue['date'])} is in the past, so it can't be booked. Which date would you like?"
        return self.responder.template("rule_refusal", self._with_resumed(message, resumed),
                                       "conversation_manager.ConversationManager._do_rule_refusal")

    def _do_no_agent_faq(self, text, nlu, resumed):
        component = "conversation_manager.ConversationManager._do_no_agent_faq"
        answers = []
        for intent in [i for i in nlu.intents if i.name == "faq"]:
            query = intent.slots.get("topic") or text
            self.log.write("plan", stage="plan", component=component, note="deterministic plan: FAQ lookup",
                           plan=[{"tool": "search_faq", "args": {"query": query}}])
            outcome = self.executor.call("search_faq", {"query": query}, caller=component)
            record_observation(self.log, self.llm, self.state, outcome, component=component)
            if outcome.ok and outcome.data["matches"]:
                answers.append(outcome.data["matches"][0]["answer"])
            elif outcome.ok:
                answers.append("I couldn't find that in the society FAQ; the society office (Mon-Sat 10:00-18:00) "
                               "can help.")
            else:
                answers.append("I can't reach the society information service right now, so I can't look that up. "
                               "Please try again later or contact the society office.")
        return self.responder.template("faq", self._with_resumed(" ".join(answers), resumed), component)

    def _do_memory_op(self, text, nlu, resumed):
        component = "conversation_manager.ConversationManager._do_memory_op"
        facts = self.memory.facts(self.resident_id)
        parts = []
        for intent in nlu.intents:
            key = intent.slots.get("key")
            label = FACT_LABELS.get(key, key or "detail")
            if intent.name == "set_preference":
                value = intent.slots.get("value")
                if not key or value is None:
                    parts.append("Sorry, I didn't catch what you'd like me to remember.")
                elif EXPLICIT_CONSENT.search(text):
                    old = self.memory.set_fact(self.resident_id, key, str(value), self.clock.today())
                    self.log.write("memory_write", stage="act", component="memory.MemoryStore.set_fact", key=key,
                                   value=value, replaced=old, consent="explicit request")
                    parts.append(f"Noted, I'll remember that your {label} is {value}" +
                                 (f" (instead of {old})." if old else "."))
                else:
                    self.state.consent_request = {"key": key, "value": str(value), "turn": self.state.turn}
                    old = facts.get(key, {}).get("value")
                    self.log.write("memory_consent_asked", stage="plan", component=component, key=key)
                    parts.append(f"Would you like me to update your saved {label} from {old} to {value}?" if old else
                                 f"Would you like me to remember that your {label} is {value}? I'll only save it if "
                                 f"you say yes.")
            elif intent.name == "forget_fact":
                if not key:
                    parts.append("Which detail would you like me to forget?")
                    continue
                result = self.memory.forget(self.resident_id, key)
                scrubbed = self._scrub_session(result["value"]) if result["value"] else 0
                self.log.write("memory_forget", stage="act", component="memory.MemoryStore.forget", key=key,
                               removed=result["removed"], episodes_scrubbed=result["episodes_scrubbed"],
                               session_mentions_scrubbed=scrubbed)
                parts.append(f"Done, I've deleted your saved {label}." if result["removed"] else
                             f"I don't have a saved {label}.")
            elif intent.name == "recall_memory":
                parts.append(self._recall_text(key))
        return self.responder.template("memory", self._with_resumed(" ".join(parts), resumed), component)

    def _scrub_session(self, value: str) -> int:
        count = 0
        for message in self.state.history:
            if value.lower() in message["text"].lower():
                message["text"] = re.sub(re.escape(value), "[forgotten]", message["text"], flags=re.I)
                count += 1
        return count

    def _recall_text(self, key: str | None) -> str:
        facts = self.memory.facts(self.resident_id)
        if key:
            label = FACT_LABELS.get(key, key)
            return f"Your saved {label} is {facts[key]['value']}." if key in facts else f"I don't have a saved {label}."
        lines = [f"your {FACT_LABELS.get(k, k)} is {v['value']} (saved {fmt_day(v['updated_on'])})"
                 for k, v in facts.items()]
        lines += [f"on {fmt_day(e['date'])}: {e['text']}" for e in
                  self.memory.episodes(self.resident_id, k=6, today=self.clock.today())]
        if not lines:
            return ("I don't have any saved preferences or personal details about you. I can still look up your "
                    "flat's bookings, bills and complaints from the society records.")
        return "Here is what I remember: " + "; ".join(lines) + ". You can ask me to forget any of it."

    def _do_slot_filling(self, text, nlu, resumed):
        component = "conversation_manager.ConversationManager._do_slot_filling"
        intent = next(i for i in nlu.intents if i.missing and i.name in SLOT_FILLING_INTENTS)
        self.state.frame = {"intent": intent.name, "slots": intent.slots, "missing": intent.missing,
                            "turn": self.state.turn}
        self.log.write("plan", stage="plan", component=component, note="workflow: ask for the missing details",
                       missing=intent.missing, frame=self.state.frame)
        notes = [x["message"] for x in nlu.issues if x["code"] == "INVALID_SLOT_FOR_AMENITY"]
        return self.responder.template("clarify", self._with_resumed(" ".join(notes + [self._question(intent)]),
                                                                     resumed), component)

    def _question(self, intent) -> str:
        if intent.name == "raise_complaint":
            if "description" in intent.missing:
                return "Sorry to hear that. What exactly is the problem, and where is it?"
            return ("Which kind of problem is it: plumbing, electrical, lift, security, housekeeping, noise, parking "
                    "or other?")
        if "amenity" in intent.missing:
            return "Which amenity would you like: the clubhouse hall, the badminton court or the guest room?"
        amenity = intent.slots["amenity"]
        name = self.catalog[amenity]["name"].lower()
        slot_question = ""
        if "slot" in intent.missing:
            if amenity == "CLUBHOUSE":
                slot_question = "which slot: MORNING 09:00-13:00, AFTERNOON 13:30-17:30 or EVENING 18:00-22:00"
            elif "date" not in intent.missing:
                component = "conversation_manager.ConversationManager._do_slot_filling"
                outcome = self.executor.call("check_availability", {"amenity": amenity, "date": intent.slots["date"]},
                                             caller=component)
                record_observation(self.log, self.llm, self.state, outcome, component=component)
                free = outcome.data.get("free_hours", []) if outcome.ok else []
                slot_question = (f"which start time? Free hours: {', '.join(free)}" if free else
                                 "which hour (one-hour slots from 06:00 to 22:00)")
            else:
                slot_question = "which hour (one-hour slots from 06:00 to 22:00)"
        if "date" in intent.missing:
            return f"Sure. Which date would you like the {name}" + (f", and {slot_question}?" if slot_question else "?")
        return f"Sure. For the {name} on {fmt_day(intent.slots['date'])}, {slot_question}?"

    def _direct_calls(self, intent, text) -> list[tuple[str, dict]]:
        slots = intent.slots
        if intent.name == "check_dues":
            return [("check_dues", {})]
        if intent.name == "check_availability":
            return [("check_availability", {k: slots[k] for k in ("amenity", "date", "slot") if k in slots})]
        if intent.name == "complaint_status":
            if slots.get("ticket_id"):
                return [("get_complaint_status", {"ticket_id": slots["ticket_id"]})]
            return [("list_my_complaints", {"status": "ALL"})]
        if intent.name == "list_bookings":
            return [("list_my_bookings", {"amenity": slots["amenity"]} if slots.get("amenity") else {})]
        if intent.name == "faq":
            return [("search_faq", {"query": slots.get("topic") or text})]
        return []

    def _do_single_tool(self, text, nlu, resumed):
        component = "conversation_manager.ConversationManager._do_single_tool"
        calls = [(intent, call) for intent in nlu.intents for call in self._direct_calls(intent, text)]
        self.log.write("plan", stage="plan", component=component, note="deterministic plan: independent read tools",
                       plan=[{"tool": t, "args": a} for _, (t, a) in calls])
        results = []
        for intent, (tool, args) in calls:
            outcome = self.executor.call(tool, args, caller=component)
            results.append(record_observation(self.log, self.llm, self.state, outcome, component=component))
            if tool == "list_my_complaints" and outcome.ok:
                match = self._match_complaint(outcome.data["complaints"], intent.slots.get("hint") or text)
                if match:
                    detail = self.executor.call("get_complaint_status", {"ticket_id": match}, caller=component)
                    results.append(record_observation(self.log, self.llm, self.state, detail, component=component))
        self.state.frame = None
        errors = [r for r in results if r["status"] == "ERROR"]
        if errors and self.agent.adapts:
            # A direct read got a permanent error (an unknown ticket, an invalid argument): the fixed plan cannot
            # go on, so the ReAct agent re-plans from the error (for example lists the resident's own complaints).
            self.log.write("plan", stage="plan", component=component, note="direct call failed: the agent re-plans",
                           errors=[{"tool": r["tool"], "error": r.get("error")} for r in errors])
            return self._agent_reply(text, nlu, resumed, seed=results, component=component)
        facts = {"findings": findings(results), "results": [{k: v for k, v in r.items() if k != "turn"} for r in results]}
        if resumed:
            facts["resumed_actions"] = resumed
        return self.responder.compose(kind="answer", user_text=text, facts=facts, history=self._recent(),
                                      done_ids=self._done_ids(resumed), component=component,
                                      fallback=self._with_resumed("Sorry, I couldn't put that answer together "
                                                                  "reliably. Please ask again or contact the society "
                                                                  "office.", resumed),
                                      claim_check=self._claim_check(results) if resumed else None)

    @staticmethod
    def _match_complaint(complaints: list[dict], hint: str) -> str | None:
        words = set(re.findall(r"[a-z]{4,}", hint.lower()))
        scored = []
        for c in complaints:
            text = f"{c['category']} {c['description']} {c.get('location', '')}".lower()
            score = len(words & set(re.findall(r"[a-z]{4,}", text)))
            if score:
                scored.append((score, c["status"] in ("OPEN", "IN_PROGRESS"), c["complaint_id"]))
        return max(scored)[2] if scored else None

    def _do_react_agent(self, text, nlu, resumed):
        return self._agent_reply(text, nlu, resumed)

    def _agent_reply(self, text, nlu, resumed, *, seed: list[dict] = (), executed: list[dict] | None = None,
                     component: str = "conversation_manager.ConversationManager._do_react_agent"):
        """Run the agent (ReAct loop or plan-once baseline) and turn its result into a reply. `seed` and `executed`
        are set when the agent re-plans after a failed confirmed change or a failed direct read."""
        memory_text = self.memory.as_text(self.resident_id, query=text, k=3, today=self.clock.today())
        result = self.agent.run(user_text=text, nlu=nlu, state=self.state, now=self.clock.now(),
                                memory_text=memory_text, flat_id=self.flat_id, **({"seed": seed} if seed else {}))
        self.state.frame = None
        self.log.write("agent_result", stage="plan", component=f"{type(self.agent).__module__.split('.')[-1]}."
                                                               f"{type(self.agent).__name__}.run",
                       kind=result.kind, stop_reason=result.stop_reason, steps=len(result.steps),
                       proposals=result.proposals, blocked=result.blocked, seeded=len(seed))
        facts = {"findings": findings(result.observations),
                 "tool_results": [{k: v for k, v in r.items() if k != "turn"} for r in result.observations]}
        if executed is not None:
            facts = {"actions": executed, **facts}
        if result.blocked:
            facts["cannot_do_because"] = list(dict.fromkeys(b["message"] for b in result.blocked))
        if resumed:
            facts["resumed_actions"] = resumed
        done_ids = self._done_ids(executed if executed is not None else resumed)
        if result.kind == "needs_confirmation":
            for old in self.state.actions(AWAITING):
                old.status, old.result = "DECLINED", {"reason": "superseded by a new request"}
                self.state.put_action(old)
            purpose = next((i.slots["purpose"] for i in nlu.intents if i.slots.get("purpose")), None)
            actions = []
            for i, p in enumerate(result.proposals):
                prev = result.proposals[i - 1] if i > 0 else None
                # A cancellation that follows a booking is the second half of a move; the next night of a guest-room
                # stay belongs to the same stay. Either is skipped if the step before it did not succeed.
                follows_booking = prev is not None and prev["tool"] == "book_amenity"
                next_night = follows_booking and p["tool"] == "book_amenity" and \
                    p["args"]["amenity"] == prev["args"]["amenity"] == "GUEST_ROOM" and \
                    p["args"]["date"] == _next_day(prev["args"]["date"])
                action = PendingAction(self.state.new_action_id(), p["tool"], p["args"], p["summary"],
                                       depends_on_previous=(p["tool"] == "cancel_booking" and follows_booking) or
                                       next_night,
                                       created_turn=self.state.turn,
                                       context={"purpose": purpose} if purpose else {})
                self.state.put_action(action)
                actions.append(action)
            self.log.write("pending_created", stage="plan", component=component,
                           actions=[{"action_id": a.action_id, "tool": a.tool, "args": a.args, "summary": a.summary,
                                     "depends_on_previous": a.depends_on_previous} for a in actions])
            self._save("pending_created")
            facts["about_to_ask"] = [a.summary for a in actions]
            return self.responder.compose(kind="ask_confirmation", user_text=text, facts=facts,
                                          history=self._recent(), done_ids=done_ids,
                                          component=component, fallback=self._with_resumed("I've checked the details.",
                                                                                           resumed),
                                          suffix=confirmation_question(actions))
        kind = {"answer": "answer", "refuse": "refuse"}.get(result.kind, "gave_up")
        if executed is not None:
            fallback = self._results_text(executed)
        else:
            fallback = self._with_resumed("Sorry, I couldn't complete that request, and nothing was changed. Please "
                                          "try again or contact the society office (Mon-Sat 10:00-18:00).", resumed)
        check = self._claim_check(result.observations) if executed is not None or resumed else None
        return self.responder.compose(kind=kind, user_text=text, facts=facts, history=self._recent(),
                                      done_ids=done_ids, fallback=fallback, component=component, claim_check=check)

    def _do_small_talk(self, text, nlu, resumed):
        component = "conversation_manager.ConversationManager._do_small_talk"
        if not nlu.parse_ok:
            return self.responder.template("clarify", "Sorry, I didn't quite get that. Could you say it another way?",
                                           component)
        failed = self.state.actions("UNAVAILABLE")
        retry = failed and (RETRY_REQUEST.search(text) or any(restates(i, failed[-1]) for i in nlu.intents))
        if retry and self.breaker.is_open(failed[-1].tool):
            action = failed[-1]
            system, outcome = SYSTEM_NAMES.get(action.tool, ("system", "changed"))
            self.log.write("plan", stage="plan", component=component, tool=action.tool,
                           note="retry not attempted: circuit breaker open for this session")
            message = (f"I won't try again in this session: the {system} failed 3 times in a row, so I've stopped "
                       f"calling it. Nothing was {outcome}. Please try again later or contact the society office "
                       f"(Mon-Sat 10:00-18:00).")
            return self.responder.template("small_talk", self._with_resumed(message, resumed), component)
        if nlu.confirmation == "yes" and not self.state.actions(AWAITING):
            done = self.state.actions("DONE")
            message = (f"That's already done: {_past(done[-1].summary)} - reference "
                       f"{(done[-1].result or {}).get('result', {}).get('booking_id') or (done[-1].result or {}).get('result', {}).get('complaint_id')}."
                       if done else "There's nothing waiting for your confirmation right now. What would you like to do?")
            return self.responder.template("small_talk", self._with_resumed(message, resumed), component)
        facts = {"saved_memory": self.memory.as_text(self.resident_id, query=text, k=3, today=self.clock.today()),
                 "can_help_with": CAPABILITIES}
        if resumed:
            facts["resumed_actions"] = resumed
        return self.responder.compose(kind="small_talk", user_text=text, facts=facts, history=self._recent(),
                                      done_ids=self._done_ids(resumed), tools_called=bool(resumed),
                                      component=component,
                                      fallback=self._with_resumed("How can I help you today?", resumed))
