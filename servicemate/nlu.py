"""Understand step of the agent lifecycle.

1. The LLM turns the resident's message into JSON: intents with slots, missing details, confirmation, out_of_scope.
2. Code checks that output before anything uses it:
   * format  - valid JSON, known intents and slots, values inside their enums;
   * grounding - every date and time must be something the resident said (or the open request / recent
     conversation contains). Dates are re-resolved in code because small models get weekday arithmetic wrong;
   * business rules that need no tool - the clubhouse has no NIGHT slot, no dates in the past or beyond the
     booking window.
3. Recovery: unparseable JSON is sent back once with the parser error; if it fails again the resident is asked
   to rephrase. Invalid values are dropped and listed as missing, so the slot-filling workflow asks for them.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

from .context import Part
from .dates import find_dates, find_times, fmt_day
from .memory import SENSITIVE_KEYS
from .state import AWAITING

INTENT_SLOTS = {
    "book_amenity": (("amenity", "date", "slot"), ("nights", "purpose")),
    "check_availability": (("amenity", "date"), ("slot", "purpose")),
    "cancel_booking": (("booking_ref",), ()),
    "reschedule_booking": (("booking_ref", "new_date"), ("new_slot",)),
    "list_bookings": ((), ("amenity",)),
    "check_dues": ((), ()),
    "raise_complaint": (("category", "description"), ("location",)),
    "complaint_status": ((), ("ticket_id", "hint")),
    "faq": (("topic",), ()),
    "set_preference": (("key", "value"), ()),
    "forget_fact": (("key",), ()),
    "recall_memory": ((), ("key",)),
    "recall_conversation": (("items",), ()),
    "provide_info": ((), ("guest_count",)),
    "policy_exception": (("request",), ()),
    "greeting": ((), ()),
    "goodbye": ((), ()),
}
MEMORY_KEYS = ("preferred_slot", "preferred_badminton_time", "alt_contact_email")
MEMORY_KEY_WORDS = {"preferred_slot": ("slot", "morning", "afternoon", "evening", "usual", "prefer"),
                    "preferred_badminton_time": ("badminton", "court", "play"),
                    "alt_contact_email": ("email", "e-mail", "mail", "contact")}
AMENITY_WORDS = [("guest room", "GUEST_ROOM"), ("guestroom", "GUEST_ROOM"), ("guest_room", "GUEST_ROOM"),
                 ("badminton", "BADMINTON"), ("court", "BADMINTON"), ("clubhouse", "CLUBHOUSE"),
                 ("club house", "CLUBHOUSE"), ("party hall", "CLUBHOUSE"), ("hall", "CLUBHOUSE")]
SLOT_WORDS = {"morning": "MORNING", "afternoon": "AFTERNOON", "evening": "EVENING", "night": "NIGHT",
              "tonight": "EVENING"}
CLUBHOUSE_SLOTS = ("MORNING", "AFTERNOON", "EVENING")
DATE_KEYS = ("date", "new_date")


@dataclass
class Intent:
    name: str
    slots: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    depends_on: int | None = None
    condition: str | None = None


@dataclass
class NLUResult:
    intents: list[Intent]
    confirmation: str | None
    out_of_scope: bool
    issues: list[dict] = field(default_factory=list)
    parse_ok: bool = True
    repaired: bool = False

    def to_dict(self) -> dict:
        return {"intents": [{k: v for k, v in asdict(i).items() if v not in (None, [])} | {"missing": i.missing}
                            for i in self.intents],
                "confirmation": self.confirmation, "out_of_scope": self.out_of_scope}

    def names(self) -> list[str]:
        return [i.name for i in self.intents]


def _closers(text: str) -> str:
    """Brackets still open at the end of the text, as the string that would close them."""
    stack, in_str, esc = [], False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return "".join(reversed(stack))


def repair_json(candidate: str) -> dict | None:
    """Fix the structural slips small models make: a list left open before the next key ('[...},"key":'),
    a list closed with '}' and a truncated end. Returns None if the text still does not parse."""
    for _ in range(4):
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError as e:
            pos = e.pos
            if pos >= len(candidate.rstrip()):
                candidate = candidate.rstrip().rstrip(",") + _closers(candidate)
            elif candidate[pos] == ":":
                comma = candidate.rfind(",", 0, candidate.rfind('"', 0, candidate.rfind('"', 0, pos)))
                if comma < 0:
                    return None
                candidate = candidate[:comma] + "]" + candidate[comma:]
            elif candidate[pos] == "}" and _closers(candidate[:pos]).startswith("]"):
                candidate = candidate[:pos] + "]" + candidate[pos:]
            else:
                return None
    return None


def extract_json(text: str) -> tuple[dict | None, str | None, bool]:
    """Parse the first JSON object in a model reply (tolerates code fences and trailing text).
    Returns (object, error, repaired)."""
    start = text.find("{")
    if start < 0:
        return None, "no JSON object found", False
    depth, in_str, esc, end = 0, False, False, None
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    candidate = text[start:end] if end else text[start:]
    try:
        value = json.loads(candidate)
        return (value, None, False) if isinstance(value, dict) else (None, "JSON is not an object", False)
    except json.JSONDecodeError as e:
        error = f"invalid JSON: {e.msg} at position {e.pos}"
    repaired = repair_json(text[start:].strip().rstrip("`").strip())
    if repaired is not None:
        return repaired, None, True
    return None, error, False


def _norm_amenity(value) -> str | None:
    text = str(value).strip().lower().replace("-", " ")
    if text.upper().replace(" ", "_") in ("CLUBHOUSE", "BADMINTON", "GUEST_ROOM"):
        return text.upper().replace(" ", "_")
    return next((code for word, code in AMENITY_WORDS if word in text), None)


def _norm_slot(value) -> str:
    text = str(value).strip()
    if text.lower() in SLOT_WORDS:
        return SLOT_WORDS[text.lower()]
    times = find_times(text)
    if times:
        return times[0]
    if re.fullmatch(r"\d{1,2}", text):
        return f"{int(text):02d}:00"
    return text.upper()


def _slot_words(text: str) -> set[str]:
    return {SLOT_WORDS[w.lower()] for w in re.findall(r"\b(morning|afternoon|evening|night|tonight)\b", text, re.I)}


class Understander:
    def __init__(self, llm, prompts: dict, settings, log, context, rules: dict, faq: list[dict]):
        self.llm = llm
        self.prompt = prompts["nlu_prompt"]
        self.settings = settings
        self.log = log
        self.context = context
        self.window = next(r for r in rules["rules"] if r["id"] == "R2")["params"]["window_days"]
        self.categories = set(rules["complaint_categories"])
        self.faq_ids = {e["id"] for e in faq}

    # ------------------------------------------------------------------ LLM call
    def understand(self, text: str, state, now: datetime, facts: dict) -> NLUResult:
        frame = state.frame
        last_assistant = next((m["text"] for m in reversed(state.history[:-1]) if m["role"] == "assistant"), None)
        prefs = "\n".join(f"{k} = {v['value']}" for k, v in facts.items() if k not in SENSITIVE_KEYS)
        frame_text = (f"{frame['intent']} {json.dumps(frame['slots'])}, missing: {', '.join(frame['missing'])}"
                      if frame else "none")
        waiting = "; ".join(a.summary for a in state.actions(AWAITING))
        if state.consent_request:
            waiting = "; ".join(x for x in (waiting, f"save {state.consent_request['key']} = "
                                                     f"{state.consent_request['value']}") if x)
        messages, counts, cuts = self.context.build(
            [Part("instructions", self.prompt)],
            [Part("calendar", self._calendar(now), "Calendar"),
             Part("memory", prefs or "none", "Saved preferences"),
             Part("open_request", frame_text, "Open request (details still missing)"),
             Part("waiting", waiting or "nothing", "Waiting for the resident's yes/no to"),
             Part("last_assistant", last_assistant or "none", "Assistant's last message"),
             Part("message", json.dumps(text, ensure_ascii=False), "Message")])
        reply = self._call(messages, counts, cuts, attempt=1)
        data, error, fixed = extract_json(reply.text)
        reasked = False
        if error:
            retry = messages + [{"role": "assistant", "content": reply.text},
                                {"role": "user", "content": f"That reply could not be used ({error}). "
                                                            f"Reply with the JSON object only."}]
            reply = self._call(retry, counts, cuts, attempt=2)
            data, error, fixed = extract_json(reply.text)
            reasked = error is None
        if error:
            result = NLUResult([], self._fallback_confirmation(text, state), False,
                               [{"code": "NLU_PARSE_FAILED", "message": error}], parse_ok=False)
        else:
            result = self._check(data, text, state, now, facts)
            if fixed:
                result.issues.insert(0, {"code": "JSON_REPAIRED", "message": "unclosed brackets fixed in code"})
            if reasked:
                result.issues.insert(0, {"code": "JSON_REASKED", "message": "first reply was not valid JSON"})
            result.repaired = fixed or reasked
        self.log.write("nlu_result", stage="understand", component="nlu.Understander._check",
                       output=result.to_dict(), issues=result.issues, repaired=result.repaired,
                       parse_ok=result.parse_ok)
        return result

    def _call(self, messages, counts, cuts, attempt):
        result = self.llm.chat(messages, temperature=self.settings.temperature_nlu,
                               max_tokens=self.settings.max_tokens_nlu, json_only=True)
        self.log.write("llm_call", stage="understand", component="nlu.Understander.understand", attempt=attempt,
                       model=result.model, prompt_tokens=result.prompt_tokens,
                       completion_tokens=result.completion_tokens, latency_ms=result.latency_ms,
                       finish_reason=result.finish_reason, parts_tokens=counts, cuts=cuts, output=result.text,
                       prompt=messages)
        return result

    @staticmethod
    def _calendar(now: datetime) -> str:
        days = [now.date() + timedelta(days=i) for i in range(14)]
        listed = ", ".join(f"{d:%a} {d.isoformat()}" + (" (today)" if i == 0 else "") for i, d in enumerate(days))
        return f"{listed}. Time now {now:%H:%M}."

    @staticmethod
    def _fallback_confirmation(text: str, state) -> str | None:
        if not state.actions(AWAITING) and not state.consent_request:
            return None
        if re.match(r"\s*(yes|yeah|yep|sure|ok|okay|go ahead|confirm)\b", text, re.I):
            return "yes"
        if re.match(r"\s*(no|nope|don't|do not|cancel)\b", text, re.I):
            return "no"
        return None

    # ------------------------------------------------------------------ code checks
    def _check(self, data: dict, text: str, state, now: datetime, facts: dict) -> NLUResult:
        issues: list[dict] = []
        today = now.date()
        confirmation = data.get("confirmation")
        if isinstance(confirmation, bool):
            confirmation = "yes" if confirmation else "no"
        if isinstance(confirmation, str):
            confirmation = confirmation.strip().lower() or None
        if confirmation not in ("yes", "no", None):
            issues.append({"code": "BAD_CONFIRMATION", "value": confirmation})
            confirmation = None
        out_of_scope = bool(data.get("out_of_scope", False))
        raw_intents = data.get("intents") or []
        if not isinstance(raw_intents, list):
            issues.append({"code": "BAD_INTENTS"})
            raw_intents = []
        intents = [i for k, raw in enumerate(raw_intents) if (i := self._normalize(raw, k, issues))]

        frame = state.frame
        if frame and not out_of_scope and confirmation is None:
            same = [i for i in intents if i.name == frame["intent"]]
            if same:
                same[0].slots = {**frame["slots"], **same[0].slots}
            elif not [i for i in intents if i.name not in ("greeting", "goodbye")]:
                intents.append(Intent(frame["intent"], dict(frame["slots"])))
                issues.append({"code": "FRAME_CONTINUATION", "intent": frame["intent"]})

        context_text = " ".join(m["text"] for m in state.history[-5:-1])
        self._ground_dates(intents, text, context_text, frame, today, issues)
        self._ground_slots(intents, text, context_text, frame, facts, issues)
        for intent in intents:
            key = intent.slots.get("key")
            if intent.name == "recall_memory" and key and not any(w in text.lower() for w in MEMORY_KEY_WORDS[key]):
                issues.append({"code": "UNGROUNDED_KEY", "intent": intent.name, "llm": key})
                intent.slots.pop("key")
        for k, intent in enumerate(intents):
            self._rule_checks(intent, k, today, issues)
            required = INTENT_SLOTS[intent.name][0]
            intent.missing = [s for s in required if s not in intent.slots]
        return NLUResult(intents, confirmation, out_of_scope, issues)

    def _normalize(self, raw, k: int, issues: list) -> Intent | None:
        if not isinstance(raw, dict):
            issues.append({"code": "BAD_INTENT", "value": str(raw)[:60]})
            return None
        name = str(raw.get("name", "")).strip()
        if name not in INTENT_SLOTS:
            issues.append({"code": "UNKNOWN_INTENT", "value": name})
            return None
        required, optional = INTENT_SLOTS[name]
        slots = {}
        given = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
        for key, value in given.items():
            if key not in required + optional:
                issues.append({"code": "UNKNOWN_SLOT", "intent": name, "slot": key})
            elif value not in (None, "", [], {}):
                slots[key] = value
        if "amenity" in slots:
            amenity = _norm_amenity(slots.pop("amenity"))
            if amenity:
                slots["amenity"] = amenity
            else:
                issues.append({"code": "BAD_AMENITY", "intent": name})
        for key in DATE_KEYS:
            if key in slots:
                value = str(slots.pop(key))
                try:
                    slots[key] = date.fromisoformat(value).isoformat()
                except ValueError:
                    issues.append({"code": "BAD_DATE", "intent": name, "value": value})
        for key in ("slot", "new_slot"):
            if key in slots:
                slots[key] = _norm_slot(slots[key])
        if "category" in slots:
            category = str(slots.pop("category")).strip().upper()
            if category in self.categories:
                slots["category"] = category
            else:
                issues.append({"code": "BAD_CATEGORY", "intent": name, "value": category})
        if name == "faq" and "topic" in slots:
            topic = str(slots.pop("topic")).strip().lower()
            if topic in self.faq_ids:
                slots["topic"] = topic
            else:
                issues.append({"code": "UNKNOWN_FAQ_TOPIC", "value": topic})
                slots["topic"] = ""
        if "key" in slots:
            key = str(slots.pop("key")).strip().lower()
            if key in MEMORY_KEYS:
                slots["key"] = key
            else:
                issues.append({"code": "BAD_MEMORY_KEY", "value": key})
        if isinstance(slots.get("booking_ref"), str):
            slots["booking_ref"] = slots["booking_ref"].strip().upper()
        elif isinstance(slots.get("booking_ref"), dict):
            ref = dict(slots["booking_ref"])
            if "amenity" in ref:
                ref["amenity"] = _norm_amenity(ref["amenity"]) or ref["amenity"]
            slots["booking_ref"] = ref
        for key in ("nights", "guest_count"):
            if key in slots:
                try:
                    slots[key] = int(slots[key])
                except (TypeError, ValueError):
                    slots.pop(key)
        if slots.get("amenity") == "GUEST_ROOM" and name in ("book_amenity", "check_availability"):
            slots["slot"] = "NIGHT"
        depends_on = raw.get("depends_on")
        depends_on = depends_on if isinstance(depends_on, int) and 0 <= depends_on < k else None
        condition = raw.get("condition") if isinstance(raw.get("condition"), str) else None
        return Intent(name, slots, [], depends_on, condition)

    @staticmethod
    def _ground_dates(intents, text, context_text, frame, today, issues):
        said = find_dates(text, today)
        slots_with_dates = [(i, key) for i in intents for key in DATE_KEYS if key in INTENT_SLOTS[i.name][0]
                            + INTENT_SLOTS[i.name][1]]
        if len(said) == 1 and len(slots_with_dates) == 1:
            intent, key = slots_with_dates[0]
            value = said[0].isoformat()
            if intent.slots.get(key) != value:
                issues.append({"code": "DATE_CORRECTED" if intent.slots.get(key) else "DATE_FILLED",
                               "intent": intent.name, "llm": intent.slots.get(key), "code_value": value})
                intent.slots[key] = value
            return
        allowed = {d.isoformat() for d in said} | {d.isoformat() for d in find_dates(context_text, today)}
        if frame:
            allowed |= {v for k, v in frame["slots"].items() if k in DATE_KEYS}
        for intent, key in slots_with_dates:
            value = intent.slots.get(key)
            if value and value not in allowed:
                issues.append({"code": "UNGROUNDED_DATE", "intent": intent.name, "llm": value})
                intent.slots.pop(key)

    @staticmethod
    def _ground_slots(intents, text, context_text, frame, facts, issues):
        said_times = find_times(text)
        context_times = set(find_times(context_text))
        badminton = [i for i in intents if i.slots.get("amenity") == "BADMINTON"]
        frame_slot = frame["slots"].get("slot") if frame else None
        usual = facts.get("preferred_slot", {}).get("value") if re.search(r"\b(usual|preferred)\b", text, re.I) \
            else None
        for intent in intents:
            amenity, slot = intent.slots.get("amenity"), intent.slots.get("slot")
            if amenity == "BADMINTON":
                if len(said_times) == 1 and len(badminton) == 1:
                    if slot != said_times[0]:
                        issues.append({"code": "TIME_CORRECTED" if slot else "TIME_FILLED", "intent": intent.name,
                                       "llm": slot, "code_value": said_times[0]})
                        intent.slots["slot"] = said_times[0]
                elif slot and slot not in set(said_times) | context_times | {frame_slot}:
                    issues.append({"code": "UNGROUNDED_SLOT", "intent": intent.name, "llm": slot})
                    intent.slots.pop("slot")
            elif amenity == "CLUBHOUSE" and slot:
                grounded = _slot_words(text) | _slot_words(context_text) | {frame_slot, usual}
                if slot not in grounded:
                    issues.append({"code": "UNGROUNDED_SLOT", "intent": intent.name, "llm": slot})
                    intent.slots.pop("slot")

    def _rule_checks(self, intent: Intent, k: int, today: date, issues: list) -> None:
        amenity, slot = intent.slots.get("amenity"), intent.slots.get("slot")
        if amenity == "CLUBHOUSE" and slot and slot not in CLUBHOUSE_SLOTS:
            message = ("The clubhouse has no night slot; the latest is EVENING 18:00-22:00." if slot == "NIGHT"
                       else "The clubhouse slots are MORNING 09:00-13:00, AFTERNOON 13:30-17:30 and "
                            "EVENING 18:00-22:00.")
            issues.append({"code": "INVALID_SLOT_FOR_AMENITY", "intent_index": k, "amenity": amenity, "given": slot,
                           "message": message})
            intent.slots.pop("slot")
        if amenity == "BADMINTON" and slot and not re.fullmatch(r"(0[6-9]|1\d|2[01]):00", slot):
            issues.append({"code": "INVALID_SLOT_FOR_AMENITY", "intent_index": k, "amenity": amenity, "given": slot,
                           "message": "The badminton court is booked in one-hour slots starting on the hour, "
                                      "from 06:00 to 21:00."})
            intent.slots.pop("slot")
        if intent.name == "book_amenity" and amenity and intent.slots.get("date"):
            day = date.fromisoformat(intent.slots["date"])
            window = self.window[amenity]
            if day < today:
                issues.append({"code": "PAST_DATE", "intent_index": k, "date": day.isoformat(),
                               "message": f"{fmt_day(day)} is in the past."})
            elif (day - today).days > window:
                opens = day - timedelta(days=window)
                issues.append({"code": "OUT_OF_WINDOW", "intent_index": k, "amenity": amenity,
                               "date": day.isoformat(), "window_days": window, "opens_on": opens.isoformat(),
                               "message": f"Bookings can be made at most {window} days ahead; bookings for "
                                          f"{fmt_day(day)} open on {fmt_day(opens)}."})
