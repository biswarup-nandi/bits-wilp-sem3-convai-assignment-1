"""Society back-end tools.

* Every tool has a declared input definition (ToolSpec.params) and validate_args() checks it in code.
* The resident and flat always come from the logged-in session (ToolContext), never from LLM arguments,
  so a resident can only see or change their own flat's records (rule R5).
* Business rules R1-R7 are enforced here, in the back-end, whatever the LLM decides.
* Change tools are idempotent: a retry with the same idempotency key returns the saved result instead of
  writing twice (needed for V14, where a write can succeed but its reply can be lost).
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable

from .dates import FrozenClock, fmt_day, fmt_dt
from .db import next_id

AMENITIES = ("CLUBHOUSE", "BADMINTON", "GUEST_ROOM")
OPEN_STATUSES = ("OPEN", "IN_PROGRESS")
ISO_DATE = r"\d{4}-\d{2}-\d{2}"
STOPWORDS = {"the", "a", "an", "is", "are", "what", "when", "how", "do", "i", "my", "can", "for", "of", "to", "in",
             "on", "and", "or", "it", "me", "you", "please", "there", "any", "does", "be", "much", "per", "at"}


class ToolError(Exception):
    """A permanent back-end answer (validation or business rule). Never retried."""

    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    resident_id: str
    flat_id: str
    clock: FrozenClock
    rules: dict
    faq: list[dict]


@dataclass(frozen=True)
class Param:
    type: str = "string"
    required: bool = False
    enum: tuple = ()
    pattern: str | None = None
    description: str = ""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    kind: str  # "read" or "change"
    description: str
    params: dict = field(default_factory=dict)
    fn: Callable = None

    def signature(self) -> str:
        args = ", ".join(n if p.required else f"{n}?" for n, p in self.params.items())
        return f"{self.name}({args}) [{self.kind.upper()}]: {self.description}"

    def usage(self) -> str:
        """The exact arguments, quoted in VALIDATION errors so the planner can correct its call."""
        if not self.params:
            return f"{self.name} takes no arguments"
        parts = [f"{n}{'' if p.required else '?'}: {'|'.join(p.enum) if p.enum else p.description or 'text'}"
                 for n, p in self.params.items()]
        return f"{self.name}({', '.join(parts)})"


def _rule(ctx: ToolContext, rule_id: str) -> dict:
    return next(r for r in ctx.rules["rules"] if r["id"] == rule_id).get("params", {})


def _amenity(ctx: ToolContext, amenity: str) -> sqlite3.Row:
    row = ctx.conn.execute("SELECT * FROM amenities WHERE amenity_id = ?", (amenity,)).fetchone()
    if row is None:
        raise ToolError("VALIDATION", f"amenity must be one of {list(AMENITIES)}")
    return row


def _slots(ctx: ToolContext, amenity: str) -> list[sqlite3.Row]:
    return ctx.conn.execute("SELECT * FROM amenity_slots WHERE amenity_id = ? ORDER BY start", (amenity,)).fetchall()


def _slot_row(ctx: ToolContext, amenity: str, slot: str) -> sqlite3.Row:
    row = ctx.conn.execute("SELECT * FROM amenity_slots WHERE amenity_id = ? AND code = ?", (amenity, slot)).fetchone()
    if row is None:
        valid = [s["code"] for s in _slots(ctx, amenity)]
        shown = valid if len(valid) <= 4 else [f"{valid[0]} .. {valid[-1]} (hourly)"]
        raise ToolError("VALIDATION", f"{amenity} has no slot '{slot}'. Valid slots: {', '.join(shown)}")
    return row


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolError("VALIDATION", f"date must be YYYY-MM-DD, got '{value}'") from exc


def _start(day: str, slot_row: sqlite3.Row) -> datetime:
    return datetime.combine(date.fromisoformat(day), datetime.strptime(slot_row["start"], "%H:%M").time())


def _slot_label(amenity: str, slot_row: sqlite3.Row) -> str:
    if amenity == "GUEST_ROOM":
        return "NIGHT (check-in 14:00, check-out 11:00 next day)"
    if amenity == "BADMINTON":
        return f"{slot_row['start']}-{slot_row['end']}"
    return f"{slot_row['code']} {slot_row['start']}-{slot_row['end']}"


def _dues_summary(ctx: ToolContext) -> dict:
    today = ctx.clock.today()
    limit = _rule(ctx, "R1")["max_days_overdue"]
    unpaid, last_paid = [], None
    for b in ctx.conn.execute("SELECT * FROM bills WHERE flat_id = ? ORDER BY period", (ctx.flat_id,)):
        if date.fromisoformat(b["issued_on"]) > today:
            continue
        if b["paid_on"] and date.fromisoformat(b["paid_on"]) <= today:
            last_paid = {"period": b["period"], "amount_inr": b["amount_inr"], "paid_on": b["paid_on"]}
            continue
        overdue = max(0, (today - date.fromisoformat(b["due_date"])).days)
        unpaid.append({"period": b["period"], "amount_inr": b["amount_inr"], "due_date": b["due_date"],
                       "days_overdue": overdue, "state": "overdue" if overdue else "not yet due"})
    worst = max((u["days_overdue"] for u in unpaid), default=0)
    overdue_inr = sum(u["amount_inr"] for u in unpaid if u["days_overdue"] > 0)
    blocked = worst > limit
    if blocked:
        late = ", ".join(f"{u['period']} bill {u['days_overdue']} days overdue" for u in unpaid if u["days_overdue"])
        summary = (f"Overdue: {late} (total ₹{overdue_inr:,}). Paid amenities (clubhouse, guest room) cannot be "
                   f"booked until bills more than {limit} days overdue are paid; the badminton court can still be "
                   f"booked.")
    elif overdue_inr:
        summary = (f"₹{overdue_inr:,} is overdue by up to {worst} days (bookings are blocked only after {limit} days). "
                   f"Paid amenities can still be booked.")
    else:
        due = [u for u in unpaid if not u["days_overdue"]]
        nxt = f" Next bill: ₹{due[0]['amount_inr']:,} for {due[0]['period']}, due {fmt_day(due[0]['due_date'])}." \
            if due else ""
        summary = f"No overdue bills.{nxt} Paid amenities can be booked."
    return {"summary": summary, "unpaid_bills": unpaid,
            "outstanding_inr": sum(u["amount_inr"] for u in unpaid), "overdue_inr": overdue_inr,
            "max_days_overdue": worst, "paid_bookings_blocked": blocked,
            "block_rule": f"CLUBHOUSE and GUEST_ROOM cannot be booked while a bill is more than {limit} days overdue",
            "last_payment": last_paid}


def _clubhouse_used(ctx: ToolContext, month: str) -> list[sqlite3.Row]:
    return ctx.conn.execute("SELECT booking_id, date, slot FROM bookings WHERE flat_id = ? AND amenity = 'CLUBHOUSE' "
                            "AND status <> 'CANCELLED' AND substr(date, 1, 7) = ? ORDER BY date",
                            (ctx.flat_id, month)).fetchall()


def _live_booking(ctx: ToolContext, amenity: str, day: str, slot: str) -> sqlite3.Row | None:
    return ctx.conn.execute("SELECT * FROM bookings WHERE amenity = ? AND date = ? AND slot = ? AND "
                            "status <> 'CANCELLED'", (amenity, day, slot)).fetchone()


def _slot_status(ctx: ToolContext, amenity: str, day: str, slot_row: sqlite3.Row) -> dict:
    status = {"slot": slot_row["code"], "time": f"{slot_row['start']}-{slot_row['end']}"}
    booking = _live_booking(ctx, amenity, day, slot_row["code"])
    if _start(day, slot_row) <= ctx.clock.now():
        status["status"] = "PAST"
    elif booking is None:
        status["status"] = "FREE"
    elif booking["flat_id"] == ctx.flat_id:
        status.update(status="YOURS", booking_id=booking["booking_id"])
    else:
        status["status"] = "TAKEN"
    return status


# --------------------------------------------------------------------------------------------- read tools
def check_dues(ctx: ToolContext) -> dict:
    return {"flat_id": ctx.flat_id, **_dues_summary(ctx)}


def check_availability(ctx: ToolContext, amenity: str, date: str, slot: str | None = None) -> dict:
    a = _amenity(ctx, amenity)
    day = _parse_date(date)
    today = ctx.clock.today()
    ahead = (day - today).days
    window = a["booking_window_days"]
    result: dict[str, Any] = {
        "amenity": amenity, "date": day.isoformat(), "day": fmt_day(day),
        "fee_inr": a["fee_inr"], "fee_unit": a["fee_unit"],
        "booking_window": {"ok": 0 <= ahead <= window, "max_days_ahead": window}}
    if ahead > window:
        result["booking_window"]["opens_on"] = (day - timedelta(days=window)).isoformat()
    slots = _slots(ctx, amenity)
    statuses = [_slot_status(ctx, amenity, day.isoformat(), s) for s in slots]
    if slot:
        _slot_row(ctx, amenity, slot)
        requested = next(s for s in statuses if s["slot"] == slot)
        result["requested"] = requested
        free = [s for s in statuses if s["status"] == "FREE" and s["slot"] != slot]
        if amenity == "BADMINTON":
            hour = int(slot[:2])
            free = sorted(free, key=lambda s: abs(int(s["slot"][:2]) - hour))[:4]
            free = sorted(free, key=lambda s: s["slot"])
        result["other_free_slots"] = [s["slot"] if amenity == "BADMINTON" else f"{s['slot']} {s['time']}" for s in free]
    elif amenity == "BADMINTON":
        result["free_hours"] = [s["slot"] for s in statuses if s["status"] == "FREE"]
        result["taken_hours"] = [s["slot"] for s in statuses if s["status"] == "TAKEN"]
        result["your_hours"] = [s["slot"] for s in statuses if s["status"] == "YOURS"]
    else:
        result["slots"] = statuses
    if amenity == "CLUBHOUSE":
        cap = _rule(ctx, "R3")["max_per_flat_per_month"]
        used = _clubhouse_used(ctx, day.isoformat()[:7])
        result.update(monthly_used=len(used), monthly_cap=cap)
        if len(used) >= cap:
            result.pop("other_free_slots", None)
            # The bookings that use up the month, so the resident can choose one to cancel.
            result["bookings_this_month"] = [f"{r['booking_id']} on {fmt_day(r['date'])}, {r['slot']}" for r in used]
    result["summary"] = _availability_summary(result, statuses, slot, a["name"].lower())
    return result


def _availability_summary(result: dict, statuses: list[dict], slot: str | None, name: str) -> str:
    free = [s["slot"] if result["amenity"] == "BADMINTON" else f"{s['slot']} {s['time']}"
            for s in statuses if s["status"] == "FREE"]
    # A flat at its monthly clubhouse limit cannot book any slot that month, so free slots are not offered as options.
    capped = "monthly_used" in result and result["monthly_used"] >= result["monthly_cap"]
    if slot:
        req = result["requested"]
        others = [f for f in free if not f.startswith(slot)]
        text = f"The {name} on {result['day']}, {req['slot']} {req['time']}, is {req['status']}."
        if not capped:
            text += f" Other free slots that day: {', '.join(others)}." if others else " No other free slots that day."
    else:
        text = f"Free slots for the {name} on {result['day']}: {', '.join(free) if free else 'none'}."
    window = result["booking_window"]
    if not window["ok"]:
        text += (f" This date is outside the {window['max_days_ahead']}-day booking window; bookings open on "
                 f"{fmt_day(window['opens_on'])}." if window.get("opens_on") else " This date is in the past.")
    if "monthly_used" in result:
        text += f" Clubhouse bookings for this flat that month: {result['monthly_used']} of {result['monthly_cap']}"
        text += f" ({'; '.join(result['bookings_this_month'])})." if result.get("bookings_this_month") else "."
    if capped:
        text += (" The monthly limit is reached, so this flat cannot book any clubhouse slot that month, whichever "
                 "slot is free. It can book again after cancelling one of those bookings, or for a later month.")
    return text


def list_my_bookings(ctx: ToolContext, status: str = "UPCOMING", amenity: str | None = None) -> dict:
    now = ctx.clock.now()
    cutoff_amenities = _rule(ctx, "R4")["applies_to"]
    hours = _rule(ctx, "R4")["hours"]
    rows = ctx.conn.execute("SELECT * FROM bookings WHERE flat_id = ? ORDER BY date, slot", (ctx.flat_id,)).fetchall()
    out = []
    for b in rows:
        if amenity and b["amenity"] != amenity:
            continue
        slot_row = _slot_row(ctx, b["amenity"], b["slot"])
        start = _start(b["date"], slot_row)
        upcoming = b["status"] != "CANCELLED" and start > now
        if status == "UPCOMING" and not upcoming:
            continue
        if status == "CANCELLED" and b["status"] != "CANCELLED":
            continue
        item = {"booking_id": b["booking_id"], "amenity": b["amenity"], "date": b["date"], "day": fmt_day(b["date"]),
                "slot": b["slot"], "time": f"{slot_row['start']}-{slot_row['end']}", "status": b["status"],
                "fee_inr": b["fee_inr"]}
        if upcoming:
            too_late = b["amenity"] in cutoff_amenities and start - now < timedelta(hours=hours)
            item["cancellable"] = not too_late
            if too_late:
                item["cancel_note"] = f"starts in less than {hours} hours (cut-off)"
        out.append(item)
    return {"flat_id": ctx.flat_id, "filter": status, "bookings": out}


def _complaint_view(c: sqlite3.Row, detail: bool) -> dict:
    view = {"complaint_id": c["complaint_id"], "category": c["category"], "location": c["location"],
            "description": c["description"], "status": c["status"], "raised": fmt_dt(c["created_at"])}
    if c["status"] in OPEN_STATUSES:
        view["visit_by"] = fmt_dt(c["visit_by"]) if c["visit_by"] else None
        if c["next_visit"]:
            view["next_visit"] = c["next_visit"]
    if c["resolved_at"]:
        view["resolved"] = fmt_dt(c["resolved_at"])
        view["resolution"] = c["resolution_note"]
    if detail:
        view["updates"] = json.loads(c["updates_json"] or "[]")
    return view


def list_my_complaints(ctx: ToolContext, status: str = "ALL") -> dict:
    rows = ctx.conn.execute("SELECT * FROM complaints WHERE flat_id = ? ORDER BY created_at DESC",
                            (ctx.flat_id,)).fetchall()
    if status == "OPEN":
        rows = [r for r in rows if r["status"] in OPEN_STATUSES]
    elif status == "RESOLVED":
        rows = [r for r in rows if r["status"] not in OPEN_STATUSES]
    return {"flat_id": ctx.flat_id, "filter": status, "complaints": [_complaint_view(r, False) for r in rows]}


def get_complaint_status(ctx: ToolContext, ticket_id: str) -> dict:
    row = ctx.conn.execute("SELECT * FROM complaints WHERE complaint_id = ?", (ticket_id,)).fetchone()
    if row is None or row["flat_id"] != ctx.flat_id:
        raise ToolError("NOT_FOUND", f"No complaint {ticket_id} under your flat")
    return _complaint_view(row, True)


def search_faq(ctx: ToolContext, query: str) -> dict:
    query_l = query.lower().strip()
    exact = [e for e in ctx.faq if e["id"] == query_l]
    if exact:
        return {"matches": [{"id": e["id"], "answer": e["answer"]} for e in exact]}
    words = {w for w in re.findall(r"[a-z]+", query_l) if w not in STOPWORDS}
    scored = []
    for e in ctx.faq:
        head = set(re.findall(r"[a-z]+", (e["id"].replace("_", " ") + " " + e["question"]).lower()))
        body = set(re.findall(r"[a-z]+", e["answer"].lower()))
        score = 2 * len(words & head) + len(words & body)
        if score:
            scored.append((score, e))
    scored.sort(key=lambda x: -x[0])
    return {"matches": [{"id": e["id"], "answer": e["answer"]} for _, e in scored[:2]]}


# --------------------------------------------------------------------------------------------- change tools
def _idempotent(ctx: ToolContext, tool: str, key: str | None, args: dict, write: Callable[[], dict]) -> dict:
    """Run the write and record its result under the idempotency key in one transaction."""
    if not key:
        raise ToolError("VALIDATION", "idempotency_key is required for change tools")
    saved = ctx.conn.execute("SELECT * FROM idempotency WHERE key = ?", (key,)).fetchone()
    if saved is not None:
        if saved["resident_id"] != ctx.resident_id or saved["tool"] != tool:
            raise ToolError("VALIDATION", "idempotency key already used for a different request")
        return {**json.loads(saved["result_json"]), "replayed": True}
    try:
        with ctx.conn:
            result = write()
            ctx.conn.execute("INSERT INTO idempotency VALUES (?,?,?,?,?,?)",
                             (key, tool, ctx.resident_id, json.dumps(args, sort_keys=True), json.dumps(result),
                              ctx.clock.now().isoformat(timespec="minutes")))
    except sqlite3.IntegrityError as exc:
        raise ToolError("SLOT_TAKEN", "That slot has just been booked by someone else") from exc
    return {**result, "replayed": False}


def book_amenity(ctx: ToolContext, amenity: str, date: str, slot: str, idempotency_key: str | None = None) -> dict:
    def write() -> dict:
        a = _amenity(ctx, amenity)
        day = _parse_date(date)
        slot_row = _slot_row(ctx, amenity, slot)
        start = _start(day.isoformat(), slot_row)
        if start <= ctx.clock.now():
            raise ToolError("PAST", f"{fmt_dt(start)} has already started or passed")
        window = a["booking_window_days"]
        if (day - ctx.clock.today()).days > window:
            raise ToolError("OUT_OF_WINDOW", f"{a['name']} can be booked at most {window} days ahead",
                            {"opens_on": (day - timedelta(days=window)).isoformat()})
        if amenity in _rule(ctx, "R1")["applies_to"]:
            dues = _dues_summary(ctx)
            if dues["paid_bookings_blocked"]:
                raise ToolError("DUES_BLOCKED", dues["block_rule"],
                                {"max_days_overdue": dues["max_days_overdue"], "overdue_inr": dues["overdue_inr"]})
        if amenity == _rule(ctx, "R3")["amenity"]:
            used = _clubhouse_used(ctx, day.isoformat()[:7])
            cap = _rule(ctx, "R3")["max_per_flat_per_month"]
            if len(used) >= cap:
                raise ToolError("CAP_REACHED", f"Limit of {cap} clubhouse bookings per flat per month reached",
                                {"bookings_this_month": [r["booking_id"] for r in used]})
        existing = _live_booking(ctx, amenity, day.isoformat(), slot)
        if existing is not None:
            if existing["flat_id"] == ctx.flat_id:
                raise ToolError("ALREADY_YOURS", "You already have this slot booked",
                                {"booking_id": existing["booking_id"]})
            raise ToolError("SLOT_TAKEN", "That slot is already booked")
        booking_id = next_id(ctx.conn, "bookings", "booking_id", "BK-")
        ctx.conn.execute("INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                         (booking_id, ctx.resident_id, ctx.flat_id, amenity, day.isoformat(), slot, "CONFIRMED",
                          a["fee_inr"], ctx.clock.now().isoformat(timespec="minutes")))
        return {"booking_id": booking_id, "amenity": amenity, "date": day.isoformat(), "day": fmt_day(day),
                "slot": slot, "time": _slot_label(amenity, slot_row), "status": "CONFIRMED", "fee_inr": a["fee_inr"],
                "fee_note": "added to the next maintenance bill" if a["paid"] else "free"}

    return _idempotent(ctx, "book_amenity", idempotency_key, {"amenity": amenity, "date": date, "slot": slot}, write)


def cancel_booking(ctx: ToolContext, booking_id: str, idempotency_key: str | None = None) -> dict:
    def write() -> dict:
        b = ctx.conn.execute("SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)).fetchone()
        if b is None or b["flat_id"] != ctx.flat_id:
            raise ToolError("NOT_FOUND", f"No booking {booking_id} under your flat")
        if b["status"] == "CANCELLED":
            raise ToolError("ALREADY_CANCELLED", f"Booking {booking_id} is already cancelled")
        slot_row = _slot_row(ctx, b["amenity"], b["slot"])
        start = _start(b["date"], slot_row)
        now = ctx.clock.now()
        if start <= now:
            raise ToolError("PAST", f"Booking {booking_id} has already started")
        r4 = _rule(ctx, "R4")
        if b["amenity"] in r4["applies_to"] and start - now < timedelta(hours=r4["hours"]):
            raise ToolError("CUTOFF", f"{b['amenity']} bookings cannot be cancelled less than {r4['hours']} hours "
                                      f"before they start", {"starts": fmt_dt(start)})
        ctx.conn.execute("UPDATE bookings SET status = 'CANCELLED', cancelled_at = ? WHERE booking_id = ?",
                         (now.isoformat(timespec="minutes"), booking_id))
        return {"booking_id": booking_id, "amenity": b["amenity"], "date": b["date"], "day": fmt_day(b["date"]),
                "slot": b["slot"], "status": "CANCELLED"}

    return _idempotent(ctx, "cancel_booking", idempotency_key, {"booking_id": booking_id}, write)


def raise_complaint(ctx: ToolContext, category: str, description: str, location: str | None = None,
                    idempotency_key: str | None = None) -> dict:
    def write() -> dict:
        open_same = ctx.conn.execute("SELECT * FROM complaints WHERE flat_id = ? AND category = ? AND status IN "
                                     "('OPEN', 'IN_PROGRESS') ORDER BY created_at", (ctx.flat_id, category)).fetchone()
        if open_same is not None:
            raise ToolError("DUPLICATE_OPEN", f"There is already an open {category} complaint for your flat",
                            {"existing": _complaint_view(open_same, False)})
        now = ctx.clock.now()
        hours = ctx.rules["complaint_sla_hours"][category]
        complaint_id = next_id(ctx.conn, "complaints", "complaint_id", "C-")
        visit_by = now + timedelta(hours=hours)
        ctx.conn.execute("INSERT INTO complaints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (complaint_id, ctx.resident_id, ctx.flat_id, category, location or ctx.flat_id,
                          description, "OPEN", now.isoformat(timespec="minutes"), hours,
                          visit_by.isoformat(timespec="minutes"), None, "[]", None, None, None))
        return {"complaint_id": complaint_id, "category": category, "location": location or ctx.flat_id,
                "description": description, "status": "OPEN", "visit_by": fmt_dt(visit_by), "target_hours": hours}

    return _idempotent(ctx, "raise_complaint", idempotency_key,
                       {"category": category, "description": description, "location": location}, write)


# --------------------------------------------------------------------------------------------- registry
def _specs(categories: tuple) -> dict[str, ToolSpec]:
    amenity = Param(required=True, enum=AMENITIES)
    day = Param(required=True, pattern=ISO_DATE, description="YYYY-MM-DD")
    slot = "MORNING|AFTERNOON|EVENING (clubhouse), NIGHT (guest room) or HH:00 (badminton)"
    specs = [
        ToolSpec("check_dues", "read", "unpaid maintenance bills, days overdue and whether paid bookings are blocked",
                 {}, check_dues),
        ToolSpec("check_availability", "read",
                 "slot status (FREE/TAKEN/YOURS/PAST), fee, booking window and monthly clubhouse usage",
                 {"amenity": amenity, "date": day, "slot": Param(description=slot)}, check_availability),
        ToolSpec("list_my_bookings", "read", "the resident's bookings with IDs and whether each can be cancelled",
                 {"status": Param(enum=("UPCOMING", "ALL", "CANCELLED")), "amenity": Param(enum=AMENITIES)},
                 list_my_bookings),
        ToolSpec("list_my_complaints", "read", "the resident's complaints with IDs and status",
                 {"status": Param(enum=("ALL", "OPEN", "RESOLVED"))}, list_my_complaints),
        ToolSpec("get_complaint_status", "read", "status, updates and next visit of one complaint",
                 {"ticket_id": Param(required=True, pattern=r"C-\d{4}", description="C-0000 (C, dash, 4 digits)")},
                 get_complaint_status),
        ToolSpec("search_faq", "read", "society rules, timings and fees", {"query": Param(required=True)},
                 search_faq),
        ToolSpec("book_amenity", "change", "book one amenity slot",
                 {"amenity": amenity, "date": day, "slot": Param(required=True, description=slot)}, book_amenity),
        ToolSpec("cancel_booking", "change", "cancel one of the resident's bookings",
                 {"booking_id": Param(required=True, pattern=r"BK-\d{4}", description="BK-0000 (BK, dash, 4 digits)")},
                 cancel_booking),
        ToolSpec("raise_complaint", "change", "register a complaint with the society office",
                 {"category": Param(required=True, enum=categories), "description": Param(required=True),
                  "location": Param()}, raise_complaint),
    ]
    return {s.name: s for s in specs}


class ToolRegistry:
    def __init__(self, rules: dict):
        self.specs = _specs(tuple(rules["complaint_categories"]))

    def get(self, name: str) -> ToolSpec | None:
        return self.specs.get(name)

    def names(self, kind: str | None = None) -> list[str]:
        return [n for n, s in self.specs.items() if kind is None or s.kind == kind]

    def describe(self) -> str:
        return "\n".join(f"- {s.signature()}" for s in self.specs.values())

    def validate_args(self, name: str, args: Any) -> dict:
        spec = self.get(name)
        if spec is None:
            raise ToolError("UNKNOWN_TOOL", f"No tool named '{name}'. Tools: {', '.join(self.specs)}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ToolError("VALIDATION", "args must be a JSON object")
        unknown = set(args) - set(spec.params)
        if unknown:
            raise ToolError("VALIDATION", f"unknown argument(s) for {name}: {sorted(unknown)}. It takes: "
                                          f"{spec.usage()}")
        clean = {}
        for pname, p in spec.params.items():
            value = args.get(pname)
            if value is None or (isinstance(value, str) and not value.strip()):
                if p.required:
                    raise ToolError("VALIDATION", f"missing required argument '{pname}' for {name}. It takes: "
                                                  f"{spec.usage()}")
                continue
            value = str(value).strip()
            if p.enum:
                value = value.upper()
                if value not in p.enum:
                    raise ToolError("VALIDATION", f"{pname} must be one of {list(p.enum)}")
            if p.pattern and not re.fullmatch(p.pattern, value):
                raise ToolError("VALIDATION", f"{pname} has an invalid format: '{value}'" +
                                (f" (expected {p.description})" if p.description else ""))
            clean[pname] = value
        return clean

    def invoke(self, name: str, ctx: ToolContext, args: dict, idempotency_key: str | None = None) -> dict:
        """Validate and run one tool. Raises ToolError for permanent (validation or business) errors."""
        spec = self.get(name)
        clean = self.validate_args(name, args)
        if spec.kind == "change":
            return spec.fn(ctx, idempotency_key=idempotency_key, **clean)
        return spec.fn(ctx, **clean)
