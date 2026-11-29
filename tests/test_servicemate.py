"""Unit tests for ServiceMate's deterministic parts and wiring (no real LLM; ScriptedLLM replays fixed outputs)."""
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from servicemate.agent import precheck  # noqa: E402
from servicemate.config import Settings  # noqa: E402
from servicemate.context import ContextBuilder, load_prompts  # noqa: E402
from servicemate.conversation_manager import ConversationManager, make_log  # noqa: E402
from servicemate.dates import FrozenClock, find_dates, find_times  # noqa: E402
from servicemate.db import connect, create_database  # noqa: E402
from servicemate.event_log import EventLog, Redactor  # noqa: E402
from servicemate.llm import ScriptedLLM  # noqa: E402
from servicemate.nlu import Intent, extract_json  # noqa: E402
from servicemate.reliability import CircuitBreaker, FaultInjector, SimulatedCrash, ToolExecutor  # noqa: E402
from servicemate.responder import Responder  # noqa: E402
from servicemate.tools import ToolContext, ToolError, ToolRegistry  # noqa: E402

TUE = date(2026, 12, 1)


@pytest.mark.parametrize("text, expected", [
    ("Can I book the clubhouse this Saturday afternoon?", ["2026-12-05"]),
    ("Book the clubhouse on Sunday the 6th, evening.", ["2026-12-06"]),
    ("Book the clubhouse for the 15th of January, evening.", ["2027-01-15"]),
    ("Is it free this Saturday evening? It's for my daughter's 7th birthday party.", ["2026-12-05"]),
    ("the guest room from the 18th to the 20th of December", ["2026-12-18", "2026-12-20"]),
    ("Book the badminton court for tomorrow at 6 am", ["2026-12-02"]),
])
def test_find_dates(text, expected):
    assert [d.isoformat() for d in find_dates(text, TUE)] == expected


@pytest.mark.parametrize("text, expected", [("7 pm.", ["19:00"]), ("on Friday from 8 to 9 pm", ["20:00"]),
                                            ("I play at 7 in the morning", ["07:00"]), ("40 guests", [])])
def test_find_times(text, expected):
    assert find_times(text) == expected


class NullLog:
    def __init__(self):
        self.events = []

    def write(self, event, **fields):
        self.events.append({"event": event, **fields})


@pytest.fixture()
def backend(tmp_path):
    settings = Settings()
    rules = json.loads((settings.data_dir / "business_rules.json").read_text(encoding="utf-8"))
    profiles = json.loads((settings.tests_dir / "fault_profiles.json").read_text(encoding="utf-8"))
    create_database(tmp_path / "society.db", settings.data_dir / "seed_db.json", rules)

    def make(resident="R005", flat="A-304", now="2026-12-01T10:00", scripted=None):
        conn = connect(tmp_path / "society.db")
        ctx = ToolContext(conn, resident, flat, FrozenClock(datetime.fromisoformat(now)), rules, [])
        log = NullLog()
        injector = FaultInjector(profiles, "P0_clean", 121, "test", scripted)
        executor = ToolExecutor(ToolRegistry(rules), ctx, injector, CircuitBreaker(3), log, profiles["retry_policy"],
                                {}, sleep=lambda s: None)
        return executor, conn, log

    return make


def test_lost_ack_retry_books_once_and_replays(backend):
    executor, conn, _ = backend(scripted=[{"tool": "book_amenity", "logical_call": 1, "attempts": ["LOST_ACK", "OK"]}])
    args = {"amenity": "GUEST_ROOM", "date": "2026-12-22", "slot": "NIGHT"}
    outcome = executor.call("book_amenity", args, idempotency_key="k1")
    assert outcome.ok and outcome.attempts == 2 and outcome.replayed
    rows = conn.execute("SELECT * FROM bookings WHERE date = '2026-12-22' AND amenity = 'GUEST_ROOM'").fetchall()
    assert len(rows) == 1 and rows[0]["booking_id"] == outcome.data["booking_id"]


def test_three_failures_open_breaker_and_stop_calls(backend):
    plan = [{"tool": "book_amenity", "logical_call": 1, "attempts": ["SERVER_ERROR", "TIMEOUT", "SERVER_ERROR"]}]
    executor, conn, log = backend(scripted=plan)
    args = {"amenity": "CLUBHOUSE", "date": "2026-12-12", "slot": "EVENING"}
    first = executor.call("book_amenity", args, idempotency_key="k2")
    second = executor.call("book_amenity", args, idempotency_key="k2")
    assert first.status == "UNAVAILABLE" and first.attempts == 3
    assert second.status == "UNAVAILABLE" and second.attempts == 0 and second.error_code == "CIRCUIT_OPEN"
    assert [e["outcome"] for e in log.events if e["event"] == "tool_attempt"] == ["TRANSIENT_FAILURE"] * 3
    assert executor.call("check_dues", {}).ok
    assert conn.execute("SELECT COUNT(*) FROM bookings WHERE date = '2026-12-12' AND amenity = 'CLUBHOUSE'").fetchone()[0] == 0


def test_business_error_is_not_retried_and_does_not_leak(backend):
    executor, _, _ = backend(resident="R006", flat="B-404")
    outcome = executor.call("cancel_booking", {"booking_id": "BK-0002"}, idempotency_key="k3")
    assert outcome.status == "BUSINESS_ERROR" and outcome.error_code == "NOT_FOUND" and outcome.attempts == 1
    assert "A-101" not in json.dumps(outcome.observation())


@pytest.mark.parametrize("now, allowed", [("2026-12-10T10:00", True), ("2026-12-11T10:00", False)])
def test_dues_block_boundary(backend, now, allowed):
    executor, _, _ = backend(resident="R006", flat="B-404", now=now)
    outcome = executor.call("book_amenity", {"amenity": "GUEST_ROOM", "date": "2026-12-15", "slot": "NIGHT"},
                            idempotency_key=f"k-{now}")
    assert outcome.ok is allowed
    if not allowed:
        assert outcome.error_code == "DUES_BLOCKED"


def test_llm_cannot_choose_the_resident(backend):
    executor, _, _ = backend()
    with pytest.raises(ToolError):
        executor.registry.validate_args("check_dues", {"flat_id": "B-202"})


def _manager(tmp_path, llm, start="2026-12-01T10:00", resident="R005", fault_plan=None, case_id="MS-01"):
    settings = Settings(runtime_dir=tmp_path / "runtime", log_path=tmp_path / "log.jsonl")
    log = make_log(settings, run_id="test")
    return ConversationManager(settings, resident, datetime.fromisoformat(start), case_id=case_id,
                               fault_plan=fault_plan, llm=llm, log=log, sleep=lambda s: None)


def test_crash_after_commit_resumes_once_after_restart(tmp_path):
    plan = {"scripted": [{"tool": "book_amenity", "logical_call": 1, "attempts": ["CRASH_AFTER_COMMIT"]}]}
    booking = {"amenity": "CLUBHOUSE", "date": "2026-12-13", "slot": "EVENING"}
    llm = ScriptedLLM([{"intents": [{"name": "book_amenity", "slots": booking}], "confirmation": None,
                        "out_of_scope": False},
                       {"thought": "dues", "action": {"tool": "check_dues", "args": {}}},
                       {"thought": "slot", "action": {"tool": "check_availability", "args": booking}},
                       {"thought": "ok", "propose": [{"tool": "book_amenity", "args": booking}]},
                       "The evening slot is free.",
                       {"intents": [], "confirmation": "yes", "out_of_scope": False}])
    manager = _manager(tmp_path, llm, fault_plan=plan, case_id="FT-09")
    manager.handle_turn("Book the clubhouse on the 13th evening.")
    with pytest.raises(SimulatedCrash):
        manager.handle_turn("Yes.")
    manager.close()

    llm.outputs = [json.dumps({"intents": [{"name": "list_bookings", "slots": {}}], "confirmation": None,
                               "out_of_scope": False}),
                   "Yes, it went through: booking BK-0008 has been booked for Sun 13 Dec, 18:00-22:00."]
    restarted = _manager(tmp_path, llm, fault_plan=plan, case_id="FT-09")
    reply = restarted.handle_turn("Hello? Did my booking go through?")
    assert "BK-0008" in reply.reply and "has been booked" in reply.reply
    rows = restarted.conn.execute("SELECT * FROM bookings WHERE date = '2026-12-13' AND amenity = 'CLUBHOUSE'")
    assert len(rows.fetchall()) == 1
    events = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    attempts = [(e["logical_call"], e["outcome"], e["replayed"]) for e in events
                if e["event"] == "tool_attempt" and e["tool"] == "book_amenity"]
    assert attempts == [(1, "CRASH", False), (2, "OK", True)]
    restarted.close()


def test_multi_step_booking_needs_confirmation_and_survives_restart(tmp_path):
    nlu = {"intents": [{"name": "book_amenity", "slots": {"amenity": "CLUBHOUSE", "date": "2026-12-04",
                                                          "slot": "AFTERNOON"}, "missing": []}],
           "confirmation": None, "out_of_scope": False}
    llm = ScriptedLLM([nlu,
                       {"thought": "Paid amenity, check dues.", "action": {"tool": "check_dues", "args": {}}},
                       {"thought": "Check the slot.", "action": {"tool": "check_availability",
                                                                 "args": {"amenity": "CLUBHOUSE", "date": "2026-12-05",
                                                                          "slot": "AFTERNOON"}}},
                       {"thought": "Free and dues clear.", "propose": [{"tool": "book_amenity", "args": {
                           "amenity": "CLUBHOUSE", "date": "2026-12-05", "slot": "AFTERNOON"}}]},
                       "Your dues are clear and the afternoon slot is free. I have booked it."])
    manager = _manager(tmp_path, llm)
    first = manager.handle_turn("Can I book the clubhouse this Saturday afternoon for a get-together?")
    assert first.pattern == "react_agent"
    assert "Shall I book the clubhouse hall on Sat 5 Dec 2026, AFTERNOON 13:30-17:30" in first.reply
    assert "I have booked it" not in first.reply
    assert manager.conn.execute("SELECT COUNT(*) FROM bookings WHERE date = '2026-12-05'").fetchone()[0] == 0
    manager.close()

    llm.outputs = [json.dumps({"intents": [{"name": "book_amenity", "slots": {"amenity": "CLUBHOUSE",
                                                                              "date": "2026-12-05"}}],
                               "confirmation": "yes", "out_of_scope": False}),
                   "Done! Booking BK-0008 is confirmed."]
    restarted = _manager(tmp_path, llm)
    assert restarted.restored
    second = restarted.handle_turn("Yes, go ahead.")
    assert second.pattern == "confirm_pending" and "BK-0008" in second.reply
    rows = restarted.conn.execute("SELECT * FROM bookings WHERE date = '2026-12-05' AND slot = 'AFTERNOON'").fetchall()
    assert len(rows) == 1 and rows[0]["resident_id"] == "R005"
    events = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    corrected = [i for e in events if e["event"] == "nlu_result" for i in e["issues"] if i["code"] == "DATE_CORRECTED"]
    assert corrected and corrected[0]["code_value"] == "2026-12-05"
    restarted.close()


def test_log_masks_personal_details(tmp_path):
    log = EventLog(tmp_path / "l.jsonl", "r", Redactor(["Meera Iyer"]))
    log.write("user_message", text="Hi, this is Meera. Mail meera.work@example.com or call 9876543210 on 2026-12-05")
    line = (tmp_path / "l.jsonl").read_text(encoding="utf-8")
    assert "Meera" not in line and "meera.work" not in line and "9876543210" not in line and "2026-12-05" in line


def test_reply_never_asks_to_confirm_when_nothing_is_pending():
    llm = ScriptedLLM(['The evening slot is taken. MORNING and AFTERNOON are free. (Please say "yes" to confirm.)'])
    settings = Settings()
    responder = Responder(llm, load_prompts(settings.prompts_dir), settings, NullLog(), ContextBuilder(llm, 6000, 400))
    reply = responder.compose(kind="answer", user_text="Book the 6th evening", facts={}, history=[], done_ids=set(),
                              fallback="fallback")
    assert reply.text == "The evening slot is taken. MORNING and AFTERNOON are free."


def test_architecture_diagram_names_exist_in_the_code():
    """Every file and function named in docs/figures/architecture.mmd must exist (the diagram matches the code)."""
    root = Path(__file__).resolve().parents[1]
    diagram = (root / "docs" / "figures" / "architecture.mmd").read_text(encoding="utf-8")
    source = {p.name: p.read_text(encoding="utf-8") for p in (root / "servicemate").glob("*.py")}
    source.update({p.name: p.read_text(encoding="utf-8") for p in (root / "scripts").glob("*.py")})
    files = set(re.findall(r"\b(\w+\.py)\b", diagram))
    assert files and files <= set(source), files - set(source)
    all_code = "\n".join(source.values())
    names = set(re.findall(r"\b(\w+)\(\)", diagram))
    missing = {n for n in names if not re.search(rf"\bdef {n}\(|\bclass {n}\b", all_code)}
    assert not missing, missing
    for prompt in re.findall(r"\b(\w+_prompt\.md)\b", diagram):
        assert (root / "prompts" / prompt).exists(), prompt


def test_unclosed_list_from_a_real_run_is_repaired_in_code():
    raw = ('{"intents":[{"name":"book_amenity","slots":{"amenity":"CLUBHOUSE","date":"2026-12-06","slot":"AFTERNOON"},'
           '"missing":["nights","purpose"]},"confirmation":null,"out_of_scope":false}')
    data, error, repaired = extract_json(raw)
    assert error is None and repaired
    assert data["intents"][0]["slots"]["slot"] == "AFTERNOON" and data["confirmation"] is None


def test_agent_may_not_propose_a_slot_the_resident_did_not_ask_for():
    asked = [Intent("book_amenity", {"amenity": "CLUBHOUSE", "date": "2026-12-06", "slot": "EVENING"})]
    availability = {"tool": "check_availability", "args": {"amenity": "CLUBHOUSE", "date": "2026-12-06"},
                    "status": "OK", "result": {"requested": {"slot": "EVENING", "status": "TAKEN"},
                                               "other_free_slots": ["MORNING 09:00-13:00"],
                                               "booking_window": {"ok": True}, "monthly_used": 0, "monthly_cap": 2}}
    other_slot = precheck("book_amenity", {"amenity": "CLUBHOUSE", "date": "2026-12-06", "slot": "MORNING"},
                          [availability], asked)
    taken = precheck("book_amenity", {"amenity": "CLUBHOUSE", "date": "2026-12-06", "slot": "EVENING"},
                     [availability], asked)
    assert [p["code"] for p in other_slot] == ["NOT_REQUESTED"]
    assert "SLOT_TAKEN" in [p["code"] for p in taken]
