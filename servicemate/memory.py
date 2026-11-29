"""Long-term memory: what ServiceMate remembers about each resident across sessions.

Two stores in runtime/memory.db, always filtered by resident_id:
  * facts    - preferences the resident agreed to share (key -> value). A new value replaces the old one.
  * episodes - important past events (bookings, cancellations, complaints, failed requests) with their date.
Retrieval returns all facts plus the top-k episodes ranked by keyword overlap with the request and recency.
forget() deletes the fact and scrubs its value from every episode, so it cannot come back.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import date
from pathlib import Path

FACT_LABELS = {
    "preferred_slot": "preferred clubhouse slot",
    "preferred_badminton_time": "usual badminton time",
    "alt_contact_email": "alternative contact email",
}
SENSITIVE_KEYS = {"alt_contact_email"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    resident_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, updated_on TEXT NOT NULL,
    previous_value TEXT, PRIMARY KEY (resident_id, key));
CREATE TABLE IF NOT EXISTS episodes (
    episode_id INTEGER PRIMARY KEY AUTOINCREMENT, resident_id TEXT NOT NULL, happened_on TEXT NOT NULL,
    kind TEXT NOT NULL, text TEXT NOT NULL, refs_json TEXT NOT NULL DEFAULT '{}');
"""


class MemoryStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.executescript(SCHEMA)

    def facts(self, resident_id: str) -> dict[str, dict]:
        rows = self.conn.execute("SELECT * FROM facts WHERE resident_id = ? ORDER BY key", (resident_id,))
        return {r["key"]: {"value": r["value"], "updated_on": r["updated_on"]} for r in rows}

    def set_fact(self, resident_id: str, key: str, value: str, on: date) -> str | None:
        """Save or replace a fact. Returns the old value if one was replaced (it is not kept)."""
        old = self.facts(resident_id).get(key, {}).get("value")
        with self.conn:
            self.conn.execute("INSERT INTO facts VALUES (?,?,?,?,NULL) ON CONFLICT(resident_id, key) DO UPDATE SET "
                              "value = excluded.value, updated_on = excluded.updated_on",
                              (resident_id, key, value, on.isoformat()))
        return old if old != value else None

    def forget(self, resident_id: str, key: str) -> dict:
        old = self.facts(resident_id).get(key, {}).get("value")
        scrubbed = 0
        with self.conn:
            self.conn.execute("DELETE FROM facts WHERE resident_id = ? AND key = ?", (resident_id, key))
            if old:
                for row in self.conn.execute("SELECT episode_id, text FROM episodes WHERE resident_id = ?",
                                             (resident_id,)).fetchall():
                    if old.lower() in row["text"].lower():
                        new_text = re.sub(re.escape(old), "[forgotten]", row["text"], flags=re.I)
                        self.conn.execute("UPDATE episodes SET text = ? WHERE episode_id = ?",
                                          (new_text, row["episode_id"]))
                        scrubbed += 1
        return {"removed": old is not None, "value": old, "episodes_scrubbed": scrubbed}

    def add_episode(self, resident_id: str, on: date, kind: str, text: str, refs: dict | None = None) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO episodes (resident_id, happened_on, kind, text, refs_json) "
                              "VALUES (?,?,?,?,?)", (resident_id, on.isoformat(), kind, text, json.dumps(refs or {})))

    def episodes(self, resident_id: str, query: str = "", k: int = 4, today: date | None = None) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM episodes WHERE resident_id = ? ORDER BY happened_on DESC, "
                                 "episode_id DESC", (resident_id,)).fetchall()
        words = set(re.findall(r"[a-z]{3,}", query.lower()))
        scored = []
        for rank, r in enumerate(rows):
            overlap = len(words & set(re.findall(r"[a-z]{3,}", r["text"].lower())))
            age_days = (today - date.fromisoformat(r["happened_on"])).days if today else rank
            scored.append((overlap * 2 + 1 / (1 + max(age_days, 0)), r))
        scored.sort(key=lambda x: -x[0])
        return [{"date": r["happened_on"], "kind": r["kind"], "text": r["text"]} for _, r in scored[:k]]

    def recall(self, resident_id: str, query: str = "", k: int = 4, today: date | None = None) -> dict:
        return {"facts": self.facts(resident_id), "episodes": self.episodes(resident_id, query, k, today)}

    def as_text(self, resident_id: str, query: str = "", k: int = 4, today: date | None = None,
                include_sensitive: bool = False) -> str:
        memory = self.recall(resident_id, query, k, today)
        lines = [f"{key} = {v['value']} (since {v['updated_on']})" for key, v in memory["facts"].items()
                 if include_sensitive or key not in SENSITIVE_KEYS]
        lines += [f"{e['date']}: {e['text']}" for e in memory["episodes"]]
        return "\n".join(lines) if lines else "none"
