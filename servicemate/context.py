"""Builds each LLM prompt from named parts and measures the tokens of every part.

The per-part counts are logged with every LLM call (prompt share per part). If a prompt would exceed the
context budget, cuttable parts are trimmed oldest-line-first, in the order given, and the cut is logged.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Part:
    name: str
    text: str
    title: str = ""
    cuttable: bool = False


class ContextBuilder:
    def __init__(self, llm, budget_tokens: int, reply_reserve: int):
        self.llm = llm
        self.budget = budget_tokens
        self.reserve = reply_reserve

    @staticmethod
    def _render(part: Part) -> str:
        return f"{part.title}:\n{part.text}" if part.title else part.text

    def build(self, system: list[Part], user: list[Part]) -> tuple[list[dict], dict, list[dict]]:
        counts = {p.name: self.llm.count_tokens(self._render(p)) for p in system + user}
        limit = self.budget - self.reserve
        cuts = []
        for part in [p for p in system + user if p.cuttable]:
            while sum(counts.values()) > limit:
                lines = part.text.splitlines()
                if len(lines) <= 1:
                    break
                cuts.append({"part": part.name, "removed": lines[0][:80]})
                part.text = "\n".join(lines[1:])
                counts[part.name] = self.llm.count_tokens(self._render(part))
        messages = [{"role": "system", "content": "\n\n".join(self._render(p) for p in system)},
                    {"role": "user", "content": "\n\n".join(self._render(p) for p in user)}]
        return messages, counts, cuts


def load_prompts(directory) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8").strip() for p in sorted(directory.glob("*.md"))}
