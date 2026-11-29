"""Respond step: the LLM writes the reply from verified facts only; code guards check it before it is sent.

Guards (in code, after the LLM):
  * no success claim ("booked", "has been cancelled", ...) unless a change finished as DONE in this turn;
  * no claim to have tried or checked again when no tool ran in this turn;
  * every booking or ticket ID in the reply must appear in the facts (no invented IDs);
  * for confirmations, the exact action text is appended by code, so the resident always confirms the real action;
    the LLM's own questions are dropped, and when nothing is pending the reply may not ask the resident to confirm.
If a guard fails, a deterministic template built from the same facts is sent instead and the failure is logged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .context import Part

ID_PATTERN = re.compile(r"\b(?:BK|C)-\d{4}\b")
CONFIRM_REQUEST = re.compile(r"\b(?:say|reply|type|answer)\s+[\"“']?yes\b|\bto confirm\b|\bconfirm (?:the|this|your) "
                             r"booking\b|\bwould you like (?:me )?to confirm\b|\bproceed with (?:the |this )?booking\b|"
                             r"\bgo ahead (?:and|with)\b|\bshall i (?:book|cancel|raise)\b|"
                             r"\bshould i (?:book|cancel|raise)\b", re.I)
SUCCESS_CLAIM = re.compile(
    r"\b(?:i|we)(?:'ve| have)?\s+(?:just\s+|now\s+|successfully\s+)?"
    r"(?:booked|cancell?ed|raised|registered|reserved|logged)\b"
    r"|\b(?:has|have)\s+been\s+(?:successfully\s+)?(?:booked|cancell?ed|raised|registered|reserved|logged)"
    r"(?!\s+(?:by|for\s+someone))\b"
    r"|\bsuccessfully\s+(?:booked|cancell?ed|raised|registered|reserved|logged)\b"
    r"|\b(?:booking|complaint|ticket|cancellation)\s+(?:is\s+)?confirmed\b"
    r"|\byour\s+(?:booking|reservation|complaint|ticket)\s+(?:is|was)\s+(?:now\s+)?(?:confirmed|done|complete)\b",
    re.I)
ACTION_CLAIM = re.compile(r"\b(?:i|we)(?:'ve| have)?\s+(?:just\s+)?(?:tried|retried|checked|looked)\s+(?:again|once more|"
                          r"one more time)\b", re.I)

KIND_GUIDANCE = {
    "answer": "Answer the resident's message from the facts. 'findings' are verified conclusions: base the reply on "
              "them and never contradict them. If something cannot be done, say why and offer the free options.",
    "ask_confirmation": "In one or two sentences, say what you checked. Do not ask for confirmation and do not say "
                        "it is done; the exact confirmation question is added after your text.",
    "action_result": "Report the outcome of each confirmed action, quoting IDs exactly as in the facts.",
    "refuse": "Politely say you cannot help with this, briefly why, and what you can help with.",
    "small_talk": "Reply naturally and briefly, using the conversation if needed.",
    "gave_up": "Say you could not complete the request and that nothing was changed. If 'findings' explain why, "
               "say so; otherwise suggest the society office.",
}


@dataclass
class Reply:
    text: str
    source: str  # llm | template | fallback
    guard_problems: list


class Responder:
    def __init__(self, llm, prompts: dict, settings, log, context):
        self.llm = llm
        self.system = prompts["system_prompt"]
        self.rules = prompts["responder_prompt"]
        self.settings = settings
        self.log = log
        self.context = context

    def template(self, kind: str, text: str, component: str) -> Reply:
        self.log.write("reply", stage="respond", component=component, kind=kind, source="template", text=text,
                       guard_problems=[], prompt_tokens=0, completion_tokens=0)
        return Reply(text, "template", [])

    def compose(self, *, kind: str, user_text: str, facts: dict, history: list[dict], done_ids: set[str],
                fallback: str, suffix: str = "", tools_called: bool = True,
                component: str = "responder.Responder.compose") -> Reply:
        facts_text = json.dumps(facts, ensure_ascii=False, default=str)
        convo = "\n".join(f"{m['role']}: {m['text']}" for m in history) or "none"
        messages, counts, cuts = self.context.build(
            [Part("system", self.system), Part("responder", self.rules)],
            [Part("history", convo, "Conversation so far", cuttable=True),
             Part("message", json.dumps(user_text, ensure_ascii=False), "Resident's latest message"),
             Part("facts", facts_text, "Facts"),
             Part("task", KIND_GUIDANCE[kind], "Your task")])
        result = self.llm.chat(messages, temperature=self.settings.temperature_respond,
                               max_tokens=self.settings.max_tokens_respond)
        self.log.write("llm_call", stage="respond", component=component, kind=kind, model=result.model,
                       prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                       latency_ms=result.latency_ms, finish_reason=result.finish_reason, parts_tokens=counts,
                       cuts=cuts, output=result.text, prompt=messages)
        text = result.text.strip().strip('"')
        problems = self.check(text, facts_text, done_ids, tools_called)
        source = "llm"
        if problems or not text:
            text, source = fallback, "fallback"
        removed = []
        sentences = re.split(r"(?<=[.!?)])\s+", text)
        if suffix:
            # Code asks the exact confirmation question, so questions the LLM wrote itself are dropped.
            removed = [s for s in sentences if s.rstrip(" )").endswith("?") or CONFIRM_REQUEST.search(s)]
        elif kind != "action_result":
            # Nothing is pending, so the reply must not ask the resident to confirm a change.
            removed = [s for s in sentences if CONFIRM_REQUEST.search(s)]
        if removed:
            text = " ".join(s for s in sentences if s not in removed).strip() or fallback
        if suffix:
            text = f"{text} {suffix}".strip()
        self.log.write("reply", stage="respond", component="responder.Responder.check", kind=kind, source=source,
                       text=text, guard_problems=problems, removed_questions=removed)
        return Reply(text, source, problems)

    @staticmethod
    def check(text: str, facts_text: str, done_ids: set[str], tools_called: bool = True) -> list[str]:
        problems = []
        unknown = set(ID_PATTERN.findall(text)) - set(ID_PATTERN.findall(facts_text))
        if unknown:
            problems.append(f"UNVERIFIED_ID {sorted(unknown)}")
        if SUCCESS_CLAIM.search(text) and not done_ids:
            problems.append("UNVERIFIED_SUCCESS_CLAIM")
        if ACTION_CLAIM.search(text) and not tools_called:
            problems.append("UNVERIFIED_ACTION_CLAIM")
        return problems
