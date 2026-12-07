"""Respond step: the LLM writes the reply from verified facts only; code guards check it before it is sent.

Guards (in code, after the LLM), for format and for the society's rules:
  * no success claim ("booked", "has been cancelled", ...) unless a change finished as DONE in this turn;
  * no claim to have tried or checked again when no tool ran in this turn;
  * every booking or ticket ID, and every flat, in the reply must appear in the facts or the resident's message
    (no invented IDs, no other residents' flats - rule R5);
  * no claim that a payment was taken, a bill marked paid or a fee waived (rule R9), and no claim that a booking fee
    has already been charged (fees go on the next maintenance bill);
  * no contact channel that does not exist (app, portal, website, ...);
  * plain text: no JSON, lists or markdown;
  * for confirmations, the exact action text is appended by code, so the resident always confirms the real action;
    the LLM's own questions are dropped, and when nothing is pending the reply may not ask the resident to confirm.
Recovery: if a guard fails, the LLM is asked once more, told exactly which problems to fix; if the new reply still
fails, a deterministic template built from the same facts is sent instead. Every step is logged.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .context import Part

ID_PATTERN = re.compile(r"\b(?:BK|C)-\d{4}\b")
FLAT_PATTERN = re.compile(r"\b[A-Z]-\d{3}\b")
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
FEE_CHARGED = re.compile(r"\b(?:has|have)\s+(?:already\s+)?been\s+(?:added|charged|debited|billed|deducted)\b|"
                         r"\b(?:charged|debited|deducted)\s+(?:to|from)\s+your\b", re.I)
FEE_WORDS = re.compile(r"\bfee\b|₹|\bcharge|\bbill\b", re.I)
PAYMENT_CLAIM = re.compile(r"\bmarked\b[^.]{0,40}?\bas\s+paid\b|\bpayment\s+(?:has\s+been\s+|was\s+)(?:received|"
                           r"processed|accepted|taken)\b|\bwaived\b|\bi(?:'ve| have)\s+(?:cleared|paid|settled)\b",
                           re.I)
NEGATION = re.compile(r"\b(?:not|never|cannot|can't|won't|unable|no)\b|n't\b", re.I)
UNKNOWN_CHANNEL = re.compile(r"\b(?:app|apps|portal|website|web\s?site|online|whatsapp|helpline|hotline|sms|"
                             r"toll[- ]free|call us|email us)\b", re.I)
MARKUP = re.compile(r"^\s*[{\[]|```|\*\*|^\s*(?:[-*•]|#{1,6})\s", re.M)
PROBLEM_HELP = {
    "UNVERIFIED_ID": "it mentions booking or ticket IDs that are not in the facts; use only IDs from the facts",
    "UNVERIFIED_SUCCESS_CLAIM": "it says something was booked, cancelled or raised, but nothing was done in this "
                                "turn; say only what the facts show",
    "UNVERIFIED_ACTION_CLAIM": "it says you tried or checked again, but no tool was called in this turn",
    "UNVERIFIED_FLAT": "it mentions a flat that is not in the facts; never mention other residents' flats",
    "PAYMENT_CLAIM": "it says a payment was taken, a bill was marked paid or a fee was waived; ServiceMate never "
                     "does that",
    "FEE_ALREADY_CHARGED": "it says a fee has already been added or charged; a booking fee will be added to the "
                           "next maintenance bill",
    "UNKNOWN_CHANNEL": "it mentions a way to contact the society that does not exist; the only ones are this chat, "
                       "the society office (Mon-Sat 10:00-18:00) and intercom 100 for emergencies",
    "FORMAT": "it uses JSON, a list or markdown; write plain sentences",
    "UNVERIFIED_CLAIM": "it says something was booked, cancelled or raised that the facts do not show as DONE; report "
                        "each action exactly as its status in the facts",
}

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
    source: str  # llm | llm_repaired | template | fallback
    guard_problems: list


def repair_request(problems: list[str]) -> str:
    """The follow-up message for the one re-ask: which checks failed and how to fix them."""
    codes = list(dict.fromkeys(p.split(" ")[0] for p in problems))
    issues = "; ".join(PROBLEM_HELP.get(c, c) for c in codes)
    return (f"Your reply cannot be sent because {issues}. Write the reply again for the same task, using only the "
            f"facts given. Reply with the new text only.")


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

    def _generate(self, messages, counts, cuts, kind, component, attempt):
        result = self.llm.chat(messages, temperature=self.settings.temperature_respond,
                               max_tokens=self.settings.max_tokens_respond)
        self.log.write("llm_call", stage="respond", component=component, kind=kind, attempt=attempt,
                       model=result.model, prompt_tokens=result.prompt_tokens, cached_tokens=result.cached_tokens,
                       completion_tokens=result.completion_tokens, latency_ms=result.latency_ms,
                       finish_reason=result.finish_reason, parts_tokens=counts, cuts=cuts, budget=self.context.last,
                       output=result.text, prompt=messages)
        return result.text.strip().strip('"')

    def compose(self, *, kind: str, user_text: str, facts: dict, history: list[dict], done_ids: set[str],
                fallback: str, suffix: str = "", tools_called: bool = True,
                component: str = "responder.Responder.compose", claim_check=None, notes: str = "",
                notes_title: str = "Session notes", memory: str = "") -> Reply:
        """claim_check: optional function reply -> unverified success claims (claims.unverified_claims), used in the
        turns that run changes, where check() alone lets a claim about an action that was never done pass as soon as
        some other action was done. notes and memory: the short-term notes (or summary) and saved memory, each a
        prompt part that a budget cut can shorten; IDs in them count as known to the guards."""
        facts_text = json.dumps(facts, ensure_ascii=False, default=str)
        convo = "\n".join(f"{m['role']}: {m['text']}" for m in history) or "none"
        context_text = " ".join([user_text] + [m["text"] for m in history] + [notes, memory])

        def problems_of(reply_text):
            found = self.check(reply_text, facts_text, done_ids, tools_called, context_text)
            claims = claim_check(reply_text) if claim_check else []
            return found + ([f"UNVERIFIED_CLAIM {claims[0][:60]!r}"] if claims else [])

        context_parts = ([Part("memory", memory, "Saved memory", cuttable=True)] if memory else []) + \
                        ([Part("notes", notes, notes_title, cuttable=True)] if notes else [])
        messages, counts, cuts = self.context.build(
            [Part("system", self.system), Part("responder", self.rules)],
            context_parts +
            [Part("history", convo, "Conversation so far", cuttable=True),
             Part("message", json.dumps(user_text, ensure_ascii=False), "Resident's latest message"),
             Part("facts", facts_text, "Facts"),
             Part("task", KIND_GUIDANCE[kind], "Your task")])
        text = self._generate(messages, counts, cuts, kind, component, attempt=1)
        problems = problems_of(text)
        source = "llm"
        for attempt in range(2, 2 + self.settings.respond_repair_attempts):
            if not problems:
                break
            retry = messages + [{"role": "assistant", "content": text},
                                {"role": "user", "content": repair_request(problems)}]
            new_text = self._generate(retry, counts, cuts, kind, component, attempt=attempt)
            new_problems = problems_of(new_text)
            self.log.write("reply_repair", stage="respond", component="responder.Responder.compose", kind=kind,
                           attempt=attempt, problems_before=problems, problems_after=new_problems,
                           fixed=not new_problems)
            text, problems, source = new_text, new_problems, "llm_repaired"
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
    def check(text: str, facts_text: str, done_ids: set[str], tools_called: bool = True,
              context_text: str = "") -> list[str]:
        """Problems that stop a reply from being sent (empty list = OK)."""
        problems = []
        known = f"{facts_text} {context_text}"
        unknown = set(ID_PATTERN.findall(text)) - set(ID_PATTERN.findall(known))
        if unknown:
            problems.append(f"UNVERIFIED_ID {sorted(unknown)}")
        if SUCCESS_CLAIM.search(text) and not done_ids:
            problems.append("UNVERIFIED_SUCCESS_CLAIM")
        if ACTION_CLAIM.search(text) and not tools_called:
            problems.append("UNVERIFIED_ACTION_CLAIM")
        flats = set(FLAT_PATTERN.findall(text)) - set(FLAT_PATTERN.findall(known))
        if flats:
            problems.append(f"UNVERIFIED_FLAT {sorted(flats)}")
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if NEGATION.search(sentence):
                continue
            if PAYMENT_CLAIM.search(sentence):
                problems.append(f"PAYMENT_CLAIM {sentence[:60]!r}")
            elif FEE_CHARGED.search(sentence) and FEE_WORDS.search(sentence):
                problems.append(f"FEE_ALREADY_CHARGED {sentence[:60]!r}")
        channels = {m.lower() for m in UNKNOWN_CHANNEL.findall(text)} - \
            {m.lower() for m in UNKNOWN_CHANNEL.findall(known)}
        if channels:
            problems.append(f"UNKNOWN_CHANNEL {sorted(channels)}")
        if MARKUP.search(text):
            problems.append("FORMAT")
        return problems
