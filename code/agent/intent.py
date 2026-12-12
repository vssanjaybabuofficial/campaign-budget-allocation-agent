"""Question intent: deterministic regex first, the local LLM second.

The intent can only REMOVE options (exclude a market) and name things (the
element a proposed test should change). It has no field that can add a scope,
raise a cap or touch money, so a wrong or hostile model output cannot break the
budget guardrail. An LLM exclusion is applied only when the question itself
corroborates it (the market and a closure phrase appear in the same sentence);
otherwise it is recorded in `notes` and ignored.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from agent.llm import LLMClient
from agent.tools import CaseEvidence

_TEST_DESIGN = re.compile(
    r"\b(propose|draft|sketch|design|specify|plan|recommend)\b[^.]{0,120}\b(test|comparison|experiment|a/b|follow-up)\b"
    r"|\bfollow-up\b|\bfuture test\b|\btestable\b|\bnext test\b|\ba/b design\b|\bcontrolled test\b|\btwo-arm\b"
    r"|\bprice\b[^.]{0,60}\b(test|experiment)\b|\bwhether both arms can\b",
    re.I)

_NAME = r"[A-Z][\w.'’–-]*(?: [A-Z][\w.'’–-]*)*"
_CLOSURES = [
    re.compile(rf"\b(?P<m>{_NAME}) is closed\b"),
    re.compile(rf"\bout of (?P<m>{_NAME}) (?:delivery|pickup) slots\b"),
]
# Words that, in the same sentence as a market name, mean the market cannot be booked.
# "stopped taking appointments" is deliberately absent: it describes one dealer, not a market.
_CLOSURE_WORDS = re.compile(r"\bis closed\b|\bout of\b[^.]*\bslots\b|\bcannot be booked\b|\bno (?:slots|inventory)\b", re.I)

MAX_ELEMENT, MAX_CHANGE = 60, 200

# Neutral, invented examples (never taken from the dataset — a test enforces this). An answer
# that echoes one of them is the model copying the prompt, not reading the request.
PROMPT_EXAMPLES = (
    "headline wording",
    "background color of the product shot",
    "Show the bicycle helmet being fastened before the price appears",
)


@dataclass
class Intent:
    asks: set[str] = field(default_factory=set)
    excluded_markets: list[str] = field(default_factory=list)
    excluded_scope_ids: set[str] = field(default_factory=set)
    test_element: str | None = None
    test_change: str | None = None
    source: str = "regex"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["asks"], d["excluded_scope_ids"] = sorted(self.asks), sorted(self.excluded_scope_ids)
        return d


def detect_asks(question: str) -> set[str]:
    asks = set()
    if _TEST_DESIGN.search(question):
        asks.add("test_design")
    return asks


def _markets(ev: CaseEvidence) -> list[str]:
    return sorted({s.region for s in ev.scopes if s.region})


def _scopes_for(ev: CaseEvidence, market: str) -> set[str]:
    m = market.strip().lower()
    return {s.scope_id for s in ev.scopes if s.region and (s.region.lower() == m)}


def _corroborated(question: str, market: str) -> bool:
    for sentence in re.split(r"(?<=[.!?])\s+", question):
        if market.lower() in sentence.lower() and _CLOSURE_WORDS.search(sentence):
            return True
    return False


def regex_intent(ev: CaseEvidence) -> Intent:
    q = ev.request.question
    intent = Intent(asks=detect_asks(q))
    known = {m.lower(): m for m in _markets(ev)}
    for pat in _CLOSURES:
        for match in pat.finditer(q):
            phrase = match.group("m")
            # the closure phrase may carry a brand prefix ("Amazon Grocery is out of Chicago ..."): match the tail
            market = next((known[k] for k in known if phrase.lower().endswith(k)), None)
            if market and market not in intent.excluded_markets:
                intent.excluded_markets.append(market)
                intent.excluded_scope_ids |= _scopes_for(ev, market)
    return intent


_SYSTEM = ("You read one marketing request and return JSON only. Never compute or invent numbers. "
           "Only use market names from the provided list.")


def _prompt(ev: CaseEvidence) -> str:
    return (
        f"Request: {ev.request.question}\n"
        f"Markets in this case: {_markets(ev)}\n\n"
        "Return a JSON object with exactly these keys:\n"
        '  "excluded_markets": only markets the request explicitly says are closed or out of slots. '
        "Usually this is []. Do not list a market because it is ineligible, foreign, or because one ad, "
        "store or dealer there is unavailable.\n"
        '  "test_element": if the request asks for a new A/B test, the ONE part of the ad the new variant '
        "changes, as a short noun phrase about the creative itself, using the request's own words where "
        f"possible (format example, unrelated product: '{PROMPT_EXAMPLES[0]}' or '{PROMPT_EXAMPLES[1]}'). "
        "Never describe the test, results, metrics, ads to pick, or timestamps. Otherwise null.\n"
        '  "test_change": if a test is requested, one sentence saying what the new variant shows or says '
        f"differently (format example, unrelated product: '{PROMPT_EXAMPLES[2]}'). "
        "Never mention the test, metrics or timestamps. Otherwise null.\n"
    )


# An element or change that talks about the test itself, results, ad selection or a
# timestamp the text model cannot see is not a creative edit; fall back to the regex label.
_PROCEDURAL = re.compile(r"\btest\w*|\bpair\b|\bads\b|\bresults?\b|\btimestamp|\bcompare\b|\barms?\b|\bworkflow\b"
                         r"|\bmetric|\bcost\b|\brate\b|\bclicks?\b|\bplaybacks?\b|\bimprove|\bper 100\b|\b\d{1,2}:\d{2}\b", re.I)


def _clean_text(value: Any, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    if not 0 < len(value) <= limit or _PROCEDURAL.search(value):
        return None
    if any(value.lower().strip(" .") == ex.lower().strip(" .") for ex in PROMPT_EXAMPLES):
        return None
    return value


def build_intent(ev: CaseEvidence, client: LLMClient | None = None) -> Intent:
    intent = regex_intent(ev)
    if client is None:
        return intent
    if "test_design" not in intent.asks and not _CLOSURE_WORDS.search(ev.request.question):
        intent.notes.append("llm not needed: no test to name and no closure wording to corroborate")
        return intent
    result = client.chat_json(_SYSTEM, _prompt(ev), purpose="intent")
    if result.data is None:
        intent.notes.append(f"llm unavailable ({result.error}); regex intent used")
        return intent
    intent.source = "regex+llm"
    data = result.data
    allowed = {m.lower(): m for m in _markets(ev)}
    for name in data.get("excluded_markets") or []:
        market = allowed.get(str(name).strip().lower()) if isinstance(name, str) else None
        if market is None:
            intent.notes.append(f"llm named unknown market {name!r}; ignored")
        elif not _corroborated(ev.request.question, market):
            intent.notes.append(f"llm excluded {market} without a closure phrase in the request; not applied")
        elif market not in intent.excluded_markets:
            intent.excluded_markets.append(market)
            intent.excluded_scope_ids |= _scopes_for(ev, market)
    intent.test_element = _clean_text(data.get("test_element"), MAX_ELEMENT)
    intent.test_change = _clean_text(data.get("test_change"), MAX_CHANGE)
    return intent
