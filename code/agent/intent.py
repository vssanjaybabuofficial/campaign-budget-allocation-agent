"""Question intent (T4: regex asks only; T5 adds the LLM and market exclusions)."""
from __future__ import annotations

import re

_TEST_DESIGN = re.compile(
    r"\b(propose|draft|sketch|design|specify|plan|recommend)\b[^.]{0,120}\b(test|comparison|experiment|a/b|follow-up)\b"
    r"|\bfollow-up\b|\bfuture test\b|\btestable\b|\bnext test\b|\ba/b design\b|\bcontrolled test\b|\btwo-arm\b"
    r"|\bprice\b[^.]{0,60}\b(test|experiment)\b|\bwhether both arms can\b",
    re.I)


def detect_asks(question: str) -> set[str]:
    asks = set()
    if _TEST_DESIGN.search(question):
        asks.add("test_design")
    return asks
