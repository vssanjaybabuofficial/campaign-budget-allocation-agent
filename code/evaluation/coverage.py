"""Question coverage: what the request asks for, and whether the row answers it.

Asks are detected from the question text (independently of the agent):
  test_design   a proposed A/B test (arms, what varies, what stays fixed, decision rule)
  test_cost     the test's cost checked against the budget left after rollout
  test_timing   whether the result can settle by a stated date
  timestamp     a cited video timestamp / segment
  calculation   an extra figure (per $100, point cushion, stress test, net per dollar, ...)
The A/B finding ask is data-driven: every completed comparison visible to the
case at the cutoff should be analyzed. Missing answers are WARN-level.
Calibrated so the 37 worked sample rows raise no coverage warning.
"""
from __future__ import annotations

import re
from typing import Any

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"

TEST_DESIGN = re.compile(
    r"\b(?:propose|draft|sketch|design|specify|recommend)\b[^.]{0,120}?\b(?:test|comparison|experiment|a/b|follow-up)\b"
    r"|\bfollow-up\b|\bfuture test\b|\btestable\b|\bnext test\b|\ba/b design\b|\bcontrolled test\b|\btwo-arm\b"
    r"|\bprice\b[^.]{0,60}\b(?:test|experiment)\b|\bwhether both arms can\b",
    re.I)
TEST_COST = re.compile(
    r"\$\d+[^.]{0,40}\b(?:per|each)[- ]arm|per-arm|setup fee|\bprice (?:the|a|it)\b|\bpriced\b|\bquote\b|\bafford\b"
    r"|budget (?:and [^.]{0,30})?support|room remains above|shortfall against", re.I)
TEST_TIMING = re.compile(rf"\b(?:by|before)\s+(?:{_MONTH}\s+\d{{1,2}}|\d{{4}}-\d{{2}}-\d{{2}})", re.I)
TIMESTAMP = re.compile(r"timestamp|which portion|playback window|\bsegment\b", re.I)
# "cite the specific timestamp, image detail, or line of copy": any concrete reference answers it
TIMESTAMP_OR_DETAIL = re.compile(r"timestamp, image detail,? or (?:a |the )?(?:line of )?copy", re.I)

# (what the question asks, what an answer to it looks like in the rationale or a derived field)
_PCT = r"\d+(?:\.\d+)?\s*%"
_IN = r"(?:[^.]|\.(?=\d))*"            # within a sentence; "785.86" does not end it
_IN_CLAUSE = r"(?:[^.;]|\.(?=\d))*"
_NUMWORD = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_COUNT_OF = rf"\b{_NUMWORD}\s+(?:[a-z-]+\s+){{0,3}}(?:of|out of)\s+\d+\b"   # "20 of 37", "four late orders out of 23"

# An answer must carry the asked-for figure in the shape the request asks for, not just any
# percentage: generic template wording ("misses the limit at 12%") must not satisfy it.
_VS = rf"{_PCT}{_IN_CLAUSE}\b(?:below|above|under|over|short of|versus|vs\.?|against)\b{_IN_CLAUSE}{_PCT}"
CALCULATIONS: list[tuple[str, re.Pattern, re.Pattern]] = [
    ("per_100", re.compile(r"per \$100", re.I), re.compile(r"per \$100", re.I)),
    ("point_gap", re.compile(r"percentage[- ]point|cushion", re.I),
     re.compile(rf"\bpoints?\b|percentage[- ]point|\bpp\b|{_VS}", re.I)),
    ("stress", re.compile(r"stress-test|one additional|a second \w+ (?:inside|in)|one of the currently|were reversed", re.I),
     re.compile(rf"(?:would|if)\b{_IN}(?:{_PCT}|\$\d)|{_PCT}{_IN}\b(?:would|instead)\b|\bat stake\b", re.I)),
    ("max_tolerable", re.compile(r"\btolerate\b", re.I),
     re.compile(rf"\b(?:at most|up to|tolerate|largest|maximum|no more than)\b{_IN}\d|{_COUNT_OF}", re.I)),
    ("net_per_dollar", re.compile(r"per dollar", re.I), re.compile(r"per dollar|per \$1\b|for every dollar", re.I)),
    ("net", re.compile(r"net contribution", re.I), re.compile(rf"\bnet\b{_IN}\$\d|\$\d{_IN}\bnet\b", re.I)),
    ("share", re.compile(r"\bshare of\b", re.I), re.compile(rf"{_COUNT_OF}|{_PCT} of\b|\bshare\b{_IN}\d", re.I)),
    ("rate", re.compile(rf"attendance rate|translate{_IN}rates?", re.I),
     re.compile(rf"attend\w*{_IN}(?:{_PCT}|{_COUNT_OF})|(?:{_PCT}|{_COUNT_OF}){_IN}attend", re.I)),
    ("rate_if", re.compile(r"\brate if\b", re.I), re.compile(rf"(?:would|if)\b{_IN}{_PCT}", re.I)),
    ("room", re.compile(r"still have room|could still expand|another dollar|where the unused|shortfall", re.I),
     re.compile(r"\$\d+(?:\.\d+)? more\b|\bno (?:spend )?room\b|reaches its cap"
                rf"|(?:room|short|spare|expand){_IN}\$\d|\$\d{_IN}(?:room|short|spare|expand)", re.I)),
    ("percentage_gap", re.compile(r"\bgap\b", re.I), re.compile(rf"\bpoints?\b|{_VS}", re.I)),
]


def detect_asks(question: str) -> set[str]:
    asks: set[str] = set()
    if TEST_DESIGN.search(question):
        asks.add("test_design")
        if TEST_COST.search(question):
            asks.add("test_cost")
        if TEST_TIMING.search(question):
            asks.add("test_timing")
    if TIMESTAMP.search(question):
        asks.add("timestamp")
    if any(ask.search(question) for _, ask, _ in CALCULATIONS):
        asks.add("calculation")
    return asks


def calculation_kinds(question: str) -> list[str]:
    return [name for name, ask, _ in CALCULATIONS if ask.search(question)]


def _derived_text(cells: dict[str, list]) -> str:
    """Text of any structured derived field the row carries."""
    parts = []
    for col in ("decision_metrics_json", "comparisons_json"):
        for obj in cells.get(col, []):
            for k, v in obj.items():
                if k.startswith("derived") or k in ("calculation", "calculations"):
                    parts.append(str(v))
    return " ".join(parts)


def _complete_design(c: dict[str, Any]) -> bool:
    return (isinstance(c.get("arms"), list) and len(c["arms"]) >= 2 and bool(c.get("varied"))
            and bool(c.get("held_fixed")) and bool(str(c.get("decision_rule") or "").strip()))


def check_coverage(question: str, cells: dict[str, list], rationale: str,
                   visible_comparisons: set[str]) -> tuple[set[str], list[tuple[str, str]]]:
    """Return (asks, [(code, detail), ...]) — every entry is a WARN."""
    asks = detect_asks(question)
    if visible_comparisons:
        asks.add("ab_finding")
    comps = cells.get("comparisons_json", [])
    proposed = [c for c in comps if c.get("status") == "proposed"]
    analyzed = {c.get("comparison_id") for c in comps if c.get("status") == "analyzed"}
    warns: list[tuple[str, str]] = []

    missing = sorted(visible_comparisons - analyzed)
    if missing:
        warns.append(("MISSING_AB_FINDING", f"completed comparison(s) visible at the cutoff not analyzed: {', '.join(missing)}"))
    if "test_design" in asks:
        if not proposed:
            warns.append(("MISSING_TEST_DESIGN", "the question asks for a test design; no proposed comparison"))
        elif not any(_complete_design(c) for c in proposed):
            warns.append(("INCOMPLETE_TEST_DESIGN", "proposed test lacks arms, varied, held_fixed or decision_rule"))
    if "test_cost" in asks and not any(
            all(k in c for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget")) for c in proposed):
        warns.append(("MISSING_TEST_COST", "the question prices the test; no estimated cost / available budget / fit"))
    if "test_timing" in asks and not any("fits_deadline" in c for c in proposed):
        warns.append(("MISSING_TEST_TIMING", "the question gives a result date; no fits_deadline"))
    if "timestamp" in asks:
        recs = cells.get("creative_recommendations_json", [])
        refs = " ".join(str(r.get("reference") or "") for r in recs)
        any_detail = TIMESTAMP_OR_DETAIL.search(question) and any(str(r.get("reference") or "").strip() for r in recs)
        if not any_detail and not re.search(r"\b\d{1,2}:\d{2}\b", refs + " " + rationale):
            warns.append(("MISSING_TIMESTAMP", "the question asks for a timestamp; none is cited"))
    if "calculation" in asks:
        text = rationale + " " + _derived_text(cells)
        unanswered = [name for name, ask, answer in CALCULATIONS if ask.search(question) and not answer.search(text)]
        if unanswered:
            warns.append(("MISSING_CALCULATION", f"asked for {', '.join(unanswered)}; not found in rationale or derived fields"))
    return asks, warns
