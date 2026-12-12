"""Constraints stated in the request text, parsed deterministically.

Shared caps: "The shared cap covers ad_135 and ad_136 together. The shared cap
published and effective on 2026-09-29 was $133. The shared cap published and
effective on 2026-10-05 is $110." The value in force is the latest one effective
on or before `as_of`; a value effective later is not usable today. These caps bind
the allocator and are checked by the verifier exactly like database caps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from agent.data import Request

_COVERS = re.compile(r"shared cap covers ((?:ad_\d+)(?:(?:,\s*|,?\s+and\s+)ad_\d+)+) together", re.I)
_VALUE = re.compile(r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)", re.I)


@dataclass(frozen=True)
class SharedCap:
    ad_ids: frozenset[str]
    cap_usd: float
    effective_on: date
    source_id: str          # the request itself is the source of this constraint

    @property
    def label(self) -> str:
        return " and ".join(sorted(self.ad_ids))


def shared_caps(req: Request) -> list[SharedCap]:
    covers = _COVERS.search(req.question)
    if not covers:
        return []
    ad_ids = frozenset(re.findall(r"ad_\d+", covers.group(1)))
    values = [(date.fromisoformat(d), float(v)) for d, v in _VALUE.findall(req.question)]
    in_force = [(d, v) for d, v in values if d <= req.as_of]
    if not in_force:
        return []
    effective_on, cap = max(in_force)
    return [SharedCap(ad_ids, cap, effective_on, req.case_id)]


# --- per-unit value for net_value ------------------------------------------------------

_TERMS = re.compile(r"contribution terms published and effective on (\d{4}-\d{2}-\d{2}) (?:are|were|is|was) ([^.]*(?:\.\d+[^.]*)*)\.", re.I)
_TERM_PAIR = re.compile(r"\$(\d+(?:\.\d+)?)(?: per qualifying \w+)? for (ad_\d+)", re.I)
_LIMIT_VALUE = re.compile(r"Contribution is \$(\d+(?:\.\d+)?) per qualifying", re.I)


def unit_value(ev, ad_id: str, scope_id: str | None) -> tuple[float | None, str | None]:
    """Value of one qualifying outcome for net_value, and where it comes from.

    1. the request's outcome_value_usd column;
    2. dated per-ad contribution terms stated in the request (latest effective by as_of);
    3. signed ad-limit terms for this scope and ad ("Contribution is $X per qualifying order").
    None when no source applies: the metric is then unavailable and the ad is not funded.
    """
    req = ev.request
    if req.outcome_value_usd is not None:
        return req.outcome_value_usd, req.case_id
    best: tuple[date, float] | None = None
    for when, body in _TERMS.findall(req.question):
        when_d = date.fromisoformat(when)
        if when_d > req.as_of:
            continue
        for amount, ad in _TERM_PAIR.findall(body):
            if ad == ad_id and (best is None or when_d > best[0]):
                best = (when_d, float(amount))
    if best:
        return best[1], req.case_id
    limits = [l for l in ev.active_limits if l.ad_id == ad_id and (scope_id is None or l.scope_id == scope_id)]
    for lim in sorted(limits, key=lambda l: (l.effective_on, l.limit_id), reverse=True):
        m = _LIMIT_VALUE.search(lim.reason)
        if m:
            return float(m.group(1)), lim.limit_id
    return None, None


# --- minimum evidence and exclusive options ------------------------------------------------

_MIN_EVIDENCE = re.compile(r"Require at least (\d+) confirmed outcomes before funding", re.I)
_BLOCK = re.compile(r"No partial blocks|at most one complete block", re.I)
_RESERVATION = re.compile(r"full-budget alternatives|Use at most one and leave the budget", re.I)


def min_evidence(req: Request) -> int | None:
    """'Require at least N confirmed outcomes before funding an unproven option.'"""
    m = _MIN_EVIDENCE.search(req.question)
    return int(m.group(1)) if m else None


def exclusive_options_mode(req: Request) -> str | None:
    """'block': book at most one whole signed block; 'reservation': at most one full-budget reservation."""
    if _BLOCK.search(req.question):
        return "block"
    if _RESERVATION.search(req.question):
        return "reservation"
    return None


# --- worst-case bounds on an unresolved review cohort ----------------------------------------

_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def worst_case_terms(req: Request) -> dict | None:
    """'a fixed 100-checkout cohort: 98 have been adjudicated and two are unresolved ... each unresolved
    checkout can add at most one misroute ... records 0 misroutes among the 98 adjudicated'."""
    q = req.question
    cohort = re.search(r"fixed (\d+)-[\w-]+ cohort", q)
    unresolved = re.search(r"(\d+|" + "|".join(_WORDNUM) + r") (?:are|is) unresolved", q, re.I)
    known = re.search(r"records (\d+) [\w-]+ among the (\d+) adjudicated", q)
    per_item = re.search(r"can add at most (\d+|one)", q, re.I)
    if not (cohort and unresolved and known and re.search(r"worst-case", q, re.I)):
        return None
    word = unresolved.group(1).lower()
    return {"cohort": int(cohort.group(1)), "unresolved": _WORDNUM.get(word) or int(word),
            "known_adverse": int(known.group(1)), "adjudicated": int(known.group(2)),
            "max_per_unresolved": 1 if not per_item or per_item.group(1) == "one" else int(per_item.group(1))}
