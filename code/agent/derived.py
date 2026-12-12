"""Closed calculator for figures a request asks for. Deterministic; the LLM may only quote the results.

Each operation is triggered by the request's wording and computed from verified pair metrics:

  outcomes_per_100_usd            outcomes / spend × 100                  "claims per $100 of spend"
  limit_cushion_pp                limit − rate (≤ limits) or rate − limit "percentage-point cushion / gap"
                                  (≥ floors); negative means the limit is breached
  rate_after_one_more_adverse_pct one more failure (≤) or one fewer       "one additional return",
                                  success (≥) on the same denominator     "if one verified project failed"
  max_tolerable_count             most adverse events the reviewed cohort  "largest number ... could tolerate"
                                  could hold and still meet the limit
  net_value_per_dollar            net value / spend                       "net contribution per dollar"
  net_impact_one_reversal_usd     −(unit value − incentive)               "if one credited order were reversed"
  outcome_share                   outcomes of a funnel event              "share of ... order starts"
  complement_counts               reviewed − adverse, of reviewed          "attendance rates" (vs no-shows)
  room_usd                        cap room left, ignoring the budget      "if finance released another dollar"
  combined_*                      pooled over the funded pairs             "combined ... count"
  (proposal) spare/shortfall      test cost vs the budget left             "room above / shortfall against"
"""
from __future__ import annotations

import math
import re
from typing import Any

from agent.allocator import AllocationResult, _ad_limit_usd
from agent.constraints import SharedCap, unit_value, worst_case_terms
from agent.metrics import PairMetrics
from agent.tools import CaseEvidence

_TRIGGERS = {
    "per_100": re.compile(r"per \$100", re.I),
    "cushion": re.compile(r"percentage[- ]point|cushion", re.I),
    "stress": re.compile(r"stress-test|one additional|a second \w+ (?:inside|in)|one of the currently|failed review"
                         r"|one more (?:return|failure|error|substitution|no-show)", re.I),
    "max_tolerable": re.compile(r"\btolerate\b", re.I),
    "per_dollar": re.compile(r"per dollar", re.I),
    "reversal": re.compile(r"were reversed|is reversed|reversal", re.I),
    "share": re.compile(r"\bshare of\b", re.I),
    "complement": re.compile(r"attendance rate|translate[^.]*into [\w\s-]*rates?", re.I),
    "room": re.compile(r"still have room|could still expand|another dollar|where the unused|new money", re.I),
    "combined": re.compile(r"\bcombined\b", re.I),
    "leader": re.compile(r"largest number|volume leader|most (?:confirmed|eligible|installs)|install leaders?", re.I),
}


def asked(question: str) -> set[str]:
    return {name for name, pat in _TRIGGERS.items() if pat.search(question)}


def _r(x: float) -> float:
    return round(x + 0.0, 2)


def _adverse_sign(operator: str) -> int:
    """+1 when more numerator events hurt (≤, < limits), −1 when fewer hurt (≥, > floors)."""
    return 1 if operator in ("<=", "<") else -1


def cushion_pp(value: float, operator: str, limit: float) -> float:
    return _r(limit - value) if _adverse_sign(operator) > 0 else _r(value - limit)


def max_tolerable(den: int, operator: str, limit: float) -> int | None:
    """Most adverse events in `den` that still satisfy a ≤ / < limit (None for floors)."""
    if operator == "<=":
        return math.floor(limit * den / 100 + 1e-9)
    if operator == "<":
        return math.ceil(limit * den / 100 - 1e-9) - 1
    return None


def _leader(ev: CaseEvidence, pairs: list[PairMetrics]) -> PairMetrics | None:
    """The volume leader the request refers to, within the market named in that sentence."""
    sentence = next((s for s in re.split(r"(?<=[.?!])\s+", ev.request.question) if _TRIGGERS["leader"].search(s)), "")
    regions = {s.region for s in ev.scopes if s.region and s.region.lower() in sentence.lower()}
    eligible = {s.scope_id for s in ev.scopes if s.eligible}
    pool = [p for p in pairs if p.scope_id in eligible and p.qualifying_outcomes is not None
            and (not regions or (ev.scope(p.scope_id) and ev.scope(p.scope_id).region in regions))]
    return max(pool, key=lambda p: (p.qualifying_outcomes, -p.spend_usd, p.ad_id), default=None)


def _funnel_match(ev: CaseEvidence, p: PairMetrics) -> tuple[str, int] | None:
    words = set(re.findall(r"[a-z]+", ev.request.question.lower()))
    counts: dict[str, int] = {}
    for d in p.delivery_ids:
        for o in ev.funnel_for(d):
            if o.count is not None:
                counts[o.event] = counts.get(o.event, 0) + o.count
    scored = [(len(set(e.split("_")) & words), e) for e in counts]
    scored = [x for x in scored if x[0] > 0]
    if not scored:
        return None
    _, event = max(scored)
    return event, counts[event]


def _room(ev: CaseEvidence, p: PairMetrics, result: AllocationResult, caps: list[SharedCap]) -> float | None:
    placed_scope = sum(a.amount_usd for a in result.allocations if a.scope_id == p.scope_id)
    placed_pair = sum(a.amount_usd for a in result.allocations if (a.ad_id, a.scope_id) == (p.ad_id, p.scope_id))
    scope = ev.scope(p.scope_id)
    bounds = [_ad_limit_usd(ev, p)[0] - placed_pair]
    if scope and scope.max_spend_usd is not None:
        bounds.append(scope.max_spend_usd - placed_scope)
    for c in caps:
        if p.ad_id in c.ad_ids:
            bounds.append(c.cap_usd - sum(a.amount_usd for a in result.allocations if a.ad_id in c.ad_ids))
    room = min(bounds)
    return None if math.isinf(room) else max(0, math.floor(room + 1e-9))


def compute_derived(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult,
                    caps: list[SharedCap] = ()) -> dict[tuple[str, str], dict[str, Any]]:
    """{(ad, scope): {figure: value}} for the figures the request asks for."""
    req = ev.request
    asks = asked(req.question)
    if not asks and not worst_case_terms(req):
        return {}
    by_key = {(p.ad_id, p.scope_id): p for p in pairs}
    funded = [by_key[(a.ad_id, a.scope_id)] for a in result.allocations if (a.ad_id, a.scope_id) in by_key]
    out: dict[tuple[str, str], dict[str, Any]] = {}

    def put(p: PairMetrics, name: str, value: Any) -> None:
        if value is not None:
            out.setdefault((p.ad_id, p.scope_id), {})[name] = value

    targets = list(funded)
    leader = _leader(ev, pairs) if "leader" in asks else None
    if leader is not None:
        put(leader, "volume_leader", True)
        if leader not in targets:
            targets.append(leader)

    op, limit = req.secondary_operator, req.secondary_limit_pct
    for p in targets:
        s = p.secondary
        if "per_100" in asks and p.qualifying_outcomes is not None and p.spend_usd:
            put(p, "outcomes_per_100_usd", _r(p.qualifying_outcomes / p.spend_usd * 100))
        if ("cushion" in asks or p is leader) and s.value is not None:
            put(p, "limit_cushion_pp", cushion_pp(s.value, op, limit))
        if "stress" in asks and s.numerator is not None and s.denominator:
            worse = s.numerator + _adverse_sign(op)
            put(p, "rate_after_one_more_adverse_pct", _r(max(worse, 0) / s.denominator * 100))
        if "max_tolerable" in asks and p is leader and s.denominator:
            put(p, "max_tolerable_count", max_tolerable(s.denominator, op, limit))
            put(p, "reviewed", s.denominator)
        if "per_dollar" in asks and req.objective == "net_value" and p.primary.value is not None and p.spend_usd:
            put(p, "net_value_per_dollar", _r(p.primary.value / p.spend_usd))
        if "reversal" in asks:
            per_unit, _ = unit_value(ev, p.ad_id, p.scope_id)
            if per_unit is not None:
                put(p, "net_impact_one_reversal_usd", _r(-(per_unit - (req.incentive_cost_usd or 0.0))))
        if "share" in asks and p.qualifying_outcomes is not None:
            match = _funnel_match(ev, p)
            if match and match[1]:
                event, total = match
                put(p, "outcome_share", {"outcomes": p.qualifying_outcomes, "of": total,
                                         "event": event, "pct": _r(p.qualifying_outcomes / total * 100)})
        if "complement" in asks and s.numerator is not None and s.denominator:
            kept = s.denominator - s.numerator
            put(p, "complement_counts", {"count": kept, "of": s.denominator, "pct": _r(kept / s.denominator * 100)})
        if "room" in asks and p in funded:
            put(p, "room_usd", _room(ev, p, result, list(caps)))

    terms = worst_case_terms(req)
    if terms:
        for p in pairs:
            if p.secondary.status == "projected" and p.secondary.denominator == terms["cohort"]:
                cap = max_tolerable(terms["cohort"], op, limit)
                put(p, "best_case_rate_pct", _r(terms["known_adverse"] / terms["cohort"] * 100))
                put(p, "worst_case_rate_pct", p.secondary.value)
                if cap is not None:
                    put(p, "max_additional_adverse", max(0, cap - terms["known_adverse"]))

    if "combined" in asks and funded:
        outcomes = [p.qualifying_outcomes for p in funded]
        nums = [p.secondary.numerator for p in funded]
        dens = [p.secondary.denominator for p in funded]
        combined: dict[str, Any] = {}
        if all(o is not None for o in outcomes):
            combined["combined_outcomes"] = sum(outcomes)
        if all(n is not None for n in nums) and all(dens) and sum(dens):
            combined.update({"combined_adverse": sum(nums), "combined_reviewed": sum(dens),
                             "combined_rate_pct": _r(sum(nums) / sum(dens) * 100)})
        for p in funded:
            for k, v in combined.items():
                put(p, k, v)
    return out


def budget_figures(proposal: dict[str, Any]) -> dict[str, Any]:
    """Spare money or shortfall for a priced test, and what each arm could afford."""
    if "estimated_cost_usd" not in proposal:
        return {}
    est, avail = float(proposal["estimated_cost_usd"]), float(proposal["available_for_test_usd"])
    figures: dict[str, Any] = {"affordable_per_arm_usd": max(0, math.floor(avail / 2 + 1e-9))}
    if avail >= est:
        figures["spare_usd"] = _r(avail - est) if (avail - est) % 1 else int(avail - est)
    else:
        figures["shortfall_usd"] = _r(est - avail) if (est - avail) % 1 else int(est - avail)
    return figures
