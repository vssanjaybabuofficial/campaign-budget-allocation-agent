"""Hard-constraint verifier. Recomputes from evidence; never trusts the plan's own numbers.

A plan that returns any violation must not be written. Codes:
OVER_BUDGET, UNALLOCATED_MISMATCH, NON_INTEGER_ALLOCATION, NEGATIVE_ALLOCATION,
SCOPE_NOT_IN_CASE, SCOPE_INELIGIBLE, SCOPE_EXCLUDED, OVER_SCOPE_CAP, OVER_AD_LIMIT, OVER_SHARED_CAP,
PRIMARY_NOT_CONFIRMED, SECONDARY_NOT_MET, UNKNOWN_SOURCE, METRIC_MISMATCH, UNGROUNDED_NUMBER, RATIONALE_CONTRADICTS_PLAN.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from agent.allocator import _ad_limit_usd, candidate_reason
from agent.constraints import exclusive_options_mode, min_evidence, shared_caps
from agent.metrics import compute_pair_metrics
from agent.schema import CasePlan, to_row
from agent.writer import consistency_problems, ungrounded_numbers
from agent.tools import CaseEvidence

EPS = 1e-6
TOL = 0.01

_REASON_CODE = {
    "scope_not_in_case": "SCOPE_NOT_IN_CASE",
    "scope_ineligible": "SCOPE_INELIGIBLE",
    "scope_excluded": "SCOPE_EXCLUDED",
}


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


def visible_source_ids(ev: CaseEvidence) -> set[str]:
    """Every id the plan may cite: things retrieved at or before the cutoff."""
    return {
        ev.request.case_id, ev.request.campaign_id,
        *(s.scope_id for s in [*ev.scopes, *ev.peer_scopes]),
        *ev.deliveries, *ev.ads,
        *(o.report_id for o in ev.outcomes), *(s.report_id for s in ev.secondary),
        *(a.comparison_id for a in ev.ab_arms), *(a.arm_id for a in ev.ab_arms),
        *(l.limit_id for l in [*ev.active_limits, *ev.upcoming_limits]),
        *(g.segment_report_id for g in ev.segments),
    }


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= TOL


def verify_plan(ev: CaseEvidence, plan: CasePlan, excluded_scope_ids: Iterable[str] = ()) -> list[Violation]:
    excluded = set(excluded_scope_ids)
    out: list[Violation] = []
    budget = ev.request.budget_usd
    pairs = {(p.ad_id, p.scope_id): p for p in compute_pair_metrics(ev)}
    scopes = {s.scope_id: s for s in ev.scopes}

    # -- money --
    total = sum(a.allocation_usd for a in plan.allocations)
    if total > budget + EPS:
        out.append(Violation("OVER_BUDGET", f"allocations {total} exceed budget {budget}"))
    if abs((budget - total) - plan.unallocated_budget_usd) > 0.005:
        out.append(Violation("UNALLOCATED_MISMATCH",
                             f"unallocated {plan.unallocated_budget_usd} != budget {budget} - allocated {total}"))

    per_scope: dict[str, float] = defaultdict(float)
    per_pair: dict[tuple[str, str], float] = defaultdict(float)
    for a in plan.allocations:
        key = (a.ad_variant_id, a.scope_id)
        if not float(a.allocation_usd).is_integer():
            out.append(Violation("NON_INTEGER_ALLOCATION", f"{key}: {a.allocation_usd}"))
        if a.allocation_usd < 0:
            out.append(Violation("NEGATIVE_ALLOCATION", f"{key}: {a.allocation_usd}"))
        per_scope[a.scope_id] += a.allocation_usd
        per_pair[key] += a.allocation_usd

    # -- eligibility and the secondary limit, per funded pair --
    for (ad_id, scope_id), amount in per_pair.items():
        if scope_id not in scopes:
            out.append(Violation("SCOPE_NOT_IN_CASE", f"{scope_id} is not a scope of {ev.request.case_id}"))
            continue
        pair = pairs.get((ad_id, scope_id))
        if pair is None:
            out.append(Violation("PRIMARY_NOT_CONFIRMED", f"{ad_id}/{scope_id} has no visible delivery"))
            continue
        reason = candidate_reason(ev, pair, excluded)
        if reason in _REASON_CODE:
            out.append(Violation(_REASON_CODE[reason], f"{ad_id}/{scope_id}: {reason}"))
        elif reason and reason.startswith("primary_"):
            out.append(Violation("PRIMARY_NOT_CONFIRMED", f"{ad_id}/{scope_id}: {reason}"))
        elif reason:
            out.append(Violation("SECONDARY_NOT_MET", f"{ad_id}/{scope_id}: {reason}"))
        limit_usd, _ = _ad_limit_usd(ev, pair)
        if amount > limit_usd + EPS:
            out.append(Violation("OVER_AD_LIMIT", f"{ad_id}/{scope_id}: {amount} > {limit_usd:.2f}"))

    for scope_id, amount in per_scope.items():
        cap = scopes[scope_id].max_spend_usd if scope_id in scopes else None
        if cap is not None and amount > cap + EPS:
            out.append(Violation("OVER_SCOPE_CAP", f"{scope_id}: {amount} > {cap}"))

    # -- exclusive options: at most one, booked whole at its signed price --
    if exclusive_options_mode(ev.request):
        if len(plan.allocations) > 1:
            out.append(Violation("EXCLUSIVE_OPTION_RULE", f"{len(plan.allocations)} options booked; at most one is allowed"))
        for a in plan.allocations:
            lim = ev.limit_for(a.scope_id, a.ad_variant_id)
            if lim is None or lim.max_spend_usd is None or abs(a.allocation_usd - lim.max_spend_usd) > EPS:
                out.append(Violation("EXCLUSIVE_OPTION_RULE",
                                     f"{a.ad_variant_id}/{a.scope_id}: {a.allocation_usd} is not its whole signed price"))
    need = min_evidence(ev.request)
    if need is not None:
        for a in plan.allocations:
            pair = pairs.get((a.ad_variant_id, a.scope_id))
            if pair is not None and (pair.qualifying_outcomes or 0) < need:
                out.append(Violation("BELOW_MIN_EVIDENCE", f"{a.ad_variant_id}/{a.scope_id}: "
                                                           f"{pair.qualifying_outcomes} < {need} confirmed outcomes"))

    # -- caps stated in the request text bind exactly like database caps --
    for cap in shared_caps(ev.request):
        covered = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in cap.ad_ids)
        if covered > cap.cap_usd + EPS:
            out.append(Violation("OVER_SHARED_CAP", f"{cap.label}: {covered} > shared cap {cap.cap_usd:g} "
                                                    f"(effective {cap.effective_on})"))

    # -- citations must be visible at the cutoff --
    visible = visible_source_ids(ev)
    cited = {e.source_id for e in plan.evidence_refs}
    cited |= {r["source_id"] for r in plan.creative_recommendations if r.get("source_id")}
    for sid in sorted(cited - visible):
        out.append(Violation("UNKNOWN_SOURCE", f"{sid} is not in the evidence visible at {ev.request.as_of}"))

    # -- every number in the prose must be one the plan already verified --
    bad = ungrounded_numbers(plan.rationale, to_row(plan), ev.request)
    if bad:
        out.append(Violation("UNGROUNDED_NUMBER", f"rationale uses {sorted(bad)}, not in the verified plan or request"))

    # -- the prose must agree with the plan it explains --
    regions = {s.scope_id: s.region or s.country for s in [*ev.scopes, *ev.peer_scopes]}
    for problem in consistency_problems(plan.rationale, to_row(plan), regions):
        out.append(Violation("RATIONALE_CONTRADICTS_PLAN", problem))

    # -- reported metrics must match a recompute --
    for m in plan.decision_metrics:
        pair = pairs.get((m.ad_variant_id, m.scope_id))
        if pair is None:
            out.append(Violation("METRIC_MISMATCH", f"{m.ad_variant_id}/{m.scope_id} has no recomputable metrics"))
            continue
        exp_p, exp_s = pair.primary, pair.secondary
        same = (_close(m.primary.value, exp_p.value) and m.primary.status == exp_p.status
                and _close(m.secondary.value, exp_s.value) and m.secondary.status == exp_s.status
                and m.secondary.meets_limit is exp_s.meets_limit)
        if not same:
            out.append(Violation("METRIC_MISMATCH", f"{m.ad_variant_id}/{m.scope_id} disagrees with recompute"))
    return out
