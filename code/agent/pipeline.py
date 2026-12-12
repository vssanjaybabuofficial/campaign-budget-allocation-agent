"""Per-case pipeline: evidence → metrics → allocation → plan. (T2: no LLM, templated prose.)"""
from __future__ import annotations

from agent.allocator import AllocationResult, allocate
from agent.comparisons import analyze_comparisons, propose_test
from agent.data import Dataset, Request
from agent.intent import build_intent
from agent.llm import LLMClient
from agent.metrics import PairMetrics, compute_pair_metrics
from agent.schema import (
    AllocationOut, CasePlan, DecisionMetricOut, EvidenceRef, PrimaryOut, SecondaryOut,
)
from agent.tools import CaseEvidence, gather_evidence


def _money(x: float) -> str:
    return f"${x:,.0f}" if float(x).is_integer() else f"${x:,.2f}"


def _scope_label(ev: CaseEvidence, scope_id: str) -> str:
    s = ev.scope(scope_id)
    return f"{s.region or s.country} ({scope_id})" if s else scope_id


def _metric_out(p: PairMetrics) -> DecisionMetricOut:
    pm, sm = p.primary, p.secondary
    return DecisionMetricOut(
        ad_variant_id=p.ad_id, scope_id=p.scope_id,
        primary=PrimaryOut(pm.name, pm.value, pm.unit, pm.status),
        secondary=SecondaryOut(sm.name, sm.value, sm.unit, sm.status, sm.operator, sm.limit, sm.meets_limit),
        spend_usd=p.spend_usd, qualifying_outcomes=p.qualifying_outcomes,
    )


def _evidence_refs(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult,
                   comparisons: list[dict] = ()) -> list[EvidenceRef]:
    req = ev.request
    refs = [EvidenceRef(req.case_id, f"${req.budget_usd:g} budget; {req.secondary_metric} "
                                     f"{req.secondary_operator} {req.secondary_limit_pct:g}%")]
    seen = {req.case_id}

    def add(sid: str, detail: str) -> None:
        if sid not in seen:
            seen.add(sid)
            refs.append(EvidenceRef(sid, detail))

    for p in pairs:
        where = f"{p.ad_id} in {_scope_label(ev, p.scope_id)}"
        for sid in p.primary.sources:
            snap = next(o for o in ev.outcomes if o.report_id == sid)
            add(sid, f"{where}: {snap.count if snap.count is not None else 'pending'} {snap.event}"
                     + (f" (settles {snap.settles_on})" if snap.settles_on and snap.count is None else ""))
        for sid in p.secondary.sources:
            snap = next(s for s in ev.secondary if s.report_id == sid)
            if snap.numerator is None:
                add(sid, f"{where}: {snap.metric} pending until {snap.settles_on}")
            else:
                add(sid, f"{where}: {snap.metric} {snap.numerator} of {snap.denominator}")
    for a in result.allocations:
        scope = ev.scope(a.scope_id)
        if scope and scope.max_spend_usd is not None:
            add(a.scope_id, f"{_scope_label(ev, a.scope_id)} allocation limit is {_money(scope.max_spend_usd)}")
        lim = ev.limit_for(a.scope_id, a.ad_id)
        if lim:
            add(lim.limit_id, f"{a.ad_id} in {_scope_label(ev, a.scope_id)} capped at "
                              f"{_money(lim.max_spend_usd) if lim.max_spend_usd is not None else f'{lim.remaining_capacity} units'}")
    for c in comparisons:
        if c["status"] == "analyzed":
            add(c["comparison_id"], f"completed comparison of {' vs '.join(c['arms'])}; varied: {'; '.join(c['varied'])}")
            for arm in c["arm_results"]:
                for d in arm["delivery_ids"]:
                    for snap in [ev.primary_for(d), ev.secondary_for(d)]:
                        if snap is None:
                            continue
                        value = getattr(snap, "count", None) if hasattr(snap, "count") else (
                            f"{snap.numerator} of {snap.denominator}" if snap.numerator is not None else "pending")
                        add(snap.report_id, f"{arm['arm_id']} of {c['comparison_id']} ({d}): {value}")
        elif c.get("terms_source_id"):
            add(c["terms_source_id"], f"signed test terms: {c.get('cost_basis', '')}".strip())
    return refs


def _template_rationale(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult) -> str:
    req = ev.request
    by_key = {(p.ad_id, p.scope_id): p for p in pairs}
    parts = []
    for a in result.allocations:
        p = by_key[(a.ad_id, a.scope_id)]
        parts.append(f"{_money(a.amount_usd)} to {a.ad_id} in {_scope_label(ev, a.scope_id)} "
                     f"({p.primary.name} {p.primary.value:g} {p.primary.unit}, {p.secondary.name} "
                     f"{p.secondary.value:g}%; capped by {a.binding.replace('_', ' ')})")
    text = ("Fund " + "; ".join(parts) + ".") if parts else "No placement qualifies for funding today."
    skipped = [f"{s.ad_id} in {_scope_label(ev, s.scope_id)} ({s.reason.replace('_', ' ')})" for s in result.skipped]
    if skipped:
        text += " Not funded: " + "; ".join(skipped) + "."
    text += (f" Every funded placement meets {req.secondary_metric} {req.secondary_operator} "
             f"{req.secondary_limit_pct:g}%. {_money(result.unallocated_usd)} stays unallocated "
             f"because no other eligible placement is supported by evidence at {req.as_of}.")
    return text


def plan_case(ds: Dataset, req: Request, *, client: LLMClient | None = None) -> CasePlan:
    """Evidence → intent → metrics → allocation (guardrail) → comparisons → plan.

    The LLM (if any) only shapes the intent; the allocation is computed afterwards
    by deterministic code and the intent can only remove scopes, never add them.
    """
    calls_before = len(client.calls) if client else 0
    ev = gather_evidence(ds, req)
    intent = build_intent(ev, client)
    pairs = compute_pair_metrics(ev)
    result = allocate(ev, pairs, intent.excluded_scope_ids)
    eligible = {s.scope_id for s in ev.scopes if s.eligible}
    reported = [p for p in pairs if p.scope_id in eligible]   # gold reports eligible scopes only
    comparisons = analyze_comparisons(ev)
    if "test_design" in intent.asks:
        proposal = propose_test(ev, pairs, result, intent.test_element, intent.test_change)
        if proposal:
            comparisons.append(proposal)
    return CasePlan(
        case_id=req.case_id,
        allocations=[AllocationOut(a.ad_id, a.scope_id, a.amount_usd) for a in result.allocations],
        unallocated_budget_usd=result.unallocated_usd,
        decision_metrics=[_metric_out(p) for p in reported],
        creative_recommendations=[],
        comparisons=comparisons,
        evidence_refs=_evidence_refs(ev, reported, result, comparisons),
        rationale=_template_rationale(ev, pairs, result),
        meta={"intent": intent.to_dict(), "tool_calls": ev.tool_calls,
              "llm_calls": client.records_since(calls_before) if client else []},
    )
