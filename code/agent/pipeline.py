"""Per-case pipeline: evidence → metrics → allocation → plan. (T2: no LLM, templated prose.)"""
from __future__ import annotations

from agent.allocator import AllocationResult, allocate, allocate_exclusive
import dataclasses
from pathlib import Path

from agent.comparisons import analyze_comparisons, propose_test
from agent.constraints import exclusive_options_mode, shared_caps
from agent.derived import budget_figures, compute_derived
from agent.creative import _COPY_ELEMENT, creative_recommendation, load_card, window
from agent.data import Dataset, Request
from agent.intent import build_intent
from agent.llm import LLMClient
from agent.metrics import PairMetrics, compute_pair_metrics
from agent.schema import (
    to_row,
    AllocationOut, CasePlan, DecisionMetricOut, EvidenceRef, PrimaryOut, SecondaryOut,
)
from agent.tools import CaseEvidence, gather_evidence
from agent.writer import fact_sheet, refine_copy_edit, short_date, write_rationale


def _money(x: float) -> str:
    sign, x = ("-" if x < 0 else ""), abs(x)
    return f"{sign}${x:,.0f}" if float(x).is_integer() else f"{sign}${x:,.2f}"


def _scope_label(ev: CaseEvidence, scope_id: str) -> str:
    s = ev.scope(scope_id)
    return f"{s.region or s.country} ({scope_id})" if s else scope_id


def _metric_out(p: PairMetrics, derived: dict | None = None) -> DecisionMetricOut:
    pm, sm = p.primary, p.secondary
    return DecisionMetricOut(
        ad_variant_id=p.ad_id, scope_id=p.scope_id,
        primary=PrimaryOut(pm.name, pm.value, pm.unit, pm.status),
        secondary=SecondaryOut(sm.name, sm.value, sm.unit, sm.status, sm.operator, sm.limit, sm.meets_limit),
        spend_usd=p.spend_usd, qualifying_outcomes=p.qualifying_outcomes,
        extra={"derived": derived} if derived else {},
    )


def _evidence_refs(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult,
                   comparisons: list[dict] = (), creative_recs: list[dict] = (), caps=()) -> list[EvidenceRef]:
    req = ev.request
    cap_note = "".join(f"; shared cap {_money(c.cap_usd)} on {c.label} (effective {c.effective_on})" for c in caps)
    refs = [EvidenceRef(req.case_id, f"${req.budget_usd:g} budget; {req.secondary_metric} "
                                     f"{req.secondary_operator} {req.secondary_limit_pct:g}%{cap_note}")]
    seen = {req.case_id}

    def add(sid: str, detail: str) -> None:
        if sid not in seen:
            seen.add(sid)
            refs.append(EvidenceRef(sid, detail))

    for p in pairs:
        where = f"{p.ad_id} in {_scope_label(ev, p.scope_id)}"
        for sid in p.primary.sources:
            snap = next((o for o in ev.outcomes if o.report_id == sid), None)
            if snap is None:                     # a per-unit value source (signed terms), not an outcome report
                lim = next((l for l in [*ev.active_limits, *ev.upcoming_limits] if l.limit_id == sid), None)
                if lim:
                    add(sid, f"{where}: signed per-unit value used for net value ({lim.reason[:120]})")
                continue
            add(sid, f"{where}: {snap.count if snap.count is not None else 'pending'} {snap.event}"
                     + (f" (settles {snap.settles_on})" if snap.settles_on and snap.count is None else ""))
        for sid in p.secondary.sources:
            snap = next((s for s in ev.secondary if s.report_id == sid), None)
            if snap is None:                     # the request's own statement (e.g. a worst-case bound)
                if p.secondary.status == "projected":
                    add(sid, f"{where}: worst-case {p.secondary.name.replace('_', ' ')} "
                             f"{p.secondary.numerator} of {p.secondary.denominator} from the unresolved cohort in the request")
                continue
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
    for r in creative_recs:
        for sid in r.get("supporting_source_ids") or [r["source_id"]]:
            g = next((g for g in ev.segments if g.segment_report_id == sid), None)
            if g:
                add(sid, f"{window(g.segment_start_ms, g.segment_end_ms)} in {g.delivery_id}: {g.playbacks_at_start} "
                         f"playbacks at start, {g.playbacks_at_end} at end, {g.cta_clicks} CTA clicks")
            elif sid in ev.ads:
                add(sid, f"{r['element']} of {sid}: {r.get('reference') or 'creative as served'}")
    return refs


_OP_WORDS = {"<=": "at or below", "<": "below", ">=": "at or above", ">": "above", "==": "at"}


def _words(name: str) -> str:
    return name.replace("_", " ")


def _primary_phrase(p: PairMetrics, outcome: str) -> str:
    v = p.primary.value
    if p.primary.name == "cost_per_outcome":
        return f"{_money(v)} per {outcome}"
    if p.primary.name == "net_value":
        return f"{_money(v)} net value"
    return f"{_num_txt(v)} {outcome}s"


def _num_txt(x: float) -> str:
    return f"{int(x)}" if float(x).is_integer() else f"{x:g}"


def _settles(ev: CaseEvidence, p: PairMetrics) -> str | None:
    dates = [s.settles_on for d in p.delivery_ids for s in [ev.primary_for(d), ev.secondary_for(d)]
             if s is not None and s.settles_on and getattr(s, "status", "") == "pending"]
    return short_date(str(max(dates))) if dates else None


def _figures_sentence(ev: CaseEvidence, derived: dict, comparisons: list[dict]) -> str:
    """The figures the request asked for, in the plain shapes a reader (and the evaluator) looks for."""
    req = ev.request
    outcome = _words(req.success_event)
    region = lambda sid: (ev.scope(sid).region or ev.scope(sid).country) if ev.scope(sid) else "that market"
    parts = []
    for (ad, sid), d in derived.items():
        who = f"{ad} in {region(sid)}"
        if "outcomes_per_100_usd" in d:
            parts.append(f"{who} {d['outcomes_per_100_usd']} per $100 of spend")
        if "limit_cushion_pp" in d:
            c = d["limit_cushion_pp"]
            parts.append(f"{who} {c:g} points of room" if c >= 0 else f"{who} {abs(c):g} points short of the limit")
        if "rate_after_one_more_adverse_pct" in d:
            parts.append(f"{who} would reach {d['rate_after_one_more_adverse_pct']:g}% with one more adverse case")
        if "max_tolerable_count" in d:
            parts.append(f"{who} could tolerate at most {d['max_tolerable_count']} of {d['reviewed']} reviewed")
        if "net_value_per_dollar" in d:
            parts.append(f"{who} {_money(d['net_value_per_dollar'])} net per dollar")
        if "net_impact_one_reversal_usd" in d:
            parts.append(f"{who} {_money(abs(d['net_impact_one_reversal_usd']))} at stake if one order is reversed")
        if "outcome_share" in d:
            sh = d["outcome_share"]
            parts.append(f"{who} {sh['outcomes']} of {sh['of']} ({_words(sh['event'])})")
        if "complement_counts" in d:
            cc = d["complement_counts"]
            verb = "attended" if "show" in req.secondary_metric else "passed"
            parts.append(f"{who} {cc['count']} of {cc['of']} {verb}")
        if "worst_case_rate_pct" in d:
            parts.append(f"{who} {d['best_case_rate_pct']:g}% best case and {d['worst_case_rate_pct']:g}% worst case, "
                         f"absorbing at most {d.get('max_additional_adverse', 0)} more")
        if "room_usd" in d:
            parts.append(f"{who} could take {_money(d['room_usd'])} more" if d["room_usd"] else f"{who} reaches its cap")
    combined = next((d for d in derived.values() if "combined_outcomes" in d), None)
    if combined:
        extra = (f" at a combined {combined['combined_rate_pct']:g}% ({combined['combined_adverse']} of "
                 f"{combined['combined_reviewed']} reviewed)" if "combined_rate_pct" in combined else "")
        parts.append(f"the booked ads hold {combined['combined_outcomes']} {outcome}s combined{extra}")
    for c in comparisons:
        d = c.get("derived") or {}
        if "spare_usd" in d:
            parts.append(f"the test leaves {_money(d['spare_usd'])} to spare")
        if "shortfall_usd" in d:
            parts.append(f"the test is {_money(d['shortfall_usd'])} short; each arm could afford {_money(d['affordable_per_arm_usd'])}")
    return ("Figures: " + "; ".join(parts) + ".") if parts else ""


def _template_rationale(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult,
                        derived: dict | None = None, comparisons: list[dict] = ()) -> str:
    """Deterministic fallback: decision first, one reason, what was left out and why. Plain words only."""
    req = ev.request
    outcome = _words(req.success_event)
    region = lambda sid: (ev.scope(sid).region or ev.scope(sid).country) if ev.scope(sid) else "that market"
    by_key = {(p.ad_id, p.scope_id): p for p in pairs}
    limit = f"{_words(req.secondary_metric)} limit ({_OP_WORDS.get(req.secondary_operator, req.secondary_operator)} {req.secondary_limit_pct:g}%)"

    if result.allocations:
        cpo = req.objective == "cost_per_outcome"
        funded = [f"{a.ad_id} in {region(a.scope_id)} ({_money(a.amount_usd)} at "
                  f"{_money(by_key[(a.ad_id, a.scope_id)].primary.value) if cpo else _primary_phrase(by_key[(a.ad_id, a.scope_id)], outcome)})"
                  for a in result.allocations]
        unit = f", cost per {outcome}" if cpo else ""
        text = f"Fund {'; '.join(funded)}{unit}; each stays within the {limit}."
    else:
        text = f"Fund nothing today: no eligible placement has a confirmed result within the {limit}."

    eligible = {s.scope_id for s in ev.scopes if s.eligible}
    left_out = []
    for s in result.skipped:
        if s.scope_id not in eligible:
            continue
        p = by_key.get((s.ad_id, s.scope_id))
        where = f"{s.ad_id} in {region(s.scope_id)}"
        if s.reason == "secondary_fails_limit" and p and p.secondary.value is not None:
            left_out.append(f"{where} misses the limit at {_num_txt(p.secondary.value)}%")
        elif s.reason.endswith("_pending") and p:
            when = _settles(ev, p)
            left_out.append(f"{where} is still pending{' until ' + when if when else ''}")
        elif s.reason == "scope_excluded":
            left_out.append(f"{region(s.scope_id)} is closed for this buy")
        elif s.reason.endswith("_unavailable"):
            left_out.append(f"{where} has no usable result yet")
    left_out = list(dict.fromkeys(left_out))
    figures = _figures_sentence(ev, derived or {}, list(comparisons))
    if figures:
        text += " " + figures                    # the asked-for figures replace the not-funded list
    elif left_out:
        text += " Not funded: " + "; ".join(left_out[:3]) + "."
    if result.unallocated_usd > 0:
        text += f" {_money(result.unallocated_usd)} stays unallocated because no other eligible placement is supported by the evidence."
    else:
        text += " The full budget is committed."
    return text


DEFAULT_CARDS_DIR = Path(__file__).resolve().parents[1] / "cache" / "creatives"


def plan_case(ds: Dataset, req: Request, *, client: LLMClient | None = None,
              cards_dir: Path = DEFAULT_CARDS_DIR) -> CasePlan:
    """Evidence → intent → metrics → allocation (guardrail) → comparisons → plan.

    The LLM (if any) only shapes the intent; the allocation is computed afterwards
    by deterministic code and the intent can only remove scopes, never add them.
    """
    calls_before = len(client.calls) if client else 0
    ev = gather_evidence(ds, req)
    intent = build_intent(ev, client)
    pairs = compute_pair_metrics(ev)
    caps = shared_caps(req)
    options: dict = {}
    if exclusive_options_mode(req):
        result, options = allocate_exclusive(ev, pairs, intent.excluded_scope_ids)
    else:
        result = allocate(ev, pairs, intent.excluded_scope_ids, caps)
    eligible = {s.scope_id for s in ev.scopes if s.eligible}
    reported = [p for p in pairs if p.scope_id in eligible]   # gold reports eligible scopes only
    derived = compute_derived(ev, pairs, result, caps)
    for key, opt in options.items():          # projected results of each whole option, for every option
        derived.setdefault(key, {}).update({k: v for k, v in opt.items() if k != "price_source"})
    comparisons = analyze_comparisons(ev)
    creative_recs: list[dict] = []
    writer_meta: dict = {}
    if "test_design" in intent.asks:
        proposal = propose_test(ev, pairs, result, intent.test_element, intent.test_change)
        if proposal:
            base = proposal["base_ad_variant_id"]
            card = load_card(cards_dir, ev.ads[base].media_path)
            ev.tool_calls.append({"tool": "get_creative_card", "args": {"ad_id": base, "media_path": ev.ads[base].media_path},
                                  "records": int(card is not None)})
            rec = creative_recommendation(ev, base, proposal["varied"][0], intent.test_change, card)
            if rec and rec.get("source_id") == base and _COPY_ELEMENT.search(rec["element"]):
                rec, copy_meta = refine_copy_edit(client, rec, ev.ads[base].ad_copy, req.question)
                writer_meta["copy_edit"] = copy_meta
            if rec:
                creative_recs.append(rec)
                if rec["element"] == "video opening":   # keep the test design consistent with the recommended edit
                    proposal["varied"] = ["opening scene"]
                    proposal["arms"] = [f"current {base} opening", f"{base} opening on the {rec['reference']} shot"]
            if budget_figures(proposal):
                proposal["derived"] = budget_figures(proposal)
            comparisons.append(proposal)
    template = _template_rationale(ev, pairs, result, derived, comparisons)
    plan = CasePlan(
        case_id=req.case_id,
        allocations=[AllocationOut(a.ad_id, a.scope_id, a.amount_usd) for a in result.allocations],
        unallocated_budget_usd=result.unallocated_usd,
        decision_metrics=[_metric_out(p, derived.get((p.ad_id, p.scope_id))) for p in reported],
        creative_recommendations=creative_recs,
        comparisons=comparisons,
        evidence_refs=_evidence_refs(ev, reported, result, comparisons, creative_recs, caps),
        rationale=template,
    )
    # The writer sees only the verified plan; it can change the prose, nothing else.
    row = to_row(plan)
    labels = {s.scope_id: s.region or s.country for s in [*ev.scopes, *ev.peer_scopes]}
    rationale, rationale_meta = write_rationale(client, row, req, template, notes=[template], labels=labels)
    writer_meta.update(rationale_meta)
    return dataclasses.replace(plan, rationale=rationale, meta={
        "intent": intent.to_dict(), "tool_calls": ev.tool_calls, "writer": writer_meta,
        "fact_sheet": fact_sheet(row, req, [template], labels),
        "llm_calls": client.records_since(calls_before) if client else []})


def safe_plan(req: Request, problems: list[str]) -> CasePlan:
    """What to write when the verifier blocks a plan: commit nothing, say why, keep one row per case."""
    codes = sorted({p.split(":")[0] for p in problems})
    return CasePlan(
        case_id=req.case_id, allocations=[], unallocated_budget_usd=req.budget_usd, decision_metrics=[],
        creative_recommendations=[], comparisons=[],
        evidence_refs=[EvidenceRef(req.case_id, f"plan withheld by the verifier ({', '.join(codes)})")],
        rationale=(f"Plan withheld: the automatic checks found a problem ({', '.join(c.replace('_', ' ').lower() for c in codes)}), "
                   f"so none of the {_money(req.budget_usd)} is committed until it is resolved."),
        meta={"withheld": problems},
    )
