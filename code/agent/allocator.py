"""Deterministic budget split — the budget guardrail. The LLM never touches these numbers.

Candidates are (ad, client scope) pairs that are eligible, not excluded, have a
confirmed primary metric and a secondary metric that meets the limit. They are
ranked by the objective and funded greedily with

    amount = floor(min(remaining budget, scope room, ad limit))

where scope room is the scope's `max_spend_usd` minus what is already placed in
that scope (a second ad may fill room left by an ad-limited one), the ad limit is
the active limit's `max_spend_usd` (or capacity × observed unit cost when only
`remaining_capacity` is given), and a shared cap stated in the request bounds the
total placed on all the ads it covers. Money nobody can support stays unallocated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from agent.constraints import SharedCap, exclusive_options_mode, min_evidence, unit_value
from agent.metrics import PairMetrics
from agent.tools import CaseEvidence


@dataclass(frozen=True)
class Allocation:
    ad_id: str
    scope_id: str
    amount_usd: int
    binding: str                 # which constraint set the amount: budget | scope_cap | ad_limit
    sources: tuple[str, ...]     # scope / limit ids behind the cap


@dataclass(frozen=True)
class Skipped:
    ad_id: str
    scope_id: str
    reason: str


@dataclass(frozen=True)
class AllocationResult:
    allocations: list[Allocation]
    unallocated_usd: float
    skipped: list[Skipped]


def rank_key(pair: PairMetrics, objective: str) -> tuple:
    """Smaller sorts first. Ties break on ids so the output is deterministic."""
    ids = (pair.scope_id, pair.ad_id)
    v = pair.primary.value
    if objective == "cost_per_outcome":
        return (v, *ids)
    if objective == "max_confirmed_outcomes":
        return (-(pair.qualifying_outcomes / pair.spend_usd) if pair.spend_usd else 0.0, *ids)
    if objective == "net_value":
        return (-(v / pair.spend_usd) if pair.spend_usd else -v, *ids)
    raise ValueError(f"unknown objective {objective!r}")


def candidate_reason(ev: CaseEvidence, pair: PairMetrics, excluded: set[str]) -> str | None:
    """None if the pair may be funded, otherwise why not."""
    scope = next((s for s in ev.scopes if s.scope_id == pair.scope_id), None)
    if scope is None:
        return "scope_not_in_case"
    if not scope.eligible:
        return "scope_ineligible"
    if pair.scope_id in excluded:
        return "scope_excluded"
    if pair.primary.status != "confirmed" or pair.primary.value is None:
        return f"primary_{pair.primary.status}"
    if ev.request.objective == "net_value" and pair.primary.value <= 0:
        return "net_value_not_positive"          # never fund a plan that loses money
    if pair.secondary.meets_limit is not True:
        return "secondary_fails_limit" if pair.secondary.meets_limit is False else f"secondary_{pair.secondary.status}"
    need = min_evidence(ev.request)
    if need is not None and (pair.qualifying_outcomes or 0) < need:
        return "below_min_evidence"               # 'require at least N confirmed outcomes before funding'
    return None


def _ad_limit_usd(ev: CaseEvidence, pair: PairMetrics) -> tuple[float, tuple[str, ...]]:
    lim = ev.limit_for(pair.scope_id, pair.ad_id)
    if lim is None:
        return math.inf, ()
    if lim.max_spend_usd is not None:
        return lim.max_spend_usd, (lim.limit_id,)
    if lim.remaining_capacity is not None and pair.unit_cost:
        return lim.remaining_capacity * pair.unit_cost, (lim.limit_id,)
    return math.inf, (lim.limit_id,)


def allocate(ev: CaseEvidence, pairs: list[PairMetrics], excluded_scope_ids: Iterable[str] = (),
             shared: Iterable[SharedCap] = ()) -> AllocationResult:
    excluded = set(excluded_scope_ids)
    budget = ev.request.budget_usd
    objective = ev.request.objective

    skipped, candidates = [], []
    for p in pairs:
        reason = candidate_reason(ev, p, excluded)
        (skipped.append(Skipped(p.ad_id, p.scope_id, reason)) if reason else candidates.append(p))
    candidates.sort(key=lambda p: rank_key(p, objective))

    shared = list(shared)
    placed_in_scope: dict[str, int] = {}
    placed_on_ad: dict[str, int] = {}
    allocations: list[Allocation] = []
    remaining = budget
    for p in candidates:
        scope = next(s for s in ev.scopes if s.scope_id == p.scope_id)
        cap = scope.max_spend_usd if scope.max_spend_usd is not None else math.inf
        limit_usd, limit_ids = _ad_limit_usd(ev, p)
        caps_here = [c for c in shared if p.ad_id in c.ad_ids]
        shared_room = min((c.cap_usd - sum(placed_on_ad.get(a, 0) for a in c.ad_ids) for c in caps_here),
                          default=math.inf)
        bounds = {
            "budget": remaining,
            "scope_cap": cap - placed_in_scope.get(p.scope_id, 0),
            "ad_limit": limit_usd,
            "shared_cap": shared_room,
        }
        order = ["ad_limit", "shared_cap", "scope_cap", "budget"]
        binding = min(bounds, key=lambda k: (bounds[k], order.index(k)))
        amount = math.floor(bounds[binding] + 1e-9)
        if amount <= 0:
            skipped.append(Skipped(p.ad_id, p.scope_id, f"no_room_{binding}"))
            continue
        sources = (p.scope_id, *limit_ids, *(c.source_id for c in caps_here))
        allocations.append(Allocation(p.ad_id, p.scope_id, amount, binding, sources))
        placed_in_scope[p.scope_id] = placed_in_scope.get(p.scope_id, 0) + amount
        placed_on_ad[p.ad_id] = placed_on_ad.get(p.ad_id, 0) + amount
        remaining -= amount

    total = sum(a.amount_usd for a in allocations)
    return AllocationResult(allocations, round(budget - total, 2), skipped)


# --- exclusive options: whole signed blocks or full-budget reservations ----------------------

def option_table(ev: CaseEvidence, pairs: list[PairMetrics]) -> dict[tuple[str, str], dict]:
    """Projected result of booking each signed option whole: floor(price × outcomes / historical spend)."""
    req = ev.request
    table = {}
    for p in pairs:
        lim = ev.limit_for(p.scope_id, p.ad_id)
        if lim is None or lim.max_spend_usd is None or not p.spend_usd or p.qualifying_outcomes is None:
            continue
        price = lim.max_spend_usd
        projected = math.floor(price * p.qualifying_outcomes / p.spend_usd + 1e-9)
        row = {"block_price_usd": price, "projected_outcomes": projected, "price_source": lim.limit_id}
        if req.objective == "net_value":
            per_unit, _ = unit_value(ev, p.ad_id, p.scope_id)
            if per_unit is not None:
                row["projected_net_value_usd"] = round(projected * (per_unit - (req.incentive_cost_usd or 0.0)) - price, 2)
        elif req.objective == "cost_per_outcome" and projected:
            row["projected_cost_per_outcome_usd"] = round(price / projected, 2)
        table[(p.ad_id, p.scope_id)] = row
    return table


def allocate_exclusive(ev: CaseEvidence, pairs: list[PairMetrics], excluded_scope_ids: Iterable[str] = ()
                       ) -> tuple[AllocationResult, dict[tuple[str, str], dict]]:
    """At most one option, booked at exactly its signed price, chosen on its projected result."""
    excluded = set(excluded_scope_ids)
    req = ev.request
    table = option_table(ev, pairs)
    skipped, scored = [], []
    for p in pairs:
        reason = candidate_reason(ev, p, excluded)
        opt = table.get((p.ad_id, p.scope_id))
        if reason is None and opt is None:
            reason = "no_signed_price"
        elif reason is None and opt["block_price_usd"] > req.budget_usd:
            reason = "price_over_budget"
        elif reason is None and req.objective == "net_value" and not (opt.get("projected_net_value_usd") or 0) > 0:
            reason = "projected_net_value_not_positive"
        if reason:
            skipped.append(Skipped(p.ad_id, p.scope_id, reason))
            continue
        key = {"max_confirmed_outcomes": opt["projected_outcomes"],
               "net_value": opt.get("projected_net_value_usd", -math.inf),
               "cost_per_outcome": -(opt.get("projected_cost_per_outcome_usd") or math.inf)}[req.objective]
        scored.append((key, -opt["block_price_usd"], p.scope_id, p.ad_id, p, opt))
    if not scored:
        return AllocationResult([], round(req.budget_usd, 2), skipped), table
    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
    best, best_opt = scored[0][4], scored[0][5]
    for _, _, _, _, p, _ in scored[1:]:
        skipped.append(Skipped(p.ad_id, p.scope_id, "a_better_exclusive_option_was_booked"))
    amount = int(best_opt["block_price_usd"])
    alloc = Allocation(best.ad_id, best.scope_id, amount, "exclusive_option", (best.scope_id, best_opt["price_source"]))
    return AllocationResult([alloc], round(req.budget_usd - amount, 2), skipped), table
