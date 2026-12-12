"""Primary and secondary metrics per (ad, client scope), pooled across deliveries.

Rules:
- Only the request's `success_event` counts toward the primary metric.
- If any delivery in a pair lacks a primary snapshot the metric is `unavailable`;
  if any is pending the metric is `pending` (value None).
- Secondary rate = Σ numerator / Σ denominator × 100, rounded to 2 dp at the end.
  A zero denominator is `unavailable`. `meets_limit` applies the operator literally
  and is None whenever the value is None.
"""
from __future__ import annotations

import operator as op_mod
from dataclasses import dataclass
from typing import Literal

from agent.constraints import unit_value, worst_case_terms
from agent.tools import CaseEvidence

Status = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]

_OPS = {"<=": op_mod.le, "<": op_mod.lt, ">=": op_mod.ge, ">": op_mod.gt, "==": op_mod.eq}

PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}


@dataclass(frozen=True)
class Metric:
    name: str
    value: float | None
    unit: str
    status: Status
    sources: tuple[str, ...]


@dataclass(frozen=True)
class SecondaryMetric(Metric):
    operator: str
    limit: float
    meets_limit: bool | None
    numerator: int | None
    denominator: int | None


@dataclass(frozen=True)
class PairMetrics:
    ad_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: int | None
    primary: Metric
    secondary: SecondaryMetric

    @property
    def unit_cost(self) -> float | None:
        """Observed spend per qualifying outcome (used to turn capacity into dollars)."""
        if not self.qualifying_outcomes:
            return None
        return self.spend_usd / self.qualifying_outcomes


def meets_limit(value: float | None, operator: str, limit: float) -> bool | None:
    if value is None:
        return None
    return bool(_OPS[operator](round(value, 10), limit))


def _primary(ev: CaseEvidence, d_ids: list[str], spend: float) -> tuple[Metric, int | None]:
    req = ev.request
    name, unit = req.objective, PRIMARY_UNITS.get(req.objective, "USD")
    snaps = [ev.primary_for(d) for d in d_ids]
    sources = tuple(s.report_id for s in snaps if s)
    if any(s is None for s in snaps):
        return Metric(name, None, unit, "unavailable", sources), None
    if any(s.status == "pending" for s in snaps):
        return Metric(name, None, unit, "pending", sources), None
    outcomes = sum(s.count for s in snaps)

    if req.objective == "cost_per_outcome":
        if outcomes == 0:
            return Metric(name, None, unit, "unavailable", sources), 0
        value = spend / outcomes
    elif req.objective == "max_confirmed_outcomes":
        value = float(outcomes)
    elif req.objective == "net_value":
        # outcomes × (unit value − incentive) − spend; verified against gold cases 12 and 27.
        # A missing unit value is never assumed to be $0: the metric is unavailable instead.
        first = ev.deliveries[d_ids[0]]
        per_unit, per_unit_source = unit_value(ev, first.ad_id, first.scope_id)
        if per_unit is None:
            return Metric(name, None, unit, "unavailable", sources), outcomes
        sources = (*sources, per_unit_source)
        value = outcomes * (per_unit - (req.incentive_cost_usd or 0.0)) - spend
    else:
        raise ValueError(f"unknown objective {req.objective!r}")
    return Metric(name, round(value, 2), unit, "confirmed", sources), outcomes


def _secondary(ev: CaseEvidence, d_ids: list[str]) -> SecondaryMetric:
    req = ev.request
    snaps = [ev.secondary_for(d) for d in d_ids]
    sources = tuple(s.report_id for s in snaps if s)

    def out(value, status, num=None, den=None):
        return SecondaryMetric(req.secondary_metric, value, "percent", status, sources,
                               req.secondary_operator, req.secondary_limit_pct,
                               meets_limit(value, req.secondary_operator, req.secondary_limit_pct), num, den)

    if any(s is None for s in snaps):
        return out(None, "unavailable")
    if any(s.status == "pending" for s in snaps):
        return out(None, "pending", None, sum(s.denominator or 0 for s in snaps))
    num, den = sum(s.numerator for s in snaps), sum(s.denominator for s in snaps)
    if den == 0:
        return out(None, "unavailable", num, den)
    return out(round(num / den * 100, 2), "confirmed", num, den)


def metrics_for_deliveries(ev: CaseEvidence, delivery_ids: list[str]) -> tuple[float, int | None, Metric, SecondaryMetric]:
    """Pooled (spend, qualifying outcomes, primary, secondary) for any set of deliveries, e.g. an A/B arm."""
    d_ids = sorted(delivery_ids)
    spend = round(sum(ev.deliveries[d].spend_usd for d in d_ids), 2)
    primary, outcomes = _primary(ev, d_ids, spend)
    return spend, outcomes, primary, _worst_case(ev, _secondary(ev, d_ids))


def compute_pair_metrics(ev: CaseEvidence) -> list[PairMetrics]:
    """One entry per (ad, client scope) that has deliveries visible at the cutoff."""
    client_scopes = {s.scope_id for s in ev.scopes}
    groups: dict[tuple[str, str], list[str]] = {}
    for d in ev.deliveries.values():
        if d.scope_id in client_scopes:
            groups.setdefault((d.ad_id, d.scope_id), []).append(d.delivery_id)

    pairs = []
    for (ad_id, scope_id), d_ids in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        spend, outcomes, primary, secondary = metrics_for_deliveries(ev, d_ids)
        pairs.append(PairMetrics(ad_id, scope_id, tuple(sorted(d_ids)), spend, outcomes, primary, secondary))
    return pairs


def _worst_case(ev: CaseEvidence, s: SecondaryMetric) -> SecondaryMetric:
    """A pending cohort whose request states its unresolved items is judged on its worst case ('projected')."""
    terms = worst_case_terms(ev.request)
    if not terms or s.status != "pending" or s.denominator != terms["cohort"]:
        return s
    worst_n = terms["known_adverse"] + terms["unresolved"] * terms["max_per_unresolved"]
    worst = round(worst_n / terms["cohort"] * 100, 2)
    return SecondaryMetric(s.name, worst, s.unit, "projected", (*s.sources, ev.request.case_id), s.operator,
                           s.limit, meets_limit(worst, s.operator, s.limit), worst_n, terms["cohort"])
