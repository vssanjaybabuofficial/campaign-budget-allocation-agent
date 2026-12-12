"""Output contract: plan dataclasses and their serialization to `output.csv` cells."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


@dataclass(frozen=True)
class AllocationOut:
    ad_variant_id: str
    scope_id: str
    allocation_usd: int | float


@dataclass(frozen=True)
class PrimaryOut:
    name: str
    value: float | None
    unit: str
    status: str


@dataclass(frozen=True)
class SecondaryOut:
    name: str
    value: float | None
    unit: str
    status: str
    operator: str
    limit: float
    meets_limit: bool | None


@dataclass(frozen=True)
class DecisionMetricOut:
    ad_variant_id: str
    scope_id: str
    primary: PrimaryOut
    secondary: SecondaryOut
    spend_usd: float | None
    qualifying_outcomes: int | None
    extra: dict[str, Any] = field(default_factory=dict)   # derived fields (T8)


@dataclass(frozen=True)
class EvidenceRef:
    source_id: str
    detail: str


@dataclass(frozen=True)
class CasePlan:
    case_id: str
    allocations: list[AllocationOut]
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricOut]
    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    evidence_refs: list[EvidenceRef]
    rationale: str
    meta: dict[str, Any] = field(default_factory=dict)   # intent, LLM usage — traces only, never serialized


def _num(x: float | int | None) -> float | int | None:
    """Whole numbers as ints (gold writes `55`, `10`), everything else to 2 dp."""
    if x is None:
        return None
    return int(x) if float(x).is_integer() else round(float(x), 2)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def to_row(plan: CasePlan) -> dict[str, str]:
    allocations = [{"ad_variant_id": a.ad_variant_id, "scope": {"scope_id": a.scope_id},
                    "allocation_usd": _num(a.allocation_usd)} for a in plan.allocations]
    metrics = []
    for m in plan.decision_metrics:
        p, s = m.primary, m.secondary
        metrics.append({
            "ad_variant_id": m.ad_variant_id,
            "scope": {"scope_id": m.scope_id},
            "primary": {"name": p.name, "value": p.value, "unit": p.unit, "status": p.status},
            "secondary": {"name": s.name, "value": s.value, "unit": s.unit, "status": s.status,
                          "operator": s.operator, "limit": _num(s.limit), "meets_limit": s.meets_limit},
            "spend_usd": m.spend_usd,
            "qualifying_outcomes": m.qualifying_outcomes,
            **m.extra,
        })
    return {
        "case_id": plan.case_id,
        "allocations_json": _dumps(allocations),
        "unallocated_budget_usd": str(_num(plan.unallocated_budget_usd)),
        "decision_metrics_json": _dumps(metrics),
        "creative_recommendations_json": _dumps(plan.creative_recommendations),
        "comparisons_json": _dumps(plan.comparisons),
        "evidence_refs_json": _dumps([{"source_id": e.source_id, "detail": e.detail} for e in plan.evidence_refs]),
        "rationale": plan.rationale,
    }
