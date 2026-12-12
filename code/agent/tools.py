"""Retrieval tools: assemble one case's evidence bundle and log every tool call.

Each `get_*` step is a named tool so the trace shows exactly what was retrieved,
with which arguments, and how many records came back. All dated filtering is
delegated to `Dataset` (the single place the `as_of` cutoff lives).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent.data import (
    ABArm, Ad, AdLimit, Brief, Dataset, Delivery, OutcomeSnapshot, Request, Scope,
    SecondarySnapshot, Segment,
)


@dataclass
class CaseEvidence:
    request: Request
    brief: Brief
    scopes: list[Scope]                 # this case's client scopes (eligible or not)
    peer_scopes: list[Scope]            # scopes where the campaign's peer ads ran
    ads: dict[str, Ad]
    deliveries: dict[str, Delivery]
    outcomes: list[OutcomeSnapshot]     # latest visible snapshot per (delivery, event)
    secondary: list[SecondarySnapshot]  # latest visible snapshot per (delivery, metric)
    ab_arms: list[ABArm]
    active_limits: list[AdLimit]
    upcoming_limits: list[AdLimit]
    segments: list[Segment]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    # -- lookups used by metrics / allocator --
    def primary_for(self, delivery_id: str) -> OutcomeSnapshot | None:
        """The success-event snapshot for a delivery; decoy events never count."""
        event = self.request.success_event
        return next((o for o in self.outcomes if o.delivery_id == delivery_id and o.event == event), None)

    def funnel_for(self, delivery_id: str) -> list[OutcomeSnapshot]:
        event = self.request.success_event
        return [o for o in self.outcomes if o.delivery_id == delivery_id and o.event != event]

    def secondary_for(self, delivery_id: str, metric: str | None = None) -> SecondarySnapshot | None:
        metric = metric or self.request.secondary_metric
        return next((s for s in self.secondary if s.delivery_id == delivery_id and s.metric == metric), None)

    def limit_for(self, scope_id: str, ad_id: str) -> AdLimit | None:
        return next((l for l in self.active_limits if l.scope_id == scope_id and l.ad_id == ad_id), None)

    def scope(self, scope_id: str) -> Scope | None:
        return next((s for s in [*self.scopes, *self.peer_scopes] if s.scope_id == scope_id), None)


def gather_evidence(ds: Dataset, req: Request) -> CaseEvidence:
    calls: list[dict[str, Any]] = []

    def log(tool: str, args: dict[str, Any], result: Any) -> Any:
        n = len(result) if hasattr(result, "__len__") else 1
        calls.append({"tool": tool, "args": args, "records": n})
        return result

    as_of = req.as_of
    brief = log("get_brief", {"campaign_id": req.campaign_id}, ds.brief_for_campaign(req.campaign_id))
    scopes = log("get_scopes", {"case_id": req.case_id}, ds.scopes_for_case(req.case_id))
    campaign_ads = log("get_ads", {"campaign_id": req.campaign_id}, ds.ads_for_campaign(req.campaign_id))
    peer_ad_ids = [a.ad_id for a in campaign_ads if a.ad_source == "peer"]

    deliveries = log(
        "get_deliveries",
        {"scope_ids": [s.scope_id for s in scopes], "peer_ad_ids": peer_ad_ids, "as_of": str(as_of)},
        ds.deliveries(as_of, scope_ids=[s.scope_id for s in scopes], ad_ids=peer_ad_ids),
    )
    case_scope_ids = {s.scope_id for s in scopes}
    peer_scope_ids = {d.scope_id for d in deliveries if d.scope_id not in case_scope_ids}
    peer_scopes = ds.scopes_by_id(peer_scope_ids) if peer_scope_ids else []

    # Ads that ran in this case's scopes but belong to another campaign row are still needed.
    ads = {a.ad_id: a for a in campaign_ads}
    missing = {d.ad_id for d in deliveries} - ads.keys()
    if missing:
        ads.update({a.ad_id: a for a in ds.ads_by_id(missing)})

    d_ids = [d.delivery_id for d in deliveries]
    outcomes = log("get_outcomes", {"delivery_ids": d_ids, "as_of": str(as_of)}, ds.outcomes(d_ids, as_of))
    secondary = log("get_secondary", {"delivery_ids": d_ids, "as_of": str(as_of)}, ds.secondary(d_ids, as_of))
    ab_arms = log("get_ab_tests", {"delivery_ids": d_ids, "as_of": str(as_of)}, ds.ab_arms(d_ids, as_of))
    active, upcoming = ds.ad_limits(case_scope_ids, as_of)
    log("get_ad_limits", {"scope_ids": sorted(case_scope_ids), "as_of": str(as_of)}, [*active, *upcoming])
    segments = log("get_segments", {"delivery_ids": d_ids, "as_of": str(as_of)}, ds.segments(d_ids, as_of))

    return CaseEvidence(
        request=req, brief=brief, scopes=scopes, peer_scopes=peer_scopes, ads=ads,
        deliveries={d.delivery_id: d for d in deliveries}, outcomes=outcomes, secondary=secondary,
        ab_arms=ab_arms, active_limits=active, upcoming_limits=upcoming, segments=segments,
        tool_calls=calls,
    )
