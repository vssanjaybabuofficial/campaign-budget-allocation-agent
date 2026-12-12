"""Read-only access to the dataset with the `as_of` cutoff applied in one place.

Cutoff rules (verified against the worked samples):
- A record is visible when its date is on or before `as_of` (inclusive).
- Outcome and secondary reports are snapshots: for each (delivery, event|metric)
  the latest visible snapshot wins, because later reports replace earlier ones.
  A snapshot with a NULL count and a `settles_on` date is `pending`.
- Ad limits: the active limit for a (scope, ad) is the latest one with
  `effective_on <= as_of`. A limit reported by the cutoff but effective later
  is "upcoming": known today, not usable today.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable, Literal, Sequence

SnapshotStatus = Literal["confirmed", "pending"]


def _d(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _f(value: str | None) -> float | None:
    return float(value) if value not in (None, "") else None


# --- records -------------------------------------------------------------------

@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date | None
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class Brief:
    campaign_id: str
    path: Path
    text: str


@dataclass(frozen=True)
class Scope:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: Literal["campaign", "peer"]
    brand: str


@dataclass(frozen=True)
class Delivery:
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeSnapshot:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: date
    settles_on: date | None
    measurement_definition: str | None

    @property
    def status(self) -> SnapshotStatus:
        return "pending" if self.count is None else "confirmed"


@dataclass(frozen=True)
class SecondarySnapshot:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: date
    settles_on: date | None

    @property
    def status(self) -> SnapshotStatus:
        return "pending" if self.numerator is None else "confirmed"


@dataclass(frozen=True)
class ABArm:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


@dataclass(frozen=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: date
    reported_on: date
    reason: str


@dataclass(frozen=True)
class Segment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: date


# --- loaders -------------------------------------------------------------------

def load_requests(path: Path) -> list[Request]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            Request(
                case_id=r["case_id"],
                campaign_id=r["campaign_id"],
                question=r["question"],
                as_of=date.fromisoformat(r["as_of"]),
                decision_deadline=_d(r.get("decision_deadline")),
                budget_usd=float(r["budget_usd"]),
                objective=r["objective"],
                success_event=r["success_event"],
                outcome_value_usd=_f(r.get("outcome_value_usd")),
                incentive_cost_usd=_f(r.get("incentive_cost_usd")),
                secondary_metric=r["secondary_metric"],
                secondary_operator=r["secondary_operator"],
                secondary_limit_pct=float(r["secondary_limit_pct"]),
            )
            for r in csv.DictReader(fh)
        ]


_BRIEF_ID = re.compile(r"Campaign ID\*\*\s*`(campaign_\d+)`")


class Dataset:
    """Read-only view of `dataset/`. Every dated query takes `as_of`."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._cons: dict[str, sqlite3.Connection] = {}
        self._briefs: dict[str, Path] | None = None

    # -- plumbing --
    def _con(self, db: str) -> sqlite3.Connection:
        if db not in self._cons:
            path = (self.root / f"{db}.sqlite").resolve()
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
            con.row_factory = sqlite3.Row
            self._cons[db] = con
        return self._cons[db]

    def execute(self, db: str, sql: str, params: Sequence = ()) -> list[sqlite3.Row]:
        return self._con(db).execute(sql, tuple(params)).fetchall()

    @staticmethod
    def _in(ids: Iterable[str]) -> tuple[str, list[str]]:
        ids = sorted(set(ids))
        return ",".join("?" * len(ids)) or "NULL", ids

    # -- brief --
    def brief_for_campaign(self, campaign_id: str) -> Brief:
        if self._briefs is None:
            self._briefs = {}
            for p in sorted((self.root / "campaign_briefs").glob("*.md")):
                m = _BRIEF_ID.search(p.read_text(encoding="utf-8"))
                if m:
                    self._briefs[m.group(1)] = p
        path = self._briefs[campaign_id]
        return Brief(campaign_id, path, path.read_text(encoding="utf-8"))

    # -- undated tables --
    def scopes_for_case(self, case_id: str) -> list[Scope]:
        rows = self.execute("case_scopes", "SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id", (case_id,))
        return [self._scope(r) for r in rows]

    def scopes_by_id(self, scope_ids: Iterable[str]) -> list[Scope]:
        ph, ids = self._in(scope_ids)
        rows = self.execute("case_scopes", f"SELECT * FROM case_scopes WHERE scope_id IN ({ph}) ORDER BY scope_id", ids)
        return [self._scope(r) for r in rows]

    @staticmethod
    def _scope(r: sqlite3.Row) -> Scope:
        return Scope(
            r["scope_id"], r["case_id"], r["country"], r["region"], r["audience"], r["platform"],
            r["channel"], r["device"], r["os"], r["language"], r["age_band"],
            None if r["eligible"] is None else bool(r["eligible"]), r["max_spend_usd"],
        )

    def ads_for_campaign(self, campaign_id: str) -> list[Ad]:
        rows = self.execute("ads", "SELECT * FROM ads WHERE campaign_id=? ORDER BY ad_id", (campaign_id,))
        return [Ad(**dict(r)) for r in rows]

    def ads_by_id(self, ad_ids: Iterable[str]) -> list[Ad]:
        ph, ids = self._in(ad_ids)
        return [Ad(**dict(r)) for r in self.execute("ads", f"SELECT * FROM ads WHERE ad_id IN ({ph})", ids)]

    # -- dated tables (cutoff applied here and only here) --
    def deliveries(self, as_of: date, *, scope_ids: Iterable[str] = (), ad_ids: Iterable[str] = ()) -> list[Delivery]:
        sph, sids = self._in(scope_ids)
        aph, aids = self._in(ad_ids)
        rows = self.execute(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE (scope_id IN ({sph}) OR ad_id IN ({aph})) "
            f"AND delivery_date <= ? ORDER BY delivery_id",
            [*sids, *aids, as_of.isoformat()],
        )
        return [
            Delivery(**{**dict(r), "delivery_date": date.fromisoformat(r["delivery_date"])}) for r in rows
        ]

    def outcomes(self, delivery_ids: Iterable[str], as_of: date) -> list[OutcomeSnapshot]:
        ph, ids = self._in(delivery_ids)
        rows = self.execute(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY delivery_id, event, reported_on, report_id",
            [*ids, as_of.isoformat()],
        )
        latest: dict[tuple[str, str], OutcomeSnapshot] = {}
        for r in rows:
            latest[(r["delivery_id"], r["event"])] = OutcomeSnapshot(
                r["report_id"], r["delivery_id"], r["event"], r["stage"], r["count"],
                date.fromisoformat(r["reported_on"]), _d(r["settles_on"]), r["measurement_definition"],
            )
        return list(latest.values())

    def secondary(self, delivery_ids: Iterable[str], as_of: date) -> list[SecondarySnapshot]:
        ph, ids = self._in(delivery_ids)
        rows = self.execute(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY delivery_id, metric, reported_on, report_id",
            [*ids, as_of.isoformat()],
        )
        latest: dict[tuple[str, str], SecondarySnapshot] = {}
        for r in rows:
            latest[(r["delivery_id"], r["metric"])] = SecondarySnapshot(
                r["report_id"], r["delivery_id"], r["metric"], r["numerator"], r["denominator"],
                r["window_days"], date.fromisoformat(r["reported_on"]), _d(r["settles_on"]),
            )
        return list(latest.values())

    def ab_arms(self, delivery_ids: Iterable[str], as_of: date) -> list[ABArm]:
        """All visible arms of every comparison that touches one of `delivery_ids`."""
        ph, ids = self._in(delivery_ids)
        rows = self.execute(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE reported_on <= ? AND comparison_id IN "
            f"(SELECT comparison_id FROM ab_tests WHERE delivery_id IN ({ph})) "
            f"ORDER BY comparison_id, arm_id, delivery_id",
            [as_of.isoformat(), *ids],
        )
        return [ABArm(**{**dict(r), "reported_on": date.fromisoformat(r["reported_on"])}) for r in rows]

    def ad_limits(self, scope_ids: Iterable[str], as_of: date) -> tuple[list[AdLimit], list[AdLimit]]:
        """Return (active, upcoming) limits visible at `as_of`."""
        ph, ids = self._in(scope_ids)
        rows = self.execute(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id",
            [*ids, as_of.isoformat()],
        )
        active: dict[tuple[str, str], AdLimit] = {}
        upcoming: list[AdLimit] = []
        for r in rows:
            lim = AdLimit(**{**dict(r), "effective_on": date.fromisoformat(r["effective_on"]),
                             "reported_on": date.fromisoformat(r["reported_on"])})
            if lim.effective_on <= as_of:
                active[(lim.scope_id, lim.ad_id)] = lim
            else:
                upcoming.append(lim)
        return list(active.values()), upcoming

    def segments(self, delivery_ids: Iterable[str], as_of: date) -> list[Segment]:
        ph, ids = self._in(delivery_ids)
        rows = self.execute(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ? "
            f"ORDER BY delivery_id, segment_start_ms",
            [*ids, as_of.isoformat()],
        )
        return [Segment(**{**dict(r), "reported_on": date.fromisoformat(r["reported_on"])}) for r in rows]
