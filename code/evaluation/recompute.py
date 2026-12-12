"""Independent ground truth for one request, straight from the raw SQLite files.

Deliberately shares no code with `agent/`: different query style (one attached
connection + window functions), its own request parsing and its own formulas.
If both sides agree, it is because the data says so, not because they share a bug.
"""
from __future__ import annotations

import math
import sqlite3
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DBS = ["case_scopes", "ads", "delivery_report", "outcome_reports", "secondary_reports",
       "ab_tests", "ad_limits", "video_segment_metrics"]

_CMP = {"<=": lambda v, l: v <= l, "<": lambda v, l: v < l, ">=": lambda v, l: v >= l,
        ">": lambda v, l: v > l, "==": lambda v, l: v == l}


@dataclass
class PairTruth:
    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend_usd: float
    outcomes: int | None
    primary_value: float | None
    primary_status: str
    secondary_value: float | None
    secondary_status: str
    meets_limit: bool | None
    decoy_counts: dict[str, int] = field(default_factory=dict)   # other event -> pooled count
    sec_num: int | None = None
    sec_den: int | None = None


@dataclass(frozen=True)
class Req:
    case_id: str
    campaign_id: str
    as_of: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float
    secondary_metric: str
    operator: str
    limit_pct: float

    @classmethod
    def from_row(cls, r: dict[str, str]) -> "Req":
        num = lambda k: float(r[k]) if r.get(k) not in (None, "") else 0.0
        return cls(r["case_id"], r["campaign_id"], date.fromisoformat(r["as_of"]).isoformat(),
                   float(r["budget_usd"]), r["objective"], r["success_event"],
                   float(r["outcome_value_usd"]) if r.get("outcome_value_usd") not in (None, "") else None,
                   num("incentive_cost_usd"), r["secondary_metric"], r["secondary_operator"],
                   float(r["secondary_limit_pct"]))


class Truth:
    def __init__(self, root: Path, request_row: dict[str, str]):
        self.req = Req.from_row(request_row)
        self.question = request_row.get("question", "")
        self.root = Path(root)
        self.con = sqlite3.connect("file::memory:", uri=True)
        self.con.row_factory = sqlite3.Row
        for db in DBS:
            path = (Path(root) / f"{db}.sqlite").resolve()
            self.con.execute(f"ATTACH DATABASE ? AS {db}", (f"file:{path}?mode=ro",))   # db is a fixed name
        self.scopes = {r["scope_id"]: dict(r) for r in self._q(
            "SELECT * FROM case_scopes.case_scopes WHERE case_id = ?", self.req.case_id)}
        self._pairs: dict[tuple[str, str], PairTruth] | None = None

    def _q(self, sql: str, *params) -> list[sqlite3.Row]:
        return self.con.execute(sql, params).fetchall()

    # -- metrics ---------------------------------------------------------------
    def _snapshots(self) -> tuple[dict, dict]:
        if not hasattr(self, "_snap_cache"):
            a = self.req.as_of
            outcomes = self._q(
                "SELECT delivery_id, event, count FROM (SELECT *, ROW_NUMBER() OVER "
                "(PARTITION BY delivery_id, event ORDER BY reported_on DESC, report_id DESC) AS rn "
                "FROM outcome_reports.outcome_reports WHERE reported_on <= ?) WHERE rn = 1", a)
            secondary = self._q(
                "SELECT delivery_id, numerator, denominator FROM (SELECT *, ROW_NUMBER() OVER "
                "(PARTITION BY delivery_id, metric ORDER BY reported_on DESC, report_id DESC) AS rn "
                "FROM secondary_reports.secondary_reports WHERE reported_on <= ? AND metric = ?) WHERE rn = 1",
                a, self.req.secondary_metric)
            out_by = defaultdict(dict)
            for r in outcomes:
                out_by[r["delivery_id"]][r["event"]] = r["count"]
            sec_by = {r["delivery_id"]: (r["numerator"], r["denominator"]) for r in secondary}
            self._snap_cache = (out_by, sec_by)
        return self._snap_cache

    def pool(self, delivery_ids: list[str], key: tuple[str, str] = ("", "")) -> PairTruth | None:
        """Pooled truth for any set of deliveries visible at the cutoff (an (ad, scope) pair or an A/B arm)."""
        marks = ",".join("?" * len(delivery_ids)) or "NULL"
        ds = self._q(f"SELECT delivery_id, scope_id, ad_id, spend_usd FROM delivery_report.delivery_report "
                     f"WHERE delivery_id IN ({marks}) AND delivery_date <= ?", *delivery_ids, self.req.as_of)
        if len(ds) != len(set(delivery_ids)):
            return None
        return self._pool(key, ds)

    def pairs(self) -> dict[tuple[str, str], PairTruth]:
        if self._pairs is not None:
            return self._pairs
        scope_ids = list(self.scopes)
        marks = ",".join("?" * len(scope_ids)) or "NULL"
        deliveries = self._q(
            f"SELECT delivery_id, scope_id, ad_id, spend_usd FROM delivery_report.delivery_report "
            f"WHERE scope_id IN ({marks}) AND delivery_date <= ?", *scope_ids, self.req.as_of)
        groups = defaultdict(list)
        for d in deliveries:
            groups[(d["ad_id"], d["scope_id"])].append(d)
        self._pairs = {key: self._pool(key, ds) for key, ds in groups.items()}
        return self._pairs

    def delivery_scopes(self, delivery_ids: list[str]) -> dict[str, str]:
        marks = ",".join("?" * len(delivery_ids)) or "NULL"
        return {r["delivery_id"]: r["scope_id"] for r in self._q(
            f"SELECT delivery_id, scope_id FROM delivery_report.delivery_report WHERE delivery_id IN ({marks})",
            *delivery_ids)}

    def visible_comparisons(self) -> dict[str, dict[str, list[str]]]:
        """comparison_id -> arm_id -> delivery ids, for completed tests touching this case at the cutoff."""
        scope_ids = list(self.scopes)
        marks = ",".join("?" * len(scope_ids)) or "NULL"
        rows = self._q(
            f"SELECT t.comparison_id, t.arm_id, t.delivery_id, d.delivery_date FROM ab_tests.ab_tests t "
            f"LEFT JOIN delivery_report.delivery_report d ON d.delivery_id = t.delivery_id "
            f"WHERE t.reported_on <= ? AND t.comparison_id IN (SELECT t2.comparison_id FROM ab_tests.ab_tests t2 "
            f"JOIN delivery_report.delivery_report d2 ON d2.delivery_id = t2.delivery_id "
            f"WHERE d2.scope_id IN ({marks}) AND d2.delivery_date <= ?)",
            self.req.as_of, *scope_ids, self.req.as_of)
        comps: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        late = set()
        for r in rows:
            if r["delivery_date"] is None or r["delivery_date"] > self.req.as_of:
                late.add(r["comparison_id"])
            comps[r["comparison_id"]][r["arm_id"]].append(r["delivery_id"])
        return {c: {a: sorted(ids) for a, ids in arms.items()} for c, arms in comps.items() if c not in late}

    def _pool(self, key: tuple[str, str], ds: list[sqlite3.Row]) -> PairTruth:
        out_by, sec_by = self._snapshots()
        ids = [d["delivery_id"] for d in ds]
        spend = round(sum(d["spend_usd"] for d in ds), 2)
        counts = [out_by[i].get(self.req.success_event, "missing") for i in ids]
        if "missing" in counts:
            outcomes_n, p_val, p_status = None, None, "unavailable"
        elif None in counts:
            outcomes_n, p_val, p_status = None, None, "pending"
        else:
            outcomes_n = sum(counts)
            p_val, p_status = self._primary_value(outcomes_n, spend, ds[0]["ad_id"], ds[0]["scope_id"])

        secs = [sec_by.get(i) for i in ids]
        if any(s is None for s in secs):
            s_val, s_status = None, "unavailable"
        elif any(s[0] is None for s in secs):
            s_val, s_status = None, "pending"
        elif sum(s[1] for s in secs) == 0:
            s_val, s_status = None, "unavailable"
        else:
            s_val = round(100.0 * sum(s[0] for s in secs) / sum(s[1] for s in secs), 2)
            s_status = "confirmed"
        wc = self.worst_case()
        if s_status == "pending" and wc and sum(x[1] for x in secs if x) == wc[0]:
            s_val, s_status = round((wc[1] + wc[2]) / wc[0] * 100, 2), "projected"   # judged on the worst case
        meets = None if s_val is None else _CMP[self.req.operator](s_val, self.req.limit_pct)

        decoys = {}
        other_events = set().union(*(out_by[i].keys() for i in ids)) - {self.req.success_event}
        for ev in other_events:
            vals = [out_by[i].get(ev) for i in ids]
            if all(isinstance(v, int) for v in vals):
                decoys[ev] = sum(vals)

        sec_num = sum(x[0] for x in secs) if s_status == "confirmed" else None
        sec_den = sum(x[1] for x in secs) if s_status == "confirmed" else None
        return PairTruth(key[0], key[1], ids, spend, outcomes_n, p_val, p_status,
                         s_val, s_status, meets, decoys, sec_num, sec_den)

    def _primary_value(self, outcomes: int, spend: float, ad_id: str = "", scope_id: str = "") -> tuple[float | None, str]:
        obj = self.req.objective
        if obj == "cost_per_outcome":
            return (None, "unavailable") if outcomes == 0 else (round(spend / outcomes, 2), "confirmed")
        if obj == "max_confirmed_outcomes":
            return float(outcomes), "confirmed"
        if obj == "net_value":
            per_unit = self.unit_value(ad_id, scope_id)
            if per_unit is None:
                return None, "unavailable"
            return round(outcomes * (per_unit - self.req.incentive_cost_usd) - spend, 2), "confirmed"
        return None, "unavailable"

    def primary_value_with(self, outcomes: int, spend: float, ad_id: str = "", scope_id: str = "") -> float | None:
        return self._primary_value(outcomes, spend, ad_id, scope_id)[0]

    def unit_value(self, ad_id: str, scope_id: str) -> float | None:
        """Own resolution of the per-unit value: request column, dated terms in the question, signed limit terms."""
        if self.req.outcome_value_usd is not None:
            return self.req.outcome_value_usd
        best: tuple[str, float] | None = None
        for sentence in self.question.split(". "):
            low = sentence.lower()
            if "contribution terms published and effective on" not in low:
                continue
            when = low.split("effective on", 1)[1].split()[0]
            if when > self.req.as_of:
                continue
            for piece in sentence.replace(" and ", ", ").split(", "):
                if "$" in piece and f"{ad_id}" in piece.split():
                    amount = float(piece.split("$", 1)[1].split()[0].rstrip(".,"))
                    if best is None or when > best[0]:
                        best = (when, amount)
        if best:
            return best[1]
        rows = self._q("SELECT reason FROM ad_limits.ad_limits WHERE ad_id = ? AND scope_id = ? AND reported_on <= ? "
                       "AND effective_on <= ? ORDER BY effective_on DESC, limit_id DESC", ad_id, scope_id,
                       self.req.as_of, self.req.as_of)
        for (reason,) in rows:
            if "Contribution is $" in reason:
                return float(reason.split("Contribution is $", 1)[1].split()[0].rstrip(".,"))
        return None

    # -- the decision, re-derived independently --------------------------------------
    def qualifying(self) -> list[PairTruth]:
        """Pairs that may be funded: eligible scope, confirmed primary, within the limit, positive net value."""
        out = []
        for (ad, scope_id), p in self.pairs().items():
            scope = self.scopes.get(scope_id)
            if not scope or not scope["eligible"] or p.primary_status != "confirmed" or p.primary_value is None:
                continue
            if p.meets_limit is not True:
                continue
            if self.req.objective == "net_value" and p.primary_value <= 0:
                continue
            out.append(p)
        return out

    def room(self, p: PairTruth, placed: dict[tuple[str, str], float], unallocated: float) -> float:
        """Dollars this pair could still take given what the plan placed: every cap, then the budget left."""
        scope_cap = self.scopes[p.scope_id]["max_spend_usd"]
        in_scope = sum(a for (_, sid), a in placed.items() if sid == p.scope_id)
        bounds = [unallocated, self.ad_limit_usd(p.scope_id, p.ad_id) - placed.get((p.ad_id, p.scope_id), 0)]
        if scope_cap is not None:
            bounds.append(scope_cap - in_scope)
        for covered, cap in self.question_shared_caps():
            if p.ad_id in covered:
                bounds.append(cap - sum(a for (ad, _), a in placed.items() if ad in covered))
        return min(bounds)

    # -- caps stated in the request text (own parser; not shared with the agent) --
    def question_shared_caps(self) -> list[tuple[set[str], float]]:
        """[(covered ad ids, cap in force at as_of)] from 'shared cap covers ... together' statements."""
        question = self.question
        sentences = [s.strip() for s in question.replace("\n", " ").split(". ")]
        covered: set[str] = set()
        for sentence in sentences:
            if "shared cap covers" in sentence.lower() and "together" in sentence.lower():
                covered = {tok.strip(",.") for tok in sentence.split() if tok.strip(",.").startswith("ad_")}
        if not covered:
            return []
        best: tuple[str, float] | None = None
        for sentence in sentences:
            low = sentence.lower()
            if "shared cap" in low and "effective on" in low and "$" in sentence:
                when = low.split("effective on", 1)[1].split()[0]
                amount = float(sentence.split("$", 1)[1].split()[0].rstrip(".,"))
                if when <= self.req.as_of and (best is None or when > best[0]):
                    best = (when, amount)
        return [(covered, best[1])] if best else []

    def worst_case(self) -> tuple[int, int, int] | None:
        """(cohort, known adverse, max added by unresolved items), parsed independently from the request."""
        q = self.question
        low = q.lower()
        if "worst-case" not in low or "fixed " not in low or "unresolved" not in low:
            return None
        cohort = int(low.split("fixed ", 1)[1].split("-", 1)[0])
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        unresolved_tok = low.split(" unresolved", 1)[0].split()[-2]
        unresolved = words.get(unresolved_tok) or int(unresolved_tok)
        known = int(low.split("records ", 1)[1].split()[0])
        return cohort, known, unresolved

    def signed_price(self, scope_id: str, ad_id: str) -> float | None:
        rows = self._q("SELECT max_spend_usd FROM ad_limits.ad_limits WHERE scope_id = ? AND ad_id = ? "
                       "AND reported_on <= ? AND effective_on <= ? ORDER BY effective_on DESC, reported_on DESC, "
                       "limit_id DESC LIMIT 1", scope_id, ad_id, self.req.as_of, self.req.as_of)
        return rows[0][0] if rows else None

    # -- caps --------------------------------------------------------------------
    def ad_limit_usd(self, scope_id: str, ad_id: str) -> float:
        rows = self._q(
            "SELECT max_spend_usd, remaining_capacity FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY scope_id, ad_id ORDER BY effective_on DESC, reported_on DESC, limit_id DESC) AS rn "
            "FROM ad_limits.ad_limits WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on <= ?) "
            "WHERE rn = 1", scope_id, ad_id, self.req.as_of, self.req.as_of)
        if not rows:
            return math.inf
        max_spend, capacity = rows[0]["max_spend_usd"], rows[0]["remaining_capacity"]
        if max_spend is not None:
            return max_spend
        pair = self.pairs().get((ad_id, scope_id))
        if capacity is not None and pair and pair.outcomes:
            return capacity * pair.spend_usd / pair.outcomes
        return math.inf

    # -- creatives ---------------------------------------------------------------
    def media_duration_ms(self, ad_id: str) -> int | None:
        rows = self._q("SELECT media_path FROM ads.ads WHERE ad_id = ?", ad_id)
        if not rows or not rows[0][0]:
            return None
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  str(self.root / rows[0][0])], capture_output=True, text=True, check=True).stdout
            return round(float(out.strip()) * 1000)
        except (OSError, subprocess.CalledProcessError, ValueError):
            return None

    def segment_bounds(self, segment_id: str) -> tuple[int, int] | None:
        rows = self._q("SELECT segment_start_ms, segment_end_ms FROM video_segment_metrics.video_segment_metrics "
                       "WHERE segment_report_id = ? AND reported_on <= ?", segment_id, self.req.as_of)
        return (rows[0][0], rows[0][1]) if rows else None

    # -- sources -----------------------------------------------------------------
    _DATED = {
        "outcome-report_": "SELECT reported_on FROM outcome_reports.outcome_reports WHERE report_id = ?",
        "secondary-report_": "SELECT reported_on FROM secondary_reports.secondary_reports WHERE report_id = ?",
        "ad-limit_": "SELECT reported_on FROM ad_limits.ad_limits WHERE limit_id = ?",
        "video-segment_": "SELECT reported_on FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id = ?",
        "ab-test_": "SELECT MAX(reported_on) FROM ab_tests.ab_tests WHERE comparison_id = ? HAVING COUNT(*) > 0",
        "delivery_": "SELECT delivery_date FROM delivery_report.delivery_report WHERE delivery_id = ?",
    }
    _UNDATED = {
        "scope_": "SELECT 1 FROM case_scopes.case_scopes WHERE scope_id = ?",
        "ad_": "SELECT 1 FROM ads.ads WHERE ad_id = ?",
        "campaign_": "SELECT 1 FROM ads.ads WHERE campaign_id = ?",
        "arm_": "SELECT 1 FROM ab_tests.ab_tests WHERE arm_id = ?",
    }

    def source_status(self, source_id: str) -> str:
        """'ok' | 'after_cutoff' | 'unknown' | 'unrecognized'."""
        if source_id == self.req.case_id:
            return "ok"
        for prefix, sql in self._DATED.items():
            if source_id.startswith(prefix):
                rows = self._q(sql, source_id)
                if not rows or rows[0][0] is None:
                    return "unknown"
                return "ok" if rows[0][0] <= self.req.as_of else "after_cutoff"
        for prefix, sql in self._UNDATED.items():
            if source_id.startswith(prefix):
                return "ok" if self._q(sql, source_id) else "unknown"
        if source_id.startswith("case_"):
            return "unknown"
        return "unrecognized"
