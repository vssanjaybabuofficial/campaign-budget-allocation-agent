"""Per-case verdicts: FAIL on hard breaks, WARN on soft gaps, PASS otherwise.

Dimensions follow the problem statement: evidence (right records, nothing after
`as_of`), reasoning (metrics recomputed from the right records, right event),
decision (objective, eligibility, budget, caps, secondary limit), plus the
output contract itself.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

from evaluation.coverage import check_coverage
from evaluation.recompute import Truth

Severity = Literal["FAIL", "WARN"]
JSON_COLUMNS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
                "comparisons_json", "evidence_refs_json"]
TOL = 0.01


@dataclass(frozen=True)
class Finding:
    dimension: str      # contract | evidence | reasoning | decision
    severity: Severity
    code: str
    detail: str


@dataclass
class CaseVerdict:
    case_id: str
    verdict: str = "PASS"
    findings: list[Finding] = field(default_factory=list)
    asks: list[str] = field(default_factory=list)

    def add(self, dimension: str, severity: Severity, code: str, detail: str) -> None:
        self.findings.append(Finding(dimension, severity, code, detail))

    def finish(self) -> "CaseVerdict":
        sev = {f.severity for f in self.findings}
        self.verdict = "FAIL" if "FAIL" in sev else "WARN" if "WARN" in sev else "PASS"
        return self


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def _parse(v: CaseVerdict, row: dict[str, str]) -> dict[str, list] | None:
    cells = {}
    for col in JSON_COLUMNS:
        try:
            val = json.loads(row.get(col) or "")
        except (json.JSONDecodeError, TypeError):
            v.add("contract", "FAIL", "CONTRACT", f"{col} is not valid JSON")
            continue
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            v.add("contract", "FAIL", "CONTRACT", f"{col} must be an array of objects")
            continue
        cells[col] = val
    for a in cells.get("allocations_json", []):
        if not (isinstance(a.get("ad_variant_id"), str) and isinstance(a.get("scope"), dict)
                and isinstance(a["scope"].get("scope_id"), str)
                and isinstance(a.get("allocation_usd"), (int, float))):
            v.add("contract", "FAIL", "CONTRACT", f"malformed allocation {a}")
    for m in cells.get("decision_metrics_json", []):
        if not (isinstance(m.get("primary"), dict) and isinstance(m.get("secondary"), dict)
                and isinstance(m.get("scope"), dict)):
            v.add("contract", "FAIL", "CONTRACT", f"malformed decision metric for {m.get('ad_variant_id')}")
    return cells if len(cells) == len(JSON_COLUMNS) else None


def _check_decision(v: CaseVerdict, truth: Truth, allocations: list[dict], unallocated: float | None) -> None:
    req = truth.req
    total = sum(a["allocation_usd"] for a in allocations)
    if total > req.budget_usd + 1e-6:
        v.add("decision", "FAIL", "OVER_BUDGET", f"allocated {total} > budget {req.budget_usd}")
    if unallocated is None or abs(req.budget_usd - total - unallocated) > 0.005:
        v.add("decision", "FAIL", "UNALLOCATED_MISMATCH",
              f"unallocated {unallocated} != {req.budget_usd} - {total}")

    pairs = truth.pairs()
    per_scope, per_pair = defaultdict(float), defaultdict(float)
    for a in allocations:
        amt, key = a["allocation_usd"], (a["ad_variant_id"], a["scope"]["scope_id"])
        if not float(amt).is_integer():
            v.add("decision", "FAIL", "NON_INTEGER_ALLOCATION", f"{key}: {amt}")
        if amt < 0:
            v.add("decision", "FAIL", "NEGATIVE_ALLOCATION", f"{key}: {amt}")
        per_scope[key[1]] += amt
        per_pair[key] += amt

    for (ad, scope_id), amt in per_pair.items():
        scope = truth.scopes.get(scope_id)
        if scope is None:
            v.add("decision", "FAIL", "SCOPE_NOT_IN_CASE", f"{scope_id} does not belong to {req.case_id}")
            continue
        if not scope["eligible"]:
            v.add("decision", "FAIL", "SCOPE_INELIGIBLE", f"{ad} funded in ineligible {scope_id}")
        p = pairs.get((ad, scope_id))
        if p is None or p.primary_status != "confirmed":
            v.add("decision", "FAIL", "PRIMARY_NOT_CONFIRMED",
                  f"{ad}/{scope_id} has no confirmed {req.success_event} at {req.as_of}")
        if p is None or p.meets_limit is not True:
            state = "missing" if p is None else (p.secondary_status if p.meets_limit is None else
                                                 f"{p.secondary_value}% vs {req.operator} {req.limit_pct}%")
            v.add("decision", "FAIL", "SECONDARY_NOT_MET", f"{ad}/{scope_id} funded with {req.secondary_metric} {state}")
        if truth.req.objective == "net_value" and p is not None and p.primary_value is not None and p.primary_value <= 0:
            v.add("decision", "FAIL", "NET_VALUE_NOT_POSITIVE", f"{ad}/{scope_id} funded at net value {p.primary_value}")
        limit = truth.ad_limit_usd(scope_id, ad)
        if amt > limit + 1e-6:
            v.add("decision", "FAIL", "OVER_AD_LIMIT", f"{ad}/{scope_id}: {amt} > {limit:.2f}")
    for scope_id, amt in per_scope.items():
        cap = truth.scopes.get(scope_id, {}).get("max_spend_usd")
        if cap is not None and amt > cap + 1e-6:
            v.add("decision", "FAIL", "OVER_SCOPE_CAP", f"{scope_id}: {amt} > {cap}")
    for covered_ads, cap in truth.question_shared_caps():
        placed = sum(amt for (ad, _), amt in per_pair.items() if ad in covered_ads)
        if placed > cap + 1e-6:
            v.add("decision", "FAIL", "OVER_SHARED_CAP",
                  f"{' + '.join(sorted(covered_ads))}: {placed} > shared cap {cap:g} stated in the request")


_EXCLUSIVE = re.compile(r"No partial blocks|at most one complete block|full-budget alternatives|Use at most one and leave", re.I)
_MIN_EVIDENCE = re.compile(r"Require at least (\d+) confirmed outcomes", re.I)


def _check_request_rules(v: CaseVerdict, truth: Truth, allocations: list[dict]) -> None:
    """Rules stated in the request: one whole signed option only; a minimum of confirmed outcomes."""
    if _EXCLUSIVE.search(truth.question):
        if len(allocations) > 1:
            v.add("decision", "FAIL", "EXCLUSIVE_OPTION_RULE", f"{len(allocations)} options booked; the request allows one")
        for a in allocations:
            price = truth.signed_price(a["scope"]["scope_id"], a["ad_variant_id"])
            if price is None or not _close(a["allocation_usd"], price):
                v.add("decision", "FAIL", "EXCLUSIVE_OPTION_RULE",
                      f"{a['ad_variant_id']}: {a['allocation_usd']} is not the whole signed price ({price})")
    m = _MIN_EVIDENCE.search(truth.question)
    if m:
        pairs = truth.pairs()
        for a in allocations:
            p = pairs.get((a["ad_variant_id"], a["scope"]["scope_id"]))
            if p is not None and (p.outcomes or 0) < int(m.group(1)):
                v.add("decision", "FAIL", "BELOW_MIN_EVIDENCE",
                      f"{a['ad_variant_id']}: {p.outcomes} confirmed outcomes < required {m.group(1)}")


def _check_missed(v: CaseVerdict, truth: Truth, allocations: list[dict], unallocated: float | None) -> None:
    """Budget left while a qualifying candidate still has room under every cap is a missed decision."""
    if unallocated is None or unallocated < 1 or _EXCLUSIVE.search(truth.question):
        return                                    # exclusive whole-option requests leave the rest open on purpose
    need = _MIN_EVIDENCE.search(truth.question)
    placed: dict[tuple[str, str], float] = defaultdict(float)
    for a in allocations:
        placed[(a["ad_variant_id"], a["scope"]["scope_id"])] += a["allocation_usd"]
    for p in truth.qualifying():
        if need and (p.outcomes or 0) < int(need.group(1)):
            continue
        room = truth.room(p, placed, unallocated)
        if room >= 1:
            v.add("decision", "FAIL", "MISSED_CANDIDATE",
                  f"{p.ad_id}/{p.scope_id} qualifies ({truth.req.objective} {p.primary_value}, "
                  f"secondary {p.secondary_value}%) and could take ${math.floor(room)} more while "
                  f"${unallocated:g} stays unallocated")


def _check_derived(v: CaseVerdict, truth: Truth, metrics: list[dict]) -> None:
    """Recompute the extra figures a row reports, from the evaluator's own pair truth."""
    pairs = truth.pairs()
    op, limit = truth.req.operator, truth.req.limit_pct
    worse = 1 if op in ("<=", "<") else -1
    for m in metrics:
        d = m.get("derived") or {}
        p = pairs.get((m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")))
        if not d or p is None:
            continue
        expected: dict[str, Any] = {}
        if p.outcomes is not None and p.spend_usd:
            expected["outcomes_per_100_usd"] = round(p.outcomes / p.spend_usd * 100, 2)
        if p.secondary_value is not None:
            expected["limit_cushion_pp"] = round((limit - p.secondary_value) if worse > 0 else (p.secondary_value - limit), 2)
        if p.sec_num is not None and p.sec_den:
            expected["rate_after_one_more_adverse_pct"] = round(max(p.sec_num + worse, 0) / p.sec_den * 100, 2)
            expected["complement_counts"] = (p.sec_den - p.sec_num, p.sec_den)
            if op == "<=":
                expected["max_tolerable_count"] = math.floor(limit * p.sec_den / 100 + 1e-9)
        if truth.req.objective == "net_value" and p.primary_value is not None and p.spend_usd:
            expected["net_value_per_dollar"] = round(p.primary_value / p.spend_usd, 2)
        for name, reported in d.items():
            if name not in expected:
                continue
            want = expected[name]
            got = (reported.get("count"), reported.get("of")) if name == "complement_counts" and isinstance(reported, dict) else reported
            ok = got == want if isinstance(want, tuple) else _close(got, want)
            if not ok:
                v.add("reasoning", "FAIL", "DERIVED_MISMATCH",
                      f"{m.get('ad_variant_id')}/{m['scope'].get('scope_id')}: {name} reported {got}, recomputed {want}")


def _check_reasoning(v: CaseVerdict, truth: Truth, metrics: list[dict], allocations: list[dict]) -> None:
    pairs = truth.pairs()
    reported = set()
    for m in metrics:
        key = (m.get("ad_variant_id"), m["scope"].get("scope_id"))
        reported.add(key)
        p = pairs.get(key)
        if p is None:
            v.add("reasoning", "FAIL", "METRIC_MISMATCH", f"{key}: no deliveries in this case at the cutoff")
            continue
        pri, sec = m["primary"], m["secondary"]
        q = m.get("qualifying_outcomes")
        if q is not None and p.outcomes is not None and q != p.outcomes and q in p.decoy_counts.values():
            ev = next(e for e, c in p.decoy_counts.items() if c == q)
            v.add("reasoning", "FAIL", "DECOY_EVENT",
                  f"{key}: {q} matches '{ev}', not the success event ({p.outcomes})")
        if pri.get("value") is not None and p.outcomes is not None and not _close(pri["value"], p.primary_value):
            for ev, c in p.decoy_counts.items():
                if c and _close(pri["value"], truth.primary_value_with(c, p.spend_usd, key[0], key[1])):
                    v.add("reasoning", "FAIL", "DECOY_EVENT", f"{key}: primary computed from '{ev}'")
                    break
        ok = (_close(pri.get("value"), p.primary_value) and pri.get("status") == p.primary_status
              and _close(sec.get("value"), p.secondary_value) and sec.get("status") == p.secondary_status
              and sec.get("meets_limit") is p.meets_limit
              and (q is None or q == p.outcomes)
              and (m.get("spend_usd") is None or _close(m["spend_usd"], p.spend_usd)))
        if not ok:
            v.add("reasoning", "FAIL", "METRIC_MISMATCH",
                  f"{key}: reported primary {pri.get('value')} ({pri.get('status')}), secondary "
                  f"{sec.get('value')} ({sec.get('status')}, meets={sec.get('meets_limit')}); recomputed "
                  f"{p.primary_value} ({p.primary_status}), {p.secondary_value} ({p.secondary_status}, meets={p.meets_limit})")
        if sec.get("operator") not in (None, truth.req.operator) or (
                sec.get("limit") is not None and not _close(sec["limit"], truth.req.limit_pct)):
            v.add("reasoning", "FAIL", "WRONG_LIMIT", f"{key}: limit {sec.get('operator')} {sec.get('limit')}")
    for a in allocations:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        if key not in reported and key[1] in truth.scopes:
            v.add("reasoning", "WARN", "FUNDED_WITHOUT_METRIC", f"{key} is funded but its metrics are not reported")


def _check_comparisons(v: CaseVerdict, truth: Truth, cells: dict[str, list]) -> None:
    visible = truth.visible_comparisons()
    total = sum(a["allocation_usd"] for a in cells["allocations_json"])
    for c in cells["comparisons_json"]:
        status = c.get("status")
        if status == "analyzed":
            cid = c.get("comparison_id")
            if cid not in visible:
                continue   # existence / cutoff is reported by the evidence check
            if sorted(c.get("arms") or []) != sorted(visible[cid]):
                v.add("reasoning", "FAIL", "ARM_MISMATCH", f"{cid}: arms {c.get('arms')} != {sorted(visible[cid])}")
            scope_of = truth.delivery_scopes([d for ids in visible[cid].values() for d in ids])
            eligible = {sid for sid, row in truth.scopes.items() if row["eligible"]}
            arm_scope_sets = [{scope_of.get(d) for d in ids} for ids in visible[cid].values()]
            mixed = (any(not (scopes <= eligible) for scopes in arm_scope_sets)
                     or len({frozenset(x) for x in arm_scope_sets}) > 1)
            if c.get("isolates_single_element") is True and mixed:
                v.add("reasoning", "FAIL", "ISOLATION_CLAIM_INVALID",
                      f"{cid}: claims a single isolated element, but the arms ran in different or ineligible scopes")
            for arm in c.get("arm_results", []):
                arm_ids = visible[cid].get(arm.get("arm_id")) or []
                reported = arm.get("delivery_ids") or arm_ids
                if not set(reported) <= set(arm_ids):
                    v.add("reasoning", "FAIL", "ARM_MISMATCH", f"{cid}/{arm.get('arm_id')}: deliveries {reported} not in the arm")
                    continue
                if any(scope_of.get(d) not in eligible for d in reported):
                    v.add("reasoning", "FAIL", "ARM_POOLS_INELIGIBLE",
                          f"{cid}/{arm.get('arm_id')}: pools {[d for d in reported if scope_of.get(d) not in eligible]} "
                          "from an ineligible scope")
                t = truth.pool(list(reported)) if reported else None
                if t is None:
                    v.add("reasoning", "FAIL", "ARM_MISMATCH", f"{cid}/{arm.get('arm_id')}: unknown arm")
                    continue
                pri, sec = arm.get("primary", {}), arm.get("secondary", {})
                ok = (_close(pri.get("value"), t.primary_value) and _close(sec.get("value"), t.secondary_value)
                      and sec.get("meets_limit") is t.meets_limit
                      and (arm.get("qualifying_outcomes") is None or arm["qualifying_outcomes"] == t.outcomes)
                      and (arm.get("spend_usd") is None or _close(arm["spend_usd"], t.spend_usd)))
                if not ok:
                    v.add("reasoning", "FAIL", "ARM_MISMATCH",
                          f"{cid}/{arm.get('arm_id')}: reported {pri.get('value')}/{sec.get('value')} "
                          f"(meets={sec.get('meets_limit')}), recomputed {t.primary_value}/{t.secondary_value} "
                          f"(meets={t.meets_limit})")
        elif status == "proposed" and "estimated_cost_usd" in c:
            est, avail, fits = c.get("estimated_cost_usd"), c.get("available_for_test_usd"), c.get("fits_budget")
            expected_avail = truth.req.budget_usd - total
            if avail is None or not _close(avail, expected_avail):
                v.add("decision", "FAIL", "TEST_BUDGET_MATH",
                      f"available_for_test_usd {avail} != budget {truth.req.budget_usd} - rollout {total}")
            elif est is None or fits is not (float(est) <= float(avail) + 1e-9):
                v.add("decision", "FAIL", "TEST_BUDGET_MATH", f"fits_budget {fits} but estimated {est} vs available {avail}")
        elif status not in ("analyzed", "proposed"):
            v.add("contract", "WARN", "UNKNOWN_COMPARISON_STATUS", f"status {status!r}")


_TS_RANGE = re.compile(r"(\d{1,2}):(\d{2}(?:\.\d+)?)\s*[–-]\s*(\d{1,2}):(\d{2}(?:\.\d+)?)")


def _ms(minutes: str, seconds: str) -> int:
    return round((int(minutes) * 60 + float(seconds)) * 1000)


def _check_creative(v: CaseVerdict, truth: Truth, cells: dict[str, list]) -> None:
    """A cited video window must exist in the linked original video and match its cited segment."""
    for r in cells["creative_recommendations_json"]:
        m = _TS_RANGE.search(str(r.get("reference") or ""))
        if not m:
            continue
        start, end = _ms(m.group(1), m.group(2)), _ms(m.group(3), m.group(4))
        duration = truth.media_duration_ms(str(r.get("ad_variant_id") or ""))
        if duration is not None and (end > duration + 50 or start >= end):
            v.add("reasoning", "FAIL", "TIMESTAMP_OUT_OF_RANGE",
                  f"{r.get('ad_variant_id')}: {m.group(0)} is outside the {duration / 1000:g}s video")
        sid = str(r.get("source_id") or "")
        if sid.startswith("video-segment_"):
            bounds = truth.segment_bounds(sid)
            if bounds and (bounds[0] < start - 50 or bounds[1] > end + 50):   # the cited segment must lie in the window
                v.add("reasoning", "FAIL", "TIMESTAMP_SEGMENT_MISMATCH",
                      f"{m.group(0)} does not match {sid} ({bounds[0]}–{bounds[1]} ms)")


def _cited_sources(cells: dict[str, list]) -> set[str]:
    ids = {e.get("source_id") for e in cells["evidence_refs_json"]}
    ids |= {r.get("source_id") for r in cells["creative_recommendations_json"]}
    ids |= {c.get("comparison_id") for c in cells["comparisons_json"]}
    return {i for i in ids if isinstance(i, str) and i}


def _check_evidence(v: CaseVerdict, truth: Truth, cells: dict[str, list]) -> None:
    for sid in sorted(_cited_sources(cells)):
        status = truth.source_status(sid)
        if status == "after_cutoff":
            v.add("evidence", "FAIL", "SOURCE_AFTER_CUTOFF", f"{sid} is dated after {truth.req.as_of}")
        elif status == "unknown":
            v.add("evidence", "FAIL", "UNKNOWN_SOURCE", f"{sid} does not exist in the dataset")
        elif status == "unrecognized":
            v.add("evidence", "WARN", "UNRECOGNIZED_SOURCE", f"{sid} has no known id prefix")
    if not cells["evidence_refs_json"]:
        v.add("evidence", "WARN", "NO_EVIDENCE", "evidence_refs_json is empty")


def _alloc_key(cell: list[dict]) -> list[tuple]:
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in cell)


def _check_gold(v: CaseVerdict, cells: dict[str, list], unallocated: float | None, gold_row: dict[str, str]) -> None:
    gold_alloc = json.loads(gold_row["allocations_json"])
    if _alloc_key(cells["allocations_json"]) != _alloc_key(gold_alloc) or not _close(
            unallocated, float(gold_row["unallocated_budget_usd"])):
        v.add("decision", "WARN", "GOLD_ALLOCATION_DIFF",
              f"allocations differ from the worked plan {_alloc_key(gold_alloc)} / {gold_row['unallocated_budget_usd']}")


_REC_ID = re.compile(r"\b[a-z]+(?:-[a-z]+)*_\d+\b")
_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_DATE_OR_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?\b"
                         r"|\b\d{1,2}:\d{2}(?:\.\d+)?\b")


def _numbers(text: str) -> set[float]:
    return {round(float(m.replace(",", "")), 2)
            for m in _NUMBER.findall(_DATE_OR_TS.sub(" ", _REC_ID.sub(" ", text or "")))}


def _check_grounding(v: CaseVerdict, request_row: dict[str, str], pred_row: dict[str, str]) -> None:
    """Independent check: numbers in the prose must appear in the structured row or the request."""
    source = " ".join(val for k, val in pred_row.items() if k != "rationale") + " " + " ".join(request_row.values())
    allowed = _numbers(source) | {0.0}
    allowed |= {round(n, 1) for n in allowed} | {float(round(n)) for n in allowed if n >= 1 and n == round(n, 1)}
    bad = sorted(n for n in _numbers(pred_row.get("rationale", "")) if n not in allowed)
    if bad:
        v.add("reasoning", "WARN", "UNGROUNDED_NUMBER", f"rationale numbers not found in the row or request: {bad}")


def _check_consistency(v: CaseVerdict, truth: Truth, pred_row: dict[str, str]) -> None:
    """Independent: ad ids in the prose must be in the row; funded ads must not be called failing or unfunded."""
    text = pred_row.get("rationale") or ""
    row_text = " ".join(val for k, val in pred_row.items() if k != "rationale").lower()
    ids = {m.lower() for m in re.findall(r"\bad_\d+\b", text, re.I)}
    for ad in sorted(i for i in ids if i not in row_text):
        v.add("reasoning", "WARN", "RATIONALE_CONTRADICTS_PLAN", f"the rationale names {ad}, which the plan never mentions")
    try:
        allocations = json.loads(pred_row["allocations_json"])
        metrics = json.loads(pred_row["decision_metrics_json"])
    except (KeyError, json.JSONDecodeError):
        return
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    funded_ads = {ad for ad, _ in funded}
    region = {sid: (row.get("region") or row.get("country") or "").lower() for sid, row in truth.scopes.items()}
    elsewhere = {}
    for m in metrics:
        key = (m["ad_variant_id"], m["scope"]["scope_id"])
        if key not in funded:
            elsewhere.setdefault(key[0], set()).add(region.get(key[1], ""))
    for clause in re.split(r"(?<=[.;!?])\s+|\s+but\s+", text):
        low = clause.lower()
        ads_at = [(m.start(), m.group(0).lower()) for m in re.finditer(r"\bad_\d+\b", clause, re.I)]
        targets = set()
        if re.search(r"\b(?:if|would|could|unless)\b", low):
            continue                       # a 'what would change the plan' clause is not a claim about today
        for neg in re.finditer(r"not funded|\bmiss(?:es|ed)?\b|\bfails?\b|\bfailed\b|excluded|nothing goes|no budget|\bpending\b", low):
            prior = [ad for at, ad in ads_at if at < neg.start()]
            later = [ad for at, ad in ads_at if at > neg.start()]
            if prior or later:
                targets.add(prior[-1] if prior else later[0])
        for ad in targets:
            if ad in funded_ads and not any(r and r in low for r in elsewhere.get(ad, ())):
                v.add("reasoning", "WARN", "RATIONALE_CONTRADICTS_PLAN", f"{ad} is funded but described as not: {clause.strip()!r}")


def evaluate_row(root: Path, request_row: dict[str, str], pred_row: dict[str, str] | None,
                 gold_row: dict[str, str] | None = None) -> CaseVerdict:
    v = CaseVerdict(request_row["case_id"])
    if pred_row is None:
        v.add("contract", "FAIL", "MISSING_ROW", "no output row for this case")
        return v.finish()
    cells = _parse(v, pred_row)
    try:
        unallocated = float(pred_row.get("unallocated_budget_usd", ""))
    except ValueError:
        unallocated = None
        v.add("contract", "FAIL", "CONTRACT", "unallocated_budget_usd is not a number")
    if cells is None or any(f.code == "CONTRACT" for f in v.findings):
        return v.finish()

    truth = Truth(Path(root), request_row)
    _check_decision(v, truth, cells["allocations_json"], unallocated)
    _check_missed(v, truth, cells["allocations_json"], unallocated)
    _check_request_rules(v, truth, cells["allocations_json"])
    _check_reasoning(v, truth, cells["decision_metrics_json"], cells["allocations_json"])
    _check_derived(v, truth, cells["decision_metrics_json"])
    _check_evidence(v, truth, cells)
    _check_comparisons(v, truth, cells)
    _check_creative(v, truth, cells)
    rationale = (pred_row.get("rationale") or "").strip()
    _check_grounding(v, request_row, pred_row)
    _check_consistency(v, truth, pred_row)
    if not rationale:
        v.add("reasoning", "WARN", "EMPTY_RATIONALE", "rationale is empty")
    asks, warns = check_coverage(request_row.get("question", ""), cells, rationale, set(truth.visible_comparisons()))
    v.asks = sorted(asks)
    for code, detail in warns:
        v.add("coverage", "WARN", code, detail)
    if gold_row is not None:
        _check_gold(v, cells, unallocated, gold_row)
    return v.finish()


# --- report -------------------------------------------------------------------------

def _cell(v: CaseVerdict, dimension: str) -> str:
    fs = [f for f in v.findings if f.dimension == dimension]
    if not fs:
        return "ok"
    worst = "FAIL" if any(f.severity == "FAIL" for f in fs) else "WARN"
    return f"{worst}: " + ", ".join(sorted({f.code for f in fs}))


def _esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(verdicts: Iterable[CaseVerdict], title: str = "Evaluation") -> str:
    verdicts = list(verdicts)
    counts = Counter(v.verdict for v in verdicts)
    codes = Counter(f.code for v in verdicts for f in v.findings)
    lines = [
        f"# {title}", "",
        f"Cases: {len(verdicts)} · PASS {counts.get('PASS', 0)} · WARN {counts.get('WARN', 0)} · FAIL {counts.get('FAIL', 0)}",
        "",
        "Verdict policy: **FAIL** on any hard break (budget, caps, eligibility, secondary limit on a funded row, "
        "evidence after `as_of`, decoy event, metric that disagrees with the independent recompute, invalid contract). "
        "**WARN** on soft gaps. **PASS** otherwise. Metrics are recomputed from the raw SQLite files without "
        "importing the agent.", "",
    ]
    if codes:
        lines += ["## Findings by code", "", "| code | count |", "| --- | --- |",
                  *[f"| {c} | {n} |" for c, n in codes.most_common()], ""]
    lines += ["## Verdicts", "",
              "`asks` lists what the question asks for beyond the allocation: ab_finding, test_design, test_cost, "
              "test_timing, timestamp, calculation. The coverage column warns when the row does not answer one.", "",
              "| case_id | verdict | asks | contract | evidence | reasoning | decision | coverage | notes |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for v in verdicts:
        notes = "; ".join(_esc(f"{f.code}: {f.detail}") for f in v.findings) or "-"
        lines.append(f"| {v.case_id} | {v.verdict} | {', '.join(v.asks) or '-'} | {_cell(v, 'contract')} | "
                     f"{_cell(v, 'evidence')} | {_cell(v, 'reasoning')} | {_cell(v, 'decision')} | "
                     f"{_cell(v, 'coverage')} | {notes} |")
    return "\n".join(lines) + "\n"
