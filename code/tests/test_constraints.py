"""T7a: constraints stated in the question text (shared caps) are enforced everywhere."""
import csv
import dataclasses
import json
import re
from datetime import date

import pytest

from agent.constraints import shared_caps
from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import AllocationOut, to_row
from agent.tools import gather_evidence
from agent.verifier import verify_plan
from evaluation.verdicts import evaluate_row

FULL = "marketing_requests.csv"


def _req(root, case_id, csv_name=FULL):
    return next(r for r in load_requests(root / csv_name) if r.case_id == case_id)


def _req_row(root, case_id):
    with open(root / FULL, newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)


# --- parsing ---------------------------------------------------------------------------

def test_shared_cap_uses_the_latest_value_effective_by_as_of(dataset_root):
    (cap,) = shared_caps(_req(dataset_root, "case_82"))
    assert cap.ad_ids == frozenset({"ad_135", "ad_136"})
    assert (cap.cap_usd, cap.effective_on) == (110.0, date(2026, 10, 5))


def test_a_cap_not_yet_effective_is_ignored(dataset_root):
    req = dataclasses.replace(_req(dataset_root, "case_82"), as_of=date(2026, 10, 1))
    (cap,) = shared_caps(req)
    assert (cap.cap_usd, cap.effective_on) == (133.0, date(2026, 9, 29))


def test_no_cap_statement_means_no_shared_cap(dataset_root):
    assert shared_caps(_req(dataset_root, "case_01", "sample_marketing_requests.csv")) == []


# --- enforcement ----------------------------------------------------------------------------

def test_case82_respects_the_shared_cap(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_82"))
    covered = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in {"ad_135", "ad_136"})
    assert covered <= 110
    assert "case_82" in {e.source_id for e in plan.evidence_refs}


def _shared_cap_cases(root):
    with open(root / FULL, newline="", encoding="utf-8") as fh:
        return [r["case_id"] for r in csv.DictReader(fh) if "shared cap covers" in r["question"]]


def test_no_plan_exceeds_a_stated_shared_cap(dataset_root):
    ds = Dataset(dataset_root)
    cases = _shared_cap_cases(dataset_root)
    assert len(cases) == 18
    for cid in cases:
        req = _req(dataset_root, cid)
        plan = plan_case(ds, req)
        for cap in shared_caps(req):
            covered = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in cap.ad_ids)
            assert covered <= cap.cap_usd, (cid, covered, cap.cap_usd)


def _old_case82_plan(root):
    req = _req(root, "case_82")
    plan = plan_case(Dataset(root), req)
    allocs = [AllocationOut("ad_135", "scope_1381", 72), AllocationOut("ad_136", "scope_1382", 53)]
    return req, dataclasses.replace(plan, allocations=allocs, unallocated_budget_usd=req.budget_usd - 125)


def test_verifier_rejects_a_plan_over_the_shared_cap(dataset_root):
    req, old = _old_case82_plan(dataset_root)
    codes = {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), req), old)}
    assert "OVER_SHARED_CAP" in codes


def test_evaluator_fails_a_plan_over_the_shared_cap_independently(dataset_root):
    _, old = _old_case82_plan(dataset_root)
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_82"), to_row(old))
    assert "OVER_SHARED_CAP" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_evaluator_shared_cap_parser_does_not_import_the_agent():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "evaluation" / "recompute.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+agent\b", text, re.M)


# --- T7b: per-unit value for net_value, and never funding a loss ---------------------------

from agent.constraints import unit_value
from agent.metrics import compute_pair_metrics


def _ev(root, case_id, csv_name=FULL):
    return gather_evidence(Dataset(root), _req(root, case_id, csv_name))


def test_unit_value_from_the_request_column_wins(dataset_root):
    ev = _ev(dataset_root, "case_12", "sample_marketing_requests.csv")
    value, source = unit_value(ev, "ad_53", "scope_101")
    assert value == ev.request.outcome_value_usd and source == "case_12"


def test_unit_value_from_dated_per_ad_terms_in_the_question(dataset_root):
    ev = _ev(dataset_root, "case_36")    # "$22 per qualifying unit for ad_09 and $25 for ad_11"
    assert unit_value(ev, "ad_09", None)[0] == 22.0
    assert unit_value(ev, "ad_11", None)[0] == 25.0


def test_unit_value_from_signed_limit_terms(dataset_root):
    ev = _ev(dataset_root, "case_59")    # "Contribution is $9.20 per qualifying order" (ad-limit_737)
    assert unit_value(ev, "ad_101", "scope_340") == (9.2, "ad-limit_737")


def test_no_value_anywhere_makes_net_value_unavailable(dataset_root):
    ev = _ev(dataset_root, "case_36")
    ev.request = dataclasses.replace(ev.request, question="Which product should lead?")
    pairs = compute_pair_metrics(ev)
    assert pairs and all(p.primary.status == "unavailable" and p.primary.value is None for p in pairs)


def test_case36_ranks_by_each_ads_own_value(dataset_root):
    pairs = {p.ad_id: p for p in compute_pair_metrics(_ev(dataset_root, "case_36"))}
    assert pairs["ad_09"].primary.value != pairs["ad_11"].primary.value    # no longer a tie on a $0 value


def test_case282_leaves_the_money_open_when_nothing_has_positive_value(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_282"))
    funded = {(a.ad_variant_id, a.scope_id) for a in plan.allocations}
    values = {(m.ad_variant_id, m.scope_id): m.primary.value for m in plan.decision_metrics}
    assert all(values.get(k) is not None and values[k] > 0 for k in funded)


def test_no_full_preview_row_funds_a_non_positive_net_value(dataset_root):
    ds = Dataset(dataset_root)
    for req in load_requests(dataset_root / FULL):
        if req.objective != "net_value":
            continue
        plan = plan_case(ds, req)
        values = {(m.ad_variant_id, m.scope_id): m.primary.value for m in plan.decision_metrics}
        for a in plan.allocations:
            v = values.get((a.ad_variant_id, a.scope_id))
            assert v is not None and v > 0, (req.case_id, a.ad_variant_id, v)


def test_net_value_samples_still_match_gold(dataset_root):
    with open(dataset_root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        gold = {r["case_id"]: r for r in csv.DictReader(fh)}
    norm = lambda cell: sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(cell))
    for cid in ["case_12", "case_27"]:
        row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, cid, "sample_marketing_requests.csv")))
        assert norm(row["allocations_json"]) == norm(gold[cid]["allocations_json"]), cid


def test_evaluator_fails_funding_a_loss(dataset_root):
    # With a $0.01 unit value every placement loses money; the agent's row (built on the real
    # signed terms) funds one, so the evaluator, resolving the value on its own, must FAIL it.
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_282")))
    assert json.loads(row["allocations_json"])
    req_row = {**_req_row(dataset_root, "case_282"), "outcome_value_usd": "0.01"}
    v = evaluate_row(dataset_root, req_row, row)
    assert v.verdict == "FAIL" and "NET_VALUE_NOT_POSITIVE" in {f.code for f in v.findings}


def test_evaluator_fails_funding_a_net_value_it_cannot_compute(dataset_root):
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_36")))
    req_row = {**_req_row(dataset_root, "case_36"), "question": "Which product should lead?"}   # no value anywhere
    v = evaluate_row(dataset_root, req_row, row)
    assert v.verdict == "FAIL" and "PRIMARY_NOT_CONFIRMED" in {f.code for f in v.findings}
