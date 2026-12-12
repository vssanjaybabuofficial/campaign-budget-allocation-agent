"""T9: trap logic — exclusive block/reservation options and the minimum-evidence rule."""
import csv
import dataclasses
import json
import re

import pytest

from agent.constraints import exclusive_options_mode, min_evidence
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


def _family(root):
    return [r for r in load_requests(root / FULL) if exclusive_options_mode(r)]


# --- exclusive options: whole blocks / reservations only -------------------------------------

def test_both_families_are_detected(dataset_root):
    modes = [exclusive_options_mode(r) for r in _family(dataset_root)]
    assert modes.count("block") == 10 and modes.count("reservation") == 10


def test_case54_books_one_whole_block_with_more_projected_outcomes(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_54"))
    assert [(a.ad_variant_id, a.allocation_usd) for a in plan.allocations] == [("ad_41", 150)]
    projected = {m.ad_variant_id: m.extra["derived"]["projected_outcomes"] for m in plan.decision_metrics}
    assert projected == {"ad_41": 11, "ad_42": 7}


def test_case59_books_the_reservation_with_the_higher_projected_net_value(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_59"))
    assert [(a.ad_variant_id, a.allocation_usd) for a in plan.allocations] == [("ad_101", 135)]
    nets = {m.ad_variant_id: m.extra["derived"]["projected_net_value_usd"] for m in plan.decision_metrics}
    # ad_102: 135 × 220 / 1024.2 = 28.998 → 28 whole outcomes; 28 × (6.30 − 0.55) − 135 = 26.00
    assert nets == {"ad_101": 46.65, "ad_102": 26.0}


def test_no_family_case_books_a_partial_or_second_option(dataset_root):
    ds = Dataset(dataset_root)
    for req in _family(dataset_root):
        ev = gather_evidence(ds, req)
        plan = plan_case(ds, req)
        assert len(plan.allocations) <= 1, req.case_id
        for a in plan.allocations:
            assert a.allocation_usd == ev.limit_for(a.scope_id, a.ad_variant_id).max_spend_usd, req.case_id


def test_reservation_with_no_positive_projected_value_leaves_money_open(dataset_root):
    req = dataclasses.replace(_req(dataset_root, "case_59"), incentive_cost_usd=50.0)   # every option now loses
    plan = plan_case(Dataset(dataset_root), req)
    assert plan.allocations == [] and plan.unallocated_budget_usd == req.budget_usd


def _partial_case54(root):
    req = _req(root, "case_54")
    plan = plan_case(Dataset(root), req)
    old = [AllocationOut("ad_42", "scope_336", 71), AllocationOut("ad_41", "scope_336", 89)]
    return req, dataclasses.replace(plan, allocations=old, unallocated_budget_usd=0)


def test_verifier_rejects_partial_and_multiple_blocks(dataset_root):
    req, old = _partial_case54(dataset_root)
    codes = {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), req), old)}
    assert "EXCLUSIVE_OPTION_RULE" in codes


def test_evaluator_fails_partial_blocks_independently(dataset_root):
    _, old = _partial_case54(dataset_root)
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_54"), to_row(old))
    assert "EXCLUSIVE_OPTION_RULE" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_agent_family_rows_pass_the_evaluator(dataset_root):
    ds = Dataset(dataset_root)
    for req in _family(dataset_root):
        v = evaluate_row(dataset_root, _req_row(dataset_root, req.case_id), to_row(plan_case(ds, req)))
        assert v.verdict != "FAIL", (req.case_id, [f for f in v.findings if f.severity == "FAIL"])


# --- minimum evidence ------------------------------------------------------------------------

def _min_evidence_case(root):
    return next(r for r in load_requests(root / FULL) if min_evidence(r))


def test_min_evidence_is_parsed(dataset_root):
    req = _min_evidence_case(dataset_root)
    assert min_evidence(req) == int(re.search(r"Require at least (\d+) confirmed", req.question).group(1))


def test_pairs_below_the_minimum_are_not_funded(dataset_root):
    req = _min_evidence_case(dataset_root)
    plan = plan_case(Dataset(dataset_root), req)
    funded_outcomes = [m.qualifying_outcomes for m in plan.decision_metrics
                       if (m.ad_variant_id, m.scope_id) in {(a.ad_variant_id, a.scope_id) for a in plan.allocations}]
    strict = dataclasses.replace(req, question=re.sub(r"at least \d+", f"at least {max(funded_outcomes) + 1}", req.question))
    assert plan_case(Dataset(dataset_root), strict).allocations == []


def test_verifier_and_evaluator_fail_funding_below_the_minimum(dataset_root):
    req = _min_evidence_case(dataset_root)
    plan = plan_case(Dataset(dataset_root), req)
    assert plan.allocations
    top = max(m.qualifying_outcomes for m in plan.decision_metrics)
    strict_q = re.sub(r"at least \d+", f"at least {top + 1}", req.question)
    strict = dataclasses.replace(req, question=strict_q)
    codes = {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), strict), plan)}
    assert "BELOW_MIN_EVIDENCE" in codes
    v = evaluate_row(dataset_root, {**_req_row(dataset_root, req.case_id), "question": strict_q}, to_row(plan))
    assert "BELOW_MIN_EVIDENCE" in {f.code for f in v.findings} and v.verdict == "FAIL"
