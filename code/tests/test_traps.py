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


# --- worst-case bounds on an unresolved cohort (twin trap: case_642 vs case_643) ----------------

def _pair(plan, ad):
    return next(m for m in plan.decision_metrics if m.ad_variant_id == ad)


def test_worst_case_within_the_limit_makes_the_pending_variant_fundable(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_642"))     # 0 known + 2 unresolved of 100
    m = _pair(plan, "ad_191")
    assert (m.secondary.value, m.secondary.status, m.secondary.meets_limit) == (2.0, "projected", True)
    assert {k: m.extra["derived"][k] for k in ("best_case_rate_pct", "worst_case_rate_pct", "max_additional_adverse")} \
        == {"best_case_rate_pct": 0.0, "worst_case_rate_pct": 2.0, "max_additional_adverse": 2}
    assert "ad_191" in {a.ad_variant_id for a in plan.allocations}


def test_worst_case_over_the_limit_keeps_it_unfunded(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_643"))     # 1 known + 2 unresolved of 100
    m = _pair(plan, "ad_191")
    assert (m.secondary.value, m.secondary.meets_limit) == (3.0, False)
    assert m.extra["derived"]["best_case_rate_pct"] == 1.0
    assert "ad_191" not in {a.ad_variant_id for a in plan.allocations}


@pytest.mark.parametrize("case_id", ["case_642", "case_643"])
def test_worst_case_rows_pass_the_independent_evaluator(dataset_root, case_id):
    v = evaluate_row(dataset_root, _req_row(dataset_root, case_id), to_row(plan_case(Dataset(dataset_root), _req(dataset_root, case_id))))
    assert v.verdict != "FAIL", [f for f in v.findings if f.severity == "FAIL"]
    assert "MISSING_CALCULATION" not in {f.code for f in v.findings}


# --- mutually exclusive test slots: the largest feasible one (case_433) ------------------------

def test_largest_feasible_slot_is_chosen(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_433"))
    (p,) = [c for c in plan.comparisons if c["status"] == "proposed"]
    assert (p["chosen_slot"], p["estimated_cost_usd"], p["result_date"], p["fits_deadline"], p["fits_budget"]) == \
        ("Accelerated", 22, "2026-02-25", True, True)
    standard = next(s for s in p["slots"] if s["slot"] == "Standard")
    assert (standard["result_date"], standard["fits_deadline"], standard["sample_feasible"]) == ("2026-02-26", False, True)


def test_slot_choice_passes_the_evaluator(dataset_root):
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_433"),
                     to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_433"))))
    assert not {"MISSING_TEST_TIMING", "TEST_BUDGET_MATH"} & {f.code for f in v.findings}


# --- remaining data-level traps, as mutated fixtures ---------------------------------------------

from tests.fixtures.mutate import mutate

SAMPLE = "sample_marketing_requests.csv"


def _amounts(root, case_id="case_01"):
    req = next(r for r in load_requests(root / SAMPLE) if r.case_id == case_id)
    return {(a.ad_variant_id, a.scope_id): a.allocation_usd for a in plan_case(Dataset(root), req).allocations}


def test_trap_rate_exactly_at_the_limit_is_funded(tmp_path):
    root = mutate(tmp_path / "ds", "secondary_reports.sqlite",       # Seattle video 3/30 = 10.0%, limit <= 10%
                  "UPDATE secondary_reports SET numerator=3 WHERE report_id='secondary-report_03'")
    assert ("ad_13", "scope_29") in _amounts(root)


def test_trap_funded_result_turned_pending_is_dropped(tmp_path):
    root = mutate(tmp_path / "ds", "secondary_reports.sqlite",
                  "UPDATE secondary_reports SET numerator=NULL, settles_on='2026-06-09' WHERE report_id='secondary-report_03'")
    assert ("ad_13", "scope_29") not in _amounts(root)


def test_trap_lowered_ad_limit_is_respected(tmp_path):
    root = mutate(tmp_path / "ds", "ad_limits.sqlite", "UPDATE ad_limits SET max_spend_usd=20 WHERE limit_id='ad-limit_01'")
    assert _amounts(root)[("ad_12", "scope_110")] == 20


# --- the catalog itself is consistent with the suite ---------------------------------------------

def test_trap_catalog_points_at_real_tests_and_samples(dataset_root):
    from pathlib import Path
    catalog = json.loads((Path(__file__).parent / "traps.json").read_text(encoding="utf-8"))
    tests_dir = Path(__file__).parent
    for trap, tests in catalog["types"].items():
        assert tests, trap
        for node in tests:
            file, name = node.split("::")
            assert f"def {name}(" in (tests_dir / file).read_text(encoding="utf-8"), node
    sample_ids = {r.case_id for r in load_requests(dataset_root / SAMPLE)}
    for case_id, types in catalog["samples"].items():
        assert case_id in sample_ids and set(types) <= set(catalog["types"]), case_id
