"""T4: evaluator checks for comparisons and question coverage.

Coverage = what the question asks for (A/B finding, test design, test cost,
test timing, video timestamp, extra calculation) and whether the row answers it.
The detector is calibrated on the worked samples: the gold rows must raise no
coverage warning, and an agent row stripped of an answer must.
"""
import csv
import json
import re

import pytest

from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import to_row
from evaluation.coverage import detect_asks
from evaluation.verdicts import evaluate_row, render_markdown

COVERAGE_CODES = {"MISSING_AB_FINDING", "MISSING_TEST_DESIGN", "MISSING_TEST_COST", "MISSING_TEST_TIMING",
                  "MISSING_TIMESTAMP", "MISSING_CALCULATION"}


@pytest.fixture(scope="module")
def requests_(dataset_root):
    with open(dataset_root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


@pytest.fixture(scope="module")
def gold(dataset_root):
    with open(dataset_root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def _agent_row(root, case_id):
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == case_id)
    return to_row(plan_case(Dataset(root), req))


def _codes(v):
    return {f.code for f in v.findings}


# --- the ask detector ---------------------------------------------------------------

@pytest.mark.parametrize("case_id,expected", [
    ("case_01", {"test_design", "timestamp"}),
    ("case_34", {"test_design", "timestamp"}),
    ("case_636", {"test_design", "test_cost"}),
    ("case_637", {"test_design", "test_cost"}),
    ("case_32", {"test_design"}),
    ("case_05", {"calculation"}),
    ("case_21", {"calculation"}),
    ("case_02", set()),
])
def test_detects_what_the_question_asks_for(requests_, case_id, expected):
    assert expected <= detect_asks(requests_[case_id]["question"])


def test_stress_test_wording_is_a_calculation_not_a_test_design(requests_):
    asks = detect_asks(requests_["case_08"]["question"])     # "stress-test its reviewed return rate"
    assert "calculation" in asks and "test_design" not in asks


def test_test_whether_is_not_a_test_design(requests_):
    assert "test_design" not in detect_asks(requests_["case_28"]["question"])


def test_timing_ask_needs_a_result_date():
    q = "Price the London video experiment from the signed production note and say whether both arms can settle by December 13."
    assert {"test_design", "test_cost", "test_timing"} <= detect_asks(q)


# --- calibration: gold rows answer everything they are asked ---------------------------

def test_gold_rows_raise_no_coverage_warning(dataset_root, requests_, gold):
    leaks = {}
    for cid, req in requests_.items():
        codes = _codes(evaluate_row(dataset_root, req, gold[cid])) & COVERAGE_CODES
        if codes:
            leaks[cid] = codes
    assert leaks == {}


# --- missing answers are flagged --------------------------------------------------

def test_missing_ab_finding_and_test_design_are_warned(dataset_root, requests_):
    row = {**_agent_row(dataset_root, "case_01"), "comparisons_json": "[]"}
    v = evaluate_row(dataset_root, requests_["case_01"], row)
    assert {"MISSING_AB_FINDING", "MISSING_TEST_DESIGN"} <= _codes(v)
    assert v.verdict == "WARN"


def test_incomplete_test_design_is_warned(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_01")
    comps = [dict(c, decision_rule="") if c["status"] == "proposed" else c for c in json.loads(row["comparisons_json"])]
    v = evaluate_row(dataset_root, requests_["case_01"], {**row, "comparisons_json": json.dumps(comps)})
    assert "INCOMPLETE_TEST_DESIGN" in _codes(v)


def test_missing_test_cost_is_warned(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_636")
    comps = [{k: v for k, v in c.items() if k not in ("estimated_cost_usd", "available_for_test_usd", "fits_budget")}
             for c in json.loads(row["comparisons_json"])]
    assert "MISSING_TEST_COST" in _codes(evaluate_row(dataset_root, requests_["case_636"],
                                                      {**row, "comparisons_json": json.dumps(comps)}))


def test_missing_timestamp_is_warned(dataset_root, requests_):
    row = {**_agent_row(dataset_root, "case_34"), "creative_recommendations_json": "[]"}
    assert "MISSING_TIMESTAMP" in _codes(evaluate_row(dataset_root, requests_["case_34"], row))


def test_missing_calculation_is_warned(dataset_root, requests_):
    row = {**_agent_row(dataset_root, "case_05"), "rationale": "Fund the two cheapest placements."}
    assert "MISSING_CALCULATION" in _codes(evaluate_row(dataset_root, requests_["case_05"], row))


# --- hard checks on comparisons -----------------------------------------------------

def test_test_budget_arithmetic_must_hold(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_637")
    comps = [dict(c, fits_budget=True) if c["status"] == "proposed" else c for c in json.loads(row["comparisons_json"])]
    v = evaluate_row(dataset_root, requests_["case_637"], {**row, "comparisons_json": json.dumps(comps)})
    assert "TEST_BUDGET_MATH" in _codes(v) and v.verdict == "FAIL"


def test_available_for_test_must_be_budget_minus_rollout(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_636")
    comps = [dict(c, available_for_test_usd=150) if c["status"] == "proposed" else c
             for c in json.loads(row["comparisons_json"])]
    assert "TEST_BUDGET_MATH" in _codes(evaluate_row(dataset_root, requests_["case_636"],
                                                     {**row, "comparisons_json": json.dumps(comps)}))


def test_tampered_arm_result_fails(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_01")
    comps = json.loads(row["comparisons_json"])
    for c in comps:
        for arm in c.get("arm_results", []):
            if arm["arm_id"] == "arm_01":
                arm["secondary"]["value"] = 8.0
                arm["secondary"]["meets_limit"] = True
    v = evaluate_row(dataset_root, requests_["case_01"], {**row, "comparisons_json": json.dumps(comps)})
    assert "ARM_MISMATCH" in _codes(v) and v.verdict == "FAIL"


def test_unknown_or_future_comparison_id_fails(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_01")
    comps = json.loads(row["comparisons_json"]) + [{"status": "analyzed", "comparison_id": "ab-test_999",
                                                    "arms": ["arm_01", "arm_02"], "varied": ["x"],
                                                    "held_fixed": ["y"], "finding": "z"}]
    assert "UNKNOWN_SOURCE" in _codes(evaluate_row(dataset_root, requests_["case_01"],
                                                   {**row, "comparisons_json": json.dumps(comps)}))


# --- the agent's own rows ---------------------------------------------------------

@pytest.mark.parametrize("case_id", ["case_01", "case_32", "case_636", "case_637"])
def test_agent_comparisons_have_no_hard_failures(dataset_root, requests_, case_id):
    v = evaluate_row(dataset_root, requests_[case_id], _agent_row(dataset_root, case_id))
    assert v.verdict != "FAIL", [f for f in v.findings if f.severity == "FAIL"]


def test_report_lists_the_asks_per_case(dataset_root, requests_):
    v = evaluate_row(dataset_root, requests_["case_636"], _agent_row(dataset_root, "case_636"))
    md = render_markdown([v])
    line = next(l for l in md.splitlines() if l.startswith("| case_636 |"))
    assert "test_design" in line and "test_cost" in line
    assert re.search(r"\| asks \|", md)


def test_describing_a_past_tests_arms_is_not_a_test_design_ask():
    q = ("The Panchvati, Nashik Amul parlour needs a rollout decision. Both arms use the same storefront image. "
         "What can go live, and what did the historical test isolate?")
    assert "test_design" not in detect_asks(q)


# --- T7c: the evaluator checks arm pooling and isolation claims on its own ---------------------

def _full_row(root, case_id):
    req = next(r for r in load_requests(root / "marketing_requests.csv") if r.case_id == case_id)
    with open(root / "marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)
    return req_row, to_row(plan_case(Dataset(root), req))


def test_false_isolation_claim_fails(dataset_root):
    req_row, row = _full_row(dataset_root, "case_219")
    comps = json.loads(row["comparisons_json"])
    for c in comps:
        if c["status"] == "analyzed":
            c["isolates_single_element"] = True
    v = evaluate_row(dataset_root, req_row, {**row, "comparisons_json": json.dumps(comps)})
    assert "ISOLATION_CLAIM_INVALID" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_arm_pooling_an_ineligible_delivery_fails(dataset_root):
    req_row, row = _full_row(dataset_root, "case_219")
    comps = json.loads(row["comparisons_json"])
    for c in comps:
        for arm in c.get("arm_results", []):
            if arm["arm_id"] == "arm_02":                       # the old, mixed pool
                arm["delivery_ids"] = ["delivery_540", "delivery_541"]
                arm["primary"]["value"], arm["secondary"]["value"] = 4.58, 9.38
                arm["spend_usd"], arm["qualifying_outcomes"] = 880.16, 192
    v = evaluate_row(dataset_root, req_row, {**row, "comparisons_json": json.dumps(comps)})
    assert "ARM_POOLS_INELIGIBLE" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_agent_case219_comparison_passes_the_evaluator(dataset_root):
    req_row, row = _full_row(dataset_root, "case_219")
    v = evaluate_row(dataset_root, req_row, row)
    assert not [f for f in v.findings if f.severity == "FAIL"], v.findings


# --- T7d: an independent decision check -------------------------------------------------------

def _fund_nothing(row, budget):
    return {**row, "allocations_json": "[]", "unallocated_budget_usd": str(budget)}


def test_fund_nothing_fails_when_a_qualifying_candidate_has_room(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_01")
    v = evaluate_row(dataset_root, requests_["case_01"], _fund_nothing(row, 180))
    assert "MISSED_CANDIDATE" in _codes(v) and v.verdict == "FAIL"


def test_fund_nothing_is_right_when_nothing_qualifies(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_13")          # gold also funds nothing here
    v = evaluate_row(dataset_root, requests_["case_13"], _fund_nothing(row, 200))
    assert "MISSED_CANDIDATE" not in _codes(v)


def test_underfunding_a_candidate_with_room_fails(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_01")
    allocs = [dict(a, allocation_usd=50) if a["scope"]["scope_id"] == "scope_110" else a
              for a in json.loads(row["allocations_json"])]               # $50 of the $55 ad limit
    bad = {**row, "allocations_json": json.dumps(allocs), "unallocated_budget_usd": "20"}
    v = evaluate_row(dataset_root, requests_["case_01"], bad)
    assert "MISSED_CANDIDATE" in _codes(v)


def test_gold_and_agent_rows_have_no_hard_findings(dataset_root, requests_, gold):
    for cid, req in requests_.items():
        for label, row in (("gold", gold[cid]), ("agent", _agent_row(dataset_root, cid))):
            fails = [f for f in evaluate_row(dataset_root, req, row).findings if f.severity == "FAIL"]
            assert not fails, (label, cid, fails)


def test_template_wording_does_not_answer_a_calculation_ask(dataset_root, requests_):
    row = _agent_row(dataset_root, "case_21")       # asks for a percentage-point cushion
    rationale = ("Fund ad_92 in California and ad_94 in New York; each stays within the return rate limit "
                 "(at or below 10%). Not funded: ad_91 misses the limit at 12%; ad_93 misses the limit at 15%.")
    v = evaluate_row(dataset_root, requests_["case_21"], {**row, "rationale": rationale})
    assert "MISSING_CALCULATION" in _codes(v)


def test_a_decimal_point_does_not_end_the_answer_sentence():
    from evaluation.coverage import check_coverage
    q = "The client needs net contribution from retained orders."
    _, warns = check_coverage(q, {"comparisons_json": [], "creative_recommendations_json": []},
                              "Fund ad_123 in New York ($155 at $785.86 net value).", set())
    assert "MISSING_CALCULATION" not in {c for c, _ in warns}
