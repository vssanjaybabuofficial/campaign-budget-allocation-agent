"""T8: the closed calculator for question-specific figures, checked against the worked answers."""
import csv
import json
import math

import pytest

from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import to_row
from evaluation.verdicts import evaluate_row

SAMPLES = "sample_marketing_requests.csv"


def _plan(root, case_id):
    req = next(r for r in load_requests(root / SAMPLES) if r.case_id == case_id)
    return plan_case(Dataset(root), req)


def _derived(plan, name):
    """{(ad, scope): value} of one derived figure (the same ad can be funded in two scopes)."""
    return {(m.ad_variant_id, m.scope_id): m.extra["derived"][name] for m in plan.decision_metrics
            if name in m.extra.get("derived", {})}


def _proposal(plan):
    return next(c for c in plan.comparisons if c["status"] == "proposed")


def test_outcomes_per_100_dollars_case05(dataset_root):
    assert sorted(_derived(_plan(dataset_root, "case_05"), "outcomes_per_100_usd").values()) == [28.57, 41.51]


def test_point_cushion_to_the_limit_case21(dataset_root):
    assert sorted(_derived(_plan(dataset_root, "case_21"), "limit_cushion_pp").values()) == [4.12, 4.44]


def test_one_more_adverse_event_case08(dataset_root):
    assert list(_derived(_plan(dataset_root, "case_08"), "rate_after_one_more_adverse_pct").values()) == [12.5]


def test_one_fewer_success_on_a_floor_metric_case25(dataset_root):
    assert list(_derived(_plan(dataset_root, "case_25"), "rate_after_one_more_adverse_pct").values()) == [92.0]


def test_net_value_per_dollar_case12(dataset_root):
    assert sorted(_derived(_plan(dataset_root, "case_12"), "net_value_per_dollar").values()) == [4.7, 5.39]


def test_value_at_stake_if_one_order_is_reversed_case27(dataset_root):
    values = _derived(_plan(dataset_root, "case_27"), "net_impact_one_reversal_usd").values()
    assert values and all(v == -42 for v in values)


def test_share_of_funnel_starts_case20(dataset_root):
    shares = _derived(_plan(dataset_root, "case_20"), "outcome_share")
    assert sorted((s["outcomes"], s["of"]) for s in shares.values()) == [(18, 52), (20, 37)]


def test_attendance_as_the_complement_of_no_shows_case18(dataset_root):
    rates = _derived(_plan(dataset_root, "case_18"), "complement_counts")
    assert sorted((r["count"], r["of"]) for r in rates.values()) == [(12, 13), (13, 14)]


@pytest.mark.parametrize("case_id,room", [("case_10", 3), ("case_31", 7)])
def test_room_if_more_money_arrives(dataset_root, case_id, room):
    assert room in _derived(_plan(dataset_root, case_id), "room_usd").values()


def test_test_shortfall_case637(dataset_root):
    d = _proposal(_plan(dataset_root, "case_637"))["derived"]
    assert (d["shortfall_usd"], d["affordable_per_arm_usd"]) == (20, 15)


def test_test_spare_case636(dataset_root):
    assert _proposal(_plan(dataset_root, "case_636"))["derived"]["spare_usd"] == 10


def test_volume_leaders_gap_to_the_floor_case11(dataset_root):
    plan = _plan(dataset_root, "case_11")
    leader = next(m for m in plan.decision_metrics if m.extra.get("derived", {}).get("volume_leader"))
    assert leader.extra["derived"]["limit_cushion_pp"] == -12.0          # 80% against a 92% floor


def test_max_tolerable_count_case03(dataset_root):
    plan = _plan(dataset_root, "case_03")
    (m,) = [m for m in plan.decision_metrics if "max_tolerable_count" in m.extra.get("derived", {})]
    den = m.extra["derived"]["reviewed"]
    assert m.extra["derived"]["max_tolerable_count"] == math.floor(m.secondary.limit * den / 100 + 1e-9)


# --- the figures reach the prose, and the evaluator checks them on its own ------------------

def _req_row(root, case_id):
    with open(root / SAMPLES, newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)


CALC_CASES = ["case_05", "case_08", "case_10", "case_11", "case_12", "case_18", "case_20", "case_21",
              "case_25", "case_27", "case_31", "case_636", "case_637"]


@pytest.mark.parametrize("case_id", CALC_CASES)
def test_no_llm_rows_answer_the_calculation_asks(dataset_root, case_id):
    row = to_row(_plan(dataset_root, case_id))
    v = evaluate_row(dataset_root, _req_row(dataset_root, case_id), row)
    assert "MISSING_CALCULATION" not in {f.code for f in v.findings}, row["rationale"]
    assert v.verdict != "FAIL"


def test_evaluator_fails_a_wrong_derived_figure(dataset_root):
    row = to_row(_plan(dataset_root, "case_21"))
    metrics = json.loads(row["decision_metrics_json"])
    for m in metrics:
        if "limit_cushion_pp" in m.get("derived", {}):
            m["derived"]["limit_cushion_pp"] += 1.5
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_21"), {**row, "decision_metrics_json": json.dumps(metrics)})
    assert "DERIVED_MISMATCH" in {f.code for f in v.findings} and v.verdict == "FAIL"
