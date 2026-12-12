"""T2: the verifier rejects every kind of guardrail violation."""
import dataclasses

import pytest

from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import AllocationOut
from agent.tools import gather_evidence
from agent.verifier import verify_plan


@pytest.fixture(scope="module")
def case01(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    ds = Dataset(dataset_root)
    return gather_evidence(ds, req), plan_case(ds, req)


def _codes(ev, plan):
    return {v.code for v in verify_plan(ev, plan)}


def _with_allocs(plan, allocs, unallocated=None):
    total = sum(a.allocation_usd for a in allocs)
    return dataclasses.replace(plan, allocations=allocs,
                               unallocated_budget_usd=plan_budget(plan) - total if unallocated is None else unallocated)


def plan_budget(plan):
    return plan.unallocated_budget_usd + sum(a.allocation_usd for a in plan.allocations)


def test_agent_plan_for_case01_is_clean(case01):
    ev, plan = case01
    assert verify_plan(ev, plan) == []


def test_over_budget_is_rejected(case01):
    ev, plan = case01
    bad = _with_allocs(plan, [AllocationOut("ad_12", "scope_110", 55), AllocationOut("ad_13", "scope_29", 110),
                              AllocationOut("ad_12", "scope_110", 20)], unallocated=-5)
    assert "OVER_BUDGET" in _codes(ev, bad)


def test_unallocated_must_equal_budget_minus_total(case01):
    ev, plan = case01
    assert "UNALLOCATED_MISMATCH" in _codes(ev, dataclasses.replace(plan, unallocated_budget_usd=0))


def test_scope_from_another_case_is_rejected(case01):
    ev, plan = case01
    assert "SCOPE_NOT_IN_CASE" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_12", "scope_999", 10)]))


def test_over_scope_cap_is_rejected(case01):
    ev, plan = case01
    assert "OVER_SCOPE_CAP" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_13", "scope_29", 120)]))


def test_over_ad_limit_is_rejected(case01):
    ev, plan = case01
    assert "OVER_AD_LIMIT" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_12", "scope_110", 60)]))


def test_funding_an_ad_that_fails_the_secondary_limit_is_rejected(case01):
    ev, plan = case01
    assert "SECONDARY_NOT_MET" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_13", "scope_110", 50)]))


def test_funding_an_ad_with_pending_secondary_is_rejected(case01):
    ev, plan = case01
    assert "SECONDARY_NOT_MET" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_12", "scope_29", 50)]))


def test_fractional_allocation_is_rejected(case01):
    ev, plan = case01
    assert "NON_INTEGER_ALLOCATION" in _codes(ev, _with_allocs(plan, [AllocationOut("ad_13", "scope_29", 50.5)]))


def test_excluded_scope_is_rejected(case01):
    ev, plan = case01
    assert "SCOPE_EXCLUDED" in {v.code for v in verify_plan(ev, plan, excluded_scope_ids={"scope_110"})}


def test_citing_a_source_after_the_cutoff_is_rejected(case01):
    ev, plan = case01
    from agent.schema import EvidenceRef
    bad = dataclasses.replace(plan, evidence_refs=[*plan.evidence_refs,
                                                   EvidenceRef("secondary-report_05", "Seattle text settled 0/28")])
    assert "UNKNOWN_SOURCE" in _codes(ev, bad)


def test_metric_that_disagrees_with_recompute_is_rejected(case01):
    ev, plan = case01
    m0 = plan.decision_metrics[0]
    tampered = dataclasses.replace(m0, primary=dataclasses.replace(m0.primary, value=1.0))
    assert "METRIC_MISMATCH" in _codes(ev, dataclasses.replace(plan, decision_metrics=[tampered, *plan.decision_metrics[1:]]))
