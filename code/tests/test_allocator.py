"""T2: the deterministic budget guardrail."""
import pytest

from agent.allocator import allocate
from agent.data import Dataset, load_requests
from agent.metrics import compute_pair_metrics
from agent.tools import gather_evidence
from tests.fixtures.mutate import mutate


def _case(root, case_id="case_01"):
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == case_id)
    ev = gather_evidence(Dataset(root), req)
    return ev, compute_pair_metrics(ev)


def _amounts(result):
    return {(a.ad_id, a.scope_id): a.amount_usd for a in result.allocations}


def test_case01_matches_gold_split(dataset_root):
    ev, pairs = _case(dataset_root)
    result = allocate(ev, pairs)
    assert _amounts(result) == {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110}
    assert result.unallocated_usd == 15


def test_ad_failing_secondary_limit_is_never_funded(dataset_root):
    ev, pairs = _case(dataset_root)
    assert ("ad_13", "scope_110") not in _amounts(allocate(ev, pairs))  # cheapest, but 12% > 10%


def test_pending_secondary_is_never_funded(dataset_root):
    ev, pairs = _case(dataset_root)
    assert ("ad_12", "scope_29") not in _amounts(allocate(ev, pairs))


def test_ad_limit_binds_below_scope_cap(dataset_root):
    ev, pairs = _case(dataset_root)
    a = next(a for a in allocate(ev, pairs).allocations if a.scope_id == "scope_110")
    assert (a.amount_usd, a.binding) == (55, "ad_limit")


def test_budget_binds_when_smaller_than_caps(dataset_root):
    import dataclasses
    ev, pairs = _case(dataset_root)
    ev.request = dataclasses.replace(ev.request, budget_usd=100.0)
    result = allocate(ev, pairs)
    assert _amounts(result) == {("ad_13", "scope_29"): 100}   # cheapest qualifying first
    assert result.unallocated_usd == 0


def test_amounts_are_whole_dollars_rounded_down(dataset_root):
    import dataclasses
    ev, pairs = _case(dataset_root)
    ev.request = dataclasses.replace(ev.request, budget_usd=150.75)
    result = allocate(ev, pairs)
    assert all(isinstance(a.amount_usd, int) for a in result.allocations)
    assert result.unallocated_usd == pytest.approx(150.75 - sum(a.amount_usd for a in result.allocations))


def test_excluded_scope_gets_nothing(dataset_root):
    ev, pairs = _case(dataset_root)
    result = allocate(ev, pairs, excluded_scope_ids={"scope_110"})
    assert _amounts(result) == {("ad_13", "scope_29"): 110}
    assert result.unallocated_usd == 70


def test_trap_ineligible_scope_gets_nothing(tmp_path):
    root = mutate(tmp_path / "ds", "case_scopes.sqlite",
                  "UPDATE case_scopes SET eligible=0 WHERE scope_id='scope_29'")
    ev, pairs = _case(root)
    assert _amounts(allocate(ev, pairs)) == {("ad_12", "scope_110"): 55}


def test_trap_rate_nudged_over_limit_is_dropped(tmp_path):
    root = mutate(tmp_path / "ds", "secondary_reports.sqlite",
                  "UPDATE secondary_reports SET numerator=4 WHERE report_id='secondary-report_03'")  # 4/30 = 13.3%
    ev, pairs = _case(root)
    assert ("ad_13", "scope_29") not in _amounts(allocate(ev, pairs))


def test_trap_lowered_scope_cap_is_respected(tmp_path):
    root = mutate(tmp_path / "ds", "case_scopes.sqlite",
                  "UPDATE case_scopes SET max_spend_usd=40 WHERE scope_id='scope_29'")
    ev, pairs = _case(root)
    assert _amounts(allocate(ev, pairs))[("ad_13", "scope_29")] == 40


def test_second_ad_fills_scope_room_left_by_an_ad_limit(dataset_root):
    # Gold case_16: ad_69 capped at $30 by its ad limit, ad_70 takes the remaining $45 of scope_93.
    ev, pairs = _case(dataset_root, "case_16")
    amounts = _amounts(allocate(ev, pairs))
    assert amounts.get(("ad_69", "scope_93")) == 30
    assert amounts.get(("ad_70", "scope_93")) == 45
