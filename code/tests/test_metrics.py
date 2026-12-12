"""T2: metric computation per (ad, scope), pooled across deliveries."""
import pytest

from agent.data import Dataset, load_requests
from agent.metrics import compute_pair_metrics, meets_limit
from agent.tools import gather_evidence


@pytest.fixture(scope="module")
def pairs01(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    ev = gather_evidence(Dataset(dataset_root), req)
    return {(p.ad_id, p.scope_id): p for p in compute_pair_metrics(ev)}


def test_one_entry_per_ad_and_client_scope(pairs01):
    assert set(pairs01) == {("ad_12", "scope_110"), ("ad_13", "scope_110"),
                            ("ad_12", "scope_29"), ("ad_13", "scope_29")}


def test_cost_per_outcome_is_spend_over_success_events(pairs01):
    p = pairs01[("ad_13", "scope_110")]
    assert (p.primary.name, p.primary.value, p.primary.unit, p.primary.status) == ("cost_per_outcome", 6.0, "USD", "confirmed")
    assert (p.spend_usd, p.qualifying_outcomes) == (72.0, 12)


def test_secondary_rate_and_failed_limit(pairs01):
    s = pairs01[("ad_13", "scope_110")].secondary
    assert (s.value, s.unit, s.status, s.operator, s.limit, s.meets_limit) == (12.0, "percent", "confirmed", "<=", 10.0, False)


def test_secondary_rate_rounds_to_two_decimals(pairs01):
    assert pairs01[("ad_13", "scope_29")].secondary.value == 3.33


def test_pending_secondary_has_no_value_and_unknown_limit(pairs01):
    s = pairs01[("ad_12", "scope_29")].secondary
    assert (s.value, s.status, s.meets_limit) == (None, "pending", None)
    assert pairs01[("ad_12", "scope_29")].primary.value == 10.0


def test_metric_sources_cite_the_reports_used(pairs01):
    p = pairs01[("ad_13", "scope_110")]
    assert "outcome-report_02" in p.primary.sources
    assert "secondary-report_01" in p.secondary.sources


@pytest.mark.parametrize("value,op,limit,expected", [
    (10.0, "<=", 10.0, True),    # exactly at the limit passes <=
    (10.0, "<", 10.0, False),
    (10.01, "<=", 10.0, False),
    (95.0, ">=", 95.0, True),
    (None, "<=", 10.0, None),
])
def test_operator_is_applied_literally(value, op, limit, expected):
    assert meets_limit(value, op, limit) is expected


def test_zero_denominator_is_unavailable(tmp_path, dataset_root):
    from tests.fixtures.mutate import mutate
    root = mutate(tmp_path / "ds", "secondary_reports.sqlite",
                  "UPDATE secondary_reports SET numerator=0, denominator=0 WHERE report_id='secondary-report_03'")
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    pairs = {(p.ad_id, p.scope_id): p for p in compute_pair_metrics(gather_evidence(Dataset(root), req))}
    s = pairs[("ad_13", "scope_29")].secondary
    assert (s.value, s.status, s.meets_limit) == (None, "unavailable", None)
