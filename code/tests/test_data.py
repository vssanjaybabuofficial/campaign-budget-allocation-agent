"""T1: cutoff-safe data layer and the first trap fixtures (Starbucks case_01)."""
from datetime import date

import pytest

from agent.data import Dataset, load_requests
from agent.tools import gather_evidence
from tests.fixtures.mutate import mutate


@pytest.fixture(scope="module")
def ds(dataset_root):
    return Dataset(dataset_root)


@pytest.fixture(scope="module")
def case01(dataset_root):
    reqs = {r.case_id: r for r in load_requests(dataset_root / "sample_marketing_requests.csv")}
    return reqs["case_01"]


@pytest.fixture(scope="module")
def ev01(ds, case01):
    return gather_evidence(ds, case01)


# --- request + brief + scopes ------------------------------------------------

def test_request_row_is_parsed_with_typed_fields(case01):
    assert case01.campaign_id == "campaign_03"
    assert case01.as_of == date(2026, 6, 5)
    assert case01.budget_usd == 180.0
    assert case01.success_event == "first_fulfilled_attributed_app_order"
    assert case01.secondary_operator == "<="
    assert case01.secondary_limit_pct == 10.0


def test_case01_gets_only_its_own_scopes(ev01):
    assert {s.scope_id for s in ev01.scopes} == {"scope_29", "scope_110"}
    assert all(s.case_id == "case_01" and s.eligible for s in ev01.scopes)


def test_case01_brief_is_the_starbucks_brief(ev01):
    assert ev01.brief.path.name == "starbucks.md"
    assert "campaign_03" in ev01.brief.text


def test_campaign_and_peer_ads_are_separated(ev01):
    assert "ad_12" in ev01.ads and ev01.ads["ad_12"].ad_source == "campaign"
    assert ev01.ads["ad_17"].ad_source == "peer"


# --- the as_of cutoff -----------------------------------------------------------

def test_no_evidence_is_dated_after_as_of(ev01, case01):
    as_of = case01.as_of
    assert all(d.delivery_date <= as_of for d in ev01.deliveries.values())
    assert all(o.reported_on <= as_of for o in ev01.outcomes)
    assert all(s.reported_on <= as_of for s in ev01.secondary)
    assert all(a.reported_on <= as_of for a in ev01.ab_arms)
    assert all(g.reported_on <= as_of for g in ev01.segments)
    assert all(l.reported_on <= as_of and l.effective_on <= as_of for l in ev01.active_limits)


def test_latest_snapshot_at_cutoff_is_pending_and_later_settlement_is_hidden(ev01):
    # secondary-report_04 (reported 06-05, pending until 06-08) is visible;
    # secondary-report_05 (the settled 0/28, reported 06-08) must not be.
    snap = ev01.secondary_for("delivery_04", "seven_day_uninstall_rate")
    assert snap.report_id == "secondary-report_04"
    assert snap.status == "pending"
    assert snap.numerator is None and snap.denominator == 28
    assert snap.settles_on == date(2026, 6, 8)
    assert "secondary-report_05" not in {s.report_id for s in ev01.secondary}


def test_revised_snapshot_replaces_the_cumulative_one(ds):
    # delivery_1000: 140 reported 08-20, replaced by a signed review of 70 on 08-28.
    before = ds.outcomes(["delivery_1000"], date(2026, 8, 25))
    after = ds.outcomes(["delivery_1000"], date(2026, 8, 28))
    pick = lambda snaps: next(s for s in snaps if s.event == "verified_first_sandbox_campaign_published")
    assert (pick(before).report_id, pick(before).count) == ("outcome-report_2056", 140)
    assert (pick(after).report_id, pick(after).count) == ("outcome-report_2059", 70)


def test_pending_outcome_snapshot_is_flagged(ds):
    snap = next(s for s in ds.outcomes(["delivery_1003"], date(2026, 12, 14))
                if s.event == "fulfilled_featured_multipack_order")
    assert snap.status == "pending" and snap.count is None and snap.settles_on == date(2026, 12, 15)


# --- success_event filter -------------------------------------------------------

def test_primary_outcome_uses_success_event_only(ev01):
    snap = ev01.primary_for("delivery_03")
    assert (snap.report_id, snap.count) == ("outcome-report_06", 15)
    funnel_events = {o.event for o in ev01.funnel_for("delivery_03")}
    assert funnel_events == {"attributed_new_install"}


# --- ad limits: active today vs. announced for later ------------------------------

def test_case01_active_limit_takes_effect_on_as_of(ev01):
    lim = ev01.limit_for("scope_110", "ad_12")
    assert (lim.limit_id, lim.max_spend_usd) == ("ad-limit_01", 55.0)


def test_future_effective_limit_is_upcoming_not_active(ds):
    active, upcoming = ds.ad_limits(["scope_1006"], date(2026, 7, 16))
    assert [l.limit_id for l in active if l.ad_id == "ad_117"] == ["ad-limit_419"]
    assert [l.limit_id for l in upcoming if l.ad_id == "ad_117"] == ["ad-limit_420"]


# --- A/B arms and video segments ----------------------------------------------

def test_completed_comparison_has_both_arms(ev01):
    arms = {(a.comparison_id, a.arm_id, a.delivery_id) for a in ev01.ab_arms}
    assert arms == {("ab-test_01", "arm_01", "delivery_01"), ("ab-test_01", "arm_02", "delivery_02")}


def test_video_segments_for_seattle_video(ev01):
    segs = sorted((g.segment_start_ms, g.segment_end_ms) for g in ev01.segments if g.delivery_id == "delivery_03")
    assert segs[:2] == [(0, 3000), (3000, 4000)]


# --- trace + safety -------------------------------------------------------------

def test_every_tool_call_is_logged(ev01):
    tools = [c["tool"] for c in ev01.tool_calls]
    for name in ["get_brief", "get_scopes", "get_ads", "get_deliveries", "get_outcomes",
                 "get_secondary", "get_ab_tests", "get_ad_limits", "get_segments"]:
        assert name in tools


def test_dataset_is_opened_read_only(ds):
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        ds.execute("delivery_report", "DELETE FROM delivery_report")


# --- mutated-fixture traps ------------------------------------------------------

def test_trap_report_moved_past_cutoff_disappears(tmp_path, case01):
    root = mutate(tmp_path / "ds", "outcome_reports.sqlite",
                  "UPDATE outcome_reports SET reported_on='2026-06-06' WHERE report_id='outcome-report_06'")
    ev = gather_evidence(Dataset(root), case01)
    assert ev.primary_for("delivery_03") is None
    assert "outcome-report_06" not in {o.report_id for o in ev.outcomes}


def test_trap_decoy_event_marked_as_outcome_is_not_counted(tmp_path, case01):
    root = mutate(tmp_path / "ds", "outcome_reports.sqlite",
                  "INSERT INTO outcome_reports VALUES "
                  "('outcome-report_decoy','delivery_03','outbound_click','outcome',900,'2026-05-30',NULL,NULL)")
    ev = gather_evidence(Dataset(root), case01)
    assert ev.primary_for("delivery_03").count == 15


def test_trap_scope_made_ineligible_is_reported_as_ineligible(tmp_path, case01):
    root = mutate(tmp_path / "ds", "case_scopes.sqlite",
                  "UPDATE case_scopes SET eligible=0 WHERE scope_id='scope_29'")
    ev = gather_evidence(Dataset(root), case01)
    assert {s.scope_id for s in ev.scopes if s.eligible} == {"scope_110"}
