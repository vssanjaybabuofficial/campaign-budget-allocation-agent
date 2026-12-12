"""T4: analyzed A/B comparisons, proposed tests, and test cost / timing feasibility."""
import csv
from datetime import date

import pytest

from agent.comparisons import (
    TestTerms, analyze_comparisons, feasibility, terms_from_limit_reason, terms_from_question,
)
from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.tools import gather_evidence


def _req(root, case_id, csv_name="sample_marketing_requests.csv"):
    return next(r for r in load_requests(root / csv_name) if r.case_id == case_id)


def _analyzed(root, case_id, csv_name="sample_marketing_requests.csv"):
    ev = gather_evidence(Dataset(root), _req(root, case_id, csv_name))
    return {c["comparison_id"]: c for c in analyze_comparisons(ev)}


def _arm(comp, arm_id):
    return next(a for a in comp["arm_results"] if a["arm_id"] == arm_id)


# --- analyzed comparisons ---------------------------------------------------------

def test_case01_boston_test_is_analyzed_with_both_arms(dataset_root):
    c = _analyzed(dataset_root, "case_01")["ab-test_01"]
    assert c["status"] == "analyzed" and c["arms"] == ["arm_01", "arm_02"]
    video, text = _arm(c, "arm_01"), _arm(c, "arm_02")
    assert (video["ad_variant_id"], video["spend_usd"], video["qualifying_outcomes"]) == ("ad_13", 72.0, 12)
    assert (video["primary"]["value"], video["secondary"]["value"], video["secondary"]["meets_limit"]) == (6.0, 12.0, False)
    assert (text["primary"]["value"], text["secondary"]["value"], text["secondary"]["meets_limit"]) == (9.0, 4.0, True)


def test_case01_varied_comes_from_the_catalog_diff_and_isolates_one_element(dataset_root):
    c = _analyzed(dataset_root, "case_01")["ab-test_01"]
    assert len(c["varied"]) == 1 and "video" in c["varied"][0].lower()
    assert c["isolates_single_element"] is True
    assert {"copy", "CTA label", "audience", "placement"} <= set(c["held_fixed"])


def test_case01_finding_reports_both_metrics_for_both_arms(dataset_root):
    finding = _analyzed(dataset_root, "case_01")["ab-test_01"]["finding"]
    for token in ["$6", "$9", "12%", "4%", "10%"]:
        assert token in finding, token


def test_compound_change_does_not_isolate_an_element(dataset_root):
    c = _analyzed(dataset_root, "case_32")["ab-test_32"]
    assert c["isolates_single_element"] is False
    assert (_arm(c, "arm_01")["qualifying_outcomes"], _arm(c, "arm_02")["qualifying_outcomes"]) == (18, 12)
    assert _arm(c, "arm_01")["spend_usd"] == _arm(c, "arm_02")["spend_usd"] == 36.0
    assert "only the full ad" in c["finding"].lower()


def test_reported_second_difference_is_a_confound(dataset_root):
    c = _analyzed(dataset_root, "case_249", "marketing_requests.csv")["ab-test_249"]
    assert any("CTA" in v for v in c["varied"])
    assert c["isolates_single_element"] is False


def test_language_comparison_checks_copy_and_audience_language(dataset_root):
    c = _analyzed(dataset_root, "case_388", "marketing_requests.csv")["ab-test_388"]
    assert any("language" in v.lower() for v in c["varied"])
    assert any("audience language" in h.lower() for h in c["held_fixed"])   # both arms en-IN


def test_arm_spanning_two_deliveries_is_pooled(dataset_root):
    c = _analyzed(dataset_root, "case_412", "marketing_requests.csv")["ab-test_412"]
    arm = _arm(c, "arm_02")
    assert arm["delivery_ids"] == ["delivery_536", "delivery_537"]


def test_case_without_visible_comparison_has_none(dataset_root):
    assert _analyzed(dataset_root, "case_04") == {}


# --- test terms ---------------------------------------------------------------

@pytest.mark.parametrize("question,per_arm,fee", [
    ("The release-notes team can reserve an experiment at $25 of media for each arm.", 25.0, 0.0),
    ("calculate the shortfall against the $25-per-arm minimum.", 25.0, 0.0),
    ("A useful comparison requires at least $27 of media per arm plus a one-time $6 setup fee.", 27.0, 6.0),
])
def test_terms_from_question(question, per_arm, fee):
    t = terms_from_question(question)
    assert (t.per_arm_usd, t.fixed_fee_usd) == (per_arm, fee)


def test_terms_from_question_without_prices_is_none():
    assert terms_from_question("Propose a single opening-shot test with a timestamp.") is None


def test_terms_from_signed_limit_reason_with_fee_and_timing(dataset_root):
    reason = Dataset(dataset_root).execute("ad_limits", "SELECT reason FROM ad_limits WHERE limit_id='ad-limit_10'")[0][0]
    t = terms_from_limit_reason(reason, as_of=date(2026, 1, 26))
    assert (t.per_arm_usd, t.fixed_fee_usd) == (22.0, 6.0)
    assert (t.required_per_arm, t.available_per_arm, t.assign_per_day, t.review_days) == (15, 34, 18, 2)
    assert t.start_date == date(2026, 1, 28)


def test_terms_from_signed_limit_reason_without_fee(dataset_root):
    reason = Dataset(dataset_root).execute("ad_limits", "SELECT reason FROM ad_limits WHERE limit_id='ad-limit_22'")[0][0]
    t = terms_from_limit_reason(reason, as_of=date(2026, 12, 8))
    assert (t.per_arm_usd, t.fixed_fee_usd, t.required_per_arm, t.assign_per_day) == (23.0, 0.0, 19, 21)
    assert t.start_date == date(2026, 12, 10)


def test_non_test_limit_reason_yields_no_terms():
    assert terms_from_limit_reason("Provisional allocation before review of stock.", as_of=date(2026, 7, 9)) is None


# --- feasibility math -----------------------------------------------------------

def test_cost_is_both_arms_plus_one_time_fees():
    f = feasibility(TestTerms(per_arm_usd=27, fixed_fee_usd=6), budget_usd=200, rollout_usd=150)
    assert (f["estimated_cost_usd"], f["available_for_test_usd"], f["fits_budget"]) == (60, 50, False)


def test_result_date_adds_full_delivery_days_then_review_days():
    terms = TestTerms(per_arm_usd=22, fixed_fee_usd=6, required_per_arm=15, available_per_arm=34,
                      assign_per_day=18, review_days=2, start_date=date(2026, 1, 28))
    f = feasibility(terms, budget_usd=171, rollout_usd=128, result_needed_by=date(2026, 1, 31))
    # start 01-28 is day zero: + 1 full delivery day (15 needed / 18 per day) + 2 review days = 01-31
    assert (f["delivery_days"], f["result_date"], f["fits_deadline"]) == (1, "2026-01-31", True)
    f2 = feasibility(terms, budget_usd=171, rollout_usd=128, result_needed_by=date(2026, 1, 30))
    assert f2["fits_deadline"] is False


def test_sample_that_cannot_be_filled_is_infeasible():
    terms = TestTerms(per_arm_usd=10, required_per_arm=30, available_per_arm=24, assign_per_day=10)
    assert feasibility(terms, budget_usd=100, rollout_usd=0)["sample_feasible"] is False


def test_fits_deadline_is_omitted_without_a_result_date():
    assert "fits_deadline" not in feasibility(TestTerms(per_arm_usd=25), budget_usd=150, rollout_usd=90)


# --- proposed tests in the plan -------------------------------------------------

def _proposed(root, case_id):
    plan = plan_case(Dataset(root), _req(root, case_id))
    return [c for c in plan.comparisons if c["status"] == "proposed"]


@pytest.mark.parametrize("case_id,available,fits", [("case_636", 60, True), ("case_637", 30, False)])
def test_priced_test_is_checked_against_the_balance_after_rollout(dataset_root, case_id, available, fits):
    (p,) = _proposed(dataset_root, case_id)
    assert (p["estimated_cost_usd"], p["available_for_test_usd"], p["fits_budget"]) == (50, available, fits)


def test_requested_test_has_a_complete_design(dataset_root):
    (p,) = _proposed(dataset_root, "case_01")
    assert p["comparison_id"] is None and len(p["arms"]) == 2
    assert p["varied"] and p["held_fixed"] and "10%" in p["decision_rule"]
    assert not set(p["varied"]) & set(p["held_fixed"])


def test_no_test_is_proposed_when_the_question_does_not_ask(dataset_root):
    assert _proposed(dataset_root, "case_02") == []


def test_plan_carries_the_analyzed_comparison_and_cites_it(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"))
    assert any(c.get("comparison_id") == "ab-test_01" for c in plan.comparisons)
    assert "ab-test_01" in {e.source_id for e in plan.evidence_refs}


# --- priced test asks phrased without "propose" (full-run findings) ---------------

@pytest.mark.parametrize("case_id,terms_id,needed_by", [
    ("case_50", "ad-limit_10", "2026-01-31"),    # "price the test ... both arms can report by January 31"
    ("case_138", "ad-limit_22", "2026-12-13"),   # "Price the London video experiment ... settle by December 13"
])
def test_priced_experiment_without_propose_verb_gets_cost_and_timing(dataset_root, case_id, terms_id, needed_by):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, case_id, "marketing_requests.csv"))
    (p,) = [c for c in plan.comparisons if c["status"] == "proposed"]
    assert p["terms_source_id"] == terms_id
    assert {"estimated_cost_usd", "available_for_test_usd", "fits_budget", "result_date", "fits_deadline"} <= p.keys()
    assert p["result_needed_by"] == needed_by


def test_compound_change_names_both_changed_elements(dataset_root):
    c = _analyzed(dataset_root, "case_32")["ab-test_32"]
    text = " ".join(c["varied"]).lower()
    assert "composition" in text and "flavor" in text


# --- T7c: arms compared by delivery and scope -------------------------------------------------

def _full_analyzed(root, case_id):
    return _analyzed(root, case_id, "marketing_requests.csv")


@pytest.mark.parametrize("case_id,control,treatment", [
    ("case_219", 8.46, 11.0), ("case_52", 7.34, 8.8), ("case_541", 6.55, 8.52), ("case_596", 7.28, 8.74)])
def test_arm_results_pool_only_comparable_eligible_deliveries(dataset_root, case_id, control, treatment):
    (c,) = _full_analyzed(dataset_root, case_id).values()
    a1, a2 = _arm(c, "arm_01"), _arm(c, "arm_02")
    assert (a1["primary"]["value"], a2["primary"]["value"]) == (control, treatment)
    assert len(a2["delivery_ids"]) == 1 and len(a2["excluded_deliveries"]) == 1
    assert "ineligible" in a2["excluded_deliveries"][0]["reason"]


def test_mixed_audience_is_never_credited_to_one_element(dataset_root):
    c = _full_analyzed(dataset_root, "case_219")["ab-test_219"]
    assert c["isolates_single_element"] is False
    assert any("audience" in v for v in c["varied"])
    assert "delivery_541" in c["finding"] and "eligible" in c["finding"]


def test_same_scope_arms_still_isolate(dataset_root):
    assert _analyzed(dataset_root, "case_01")["ab-test_01"]["isolates_single_element"] is True


def test_finding_names_the_better_arm_on_the_objective(dataset_root):
    c = _full_analyzed(dataset_root, "case_219")["ab-test_219"]
    assert "arm_01 has the better cost per outcome" in c["finding"]      # $8.46 vs $11 within the eligible audience


# --- T7f: proposed tests follow the question ------------------------------------------------------

def _full_proposal(root, case_id):
    plan = plan_case(Dataset(root), _req(root, case_id, "marketing_requests.csv"))
    (p,) = [c for c in plan.comparisons if c["status"] == "proposed"]
    return p


def test_an_element_the_client_says_to_keep_is_never_varied(dataset_root):
    p = _full_proposal(dataset_root, "case_433")       # "first line ... Keep the general PDF and current CTA"
    assert p["varied"] == ["copy line"]
    assert any("CTA" in h for h in p["held_fixed"])


def test_keep_list_is_respected_across_the_template_family(dataset_root):
    with open(dataset_root / "marketing_requests.csv", newline="", encoding="utf-8") as fh:
        cases = [r["case_id"] for r in csv.DictReader(fh) if "Keep the currently approved cue" in r["question"]]
    assert len(cases) == 30
    for cid in cases:
        varied = " ".join(_full_proposal(dataset_root, cid)["varied"]).lower()
        for kept in ["cta", "audience", "placement", "offer", "destination"]:
            assert kept not in varied, (cid, varied)


def test_named_ad_with_a_settled_zero_cohort_gets_the_test(dataset_root):
    p = _full_proposal(dataset_root, "case_55")       # ad_46 latest cohort: settled count 0
    assert p["base_ad_variant_id"] == "ad_46"
    assert (p["condition_met"], p["recommendation"]) == (True, "run")


def test_named_ad_with_a_pending_cohort_holds_the_test(dataset_root):
    p = _full_proposal(dataset_root, "case_83")       # ad_75 latest cohort: count still pending
    assert p["base_ad_variant_id"] == "ad_75"
    assert (p["condition_met"], p["recommendation"]) == (False, "hold")
    assert "pending" in p["decision_rule"].lower()


def test_no_proposal_uses_the_placeholder_element(dataset_root):
    ds = Dataset(dataset_root)
    for req in load_requests(dataset_root / "marketing_requests.csv"):
        for c in plan_case(ds, req).comparisons:
            if c["status"] == "proposed":
                assert "named in the request" not in " ".join(c["varied"]), req.case_id
                assert not set(c["varied"]) & set(c["held_fixed"]), req.case_id
