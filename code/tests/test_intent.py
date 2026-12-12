"""T5: intent — regex first, LLM second; the intent can only remove, never add."""
import csv
import json

import pytest

from agent.data import Dataset, load_requests
from agent.intent import build_intent, regex_intent
from agent.llm import LLMClient
from agent.pipeline import plan_case
from agent.schema import to_row
from agent.tools import gather_evidence
from tests.test_llm import FakeTransport


def _ev(root, case_id, csv_name="sample_marketing_requests.csv"):
    req = next(r for r in load_requests(root / csv_name) if r.case_id == case_id)
    return gather_evidence(Dataset(root), req)


def _llm(tmp_path, payload):
    return LLMClient(cache_dir=tmp_path, transport=FakeTransport(json.dumps(payload)))


def _scope_ids(ev, region):
    return {s.scope_id for s in ev.scopes if s.region == region}


# --- regex intent -------------------------------------------------------------------

@pytest.mark.parametrize("case_id,region", [("case_04", "Boston"), ("case_19", "Chicago"), ("case_23", "Los Angeles")])
def test_regex_excludes_a_market_the_question_closes(dataset_root, case_id, region):
    ev = _ev(dataset_root, case_id)
    assert regex_intent(ev).excluded_scope_ids == _scope_ids(ev, region)


def test_a_closed_dealer_is_not_a_closed_market(dataset_root):
    ev = _ev(dataset_root, "case_35")   # "The cheaper West Midlands Renault dealer has stopped taking appointments"
    assert regex_intent(ev).excluded_scope_ids == set()


def test_regex_intent_detects_the_test_ask(dataset_root):
    assert "test_design" in regex_intent(_ev(dataset_root, "case_01")).asks


# --- LLM merged on top ---------------------------------------------------------------

def test_llm_exclusion_corroborated_by_the_question_is_applied(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_04")
    intent = build_intent(ev, _llm(tmp_path, {"excluded_markets": ["Boston"]}))
    assert intent.excluded_scope_ids == _scope_ids(ev, "Boston") and intent.source == "regex+llm"


def test_uncorroborated_llm_exclusion_is_recorded_but_not_applied(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_35")
    intent = build_intent(ev, _llm(tmp_path, {"excluded_markets": ["West Midlands"]}))
    assert intent.excluded_scope_ids == set()
    # either the LLM is not consulted at all (no test ask, no closure wording) or its exclusion is rejected
    assert any("West Midlands" in n or "llm not needed" in n for n in intent.notes)


def test_llm_market_outside_the_case_is_dropped(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_04")
    intent = build_intent(ev, _llm(tmp_path, {"excluded_markets": ["Paris"]}))
    assert intent.excluded_scope_ids == _scope_ids(ev, "Boston")   # regex result only


def test_unknown_llm_keys_cannot_add_scopes(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_02")
    hostile = {"include_scope_ids": [s.scope_id for s in ev.scopes], "excluded_markets": [], "budget_usd": 10_000}
    intent = build_intent(ev, _llm(tmp_path, hostile))
    assert not hasattr(intent, "include_scope_ids") and intent.excluded_scope_ids == set()


def test_llm_names_the_test_element(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_50", "marketing_requests.csv")
    intent = build_intent(ev, _llm(tmp_path, {"test_element": "dresser model check placement",
                                              "test_change": "show the eligible dresser model check before the kit request"}))
    assert intent.test_element == "dresser model check placement"
    assert intent.test_change.startswith("show the eligible dresser")


def test_overlong_or_non_string_llm_fields_are_rejected(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_01")
    intent = build_intent(ev, _llm(tmp_path, {"test_element": "x" * 500, "test_change": {"nested": True}}))
    assert intent.test_element is None and intent.test_change is None


# --- failure handling ---------------------------------------------------------------

def test_llm_down_falls_back_to_regex(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_04")
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(error=ConnectionError("refused")))
    intent = build_intent(ev, client)
    assert intent.source == "regex" and intent.excluded_scope_ids == _scope_ids(ev, "Boston")
    assert any("refused" in n for n in intent.notes)


def test_llm_invalid_json_falls_back_to_regex(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_04")
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(content="Boston, I think"))
    assert build_intent(ev, client).source == "regex"


def test_plan_completes_when_the_llm_is_down(dataset_root, tmp_path):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_04")
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(error=TimeoutError("timed out")))
    plan = plan_case(Dataset(dataset_root), req, client=client)
    assert plan.allocations and plan.meta["intent"]["source"] == "regex"


# --- the guardrail holds under any intent -------------------------------------------

def test_case04_pending_variant_is_reported_but_not_funded(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_04")
    plan = plan_case(Dataset(dataset_root), req)
    funded = {(a.ad_variant_id, a.scope_id) for a in plan.allocations}
    pending = {(m.ad_variant_id, m.scope_id) for m in plan.decision_metrics if m.secondary.status == "pending"}
    assert pending and not (pending & funded)


def test_hostile_llm_cannot_change_any_sample_allocation(dataset_root, tmp_path):
    """An LLM that tries to exclude every market and add every scope changes nothing the data supports."""
    with open(dataset_root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        gold = {r["case_id"]: r for r in csv.DictReader(fh)}
    norm = lambda cell: sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(cell))
    ds = Dataset(dataset_root)
    for req in load_requests(dataset_root / "sample_marketing_requests.csv"):
        regions = sorted({s.region for s in ds.scopes_for_case(req.case_id) if s.region})
        client = _llm(tmp_path / req.case_id, {"excluded_markets": regions,
                                               "include_scope_ids": ["scope_1", "scope_2"]})
        row = to_row(plan_case(ds, req, client=client))
        assert norm(row["allocations_json"]) == norm(gold[req.case_id]["allocations_json"]), req.case_id


@pytest.mark.parametrize("element", [
    "contrasting pair of clearing ads",        # a selection task, not a creative element
    "two-arm verification-message test",       # describes the test, not the ad
    "opening-shot timestamp",                  # a timestamp the text model cannot see
])
def test_procedural_test_elements_are_rejected(dataset_root, tmp_path, element):
    ev = _ev(dataset_root, "case_01")
    assert build_intent(ev, _llm(tmp_path, {"test_element": element})).test_element is None


def test_procedural_test_change_is_rejected(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_01")
    bad = "The test will compare the mature workflow results against the verification-message test."
    assert build_intent(ev, _llm(tmp_path, {"test_change": bad})).test_change is None


def test_change_that_only_says_it_should_be_tested_is_rejected(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_01")
    assert build_intent(ev, _llm(tmp_path, {"test_change": "The sentence about verification should be tested"})).test_change is None


def test_llm_echoing_a_prompt_example_is_rejected(dataset_root, tmp_path):
    from agent.intent import PROMPT_EXAMPLES
    ev = _ev(dataset_root, "case_01")
    for example in PROMPT_EXAMPLES:
        intent = build_intent(ev, _llm(tmp_path / str(abs(hash(example))), {"test_change": example, "test_element": example}))
        assert intent.test_change is None and intent.test_element is None, example


def test_prompt_examples_do_not_come_from_the_dataset(dataset_root):
    """Guard against leaking sample answers into the prompt."""
    from agent.intent import PROMPT_EXAMPLES
    corpus = (dataset_root / "sample_output.csv").read_text(encoding="utf-8").lower()
    corpus += " ".join(p.read_text(encoding="utf-8").lower() for p in (dataset_root / "campaign_briefs").glob("*.md"))
    for example in PROMPT_EXAMPLES:
        assert example.lower() not in corpus, example


def test_change_argued_from_a_metric_is_rejected(dataset_root, tmp_path):
    ev = _ev(dataset_root, "case_01")
    bad = "The opening edit should be changed to improve CTA clicks per 100 playbacks"
    assert build_intent(ev, _llm(tmp_path, {"test_change": bad})).test_change is None
