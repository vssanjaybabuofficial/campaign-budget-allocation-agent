"""T7: LLM writer from a verified fact sheet, numeric grounding, copy-sentence choice, traces."""
import csv
import re
import json
import subprocess
import sys

import pytest

from agent.data import Dataset, load_requests
from agent.llm import LLMClient
from agent.pipeline import plan_case
from agent.schema import to_row
from agent.tools import gather_evidence
from agent.verifier import verify_plan
from agent.writer import allowed_numbers, extract_numbers, ungrounded_numbers
from evaluation.verdicts import evaluate_row
from tests.test_llm import FakeTransport

CODE_DIR = __import__("pathlib").Path(__file__).resolve().parents[1]


def _req(root, case_id, csv_name="sample_marketing_requests.csv"):
    return next(r for r in load_requests(root / csv_name) if r.case_id == case_id)


class ScriptedLLM(FakeTransport):
    """Answers by purpose: intent (empty), writer (scripted rationales in order), copy_edit (scripted)."""

    def __init__(self, rationales=(), copy_edit=None):
        super().__init__()
        self.rationales, self.copy_edit = list(rationales), copy_edit

    def __call__(self, payload):
        self.calls.append(payload)
        system = payload["messages"][0]["content"]
        if "rationale" in system:
            body = {"rationale": self.rationales.pop(0) if self.rationales else "Fund the cheapest qualifying ads."}
        elif "copy" in system:
            body = self.copy_edit or {}
        else:
            body = {"excluded_markets": [], "test_element": None, "test_change": None}
        return {"message": {"content": json.dumps(body)}, "prompt_eval_count": 300, "eval_count": 40}


def _client(tmp_path, **kw):
    return LLMClient(cache_dir=tmp_path, transport=ScriptedLLM(**kw))


# --- number extraction ----------------------------------------------------------------

def test_extract_numbers_ignores_record_ids_and_reads_money_and_percent():
    text = "Fund ad_13 in scope_29 at $1,110.50 and 3.33% (1 of 30); video-segment_02 at 00:03–00:04."
    assert extract_numbers(text) == {1110.5, 3.33, 1.0, 30.0}


def test_dates_and_timestamps_are_not_quantities():
    # They are checked elsewhere (cutoff, timestamp checks); counting their parts would make
    # every small integer "grounded" and hide invented counts.
    assert extract_numbers("Reported 2026-06-07, settles Jun 8 and December 13; window 00:07.8–00:10.") == set()


def test_allowed_numbers_come_from_the_verified_row_and_the_request(dataset_root):
    req = _req(dataset_root, "case_01")
    row = to_row(plan_case(Dataset(dataset_root), req))
    allowed = allowed_numbers(row, req)
    assert {55.0, 110.0, 15.0, 6.0, 9.0, 12.0, 4.0, 10.0, 180.0, 3.33} <= allowed


def test_ungrounded_number_is_found(dataset_root):
    req = _req(dataset_root, "case_01")
    row = to_row(plan_case(Dataset(dataset_root), req))
    assert ungrounded_numbers("Seattle video costs $6 per order.", row, req) == set()
    assert ungrounded_numbers("Seattle video costs $7 per order.", row, req) == {7.0}


# --- the writer ------------------------------------------------------------------------

GOOD = "Use Boston text at $9 per order; the video misses the 10% uninstall limit at 12%. $15 stays unallocated."
BAD = "Use Boston text at $8 per order and expect 40 more orders."


def test_grounded_llm_rationale_is_used(dataset_root, tmp_path):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=_client(tmp_path, rationales=[GOOD]))
    assert plan.rationale == GOOD and plan.meta["writer"]["source"] == "llm"


def test_ungrounded_rationale_is_retried_with_feedback(dataset_root, tmp_path):
    client = _client(tmp_path, rationales=[BAD, GOOD])
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=client)
    assert plan.rationale == GOOD and plan.meta["writer"]["attempts"] == 2
    retry_prompt = [c for c in client.transport.calls if "rationale" in c["messages"][0]["content"]][1]
    assert "40" in retry_prompt["messages"][1]["content"]          # the feedback names the bad number


def test_twice_ungrounded_falls_back_to_the_template(dataset_root, tmp_path):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=_client(tmp_path, rationales=[BAD, BAD]))
    assert plan.meta["writer"]["source"] == "template" and "$8" not in plan.rationale


def test_writer_down_falls_back_to_the_template(dataset_root, tmp_path):
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(error=ConnectionError("refused")))
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=client)
    assert plan.meta["writer"]["source"] == "template" and plan.rationale


def test_no_llm_rationale_is_grounded_on_every_sample(dataset_root):
    ds = Dataset(dataset_root)
    for req in load_requests(dataset_root / "sample_marketing_requests.csv"):
        row = to_row(plan_case(ds, req))
        assert ungrounded_numbers(row["rationale"], row, req) == set(), req.case_id


def test_the_llm_never_sees_or_changes_allocations(dataset_root, tmp_path):
    """Whatever the writer says, the allocation is the deterministic one."""
    req = _req(dataset_root, "case_01")
    plain = to_row(plan_case(Dataset(dataset_root), req))
    llm = to_row(plan_case(Dataset(dataset_root), req, client=_client(tmp_path, rationales=["Put all $180 into Boston video."])))
    assert llm["allocations_json"] == plain["allocations_json"]
    assert llm["unallocated_budget_usd"] == plain["unallocated_budget_usd"]


# --- copy sentence chosen by meaning ------------------------------------------------------

def test_copy_edit_targets_the_sentence_the_llm_picks(dataset_root, tmp_path):
    edit = {"sentence_index": 1, "replacement": "In your practice organization, compare the release notes with the expected output."}
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_636"), client=_client(tmp_path, copy_edit=edit))
    (rec,) = plan.creative_recommendations
    assert rec["reference"] == "Run the assigned steps and check the result in your practice organization."
    assert rec["proposed_change"].startswith("Replace it with “In your practice organization")


@pytest.mark.parametrize("edit", [{"sentence_index": 9, "replacement": "x"}, {"sentence_index": 1, "replacement": ""},
                                  {"sentence_index": 1, "replacement": "Save 40% today."}])
def test_invalid_copy_edit_keeps_the_deterministic_choice(dataset_root, tmp_path, edit):
    plain = plan_case(Dataset(dataset_root), _req(dataset_root, "case_636"))
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_636"), client=_client(tmp_path, copy_edit=edit))
    assert plan.creative_recommendations[0]["reference"] == plain.creative_recommendations[0]["reference"]


# --- verifier and evaluator --------------------------------------------------------------

def test_verifier_rejects_an_invented_number_in_the_rationale(dataset_root):
    import dataclasses
    req = _req(dataset_root, "case_01")
    plan = plan_case(Dataset(dataset_root), req)
    bad = dataclasses.replace(plan, rationale="Boston text costs $7 per order.")
    assert "UNGROUNDED_NUMBER" in {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), req), bad)}


def test_evaluator_warns_on_an_invented_number(dataset_root):
    with open(dataset_root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == "case_01")
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_01")))
    v = evaluate_row(dataset_root, req_row, {**row, "rationale": "Boston text costs $7 per order."})
    assert "UNGROUNDED_NUMBER" in {f.code for f in v.findings}


# --- traces --------------------------------------------------------------------------------

def test_run_writes_one_trace_per_case(dataset_root, tmp_path):
    out, traces = tmp_path / "out.csv", tmp_path / "traces"
    subprocess.run([sys.executable, str(CODE_DIR / "main.py"), "run", "--input",
                    str(dataset_root / "sample_marketing_requests.csv"), "--case", "case_01", "--case", "case_34",
                    "--no-llm", "--out", str(out), "--traces-dir", str(traces)], check=True, cwd=CODE_DIR, capture_output=True)
    files = sorted(p.name for p in traces.glob("*.json"))
    assert files == ["case_01.json", "case_34.json"]
    t = json.loads((traces / "case_01.json").read_text(encoding="utf-8"))
    for key in ["request", "intent", "tool_calls", "evidence_ids", "fact_sheet", "llm_calls", "writer", "verifier", "row"]:
        assert key in t, key
    assert t["verifier"] == [] and t["row"]["case_id"] == "case_01"
    assert "outcome-report_02" in t["evidence_ids"]


def test_zero_is_always_grounded(dataset_root):
    req = _req(dataset_root, "case_13")          # nothing qualifies: "$0 can be committed today"
    row = to_row(plan_case(Dataset(dataset_root), req))
    assert ungrounded_numbers("$0 can be committed today.", row, req) == set()


def test_internal_field_names_are_sent_back_for_a_rewrite(dataset_root, tmp_path):
    jargon = "Fund ad_12 because its cost_per_outcome is $9 and seven_day_uninstall_rate is 4%."
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=_client(tmp_path, rationales=[jargon, GOOD]))
    assert plan.rationale == GOOD and plan.meta["writer"]["rejected"][0]["style"]


def test_overlong_rationale_is_sent_back_for_a_rewrite(dataset_root, tmp_path):
    long = " ".join(["Use Boston text at $9 per order."] * 20)
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=_client(tmp_path, rationales=[long, GOOD]))
    assert plan.rationale == GOOD and plan.meta["writer"]["attempts"] == 2


# --- plain-language inputs and fallback ----------------------------------------------------

def test_fact_sheet_speaks_plain_language(dataset_root, tmp_path):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"))
    text = json.dumps(plan.meta["fact_sheet"], ensure_ascii=False)
    values_only = re.sub(r'"[a-z_]+":', "", text)              # keys may stay snake_case; values may not
    assert not re.search(r"\bscope_\d+\b", values_only)
    assert not re.search(r"\b\d{4}-\d{2}-\d{2}\b", values_only)
    assert "seven day uninstall rate" in values_only and "seven_day_uninstall_rate" not in values_only


def test_template_rationale_passes_the_style_bar_on_every_sample(dataset_root):
    from agent.writer import style_problems
    ds = Dataset(dataset_root)
    for req in load_requests(dataset_root / "sample_marketing_requests.csv"):
        row = to_row(plan_case(ds, req))
        assert style_problems(row["rationale"]) == [], (req.case_id, row["rationale"])
        assert ungrounded_numbers(row["rationale"], row, req) == set(), req.case_id


def test_template_leads_with_the_decision_and_names_the_pending_date(dataset_root):
    rationale = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01")).rationale
    assert rationale.startswith("Fund ") and "Jun 8" in rationale and "Seattle" in rationale


# --- T7e: the rationale must agree with the plan --------------------------------------------

from agent.writer import consistency_problems

CONTRADICTION = "Fund ad_14 only in the closed market; ad_13 misses the limit, so nothing goes there."


def _row_and_regions(root, case_id="case_01"):
    req = _req(root, case_id)
    ds = Dataset(root)
    regions = {s.scope_id: s.region or s.country for s in ds.scopes_for_case(case_id)}
    return to_row(plan_case(ds, req)), regions


def test_reviewers_contradicting_rationale_is_caught(dataset_root):
    row, regions = _row_and_regions(dataset_root)
    problems = " ".join(consistency_problems(CONTRADICTION, row, regions))
    assert "ad_14" in problems and "ad_13" in problems


def test_true_negative_claim_about_a_funded_ad_in_another_market_is_fine(dataset_root):
    row, regions = _row_and_regions(dataset_root)       # ad_13 is funded in Seattle, fails in Boston
    assert consistency_problems("Fund ad_13 in Seattle; ad_13 in Boston misses the 10% limit at 12%.", row, regions) == []


def test_unfunded_ad_described_as_booked_is_caught(dataset_root):
    row, regions = _row_and_regions(dataset_root, "case_04")      # ad_15 is pending, not funded
    assert consistency_problems("Book ad_15 in Seattle today.", row, regions)
    assert consistency_problems("If its review clears, ad_15 would still cost more.", row, regions) == []


def test_contradicting_llm_rationale_falls_back_to_the_template(dataset_root, tmp_path):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_01"), client=_client(tmp_path, rationales=[CONTRADICTION, CONTRADICTION]))
    assert plan.meta["writer"]["source"] == "template"


def test_verifier_blocks_a_contradicting_rationale(dataset_root):
    import dataclasses
    req = _req(dataset_root, "case_01")
    plan = plan_case(Dataset(dataset_root), req)
    bad = dataclasses.replace(plan, rationale=CONTRADICTION)
    assert "RATIONALE_CONTRADICTS_PLAN" in {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), req), bad)}


def test_evaluator_warns_on_a_contradicting_rationale(dataset_root):
    with open(dataset_root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == "case_01")
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_01")))
    v = evaluate_row(dataset_root, req_row, {**row, "rationale": CONTRADICTION})
    assert "RATIONALE_CONTRADICTS_PLAN" in {f.code for f in v.findings}


def test_template_and_gold_rationales_are_consistent(dataset_root):
    ds = Dataset(dataset_root)
    with open(dataset_root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        gold = {r["case_id"]: r for r in csv.DictReader(fh)}
    for req in load_requests(dataset_root / "sample_marketing_requests.csv"):
        regions = {s.scope_id: s.region or s.country for s in ds.scopes_for_case(req.case_id)}
        row = to_row(plan_case(ds, req))
        assert consistency_problems(row["rationale"], row, regions) == [], (req.case_id, "template")
        assert consistency_problems(gold[req.case_id]["rationale"], gold[req.case_id], regions) == [], (req.case_id, "gold")


@pytest.mark.parametrize("case_id,rationale", [
    ("case_636", "Book the current ad_139 for the Northeast rollout, as its cost per outcome of $4.21 meets the "
                 "workflow verification failure rate limit."),
    ("case_637", "This protects the verification limit because ad_139's workflow verification failure rate is 5.0 "
                 "percent, which is at or below the 6% limit."),
])
def test_evaluator_does_not_read_a_failure_rate_name_as_a_failure(dataset_root, case_id, rationale):
    with open(dataset_root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, case_id)))
    v = evaluate_row(dataset_root, req_row, {**row, "rationale": rationale})
    assert "RATIONALE_CONTRADICTS_PLAN" not in {f.code for f in v.findings}


def test_evaluator_ignores_conditional_what_would_change_clauses(dataset_root):
    with open(dataset_root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == "case_06")
    row = to_row(plan_case(Dataset(dataset_root), _req(dataset_root, "case_06")))
    text = "If the guide delivery failure rate for ad_27 in United States exceeds 7%, the plan would change."
    v = evaluate_row(dataset_root, req_row, {**row, "rationale": text})
    assert "RATIONALE_CONTRADICTS_PLAN" not in {f.code for f in v.findings}


def test_asked_for_figures_survive_an_llm_rationale_that_drops_them(dataset_root, tmp_path):
    req = _req(dataset_root, "case_21")       # asks for each ad's percentage-point cushion
    terse = "Fund ad_92 in California and ad_94 in New York; both stay within the return limit."
    plan = plan_case(Dataset(dataset_root), req, client=_client(tmp_path, rationales=[terse]))
    assert plan.meta["writer"]["source"] == "llm"
    assert plan.rationale.startswith(terse) and "points of room" in plan.rationale
    assert ungrounded_numbers(plan.rationale, to_row(plan), req) == set()


def test_a_figure_without_numbers_is_still_required(dataset_root, tmp_path):
    req = _req(dataset_root, "case_08")       # "show where the unused dollars sit today" -> "reaches its cap"
    terse = "Fund ad_36 in Mumbai; one more return would put it at 12.5%, above the 9% limit."
    plan = plan_case(Dataset(dataset_root), req, client=_client(tmp_path, rationales=[terse]))
    assert "reaches its cap" in plan.rationale or "could take" in plan.rationale
