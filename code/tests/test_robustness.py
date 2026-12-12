"""T7g: small robustness fixes from the branch review."""
import csv
from datetime import date

from agent.comparisons import _money as comp_money
from agent.comparisons import _resolve_date
from agent.data import Dataset, load_requests
from agent.llm import LLMClient
from agent.pipeline import _money as plan_money
from agent.pipeline import safe_plan
from agent.schema import to_row
from agent.tools import gather_evidence
from agent.verifier import verify_plan
from evaluation.verdicts import evaluate_row
from tests.fixtures.mutate import copy_dataset
from tests.test_llm import FakeTransport


def test_blocked_case_still_gets_a_safe_row(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    plan = safe_plan(req, ["OVER_BUDGET: allocations 300 exceed budget 180"])
    row = to_row(plan)
    assert row["allocations_json"] == "[]" and float(row["unallocated_budget_usd"]) == 180
    assert "withheld" in row["rationale"].lower()
    assert verify_plan(gather_evidence(Dataset(dataset_root), req), plan) == []


def test_runner_writes_safe_rows_instead_of_dropping_cases():
    import inspect
    from agent import runner
    source = inspect.getsource(runner._plan_one)
    assert source.count("safe_plan(") == 2          # one for a verifier block, one for a crash


def test_usage_summary_reports_cached_tokens_separately(tmp_path):
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(prompt_tokens=30, completion_tokens=5))
    client.chat_json("s", "u")
    client.chat_json("s", "u")          # served from cache
    u = client.usage_summary()
    assert (u["prompt_tokens"], u["completion_tokens"]) == (30, 5)
    assert (u["cached_prompt_tokens"], u["cached_completion_tokens"]) == (30, 5)


def test_negative_money_is_formatted_with_the_sign_first():
    assert plan_money(-1004.22) == "-$1,004.22"
    assert comp_money(-1004.22) == "-$1,004.22"
    assert plan_money(1500) == "$1,500"


def test_february_29_does_not_crash():
    assert _resolve_date("February 29", date(2027, 1, 10)) in (None, date(2028, 2, 29))
    assert _resolve_date("February 29", date(2028, 1, 10)) == date(2028, 2, 29)


def test_evaluator_handles_a_dataset_path_with_a_quote(dataset_root, tmp_path):
    root = copy_dataset(tmp_path / "it's a copy")
    with open(root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        req_row = next(r for r in csv.DictReader(fh) if r["case_id"] == "case_01")
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    from agent.pipeline import plan_case
    v = evaluate_row(root, req_row, to_row(plan_case(Dataset(root), req)))
    assert v.verdict != "FAIL"
