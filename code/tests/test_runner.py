"""T11: parallel, resumable, crash-isolated runs, and less LLM work per case."""
import json

import pytest

from agent.data import Dataset, load_requests
from agent.intent import build_intent
from agent.llm import LLMClient
from agent.runner import code_version, run_cases
from agent.tools import gather_evidence
from tests.test_llm import FakeTransport

CASES = ["case_01", "case_02", "case_34", "case_636"]


def _reqs(root):
    wanted = set(CASES)
    return [r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id in wanted]


def test_rows_come_back_in_input_order_and_match_sequential(dataset_root, tmp_path):
    seq, s1 = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path / "a", workers=1)
    par, s2 = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path / "b", workers=4)
    assert [r["case_id"] for r in seq] == [r.case_id for r in _reqs(dataset_root)]
    assert seq == par and s1["planned"] == s2["planned"] == len(CASES)


def test_resume_reuses_finished_cases_and_replans_only_the_missing(dataset_root, tmp_path):
    first, _ = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=2)
    (tmp_path / "case_34.json").unlink()                      # as if the run died before this case
    again, stats = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=2, resume=True)
    assert (stats["reused"], stats["planned"]) == (3, 1)
    assert again == first


def test_traces_from_other_code_are_not_reused(dataset_root, tmp_path):
    run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=1)
    trace = tmp_path / "case_01.json"
    t = json.loads(trace.read_text(encoding="utf-8"))
    t["code_version"] = "something-older"
    trace.write_text(json.dumps(t), encoding="utf-8")
    _, stats = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=1, resume=True)
    assert stats["planned"] == 1 and stats["reused"] == len(CASES) - 1


def test_a_crashing_case_gets_a_safe_row_and_is_replanned_on_resume(dataset_root, tmp_path, monkeypatch):
    import agent.runner as runner
    real = runner.plan_case

    def flaky(ds, req, **kw):
        if req.case_id == "case_02":
            raise RuntimeError("boom")
        return real(ds, req, **kw)

    monkeypatch.setattr(runner, "plan_case", flaky)
    rows, stats = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=2)
    crashed = next(r for r in rows if r["case_id"] == "case_02")
    assert crashed["allocations_json"] == "[]" and stats["errors"] == 1
    monkeypatch.setattr(runner, "plan_case", real)
    rows2, stats2 = run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=2, resume=True)
    assert stats2["planned"] == 1 and next(r for r in rows2 if r["case_id"] == "case_02")["allocations_json"] != "[]"


def test_no_partial_trace_files_are_left_behind(dataset_root, tmp_path):
    run_cases(dataset_root, _reqs(dataset_root), None, tmp_path, workers=4)
    assert not list(tmp_path.glob("*.tmp")) and len(list(tmp_path.glob("*.json"))) == len(CASES)


def test_code_version_is_stable_and_short():
    assert code_version() == code_version() and len(code_version()) == 12


# --- less LLM work per case ---------------------------------------------------------------

def _intent_calls(root, case_id, tmp_path):
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == case_id)
    t = FakeTransport('{"excluded_markets": [], "test_element": null, "test_change": null}')
    build_intent(gather_evidence(Dataset(root), req), LLMClient(cache_dir=tmp_path, transport=t))
    return len(t.calls)


def test_intent_llm_is_skipped_when_it_cannot_change_anything(dataset_root, tmp_path):
    assert _intent_calls(dataset_root, "case_02", tmp_path / "a") == 0       # no test ask, no closure wording


@pytest.mark.parametrize("case_id", ["case_01", "case_04"])                    # a test ask; a closed market
def test_intent_llm_is_still_used_when_it_can_help(dataset_root, tmp_path, case_id):
    assert _intent_calls(dataset_root, case_id, tmp_path) == 1


def test_writer_fact_sheet_has_no_evidence_dump(dataset_root):
    from agent.pipeline import plan_case
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_01")
    assert "evidence" not in plan_case(Dataset(dataset_root), req).meta["fact_sheet"]
