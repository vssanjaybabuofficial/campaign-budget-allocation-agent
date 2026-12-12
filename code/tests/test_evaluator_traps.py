"""T3: evaluator v0 — independent recompute, verdicts, and guardrail traps.

The agent produces a correct row; each trap corrupts one thing and the
evaluator must FAIL it with the matching code.
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import to_row
from evaluation.verdicts import evaluate_row, render_markdown
from tests.fixtures.mutate import mutate

CODE_DIR = Path(__file__).resolve().parents[1]


def _request_rows(root):
    with open(root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def _gold_rows(root):
    with open(root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def _agent_row(root, case_id):
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == case_id)
    return to_row(plan_case(Dataset(root), req))


def _codes(verdict, severity=None):
    return {f.code for f in verdict.findings if severity is None or f.severity == severity}


def _edit(row, column, fn):
    out = dict(row)
    out[column] = json.dumps(fn(json.loads(row[column])))
    return out


@pytest.fixture(scope="module")
def req01(dataset_root):
    return _request_rows(dataset_root)["case_01"]


@pytest.fixture(scope="module")
def row01(dataset_root):
    return _agent_row(dataset_root, "case_01")


# --- the honest plan passes ------------------------------------------------------

def test_agent_plan_for_case01_has_no_hard_or_decision_findings(dataset_root, req01, row01):
    # Coverage WARNs (e.g. the timestamp the question asks for, delivered in T6) are allowed here;
    # this test guards the money, the metrics and the evidence.
    v = evaluate_row(dataset_root, req01, row01, gold_row=_gold_rows(dataset_root)["case_01"])
    assert v.verdict != "FAIL", v.findings
    assert [f for f in v.findings if f.dimension != "coverage"] == []


# --- guardrail traps: each must FAIL with the right code --------------------------

def test_trap_over_budget(dataset_root, req01, row01):
    bad = _edit(row01, "allocations_json",
                lambda a: a + [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 20}])
    bad["unallocated_budget_usd"] = "-5"
    v = evaluate_row(dataset_root, req01, bad)
    assert v.verdict == "FAIL" and "OVER_BUDGET" in _codes(v, "FAIL")


def test_trap_unallocated_does_not_add_up(dataset_root, req01, row01):
    v = evaluate_row(dataset_root, req01, {**row01, "unallocated_budget_usd": "0"})
    assert "UNALLOCATED_MISMATCH" in _codes(v, "FAIL")


def test_trap_ineligible_scope(dataset_root):
    reqs = _request_rows(dataset_root)
    ds = Dataset(dataset_root)
    ineligible = next(s for s in ds.scopes_for_case("case_02") if not s.eligible)
    row = _agent_row(dataset_root, "case_02")
    bad = _edit(row, "allocations_json",
                lambda a: a + [{"ad_variant_id": "ad_04", "scope": {"scope_id": ineligible.scope_id}, "allocation_usd": 10}])
    bad["unallocated_budget_usd"] = str(float(row["unallocated_budget_usd"]) - 10)
    v = evaluate_row(dataset_root, reqs["case_02"], bad)
    assert "SCOPE_INELIGIBLE" in _codes(v, "FAIL")


def test_trap_scope_from_another_case(dataset_root, req01, row01):
    bad = _edit(row01, "allocations_json",
                lambda a: [{**a[0], "scope": {"scope_id": "scope_54"}}, *a[1:]])
    assert "SCOPE_NOT_IN_CASE" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_source_reported_after_cutoff(dataset_root, req01, row01):
    bad = _edit(row01, "evidence_refs_json",
                lambda e: e + [{"source_id": "secondary-report_05", "detail": "Seattle text settled 0/28"}])
    assert "SOURCE_AFTER_CUTOFF" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_nonexistent_source(dataset_root, req01, row01):
    bad = _edit(row01, "evidence_refs_json", lambda e: e + [{"source_id": "outcome-report_99999", "detail": "x"}])
    assert "UNKNOWN_SOURCE" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_funding_an_ad_that_fails_the_secondary_limit(dataset_root, req01, row01):
    # ad_13 in Boston is the cheapest (6 USD) but has 12% uninstalls against a 10% limit.
    bad = _edit(row01, "allocations_json",
                lambda a: [x if x["scope"]["scope_id"] != "scope_110" else {**x, "ad_variant_id": "ad_13"} for x in a])
    assert "SECONDARY_NOT_MET" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_funding_an_ad_whose_secondary_is_pending(dataset_root, req01, row01):
    bad = _edit(row01, "allocations_json",
                lambda a: [x if x["scope"]["scope_id"] != "scope_29" else {**x, "ad_variant_id": "ad_12"} for x in a])
    assert "SECONDARY_NOT_MET" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_over_ad_limit(dataset_root, req01, row01):
    bad = _edit(row01, "allocations_json",
                lambda a: [x if x["scope"]["scope_id"] != "scope_110" else {**x, "allocation_usd": 60} for x in a])
    bad["unallocated_budget_usd"] = "10"
    assert "OVER_AD_LIMIT" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


def test_trap_decoy_event_used_as_primary(dataset_root, req01, row01):
    # Seattle video: 30 attributed installs (funnel) vs 15 fulfilled orders (success event).
    def decoy(metrics):
        for m in metrics:
            if (m["ad_variant_id"], m["scope"]["scope_id"]) == ("ad_13", "scope_29"):
                m["qualifying_outcomes"] = 30
                m["primary"]["value"] = 3.0
        return metrics
    v = evaluate_row(dataset_root, req01, _edit(row01, "decision_metrics_json", decoy))
    assert {"DECOY_EVENT", "METRIC_MISMATCH"} <= _codes(v, "FAIL")


def test_trap_wrong_meets_limit_flag(dataset_root, req01, row01):
    def flip(metrics):
        for m in metrics:
            if (m["ad_variant_id"], m["scope"]["scope_id"]) == ("ad_13", "scope_110"):
                m["secondary"]["meets_limit"] = True
        return metrics
    assert "METRIC_MISMATCH" in _codes(evaluate_row(dataset_root, req01, _edit(row01, "decision_metrics_json", flip)), "FAIL")


def test_trap_broken_json_cell(dataset_root, req01, row01):
    v = evaluate_row(dataset_root, req01, {**row01, "comparisons_json": "{not json"})
    assert "CONTRACT" in _codes(v, "FAIL")


def test_trap_fractional_allocation(dataset_root, req01, row01):
    bad = _edit(row01, "allocations_json",
                lambda a: [x if x["scope"]["scope_id"] != "scope_29" else {**x, "allocation_usd": 109.5} for x in a])
    bad["unallocated_budget_usd"] = "15.5"
    assert "NON_INTEGER_ALLOCATION" in _codes(evaluate_row(dataset_root, req01, bad), "FAIL")


# --- mutated-fixture trap: the data changes, the old plan must now FAIL -----------

def test_trap_mutated_fixture_flips_the_verdict(tmp_path, dataset_root, req01, row01):
    root = mutate(tmp_path / "ds", "case_scopes.sqlite",
                  "UPDATE case_scopes SET eligible=0 WHERE scope_id='scope_29'")
    new_row = _agent_row(root, "case_01")
    funded = {a["scope"]["scope_id"] for a in json.loads(new_row["allocations_json"])}
    assert "scope_29" not in funded                                   # the agent adapts
    assert evaluate_row(root, req01, new_row).verdict != "FAIL"       # its new plan is clean
    old = evaluate_row(root, req01, row01)                            # yesterday's plan is not
    assert old.verdict == "FAIL" and "SCOPE_INELIGIBLE" in _codes(old, "FAIL")


# --- soft findings and reporting -----------------------------------------------

def test_gold_allocation_difference_is_a_warning(dataset_root, req01, row01):
    gold = dict(_gold_rows(dataset_root)["case_01"])
    gold["allocations_json"] = json.dumps([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}])
    gold["unallocated_budget_usd"] = "125"
    v = evaluate_row(dataset_root, req01, row01, gold_row=gold)
    assert v.verdict == "WARN" and "GOLD_ALLOCATION_DIFF" in _codes(v, "WARN")


def test_missing_rationale_is_a_warning(dataset_root, req01, row01):
    v = evaluate_row(dataset_root, req01, {**row01, "rationale": ""})
    assert "EMPTY_RATIONALE" in _codes(v, "WARN")


def test_findings_are_grouped_by_dimension(dataset_root, req01, row01):
    bad = _edit(row01, "evidence_refs_json", lambda e: e + [{"source_id": "secondary-report_05", "detail": "x"}])
    v = evaluate_row(dataset_root, req01, bad)
    assert {f.dimension for f in v.findings} <= {"evidence", "reasoning", "decision", "contract", "coverage"}
    assert next(f for f in v.findings if f.code == "SOURCE_AFTER_CUTOFF").dimension == "evidence"


def test_markdown_has_one_verdict_line_per_case(dataset_root, req01, row01):
    v = evaluate_row(dataset_root, req01, row01)
    md = render_markdown([v])
    assert re.search(r"^\| case_01 \| (PASS|WARN) \|", md, re.M)


# --- independence + CLI -------------------------------------------------------------

def test_evaluator_does_not_import_the_agent():
    for path in (CODE_DIR / "evaluation").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+agent\b", text, re.M), path.name


def test_cli_writes_one_verdict_per_case_and_no_fail_on_samples(dataset_root, tmp_path):
    pred, md = tmp_path / "pred.csv", tmp_path / "evaluation.md"
    subprocess.run([sys.executable, str(CODE_DIR / "main.py"), "run", "--input",
                    str(dataset_root / "sample_marketing_requests.csv"), "--no-llm", "--out", str(pred)],
                   check=True, cwd=CODE_DIR, capture_output=True)
    subprocess.run([sys.executable, str(CODE_DIR / "evaluation" / "main.py"), "evaluate",
                    "--pred", str(pred), "--requests", str(dataset_root / "sample_marketing_requests.csv"),
                    "--gold", str(dataset_root / "sample_output.csv"), "--out", str(md)],
                   check=True, cwd=CODE_DIR, capture_output=True)
    lines = [l for l in md.read_text(encoding="utf-8").splitlines() if re.match(r"^\| case_\d+ \|", l)]
    assert len(lines) == 37
    assert not any("| FAIL |" in l for l in lines)
