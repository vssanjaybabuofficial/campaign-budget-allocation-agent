"""T2: end-to-end --no-llm run for Starbucks case_01 against the gold row."""
import csv
import json
import subprocess
import sys

import pytest

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


@pytest.fixture(scope="module")
def row(dataset_root, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "out.csv"
    code_dir = dataset_root.parent / "code"
    subprocess.run([sys.executable, str(code_dir / "main.py"), "run",
                    "--input", str(dataset_root / "sample_marketing_requests.csv"),
                    "--case", "case_01", "--no-llm", "--out", str(out)], check=True, cwd=code_dir)
    with open(out, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == HEADER
        rows = list(reader)
    assert len(rows) == 1
    return rows[0]


@pytest.fixture(scope="module")
def gold(dataset_root):
    with open(dataset_root / "sample_output.csv", newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == "case_01")


def test_header_matches_submission_contract(dataset_root):
    with open(dataset_root / "output.csv", newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == HEADER


def test_every_json_cell_is_an_array(row):
    for col in HEADER:
        if col.endswith("_json"):
            assert isinstance(json.loads(row[col]), list), col


def test_allocations_match_gold(row, gold):
    norm = lambda cell: sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(cell))
    assert norm(row["allocations_json"]) == norm(gold["allocations_json"])
    assert float(row["unallocated_budget_usd"]) == float(gold["unallocated_budget_usd"])


def test_decision_metrics_match_gold(row, gold):
    def norm(cell):
        out = {}
        for m in json.loads(cell):
            p, s = m["primary"], m["secondary"]
            out[(m["ad_variant_id"], m["scope"]["scope_id"])] = (
                p["name"], p["value"], p["status"], s["name"], s["value"], s["status"], s["operator"],
                float(s["limit"]), s["meets_limit"])
        return out
    assert norm(row["decision_metrics_json"]) == norm(gold["decision_metrics_json"])


def test_metrics_carry_spend_and_qualifying_outcomes(row):
    m = next(m for m in json.loads(row["decision_metrics_json"])
             if (m["ad_variant_id"], m["scope"]["scope_id"]) == ("ad_13", "scope_29"))
    assert (m["spend_usd"], m["qualifying_outcomes"]) == (90.0, 15)


def test_decision_metrics_report_only_eligible_scopes(dataset_root):
    # Gold rule across all 37 samples: 270/270 metric entries are eligible scopes.
    from agent.data import Dataset, load_requests
    from agent.pipeline import plan_case
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_02")
    ds = Dataset(dataset_root)
    plan = plan_case(ds, req)
    eligible = {s.scope_id for s in ds.scopes_for_case("case_02") if s.eligible}
    assert plan.decision_metrics, "case_02 has eligible scopes with deliveries"
    assert {m.scope_id for m in plan.decision_metrics} <= eligible


def test_rationale_is_not_empty(row):
    assert len(row["rationale"]) > 20
