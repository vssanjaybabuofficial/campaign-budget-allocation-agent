"""T7a: constraints stated in the question text (shared caps) are enforced everywhere."""
import csv
import dataclasses
import json
import re
from datetime import date

import pytest

from agent.constraints import shared_caps
from agent.data import Dataset, load_requests
from agent.pipeline import plan_case
from agent.schema import AllocationOut, to_row
from agent.tools import gather_evidence
from agent.verifier import verify_plan
from evaluation.verdicts import evaluate_row

FULL = "marketing_requests.csv"


def _req(root, case_id, csv_name=FULL):
    return next(r for r in load_requests(root / csv_name) if r.case_id == case_id)


def _req_row(root, case_id):
    with open(root / FULL, newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)


# --- parsing ---------------------------------------------------------------------------

def test_shared_cap_uses_the_latest_value_effective_by_as_of(dataset_root):
    (cap,) = shared_caps(_req(dataset_root, "case_82"))
    assert cap.ad_ids == frozenset({"ad_135", "ad_136"})
    assert (cap.cap_usd, cap.effective_on) == (110.0, date(2026, 10, 5))


def test_a_cap_not_yet_effective_is_ignored(dataset_root):
    req = dataclasses.replace(_req(dataset_root, "case_82"), as_of=date(2026, 10, 1))
    (cap,) = shared_caps(req)
    assert (cap.cap_usd, cap.effective_on) == (133.0, date(2026, 9, 29))


def test_no_cap_statement_means_no_shared_cap(dataset_root):
    assert shared_caps(_req(dataset_root, "case_01", "sample_marketing_requests.csv")) == []


# --- enforcement ----------------------------------------------------------------------------

def test_case82_respects_the_shared_cap(dataset_root):
    plan = plan_case(Dataset(dataset_root), _req(dataset_root, "case_82"))
    covered = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in {"ad_135", "ad_136"})
    assert covered <= 110
    assert "case_82" in {e.source_id for e in plan.evidence_refs}


def _shared_cap_cases(root):
    with open(root / FULL, newline="", encoding="utf-8") as fh:
        return [r["case_id"] for r in csv.DictReader(fh) if "shared cap covers" in r["question"]]


def test_no_plan_exceeds_a_stated_shared_cap(dataset_root):
    ds = Dataset(dataset_root)
    cases = _shared_cap_cases(dataset_root)
    assert len(cases) == 18
    for cid in cases:
        req = _req(dataset_root, cid)
        plan = plan_case(ds, req)
        for cap in shared_caps(req):
            covered = sum(a.allocation_usd for a in plan.allocations if a.ad_variant_id in cap.ad_ids)
            assert covered <= cap.cap_usd, (cid, covered, cap.cap_usd)


def _old_case82_plan(root):
    req = _req(root, "case_82")
    plan = plan_case(Dataset(root), req)
    allocs = [AllocationOut("ad_135", "scope_1381", 72), AllocationOut("ad_136", "scope_1382", 53)]
    return req, dataclasses.replace(plan, allocations=allocs, unallocated_budget_usd=req.budget_usd - 125)


def test_verifier_rejects_a_plan_over_the_shared_cap(dataset_root):
    req, old = _old_case82_plan(dataset_root)
    codes = {v.code for v in verify_plan(gather_evidence(Dataset(dataset_root), req), old)}
    assert "OVER_SHARED_CAP" in codes


def test_evaluator_fails_a_plan_over_the_shared_cap_independently(dataset_root):
    _, old = _old_case82_plan(dataset_root)
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_82"), to_row(old))
    assert "OVER_SHARED_CAP" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_evaluator_shared_cap_parser_does_not_import_the_agent():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "evaluation" / "recompute.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+agent\b", text, re.M)
