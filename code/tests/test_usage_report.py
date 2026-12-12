"""T12: the token usage and cost report, built from the run's own traces."""
import json

from evaluation.usage import build_usage, render_usage


def _trace(dir_, case_id, calls):
    (dir_ / f"{case_id}.json").write_text(json.dumps({"case_id": case_id, "llm_calls": calls}), encoding="utf-8")


def _call(purpose, p, c, cached=False, model="gemma4:latest"):
    return {"purpose": purpose, "tag": None, "model": model, "cached": cached, "prompt_tokens": p,
            "completion_tokens": c, "latency_ms": 10, "error": None}


def test_totals_and_per_request_averages(tmp_path):
    _trace(tmp_path, "case_1", [_call("intent", 300, 20), _call("writer", 2000, 80)])
    _trace(tmp_path, "case_2", [_call("writer", 1800, 60, cached=True)])
    u = build_usage(tmp_path)
    assert u["requests"] == 2 and u["calls"] == 3
    assert (u["prompt_tokens"], u["completion_tokens"], u["total_tokens"]) == (4100, 160, 4260)
    assert u["billed_total_tokens"] == 2400 and u["cached_total_tokens"] == 1860
    assert u["avg_tokens_per_request"] == 2130


def test_per_model_breakdown_and_local_cost(tmp_path):
    _trace(tmp_path, "case_1", [_call("writer", 100, 10), _call("writer", 50, 5, model="other:1b")])
    u = build_usage(tmp_path)
    assert set(u["by_model"]) == {"gemma4:latest", "other:1b"}
    assert u["estimated_cost_usd"] == 0.0 and u["cost_per_request_usd"] == 0.0


def test_preprocessing_usage_is_reported_separately(tmp_path):
    _trace(tmp_path, "case_1", [_call("writer", 100, 10)])
    pre = {"calls": 5, "prompt_tokens": 1300, "completion_tokens": 200, "model": "gemma4:latest"}
    md = render_usage(build_usage(tmp_path, preprocessing=pre))
    for token in ["Ollama", "gemma4:latest", "Requests in run | 1", "Total tokens", "Average tokens per request",
                  "Estimated total cost", "Creative cards (one-time preprocessing)", "1,300"]:
        assert token in md, token


def test_no_secrets_or_paths_in_the_report(tmp_path):
    _trace(tmp_path, "case_1", [_call("writer", 100, 10)])
    md = render_usage(build_usage(tmp_path))
    assert "/Users/" not in md and "key" not in md.lower()


# --- file-level contract check in the evaluator ---------------------------------------------

import csv as _csv

from evaluation.main import contract_check


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]


def test_contract_check_passes_a_well_formed_file(dataset_root, tmp_path):
    pred = tmp_path / "out.csv"
    _write(pred, HEADER, [["case_1"] + ["[]", "0", "[]", "[]", "[]", "[]", "x"]])
    assert contract_check(pred, ["case_1"], dataset_root / "output.csv") == []


def test_contract_check_catches_header_duplicates_missing_and_extra(dataset_root, tmp_path):
    pred = tmp_path / "out.csv"
    _write(pred, HEADER[:-1] + ["notes"], [["case_1"] + ["[]"] * 7, ["case_1"] + ["[]"] * 7, ["case_9"] + ["[]"] * 7])
    problems = " ".join(contract_check(pred, ["case_1", "case_2"], dataset_root / "output.csv"))
    for token in ["header", "duplicate", "case_2", "case_9"]:
        assert token in problems, token
