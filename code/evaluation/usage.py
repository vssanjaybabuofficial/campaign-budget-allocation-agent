"""Token usage and cost report for one run, built from that run's per-case traces.

Every LLM call a case made is in its trace (`llm_calls`). A call served from the
response cache costs nothing in that run but is still reported, separately, at the
tokens it originally took — so a rerun on a warm cache never looks free. Creative
card building is a one-time preprocessing step and is reported in its own section.
Models run locally through Ollama: there is no per-token price, so the estimated
cost is $0.00 (hardware and electricity are not estimated).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

PROVIDER = "Ollama (local inference)"
PRICE_PER_MTOK_USD = 0.0          # local model: no API price


def build_usage(traces_dir: Path, preprocessing: dict[str, Any] | None = None) -> dict[str, Any]:
    traces = sorted(Path(traces_dir).glob("*.json"))
    calls = []
    for path in traces:
        calls += json.loads(path.read_text(encoding="utf-8")).get("llm_calls", [])
    n = len(traces)

    def agg(records: list[dict[str, Any]]) -> dict[str, int]:
        billed = [r for r in records if not r["cached"]]
        cached = [r for r in records if r["cached"]]
        out = {
            "calls": len(records), "cached_calls": len(cached),
            "failed_calls": sum(1 for r in records if r.get("error")),
            "prompt_tokens": sum(r["prompt_tokens"] for r in records),
            "completion_tokens": sum(r["completion_tokens"] for r in records),
            "billed_total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in billed),
            "cached_total_tokens": sum(r["prompt_tokens"] + r["completion_tokens"] for r in cached),
        }
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
        return out

    by_model: dict[str, list] = defaultdict(list)
    by_purpose: dict[tuple[str, str], list] = defaultdict(list)
    for c in calls:
        by_model[c["model"]].append(c)
        by_purpose[(c["model"], c["purpose"])].append(c)
    usage = {"provider": PROVIDER, "requests": n, **agg(calls),
             "by_model": {m: agg(v) for m, v in sorted(by_model.items())},
             "by_purpose": {f"{m} / {p}": agg(v) for (m, p), v in sorted(by_purpose.items())}}
    usage["avg_tokens_per_request"] = round(usage["total_tokens"] / n) if n else 0
    usage["avg_calls_per_request"] = round(usage["calls"] / n, 2) if n else 0
    usage["estimated_cost_usd"] = round(usage["total_tokens"] / 1e6 * PRICE_PER_MTOK_USD, 2)
    usage["cost_per_request_usd"] = round(usage["estimated_cost_usd"] / n, 4) if n else 0.0
    usage["preprocessing"] = preprocessing
    return usage


def _n(x: int | float) -> str:
    return f"{x:,}"


def render_usage(u: dict[str, Any]) -> str:
    lines = [
        "# Token usage and cost report", "",
        "Final full-dataset run that produced the submitted `output.csv`. Figures come from the per-case agent "
        "traces (every LLM call is recorded with its token counts).", "",
        "## Summary", "",
        "| Item | Value |", "| --- | --- |",
        f"| Model provider | {u['provider']} |",
        f"| Models | {', '.join(u['by_model']) or '-'} |",
        f"| Requests in run | {u['requests']} |",
        f"| Model calls | {_n(u['calls'])} ({_n(u['cached_calls'])} served from the response cache, "
        f"{_n(u['failed_calls'])} failed and fell back to deterministic text) |",
        f"| Input (prompt) tokens | {_n(u['prompt_tokens'])} |",
        f"| Output (completion) tokens | {_n(u['completion_tokens'])} |",
        f"| Total tokens | {_n(u['total_tokens'])} (computed in this run: {_n(u['billed_total_tokens'])}; "
        f"from cache: {_n(u['cached_total_tokens'])}) |",
        f"| Average tokens per request | {_n(u['avg_tokens_per_request'])} |",
        f"| Average model calls per request | {u['avg_calls_per_request']} |",
        f"| Estimated total cost | ${u['estimated_cost_usd']:.2f} |",
        f"| Estimated cost per request | ${u['cost_per_request_usd']:.4f} |", "",
        "Cost: the models run locally through Ollama, so there is no per-token API charge. Hardware and "
        "electricity are not estimated.", "",
        "## Per model", "", "| Model | Calls | Input tokens | Output tokens | Total tokens |",
        "| --- | --- | --- | --- | --- |",
        *[f"| {m} | {_n(a['calls'])} | {_n(a['prompt_tokens'])} | {_n(a['completion_tokens'])} | {_n(a['total_tokens'])} |"
          for m, a in u["by_model"].items()],
        "", "## Per model and purpose", "", "| Model / purpose | Calls | Input tokens | Output tokens | Total tokens |",
        "| --- | --- | --- | --- | --- |",
        *[f"| {k} | {_n(a['calls'])} | {_n(a['prompt_tokens'])} | {_n(a['completion_tokens'])} | {_n(a['total_tokens'])} |"
          for k, a in u["by_purpose"].items()],
        "",
    ]
    pre = u.get("preprocessing")
    if pre:
        total = pre["prompt_tokens"] + pre["completion_tokens"]
        lines += ["## Creative cards (one-time preprocessing)", "",
                  f"Vision descriptions of the {pre.get('media_files', '-')} distinct media files (one frame per second of each video, one per "
                  "image), built once before the run and cached; the run only reads them.", "",
                  "| Item | Value |", "| --- | --- |",
                  f"| Model | {pre.get('model', '-')} |", f"| Model calls | {_n(pre['calls'])} |",
                  f"| Input tokens | {_n(pre['prompt_tokens'])} |", f"| Output tokens | {_n(pre['completion_tokens'])} |",
                  f"| Total tokens | {_n(total)} |", "| Estimated cost | $0.00 (local) |", "",
                  "## Overall (run + preprocessing)", "", "| Item | Value |", "| --- | --- |",
                  f"| Model calls | {_n(u['calls'] + pre['calls'])} |",
                  f"| Total tokens | {_n(u['total_tokens'] + total)} |",
                  f"| Estimated total cost | $0.00 |", ""]
    return "\n".join(lines)
