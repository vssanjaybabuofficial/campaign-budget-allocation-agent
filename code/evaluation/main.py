"""Evaluator CLI (independent of `agent/`).

    python code/evaluation/main.py evaluate --pred output.csv --requests dataset/marketing_requests.csv \
        [--gold dataset/sample_output.csv] [--out code/evaluation/evaluation.md]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent))

from evaluation.verdicts import evaluate_row, render_markdown  # noqa: E402

DEFAULT_DATASET = EVAL_DIR.parent.parent / "dataset"


def _rows(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def cmd_evaluate(args: argparse.Namespace) -> int:
    requests, preds, gold = _rows(args.requests), _rows(args.pred), _rows(args.gold)
    verdicts = [evaluate_row(args.dataset, req, preds.get(cid), gold.get(cid)) for cid, req in requests.items()]
    extra = sorted(set(preds) - set(requests))
    md = render_markdown(verdicts, title=args.title)
    if extra:
        md += f"\nRows with no matching request (ignored): {', '.join(extra)}\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    counts = Counter(v.verdict for v in verdicts)
    print(f"{len(verdicts)} cases: PASS {counts['PASS']} WARN {counts['WARN']} FAIL {counts['FAIL']} -> {args.out}",
          file=sys.stderr)
    return 0


def cmd_usage(args: argparse.Namespace) -> int:
    from evaluation.usage import build_usage, render_usage  # noqa: PLC0415
    pre = None
    if args.preprocessing and args.preprocessing.exists():
        raw = json.loads(args.preprocessing.read_text(encoding="utf-8"))
        pre = {"calls": raw["calls"], "model": raw.get("model"),
               "prompt_tokens": raw["prompt_tokens"] + raw.get("cached_prompt_tokens", 0),
               "completion_tokens": raw["completion_tokens"] + raw.get("cached_completion_tokens", 0)}
    md = render_usage(build_usage(args.traces, preprocessing=pre))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"usage report -> {args.out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="campaign-evaluator")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", help="one verdict per scored case")
    ev.add_argument("--pred", type=Path, required=True)
    ev.add_argument("--requests", type=Path, required=True)
    ev.add_argument("--gold", type=Path, default=None)
    ev.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    ev.add_argument("--out", type=Path, default=EVAL_DIR / "evaluation.md")
    ev.add_argument("--title", default="Evaluation")
    ev.set_defaults(func=cmd_evaluate)
    us = sub.add_parser("usage", help="token usage and cost report from a run's traces")
    us.add_argument("--traces", type=Path, required=True)
    us.add_argument("--preprocessing", type=Path, default=None, help="creative-card usage JSON")
    us.add_argument("--out", type=Path, default=EVAL_DIR / "usage_report.md")
    us.set_defaults(func=cmd_usage)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
