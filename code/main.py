"""CLI entry point.

    python code/main.py run --input dataset/sample_marketing_requests.csv --out code/out/sample_output.csv [--case case_01] [--no-llm]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from agent.data import Dataset, load_requests  # noqa: E402
from agent.llm import DEFAULT_HOST, DEFAULT_MODEL, LLMClient  # noqa: E402
from agent.pipeline import plan_case  # noqa: E402
from agent.schema import HEADER, to_row  # noqa: E402
from agent.tools import gather_evidence  # noqa: E402
from agent.verifier import verify_plan  # noqa: E402

DEFAULT_DATASET = CODE_DIR.parent / "dataset"


def cmd_run(args: argparse.Namespace) -> int:
    ds = Dataset(args.dataset)
    requests = load_requests(args.input)
    if args.case:
        wanted = set(args.case)
        requests = [r for r in requests if r.case_id in wanted]
        missing = wanted - {r.case_id for r in requests}
        if missing:
            print(f"unknown case ids: {sorted(missing)}", file=sys.stderr)
            return 2

    client = None if args.no_llm else LLMClient(cache_dir=args.cache_dir, model=args.model, host=args.ollama_host)
    rows, failures = [], 0
    for req in requests:
        plan = plan_case(ds, req, client=client)
        violations = verify_plan(gather_evidence(ds, req), plan,
                                 excluded_scope_ids=plan.meta["intent"]["excluded_scope_ids"])
        if violations:
            failures += 1
            for v in violations:
                print(f"{req.case_id} {v.code}: {v.detail}", file=sys.stderr)
            continue
        rows.append(to_row(plan))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out} ({failures} blocked by verifier)", file=sys.stderr)
    if client:
        u = client.usage_summary()
        print(f"llm {u['model']}: {u['calls']} calls ({u['cached_calls']} cached, {u['failed_calls']} failed), "
              f"{u['prompt_tokens']} prompt + {u['completion_tokens']} completion tokens", file=sys.stderr)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="campaign-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="plan every request in a CSV")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--case", action="append", help="limit to these case ids (repeatable)")
    run.add_argument("--no-llm", action="store_true", help="regex intent + templated prose only")
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--ollama-host", default=DEFAULT_HOST)
    run.add_argument("--cache-dir", type=Path, default=CODE_DIR / "cache")
    run.set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
