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
from agent.pipeline import plan_case, safe_plan  # noqa: E402
from agent.schema import HEADER, to_row  # noqa: E402
from agent.tools import gather_evidence  # noqa: E402
from agent.trace import write_trace  # noqa: E402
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
        ev = gather_evidence(ds, req)
        violations = verify_plan(ev, plan, excluded_scope_ids=plan.meta["intent"]["excluded_scope_ids"])
        if violations:
            # Never drop a case: write a safe zero-allocation row that says why the plan was withheld.
            failures += 1
            for v in violations:
                print(f"{req.case_id} {v.code}: {v.detail}", file=sys.stderr)
            plan = safe_plan(req, [f"{v.code}: {v.detail}" for v in violations])
        row = to_row(plan)
        write_trace(args.traces_dir, req, ev, plan, row, violations)
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out} ({failures} withheld by the verifier as safe zero rows)", file=sys.stderr)
    if client:
        u = client.usage_summary()
        print(f"llm {u['model']}: {u['calls']} calls ({u['cached_calls']} cached, {u['failed_calls']} failed), "
              f"{u['prompt_tokens']} prompt + {u['completion_tokens']} completion tokens", file=sys.stderr)
    return 1 if failures else 0


def cmd_build_creatives(args: argparse.Namespace) -> int:
    """One-time, cached vision pass over the media the requests can reach."""
    from agent.creative import build_card  # noqa: PLC0415 — only this command needs ffmpeg
    ds = Dataset(args.dataset)
    sql = "SELECT DISTINCT media_path FROM ads WHERE media_path != ''"
    params: list[str] = []
    if args.campaign:
        sql += f" AND campaign_id IN ({','.join('?' * len(args.campaign))})"
        params = list(args.campaign)
    paths = [r[0] for r in ds.execute("ads", sql + " ORDER BY media_path", params)]
    client = LLMClient(cache_dir=args.cache_dir, model=args.model, host=args.ollama_host)
    failed = 0
    for i, media_path in enumerate(paths, 1):
        card = build_card(args.dataset, media_path, client, args.cache_dir / "creatives")
        errors = [f for f in card.get("frames", []) if f.get("error")] + ([card] if card.get("error") else [])
        failed += bool(errors)
        n = len(card.get("frames", [])) or 1
        print(f"[{i}/{len(paths)}] {media_path}: {card['kind']}, {n} view(s){' — ERRORS' if errors else ''}", file=sys.stderr)
    u = client.usage_summary()
    print(f"cards: {len(paths) - failed} ok, {failed} with errors (not cached); llm {u['calls']} calls "
          f"({u['cached_calls']} cached), {u['prompt_tokens']} prompt + {u['completion_tokens']} completion tokens",
          file=sys.stderr)
    return 1 if failed else 0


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
    run.add_argument("--traces-dir", type=Path, default=CODE_DIR / "traces")
    run.set_defaults(func=cmd_run)
    bc = sub.add_parser("build-creatives", help="describe media once with the vision model (cached)")
    bc.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    bc.add_argument("--campaign", action="append", help="limit to these campaign ids (repeatable)")
    bc.add_argument("--model", default=DEFAULT_MODEL)
    bc.add_argument("--ollama-host", default=DEFAULT_HOST)
    bc.add_argument("--cache-dir", type=Path, default=CODE_DIR / "cache")
    bc.set_defaults(func=cmd_build_creatives)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
