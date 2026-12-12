"""CLI entry point.

    python code/main.py run --input dataset/sample_marketing_requests.csv --out code/out/sample_output.csv [--case case_01] [--no-llm]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from agent.data import Dataset, load_requests  # noqa: E402
from agent.llm import DEFAULT_HOST, DEFAULT_MODEL, LLMClient  # noqa: E402
from agent.runner import run_cases  # noqa: E402
from agent.schema import HEADER, to_row  # noqa: E402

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
    rows, stats = run_cases(args.dataset, requests, client, args.traces_dir, workers=args.workers, resume=args.resume)
    failures = stats["withheld"] + stats["errors"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out} (planned {stats['planned']}, reused {stats['reused']}, "
          f"withheld {stats['withheld']}, errors {stats['errors']})", file=sys.stderr)
    if client:
        u = client.usage_summary()
        print(f"llm {u['model']}: {u['calls']} calls ({u['cached_calls']} cached, {u['failed_calls']} failed), "
              f"{u['prompt_tokens']} prompt + {u['completion_tokens']} completion tokens", file=sys.stderr)
    return 1 if failures else 0


def cmd_build_creatives(args: argparse.Namespace) -> int:
    """One-time, cached vision pass over the media the requests can reach."""
    from agent.creative import build_card  # noqa: PLC0415 — only this command needs ffmpeg
    from agent.creative import build_all, media_files, media_to_describe, preprocessing_usage  # noqa: PLC0415
    ds = Dataset(args.dataset)
    paths = media_to_describe(ds)
    if args.campaign:
        wanted: set[str] = set()
        for cid in args.campaign:
            for (mp,) in ds.execute("ads", "SELECT media_path FROM ads WHERE campaign_id = ?", (cid,)):
                wanted.update(media_files(mp))
        paths = [p for p in paths if p in wanted]
    client = LLMClient(cache_dir=args.cache_dir, model=args.model, host=args.ollama_host)
    done = [0]

    def one(media_path: str) -> None:
        card = build_card(args.dataset, media_path, client, args.cache_dir / "creatives")
        done[0] += 1
        bad = [f for f in card.get("frames", []) if f.get("error")] or ([card] if card.get("error") else [])
        print(f"[{done[0]}/{len(paths)}] {media_path}: {card['kind']}, {len(card.get('frames', [])) or 1} view(s)"
              f"{' — model errors, not cached' if bad else ''}", file=sys.stderr, flush=True)
        if bad:
            raise RuntimeError("vision model errors; card not cached")

    ok, errors = build_all(paths, one)
    failed = len(errors)
    for path, err in errors.items():
        print(f"FAILED {path}: {err}", file=sys.stderr)
    u = client.usage_summary()
    (args.cache_dir / "creatives").mkdir(parents=True, exist_ok=True)
    total = preprocessing_usage(args.cache_dir / "creatives", model=client.model)
    (args.cache_dir / "creatives" / "_usage.json").write_text(json.dumps(total, indent=1), encoding="utf-8")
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
    run.add_argument("--workers", type=int, default=1, help="cases planned in parallel")
    run.add_argument("--resume", action="store_true", help="reuse finished cases from the traces directory")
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
