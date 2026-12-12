"""Parallel, resumable, crash-isolated execution of many requests.

- Each finished case is written atomically as its trace (which includes its output row).
- `resume=True` reuses a case only if its trace was produced by the same agent code
  (`code_version`, a hash of code/agent/*.py) and did not end in an error; everything else
  is planned again. A crash therefore never restarts the run from zero.
- An exception in one case becomes a safe zero-allocation row; the run continues.
- Each worker thread opens its own read-only Dataset; rows always come back in input order.
"""
from __future__ import annotations

import functools
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agent.data import Dataset, Request
from agent.llm import LLMClient
from agent.pipeline import plan_case, safe_plan
from agent.schema import to_row
from agent.tools import gather_evidence
from agent.trace import write_trace
from agent.verifier import verify_plan

AGENT_DIR = Path(__file__).resolve().parent
_local = threading.local()


@functools.lru_cache(maxsize=1)
def code_version() -> str:
    digest = hashlib.sha256()
    for path in sorted(AGENT_DIR.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _dataset(root: Path) -> Dataset:
    if getattr(_local, "root", None) != root:
        _local.root, _local.ds = root, Dataset(root)
    return _local.ds


def _reusable_row(trace_path: Path) -> dict[str, str] | None:
    try:
        t = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if t.get("code_version") != code_version() or t.get("error") or not t.get("row"):
        return None
    return t["row"]


def _plan_one(root: Path, req: Request, client: LLMClient | None, traces_dir: Path) -> tuple[dict[str, str], str]:
    ds = _dataset(root)
    error = None
    try:
        plan = plan_case(ds, req, client=client)
        ev = gather_evidence(ds, req)
        violations = verify_plan(ev, plan, excluded_scope_ids=plan.meta["intent"]["excluded_scope_ids"])
        status = "withheld" if violations else "planned"
        if violations:
            plan = safe_plan(req, [f"{v.code}: {v.detail}" for v in violations])
    except Exception as exc:  # noqa: BLE001 — one bad case must not stop the run
        error = f"{type(exc).__name__}: {exc}"
        ev, violations, status = None, [], "error"
        plan = safe_plan(req, [f"AGENT_ERROR: {error}"])
    row = to_row(plan)
    write_trace(traces_dir, req, ev, plan, row, violations, code_version=code_version(), error=error)
    return row, status


def run_cases(root: Path, requests: list[Request], client: LLMClient | None, traces_dir: Path,
              workers: int = 1, resume: bool = False) -> tuple[list[dict[str, str]], dict[str, Any]]:
    root, traces_dir = Path(root), Path(traces_dir)
    traces_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, str]] = {}
    stats = {"planned": 0, "reused": 0, "withheld": 0, "errors": 0}
    todo = []
    for req in requests:
        row = _reusable_row(traces_dir / f"{req.case_id}.json") if resume else None
        if row is not None:
            rows[req.case_id] = row
            stats["reused"] += 1
        else:
            todo.append(req)

    lock = threading.Lock()

    def work(req: Request) -> None:
        row, status = _plan_one(root, req, client, traces_dir)
        with lock:
            rows[req.case_id] = row
            stats["planned"] += 1
            stats["withheld"] += status == "withheld"
            stats["errors"] += status == "error"

    if workers <= 1:
        for req in todo:
            work(req)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo))
    return [rows[r.case_id] for r in requests], stats
