"""Per-case agent traces: what was retrieved, decided, asked of the LLM and verified.

One JSON file per case in the traces directory (shipped in code.zip, git-ignored).
The usage report is computed from the `llm_calls` recorded here.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.data import Request
from agent.schema import CasePlan
from agent.tools import CaseEvidence
from agent.verifier import Violation, visible_source_ids


def write_trace(traces_dir: Path, req: Request, ev: CaseEvidence | None, plan: CasePlan,
                row: dict[str, str] | None, violations: list[Violation], code_version: str | None = None,
                error: str | None = None) -> Path:
    meta: dict[str, Any] = plan.meta
    trace = {
        "case_id": req.case_id,
        "request": {k: (str(v) if v is not None and not isinstance(v, (int, float, str)) else v)
                    for k, v in asdict(req).items()},
        "intent": meta.get("intent"),
        "tool_calls": meta.get("tool_calls", []),
        "evidence_ids": sorted(visible_source_ids(ev)) if ev is not None else [],
        "fact_sheet": meta.get("fact_sheet"),
        "llm_calls": meta.get("llm_calls", []),
        "writer": meta.get("writer", {}),
        "verifier": [asdict(v) for v in violations],
        "row": row,
        "code_version": code_version,
        "error": error,
    }
    path = Path(traces_dir) / f"{req.case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")     # atomic: a crash never leaves half a trace
    tmp.write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path
