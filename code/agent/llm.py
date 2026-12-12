"""Local LLM client (Ollama /api/chat): JSON mode, no thinking, cached, token-accounted.

- `think: false` — gemma4 otherwise spends ~150 hidden tokens and ~15 s per call.
- Deterministic: temperature 0, fixed seed. Responses are cached on disk by
  sha256(model, messages, images), so reruns are free and repeatable.
- Never raises on model trouble: a failed or invalid call returns `error` and
  the caller falls back to deterministic logic.
- Every call (billed or cached) is logged for the usage report.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_MODEL = "gemma4:latest"
DEFAULT_HOST = "http://localhost:11434"
PROVIDER = "Ollama (local)"

Transport = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class LLMResult:
    data: dict[str, Any] | None
    raw: str = ""
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None


@dataclass
class CallRecord:
    purpose: str
    tag: str | None
    model: str
    cached: bool
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    error: str | None


def http_transport(host: str, timeout: float) -> Transport:
    def send(payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return send


@dataclass
class LLMClient:
    cache_dir: Path
    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    timeout: float = 180.0
    enabled: bool = True
    transport: Transport | None = None
    calls: list[CallRecord] = field(default_factory=list)
    _local: threading.local = field(default_factory=threading.local, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        if self.transport is None:
            self.transport = http_transport(self.host, self.timeout)

    # -- public -------------------------------------------------------------------
    def chat_json(self, system: str, user: str, *, images: list[Path] | None = None,
                  purpose: str = "general") -> LLMResult:
        if not self.enabled:
            return LLMResult(None, error="disabled")
        user_msg: dict[str, Any] = {"role": "user", "content": user}
        if images:
            user_msg["images"] = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in images]
        payload = {
            "model": self.model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "seed": 0},
            "messages": [{"role": "system", "content": system}, user_msg],
        }
        key = self._key(payload)
        hit = self._cache_get(key)
        if hit is not None:
            result = LLMResult(hit["data"], hit["raw"], True, hit["prompt_tokens"], hit["completion_tokens"], 0)
            self._log(purpose, result)
            return result

        started = time.monotonic()
        try:
            resp = self.transport(payload)
        except Exception as exc:  # noqa: BLE001 — any transport failure falls back to deterministic logic
            result = LLMResult(None, error=f"{type(exc).__name__}: {exc}",
                               latency_ms=int((time.monotonic() - started) * 1000))
            self._log(purpose, result)
            return result
        latency = int((time.monotonic() - started) * 1000)
        raw = (resp.get("message") or {}).get("content", "")
        p_tok, c_tok = int(resp.get("prompt_eval_count") or 0), int(resp.get("eval_count") or 0)
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (json.JSONDecodeError, ValueError):
            result = LLMResult(None, raw, False, p_tok, c_tok, latency, error="invalid_json")
            self._log(purpose, result)
            return result
        result = LLMResult(data, raw, False, p_tok, c_tok, latency)
        self._cache_put(key, result)
        self._log(purpose, result)
        return result

    def usage_summary(self) -> dict[str, Any]:
        """Billed tokens count calls that reached the model; cached calls are reported separately."""
        def agg(records: list[CallRecord]) -> dict[str, int]:
            billed = [r for r in records if not r.cached]
            cached = [r for r in records if r.cached]
            return {"calls": len(records), "cached_calls": len(cached),
                    "failed_calls": sum(1 for r in records if r.error),
                    "prompt_tokens": sum(r.prompt_tokens for r in billed),
                    "completion_tokens": sum(r.completion_tokens for r in billed),
                    # tokens the cached answers originally cost (reported separately, not billed this run)
                    "cached_prompt_tokens": sum(r.prompt_tokens for r in cached),
                    "cached_completion_tokens": sum(r.completion_tokens for r in cached)}
        by_purpose: dict[str, list[CallRecord]] = defaultdict(list)
        for r in self.calls:
            by_purpose[r.purpose].append(r)
        return {"provider": PROVIDER, "model": self.model, **agg(self.calls),
                "by_purpose": {k: agg(v) for k, v in sorted(by_purpose.items())}}

    def records_since(self, index: int) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.calls[index:]]

    def tag(self, value: str | None) -> None:
        """Label the calls this thread makes (e.g. with a case id), so parallel cases keep their own records."""
        self._local.tag = value

    def records_for(self, value: str) -> list[dict[str, Any]]:
        return [asdict(r) for r in list(self.calls) if r.tag == value]

    # -- internals ----------------------------------------------------------------
    def _key(self, payload: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / "llm" / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_put(self, key: str, r: LLMResult) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"data": r.data, "raw": r.raw, "prompt_tokens": r.prompt_tokens,
                                   "completion_tokens": r.completion_tokens, "model": self.model}), encoding="utf-8")
        tmp.replace(path)

    def _log(self, purpose: str, r: LLMResult) -> None:
        self.calls.append(CallRecord(purpose, getattr(self._local, "tag", None), self.model, r.cached,
                                     r.prompt_tokens, r.completion_tokens, r.latency_ms, r.error))
