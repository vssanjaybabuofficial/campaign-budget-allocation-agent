"""T5: Ollama client — JSON mode, no thinking, cache, token accounting, failure handling."""
import json
import os

import pytest

from agent.llm import LLMClient


class FakeTransport:
    def __init__(self, content='{"ok": true}', prompt_tokens=50, completion_tokens=7, error=None):
        self.calls, self.content, self.error = [], content, error
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens

    def __call__(self, payload):
        self.calls.append(payload)
        if self.error:
            raise self.error
        return {"message": {"content": self.content}, "prompt_eval_count": self.prompt_tokens,
                "eval_count": self.completion_tokens}


def test_payload_is_json_mode_without_thinking_and_deterministic(tmp_path):
    t = FakeTransport()
    LLMClient(cache_dir=tmp_path, transport=t).chat_json("sys", "user", purpose="intent")
    p = t.calls[0]
    assert p["format"] == "json" and p["think"] is False and p["stream"] is False
    assert p["options"]["temperature"] == 0 and p["model"] == "gemma4:latest"
    assert [m["role"] for m in p["messages"]] == ["system", "user"]


def test_result_carries_parsed_json_and_token_counts(tmp_path):
    r = LLMClient(cache_dir=tmp_path, transport=FakeTransport('{"a": 1}', 40, 6)).chat_json("s", "u")
    assert (r.data, r.prompt_tokens, r.completion_tokens, r.cached, r.error) == ({"a": 1}, 40, 6, False, None)


def test_identical_call_is_served_from_cache(tmp_path):
    t = FakeTransport()
    client = LLMClient(cache_dir=tmp_path, transport=t)
    client.chat_json("s", "u")
    second = client.chat_json("s", "u")
    assert len(t.calls) == 1 and second.cached is True and second.data == {"ok": True}


def test_cache_survives_a_new_client(tmp_path):
    t = FakeTransport()
    LLMClient(cache_dir=tmp_path, transport=t).chat_json("s", "u")
    again = LLMClient(cache_dir=tmp_path, transport=t).chat_json("s", "u")
    assert len(t.calls) == 1 and again.cached


def test_usage_log_separates_billed_and_cached_calls(tmp_path):
    client = LLMClient(cache_dir=tmp_path, transport=FakeTransport(prompt_tokens=30, completion_tokens=5))
    client.chat_json("s", "u", purpose="intent")
    client.chat_json("s", "u", purpose="intent")
    client.chat_json("s", "other", purpose="writer")
    u = client.usage_summary()
    assert (u["calls"], u["cached_calls"], u["prompt_tokens"], u["completion_tokens"]) == (3, 1, 60, 10)
    assert u["by_purpose"]["intent"]["calls"] == 2


def test_transport_failure_returns_an_error_not_an_exception(tmp_path):
    r = LLMClient(cache_dir=tmp_path, transport=FakeTransport(error=ConnectionError("refused"))).chat_json("s", "u")
    assert r.data is None and "refused" in r.error


def test_invalid_json_is_an_error_and_is_not_cached(tmp_path):
    t = FakeTransport(content="not json at all")
    client = LLMClient(cache_dir=tmp_path, transport=t)
    assert client.chat_json("s", "u").error == "invalid_json"
    client.chat_json("s", "u")
    assert len(t.calls) == 2


def test_disabled_client_makes_no_calls(tmp_path):
    t = FakeTransport()
    r = LLMClient(cache_dir=tmp_path, transport=t, enabled=False).chat_json("s", "u")
    assert r.data is None and r.error == "disabled" and t.calls == []


@pytest.mark.skipif(os.environ.get("RUN_OLLAMA") != "1", reason="set RUN_OLLAMA=1 to hit the local Ollama server")
def test_live_ollama_round_trip(tmp_path):
    r = LLMClient(cache_dir=tmp_path).chat_json("Return JSON only.", 'Return {"answer": 2} exactly.')
    assert r.error is None and r.data == {"answer": 2} and r.completion_tokens > 0
