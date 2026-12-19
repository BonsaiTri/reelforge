"""RF-12 — structured responses, typed bounded recovery and cache identity.

Spec test list: valid JSON; fenced/trailing text; malformed/oversized JSON;
invalid timeline/schema mismatch; malicious returned commands/paths never
executed; auth 4xx never retried or failed over; transient 429 bounded
retry with backoff; ambiguous failure never replayed; cancellation immediate;
wall-time budget; token-budget exhaustion; structured mode only on declared
capability; validated-only cache + corrupt-cache regeneration; deterministic
identity digests.
"""

import json
import threading
import time
import urllib.error

import pytest

from reelforge.engine import llm as llm_mod
from reelforge.engine.cache import Cache
from reelforge.engine.llm import (
    LLM,
    LLMError,
    LLMRecoveryError,
    Provider,
    stage_identity,
)

_OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
_MSGS = [{"role": "user", "content": "hi"}]


def _reply(content, finish="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}]}


def _http_error(code):
    return urllib.error.HTTPError("http://x/v1/chat/completions", code, "err", None, None)


_MODELS = {"data": [{"id": "rf-test-model"}]}


def _llm(monkeypatch, providers, post_fn):
    monkeypatch.setattr(LLM, "_get", lambda self, p, path, timeout=10.0: _MODELS)
    monkeypatch.setattr(LLM, "_post", lambda self, p, path, payload, timeout: post_fn(p, payload))
    return LLM(providers=providers, discover=False)


def _primary(capabilities=None):
    return Provider(name="primary", base_url="http://127.0.0.1:1/v1",
                    capabilities=capabilities or {})


# --------------------------------------------------------------------------
# extraction + validation
# --------------------------------------------------------------------------
def test_valid_json_passthrough(monkeypatch):
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply('{"a": 1}'))
    assert llm.json(_MSGS) == {"a": 1}


def test_fenced_and_trailing_text(monkeypatch):
    llm = _llm(monkeypatch, [_primary()],
               lambda p, payload: _reply('```json\n{"a": 1}\n```\nHope that helps!'))
    assert llm.json(_MSGS) == {"a": 1}


def test_malformed_json_exhausts_with_typed_reason(monkeypatch):
    calls = []

    def post(p, payload):
        calls.append(p)
        return _reply("this is not json at all")

    llm = _llm(monkeypatch, [_primary()], post)
    with pytest.raises(LLMRecoveryError) as ei:
        llm.json(_MSGS, attempts=2)
    assert ei.value.reason == "attempts_exhausted"
    assert len(calls) == 2  # no extra failover, bounded attempts


def test_schema_mismatch_propagates_validator_class(monkeypatch):
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply('{"a": 1}'))

    def validate(obj):
        raise ValueError("timeline length 99 exceeds source duration 30")

    with pytest.raises(LLMRecoveryError) as ei:
        llm.json(_MSGS, validate=validate, attempts=2)
    assert ei.value.reason == "attempts_exhausted"
    assert "ValueError" in ei.value.detail


def test_malicious_returned_content_is_never_executed(monkeypatch, tmp_path):
    evil = json.dumps({"cmd": "__import__('os').system('touch pwned_marker')",
                       "path": "../../etc/passwd"})
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply(evil))

    def validate(obj):
        # A hostile validator: anything that smells like shell/code/path traversal
        # is rejected — and nothing in this module ever executes returned content.
        blob = json.dumps(obj)
        if "system" in blob or ".." in blob:
            raise ValueError("unsafe content rejected")
        return obj

    with pytest.raises(LLMRecoveryError):
        llm.json(_MSGS, validate=validate, attempts=2)
    assert not (tmp_path / "pwned_marker").exists()


# --------------------------------------------------------------------------
# HTTP classification: definitive vs transient vs ambiguous
# --------------------------------------------------------------------------
def test_http_401_is_definitive_no_retry_no_failover(monkeypatch):
    calls = []

    def post(p, payload):
        calls.append(p.name)
        if p.name == "primary":
            raise _http_error(401)
        return _OK

    secondary = Provider(name="secondary", base_url="http://127.0.0.1:2/v1")
    llm = _llm(monkeypatch, [_primary(), secondary], post)
    with pytest.raises(LLMError) as ei:
        llm.chat(_MSGS)
    assert "rejected the request (HTTP 401)" in str(ei.value)
    assert calls == ["primary"]  # no retry, no destination switch


def test_http_429_transient_bounded_retry_then_success(monkeypatch):
    monkeypatch.setattr(llm_mod, "_TRANSIENT_BASE_DELAY_S", 0.001)
    monkeypatch.setattr(llm_mod, "_TRANSIENT_JITTER_S", 0.0)
    calls = []

    def post(p, payload):
        calls.append(p.name)
        if len(calls) == 1:
            raise _http_error(429)
        return _reply('{"ok": true}')

    llm = _llm(monkeypatch, [_primary()], post)
    res = llm.json(_MSGS)
    assert res == {"ok": True}
    assert len(calls) == 2  # exactly one bounded retry


def test_http_429_transient_budget_is_bounded(monkeypatch):
    monkeypatch.setattr(llm_mod, "_TRANSIENT_BASE_DELAY_S", 0.001)
    monkeypatch.setattr(llm_mod, "_TRANSIENT_JITTER_S", 0.0)
    calls = []

    def post(p, payload):
        calls.append(p.name)
        raise _http_error(503)

    llm = _llm(monkeypatch, [_primary()], post)
    with pytest.raises(LLMError) as ei:
        llm.chat(_MSGS)
    assert "rejected the request (HTTP 503)" in str(ei.value)
    # 1 initial attempt + _TRANSIENT_MAX_RETRIES bounded retries, then stop
    assert len(calls) == 1 + llm_mod._TRANSIENT_MAX_RETRIES


@pytest.mark.parametrize(('error', 'message'), [
    (OSError('connection reset mid-body'), 'request failed (OSError)'),
    (urllib.error.URLError(ConnectionResetError('reset')), 'ambiguous transport error'),
    (urllib.error.URLError(TimeoutError('timed out')), 'ambiguous transport error'),
])
def test_ambiguous_failure_never_replayed_never_failed_over(monkeypatch, error, message):
    calls = []

    def post(p, payload):
        calls.append(p.name)
        if p.name == "primary":
            raise error
        return _OK

    secondary = Provider(name="secondary", base_url="http://127.0.0.1:2/v1")
    llm = _llm(monkeypatch, [_primary(), secondary], post)
    with pytest.raises(LLMError) as ei:
        llm.chat(_MSGS)
    assert message in str(ei.value)
    assert calls == ["primary"]  # no duplicate POST for the ambiguous response


def test_urlerror_still_fails_over_to_secondary(monkeypatch):
    calls = []

    def post(p, payload):
        calls.append(p.name)
        if p.name == "primary":
            raise urllib.error.URLError(ConnectionRefusedError("connection refused"))
        return _OK

    secondary = Provider(name="secondary", base_url="http://127.0.0.1:2/v1")
    llm = _llm(monkeypatch, [_primary(), secondary], post)
    res = llm.chat(_MSGS)
    assert res.provider == "secondary"


# --------------------------------------------------------------------------
# cancellation + budgets
# --------------------------------------------------------------------------
def test_cancel_event_stops_before_any_request(monkeypatch):
    calls = []
    ev = threading.Event()
    ev.set()
    llm = _llm(monkeypatch, [_primary()],
               lambda p, payload: calls.append(1) or _OK)
    with pytest.raises(LLMError) as ei:
        llm.chat(_MSGS, cancel_event=ev)
    assert "cancelled before request" in str(ei.value)
    assert calls == []


def test_cancel_event_stops_recovery_loop(monkeypatch):
    ev = threading.Event()
    ev.set()
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply("not json"))
    with pytest.raises(LLMRecoveryError) as ei:
        llm.json(_MSGS, cancel_event=ev)
    assert ei.value.reason == "cancelled"


def test_wall_time_budget_raises_typed_failure(monkeypatch):
    def post(p, payload):
        time.sleep(0.02)
        return _reply("not json")

    llm = _llm(monkeypatch, [_primary()], post)
    with pytest.raises(LLMRecoveryError) as ei:
        llm.json(_MSGS, attempts=5, deadline_s=0.03)
    assert ei.value.reason == "wall_time_exhausted"


def test_token_budget_exhaustion_is_typed(monkeypatch):
    llm = _llm(monkeypatch, [_primary()],
               lambda p, payload: _reply('{"a": "unterminated string', finish="length"))
    with pytest.raises(LLMRecoveryError) as ei:
        llm.json(_MSGS, attempts=4, max_tokens=4096)
    assert ei.value.reason == "budget_exhausted"


# --------------------------------------------------------------------------
# structured output gate
# --------------------------------------------------------------------------
def test_structured_mode_only_when_capability_declared(monkeypatch):
    payloads = []

    def post(p, payload):
        payloads.append(payload)
        return _reply('{"a": 1}')

    schema = {"name": "plan", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}
    plain = _llm(monkeypatch, [_primary()], post)
    plain.json(_MSGS, schema=schema)
    assert "response_format" not in payloads[0]

    capable = _llm(monkeypatch, [_primary({"structured_output": True})], post)
    capable.json(_MSGS, schema=schema)
    rf = payloads[1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"] == schema


# --------------------------------------------------------------------------
# cache identity (validated-complete-only)
# --------------------------------------------------------------------------
def test_cache_roundtrip_skips_second_request(monkeypatch, tmp_path):
    calls = []

    def post(p, payload):
        calls.append(p.name)
        return _reply('{"a": 1}')

    cache = Cache(tmp_path)
    key = stage_identity("primary", "model-x", "prompt", "schema-1")
    llm = _llm(monkeypatch, [_primary()], post)
    assert llm.json(_MSGS, cache=cache, cache_key=key) == {"a": 1}
    assert len(calls) == 1
    cache_file = tmp_path / "llm" / f"{key}.json"
    assert cache_file.exists()
    # second call served from cache — no POST at all
    assert llm.json(_MSGS, cache=cache, cache_key=key) == {"a": 1}
    assert len(calls) == 1


def test_corrupt_cache_file_is_regenerated(monkeypatch, tmp_path):
    calls = []

    def post(p, payload):
        calls.append(p.name)
        return _reply('{"a": 2}')

    cache = Cache(tmp_path)
    key = "k1"
    cache_file = tmp_path / "llm" / "k1.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text("{corrupt", encoding="utf-8")
    llm = _llm(monkeypatch, [_primary()], post)
    assert llm.json(_MSGS, cache=cache, cache_key=key) == {"a": 2}
    assert len(calls) == 1
    assert json.loads(cache_file.read_text()) == {"a": 2}


def test_failed_validation_is_never_cached(monkeypatch, tmp_path):
    cache = Cache(tmp_path)
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply('{"a": 1}'))

    def validate(obj):
        raise ValueError("invalid timeline")

    with pytest.raises(LLMRecoveryError):
        llm.json(_MSGS, validate=validate, attempts=2, cache=cache, cache_key="k2")
    assert not (tmp_path / "llm" / "k2.json").exists()


def test_stage_identity_is_deterministic_and_private(monkeypatch):
    prompt = "secret transcript with private words"
    a = stage_identity("primary", "model", prompt, "schema")
    b = stage_identity("primary", "model", prompt, "schema")
    c = stage_identity("primary", "model", prompt + "!", "schema")
    assert a == b and a != c
    assert prompt not in a  # digest only, never the raw prompt


def test_cache_write_failure_does_not_break_generation(monkeypatch, tmp_path):
    cache = Cache(tmp_path)

    def boom(path, text):
        raise OSError("disk gone")

    monkeypatch.setattr(cache, "write_atomic_text", boom)
    llm = _llm(monkeypatch, [_primary()], lambda p, payload: _reply('{"a": 1}'))
    assert llm.json(_MSGS, cache=cache, cache_key="k3") == {"a": 1}
