import pytest
from reelforge.engine.llm import LLM, Provider, _endpoint_origin
from reelforge.web.server import WebJob, _tls, _route_progress


def test_chat_sets_llm_endpoint_in_snapshot(monkeypatch):
    """LLM.chat() with attempt_provider logs the origin; job snapshot reflects it."""
    called_providers: list[Provider] = []

    def fake_post(self, provider, path, payload, timeout):
        called_providers.append(provider)
        return {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {},
        }

    monkeypatch.setattr(LLM, "_post", fake_post)
    monkeypatch.setattr(
        "reelforge.engine.llm._get_logger",
        lambda stage: lambda message: _route_progress(stage, message),
    )

    job = WebJob(id="test-origin", stage="render")
    monkeypatch.setattr(_tls, "job", job, raising=False)

    primary = Provider(name="primary", base_url="http://localhost:8080", model="m")
    attempt_provider = Provider(
        name="other",
        base_url="https://host.test:9090/v1?secret=hidden#frag",
        model="explicit-model",
    )

    llm = LLM(providers=[primary], discover=False)
    result = llm.chat(
        [{"role": "user", "content": "hi"}],
        attempt_provider=attempt_provider,
    )

    assert called_providers[0] is attempt_provider
    snap = job.snapshot()
    assert snap["llm_endpoint"] == "https://host.test:9090"
    assert snap["stage"] == "render"
    assert "hidden" not in str(snap)


def test_endpoint_origin_ipv6():
    """IPv6 host is bracketed and port preserved."""
    assert _endpoint_origin("http://[::1]:8080/v1") == "http://[::1]:8080"


def test_endpoint_origin_malformed():
    """Non-http scheme, bad chars, and non-string all yield [unavailable]."""
    assert _endpoint_origin("ftp://host/path") == "[unavailable]"
    assert _endpoint_origin("http://host\x00bad") == "[unavailable]"
    assert _endpoint_origin(None) == "[unavailable]"
