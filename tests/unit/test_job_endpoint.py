"""Explicit endpoint isolation and safe error handling."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from reelforge.engine.llm import LLM, LLMError, Provider


def test_concurrent_chat_isolation(monkeypatch):
    """Two jobs resolve independently; one explicit, one via discovery."""
    monkeypatch.setattr("reelforge.engine.llm.discover_providers",
                        lambda *a, **kw: [Provider(name="disc", base_url="http://c:1234")])

    def fake_get(self, p, path, timeout=10.0):
        return {"data": [{"id": f"model-{p.name}"}]}

    def fake_post(self, p, path, payload, timeout):
        mid = payload["model"]
        results[mid] = True
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(LLM, "_get", fake_get)
    monkeypatch.setattr(LLM, "_post", fake_post)
    results: dict[str, bool] = {}
    a = LLM(llm_url="http://a:1234", discover=False)
    b = LLM(discover=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(a.chat, [{"role": "user", "content": "x"}])
        f2 = pool.submit(b.chat, [{"role": "user", "content": "y"}])
        r1, r2 = f1.result(), f2.result()
    assert r1.model != r2.model
    assert len(results) == 2

def test_injected_provider_survives_invalidation(monkeypatch):
    """Explicit providers are kept after invalidate_discovery."""
    monkeypatch.setattr("reelforge.engine.llm.discover_providers",
                        lambda *a, **kw: pytest.fail("discovery must not run"))

    def fake_get(self, p, path, timeout=10.0):
        return {"data": [{"id": "model-inj"}]}

    def fake_post(self, p, path, payload, timeout):
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(LLM, "_get", fake_get)
    monkeypatch.setattr(LLM, "_post", fake_post)
    llm = LLM(providers=[Provider(name="inj", base_url="http://inj:1234")])
    r = llm.chat([{"role": "user", "content": "x"}])
    assert r.text == "ok"
    llm.invalidate_discovery()
    assert len(llm.providers) == 1
    assert llm.providers[0].name == "inj"


def test_unavailable_safe_error(monkeypatch):
    """Explicit URL unreachable -> actionable error without secret leakage."""
    monkeypatch.setattr("reelforge.engine.llm.discover_providers",
                        lambda *a, **kw: pytest.fail("discovery must not run"))
    monkeypatch.setattr(LLM, "_get",
                        lambda self, p, path, timeout=10.0: (_ for _ in ()).throw(OSError("secret")))
    llm = LLM(llm_url="http://custom:9999")
    with pytest.raises(LLMError) as exc_info:
        llm.chat([{"role": "user", "content": "x"}])
    msg = str(exc_info.value)
    assert "explicit" in msg.lower()
    assert "http" not in msg


def test_invalidate_custom_no_discover(monkeypatch):
    """invalidate on explicit URL does not touch shared discovery cache."""
    called = []
    monkeypatch.setattr("reelforge.engine.llm.clear_discovery_cache", lambda *a, **kw: called.append(1))
    llm = LLM(llm_url="http://custom:9999", discover=False)
    llm.invalidate_discovery()
    assert not called
