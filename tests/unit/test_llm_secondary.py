import pytest
from reelforge.engine.llm import LLM, Provider, LLMError

_OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
_MSGS = [{"role": "user", "content": "hi"}]


def _llm(monkeypatch, get_map, post_map):
    def _get(self, provider, path, timeout=10.0):
        r = get_map[provider.name]
        if isinstance(r, Exception):
            raise r
        return r

    def _post(self, provider, path, payload, timeout):
        r = post_map[provider.name]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(LLM, "_get", _get)
    monkeypatch.setattr(LLM, "_post", _post)


def _make(monkeypatch, get_map, post_map, disc=None):
    _llm(monkeypatch, get_map, post_map)
    return LLM(llm_url="http://p:1", llm_secondary_url="http://s:2", discover=disc)


@pytest.mark.parametrize("sec_exc", [None, OSError("down")])
def test_explicit_pair_preflight_and_post(monkeypatch, sec_exc):
    gm = {"explicit": {"data": [{"id": "m1"}]}, "secondary": sec_exc or {"data": [{"id": "m2"}]}}
    pm = {"explicit": _OK, "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    res = llm.chat(_MSGS)
    assert res.provider == "explicit" and res.model == "m1"
    assert len(llm.providers) == 2
    assert {p.name for p in llm.providers} == {"explicit", "secondary"}


def test_unreachable_primary_falls_to_secondary(monkeypatch):
    gm = {"explicit": OSError("refused"), "secondary": {"data": [{"id": "m2"}]}}
    pm = {"explicit": _OK, "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    res = llm.chat(_MSGS)
    assert res.provider == "secondary" and res.model == "m2"


def test_malformed_models_primary_falls_to_secondary(monkeypatch):
    gm = {"explicit": {"data": [None, {"id": 123}]}, "secondary": {"data": [{"id": "m2"}]}}
    pm = {"explicit": _OK, "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    res = llm.chat(_MSGS)
    assert res.provider == "secondary" and res.model == "m2"


def test_neither_usable_raises_without_private_url(monkeypatch):
    gm = {"explicit": OSError("x"), "secondary": OSError("y")}
    pm = {"explicit": _OK, "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    with pytest.raises(LLMError) as exc_info:
        llm.chat(_MSGS)
    assert "http://p" not in str(exc_info.value)


def test_post_failure_no_secondary_replay(monkeypatch):
    gm = {"explicit": {"data": [{"id": "m1"}]}, "secondary": {"data": [{"id": "m2"}]}}
    pm = {"explicit": OSError("post fail"), "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    with pytest.raises(LLMError):
        llm.chat(_MSGS)
    assert len(llm._dead) == 1


def test_discovery_not_contacted(monkeypatch):
    called = []

    def _disc(*a, **kw):
        called.append(1)
        return []

    monkeypatch.setattr("reelforge.engine.llm.discover_providers", _disc)
    gm = {"explicit": {"data": [{"id": "m1"}]}, "secondary": {"data": [{"id": "m2"}]}}
    pm = {"explicit": _OK, "secondary": _OK}
    llm = _make(monkeypatch, gm, pm)
    llm.chat(_MSGS)
    assert not called


def test_model_advertised_used_in_request(monkeypatch):
    seen = {}

    def _post(self, provider, path, payload, timeout):
        seen["model"] = payload.get("model")
        return _OK

    monkeypatch.setattr(LLM, "_get", lambda self, p, path, timeout=10.0: {"data": [{"id": "advertised"}]})
    monkeypatch.setattr(LLM, "_post", _post)
    llm = LLM(llm_url="http://p:1", discover=False)
    llm.chat(_MSGS)
    assert seen["model"] == "advertised"
