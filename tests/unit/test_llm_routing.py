"""RF-11 — provider configuration, capability discovery and routing.

Spec test list: single configured URL; discovered local provider; explicit
override isolation; both healthy; primary unavailable at discovery;
invalid/empty models; both down; capability mismatch; capacity full; circuit
breaker opens/half-opens/recovers; keys never crossed; secrets/URLs sanitized;
no implicit cloud request.
"""

import json
import urllib.error
import urllib.parse

import pytest

from reelforge import config as cfg
from reelforge.engine.llm import (
    BREAKER_FAILURE_THRESHOLD,
    HealthTracker,
    LLM,
    LLMError,
    Provider,
)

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


def _injected(monkeypatch, get_map, post_map, providers):
    _llm(monkeypatch, get_map, post_map)
    return LLM(providers=providers, discover=False)


# --------------------------------------------------------------------------
# config layer
# --------------------------------------------------------------------------
def test_legacy_overrides_still_work(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", tmp_path / "llm.json")
    (tmp_path / "llm.json").write_text(json.dumps(
        {"hermes": {"base_url": "http://127.0.0.1:9999/v1", "model": "m-legacy"}}),
        encoding="utf-8")
    specs = cfg.llm_providers()
    hermes = next(s for s in specs if s["name"] == "hermes")
    assert hermes["base_url"] == "http://127.0.0.1:9999/v1"
    assert hermes["model"] == "m-legacy"


def test_owner_provider_list_precedence_and_roles(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", tmp_path / "llm.json")
    (tmp_path / "llm.json").write_text(json.dumps({
        "providers": [
            {"name": "local-a", "base_url": "http://10.0.0.1:8080/v1",
             "roles": ["plan", "generate"], "max_concurrency": 1},
            {"name": "local-b", "base_url": "http://10.0.0.2:8080/v1",
             "roles": ["review", "repair", "overflow"]},
        ]}), encoding="utf-8")
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://10.0.0.9:8080/v1")
    specs = cfg.llm_providers()
    assert specs[0]["name"] == "env"  # env override keeps highest precedence
    assert specs[1]["name"] == "local-a"
    assert specs[1]["roles"] == ("plan", "generate")
    assert specs[1]["max_concurrency"] == 1
    assert specs[2]["name"] == "local-b"
    # built-ins remain last (auto-discovery fallback)
    assert [s["name"] for s in specs[3:6]] == ["hermes", "llamacpp", "ollama"]


def test_routing_policy_defaults_are_conservative(monkeypatch):
    monkeypatch.delenv("REELFORGE_ALLOW_CLOUD_FALLBACK", raising=False)
    monkeypatch.delenv("REELFORGE_LLM_ROUTING_MODE", raising=False)
    fs = cfg.FeatureSettings.from_env()
    assert fs.llm_routing_mode == "primary_only"
    assert fs.llm_allow_cloud_fallback is False
    assert fs.llm_generation_failover == "off"


def test_cloud_fallback_env_authorization(monkeypatch):
    monkeypatch.delenv("REELFORGE_ALLOW_CLOUD_FALLBACK", raising=False)
    monkeypatch.setenv("REELFORGE_ALLOW_CLOUD_FALLBACK", "1")
    assert cfg.FeatureSettings.from_env().llm_allow_cloud_fallback is True


# --------------------------------------------------------------------------
# health tracker / circuit breaker
# --------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def test_breaker_opens_after_threshold_and_half_opens():
    clock = Clock()
    h = HealthTracker(threshold=2, cooldown_s=30.0, now=clock)
    assert h.allow("a") is True
    h.record_failure("a", "URLError")
    assert h.allow("a") is True  # below threshold
    h.record_failure("a", "URLError")
    assert h.allow("a") is False  # open
    clock.advance(29.0)
    assert h.allow("a") is False  # cooldown not elapsed
    clock.advance(2.0)
    assert h.allow("a") is True  # half-open admits one probe
    assert h.allow("a") is False  # single-flight: no second probe
    h.record_success("a", 0.5)
    assert h.allow("a") is True  # closed again


def test_breaker_half_open_failure_reopens():
    clock = Clock()
    h = HealthTracker(threshold=1, cooldown_s=10.0, now=clock)
    h.record_failure("a", "URLError")
    assert h.allow("a") is False
    clock.advance(11.0)
    assert h.allow("a") is True  # half-open
    h.record_failure("a", "URLError")
    assert h.allow("a") is False  # re-opened, cooldown restarts


def test_half_open_callback_fires_once_per_cycle():
    clock = Clock()
    revived: list[str] = []
    h = HealthTracker(threshold=1, cooldown_s=5.0, now=clock,
                      on_half_open=lambda name: revived.append(name))
    h.record_failure("a", "URLError")
    clock.advance(6.0)
    h.allow("a")
    clock.advance(6.0)
    h.allow("a")  # still half-open in flight -> no second callback
    assert revived == ["a"]


# --------------------------------------------------------------------------
# routing
# --------------------------------------------------------------------------
def test_explicit_single_url_isolation(monkeypatch):
    gm = {"explicit": {"data": [{"id": "m1"}]}}
    pm = {"explicit": _OK}
    _llm(monkeypatch, gm, pm)
    llm = LLM(llm_url="http://p:1", discover=False)
    res = llm.chat(_MSGS)
    assert res.provider == "explicit"
    assert len(llm.providers) == 1  # no secondary silently attached


def test_role_eligibility_skips_mismatched_provider(monkeypatch):
    gm = {"primary": {"data": [{"id": "m1"}]}, "reviewer": {"data": [{"id": "m2"}]}}
    pm = {"primary": _OK, "reviewer": _OK}
    providers = [
        Provider(name="primary", base_url="http://a:1", roles=("plan", "generate")),
        Provider(name="reviewer", base_url="http://b:1", roles=("review", "repair")),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    assert [p.name for p in llm.route("review")] == ["reviewer"]
    assert [p.name for p in llm.route("generate")] == ["primary"]
    res = llm.chat(_MSGS, task="review")
    assert res.provider == "reviewer"


def test_primary_unavailable_at_discovery_falls_to_secondary(monkeypatch):
    gm = {"primary": LLMError("model lookup failed"), "secondary": {"data": [{"id": "m2"}]}}
    pm = {"primary": _OK, "secondary": _OK}
    providers = [
        Provider(name="primary", base_url="http://a:1"),
        Provider(name="secondary", base_url="http://b:1", roles=("review", "overflow", "generate")),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    res = llm.chat(_MSGS)
    assert res.provider == "secondary"


def test_empty_model_list_falls_to_next(monkeypatch):
    gm = {"primary": {"data": []}, "secondary": {"data": [{"id": "m2"}]}}
    pm = {"primary": _OK, "secondary": _OK}
    providers = [
        Provider(name="primary", base_url="http://a:1"),
        Provider(name="secondary", base_url="http://b:1"),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    assert llm.chat(_MSGS).provider == "secondary"


def test_both_down_raises_without_urls(monkeypatch):
    gm = {"primary": LLMError("x"), "secondary": LLMError("y")}
    pm = {"primary": _OK, "secondary": _OK}
    providers = [
        Provider(name="primary", base_url="http://secret-a:1"),
        Provider(name="secondary", base_url="http://secret-b:2"),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    with pytest.raises(LLMError) as exc_info:
        llm.chat(_MSGS)
    assert "secret-a" not in str(exc_info.value)
    assert "secret-b" not in str(exc_info.value)


def test_capacity_full_falls_to_next_provider(monkeypatch):
    gm = {"busy": {"data": [{"id": "m1"}]}, "idle": {"data": [{"id": "m2"}]}}
    pm = {"busy": _OK, "idle": _OK}
    providers = [
        Provider(name="busy", base_url="http://a:1", max_concurrency=1),
        Provider(name="idle", base_url="http://b:1"),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    sem = llm._permit(providers[0])
    assert sem.acquire(blocking=False)  # occupy the single permit
    try:
        res = llm.chat(_MSGS)
        assert res.provider == "idle"
    finally:
        sem.release()
    assert llm.attempt_log()[0]["outcome"] == "capacity_full"


def test_capacity_full_single_provider_raises_and_records(monkeypatch):
    gm = {"only": {"data": [{"id": "m1"}]}}
    pm = {"only": _OK}
    providers = [Provider(name="only", base_url="http://a:1", max_concurrency=1)]
    llm = _injected(monkeypatch, gm, pm, providers)
    sem = llm._permit(providers[0])
    sem.acquire(blocking=False)
    try:
        with pytest.raises(LLMError):
            llm.chat(_MSGS)
    finally:
        sem.release()
    assert llm.attempt_log()[0]["outcome"] == "capacity_full"


def test_breaker_excludes_provider_from_route(monkeypatch):
    gm = {"primary": {"data": [{"id": "m1"}]}, "secondary": {"data": [{"id": "m2"}]}}
    pm = {"primary": urllib.error.URLError("refused"), "secondary": _OK}
    providers = [
        Provider(name="primary", base_url="http://a:1"),
        Provider(name="secondary", base_url="http://b:1"),
    ]
    llm = _injected(monkeypatch, gm, pm, providers)
    # connection-level failure: safe to fall through to the compatible provider
    res = llm.chat(_MSGS)
    assert res.provider == "secondary"
    snap = llm.health_snapshot()
    assert snap["primary"]["failures"] >= 1
    # and the dead provider is excluded from subsequent routes
    assert all(p.name != "primary" for p in llm.route("generate"))


def test_attempt_log_is_sanitized(monkeypatch):
    gm = {"primary": {"data": [{"id": "m1"}]}}
    pm = {"primary": _OK}
    providers = [Provider(name="primary", base_url="http://user:pw@secret-host:1/v1?key=x")]
    llm = _injected(monkeypatch, gm, pm, providers)
    llm.chat(_MSGS)
    record = llm.attempt_log()[0]
    assert record["outcome"] == "ok"
    assert "pw" not in json.dumps(record)
    assert "key=x" not in json.dumps(record)
    assert record["origin"] == "http://secret-host:1"


def test_keys_never_cross_hosts(monkeypatch):
    """Each provider's api_key must only ever be sent to its own origin."""
    sent: dict[str, str | None] = {}

    def fake_urlopen(req, timeout=None):
        from io import BytesIO

        host = urllib.parse.urlsplit(req.full_url).hostname
        sent[host] = req.headers.get("Authorization")
        body = json.dumps({"data": [{"id": "m"}]} if req.get_method() == "GET" else _OK)
        resp = BytesIO(body.encode())
        resp.status = 200
        resp.headers = {}
        resp.read = lambda *a: body.encode()
        return resp

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    providers = [
        Provider(name="a", base_url="http://host-a:1/v1", api_key="key-a"),
        Provider(name="b", base_url="http://host-b:2/v1", api_key="key-b"),
    ]
    llm = LLM(providers=providers, discover=False)
    llm.chat(_MSGS)  # routes to a first
    assert sent.get("host-a") == "Bearer key-a"
    assert "key-b" not in (sent.get("host-a") or "")


# --------------------------------------------------------------------------
# cloud gating
# --------------------------------------------------------------------------
def test_no_implicit_cloud_request(monkeypatch, tmp_path):
    monkeypatch.delenv("REELFORGE_ALLOW_CLOUD_FALLBACK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", tmp_path / "llm.json")
    monkeypatch.setattr(cfg, "DEFAULT_LLM_PROVIDERS", ())
    monkeypatch.setattr(cfg, "DISCOVERY_ENDPOINTS", ())
    called = []
    monkeypatch.setattr("reelforge.engine.llm._cloud_providers",
                        lambda: called.append(1) or [])
    from reelforge.engine import llm as llm_mod

    with pytest.raises(LLMError) as exc_info:
        llm_mod.discover_providers(work_dir=tmp_path, force=True)
    assert not called  # cloud keys never consulted without authorization
    assert "REELFORGE_ALLOW_CLOUD_FALLBACK" in str(exc_info.value)


def test_authorized_cloud_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("REELFORGE_ALLOW_CLOUD_FALLBACK", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(cfg, "USER_CONFIG_PATH", tmp_path / "llm.json")
    monkeypatch.setattr(cfg, "DEFAULT_LLM_PROVIDERS", ())
    monkeypatch.setattr(cfg, "DISCOVERY_ENDPOINTS", ())
    from reelforge.engine import llm as llm_mod

    monkeypatch.setattr(llm_mod, "probe_all", lambda endpoints, timeout=3.0, workers=4: [])
    providers = llm_mod.discover_providers(work_dir=tmp_path, force=True)
    assert providers and providers[0].name == "openai"


def test_discovery_cache_roundtrip(tmp_path):
    from reelforge.engine import llm as llm_mod

    ready = [{"name": "local-a", "base_url": "http://10.0.0.1:8080/v1",
              "roles": ["plan"], "max_concurrency": 1}]
    llm_mod._write_discovery_cache(tmp_path, ready)
    cached = llm_mod._read_discovery_cache(tmp_path, ttl=3600)
    assert cached is not None
    assert cached[0]["roles"] == ["plan"]


# --------------------------------------------------------------------------
# manifest attempt records (RF-11) + doctor reporting
# --------------------------------------------------------------------------
def test_attempt_records_reach_manifest(tmp_path, monkeypatch):
    from reelforge.pipeline import Job

    job = Job(job_dir=tmp_path / "job", mode="short", source="a.mp4",
              output="out.mp4", preset="auto", dry_run=False)
    job.save()
    gm = {"p": {"data": [{"id": "m1"}]}}
    pm = {"p": _OK}
    _llm(monkeypatch, gm, pm)
    llm = _injected(monkeypatch, gm, pm,
                    [Provider(name="p", base_url="http://host:1/v1")])
    llm.on_attempt = job.record_llm_attempt
    llm.chat(_MSGS)
    manifest = json.loads((tmp_path / "job" / "manifest.json").read_text("utf-8"))
    assert len(manifest["llm_attempts"]) == 1
    rec = manifest["llm_attempts"][0]
    assert rec["provider"] == "p"
    assert rec["outcome"] == "ok"
    assert rec["origin"] == "http://host:1"


def test_attempt_records_bounded_at_20(tmp_path):
    from reelforge.pipeline import Job

    job = Job(job_dir=tmp_path / "job", mode="short", source="a.mp4",
              output="out.mp4", preset="auto", dry_run=False)
    for i in range(25):
        job.record_llm_attempt({"provider": "p", "outcome": "ok", "i": i})
    assert len(job.llm_attempts) == 20
    assert job.llm_attempts[-1]["i"] == 24


def test_endpoint_origin_sanitizes_credentials(monkeypatch):
    from reelforge.engine.llm import _endpoint_origin

    assert _endpoint_origin("http://user:secret@localhost:1/v1?key=x") == "http://localhost:1"


def test_doctor_llm_detail_sanitized(monkeypatch):
    from reelforge import doctor

    monkeypatch.setenv("REELFORGE_LLM_URL", "http://localhost:1/v1")
    check = doctor.check_llm()
    assert check.status == doctor.MISSING
    assert check.extra.get("origins") == ["http://localhost:1"]