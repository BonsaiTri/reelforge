"""Phase F: lazy, cached, concurrent local LLM discovery (offline)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from reelforge.engine import llm as L


# --------------------------------------------------------------------------
# a tiny OpenAI-compatible stand-in server
# --------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    models: list[str] = ["local-model"]
    hits: list[str] = []
    auth: list[str | None] = []
    delay: float = 0.0
    status: int = 200

    def log_message(self, *_a):  # silence
        pass

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        type(self).auth.append(self.headers.get("Authorization"))
        if self.delay:
            time.sleep(self.delay)
        if self.path.rstrip("/") not in ("/v1/models", "/models"):
            self.send_error(404)
            return
        body = json.dumps({"object": "list",
                           "data": [{"id": m, "object": "model"} for m in self.models]}).encode()
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        payload = {"choices": [{"message": {"content": "{\"ok\": true}"}}]}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    _Handler.hits = []
    _Handler.auth = []
    _Handler.delay = 0.0
    _Handler.status = 200
    _Handler.models = ["local-model"]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("REELFORGE_LLM_URL", "REELFORGE_LLM_PROVIDER", "REELFORGE_PROVIDER",
                "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)


# --- probing -------------------------------------------------------------
def test_probe_endpoint_accepts_http_200_with_models(server):
    p = L.Provider("test", server, model=None)
    info = L.probe_endpoint(p)
    assert info is not None
    assert info["model"] == "local-model"
    assert info["models"] == 1


def test_probe_endpoint_rejects_empty_model_list(server):
    _Handler.models = []
    assert L.probe_endpoint(L.Provider("test", server)) is None


def test_probe_endpoint_rejects_error_status(server):
    _Handler.status = 500
    assert L.probe_endpoint(L.Provider("test", server)) is None


def test_probe_endpoint_swallows_connection_errors():
    assert L.probe_endpoint(L.Provider("dead", "http://127.0.0.1:9/v1"), timeout=0.3) is None


def test_probe_endpoint_sends_the_api_key(server):
    L.probe_endpoint(L.Provider("test", server, api_key="sk-abc"), timeout=2.0)
    assert _Handler.auth == ["Bearer sk-abc"]


def test_probe_all_runs_concurrently(server):
    _Handler.delay = 0.4
    endpoints = [L.Provider(f"e{i}", server) for i in range(4)]
    start = time.time()
    ready = L.probe_all(endpoints, timeout=3.0)
    elapsed = time.time() - start
    assert len(ready) == 4
    assert elapsed < 1.2, f"probes were serial ({elapsed:.2f}s)"


def test_probe_all_preserves_precedence_order(server):
    endpoints = [L.Provider("first", server), L.Provider("second", server),
                 L.Provider("dead", "http://127.0.0.1:9/v1")]
    ready = L.probe_all(endpoints, timeout=0.5)
    assert [r["name"] for r in ready] == ["first", "second"]


def test_probe_all_with_no_endpoints_is_empty():
    assert L.probe_all([]) == []


# --- discovery + cache ---------------------------------------------------
def test_discovery_caches_and_reuses_the_result(server, tmp_path):
    endpoints = [{"name": "llamacpp", "base_url": server, "timeout": 60}]
    first = L.discover_providers(tmp_path, endpoints=endpoints)
    assert [p.name for p in first] == ["llamacpp"]
    cache_file = tmp_path / "discovery.json"
    assert cache_file.is_file()
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    assert cached["providers"][0]["model"] == "local-model"
    assert "probed_at" in cached

    _Handler.hits.clear()
    second = L.discover_providers(tmp_path, endpoints=endpoints)
    assert [p.name for p in second] == ["llamacpp"]
    assert _Handler.hits == [], "a warm cache must not probe again"


def test_expired_cache_triggers_a_new_probe(server, tmp_path):
    endpoints = [{"name": "llamacpp", "base_url": server}]
    L.discover_providers(tmp_path, endpoints=endpoints)
    _Handler.hits.clear()
    L.discover_providers(tmp_path, endpoints=endpoints, ttl=0.0)
    assert _Handler.hits, "an expired cache must re-probe"


def test_force_bypasses_the_cache(server, tmp_path):
    endpoints = [{"name": "llamacpp", "base_url": server}]
    L.discover_providers(tmp_path, endpoints=endpoints)
    _Handler.hits.clear()
    L.discover_providers(tmp_path, endpoints=endpoints, force=True)
    assert _Handler.hits


def test_stale_cache_is_ignored_when_endpoints_go_away(server, tmp_path):
    endpoints = [{"name": "llamacpp", "base_url": server}]
    L.discover_providers(tmp_path, endpoints=endpoints)
    dead = [{"name": "llamacpp", "base_url": "http://127.0.0.1:9/v1"}]
    with pytest.raises(L.LLMError):
        L.discover_providers(tmp_path, endpoints=dead, ttl=0.0)
    assert not (tmp_path / "discovery.json").is_file(), "a failed probe clears the cache"


def test_no_endpoints_raises_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path))
    with pytest.raises(L.LLMError) as exc:
        L.discover_providers(tmp_path, endpoints=[], ttl=0.0)
    msg = str(exc.value)
    assert ":8080" in msg and ":11434" in msg and "REELFORGE_LLM_URL" in msg


def test_corrupt_cache_is_ignored(server, tmp_path):
    (tmp_path / "discovery.json").write_text("{nope", encoding="utf-8")
    providers = L.discover_providers(tmp_path, endpoints=[{"name": "llamacpp", "base_url": server}])
    assert providers
    assert json.loads((tmp_path / "discovery.json").read_text(encoding="utf-8"))["providers"]


# --- explicit overrides --------------------------------------------------
def test_explicit_url_override_skips_probing(server, tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_LLM_URL", server)
    providers = L.discover_providers(tmp_path, endpoints=[])
    assert len(providers) == 1
    assert providers[0].base_url == server
    assert _Handler.hits == []


def test_provider_name_override_selects_a_known_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_LLM_PROVIDER", "ollama")
    llm = L.LLM(work_dir=tmp_path)
    llm._ensure_providers()
    assert [p.name for p in llm.providers] == ["ollama"]
    assert llm.providers[0].base_url.startswith("http://127.0.0.1:11434")


def test_cloud_fallback_used_when_nothing_local_answers(tmp_path, monkeypatch):
    # RF-11: cloud fallback is explicit-only — it must be authorized first.
    monkeypatch.delenv("REELFORGE_ALLOW_CLOUD_FALLBACK", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud")
    with pytest.raises(L.LLMError):
        L.discover_providers(tmp_path, endpoints=[], ttl=0.0)
    monkeypatch.setenv("REELFORGE_ALLOW_CLOUD_FALLBACK", "1")
    providers = L.discover_providers(tmp_path, endpoints=[], ttl=0.0)
    assert [p.name for p in providers] == ["openai"]
    assert providers[0].api_key == "sk-cloud"


# --- laziness ------------------------------------------------------------
def test_llm_construction_does_not_probe(server, tmp_path):
    llm = L.LLM(work_dir=tmp_path)
    assert _Handler.hits == [], "constructing an LLM must not touch the network"
    assert llm.providers == []


def test_first_call_probes_then_answers(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_LLM_URL", _unreachable())
    llm = L.LLM(work_dir=tmp_path)
    with pytest.raises(L.LLMError):
        llm.chat([{"role": "user", "content": "hi"}])


def _unreachable() -> str:
    return "http://127.0.0.1:9/v1"
