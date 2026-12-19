"""RF-19 unit tests: operating-mode resolution and endpoint classification.

Pure functions — no network, no subprocess, no models. The classification is
DNS-free by design: a bare hostname can only be resolved by contacting a
resolver, and that lookup is itself egress, so hostnames fail open to
"external".
"""

from __future__ import annotations

import pytest

from reelforge.engine import network
from reelforge.engine.network import (
    MODE_ENV,
    NetworkMode,
    classify_endpoint,
    configured_endpoints,
    current_mode,
    gate_blocks,
    hf_model_provisioned,
    parse_mode_pin,
    provisioning_remediation,
    resolve_mode,
)

LOOPBACK_URLS = [
    "http://127.0.0.1:8000/v1",
    "http://localhost:1234",
    "http://[::1]:9000",
]
LAN_URLS = [
    "http://10.0.0.5:8080/v1",
    "http://192.168.1.10:1234",
    "http://172.16.0.2:8000",
    "http://100.99.99.1:80",  # CGNAT: is_private is False, but it is local
]
EXTERNAL_URLS = [
    "http://api.openai.com/v1",
    "https://example.com",
    "http://llm.internal.corp:8080",
]


@pytest.mark.parametrize("url", LOOPBACK_URLS)
def test_loopback_endpoints_classified_loopback(url):
    assert classify_endpoint(url) == network.LOOPBACK


@pytest.mark.parametrize("url", LAN_URLS)
def test_private_lan_endpoints_classified_lan(url):
    assert classify_endpoint(url) == network.LAN


@pytest.mark.parametrize("url", EXTERNAL_URLS)
def test_public_endpoints_classified_external(url):
    assert classify_endpoint(url) == network.EXTERNAL


def test_unset_endpoints():
    assert classify_endpoint(None) == network.UNSET
    assert classify_endpoint("") == network.UNSET
    assert classify_endpoint("   ") == network.UNSET


def test_bare_hostname_is_external_without_dns():
    # Classifying "my-ollama-box" as LAN would require a DNS lookup — and the
    # lookup is egress. Fail open to external.
    assert classify_endpoint("http://my-ollama-box:11434") == network.EXTERNAL


def test_resolve_mode_matrix():
    assert resolve_mode([None]) is NetworkMode.STRICT_OFFLINE
    assert resolve_mode([None, None]) is NetworkMode.STRICT_OFFLINE
    assert resolve_mode(["http://127.0.0.1:1"]) is NetworkMode.STRICT_OFFLINE
    assert resolve_mode([None, "http://192.168.0.9:80"]) is NetworkMode.APPROVED_LAN
    assert resolve_mode([None, "https://api.example.com"]) is NetworkMode.EXTERNAL
    # Cloud fallback implies possible external egress — the mode must say so.
    assert resolve_mode([None], allow_cloud_fallback=True) is NetworkMode.EXTERNAL
    # REELFORGE_ASSET_FETCH=1 is an explicit operator opt-in to remote downloads.
    assert resolve_mode([None], asset_fetch=True) is NetworkMode.EXTERNAL


def test_parse_mode_pin():
    assert parse_mode_pin(None) is None
    assert parse_mode_pin("  ") is None
    assert parse_mode_pin("strict-offline") is NetworkMode.STRICT_OFFLINE
    assert parse_mode_pin("strict") is NetworkMode.STRICT_OFFLINE
    assert parse_mode_pin("LAN") is NetworkMode.APPROVED_LAN
    assert parse_mode_pin("approved_lan") is NetworkMode.APPROVED_LAN
    assert parse_mode_pin("external") is NetworkMode.EXTERNAL
    with pytest.raises(ValueError, match="unknown REELFORGE_NETWORK_MODE value"):
        parse_mode_pin("banana")


def test_current_mode_pin_wins_over_settings(monkeypatch):
    monkeypatch.setenv(MODE_ENV, "strict-offline")
    monkeypatch.setenv("REELFORGE_LLM_URL", "https://api.example.com/v1")
    assert current_mode() is NetworkMode.STRICT_OFFLINE


def test_current_mode_bad_pin_raises_not_defaults(monkeypatch):
    # A bad pin must never be silently treated as offline or external.
    monkeypatch.setenv(MODE_ENV, "turbo")
    with pytest.raises(ValueError):
        current_mode()


def test_current_mode_derived_from_settings(monkeypatch):
    import reelforge.engine.tts as tts_mod

    monkeypatch.delenv(MODE_ENV, raising=False)
    def _no_tts(*a, **k):
        raise OSError("no tts.json")

    monkeypatch.setattr(tts_mod, "load_tts_config", _no_tts)
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://192.168.1.2:8000/v1")
    assert current_mode() is NetworkMode.APPROVED_LAN
    monkeypatch.setenv("REELFORGE_LLM_URL", "https://api.example.com/v1")
    assert current_mode() is NetworkMode.EXTERNAL
    monkeypatch.delenv("REELFORGE_LLM_URL")
    assert current_mode() is NetworkMode.STRICT_OFFLINE


def test_hf_model_provisioned(tmp_path):
    assert hf_model_provisioned("org/model", tmp_path) is False
    assert hf_model_provisioned("org/model", None) is False
    hub = tmp_path / "models--org--model" / "snapshots" / "abc123"
    hub.mkdir(parents=True)
    (hub / "model.safetensors").write_bytes(b"x")
    assert hf_model_provisioned("org/model", tmp_path) is True
    # An empty snapshots dir is NOT provisioned (a half-written cache must not
    # pass the gate).
    other = tmp_path / "other"
    (other / "models--a--b" / "snapshots").mkdir(parents=True)
    assert hf_model_provisioned("a/b", other) is False


def test_gate_blocks():
    assert gate_blocks(NetworkMode.STRICT_OFFLINE, False) is True
    assert gate_blocks(NetworkMode.APPROVED_LAN, False) is True
    assert gate_blocks(NetworkMode.EXTERNAL, False) is False
    assert gate_blocks(NetworkMode.STRICT_OFFLINE, True) is False
    assert gate_blocks(NetworkMode.APPROVED_LAN, True) is False


def test_provisioning_remediation_names_the_tool_and_the_command():
    msg = provisioning_remediation("YOLO weights (yolov8n.pt)", "C:/models/yolov8n.pt",
                                   "download https://example.com/yolov8n.pt")
    assert "not provisioned" in msg
    assert "yolov8n.pt" in msg
    assert "download https://example.com/yolov8n.pt" in msg
    assert "reelforge preflight" in msg


def test_configured_endpoints_prefers_explicit_args(monkeypatch):
    monkeypatch.delenv("REELFORGE_LLM_URL", raising=False)
    monkeypatch.delenv("REELFORGE_LLM_SECONDARY_URL", raising=False)
    monkeypatch.delenv("REELFORGE_TTS_URL", raising=False)
    eps = configured_endpoints(llm_url="http://10.1.2.3:8000")
    assert eps["llm"] == "http://10.1.2.3:8000"
    # An explicit llm_url override isolates secondary endpoints (RF-11 rule).
    assert eps["llm_secondary"] is None


def test_configured_endpoints_reads_env(monkeypatch):
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.delenv("REELFORGE_TTS_URL", raising=False)
    eps = configured_endpoints()
    assert eps["llm"] == "http://127.0.0.1:9/v1"
    assert classify_endpoint(eps["llm"]) == network.LOOPBACK
