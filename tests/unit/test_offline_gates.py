"""RF-19 gate tests: first-use downloads are refused outside external mode.

Each gate must fail with the exact remedy (what is missing, where, and how to
provision it) instead of silently downloading — and instead of silently
switching to a cloud provider. These run in the lean dev environment: no
torch/transformers needed, because every gate fires BEFORE the optional
dependency import.
"""

from __future__ import annotations

import pytest

from reelforge.engine import network
from reelforge.engine.network import MODE_ENV


# --------------------------------------------------------------------------
# reframe: YOLO weights (~6 MB from github.com on first use)
# --------------------------------------------------------------------------
def test_reframe_gate_strict_offline_refuses_with_remedy(tmp_path, monkeypatch):
    from reelforge.engine import reframe

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    dest = tmp_path / "models" / "yolov8n.pt"
    monkeypatch.setattr(reframe, "default_weights_path", lambda: dest)

    with pytest.raises(reframe.ReframeError) as exc:
        reframe.ensure_weights()
    msg = str(exc.value)
    assert "not provisioned" in msg
    assert "yolov8n.pt" in msg
    assert reframe.YOLO_WEIGHTS_URL in msg  # the exact remedy names the source
    assert "reelforge preflight" in msg
    # Nothing was fetched: no partial file, no weights file.
    assert not dest.exists()
    assert not dest.with_suffix(".part").exists()


def test_reframe_gate_external_mode_proceeds_to_download(tmp_path, monkeypatch):
    from reelforge.engine import reframe

    monkeypatch.setenv(MODE_ENV, "external")
    dest = tmp_path / "models" / "yolov8n.pt"
    monkeypatch.setattr(reframe, "default_weights_path", lambda: dest)

    def _denied(*args, **kwargs):
        raise OSError("test: real network disabled")

    monkeypatch.setattr(reframe.urllib.request, "urlopen", _denied)
    with pytest.raises(Exception) as exc:
        reframe.ensure_weights()
    # The gate did NOT fire — the failure came from the (blocked) download
    # itself, which is what external mode allows to be attempted.
    assert "not provisioned" not in str(exc.value)


def test_reframe_gate_lan_mode_also_refuses(tmp_path, monkeypatch):
    from reelforge.engine import reframe

    monkeypatch.setenv(MODE_ENV, "approved-lan")
    dest = tmp_path / "models" / "yolov8n.pt"
    monkeypatch.setattr(reframe, "default_weights_path", lambda: dest)
    with pytest.raises(reframe.ReframeError, match="not provisioned"):
        reframe.ensure_weights()


# --------------------------------------------------------------------------
# alignment: wav2vec2 weights from the HF hub on first use
# --------------------------------------------------------------------------
def test_alignment_gate_fires_before_optional_deps(tmp_path, monkeypatch):
    from reelforge.engine import alignment

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    cache = tmp_path / "hub"
    aligner = alignment.Wav2Vec2Aligner(hf_cache=cache)
    with pytest.raises(alignment.AlignmentError) as exc:
        aligner._ensure_loaded()
    msg = str(exc.value)
    assert "not provisioned" in msg
    assert alignment.DEFAULT_ALIGNMENT_MODEL in msg
    assert "reelforge preflight" in msg


def test_alignment_gate_provisioned_model_passes(tmp_path, monkeypatch):
    from reelforge.engine import alignment

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    cache = tmp_path / "hub"
    model_dir = alignment.DEFAULT_ALIGNMENT_MODEL.replace("/", "--")
    snap = cache / f"models--{model_dir}" / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"x")

    aligner = alignment.Wav2Vec2Aligner(hf_cache=cache)
    try:
        aligner._ensure_loaded()
    except alignment.AlignmentError:
        pytest.fail("gate fired even though the model is provisioned locally")
    except Exception:
        pass  # transformers/torch absent in the lean env — the gate passed.


def test_refine_words_degrades_with_visible_reason(tmp_path, monkeypatch):
    """The pipeline-level behaviour: alignment degrades, never crashes, and
    the report carries the provisioning reason (fallback stays visible)."""
    from conftest import write_wav

    from reelforge.engine import alignment

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    cache = tmp_path / "hub"
    wav = write_wav(tmp_path / "a.wav", seconds=1.0)
    aligner = alignment.Wav2Vec2Aligner(hf_cache=cache)
    words, report = alignment.refine_words(
        [("hello", 0.0, 0.4)], wav, aligner=aligner
    )
    assert report.aligned is False
    assert "not provisioned" in report.reason
    assert words  # original timestamps returned untouched


# --------------------------------------------------------------------------
# motion: the hyperframes npm package is fetched by npx on first run
# --------------------------------------------------------------------------
def test_hyperframes_provisioning_requires_explicit_complete_local_package(tmp_path, monkeypatch):
    from reelforge.engine import motion

    monkeypatch.setenv("NPM_CONFIG_CACHE", str(tmp_path))
    monkeypatch.delenv("REELFORGE_MOTION_HYPERFRAMES_DIR", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: "node" if name == "node" else None)
    pkg = tmp_path / "_npx" / "abc123" / "node_modules" / "hyperframes"
    cli = pkg / "bin" / "hyperframes.mjs"
    cli.parent.mkdir(parents=True)
    cli.touch()
    assert motion._hyperframes_provisioned() is False  # no implicit cache executable
    monkeypatch.setenv("REELFORGE_MOTION_HYPERFRAMES_DIR", str(pkg))
    assert motion._hyperframes_provisioned() is False  # missing GSAP
    gsap = pkg / "dist" / "vendor" / "npm" / "gsap@3.15.0" / "dist" / "gsap.min.js"
    gsap.parent.mkdir(parents=True)
    gsap.touch()
    assert motion._local_hyperframes() == ("node", cli.resolve(), gsap.resolve())


def test_probe_prerequisites_strict_offline_never_spawns_npx(monkeypatch):
    from reelforge.engine import motion

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    monkeypatch.setattr(motion, "_npx", lambda: "C:/fake/npx")
    monkeypatch.setattr(motion, "_hyperframes_provisioned", lambda: False)

    def _no_subprocess(*args, **kwargs):
        raise AssertionError("npx must not be spawned in strict-offline mode")

    monkeypatch.setattr(motion.subprocess, "run", _no_subprocess)
    ok, detail = motion._probe_prerequisites(30.0)
    assert ok is False
    assert "does not" in detail or "not provisioned" in detail
    assert "REELFORGE_MOTION_HYPERFRAMES_DIR" in detail  # fix provisioning, not the policy


def test_probe_prerequisites_strict_offline_provisioned_ok(monkeypatch):
    from reelforge.engine import motion

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    monkeypatch.setattr(motion, "_npx", lambda: "C:/fake/npx")
    monkeypatch.setattr(motion, "_hyperframes_provisioned", lambda: True)
    ok, detail = motion._probe_prerequisites(30.0)
    assert ok is True
    assert "provisioned locally" in detail


# --------------------------------------------------------------------------
# preflight report
# --------------------------------------------------------------------------
def _no_tts_config(monkeypatch):
    from types import SimpleNamespace

    import reelforge.engine.tts as tts_mod

    monkeypatch.setattr(tts_mod, "load_tts_config",
                        lambda *a, **k: SimpleNamespace(base_url=None))


def test_preflight_strict_offline_reports_blocked_asr(tmp_path, monkeypatch):
    from reelforge import doctor

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    monkeypatch.setenv("REELFORGE_HF_CACHE", str(tmp_path / "empty-hub"))
    _no_tts_config(monkeypatch)

    data = doctor.preflight()
    assert data["mode"] == "strict-offline"
    assert data["mode_pinned"] is True
    asr_item = next(i for i in data["downloads"] if i["key"] == "asr-model")
    assert asr_item["blocked"] is True
    assert asr_item["remedy"]
    assert "asr-model" in data["blocking"]
    assert data["ready"] is False


def test_preflight_external_mode_blocks_nothing_on_missing_downloads(tmp_path, monkeypatch):
    from reelforge import doctor

    monkeypatch.setenv(MODE_ENV, "external")
    monkeypatch.setenv("REELFORGE_HF_CACHE", str(tmp_path / "empty-hub"))
    _no_tts_config(monkeypatch)

    data = doctor.preflight()
    assert all(i["blocked"] is False for i in data["downloads"])
    # External mode still reports the gaps — it just does not block on them.
    assert any(i["provisioned"] is False for i in data["downloads"])


def test_preflight_reports_endpoint_classes(tmp_path, monkeypatch):
    from reelforge import doctor
    from reelforge.engine.llm import LLM

    # check_llm probes the configured endpoint via llm.available() — stub it
    # so the test never touches the network and stays guard-compatible.
    monkeypatch.setattr(LLM, "available", lambda self: True)
    monkeypatch.setenv(MODE_ENV, "approved-lan")
    monkeypatch.setenv("REELFORGE_HF_CACHE", str(tmp_path / "empty-hub"))
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://192.168.1.50:8000/v1")
    _no_tts_config(monkeypatch)

    data = doctor.preflight()
    assert data["mode"] == "approved-lan"
    assert data["endpoints"]["llm"] == network.LAN
