"""Offline web-shell tests (Phase D).

The pipeline is monkeypatched — no model, network, or FFmpeg involved."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from reelforge import pipeline
from reelforge.web import server as web_server


def _fake_run_factory(delay: float = 1.0):
    def fake_run(media, output, **kw):
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        ev = kw.get("cancel_event")
        if ev is not None:
            ev.wait(delay)
            if ev.is_set():
                raise pipeline.Cancelled()
        edl_path = output.with_name(output.stem + ".edl.json")
        edl_path.write_text(
            json.dumps(
                {
                    "source": {
                        "path": str(media),
                        "duration": 1,
                        "fps": 30,
                        "width": 640,
                        "height": 360,
                    },
                    "clips": [{"start": 0.0, "end": 1.0, "fit": "none"}],
                    "output": {"aspect": "16:9"},
                }
            ),
            encoding="utf-8",
        )
        output.write_bytes(b"fake-video")
        manifest = output.with_name("manifest.json")
        manifest.write_text("{}")
        return None, SimpleNamespace(edl=str(edl_path), manifest_path=str(manifest))

    return fake_run


def _client(tmp_path: Path, monkeypatch, *, delay: float = 1.0, **app_kwargs):
    monkeypatch.setattr(pipeline, "run", _fake_run_factory(delay))
    app = web_server.create_app(work_root=tmp_path / "webroot", **app_kwargs)
    return TestClient(app)


def _wait_terminal(client: TestClient, job_id: str, timeout: float = 15.0):
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(f"/jobs/{job_id}").json()
        if snap["status"] in ("completed", "failed", "cancelled"):
            return snap
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def test_run_and_artifacts(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post("/run", files={"file": ("clip.mp4", b"fake-bytes", "video/mp4")}, data={"mode": "short"})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "completed", snap
    assert snap["edl"] and snap["output"] and snap["manifest"]
    assert Path(snap["edl"]).is_file() and Path(snap["output"]).is_file()

    edl_resp = client.get(f"/edl/{job_id}")
    assert edl_resp.status_code == 200
    assert "clips" in edl_resp.json()

    prev = client.get(f"/preview/{job_id}")
    assert prev.status_code == 200
    assert prev.content == b"fake-video"


def test_cancel_job(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post("/run", files={"file": ("clip.mp4", b"fake-bytes", "video/mp4")}, data={"mode": "short"})
    job_id = r.json()["id"]

    c = client.post(f"/jobs/{job_id}/cancel")
    assert c.status_code == 200, c.text
    assert c.json()["status"] == "cancelling"

    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "cancelled", snap

    # cancelling a finished job is a conflict
    c2 = client.post(f"/jobs/{job_id}/cancel")
    assert c2.status_code == 409


def test_unknown_jobs_404(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/edl/nope").status_code == 404
    assert client.get("/preview/nope").status_code == 404
    assert client.post("/jobs/nope/cancel").status_code == 404


def test_validation(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    bad_mode = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "weird"})
    assert bad_mode.status_code == 400
    bad_target = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short", "target": "-5"})
    assert bad_target.status_code == 400
    bad_ext = client.post("/run", files={"file": ("notes.txt", b"x", "text/plain")}, data={"mode": "short"})
    assert bad_ext.status_code == 400


def test_upload_size_limit(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, max_upload_mb=1)
    big = b"\x00" * (1024 * 1024 + 1)
    r = client.post("/run", files={"file": ("big.mp4", big, "video/mp4")}, data={"mode": "short"})
    assert r.status_code == 413


# --------------------------------------------------------------------------
# GUI shell: health, options, doctor, the page itself, job listing
# --------------------------------------------------------------------------
def test_health(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "app": "reelforge"}


def test_options_are_real_defaults(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    o = client.get("/api/options").json()
    for key in ("modes", "aspects", "presets", "profiles", "subtitle_engines", "asr_backends"):
        assert o[key], f"{key} is empty"
    assert o["modes"] == ["short", "longform"]
    assert "gaming-hud" in o["presets"]
    assert "auto" in o["asr_backends"]
    # every advertised preset must actually load, or the GUI offers a 500
    from reelforge.engine import captions

    for name in o["presets"]:
        captions.Style.load(name)


def test_doctor_endpoint(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    d = client.get("/api/doctor").json()
    assert "checks" in d and "ready" in d
    assert any(c["key"] == "ffmpeg" for c in d["checks"])


def test_root_serves_the_gui(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    for needle in ("Drop a video here", "/api/doctor", "Forge it"):
        assert needle in r.text


def test_jobs_listing_newest_first(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    ids = []
    for _ in range(2):
        r = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"})
        ids.append(r.json()["id"])
        _wait_terminal(client, ids[-1])
    listed = client.get("/jobs").json()["jobs"]
    ours = [j["id"] for j in listed if j["id"] in ids]
    # Both jobs are present, and ordering by start time is monotonic.
    assert set(ours) == set(ids)
    # snapshot() exposes elapsed, not the raw start stamp, so ordering is
    # checked structurally: our newest job must come before our oldest.
    assert listed.index(next(j for j in listed if j["id"] == ids[-1])) <= listed.index(
        next(j for j in listed if j["id"] == ids[0])
    )


def test_progress_and_elapsed_are_reported(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"})
    job_id = r.json()["id"]
    snap = _wait_terminal(client, job_id)
    assert snap["progress"] == 1.0
    assert snap["elapsed"] >= 0.0
    assert "args" in snap


def test_options_come_from_the_cli_tables(tmp_path, monkeypatch):
    """/api/options must not hard-code what the CLI validates against."""
    from reelforge import cli
    from reelforge.config import ASR_BACKENDS, ASR_QUALITIES, SUBTITLE_ENGINES
    from reelforge.engine.captions import PRESET_DIR

    client = _client(tmp_path, monkeypatch)
    o = client.get("/api/options").json()
    assert o["profiles"] == list(cli.PROFILES)
    assert o["subtitle_engines"] == list(SUBTITLE_ENGINES)
    assert o["asr_qualities"] == list(ASR_QUALITIES)
    assert o["asr_backends"] == list(ASR_BACKENDS)
    assert o["presets"] == sorted(q.stem for q in PRESET_DIR.glob("*.json"))


def test_old_jobs_are_pruned(tmp_path, monkeypatch):
    """A long desktop session must not grow _JOBS forever."""
    from reelforge.web import server as web_server

    client = _client(tmp_path, monkeypatch)
    ids = []
    for _ in range(3):
        r = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"})
        ids.append(r.json()["id"])
        _wait_terminal(client, ids[-1])

    # `_JOBS` is module state shared by every app in the process, so this
    # asserts about *our* jobs rather than the global count.
    web_server.prune_jobs(keep=2)
    listed = {j["id"] for j in client.get("/jobs").json()["jobs"]}
    assert len(listed & set(ids)) <= 2

    # A running job is never pruned.
    job = web_server.WebJob(id="live-one", status="running")
    with web_server._JOBS_LOCK:
        web_server._JOBS["live-one"] = job
    web_server.prune_jobs(keep=0)
    assert "live-one" in web_server._JOBS
    with web_server._JOBS_LOCK:
        web_server._JOBS.pop("live-one", None)
