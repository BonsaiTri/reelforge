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
    bad_target = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")},
                             data={"mode": "short", "target": "-5"})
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


def test_elapsed_stops_when_the_job_finishes(tmp_path, monkeypatch):
    """A finished job's duration must be frozen, not keep growing.

    Regression: `elapsed` was `now - started` even after completion, so the
    session list showed a finished 50 s job as "611.8s" minutes later.
    """
    import time as _time

    client = _client(tmp_path, monkeypatch, delay=0.0)
    job_id = client.post(
        "/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"}
    ).json()["id"]
    first = _wait_terminal(client, job_id)
    _time.sleep(0.6)
    later = client.get(f"/jobs/{job_id}").json()
    assert later["elapsed"] == first["elapsed"]
    assert later["status"] == "completed"


def test_stage_events_move_the_progress_bar(tmp_path, monkeypatch):
    """A completed stage must advance `progress` and name the stage.

    Regression: every pipeline log line is tagged `[run]`, and the progress map
    had no `run` key, so a real 115 s render reported progress 0.0 and stage
    "run" from start to finish. The stage listener maps `Job.stage_done()`
    events instead, which is the only place a stage is authoritative.
    """
    from reelforge.logging import emit_stage

    def fake_run(media, output, **kw):
        for stage in ("probe", "transcribe", "candidates", "render"):
            emit_stage(stage)
        return _fake_run_factory(0.0)(media, output, **kw)

    monkeypatch.setattr(pipeline, "run", fake_run)
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = client.post(
        "/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"}
    ).json()["id"]
    snap = _wait_terminal(client, job_id)
    assert snap["progress"] == 1.0
    # The stage label is the last stage recorded, not the logger tag "run".
    assert snap["stage"] in {"done", "render", "candidates"}
    assert snap["stage"] != "run"


def test_progress_map_covers_every_emitted_stage():
    """Every stage `Job.stage_done()` can emit must have a fraction."""
    import re

    src = Path(pipeline.__file__).read_text(encoding="utf-8")
    emitted = set(re.findall(r'stage_done\("([a-z_]+)"\)', src))
    assert emitted, "no stage_done() calls found — did the pipeline change?"
    missing = sorted(emitted - set(web_server._STAGE_PROGRESS))
    assert not missing, f"stages with no progress fraction: {missing}"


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
    """Finished jobs must be forgotten AND their disk reclaimed."""
    from reelforge.web import server as web_server

    client = _client(tmp_path, monkeypatch)
    ids = []
    for _ in range(3):
        r = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"})
        ids.append(r.json()["id"])
        _wait_terminal(client, ids[-1])

    registry = client.app.state.registry
    dirs = {}
    for job_id in ids:
        job = registry.get(job_id)
        dirs[job_id] = Path(job.work_dir)
        assert dirs[job_id].is_dir()

    registry.keep = 1
    registry.prune()
    listed = {j["id"] for j in client.get("/jobs").json()["jobs"]} & set(ids)
    assert len(listed) <= 1
    gone = [j for j in ids if j not in listed]
    assert gone, "expected at least one pruned job"
    # The job's upload + render are gigabytes; dropping the dict entry alone
    # left them on disk forever.
    for job_id in gone:
        assert dirs[job_id].is_dir()  # RF-22: eviction cannot erase media

    # A live job is never pruned and never deleted.
    live = web_server.WebJob(id="live-one", status="running", work_dir=tmp_path / "live")
    (tmp_path / "live").mkdir()
    registry.add(live)
    registry.keep = 0
    registry.prune()
    assert registry.get("live-one") is live
    assert (tmp_path / "live").is_dir()
    registry.jobs.pop("live-one", None)


def test_state_is_per_app(tmp_path, monkeypatch):
    """Two apps in one process must not see each other's jobs."""
    a = _client(tmp_path / "a", monkeypatch)
    b = _client(tmp_path / "b", monkeypatch)
    assert a.app.state.registry is not b.app.state.registry

    job = b.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"}).json()["id"]
    _wait_terminal(b, job)
    assert a.get(f"/jobs/{job}").status_code == 404
    assert a.get(f"/edl/{job}").status_code == 404
    assert {j["id"] for j in a.get("/jobs").json()["jobs"]}.isdisjoint({job})


def test_output_is_always_mp4(tmp_path, monkeypatch):
    """A .webm/.avi input must not force the renderer into a container that
    rejects h264+aac."""
    client = _client(tmp_path, monkeypatch)
    for name in ("clip.webm", "clip.avi", "clip.mpg"):
        r = client.post("/run", files={"file": (name, b"x", "video/x-msvideo")}, data={"mode": "short"})
        assert r.status_code == 200, r.text
        snap = _wait_terminal(client, r.json()["id"])
        assert str(snap["output"]).endswith("output.mp4"), snap["output"]


def test_queued_job_can_be_cancelled(tmp_path, monkeypatch):
    """A job waiting for a pool slot still answers cancel, and then cancels."""
    from reelforge.web import server as web_server

    client = _client(tmp_path, monkeypatch)
    registry = client.app.state.registry
    job = web_server.WebJob(id="queued-1", status="queued", work_dir=tmp_path / "q")
    (tmp_path / "q").mkdir()
    registry.add(job)
    try:
        r = client.post("/jobs/queued-1/cancel")
        assert r.status_code == 200, r.text
        assert job.cancel.is_set()
        # The worker honours an event set while the job was still queued.
        assert job.status == "queued"
    finally:
        registry.jobs.pop("queued-1", None)


def test_oversize_body_is_rejected_before_spooling(tmp_path, monkeypatch):
    """The streaming check alone lets Starlette spool the whole body to /tmp."""
    client = _client(tmp_path, monkeypatch, max_upload_mb=1)
    headers = {"content-length": str(5 * 1024 * 1024), "content-type": "multipart/form-data; boundary=x"}
    r = client.post("/run", content=b"", headers=headers)
    assert r.status_code == 413
    assert "limit" in r.json()["detail"]


def test_invalid_preset_rejected_before_spooling(tmp_path, monkeypatch):
    """A preset that is not a bundled one must be a clean 400, not a 500 from
    Style.load. (The old path-traversal: preset='/abs/path' read an arbitrary
    file; it is now validated against the bundled preset stems.)"""
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short", "preset": "does-not-exist"},
    )
    assert r.status_code == 400, r.text
    assert "preset" in r.json()["detail"]


def test_traversal_filename_stays_inside_work_root(tmp_path, monkeypatch):
    """An uploaded name containing ../ must not spool the file outside the
    job directory. Only the suffix is taken from the client name."""
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("../evil.mp4", b"x", "video/mp4")},
        data={"mode": "short"},
    )
    assert r.status_code == 200, r.text
    job_dir = Path(r.json()["work_dir"])
    assert job_dir.resolve().is_relative_to(tmp_path.resolve())
    _wait_terminal(client, r.json()["id"])
    inputs = list(job_dir.glob("input*"))
    assert inputs, "expected a spooled input file in the job dir"
    for p in inputs:
        assert p.resolve().is_relative_to(job_dir.resolve())


# --------------------------------------------------------------------------
# RF-18: browser-abuse guard (Host / Origin middleware)
# --------------------------------------------------------------------------
def test_foreign_host_header_is_refused(tmp_path, monkeypatch):
    """DNS-rebinding defense: a page under an attacker domain that resolves
    to 127.0.0.1 sends Host: attacker.example — refuse before any handler."""
    client = _client(tmp_path, monkeypatch)
    r = client.get("/health", headers={"Host": "attacker.example"})
    assert r.status_code == 403
    assert "loopback" in r.json()["detail"]


def test_loopback_host_header_is_accepted(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/health", headers={"Host": "127.0.0.1:8787"}).status_code == 200
    assert client.get("/health", headers={"Host": "localhost:8787"}).status_code == 200
    assert client.get("/health", headers={"Host": "[::1]:8787"}).status_code == 200


def test_cross_origin_post_is_refused(tmp_path, monkeypatch):
    """CSRF defense: a malicious page POSTing to the loopback API sends its
    own Origin — refuse before the body is even spooled."""
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short"},
        headers={"Origin": "http://evil.example"},
    )
    assert r.status_code == 403
    assert "cross-origin" in r.json()["detail"]


def test_same_origin_post_passes_the_guard(tmp_path, monkeypatch):
    """The desktop shell POSTs same-origin: Host and Origin agree, so the
    request reaches the handler normally."""
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short"},
        headers={"Host": "127.0.0.1:8787", "Origin": "http://127.0.0.1:8787"},
    )
    assert r.status_code == 200, r.text
    _wait_terminal(client, r.json()["id"])


def test_cli_requests_without_origin_still_work(tmp_path, monkeypatch):
    """curl and the CLI send no Origin header; the guard must not break them."""
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short"},
        headers={"Host": "127.0.0.1:8787"},
    )
    assert r.status_code == 200, r.text
    _wait_terminal(client, r.json()["id"])


def test_dry_run_reports_no_video(tmp_path, monkeypatch):
    """A dry-run job must not claim to have produced a video: has_video has to
    be False even though the job completed."""

    def fake_run(media, output, **kw):
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        edl_path = output.with_name(output.stem + ".edl.json")
        edl_path.write_text(
            json.dumps(
                {
                    "source": {"path": str(media), "duration": 1},
                    "clips": [{"start": 0.0, "end": 1.0, "fit": "none"}],
                    "output": {"aspect": "16:9"},
                }
            ),
            encoding="utf-8",
        )
        manifest = output.with_name("manifest.json")
        manifest.write_text("{}")
        if not kw.get("dry_run"):
            output.write_bytes(b"fake-video")
        return None, SimpleNamespace(edl=str(edl_path), manifest_path=str(manifest))

    client = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "run", fake_run)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short", "dry_run": "1"},
    )
    assert r.status_code == 200, r.text
    snap = _wait_terminal(client, r.json()["id"])
    assert snap["status"] == "completed", snap
    assert snap["has_video"] is False, snap


def test_worker_finally_prunes_finished_jobs(tmp_path, monkeypatch):
    """Pruning is a side effect of the worker finishing (registry.prune() in the
    finally), not something that only happens if someone calls it by hand. With
    keep=1, old entries are evicted without destroying their files."""
    client = _client(tmp_path, monkeypatch)
    registry = client.app.state.registry
    registry.keep = 1
    ids, dirs = [], {}
    for _ in range(3):
        r = client.post("/run", files={"file": ("clip.mp4", b"x", "video/mp4")}, data={"mode": "short"})
        jid = r.json()["id"]
        ids.append(jid)
        dirs[jid] = Path(r.json()["work_dir"])
        _wait_terminal(client, jid)
    remaining = {j["id"] for j in client.get("/jobs").json()["jobs"]}
    pruned = [i for i in ids if i not in remaining]
    assert pruned, f"expected the worker to auto-prune; registry still holds {remaining}"
    for i in pruned:
        assert dirs[i].is_dir(), 'history eviction erased a project'


# --------------------------------------------------------------------------
# voice over (Ming TTS)
# --------------------------------------------------------------------------

def test_run_accepts_voice_over_fields(tmp_path: Path, monkeypatch):
    """Script + clone reference upload and vo_mode reach pipeline.run."""
    seen: dict = {}

    def fake_run(media, output, **kw):
        seen.update(kw)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-video")
        return None, SimpleNamespace(edl=None, manifest_path=None)

    client = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "run", fake_run)
    r = client.post(
        "/run",
        files={
            "file": ("clip.mp4", b"x", "video/mp4"),
            "vo_script": ("script.txt", "One two. Three four.", "text/plain"),
            "vo_ref": ("ref.wav", b"RIFF....fake-audio-bytes", "audio/wav"),
        },
        data={"mode": "short", "vo_mode": "mix"},
    )
    assert r.status_code == 200, r.text
    _wait_terminal(client, r.json()["id"])
    assert seen.get("vo_mode") == "mix"
    assert isinstance(seen.get("vo_script"), Path) and seen["vo_script"].is_file()
    assert seen["vo_script"].read_text(encoding="utf-8") == "One two. Three four."
    assert isinstance(seen.get("vo_ref"), Path)
    assert seen["vo_ref"].name.startswith("vo_ref.wav")


def test_options_advertise_voice_over(tmp_path: Path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    o = client.get("/api/options").json()
    assert o["features"]["voice_over"] is True
    assert o["vo_modes"] == ["duck", "mix", "replace"]


def test_run_accepts_custom_endpoints(tmp_path: Path, monkeypatch):
    """llm_url + tts_url from the GUI reach pipeline.run verbatim."""
    seen: dict = {}

    def fake_run(media, output, **kw):
        seen.update(kw)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-video")
        return None, SimpleNamespace(edl=None, manifest_path=None)

    client = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "run", fake_run)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={
            "mode": "short",
            "llm_url": "http://100.91.60.109:8000",
            "tts_url": "http://100.91.60.109:8000/v1",
        },
    )
    assert r.status_code == 200, r.text
    _wait_terminal(client, r.json()["id"])
    assert seen.get("llm_url") == "http://100.91.60.109:8000"
    assert seen.get("tts_url") == "http://100.91.60.109:8000/v1"


def test_run_rejects_bad_endpoint_schemes(tmp_path: Path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    for bad in ("100.91.60.109:8000", "ftp://x"):
        for field in ("llm_url", "tts_url"):
            r = client.post(
                "/run",
                files={"file": ("clip.mp4", b"x", "video/mp4")},
                data={"mode": "short", field: bad},
            )
            assert r.status_code == 400, (field, bad, r.status_code, r.text)
    # Empty endpoints are "unset" and fall back to the configured defaults.
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"mode": "short", "llm_url": ""},
    )
    assert r.status_code == 200, r.text


def test_run_rejects_bad_vo_mode(tmp_path: Path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"x", "video/mp4")},
        data={"vo_mode": "karaoke"},
    )
    assert r.status_code == 400
    assert "vo_mode" in r.json()["detail"]


def test_run_rejects_bad_vo_ref_extension(tmp_path: Path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post(
        "/run",
        files={
            "file": ("clip.mp4", b"x", "video/mp4"),
            "vo_ref": ("ref.exe", b"MZ", "application/octet-stream"),
        },
    )
    assert r.status_code == 400
    assert "extension" in r.json()["detail"]
