import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from reelforge.web.server import create_app


def test_pasted_motion_happy_path(tmp_path, monkeypatch):
    """Raw script_text forwarded intact, prompt empty, explicit backend kept,
    llm_url bypassed (None), response has ID, job completes, and neither
    /jobs nor /jobs/{id} ever expose the distinctive script text."""
    captured = {}

    def fake_run_motion(prompt, output, **kw):
        captured.update(kw)
        captured["prompt"] = prompt
        return None, SimpleNamespace(edl=None, manifest_path=None)

    monkeypatch.setattr("reelforge.web.server.pipeline.run_motion", fake_run_motion)

    DISTINCTIVE = "  ZZQXWVUNIQUEPASTEDSCRIPT42\nSENTINEL_XYZ789  "

    with TestClient(create_app(work_root=tmp_path)) as client:
        r = client.post("/motion", data={
            "prompt": "",
            "script_text": DISTINCTIVE,
            "voice_backend": "ming",
            "llm_url": "http://192.0.2.1:8080/v1/chat",
        })
        assert r.status_code == 200
        body = r.json()
        job_id = body["id"]
        assert isinstance(job_id, str) and len(job_id) > 0

        # Assert completion instead of merely waiting.
        r_job = client.get(f"/jobs/{job_id}")
        assert r_job.status_code == 200
        assert r_job.json()["status"] == "completed"

        # Raw pasted text forwarded exactly (with leading/trailing spaces and newline).
        assert captured.get("script_text") == DISTINCTIVE
        assert captured.get("prompt") == ""
        # Explicit backend preserved.
        assert captured.get("voice_backend") == "ming"
        # llm_url is bypassed by the script path.
        assert captured.get("llm_url") is None

        # GET /jobs list must never contain the distinctive text or sentinel.
        r_jobs = client.get("/jobs")
        assert r_jobs.status_code == 200
        jobs_text = json.dumps(r_jobs.json())
        assert "ZZQXWVUNIQUEPASTEDSCRIPT42" not in jobs_text
        assert "SENTINEL_XYZ789" not in jobs_text

        # Per-job snapshot must never contain the distinctive text or sentinel.
        job_text = json.dumps(r_job.json())
        assert "ZZQXWVUNIQUEPASTEDSCRIPT42" not in job_text
        assert "SENTINEL_XYZ789" not in job_text


@pytest.mark.parametrize("form_data", [
    pytest.param(
        {"prompt": "short", "script_text": "Some pasted narration text here."},
        id="conflicting-prompt-and-script",
    ),
    pytest.param(
        {"prompt": "", "script_text": "   \t\n  "},
        id="blank-script-text",
    ),
    pytest.param(
        {"prompt": "", "script_text": "A" * 100_001},
        id="oversized-script-text",
    ),
    pytest.param(
        {"prompt": "a cinematic journey through deep space nebulae",
         "voice_backend": "robovoice9000"},
        id="unknown-voice-backend",
    ),
    pytest.param(
        {"prompt": "a cinematic journey through deep space nebulae",
         "voice_backend": "windows",
         "tts_url": "http://192.0.2.1:9090/tts"},
        id="windows-backend-with-tts-url",
    ),
])
def test_rejected_forms_no_job_dirs(tmp_path, form_data):
    """Each rejected form returns 400 and creates no job directories."""
    with TestClient(create_app(work_root=tmp_path)) as client:
        r = client.post("/motion", data=form_data)
        assert r.status_code == 400

    # No job subdirectories should exist under work_root.
    for child in tmp_path.iterdir():
        jobs_dir = child / "jobs"
        if jobs_dir.exists():
            assert not any(jobs_dir.iterdir()), (
                f"Unexpected job dirs found under {child}"
            )


def test_motion_theme_and_style_forwarded(tmp_path, monkeypatch):
    """Theme and explicit style reach run_motion; overlong themes are rejected."""
    captured = {}

    def fake_run_motion(prompt, output, **kw):
        captured.update(kw)
        captured["prompt"] = prompt
        return None, SimpleNamespace(edl=None, manifest_path=None)

    monkeypatch.setattr("reelforge.web.server.pipeline.run_motion", fake_run_motion)

    with TestClient(create_app(work_root=tmp_path)) as client:
        r = client.post("/motion", data={
            "prompt": "A short film about tides and the moon",
            "target": "30",
            "style": "paper",
            "theme": "warm desert sunset, hand-drawn",
            "dry_run": "1",
        })
        assert r.status_code == 200
        assert client.get(f"/jobs/{r.json()['id']}").json()["status"] == "completed"
        assert captured["style"] == "paper"
        assert captured["theme"] == "warm desert sunset, hand-drawn"

        bad = client.post("/motion", data={
            "prompt": "A short film about tides and the moon",
            "theme": "t" * 601,
        })
        assert bad.status_code == 400
