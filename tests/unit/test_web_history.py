import json

from fastapi.testclient import TestClient

from reelforge.web.server import create_app


def test_interrupted_job(tmp_path):
    job_dir = tmp_path / "aabbccddeeff" / "jobs" / "job-001"
    job_dir.mkdir(parents=True)
    partial = job_dir / "partial.mp4"
    partial.write_bytes(b"\x00")
    manifest = {
        "schema_version": 1,
        "mode": "motion",
        "status": "running",
        "source": "test prompt",
        "output": str(partial),
    }
    (job_dir / "manifest.json").write_text(json.dumps(manifest))
    with TestClient(create_app(work_root=tmp_path)) as client:
        r = client.get("/jobs")
        assert r.status_code == 200
        jobs = r.json()["jobs"]
        assert len(jobs) == 1
        j = jobs[0]
        assert j["status"] == "interrupted"
        assert j['stage'] == 'interrupted'
        assert not j["has_video"]
        assert j["output"] is None
        assert j["elapsed"] == 0.0
        assert j["args"] == {"mode": "motion", "kind": "motion", "script_input": False}
        assert j["llm_endpoint"] is None
        r2 = client.get("/jobs/aabbccddeeff")
        assert r2.status_code == 200
        j2 = r2.json()
        assert j2["status"] == "interrupted"
        assert not j2["has_video"]
        assert j2["output"] is None
        assert j2["elapsed"] == 0.0
        assert j2["args"] == {"mode": "motion", "kind": "motion", "script_input": False}
        assert j2["llm_endpoint"] is None
        r3 = client.post("/jobs/aabbccddeeff/cancel")
        assert r3.status_code == 409
    assert job_dir.is_dir()
    assert partial.is_file()
