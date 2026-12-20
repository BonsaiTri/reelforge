import os
import subprocess
import threading
import time

import pytest
from fastapi.testclient import TestClient

from reelforge.studio import save
from reelforge.web import queue_api, server


def headers(c):
    return {"Origin": "http://testserver", "X-ReelForge-Session": c.get("/api/session").json()["token"]}


def seed(root, key, status="completed"):
    p = root / key / "jobs/job-001/manifest.json"
    save(p, dict(schema_version=2, mode="short", status=status, output="missing.mp4"))
    return p


def test_bulk_visibility(tmp_path, monkeypatch):
    a, b, d = ["a" * 12, "b" * 12, "d" * 12]
    files = [seed(tmp_path, a), seed(tmp_path, b, "failed")]
    for f in ("source", "export", "cache/item", "settings"):
        p = tmp_path / f
        save(p, "unchanged")
        files.append(p)
    originals = [p.read_bytes() for p in files]
    app = server.create_app(work_root=tmp_path)
    with TestClient(app) as c:
        auth = headers(c)
        app.state.registry.add(server.WebJob(id=d))
        assert c.delete("/jobs/" + a).status_code == 403
        assert c.post("/jobs/delete", json={"ids": [a] * 101}, headers=auth).status_code == 422
        r = c.post("/jobs/delete", json={"ids": [a, d, "../foo", a, "e" * 12]}, headers=auth)
        assert [x["status"] for x in r.json()["results"]] == [200, 409, 422, 404, 404]
        assert c.post("/jobs/" + a + "/resume").status_code == 404
        assert c.get("/jobs/" + d).status_code == 200
        with monkeypatch.context() as m:
            m.setattr(queue_api, "hide", lambda *_: (_ for _ in ()).throw(PermissionError()))
            assert c.delete("/jobs/" + b, headers=auth).status_code == 503
        assert c.get("/jobs/" + b).status_code == 200
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        assert [j["id"] for j in c.get("/jobs").json()["jobs"]] == [b]
        assert c.delete("/jobs/" + b, headers=headers(c)).status_code == 200
    assert originals == [p.read_bytes() for p in files]


def test_link_is_not_followed(tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    link = tmp_path / "work" / "a12345678901"
    link.parent.mkdir()
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(external)], check=True)
    else:
        link.symlink_to(external, target_is_directory=True)
    try:
        with TestClient(server.create_app(work_root=link.parent)) as c:
            assert c.delete("/jobs/" + link.name, headers=headers(c)).status_code == 404
            assert not list(external.iterdir())
    finally:
        link.rmdir() if os.name == "nt" else link.unlink()


def wait(c, key):
    for _ in range(200):
        j = c.get("/jobs/" + key).json()
        if j["status"] not in queue_api.ACTIVE:
            return j
        time.sleep(0.01)
    pytest.fail("job never settled")


def test_studio_stable_identity_cancel_and_archive(tmp_path, monkeypatch):
    from reelforge.studio import director

    working, release = threading.Event(), threading.Event()

    def slow(*args, log):
        log("Storyboard: 1/3 scenes")
        working.set()
        release.wait(4)
        raise RuntimeError("provider secret: http://user:password@invalid")

    monkeypatch.setattr(director, "plan", slow)
    body = dict(action="produce", brief={"topic": "Light"})
    path = "/studio/api/p/sun"
    token = {"Idempotency-Key": "f" * 32}
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        key = c.post(path, json=body, headers=token).json()["id"]
        assert working.wait(2)
        assert c.get("/jobs/" + key).json()["units"] == "1/3"
        assert c.post(path, json=body, headers=token).json()["id"] == key
        assert c.post(path, json={**body, "action": "plan"}, headers=token).status_code == 409
        assert c.post("/jobs/" + key + "/cancel").status_code == 200
        assert c.delete("/jobs/" + key, headers=headers(c)).status_code == 409
        release.set()
        assert wait(c, key)["status"] == "cancelled"
        second = c.post(path, json=body).json()["id"]
        assert wait(c, second)["status"] == "failed"
        assert "password" not in c.get("/jobs").text
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        assert c.post(path, json=body, headers=token).json()["id"] == key
        assert c.delete("/jobs/" + key, headers=headers(c)).status_code == 200
        assert c.get("/jobs/" + second).status_code == 200
        assert c.get(path).json()["brief"]["topic"] == "Light"


def test_resume_delete_interlock(tmp_path, monkeypatch):
    key = 'c' * 12
    manifest = seed(tmp_path, key, 'interrupted')
    started, finish = threading.Event(), threading.Event()

    def resume(job, registry, directory):
        started.set()
        finish.wait(4)
        with registry.lock:
            job.busy = False
            job.status = 'cancelled'

    monkeypatch.setattr(server, '_worker_resume', resume)
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        auth = headers(c)
        assert c.post('/jobs/' + key + '/resume').status_code == 200
        try:
            assert started.wait(2)
            assert c.delete('/jobs/' + key, headers=auth).status_code == 409
            assert c.post('/jobs/' + key + '/resume').status_code == 409
            assert manifest.is_file()
        finally:
            finish.set()
        assert wait(c, key)['status'] == 'cancelled'
        assert c.delete('/jobs/' + key, headers=auth).status_code == 200
        assert c.post('/jobs/' + key + '/resume').status_code == 404


def test_missing_prerequisite_and_false_release(tmp_path, monkeypatch):
    from reelforge.studio import director, finish

    def plan(root, brief, log):
        return director.manual_board(brief)

    def export(root, *args, **kwargs):
        if root.name == 'missing':
            raise FileNotFoundError('secret-path')
        out = root / 'film.mp4'
        out.write_bytes(b'bad')
        save(root / 'release.json', dict(video=out.name, sha='wrong', ok=True))
        return out

    monkeypatch.setattr(director, 'plan', plan)
    monkeypatch.setattr(finish, 'export', export)
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        for name, reason in [('missing', 'prerequisite'), ('bad', 'validation')]:
            body = dict(action='produce', brief=dict(topic='Light', script=['A bright light.']))
            key = c.post('/studio/api/p/' + name, json=body).json()['id']
            result = wait(c, key)
            assert result['status'] == 'failed' and reason in result['error']
            assert 'secret-path' not in str(result) and not result['release']
            assert c.get('/jobs/' + key + '/artifact').status_code == 404


def test_setup_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_NETWORK_MODE', 'strict-offline')
    monkeypatch.setenv('REELFORGE_MOTION_HYPERFRAMES_DIR', str(tmp_path / 'absent'))
    key = 'a' * 32
    save(tmp_path / 'studio/x/status.json', dict(id=key, state='running', action='produce', log=[]))
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        profile = c.get('/api/setup').json()
        assert profile['mode'] == 'strict-offline'
        assert not next(x['detected'] for x in profile['checks'] if x['name'] == 'Studio renderer')
        assert c.get('/jobs/' + key).json()['status'] == 'interrupted'
        assert c.delete('/jobs/' + key, headers=headers(c)).status_code == 200
