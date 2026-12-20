"""Dashboard shutdown exercises the real worker queue and desktop listener."""

import os
import subprocess
import sys
import threading

import pytest
from fastapi.testclient import TestClient

from reelforge import desktop, supervisor
from reelforge.web import server


@pytest.mark.parametrize("policy", ["cancel", "drain"])
def test_shutdown_confirms_work_set_and_closes_after_settlement(tmp_path, monkeypatch, policy):
    from reelforge.studio import director

    started, go, stopped = threading.Event(), threading.Event(), threading.Event()
    called = []

    def slow(path, brief, log):
        called.append(path.name)
        started.set()
        assert go.wait(5)
        log("Storyboard: 1/1 scenes")
        return director.manual_board(brief)

    monkeypatch.setattr(director, "plan", slow)
    app = server.create_app(work_root=tmp_path)
    app.state.stop_listener = stopped.set
    route = "/api/system/shutdown"
    with TestClient(app) as c:
        auth = {"Origin": "http://testserver", "X-ReelForge-Session": c.get("/api/session").json()["token"]}
        read = lambda: c.get("/api/system").json()  # noqa: E731
        before = read()
        data = dict(policy=policy, intent=before["intent"])
        assert c.get(route).status_code == 405
        for bad in (
            {},
            {**auth, "Origin": "http://example.org"},
            {**auth, "Host": "bad.example"},
            {**auth, "Sec-Fetch-Site": "cross-site"},
            {**auth, "X-ReelForge-Session": "invalid"},
        ):
            assert c.post(route, json=data, headers=bad).status_code in (400, 403)
        assert read() == before
        body = dict(action="plan", brief=dict(topic="Rain", script=["Raindrops fall."]))

        def submit(name):
            return c.post("/studio/api/p/" + name, json=body)

        a = submit("rain").json()["id"]
        assert started.wait(2)
        b = submit("cloud").json()["id"]
        assert read()["active"] == 2
        assert c.post(route, json=data, headers=auth).status_code == 409
        data["intent"] = read()["intent"]
        assert c.post(route, json={**data, "policy": "idle"}, headers=auth).status_code == 409
        for _ in range(2):
            assert c.post(route, json=data, headers=auth).status_code == 202
        assert submit("more").status_code == 409
        assert not stopped.is_set()
        go.set()
        assert stopped.wait(5)
        assert read()["active"] == 0
        assert called == (["rain"] if policy == "cancel" else ["rain", "cloud"])
        for key in (a, b):
            j = c.get("/jobs/" + key).json()
            assert j["status"] == ("cancelled" if policy == "cancel" else "completed")
    with TestClient(server.create_app(work_root=tmp_path)) as c:
        assert len(c.get("/jobs").json()["jobs"]) == 2
        assert not read()["policy"]


def test_lock_readiness_and_relaunch(tmp_path):
    record = tmp_path / ".desktop.json"
    record.write_text("stale")
    with supervisor.ownership(tmp_path) as (_, publish):
        app = server.create_app(work_root=tmp_path)
        with desktop.LocalServer(app) as listener:
            publish(app, listener.url)
            with supervisor.ownership(tmp_path, timeout=0.2) as duplicate:
                assert duplicate == (listener.url, None)
            record.write_text("{}")
            with pytest.raises(RuntimeError), supervisor.ownership(tmp_path, timeout=0):
                pass
    assert not record.exists()
    with supervisor.ownership(tmp_path, timeout=0) as (existing, _):
        assert not existing


@pytest.mark.skipif(os.name != "nt", reason="Windows process isolation")
def test_job_reaps_only_its_children():
    cmd = [sys.executable, "-c", "import time; time.sleep(15)"]
    outside = subprocess.Popen(cmd)
    try:
        with supervisor.owned_tools():
            child = subprocess.Popen(cmd)
            probe = "import ctypes; print(ctypes.windll.kernel32.GetConsoleWindow())"
            assert subprocess.check_output([sys.executable, "-c", probe]).strip() == b"0"
            assert child.poll() is None
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE can supply exit code zero.
        child.wait(5)  # would time out if still sleeping for 15 seconds
        assert outside.poll() is None
    finally:
        outside.terminate()
        outside.wait(5)
