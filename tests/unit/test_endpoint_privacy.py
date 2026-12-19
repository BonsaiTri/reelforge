"""Privacy: credential-bearing URLs rejected; snapshot omits URL keys."""
import pytest
from fastapi.testclient import TestClient

from reelforge.web.server import WebJob, create_app

_SENTINEL = "sentinel:secret"
_CRED_URL = "http://" + _SENTINEL + "@host.invalid/v1"
_BAD_URLS = [
    _CRED_URL,
    "https://user:" + _SENTINEL + "@host.invalid/v1",
    "http://host.invalid/v1?token=" + _SENTINEL,
    "http://host.invalid/v1?key=" + _SENTINEL,
]


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(work_root=tmp_path)) as c:
        yield c


@pytest.mark.parametrize("url", _BAD_URLS)
def test_run_rejects_credential_url(client, url):
    r = client.post("/run", files={"file": ("v.mp4", b"\x00" * 16)}, data={"llm_url": url})
    assert r.status_code == 400
    assert _SENTINEL not in r.text and url not in r.text


@pytest.mark.parametrize("url", _BAD_URLS)
def test_motion_rejects_credential_url(client, url):
    r = client.post("/motion", data={"prompt": "a valid motion prompt here", "llm_url": url})
    assert r.status_code == 400
    assert _SENTINEL not in r.text and url not in r.text


def test_snapshot_omits_url_keys():
    job = WebJob(id="t1", args={"llm_url": "http://x.invalid/v1", "mode": "short"})
    snap = job.snapshot()
    assert "llm_url" not in snap["args"] and "tts_url" not in snap["args"]
    assert "llm_url" in job.args  # internal args unchanged
