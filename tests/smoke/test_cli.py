"""Phase D gate: the CLI and the web API behave, offline, without heavy stacks.

These are the cheapest possible end-to-end checks: parse every subcommand,
serve the job API through `TestClient`, and confirm the loopback restriction
and the `--help` import budget. If this file is green, `reelforge` is packaged
correctly even if no model has ever been downloaded.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SUBCOMMANDS = [
    "run", "probe", "transcribe", "caption", "edit", "highlight",
    "candidates", "render", "serve", "assets",
]


def test_version_flag_exits_zero():
    from reelforge import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0


@pytest.mark.parametrize("command", SUBCOMMANDS)
def test_subcommand_help_exits_zero(command, capsys):
    from reelforge import cli

    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert command in out or "usage" in out.lower()


def test_help_imports_no_heavy_modules():
    """Rev-18: `--help` must stay a ~0.2 s stdlib startup."""
    script = (
        "import sys; import reelforge.cli as cli; "
        "cli.build_parser(); "
        "print('RESULT ' + ','.join(sorted(m for m in "
        "('torch','transformers','cv2','numpy','scenedetect','fastapi') "
        "if m in sys.modules)))"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=120)
    line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
    assert line[len("RESULT "):] == "", proc.stdout + proc.stderr


# --------------------------------------------------------------------------
# web API (Phase D)
# --------------------------------------------------------------------------
pytest.importorskip("fastapi", reason="web extra not installed")


@pytest.fixture
def client(monkeypatch, tmp_path):
    from starlette.testclient import TestClient

    from reelforge.web import server

    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))
    # Never run a real pipeline: replace the executor target.
    monkeypatch.setattr(server, "_run_job", lambda *a, **kw: None, raising=False)
    return TestClient(server.create_app())


def test_index_lists_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200


def test_post_run_requires_a_path(client):
    r = client.post("/run", json={})
    assert r.status_code in (400, 422)


def test_unknown_job_is_404(client):
    assert client.get("/jobs/doesnotexist").status_code == 404


def test_loopback_allowlist():
    from reelforge.web.server import is_loopback

    for host in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.5"):
        assert is_loopback(host), host
    for host in ("0.0.0.0", "192.168.1.10", "example.com", "", None, "::"):
        assert not is_loopback(host), host


def test_serve_refuses_a_public_bind(monkeypatch, capsys):
    """`reelforge serve --host 0.0.0.0` must fail loudly, not just ignore it."""
    from reelforge import cli

    code = cli.main(["serve", "--host", "0.0.0.0"])
    assert code == 1
    assert "loopback" in capsys.readouterr().err.lower()


def test_web_main_rejects_a_public_bind():
    from reelforge.web import server

    with pytest.raises(ValueError):
        server.main(host="0.0.0.0", port=0)


# --------------------------------------------------------------------------
# assets subcommand (Phase J)
# --------------------------------------------------------------------------
def test_assets_path_prints_the_library_root(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(tmp_path / "assets"))
    from reelforge import cli

    assert cli.main(["assets", "path"]) == 0
    assert str(tmp_path / "assets") in capsys.readouterr().out


def test_assets_search_finds_a_tagged_file(tmp_path, monkeypatch, capsys):
    root = tmp_path / "assets"
    sfx = root / "sfx" / "boom"
    sfx.mkdir(parents=True)
    (sfx / "impact.wav").write_bytes(b"RIFF" + b"\0" * 2000)
    (sfx / "impact.wav.tags").write_text("boom impact explosion\n", encoding="utf-8")
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(root))
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))

    from reelforge import cli

    assert cli.main(["assets", "search", "explosion"]) == 0
    assert "impact.wav" in capsys.readouterr().out


def test_assets_search_miss_exits_one(tmp_path, monkeypatch, capsys):
    root = tmp_path / "assets"
    root.mkdir()
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(root))
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))

    from reelforge import cli

    assert cli.main(["assets", "search", "zzz-nothing"]) == 1
