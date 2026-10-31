"""Asset-library safety: remote fetching is opt-in and cannot escape the root."""

from __future__ import annotations

import pytest

from reelforge.engine import assets
from reelforge.engine.assets import AssetError


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    root.mkdir()
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(root))
    monkeypatch.setenv("REELFORGE_ASSET_FETCH", "1")
    return root


@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "-oops",
    "--exec=calc",
    "ftp://example.com/a",
    "javascript:alert(1)",
    "",
    "   ",
    "https://example.com/a\n--exec=x",
])
def test_only_http_urls_are_fetchable(library, url):
    with pytest.raises(AssetError, match="http"):
        assets.fetch(url, allow_remote=True)


def test_fetch_needs_both_gates(library, monkeypatch):
    calls = []
    with pytest.raises(AssetError, match="opt-in"):
        assets.fetch("https://example.com/a.mp3", runner=lambda u, d: calls.append(u))
    monkeypatch.setenv("REELFORGE_ASSET_FETCH", "0")
    with pytest.raises(AssetError, match="REELFORGE_ASSET_FETCH"):
        assets.fetch("https://example.com/a.mp3", allow_remote=True)
    assert calls == [], "a refused fetch must never reach the downloader"


def test_dest_cannot_escape_the_library(library, tmp_path):
    outside = tmp_path / "elsewhere"
    with pytest.raises(AssetError, match="outside"):
        assets.fetch(
            "https://example.com/a.mp3", dest=outside, allow_remote=True,
            runner=lambda u, d: outside / "a.mp3",
        )


def test_a_download_that_escapes_is_rejected(library, tmp_path):
    marker = tmp_path / "stolen.mp3"
    with pytest.raises(AssetError, match="escaped"):
        assets.fetch(
            "https://example.com/a.mp3", allow_remote=True,
            runner=lambda u, d: marker,
        )


def test_successful_fetch_records_provenance_inside_the_library(library):
    def fake_download(url, dest):
        p = dest / "clip.mp3"
        p.write_bytes(b"ID3" + b"\0" * 100)
        return p

    out = assets.fetch(
        "https://example.com/a.mp3", allow_remote=True, tags=["sfx", "boom"],
        runner=fake_download,
    )
    assert out.parent == library / "downloads"
    prov = out.with_suffix(".source.json")
    assert "https://example.com/a.mp3" in provenance_text(out)
    assert "boom" in provenance_text(out)
    assert out.with_suffix(".tags").read_text(encoding="utf-8").strip() == "sfx boom"


def provenance_text(path):
    return path.with_suffix(".source.json").read_text(encoding="utf-8")
