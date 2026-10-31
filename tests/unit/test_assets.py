"""Phase J: local asset index (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelforge.engine import assets as A
from reelforge.engine.cache import Cache


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    for rel in ["sfx/vine-boom.mp3", "sfx/airhorn.wav", "memes/shocked_pikachu.png",
                "broll/keyboard-typing.mp4", "broll/notes.txt"]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 128)
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(root))
    return root


def test_scan_indexes_supported_files_only(library):
    assets = A.scan()
    names = [a.name for a in assets]
    assert "vine-boom.mp3" in names and "keyboard-typing.mp4" in names
    assert "notes.txt" not in names, "unsupported extensions must be skipped"
    kinds = {a.kind for a in assets}
    assert kinds == {"audio", "video", "image"}


def test_tags_come_from_folders_and_filenames(library):
    assets = {a.name: a for a in A.scan()}
    assert set(assets["vine-boom.mp3"].tags) >= {"sfx", "vine", "boom"}
    assert assets["shocked_pikachu.png"].kind == "image"
    assert "memes" in assets["shocked_pikachu.png"].tags


def test_sidecar_tags_file_is_indexed(library):
    (library / "sfx" / "vine-boom.tags").write_text("meme loud impact\n", encoding="utf-8")
    hit = {a.name: a for a in A.scan()}["vine-boom.mp3"]
    assert {"meme", "loud", "impact"} <= set(hit.tags)


def test_meta_json_tags_are_indexed(library):
    (library / "broll" / "meta.json").write_text(
        json.dumps({"keyboard-typing.mp4": {"tags": ["typing", "work"]}}), encoding="utf-8"
    )
    hit = {a.name: a for a in A.scan()}["keyboard-typing.mp4"]
    assert {"typing", "work"} <= set(hit.tags)


def test_corrupt_meta_json_is_ignored(library):
    (library / "broll" / "meta.json").write_text("{not json", encoding="utf-8")
    assert A.scan()  # no exception


def test_search_ranks_tag_hits_above_stem_hits(library):
    results = A.search("vine boom")
    assert results and results[0].name == "vine-boom.mp3"


def test_search_filters_by_kind(library):
    only_audio = A.search("sfx", kind="audio")
    assert only_audio and all(a.kind == "audio" for a in only_audio)
    assert A.search("sfx", kind="image") == []


def test_search_empty_query_returns_library_sorted(library):
    names = [a.name for a in A.search("", limit=99)]
    assert names == sorted(names)


def test_search_limit_is_respected(library):
    assert len(A.search("", limit=2)) == 2


def test_search_misses_return_empty(library):
    assert A.search("nonexistent-tag") == []


def test_missing_directory_is_an_empty_library(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_ASSET_DIR", str(tmp_path / "absent"))
    assert A.scan() == ()
    assert A.search("anything") == []


def test_pick_is_deterministic_per_seed(library):
    first = A.pick(["sfx"], seed=0)
    again = A.pick(["sfx"], seed=0)
    other = A.pick(["sfx"], seed=1)
    assert first is not None and first.name == again.name
    assert other is not None
    assert A.pick(["nothing-matches"]) is None


def test_index_caches_and_reuses(library, tmp_path):
    cache = Cache(tmp_path / "c")
    assets = A.load_index(cache=cache)
    assert assets
    # second call reads the JSON index instead of walking the tree
    original = A.scan
    A.scan = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("rescanned"))
    try:
        again = A.load_index(cache=cache)
    finally:
        A.scan = original
    assert [a.name for a in again] == [a.name for a in assets]


def test_index_rebuilds_when_library_changes(library, tmp_path):
    cache = Cache(tmp_path / "c")
    assert len(A.load_index(cache=cache)) == 4
    (library / "sfx" / "new-hit.mp3").write_bytes(b"y" * 64)
    assert len(A.load_index(cache=cache)) == 5


def test_corrupt_index_is_rebuilt(library, tmp_path):
    cache = Cache(tmp_path / "c")
    A.load_index(cache=cache)
    for path in cache.root.rglob("assets.json"):
        path.write_text("[]garbage", encoding="utf-8")
    assert len(A.load_index(cache=cache)) == 4


def test_remote_fetch_requires_both_opt_ins(library, monkeypatch):
    monkeypatch.delenv("REELFORGE_ASSET_FETCH", raising=False)
    with pytest.raises(A.AssetError, match="allow_remote"):
        A.fetch("https://example.com/x", runner=lambda u, d: d / "x.mp3")
    with pytest.raises(A.AssetError, match="REELFORGE_ASSET_FETCH"):
        A.fetch("https://example.com/x", allow_remote=True, runner=lambda u, d: d / "x.mp3")


def test_remote_fetch_with_runner_records_provenance(library, monkeypatch):
    monkeypatch.setenv("REELFORGE_ASSET_FETCH", "1")

    def runner(url, dest: Path) -> Path:
        out = dest / "x.mp3"
        out.write_bytes(b"z" * 32)
        return out

    got = A.fetch("https://example.com/x", allow_remote=True, runner=runner, tags=["boom"])
    assert got.is_file()
    prov = json.loads(got.with_suffix(".source.json").read_text(encoding="utf-8"))
    assert prov["url"] == "https://example.com/x"
    assert prov["tags"] == ["boom"]
    assert "boom" in got.with_suffix(".tags").read_text(encoding="utf-8")


def test_fetch_allowed_reports_reason(monkeypatch):
    monkeypatch.delenv("REELFORGE_ASSET_FETCH", raising=False)
    ok, reason = A.fetch_allowed()
    assert not ok and "REELFORGE_ASSET_FETCH" in reason


def test_describe_lists_assets(library):
    text = A.describe(A.scan())
    assert "vine-boom.mp3" in text
    assert A.describe(()) == "(no assets indexed)"
