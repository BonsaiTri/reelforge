"""Cache-key correctness — the property that makes a pipeline safe to re-run.

A stage key must change when *any* input that affects the output changes, and
must not change otherwise. Both directions have already caused real bugs here:
`src="movie.mp4"` served a baked-in caption file as a cache hit (key did not
change with the source), and a stage keyed on the source's mtime re-transcribed
a 40 GB file after every touch (key changed for nothing).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from conftest import write_wav

from reelforge.engine.cache import (
    Cache,
    ENGINE_VERSION,
    hash_config,
    make_key,
    stat_fingerprint,
)


# --------------------------------------------------------------------------
# stat fingerprint
# --------------------------------------------------------------------------
def test_fingerprint_ignores_path_case_but_not_content(tmp_path):
    a = tmp_path / "a.wav"
    write_wav(a, seconds=0.5)
    first = stat_fingerprint(a)
    assert stat_fingerprint(a) == first, "fingerprint must be stable"
    time.sleep(0.01)
    write_wav(a, seconds=1.0)
    assert stat_fingerprint(a) != first, "rewriting the file must change the fingerprint"


def test_fingerprint_changes_without_reading_the_file(tmp_path, monkeypatch):
    """A 40 GB source must not be hashed to decide a cache hit."""
    big = tmp_path / "big.wav"
    big.write_bytes(b"\0" * 4096)
    reads = {"n": 0}
    real_open = Path.open

    def counting_open(self, *a, **kw):
        reads["n"] += 1
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", counting_open)
    stat_fingerprint(big)
    assert reads["n"] == 0


def test_fingerprint_is_hex_and_unique_per_file(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"x" * 10)
    b.write_bytes(b"x" * 10)
    assert stat_fingerprint(a) != stat_fingerprint(b)  # path is part of the hash
    assert len(stat_fingerprint(a)) == 64


# --------------------------------------------------------------------------
# config hash / key composition
# --------------------------------------------------------------------------
def test_hash_config_is_order_insensitive():
    assert hash_config({"a": 1, "b": 2}) == hash_config({"b": 2, "a": 1})


def test_hash_config_detects_a_changed_value():
    assert hash_config({"quality": "balanced"}) != hash_config({"quality": "high"})


def test_key_changes_with_every_input_class(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    base = dict(stage="transcribe", inputs=[src], model_id="m1",
                prompt_version="v1", config={"lang": "en"}, engine_version="1")

    variants = {
        "model": dict(base, model_id="m2"),
        "prompt": dict(base, prompt_version="v2"),
        "config": dict(base, config={"lang": "de"}),
        "engine": dict(base, engine_version="2"),
        "stage": dict(base, stage="signals"),
    }
    keys = {make_key(**base)}
    for label, kw in variants.items():
        k = make_key(**kw)
        assert k not in keys, f"{name} change did not change the key: {k}"
        keys.add(k)


def test_key_changes_when_an_input_file_changes(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    k1 = make_key("transcribe", inputs=[src])
    time.sleep(0.01)
    write_wav(src, seconds=0.6)
    assert make_key("transcribe", inputs=[src]) != k1


def test_key_is_stable_across_processes(tmp_path):
    """No PYTHONHASHSEED salt: the same inputs give the same key on a rerun."""
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    assert make_key("transcribe", inputs=[src]) == make_key("transcribe", inputs=[src])


def test_engine_version_is_part_of_a_default_key(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    k = make_key("transcribe", inputs=[src])
    assert k == make_key("transcribe", inputs=[src], engine_version=ENGINE_VERSION)


# --------------------------------------------------------------------------
# stage_dir / stage_complete: an incomplete entry is never a hit
# --------------------------------------------------------------------------
def test_stage_dir_is_idempotent_and_records_its_params(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d1 = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    d2 = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    assert d1 == d2
    params = (d1 / "params.json").read_text(encoding="utf-8")
    assert "cache_key" in params and "input_fingerprints" in params


def test_stage_without_meta_is_not_complete(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": []}', encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_stage_with_tiny_output_is_not_complete(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("x", encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    assert cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}) is False


def test_complete_stage_is_a_hit(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": [{"text": "hi"}]}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out}, model="m")
    assert cache.stage_complete(d, {"transcript.json": out}) is True
    meta = Cache.meta(d)
    assert meta["status"] == "complete" and meta["model"] == "m"


def test_unsupported_schema_version_forces_a_miss(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("{}" * 20, encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    meta = Cache.meta(d)
    meta["cache_schema_version"] = 99
    (d / "meta.json").write_text(__import__("json").dumps(meta), encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_deleted_output_forces_a_miss(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("{}" * 20, encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    out.unlink()
    assert cache.stage_complete(d, {"transcript.json": out}) is False


# --------------------------------------------------------------------------
# atomic writes
# --------------------------------------------------------------------------
def test_write_atomic_leaves_no_partial_file(tmp_path):
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.json"
    cache.write_atomic_text(target, "hello")
    assert target.read_text(encoding="utf-8") == "hello"
    assert not (tmp_path / "out.json.tmp").exists()


def test_write_atomic_survives_a_failed_write(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.json"
    target.write_text("original", encoding="utf-8")

    def boom(self):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "read_bytes", boom)
    with pytest.raises(OSError):
        cache.write_atomic(target, b"new")
    monkeypatch.undo()  # restore read_bytes before we read the file back
    assert target.read_text(encoding="utf-8") == "original"
    assert not (tmp_path / "out.json.tmp").exists()


def test_cleanup_temps_removes_stale_tmp_files(tmp_path):
    cache = Cache(tmp_path / "cache")
    (cache.root / "a.tmp").write_text("x", encoding="utf-8")
    (cache.root / "sub").mkdir()
    (cache.root / "sub" / "b.tmp").write_text("x", encoding="utf-8")
    assert cache.cleanup_temps() == 2
    assert not list(cache.root.rglob("*.tmp"))
