"""RF-10: end-to-end bench smoke — B5 cold+warm on a tiny fixture.

Runs the real pipeline against deterministic stub backends with an 18s
synthetic source (module globals shrunk via monkeypatch), then asserts the
warm rerun actually avoided the expensive calls and the machine-readable
outputs were written. No network, no user cache.
"""
from __future__ import annotations

import json

from reelforge import bench as bench_mod


def test_b5_cold_then_warm_runs_end_to_end(tmp_path, monkeypatch):
    # 18s source -> target = min(20, 18/3) = 6.0s, inside the short-form
    # envelope floor (min_total = max(5.0, target*0.75)).
    monkeypatch.setattr(bench_mod, "B1_SECONDS", 18.0)
    out_dir = tmp_path / "out"
    results = bench_mod.run_bench(
        ["B5"], samples=1, out_dir=out_dir, label="smoke"
    )

    block = results["workloads"]["B5"]
    assert block["aggregate"]["samples"] == 1
    rec = block["samples"][0]
    assert rec["status"] == "completed"
    assert rec["cold"]["status"] == "completed"
    assert rec["warm"]["status"] == "completed"

    # The warm rerun must be served from the render clip cache and must not
    # be slower than the cold run. (ASR/LLM stubs still run — injected stubs
    # bypass the ASR cache and LLM planning has no stage cache; the record
    # discloses this honestly.)
    avoided = rec["calls_avoided"]
    assert avoided["wall_s_saved"] is not None and avoided["wall_s_saved"] > 0

    # The warm rerun must be strictly faster (render parts served from cache).
    assert rec["warm_wall_s"] < rec["cold_wall_s"]

    # Output identity is probed with ffprobe.
    assert rec["output"]["exists"] is True
    assert rec["output"]["has_audio"] is True

    # Machine-readable outputs.
    assert (out_dir / "results.json").is_file()
    assert (out_dir / "results.csv").is_file()
    assert (out_dir / "REPORT.md").is_file()
    on_disk = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == bench_mod.BENCH_SCHEMA_VERSION
    assert on_disk["machine"]["cpu_count"] >= 1
