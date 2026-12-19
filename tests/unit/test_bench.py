"""RF-10: reproducible benchmark suite — unit tests.

Fast, offline tests of the bench module's contracts: workload registry,
machine identity, deterministic stub backends, aggregation and the
machine-readable writers. Full end-to-end runs live in the integration
suite (tests/integration/test_bench_smoke.py).
"""
from __future__ import annotations

import csv
import json
import wave

import pytest

from reelforge import bench as bench_mod
from reelforge.bench import (
    WORKLOADS,
    BenchError,
    BenchLLM,
    BenchTranscriber,
    _numeric_metrics,
    _SilentTTS,
    aggregate,
    machine_report,
    write_results,
)


def test_workload_registry_has_all_nine_workloads():
    assert set(WORKLOADS) == {
        "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9",
    }
    for name, spec in WORKLOADS.items():
        assert spec["name"], f"{name} needs a human-readable name"
        assert spec["default_samples"] >= 1


def test_machine_report_has_every_required_field():
    report = machine_report()
    for key in ("build", "python", "os", "cpu_count", "ram_total_bytes",
                "ffmpeg", "ffprobe", "gpu", "scheduler_limits"):
        assert key in report, f"machine report missing {key}"


def test_transcriber_stub_covers_the_whole_source():
    tr = BenchTranscriber(10.0)
    transcript = tr.transcribe("some.wav")
    assert tr.calls == 1
    assert transcript.duration == 10.0
    assert transcript.words and transcript.words[-1].end <= 10.5


def test_llm_stub_without_target_uses_source_window():
    llm = BenchLLM(60.0)
    obj = json.loads(llm.complete("prompt"))
    assert len(obj["clips"]) == 2
    for clip in obj["clips"]:
        assert clip["end"] <= 59.0  # inside the source duration


def test_llm_stub_with_target_sums_to_exactly_the_target():
    llm = BenchLLM(60.0, target=20.0)
    obj = json.loads(llm.complete("prompt"))
    total = sum(c["end"] - c["start"] for c in obj["clips"])
    assert total == pytest.approx(20.0)


def test_llm_fail_first_raises_then_succeeds():
    from reelforge.pipeline import PipelineError

    llm = BenchLLM(60.0, fail_first=1)
    with pytest.raises(PipelineError):
        llm.complete("first")
    obj = json.loads(llm.complete("second"))
    assert obj["clips"]


def test_silent_tts_writes_the_expected_duration(tmp_path):
    tts = _SilentTTS()
    assert tts.available() is True
    # DEFAULT_CHARS_PER_SEC pacing: len(text)/rate seconds, floor 0.5s.
    from reelforge.engine import tts as tts_mod

    text = "x" * int(tts_mod.DEFAULT_CHARS_PER_SEC * 2)
    out = tts.synthesize(text, tmp_path / "voice.wav")
    with wave.open(str(out), "rb") as wf:
        seconds = wf.getnframes() / wf.getframerate()
    assert seconds == pytest.approx(2.0, abs=0.05)


def test_silent_tts_writes_a_tone_not_silence(tmp_path):
    """Silence measures -70 LUFS and fails the QA loudness gate; the stub
    must emit a tone the pipeline's loudnorm chain can pull into the -14 LUFS
    profile (RF-10 B3/B4)."""
    import array

    tts = _SilentTTS()
    out = tts.synthesize("hello world", tmp_path / "v.wav")
    with wave.open(str(out), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    samples = array.array("h", frames)
    assert max(abs(s) for s in samples) > 1000


def test_numeric_metrics_flattens_known_keys():
    rec = {
        "wall_s": 1.5,
        "stage_times": {"asr": 0.5, "render": 2.0},
        "cache": {"hits": 3, "misses": 1, "bytes": 1024},
        "llm_calls": 2,
        "ignored": {"not": "numeric"},
    }
    metrics = _numeric_metrics(rec)
    assert metrics["wall_s"] == 1.5
    assert metrics["stage_asr_s"] == 0.5
    assert metrics["cache_hits"] == 3.0
    assert metrics["llm_calls"] == 2.0
    assert "ignored" not in metrics


def test_aggregate_reports_median_range_and_count():
    recs = [{"wall_s": 1.0}, {"wall_s": 3.0}, {"wall_s": 2.0}]
    agg = aggregate(recs)
    assert agg["samples"] == 3
    wall = agg["metrics"]["wall_s"]
    assert wall["median"] == 2.0
    assert wall["min"] == 1.0
    assert wall["max"] == 3.0
    assert wall["n"] == 3


def test_write_results_produces_json_csv_and_markdown(tmp_path):
    results = {
        "schema_version": bench_mod.BENCH_SCHEMA_VERSION,
        "label": "unit",
        "live": False,
        "machine": {
            "os": "test", "cpu_count": 2, "ram_total_bytes": 1 << 30,
            "ffmpeg": "ffmpeg test", "gpu": "none", "build": {},
        },
        "workloads": {
            "B1": {
                "name": WORKLOADS["B1"]["name"],
                "samples": [{"sample": 1, "wall_s": 1.0, "notes": ["ok"]}],
                "aggregate": aggregate([{"wall_s": 1.0}]),
            },
        },
    }
    paths = write_results(tmp_path, results)
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["md"].exists()
    rows = list(csv.reader(paths["csv"].open(encoding="utf-8")))
    assert rows[0] == ["workload", "sample", "metric", "value"]
    assert rows[1][:4] == ["B1", "1", "wall_s", "1.0"]
    md = paths["md"].read_text(encoding="utf-8")
    assert "| B1 |" in md
    assert "ok" in md  # sample notes are surfaced in the report


def test_part_file_state_tracks_rewritten_parts(tmp_path):
    """B6 measures regenerated dependencies by watching render-part files —
    the instance hit/miss counters cannot see Cache.hit-served reuse."""
    from reelforge.engine.cache import Cache

    cache = Cache(tmp_path / "cache")
    d1 = cache.dir_for("render-part", {"clip": "a"})
    (d1 / "part.mp4").write_bytes(b"x" * 2048)
    d2 = cache.dir_for("render-part", {"clip": "b"})
    (d2 / "part.mp4").write_bytes(b"y" * 2048)
    before = bench_mod._part_file_state(cache)
    assert len(before) >= 2
    (d1 / "part.mp4").write_bytes(b"x" * 4096)  # size change guarantees a diff
    after = bench_mod._part_file_state(cache)
    changed = sum(1 for k, v in after.items() if before.get(k) != v)
    assert changed == 1


def test_write_results_report_includes_motion_and_resume_keys(tmp_path):
    """B6/B9 records carry no plain wall_s; their keys must still reach the
    report table instead of rendering as an empty row."""
    results = {
        "schema_version": bench_mod.BENCH_SCHEMA_VERSION,
        "label": "unit", "live": False,
        "machine": {"os": "t", "cpu_count": 2, "ram_total_bytes": 1 << 30,
                    "ffmpeg": "f", "gpu": "none", "build": {}},
        "workloads": {
            "B6": {"name": "B6",
                   "samples": [{"sample": 1, "wall_s_base": 2.0,
                                "wall_s_changed": 1.0,
                                "regenerated_dependencies": 1, "notes": []}],
                   "aggregate": aggregate([{"wall_s_base": 2.0,
                                            "wall_s_changed": 1.0,
                                            "regenerated_dependencies": 1}])},
            "B9": {"name": "B9",
                   "samples": [{"sample": 1, "wall_s_fail": 3.0,
                                "wall_s_resume": 1.5,
                                "recovery_wall_s_total": 4.5, "notes": []}],
                   "aggregate": aggregate([{"wall_s_fail": 3.0,
                                            "wall_s_resume": 1.5,
                                            "recovery_wall_s_total": 4.5}])},
        },
    }
    paths = write_results(tmp_path, results)
    md = paths["md"].read_text(encoding="utf-8")
    assert "wall_s_base" in md and "wall_s_changed" in md
    assert "wall_s_fail" in md and "wall_s_resume" in md


def test_unknown_workload_is_a_bench_error(tmp_path):
    with pytest.raises(BenchError):
        bench_mod.run_bench(["B99"], out_dir=tmp_path)


def test_cli_parser_exposes_bench():
    from reelforge.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["bench", "--workloads", "B1,B5", "--samples", "2",
         "--out", "results", "--label", "ci", "--live"]
    )
    assert args.func == "cmd_bench"
    assert args.workloads == "B1,B5"
    assert args.samples == 2
    assert args.live is True
