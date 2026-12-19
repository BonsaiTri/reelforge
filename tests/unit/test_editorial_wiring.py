"""RF-15 wiring tests: config policy, pipeline review/repair hooks, CLI review.

The editorial layer must never become a second hard gate: these tests pin
the policy defaults, the manifest bookkeeping, and the bounded-repair
replacement rules (validate-then-replace with a .prev backup).
"""
from __future__ import annotations

import json
from pathlib import Path

from reelforge import config, pipeline
from reelforge.edl import Clip, Edl
from reelforge.engine import editorial as ed_mod
from reelforge.engine import qa as qa_mod
from reelforge.engine.captions import Cue, Style, Word
from reelforge.engine.interfaces import Transcript


def _edl(durations: tuple[float, ...], texts=()) -> Edl:
    clips = []
    t = 0.0
    for i, d in enumerate(durations):
        text = texts[i] if i < len(texts) else f"clip {i + 1}"
        clips.append(Clip(start=t, end=t + d, why="hook" if i == 0 else "highlight",
                          text=text))
        t += d
    return Edl(source={"duration": t}, clips=tuple(clips), mode="short",
               hook="opening", title="wiring")


def _job(tmp_path: Path) -> pipeline.Job:
    jdir = tmp_path / "job-ed"
    jdir.mkdir(parents=True, exist_ok=True)
    return pipeline.Job(job_dir=jdir, mode="short", source="in.mp4",
                        output=str(tmp_path / "out.mp4"), preset="gaming-hud",
                        dry_run=False)


def _manifest(job: pipeline.Job) -> dict:
    return json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))


class _BrokenLLM:
    def complete_json(self, messages, *, validate=None, **kw):
        raise RuntimeError("endpoint gone")


# --- config policy ----------------------------------------------------------
def test_editorial_policy_defaults(tmp_path, monkeypatch):
    for var in ("REELFORGE_EDITORIAL_REVIEW", "REELFORGE_REPAIR",
                "REELFORGE_REPAIR_ATTEMPTS", "REELFORGE_REPAIR_BUDGET_S"):
        monkeypatch.delenv(var, raising=False)
    s = config.FeatureSettings.from_env()
    assert s.editorial_review is True      # advisory review on by default
    assert s.repair_enabled is False       # repair is opt-in
    assert s.repair_attempts == 1
    assert s.repair_budget_s == 300.0


def test_editorial_policy_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_EDITORIAL_REVIEW", "0")
    monkeypatch.setenv("REELFORGE_REPAIR", "1")
    monkeypatch.setenv("REELFORGE_REPAIR_ATTEMPTS", "2")
    monkeypatch.setenv("REELFORGE_REPAIR_BUDGET_S", "60")
    s = config.FeatureSettings.from_env()
    assert s.editorial_review is False
    assert s.repair_enabled is True
    assert s.repair_attempts == 2
    assert s.repair_budget_s == 60.0


# --- pipeline review hook ---------------------------------------------------
def test_editorial_review_records_manifest(tmp_path, monkeypatch):
    job = _job(tmp_path)
    edl = _edl((4.0, 4.0))
    report = ed_mod.run_editorial_review(edl, qa_result=None, llm=None)
    path = report.save(job.job_dir / "editorial_report.json")
    job.detail("editorial", report.as_dict())
    job.save()
    assert path.is_file()
    data = _manifest(job)["details"]["editorial"]
    assert data["verdict"] in (ed_mod.VERDICT_PARTIAL, ed_mod.VERDICT_CLEAR,
                               ed_mod.VERDICT_REVIEW)


def test_editorial_review_unavailable_never_raises(tmp_path, monkeypatch):
    job = _job(tmp_path)
    edl = _edl((4.0, 4.0))

    # The review layer degrades the model dimension to 'missing' evidence
    # rather than raising when the LLM call fails.
    report = ed_mod.run_editorial_review(edl, qa_result=None, llm=_BrokenLLM())
    assert any(f.code.startswith("ED-MDL") for f in report.findings)

    # Direct wrapper check: monkeypatch the review fn to explode; the
    # pipeline records 'unavailable' and returns None (never raises).
    def _boom(*a, **kw):
        raise RuntimeError("layer failure")

    monkeypatch.setattr(ed_mod, "run_editorial_review", _boom)
    result = pipeline._editorial_review(edl, job, cues=None, script_text=None,
                                        speech=None, qa_result=None,
                                        transcript=None, llm=None,
                                        log=lambda msg: None)
    assert result is None
    data = _manifest(job)["details"]["editorial"]
    assert data["status"] == "unavailable"
    assert "layer failure" in data["reason"]


# --- pipeline repair hook ---------------------------------------------------
def _repair_fixture(tmp_path, monkeypatch, qa_ok: bool):
    """Shared setup: a caption finding outside the timeline + stub render/QA."""
    job = _job(tmp_path)
    edl = _edl((5.0, 5.0))
    late = ed_mod.detect_captions(
        [Cue(words=(Word("late", 9.5, 11.0),), start=9.5, end=11.0)],
        duration=10.0)
    assert any(f.code == "ED-CAP-001" for f in late)

    out = tmp_path / "out.mp4"
    out.write_bytes(b"original")

    rendered: list[Path] = []

    def _fake_render(source, edl, out_path, cache, **kw):
        out_path.write_bytes(b"candidate")
        rendered.append(out_path)
        return {}

    monkeypatch.setattr(pipeline, "_render", _fake_render)

    class _FakeQA:
        def __init__(self, ok):
            self.ok = ok

        def lines(self):
            return []

        def summary(self):
            return "ok" if self.ok else "no-ship"

    calls = {"n": 0}

    def _fake_run_qa(candidate, *, edl=None, narration_end=None, report_path=None):
        calls["n"] += 1
        return _FakeQA(qa_ok)

    monkeypatch.setattr(qa_mod, "run_qa", _fake_run_qa)

    transcript = Transcript(
        language="en", duration=10.0,
        words=(Word("hello", 0.5, 1.0), Word("world", 1.0, 1.5)),
        segments=(), path=tmp_path / "t.json",
    )
    cache = pipeline.Cache(tmp_path / "cache")
    return job, edl, late, out, transcript, cache, rendered, calls


def test_editorial_repair_validated_replacement(tmp_path, monkeypatch):
    job, edl, late, out, transcript, cache, rendered, calls = _repair_fixture(
        tmp_path, monkeypatch, qa_ok=True)
    settings = config.FeatureSettings.from_env()
    pipeline._editorial_repair(
        ed_mod.EditorialReport(findings=late), edl, job,
        out=out, source=tmp_path / "in.mp4", transcript=transcript, cache=cache,
        style=Style(), out_w=1080, out_h=1920, aspect="9:16", crf=20,
        tracks=[], overlay_graph=None, tts_tracks=None, vo_mode="duck",
        encoder=None, vf_for_clip=None,
        cancel=pipeline.CancelController(), narration_end=None,
        settings=settings, log=lambda msg: None,
    )
    outcome = _manifest(job)["details"]["editorial_repair"]
    assert outcome["applied"] == ["ED-CAP-001"]
    assert calls["n"] >= 1
    assert out.read_bytes() == b"candidate"
    prev = out.with_name(out.stem + ".prev" + out.suffix)
    assert prev.is_file() and prev.read_bytes() == b"original"
    assert _manifest(job)["artifacts"]["editorial_repair"].endswith("out.mp4")


def test_editorial_repair_failed_validation_keeps_original(tmp_path, monkeypatch):
    job, edl, late, out, transcript, cache, rendered, calls = _repair_fixture(
        tmp_path, monkeypatch, qa_ok=False)
    settings = config.FeatureSettings.from_env()
    pipeline._editorial_repair(
        ed_mod.EditorialReport(findings=late), edl, job,
        out=out, source=tmp_path / "in.mp4", transcript=transcript, cache=cache,
        style=Style(), out_w=1080, out_h=1920, aspect="9:16", crf=20,
        tracks=[], overlay_graph=None, tts_tracks=None, vo_mode="duck",
        encoder=None, vf_for_clip=None,
        cancel=pipeline.CancelController(), narration_end=None,
        settings=settings, log=lambda msg: None,
    )
    outcome = _manifest(job)["details"]["editorial_repair"]
    assert outcome["applied"] == []
    assert out.read_bytes() == b"original"
    prev = out.with_name(out.stem + ".prev" + out.suffix)
    assert not prev.exists()


def test_editorial_repair_no_specs(tmp_path, monkeypatch):
    job = _job(tmp_path)
    edl = _edl((4.0, 4.0))
    report = ed_mod.EditorialReport(findings=[])
    pipeline._editorial_repair(
        report, edl, job, out=tmp_path / "out.mp4", source=tmp_path / "in.mp4",
        transcript=None, cache=pipeline.Cache(tmp_path / "cache"),
        style=Style(), out_w=1080, out_h=1920, aspect="9:16", crf=20,
        tracks=[], overlay_graph=None, tts_tracks=None, vo_mode="duck",
        encoder=None, vf_for_clip=None,
        cancel=pipeline.CancelController(), narration_end=None,
        settings=config.FeatureSettings.from_env(), log=lambda msg: None,
    )
    assert _manifest(job)["details"]["editorial_repair"]["status"] == "no_specs"
