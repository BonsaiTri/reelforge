"""One-command pipeline: probe -> transcribe -> analysis -> plan -> EDL -> render.

Entry points (import-safe: importing this module never loads ASR/LLM models):
    run_short(media, out, ...)            -> (Edl, Job)
    run_longform(media, out, ...)         -> (Edl, Job)
    render_from_edl(edl_path, out, ...)   -> Path
    run(media, out, mode=...)             -> dispatch

Each run owns a job dir (work/jobs/job-NNN/) with an atomically-updated
manifest.json (PLAN §10). Stages are cached via the engine cache, so a
re-run resumes from the first stage that is not already complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from . import caption_timing, jobs
from . import duration as dur_mod
from . import edl as edl_mod
from . import format as fmt_mod
from . import logging as logging_mod
from .build_info import get_build_info
from .config import FeatureSettings, default_work_dir
from .delivery import delivery as _delivery
from .edl import Edl
from .engine import candidates as cand_mod
from .engine import captions as cap
from .engine import director, motion
from .engine import editorial as ed_mod
from .engine import encoders as enc_mod
from .engine import ffmpeg as ff_mod
from .engine import media as media_mod
from .engine import proxy as proxy_mod
from .engine import qa as qa_mod
from .engine import render as render_mod
from .engine import scenes as scenes_mod
from .engine import scheduler as sched_mod
from .engine import signals as sig_mod
from .engine import stages as stages_mod
from .engine import transcribe as stt
from .engine import trim as trim_mod
from .engine import tts as tts_mod
from .engine.cache import Cache
from .engine.llm import LLM
from .engine.media import Media
from .logging import get_logger

PIPELINE_VERSION = "1"


class PipelineError(Exception):
    """Fatal pipeline failure (bad input, stage failure, missing file)."""


class Cancelled(PipelineError):
    """User cancelled (Ctrl+C / SIGTERM). Job is marked interrupted."""


def _permit(name: str, cancel: CancelController | None = None):
    """RF-09: acquire one resource-lane permit, mapping scheduler outcomes
    onto the pipeline's exception vocabulary: cancellation while queued stays
    a :class:`Cancelled`, and exhaustion/deferral (queue full, memory
    ceiling) becomes a :class:`PipelineError` carrying the scheduler's reason.
    The permit releases on every terminal path via the context manager.
    """
    try:
        return sched_mod.get_scheduler().acquire(
            name, cancel=cancel.event if cancel is not None else None
        )
    except sched_mod.SchedulerCancelled as exc:
        raise Cancelled() from exc
    except sched_mod.SchedulerError as exc:
        raise PipelineError(f"resource deferred ({name}): {exc}") from exc


def _protect_job_cache(func):
    @wraps(func)
    def run_with_cache(*args, **kwargs):
        # Protect hits through their last use by FFmpeg/Chromium, not just
        # during lookup. Explicit work_dir may also contain Motion's cache.
        from contextlib import ExitStack

        default = Cache.default()
        work = kwargs.get("work_dir")
        caches = {default.root: default}
        if work is not None:
            local = Cache(work)
            caches[local.root] = local
        with ExitStack() as stack:
            for root in sorted(caches):
                stack.enter_context(caches[root].activity())
            return func(*args, **kwargs)

    return run_with_cache


def _apply_scheduler_policy(settings: FeatureSettings) -> None:
    """RF-09: apply owner-configured lane limits to the process-wide scheduler.

    Called once per pipeline entry point. Owner overrides come from the
    settings file / env (``REELFORGE_SCHED_*``); classes left unset keep the
    engine defaults in ``scheduler.DEFAULT_LIMITS``.
    """
    ceiling_mb = int(settings.sched_memory_ceiling_mb or 0)
    sched_mod.configure_scheduler(
        limits=settings.scheduler_limits(),
        queue_limit=int(settings.sched_queue_limit),
        memory_ceiling_bytes=ceiling_mb * (1 << 20) if ceiling_mb else 0,
    )


def _job_llm(settings: FeatureSettings, llm_url: str | None) -> LLM:
    """Build the job LLM client from settings (RF-17 consolidation).

    Both the short-form and long-form orchestration built the identical
    client here; an explicit ``llm_url`` isolates the job from the secondary
    endpoint (RF-11 override isolation). Kept as one helper so routing
    policy changes land once.
    """
    return LLM(
        llm_url=llm_url or getattr(settings, "llm_url", None),
        stream=getattr(settings, "llm_stream", False),
        llm_secondary_url=(
            getattr(settings, "llm_secondary_url", None) if not llm_url else None
        ),
    )


def _network_mode() -> str:
    """RF-19: record the effective network mode on the job manifest.

    No network call — mode resolution reads settings and environment only.
    """
    from .engine import network as _net

    return _net.current_mode().value


class _BridgedEvent(threading.Event):
    """An Event that also reports an external cancel source (web jobs).

    The render layer polls ``cancel_event.is_set()`` inside the FFmpeg loop;
    web jobs signal cancel through their own event, so the controller's
    event forwards both its own signal-set state and the external source.
    """

    def __init__(self, external: threading.Event | None = None) -> None:
        super().__init__()
        self._external = external

    def is_set(self) -> bool:
        if super().is_set():
            return True
        return self._external is not None and self._external.is_set()


class CancelController:
    """Catches SIGINT/SIGTERM once; raises Cancelled on the next check().

    The pipeline checks between stages and inside the render progress
    callback, so a Ctrl+C finishes the current step and stops cleanly.
    A second signal restores the default handler and raises
    KeyboardInterrupt immediately (force kill).
    """

    def __init__(self, external: threading.Event | None = None) -> None:
        self.cancelled = False
        self._external = external
        self._event = _BridgedEvent(external)
        self._installed = False

    @property
    def event(self) -> threading.Event:
        """Cancel event handed to the render/FFmpeg layer (RF-06)."""
        return self._event

    @property
    def externally_cancelled(self) -> bool:
        """True when the stop came from an external source (web job), not a
        terminal signal — the manifest records ``cancelled`` vs ``interrupted``."""
        return self._external is not None and self._external.is_set()

    def check(self) -> None:
        if self.cancelled or self._event.is_set():
            raise Cancelled()

    def _handler(self, signum, frame):  # noqa: ARG002
        if self.cancelled:
            for s in (signal.SIGINT, signal.SIGTERM):
                try:
                    signal.signal(s, signal.default_int_handler if s == signal.SIGINT else signal.SIG_DFL)
                except (OSError, ValueError):
                    pass
            raise KeyboardInterrupt
        self.cancelled = True
        self._event.set()
        print(
            "\ninterrupt received — finishing current step, then stopping "
            "(Ctrl+C again to force)",
            file=sys.stderr,
        )

    def __enter__(self) -> CancelController:
        try:
            signal.signal(signal.SIGINT, self._handler)
            self._installed = True
            try:
                signal.signal(signal.SIGTERM, self._handler)
            except (OSError, ValueError):
                pass  # non-main thread or unsupported platform
        except (OSError, ValueError):
            pass
        return self

    def __exit__(self, *exc) -> None:
        if self._installed:
            for s in (signal.SIGINT, signal.SIGTERM):
                try:
                    signal.signal(s, signal.default_int_handler if s == signal.SIGINT else signal.SIG_DFL)
                except (OSError, ValueError):
                    pass
        self._installed = False


def _iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, obj: dict) -> None:
    """Write JSON atomically: temp file in the same dir, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Job:
    """Run record with an atomically-updated manifest (PLAN §10).

    The manifest is a run record, NOT a cache: completed stage data still
    lives in the engine cache, keyed by input fingerprint.
    """

    job_dir: Path
    mode: str
    source: str
    output: str
    preset: str
    dry_run: bool
    status: str = jobs.STATUS_QUEUED
    completed_stages: list[str] = field(default_factory=list)
    edl: str | None = None
    error: str | None = None
    created: str = ""
    updated: str = ""
    #: per-stage reporting (backend, model, alignment, clean, diarization, …)
    details: dict = field(default_factory=dict)
    # --- RF-06 additive manifest fields (schema v2) -------------------------
    attempts: int = 1
    resumed_from: str | None = None
    finished: str = ""
    qa_disposition: str | None = None
    error_id: str | None = None
    error_stage: str | None = None
    input: dict | None = None
    settings_fingerprint: str | None = None
    artifacts: dict = field(default_factory=dict)
    #: Per-stage wall-clock seconds (additive manifest field; RF-10 benchmarks
    #: and general observability — every stage_done records its own duration).
    stage_times: dict = field(default_factory=dict)
    #: Bounded sanitized LLM attempt records (additive manifest field; RF-11).
    #: Most recent 20 entries: provider id, origin, task, outcome, timing.
    llm_attempts: list = field(default_factory=list)
    _t0: float = field(default_factory=time.monotonic, init=False, repr=False, compare=False)
    _stage_prev: float | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def manifest_path(self) -> Path:
        return self.job_dir / "manifest.json"

    @property
    def session(self) -> str | None:
        """Web session id for the <work>/<session-12hex>/jobs/job-NNN layout."""
        if self.job_dir.parent.name == "jobs":
            sess = self.job_dir.parent.parent
            if jobs._SESSION_RE.fullmatch(sess.name):
                return sess.name
        return None

    def _state(self) -> dict:
        return {
            "schema_version": jobs.MANIFEST_SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "job_id": self.job_dir.name,
            "session": self.session,
            "mode": self.mode,
            "network_mode": _network_mode(),
            "status": self.status,
            "source": self.source,
            "output": self.output,
            "preset": self.preset,
            "edl": self.edl,
            "dry_run": self.dry_run,
            "attempts": self.attempts,
            "resumed_from": self.resumed_from,
            "finished": self.finished,
            "qa_disposition": self.qa_disposition,
            "error_id": self.error_id,
            "error_stage": self.error_stage,
            "input": self.input,
            "settings_fingerprint": self.settings_fingerprint,
            "artifacts": dict(self.artifacts),
            "completed_stages": list(self.completed_stages),
            "stage_times": dict(self.stage_times),
            "llm_attempts": list(self.llm_attempts),
            "details": dict(self.details),
            "error": self.error,
            "created": self.created,
            "updated": self.updated,
            "build": get_build_info(),
        }

    def save(self) -> None:
        self.updated = _iso()
        _write_json_atomic(self.manifest_path, self._state())

    def stage_done(self, stage: str) -> None:
        if stage not in self.completed_stages:
            self.completed_stages.append(stage)
        now = time.monotonic()
        self.stage_times[stage] = round(now - (self._stage_prev or self._t0), 3)
        self._stage_prev = now
        self.save()
        # Every completed stage is announced, not just written to the
        # manifest: this is the only signal that distinguishes "transcribe"
        # from "render" inside a pipeline whose log lines are all tagged
        # [run]. The web layer maps it to a progress fraction.
        logging_mod.emit_stage(stage)

    def detail(self, key: str, value) -> None:
        """Record what a stage actually did (never a bare 'ok')."""
        self.details[key] = value
        self.save()

    def record_llm_attempt(self, record: dict) -> None:
        """RF-11: bounded sink for sanitized provider attempt records."""
        self.llm_attempts.append(record)
        if len(self.llm_attempts) > 20:
            del self.llm_attempts[:-20]
        self.save()

    def begin(self) -> None:
        """queued -> running: the job was accepted, work is starting (RF-06)."""
        jobs.validate_transition(self.status, jobs.STATUS_RUNNING)
        self.status = jobs.STATUS_RUNNING
        self.save()

    def fail(self, exc: Exception) -> None:
        if self.status == jobs.STATUS_RUNNING:
            self.status = jobs.STATUS_FAILED
            self.error_id = jobs.error_id_for(exc)
            self.error_stage = self.completed_stages[-1] if self.completed_stages else None
        self.error = f"{type(exc).__name__}: {exc}"
        self.save()

    def interrupt(self) -> None:
        if self.status == jobs.STATUS_RUNNING:
            self.status = jobs.STATUS_INTERRUPTED
            self.error_id = self.error_id or "interrupted"
        self.save()

    def cancel(self) -> None:
        """User-initiated stop (web Stop button / external event) -> cancelled."""
        if self.status in (jobs.STATUS_QUEUED, jobs.STATUS_RUNNING):
            self.status = jobs.STATUS_CANCELLED
            self.error_id = self.error_id or "cancelled"
            self.error = self.error or "Cancelled: stop requested"
        self.save()

    def record_artifacts(self) -> None:
        """Fingerprint the outputs this job produced (RF-06)."""
        for key, path_str in (("output", self.output), ("edl", self.edl)):
            if not path_str:
                continue
            p = Path(path_str)
            try:
                st = p.stat()
            except OSError:
                continue
            self.artifacts[key] = {"path": str(p), "bytes": st.st_size,
                                   "mtime_ns": st.st_mtime_ns}

    def complete(self) -> None:
        jobs.validate_transition(self.status, jobs.STATUS_COMPLETED)
        self.status = jobs.STATUS_COMPLETED
        self.finished = _iso()
        self.record_artifacts()
        self.save()


def _next_job_dir(work: Path) -> Path:
    jobs = work / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    n = 1
    while (jobs / f"job-{n:03d}").exists():
        n += 1
    d = jobs / f"job-{n:03d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _resolve_media(src: Media | str | Path) -> Media:
    if isinstance(src, Media):
        return src
    m = media_mod.load(Path(src).expanduser())
    if m is None:
        raise PipelineError(f"input not found: {src}")
    return m


def _backend_for(transcriber, model: str | None, backend_name: str | None = None, cancel=None):
    """Injected backend wins; otherwise build one from the model name.

    Forward the CLI or GUI backend selection independently of the model size.
    """
    if transcriber is not None:
        return transcriber
    backend = stt.make_backend_for_quality(model, backend_name=backend_name)
    if cancel is not None and getattr(backend, 'name', '') == 'parakeet':
        from .engine.parakeet import Parakeet

        if isinstance(backend, Parakeet):
            backend.check = cancel.check
    return backend


def _transcribe(
    media: Media,
    cache: Cache,
    *,
    backend,
    model: str | None = None,
    language: str | None = None,
    settings=None,
    backend_name: str | None = None,
    quality: str | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
    log,
):
    """Normalize -> clean -> transcribe -> align -> diarize, with a VRAM purge.

    `purge_vram()` releases unused GPU memory before the first planner call.
    """
    t0 = time.monotonic()
    # RF-09: the ASR lane is the model-heavy critical section — bounded to one
    # concurrent transcribe so two jobs never over-commit VRAM/RAM together.
    with _permit("asr"):
        prepared = stages_mod.prepare(
            media,
            cache,
            settings=settings,
            transcriber=backend,
            model=model,
            language=language,
            backend_name=backend_name,
            quality=quality,
            clean_audio=clean_audio,
            diarize=diarize,
            log=log,
        )
    tr = prepared.transcript
    stt.purge_vram(log=log)
    log(
        f"transcribe {len(tr.words)} words ({tr.language}) "
        f"{getattr(backend, 'model_id', '') or model or 'auto'} {time.monotonic() - t0:.1f}s"
    )
    return tr, prepared


def _build_tracks(
    cache: Cache,
    edl: Edl,
    style,
    out_w: int,
    out_h: int,
    *,
    transcript,
    title: str = "",
):
    """Layout captions (+ chapters for longform) into the EDL cache dir."""
    # The transcript is an input: the key used to be EDL + style + resolution
    # only, so re-transcribing (new ASR model, fixed audio) served the *old*
    # caption file for an unchanged cut.
    wd = cache.dir_for(
        "edl-subtitles",
        {
            "edl": edl.to_json(),
            "style": style.__dict__,
            "res": (out_w, out_h),
            "words": [
                [w.text, round(w.start, 3), round(w.end, 3)] for w in transcript.words
            ],
        },
    )
    cues = cap.build_cues(transcript.words, style, (out_w, out_h))
    placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
    ass = wd / "captions.ass"
    ass.write_text(cap.to_ass(placed, style, play_res=(out_w, out_h), title=title), encoding="utf-8")
    tracks = [ass]
    if edl.sections:
        chap = wd / "chapters.ass"
        chap.write_text(cap.to_titles_ass(edl.sections, play_res=(out_w, out_h)), encoding="utf-8")
        tracks.append(chap)
    return tracks


def _render(
    source: Path,
    edl: Edl,
    out: Path,
    cache: Cache,
    *,
    aspect: str,
    tracks,
    crf: int,
    preview: bool,
    log,
    cancel: CancelController,
    vf_for_clip=None,
    overlay_graph: str | None = None,
    overlay_inputs=None,
    overlay_key: str = "",
    tts_tracks=None,
    vo_mode: str = "duck",
    encoder=None,
) -> dict:
    log(f"render {len(edl.clips)} clip(s) -> {out.name}{' (preview)' if preview else ''}")
    t0 = time.monotonic()

    def progress(done: int, total: int, cached: bool) -> None:
        # Progress ticks are per-clip chatter: one line, rewritten in place.
        # `log()` is the stage logger (auto-detects tty), so no print kwargs.
        log(f"  clip {done}/{total} ({'cached' if cached else 'cut'})")
        cancel.check()

    try:
        # RF-09: encode-bound critical section; cooperative cancel while queued.
        with _permit("encoder", cancel):
            stats = render_mod.render_edl(
                source=source,
                edl=edl,
                out=out,
                cache=cache,
                aspect=aspect,
                crf=crf,
                ass=tracks or None,
                preview=preview,
                progress=progress,
                vf_for_clip=vf_for_clip,
                overlay_graph=overlay_graph,
                overlay_inputs=overlay_inputs,
                overlay_key=overlay_key,
                tts_tracks=tts_tracks,
                vo_mode=vo_mode,
                encoder=encoder,
                cancel_event=cancel.event,
            )
    except ff_mod.FFCancelled as exc:
        # A mid-render stop is a cancellation, not a render failure (RF-06).
        raise Cancelled() from exc
    sched_mod.get_scheduler().record_stage("render", time.monotonic() - t0)
    log(f"render {time.monotonic() - t0:.1f}s -> {out.name} {stats.get('size', [])}")
    return stats


def _default_edl_path(out: Path) -> Path:
    """EDL sits next to the output, named after it (PLAN §4 layout)."""
    return out.with_name(f"{out.stem}.edl.json")


def _qa_gate(out: Path, edl, job: Job, log, *, loudness_required: bool = True,
             samples: int = 0, accent=None, policy=None,
             narration_end: float | None = None, cues=None,
             expected_fps: float | None = None) -> qa_mod.QaResult:
    """Run the automated QA gate (engine.qa); raise when the verdict is no-ship.

    Parity with hyper-video's stage-5 gate: the job is only marked complete
    when the rendered file ships. A no-ship verdict raises PipelineError, so
    run_* marks the job failed while the output file and qa_report.json stay
    on disk for review. `narration_end` (final-timeline end of the last
    voice-over track, seconds) lets the gate FAIL a render that truncates
    narration (spec RF-05). RF-16: a missing/zero-byte output is recorded as
    artifact_state 'missing' before anything else; the gate records
    'rendered_unapproved' during QA and 'approved' only on a ship verdict.
    """
    # RF-16: partial/stale outputs never receive a QA verdict — fail before
    # measuring, so a truncated file cannot silently ship.
    try:
        size = out.stat().st_size
    except OSError:
        size = -1
    if size <= 0:
        job.detail("artifact_state", {
            "state": "missing",
            "reason": "output file absent or zero-byte — QA not applicable",
        })
        job.save()
        raise PipelineError(f"QA gate: output {out} is missing or empty — nothing to approve")
    result = qa_mod.run_qa(
        out,
        edl=edl,
        loudness_required=loudness_required,
        narration_end=narration_end,
        samples=samples,
        accent=accent,
        policy=policy,
        report_path=job.job_dir / "qa_report.json",
        log=log,
        cues=cues,
        expected_fps=expected_fps,
        artifact_state="rendered_unapproved",
    )
    if result.ok and out != Path(job.output):
        # The candidate will be renamed on approval; do not persist a dangling staging path.
        result.video = str(job.output)
        _write_json_atomic(job.job_dir / 'qa_report.json', result.as_dict())
    job.stage_done("qa")
    job.detail("qa", result.as_dict())
    if not result.ok:
        # Disposition is recorded BEFORE the raise so the manifest always
        # tells a reviewer (and the web layer) the artifact is a draft (RF-06).
        job.qa_disposition = jobs.QA_NO_SHIP
        job.detail("artifact_state", {
            "state": "rendered_unapproved",
            "reason": "; ".join(f"{c.name}: {c.detail}" for c in result.fails)
                        or "required checks unverified",
        })
        job.save()
        raise PipelineError(
            "QA gate failed: "
            + "; ".join(f"{c.name}: {c.detail}" for c in result.fails)
            + f" — {out} is not cleared to ship (report: {job.job_dir / 'qa_report.json'})"
        )
    job.qa_disposition = jobs.QA_SHIP
    job.detail("artifact_state", {"state": "approved", "verdict": result.verdict})
    job.save()
    log(f"qa {result.verdict}")
    return result


def _editorial_review(edl, job, *, cues, script_text, speech, qa_result,
                      transcript, llm, log):
    """RF-15: advisory editorial review (engine.editorial).

    Never raises into the job path: an unavailable review layer is recorded
    as 'unavailable' in the manifest — never as a pass, never as a score.
    """
    try:
        report = ed_mod.run_editorial_review(
            edl, cues=cues, transcript=transcript, tracks=speech,
            script_text=script_text, qa_result=qa_result, llm=llm,
        )
    except Exception as exc:  # advisory layer must not fail a shipped job
        log(f"editorial review unavailable: {exc}")
        job.detail("editorial", {"status": "unavailable", "reason": str(exc)})
        return None
    path = report.save(job.job_dir / "editorial_report.json")
    job.detail("editorial", report.as_dict())
    log(f"editorial {report.verdict}: {len(report.findings)} finding(s) — {path}")
    return report


def _editorial_repair(report, edl, job, *, out, source, transcript, cache, style,
                       out_w, out_h, aspect, crf, tracks, overlay_graph,
                       tts_tracks, vo_mode, encoder, vf_for_clip, cancel,
                       narration_end, settings, log):
    """RF-15: bounded focused repair (opt-in; REELFORGE_REPAIR=1).

    Only stages the pipeline can redo deterministically are auto-repaired
    (caption tracks rebuilt from the EDL/transcript). Plan/TTS repair needs
    re-planning or re-synthesis and is recorded 'not applicable'. Every
    candidate is validated by a full re-run of the technical QA; the approved
    output is replaced only after validation and the previous file is kept
    as ``*.prev``. Attempt count and wall budget are bounded, and a persisting
    finding code stops the loop (no recursive rerender).
    """
    specs = ed_mod.repair_specs(report.findings)
    if not specs:
        job.detail("editorial_repair", {"status": "no_specs"})
        return
    validated: list[Path] = []

    def runner(spec, attempt):
        if spec.stage != "subtitles" or overlay_graph or transcript is None:
            return None  # hyperframes overlays / plan / tts: not auto-repairable
        cues = cap.build_cues(transcript.words, style, (out_w, out_h))
        placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
        safe = [c for c in placed
                if c.text.strip() and c.end <= edl.duration + 1e-6
                and (c.end - c.start) >= 0.3]
        wd = cache.dir_for("edl-editorial-repair", {
            "edl": edl.to_json(), "style": style.__dict__,
            "res": (out_w, out_h), "attempt": attempt,
        })
        ass = wd / "captions.ass"
        ass.write_text(cap.to_ass(safe, style, play_res=(out_w, out_h), title=""),
                       encoding="utf-8")
        cand = job.job_dir / f"repair-candidate-{attempt}.mp4"
        _render(source, edl, cand, cache, aspect=aspect, tracks=[ass] + tracks[1:],
                crf=crf, preview=False, log=log, cancel=cancel,
                vf_for_clip=vf_for_clip, tts_tracks=tts_tracks, vo_mode=vo_mode,
                encoder=encoder)
        return cand

    def validate(candidate):
        result = qa_mod.run_qa(candidate, edl=edl, narration_end=narration_end,
                               report_path=job.job_dir / "qa_report_repair.json")
        if result.ok:
            validated.append(candidate)
        return result.ok

    outcome = ed_mod.run_repairs(
        report.findings, runner=runner, validate=validate,
        max_attempts=int(settings.repair_attempts),
        budget_s=float(settings.repair_budget_s), log=log,
    )
    for line in outcome.log:
        log(f"repair: {line}")
    job.detail("editorial_repair", outcome.as_dict())
    if outcome.applied and validated:
        if out.exists():
            prev = out.with_name(out.stem + ".prev" + out.suffix)
            shutil.copy2(out, prev)
            log(f"repair: previous approved output retained at {prev}")
        shutil.move(str(validated[-1]), str(out))
        job.artifacts["editorial_repair"] = str(out)
        job.save()
        log("repair: approved output replaced with validated candidate")


def _finish(
    edl: Edl,
    job: Job,
    *,
    out: Path,
    source: Path,
    aspect: str,
    style,
    out_w: int,
    out_h: int,
    transcript,
    cache: Cache,
    crf: int,
    no_captions: bool,
    dry_run: bool,
    quiet: bool,
    log,
    cancel: CancelController,
    subtitle_engine: str = "ass",
    auto_reframe: bool = False,
    reframe_stride: int = 15,
    reframe_confidence: float = 0.25,
    reframe_model: str | None = None,
    media=None,
    vo_script: Path | None = None,
    vo_ref: Path | None = None,
    vo_mode: str = "duck",
    tts_url: str | None = None,
    run_qa: bool = True,
    policy=None,
    encoder=None,
    llm=None,
    settings=None,
    timing_request: str | None = None,
):
    """EDL save, dry-run stop, subtitles, voice-over, final render, job complete."""
    from .engine import hyperframes as hf
    from .engine import reframe as rf

    edl_path = _default_edl_path(out)
    edl.save(edl_path)
    if not no_captions:
        request = timing_request or caption_timing.request_fingerprint(settings, None, None)
        caption_timing.save(edl_path, cache, media, transcript, request)
    job.edl = str(edl_path)
    job.stage_done("edl")
    log(f"edl {edl_path}")
    if dry_run:
        job.detail("estimate", {
            "planned_seconds": round(edl.duration, 2),
            "clips": len(edl.clips),
            "note": "estimate only — dry run skips TTS/render/QA",
        })
        # RF-16: plan-only runs report media QA as NOT APPLICABLE — never
        # fabricated check results.
        job.detail("qa", {
            "applicable": False,
            "status": "plan_only",
            "reason": "dry run — no media rendered",
        })
        job.qa_disposition = jobs.QA_SKIPPED
        job.complete()
        log(f"dry-run: EDL written, no render (job: {job.job_dir})")
        return

    tracks = []
    overlay_graph = None
    overlay_inputs: list = []
    overlay_key = ""
    if not no_captions:
        tracks = _build_tracks(cache, edl, style, out_w, out_h, transcript=transcript, title=source.stem)
        job.stage_done("subtitles")

        if subtitle_engine == "hyperframes":
            cues = cap.build_cues(transcript.words, style, (out_w, out_h))
            placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
            # RF-09: overlay planning is CPU-bound (layout + CLI probe).
            with _permit("cpu", cancel):
                hf_plan = hf.plan(placed, cache=cache, style=style.name,
                                  width=out_w, height=out_h, log=log)
            if hf_plan.ok:
                overlay_graph = hf.compose_filter(hf_plan, first_input=1)
                overlay_inputs = hf.overlay_inputs(hf_plan)
                overlay_key = hf.overlay_key(hf_plan)
                tracks = []  # overlays replace libass burn-in, not add to it
                job.stage_done("hyperframes")
                log(f"hyperframes {len(hf_plan.overlays)} overlay(s)")
            else:
                log(f"hyperframes unavailable ({hf_plan.status}: {hf_plan.reason}) — using ASS")
    job.detail("subtitles", {"engine": "hyperframes" if overlay_graph else "ass",
                             "tracks": [str(t) for t in tracks],
                             "overlays": len(overlay_inputs), "overlay_key": overlay_key})

    vf_for_clip = None
    if auto_reframe and media is not None:
        # RF-09: reframe detection runs a YOLO model — CPU/model-bound.
        with _permit("cpu", cancel):
            track = rf.plan(
                source,
                src_w=media.width,
                src_h=media.height,
                out_w=out_w,
                out_h=out_h,
                cache=cache,
                stride=reframe_stride,
                detector=rf._YoloDetector(model_path=reframe_model,
                                          conf=reframe_confidence),
            )
        job.detail("reframe", track.as_dict())
        if track.ok:
            log(f"reframe {len(track.samples)} keyframes, {track.status}")

            def vf_for_clip(i, clip, base_vf):
                return rf.crop_filter(track, start=clip.start, end=clip.end)
        else:
            log(f"reframe unavailable ({track.status}: {track.reason}) — static crop")

    tts_tracks = None
    script_text = None
    if vo_script is not None:
        script_text = vo_script.read_text(encoding="utf-8").strip()
        if not script_text:
            raise tts_mod.TtsError("voice-over script is empty")
        cancel.check()
        vo_settings = tts_mod.tts_settings(base_url=tts_url, ref_audio=vo_ref)
        # RF-09: TTS sidecar is a single bounded lane (external service).
        with _permit("tts", cancel):
            vo_plan = tts_mod.plan(edl, script_text, cache=cache, settings=vo_settings, log=log,
                                  cancel_event=cancel.event)
        cancel.check()
        tts_tracks = [(t.offset, t.wav) for t in vo_plan.tracks]
        job.stage_done("tts")
        job.detail("tts", {
            "mode": vo_mode,
            "segments": len(tts_tracks),
            "seconds": round(sum(tts_mod.wav_duration(t.wav) for t in vo_plan.tracks), 1),
            "clone_ref": str(vo_ref) if vo_ref else "",
        })
        log(f"voice-over {len(tts_tracks)} segment(s), mode={vo_mode}")

    # RF-06: recoverable precondition — check the output volume BEFORE the
    # expensive stages, so a full disk fails fast with a resumable error id.
    try:
        jobs.check_disk_space(out)
    except jobs.InsufficientDiskSpace as exc:
        raise PipelineError(str(exc)) from exc

    if encoder is not None:
        # RF-08: record which encoder actually rendered (provenance in the job).
        job.detail("encoder", {
            "name": encoder.name,
            "kind": encoder.kind,
            "reason": encoder.reason,
        })
    narration_end = None
    speech = None
    if tts_tracks:
        narration_end = max(off + tts_mod.wav_duration(wav) for off, wav in tts_tracks)
        speech = [(off, off + tts_mod.wav_duration(wav)) for off, wav in tts_tracks]
    # RF-16: caption cues are built ONCE and feed both the technical bounds
    # gate and the RF-15 editorial review.
    qa_cues = None
    if transcript is not None and not no_captions:
        qa_cues = cap.remap(cap.build_cues(transcript.words, style, (out_w, out_h)),
                            [(c.start, c.end) for c in edl.clips])
    qa_result = None
    with _delivery(out, job, cancel) as candidate:
        stats = _render(
            source, edl, candidate, cache, aspect=aspect, tracks=tracks, crf=crf, preview=False, log=log,
            cancel=cancel, vf_for_clip=vf_for_clip, overlay_graph=overlay_graph,
            overlay_inputs=overlay_inputs, overlay_key=overlay_key,
            tts_tracks=tts_tracks, vo_mode=vo_mode, encoder=encoder,
        )
        job.stage_done("render")
        if stats.get("audio"):
            job.detail("audio", stats["audio"])
        if run_qa:
            qa_result = _qa_gate(candidate, edl, job, log, policy=policy, narration_end=narration_end,
                                 cues=qa_cues,
                                 expected_fps=(media.fps_float if media is not None else None))
        else:
            job.qa_disposition = jobs.QA_SKIPPED
    # RF-15: advisory editorial review — findings are traceable and never
    # flip the ship/no-ship disposition (technical QA stays the only hard gate).
    if settings is not None and settings.editorial_review:
        report = _editorial_review(edl, job, cues=qa_cues, script_text=script_text,
                                   speech=speech, qa_result=qa_result,
                                   transcript=transcript, llm=llm, log=log)
        if report is not None and settings.repair_enabled:
            _editorial_repair(report, edl, job, out=out, source=source,
                              transcript=transcript, cache=cache, style=style,
                              out_w=out_w, out_h=out_h, aspect=aspect, crf=crf,
                              tracks=tracks, overlay_graph=overlay_graph,
                              tts_tracks=tts_tracks, vo_mode=vo_mode,
                              encoder=encoder, vf_for_clip=vf_for_clip,
                              cancel=cancel, narration_end=narration_end,
                              settings=settings, log=log)
    # RF-09: record observed resource usage in the job manifest — lane
    # activity/queue waits, process-only memory, system-wide GPU when a probe
    # is available, and cache accounting (size/hit/miss/evictions).
    job.detail("resources", {
        "scheduler": sched_mod.get_scheduler().snapshot(),
        "cache": cache.stats(),
    })
    job.complete()


@_protect_job_cache
def run_short(
    media: Media | str | Path,
    output: str | Path,
    *,
    preset: str = "gaming-hud",
    profile: str = "gaming",
    fmt_name: str = "short",
    target: float | None = None,
    aspect: str | None = None,
    note: str = "",
    model: str | None = None,
    language: str | None = None,
    work_dir: str | Path | None = None,
    llm: LLM | None = None,
    transcriber=None,
    dry_run: bool = False,
    no_captions: bool = False,
    crf: int = 18,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    settings=None,
    subtitle_engine: str = "ass",
    auto_reframe: bool = False,
    reframe_stride: int = 15,
    reframe_confidence: float = 0.25,
    reframe_model: str | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
    asr_quality: str | None = None,
    asr_backend: str | None = None,
    vo_script: Path | None = None,
    vo_ref: Path | None = None,
    vo_mode: str = "duck",
    tts_url: str | None = None,
    llm_url: str | None = None,
    run_qa: bool = True,
    job_dir: str | Path | None = None,
) -> tuple[Edl, Job]:
    """Highlight pipeline: probe -> transcribe -> proxy -> signals -> scenes
    -> candidates -> LLM plan -> EDL -> captions -> voice-over -> render."""
    m = _resolve_media(media)
    out = Path(output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir).expanduser() if work_dir else default_work_dir()
    cache = Cache.default()
    log = get_logger("run")

    # RF-08: resolve the render encoder once per run (probe-cached; the
    # choice is recorded in the job by _finish).
    _settings = settings if settings is not None else FeatureSettings.from_env()
    # RF-09: owner-configured lane limits apply process-wide from here.
    _apply_scheduler_policy(_settings)
    encoder = enc_mod.resolve_for_settings(_settings, cache)

    fmt = fmt_mod.get(fmt_name, target=target)
    fmt = fmt_mod.resolve_target(fmt, m.duration)
    style_name = preset or fmt.style
    style = cap.Style.load(style_name)
    aspect = aspect or fmt.aspect
    out_w, out_h = render_mod.output_size(m.width, m.height, aspect)

    # RF-06: an explicit resume re-queues the SAME job dir (attempts+1);
    # a fresh run allocates a new one.
    prev = None
    if job_dir is not None:
        job_dir = Path(job_dir).expanduser()
        prev = jobs.read_manifest(job_dir)
        if prev is None:
            raise PipelineError(f"resume rejected: no readable manifest in {job_dir}")
        if prev.get("status") not in jobs.RESUMABLE_STATUSES:
            raise PipelineError(
                f"resume rejected: job status {prev.get('status')!r} is not resumable "
                f"(expected one of {', '.join(sorted(jobs.RESUMABLE_STATUSES))})"
            )
        attempts = int(prev.get("attempts", 1)) + 1
        resumed_from = job_dir.name
        created = prev.get("created") or _iso()
    else:
        job_dir = _next_job_dir(work)
        attempts = 1
        resumed_from = None
        created = _iso()
    job = Job(
        job_dir=job_dir,
        mode=fmt.name,
        source=str(m.path),
        output=str(out),
        preset=style_name,
        dry_run=dry_run,
        created=created,
        attempts=attempts,
        resumed_from=resumed_from,
    )
    job.input = jobs.input_fingerprint(m.path)
    job.settings_fingerprint = jobs.settings_fingerprint(
        settings, mode=fmt.name, profile=profile, aspect=aspect,
        target=fmt.target, crf=crf, no_captions=no_captions,
        subtitle_engine=subtitle_engine, auto_reframe=auto_reframe,
    )
    # RF-06 fidelity: record the planning parameters so an explicit resume
    # re-runs with the same format/target. RF-10 B9 found resume lost them:
    # the unscaled short envelope (min_total 30s) then rejected the resumed
    # plan with "total runtime ... outside the allowed 24-172s".
    job.detail("plan_params", {"fmt_name": fmt_name, "target": target,
                               "aspect": aspect, "note": note})
    job.save()
    job.begin()
    if prev is not None and jobs.input_changed(prev.get("input"), m.path):
        job.detail("input_changed", True)
        log("resume: input changed since the last attempt — affected stages recompute")
    log(f"probe {m.width}x{m.height} {m.duration:.1f}s {m.fps_float:.2f}fps")
    job.stage_done("probe")

    with CancelController(cancel_event) as cancel:
        try:
            tr, prepared = _transcribe(
                m, cache, backend=_backend_for(transcriber, model, asr_backend, cancel),
                model=model, language=language,
                settings=settings, backend_name=asr_backend, quality=asr_quality,
                clean_audio=clean_audio, diarize=diarize, log=log
            )
            job.detail("asr", prepared.info)
            job.stage_done("transcribe")
            cancel.check()
            # RF-09: the analysis phase (proxy/signals/scenes/candidates) is
            # CPU-bound; one lane permit bounds concurrent analysis across jobs.
            with _permit("cpu", cancel):
                proxy = proxy_mod.analysis_proxy(m, cache)
                job.stage_done("proxy")
                cancel.check()
                log(f"proxy {proxy.name}")
                signals = sig_mod.build(m, stt.extract_audio(m, cache), proxy, cache)
                job.stage_done("signals")
                cancel.check()
                scenes = scenes_mod.detect(proxy, cache=cache)
                job.stage_done("scenes")
                cancel.check()
                cands = cand_mod.build(
                    signals=signals,
                    transcript=tr,
                    scenes=scenes,
                    duration=m.duration,
                    cache=cache,
                    profile=profile,
                    top=24,
                    source_digest=m.digest,
                )
                job.stage_done("candidates")
            cancel.check()
            log(f"candidates {len(cands)} windows")
            if not cands:
                raise PipelineError("no clip candidates — nothing to cut")
            llm = llm or _job_llm(settings, llm_url)
            llm.on_attempt = job.record_llm_attempt  # RF-11 manifest records
            edl = director.plan_short(
                media=m,
                candidates=cands,
                transcript=tr,
                llm=llm,
                fmt=fmt,
                output={"aspect": aspect, "width": out_w, "height": out_h},
                extra_instructions=note,
                verbose=not quiet,
                cache=cache,
            )
            job.stage_done("plan")
            cancel.check()
            # RF-02: deterministic duration budget — fit the plan BEFORE the
            # expensive stages (captions, TTS, render) run against it. Strict
            # shorts get the tolerance band around the requested target;
            # recap uses the format envelope (retain policy unchanged).
            policy = dur_mod.DurationPolicy(
                requested=fmt.target,
                mode="strict" if fmt.is_short else "flexible",
                fps=m.fps_float or 30.0,
            )
            fit = edl_mod.fit_to_budget(
                edl, fmt=fmt, source_duration=m.duration, policy=policy
            )
            if not fit.ok:
                raise PipelineError(
                    f"duration target unreachable: {fit.reason}"
                    + (f" — options: {'; '.join(fit.options)}" if fit.options else "")
                )
            for step in fit.steps:
                log(f"duration fit: {step}")
            job.detail("duration", {
                "requested": policy.requested,
                "mode": policy.mode,
                "tolerance": policy.tolerance,
                "fps": policy.fps,
                "planned_seconds": round(fit.duration, 3),
                "repairs": list(fit.steps),
            })
            edl = fit.edl
            _finish(
                edl,
                job,
                out=out,
                source=m.path,
                aspect=aspect,
                style=style,
                out_w=out_w,
                out_h=out_h,
                transcript=tr,
                cache=cache,
                crf=crf,
                no_captions=no_captions,
                dry_run=dry_run,
                quiet=quiet,
                log=log,
                cancel=cancel,
                subtitle_engine=subtitle_engine,
                auto_reframe=auto_reframe,
                reframe_stride=reframe_stride,
                reframe_confidence=reframe_confidence,
                reframe_model=reframe_model,
                media=m,
                vo_script=vo_script,
                vo_ref=vo_ref,
                vo_mode=vo_mode,
                tts_url=tts_url,
                run_qa=run_qa,
                policy=policy,
                encoder=encoder,
                llm=llm,
                settings=_settings,
                timing_request=caption_timing.request_fingerprint(
                    _settings, model, language, backend=asr_backend, quality=asr_quality,
                    clean_audio=clean_audio, diarize=diarize,
                ),
            )
            return edl, job
        except Cancelled:
            # Signal stop -> interrupted; external (web) stop -> cancelled (RF-06).
            (job.cancel() if cancel.externally_cancelled else job.interrupt())
            raise
        except Exception as exc:
            job.fail(exc)
            raise


@_protect_job_cache
def run_longform(
    media: Media | str | Path,
    output: str | Path,
    *,
    preset: str = "doc-clean",
    fmt_name: str = "longform",
    retain: float = 1.0,
    aspect: str | None = None,
    note: str = "",
    model: str | None = None,
    language: str | None = None,
    work_dir: str | Path | None = None,
    llm: LLM | None = None,
    transcriber=None,
    dry_run: bool = False,
    no_captions: bool = False,
    crf: int = 18,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    settings=None,
    subtitle_engine: str = "ass",
    auto_reframe: bool = False,
    reframe_stride: int = 15,
    reframe_confidence: float = 0.25,
    reframe_model: str | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
    asr_quality: str | None = None,
    asr_backend: str | None = None,
    vo_script: Path | None = None,
    vo_ref: Path | None = None,
    vo_mode: str = "duck",
    tts_url: str | None = None,
    llm_url: str | None = None,
    run_qa: bool = True,
    job_dir: str | Path | None = None,
) -> tuple[Edl, Job]:
    """Longform pipeline: probe -> transcribe -> proxy -> signals -> silence
    analysis -> LLM outline plan -> EDL -> chapters/captions -> voice-over -> render."""
    m = _resolve_media(media)
    out = Path(output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir).expanduser() if work_dir else default_work_dir()
    cache = Cache.default()
    log = get_logger("run")

    # RF-08: resolve the render encoder once per run (see run_short).
    _settings = settings if settings is not None else FeatureSettings.from_env()
    _apply_scheduler_policy(_settings)
    encoder = enc_mod.resolve_for_settings(_settings, cache)

    fmt = fmt_mod.get(fmt_name)
    if retain is not None and 0 < retain < 1.0:
        fmt = fmt.scaled(m.duration * retain)
    fmt = fmt_mod.resolve_target(fmt, m.duration)
    style_name = preset or fmt.style
    style = cap.Style.load(style_name)
    aspect = aspect or fmt.aspect
    out_w, out_h = render_mod.output_size(m.width, m.height, aspect)

    # RF-06: an explicit resume re-queues the SAME job dir (attempts+1);
    # a fresh run allocates a new one.
    prev = None
    if job_dir is not None:
        job_dir = Path(job_dir).expanduser()
        prev = jobs.read_manifest(job_dir)
        if prev is None:
            raise PipelineError(f"resume rejected: no readable manifest in {job_dir}")
        if prev.get("status") not in jobs.RESUMABLE_STATUSES:
            raise PipelineError(
                f"resume rejected: job status {prev.get('status')!r} is not resumable "
                f"(expected one of {', '.join(sorted(jobs.RESUMABLE_STATUSES))})"
            )
        attempts = int(prev.get("attempts", 1)) + 1
        resumed_from = job_dir.name
        created = prev.get("created") or _iso()
    else:
        job_dir = _next_job_dir(work)
        attempts = 1
        resumed_from = None
        created = _iso()
    job = Job(
        job_dir=job_dir,
        mode=fmt.name,
        source=str(m.path),
        output=str(out),
        preset=style_name,
        dry_run=dry_run,
        created=created,
        attempts=attempts,
        resumed_from=resumed_from,
    )
    job.input = jobs.input_fingerprint(m.path)
    job.settings_fingerprint = jobs.settings_fingerprint(
        settings, mode=fmt.name, retain=retain, aspect=aspect,
        crf=crf, no_captions=no_captions,
        subtitle_engine=subtitle_engine, auto_reframe=auto_reframe,
    )
    # RF-06 fidelity: see run_short — resume must re-run with the same params.
    job.detail("plan_params", {"fmt_name": fmt_name, "retain": retain,
                               "aspect": aspect, "note": note})
    job.save()
    job.begin()
    if prev is not None and jobs.input_changed(prev.get("input"), m.path):
        job.detail("input_changed", True)
        log("resume: input changed since the last attempt — affected stages recompute")
    log(f"probe {m.width}x{m.height} {m.duration:.1f}s {m.fps_float:.2f}fps")
    job.stage_done("probe")

    with CancelController(cancel_event) as cancel:
        try:
            tr, prepared = _transcribe(
                m, cache, backend=_backend_for(transcriber, model, asr_backend, cancel),
                model=model, language=language,
                settings=settings, backend_name=asr_backend, quality=asr_quality,
                clean_audio=clean_audio, diarize=diarize, log=log
            )
            job.detail("asr", prepared.info)
            job.stage_done("transcribe")
            cancel.check()
            # RF-09: analysis phase under the CPU lane (see run_short).
            with _permit("cpu", cancel):
                proxy = proxy_mod.analysis_proxy(m, cache)
                job.stage_done("proxy")
                cancel.check()
                log(f"proxy {proxy.name}")
                audio = stt.extract_audio(m, cache)
                signals = sig_mod.build(m, audio, proxy, cache)
                job.stage_done("signals")
                cancel.check()
                silence: list = []
                if fmt.trim_silence:
                    overall = trim_mod.speech_ratio(tr.words, 0.0, m.duration)
                    if overall >= 0.55:
                        silence = trim_mod.silence_spans(audio, cache=cache)
                        job.stage_done("silence")
                        cancel.check()
                        log(f"silence {len(silence)} dead-air span(s) ({overall:.0%} speech)")
                    else:
                        log(f"silence skipped (only {overall:.0%} speech)")
            llm = llm or _job_llm(settings, llm_url)
            llm.on_attempt = job.record_llm_attempt  # RF-11 manifest records
            edl = director.plan_longform(
                media=m,
                transcript=tr,
                llm=llm,
                fmt=fmt,
                silence=silence,
                signals=signals,
                output={"aspect": aspect, "width": out_w, "height": out_h},
                extra_instructions=note,
                verbose=not quiet,
                cache=cache,
            )
            job.stage_done("plan")
            cancel.check()
            # RF-02: longform keep-policy is the format envelope (flexible);
            # the fit only guards the envelope, chapters/retain behaviour
            # are unchanged and sections are rebased after any edit.
            policy = dur_mod.DurationPolicy(
                requested=fmt.target, mode="flexible", fps=m.fps_float or 30.0,
            )
            fit = edl_mod.fit_to_budget(
                edl, fmt=fmt, source_duration=m.duration, policy=policy
            )
            if not fit.ok:
                raise PipelineError(f"duration budget unreachable: {fit.reason}")
            for step in fit.steps:
                log(f"duration fit: {step}")
            job.detail("duration", {
                "requested": policy.requested,
                "mode": policy.mode,
                "planned_seconds": round(fit.duration, 3),
                "repairs": list(fit.steps),
            })
            edl = fit.edl
            _finish(
                edl,
                job,
                out=out,
                source=m.path,
                aspect=aspect,
                style=style,
                out_w=out_w,
                out_h=out_h,
                transcript=tr,
                cache=cache,
                crf=crf,
                no_captions=no_captions,
                dry_run=dry_run,
                quiet=quiet,
                log=log,
                cancel=cancel,
                subtitle_engine=subtitle_engine,
                auto_reframe=auto_reframe,
                reframe_stride=reframe_stride,
                reframe_confidence=reframe_confidence,
                reframe_model=reframe_model,
                media=m,
                vo_script=vo_script,
                vo_ref=vo_ref,
                vo_mode=vo_mode,
                tts_url=tts_url,
                run_qa=run_qa,
                policy=policy,
                encoder=encoder,
                llm=llm,
                settings=_settings,
                timing_request=caption_timing.request_fingerprint(
                    _settings, model, language, backend=asr_backend, quality=asr_quality,
                    clean_audio=clean_audio, diarize=diarize,
                ),
            )
            return edl, job
        except Cancelled:
            # Signal stop -> interrupted; external (web) stop -> cancelled (RF-06).
            (job.cancel() if cancel.externally_cancelled else job.interrupt())
            raise
        except Exception as exc:
            job.fail(exc)
            raise


@_protect_job_cache
def render_from_edl(
    edl_path: str | Path,
    output: str | Path,
    *,
    aspect: str | None = None,
    crf: int = 18,
    no_captions: bool = False,
    model: str | None = None,
    language: str | None = None,
    work_dir: str | Path | None = None,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    vo_script: Path | None = None,
    vo_ref: Path | None = None,
    vo_mode: str = "duck",
    tts_url: str | None = None,
    run_qa: bool = True,
) -> Path:
    """Render an existing EDL — no LLM, ASR only if requested captions lack valid timing.

    The EDL must be self-contained: it carries its source path, resolution
    and aspect, so this works from another machine with the same source.
    """
    edl_path = Path(edl_path).expanduser()
    if not edl_path.is_file():
        raise PipelineError(f"EDL not found: {edl_path}")
    edl = Edl.load(edl_path)
    out = Path(output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Path(edl.source.get("path") or "").expanduser()
    if not src.is_file():
        raise PipelineError(f"source not found: {src} (from {edl_path})")

    work = Path(work_dir).expanduser() if work_dir else default_work_dir()
    cache = Cache.default()
    # RF-08: same encoder resolver as the run entry points.
    _fs = FeatureSettings.from_env()
    _apply_scheduler_policy(_fs)
    encoder = enc_mod.resolve_for_settings(_fs, cache)
    log = get_logger("render")

    aspect = aspect or edl.output.get("aspect") or "source"
    out_w, out_h = render_mod.output_size(
        int(edl.source.get("width") or 1920), int(edl.source.get("height") or 1080), aspect
    )
    style_name: str | None = None
    tracks: list = []
    if not no_captions:
        try:
            style_name = fmt_mod.get(edl.mode or "short").style
        except ValueError:
            style_name = "doc-clean"
        style = cap.Style.load(style_name)
        m = media_mod.load(src)
        request = caption_timing.request_fingerprint(_fs, model, language)
        tr = caption_timing.load(edl_path, cache, m, request)
        if tr is None:
            audio = stt.extract_audio(m, cache)
            tr = stt.transcribe(audio, cache=cache, model=model, language=language)
            if not tr.words:
                raise PipelineError("captions: ASR returned no words; check the audio or use --no-captions")
        tracks = _build_tracks(cache, edl, style, out_w, out_h, transcript=tr, title=src.stem)

    job_dir = _next_job_dir(work)
    job = Job(
        job_dir=job_dir,
        mode="render",
        source=str(src),
        output=str(out),
        preset=style_name or "-",
        dry_run=False,
        edl=str(edl_path),
        created=_iso(),
    )
    job.input = jobs.input_fingerprint(src)
    job.save()
    job.begin()

    with CancelController(cancel_event) as cancel:
        try:
            tts_tracks = None
            if vo_script is not None:
                script_text = vo_script.read_text(encoding="utf-8").strip()
                if not script_text:
                    raise tts_mod.TtsError("voice-over script is empty")
                cancel.check()
                vo_settings = tts_mod.tts_settings(base_url=tts_url, ref_audio=vo_ref)
                vo_plan = tts_mod.plan(edl, script_text, cache=cache, settings=vo_settings, log=log,
                                      cancel_event=cancel_event)
                cancel.check()
                tts_tracks = [(t.offset, t.wav) for t in vo_plan.tracks]
                job.stage_done("tts")
                job.detail("tts", {
                    "mode": vo_mode,
                    "segments": len(tts_tracks),
                    "seconds": round(sum(tts_mod.wav_duration(t.wav) for t in vo_plan.tracks), 1),
                    "clone_ref": str(vo_ref) if vo_ref else "",
                })
                log(f"voice-over {len(tts_tracks)} segment(s), mode={vo_mode}")
            with _delivery(out, job, cancel) as candidate:
                _render(src, edl, candidate, cache, aspect=aspect, tracks=tracks, crf=crf,
                        preview=False, log=log, cancel=cancel,
                        tts_tracks=tts_tracks, vo_mode=vo_mode, encoder=encoder)
                job.stage_done("render")
                cancel.check()
                narration_end = None
                if tts_tracks:
                    narration_end = max(off + tts_mod.wav_duration(wav) for off, wav in tts_tracks)
                if run_qa:
                    _qa_gate(candidate, edl, job, log, narration_end=narration_end)
            job.complete()
        except Cancelled:
            # Signal stop -> interrupted; external (web) stop -> cancelled (RF-06).
            (job.cancel() if cancel.externally_cancelled else job.interrupt())
            raise
        except Exception as exc:
            job.fail(exc)
            raise
    return out


@_protect_job_cache
def run_motion(
    prompt: str,
    output: str | Path,
    *,
    aspect: str = "9:16",
    target_seconds: float = 30.0,
    strict_duration: bool = False,
    style: str | None = None,
    theme: str | None = None,
    work_dir: str | Path | None = None,
    llm: LLM | None = None,
    dry_run: bool = False,
    vo_ref: Path | None = None,
    tts_url: str | None = None,
    run_qa: bool = True,
    llm_url: str | None = None,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    script_text: str | None = None,
    voice_backend: str | None = None,
    ref_text: str | None = None,
    instructions: str | None = None,
    script: motion.MotionScript | None = None,
    job_dir: str | Path | None = None,
) -> tuple[None, Job]:
    """Prompt -> script -> TTS narration -> HyperFrames motion film -> muxed MP4.

    Unlike `run_short`/`run_longform` there is no source media and no EDL, so
    the first return element is None. Stage order differs from the edit
    pipeline: the voice is synthesized *before* the composition is built, so
    scene windows (and the film's total duration) follow the measured
    narration instead of a fixed timeline.

    *script_text* bypasses LLM generation — pass a pre-written script directly.
    *script* is a pre-parsed MotionScript (resume path) — bypasses generation
    and parsing, preserving the original scene windows exactly.
    *voice_backend* selects "auto", "windows", "ming" (remote TTS endpoint), or "ming-local" (local Ming TTS).
    """
    # ---- Validate voice_backend --------------------------------------------------
    _valid_backends = ("auto", "windows", "ming", "ming-local")
    if voice_backend is not None and voice_backend not in _valid_backends:
        raise PipelineError(
            f"invalid voice_backend: {voice_backend!r} "
            f"(expected one of {', '.join(_valid_backends)})"
        )

    # ---- Validate prompt / script_text / script (exactly one non-blank) --------
    _has_prompt = bool(prompt and prompt.strip())
    _has_script = script_text is not None
    _has_script_obj = script is not None  # resume path: pre-parsed MotionScript
    if _has_prompt and (_has_script or _has_script_obj):
        raise PipelineError(
            "provide exactly one of prompt or script_text, not both"
        )
    if _has_script and _has_script_obj:
        raise PipelineError(
            "provide exactly one of prompt or script_text, not both"
        )
    if not (_has_prompt or _has_script or _has_script_obj):
        raise PipelineError("prompt or script_text is required")

    # ---- ming-local backend constraints (before dirs) ----------------------------
    from .local_pack import bundled_ming

    _use_ming_local = voice_backend == "ming-local" or (
        voice_backend in (None, "auto")
        and not tts_url
        and os.environ.get("REELFORGE_MOTION_VOICE") == "ming"
    )
    if (voice_backend in (None, 'auto') and not tts_url and not _use_ming_local
            and bundled_ming() is not None
            and (os.name != 'nt' or not (_has_script or _has_script_obj) or vo_ref)):
        defaults = tts_mod.load_tts_config()
        if not defaults.base_url:
            if instructions or defaults.instructions or defaults.voice not in (None, '', 'default'):
                raise PipelineError('Custom voice or instructions require a configured TTS endpoint.')
            _use_ming_local = True
            if not vo_ref and defaults.ref_audio:
                vo_ref = defaults.ref_audio
                ref_text = ref_text or defaults.ref_text
    if voice_backend == "ming-local":
        if tts_url:
            raise PipelineError(
                "ming-local backend does not support a custom TTS endpoint (tts_url)"
            )


    # ---- Windows backend constraints (including dry-run) -------------------------
    _use_windows = voice_backend == "windows" or (
        voice_backend in (None, "auto")
        and os.name == "nt"
        and (_has_script or _has_script_obj)
        and not tts_url
        and not vo_ref
        and not _use_ming_local
    )
    if _use_windows:
        if tts_url:
            raise PipelineError(
                "Windows SAPI backend does not support a custom TTS endpoint (tts_url)"
            )
        if vo_ref:
            raise PipelineError(
                "Windows SAPI backend does not support voice cloning (vo_ref)"
            )

    # ---- Parse script_text before work dir; map ValueError -> PipelineError ------
    if _has_script:
        try:
            script = motion.script_from_text(script_text)
        except ValueError as exc:
            raise PipelineError(f"invalid script_text: {exc}") from exc

    out = Path(output).expanduser()
    if aspect not in motion.ASPECT_SIZES:
        raise PipelineError(
            f"unknown aspect for motion: {aspect!r} "
            f"(expected one of {', '.join(motion.ASPECT_SIZES)})"
        )
    width, height = motion.ASPECT_SIZES[aspect]
    work = Path(work_dir).expanduser() if work_dir else default_work_dir()

    # RF-06: explicit resume re-queues the SAME job dir (attempts+1).
    if job_dir is not None:
        job_dir = Path(job_dir).expanduser()
        prev = jobs.read_manifest(job_dir)
        if prev is None:
            raise PipelineError(f"resume rejected: no readable manifest in {job_dir}")
        if prev.get("status") not in jobs.RESUMABLE_STATUSES:
            raise PipelineError(
                f"resume rejected: job status {prev.get('status')!r} is not resumable "
                f"(expected one of {', '.join(sorted(jobs.RESUMABLE_STATUSES))})"
            )
        attempts = int(prev.get("attempts", 1)) + 1
        resumed_from = job_dir.name
        created = prev.get("created") or _iso()
        source = prev.get("source") or "Pasted script"
    else:
        job_dir = _next_job_dir(work)
        attempts = 1
        resumed_from = None
        created = _iso()
        source = "Pasted script" if _has_script else prompt.strip()[:300]
    job = Job(
        job_dir=job_dir,
        mode="motion",
        source=source,
        output=str(out),
        preset=style or "auto",
        dry_run=dry_run,
        created=created,
        attempts=attempts,
        resumed_from=resumed_from,
    )
    job.settings_fingerprint = jobs.settings_fingerprint(
        None, mode="motion", aspect=aspect, target_seconds=target_seconds,
        style=style, strict_duration=strict_duration, voice_backend=voice_backend,
    )
    job.save()
    job.begin()
    log = get_logger("motion")
    if _has_script_obj:
        log(f"motion: resumed saved script — {aspect}")
    elif _has_script:
        log(f"motion: pasted script — {aspect}")
    else:
        log(f"motion: {prompt.strip()[:120]!r} — {aspect}, target {target_seconds:.0f}s")

    with CancelController(cancel_event) as cancel:
        try:
            if not dry_run:
                ok, detail = motion.prerequisites()
                log(f"hyperframes runtime: {detail}")
                if not ok:
                    raise PipelineError(
                        f"hyperframes prerequisites not met: {detail}"
                    )
            # 1. Script: LLM turns the prompt into timed scenes, or use parsed text.
            if script is None:
                if llm is None:
                    _fs = FeatureSettings.from_env()
                    llm = LLM(llm_url=llm_url or _fs.llm_url, stream=_fs.llm_stream,
                              llm_secondary_url=_fs.llm_secondary_url if not llm_url else None)
                    llm.on_attempt = job.record_llm_attempt  # RF-11 manifest records
                # RF-09: script generation is a provider request — llm lane.
                def report_section(message):
                    cancel.check()
                    log(message)

                with _permit("llm", cancel):
                    script = motion.generate_script(
                        prompt, llm, target_seconds, theme=(theme or ""), progress=report_section
                    )
            script_path = job_dir / "script.json"
            _write_json_atomic(script_path, script.to_dict())
            if _has_script:
                log(f"pasted script: {len(script.scenes)} scenes")
                job.detail("script", {"scenes": len(script.scenes)})
            else:
                log(f"script: {script.title!r} — {len(script.scenes)} scenes")
                job.detail(
                    "script",
                    {"title": script.title, "scenes": len(script.scenes),
                     "target_seconds": target_seconds},
                )
            job.stage_done("script")
            cancel.check()

            # 2. Voice: synthesize first, then let the measured audio define
            #    the scene windows (the film ends when the voice ends).
            wavs: list[Path] = []
            if dry_run:
                for i, s in enumerate(script.scenes):
                    s.duration = len(s.text) / motion.DEFAULT_CHARS_PER_SEC + (
                        motion.OUTRO_TAIL_SECONDS
                        if i == len(script.scenes) - 1
                        else motion.TAIL_SECONDS
                    )
                log(f"dry run: estimating durations from {len(script.scenes)} scenes")
            else:
                if _use_ming_local:
                    log("voice: local Ming TTS selected")
                    tts = tts_mod.LocalMingTTS(log=log)
                    if not tts.available():
                        raise PipelineError(
                            "Local Ming TTS is not ready. "
                            "Open ReelForge with Ming TTS (Local) and try again."
                        )
                elif _use_windows:
                    from .engine.windows_voice import WindowsVoiceSynthesizer
                    tts = WindowsVoiceSynthesizer()
                else:
                    tts_settings = tts_mod.tts_settings(
                        base_url=tts_url, ref_audio=vo_ref, ref_text=ref_text, instructions=instructions
                    )
                    tts = tts_mod.TTS(tts_settings)
                    if not tts.available():
                        raise motion.MotionError(
                            "Ming TTS endpoint not reachable "
                            "(set REELFORGE_TTS_URL or ~/.config/reelforge/tts.json, "
                            "or send a custom TTS endpoint)"
                        )
                _ref_bytes: bytes | None = None
                if vo_ref is not None and _use_ming_local:
                    _ref_bytes = Path(vo_ref).read_bytes()
                _backend_name = (
                    "ming-local" if _use_ming_local
                    else "windows-sapi" if _use_windows
                    else "ming-tts"
                )
                if _use_ming_local:
                    _settings_fp = tts.settings.fingerprint()
                elif _use_windows:
                    _settings_fp = "windows-sapi-default"
                else:
                    _settings_fp = tts_settings.fingerprint()
                _ref_sha256 = hashlib.sha256(_ref_bytes).hexdigest() if _ref_bytes else None
                tts_cache = Cache(work)
                for i, s in enumerate(script.scenes):
                    cancel.check()
                    wav = job_dir / f"scene-{i:02d}.wav"
                    log(f"voice scene {i + 1}/{len(script.scenes)} ({len(s.text)} chars)")
                    _params = {"backend": _backend_name, "text": s.text,
                               "settings": _settings_fp, "ref_sha256": _ref_sha256,
                               "ref_text": ref_text or ""}
                    _entry = tts_cache.dir_for("motion-tts", _params) / "scene.wav"
                    if Cache.hit(_entry):
                        shutil.copyfile(_entry, wav)
                        log(f"voice scene {i + 1}: cache hit")
                    else:
                        # RF-09: TTS sidecar lane — one synthesis at a time.
                        with _permit("tts"):
                            if _use_ming_local:
                                tts.synthesize(s.text, wav, reference=_ref_bytes, ref_text=ref_text,
                                               cancel_event=cancel_event)
                            else:
                                tts.synthesize(s.text, wav, cancel_event=cancel_event)
                        try:
                            with _permit("io"):
                                tts_cache.write_file(_entry, wav)
                        except OSError as exc:
                            log(f"voice scene {i + 1}: cache store failed ({exc})")
                    dur = tts_mod.wav_duration(wav)
                    s.duration = dur + (
                        motion.OUTRO_TAIL_SECONDS
                        if i == len(script.scenes) - 1
                        else motion.TAIL_SECONDS
                    )
                    wavs.append(wav)
                    log(f"voice scene {i + 1} = {dur:.1f}s")
            # Re-save the script now that scene windows are known.
            _write_json_atomic(script_path, script.to_dict())
            job.detail(
                "voice",
                {"backend": ("ming-local" if _use_ming_local
                             else "windows-sapi" if _use_windows else "ming-tts"),
                 "seconds": round(script.total_seconds, 1),
                 "cloned": bool(vo_ref),
                 "estimated": dry_run,
                 **({"ref_sha256": hashlib.sha256(_ref_bytes).hexdigest(),
                    "ref_text": ref_text or ""} if _use_ming_local and vo_ref else {})},
            )
            job.stage_done("voice")
            cancel.check()

            # RF-02: log requested vs actual (post-synthesis) duration. Scene
            # windows already follow measured speech; a strict miss fails
            # cleanly with options instead of rendering a film that cannot
            # meet the target. Bounded script repair is deliberately not
            # auto-run — modifying generated content needs explicit owner
            # approval, so we surface options instead.
            _dur_policy = dur_mod.DurationPolicy(
                requested=target_seconds,
                mode="strict" if strict_duration else "flexible",
                fps=30.0,
            )
            _dur_report = dur_mod.evaluate(script.total_seconds, _dur_policy)
            job.detail("duration", {
                "requested": target_seconds,
                "actual_seconds": round(script.total_seconds, 2),
                "deviation": round(_dur_report.deviation, 4),
                "within_tolerance": _dur_report.within_tolerance,
                "estimated": dry_run,
            })
            if strict_duration and not _dur_report.within_tolerance and not dry_run:
                raise PipelineError(
                    f"motion duration {script.total_seconds:.1f}s misses the strict "
                    f"{target_seconds:.1f}s target (±{_dur_policy.tolerance:.0%}) — options: "
                    + "; ".join(dur_mod.impossible_options(script.total_seconds))
                )

            # 3. HyperFrames: write the deterministic composition, render it.
            palette_key = motion.pick_palette(
                style, script.title if (_has_script or _has_script_obj) else prompt,
                theme or "",
            )
            html_text = motion.composition_html(
                script, width, height, palette_key=palette_key
            )
            project = job_dir / "hyperframes"
            motion.scaffold_project(project, html_text, f"motion-{job_dir.name}")
            log(
                f"composition: {project / 'index.html'} "
                f"(palette {palette_key}, {script.total_seconds:.1f}s)"
            )
            if dry_run:
                job.detail(
                    "hyperframes",
                    {"status": "skipped (dry run)",
                     "composition": str(project / "index.html"),
                     "palette": palette_key},
                )
            else:

                video = job_dir / "video.mp4"
                _render_params = {
                    "html_sha256": hashlib.sha256(html_text.encode("utf-8")).hexdigest(),
                    "wav_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in wavs],
                    "width": width,
                    "height": height,
                }
                _render_entry = Cache(work).dir_for("motion-render", _render_params) / "video.mp4"
                if Cache.hit(_render_entry):
                    shutil.copyfile(_render_entry, video)
                    log("hyperframes render: cache hit")
                else:
                    # RF-09: Node/Chromium composition render — render lane.
                    with _permit("render"):
                        if script.total_seconds > 180:
                            motion.render_video(project, video, log=log, timeout=script.total_seconds * 10)
                        else:
                            motion.render_video(project, video, log=log)
                    try:
                        with _permit("io"):
                            Cache(work).write_file(_render_entry, video)
                    except OSError as exc:
                        log(f"hyperframes render: cache store failed ({exc})")
                job.detail(
                    "hyperframes",
                    {"renderer": "hyperframes", "palette": palette_key,
                     "style": style, "aspect": aspect, "theme": theme or "",
                     "seconds": round(script.total_seconds, 1),
                     # RF-07: HyperFrames renders one composition; there is no
                     # per-scene entry point, so the motion path keeps the
                     # established full-composition render and records why.
                     "incremental": False,
                     "fallback": "hyperframes renders a single composition; "
                                 "per-scene caching not supported"},
                )
            job.stage_done("hyperframes")
            cancel.check()

            # 4. Render: mix the narration at its offsets and mux it in.
            if dry_run:
                job.detail("render", {"status": "skipped (dry run)"})
                job.stage_done("render")
                job.qa_disposition = jobs.QA_SKIPPED
            else:
                narration = job_dir / "narration.wav"
                # RF-09: narration mix + mux are bulk I/O over the final media.
                with _permit("io"):
                    motion.assemble_narration(
                        list(zip(wavs, script.offsets(), strict=False)),
                        script.total_seconds,
                        narration,
                        log=log,
                    )
                with _delivery(out, job, cancel) as candidate:
                    with _permit("io"):
                        motion.mux(video, narration, candidate, log=log, lufs=qa_mod.TARGET_LUFS)
                    job.detail("render", {"output": str(out), "audio_codec": "aac"})
                    job.stage_done("render")
                    if run_qa:
                        _qa_gate(candidate, None, job, log)
                    else:
                        job.qa_disposition = jobs.QA_SKIPPED
            # RF-09: resource metrics for the motion path (same recording as _finish).
            job.detail("resources", {
                "scheduler": sched_mod.get_scheduler().snapshot(),
                "cache": Cache(work).stats(),
            })
            job.complete()
            return None, job
        except Cancelled:
            # Signal stop -> interrupted; external (web) stop -> cancelled (RF-06).
            (job.cancel() if cancel.externally_cancelled else job.interrupt())
            raise
        except Exception as exc:
            job.fail(exc)
            raise



def run(
    media: Media | str | Path,
    output: str | Path,
    *,
    mode: str = "short",
    preset: str | None = None,
    profile: str = "gaming",
    fmt_name: str | None = None,
    target: float | None = None,
    retain: float | None = None,
    aspect: str | None = None,
    note: str = "",
    model: str | None = None,
    language: str | None = None,
    work_dir: str | Path | None = None,
    llm: LLM | None = None,
    transcriber=None,
    dry_run: bool = False,
    no_captions: bool = False,
    crf: int = 18,
    quiet: bool = False,
    cancel_event: threading.Event | None = None,
    settings=None,
    subtitle_engine: str | None = None,
    auto_reframe: bool | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
    asr_quality: str | None = None,
    asr_backend: str | None = None,
    reframe_stride: int | None = None,
    reframe_confidence: float | None = None,
    reframe_model: str | None = None,
    vo_script: Path | None = None,
    vo_ref: Path | None = None,
    vo_mode: str | None = None,
    tts_url: str | None = None,
    llm_url: str | None = None,
    run_qa: bool = True,
    job_dir: str | Path | None = None,
    diarization_engine: str | None = None,
):
    """Dispatch by mode. Returns (Edl, Job) for run pipelines, Path for renders."""
    # None = "not given": resolve against the feature-settings layer
    # (user settings file < env < explicit value) so CLI, web and API agree.
    if settings is None:
        settings = FeatureSettings.from_env()
    if diarization_engine is not None:
        from dataclasses import replace

        settings = replace(settings, diarization_engine=diarization_engine)
    if subtitle_engine is None:
        subtitle_engine = settings.subtitle_engine
    if auto_reframe is None:
        auto_reframe = settings.auto_reframe
    if reframe_stride is None:
        reframe_stride = settings.reframe_stride
    if reframe_confidence is None:
        reframe_confidence = settings.reframe_confidence
    if reframe_model is None:
        reframe_model = settings.reframe_model
    if mode == "short":
        return run_short(
            media,
            output,
            preset=preset or "gaming-hud",
            profile=profile,
            fmt_name=fmt_name or "short",
            target=target,
            aspect=aspect,
            note=note,
            model=model,
            language=language,
            work_dir=work_dir,
            llm=llm,
            transcriber=transcriber,
            dry_run=dry_run,
            no_captions=no_captions,
            crf=crf,
            quiet=quiet,
            cancel_event=cancel_event,
            settings=settings,
            subtitle_engine=subtitle_engine,
            auto_reframe=auto_reframe,
            clean_audio=clean_audio,
            diarize=diarize,
            asr_quality=asr_quality,
            asr_backend=asr_backend,
            reframe_stride=reframe_stride,
            reframe_confidence=reframe_confidence,
            reframe_model=reframe_model,
            vo_script=vo_script,
            vo_ref=vo_ref,
            vo_mode="duck" if vo_mode is None else vo_mode,
            tts_url=tts_url,
            llm_url=llm_url,
            run_qa=run_qa,
            job_dir=job_dir,
        )
    if mode == "longform":
        return run_longform(
            media,
            output,
            preset=preset or "doc-clean",
            fmt_name=fmt_name or "longform",
            retain=1.0 if retain is None else retain,
            aspect=aspect,
            note=note,
            model=model,
            language=language,
            work_dir=work_dir,
            llm=llm,
            transcriber=transcriber,
            dry_run=dry_run,
            no_captions=no_captions,
            crf=crf,
            quiet=quiet,
            cancel_event=cancel_event,
            settings=settings,
            subtitle_engine=subtitle_engine,
            auto_reframe=auto_reframe,
            clean_audio=clean_audio,
            diarize=diarize,
            asr_quality=asr_quality,
            asr_backend=asr_backend,
            reframe_stride=reframe_stride,
            reframe_confidence=reframe_confidence,
            reframe_model=reframe_model,
            vo_script=vo_script,
            vo_ref=vo_ref,
            vo_mode="duck" if vo_mode is None else vo_mode,
            tts_url=tts_url,
            llm_url=llm_url,
            run_qa=run_qa,
            job_dir=job_dir,
        )
    raise PipelineError(f"unknown mode: {mode!r} (expected short|longform)")


def resume_job(job_dir: str | Path, *,
               output: str | Path | None = None,
               work_dir: str | Path | None = None,
               settings=None,
               cancel_event: threading.Event | None = None):
    """Explicitly resume an interrupted/failed/cancelled job (RF-06).

    NEVER automatic: only an explicit call (CLI ``resume``, web ``POST
    /resume``) reaches this function. The SAME job directory is re-queued
    with attempts+1; completed upstream stages are reused through the engine
    cache (fingerprints unchanged), invalidated stages recompute. A changed
    input is NOT rejected — it triggers reprocessing and is recorded as
    ``input_changed``. Motion resumes from the saved ``script.json``, so the
    original scene windows are preserved exactly.
    """
    job_dir = Path(job_dir).expanduser()
    rejection = jobs.resume_rejection(job_dir)
    if rejection:
        raise PipelineError(f"resume rejected: {rejection}")
    data = jobs.read_manifest(job_dir)
    mode = data.get("mode")
    log = get_logger("resume")

    if settings is None:
        settings = FeatureSettings.from_env()
    prev_fp = data.get("settings_fingerprint")
    cur_fp = jobs.settings_fingerprint(settings, mode=mode or "?")
    if prev_fp and cur_fp != prev_fp:
        log("settings changed since the last attempt — stages whose "
            "fingerprints differ will recompute")

    if mode in ("short", "longform"):
        src = data.get("source")
        if not src:
            raise PipelineError("resume rejected: manifest records no source input")
        src_path = Path(src)
        if not src_path.is_file():
            raise PipelineError(f"resume rejected: input no longer exists: {src_path}")
        out = Path(output) if output else Path(
            data.get("output") or str(src_path.with_suffix(".mp4")))
        work = Path(work_dir) if work_dir else job_dir.parent.parent
        common = dict(
            settings=settings, work_dir=work, job_dir=job_dir,
            subtitle_engine=settings.subtitle_engine,
            auto_reframe=settings.auto_reframe,
            clean_audio=settings.clean_audio,
            diarize=settings.diarize,
            asr_quality=settings.asr_quality,
            asr_backend=settings.asr_backend,
            reframe_stride=settings.reframe_stride,
            reframe_confidence=settings.reframe_confidence,
            reframe_model=settings.reframe_model,
            llm_url=settings.llm_url or None,
            cancel_event=cancel_event,
        )
        # RF-06 fidelity: re-run with the recorded planning parameters; the
        # original run recorded them in details.plan_params. Manifests from
        # before that change fall back to the format defaults (old behaviour).
        _pp = (data.get("details") or {}).get("plan_params") or {}
        if mode == "short":
            return run_short(
                src_path, out,
                fmt_name=_pp.get("fmt_name") or "short",
                target=_pp.get("target"),
                aspect=_pp.get("aspect"),
                note=_pp.get("note") or "",
                **common)
        return run_longform(
            src_path, out,
            fmt_name=_pp.get("fmt_name") or "longform",
            retain=_pp["retain"] if _pp.get("retain") is not None else 1.0,
            aspect=_pp.get("aspect"),
            note=_pp.get("note") or "",
            **common)

    if mode == "motion":
        script_path = job_dir / "script.json"
        if not script_path.is_file():
            raise PipelineError(
                "resume rejected: motion job has no script.json to resume from")
        try:
            script = motion._normalize_script(
                json.loads(script_path.read_text(encoding="utf-8")), assembled=True)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise PipelineError(
                f"resume rejected: unreadable script.json ({exc})") from exc
        out = Path(output) if output else Path(
            data.get("output") or str(job_dir / "motion.mp4"))
        work = Path(work_dir) if work_dir else job_dir.parent.parent
        details = data.get("details") or {}
        _vb = (details.get("voice") or {}).get("backend")
        voice_backend = {"ming-local": "ming-local", "windows-sapi": "windows",
                         "ming-tts": "ming"}.get(_vb)
        _strict = (details.get("duration") or {}).get("mode") == "strict"
        _hf = details.get("hyperframes") or {}
        return run_motion(
            "", out,
            script=script,
            target_seconds=(details.get("script") or {}).get("target_seconds", 30.0),
            job_dir=job_dir,
            work_dir=work,
            voice_backend=voice_backend,
            strict_duration=_strict,
            style=_hf.get("style"),
            theme=_hf.get("theme") or None,
            aspect=_hf.get("aspect") or "9:16",
            tts_url=getattr(settings, "tts_url", None) or None,
            llm_url=settings.llm_url or None,
            cancel_event=cancel_event,
        )

    raise PipelineError(f"resume rejected: unknown mode {mode!r}")
