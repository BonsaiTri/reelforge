"""Reproducible performance benchmark suite (RF-10).

Design: docs/implementation/rf10-design.md. Protocol rules from the master
spec §RF-10:

- Same media hashes, presets, resolutions, encoder conditions and backend
  identities across baseline and candidate runs; every record carries the
  machine/build identity.
- Cold (fresh isolated cache root) and warm (known completed root) runs are
  separated; the user cache is never touched — every run uses its own
  ``REELFORGE_WORK`` root under the bench output dir.
- At least ``--samples`` (default per workload) equivalent samples per
  scenario; median + min/max reported; sample count disclosed; raw samples
  preserved in JSON.
- Determinism: synthetic FFmpeg fixtures + stub backends by default; render
  comparisons use a fixed EDL (no LLM in the loop). ``--live`` opts into
  real provider discovery and is disclosed in every record.
- Anything unmeasurable is recorded as ``"unmeasured"`` with a reason —
  never a guess.

Workloads: B1 short clip cold, B2 longform scaling, B3/B4 motion scripts,
B5 warm rerun, B6 one-scene change, B7 queued jobs, B8 hardware vs software
encode, B9 provider failure + resume.
"""
from __future__ import annotations

import array
import csv
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

from . import pipeline
from .build_info import get_build_info
from .engine import ffmpeg as ffmpeg_mod
from .engine import motion as motion_mod
from .engine import scheduler as sched_mod
from .engine import tts as tts_mod
from .engine.cache import Cache

BENCH_SCHEMA_VERSION = 1

#: Default sample counts. Heavy workloads default to 1 (disclosed in every
#: record); ``--samples`` overrides for all workloads.
WORKLOADS: dict[str, dict] = {
    "B1": {"name": "short talking clip, cold cache", "default_samples": 3},
    "B2": {"name": "longform stage scaling", "default_samples": 1},
    "B3": {"name": "motion pasted script (4 scenes)", "default_samples": 1},
    "B4": {"name": "motion long script (8 scenes)", "default_samples": 1},
    "B5": {"name": "warm rerun of B1", "default_samples": 3},
    "B6": {"name": "one-scene change, fixed EDL", "default_samples": 3},
    "B7": {"name": "3 queued jobs concurrent", "default_samples": 1},
    "B8": {"name": "hardware vs software encode", "default_samples": 3},
    "B9": {"name": "provider failure + resume", "default_samples": 3},
}

# Fixture sizes in seconds (module globals so tests can shrink them).
B1_SECONDS = 60
B2_SECONDS = 90
B3_SECONDS_TARGET = 30.0
B4_SECONDS_TARGET = 60.0
B7_SECONDS = 30

UNMEASURED = "unmeasured"


class BenchError(RuntimeError):
    """A benchmark could not be executed as specified."""


# --------------------------------------------------------------------------
# machine identity
# --------------------------------------------------------------------------
def _tool_version(binary: str | None, flag: str = "-version") -> str:
    if not binary:
        return UNMEASURED
    try:
        proc = ffmpeg_mod.run([binary, flag], timeout=20)
        first = (proc.stdout or proc.stderr or "").strip().splitlines()
        return first[0][:120] if first else UNMEASURED
    except Exception:
        return UNMEASURED


def _total_ram_bytes() -> int | None:
    """Physical RAM total, or None when the platform query fails."""
    try:
        if os.name == "nt":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MS()
            ms.dwLength = ctypes.sizeof(_MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullTotalPhys)
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def machine_report() -> dict:
    """Everything a comparison record must carry about the measuring machine."""
    gpu = sched_mod._gpu_usage()  # system-wide when an nvidia-smi probe works
    return {
        "build": get_build_info(),
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": _total_ram_bytes(),
        "ffmpeg": _tool_version(ffmpeg_mod.ffmpeg_bin()),
        "ffprobe": _tool_version(ffmpeg_mod.ffprobe_bin()),
        "gpu": gpu if gpu is not None else UNMEASURED,
        "scheduler_limits": dict(sched_mod.DEFAULT_LIMITS),
    }


# --------------------------------------------------------------------------
# fixtures and stub backends (deterministic, public, synthetic)
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def synth_clip(dest_dir: Path, name: str, seconds: float,
               width: int = 1280, height: int = 720) -> dict:
    """Generate a deterministic synthetic clip; record hash + size."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{name}.mp4"
    ffmpeg_mod.run(
        [
            ffmpeg_mod.ffmpeg_bin(), "-y", "-loglevel", "error",
            "-f", "lavfi", "-i",
            f"testsrc2=size={width}x{height}:rate=30:duration={seconds}",
            "-f", "lavfi", "-i",
            f"sine=frequency=440:sample_rate=48000:duration={seconds}",
            "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ],
        timeout=600,
    )
    return {
        "path": str(out),
        "sha256": sha256_file(out),
        "seconds": seconds,
        "bytes": out.stat().st_size,
        "width": width,
        "height": height,
    }


class BenchTranscriber:
    """Deterministic TranscribeBackend: fixed words covering ``seconds``."""

    name = "bench-stub"
    model_id = "bench-asr-v1"
    quality = "balanced"

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self.calls = 0

    def transcribe(self, audio_path, *, language=None):
        from .engine.interfaces import Transcript, Word

        self.calls += 1
        words = tuple(
            Word(f"w{i}", 0.1 + i * 0.55, 0.5 + i * 0.55, 0.99, "measured")
            for i in range(max(1, int(self._seconds / 0.55)))
        )
        return Transcript(
            language=language or "en",
            duration=self._seconds,
            words=words,
            segments=({"start": 0.1, "end": min(self._seconds - 0.1, 2.4),
                       "text": "bench transcript"},),
            path=Path(audio_path),
            backend=self.name,
            model=self.model_id,
        )


class BenchLLM:
    """Deterministic LLMBackend: fixed plan reply scaled to the source.

    ``fail_first`` injects a provider failure on the first ``complete`` call
    (B9); the next call succeeds — exactly the failure+resume scenario.
    """

    name = "bench-stub"

    def __init__(self, seconds: float, *, fail_first: int = 0,
                 target: float | None = None) -> None:
        self._seconds = seconds
        self._fail_first = fail_first
        self._target = target
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, prompt, *, model=None, temperature=0.0, **options) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        if self.calls <= self._fail_first:
            from .pipeline import PipelineError

            raise PipelineError("bench: injected provider failure (B9)")
        # Structural longform planning accepts an empty reply; short-form
        # needs an explicit clip plan inside the source duration AND within
        # the strict duration budget (run_short raises "duration target
        # unreachable" otherwise), so when a target is known the two stub
        # windows sum to exactly it.
        if self._target:
            half = self._target / 2.0
            clips = [
                {"start": 0.5, "end": 0.5 + half, "why": "bench window 1"},
                {"start": 0.5 + half + 1.0,
                 "end": 1.5 + self._target, "why": "bench window 2"},
            ]
        else:
            end = min(self._seconds - 1.0, 30.0)
            clips = [
                {"start": 0.5, "end": 0.5 + end / 2, "why": "bench window 1"},
                {"start": end / 2 + 1.0, "end": end, "why": "bench window 2"},
            ]
        return json.dumps({
            "hook": "bench hook",
            "clips": clips,
            "sections": [],
        })

    def json(self, messages, *, validate=None, **_kw):
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        obj = json.loads(self.complete(prompt))
        return validate(obj) if validate else obj


class _SilentTTS:
    """Tone TTS stub with the TTS interface — deterministic scene audio.

    Emits a low-level 440 Hz tone, NOT silence: silence measures -70 LUFS and
    fails the QA loudness gate, while the pipeline's own loudnorm chain brings
    a tone into the -14 LUFS profile (same approach as
    tests/integration/test_qa_audio.py). Used for motion workloads so
    composition render/mux/QA are measurable offline; provider-real TTS
    timing stays ``unmeasured`` (RF-14).
    """

    name = "bench-silent"

    def __init__(self, *args, **kwargs) -> None:
        pass

    def available(self) -> bool:
        return True

    def synthesize(self, text: str, path, **kwargs) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        seconds = max(0.5, len(text) / tts_mod.DEFAULT_CHARS_PER_SEC)
        rate, width = 16000, 2
        n = int(rate * seconds)
        amp = 16384  # ~0.5 full scale, 16-bit: loudnorm can pull it down to -14
        samples = array.array(
            "h", (int(amp * math.sin(2.0 * math.pi * 440.0 * i / rate))
                  for i in range(n)))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(width)
            wf.setframerate(rate)
            wf.writeframes(samples.tobytes())
        return path


def _patch_motion_tts(monkeypatches: list) -> None:
    """Point every motion voice branch at the silent stub (disclosed)."""
    for module_name, class_name in (
        ("reelforge.engine.tts", "TTS"),
        ("reelforge.engine.tts", "LocalMingTTS"),
        ("reelforge.engine.windows_voice", "WindowsVoiceSynthesizer"),
    ):
        import importlib

        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        original = getattr(module, class_name, None)
        if original is None:
            continue
        monkeypatches.append((module, class_name, original))
        setattr(module, class_name, _SilentTTS)


# --------------------------------------------------------------------------
# run context: isolation, fixtures, output probing
# --------------------------------------------------------------------------
@dataclass
class RunContext:
    out_dir: Path
    root: Path  # per-run private dir: fixtures, cache roots, outputs
    live: bool = False
    _fixtures: dict = field(default_factory=dict)
    monkeypatches: list = field(default_factory=list)

    def fixture(self, name: str, seconds: float) -> dict:
        if name not in self._fixtures:
            self._fixtures[name] = synth_clip(self.root / "fixtures", name, seconds)
        return self._fixtures[name]

    def cold_work(self, tag: str) -> Path:
        """Fresh isolated cache root (cold run) — never the user's cache."""
        d = self.root / "cache" / tag
        d.mkdir(parents=True, exist_ok=True)
        return d

    def output(self, name: str) -> Path:
        d = self.root / "outputs"
        d.mkdir(parents=True, exist_ok=True)
        return d / name


def probe_output(path: Path) -> dict:
    """ffprobe identity + correctness fields for a rendered file."""
    if not Path(path).is_file():
        return {"exists": False}
    p = Path(path)
    try:
        proc = ffmpeg_mod.run(
            [ffmpeg_mod.ffprobe_bin(), "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(p)],
            timeout=60,
        )
        info = json.loads(proc.stdout or "{}")
    except Exception:
        info = {}
    streams = info.get("streams", []) or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {}) or {}
    duration = None
    try:
        duration = float(fmt.get("duration") or (video or {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    size = p.stat().st_size
    return {
        "exists": True,
        "bytes": size,
        "duration_s": round(duration, 3) if duration else None,
        "width": (video or {}).get("width"),
        "height": (video or {}).get("height"),
        "video_codec": (video or {}).get("codec_name"),
        "has_audio": audio is not None,
        "bitrate_bps": round(size * 8 / duration) if duration else None,
    }


class _MemSampler:
    """Process-only peak memory sampler (labelled; RF-09 measurement scope)."""

    def __init__(self, interval: float = 0.25) -> None:
        self._interval = interval
        self._stop = threading.Event()
        self.peak = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            mem = sched_mod._process_memory_bytes()
            if mem:
                self.peak = max(self.peak, mem)
            self._stop.wait(self._interval)

    def __enter__(self) -> _MemSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def _manifest(job) -> dict:
    """Read the job manifest back (stage_times, details, status, qa)."""
    from . import jobs as jobs_mod

    return jobs_mod.read_manifest(job.job_dir) or {}


def _sample_base(ctx: RunContext, workload: str, sample: int) -> dict:
    sched = sched_mod.get_scheduler()
    return {
        "workload": workload,
        "sample": sample,
        "backends": "stub (deterministic)" if not ctx.live else "live (disclosed)",
        "scheduler_limits": {n: lane.limit for n, lane in sched.lanes.items()},
        "notes": [],
    }


# --------------------------------------------------------------------------
# workloads
# --------------------------------------------------------------------------
def _b1(ctx: RunContext, sample: int, *, work: Path | None = None,
         warm_of: str | None = None, out_tag: str | None = None) -> dict:
    """B1 short clip cold / B5 warm rerun of the exact same call.

    ``work`` pins the cache root so a warm rerun (B5) reuses the cold run's
    root — that is exactly what "warm" means (same completed cache).
    """
    rec = _sample_base(ctx, "B5" if warm_of else "B1", sample)
    clip = ctx.fixture("b1", B1_SECONDS)
    if work is None:
        work = ctx.cold_work(f"b1-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    llm = BenchLLM(B1_SECONDS, target=min(20.0, B1_SECONDS / 3))
    transcriber = BenchTranscriber(B1_SECONDS)
    out = ctx.output(f"{out_tag or rec['workload']}-{sample}.mp4")
    t0 = time.monotonic()
    try:
        with _MemSampler() as mem:
            edl, job = pipeline.run_short(
                clip["path"], out,
                transcriber=transcriber, llm=llm, work_dir=work,
                target=min(20.0, B1_SECONDS / 3), no_captions=True, quiet=True,
            )
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        manifest = _manifest(job)
        rec["stage_times"] = manifest.get("stage_times", {})
        rec["cache"] = Cache(work).stats()
        rec["llm_calls"] = llm.calls
        rec["asr_calls"] = transcriber.calls
        rec["output"] = probe_output(out)
        rec["qa_disposition"] = manifest.get("qa_disposition")
        rec["status"] = manifest.get("status")
        rec["peak_mem_bytes_process_only"] = mem.peak or None
        rec["fixture"] = {k: clip[k] for k in ("sha256", "seconds", "bytes")}
        if warm_of:
            rec["warm_of"] = warm_of
            rec["calls_avoided"] = {
                "asr": rec["asr_calls"],
                "llm": rec["llm_calls"],
                "cache_hits": rec["cache"]["hits"],
            }
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _b2(ctx: RunContext, sample: int) -> dict:
    """B2 longform: stage scaling on a longer source."""
    rec = _sample_base(ctx, "B2", sample)
    clip = ctx.fixture("b2", B2_SECONDS)
    work = ctx.cold_work(f"b2-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    llm = BenchLLM(B2_SECONDS)
    transcriber = BenchTranscriber(B2_SECONDS)
    out = ctx.output(f"B2-{sample}.mp4")
    t0 = time.monotonic()
    try:
        with _MemSampler() as mem:
            edl, job = pipeline.run_longform(
                clip["path"], out,
                transcriber=transcriber, llm=llm, work_dir=work,
                no_captions=True, quiet=True,
            )
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        manifest = _manifest(job)
        rec["status"] = manifest.get("status")
        rec["stage_times"] = manifest.get("stage_times", {})
        rec["cache"] = Cache(work).stats()
        rec["llm_calls"] = llm.calls
        rec["edl_clips"] = len(edl.clips)
        rec["edl_duration_s"] = round(edl.duration, 3)
        rec["output"] = probe_output(out)
        rec["qa_disposition"] = manifest.get("qa_disposition")
        rec["peak_mem_bytes_process_only"] = mem.peak or None
        rec["fixture"] = {k: clip[k] for k in ("sha256", "seconds", "bytes")}
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _motion_script(scenes: int) -> str:
    """Size the fixture for the parser's character-based scene chunking."""
    text = "\n".join(
        f"Scene {i + 1} starts with a clear idea in plain words and gives the viewer one example "
        "to help them remember what they just learned."
        for i in range(scenes)
    )
    if len(motion_mod.script_from_text(text).scenes) != scenes:
        raise BenchError(f"Motion fixture no longer produces {scenes} scenes")
    return text


def _b3_b4(ctx: RunContext, workload: str, sample: int, scenes: int,
            target: float) -> dict:
    """B3/B4 motion workloads with the silent TTS stub (patched by caller)."""
    rec = _sample_base(ctx, workload, sample)
    rec["tts_synthesis"] = {
        "status": UNMEASURED,
        "reason": "no TTS provider reachable; silent stub used for determinism (RF-14)",
    }
    work = ctx.cold_work(f"{workload.lower()}-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    out = ctx.output(f"{workload}-{sample}.mp4")
    t0 = time.monotonic()
    try:
        ok, detail = motion_mod.prerequisites()
        if not ok:
            rec["wall_s"] = None
            rec["status"] = "unmeasured"
            rec["notes"].append(f"hyperframes prerequisites not met: {detail}")
            return rec
        with _MemSampler() as mem:
            _, job = pipeline.run_motion(
                "", out,
                script_text=_motion_script(scenes),
                target_seconds=target,
                work_dir=work, quiet=True,
            )
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        manifest = _manifest(job)
        rec["stage_times"] = manifest.get("stage_times", {})
        rec["cache"] = Cache(work).stats()
        rec["output"] = probe_output(out)
        rec["qa_disposition"] = manifest.get("qa_disposition")
        rec["status"] = manifest.get("status")
        rec["scenes"] = (manifest.get("details") or {}).get("script", {}).get("scenes")
        if rec["scenes"] != scenes:
            rec["status"] = "failed"
            rec["notes"].append(f"Expected {scenes} scenes, rendered {rec['scenes']}")
        rec["peak_mem_bytes_process_only"] = mem.peak or None
        rec["peak_disk_cache_bytes"] = rec["cache"]["bytes"]
        rec["film_duration_s"] = (manifest.get("details") or {}).get(
            "duration", {}).get("planned_seconds")
    except Exception as exc:
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        rec["status"] = "failed"
        rec["notes"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _fixed_edl(ctx: RunContext, name: str, seconds: float) -> Path:
    """A deterministic EDL over the fixture — no LLM in render comparisons."""
    from . import edl as edl_mod

    clip = ctx.fixture(name, seconds)
    edl = edl_mod.Edl(
        source={"path": clip["path"], "width": clip["width"],
                "height": clip["height"], "duration": seconds},
        clips=tuple(
            edl_mod.Clip(start=i * 10.0, end=i * 10.0 + 10.0) for i in range(3)
        ),
        mode="short",
    )
    path = ctx.root / "edls" / f"{name}.edl.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    edl.save(path)
    return path


def _part_file_state(cache: Cache) -> dict[str, tuple[int, int]]:
    """(mtime_ns, size) of every file under render-part cache entries.

    Used by B6 to count which cached clip parts a changed EDL actually
    rewrote — the instance hit/miss counters do not see render-part reuse
    because it is served through the class-level ``Cache.hit``.
    """
    state: dict[str, tuple[int, int]] = {}
    for d in cache.root.glob("render-part-*"):
        for p in d.rglob("*"):
            if p.is_file():
                try:
                    st = p.stat()
                except OSError:
                    continue
                state[str(p)] = (st.st_mtime_ns, st.st_size)
    return state


def _b6(ctx: RunContext, sample: int) -> dict:
    """B6 change one independent scene: regenerated dependency count."""
    rec = _sample_base(ctx, "B6", sample)
    seconds = 40
    edl_path = _fixed_edl(ctx, "b6", seconds)
    work = ctx.cold_work(f"b6-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    cache = Cache(work)
    out1 = ctx.output(f"B6-{sample}-base.mp4")
    try:
        t0 = time.monotonic()
        pipeline.render_from_edl(edl_path, out1, work_dir=work, quiet=True,
                                 no_captions=True)
        rec["wall_s_base"] = round(time.monotonic() - t0, 3)
        parts_before = _part_file_state(cache)
        # Change ONE clip (scene 2 end time) — the other two must stay cached.
        from . import edl as edl_mod

        edl = edl_mod.Edl.load(edl_path)
        clips = list(edl.clips)
        # Extend the LAST clip: keeping earlier windows untouched means the
        # other two parts stay cache-valid, and no overlap is introduced
        # (edl.from_obj rejects overlapping clips).
        clips[-1] = edl_mod.Clip(start=clips[-1].start, end=clips[-1].end + 2.0)
        changed = edl_mod.Edl(source=dict(edl.source), clips=tuple(clips))
        changed_path = ctx.root / "edls" / f"b6-{sample}-changed.edl.json"
        changed.save(changed_path)
        out2 = ctx.output(f"B6-{sample}-changed.mp4")
        t0 = time.monotonic()
        pipeline.render_from_edl(changed_path, out2, work_dir=work,
                                 quiet=True, no_captions=True)
        rec["wall_s_changed"] = round(time.monotonic() - t0, 3)
        parts_after = _part_file_state(cache)
        # Render parts are served through Cache.hit (class-level, not counted
        # in instance stats), so the instance miss delta is blind to them:
        # regenerated dependencies are measured by watching which cached part
        # files the changed run actually rewrote.
        rec["regenerated_dependencies"] = sum(
            1 for k, v in parts_after.items() if parts_before.get(k) != v)
        after = cache.stats()
        rec["output_base"] = probe_output(out1)
        rec["output_changed"] = probe_output(out2)
        rec["cache"] = after
        rec["status"] = (
            "completed"
            if rec["output_base"].get("exists") and rec["output_changed"].get("exists")
            else "failed"
        )
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _b7(ctx: RunContext, sample: int) -> dict:
    """B7 three queued jobs: throughput, queue delay, peak memory."""
    rec = _sample_base(ctx, "B7", sample)
    clip = ctx.fixture("b7", B7_SECONDS)
    work = ctx.cold_work("b7")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    results: list[dict] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        out = ctx.output(f"B7-{sample}-{i}.mp4")
        t0 = time.monotonic()
        _, job = pipeline.run_short(
            clip["path"], out,
            transcriber=BenchTranscriber(B7_SECONDS),
            llm=BenchLLM(B7_SECONDS, target=min(10.0, B7_SECONDS / 3)), work_dir=work,
            target=min(10.0, B7_SECONDS / 3), no_captions=True, quiet=True,
        )
        with lock:
            results.append({"i": i, "wall_s": round(time.monotonic() - t0, 3)})

    threads = [threading.Thread(target=one, args=(i,)) for i in range(3)]
    t0 = time.monotonic()
    try:
        with _MemSampler() as mem:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=600)
        rec["wall_s_total"] = round(time.monotonic() - t0, 3)
        rec["jobs"] = sorted(results, key=lambda r: r["i"])
        rec["throughput_jobs_per_s"] = round(
            len(results) / rec["wall_s_total"], 4) if results and rec["wall_s_total"] else None
        snap = sched_mod.get_scheduler().snapshot()
        rec["queue_delay_ms_max_by_lane"] = {
            name: lane["queue_wait_ms_max"] for name, lane in snap["lanes"].items()
        }
        rec["peak_mem_bytes_process_only"] = mem.peak or None
        rec["completed"] = len(results)
        rec["status"] = (
            "completed" if len(results) == 3
            else ("partial" if results else "failed")
        )
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _b8(ctx: RunContext, sample: int) -> dict:
    """B8 hardware vs software encode: latency, size/bitrate, fidelity."""
    rec = _sample_base(ctx, "B8", sample)
    seconds = 40
    edl_path = _fixed_edl(ctx, "b8", seconds)
    work = ctx.cold_work(f"b8-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    prev_encoder_env = os.environ.get("REELFORGE_ENCODER")
    os.environ["REELFORGE_WORK"] = str(work)
    modes: dict[str, dict] = {}
    try:
        for mode in ("software", "auto"):
            os.environ["REELFORGE_ENCODER"] = mode
            out = ctx.output(f"B8-{sample}-{mode}.mp4")
            t0 = time.monotonic()
            pipeline.render_from_edl(edl_path, out, work_dir=work,
                                     quiet=True, no_captions=True)
            wall = round(time.monotonic() - t0, 3)
            info = probe_output(out)
            info["wall_s"] = wall
            modes[mode] = info
        rec["modes"] = modes
        sw, hw = modes["software"], modes["auto"]
        rec["latency_ratio_hw_vs_sw"] = (
            round(hw["wall_s"] / sw["wall_s"], 3)
            if sw.get("wall_s") and hw.get("wall_s") else None
        )
        # Fidelity gate: a speed win is meaningless if output is shorter,
        # missing audio or corrupted.
        rec["fidelity_ok"] = bool(
            sw.get("exists") and hw.get("exists")
            and sw.get("duration_s") and hw.get("duration_s")
            and abs(sw["duration_s"] - hw["duration_s"]) < 0.5
            and sw.get("has_audio") and hw.get("has_audio")
        )
        rec["status"] = "completed" if rec["fidelity_ok"] else "failed"
        rec["cache"] = Cache(work).stats()
    finally:
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
        if prev_encoder_env is None:
            os.environ.pop("REELFORGE_ENCODER", None)
        else:
            os.environ["REELFORGE_ENCODER"] = prev_encoder_env
    return rec


def _b9(ctx: RunContext, sample: int) -> dict:
    """B9 provider failure + resume: recovery time, attempts, preserved stages."""
    rec = _sample_base(ctx, "B9", sample)
    clip = ctx.fixture("b9", B1_SECONDS)
    work = ctx.cold_work(f"b9-{sample}")
    prev_work_env = os.environ.get("REELFORGE_WORK")
    os.environ["REELFORGE_WORK"] = str(work)
    out = ctx.output(f"B9-{sample}.mp4")

    real_run_short = pipeline.run_short

    def _run_with_stubs(*args, **kwargs):
        kwargs.setdefault("transcriber", BenchTranscriber(B1_SECONDS))
        kwargs.setdefault("llm", BenchLLM(B1_SECONDS, target=min(20.0, B1_SECONDS / 3)))
        return real_run_short(*args, **kwargs)

    try:
        # 1. Fail at the plan stage (stub LLM injects one provider failure).
        failing_llm = BenchLLM(B1_SECONDS, fail_first=1,
                               target=min(20.0, B1_SECONDS / 3))
        t0 = time.monotonic()
        try:
            _, job = pipeline.run_short(
                clip["path"], out,
                transcriber=BenchTranscriber(B1_SECONDS), llm=failing_llm,
                work_dir=work, target=min(20.0, B1_SECONDS / 3),
                no_captions=True, quiet=True,
            )
        except Exception as exc:
            rec["failure"] = f"{type(exc).__name__}: {exc}"
        rec["wall_s_fail"] = round(time.monotonic() - t0, 3)
        # Find the failed job manifest.
        manifests = sorted(work.rglob("manifest.json"))
        if not manifests:
            rec["status"] = "unmeasured"
            rec["notes"].append("no job manifest found after the failed run")
            return rec
        job_dir = manifests[-1].parent
        manifest = _manifest_from_dir(job_dir)
        rec["stages_preserved_before_failure"] = manifest.get("completed_stages", [])
        rec["attempts_before_resume"] = manifest.get("attempts")
        # 2. Explicit resume with the working stubs injected.
        pipeline.run_short = _run_with_stubs
        t0 = time.monotonic()
        try:
            _, job2 = pipeline.resume_job(job_dir, work_dir=work)
            rec["status"] = _manifest_from_dir(job_dir).get("status")
        except Exception as exc:
            rec["status"] = "resume-failed"
            rec["notes"].append(f"resume: {type(exc).__name__}: {exc}")
        rec["wall_s_resume"] = round(time.monotonic() - t0, 3)
        manifest2 = _manifest_from_dir(job_dir)
        rec["attempts_after_resume"] = manifest2.get("attempts")
        rec["cache"] = Cache(work).stats()
        rec["recovery_wall_s_total"] = round(
            rec["wall_s_fail"] + rec["wall_s_resume"], 3)
    finally:
        pipeline.run_short = real_run_short
        if prev_work_env is None:
            os.environ.pop("REELFORGE_WORK", None)
        else:
            os.environ["REELFORGE_WORK"] = prev_work_env
    return rec


def _manifest_from_dir(job_dir: Path) -> dict:
    from . import jobs as jobs_mod

    return jobs_mod.read_manifest(Path(job_dir)) or {}


_WORKLOAD_FUNCS = {
    "B1": lambda ctx, s: _b1(ctx, s),
    "B2": lambda ctx, s: _b2(ctx, s),
    "B3": lambda ctx, s: _b3_b4(ctx, "B3", s, 4, B3_SECONDS_TARGET),
    "B4": lambda ctx, s: _b3_b4(ctx, "B4", s, 8, B4_SECONDS_TARGET),
    "B5": lambda ctx, s: _b5(ctx, s),
    "B6": lambda ctx, s: _b6(ctx, s),
    "B7": lambda ctx, s: _b7(ctx, s),
    "B8": lambda ctx, s: _b8(ctx, s),
    "B9": lambda ctx, s: _b9(ctx, s),
}


def _b5(ctx: RunContext, sample: int) -> dict:
    """B5: cold B1 run then the EXACT same call warm (shared cache root)."""
    work = ctx.cold_work(f"b5-{sample}")
    cold = _b1(ctx, sample, work=work, out_tag="B5-cold")
    cold["workload"] = "B1-cold"
    warm = _b1(ctx, sample, work=work, warm_of=f"b5-{sample}", out_tag="B5-warm")
    warm["workload"] = "B5"
    # B5 is reported as one record carrying both halves.
    rec = _sample_base(ctx, "B5", sample)
    rec["cold"] = cold
    rec["warm"] = warm
    rec["wall_s"] = warm.get("wall_s")
    rec["warm_wall_s"] = warm.get("wall_s")
    rec["cold_wall_s"] = cold.get("wall_s")
    rec["status"] = warm.get("status")
    # Honest accounting of what the warm rerun actually avoids: render work
    # is served from the clip cache; the injected ASR/LLM stubs still run
    # (they bypass engine/transcribe.py's ASR cache, and LLM planning has
    # no stage cache at all — a real gap, recorded here, not hidden).
    rec["calls_avoided"] = {
        "asr": max(0, (cold.get("asr_calls") or 0) - (warm.get("asr_calls") or 0)),
        "llm": max(0, (cold.get("llm_calls") or 0) - (warm.get("llm_calls") or 0)),
        "cache_hits_warm": warm.get("cache", {}).get("hits"),
        "wall_s_saved": (round((cold.get("wall_s") or 0.0)
                               - (warm.get("wall_s") or 0.0), 3)
                         if cold.get("wall_s") is not None
                         and warm.get("wall_s") is not None else None),
    }
    rec["cache_hits_warm"] = rec["calls_avoided"]["cache_hits_warm"]
    rec["notes"].append(
        "warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass "
        "the engine/transcribe.py ASR cache and LLM planning has no stage "
        "cache; render-part reuse is served via Cache.hit (not counted in "
        "the instance hit counter), so avoided work is measured as wall time"
    )
    rec["output"] = warm.get("output")
    return rec


# --------------------------------------------------------------------------
# aggregation and reporting
# --------------------------------------------------------------------------
def _numeric_metrics(rec: dict) -> dict[str, float]:
    """Flatten a sample record into comparable numeric metrics."""
    out: dict[str, float] = {}
    for key in ("wall_s", "wall_s_fail", "wall_s_resume", "wall_s_base",
                "wall_s_changed", "wall_s_total", "warm_wall_s", "cold_wall_s",
                "latency_ratio_hw_vs_sw", "throughput_jobs_per_s",
                "peak_mem_bytes_process_only"):
        value = rec.get(key)
        if isinstance(value, (int, float)):
            out[key] = float(value)
    for stage, secs in (rec.get("stage_times") or {}).items():
        if isinstance(secs, (int, float)):
            out[f"stage_{stage}_s"] = float(secs)
    for prefix in ("cache",):
        stats = rec.get(prefix) or {}
        for key in ("hits", "misses", "bytes"):
            if isinstance(stats.get(key), (int, float)):
                out[f"{prefix}_{key}"] = float(stats[key])
    for key in ("llm_calls", "asr_calls", "regenerated_dependencies",
                "cache_hits_warm"):
        value = rec.get(key)
        if isinstance(value, (int, float)):
            out[key] = float(value)
    return out


def aggregate(samples: list[dict]) -> dict:
    """Per-metric median + range + disclosed sample count."""
    metrics: dict[str, list[float]] = {}
    for rec in samples:
        for key, value in _numeric_metrics(rec).items():
            metrics.setdefault(key, []).append(value)
    agg = {}
    for key, values in sorted(metrics.items()):
        agg[key] = {
            "median": round(statistics.median(values), 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "n": len(values),
        }
    return {"metrics": agg, "samples": len(samples)}


def write_results(out_dir: Path, results: dict) -> dict[str, Path]:
    """Write results.json, results.csv and REPORT.md; return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["workload", "sample", "metric", "value"])
        for workload, block in results["workloads"].items():
            for rec in block["samples"]:
                for key, value in _numeric_metrics(rec).items():
                    writer.writerow([workload, rec.get("sample"), key, value])

    md_path = out_dir / "REPORT.md"
    lines = [
        "# Benchmark report",
        "",
        f"- Schema v{BENCH_SCHEMA_VERSION} · samples per workload disclosed below",
        f"- Machine: {results['machine']['os']} · CPU {results['machine']['cpu_count']}"
        f" · RAM {results['machine']['ram_total_bytes']}",
        f"- FFmpeg: {results['machine']['ffmpeg']}",
        f"- GPU: {results['machine']['gpu']}",
        f"- Build: {json.dumps(results['machine']['build'])}",
        "",
        "| Workload | Name | Samples | Key metrics (median [min–max]) |",
        "|---|---|---|---|",
    ]
    for workload, block in results["workloads"].items():
        agg = block["aggregate"]["metrics"]
        picks = []
        for key in ("wall_s", "wall_s_total", "wall_s_base", "wall_s_changed",
                    "wall_s_fail", "wall_s_resume", "recovery_wall_s_total",
                    "warm_wall_s", "latency_ratio_hw_vs_sw",
                    "throughput_jobs_per_s", "regenerated_dependencies"):
            if key in agg:
                a = agg[key]
                picks.append(f"{key} {a['median']} [{a['min']}–{a['max']}]")
        lines.append(
            f"| {workload} | {block['name']} | {block['aggregate']['samples']} "
            f"| {'; '.join(picks) or '—'} |"
        )
    lines += [
        "",
        "## Notes",
        "",
    ]
    for workload, block in results["workloads"].items():
        for rec in block["samples"]:
            for note in rec.get("notes", []):
                lines.append(f"- {workload} sample {rec.get('sample')}: {note}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "md": md_path}


def run_bench(workloads: list[str] | None = None, *, samples: int | None = None,
              out_dir: str | Path, label: str = "run", live: bool = False) -> dict:
    """Execute the benchmark suite and write machine-readable results."""
    unknown = [w for w in (workloads or []) if w not in WORKLOADS]
    if unknown:
        raise BenchError(f"unknown workload(s): {', '.join(unknown)}")
    selected = workloads or list(WORKLOADS)
    out_dir = Path(out_dir).expanduser()
    ctx = RunContext(out_dir=out_dir, root=out_dir / f"{label}-private", live=live)

    results: dict = {
        "schema_version": BENCH_SCHEMA_VERSION,
        "label": label,
        "live": live,
        "machine": machine_report(),
        "workloads": {},
    }
    patches: list[tuple] = []
    try:
        _patch_motion_tts(patches)
        for workload in selected:
            count = samples if samples is not None else WORKLOADS[workload]["default_samples"]
            block_samples = []
            for i in range(1, count + 1):
                try:
                    block_samples.append(_WORKLOAD_FUNCS[workload](ctx, i))
                except Exception as exc:
                    # One broken sample must not kill the whole suite: record
                    # the failure honestly and keep measuring.
                    rec = _sample_base(ctx, workload, i)
                    rec["status"] = "failed"
                    rec["notes"].append(f"{type(exc).__name__}: {exc}")
                    block_samples.append(rec)
            results["workloads"][workload] = {
                "name": WORKLOADS[workload]["name"],
                "samples": block_samples,
                "aggregate": aggregate(block_samples),
            }
    finally:
        for module, class_name, original in patches:
            setattr(module, class_name, original)
    paths = write_results(out_dir, results)
    results["outputs"] = {k: str(v) for k, v in paths.items()}
    return results
