"""Phase H1: speaker diarization for Whisper transcripts.

Whisper gives word-level text and timing but no speaker labels. `--diarize`
aligns those words onto diarization segments from WhisperX (which wraps
pyannote) and returns **speaker turns**: contiguous runs of one speaker.

Honesty rules that shape this module:

* a word only gets a speaker when a real diarization segment covers it,
* gaps are interpolated to the nearest covering segment (a word straddling a
  boundary goes to the speaker it overlaps most),
* when WhisperX/pyannote or the HF token is missing, the report says so
  (`status="no-diarizer"`) and the transcript is left untouched — we never
  invent "Speaker 1 / Speaker 2" from silence.

The heavy imports live inside functions: importing this module is free.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .cache import Cache
from .interfaces import Transcript, Word

STATUS_OK = "ok"
STATUS_DISABLED = "disabled"
STATUS_NO_DIARIZER = "no-diarizer"
STATUS_NO_TOKEN = "no-token"
STATUS_NO_AUDIO = "no-audio"
STATUS_FAILED = "failed"

DEFAULT_ENGINE = "whisperx"


class DiarizationError(RuntimeError):
    """Diarization was requested and failed in a way worth surfacing."""


@dataclass(frozen=True)
class Turn:
    """One contiguous speaker segment."""

    start: float
    end: float
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def as_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "speaker": self.speaker}


@dataclass(frozen=True)
class DiarizationReport:
    status: str
    turns: tuple[Turn, ...] = ()
    engine: str = DEFAULT_ENGINE
    reason: str = ""
    speakers: tuple[str, ...] = ()
    runtime: str = ''

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK and bool(self.turns)

    @property
    def multi_speaker(self) -> bool:
        return len({t.speaker for t in self.turns if t.speaker}) > 1

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "engine": self.engine,
            "reason": self.reason,
            "speakers": list(self.speakers),
            "turns": [t.as_dict() for t in self.turns],
            **({'runtime': self.runtime} if self.runtime else {}),
        }


# --------------------------------------------------------------------------
# pure logic
# --------------------------------------------------------------------------
def normalise_turns(raw: Iterable) -> tuple[Turn, ...]:
    """Accept (start, end, speaker) tuples, dicts or objects; sort + merge."""
    turns: list[Turn] = []
    for item in raw:
        if isinstance(item, dict):
            start, end = float(item.get("start", 0.0)), float(item.get("end", 0.0))
            speaker = item.get("speaker")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            start, end = float(item[0]), float(item[1])
            speaker = str(item[2]) if len(item) > 2 else None
        else:
            start = float(getattr(item, "start", 0.0))
            end = float(getattr(item, "end", 0.0))
            speaker = getattr(item, "speaker", None)
        if end > start:
            turns.append(Turn(start, end, str(speaker) if speaker else None))
    turns.sort(key=lambda t: t.start)

    merged: list[Turn] = []
    for turn in turns:
        if merged and merged[-1].speaker == turn.speaker and turn.start - merged[-1].end <= 0.05:
            prev = merged[-1]
            merged[-1] = Turn(prev.start, max(prev.end, turn.end), prev.speaker)
        else:
            merged.append(turn)
    return tuple(merged)


def speaker_at(turns: Sequence[Turn], start: float, end: float, *, nearest_gap=True) -> str | None:
    """Speaker whose segment overlaps [start, end] the most, else the nearest."""
    if not turns:
        return None
    best: tuple[float, str | None] = (-1.0, None)
    for turn in turns:
        overlap = min(end, turn.end) - max(start, turn.start)
        if overlap > best[0]:
            best = (overlap, turn.speaker)
    if best[0] > 0:
        return best[1]
    if not nearest_gap:
        return None
    mid = (start + end) / 2.0
    nearest = min(turns, key=lambda t: abs((t.start + t.end) / 2.0 - mid))
    return nearest.speaker


def assign_speakers(words: Sequence[Word], turns: Sequence[Turn], *, nearest_gap=True) -> tuple[Word, ...]:
    """Attach a speaker per word, carrying `provenance` forward.

    Speaker identity rides on the word's `provenance` suffix so the frozen
    `Word` shape stays unchanged: ``measured@S1``. Captions only strip it when
    they want to, and the manifest keeps the truth.
    """
    if not turns:
        return tuple(words)
    out: list[Word] = []
    for w in words:
        spk = speaker_at(turns, w.start, w.end, nearest_gap=nearest_gap)
        if spk is None:
            out.append(w)
        else:
            prov = w.provenance.split("@", 1)[0]
            out.append(replace(w, provenance=f"{prov}@{spk}"))
    return tuple(out)


def turns_from_words(words: Sequence[Word]) -> tuple[Turn, ...]:
    """Collapse words into speaker turns using the `@speaker` provenance tag."""
    turns: list[Turn] = []
    current: tuple[str | None, float, float] | None = None
    for w in words:
        spk = w.provenance.split("@", 1)[1] if "@" in w.provenance else None
        if current and current[0] == spk:
            current = (spk, current[1], max(current[2], w.end))
        else:
            if current:
                turns.append(Turn(current[1], current[2], current[0]))
            current = (spk, w.start, w.end)
    if current:
        turns.append(Turn(current[1], current[2], current[0]))
    return tuple(turns)


def with_speakers(transcript: Transcript, report: DiarizationReport) -> Transcript:
    """Return a new transcript carrying diarized words (no-op on failure)."""
    if not report.ok:
        return transcript
    return replace(
        transcript,
        words=assign_speakers(transcript.words, report.turns, nearest_gap=report.engine != 'sortformer'),
        alignment={**(transcript.alignment or {}), "diarization": report.as_dict()},
    )


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------
def diarizer_available(engine: str = DEFAULT_ENGINE) -> tuple[bool, str]:
    if engine == "none":
        return False, "diarization disabled"
    if engine == 'sortformer':
        from ..model_store import status

        model = status(engine)
        if not model['runtime']:
            return False, 'Sortformer requires the portable ONNX stack (Profile C)'
        if not model['installed']:
            return False, 'Install Sortformer via Settings or import a verified local snapshot'
        return True, ''
    if engine not in ('whisperx', 'pyannote'):
        return False, f'Unknown diarization engine: {engine}'
    module = "whisperx" if engine == "whisperx" else "pyannote.audio"
    try:
        __import__(module.split(".")[0])
    except ImportError:
        return False, f"{engine} not installed — pip install reelforge[diarize]"
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        return False, f"{STATUS_NO_TOKEN}: set HF_TOKEN for the pyannote weights"
    return True, ""


def diarize(
    audio: str | Path,
    *,
    engine: str = DEFAULT_ENGINE,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    device: str = "cpu",
    timeout: float = 1800.0,
    runner=None,
) -> DiarizationReport:
    """Run diarization over a normalized WAV; degrade instead of raising."""
    audio = Path(audio).expanduser()
    if not audio.is_file():
        return DiarizationReport(STATUS_NO_AUDIO, engine=engine, reason=f"audio not found: {audio}")
    if runner is not None:  # injected in tests
        try:
            raw = runner(audio)
        except DiarizationError as exc:
            return DiarizationReport(STATUS_FAILED, engine=engine, reason=str(exc))
        except Exception as exc:  # noqa: BLE001 - injected runners may raise anything
            return DiarizationReport(
                STATUS_FAILED, engine=engine, reason=f"{type(exc).__name__}: {exc}"
            )
        turns = normalise_turns(raw)
        speakers = tuple(sorted({t.speaker for t in turns if t.speaker}))
        status = STATUS_OK if turns else STATUS_FAILED
        reason = "" if turns else "diarizer returned no segments"
        return DiarizationReport(status, turns, engine=engine, reason=reason, speakers=speakers)

    ok, reason = diarizer_available(engine)
    if not ok:
        return DiarizationReport(
            STATUS_NO_TOKEN if reason.startswith(STATUS_NO_TOKEN) else STATUS_NO_DIARIZER,
            engine=engine,
            reason=reason,
        )

    runtime = ''
    try:
        if engine == 'sortformer':
            from .sortformer import infer

            if min_speakers is not None or max_speakers is not None:
                raise DiarizationError('Sortformer detects up to four speakers; count hints are unsupported')
            rows, runtime = infer(audio)
        elif engine == "whisperx":  # pragma: no cover - optional dependency
            import whisperx

            # DiarizationPipeline loads its own ASR internally - the old
            # `model, meta = whisperx.load_model(...)` preload was both
            # pointless and broken (the installed whisperx returns a single
            # object, so the tuple unpack always raised TypeError).
            pipeline = whisperx.DiarizationPipeline(device=device)
            raw = pipeline(
                str(audio), min_speakers=min_speakers, max_speakers=max_speakers
            )
            rows = []
            for item in raw:
                rows.append(
                    {
                        "start": float(item["start"]),
                        "end": float(item["end"]),
                        "speaker": str(item.get("speaker", "SPEAKER_00")),
                    }
                )
        else:  # pragma: no cover - optional dependency
            # RF-19: the pyannote pipeline downloads a GATED model on first use.
            from . import network

            mode = network.current_mode()
            hf_cache = os.environ.get("REELFORGE_HF_CACHE") or None
            if not hf_cache:
                from .. import config as _cfg

                hf_cache = str(_cfg.default_hf_cache())
            if network.gate_blocks(
                mode, network.hf_model_provisioned("pyannote/speaker-diarization-3.1", hf_cache)
            ):
                raise DiarizationError(network.provisioning_remediation(
                    "pyannote diarization model (gated)", hf_cache,
                    "accept the model license on huggingface.co, set HF_TOKEN, and "
                    "provision it while online — or point REELFORGE_HF_CACHE at a "
                    "provisioned cache"))
            from pyannote.audio import Pipeline as PyannotePipeline

            pipe = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1", use_auth_token=os.environ.get("HF_TOKEN")
            )
            annotation = pipe(str(audio), min_speakers=min_speakers, max_speakers=max_speakers)
            rows = [
                {"start": float(seg.start), "end": float(seg.end), "speaker": str(label)}
                for seg, _track, label in annotation.itertracks(yield_label=True)
            ]
    except Exception as exc:  # pragma: no cover - optional dependency
        return DiarizationReport(STATUS_FAILED, engine=engine, reason=f"{type(exc).__name__}: {exc}")

    turns = normalise_turns(rows)
    if not turns:
        return DiarizationReport(STATUS_FAILED, engine=engine, reason="diarizer returned no segments")
    speakers = tuple(sorted({t.speaker for t in turns if t.speaker}))
    return DiarizationReport(STATUS_OK, turns, engine=engine, speakers=speakers, runtime=runtime)


def diarize_stage(
    transcript: Transcript,
    audio: str | Path,
    *,
    cache: Cache,
    engine: str = DEFAULT_ENGINE,
    enabled: bool = True,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    runner=None,
    log=None,
) -> tuple[Transcript, dict]:
    """Cache-aware pipeline hook. Returns `(transcript, report dict)`."""
    if not enabled:
        return transcript, DiarizationReport(STATUS_DISABLED, engine=engine,
                                             reason="--diarize not set").as_dict()

    audio_path = Path(audio).expanduser()
    if not audio_path.is_file():
        return transcript, DiarizationReport(
            STATUS_NO_AUDIO, engine=engine, reason=f"audio not found: {audio_path}"
        ).as_dict()

    cache_engine = engine
    if engine == 'sortformer':
        from .sortformer import identity

        cache_engine = identity()
    d = cache.dir_for(
        "diarize",
        {"src": cache.digest_file(audio_path), "engine": cache_engine,
         "min": min_speakers, "max": max_speakers, "v": 1},
    )
    out = d / "diarization.json"
    report: DiarizationReport | None = None
    if out.is_file():
        import json

        try:
            payload = json.loads(out.read_text(encoding="utf-8"))
            report = DiarizationReport(
                payload.get("status", STATUS_FAILED),
                normalise_turns(payload.get("turns") or ()),
                engine=payload.get("engine", engine),
                reason=payload.get("reason", ""),
                speakers=tuple(payload.get("speakers") or ()),
                runtime=payload.get('runtime', ''),
            )
        except (OSError, ValueError, TypeError):
            report = None  # a truncated write is a cache miss, not a crash
    if report is not None:
        if log:
            log("cache hit")
    else:
        report = diarize(
            audio, engine=engine, min_speakers=min_speakers, max_speakers=max_speakers, runner=runner
        )
        if report.ok:
            import json

            cache.write_atomic_text(out, json.dumps(report.as_dict(), indent=1) + "\n")
        if log:
            log(
                f"diarization {report.status}: {len(report.speakers)} speaker(s), "
                f"{len(report.turns)} turn(s)" + (f" ({report.reason})" if report.reason else "")
            )

    if not report.ok:
        return transcript, report.as_dict()
    return with_speakers(transcript, report), report.as_dict()
