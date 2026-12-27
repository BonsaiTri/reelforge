"""Phase H2: DeepFilterNet voice cleaning.

Background noise (fan hum, mechanical keyboard, room tone) is the single
biggest cause of bad captions and bad ASR. `--clean-audio` runs the normalized
16 kHz mono WAV through DeepFilterNet before transcription.

Contract:

* the input must already be the normalized 16 kHz mono PCM WAV (Phase C),
* the output keeps that exact format so downstream code cannot tell the
  difference except through `provenance`,
* a missing/failing cleaner is never fatal: the original audio is returned
  and the reason is recorded, because a noisy render beats no render.

`deep-filter` is the CLI shipped by `DeepFilterNet`; the Python API is used
when importable because it avoids a subprocess per stage.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .cache import Cache
from .media import NORMALIZED_CHANNELS, NORMALIZED_SAMPLE_RATE, wav_info

STATUS_OK = "ok"
STATUS_DISABLED = "disabled"
STATUS_NO_CLEANER = "no-cleaner"
STATUS_FAILED = "failed"
STATUS_NO_AUDIO = "no-audio"


class CleanError(RuntimeError):
    """Cleaning was requested and could not be performed at all."""


@dataclass(frozen=True)
class CleanReport:
    status: str
    path: Path
    reason: str = ""
    seconds: float = 0.0
    engine: str = "deepfilternet"

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "engine": self.engine,
            "reason": self.reason,
            "path": str(self.path),
            "seconds": round(self.seconds, 3),
        }


def _python_api():
    """Return `(df, enhance_fn)` when the DeepFilterNet python API is usable."""
    try:  # pragma: no cover - depends on the optional install
        from df import enhance, init_df  # type: ignore
    except Exception:
        return None
    return (enhance, init_df)


def cleaner_available() -> tuple[bool, str]:
    if _python_api() is not None:
        return True, "python-api"
    if shutil.which("deep-filter") or shutil.which("deepFilter"):
        return True, "cli"
    return False, "DeepFilterNet not installed — pip install reelforge[clean]"


def _validate(path: Path) -> str | None:
    """The cleaner only ever sees normalized audio; refuse anything else."""
    try:
        info = wav_info(path)
    except Exception as exc:
        return f"unreadable wav: {exc}"
    if int(info.get("rate", 0)) != NORMALIZED_SAMPLE_RATE:
        return f"expected {NORMALIZED_SAMPLE_RATE} Hz, got {info.get('rate')} Hz"
    if int(info.get("channels", 0)) != NORMALIZED_CHANNELS:
        return f"expected mono, got {info.get('channels')} channel(s)"
    return None


def clean_audio(
    audio: str | Path,
    out: str | Path,
    *,
    timeout: float = 600.0,
    runner=None,
) -> CleanReport:
    """Denoise one normalized WAV into `out`. Never raises for a missing stack."""
    audio = Path(audio).expanduser()
    out = Path(out).expanduser()
    if not audio.is_file():
        return CleanReport(STATUS_NO_AUDIO, audio, reason=f"audio not found: {audio}")
    problem = _validate(audio)
    if problem:
        return CleanReport(STATUS_FAILED, audio, reason=problem)

    out.parent.mkdir(parents=True, exist_ok=True)
    if runner is not None:  # injected in tests
        runner(audio, out)
        return CleanReport(STATUS_OK, out, engine="injected",
                           seconds=float(wav_info(out).get("seconds", 0.0)))

    api = _python_api()
    try:
        if api is not None:  # pragma: no cover - optional dependency
            import soundfile as sf
            import torch
            from df.io import resample

            from ..local_pack import denoiser, pack

            enhance, init_df = api
            folder = denoiser()
            if folder is None and pack() and (pack() / 'models.json').is_file():
                raise CleanError('Missing DeepFilterNet3 weights. Repair the offline pack.')
            # DeepFilterNet 0.5's logger shells out to Git for provenance and
            # raises if it isn't installed. Keep diagnostics in CleanReport.
            model, state, _ = init_df(
                model_base_dir=str(folder) if folder else None, log_level="NONE", log_file=None,
            )
            noisy, rate = sf.read(str(audio), dtype="float32", always_2d=False)
            if rate != NORMALIZED_SAMPLE_RATE:
                raise CleanError(f"DeepFilterNet got {rate} Hz audio")
            # The DF `enhance` API takes/returns torch Tensors of shape [C, T]
            # at its native 48 kHz, so resample 16 kHz -> 48 kHz, denoise,
            # then resample back to the normalized rate.
            t = torch.from_numpy(noisy).unsqueeze(0)
            enhanced = enhance(model, state, resample(t, rate, 48000))
            enhanced = resample(enhanced, 48000, rate)
            sf.write(str(out), enhanced.cpu().numpy().squeeze(0), NORMALIZED_SAMPLE_RATE, subtype="PCM_16")
        else:
            exe = shutil.which("deep-filter") or shutil.which("deepFilter")
            if not exe:
                return CleanReport(STATUS_NO_CLEANER, audio, reason=cleaner_available()[1])
            proc = subprocess.run(
                [exe, "--output-dir", str(out.parent), str(audio)],
                capture_output=True, text=True, timeout=timeout,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
                return CleanReport(STATUS_FAILED, audio, reason="deep-filter failed: " + " | ".join(tail))
            # The CLI names its output `<stem>_DeepFilterNet<N>.wav`; the exact
            # suffix varies by DeepFilterNet version. Prefer the expected name,
            # else adopt the most recently written wav in the dir (excluding the
            # input) so a version bump doesn't read as "no usable output".
            produced = out.parent / f"{audio.stem}_DeepFilterNet3.wav"
            if not produced.is_file():
                candidates = [
                    p for p in out.parent.glob("*.wav")
                    if p.is_file() and p != audio and p != out
                ]
                if candidates:
                    produced = max(candidates, key=lambda p: p.stat().st_mtime)
            if produced.is_file() and produced != out:
                shutil.move(str(produced), str(out))
    except subprocess.TimeoutExpired:
        return CleanReport(STATUS_FAILED, audio, reason=f"deep-filter timed out after {timeout:.0f}s")
    except Exception as exc:  # pragma: no cover - optional dependency failures
        return CleanReport(STATUS_FAILED, audio, reason=f"{type(exc).__name__}: {exc}")

    if not out.is_file() or out.stat().st_size < 1000:
        return CleanReport(STATUS_FAILED, audio, reason="cleaner produced no usable output")
    return CleanReport(STATUS_OK, out, seconds=float(wav_info(out).get("seconds", 0.0)))


def _is_readable_wav(path: Path) -> bool:
    """A truncated or zero-frame WAV is a cache miss, not a clean result."""
    import wave

    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() > 0
    except (OSError, EOFError, wave.Error):
        return False


def clean_stage(
    audio: str | Path,
    *,
    cache: Cache,
    enabled: bool = True,
    runner=None,
    log=None,
) -> CleanReport:
    """Cache-aware entry point used by the pipeline.

    The cache key is the *input fingerprint* plus the engine version, so the
    cleaned WAV is reused across runs and invalidated when the source changes.
    """
    audio = Path(audio).expanduser()
    if not enabled:
        return CleanReport(STATUS_DISABLED, audio, reason="--clean-audio not set")

    d = cache.dir_for(
        "cleanaudio",
        {
            "src": cache.fingerprint(audio),
            # the engine is part of the key: switching denoisers used to serve
            # the previous cleaner's output
            "engine": "deepfilternet",  # DeepFilterNet only
            "v": 2,
        },
    )
    out = d / "clean.wav"
    if out.is_file() and out.stat().st_size > 1000 and _is_readable_wav(out):
        if log:
            log("cache hit")
        return CleanReport(STATUS_OK, out, reason="cached")

    report = clean_audio(audio, out, runner=runner)
    if report.ok:
        cache.write_atomic_text(d / "clean.json", __import__("json").dumps(report.as_dict(), indent=1) + "\n")
        if log:
            log(f"cleaned {report.seconds:.1f}s of audio")
    elif log:
        log(f"clean skipped ({report.status}): {report.reason}")
    return report
