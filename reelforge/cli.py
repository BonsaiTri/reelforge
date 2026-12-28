"""ReelForge CLI — thin parser/dispatch layer.

Command bodies live in reelforge.commands; one-command pipeline logic in
reelforge.pipeline. This file only defines argument parsing and dispatch
(target: under ~250 lines, PLAN §4).

Import discipline (Rev-18 Phase B/C gate): `--help`, `probe` and `render` must
not import torch, transformers, cv2 or numpy. So:

* `reelforge.commands` is imported *inside* `main()`, after parsing.
* Only lightweight stdlib-only modules are imported at module level.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys

from .config import ASR_BACKENDS, DEFAULT_ASR_MODEL, DIARIZATION_ENGINES

ASPECTS = ("source", "16:9", "9:16", "1:1", "4:5", "4:3")
MODES = ("short", "longform")
PROFILES = ("gaming", "talking", "generic", "vertical-short")
FORMATS = ("short", "recap", "longform")

#: Engine errors carry an actionable message (missing extra, unreachable LLM,
#: unreadable cache); print those without a traceback.
ENGINE_ERRORS = frozenset({"TranscribeError", "AlignmentError", "LLMError", "CacheError",
                           "CleanError", "DiarizationError", "HyperFramesError",
                           "ReframeError", "AssetError", "TtsError", "PipelineError", "MotionError",
                           "EncoderUnavailableError"})


def _add_analysis(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="input video")
    p.add_argument("--model", default=DEFAULT_ASR_MODEL, help=f"ASR model (default {DEFAULT_ASR_MODEL})")
    p.add_argument("--lang", default=None, help="force language, e.g. en")
    p.add_argument(
        "--profile", default="gaming", choices=PROFILES,
        help="signal weighting; 'vertical-short' implies short + auto-reframe",
    )
    p.add_argument("--candidates", type=int, default=24, help="ranked windows for short form")


def _add_features(p: argparse.ArgumentParser, *, audio: bool = True) -> None:
    """Rev-18 feature flags shared by the editing commands.

    Every flag defaults to ``None`` so the env layer (REELFORGE_*) and the
    user settings file (``reelforge config set``) are consulted when the flag
    is absent; only an explicit value overrides them.
    """
    p.add_argument("--preset", "--style", dest="preset", default=None,
                   help="caption/style preset: gaming-hud | doc-clean | shorts-punchy, or a path")
    p.add_argument("--asr-quality", default=None,
                   choices=("high", "balanced", "fast"),
                   help="ASR quality and alignment profile (default: env or balanced)")
    p.add_argument("--asr-backend", default=None,
                   choices=ASR_BACKENDS,
                   help="transcription backend (auto: faster-whisper unless an MLX model is requested; "
                        "env REELFORGE_ASR_BACKEND)")
    p.add_argument("--subtitle-engine", default=None, choices=("ass", "hyperframes"),
                   help="ass (libass, default) or hyperframes (Node + Chrome WebM overlays)")
    p.add_argument("--alignment", default="auto", choices=("auto", "fine", "coarse"),
                   help="force fine (wav2vec2 CTC, <=30ms) or coarse (model timestamps)")
    p.add_argument("--diarize", action=argparse.BooleanOptionalAction, default=None,
                   help="speaker diarization: --diarize / --no-diarize (default: env)")
    p.add_argument("--diarization-engine", default=None,
                   choices=DIARIZATION_ENGINES,
                   help="diarization engine (default: env or whisperx)")
    p.add_argument("--auto-reframe", action=argparse.BooleanOptionalAction, default=None,
                   help="track the subject and crop per frame (YOLO); --auto-reframe / --no-auto-reframe")
    p.add_argument("--reframe-stride", type=int, default=None,
                   help="auto-reframe detection stride in frames (default 15; higher = faster, less smooth)")
    p.add_argument("--reframe-confidence", type=float, default=None,
                   help="auto-reframe minimum detection confidence 0-1 (default 0.25)")
    p.add_argument("--reframe-model", default=None,
                   help="auto-reframe YOLO weights path (default: bundled yolov8n)")
    if audio:
        p.add_argument("--clean-audio", action=argparse.BooleanOptionalAction, default=None,
                       help="denoise the normalized 16 kHz WAV (DeepFilterNet); "
                            "--clean-audio / --no-clean-audio")
    p.add_argument("--llm", default=None, help="force an LLM endpoint (URL) instead of discovery")


def _add_render_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-captions", action="store_true")
    p.add_argument("--crf", type=int, default=18)
    from .engine.encoders import ENCODER_MODES
    p.add_argument("--encoder", default=None, choices=ENCODER_MODES,
                   help="video encoder: 'software' (libx264, default), 'auto' (first "
                        "probe-verified hardware encoder), or an explicit hardware name "
                        "(e.g. h264_nvenc). Hardware options are validated by a real "
                        "short encode, not a listing; an explicit one that fails errors "
                        "clearly unless --encoder-hw-fallback is set.")
    p.add_argument("--encoder-hw-fallback", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="with --encoder auto: allow falling back to software when no "
                        "hardware encoder probes cleanly (default: no fallback)")


def _add_vo(p: argparse.ArgumentParser) -> None:
    """Voice over: a plain-text script narrated by a served Ming TTS endpoint,
    with optional voice cloning from a reference clip (engine/tts.py)."""
    p.add_argument("--vo-script", default=None,
                   help="plain-text narration script (one segment per clip, placed in order)")
    p.add_argument("--vo-ref", default=None,
                   help="audio clip to clone the voice from (omit = the endpoint's default voice)")
    p.add_argument("--vo-mode", default="duck", choices=("duck", "mix", "replace"),
                   help="how the voice-over mixes with the original audio: duck (compress "
                        "under speech, default), mix (plain), or replace (voice-over only)")
    p.add_argument("--tts-url", default=None,
                   help="OpenAI-compatible TTS base URL (default: REELFORGE_TTS_URL or "
                        "~/.config/reelforge/tts.json)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="reelforge",
        description="Local-first video: raw footage in, finished edit out.",
    )
    p.add_argument("--version", action="version", version=_version())
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("run", help="one-command pipeline: plan + render (default)")
    sp.add_argument("file", help="input video")
    sp.add_argument("--mode", default="short", choices=MODES, help="short (default) | longform")
    sp.add_argument("-o", "--output", default=None, help="output mp4 (default <input-stem>.mp4)")
    sp.add_argument("--aspect", default=None, choices=ASPECTS)
    sp.add_argument("--model", default=DEFAULT_ASR_MODEL)
    sp.add_argument("--lang", default=None)
    sp.add_argument("--profile", default="gaming", choices=PROFILES,
                    help="content profile; 'vertical-short' implies --mode short "
                         "--auto-reframe --aspect 9:16")
    sp.add_argument("--target", type=float, default=None, help="short-form target seconds")
    sp.add_argument("--retain", type=float, default=None, help="longform retain ratio 0-1")
    sp.add_argument("--note", default="", help="extra instruction for the editor LLM")
    sp.add_argument("--dry-run", action="store_true", help="plan + write EDL only, no render")
    _add_features(sp)
    _add_render_opts(sp)
    sp.add_argument("--no-qa", action="store_true",
                    help="skip the automated QA gate (ship/no-ship verdict)")
    _add_vo(sp)
    sp.set_defaults(func="cmd_run")

    srz = sub.add_parser("resume",
                         help="re-queue an interrupted/failed/cancelled job "
                              "(explicit only — never automatic)")
    srz.add_argument("job_dir", help="job directory to resume (e.g. work/jobs/job-003)")
    srz.add_argument("-o", "--output", default=None, help="override the output mp4 path")
    srz.set_defaults(func="cmd_resume")

    sm = sub.add_parser("motion", help="prompt -> script -> motion graphic video (HyperFrames + Ming TTS)")
    sm.add_argument("prompt", help="what the film should be about (one or more sentences)")
    sm.add_argument("-o", "--output", default=None, help="output mp4 (default <work>/motion-<timestamp>.mp4)")
    sm.add_argument("--aspect", default="9:16", choices=("9:16", "16:9", "1:1", "4:5", "4:3"),
                    help="canvas — no 'source': generated film needs a fixed canvas")
    sm.add_argument("--target", type=float, default=30.0,
                    help="target runtime in seconds, at least 5 (default 30; no fixed maximum)")
    sm.add_argument("--style", default=None, choices=("ink", "ember", "teal", "paper", "violet"),
                    help="color palette (default: LLM picks)")
    sm.add_argument("--vo-ref", default=None,
                    help="audio clip to clone the voice from (Ming TTS); "
                         "omit = default voice")
    sm.add_argument("--tts-url", default=None,
                    help="OpenAI-compatible TTS base URL "
                         "(default: REELFORGE_TTS_URL / tts.json)")
    sm.add_argument("--llm-url", default=None,
                    help="OpenAI-compatible LLM base URL "
                         "(default: config/env discovery)")
    sm.add_argument("--dry-run", action="store_true",
                    help="write the LLM script + timing only, no TTS/render")
    sm.add_argument("--no-qa", action="store_true",
                    help="skip the automated QA gate (ship/no-ship verdict)")
    sm.set_defaults(func="cmd_motion")

    sp = sub.add_parser("probe", help="inspect a video")
    sp.add_argument("file")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func="cmd_probe")

    st = sub.add_parser("transcribe", help="speech to word-level timestamps")
    st.add_argument("file")
    st.add_argument("--model", default=DEFAULT_ASR_MODEL)
    st.add_argument("--lang", default=None)
    st.add_argument("--json", action="store_true")
    st.add_argument("--asr-backend", default=None,
                    choices=ASR_BACKENDS)
    st.add_argument("--asr-quality", default=None, choices=("high", "balanced", "fast"))
    st.add_argument("--alignment", default="auto", choices=("auto", "fine", "coarse"))
    st.add_argument('--diarize', action=argparse.BooleanOptionalAction, default=None)
    st.add_argument('--diarization-engine', choices=DIARIZATION_ENGINES)
    st.set_defaults(func="cmd_transcribe")

    sc = sub.add_parser("caption", help="word-level captions, styled and burned in")
    sc.add_argument("file")
    sc.add_argument("--model", default=DEFAULT_ASR_MODEL)
    sc.add_argument("--lang", default=None)
    sc.add_argument("-o", "--out", default=None, help="output mp4 (default <name>.captioned.mp4)")
    sc.add_argument("--font", default=None)
    sc.add_argument("--size-ratio", type=float, default=None, help="font size / frame height (0.048)")
    sc.add_argument("--max-chars", type=int, default=None, help="hard per-cue character cap (90)")
    sc.add_argument("--max-lines", type=int, default=None, help="caption lines per cue (2)")
    sc.add_argument("--margin-v", type=float, default=None, help="bottom margin / frame height (0.11)")
    sc.add_argument("--no-karaoke", action="store_true", help="static text, no per-word highlight")
    sc.add_argument("--uppercase", dest="uppercase", action="store_true", default=None)
    sc.add_argument("--no-uppercase", dest="uppercase", action="store_false")

    sc.add_argument("--no-burn", action="store_true", help="only write .ass/.srt")
    sc.add_argument("--x264-preset", default="medium")
    sc.add_argument("--list-cues", action="store_true")
    _add_features(sc, audio=False)
    sc.add_argument("--crf", type=int, default=18)
    sc.set_defaults(func="cmd_caption")

    analysis = argparse.ArgumentParser(add_help=False)
    _add_analysis(analysis)

    # `highlight` is exactly `edit --format short`; building both from one list
    # keeps their flags from drifting apart (they had already diverged once).
    for name, hlp in (
        ("edit", "auto-edit: plan an EDL and render a preview"),
        ("highlight", "alias for `edit --format short`"),
    ):
        se = sub.add_parser(name, parents=[analysis], help=hlp)
        se.add_argument("--format", default="short", choices=FORMATS, help=argparse.SUPPRESS)
        se.add_argument("--target", type=float, default=None, help="target runtime in seconds")
        se.add_argument("-o", "--preview", default=None, help="preview mp4 path")
        se.add_argument("--edl", default=None, help="where to write the EDL json")
        se.add_argument("--aspect", default=None, choices=ASPECTS)
        se.add_argument("--note", default="", help="extra instruction for the editor LLM")
        se.add_argument("--llm-concurrency", type=int, default=2, help="parallel block planning calls")
        se.add_argument("--trim-silence", default="auto", choices=("auto", "on", "off"),
                        help="remove dead air inside kept spans (auto: when speech > 55%%)")
        _add_features(se)
        _add_render_opts(se)
        se.set_defaults(func="cmd_edit")

    sr = sub.add_parser("render", help="render (or re-render) an EDL at full quality")
    sr.add_argument("edl", help="EDL json from `reelforge edit` or `reelforge run`")
    sr.add_argument("-o", "--out", required=True, help="output mp4")
    sr.add_argument("--source", default=None, help="override the source video path")
    sr.add_argument("--aspect", default=None, choices=ASPECTS)
    sr.add_argument("--model", default=DEFAULT_ASR_MODEL)
    sr.add_argument("--lang", default=None)
    sr.add_argument("--no-loudnorm", action="store_true")
    _add_features(sr)
    _add_render_opts(sr)
    sr.add_argument("--no-qa", action="store_true",
                    help="skip the automated QA gate (ship/no-ship verdict)")
    _add_vo(sr)
    sr.set_defaults(func="cmd_render")

    sca = sub.add_parser("candidates", help="show ranked clip windows (short form, no LLM)",
                         parents=[analysis])
    sca.set_defaults(func="cmd_candidates")

    scache = sub.add_parser("cache",
                            help="cache accounting + retention sweep "
                                 "(evicts only recreatable entries)")
    scache.add_argument("--dry-run", action="store_true",
                        help="preview reclaimable bytes without deleting")
    scache.set_defaults(func="cmd_cache")

    sb = sub.add_parser("bench", help="reproducible performance benchmark suite (RF-10)")
    sb.add_argument("--workloads", default="",
                    help="comma-separated workload ids, e.g. B1,B5 (default: all B1..B9)")
    sb.add_argument("--samples", type=int, default=None,
                    help="samples per workload (default: per-workload counts; disclosed)")
    sb.add_argument("--out", default="bench-results",
                    help="output directory for results.json/results.csv/REPORT.md")
    sb.add_argument("--label", default=None,
                    help="run label (default: timestamped)")
    sb.add_argument("--live", action="store_true",
                    help="use real provider discovery instead of deterministic stubs (disclosed in results)")
    sb.set_defaults(func="cmd_bench")

    sq = sub.add_parser("qa", help="automated QA gate on a rendered MP4 (ship/no-ship verdict)")
    sq.add_argument("file", help="rendered MP4 to gate")
    sq.add_argument("--edl", default=None, metavar="PATH",
                    help="EDL JSON to purity-scan (hook/title/clips/sections)")
    sq.add_argument("--target-lufs", type=float, default=-14.0)
    sq.add_argument("--tol-lufs", type=float, default=0.7)
    sq.add_argument("--samples", type=int, default=None,
                    help="accent frame grabs (default: 3 when --accent is given, else 0)")
    sq.add_argument("--accent", default=None, metavar="HEX",
                    help="accent colour for the pixel check, e.g. #F2A541 (default: hyper-video amber)")
    sq.add_argument("--no-purity", action="store_true",
                    help="skip the review-marker purity scan")
    sq.add_argument("--report", default=None, metavar="PATH",
                    help="write the QA report JSON here")
    sq.add_argument("--quiet", action="store_true", help="only the verdict line")
    sq.set_defaults(func="cmd_qa")

    srev = sub.add_parser("review", help="editorial review of a rendered video (advisory; RF-15)")
    srev.add_argument("file", help="rendered video (must exist when QA mirror is on)")
    srev.add_argument("--edl", default=None, metavar="PATH",
                      help="EDL JSON (default: <video-stem>.edl.json beside the video)")
    srev.add_argument("--report", default=None, metavar="PATH",
                      help="write the editorial report JSON here (default: <edl-stem>.editorial.json)")
    srev.add_argument("--llm-url", default=None,
                      help="OpenAI-compatible endpoint for the model rubric (advisory only)")
    srev.add_argument("--no-qa", action="store_true",
                      help="skip the technical QA mirror (runtime dimension = missing evidence)")
    srev.set_defaults(func="cmd_review")

    sd = sub.add_parser("doctor", help="what this install can do, and how to fix gaps")
    sd.add_argument("--json", action="store_true")
    sd.set_defaults(func="cmd_doctor")

    spf = sub.add_parser("preflight",
                         help="mode-aware readiness gate: what a run needs before synthesis/render (RF-19)")
    spf.add_argument("--json", action="store_true", help="machine-readable output")
    spf.set_defaults(func="cmd_preflight")

    scf = sub.add_parser("config", help="show or edit persistent user settings")
    scf.add_argument("action", choices=("show", "set", "unset"))
    scf.add_argument("key", nargs="?")
    scf.add_argument("value", nargs="?")
    scf.set_defaults(func="cmd_config")

    stv = sub.add_parser("tts-voices",
                         help="Native Ming voice catalog (requires GET /voices; "
                              "does not verify audio transport)")
    stv.add_argument("--tts-url", default=None, help="TTS base URL (default: REELFORGE_TTS_URL or tts.json)")
    stv.set_defaults(func="cmd_tts_voices")

    sv = sub.add_parser("serve", help="local web job API (127.0.0.1 only)")
    sv.add_argument("--host", default="127.0.0.1", help="must be a loopback address")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--work", default=None, help="work directory (default: platform work dir)")
    sv.set_defaults(func="cmd_serve")

    sa = sub.add_parser("assets", help="local asset/SFX/meme library")
    sa.add_argument("action", nargs="?", default="list", choices=("list", "search", "path"),
                    help="list (default), search, or print the library path")
    sa.add_argument("query", nargs="*", help="search terms")
    sa.add_argument("--kind", default=None, choices=("audio", "video", "image"))
    sa.add_argument("--limit", type=int, default=20)
    sa.set_defaults(func="cmd_assets")

    return p


def _version() -> str:
    try:
        from importlib.metadata import version

        return f"reelforge {version('reelforge')}"
    except Exception:  # source checkout without egg-info
        from . import __version__
        return f"reelforge {__version__}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Commands pull in the engine stack; keep that off the --help/probe path.
    commands = importlib.import_module("reelforge.commands")
    func = getattr(commands, args.func)

    from .pipeline import Cancelled

    try:
        return func(args)
    except Cancelled:
        print("\ninterrupted — job marked interrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # ff.FFError and friends
        name = exc.__class__.__name__
        if name == "FFError":
            print(f"ffmpeg error: {exc}", file=sys.stderr)
            return 1
        # A missing extra or an unreachable endpoint is user-facing: don't bury
        # the one actionable sentence in 30 lines of traceback.
        if name in ENGINE_ERRORS:
            print(f"error: {exc}", file=sys.stderr)
            if os.environ.get("REELFORGE_TRACEBACK") == "1":
                raise
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
