"""ReelForge CLI — thin parser/dispatch layer.

Command bodies live in reelforge.commands; one-command pipeline logic in
reelforge.pipeline. This file only defines argument parsing and dispatch
(target: under ~250 lines, PLAN §4).
"""
from __future__ import annotations

import argparse
import sys

from . import commands as cmds
from .engine.render import ASPECTS
from .engine.transcribe import DEFAULT_MODEL
from .pipeline import Cancelled


def _add_analysis(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="input video")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"ASR model (default {DEFAULT_MODEL})")
    p.add_argument("--lang", default=None, help="force language, e.g. en")
    p.add_argument(
        "--profile", default="gaming", choices=("gaming", "talking", "generic"),
        help="signal weighting for short-form clip scoring (default gaming)",
    )
    p.add_argument("--candidates", type=int, default=24, help="ranked windows for short form")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="reelforge",
        description="Local-first video: raw footage in, finished edit out.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("run", help="one-command pipeline: plan + render (default)")
    sp.add_argument("file", help="input video")
    sp.add_argument("--mode", default="short", choices=("short", "longform"),
                    help="short = highlight (default); longform = full-video edit with chapters")
    sp.add_argument("-o", "--output", default=None, help="output mp4 (default <input-stem>.mp4)")
    sp.add_argument("--style", default=None, help="caption preset (defaults per mode)")
    sp.add_argument("--aspect", default=None, choices=tuple(ASPECTS))
    sp.add_argument("--model", default=DEFAULT_MODEL)
    sp.add_argument("--lang", default=None)
    sp.add_argument("--profile", default="gaming", choices=("gaming", "talking", "generic"))
    sp.add_argument("--target", type=float, default=None, help="short-form target runtime (seconds)")
    sp.add_argument("--retain", type=float, default=None, help="longform retain ratio 0-1")
    sp.add_argument("--note", default="", help="extra instruction for the editor LLM")
    sp.add_argument("--no-captions", action="store_true")
    sp.add_argument("--crf", type=int, default=18)
    sp.add_argument("--dry-run", action="store_true", help="plan + write EDL only, no render")
    sp.set_defaults(func=cmds.cmd_run)

    sp = sub.add_parser("probe", help="inspect a video")
    sp.add_argument("file")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmds.cmd_probe)

    st = sub.add_parser("transcribe", help="speech to word-level timestamps")
    st.add_argument("file")
    st.add_argument("--model", default=DEFAULT_MODEL)
    st.add_argument("--lang", default=None)
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmds.cmd_transcribe)

    sc = sub.add_parser("caption", help="word-level captions, styled and burned in")
    sc.add_argument("file")
    sc.add_argument("--model", default=DEFAULT_MODEL)
    sc.add_argument("--lang", default=None)
    sc.add_argument("-o", "--out", default=None, help="output mp4 (default <name>.captioned.mp4)")
    sc.add_argument("--style", default=None, help="preset path or name: shorts-punchy | doc-clean (default shorts-punchy)")
    sc.add_argument("--font", default=None)
    sc.add_argument("--size-ratio", type=float, default=None, help="font size / frame height (0.048)")
    sc.add_argument("--max-chars", type=int, default=None, help="hard per-cue character cap (90)")
    sc.add_argument("--max-lines", type=int, default=None, help="caption lines per cue (2)")
    sc.add_argument("--margin-v", type=float, default=None, help="bottom margin / frame height (0.11)")
    sc.add_argument("--no-karaoke", action="store_true", help="static text, no per-word highlight")
    sc.add_argument("--uppercase", dest="uppercase", action="store_true", default=None)
    sc.add_argument("--no-uppercase", dest="uppercase", action="store_false")
    sc.add_argument("--no-burn", action="store_true", help="only write .ass/.srt")
    sc.add_argument("--crf", type=int, default=18)
    sc.add_argument("--x264-preset", default="medium")
    sc.add_argument("--list-cues", action="store_true")
    sc.set_defaults(func=cmds.cmd_caption)

    analysis = argparse.ArgumentParser(add_help=False)
    _add_analysis(analysis)

    se = sub.add_parser(
        "edit", help="auto-edit: plan an EDL and render a preview",
        parents=[analysis],
        description="short = hook-driven highlight; recap = chronological digest with "
                    "chapters; longform = keep most of the source, cut dead air.",
    )
    se.add_argument("--format", default="short", choices=("short", "recap", "longform"))
    se.add_argument("--target", type=float, default=None, help="target runtime in seconds")
    se.add_argument("-o", "--preview", default=None, help="preview mp4 path")
    se.add_argument("--edl", default=None, help="where to write the EDL json")
    se.add_argument("--aspect", default=None, choices=tuple(ASPECTS))
    se.add_argument("--style", default=None, help="caption preset (defaults per format)")
    se.add_argument("--no-captions", action="store_true")
    se.add_argument("--note", default="", help="extra instruction for the editor LLM")
    se.add_argument("--llm-concurrency", type=int, default=2, help="parallel block planning calls")
    se.add_argument(
        "--trim-silence", default="auto", choices=("auto", "on", "off"),
        help="remove dead air inside kept spans (auto: only when speech > 55%%)",
    )
    se.set_defaults(func=cmds.cmd_edit)

    sh = sub.add_parser("highlight", help="alias for `edit --format short`", parents=[analysis])
    sh.add_argument("--format", default="short", choices=("short", "recap", "longform"), help=argparse.SUPPRESS)
    sh.add_argument("--target", type=float, default=60.0)
    sh.add_argument("-o", "--preview", default=None)
    sh.add_argument("--edl", default=None)
    sh.add_argument("--aspect", default=None, choices=tuple(ASPECTS))
    sh.add_argument("--style", default=None)
    sh.add_argument("--no-captions", action="store_true")
    sh.add_argument("--note", default="")
    sh.add_argument("--llm-concurrency", type=int, default=2)
    sh.add_argument("--trim-silence", default="auto", choices=("auto", "on", "off"))
    sh.set_defaults(func=cmds.cmd_edit)

    sr = sub.add_parser("render", help="render (or re-render) an EDL at full quality")
    sr.add_argument("edl", help="EDL json from `reelforge edit` or `reelforge run`")
    sr.add_argument("-o", "--out", required=True, help="output mp4")
    sr.add_argument("--source", default=None, help="override the source video path")
    sr.add_argument("--aspect", default=None, choices=tuple(ASPECTS))
    sr.add_argument("--style", default=None)
    sr.add_argument("--model", default=DEFAULT_MODEL)
    sr.add_argument("--lang", default=None)
    sr.add_argument("--no-captions", action="store_true")
    sr.add_argument("--no-loudnorm", action="store_true")
    sr.add_argument("--crf", type=int, default=18)
    sr.set_defaults(func=cmds.cmd_render)

    sca = sub.add_parser("candidates", help="show ranked clip windows (short form, no LLM)", parents=[analysis])
    sca.set_defaults(func=cmds.cmd_candidates)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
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
        if exc.__class__.__name__ == "FFError":
            print(f"ffmpeg error: {exc}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
