"""ReelForge CLI — Phase 0/1: probe, transcribe, word-accurate captions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .engine.render import ASPECTS
from .engine.cache import Cache
from .engine.captions import Style, build_cues, to_ass, to_plain, to_srt


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _secs(t: float) -> str:
    return f"{t:.2f}s"


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def _tick(label: str):
    t0 = time.perf_counter()

    def done(extra: str = "") -> None:
        dt = time.perf_counter() - t0
        print(f"  {label:<22} {dt:6.2f}s  {extra}")

    return done


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------
def cmd_probe(args) -> int:
    from .engine import media as probe

    media = probe.load(args.file)
    rows = [
        ("file", media.path.name),
        ("duration", f"{media.duration:.3f}s"),
        ("resolution", f"{media.width}x{media.height} ({media.aspect})"),
        ("fps", f"{media.fps}  ({media.fps_float:.3f})"),
        ("rotation", str(media.rotation)),
        ("video", media.vcodec),
        ("audio", f"{media.acodec} {media.sample_rate}Hz {media.channels}ch" if media.has_audio else "none"),
        ("digest", media.digest[:16]),
    ]
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")
    if args.json:
        print(json.dumps(media.raw, indent=2))
    return 0


# --------------------------------------------------------------------------
# transcribe
# --------------------------------------------------------------------------
def cmd_transcribe(args) -> int:
    from .engine import media as probe
    from .engine import transcribe as stt

    cache = Cache.default()
    t = _tick("probe")
    media = probe.load(args.file, cache)
    t(_rel(media.path))

    t = _tick("extract 16k audio")
    audio = stt.extract_audio(media, cache)
    t(_rel(audio))

    t = _tick(f"whisper {args.model.split('/')[-1]}")
    tr = stt.transcribe(audio, cache=cache, model=args.model, language=args.lang)
    t(f"{len(tr.words)} words, lang={tr.language}")

    if args.json:
        print(json.dumps(
            {"language": tr.language, "words": [
                {"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3)} for w in tr.words
            ]}, indent=1, ensure_ascii=False))
    else:
        print()
        print(tr.text)
    print(f"\ntranscript: {_rel(tr.path)}")
    return 0


# --------------------------------------------------------------------------
# caption
# --------------------------------------------------------------------------
def cmd_caption(args) -> int:
    from .engine import render as ffmpeg_render
    from .engine import media as probe
    from .engine import transcribe as stt

    cache = Cache.default()
    src = Path(args.file).expanduser().resolve()

    t = _tick("probe")
    media = probe.load(src, cache)
    t(f"{media.width}x{media.height} @ {media.fps_float:.2f}fps")

    style = Style.load(args.style)
    overrides = {}
    if args.font:
        overrides["font"] = args.font
    if args.size_ratio:
        overrides["font_ratio"] = args.size_ratio
    if args.max_chars:
        overrides["max_chars"] = args.max_chars
    if args.max_lines:
        overrides["max_lines"] = args.max_lines
    if args.margin_v is not None:
        overrides["margin_v_ratio"] = args.margin_v
    if args.no_karaoke:
        overrides["karaoke"] = False
    if args.uppercase is not None:
        overrides["uppercase"] = args.uppercase
    if overrides:
        from dataclasses import replace

        style = replace(style, **overrides)

    t = _tick("extract 16k audio")
    audio = stt.extract_audio(media, cache)
    t(_rel(audio))

    t = _tick(f"whisper {args.model.split('/')[-1]}")
    tr = stt.transcribe(audio, cache=cache, model=args.model, language=args.lang)
    t(f"{len(tr.words)} words")

    play_res = (media.width, media.height)
    from .engine.captions import layout_for

    lay = layout_for(style, play_res)

    t = _tick("build cues")
    cues = build_cues(tr.words, style, play_res)
    if not cues:
        print("no speech found — nothing to caption", file=sys.stderr)
        return 1
    cps = sum(len(c.text) for c in cues) / max(1e-6, sum(c.duration for c in cues))
    t(f"{len(cues)} cues, {cps:.1f} chars/s")

    t = _tick("write subtitles")
    wd = cache.dir_for(
        "captions",
        {
            "transcript": cache.digest_file(tr.path),
            "style": style.__dict__,
            "play_res": play_res,
        },
    )
    ass_path = wd / "captions.ass"
    ass_path.write_text(to_ass(cues, style, play_res=play_res, title=src.stem))
    srt_path = wd / "captions.srt"
    srt_path.write_text(to_srt(cues, style, play_res))
    (wd / "captions.txt").write_text(to_plain(cues))
    t(_rel(ass_path))

    out = Path(args.out).expanduser().resolve() if args.out else src.with_name(f"{src.stem}.captioned.mp4")

    if not args.no_burn:
        t = _tick("burn-in (libx264)")
        ffmpeg_render.burn(src, ass_path, out, crf=args.crf, preset=args.x264_preset)
        t(_rel(out))

    # Sidecars next to the deliverable, so they can be uploaded or re-muxed.
    for src_sub in (ass_path, srt_path):
        dest = out.with_suffix(src_sub.suffix)
        if dest.resolve() != src_sub.resolve():
            dest.write_bytes(src_sub.read_bytes())

    if args.list_cues:
        print()
        for i, c in enumerate(cues, 1):
            print(f"{i:>3}. {c.start:7.2f} → {c.end:7.2f} ({c.duration:4.2f}s)  {c.text}")

    print()
    fit = "measured" if lay.exact else "APPROXIMATED (font not found)"
    print(f"style: {style.name}  font={style.font} {lay.font_size}px  karaoke={style.karaoke}  "
          f"safe={lay.safe_width}px x{style.max_lines}  {fit}")
    if not lay.exact:
        print(f"  warning: could not resolve font file for {style.font!r}; widths are estimated")
    print(f"cues:  {len(cues)}")
    print(f"subtitles: {_rel(ass_path)}")
    if not args.no_burn:
        print(f"output:    {_rel(out)}")
    return 0


# --------------------------------------------------------------------------
# edit pipeline
# --------------------------------------------------------------------------
def _prepare(args, cache, fmt):
    """Everything before the LLM: probe -> transcribe -> (signals | silence)."""
    from types import SimpleNamespace

    from .engine import media as probe
    from .engine import transcribe as stt
    from .engine import trim as trim_mod

    t = _tick("probe")
    media = probe.load(args.file, cache)
    t(f"{media.width}x{media.height} @ {media.fps_float:.2f}fps, {media.duration:.0f}s")

    t = _tick("extract audio")
    audio = stt.extract_audio(media, cache)
    t(_rel(audio))

    t = _tick("transcribe")
    transcript = stt.transcribe(audio, cache=cache, model=args.model, language=args.lang)
    t(f"{len(transcript.words)} words, {transcript.language}")

    ctx = SimpleNamespace(
        media=media, audio=audio, transcript=transcript, candidates=None, silence=[], signals=None
    )

    needs_signals = args.format != "longform" or True  # hints help every long edit
    if needs_signals:
        from .engine import proxy as proxy_mod
        from .engine import signals as sig_mod

        t = _tick("analysis proxy")
        proxy = proxy_mod.analysis_proxy(media, cache)
        t(_rel(proxy))

        t = _tick("signals")
        signals = sig_mod.build(media, audio, proxy, cache)
        t(f"{signals.n} frames @ {signals.hz:.0f}Hz")
        ctx.signals = signals

    if fmt.is_short:
        from .engine import candidates as cand_mod
        from .engine import scenes as scenes_mod

        t = _tick("scene detection")
        scenes = scenes_mod.detect(proxy, cache=cache)
        t(f"{len(scenes)} shots")

        t = _tick("candidates")
        ctx.candidates = cand_mod.build(
            signals=signals,
            transcript=transcript,
            scenes=scenes,
            duration=media.duration,
            cache=cache,
            profile=args.profile,
            top=args.candidates,
            source_digest=media.digest,
        )
        t(f"{len(ctx.candidates)} ranked windows")

    # Dead-air removal is only safe when the audio is mostly talking. In gameplay,
    # B-roll, or music-led footage, "silence" is frequently the good part.
    if fmt.trim_silence and args.trim_silence != "off":
        overall_speech = trim_mod.speech_ratio(transcript.words, 0.0, media.duration)
        if args.trim_silence == "on" or overall_speech >= 0.55:
            t = _tick("dead air")
            ctx.silence = trim_mod.silence_spans(audio, cache=cache)
            total = sum(s.duration for s in ctx.silence)
            t(f"{len(ctx.silence)} gaps, {total:.0f}s ({total / max(1, media.duration) * 100:.0f}%)")
        else:
            print(
                f"  dead air              skipped  "
                f"(only {overall_speech * 100:.0f}% speech; use --trim-silence on to force)"
            )

    return ctx


def _write_subtitles(cache, ctx, edl, style, out_w, out_h, src_name):
    """Captions for the finished timeline + chapter cards, in one directory."""
    from .engine import captions as cap

    wd = cache.dir_for(
        "edl-subtitles",
        {"edl": edl.to_json(), "style": style.__dict__, "res": (out_w, out_h)},
    )
    cues = cap.build_cues(ctx.transcript.words, style, (out_w, out_h))
    placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
    tracks = []
    captions_path = wd / "captions.ass"
    captions_path.write_text(cap.to_ass(placed, style, play_res=(out_w, out_h), title=src_name))
    tracks.append(captions_path)

    if edl.sections:
        titles_path = wd / "chapters.ass"
        titles_path.write_text(cap.to_titles_ass(edl.sections, play_res=(out_w, out_h)))
        tracks.append(titles_path)

    return tracks, len(placed)


def cmd_edit(args) -> int:
    from .engine import render as ffmpeg_render
    from . import format as fmt_mod
    from .edl import outline
    from .engine.llm import LLM
    from .engine import director

    cache = Cache.default()
    fmt = fmt_mod.get(args.format, target=args.target)
    ctx = _prepare(args, cache, fmt)
    fmt = fmt_mod.resolve_target(fmt, ctx.media.duration)
    style = Style.load(args.style or fmt.style)
    aspect = args.aspect or fmt.aspect
    out_w, out_h = ffmpeg_render.output_size(ctx.media.width, ctx.media.height, aspect)

    if ctx.candidates is not None:
        _print_candidates(ctx.candidates)

    llm = LLM()
    t = _tick(f"director ({fmt.name})")
    if fmt.is_short:
        edl = director.plan_short(
            media=ctx.media,
            candidates=ctx.candidates,
            transcript=ctx.transcript,
            llm=llm,
            fmt=fmt,
            output={"aspect": aspect, "width": out_w, "height": out_h},
            extra_instructions=args.note or "",
        )
    else:
        edl = director.plan_longform(
            media=ctx.media,
            transcript=ctx.transcript,
            llm=llm,
            fmt=fmt,
            silence=ctx.silence,
            signals=ctx.signals,
            content_type=args.profile,
            output={"aspect": aspect, "width": out_w, "height": out_h},
            extra_instructions=args.note or "",
            concurrency=args.llm_concurrency,
        )
    t(f"{len(edl.clips)} clips, {edl.duration:.1f}s, {len(edl.sections)} chapters")

    edl_path = Path(args.edl).expanduser() if args.edl else Path.cwd() / f"{Path(args.file).stem}.{fmt.name}.edl.json"
    edl.save(edl_path)
    print()
    print(outline(edl))
    if edl.hook:
        print(f"\nhook: {edl.hook}")
    if edl.sections:
        print("\nchapters:")
        for s in edl.sections:
            print(f"  {s.at:7.1f}s  {s.title}")

    tracks = []
    if not args.no_captions:
        t = _tick("subtitles")
        tracks, n_cues = _write_subtitles(cache, ctx, edl, style, out_w, out_h, Path(args.file).stem)
        t(f"{n_cues} cues, {len(tracks)} track(s)")

    preview = Path(args.preview) if args.preview else edl_path.with_name(
        edl_path.name.replace(".edl.json", "") + ".preview.mp4"
    )
    t = _tick("preview render")
    stats = ffmpeg_render.render_edl(
        source=ctx.media.path,
        edl=edl,
        out=preview,
        cache=cache,
        aspect=aspect,
        ass=tracks or None,
        preview=True,
    )
    t(f"{stats['size'][0]}x{stats['size'][1]}, {stats['duration']:.1f}s")

    print(f"\nedl:     {_rel(edl_path)}")
    print(f"preview: {_rel(preview)}")
    print(f"\napprove it, then:\n  reelforge render {_rel(edl_path)} -o final.mp4")
    return 0


def cmd_render(args) -> int:
    from .engine import render as ffmpeg_render
    from . import format as fmt_mod
    from .engine import media as probe
    from .edl import Edl, outline
    from .engine import transcribe as stt

    cache = Cache.default()
    edl = Edl.load(args.edl)
    src = Path(edl.source.get("path") or args.source or "").expanduser()
    if not src.is_file() and args.source:
        src = Path(args.source).expanduser()
    if not src.is_file():
        print(f"error: source not found: {src}", file=sys.stderr)
        return 1

    print(outline(edl))
    aspect = args.aspect or edl.output.get("aspect") or "source"
    out_w, out_h = ffmpeg_render.output_size(
        int(edl.source.get("width") or 1920), int(edl.source.get("height") or 1080), aspect
    )

    try:
        style_name = args.style or fmt_mod.get(edl.mode or "short").style
    except ValueError:
        style_name = args.style or "doc-clean"

    tracks = []
    if not args.no_captions:
        media = probe.load(src, cache)
        style = Style.load(style_name)
        audio = stt.extract_audio(media, cache)
        transcript = stt.transcribe(audio, cache=cache, model=args.model, language=args.lang)
        from .engine import captions as cap

        wd = cache.dir_for(
            "edl-subtitles",
            {"edl": edl.to_json(), "style": style.__dict__, "res": (out_w, out_h)},
        )
        cues = cap.build_cues(transcript.words, style, (out_w, out_h))
        placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
        cp = wd / "captions.ass"
        cp.write_text(cap.to_ass(placed, style, play_res=(out_w, out_h), title=src.stem))
        tracks.append(cp)
        if edl.sections:
            tp = wd / "chapters.ass"
            tp.write_text(cap.to_titles_ass(edl.sections, play_res=(out_w, out_h)))
            tracks.append(tp)

    out = Path(args.out).expanduser()

    def progress(done: int, total: int, cached: bool) -> None:
        mark = "cached" if cached else "cut"
        print(f"  clip {done}/{total} ({mark})", end="\r", flush=True)

    t = _tick("render")
    stats = ffmpeg_render.render_edl(
        source=src,
        edl=edl,
        out=out,
        cache=cache,
        aspect=aspect,
        crf=args.crf,
        ass=tracks or None,
        target_lufs=None if args.no_loudnorm else -14.0,
        progress=progress,
    )
    print(" " * 40, end="\r")
    t(f"{stats['size'][0]}x{stats['size'][1]}, {stats['duration']:.1f}s")
    print(f"\noutput: {_rel(out)}")
    return 0


def cmd_candidates(args) -> int:
    from . import format as fmt_mod

    cache = Cache.default()
    fmt = fmt_mod.get("short")
    ctx = _prepare(args, cache, fmt)
    _print_candidates(ctx.candidates or [])
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    from .engine.transcribe import DEFAULT_MODEL

    p = argparse.ArgumentParser(
        prog="reelforge",
        description="Local-first video: raw footage in, finished edit out.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("file", help="input video")
    common.add_argument("--model", default=DEFAULT_MODEL, help=f"ASR model (default {DEFAULT_MODEL})")
    common.add_argument("--lang", default=None, help="force language, e.g. en")

    sp = sub.add_parser("probe", help="inspect a video")
    sp.add_argument("file")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_probe)

    st = sub.add_parser("transcribe", help="speech to word-level timestamps")
    st.add_argument("file")
    st.add_argument("--model", default=DEFAULT_MODEL)
    st.add_argument("--lang", default=None)
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_transcribe)

    sc = sub.add_parser("caption", help="word-level captions, styled and burned in", parents=[common])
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
    sc.set_defaults(func=cmd_caption)

    # -- edit (full pipeline) ---------------------------------------------
    analysis = argparse.ArgumentParser(add_help=False)
    analysis.add_argument("file", help="input video")
    analysis.add_argument("--model", default=DEFAULT_MODEL)
    analysis.add_argument("--lang", default=None)
    analysis.add_argument(
        "--profile", default="gaming", choices=("gaming", "talking", "generic"),
        help="signal weighting for short-form clip scoring (default gaming)",
    )
    analysis.add_argument("--candidates", type=int, default=24, help="ranked windows for short form")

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
    se.set_defaults(func=cmd_edit)

    sh = sub.add_parser("highlight", help="alias for `edit --format short`")
    sh.add_argument("file")
    sh.add_argument("--model", default=DEFAULT_MODEL)
    sh.add_argument("--lang", default=None)
    sh.add_argument("--profile", default="gaming", choices=("gaming", "talking", "generic"))
    sh.add_argument("--candidates", type=int, default=24)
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
    sh.set_defaults(func=cmd_edit)

    sr = sub.add_parser("render", help="render (or re-render) an EDL at full quality")
    sr.add_argument("edl", help="EDL json from `reelforge edit`")
    sr.add_argument("-o", "--out", required=True, help="output mp4")
    sr.add_argument("--source", default=None, help="override the source video path")
    sr.add_argument("--aspect", default=None, choices=tuple(ASPECTS))
    sr.add_argument("--style", default=None)
    sr.add_argument("--model", default=DEFAULT_MODEL)
    sr.add_argument("--lang", default=None)
    sr.add_argument("--no-captions", action="store_true")
    sr.add_argument("--no-loudnorm", action="store_true")
    sr.add_argument("--crf", type=int, default=18)
    sr.set_defaults(func=cmd_render)

    sca = sub.add_parser("candidates", help="show ranked clip windows (short form, no LLM)", parents=[analysis])
    sca.set_defaults(func=cmd_candidates)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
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
