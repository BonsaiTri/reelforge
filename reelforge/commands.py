"""Command implementations for the ReelForge CLI.

The thin parser/dispatch layer lives in reelforge.cli; one-command pipeline
logic lives in reelforge.pipeline. Nothing here loads models at import time.
"""
from __future__ import annotations

import json
import sys
import time
from functools import wraps
from pathlib import Path

from . import caption_timing
from .engine.cache import Cache
from .engine.captions import Style, build_cues, to_ass, to_plain, to_srt


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _protect_cache(func):
    @wraps(func)
    def protected(args):
        with Cache.default().activity():
            return func(args)

    return protected


def _settings(args):
    """CLI flags layered over `FeatureSettings.from_env()`.

    CLI wins; anything not passed on the command line falls back to the
    environment, then to the defaults in `reelforge.config`.
    """
    from dataclasses import replace

    from .config import FeatureSettings

    s = FeatureSettings.from_env()
    kw = {}
    if getattr(args, "asr_backend", None):
        kw["asr_backend"] = args.asr_backend
    if getattr(args, "asr_quality", None):
        kw["asr_quality"] = args.asr_quality
    if getattr(args, "subtitle_engine", None):
        kw["subtitle_engine"] = args.subtitle_engine
    if getattr(args, "diarization_engine", None):
        kw["diarization_engine"] = args.diarization_engine
    # BooleanOptionalAction flags: None = not given (keep env layer),
    # True/False = explicit and wins.
    for name in ("diarize", "clean_audio", "auto_reframe"):
        value = getattr(args, name, None)
        if value is not None:
            kw[name] = bool(value)
    alignment = getattr(args, "alignment", "auto")
    if alignment in ("fine", "coarse"):
        kw["alignment_precision"] = alignment
    # RF-08 render encoder: explicit flag wins; BooleanOptionalAction None
    # keeps the env/settings-file layer.
    if getattr(args, "encoder", None):
        kw["encoder_mode"] = args.encoder
    _fb = getattr(args, "encoder_hw_fallback", None)
    if _fb is not None:
        kw["encoder_hw_fallback"] = bool(_fb)
    if getattr(args, "llm", None):
        # Carry the explicit endpoint on the settings object (it is passed to
        # LLM() at the call site) instead of mutating the process environment,
        # which subprocesses and later from_env() calls would inherit invisibly.
        kw["llm_url"] = args.llm
    return replace(s, **kw) if kw else s


def _preset(args) -> str | None:
    """`--preset` (alias `--style`); `probe` has no such flag."""
    return getattr(args, "preset", None)


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def _tick(label: str, *, diagnostics=False):
    t0 = time.perf_counter()

    def done(extra: str = "") -> None:
        dt = time.perf_counter() - t0
        print(f"  {label:<22} {dt:6.2f}s  {extra}", file=sys.stderr if diagnostics else sys.stdout)

    return done


def _print_candidates(cands) -> None:
    if not cands:
        return
    print("\nranked windows:")
    for i, c in enumerate(cands, 1):
        print(f"  {i:>2}. {c.start:7.2f} → {c.end:7.2f} ({c.duration:4.1f}s)  "
              f"score={c.score:5.2f}  {c.why}")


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
@_protect_cache
def cmd_transcribe(args) -> int:
    from .engine import media as probe
    from .engine import transcribe as stt

    cache = Cache.default()
    t = _tick("probe", diagnostics=args.json)
    media = probe.load(args.file, cache)
    t(_rel(media.path))

    t = _tick("extract 16k audio", diagnostics=args.json)
    audio = stt.extract_audio(media, cache)
    t(_rel(audio))

    settings = _settings(args)
    backend = stt.make_backend_for_quality(
        args.model, backend_name=settings.asr_backend, quality=settings.asr_quality
    )
    label = f"asr {getattr(backend, 'name', args.model)} ({settings.asr_quality})"
    t = _tick(label, diagnostics=args.json)
    align = settings.needs_fine_alignment()
    tr = stt.transcribe_stage(
        media=media,
        cache=cache,
        backend=backend,
        model=args.model,
        language=args.lang,
        quality=settings.asr_quality,
        align=align,
    )
    stt.purge_vram()
    t(f"{len(tr.words)} words, lang={tr.language}")
    if settings.diarize:
        from .engine.diarization import diarize_stage

        tr, report = diarize_stage(tr, audio, cache=cache, engine=settings.diarization_engine)
        print(f"Diarization: {report['engine']} · {report['status']} {report['reason']}", file=sys.stderr)

    if args.json:
        print(json.dumps(
            {"language": tr.language, "words": [
                {"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3),
                 **({'speaker': w.provenance.partition('@')[2] or None} if settings.diarize else {})}
                for w in tr.words
            ]}, indent=1, ensure_ascii=False))
    elif settings.diarize:
        previous = None
        for word in tr.words:
            speaker = word.provenance.partition('@')[2] or 'Unassigned'
            if speaker != previous:
                print(f'\n[{word.start:.2f}] {speaker}:', end='')
                previous = speaker
            print(' ' + word.text, end='')
        print()
    else:
        print()
        print(tr.text)
    print(f"\ntranscript: {_rel(tr.path)}", file=sys.stderr if args.json else sys.stdout)
    return 0


# --------------------------------------------------------------------------
# caption
# --------------------------------------------------------------------------
@_protect_cache
def cmd_caption(args) -> int:
    from .engine import media as probe
    from .engine import render as ffmpeg_render
    from .engine import transcribe as stt

    cache = Cache.default()
    src = Path(args.file).expanduser().resolve()

    t = _tick("probe")
    media = probe.load(src, cache)
    t(f"{media.width}x{media.height} @ {media.fps_float:.2f}fps")

    style = Style.load(_preset(args))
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

    settings = _settings(args)
    backend = stt.make_backend_for_quality(
        args.model, backend_name=settings.asr_backend, quality=settings.asr_quality
    )
    t = _tick(f"asr {getattr(backend, 'name', args.model)} ({settings.asr_quality})")
    tr = stt.transcribe_stage(
        media=media,
        cache=cache,
        backend=backend,
        model=args.model,
        language=args.lang,
        quality=settings.asr_quality,
        align=settings.needs_fine_alignment(),
    )
    stt.purge_vram()
    t(f"{len(tr.words)} words")
    if settings.diarize:
        from .engine.diarization import diarize_stage

        tr, report = diarize_stage(tr, audio, cache=cache, engine=settings.diarization_engine)
        print(f"Diarization: {report['engine']} · {report['status']} {report['reason']}", file=sys.stderr)
        if report['status'] == 'ok':
            for turn in report['turns']:
                print(f"  {turn['speaker']}  {turn['start']:.2f}–{turn['end']:.2f}s")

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
    from .engine import stages as stages_mod
    from .engine import transcribe as stt
    from .engine import trim as trim_mod

    t = _tick("probe")
    media = probe.load(args.file, cache)
    t(f"{media.width}x{media.height} @ {media.fps_float:.2f}fps, {media.duration:.0f}s")

    t = _tick("asr stages")
    settings = _settings(args)
    prepared = stages_mod.prepare(
        media,
        cache,
        settings=settings,
        model=args.model,
        language=args.lang,
        quality=settings.asr_quality,
    )
    transcript = prepared.transcript
    audio = prepared.audio
    stt.purge_vram()  # free the ASR model before any LLM work
    t(f"{len(transcript.words)} words, {transcript.language}, audio {_rel(audio)}")
    if prepared.info.get("clean", {}).get("status") not in (None, "disabled"):
        print(f"  audio clean           {prepared.info['clean']['status']}")
    diar = prepared.info.get("diarization") or {}
    if diar.get("status") not in (None, "disabled"):
        print(f"  diarization           {diar['status']} ({diar.get('speakers', 0)} speakers)")

    # Explicit --reframe-* flags beat env/file values (same rule as cmd_run's preset).
    from dataclasses import replace as _replace

    overrides = {}
    for name in ("reframe_stride", "reframe_confidence", "reframe_model"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    if overrides:
        settings = _replace(settings, **overrides)

    ctx = SimpleNamespace(
        media=media, audio=audio, transcript=transcript, candidates=None, silence=[], signals=None,
        settings=settings, asr=prepared.info,
    )

    # Signal hints help every format: even a full-length longform edit needs
    # peaks to place its cuts.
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


def _overlay(cache, transcript, edl, style, out_w, out_h, settings):
    """HyperFrames overlays when requested and available.

    Returns `(graph, inputs, key)`; `graph is None` means "use the ASS path".
    Overlays reach ffmpeg as real inputs (`-i`), never as `movie=` sources.
    """
    from .engine import captions as cap
    from .engine import hyperframes as hf

    if settings.subtitle_engine != "hyperframes":
        return None, [], ""
    cues = cap.build_cues(transcript.words, style, (out_w, out_h))
    placed = cap.remap(cues, [(c.start, c.end) for c in edl.clips])
    plan = hf.plan(placed, cache=cache, style=style.name, width=out_w, height=out_h)
    if not plan.ok:
        print(f"  hyperframes           fallback to ASS ({plan.status}: {plan.reason})")
        return None, [], ""
    print(f"  hyperframes           {len(plan.overlays)} overlay(s)")
    return (
        hf.compose_filter(plan, first_input=1),
        hf.overlay_inputs(plan),
        hf.overlay_key(plan),
    )


def _reframe_vf(cache, media, out_w, out_h, settings):
    """Per-clip crop function for `--auto-reframe`, or None for a static crop."""
    from .engine import reframe as rf

    if not settings.auto_reframe:
        return None
    track = rf.plan(
        media.path, src_w=media.width, src_h=media.height, out_w=out_w, out_h=out_h,
        cache=cache, stride=settings.reframe_stride,
        detector=rf._YoloDetector(model_path=settings.reframe_model,
                                  conf=settings.reframe_confidence),
    )
    if not track.ok:
        print(f"  auto-reframe          static crop ({track.status}: {track.reason})")
        return None
    print(f"  auto-reframe          {len(track.samples)} detections, {track.status}")

    def vf_for_clip(i, clip, base_vf):
        return rf.crop_filter(track, start=clip.start, end=clip.end)

    return vf_for_clip


@_protect_cache
def cmd_edit(args) -> int:
    from . import format as fmt_mod
    from .edl import outline
    from .engine import director
    from .engine import encoders as enc_mod
    from .engine import render as ffmpeg_render
    from .engine.llm import LLM

    cache = Cache.default()
    fmt = fmt_mod.get(args.format, target=args.target)
    ctx = _prepare(args, cache, fmt)
    fmt = fmt_mod.resolve_target(fmt, ctx.media.duration)
    style = Style.load(_preset(args) or fmt.style)
    aspect = args.aspect or fmt.aspect
    out_w, out_h = ffmpeg_render.output_size(ctx.media.width, ctx.media.height, aspect)

    if ctx.candidates is not None:
        _print_candidates(ctx.candidates)

    settings = _settings(args)
    llm = LLM(llm_url=settings.llm_url, stream=settings.llm_stream)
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

    edl_path = (
        Path(args.edl).expanduser() if args.edl
        else Path.cwd() / f"{Path(args.file).stem}.{fmt.name}.edl.json"
    )
    edl.save(edl_path)
    if not args.no_captions:
        request = caption_timing.request_fingerprint(ctx.settings, args.model, args.lang)
        caption_timing.save(edl_path, cache, ctx.media, ctx.transcript, request)
    print()
    print(outline(edl))
    if edl.hook:
        print(f"\nhook: {edl.hook}")
    if edl.sections:
        print("\nchapters:")
        for s in edl.sections:
            print(f"  {s.at:7.1f}s  {s.title}")

    tracks = []
    overlay_graph, overlay_inputs, overlay_key = None, [], ""
    if not args.no_captions:
        t = _tick("subtitles")
        overlay_graph, overlay_inputs, overlay_key = _overlay(
            cache, ctx.transcript, edl, style, out_w, out_h, ctx.settings
        )
        if overlay_graph is None:
            tracks, n_cues = _write_subtitles(cache, ctx, edl, style, out_w, out_h, Path(args.file).stem)
            t(f"{n_cues} cues, {len(tracks)} track(s)")

    vf_for_clip = _reframe_vf(cache, ctx.media, out_w, out_h, ctx.settings)

    preview = Path(args.preview) if args.preview else edl_path.with_name(
        edl_path.name.replace(".edl.json", "") + ".preview.mp4"
    )
    t = _tick("preview render")
    # RF-08: same encoder resolver as the pipeline (preview included).
    encoder = enc_mod.resolve_for_settings(settings, cache)
    stats = ffmpeg_render.render_edl(
        source=ctx.media.path,
        edl=edl,
        out=preview,
        cache=cache,
        aspect=aspect,
        ass=tracks or None,
        preview=True,
        vf_for_clip=vf_for_clip,
        overlay_graph=overlay_graph,
        overlay_inputs=overlay_inputs,
        overlay_key=overlay_key,
        encoder=encoder,
    )
    t(f"{stats['size'][0]}x{stats['size'][1]}, {stats['duration']:.1f}s")

    print(f"\nedl:     {_rel(edl_path)}")
    print(f"preview: {_rel(preview)}")
    print(f"\napprove it, then:\n  reelforge render {_rel(edl_path)} -o final.mp4")
    return 0


# --------------------------------------------------------------------------
# render (existing EDL, full quality)
# --------------------------------------------------------------------------
@_protect_cache
def cmd_render(args) -> int:
    from . import format as fmt_mod
    from .edl import Edl, outline
    from .engine import encoders as enc_mod
    from .engine import media as probe
    from .engine import render as ffmpeg_render

    cache = Cache.default()
    edl = Edl.load(args.edl)
    src = Path(edl.source.get("path") or args.source or "").expanduser()
    if not src.is_file():
        print(f"error: source not found: {src}", file=sys.stderr)
        return 1

    print(outline(edl))
    aspect = args.aspect or edl.output.get("aspect") or "source"
    out_w, out_h = ffmpeg_render.output_size(
        int(edl.source.get("width") or 1920), int(edl.source.get("height") or 1080), aspect
    )

    try:
        style_name = _preset(args) or fmt_mod.get(edl.mode or "short").style
    except ValueError:
        style_name = _preset(args) or "doc-clean"

    tracks = []
    overlay_graph, overlay_inputs, overlay_key = None, [], ""
    settings = _settings(args)
    media = probe.load(src, cache)
    if not args.no_captions:
        style = Style.load(style_name)
        request = caption_timing.request_fingerprint(settings, args.model, args.lang)
        transcript = caption_timing.load(args.edl, cache, media, request)
        if transcript is None:
            from .engine import stages as stages_mod
            from .engine import transcribe as stt

            prepared = stages_mod.prepare(
                media, cache, settings=settings, model=args.model, language=args.lang,
                quality=settings.asr_quality,
            )
            transcript = prepared.transcript
            stt.purge_vram()
        from .engine import captions as cap

        overlay_graph, overlay_inputs, overlay_key = _overlay(
            cache, transcript, edl, style, out_w, out_h, settings
        )

        wd = cache.dir_for(
            "edl-subtitles",
            {"edl": edl.to_json(), "style": style.__dict__, "res": (out_w, out_h)},
        )
        if overlay_graph is None:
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

    vf_for_clip = _reframe_vf(cache, media, out_w, out_h, settings)

    tts_tracks = None
    if args.vo_script:
        from .engine import tts as tts_mod

        script_text = Path(args.vo_script).read_text(encoding="utf-8").strip()
        if not script_text:
            print("error: voice-over script is empty", file=sys.stderr)
            return 1
        vo_settings = tts_mod.tts_settings(
            base_url=args.tts_url,
            ref_audio=Path(args.vo_ref) if args.vo_ref else None,
        )
        vo_plan = tts_mod.plan(edl, script_text, cache=cache, settings=vo_settings)
        tts_tracks = [(t.offset, t.wav) for t in vo_plan.tracks]
        print(f"voice-over {len(tts_tracks)} segment(s), mode={args.vo_mode}")

    t = _tick("render")
    # RF-08: same encoder resolver as the pipeline; settings already carries
    # the CLI --encoder / --encoder-hw-fallback overrides.
    encoder = enc_mod.resolve_for_settings(settings, cache)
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
        vf_for_clip=vf_for_clip,
        overlay_graph=overlay_graph,
        overlay_inputs=overlay_inputs,
        overlay_key=overlay_key,
        tts_tracks=tts_tracks,
        vo_mode=args.vo_mode,
        encoder=encoder,
    )
    print(" " * 40, end="\r")
    t(f"{stats['size'][0]}x{stats['size'][1]}, {stats['duration']:.1f}s")

    qa_rc = 0
    if not getattr(args, "no_qa", False):
        from .engine import qa as qa_mod

        narration_end = None
        if tts_tracks:
            narration_end = max(off + tts_mod.wav_duration(wav) for off, wav in tts_tracks)
        result = qa_mod.run_qa(
            out,
            edl=edl,
            loudness_required=not args.no_loudnorm,
            narration_end=narration_end,
            report_path=out.with_suffix(".qa.json"),
        )
        for line in result.lines():
            print(line)
        if not result.ok:
            print(f"QA {result.verdict}: {result.summary()}")
            qa_rc = 1
    print(f"\noutput: {_rel(out)}")
    return qa_rc


# --------------------------------------------------------------------------
# candidates (short form, no LLM)
# --------------------------------------------------------------------------
@_protect_cache
def cmd_candidates(args) -> int:
    from . import format as fmt_mod

    cache = Cache.default()
    fmt = fmt_mod.get("short")
    ctx = _prepare(args, cache, fmt)
    _print_candidates(ctx.candidates or [])
    return 0


def cmd_cache(args) -> int:
    """RF-09: cache accounting + retention sweep.

    Prints the cache stats, then runs the owner's retention policy. Only
    unpinned, recreatable derived entries are eligible; source media, user
    scripts, voice references and approved finals live outside the cache
    root and are never touched. ``--dry-run`` previews reclaimable bytes
    without deleting anything.
    """
    import json as _json

    cache = Cache.default()
    print(_json.dumps(cache.stats(), indent=1))
    result = cache.cleanup(dry_run=bool(getattr(args, "dry_run", False)))
    if result.get("reason"):
        print(result["reason"])
        return 0
    label = "reclaimable (dry-run, nothing deleted)" if result.get("dry_run") else "reclaimed"
    print(f"{label}: {result['reclaimable_bytes'] / (1 << 20):.1f} MiB across "
          f"{len(result['reclaimable_entries'])} entr(ies)")
    return 0


def cmd_bench(args) -> int:
    """RF-10: reproducible performance benchmark suite.

    Runs the selected workloads (B1..B9) with deterministic synthetic
    fixtures and stub backends by default; ``--live`` opts into real
    provider discovery and is disclosed in every record. Results are
    written as machine-readable JSON/CSV plus a Markdown comparison
    table; the user cache is never touched (own isolated roots).
    """
    from datetime import datetime

    from .bench import BenchError, run_bench

    workloads = [w.strip() for w in (args.workloads or "").split(",") if w.strip()] or None
    label = args.label or datetime.now().strftime("run-%Y%m%d-%H%M%S")
    try:
        results = run_bench(
            workloads,
            samples=args.samples,
            out_dir=args.out,
            label=label,
            live=bool(args.live),
        )
    except BenchError as exc:
        print(f"bench: {exc}")
        return 2
    for key in ("json", "csv", "md"):
        print(f"wrote {results['outputs'][key]}")
    for workload, block in results["workloads"].items():
        agg = block["aggregate"]
        wall = agg["metrics"].get("wall_s", {}).get("median")
        print(f"{workload}: {agg['samples']} sample(s)"
              + (f" — median wall {wall}s" if wall is not None else ""))
    return 0


# --------------------------------------------------------------------------
# run (one-command pipeline: plan + render, PLAN §4/§8)
# --------------------------------------------------------------------------
def cmd_run(args) -> int:
    from . import pipeline
    from .edl import outline

    if getattr(args, "profile", None) == "vertical-short":
        # Plan §9.2: this one profile is the whole vertical-short recipe.
        # Explicit flags still win, so `--profile vertical-short --aspect source`
        # behaves as written.
        args.mode = "short"
        args.auto_reframe = True
        args.aspect = args.aspect or "9:16"
        # `vertical-short` is a recipe, not a content type: scoring uses the
        # neutral weights rather than falling through to gaming's.
        args.profile = "generic"

    out = Path(args.output).expanduser().resolve() if args.output else Path(args.file).with_suffix(".mp4")
    edl, job = pipeline.run(
        args.file,
        out,
        mode=args.mode,
        preset=_preset(args),
        profile=args.profile,
        target=args.target,
        retain=args.retain,
        aspect=args.aspect,
        note=args.note,
        model=args.model,
        language=args.lang,
        dry_run=args.dry_run,
        no_captions=args.no_captions,
        crf=args.crf,
        settings=_settings(args),
        subtitle_engine=args.subtitle_engine,
        auto_reframe=args.auto_reframe,
        clean_audio=args.clean_audio,
        diarize=args.diarize,
        asr_quality=args.asr_quality,
        asr_backend=args.asr_backend,
        reframe_stride=args.reframe_stride,
        reframe_confidence=args.reframe_confidence,
        reframe_model=args.reframe_model,
        vo_script=Path(args.vo_script) if args.vo_script else None,
        vo_ref=Path(args.vo_ref) if args.vo_ref else None,
        vo_mode=args.vo_mode,
        tts_url=args.tts_url,
        run_qa=not getattr(args, "no_qa", False),
    )
    print()
    print(outline(edl))
    if edl.hook:
        print(f"\nhook: {edl.hook}")
    if edl.sections:
        print("\nchapters:")
        for s in edl.sections:
            print(f"  {s.at:7.1f}s  {s.title}")
    edl_path = out.with_name(f"{out.stem}.edl.json")
    print(f"\nedl:    {_rel(edl_path)}")
    if not args.dry_run:
        print(f"output: {_rel(out)}")
    print(f"job:    {_rel(job.job_dir)}")
    return 0


def cmd_resume(args) -> int:
    """Explicit resume of an interrupted/failed/cancelled job (RF-06)."""
    from . import pipeline

    result = pipeline.resume_job(
        args.job_dir,
        output=Path(args.output).expanduser().resolve() if args.output else None,
    )
    edl, job = result  # (Edl, Job) for short/longform, (None, Job) for motion
    print()
    if edl is not None:
        from .edl import outline
        print(outline(edl))
    print(f"job:    {_rel(job.job_dir)} (attempt {job.attempts}, status {job.status})")
    if job.status == "completed" and job.output:
        print(f"output: {_rel(Path(job.output))}")
    return 0


# --------------------------------------------------------------------------
# motion (prompt -> script -> HyperFrames motion graphics + Ming TTS voice-over)
# --------------------------------------------------------------------------
def cmd_motion(args) -> int:
    from . import pipeline
    from .config import default_work_dir

    out = (
        Path(args.output).expanduser().resolve()
        if args.output
        else default_work_dir() / f"motion-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    )
    _, job = pipeline.run_motion(
        args.prompt,
        out,
        aspect=args.aspect,
        target_seconds=args.target,
        style=args.style,
        vo_ref=Path(args.vo_ref) if args.vo_ref else None,
        tts_url=args.tts_url,
        llm_url=args.llm_url,
        dry_run=args.dry_run,
        run_qa=not getattr(args, "no_qa", False),
    )
    print()
    script_path = job.job_dir / "script.json"
    if script_path.exists():
        try:
            script = json.loads(script_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            script = None
        if script:
            scenes = script["scenes"]
            total = sum(s["duration"] for s in scenes)
            print(f"script: \"{script['title']}\"  ({len(scenes)} scenes, {total:.0f}s)")
            for i, scene in enumerate(script["scenes"], 1):
                print(f"  {i:>2}. [{scene['kind']:>6}]  {scene['text']}")
    if not args.dry_run:
        print(f"\noutput: {_rel(out)}")
    print(f"job:    {_rel(job.job_dir)}")
    return 0


# --------------------------------------------------------------------------
# qa — automated ship/no-ship gate on a rendered file
# --------------------------------------------------------------------------
def cmd_qa(args) -> int:
    """Run the automated QA gate (engine.qa) on a rendered MP4.

    Exit 0 = ship, 1 = no-ship. The accent pixel check is opt-in:
    --samples N (or --accent HEX alone, which implies 3 grabs).
    """
    from .edl import Edl
    from .engine import qa as qa_mod

    video = Path(args.file).expanduser().resolve()
    if not video.is_file():
        print(f"error: no such file: {video}", file=sys.stderr)
        return 1
    edl = Edl.load(args.edl) if args.edl else None
    samples = args.samples if args.samples is not None else (3 if args.accent else 0)
    result = qa_mod.run_qa(
        video,
        edl=edl,
        target_lufs=args.target_lufs,
        tol_lufs=args.tol_lufs,
        samples=samples,
        accent=args.accent,
        run_purity=not args.no_purity,
        report_path=Path(args.report).expanduser() if args.report else None,
    )
    if not args.quiet:
        for line in result.lines():
            print(line)
    print(result.summary())
    return 0 if result.ok else 1


def cmd_review(args) -> int:
    """Advisory editorial review of a rendered video (engine.editorial, RF-15).

    Never fails a shipped job: technical QA stays the only hard gate. The
    runtime dimension is mirrored from the rendered file's actual QA when an
    EDL is available (or by re-running QA), and the model rubric is advisory.
    Exit 0 = review completed (verdict printed); 1 = input problem.
    """
    from .edl import Edl
    from .engine import editorial as ed_mod
    from .engine import qa as qa_mod

    video = Path(args.file).expanduser().resolve()
    if not video.is_file():
        print(f"error: no such file: {video}", file=sys.stderr)
        return 1
    edl_path = Path(args.edl).expanduser() if args.edl else None
    if edl_path is None:
        guess = video.with_name(f"{video.stem}.edl.json")
        edl_path = guess if guess.is_file() else None
    if edl_path is None:
        print("error: no EDL found — pass --edl PATH (or place <video-stem>.edl.json next to the video)",
              file=sys.stderr)
        return 1
    edl = Edl.load(str(edl_path))

    qa_result = None
    if args.no_qa:
        print("note: --no-qa — the runtime dimension is reported as missing evidence")
    else:
        qa_result = qa_mod.run_qa(video, edl=edl)

    llm = None
    try:
        from .engine.llm import LLM
        llm = LLM(llm_url=args.llm_url, discover=False)
    except Exception as exc:  # advisory layer must not fail the review
        print(f"note: model rubric unavailable: {exc}", file=sys.stderr)

    report = ed_mod.run_editorial_review(edl, qa_result=qa_result, llm=llm)
    out_path = Path(args.report).expanduser() if args.report else None
    if out_path is None:
        out_path = edl_path.with_name(edl_path.stem + ".editorial.json")
    report.save(out_path)
    for line in report.lines():
        print(line)
    print(report.summary())
    print(f"report: {_rel(out_path)}")
    return 0


# --------------------------------------------------------------------------
# serve (Phase D) — loopback-only job API
# --------------------------------------------------------------------------
def cmd_serve(args) -> int:
    from .web import server as web

    host = args.host
    if not web.is_loopback(host):
        print(
            f"error: refusing to listen on {host!r} — the job API is unauthenticated "
            "and must stay on loopback (127.0.0.1 / localhost / ::1)",
            file=sys.stderr,
        )
        return 1
    if args.work:
        import os

        os.environ["REELFORGE_WORK"] = str(Path(args.work).expanduser().resolve())
    return web.main(host=host, port=args.port)


# --------------------------------------------------------------------------
# assets (Phase J) — local SFX/meme library
# --------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    """Print what this install can and cannot do, and how to fix the gaps.

    `--json` exists for bug reports and for the desktop app, which renders the
    same data as its environment card.
    """
    import json as _json

    from . import doctor as doctor_mod

    data = doctor_mod.report()
    if getattr(args, "json", False):
        print(_json.dumps(data, indent=1))
    else:
        print(doctor_mod.format_report(data))
    return 0


def cmd_preflight(args) -> int:
    """RF-19: mode-aware readiness gate.

    Reports the effective network mode, the runtime-download inventory and
    the configured-endpoint classes; exits 1 when anything blocking is
    missing, with the exact remedy printed before any synthesis happens.
    """
    import json as _json

    from . import doctor as doctor_mod

    data = doctor_mod.preflight()
    if getattr(args, "json", False):
        print(_json.dumps(data, indent=1))
    else:
        print(doctor_mod.format_preflight(data))
    return 0 if data["ready"] else 1


def cmd_assets(args) -> int:
    from . import config as cfg_mod
    from .engine import assets as as_mod

    root = cfg_mod.asset_dir()
    if args.action == "path":
        print(root if root is not None else "(unset — export REELFORGE_ASSET_DIR)")
        return 0
    if root is None or not root.is_dir():
        print(
            f"asset library: {root or 'unset'} — drop files there or set REELFORGE_ASSET_DIR"
        )
        return 0

    t = _tick("index")
    index = as_mod.load_index(root)
    t(f"{len(index)} assets")

    if args.action == "list":
        print()
        # `describe()` returns one formatted string; iterating it yields
        # *characters*. List the assets themselves.
        for a in list(index)[: args.limit]:
            print(f"  {a.kind:<5}  {a.name}  [{', '.join(a.tags[:6])}]")
        if not index:
            print("  (no assets indexed)")
        return 0

    hits = as_mod.search(" ".join(args.query), root=root, kind=args.kind, limit=args.limit)
    if not hits:
        print(f"no assets matched: {' '.join(args.query)!r}", file=sys.stderr)
        return 1
    print()
    for a in hits:
        print(f"  {a.kind:<5}  {a.name}  [{', '.join(a.tags[:6])}]")
    return 0


def cmd_config(args) -> int:
    """Show or edit the persistent user settings (settings.json)."""
    import os

    from .config import (
        ALIGNMENT_PRECISIONS,
        ASR_BACKENDS,
        ASR_QUALITIES,
        DIARIZATION_ENGINES,
        SUBTITLE_ENGINES,
        FeatureSettings,
        load_user_settings,
        save_user_settings,
        user_settings_path,
    )

    SPEC = {
        "asr_backend": ("choice", ASR_BACKENDS),
        "asr_quality": ("choice", ASR_QUALITIES),
        "subtitle_engine": ("choice", SUBTITLE_ENGINES),
        "alignment_precision": ("choice", ALIGNMENT_PRECISIONS),
        "diarization_engine": ("choice", DIARIZATION_ENGINES),
        "clean_audio": ("bool", None),
        "diarize": ("bool", None),
        "auto_reframe": ("bool", None),
        "llm_stream": ("bool", None),
        "llm_url": ("url", None),
        "llm_secondary_url": ("url", None),
        "hyperframes_cli": ("text", None),
        "reframe_stride": ("int", None),
        "reframe_confidence": ("float", None),
        "reframe_model": ("text", None),
    }
    ENV_NAMES = {
        "asr_backend": "REELFORGE_ASR_BACKEND",
        "asr_quality": "REELFORGE_ASR_QUALITY",
        "subtitle_engine": "REELFORGE_SUBTITLE_ENGINE",
        "alignment_precision": "REELFORGE_ALIGNMENT_PRECISION",
        "diarization_engine": "REELFORGE_DIARIZATION_ENGINE",
        "clean_audio": "REELFORGE_AUDIO_CLEAN",
        "diarize": "REELFORGE_DIARIZATION",
        "auto_reframe": "REELFORGE_AUTO_REFRAME",
        "llm_stream": "REELFORGE_LLM_STREAM",
        "llm_url": "REELFORGE_LLM_URL",
        "llm_secondary_url": "REELFORGE_LLM_SECONDARY_URL",
        "hyperframes_cli": "HYPERFRAMES_CLI_PATH",
        "reframe_model": "REELFORGE_REFRAME_MODEL",
    }

    def source_of(key: str) -> str:
        env = ENV_NAMES.get(key)
        if env and (os.environ.get(env) or "").strip():
            return f"env {env}"
        if key in load_user_settings():
            return "settings.json"
        return "default"

    if args.action == "show":
        eff = FeatureSettings.from_env()
        print(f"user settings file: {user_settings_path()}")
        print("effective settings (CLI > env > settings.json > default):")
        for key in SPEC:
            _v = getattr(eff, key)
            if SPEC[key][0] == "url":
                print(f"  {key:<20} = {'configured' if _v else 'unset':<14} ({source_of(key)})")
            else:
                print(f"  {key:<20} = {_v!s:<14} ({source_of(key)})")
        return 0

    key, value = args.key, args.value
    if key not in SPEC:
        print(f"error: unknown setting {key!r} (known: {', '.join(SPEC)})", file=sys.stderr)
        return 2

    if args.action == "unset":
        user = load_user_settings()
        if key in user:
            user.pop(key, None)
            user_settings_path().write_text(
                json.dumps(user, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        print(f"{key}: unset (now {source_of(key)})")
        return 0

    if value is None:
        print(f"error: {args.action} needs a value: reelforge config set {key} <value>", file=sys.stderr)
        return 2
    kind, valid = SPEC[key]
    if kind == "choice":
        parsed = value.lower()
        if parsed not in valid:
            print(f"error: {key} must be one of {', '.join(valid)}", file=sys.stderr)
            return 2
    elif kind == "bool":
        if value.strip().lower() not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            print(f"error: {key} must be a boolean (true/false)", file=sys.stderr)
            return 2
        parsed = value.strip().lower() in {"1", "true", "yes", "on"}
    elif kind == "int":
        try:
            parsed = int(value)
        except ValueError:
            parsed = -1
        if parsed <= 0:
            print(f"error: {key} must be a positive integer", file=sys.stderr)
            return 2
    elif kind == "float":
        try:
            parsed = float(value)
        except ValueError:
            parsed = -1.0
        if not (0 < parsed <= 1):
            print(f"error: {key} must be a number between 0 and 1", file=sys.stderr)
            return 2
    elif kind == "url":
        from urllib.parse import urlsplit
        try:
            parts = urlsplit(value)
            if any(ord(c) < 33 or ord(c) == 127 or c.isspace() or c == "\\" for c in value):
                raise ValueError("control characters")
            if "?" in value or "#" in value:
                raise ValueError("query or fragment not allowed")
            if "@" in (parts.netloc or ""):
                raise ValueError("userinfo not allowed")
            if not parts.hostname:
                raise ValueError("missing host")
            if parts.port is not None and not (0 < parts.port <= 65535):
                raise ValueError("invalid port")
            if parts.scheme not in ("http", "https"):
                raise ValueError("scheme must be http or https")
        except ValueError:
            print(
                f"error: {key} must be a valid http(s) URL without credentials, "
                "query, or fragment",
                file=sys.stderr,
            )
            return 2
        parsed = value
    else:  # text
        if not value.strip():
            print(f"error: {key} must not be empty", file=sys.stderr)
            return 2
        parsed = value.strip()

    path = save_user_settings({key: parsed})
    _display = "configured" if kind == "url" else parsed
    print(f"{key} = {_display} (saved to {path})")
    return 0


# --------------------------------------------------------------------------
# tts-voices — list available voices from the Ming TTS endpoint
# --------------------------------------------------------------------------
def cmd_tts_voices(args) -> int:
    """List the voice catalog served by the configured Ming TTS endpoint."""
    from .engine.tts import TtsError, tts_settings

    settings = tts_settings(base_url=args.tts_url)
    try:
        from .engine.ming_native import list_voices
        voices = list_voices(settings.base_url)
    except TtsError:
        print("error: could not retrieve voice catalog", file=sys.stderr)
        return 1
    print(json.dumps({"voices": voices}, ensure_ascii=True))
    return 0
