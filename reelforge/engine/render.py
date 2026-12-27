"""ffmpeg render backend: burn captions, cut clips, assemble an EDL."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from . import encoders as enc_mod
from . import ffmpeg as ff
from . import incremental as inc
from .cache import Cache, _replace_retry

VO_MODES = ("duck", "mix", "replace")


def _staged_tmp(dir_: Path, suffix: str = ".mp4") -> Path:
    """mkstemp with the descriptor CLOSED.

    ``tempfile.mkstemp`` leaves the fd open; Windows refuses to unlink a file
    whose handle is still open (WinError 32), so the cleanup path would fail
    on every staged write. POSIX tolerates it — this is a Windows-only trap.
    """
    fd, path = tempfile.mkstemp(suffix=suffix, dir=dir_)
    os.close(fd)
    return Path(path)


def _publish_export(source: Path, out: Path, cancel_event=None) -> None:
    """Keep the previous export intact until the copy is ready on its volume."""
    def check_cancelled() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ff.FFCancelled("export cancelled before publication")

    check_cancelled()
    staged = _staged_tmp(out.parent)
    try:
        shutil.copyfile(source, staged)
        check_cancelled()
        _replace_retry(staged, out)
    finally:
        staged.unlink(missing_ok=True)


ASPECTS: dict[str, tuple[int, int] | None] = {
    "source": None,
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "4:3": (1440, 1080),
}


def _fontsdir() -> str | None:
    for d in (
        "/System/Library/Fonts/Supplemental",
        "/System/Library/Fonts",
        "/Library/Fonts",
    ):
        if Path(d).is_dir():
            return d
    return None


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def output_size(src_w: int, src_h: int, aspect: str = "source") -> tuple[int, int]:
    if aspect not in ASPECTS:
        raise ValueError(f"unknown aspect {aspect!r}; choose from {', '.join(ASPECTS)}")
    fixed = ASPECTS[aspect]
    if fixed:
        return fixed
    return _even(src_w), _even(src_h)


def crop_scale(src_w: int, src_h: int, aspect: str = "source", *,
               width: int | None = None) -> tuple[str, tuple[int, int]]:
    """Filter chain that centre-crops the source to `aspect`, then scales."""
    out_w, out_h = output_size(src_w, src_h, aspect)
    if width:  # preview renders
        ratio = width / out_w
        out_w, out_h = _even(width), _even(int(round(out_h * ratio)))

    if aspect == "source":
        return f"scale={out_w}:{out_h}:flags=lanczos,setsar=1", (out_w, out_h)

    ar = out_w / out_h
    vf = (
        f"crop='min(iw,ih*{ar:.6f})':'min(ih,iw/{ar:.6f})',"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
    )
    return vf, (out_w, out_h)


def _check_libass() -> None:
    if not ff.has_filter("ass"):
        raise ff.FFError(
            "this ffmpeg build has no libass ('ass' filter missing).\n"
            "The default Homebrew bottle is minimal — install the full build:\n"
            "    brew install ffmpeg-full\n"
            "ReelForge picks it up automatically (keg-only), no symlinking needed."
        )


def _ass_vf(*filters: str) -> str:
    """Chain one or more filter fragments (captions, then chapter titles)."""
    return ",".join(filters)


def _ass_filter(ass: Path) -> str:
    # Run ffmpeg from the subtitle's directory: escaping absolute paths in a
    # filter graph is a losing game.
    vf = f"ass=filename={ass.name}"
    if fonts := _fontsdir():
        vf += f":fontsdir={fonts}"
    return vf


_PRECOMPRESS_AF = "acompressor=threshold=0.12:ratio=4:attack=5:release=80,"


def _measure_loudnorm(joined: Path, target_lufs: float,
                      tp_limit: float = -1.5,
                      cancel_event=None) -> dict | None:
    """One loudnorm analysis pass over the joined audio.

    Returns {input_i, input_tp, output_i} (LUFS/dBTP) or None on any error
    (no audio stream, FFError, bad JSON, non-finite values). The single
    measurement feeds BOTH the precompression decision and the job record —
    "record measurement and applied processing", spec RF-05.
    """
    try:
        proc = ff.ffmpeg(
            [
                "-nostats",
                "-i", str(joined),
                "-vn",
                "-af", f"loudnorm=I={target_lufs}:TP={tp_limit}:LRA=11:print_format=json",
                "-f", "null", "-",
            ],
            loglevel="info",
            cancel_event=cancel_event,
        )
        # loudnorm JSON is emitted on the last lines of stderr (loglevel=info)
        text = proc.stderr or ""
        start = text.rfind("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        data = json.loads(text[start : end + 1])
        measurement = {
            "input_i": float(data["input_i"]),
            "input_tp": float(data["input_tp"]),
            "output_i": float(data.get("output_i", data["input_i"])),
        }
    except ff.FFCancelled:
        # A cancel must never be swallowed into "no measurement": the job is
        # stopping, not continuing with degraded audio info (spec RF-06).
        raise
    except (ff.FFError, KeyError, ValueError, TypeError):
        return None

    if not all(math.isfinite(v) for v in measurement.values()):
        return None
    return measurement


def _needs_precompression(
    joined: Path, target_lufs: float, tp_limit: float = -1.5,
    *, measurement: dict | None = None,
) -> bool:
    """Return True when loudnorm alone cannot reach *target_lufs* without
    violating the true-peak ceiling (i.e. the source is peak-limited and
    needs mild precompression before loudness normalisation).

    Uses the loudnorm analysis measurement (passed in, or measured here),
    then checks whether the required linear gain would push TP above the
    limit. Falls back to False on any error (no audio stream, FFError, bad JSON).
    """
    m = measurement if measurement is not None else _measure_loudnorm(joined, target_lufs, tp_limit)
    if m is None:
        return False

    # Linear gain needed to reach target integrated loudness
    gain = target_lufs - m["input_i"]
    projected_tp = m["input_tp"] + gain

    # If the first-pass output is already >0.7 LU below target AND linear
    # gain would violate the peak ceiling, precompression is needed.
    if (target_lufs - m["output_i"]) > 0.7 and projected_tp > tp_limit:
        return True
    return False



def _loudnorm_filter(joined: Path, target_lufs: float, *, preview: bool,
                     precompressed: bool | None = None) -> str:
    base = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
    if precompressed is None and not preview:
        precompressed = _needs_precompression(joined, target_lufs)
    if precompressed:
        return _PRECOMPRESS_AF + base
    return base


def burn(
    source: str | Path,
    ass: str | Path,
    out: str | Path,
    *,
    crf: int = 18,
    preset: str = "medium",
    audio_bitrate: str = "192k",
) -> Path:
    source = Path(source).expanduser().resolve()
    ass = Path(ass).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _check_libass()

    ff.ffmpeg(
        [
            "-i", source,
            "-vf", _ass_filter(ass),
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", audio_bitrate,
            "-movflags", "+faststart",
            out,
        ],
        cwd=ass.parent,
        loglevel="warning",
    )
    return out


def cut_clip(
    source: Path,
    start: float,
    end: float,
    out: Path,
    *,
    vf: str,
    crf: int,
    preset: str,
    cancel_event=None,
    encoder: enc_mod.EncoderChoice | None = None,
) -> Path:
    """Extract one clip. `-ss` before `-i` is the fast path and still frame-accurate
    when re-encoding, because ffmpeg decodes from the preceding keyframe and trims.

    RF-08: `encoder` selects the video codec + rate-control mapping (a probed
    hardware encoder or None = the historical libx264 path, byte-identical).
    """
    video_args = (
        enc_mod.encode_args(encoder, crf=crf, preset=preset)
        if encoder is not None
        else ["-c:v", "libx264", "-crf", str(crf), "-preset", preset,
              "-pix_fmt", "yuv420p"]
    )
    ff.ffmpeg(
        [
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", source,
            "-vf", vf,
            *video_args,
            # No `-r 30`: forcing 30 fps on 60 fps gameplay halves temporal
            # detail and on 24 fps film duplicates frames. Parts are cut with
            # the source's own timing, and concat requires them to agree —
            # which they do, because they all come from the same source.
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            out,
        ],
        loglevel="warning",
        cancel_event=cancel_event,
    )
    return out


def concat(parts: list[Path], out: Path, *, cancel_event=None) -> Path:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    try:
        ff.ffmpeg(
            ["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", "-movflags", "+faststart", out],
            loglevel="warning",
            cancel_event=cancel_event,
        )
    finally:
        # Build scratch: the concat listing is removed once the mux is done so
        # it doesn't linger in the work dir (or shadow `out` on a later render
        # that reuses the same output name).
        listing.unlink(missing_ok=True)
    return out


def _valid_media(path: Path) -> bool:
    """Probe-verify a cached artifact before serving it (RF-07 repair).

    Presence and size alone cannot detect a truncated or tail-corrupt entry
    written by an external actor or a failed commit; one ffprobe per render
    is negligible and makes every served artifact probe-clean.
    """
    try:
        ff.ffprobe(path)
        return True
    except (ff.FFError, OSError, ValueError):
        return False


def concat_reencode(parts: list[Path], out: Path, *, crf: int, preset: str,
                    cancel_event=None,
                    encoder: enc_mod.EncoderChoice | None = None) -> Path:
    """Re-encoding concat fallback (RF-07): correct output when the parts'
    stream layouts are not mutually compatible, so stream copy would be
    unsound. Same encoder mapping as `cut_clip` (RF-08), re-encoded through
    the concat demuxer."""
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    try:
        ff.ffmpeg(
            ["-f", "concat", "-safe", "0", "-i", listing,
             *(enc_mod.encode_args(encoder, crf=crf, preset=preset)
               if encoder is not None
               else ["-c:v", "libx264", "-crf", str(crf), "-preset", preset,
                     "-pix_fmt", "yuv420p"]),
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
             "-movflags", "+faststart", out],
            loglevel="warning", cancel_event=cancel_event,
        )
    finally:
        listing.unlink(missing_ok=True)
    return out


def _tts_graph(
    tts_files: list[tuple[float, Path]],
    first_input: int,
    *,
    vo_mode: str,
    vo_vol: float,
    lufs: float | None,
) -> tuple[list[str], str]:
    """Filter chains that place delayed TTS segments on the final timeline
    and mix them against the joined clip's audio. `first_input` is the input
    index of the first TTS file (0 = joined clip, 1..N = overlays if any).

    Returns (chains, audio_map_label):
      * duck    - the source audio is sidechain-compressed whenever any
                  segment is playing, then everything is mixed;
      * mix     - plain mix, source keeps its full level;
      * replace - the output audio is the voice-over alone.
    """
    if vo_mode not in VO_MODES:
        raise ValueError(f"unknown voice-over mode {vo_mode!r} (expected {', '.join(VO_MODES)})")
    n = len(tts_files)
    labels: list[str] = []
    chains: list[str] = []
    for j, (off, _p) in enumerate(tts_files):
        ms = max(0, int(round(off * 1000)))
        label = f"vo{j}"
        labels.append(label)
        chains.append(
            f"[{first_input + j}:a]adelay={ms},aresample=48000,volume={vo_vol:g}[{label}]"
        )

    if vo_mode == "replace":
        if n == 1:
            chains[-1] = chains[-1][:-len("[vo0]")] + "[mix]"
        else:
            chains.append("[" + "][".join(labels) + f"]amix=inputs={n}:normalize=0[mix]")
    else:
        if vo_mode == "duck":
            # A dedicated trigger track (the sum of all segments) drives one
            # compressor on the source, instead of N compressors in series.
            if n == 1:
                # one segment: it is the trigger directly
                chains.append(
                    "[0:a][vo0]sidechaincompress=threshold=0.015:ratio=3:attack=50:"
                    "release=400:level_sc=1[ducked]"
                )
            else:
                chains.append("[" + "][".join(labels) + f"]amix=inputs={n}:normalize=0[trig]")
                chains.append(
                    "[0:a][trig]sidechaincompress=threshold=0.015:ratio=3:attack=50:"
                    "release=400:level_sc=1[ducked]"
                )
            src, mix_in = "ducked", 1 + n
        else:  # mix
            src, mix_in = "0:a", 1 + n
        chains.append(
            f"[{src}]" + "[" + "][".join(labels) + f"]amix=inputs={mix_in}:normalize=0[mix]"
        )

    if lufs is not None:
        # With -filter_complex, -af would never see this stream: loudnorm has
        # to live inside the graph.
        chains.append(f"[mix]loudnorm=I={lufs}:TP=-1.5:LRA=11[afout]")
        return chains, "[afout]"
    return chains, "[mix]"


def render_edl(
    *,
    source: str | Path,
    edl,
    out: str | Path,
    cache: Cache,
    aspect: str = "source",
    crf: int = 18,
    preset: str = "veryfast",
    ass: str | Path | list[str | Path] | None = None,
    target_lufs: float | None = -14.0,
    preview: bool = False,
    progress=None,
    vf_for_clip=None,
    overlay_graph: str | None = None,
    overlay_inputs: list[str | Path] | None = None,
    overlay_key: str = "",
    tts_tracks: list[tuple[float, str | Path]] | None = None,
    vo_mode: str = "duck",
    vo_vol: float = 1.0,
    cancel_event=None,
    encoder: enc_mod.EncoderChoice | None = None,
) -> dict:
    """Cut every clip, join them, then burn captions + normalise loudness once.

    `vf_for_clip(i, clip, base_vf) -> str` lets a caller override the per-clip
    filter chain — that is how `--auto-reframe` swaps the static centre crop for
    a time-varying per-clip crop.

    `overlay_graph` is a pre-built `;`-separated ffmpeg filter graph (see
    `hyperframes.compose_filter`) whose first chain consumes `[base]` and whose
    last chain emits `[outv]`, applied in the same pass as caption burn-in.
    `overlay_inputs` are the transparent WebMs it references, passed as real
    `-i` inputs (input 1 onwards): absolute paths inside a filter graph are
    unescapable on Windows, and `movie=` with a loop option never terminates.

    `tts_tracks` is a list of (offset_s, wav_path): pre-synthesized voice-over
    segments placed at final-timeline offsets, mixed into the audio in the
    same pass (see `_tts_graph`). `vo_mode` picks duck|mix|replace, `vo_vol`
    scales the voice level (1.0 = as synthesized).

    RF-08: `encoder` is a probed `EncoderChoice` (hardware or software). The
    encoder name joins every encode-dependent cache identity, so switching
    encoders rebuilds exactly the stages whose bytes change, and the default
    (None = libx264) keeps every existing entry valid.
    """
    source = Path(source).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    ass_list = (
        [Path(a).expanduser().resolve() for a in ass]
        if isinstance(ass, (list, tuple))
        else ([Path(ass).expanduser().resolve()] if ass else [])
    )

    src_w = int(edl.source.get("width") or 1920)
    src_h = int(edl.source.get("height") or 1080)
    preview_w = 640 if preview else None
    vf, (out_w, out_h) = crop_scale(src_w, src_h, aspect, width=preview_w)

    if preview:
        crf = 30
        preset = "ultrafast"

    # Both render branches burn captions; check once, with the actionable
    # message, instead of letting a raw ffmpeg error through the overlay path.
    if ass_list:
        _check_libass()

    # RF-07: per-clip filter chains are fingerprinted inside each part's own
    # cache identity (see `incremental.part_identity`), not in one whole-EDL
    # hash — so a re-planned crop track re-cuts exactly the clips whose chain
    # changed. The error-state rule is preserved: a failing `vf_for_clip` is
    # itself a distinct state and must be part of the identity, otherwise a
    # constant here would collapse every variant of the plan into one entry.
    def _clip_vf(i, clip) -> str:
        if not vf_for_clip:
            return vf
        try:
            return vf_for_clip(i, clip, vf)
        except Exception as exc:
            return f"<error {type(exc).__name__}>"

    # -- visual stage: one cache identity PER clip (RF-07) ------------------
    # Position-independent: the source, the clip range, that clip's own
    # filter chain, the output geometry and the encode settings. Reordering or
    # editing unrelated scenes never re-cuts an untouched part.
    parts: list[Path] = []
    part_ids: list[dict] = []
    probes = inc.PartProbes()
    for i, clip in enumerate(edl.clips):
        clip_vf = _clip_vf(i, clip)
        pid = inc.part_identity(cache, source, clip.start, clip.end,
                                vf=clip_vf, aspect=aspect,
                                out_w=out_w, out_h=out_h, crf=crf, preset=preset,
                                enc=encoder.name if encoder is not None else None)
        pd = cache.dir_for("render-part", pid)
        p = pd / "part.mp4"
        outputs = {"part.mp4": p}
        with cache.lock(f"produce-{pd.name}"):
            cached = (cache.stage_complete(pd, outputs, min_bytes={"part.mp4": 1000})
                      and inc.part_usable(p, clip.duration, probes=probes))
            if not cached:
                staged = _staged_tmp(pd)
                try:
                    cut_clip(source, clip.start, clip.end, staged, vf=clip_vf,
                             crf=crf, preset=preset, cancel_event=cancel_event,
                             encoder=encoder)
                    cache.write_file(p, staged)
                    cache.complete_stage(pd, stage="render-part", outputs=outputs)
                finally:
                    staged.unlink(missing_ok=True)
        parts.append(p)
        part_ids.append(pid)
        if progress:
            progress(i + 1, len(edl.clips), cached)

    # -- visual assembly: concat of the ordered part identities -------------
    # Caption/TTS/overlay parameters are NOT in this key — they belong to the
    # final assembly below, so a caption change never re-cuts parts.
    d = cache.dir_for(
        "render",
        {
            # size alone collides: a different source of the same byte count
            # (or an in-place edit) would serve stale part files.
            "src": cache.fingerprint(source),
            "parts": part_ids,
            "aspect": aspect,
            "w": out_w,
            "h": out_h,
            "v": 2,
        },
    )
    joined = d / "joined.mp4"
    joined_outputs = {"joined.mp4": joined}
    with cache.lock(f"produce-{d.name}"):
        if not (cache.stage_complete(d, joined_outputs, min_bytes={"joined.mp4": 1000})
                and _valid_media(joined)):
            # Do not expose a shared concat list or a partially written MP4.
            staged = _staged_tmp(d)
            try:
                compatible, _reason = inc.concat_compatible(parts, probes=probes)
                if compatible:
                    concat(parts, staged, cancel_event=cancel_event)
                else:
                    concat_reencode(parts, staged, crf=crf, preset=preset,
                                    cancel_event=cancel_event, encoder=encoder)
                cache.write_file(joined, staged)
                cache.complete_stage(d, stage="render", outputs=joined_outputs)
            finally:
                staged.unlink(missing_ok=True)

    # -- final assembly (RF-07): cached separately from parts and joined ----
    # Key: the joined digest (any visual change rebuilds it), caption digests,
    # overlay plan + overlay file digests, loudness target, encode settings,
    # voice-over settings and the TTS (offset, digest) list. A caption/TTS/
    # overlay-only change rebuilds JUST this pass — parts and joined survive.
    final_key = {
        "joined": cache.digest_file(joined),
        "ass": [cache.digest_file(a) for a in ass_list],
        "overlay": overlay_key,
        "overlay_inputs": [
            cache.digest_file(Path(p).expanduser().resolve())
            for p in (overlay_inputs or [])
        ],
        "lufs": target_lufs,
        "crf": crf,
        "preset": preset,
        "preview": preview,
        "vo_mode": vo_mode,
        "vo_vol": vo_vol,
        "tts": [
            (round(float(off), 3), cache.digest_file(Path(p).expanduser().resolve()))
            for off, p in (tts_tracks or [])
        ],
        "v": 1,
    }
    # RF-08: hardware encoder changes the final pass's bytes; included only
    # for hardware so the software default keeps existing final entries valid.
    if encoder is not None and encoder.is_hardware:
        final_key["enc"] = encoder.name
    fd = cache.dir_for("render-final", final_key)
    final_entry = fd / "final.mp4"
    audio_entry = fd / "audio.json"

    audio_info: dict | None = None
    if Cache.hit(final_entry, min_bytes=1000) and _valid_media(final_entry):
        # Everything upstream is unchanged: copy the validated final assembly
        # instead of re-encoding, and reuse the recorded loudness measurement.
        if audio_entry.is_file():
            try:
                audio_info = json.loads(audio_entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                audio_info = None
    else:
        # One loudnorm analysis pass: feeds the precompression decision AND the
        # recorded measurement (spec RF-05 — record measurement and applied
        # processing). None when loudness normalisation is off or in preview.
        if target_lufs is not None and not preview:
            audio_info = _measure_loudnorm(joined, target_lufs, cancel_event=cancel_event)
            if audio_info is not None:
                audio_info["precompression_needed"] = _needs_precompression(
                    joined, target_lufs, measurement=audio_info)

        tts_files: list[tuple[float, Path]] = [
            (float(off), Path(p).expanduser().resolve()) for off, p in (tts_tracks or [])
        ]
        staged = _staged_tmp(fd)
        codectail = [
            *(enc_mod.encode_args(encoder, crf=crf, preset=preset)
              if encoder is not None
              else ["-c:v", "libx264", "-crf", str(crf), "-preset", preset,
                    "-pix_fmt", "yuv420p"]),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            staged,
        ]
        cwd = ass_list[0].parent if ass_list else d

        try:
            if overlay_graph:
                # One filter_complex: burn captions into [base], then overlay the
                # HyperFrames segments onto it. Overlays are inputs 1..N (absolute,
                # so cwd does not matter for them), but the ASS filter needs the
                # subtitle's *own* directory as cwd — burning `ass=filename=x.ass`
                # from anywhere else fails with `ass_read_file: fopen failed`.
                overlay_files = [str(Path(p).expanduser().resolve()) for p in (overlay_inputs or [])]
                chain = (
                    f"[0:v]{_ass_vf(*[_ass_filter(a) for a in ass_list])}[base]"
                    if ass_list
                    else "[0:v]null[base]"
                )
                args: list = ["-i", joined]
                for f in overlay_files:
                    args += ["-i", f]
                if tts_files:
                    # TTS wavs follow the overlay inputs; their indices shift by N.
                    for _off, p in tts_files:
                        args += ["-i", str(p)]
                    tts_chains, audio_map = _tts_graph(
                        tts_files, 1 + len(overlay_files),
                        vo_mode=vo_mode, vo_vol=vo_vol, lufs=target_lufs,
                    )
                    args += ["-filter_complex", chain + ";" + overlay_graph + ";" + ";".join(tts_chains),
                             "-map", "[outv]", "-map", audio_map]
                    args += codectail
                    ff.ffmpeg(args, cwd=cwd, loglevel="warning", cancel_event=cancel_event)
                else:
                    args += ["-filter_complex", chain + ";" + overlay_graph,
                             # video comes from the graph; audio is passed through from the
                             # joined clip. Mapping only the graph silently dropped the
                             # whole audio track (and made -af/-c:a dead options).
                             "-map", "[outv]", "-map", "0:a?"]
                    if target_lufs is not None:
                        af = _loudnorm_filter(joined, target_lufs, preview=preview,
                                             precompressed=(audio_info or {}).get("precompression_needed"))
                        args += ["-af", af]
                    args += codectail
                    ff.ffmpeg(args, cwd=cwd, loglevel="warning", cancel_event=cancel_event)
            elif tts_files:
                # Voice-over without overlays: one filter_complex for the audio mix
                # (and the ASS burn-in if any), video mapped from the graph or raw.
                args = ["-i", joined] + [["-i", str(p)] for _off, p in tts_files]
                tts_chains, audio_map = _tts_graph(
                    tts_files, 1, vo_mode=vo_mode, vo_vol=vo_vol, lufs=target_lufs,
                )
                if ass_list:
                    graph = (
                        f"[0:v]{_ass_vf(*[_ass_filter(a) for a in ass_list])}[outv];"
                        + ";".join(tts_chains)
                    )
                    video_map = "[outv]"
                else:
                    graph = ";".join(tts_chains)
                    video_map = "0:v"
                args += ["-filter_complex", graph, "-map", video_map, "-map", audio_map]
                args += codectail
                ff.ffmpeg(args, cwd=cwd, loglevel="warning", cancel_event=cancel_event)
            else:
                args = ["-i", joined]
                if ass_list:
                    args += ["-vf", _ass_vf(*[_ass_filter(a) for a in ass_list])]
                if target_lufs is not None:
                    af = _loudnorm_filter(joined, target_lufs, preview=preview,
                                         precompressed=(audio_info or {}).get("precompression_needed"))
                    args += ["-af", af]
                args += codectail
                ff.ffmpeg(args, cwd=cwd, loglevel="warning", cancel_event=cancel_event)

            # Validate the assembled file before committing it: a corrupt final
            # would otherwise be served to every later render (RF-07 repair).
            ff.ffprobe(staged)
            cache.write_file(final_entry, staged)
            if audio_info is not None:
                cache.write_atomic_text(audio_entry, json.dumps(audio_info, sort_keys=True))
        finally:
            staged.unlink(missing_ok=True)

    _publish_export(final_entry, out, cancel_event)
    total = sum(c.duration for c in edl.clips)
    return {
        "out": str(out),
        "size": (out_w, out_h),
        "duration": round(total, 3),
        "clips": len(parts),
        "bytes": out.stat().st_size,
        "workdir": str(fd),
        "audio": audio_info,
        "encoder": (
            {"name": encoder.name, "kind": encoder.kind,
             "reason": encoder.reason,
             "approximate_quality": encoder.approximate_quality}
            if encoder is not None else None
        ),
    }
