"""RF-07 — incremental scene rendering: identity, reuse, repair, fallbacks.

The fake FFmpeg harness below models the cache-visible behaviour of the three
producer stages (cut → concat → final) with self-describing media files: each
"encoded" file carries a JSON header (duration, audio presence, codec) that the
fake ffprobe reads back. That keeps the unit suite offline while still exercising
the real render_edl control flow — cache hits, part reuse, concat compatibility,
corruption repair and the final-pass-only rebuilds.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reelforge import edl as edl_mod
from reelforge.engine import ffmpeg as ff
from reelforge.engine import render
from reelforge.engine.cache import Cache

MAGIC = b"RFK1"
PAD = 2048  # keep every fake media file above the 1000-byte cache floor


# ---------------------------------------------------------------- harness

def _write_media(path: Path, duration: float, *, has_audio: bool = True,
                 codec: str = "h264", extra: dict | None = None) -> dict:
    meta = {"duration": round(float(duration), 6), "has_audio": has_audio,
            "codec": codec}
    if extra:
        meta.update(extra)
    header = json.dumps(meta, sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + len(header).to_bytes(4, "big") + header + b"\x00" * PAD)
    return meta


def _read_meta(path: Path) -> dict:
    data = Path(path).read_bytes()
    if not data.startswith(MAGIC) or len(data) < 8:
        raise ff.FFError(f"corrupt media file: {path}")
    n = int.from_bytes(data[4:8], "big")
    return json.loads(data[8:8 + n].decode())


def _fake_ffprobe(path):
    meta = _read_meta(path)
    streams = [{"codec_type": "video", "codec_name": meta.get("codec", "h264"),
                "width": 1920, "height": 1080, "pix_fmt": "yuv420p",
                "r_frame_rate": "30/1"}]
    if meta.get("has_audio"):
        streams.append({"codec_type": "audio", "codec_name": "aac",
                        "sample_rate": "48000", "channels": 2})
    return {"streams": streams, "format": {"duration": str(meta["duration"])}}


class FakeFFmpeg:
    """Counts producer invocations by stage and writes self-describing files."""

    def __init__(self):
        self.calls = {"cut": 0, "concat": 0, "reencode": 0, "final": 0,
                      "loudnorm": 0}

    def __call__(self, args, **kwargs):
        out = Path(args[-1])

        # loudnorm analysis pass: "-f null -", output on stdout
        if args[-1] == "-" or ("-f" in args and "null" in args):
            self.calls["loudnorm"] += 1
            return SimpleNamespace(
                stderr='{"input_i": "-20.0", "input_tp": "-1.0", '
                       '"output_i": "-21.0"}', returncode=0)

        # per-clip cut: "-ss <start> -to <end> -i <source> ..."
        if "-ss" in args:
            self.calls["cut"] += 1
            start = float(args[args.index("-ss") + 1])
            end = float(args[args.index("-to") + 1])
            src_meta = _read_meta(Path(args[args.index("-i") + 1]))
            _write_media(out, end - start, has_audio=src_meta.get("has_audio", True),
                         extra={"src_meta": src_meta.get("codec")})
            return SimpleNamespace(stderr="", returncode=0)

        # concat of parts: "-f concat -safe 0 -i <listing> ..."
        if args[:2] == ["-f", "concat"]:
            listing = Path(args[args.index("-i") + 1])
            parts = [Path(line.split(" ", 1)[1].strip("'"))
                     for line in listing.read_text().splitlines() if line.strip()]
            metas = [_read_meta(p) for p in parts]
            total = sum(m["duration"] for m in metas)
            # The join's bytes must reflect part ORDER, so a reorder rebuilds
            # the join digest (and therefore the final pass) in the fake too.
            extra = {"parts": [str(p) + ":" + str(m["duration"])
                               for p, m in zip(parts, metas, strict=False)]}
            if "-c" in args and args[args.index("-c") + 1] == "copy":
                self.calls["concat"] += 1
                kind = "copy"
            else:
                self.calls["reencode"] += 1
                kind = "reencode"
            _write_media(out, total, has_audio=metas[0].get("has_audio", True),
                         extra={**extra, "join_kind": kind})
            return SimpleNamespace(stderr="", returncode=0)

        # final assembly pass: last arg is the staged output
        self.calls["final"] += 1
        inp = Path(args[args.index("-i") + 1])
        in_meta = _read_meta(inp) if inp.is_file() else {"duration": 0.0}
        _write_media(out, in_meta["duration"],
                     has_audio=in_meta.get("has_audio", True),
                     extra={"joined": str(inp)})
        return SimpleNamespace(stderr="", returncode=0)


@pytest.fixture()
def harness(monkeypatch):
    fake = FakeFFmpeg()
    monkeypatch.setattr(ff, "ffmpeg", fake)
    monkeypatch.setattr(ff, "ffprobe", _fake_ffprobe)
    # Loudness measurement is RF-05 territory; stub it so these tests stay
    # focused on RF-07 control flow.
    monkeypatch.setattr(render, "_measure_loudnorm",
                        lambda *a, **k: {"input_i": -20.0, "input_tp": -1.0,
                                         "output_i": -21.0})
    monkeypatch.setattr(render, "_check_libass", lambda: None)
    return fake


def _edl(clips, *, has_audio=True):
    return edl_mod.Edl(
        source={"width": 1920, "height": 1080, "duration": 30.0,
                "has_audio": has_audio},
        clips=tuple(edl_mod.Clip(start=s, end=e) for s, e in clips),
    )


def _source(tmp_path: Path, *, has_audio=True) -> Path:
    src = tmp_path / "source.mp4"
    _write_media(src, 30.0, has_audio=has_audio)
    return src


def _render(tmp_path: Path, cache: Cache, source: Path, edl, out: Path, **kw):
    return render.render_edl(source=source, edl=edl, out=out, cache=cache, **kw)


# ---------------------------------------------------------------- tests

@pytest.mark.parametrize('warm', [False, True])
@pytest.mark.parametrize('failure', ['disk', 'cancel'])
def test_publication_preserves_previous_export(tmp_path, harness, monkeypatch, warm, failure):
    from threading import Event

    cache = Cache(tmp_path / 'cache')
    src, edl = _source(tmp_path), _edl([(0, 2), (2, 4)])
    folder = tmp_path / 'exports'
    folder.mkdir()
    out = folder / 'master.mp4'
    if warm:
        _render(tmp_path, cache, src, edl, out)
    out.write_bytes(b'previous master')
    cancel = Event()
    copy = render.shutil.copyfile

    def interrupted_copy(source, destination, **kwargs):
        if Path(destination).parent != folder:
            return copy(source, destination, **kwargs)
        Path(destination).write_bytes(b'incomplete')
        if failure == 'disk':
            raise OSError('out of space')
        cancel.set()
        return copy(source, destination, **kwargs)

    monkeypatch.setattr(render.shutil, 'copyfile', interrupted_copy)
    with pytest.raises(OSError if failure == 'disk' else ff.FFCancelled):
        _render(tmp_path, cache, src, edl, out, cancel_event=cancel)
    assert out.read_bytes() == b'previous master'
    assert list(folder.iterdir()) == [out]


def test_identical_inputs_are_fully_cached(tmp_path, harness):
    """Same inputs twice: zero producer calls, byte-identical output."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    out1 = tmp_path / "o1.mp4"
    out2 = tmp_path / "o2.mp4"

    s1 = _render(tmp_path, cache, src, edl, out1, target_lufs=-14.0)
    assert harness.calls == {"cut": 2, "concat": 1, "reencode": 0,
                             "final": 1, "loudnorm": 0}
    assert s1["clips"] == 2 and Path(s1["out"]).is_file()

    s2 = _render(tmp_path, cache, src, edl, out2, target_lufs=-14.0)
    assert harness.calls["cut"] == 2, "parts must be reused, not re-cut"
    assert harness.calls["concat"] == 1, "join must be reused, not re-run"
    assert harness.calls["final"] == 1, "final pass must be reused"
    assert s2["workdir"] == s1["workdir"]
    assert out1.read_bytes() == out2.read_bytes()


def test_reorder_probes_each_unchanged_part_once(tmp_path, harness, monkeypatch):
    cache = Cache(tmp_path / 'cache')
    src = _source(tmp_path)
    out = tmp_path / 'out.mp4'
    spans = [(0, 2), (2, 4)]
    _render(tmp_path, cache, src, _edl(spans), out)
    seen = []

    def probe(path):
        if Path(path).name == 'part.mp4':
            seen.append(path)
        return _fake_ffprobe(path)

    monkeypatch.setattr(ff, 'ffprobe', probe)
    _render(tmp_path, cache, src, _edl(spans[::-1]), out)
    assert len(seen) == len(set(seen)) == 2


def test_probe_rechecks_replaced_part(tmp_path, harness):
    part = _source(tmp_path)
    probe = render.inc.PartProbes()
    first = probe(part)
    replacement = tmp_path / 'replacement.mp4'
    _write_media(replacement, 15.0, has_audio=True)
    replacement.replace(part)
    assert probe(part) != first


def test_reorder_reuses_parts_but_rebuilds_join_and_final(tmp_path, harness):
    """Position-independent part identity: reordering re-cuts nothing."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl_a = _edl([(0.0, 2.0), (2.0, 4.0)])
    edl_b = _edl([(2.0, 4.0), (0.0, 2.0)])  # same clips, swapped order
    _render(tmp_path, cache, src, edl_a, tmp_path / "a.mp4")

    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl_b, tmp_path / "b.mp4")
    assert harness.calls["cut"] == 0, "untouched parts must be reused"
    assert harness.calls["concat"] == 1, "join order changed → rebuild"
    assert harness.calls["final"] == 1, "join digest changed → final rebuild"


def test_editing_one_clip_only_recuts_that_clip(tmp_path, harness):
    """A changed clip range invalidates exactly that part."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl_a = _edl([(0.0, 2.0), (2.0, 4.0)])
    edl_b = _edl([(0.0, 2.0), (3.0, 5.0)])  # second clip edited
    _render(tmp_path, cache, src, edl_a, tmp_path / "a.mp4")

    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl_b, tmp_path / "b.mp4")
    assert harness.calls["cut"] == 1, "only the edited clip re-cuts"
    assert harness.calls["concat"] == 1
    assert harness.calls["final"] == 1


def test_caption_change_rebuilds_only_final(tmp_path, harness):
    """Captions live in the final key: parts and join survive a caption swap."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    ass = tmp_path / "caps.ass"
    ass.write_text("[Script Info]\n; v1\n", encoding="utf-8")

    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4")
    harness.calls = {k: 0 for k in harness.calls}
    ass.write_text("[Script Info]\n; v2 — different captions\n", encoding="utf-8")
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4", ass=ass)

    assert harness.calls["cut"] == 0, "caption change must not re-cut parts"
    assert harness.calls["concat"] == 0, "caption change must not re-join"
    assert harness.calls["final"] == 1, "caption change rebuilds the final pass"


def test_tts_change_rebuilds_only_final(tmp_path, harness):
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 4.0)])
    wav = tmp_path / "vo.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * PAD)

    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4",
            tts_tracks=[(0.0, wav)])
    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4",
            tts_tracks=[(0.5, wav)])  # offset moved
    assert harness.calls["cut"] == 0
    assert harness.calls["concat"] == 0
    assert harness.calls["final"] == 1


def test_overlay_change_rebuilds_only_final(tmp_path, harness):
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 4.0)])
    ov = tmp_path / "overlay.webm"
    _write_media(ov, 1.0, has_audio=False, codec="vp9")

    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4",
            overlay_graph="[0:v]null[outv]", overlay_inputs=[ov], overlay_key="k1")
    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4",
            overlay_graph="[0:v]null[outv]", overlay_inputs=[ov], overlay_key="k2")
    assert harness.calls["cut"] == 0
    assert harness.calls["concat"] == 0
    assert harness.calls["final"] == 1


def test_corrupt_part_is_recut_and_repaired(tmp_path, harness):
    """A truncated/garbage cached part fails part_usable and is re-cut."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4")

    part_dirs = sorted((tmp_path / "cache").glob("render-part-*"))
    victim = part_dirs[0] / "part.mp4"
    victim.write_bytes(b"garbage" * 400)  # corrupt, but > 1000 bytes

    harness.calls = {k: 0 for k in harness.calls}
    stats = _render(tmp_path, cache, src, edl, tmp_path / "b.mp4")
    assert harness.calls["cut"] == 1, "corrupt part must be re-cut"
    assert Path(stats["out"]).is_file()
    # repaired entry probes clean and matches the clip duration
    meta = _read_meta(victim)
    assert abs(meta["duration"] - 2.0) <= 0.5


def test_corrupt_join_is_rebuilt_from_cached_parts(tmp_path, harness):
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4")

    joined = next((tmp_path / "cache").glob("render-*/joined.mp4"))
    joined.write_bytes(b"garbage" * 400)

    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4")
    assert harness.calls["cut"] == 0, "parts survive a corrupt join"
    assert harness.calls["concat"] == 1, "join is rebuilt"
    # The rebuilt join is byte-identical to the original (same parts, same
    # order), so its digest is unchanged and the cached final assembly stays
    # valid — the repair must not cascade into an unnecessary final rebuild.
    assert harness.calls["final"] == 0
    assert _read_meta(joined)["duration"] == pytest.approx(4.0)


def test_corrupt_final_is_rebuilt_from_cached_upstream(tmp_path, harness):
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4")

    fpath = next((tmp_path / "cache").glob("render-final-*/final.mp4"))
    fpath.write_bytes(b"garbage" * 400)

    harness.calls = {k: 0 for k in harness.calls}
    stats = _render(tmp_path, cache, src, edl, tmp_path / "b.mp4",
                     target_lufs=-14.0)
    assert harness.calls["cut"] == 0
    assert harness.calls["concat"] == 0
    assert harness.calls["final"] == 1, "final pass rebuilds from cached upstream"
    assert Path(stats["out"]).is_file()
    # the loudness measurement is recorded alongside the rebuilt final
    audio_entry = fpath.parent / "audio.json"
    assert audio_entry.is_file()
    recorded = json.loads(audio_entry.read_text())
    assert recorded["input_i"] == -20.0


def test_source_without_audio_uses_stream_copy_concat(tmp_path, harness):
    """None-audio parts are compatible only when ALL parts lack audio."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path, has_audio=False)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)], has_audio=False)
    stats = _render(tmp_path, cache, src, edl, tmp_path / "a.mp4",
                    target_lufs=None)
    assert harness.calls["concat"] == 1, "None==None audio is compatible"
    assert harness.calls["reencode"] == 0
    probe = _fake_ffprobe(Path(stats["out"]))
    assert all(s["codec_type"] != "audio" for s in probe["streams"])


def test_divergent_part_signatures_force_reencode(tmp_path, harness):
    """Stream copy is abandoned when a cached part's signature diverges.

    The compatibility decision is made when the join is (re)built: a cached
    part that probes clean but with a different codec makes stream copy
    unsound, so the join falls back to a re-encode.
    """
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4")

    part_dirs = sorted((tmp_path / "cache").glob("render-part-*"))
    replacement = part_dirs[1] / "part.mp4"
    _write_media(replacement, 2.0, codec="hevc")  # divergent but valid producer output
    cache.complete_stage(replacement.parent, stage="render-part", outputs={replacement.name: replacement})
    # Invalidate the join so the compatibility decision is re-made.
    joined = next((tmp_path / "cache").glob("render-*/joined.mp4"))
    joined.write_bytes(b"garbage" * 400)

    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4")
    assert harness.calls["cut"] == 0, "parts themselves stay cached"
    assert harness.calls["concat"] == 0
    assert harness.calls["reencode"] == 1, "incompatible parts → re-encode join"


def test_failing_vf_for_clip_is_a_distinct_state_and_renders(tmp_path, harness):
    """The error-state rule: a raising vf_for_clip yields a recorded error
    identity per clip (never a crash, never a collapsed constant)."""
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])

    def boom(i, clip, base_vf):
        raise ValueError(f"reframe failed for clip {i}")

    stats = _render(tmp_path, cache, src, edl, tmp_path / "a.mp4",
                    vf_for_clip=boom)
    assert harness.calls["cut"] == 2
    assert Path(stats["out"]).is_file()

    # The error identities differ per clip index → two distinct part dirs.
    part_dirs = sorted((tmp_path / "cache").glob("render-part-*"))
    assert len(part_dirs) == 2

    # A working vf for one clip re-cuts only that clip; the error state is
    # itself cached content, so the erroring clip stays untouched.
    harness.calls = {k: 0 for k in harness.calls}

    def half(i, clip, base_vf):
        if i == 0:
            raise ValueError("still broken")
        return "scale=1920:1080"

    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4", vf_for_clip=half)
    assert harness.calls["cut"] == 1, "only clip 0 (error → working vf) re-cuts"


def test_progress_reports_cached_flags(tmp_path, harness):
    cache = Cache(tmp_path / "cache")
    src = _source(tmp_path)
    edl = _edl([(0.0, 2.0), (2.0, 4.0)])
    seen: list[tuple[int, int, bool]] = []

    def progress(i, n, cached):
        seen.append((i, n, cached))

    _render(tmp_path, cache, src, edl, tmp_path / "a.mp4", progress=progress)
    assert seen == [(1, 2, False), (2, 2, False)]
    harness.calls = {k: 0 for k in harness.calls}
    _render(tmp_path, cache, src, edl, tmp_path / "b.mp4", progress=progress)
    assert seen == [(1, 2, False), (2, 2, False), (1, 2, True), (2, 2, True)]
