"""Exercise the actual decoder, catalog, sample clock and non-destructive audio paths."""

import shutil
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from reelforge.engine.ffmpeg import ffmpeg
from reelforge.studio import Brief, EffectsTrack, Placement, Project, Scene, digest, library, load, save
from reelforge.studio.director import Directors
from reelforge.studio.finish import locked, picture
from reelforge.studio.library import Sources, resolve, rhythm, scan, search
from reelforge.studio.mixer import RATE, loop_to, mix
from reelforge.studio.sound import Choice, direct, event_time
from reelforge.web.server import create_app

pytestmark = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools required"
)


def fixture(file, hz=440, seconds=1):
    file.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(file), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        w.writeframes(
            (9000 * np.sin(2 * np.pi * hz * np.arange(int(RATE * seconds)) / RATE)).astype("<i2").tobytes()
        )
    return file


def samples(file):
    with wave.open(str(file)) as w:
        assert (w.getframerate(), w.getnchannels()) == (RATE, 2)
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(float) / 32768


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "studio" / "test"
    wav = fixture(root / "voice" / "take.wav")
    cut = dict(start=0, frames=90, beat=15, words=[], audio="voice/take.wav", sha=digest(wav))
    s = Scene(
        narration="A quiet click.",
        title="Switch",
        labels=["Switch"],
        values=[],
        graphic="type",
        camera="lock",
        anchor="click",
        sound="tick",
        transition="cut",
    )
    p = Project(brief=Brief(topic="Switches"), scenes=[s])
    p.audio.ai = False
    return root, p, [cut]


def test_scan_recursive_incremental_metadata_and_unreadable(tmp_path, monkeypatch):
    src = tmp_path / "sources"
    click = fixture(src / "buttons" / "soft-click.wav")
    originals = {click: digest(click)}
    for suffix in ["mp3", "flac", "ogg", "m4a"]:
        other = src / ("tagged." + suffix)
        ffmpeg(["-i", str(click), "-metadata", "title=Emerald", "-metadata", "genre=Calm", str(other)])
        originals[other] = digest(other)
    (src / "bad.wav").write_bytes(b"bad")
    lib = tmp_path / "studio"
    sources = Sources(sfx=[str(src), str(click)])
    _, items, errors = scan(lib, sources)
    assert len(items) == 5 and len(errors) == 1
    assert search(items, "buttons click")[0]["name"] == "soft-click.wav"
    assert len(search(items, "Emerald")) >= 3
    assert all(digest(f) == h for f, h in originals.items())
    old_id = search(items, "buttons")[0]["id"]
    calls = []
    original = library.analyze

    def count(path, kind):
        calls.append(path.name)
        return original(path, kind)

    monkeypatch.setattr(library, "analyze", count)
    (src / "bad.wav").unlink()
    scan(lib)
    assert not calls
    (src / "tagged.mp3").unlink()
    fixture(src / "new.wav")
    fixture(click, seconds=2)
    _, new, errors = scan(lib)
    assert not errors and new[old_id]["duration"] == 2 and sorted(calls) == ["new.wav", "soft-click.wav"]
    assert len(new) == 5 and "tagged.mp3" not in {a["name"] for a in new.values()}
    assert not scan(lib, Sources())[1]


def test_restrict_sources_and_recheck_before_decode(tmp_path):
    first = fixture(tmp_path / "in" / "one.wav")
    second = fixture(tmp_path / "outside.wav")
    lib = tmp_path / "studio"
    cfg, items, _ = scan(lib, Sources(music=[str(first)]))
    item = next(iter(items.values()))
    with pytest.raises(ValueError, match="outside"):
        resolve(item | {"path": str(second)}, cfg)
    fixture(first, seconds=2)
    with pytest.raises(ValueError, match="changed"):
        resolve(item, cfg)
    for bad in ("https://host.invalid/song.mp3", "../outside.wav", "//host/share/music"):
        with pytest.raises(ValueError):
            scan(lib, Sources(sfx=[bad]))
    assert library.read_library(lib)[0] == cfg
    with pytest.raises(ValidationError):
        Placement(asset="../../file.wav", track="music", scene=1)


def test_symlink_escape_ignored(tmp_path):
    source = tmp_path / "audio"
    source.mkdir()
    outside = fixture(tmp_path / "other.wav")
    try:
        (source / "linked.wav").symlink_to(outside)
    except OSError:
        pytest.skip("symlink unavailable")
    assert not scan(tmp_path / "studio", Sources(sfx=[str(source)]))[1]


def test_onset_and_voice_isolation(setup, tmp_path):
    root, p, cuts = setup
    sound = fixture(tmp_path / "switch-click.wav", 1000, 0.2)
    cfg, items, _ = scan(root.parent, Sources(sfx=[str(sound)]))
    asset = next(iter(items.values()))
    before = digest(sound)
    r = mix(root, p, cuts)
    assert len(r["clips"]) == 1
    cue = r["clips"][0]
    assert cue["sample"] + round((asset["attack"] - cue["trim"]) * RATE) == RATE // 2
    assert not np.any(samples(root / "sfx.wav")[: cue["sample"]])
    assert r["stems"]["sfx"]["peak"] > 0 and not r["stems"]["music"]["peak"]
    original = digest(root / "voice.wav")
    p.audio.sfx.mute = True
    mix(root, p, cuts)
    assert digest(root / "mix.wav") == digest(root / "voice.wav") == original
    assert digest(sound) == before and digest(root / cuts[0]["audio"]) == cuts[0]["sha"]
    p.audio.sfx = EffectsTrack(solo=True, offset=0.15, bass=4, treble=-2, compress=True)
    mix(root, p, cuts)
    assert digest(root / "mix.wav") == digest(root / "sfx.wav")
    assert not np.any(samples(root / "mix.wav")[: cue["sample"] + int(0.15 * RATE)])
    assert digest(root / "voice.wav") == original


def test_music_and_ambience_crossfade_duck_and_disable(setup, tmp_path):
    root, p, cuts = setup
    a = fixture(tmp_path / "calm.wav", 150, 2)
    b = fixture(tmp_path / "next.wav", 600, 1)
    room = fixture(tmp_path / "room.wav", 80, 0.4)
    _, items, _ = scan(root.parent, Sources(music=[str(a), str(b)], ambience=[str(room)]))
    ids = {x["name"]: x["id"] for x in items.values()}
    p.audio.clips = [
        Placement(asset=ids[a.name], track="music", scene=1, loop=True),
        Placement(asset=ids[b.name], track="music", scene=1, loop=True, offset=1.8),
        Placement(asset=ids[room.name], track="ambience", scene=1, trim=0.02, duration=1, loop=True),
    ]
    report = mix(root, p, cuts)
    assert report["clips"][0]["samples"] == round(2.4 * RATE)
    assert report["clips"][1]["actual_fades"][0] == report["clips"][0]["actual_fades"][1] == 0.6
    music = samples(root / "music.wav")
    assert len(music) == 3 * RATE
    assert music[12000:24000].std() < 0.4 * music[70000:80000].std()
    assert np.max(np.abs(samples(root / "mix.wav"))) < 0.94
    assert not samples(root / "ambience.wav")[RATE:].any()
    p.audio.music.duck = 0
    mix(root, p, cuts)
    assert samples(root / "music.wav")[12000:24000].std() > 3 * music[12000:24000].std()
    p.music = "off"
    mix(root, p, cuts)
    assert not samples(root / "music.wav").any()
    p.audio.clips = []
    p.music = "auto"
    result = mix(root, p, cuts)
    assert result["stems"]["music"]["peak"] > 0 and len(result["clips"]) == 1


def test_no_relevant_sound_and_invalid_ids(setup, tmp_path, monkeypatch):
    root, p, cuts = setup
    item = fixture(tmp_path / "lawnmower.wav")
    _, assets, _ = scan(root.parent, Sources(sfx=[str(item)]))
    assert not direct(root, p, cuts, assets, print)[0]
    p.audio.ai = True

    def init(self, **kwargs):
        self.nodes = [1]

    monkeypatch.setattr(Directors, "__init__", init)
    monkeypatch.setattr(
        Directors,
        "ask",
        lambda *args, **kw: Choice(
            asset="f" * 16, offset=0, gain=1, event="entry", seconds=1, reason="invented"
        ),
    )
    chosen, why, _ = direct(root, p, cuts, assets, print)
    assert not chosen and why[0]["skip"] == "Unlisted ID rejected"
    p.audio.clips = [Placement(asset="f" * 16, track="sfx", scene=1)]
    with pytest.raises(ValueError, match="Unknown"):
        mix(root, p, cuts)
    p.audio.clips[0].asset = next(iter(assets))
    item.unlink()
    with pytest.raises(ValueError, match="Unknown"):
        mix(root, p, cuts)


def test_no_library_never_calls_ai_and_does_not_synthesize(setup, monkeypatch):
    root, p, cuts = setup
    p.audio.ai = True
    p.music = "clock"
    monkeypatch.setattr(Directors, "__init__", lambda *a, **k: pytest.fail("unexpected local model request"))
    mix(root, p, cuts)
    assert digest(root / "voice.wav") == digest(root / "mix.wav")
    assert not load(root / "audio-edit.json")["clips"]


def test_tempo_and_motion_anchors(setup):
    _, p, cuts = setup
    env = np.zeros(800)
    env[7::50] = 1
    assert rhythm(env) == (120.0, 0.07)
    assert rhythm(np.ones(800)) == (0, 0.0)
    x = np.ones((RATE, 2), dtype="f4") * 0.3
    assert np.allclose(loop_to(x, 3 * RATE, 120), 0.3)
    cuts[0]["beat"] = 82
    for graphic, t in [("type", 2.56), ("flow", 0.18), ("bars", 1.2)]:
        p.scenes[0].graphic = graphic
        assert event_time(p.scenes[0], cuts[0], 30, "reveal") == pytest.approx(t)


def test_remix_guards_picture_and_cache(setup):
    root, p, cuts = setup
    with pytest.raises(ValueError, match="master"):
        locked(root, p)
    shot = root / "shots" / ("1" * 64)
    shot.mkdir(parents=True)
    video = shot / "clip.mp4"
    video.write_bytes(b"locked")
    save(shot / "verified.json", dict(sha=digest(video)))
    save(
        root / "release.json",
        dict(
            sha="old", picture=picture(p), visual=[dict(check=str((shot / "check.json").relative_to(root)))]
        ),
    )
    save(root / "picture.json", dict(release="old", picture=picture(p), cuts=cuts))
    p.fx_gain = 0.1
    p.audio.voice.gain = 0.9
    p.scenes[0].sound = "rush"
    assert locked(root, p) == (cuts, [video])
    p.scenes[0].take += 1
    with pytest.raises(ValueError, match="changed"):
        locked(root, p)
    p.scenes[0].take -= 1
    video.write_bytes(b"bad")
    with pytest.raises(ValueError, match="modified"):
        locked(root, p)


def test_catalog_avoids_private_voices_and_exports(tmp_path):
    lib = tmp_path / "studio"
    fixture(lib / "voices" / "private.wav")
    fixture(lib / "film" / "mix.wav")
    fixture(tmp_path / "ordinary.wav")
    _, assets, _ = scan(lib, Sources(sfx=[str(tmp_path)]))
    assert [a["name"] for a in assets.values()] == ["ordinary.wav"]
    with pytest.raises(ValueError, match="private voice"):
        scan(lib, Sources(music=[str(lib / "voices")]))


def test_narration_rejects_production_cues_before_tts(setup):
    from reelforge.studio.voice import timeline

    root, p, _ = setup
    for cue in ("[SFX: whoosh] Now.", "Music: quiet", "Listen. (Sound effect: button)"):
        p.scenes[0].narration = cue
        with pytest.raises(ValueError, match="move audio cues"):
            timeline(root, p)


def test_spotting_respects_priority_exclusions_and_budget(setup):
    from reelforge.studio.sound import Spots, spot

    _, p, cuts = setup
    p.scenes *= 3

    class Selection:
        def ask(self, task, contract, prompt):
            assert "WHOLE film" in prompt
            return Spots(scenes=[99, -1, 2, 3, 3, 1])

    assert spot(Selection(), p, cuts * 3, {2}, 1) == {3}
    assert spot(Selection(), p, cuts * 3, {2}, 2) == {1, 3}


def test_short_video_budget_and_selection_cache(setup, tmp_path):
    root, p, cuts = setup
    a = fixture(tmp_path / "switch.wav")
    b = fixture(tmp_path / "calm.wav")
    scan(root.parent, Sources(sfx=[str(a)], music=[str(b)]))
    first = mix(root, p, cuts)
    assert {c["track"] for c in first["clips"]} == {"music", "sfx"}
    p.audio.music.gain = 0.4
    log = []
    second = mix(root, p, cuts, log=log.append)
    assert first["clips"] == second["clips"] and "Audio direction: cache hit" in log
    assert first["stems"]["music"]["peak"] > second["stems"]["music"]["peak"]
    assert first["stems"]["voice"] == second["stems"]["voice"]


def test_library_api_and_audition(tmp_path):
    source = fixture(tmp_path / "chime.wav")
    api = "/studio/api/library"
    with TestClient(create_app(work_root=tmp_path / "work")) as client:
        assert not client.get(api).json()["total"]
        assert client.post(api, json={"music": ["relative"]}).status_code == 422
        assert (
            client.post(
                api, json={"music": [str(source)]}, headers={"Origin": "https://other.invalid"}
            ).status_code
            == 403
        )
        item = client.post(api, json={"music": [str(source)]}).json()["items"][0]
        assert "path" not in item and client.get(api + "?kind=sfx").json()["items"] == []
        assert client.get(api + "/" + item["id"]).content[:4] == b"RIFF"
        assert client.get(api + "/arbitrary").status_code == 404
        source.unlink()
        assert client.get(api + "/" + item["id"]).status_code == 404
