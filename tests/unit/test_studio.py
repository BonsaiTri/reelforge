"""Studio contracts, offline behavior, cache boundaries and delivery math."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from reelforge.studio import Brief, Placement, Project, Scene, Script, digest, load, save
from reelforge.studio.director import Directors, capacity, long_script, manual_board, plan, probe
from reelforge.studio.finish import clock, mix
from reelforge.studio.motion import composition, phrases
from reelforge.studio.voice import RATE, align, check_speech, pcm, prompt_excerpt, register
from reelforge.web.server import create_app


def board(**kw):
    shot = dict(
        narration="Go now.",
        title="Go",
        graphic="type",
        labels=["Go"],
        values=[],
        anchor="now",
        transition="wipe",
        camera="push",
        sound="pulse",
    )
    return Project(brief=Brief(topic="Test"), scenes=[Scene(**(shot | kw))])


def audio():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes((12000 * np.sin(2 * np.pi * np.arange(RATE) * 440 / RATE)).astype("<i2").tobytes())
    return buf.getvalue()


def cut():
    return dict(
        start=0,
        frames=42,
        audio="speech.wav",
        beat=15,
        words=[dict(text="Go", start=0.04, end=0.5), dict(text="now.", start=0.5, end=0.92)],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"values": [0], "graphic": "bars"},
        {"title": " " * 4},
        {"values": [float("nan")]},
        {"labels": []},
        {"sound": "file:///thing"},
        {"rate": 1.5},
        {"code": "x"},
    ],
)
def test_reject_untrusted_board(kwargs):
    with pytest.raises(ValidationError):
        board(**kwargs)


@pytest.mark.parametrize(
    ("aspect", "size"), [("1:1", (1440, 1440)), ("9:16", (1440, 2560)), ("16:9", (2560, 1440))]
)
def test_resolution(aspect, size):
    p = board()
    p.resolution = 1440
    p.aspect = aspect
    assert p.size == size


@pytest.mark.parametrize("graphic", ["storm", "type", "bars", "signal", "flow", "orbit"])
def test_no_executable_copy(graphic):
    p = board(graphic=graphic, title="</script><script>hi", labels=["<script>x"], values=[1])
    c = cut()
    c["words"][0]["text"] = "<script>hi"
    html = composition(p, 0, c)
    assert "<script>hi" not in html and "<script>x" not in html and "&lt;script&gt;" in html
    assert "window.__timelines.main=tl" in html and "https://" not in html
    assert html == composition(p, 0, c)
    p.scenes[0].sound = "tick"
    assert html == composition(p, 0, c)
    p.scenes[0].title = "Changed"
    assert html != composition(p, 0, c)


@pytest.mark.parametrize('aspect', ['16:9', '9:16', '1:1'])
def test_shots_show_no_scene_numbers_or_role_labels(aspect):
    import re

    p = board(title='Peak wind', graphic='flow', labels=['Wind', '42 mph'])
    p.aspect = aspect
    p.scenes *= 103
    for i in (0, 1, 102):
        page = composition(p, i, cut())
        stage = page.split('<body>')[1].split('<script>')[0]
        assert ' '.join(re.sub('<[^>]+>', ' ', stage).split()) == 'Peak wind Wind 42 mph Go now.'


def test_check_speech_and_timing():
    with pytest.raises(ValueError, match="silence"):
        check_speech(np.zeros(RATE * 4))
    assert check_speech(np.ones(RATE)) == (0, 1)
    items = align(
        "go and now", [1, 1, 2, 0, 3, 4, 5], 0.1, {1: "G", 2: "O", 3: "N", 4: "O", 5: "W"}, (0, 0.95)
    )
    assert [w["method"] for w in items] == ["ctc", "interpolated", "ctc"]
    assert all(w["start"] < w["end"] for w in items)
    with pytest.raises(ValueError, match="match"):
        align("missing", [], 0.1, {}, (0, 1))


def test_short_voice_prompt_unchanged():
    data = audio()
    assert prompt_excerpt(data, "Hello.") == (data, "Hello.")


def test_excerpt_keeps_wav_and_transcript_together(monkeypatch):
    original = io.BytesIO()
    with wave.open(original, "wb") as f:
        f.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(np.arange(2 * 16000 * 32, dtype="<i2").tobytes())

    class Speech:
        _vocab = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}

        def __init__(self, device, local_only):
            assert device == "cpu" and local_only

        def emissions(self, path):
            assert path.exists()
            return [1, 2, 3, 4, 5], 3.0

    monkeypatch.setattr("reelforge.studio.voice.Wav2Vec2Aligner", Speech)
    data = original.getvalue()
    excerpt, text = prompt_excerpt(data, "A B. C D E")
    assert text == "A B."
    with wave.open(io.BytesIO(excerpt)) as part, wave.open(io.BytesIO(data)) as source:
        assert part.getnchannels() == 2 and part.getframerate() == 16000
        assert 5.9 < part.getnframes() / 16000 < 6
        assert part.readframes(part.getnframes()) == source.readframes(part.getnframes())
    with pytest.raises(ValueError, match="5–10 second"):
        prompt_excerpt(data, "Not the right transcript")


def test_authorization(tmp_path):
    with pytest.raises(ValueError):
        register(tmp_path, audio(), "text", authorized=False)
    with pytest.raises(ValueError, match="Truncated"):
        register(tmp_path, audio()[:-512], "text", authorized=True)
    name = register(tmp_path, audio(), "text", authorized=True)
    assert load(tmp_path / (name + ".json"))["hash"] == digest(audio())
    assert len(pcm(tmp_path / (name + ".wav"))) == RATE


def test_mix_exact_sample_clock(tmp_path):
    wav = tmp_path / "speech.wav"
    wav.write_bytes(audio())
    p = board()
    p.scenes.append(p.scenes[0])
    cuts = [cut(), cut() | {"start": 42}]
    mix(tmp_path, p, cuts)
    with wave.open(str(tmp_path / "mix.wav")) as f:
        assert (f.getnframes(), f.getnchannels(), f.getframerate()) == (84 * RATE // 30, 2, RATE)
        assert max(np.abs(np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(int))) < 32767
    assert "00:00:01,440" in (tmp_path / "subtitles.srt").read_text()
    assert clock(3661.9999) == "01:01:02,000"
    for name in ("music", "sfx", "ambience"):
        with wave.open(str(tmp_path / f"{name}.wav")) as f:
            assert not any(f.readframes(f.getnframes()))
    assert digest(tmp_path / "voice.wav") == digest(tmp_path / "mix.wav")
    assert wav.read_bytes() == audio()


def test_phrasing_does_not_orphan_last_word():
    words = [
        {"text": w, "start": 0.3 * i, "end": 0.3 * (i + 1)}
        for i, w in enumerate("go indoors immediately and do not wait to count.".split())
    ]
    groups = list(phrases(words))
    assert [w for g in groups for w in g] == words and min(map(len, groups)) >= 2


def test_local_policy_and_context():
    assert not probe("https://example.com/v1")["ready"]
    assert capacity({"context_length": 1048576, "status": {"args": ["--ctx-size", "262144"]}}) == 262144
    assert capacity({}) is None


def test_longform_limits_and_late_audio():
    script = [f"Spoken scene {i}." for i in range(720)]
    project = manual_board(Brief(topic="Long", seconds=7200, script=script))
    assert len(Project.model_validate(project.model_dump()).scenes) == 720
    assert Placement(scene=720, asset="0" * 16, track="music").scene == 720
    with pytest.raises(ValidationError):
        Brief(topic="Long", seconds=4)
    with pytest.raises(ValidationError):
        Brief(topic="Long", script=script + ["x" * 251])
    with pytest.raises(ValidationError):
        Placement(scene=0, asset="0" * 16, track="music")


def test_chapter_checkpoints_resume_and_pacing(tmp_path):
    calls = []

    class Team:
        def ask(self, role, contract, prompt, offset=0):
            calls.append(role)
            if role == "outline editor":
                return contract(lines=["Start", "Develop", "Close"])
            if role == "chapter writer" and offset == 1 and calls.count(role) == 2:
                raise RuntimeError("interrupted")
            if role == "chapter editor" and calls.count(role) == 1:
                return contract(lines=["Too short."])
            return contract(lines=["A paragraph of spoken words. " * 3] * 12)

    brief = Brief(topic="Wind", seconds=240)
    with pytest.raises(RuntimeError, match="interrupted"):
        long_script(tmp_path, brief, Team(), print)
    script = long_script(tmp_path, brief, Team(), print)
    assert len(script.lines) == 36
    assert calls.count("outline editor") == 1 and calls.count("chapter editor") == 4
    assert long_script(tmp_path, brief, None, print) == script


def test_longform_web(tmp_path):
    with TestClient(create_app(work_root=tmp_path), base_url="http://localhost") as client:
        assert 'max="1800"' not in client.get("/studio").text
        url = "/studio/api/p/long"
        brief = dict(topic="Long", seconds=7200, script=["A short line."] * 30)
        assert client.post(url, json=dict(action="manual", brief=brief)).status_code == 200
        data = client.get(url).json()
        assert len(data["project"]["scenes"]) == 30
        assert data["project"]["brief"]["seconds"] == 7200
        brief["seconds"] = 4
        assert client.post(url + "er", json=dict(action="manual", brief=brief)).status_code == 422


def test_resume_without_model_does_not_overwrite_edits(tmp_path):
    p = board()
    save(tmp_path / "project.json", p)
    assert plan(tmp_path, p.brief) == p
    with pytest.raises(ValueError):
        plan(tmp_path, Brief(topic="different"))
    assert not (tmp_path / "brief.json").exists()


def test_dashboard_and_conflicting_edits(tmp_path):
    root = tmp_path / "studio" / "abc"
    p = board()
    save(root / "brief.json", p.brief)
    save(root / "project.json", p)
    save(root / "status.json", {"state": "running", "log": []})
    with TestClient(create_app(work_root=tmp_path)) as c:
        assert c.get("/studio").status_code == 200
        assert c.get("/studio/api").json()["projects"]["abc"]["state"] == "interrupted"
        path = "/studio/api/p/abc"
        state = c.get(path).json()
        assert c.get(path + "/status.json").status_code == 404
        assert c.get("/studio/api/p/voices").status_code == 400
        assert c.get("/studio/api/p/bad.name").status_code == 400
        p.scenes[0].title = "Changed"
        body = dict(action="save", project=p.model_dump(), revision=state["revision"])
        assert c.post(path, json=body, headers={"Origin": "https://example.com"}).status_code == 403
        assert c.post(path, json=body).json()["revision"] == digest(p.model_dump())
        assert c.post(path, json=body).status_code == 409
        assert c.get(path + "/project.json").json() == p.model_dump()
        voice = "/studio/api/voice"
        files = {"audio": ("tone.wav", audio(), "audio/wav")}
        assert c.post(voice, files=files, data={"transcript": "Test"}).status_code == 422
        result = c.post(voice, files=files, data={"transcript": "Test", "authorized": "yes"})
        assert result.json()["voice"] in c.get("/studio/api").json()["voices"]


def test_manual_board_needs_no_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_LLM_URL", "")
    monkeypatch.setenv("REELFORGE_LLM_SECONDARY_URL", "")
    with TestClient(create_app(work_root=tmp_path)) as c:
        path = "/studio/api/p/write"
        body = {"action": "manual", "brief": {"topic": "Sunrise"}}
        assert c.post(path, json=body).status_code == 422
        body["brief"]["script"] = ["Light spills over the hills.", "The sky turns blue."]
        assert c.post(path, json=body).status_code == 200
        p = c.get(path).json()["project"]
        assert [s["narration"] for s in p["scenes"]] == body["brief"]["script"]
        assert c.post(path, json=body).status_code == 409


def test_provider_recovery_on_invalid_schema(monkeypatch):
    # Inject response faults at the transport boundary, not in the production implementation.
    import json

    from reelforge.studio import director

    calls = []

    def transport(req, *, timeout):
        host = req.host
        if req.get_method() == "GET":
            data = {"data": [{"id": host, "context_length": 8192}]}
        else:
            payload = json.loads(req.data)
            if payload["max_tokens"] == 96:
                result = {"probe": "rf72"}
            else:
                calls.append(host)
                result = {"lines": []} if host.endswith("8100") else {"lines": ["Success."]}
            data = {"choices": [{"message": {"content": json.dumps(result)}}]}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(director.network, "open_restricted_service", transport)
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://127.0.0.1:8100/v1")
    monkeypatch.setenv("REELFORGE_LLM_SECONDARY_URL", "http://127.0.0.1:8200/v1")
    team = Directors(timeout=2, retries=0)
    assert team.ask("writer", Script, "Test").lines == ["Success."]
    assert calls == ["127.0.0.1:8100", "127.0.0.1:8200"]
    with pytest.raises(RuntimeError, match="context exhausted"):
        team.ask("writer", Script, "word " * 20000)


def test_legacy_resume_retains_parsed_script(tmp_path: Path):
    from reelforge.engine.motion import script_from_text
    from reelforge.pipeline import run_motion

    script = script_from_text("Keep this saved line.")
    _, job = run_motion(
        "", tmp_path / "out.mp4", script=script, work_dir=tmp_path / "jobs", dry_run=True, quiet=True
    )
    assert job.status == "completed" and "script" in load(job.manifest_path)["completed_stages"]


def test_brief_theme_design_defaults_and_cap():
    brief = Brief(topic="Thunder")
    assert brief.style == "midnight" and brief.theme == "" and brief.design == ""
    with pytest.raises(ValidationError):
        Brief(topic="x", theme="t" * 301)


def test_changed_brief_replans_until_master_exists(tmp_path, monkeypatch):
    """Theme/palette/design changes re-plan an unrendered project; a
    rendered master locks the brief."""
    monkeypatch.setenv("REELFORGE_LLM_URL", "")
    monkeypatch.setenv("REELFORGE_LLM_SECONDARY_URL", "")
    with TestClient(create_app(work_root=tmp_path)) as c:
        path = "/studio/api/p/theme-test"
        body = {"action": "manual", "brief": {"topic": "Sunrise", "style": "midnight",
                    "script": ["Light spills over the hills."]}}
        assert c.post(path, json=body).status_code == 200
        changed = {"action": "manual", "brief": {**body["brief"], "style": "marine",
                    "theme": "warm desert sunset", "design": "hand-drawn diagrams"}}
        assert c.post(path, json=changed).status_code == 200
        assert c.get(path).json()["project"]["brief"]["theme"] == "warm desert sunset"
        # A master on disk locks the brief: duplicates and changes both 409.
        (tmp_path / "studio" / "theme-test" / "release.json").write_text("{}")
        assert c.post(path, json=changed).status_code == 409
        other = {"action": "manual", "brief": {**changed["brief"], "theme": "stormy night"}}
        assert c.post(path, json=other).status_code == 409
