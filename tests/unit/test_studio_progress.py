"""Studio emits structured progress without changing text callbacks or status files."""

import threading
from types import SimpleNamespace

import pytest

from reelforge.studio import Brief, Direction, Script, director, finish, load, save
from reelforge.studio.events import Progress
from reelforge.web.production import event
from reelforge.web.studio import Job, Studio


def test_directors_emit_retry_attempts_for_legacy_and_structured_consumers(monkeypatch):
    monkeypatch.setattr(director, "endpoints", lambda: [])
    monkeypatch.setattr(director, "time", SimpleNamespace(sleep=lambda _: None))
    team = director.Directors(retries=1)
    messages = []
    team.progress = messages.append
    with pytest.raises(RuntimeError, match="no responsive"):
        team.ask("writer", Script, "Test")
    assert messages == ["Model retry backoff · next attempt 2/2", "Model retry · attempt 2/2"]
    assert [(m.stage, m.step) for m in messages] == [("Retry backoff", (2, 2)), ("Planning", (2, 2))]


def test_plan_emits_progress_and_redacts_model_names_for_status_only(tmp_path, monkeypatch):
    brief = Brief(topic="Clouds", script=["Rain falls."] * 10)
    shot = director.manual_board(brief).scenes[0]
    direction = Direction.model_validate(shot.model_dump(include=set(Direction.model_fields)))
    team = SimpleNamespace(
        health=[],
        nodes=[SimpleNamespace(model="private/9/10")],
        llm=SimpleNamespace(attempt_log=lambda: []),
        ask=lambda *args: direction,
    )
    monkeypatch.setattr(director, "Directors", lambda *args: team)
    messages = []
    director.plan(tmp_path, brief, log=messages.append)
    assert messages == [
        "Local models: private/9/10",
        "Script: 10 scenes",
        "Storyboard: 10/10 scenes",
        "Storyboard saved",
    ]
    state = dict(stage="Preflight", log=[])
    for message, units in zip(messages, [None, None, "10/10", None], strict=True):
        assert message.stage == "Planning"
        event(state, message)
        assert (state["stage"], state["units"]) == ("Planning", units)
    assert state["log"] == ["Model discovery finished", *messages[1:]]


def test_progress_projection_uses_metadata_not_message_and_bounds_log():
    state = dict(stage="Preflight", log=[str(i) for i in range(40)])
    event(state, Progress("Narration", "Scene 98: 5/6" + "x" * 240, step=(2, 7)))
    assert (state["stage"], state["units"]) == ("Narration", "Scene 2/7")
    assert len(state["log"]) == 40 and state["log"][0] == "1" and len(state["log"][-1]) == 240
    event(state, Progress("Validation", "Model retry backoff · next attempt 2/3"))
    assert (state["stage"], state["units"]) == ("Validation", None)
    assert type(state["log"][-1]) is str


def test_legacy_storyboard_callback_and_model_redaction():
    state = dict(stage="Planning", log=[])
    event(state, "Storyboard: 1/3 scenes")
    assert state["units"] == "1/3"
    event(state, "Local models: private/9/10")
    assert state["log"][-1] == "Model discovery finished" and state["units"] is None
    event(state, "Scene 3: this legacy note mentions 7/8 but is not a status event")
    assert (state["stage"], state["units"]) == ("Planning", None)


@pytest.mark.parametrize("status", ["cancelling", "cancelled", "failed", "done", "interrupted"])
def test_stale_progress_cannot_mutate_settled_status(status):
    state = dict(state=status, stage=status.title(), log=[], units=None, updated=12)
    event(state, "Scene 2: HyperFrames")
    assert state == dict(state=status, stage=status.title(), log=[], units=None, updated=12)


def test_studio_run_forwards_progress_and_old_callback_cannot_replace_next_attempt(tmp_path, monkeypatch):
    studio = Studio(tmp_path, SimpleNamespace(lock=threading.RLock()))
    path = tmp_path / "rain"
    state = dict(id="a" * 32, state="queued", log=[])
    studio.tokens[state["id"]] = threading.Event()
    observed = []
    callbacks = []

    def plan(root, brief, log):
        callbacks.append(log)
        observed.append(load(root / "status.json"))
        log(Progress("Retry backoff", "Waiting", step=(2, 3)))
        observed.append(load(root / "status.json"))
        return director.manual_board(brief)

    monkeypatch.setattr(director, "plan", plan)
    studio.run(path, Job(action="plan", brief=Brief(topic="Rain", script=["Rain falls."])), state)
    assert state["state"] == "done" and state["units"] is None
    assert [(s["stage"], s["units"]) for s in observed] == [("Planning", None), ("Retry backoff", "2/3")]
    save(path / "status.json", {"id": "b" * 32})
    callbacks[0](Progress("Planning", "Late progress"))
    assert load(path / "status.json") == {"id": "b" * 32}


def test_export_emits_audio_and_validation_before_failed_qa(tmp_path, monkeypatch):
    project = director.manual_board(Brief(topic="Rain", script=["Rain falls."]))
    cuts = [dict(frames=30, start=0, samples=48000, words=[])]
    monkeypatch.setattr(finish, "locked", lambda *args: (cuts, []))
    monkeypatch.setattr(finish, "mix", lambda *args: {"stems": {"voice": {"audible": True}}})
    monkeypatch.setattr(finish, "assemble", lambda *args: tmp_path / "candidate.mp4")

    def fail(*args, **kwargs):
        raise RuntimeError("failed to decode")

    monkeypatch.setattr(finish, "run_qa", fail)
    messages = []
    with pytest.raises(RuntimeError, match="failed to decode"):
        finish.export(tmp_path, project, remix=True, log=messages.append)
    assert [m.stage for m in messages] == ["Audio", "Audio", "Validation"]


def test_timeline_and_render_shots_emit_scene_numbers_before_work(tmp_path, monkeypatch):
    from reelforge.studio import motion, voice

    project = director.manual_board(Brief(topic="Rain", script=["First.", "Second."]))
    messages = []

    class StopBeforeWork(Exception):
        pass

    def stop(message):
        messages.append(message)
        raise StopBeforeWork

    monkeypatch.setattr(voice, "Wav2Vec2Aligner", lambda **kwargs: None)
    with pytest.raises(StopBeforeWork):
        voice.timeline(tmp_path, project, SimpleNamespace(identity="fake"), log=stop)

    cli = tmp_path / "bin" / "cli.js"
    save(cli, "fake")
    save(tmp_path / "package.json", {"version": "1"})
    monkeypatch.setattr(motion, "runtime", lambda: (None, cli, cli))
    monkeypatch.setattr(motion, "composition", lambda *args: "fake")
    with pytest.raises(StopBeforeWork):
        motion.render_shots(tmp_path, project, [{}, {}], log=stop)
    assert [(m.stage, m.step) for m in messages] == [("Narration", (1, 2)), ("Rendering", (1, 2))]
