"""Offline, disk-backed review: existing files remain usable without the sidecar."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from reelforge.edl import Clip, Edl, from_obj
from reelforge.engine.llm import LLM, Result
from reelforge.studio import Brief, Direction, save
from reelforge.studio.director import manual_board
from reelforge.web.server import create_app

STUDIO = '/studio/api/p/board/review'
JOB = '123456789abc'
FOOTAGE = f'/jobs/{JOB}/review'


@pytest.fixture
def client(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail('review should not contact a provider')

    monkeypatch.setattr(LLM, 'chat', offline)
    monkeypatch.setenv('REELFORGE_NETWORK_MODE', 'strict-offline')
    monkeypatch.setenv('REELFORGE_LLM_URL', 'http://127.0.0.1:11434/v1')
    brief = Brief(topic='Weather', notes='The station logged a storm.', script=['Clouds gather.', 'Rain.'])
    save(tmp_path / 'studio/board/brief.json', brief)
    save(tmp_path / 'studio/board/project.json', manual_board(brief))
    folder = tmp_path / JOB
    folder.mkdir()
    Edl(source={'duration': 60, 'path': 'input.mp4'}, clips=(
        Clip(0, 10, 'Opening'), Clip(20, 30, text='Earlier words'),
    )).save(folder / 'output.edl.json')
    save(folder / 'jobs/job-001/manifest.json', {
        'schema_version': 2, 'status': 'completed', 'mode': 'short', 'edl': 'output.edl.json',
    })
    with TestClient(create_app(work_root=tmp_path)) as api:
        yield api


def update(client, url, state, action, indices, **kwargs):
    return client.post(url, json=dict(revision=state['revision'], action=action, indices=indices, **kwargs))


@pytest.mark.parametrize(('url', 'path', 'patch'), [
    (STUDIO, 'studio/board/project.json', {'title': 'New title'}),
    (FOOTAGE, JOB + '/output.edl.json', {'start': 1, 'end': 11}),
])
def test_review_persists_without_rewriting_original(client, tmp_path, url, path, patch):
    original = (tmp_path / path).read_bytes()
    initial = client.get(url).json()
    assert initial['version'] == 1 and initial['items'][0]['source']
    assert initial['items'][0]['reason']
    accepted = update(client, url, initial, 'accept', [0, 1]).json()
    locked = update(client, url, accepted, 'lock', [1]).json()
    assert update(client, url, accepted, 'edit', [0], changes=patch).status_code == 409
    assert update(client, url, locked, 'edit', [1], changes=patch).status_code == 409
    assert update(client, url, locked, 'regenerate', [1]).status_code == 409
    edited = update(client, url, locked, 'edit', [0], changes=patch).json()
    assert not edited['items'][0]['accepted']
    assert edited['items'][1]['locked'] and edited['items'][1]['accepted']
    assert edited['items'][0]['value'].items() >= patch.items()
    assert (tmp_path / path).read_bytes() == original
    with TestClient(create_app(work_root=tmp_path)) as reopened:
        assert reopened.get(url).json() == edited
        unlocked = update(reopened, url, edited, 'unlock', [1]).json()
        assert not unlocked['items'][1]['locked']
        if url == FOOTAGE:
            assert from_obj(reopened.get(url + '/edl').json()).clips[0].start == 1
            assert reopened.get(f'/edl/{JOB}').json()['clips'][0]['start'] == 0


@pytest.mark.parametrize(('url', 'patch'), [
    (STUDIO, {'title': ''}), (STUDIO, {'code': 'run()'}), (STUDIO, {'rate': 99}),
    (FOOTAGE, {'end': 60.1}), (FOOTAGE, {'start': True}), (FOOTAGE, {'end': 'NaN'}),
    (FOOTAGE, {'end': 21}), (FOOTAGE, {'source': 'other.mp4'}), (FOOTAGE, {'end': 0.1}),
])
def test_edit_validates_whole_result_and_indices(client, url, patch):
    state = client.get(url).json()
    for indices in [[0], [0, 1], [-1], [1, 1], [2], [True]]:
        assert update(client, url, state, 'edit', indices, changes=patch).status_code == 422
    assert client.get(url).json() == state


def test_stale_editor_cannot_overwrite_a_locked_scene(client):
    path = STUDIO.removesuffix('/review')
    prior = client.get(path).json()
    state = client.get(STUDIO).json()
    assert update(client, STUDIO, state, 'lock', [0]).status_code == 200
    prior['project']['scenes'][0]['title'] = 'Stale tab'
    for action in ('save', 'render', 'preview', 'remix'):
        body = dict(action=action, project=prior['project'], revision=prior['revision'])
        result = client.post(path, json=body)
        assert result.status_code == 409
    assert client.get(path).json()['revision'] == prior['revision']


def test_invalid_manual_replan_keeps_saved_board(client):
    path = STUDIO.removesuffix('/review')
    prior = client.get(path).json()
    result = client.post(path, json={'action': 'manual', 'brief': {'topic': 'No script'}})
    assert result.status_code == 422
    assert client.get(path).json()['project'] == prior['project']


def fake_model(monkeypatch, *outputs):
    calls = []

    def chat(self, messages, **kwargs):
        calls.append(messages.copy())
        value = outputs[len(calls) - 1]
        if isinstance(value, Exception):
            raise value
        return Result(text=json.dumps(value), provider='fake', model='test')

    monkeypatch.setattr(LLM, 'chat', chat)
    return calls


def test_regenerate_only_unlocked_scenes_and_keep_script_and_locks_after_save(client, monkeypatch):
    state = client.get(STUDIO).json()
    assert 'storm' in state['items'][0]['source']
    locked = update(client, STUDIO, state, 'lock', [0]).json()
    scene = locked['project']['scenes'][1]
    direction = {k: scene[k] for k in Direction.model_fields} | {'title': 'Downpour'}
    calls = fake_model(monkeypatch, direction | {'script': 'unsafe'}, direction)
    changed = update(client, STUDIO, locked, 'regenerate', [0, 1]).json()
    assert len(calls) == 2
    assert changed['items'][0] == locked['items'][0]
    assert changed['project']['scenes'][1] == scene | {'title': 'Downpour'}
    project_url = STUDIO.removesuffix('/review')
    revision = client.get(project_url).json()['revision']
    assert client.post(project_url, json=dict(action='save', project=changed['project'],
                                              revision=revision)).status_code == 200
    assert client.get(STUDIO).json()['items'][0]['locked']


def test_footage_regenerate_repairs_overlap_without_replanning_other_cuts(client, monkeypatch):
    state = client.get(FOOTAGE).json()
    calls = fake_model(monkeypatch, {'start': 1, 'end': 10, 'why': 'Bad overlap'},
                       {'start': 22, 'end': 32, 'why': 'New ending'})
    changed = update(client, FOOTAGE, state, 'regenerate', [1]).json()
    assert len(calls) == 2
    assert changed['items'][0] == state['items'][0]
    assert changed['edl']['clips'][1]['why'] == 'New ending'
    assert changed['edl']['clips'][1]['text'] == ''  # no stale quote on a changed span


def test_batch_regeneration_is_atomic_bounded_and_sanitized(client, monkeypatch):
    state = client.get(FOOTAGE).json()
    bad = {'start': 10, 'end': 100, 'why': 'secret-provider-output'}
    calls = fake_model(monkeypatch, dict(start=1, end=11, why='First'), bad, bad)
    response = update(client, FOOTAGE, state, 'regenerate', [0, 1])
    assert response.status_code == 422 and len(calls) == 3
    assert 'manual' in response.text and 'secret' not in response.text
    assert client.get(FOOTAGE).json() == state
    fake_model(monkeypatch, RuntimeError('secret-provider-url'))
    response = update(client, FOOTAGE, state, 'regenerate', [0])
    assert response.status_code == 503 and 'secret' not in response.text
    assert client.get(FOOTAGE).json() == state


def test_concurrent_lock_wins_over_inflight_model(client, monkeypatch):
    state = client.get(FOOTAGE).json()
    entered, reply = Event(), Event()

    def chat(*args, **kwargs):
        entered.set()
        assert reply.wait(3)
        return Result(text='{"start":1,"end":11,"why":"New"}', provider='fake', model='test')

    monkeypatch.setattr(LLM, 'chat', chat)
    with ThreadPoolExecutor() as pool:
        task = pool.submit(update, client, FOOTAGE, state, 'regenerate', [0])
        assert entered.wait(3)
        locked = update(client, FOOTAGE, state, 'lock', [0]).json()
        reply.set()
        assert task.result().status_code == 409
    assert client.get(FOOTAGE).json() == locked


def test_no_implicit_remote_or_policy_bypass(client, monkeypatch):
    state = client.get(STUDIO).json()
    monkeypatch.delenv('REELFORGE_LLM_SECONDARY_URL', raising=False)
    for host in ['https://example.com', 'http://192.168.2.3']:
        monkeypatch.setenv('REELFORGE_LLM_URL', host)
        assert update(client, STUDIO, state, 'regenerate', [0]).status_code == 503


def test_busy_motion_missing_and_changed_inputs(client, tmp_path):
    state = client.get(FOOTAGE).json()
    job = client.app.state.registry.get(JOB)
    job.busy = True
    assert update(client, FOOTAGE, state, 'lock', [1]).status_code == 409
    job.busy = False
    job.args['kind'] = 'motion'
    assert client.get(FOOTAGE).status_code == 404
    job.args.clear()
    path = tmp_path / JOB / 'output.edl.json'
    path.write_text(path.read_text().replace('Opening', 'Intro'))
    assert update(client, FOOTAGE, state, 'accept', [0]).status_code == 409
    path.unlink()
    assert client.get(FOOTAGE).status_code == 404
