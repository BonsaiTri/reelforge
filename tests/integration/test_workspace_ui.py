"""Dashboard on disposable projects. Browser check uses an installed Node Playwright + Chromium."""

import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    pytest.importorskip('fastapi')
    from reelforge.edl import Clip, Edl
    from reelforge.engine.llm import LLM, Result
    from reelforge.studio import Brief, Direction, save
    from reelforge.studio.director import manual_board
    from reelforge.web.server import create_app

    monkeypatch.setenv('REELFORGE_NETWORK_MODE', 'strict-offline')
    monkeypatch.setenv('REELFORGE_LLM_URL', 'http://127.0.0.1:11434/v1')
    for project in ['dawn', 'dusk']:
        brief = Brief(topic=project.title(), script=['Look at the sky.', 'Notice the clouds.'])
        board = manual_board(brief)
        save(tmp_path / 'studio' / project / 'brief.json', brief)
        save(tmp_path / 'studio' / project / 'project.json', board)

    def regenerate(self, messages, **kwargs):
        context = json.loads(messages[1]['content'])
        if 'cut' in context:
            value = {'start': 21, 'end': 31, 'why': 'New ending'}
        else:
            value = {k: context['scene'][k] for k in Direction.model_fields} | {'title': 'High clouds'}
        return Result(text=json.dumps(value), provider='fake', model='offline')

    monkeypatch.setattr(LLM, 'chat', regenerate)
    folder = tmp_path / '123456789abc'
    folder.mkdir()
    Edl(source={'duration': 60, 'path': 'input.mp4'}, clips=(
        Clip(0, 10, 'Opening'), Clip(20, 30, 'Ending'),
    )).save(folder / 'output.edl.json')
    save(folder / 'jobs/job-001/manifest.json', {
        'schema_version': 2, 'status': 'completed', 'mode': 'short', 'edl': 'output.edl.json',
    })
    return create_app(work_root=tmp_path)


def test_workspace_semantics(workspace):
    from fastapi.testclient import TestClient

    with TestClient(workspace) as client:
        page = client.get('/').text
    assert '<select id="projects"' in page
    assert 'aria-label="Scene inspector"' in page
    assert 'aria-label="Storyboard preview"' in page
    assert 'prefers-reduced-motion: reduce' in page
    assert 'id="foot-stage" role="status"' in page


def test_workspace_browser(workspace):
    node = shutil.which('node')
    check = [node, '-e', 'require.resolve("playwright")']
    if not node or subprocess.run(check, capture_output=True).returncode:
        pytest.skip('Install Playwright and Chromium for the optional browser check')
    uvicorn = pytest.importorskip('uvicorn')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        server = uvicorn.Server(uvicorn.Config(workspace, log_level='error'))
        worker = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and worker.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started
            subprocess.run([node, str(Path(__file__).with_suffix('.cjs')),
                            f'http://127.0.0.1:{sock.getsockname()[1]}'], check=True, timeout=60)
        finally:
            server.should_exit = True
            worker.join(timeout=10)
