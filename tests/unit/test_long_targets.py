import re
import wave

import pytest
from fastapi.testclient import TestClient

from reelforge.engine import motion
from reelforge.studio import Brief
from reelforge.studio.director import long_script
from reelforge.web.server import JobRegistry, create_app


def test_targets_across_the_dashboard(tmp_path, monkeypatch):
    accepted = []
    monkeypatch.setattr(JobRegistry, 'enqueue', lambda self, job: accepted.append(job.args))
    with TestClient(create_app(work_root=tmp_path), base_url='http://localhost') as client:
        html = client.get('/').text
        for field in ('m-target', 'target', 'seconds'):
            tag = re.search(rf'<input[^>]*id="{field}"[^>]*>', html).group()
            assert 'max=' not in tag and 'min="5"' in tag
        for seconds in (181, 1801, 3601, 86400):
            data = dict(prompt='A documentary about tides', target=str(seconds))
            assert client.post('/motion', data=data).status_code == 200
            assert accepted[-1]['target_seconds'] == seconds
        for target in ('-5', '4.9', 'nan', 'inf', '1e309', 'nonsense'):
            assert client.post('/motion', data=dict(data, target=target)).status_code == 400
        assert len(accepted) == 4
        for target, status in [('7200', 200), ('inf', 400), ('nan', 400)]:
            response = client.post('/run', files={'file': ('test.mp4', b'x', 'video/mp4')},
                                   data={'mode': 'short', 'target': target})
            assert response.status_code == status
        assert accepted[-1]['target'] == 7200


def test_quick_sections_and_resume():
    messages = []

    class Writer:
        def json(self, turns, validate, **kwargs):
            messages.append(turns[-1]['content'])
            return validate(dict(title='The tides', scenes=[dict(text=f'Part {len(messages)} line {i}.')
                                                               for i in range(12)]))

    script = motion.generate_script('How the tides work', Writer(), 3600)
    assert len(messages) == 48 and len(script.scenes) == 576
    assert 'Part 1 line 11.' in messages[1] and 'Part 1 line 11.' not in messages[-1]
    assert [s.kind for s in script.scenes if s.kind != 'beat'] == ['title', 'outro']
    with pytest.raises(ValueError):
        motion._normalize_script(script.to_dict())  # still bound each model response
    assert motion._normalize_script(script.to_dict(), assembled=True) == script


def test_studio_outline_pages_and_checkpoints(tmp_path):
    pages = []

    class Team:
        def ask(self, role, contract, prompt, offset=0):
            if role == 'outline editor':
                size = contract.model_json_schema()['properties']['lines']['maxItems']
                pages.append(size)
                return contract(lines=['A new topic.'] * size)
            return contract(lines=['A paragraph of spoken words. ' * 3] * 12)

    brief = Brief(topic='Wind', seconds=3690)
    script = long_script(tmp_path, brief, Team(), print)
    assert pages == [20, 20, 1] and len(script.lines) == 492
    assert long_script(tmp_path, brief, None, print) == script


def test_batched_voice_assembly(tmp_path):
    from reelforge.engine.ffmpeg import FFError, ffmpeg_bin

    try:
        ffmpeg_bin()
    except FFError:
        pytest.skip('FFmpeg required')
    source = tmp_path / 'voice.wav'
    with wave.open(str(source), 'wb') as voice:
        voice.setparams((1, 2, 16000, 0, 'NONE', ''))
        voice.writeframes(b'\x00\x20' * 800)
    out = tmp_path / 'mix.wav'
    motion.assemble_narration([(source, i / 10) for i in range(55)], 5.5, out)
    with wave.open(str(out)) as audio:
        assert abs(audio.getnframes() / audio.getframerate() - 5.5) < 0.001
        for i in (0, 23, 24, 48, 54):
            audio.setpos(round((i / 10 + 0.02) * audio.getframerate()))
            assert any(audio.readframes(20))
            audio.setpos(round((i / 10 + 0.08) * audio.getframerate()))
            assert not any(audio.readframes(20))
