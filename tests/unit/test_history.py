import json

from reelforge.web.history import load_history


def test_load_history(tmp_path):
    folder = tmp_path / 'aabbccddeeff' / 'jobs' / 'job-001'
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(
        json.dumps({'schema_version': 1, 'mode': 'motion', 'status': 'running', 'source': 'a prompt'}),
        encoding='utf-8',
    )
    rows = load_history(tmp_path, 10)
    assert rows[0]['id'] == 'aabbccddeeff'
    assert rows[0]['status'] == 'interrupted'
    assert rows[0]['input'] is None
    assert rows[0]['output'] is None
