from fastapi.testclient import TestClient

from reelforge.web.server import create_app


def test_model_management_requires_session_and_respects_offline(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_MODEL_DIR', str(tmp_path / 'models'))
    monkeypatch.setenv('REELFORGE_NETWORK_MODE', 'strict-offline')
    with TestClient(create_app(work_root=tmp_path)) as c:
        info = c.get('/api/models').json()
        assert not info['model']['installed'] and not info['download']
        assert info['hardware']['system'] and info['hardware']['architecture']
        assert c.post('/api/models/remove').status_code == 403
        token = c.get('/api/session').json()['token']
        headers = {'Origin': 'http://testserver', 'X-ReelForge-Session': token}
        assert c.post('/api/models/install', headers=headers).status_code == 403
        assert c.post('/api/models/verify', headers=headers).status_code == 409
        assert c.post('/api/models/unknown', headers=headers).status_code == 404
        assert 'parakeet' in c.get('/api/options').json()['asr_backends']
        assert 'sortformer' in c.get('/api/options').json()['diarization_engines']
        assert info['sortformer']['id'] == 'sortformer'
        assert c.post('/api/models/install?model=sortformer', headers=headers).status_code == 403
        assert c.post('/api/models/remove?model=other', headers=headers).status_code == 404
