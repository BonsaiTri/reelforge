import os
from pathlib import Path

import pytest

from reelforge import local_pack, package


def test_dashboard_is_one_document(tmp_path, monkeypatch):
    pytest.importorskip('fastapi')
    from fastapi.testclient import TestClient

    from reelforge.web.server import create_app

    monkeypatch.setattr(local_pack, 'pack', lambda: tmp_path / 'absent')
    with TestClient(create_app(work_root=tmp_path)) as c:
        page = c.get('/').text
        assert c.get('/studio').text == page
        assert '<iframe' not in page
        for name in ('studio', 'forge', 'motion', 'jobs', 'env'):
            assert page.count(f'id="view-{name}"') == 1
        assert not any(c.get('/api/options').json()['packaged'].values())


def test_offline_assets_and_port_override(tmp_path, monkeypatch):
    from reelforge.engine.reframe import default_weights_path

    monkeypatch.setattr(local_pack, 'pack', lambda: tmp_path)
    monkeypatch.delenv('REELFORGE_LOCAL_MING_PORT', raising=False)
    for name in ['ming/server.py', 'yolov8n.pt', 'DeepFilterNet3/config.ini']:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    assert local_pack.denoiser() is None
    assert default_weights_path() == tmp_path / 'yolov8n.pt'
    assert local_pack.bundled_ming() == tmp_path / 'ming'
    with pytest.raises(RuntimeError, match='Incomplete'):
        local_pack.SpeechWorker().start(tmp_path / 'ming')
    monkeypatch.setenv('REELFORGE_LOCAL_MING_PORT', '18765')
    assert local_pack.bundled_ming() is None


def test_reject_rust_home_and_unexpected_media(tmp_path):
    lib = tmp_path / '_internal/libdf/df.pyd'
    lib.parent.mkdir(parents=True)
    lib.write_bytes(rb'C:\Users\Example\.cargo\registry\src')
    with pytest.raises(package.PackageError, match='Rust build path'):
        package.check_distribution_metadata(tmp_path)
    (tmp_path / 'example.WAV').touch()
    with pytest.raises(package.PackageError, match='media'):
        package.verify_local_pack(tmp_path)


@pytest.mark.skipif(not os.getenv('RF_TEST_LOCAL_PACK'), reason='requires explicitly staged CPU pack')
def test_real_cpu_pack(monkeypatch):
    from reelforge.local_check import verify_local

    root = Path(os.environ['RF_TEST_LOCAL_PACK']).resolve()
    package.verify_local_pack(root)
    monkeypatch.setattr(local_pack, 'pack', lambda: root)
    monkeypatch.delenv('REELFORGE_LOCAL_MING_PORT', raising=False)
    result = verify_local()
    assert result['yolo'] == 'inference'
    assert result['noise_ratio'] < 1
    assert result['ming_seconds'] > 0
    assert local_pack.speech.child is None
