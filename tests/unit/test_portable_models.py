import hashlib
import wave
from types import SimpleNamespace

import pytest

from reelforge import model_store as store
from reelforge.engine import parakeet as pk
from reelforge.engine.transcribe import TranscribeError, make_backend_for_quality


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_MODEL_DIR', str(tmp_path / 'installed'))
    monkeypatch.setattr(store, 'FILES', {'config.json': hashlib.sha256(b'yes').hexdigest()})
    (tmp_path / 'config.json').write_bytes(b'yes')
    return tmp_path


def test_import_bad_digest_preserves_previous(tiny):
    root = store.provision('parakeet', source=tiny)
    assert store.verify('parakeet') == root
    (tiny / 'config.json').write_bytes(b'no!')
    with pytest.raises(ValueError):
        store.provision('parakeet', source=tiny)
    assert (root / 'config.json').read_bytes() == b'yes'
    store.remove('parakeet')
    assert (tiny / 'config.json').is_file() and not root.exists()
    with pytest.raises(ValueError):
        store.remove('../other')


def test_model_symlink_refused(tiny):
    path = store.location('parakeet')
    path.parent.mkdir(parents=True)
    try:
        path.symlink_to(tiny, target_is_directory=True)
    except OSError:
        pytest.skip('symlinks unavailable')
    with pytest.raises(ValueError):
        store.remove('parakeet')
    assert (tiny / 'config.json').exists()


def test_words_and_offset():
    result = SimpleNamespace(tokens=[' Hel','lo',',','▁world','!'],timestamps=[0,.08,.16,.32,.4],
                             end_timestamps=[.08,.16,.24,.4,.48])
    words = pk.words(result, 10, 1)
    assert [(w.text,w.start,w.end) for w in words] == [('Hello,',10,10.24),('world!',10.32,10.48)]
    assert all(w.provenance == 'measured' for w in words)
    result.end_timestamps[-1] = 999
    with pytest.raises(TranscribeError):
        pk.words(result, 0, 1)
    result.timestamps = [0]
    with pytest.raises(TranscribeError):
        pk.words(result, 0, 1)


def test_missing_end_estimated_and_invalid_start_rejected():
    result = SimpleNamespace(tokens=[' one',' two'], timestamps=[0,.5],end_timestamps=None)
    assert [w.provenance for w in pk.words(result,0,1)] == ['estimated','estimated']
    result.timestamps = [0,float('nan')]
    with pytest.raises(TranscribeError):
        pk.words(result,0,1)


def test_same_frame_and_drifting_seam():
    result = SimpleNamespace(tokens=[' I', ' am', ' here'], timestamps=[0, 0, .24],
                             end_timestamps=[0, .24, .48])
    tied = pk.words(result, 0, 1)
    assert [(w.start, w.end) for w in tied] == [(0, .12), (.12, .24), (.24, .48)]
    assert tied[0].provenance == tied[1].provenance == 'estimated'
    for a, b in [(29.9, 29.7), (29.7, 29.9)]:
        left = [pk.Word('first', 28, 29), pk.Word('bridge', a, a+.4)]
        right = [pk.Word('bridge', b, b+.4), pk.Word('last', 31, 32)]
        assert [w.text for w in pk.stitch(left, right, 30)] == ['first', 'bridge', 'last']


def test_overlap_and_cancellation(tmp_path, monkeypatch):
    path = tmp_path / 'long.wav'
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
        stream.writeframes(bytes(32000 * 33))
    chunks = iter([29, 1])  # second window starts at 28 s

    def recognize(samples, **kwargs):
        assert len(samples) <= 34 * 16000
        start = next(chunks)
        return SimpleNamespace(tokens=[' one', ' two'], timestamps=[start, start+1.5],
                               end_timestamps=[start+.4, start+2])

    monkeypatch.setattr(pk, 'load', lambda _: SimpleNamespace(recognize=recognize))
    engine = pk.Parakeet()
    tr = engine.transcribe(path)
    assert [(w.text, w.start) for w in tr.words] == [('one', 29), ('two', 30.5)]

    def stop():
        raise InterruptedError('cancelled')

    engine.check = stop
    with pytest.raises(InterruptedError):
        engine.transcribe(path)


def test_language_gate_and_fallback(tmp_path, monkeypatch):
    path = tmp_path / 'speech.wav'
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(bytes(32000))
    monkeypatch.setenv('REELFORGE_ONNX_PROVIDER','cuda')
    monkeypatch.setenv('REELFORGE_CPU_FALLBACK','1')
    engine = make_backend_for_quality(backend_name='parakeet')
    assert engine.name == 'parakeet'
    with pytest.raises(TranscribeError, match='Whisper'):
        engine.transcribe(path,language='vi')
    calls = []
    def load(provider):
        calls.append(provider)
        if provider != 'cpu':
            raise RuntimeError('no CUDA')
        result = SimpleNamespace(tokens=[' test'], timestamps=[0], end_timestamps=[.6])
        return SimpleNamespace(recognize=lambda *a,**k: result)
    monkeypatch.setattr(pk,'load',load)
    tr = engine.transcribe(path,language='en')
    assert calls == ['cuda','cpu'] and tr.text == 'test' and 'cpu' in tr.model
    monkeypatch.setenv('REELFORGE_CPU_FALLBACK','0')
    with pytest.raises(TranscribeError):
        make_backend_for_quality(backend_name='parakeet').transcribe(path)
    assert calls == ['cuda','cpu','cuda']
