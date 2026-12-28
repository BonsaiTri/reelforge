import hashlib
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from reelforge import model_store as store
from reelforge.engine import diarization as dz
from reelforge.engine import sortformer as sf
from reelforge.engine.interfaces import Transcript, Word


def test_separate_pinned_models(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_MODEL_DIR', str(tmp_path / 'models'))
    monkeypatch.setattr(store, 'SORT_FILES', {'test.onnx': hashlib.sha256(b'ok').hexdigest()})
    (tmp_path/'test.onnx').write_bytes(b'ok')
    store.provision('sortformer', source=tmp_path)
    assert store.status('sortformer')['installed'] and not store.status()['installed']
    assert store.verify('sortformer') != store.location('parakeet')
    store.remove('sortformer')
    assert not store.status('sortformer')['installed']


def test_segments_preserve_overlap_and_silence():
    scores = np.zeros((11, 4), np.float32)
    scores[1:7, 0] = .95
    scores[5:, 1] = .92
    turns = sf.segments(scores, .83)
    assert turns == [(0.08, .56, 'SPEAKER_00'), (.4, .83, 'SPEAKER_01')]
    assert not sf.segments(np.zeros_like(scores), .83)
    scores[0,0] = np.nan
    with pytest.raises(ValueError):
        sf.segments(scores, .83)


def test_token_free_and_no_gap_labels(tmp_path, monkeypatch):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.setattr(store, 'status', lambda key: {'installed': True, 'runtime': True})
    monkeypatch.setattr(sf, 'infer', lambda path: ([(0, 1, 'SPEAKER_00'), (4, 6, 'SPEAKER_01')], 'cpu'))
    path = tmp_path/'audio.wav'
    path.touch()
    report = dz.diarize(path, engine='sortformer')
    assert report.multi_speaker
    tr = Transcript('en', 6, (Word('a', 0, 1), Word('b', 2, 3), Word('c', 4, 5)), (), path)
    result = dz.with_speakers(tr, report)
    assert [w.provenance for w in result.words] == ['measured@SPEAKER_00', 'measured', 'measured@SPEAKER_01']
    assert result.text == tr.text


def test_provider_fallback_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_SORTFORMER_PROVIDER', 'cuda')
    monkeypatch.setenv('REELFORGE_CPU_FALLBACK', '1')
    calls = []

    def run(path, provider):
        calls.append(provider)
        if provider != 'cpu':
            raise RuntimeError('CUDA missing')
        return [(0., 1., 'SPEAKER_00')]

    monkeypatch.setattr(sf, '_infer', run)
    turns, runtime = sf.infer(tmp_path/'audio.wav')
    assert turns and calls == ['cuda', 'cpu'] and runtime == 'cpu:fallback-from-cuda'
    monkeypatch.setenv('REELFORGE_CPU_FALLBACK', '0')
    with pytest.raises(RuntimeError, match='CUDA missing'):
        sf.infer(tmp_path/'audio.wav')
    assert calls == ['cuda', 'cpu', 'cuda']


def test_history_resolves_channel_permutation():
    previous = np.eye(4, dtype='float32')[[0, 0, 2, 2, 2, 2]]
    next_decode = np.eye(4, dtype='float32')[[0, 0, 1, 1, 1, 1, 1]]
    assert sf.match_channels(previous, next_decode)[-1].argmax() == 2


def test_silence_cannot_outvote_speech_in_history():
    before = np.zeros((188,4), np.float32)
    after = before.copy()
    before[:8,0] = after[:8,0] = .9
    before[8:,0] = after[8:,1] = .2
    assert sf.match_channels(before, after)[0,0] == pytest.approx(.9)


def test_speaker_anchors_survive_louder_recent_voice():
    emb = np.arange(376)[None,:,None]
    scores = np.zeros((376,4), np.float32)
    scores[:188,0] = .8
    scores[188:,0] = .99
    retained, _ = sf._history(emb, scores)
    assert retained[0,0,0] == 0 and retained[0,-1,0] == 375
    assert (np.diff(retained[0,:,0]) > 0).all()


def test_stream_carries_bounded_state(tmp_path):
    path = tmp_path/'long.wav'
    with wave.open(str(path), 'wb') as f:
        f.setparams((1,2,16000,0,'NONE','NONE'))
        f.writeframes(bytes(32000 * 64))
    calls = []

    def run(outputs, feed):
        n = feed['chunk'].shape[1] // 8
        context = feed['spkcache'].shape[1] + feed['fifo'].shape[1]
        calls.append(context)
        p = np.zeros((1,context+n,4),np.float32)
        p[:,:,0] = .9
        return p, np.zeros((1,n,512),np.float32)

    def features(samples, lengths):
        return np.zeros((1,128,lengths[0]//160),np.float32), lengths//160

    turns = sf.stream(path, SimpleNamespace(run=run), features)
    assert len(calls) > 2 and calls[0] == 0 and all(0 < c <= 188 for c in calls[1:])
    assert turns == [(0, 64, 'SPEAKER_00')]
