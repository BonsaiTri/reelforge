"""Opt-in local inference. Never fetch weights or audio fixtures."""
import os
import wave
from pathlib import Path

import pytest

from reelforge.engine.parakeet import Parakeet


@pytest.mark.skipif(not os.getenv('REELFORGE_PARAKEET_WAV'), reason='set REELFORGE_PARAKEET_WAV to speech')
def test_offline_parakeet_speech_and_silence(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('REELFORGE_ONNX_PROVIDER', 'cpu')
    from onnx_asr import model_specs

    from reelforge import model_store
    from reelforge.engine.cache_lock import FileLock, LockBusy

    original = model_specs.create_asr_resolver

    def local_only(*args, **kwargs):
        assert kwargs['offline'] is True
        with pytest.raises(LockBusy), FileLock(model_store.location('parakeet').with_suffix('.lock'),
                                               timeout=0):
            pytest.fail('Model removal was allowed during session construction')
        return original(*args, **kwargs)

    monkeypatch.setattr(model_specs, 'create_asr_resolver', local_only)
    engine = Parakeet()
    tr = engine.transcribe(Path(os.environ['REELFORGE_PARAKEET_WAV']))
    assert tr.words and tr.backend == 'parakeet' and tr.model.endswith(':cpu')
    assert all(0 <= w.start < w.end <= tr.duration for w in tr.words)
    assert all(a.end <= b.start for a, b in zip(tr.words, tr.words[1:], strict=False))
    silent = tmp_path / 'silent.wav'
    with wave.open(str(silent), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
        stream.writeframes(bytes(32000 * 3))
    assert engine.transcribe(silent).words == ()
