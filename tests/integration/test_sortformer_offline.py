"""Optional acceptance fixture: 6 alternating speech turns ABABAB, 16 kHz PCM16."""
import os
import wave
from pathlib import Path

import pytest

from reelforge.engine import diarization as dz
from reelforge.engine.parakeet import Parakeet


@pytest.mark.skipif(not os.getenv('REELFORGE_SORTFORMER_WAV'), reason='provide an alternating ABABAB WAV')
def test_two_speakers_offline(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('REELFORGE_NETWORK_MODE', 'strict-offline')
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.delenv('HUGGINGFACE_TOKEN', raising=False)
    audio = Path(os.environ['REELFORGE_SORTFORMER_WAV'])
    tr = Parakeet().transcribe(audio)
    report = dz.diarize(audio, engine='sortformer')
    assert report.ok and len(report.speakers) == 2, report
    tagged = dz.with_speakers(tr, report)
    assert tr.text == tagged.text
    assert [t.speaker for t in dz.turns_from_words(tagged.words) if t.speaker] == list(report.speakers)*3
    silent = tmp_path / 'silence.wav'
    with wave.open(str(silent), 'wb') as stream:
        stream.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
        stream.writeframes(bytes(32000 * 3))
    from reelforge.engine.sortformer import infer

    assert not infer(silent)[0]
