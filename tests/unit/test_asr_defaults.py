from reelforge import config, doctor
from reelforge.engine import transcribe as stt


def test_auto_and_direct_asr_default_to_whisper(monkeypatch):
    monkeypatch.setenv('REELFORGE_ASR_BACKEND', 'auto')
    assert config.ASR_BACKENDS == ('auto', 'faster-whisper', 'whisperx', 'parakeet')
    for backend in (stt.make_backend(), stt.make_backend_for_quality(), stt.make_backend('unknown/old-id')):
        assert (backend.name, backend.model_id) == ('faster-whisper', 'base')
    assert stt.make_backend_for_quality(backend_name='whisperx').model_id == 'small'
    assert stt.make_backend('mlx-community/whisper-large-v3-turbo').name == 'mlx'


def test_alignment_packages_are_not_asr(monkeypatch):
    monkeypatch.setattr(doctor, '_module', lambda name: name in {'torch', 'transformers', 'soundfile'})
    assert next(c for c in doctor.check_asr() if c.key == 'asr').status == doctor.MISSING
