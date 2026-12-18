from reelforge.config import FeatureSettings


def test_llm_stream_settings(monkeypatch):
    monkeypatch.delenv('REELFORGE_LLM_STREAM', raising=False)
    monkeypatch.setattr('reelforge.config.load_user_settings', lambda: {'llm_stream': True})
    assert FeatureSettings.from_env().llm_stream is True
    monkeypatch.setenv('REELFORGE_LLM_STREAM', '0')
    assert FeatureSettings.from_env().llm_stream is False
    monkeypatch.delenv('REELFORGE_LLM_STREAM', raising=False)
    monkeypatch.setattr('reelforge.config.load_user_settings', lambda: {})
    assert FeatureSettings.from_env().llm_stream is False
