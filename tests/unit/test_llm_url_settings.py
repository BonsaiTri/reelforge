import argparse, json, pytest
from reelforge.commands import cmd_config
from reelforge.config import user_settings_path

@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ("REELFORGE_LLM_URL", "REELFORGE_LLM_SECONDARY_URL"):
        monkeypatch.delenv(v, raising=False)

@pytest.fixture
def cfg(tmp_path, monkeypatch):
    p = tmp_path / "settings.json"
    monkeypatch.setattr("reelforge.config.user_settings_path", lambda: p)
    return p

def _ns(action, key=None, value=None):
    return argparse.Namespace(action=action, key=key, value=value)

def test_save_and_show_redacts_urls(cfg, capsys):
    assert cmd_config(_ns("set", "llm_url", "http://a.invalid/v1")) == 0
    assert cmd_config(_ns("set", "llm_secondary_url", "http://b.invalid/v2")) == 0
    data = json.loads(cfg.read_text())
    assert data["llm_url"] == "http://a.invalid/v1"
    assert data["llm_secondary_url"] == "http://b.invalid/v2"
    capsys.readouterr()
    cmd_config(_ns("show"))
    out = capsys.readouterr().out
    assert "configured" in out and "a.invalid" not in out and "b.invalid" not in out

def test_env_overrides_display_source(cfg, monkeypatch, capsys):
    cmd_config(_ns("set", "llm_url", "http://a.invalid/v1"))
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://e.invalid/v9")
    capsys.readouterr()
    cmd_config(_ns("show"))
    out = capsys.readouterr().out
    assert "env REELFORGE_LLM_URL" in out and "a.invalid" not in out

@pytest.mark.parametrize("url", [
    'http://' + 'fake:secret' + '@example.invalid/v1',
    'ftp://host.invalid/v1',
    'http://host.invalid:99999/v1',
    'http://host.invalid/v1#frag',
    'http://host.invalid/v1?q=1',
    'http:///v1',
])
def test_reject_invalid_urls(cfg, url, capsys):
    assert cmd_config(_ns("set", "llm_url", url)) == 2
    assert not cfg.exists()
    err = capsys.readouterr().err
    assert "valid" in err and url not in err
