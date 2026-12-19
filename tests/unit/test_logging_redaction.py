"""RF-18: log redaction — credentials must never reach a persisted log line.

Logs are mirrored to the log file and to web clients (progress listeners),
so anything secret that reaches a message would be stored and exposed. The
redactor covers the shapes our own HTTP clients can put into an error text:
bearer headers, provider API keys, and key=value credential fields.
"""

from __future__ import annotations

import reelforge.logging as rl


def test_redact_masks_bearer_tokens():
    msg = "auth failed: Bearer sk-live-abcdef123456 from the provider"
    out = rl._redact(msg)
    assert "sk-live-abcdef123456" not in out
    assert "Bearer [redacted]" in out


def test_redact_masks_provider_api_keys():
    msg = "provider error with key sk-ant-abc123456789 and ghp_xxxx1234567890abcd"
    out = rl._redact(msg)
    assert "sk-ant-abc123456789" not in out
    assert "ghp_xxxx1234567890abcd" not in out
    assert "[redacted]" in out


def test_redact_masks_credential_fields_keeps_the_name():
    out = rl._redact("connect with api_key=supersecret123 to the endpoint")
    assert "supersecret123" not in out
    assert "api_key=[redacted]" in out


def test_redact_leaves_normal_messages_alone():
    msg = "[transcribe] stage done in 3.2s (42 clips)"
    assert rl._redact(msg) == msg


def test_emit_redacts_file_and_console(tmp_path, capsys, monkeypatch):
    """The whole emit path — console, log file, listeners — sees redacted text."""
    monkeypatch.delenv("REELFORGE_QUIET", raising=False)
    log = tmp_path / "rf.log"
    rl.setup(log_file=log, quiet=False)
    try:
        rl.get_logger("run").info("token: Bearer abcdefghijklmnop999")
        text = log.read_text(encoding="utf-8")
        assert "abcdefghijklmnop999" not in text
        assert "[redacted]" in text
        err = capsys.readouterr().err
        assert "abcdefghijklmnop999" not in err
        assert "[redacted]" in err
    finally:
        # Leave no dangling log file for later tests in the same process.
        rl.setup(log_file=None, quiet=False)


def test_redact_reaches_progress_listeners(capsys, monkeypatch):
    """Web clients mirror messages through on_progress listeners — the
    redaction happens before the fan-out, so listeners never see secrets."""
    monkeypatch.delenv("REELFORGE_QUIET", raising=False)
    seen: list[tuple[str, str]] = []

    def listener(stage, msg):
        seen.append((stage, msg))

    rl.on_progress(listener)
    try:
        rl.get_logger("run").error("upstream said: password=hunter2master")
    finally:
        rl.off_progress(listener)
    assert seen, "listener should have received the message"
    assert all("hunter2master" not in m for _, m in seen)
    assert any("[redacted]" in m for _, m in seen)
