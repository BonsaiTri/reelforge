import io
import json
from unittest.mock import MagicMock, patch

import pytest

from reelforge.engine import ming_native as m


def test_list_voices_good():
    payload = json.dumps({"voices": [
        {"id": "v1", "name": "Alice", "language": "en"},
        {"id": "v2", "name": "\u00dcnicode", "language": "de"},
    ]}).encode("utf-8")
    stub = MagicMock()
    stub.open.return_value.__enter__ = lambda s: io.BytesIO(payload)
    stub.open.return_value.__exit__ = lambda s, *a: None
    with patch.object(m.urllib.request, "build_opener", return_value=stub):
        result = m.list_voices("http://test.invalid")
    assert len(result) == 2
    assert result[1]["name"] == "\u00dcnicode"
    req = stub.open.call_args[0][0]
    assert req.get_header("Accept") == "application/json"
    assert req.full_url == "http://test.invalid/voices"


def test_list_voices_oversized():
    big = b'{"voices": [' + b"x" * (128 * 1024) + b"]}"
    stub = MagicMock()
    stub.open.return_value.__enter__ = lambda s: io.BytesIO(big)
    stub.open.return_value.__exit__ = lambda s, *a: None
    with patch.object(m.urllib.request, "build_opener", return_value=stub):
        with pytest.raises(m.TtsError, match="too large"):
            m.list_voices("http://test.invalid")


def test_list_voices_bad_url_no_echo():
    bad = "http" + "://user:pass@test.invalid"
    with patch.object(m.urllib.request, "build_opener") as mock_opener:
        with pytest.raises(m.TtsError) as exc_info:
            m.list_voices(bad)
        mock_opener.assert_not_called()
    assert "user" not in str(exc_info.value)
    assert "pass" not in str(exc_info.value)
