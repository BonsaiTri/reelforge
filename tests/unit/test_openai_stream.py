from io import BytesIO

import pytest

from reelforge.engine.openai_stream import StreamProtocolError, parse_sse_stream


def _sse(*lines):
    return b"".join(line + b"\n" for line in lines)


def test_valid_content_and_usage():
    raw = _sse(b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}',
               b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
               b'data: {"choices":[],"usage":{"total_tokens":5}}',
               b"data: [DONE]")
    r = parse_sse_stream(BytesIO(raw), 4096)
    assert r["choices"][0]["message"]["content"] == "hi"
    assert r["usage"] == {"total_tokens": 5}


def test_reasoning_alias():
    raw = _sse(b'data: {"choices":[{"delta":{"reasoning":"think"},"finish_reason":"stop"}]}',
               b'data: [DONE]')
    r = parse_sse_stream(BytesIO(raw), 4096)
    assert r["choices"][0]["message"]["reasoning_content"] == "think"


@pytest.mark.parametrize("raw", [
    b"\xff\xfe\n",
    b'data: {"choices":[{"delta":{"content":"x"}}]}\n',
    b"data: notjson\n" + b"data: [DONE]\n",
    b'data: {"error":"bad"}\ndata: [DONE]\n',
    b'data: "string"\ndata: [DONE]\n',
    b'data: {"choices":null}\ndata: [DONE]\n',
    b"",
])
def test_rejection(raw):
    with pytest.raises(StreamProtocolError):
        parse_sse_stream(BytesIO(raw), 4096)


def test_oversize_cap():
    raw = _sse(b'data: {"choices":[{"delta":{"content":"' + b"x" * 200 + b'"},"finish_reason":"stop"}]}',
               b"data: [DONE]")
    with pytest.raises(StreamProtocolError):
        parse_sse_stream(BytesIO(raw), 50)


def test_empty_choices_with_usage_ok():
    raw = _sse(b'data: {"choices":[],"usage":{"total_tokens":1}}',
               b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
               b"data: [DONE]")
    r = parse_sse_stream(BytesIO(raw), 4096)
    assert r["usage"] == {"total_tokens": 1}
