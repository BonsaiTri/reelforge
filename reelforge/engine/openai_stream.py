"""SSE stream parser for OpenAI-compatible chat completions."""

import json


class StreamProtocolError(ValueError):
    """Raised when the SSE stream violates protocol expectations."""


def parse_sse_stream(response, max_bytes: int) -> dict:
    """Parse an SSE response into a single aggregated completion dict.

    Reads at most *max_bytes* bytes from *response*.  Never iterates the
    response object directly; uses readline() with a shrinking budget.
    """
    remaining = max_bytes
    done = False
    finish_reason: str | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict | None = None

    while remaining > 0:
        raw = response.readline(remaining + 1)
        if not raw:
            raise StreamProtocolError("stream ended before DONE")
        remaining -= len(raw)
        if remaining < 0:
            raise StreamProtocolError("stream too large")
        try:
            line = raw.decode("utf-8", errors="strict").strip()
        except UnicodeDecodeError:
            raise StreamProtocolError("invalid UTF-8 in SSE stream") from None
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        try:
            frame = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            raise StreamProtocolError("invalid JSON in SSE data") from None
        if not isinstance(frame, dict):
            raise StreamProtocolError("SSE frame is not a JSON object")
        if "error" in frame:
            raise StreamProtocolError("provider returned error frame")
        if "usage" in frame and frame["usage"] is not None:
            if not isinstance(frame["usage"], dict):
                raise StreamProtocolError("usage must be a dict or null")
            usage = frame["usage"]
        choices = frame.get("choices")
        if not isinstance(choices, list):
            raise StreamProtocolError("choices must be a list")
        if len(choices) > 1:
            raise StreamProtocolError("only one choice expected")
        if choices:
            choice = choices[0]
            if not isinstance(choice, dict):
                raise StreamProtocolError("choice must be a dict")
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                raise StreamProtocolError("delta must be a dict")
            for key in ("content", "reasoning_content", "reasoning"):
                val = delta.get(key)
                if val is not None and not isinstance(val, str):
                    raise StreamProtocolError(f"delta.{key} must be a string")
            if delta.get("content") is not None:
                content_parts.append(delta["content"])
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc is not None:
                reasoning_parts.append(rc)
            fr = choice.get("finish_reason")
            if fr is not None:
                if not isinstance(fr, str) or not fr:
                    raise StreamProtocolError("finish_reason must be a non-empty string")
                finish_reason = fr
        elif frame.get("usage") is None:
            raise StreamProtocolError("empty choices list requires usage dict")

    if not done:
        raise StreamProtocolError("stream ended without [DONE]")
    if finish_reason is None:
        raise StreamProtocolError("missing finish_reason before DONE")

    message: dict = {"content": "".join(content_parts) or None,
                      "reasoning_content": "".join(reasoning_parts) or None}
    return {"choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": usage}
