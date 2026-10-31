"""LLM access: local Hermes agent first, then llama.cpp / Ollama fallbacks.

Two rules learned from these servers:

1. Reasoning models (Qwen3.x on llama.cpp) emit `reasoning_content` and can leave
   `content` empty if you under-budget `max_tokens`. Empty content is treated as a
   failed attempt, not as an empty answer.
2. Never trust a provider to honour `response_format`. JSON is extracted
   defensively from the reply, validated, and re-asked with the error attached if
   it does not parse. Structured output is the whole contract with the renderer,
   so it is verified locally rather than assumed.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_PATH = Path("~/.config/reelforge/llm.json").expanduser()

# Tried in order; the first that answers /v1/models wins for the session.
# `timeout` is per-provider: hermes runs a whole agent turn (it plans, calls tools,
# then answers), so it needs minutes where a raw llama.cpp endpoint needs seconds.
DEFAULT_PROVIDERS = (
    {"name": "hermes", "base_url": "http://127.0.0.1:8642/v1", "model": "hermes-agent", "timeout": 900.0},
    {"name": "llamacpp", "base_url": "http://100.74.63.75:8000/v1", "model": None, "timeout": 240.0},
    {"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": None, "timeout": 300.0},
)


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str | None = None
    model: str | None = None
    timeout: float | None = None

    def url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path


@dataclass
class Result:
    text: str
    provider: str
    model: str
    reasoning: str = ""
    usage: dict = field(default_factory=dict)
    elapsed: float = 0.0


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, providers: list[Provider] | None = None, *, timeout: float = 240.0) -> None:
        self.providers = providers or load_providers()
        self.timeout = timeout
        self._model_cache: dict[str, str] = {}
        self._dead: set[str] = set()

    # -- discovery -------------------------------------------------------
    @classmethod
    def from_config(cls, **kw) -> "LLM":
        return cls(load_providers(), **kw)

    def _post(self, provider: Provider, path: str, payload: dict, timeout: float) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        req = urllib.request.Request(provider.url(path), data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def _get(self, provider: Provider, path: str, timeout: float = 10.0) -> dict:
        headers = {}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        req = urllib.request.Request(provider.url(path), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def model_for(self, provider: Provider) -> str:
        if provider.model:
            return provider.model
        if provider.name in self._model_cache:
            return self._model_cache[provider.name]
        data = self._get(provider, "/models")
        models = data.get("data") or data.get("models") or []
        if not models:
            raise LLMError(f"{provider.name}: no models advertised")
        # llama.cpp reports the gguf path; that is a valid model id here.
        mid = models[0].get("id") or models[0].get("model") or models[0].get("name")
        if not mid:
            raise LLMError(f"{provider.name}: could not read a model id")
        self._model_cache[provider.name] = mid
        return mid

    def available(self) -> list[Provider]:
        alive = []
        for p in self.providers:
            if p.name in self._dead:
                continue
            try:
                self._get(p, "/models", timeout=4.0)
                alive.append(p)
            except (urllib.error.URLError, OSError, ValueError, LLMError) as exc:
                self._dead.add(p.name)
                _log(f"provider {p.name} unavailable: {exc}")
        return alive

    # -- chat ------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        attempt_provider: Provider | None = None,
    ) -> Result:
        provider = attempt_provider or (self.available() or [None])[0]
        if provider is None:
            raise LLMError(
                "no LLM reachable. Start the hermes gateway, or set an endpoint in "
                f"{CONFIG_PATH}"
            )
        model = self.model_for(provider)

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        # Ask Qwen3-class servers to skip the think block when they support it.
        payload["chat_template_kwargs"] = {"enable_thinking": False}

        t0 = time.perf_counter()
        data = self._post(provider, "/chat/completions", payload, provider.timeout or self.timeout)
        elapsed = time.perf_counter() - t0

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

        if not text and reasoning:
            raise LLMError(
                f"{provider.name}/{model}: model spent its whole budget thinking "
                f"({len(reasoning)} chars of reasoning, finish_reason={choice.get('finish_reason')}). "
                "Increase max_tokens."
            )
        return Result(
            text=text,
            provider=provider.name,
            model=str(model).split("/")[-1],
            reasoning=reasoning,
            usage=data.get("usage") or {},
            elapsed=elapsed,
        )

    # -- json ------------------------------------------------------------
    def json(
        self,
        messages: list[dict],
        *,
        validate=None,
        attempts: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ):
        """Chat, then extract + validate JSON. On failure, tell the model why."""
        last_error = ""
        convo = list(messages)
        for i in range(attempts):
            res = self.chat(convo, temperature=temperature, max_tokens=max_tokens)
            try:
                obj = extract_json(res.text)
            except ValueError as exc:
                last_error = str(exc)
            else:
                if validate is None:
                    return obj
                try:
                    return validate(obj)
                except Exception as exc:  # schema violation
                    last_error = f"{type(exc).__name__}: {exc}"
            _log(f"attempt {i + 1}/{attempts} rejected JSON → {last_error[:300]}")
            convo = list(messages) + [
                {"role": "assistant", "content": res.text[:4000]},
                {
                    "role": "user",
                    "content": (
                        "That reply was rejected by a validator:\n"
                        f"{last_error}\n\n"
                        "Return ONLY corrected, complete JSON. No prose, no code fences."
                    ),
                },
            ]
        raise LLMError(f"could not obtain valid JSON after {attempts} attempts: {last_error}")


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
def load_providers() -> list[Provider]:
    cfg: dict = {}
    if CONFIG_PATH.is_file():
        try:
            cfg = json.loads(CONFIG_PATH.read_text())
        except json.JSONDecodeError:
            cfg = {}

    providers: list[Provider] = []
    for spec in DEFAULT_PROVIDERS:
        override = cfg.get(spec["name"]) or {}
        base = override.get("base_url") or spec["base_url"]
        providers.append(
            Provider(
                name=spec["name"],
                base_url=base,
                api_key=override.get("api_key"),
                model=override.get("model") or spec["model"],
                timeout=override.get("timeout") or spec.get("timeout"),
            )
        )

    if env := os.environ.get("REELFORGE_LLM_URL"):
        providers.insert(
            0,
            Provider(
                name="env",
                base_url=env,
                api_key=os.environ.get("REELFORGE_LLM_KEY"),
                model=os.environ.get("REELFORGE_LLM_MODEL"),
            ),
        )
    return providers


# --------------------------------------------------------------------------
# json extraction
# --------------------------------------------------------------------------
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    """Pull the first JSON value out of a possibly chatty reply."""
    if not text or not text.strip():
        raise ValueError("empty response")

    candidates: list[str] = []
    for m in _FENCE.finditer(text):
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())

    for chunk in candidates:
        try:
            return json.loads(chunk)
        except json.JSONDecodeError:
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            start = chunk.find(opener)
            if start < 0:
                continue
            depth = 0
            in_str = False
            esc = False
            for i in range(start, len(chunk)):
                c = chunk[i]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == opener:
                    depth += 1
                elif c == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(chunk[start : i + 1])
                        except json.JSONDecodeError:
                            break
    raise ValueError(f"no parseable JSON in {len(text)} chars of reply: {text[:160]!r}")


def _log(msg: str) -> None:
    if os.environ.get("REELFORGE_QUIET"):
        return
    import sys

    print(f"  [llm] {msg}", file=sys.stderr)
