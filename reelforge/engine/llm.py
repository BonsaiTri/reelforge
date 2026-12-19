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

import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config
from ..logging import get_logger as _get_logger
from .openai_stream import parse_sse_stream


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
    #: provider finish_reason, e.g. "length" when the output budget ran out.
    #: Truncation is a budget problem, not a bad answer, and `json()` must be
    #: able to tell them apart — otherwise it burns a whole extra generation
    #: asking the model to "fix" JSON that was merely cut off mid-string.
    finish_reason: str = ""


class LLMError(RuntimeError):
    pass


def _endpoint_origin(url: str) -> str:
    """Return scheme://host[:port] or '[unavailable]' for safe logging."""
    from urllib.parse import urlsplit
    try:
        if not isinstance(url, str):
            return "[unavailable]"
        if any(ord(c) < 32 or ord(c) == 127 for c in url):
            return "[unavailable]"
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https"):
            return "[unavailable]"
        host = parsed.hostname
        if host is None or not re.fullmatch(r"[a-zA-Z0-9.:-]+", host):
            return "[unavailable]"
        if ':' in host:
            host = f'[{host}]'
        origin = f"{parsed.scheme}://{host}"
        if parsed.port is not None:
            origin += f":{parsed.port}"
        return origin
    except (ValueError, TypeError):
        return "[unavailable]"


class LLM:
    def __init__(
        self,
        providers: list[Provider] | None = None,
        *,
        timeout: float = 240.0,
        work_dir: str | Path | None = None,
        discover: bool | None = None,
        llm_url: str | None = None,
        stream: bool = False,
        llm_secondary_url: str | None = None,
    ) -> None:
        # Explicit providers win and disable discovery entirely (tests,
        # hermetic callers). Otherwise discovery runs on the first call.
        self._explicit = providers is not None
        self.providers = providers or []
        self.timeout = timeout
        self.work_dir = Path(work_dir).expanduser() if work_dir else None
        self.llm_url = llm_url
        self.llm_secondary_url = llm_secondary_url
        self.stream = stream
        # `discover=None` -> discover unless providers were injected;
        # `discover=True` -> always discover (used when a caller wants the
        # local endpoints even though it also passed a provider list);
        # `discover=False` -> never touch the network here.
        if discover is None:
            self._discover_enabled = not self._explicit
        else:
            self._discover_enabled = bool(discover)
        self._discovered = False
        self._alive: list[Provider] | None = None
        self._model_cache: dict[str, str] = {}
        self._dead: set[str] = set()
        self._lock = threading.Lock()

    # -- discovery -------------------------------------------------------
    @classmethod
    def from_config(cls, **kw) -> "LLM":
        return cls(**kw)

    def _ensure_providers(self) -> None:
        """Lazy provider resolution: never contacts the network at construction time."""
        if self._discovered:
            return
        with self._lock:
            if self._discovered:
                return
            if self.llm_url and not self._explicit:
                self.providers = [Provider(name="explicit", base_url=self.llm_url, timeout=self.timeout)]
                if (self.llm_secondary_url
                        and self.llm_secondary_url.rstrip("/") != self.llm_url.rstrip("/")):
                    self.providers.append(
                        Provider(name="secondary", base_url=self.llm_secondary_url, timeout=self.timeout)
                    )
                self._discovered = True
                return
            if self._discover_enabled:
                self.providers = discover_providers(self.work_dir)
            self._discovered = True

    def invalidate_discovery(self) -> None:
        """Drop the cached endpoint (connection error on the active one)."""
        with self._lock:
            self._discovered = False
            if not self._explicit:
                self.providers = []
            self._alive = None
            self._dead.clear()
            self._model_cache.clear()
        if not self.llm_url and not self._explicit:
            clear_discovery_cache(self.work_dir)

    def _post(self, provider: Provider, path: str, payload: dict, timeout: float) -> dict:
        """RF-09: every provider completion request passes the bounded llm
        lane, so per-provider concurrency is enforced wherever requests fan
        out (outline blocks, chapters, motion scripts)."""
        from . import scheduler as sched_mod

        with sched_mod.get_scheduler().acquire("llm"):
            return self._post_request(provider, path, payload, timeout)

    def _post_request(self, provider: Provider, path: str, payload: dict, timeout: float) -> dict:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.stream:
            headers["Accept"] = "text/event-stream, application/json"
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        req = urllib.request.Request(provider.url(path), data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not self.stream:
                return json.loads(resp.read().decode())
            content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            _ALLOWED_MIME = {
                "text/event-stream",
                "application/json",
            }
            if content_type not in _ALLOWED_MIME:
                raise LLMError("unsupported response type") from None
            try:
                max_bytes = 8 * 1024 * 1024
                if content_type == "text/event-stream":
                    return parse_sse_stream(resp, max_bytes)
                raw = resp.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    raise LLMError("stream too large") from None
                data = json.loads(raw.decode())
                if not isinstance(data, dict):
                    raise LLMError("invalid response format") from None
                if "error" in data:
                    raise LLMError("invalid response format") from None
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise LLMError("invalid response format") from None
                first = choices[0]
                if not isinstance(first, dict):
                    raise LLMError("invalid response format") from None
                msg = first.get("message")
                if not isinstance(msg, dict):
                    raise LLMError("invalid response format") from None
                return data
            except (OSError, http.client.HTTPException, UnicodeError, ValueError) as exc:
                raise LLMError(f"stream read failed ({type(exc).__name__})") from None

    def _get(self, provider: Provider, path: str, timeout: float = 10.0) -> dict:
        timeout = min(timeout, self.timeout)
        headers = {}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        req = urllib.request.Request(provider.url(path), headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def model_for(self, provider: Provider, *, timeout: float = 10.0) -> str:
        if provider.model:
            return provider.model
        if provider.name in self._model_cache:
            return self._model_cache[provider.name]
        try:
            data = self._get(provider, "/models", timeout=timeout)
        except (OSError, ValueError, LLMError):
            raise LLMError(f"{provider.name}: model lookup failed") from None

        if not isinstance(data, dict):
            raise LLMError(f"{provider.name}: unexpected /models response format")
        models = data.get("data") or data.get("models") or []
        if not isinstance(models, list) or not models:
            raise LLMError(f"{provider.name}: no models advertised")
        mid = None
        for entry in models:
            if not isinstance(entry, dict):
                continue
            raw = entry.get("id") or entry.get("model") or entry.get("name")
            if isinstance(raw, str) and raw.strip():
                mid = raw.strip()
                break
        if not mid:
            raise LLMError(f"{provider.name}: could not read a model id")
        self._model_cache[provider.name] = mid
        return mid


    def available(self) -> list[Provider]:
        """Providers that answered since the last connection error.

        Liveness is remembered: probing every provider before *every* chat call
        added seconds of dead air per attempt for nothing (a provider that
        answered a minute ago is still the right one), and a dead endpoint is
        re-tried only after `invalidate_discovery()`.

        Concurrency: if lazy discovery is still running in another thread
        (``self.providers`` not yet populated) this returns an empty list
        WITHOUT caching it, so the next call re-probes once discovery lands.
        Caching ``[]`` there would make every later call fail with "no LLM
        reachable" until a manual invalidate.

        Limitation (legacy/injected providers only): liveness is determined by a bare GET /models probe;
        model_for() is not called here, so a provider whose /models returns malformed data will still
        appear alive until chat() fails on it.

        """
        log = _get_logger("llm")
        self._ensure_providers()
        with self._lock:
            if self._alive is None:
                if not self.providers:
                    return []
                alive: list[Provider] = []
                for p in self.providers:
                    if p.name in self._dead:
                        continue
                    try:
                        if self.llm_url and not self._explicit:
                            self.model_for(p, timeout=4.0)
                        else:
                            self._get(p, "/models", timeout=4.0)

                        alive.append(p)
                    except (OSError, ValueError, LLMError) as exc:
                        self._dead.add(p.name)
                        log.warn(f"provider {p.name} unavailable ({type(exc).__name__})")
                self._alive = alive
            return [p for p in self._alive if p.name not in self._dead]

    def mark_dead(self, provider: Provider) -> None:
        """The active endpoint just failed: drop it and re-resolve next time."""
        with self._lock:
            self._dead.add(provider.name)
            self._alive = None

    # -- chat ------------------------------------------------------------
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        attempt_provider: Provider | None = None,
    ) -> Result:
        self._ensure_providers()
        provider = attempt_provider or (self.available() or [None])[0]
        if provider is None:
            if self.llm_url and not self._explicit:
                raise LLMError(
                    "Explicit LLM endpoint unreachable. Check the configured URL and its /models response."
                )
            raise LLMError(
                "no LLM endpoint available. Check REELFORGE_LLM_URL or start a local server."
            )
        model = self.model_for(provider)

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": self.stream,
        }
        # Ask reasoning models to skip the think block. Two spellings because
        # there is no standard: `chat_template_kwargs.enable_thinking=false` is
        # honoured by vLLM/SGLang and llama.cpp, while Ollama reads a top-level
        # `think`. Without both, Qwen3-class models spend the whole output
        # budget on chain-of-thought and never emit the JSON. Unknown fields are
        # ignored by every OpenAI-compatible server.
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["think"] = False
        payload["reasoning_effort"] = "low"

        _get_logger("llm-endpoint")(_endpoint_origin(provider.base_url))
        t0 = time.perf_counter()
        try:
            data = self._post(
                provider, "/chat/completions", payload, provider.timeout or self.timeout
            )
        except (urllib.error.URLError, OSError) as exc:
            self.mark_dead(provider)
            raise LLMError(f"{provider.name} unreachable ({type(exc).__name__})") from exc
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
            finish_reason=str(choice.get("finish_reason") or ""),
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
        """Chat, then extract + validate JSON. On failure, tell the model why.

        Reasoning models (Qwen3, DeepSeek-R1) can burn the entire output budget
        on chain-of-thought and return no content at all. That is a budget
        problem, not a bad answer, so the budget is doubled and retried once
        before any of the JSON-repair machinery is involved — telling the user
        to "increase max_tokens" would make them edit code to use the app.
        """
        last_error = ""
        convo = list(messages)
        for i in range(attempts):
            try:
                res = self.chat(convo, temperature=temperature, max_tokens=max_tokens)
            except LLMError as exc:
                if "whole budget thinking" in str(exc) and max_tokens < 32768:
                    max_tokens = min(max_tokens * 2, 32768)
                    _log(f"model only reasoned (no content); retrying with max_tokens={max_tokens}")
                    continue
                raise
            try:
                obj = extract_json(res.text)
            except ValueError as exc:
                last_error = str(exc)
                # A reply cut off by max_tokens is not a bad answer, it is an
                # unfinished one: retry with a bigger budget instead of asking
                # the model to "correct" JSON that was never malformed. A real
                # run wasted a ~2 minute generation this way and surfaced the
                # useless "rejected JSON → no parseable JSON in 491 chars".
                if res.finish_reason == "length" and max_tokens < 32768:
                    max_tokens = min(max_tokens * 2, 32768)
                    _log(
                        "reply truncated at max_tokens; retrying with "
                        f"max_tokens={max_tokens}"
                    )
                    continue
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
    """Providers from ~/.config/reelforge/llm.json and $REELFORGE_LLM_URL.

    Deliberately does NOT probe: see `discover_providers` for that.
    """
    return [Provider(**spec) for spec in _config.llm_providers()]


def _discovery_file(work_dir: str | Path | None) -> Path:
    root = Path(work_dir).expanduser() if work_dir else _config.default_work_dir()
    return root / "discovery.json"


def clear_discovery_cache(work_dir: str | Path | None = None) -> None:
    try:
        _discovery_file(work_dir).unlink(missing_ok=True)
    except OSError:
        pass


def probe_endpoint(provider: Provider, timeout: float = 3.0) -> dict | None:
    """GET /v1/models; readiness means HTTP 200 and at least one model."""
    headers = {"Accept": "application/json"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"
    req = urllib.request.Request(provider.url("/models"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8") or "{}")
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return None
    models = data.get("data") or data.get("models") or []
    if not isinstance(models, list) or not models:
        return None
    first = models[0] if isinstance(models[0], dict) else {}
    model_id = first.get("id") or first.get("model") or first.get("name")
    return {"name": provider.name, "base_url": provider.base_url, "model": model_id,
            "timeout": provider.timeout, "models": len(models)}


def probe_all(endpoints: list[Provider], timeout: float = 3.0, workers: int = 4) -> list[dict]:
    """Probe every endpoint concurrently; return ready ones in precedence order."""
    if not endpoints:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(endpoints)))) as pool:
        results = list(pool.map(lambda p: probe_endpoint(p, timeout), endpoints))
    return [r for r in results if r]


def _explicit_providers() -> list[dict]:
    """CLI/env overrides: $REELFORGE_LLM_URL and the provider-name override."""
    out: list[dict] = []
    env = _config.llm_env_override()
    if env:
        out.append(env)
    name = os.environ.get("REELFORGE_LLM_PROVIDER") or os.environ.get("REELFORGE_PROVIDER")
    if name:
        for spec in _config.DISCOVERY_ENDPOINTS + _config.DEFAULT_LLM_PROVIDERS:
            if spec["name"] == name:
                out.append(dict(spec))
                break
    return out


def _cloud_providers() -> list[dict]:
    out: list[dict] = []
    for name, spec in _config.CLOUD_PROVIDERS.items():
        key = os.environ.get(spec["env"])
        if key:
            out.append({"name": name, "base_url": spec["base_url"], "api_key": key,
                        "model": os.environ.get(f"REELFORGE_{name.upper()}_MODEL"),
                        "timeout": 240.0})
    return out


def _read_discovery_cache(work_dir: str | Path | None, ttl: float) -> list[dict] | None:
    path = _discovery_file(work_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    if time.time() - float(data.get("probed_at") or 0) > ttl:
        return None
    providers = data.get("providers")
    return providers if isinstance(providers, list) and providers else None


def _write_discovery_cache(work_dir: str | Path | None, providers: list[dict]) -> None:
    path = _discovery_file(work_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"probed_at": time.time(), "providers": providers}, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def discover_providers(
    work_dir: str | Path | None = None,
    *,
    ttl: float | None = None,
    timeout: float = 3.0,
    force: bool = False,
    endpoints: list[dict] | None = None,
) -> list[Provider]:
    """Resolve usable LLM endpoints, lazily and deterministically.

    1. explicit CLI/env overrides (no probing)
    2. cached probe result (work/discovery.json, TTL 1 h)
    3. concurrent local probe in fixed precedence order
    4. cloud API fallbacks (OPENAI_API_KEY / OPENROUTER_API_KEY)
    """
    ttl = _config.DISCOVERY_TTL_SECONDS if ttl is None else ttl
    explicit = _explicit_providers()
    if explicit:
        return [Provider(**{k: v for k, v in spec.items() if k in Provider.__dataclass_fields__})
                for spec in explicit]

    if not force:
        cached = _read_discovery_cache(work_dir, ttl)
        if cached:
            return [Provider(**{k: v for k, v in spec.items() if k in Provider.__dataclass_fields__})
                    for spec in cached]

    specs = endpoints if endpoints is not None else [dict(e) for e in _config.DISCOVERY_ENDPOINTS]
    ready = probe_all([Provider(**{k: v for k, v in s.items() if k in Provider.__dataclass_fields__})
                       for s in specs], timeout=timeout)
    if ready:
        _write_discovery_cache(work_dir, ready)
        return [Provider(**{k: v for k, v in spec.items() if k in Provider.__dataclass_fields__})
                for spec in ready]

    clear_discovery_cache(work_dir)
    cloud = _cloud_providers()
    if cloud:
        return [Provider(**spec) for spec in cloud]
    raise LLMError(
        "no LLM endpoint resolved. Start llama.cpp (:8080), Ollama (:11434), vLLM (:8000) "
        "or LM Studio (:1234), set REELFORGE_LLM_URL, or export OPENAI_API_KEY / "
        "OPENROUTER_API_KEY."
    )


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
    _get_logger("llm")(msg)
