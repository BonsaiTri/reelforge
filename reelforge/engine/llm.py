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

import hashlib
import http.client
import json
import os
import random
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config
from ..logging import get_logger as _get_logger
from . import network
from .openai_stream import parse_sse_stream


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


def _open_service(req: urllib.request.Request, *, timeout: float):
    pin = network.parse_mode_pin(os.environ.get(network.MODE_ENV))
    if pin in (network.NetworkMode.STRICT_OFFLINE, network.NetworkMode.APPROVED_LAN):
        return network.open_restricted_service(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


class LLMRecoveryError(LLMError):
    """Typed bounded-recovery failure (RF-12).

    `reason` is one of: ``attempts_exhausted``, ``wall_time_exhausted``,
    ``budget_exhausted``, ``cancelled``. The detail is always sanitized
    (validator error classes, never prompts or transcripts).
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


#: HTTP statuses eligible for bounded SAME-provider retry with backoff+jitter
#: (RF-12). Everything else is a definitive answer: no retry, no failover.
_TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
_TRANSIENT_MAX_RETRIES = 2
_TRANSIENT_BASE_DELAY_S = 0.5
_TRANSIENT_JITTER_S = 0.25
#: Output token ceiling for budget-repair escalation.
_MAX_TOKEN_CEILING = 32768


def stage_identity(*parts) -> str:
    """Deterministic cache identity (RF-12).

    Hash of the provider/model/prompt/schema/context parts — callers pass
    what they know; the digest never contains the raw prompt or transcript.
    Only validated complete results may be stored under such a key.
    """
    blob = json.dumps([str(p) for p in parts], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _sleep_cancelled(delay: float, cancel_event) -> bool:
    """Sleep in bounded slices; return True when cancellation fired."""
    if cancel_event is None:
        time.sleep(delay)
        return False
    deadline = time.monotonic() + delay
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if cancel_event.is_set():
            return True
        time.sleep(min(0.25, remaining))


#: Task roles a provider may serve (RF-11). An empty `Provider.roles` means
#: "every role" — the backward-compatible default for legacy configs.
ALL_ROLES = ("plan", "generate", "review", "repair", "overflow")

#: Circuit-breaker defaults (RF-11): open after this many consecutive
#: connection-level failures, half-open probe after the cooldown.
BREAKER_FAILURE_THRESHOLD = 3
BREAKER_COOLDOWN_S = 60.0


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str | None = None
    model: str | None = None
    timeout: float | None = None
    #: RF-11 role eligibility; empty tuple = all roles (legacy behaviour).
    roles: tuple[str, ...] = ()
    #: RF-11 per-provider concurrency permit; None = bounded only by the
    #: global llm scheduler lane.
    max_concurrency: int | None = None
    #: RF-11 established feature flags (streaming/schema/context_budget).
    #: Empty = not established — "not established" is never "supported".
    capabilities: dict = field(default_factory=dict)
    #: RF-13 owner-declared context capacity (tokens). An assumption, not a
    #: probe: engine.context.resolve_context_capacity gives declared values a
    #: larger safety margin than a live /models report. None = not declared.
    context_tokens: int | None = None

    def url(self, path: str) -> str:
        return self.base_url.rstrip("/") + path

    def serves(self, task: str) -> bool:
        return not self.roles or task in self.roles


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


@dataclass
class ProviderHealth:
    """Per-provider health state (RF-11). Reachability, discovery and model
    availability are recorded separately; a capability is only marked
    established from a real observed call, never from a probe."""

    state: str = "closed"          # closed | open | half_open
    failures: int = 0
    opened_at: float | None = None
    last_latency_s: float | None = None
    last_error: str = ""           # sanitized exception type name only
    last_success: float | None = None
    reachable: bool | None = None
    discovery_ok: bool | None = None
    model_ok: bool | None = None
    last_probe: float | None = None

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "failures": self.failures,
            "last_error": self.last_error,
            "reachable": self.reachable,
            "discovery_ok": self.discovery_ok,
            "model_ok": self.model_ok,
            "last_latency_s": self.last_latency_s,
        }


class HealthTracker:
    """Circuit breaker + bounded health memory for provider endpoints (RF-11).

    closed -> open after `threshold` consecutive connection-level failures;
    open -> half_open after `cooldown_s`, admitting ONE probe (single-flight,
    no thundering herd); a success closes, a failure re-opens. `on_half_open`
    lets the owner (LLM) drop a liveness entry so the provider can be re-probed.
    """

    def __init__(self, threshold: int = BREAKER_FAILURE_THRESHOLD,
                 cooldown_s: float = BREAKER_COOLDOWN_S,
                 now=None, on_half_open=None) -> None:
        self.threshold = max(1, int(threshold))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._now = now or time.monotonic
        self._on_half_open = on_half_open
        self._states: dict[str, ProviderHealth] = {}
        self._half_open_inflight: set[str] = set()
        self._lock = threading.Lock()

    def _health(self, name: str) -> ProviderHealth:
        h = self._states.get(name)
        if h is None:
            h = ProviderHealth()
            self._states[name] = h
        return h

    def record_success(self, name: str, latency_s: float | None = None,
                       *, reachable: bool = True, discovery_ok: bool | None = None,
                       model_ok: bool | None = None) -> None:
        with self._lock:
            h = self._health(name)
            h.state = "closed"
            h.failures = 0
            h.opened_at = None
            h.last_success = self._now()
            h.reachable = reachable
            if discovery_ok is not None:
                h.discovery_ok = discovery_ok
            if model_ok is not None:
                h.model_ok = model_ok
            if latency_s is not None:
                h.last_latency_s = latency_s
            self._half_open_inflight.discard(name)

    def record_failure(self, name: str, error_type: str = "") -> None:
        with self._lock:
            h = self._health(name)
            h.failures += 1
            h.reachable = False
            h.last_error = str(error_type)[:64]
            if h.state == "half_open":
                h.state = "open"
                h.opened_at = self._now()
                self._half_open_inflight.discard(name)
            elif h.failures >= self.threshold and h.state == "closed":
                h.state = "open"
                h.opened_at = self._now()

    def allow(self, name: str) -> bool:
        """May this provider be used for a fresh attempt right now?"""
        with self._lock:
            h = self._health(name)
            if h.state == "closed":
                return True
            if h.state == "half_open":
                return False  # the single in-flight probe owns the slot
            # open: cooldown elapsed? become half-open and admit one probe.
            if h.opened_at is not None and self._now() - h.opened_at >= self.cooldown_s:
                h.state = "half_open"
                if name in self._half_open_inflight:
                    return False
                self._half_open_inflight.add(name)
                if self._on_half_open is not None:
                    try:
                        self._on_half_open(name)
                    except Exception:  # noqa: BLE001 — callback must not break routing
                        pass
                return True
            return False

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {name: h.snapshot() for name, h in self._states.items()}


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
        allow_cloud_fallback: bool | None = None,
        on_attempt=None,
        direct_local: bool = False,
    ) -> None:
        self._transport = network.open_restricted_service if direct_local else _open_service
        # Explicit providers win and disable discovery entirely (tests,
        # hermetic callers). Otherwise discovery runs on the first call.
        self._explicit = providers is not None
        self.providers = providers or []
        self.timeout = timeout
        self.work_dir = Path(work_dir).expanduser() if work_dir else None
        self.llm_url = llm_url
        self.llm_secondary_url = llm_secondary_url
        self.stream = stream
        if allow_cloud_fallback is None:
            allow_cloud_fallback = _config.FeatureSettings.from_env().llm_allow_cloud_fallback
        self.allow_cloud_fallback = bool(allow_cloud_fallback)
        # RF-11: optional sink for sanitized attempt records (manifest hook).
        self.on_attempt = on_attempt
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
        # RF-11: circuit breaker + attempt log. The half-open callback drops a
        # provider from the liveness cache so `available()` re-probes it.
        self.health = HealthTracker(on_half_open=self._revive)
        self._permits: dict[str, threading.Semaphore] = {}
        self._permit_lock = threading.Lock()
        from collections import deque

        self._attempts: deque = deque(maxlen=20)

    def _revive(self, name: str) -> None:
        """Circuit half-open: forget the dead mark so the provider is re-probed."""
        with self._lock:
            self._dead.discard(name)
            self._alive = None

    def _permit(self, provider: Provider):
        """Per-provider capacity permit (RF-11). None when the provider has no
        per-provider limit (the global llm scheduler lane still applies)."""
        limit = provider.max_concurrency
        if not limit or limit <= 0:
            return None
        with self._permit_lock:
            sem = self._permits.get(provider.name)
            if sem is None:
                sem = threading.Semaphore(int(limit))
                self._permits[provider.name] = sem
        return sem

    def route(self, task: str = "generate") -> list[Provider]:
        """Deterministic candidate order (RF-11): configured precedence, then
        role eligibility, circuit state and liveness. Capacity is NOT checked
        here — `chat()` acquires permits in candidate order so a full provider
        simply falls through to the next eligible one."""
        self._ensure_providers()
        return [p for p in self.providers
                if p.serves(task) and p.name not in self._dead
                and self.health.allow(p.name)]

    def attempt_log(self) -> list[dict]:
        """Sanitized recent attempt records (provider id, origin, outcome,
        timing). Never contains prompts, paths, queries or credentials."""
        with self._lock:
            return [dict(a) for a in self._attempts]

    def _record_attempt(self, provider: Provider, task: str, outcome: str,
                        elapsed_s: float | None = None, error_type: str = "",
                        model: str = "") -> None:
        record = {
            "provider": provider.name,
            "origin": _endpoint_origin(provider.base_url),
            "task": task,
            "outcome": outcome,
            "elapsed_s": round(elapsed_s, 3) if elapsed_s is not None else None,
        }
        if error_type:
            record["error_type"] = str(error_type)[:64]
        if model:
            record["model"] = str(model)[:128]
        with self._lock:
            self._attempts.append(record)
        if self.on_attempt is not None:
            try:
                self.on_attempt(dict(record))
            except Exception:  # never let manifest bookkeeping break a job
                pass

    def health_snapshot(self) -> dict[str, dict]:
        return self.health.snapshot()

    # -- discovery -------------------------------------------------------
    @classmethod
    def from_config(cls, **kw) -> LLM:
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
        with self._transport(req, timeout=timeout) as resp:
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
        with self._transport(req, timeout=timeout) as resp:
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
        task: str = "generate",
        response_format: dict | None = None,
        cancel_event=None,
        deadline: float | None = None,
    ) -> Result:
        def remaining(limit: float) -> float:
            if deadline is None:
                return limit
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise LLMRecoveryError("wall_time_exhausted")
            return min(limit, budget)

        self._ensure_providers()
        candidates = [attempt_provider] if attempt_provider is not None else self.route(task)
        last_error: Exception | None = None
        for provider in candidates:
            sem = self._permit(provider)
            if sem is not None and not sem.acquire(blocking=False):
                # Capacity full (RF-11): fall through to the next eligible
                # provider rather than queueing behind this one.
                self._record_attempt(provider, task, "capacity_full")
                last_error = LLMError(f"{provider.name}: capacity full")
                continue
            try:
                try:
                    model = (self.model_for(provider) if deadline is None else
                             self.model_for(provider, timeout=remaining(10.0)))
                except LLMRecoveryError:
                    raise
                except LLMError as exc:
                    self.health.record_failure(provider.name, type(exc).__name__)
                    self._record_attempt(provider, task, "discovery_failed",
                                         error_type=type(exc).__name__)
                    last_error = exc
                    continue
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
                if response_format:
                    # RF-12: structured output only when the caller (json())
                    # verified the selected provider supports schemas.
                    payload["response_format"] = response_format

                _get_logger("llm-endpoint")(_endpoint_origin(provider.base_url))
                t0 = time.perf_counter()
                transient_left = _TRANSIENT_MAX_RETRIES
                unreachable = False
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise LLMError(f"{provider.name}: cancelled before request")
                    try:
                        data = self._post(
                            provider, "/chat/completions", payload,
                            remaining(provider.timeout or self.timeout),
                        )
                        remaining(self.timeout)
                        break
                    except network.EndpointPolicyError as exc:
                        raise LLMError(str(exc)) from exc
                    except urllib.error.HTTPError as exc:
                        # A definitive HTTP answer: the request WAS received and
                        # classified (RF-12). HTTPError subclasses URLError, so
                        # this must be caught first — a 4xx is never an
                        # "unreachable" failover candidate.
                        status = getattr(exc, "code", 0)
                        if (status in _TRANSIENT_STATUSES and transient_left > 0
                                and not (cancel_event is not None and cancel_event.is_set())):
                            transient_left -= 1
                            attempt_no = _TRANSIENT_MAX_RETRIES - transient_left
                            delay = _TRANSIENT_BASE_DELAY_S * (2 ** (attempt_no - 1))
                            delay += random.uniform(0.0, _TRANSIENT_JITTER_S)
                            self.health.record_failure(provider.name, f"HTTP{status}")
                            self._record_attempt(provider, task, "transient_retry",
                                                 time.perf_counter() - t0, f"HTTP{status}", model)
                            _log(f"{provider.name}: HTTP {status} — bounded retry "
                                 f"{_TRANSIENT_MAX_RETRIES - transient_left}/{_TRANSIENT_MAX_RETRIES} "
                                 f"in {delay:.2f}s")
                            if remaining(delay) < delay:
                                raise LLMRecoveryError("wall_time_exhausted") from None
                            if _sleep_cancelled(delay, cancel_event):
                                raise LLMError(f"{provider.name}: cancelled during retry backoff") from None
                            continue
                        # Definitive rejection (auth/4xx/model-incompatible/
                        # policy) or transient retries exhausted: typed failure,
                        # NO retry classification, NO destination switch.
                        self.mark_dead(provider)
                        self.health.record_failure(provider.name, f"HTTP{status}")
                        self._record_attempt(provider, task, "rejected",
                                             time.perf_counter() - t0, f"HTTP{status}", model)
                        raise LLMError(
                            f"{provider.name} rejected the request (HTTP {status})"
                        ) from exc
                    except urllib.error.URLError as exc:
                        # URLError wraps both pre-connect and ambiguous I/O errors.
                        # Only a positively identified refusal or DNS failure can
                        # be retried against another provider without replay risk.
                        safe = isinstance(exc.reason, (ConnectionRefusedError, socket.gaierror))
                        self.mark_dead(provider)
                        self.health.record_failure(provider.name, type(exc).__name__)
                        self._record_attempt(provider, task, "unreachable" if safe else "ambiguous_failure",
                                             time.perf_counter() - t0, type(exc).__name__, model)
                        if not safe:
                            remaining(self.timeout)
                            raise LLMError(
                                f"{provider.name} request failed (ambiguous transport error)"
                            ) from exc
                        last_error = exc
                        unreachable = True
                        break
                    except (OSError, http.client.HTTPException) as exc:
                        # Ambiguous: the body may already have been processed. Never
                        # switch destination or replay (RF-12) — surface a typed failure.
                        self.mark_dead(provider)
                        self.health.record_failure(provider.name, type(exc).__name__)
                        self._record_attempt(provider, task, "ambiguous_failure",
                                             time.perf_counter() - t0, type(exc).__name__, model)
                        remaining(self.timeout)
                        raise LLMError(f"{provider.name} request failed ({type(exc).__name__})") from exc
                if unreachable:
                    continue  # next candidate provider (routing-policy failover)
                elapsed = time.perf_counter() - t0
                self.health.record_success(provider.name, elapsed, model_ok=True)
                self._record_attempt(provider, task, "ok", elapsed, model=model)

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

                if not text and reasoning:
                    raise LLMError(
                        f"{provider.name}/{model}: model spent its whole budget thinking "
                        f"({len(reasoning)} chars of reasoning, "
                        f"finish_reason={choice.get('finish_reason')}). "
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
            finally:
                if sem is not None:
                    sem.release()
        if self.llm_url and not self._explicit:
            raise LLMError(
                "Explicit LLM endpoint unreachable. Check the configured URL and its /models response."
            ) from last_error
        raise LLMError(
            "no LLM endpoint available. Check REELFORGE_LLM_URL or start a local server."
        ) from last_error

    # -- json ------------------------------------------------------------
    def json(
        self,
        messages: list[dict],
        *,
        validate=None,
        attempts: int = 3,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        schema: dict | None = None,
        deadline_s: float | None = None,
        cache=None,
        cache_key: str | None = None,
        cancel_event=None,
        task: str = "generate",
        attempt_provider: Provider | None = None,
    ):
        """Chat, then extract + validate JSON. On failure, tell the model why.

        Reasoning models (Qwen3, DeepSeek-R1) can burn the entire output budget
        on chain-of-thought and return no content at all. That is a budget
        problem, not a bad answer, so the budget is doubled and retried once
        before any of the JSON-repair machinery is involved — telling the user
        to "increase max_tokens" would make them edit code to use the app.

        RF-12 bounded recovery:
        * ``schema`` enables structured output ONLY when the selected provider
          declares ``capabilities["structured_output"]``; otherwise the robust
          extract_json path is used (never eval/exec of returned content).
        * ``deadline_s`` budgets retries, backoff and socket timeouts.
          Socket timeouts are idle timeouts, not hard deadlines for slow
          streaming responses. ``cancel_event`` aborts between attempts.
        * ``cache`` + ``cache_key`` (see :func:`stage_identity`) cache only
          VALIDATED complete results; corrupt cache files are regenerated.
        * Exhaustion raises :class:`LLMRecoveryError` with a typed reason:
          ``attempts_exhausted``, ``wall_time_exhausted``, ``budget_exhausted``
          or ``cancelled``. Definitive provider failures (auth, model
          incompatible, policy) propagate as-is and are never retried.
        """
        deadline = time.monotonic() + deadline_s if deadline_s else None
        budget_exhausted = False
        last_error = ""
        convo = list(messages)

        cache_path = None
        cached = None
        if cache is not None and cache_key:
            cache_path = Path(cache.root) / "llm" / f"{cache_key}.json"
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cached = None  # corrupt/partial: regenerate, never trust
                if cached is not None:
                    if validate is None:
                        return cached
                    try:
                        return validate(cached)
                    except Exception:
                        cached = None  # stale against a new validator: regenerate

        for i in range(attempts):
            if deadline is not None and time.monotonic() > deadline:
                raise LLMRecoveryError("wall_time_exhausted", last_error)
            if cancel_event is not None and cancel_event.is_set():
                raise LLMRecoveryError("cancelled", last_error)
            response_format = None
            if schema is not None and self._supports_structured():
                response_format = {"type": "json_schema", "json_schema": schema}
            try:
                res = self.chat(convo, temperature=temperature, max_tokens=max_tokens,
                                response_format=response_format, cancel_event=cancel_event,
                                task=task, attempt_provider=attempt_provider,
                                **({"deadline": deadline} if deadline is not None else {}))
            except LLMRecoveryError:
                raise
            except LLMError as exc:
                if "whole budget thinking" in str(exc) and max_tokens < _MAX_TOKEN_CEILING:
                    max_tokens = min(max_tokens * 2, _MAX_TOKEN_CEILING)
                    _log(f"model only reasoned (no content); retrying with max_tokens={max_tokens}")
                    continue
                if max_tokens >= _MAX_TOKEN_CEILING:
                    # Budget ceiling reached: this is a bounded-budget failure,
                    # not a malformed answer — typed and terminal.
                    budget_exhausted = True
                    last_error = str(exc)
                    break
                raise
            try:
                obj = extract_json(res.text)
            except ValueError as exc:
                last_error = str(exc)
                # A reply cut off by max_tokens is not a bad answer, it is an
                # unfinished one: retry with a bigger budget instead of asking
                # the model to "correct" JSON that was never malformed.
                if res.finish_reason == "length":
                    # A reply cut off by max_tokens is not a bad answer, it is an
                    # unfinished one: retry with a bigger budget instead of asking
                    # the model to "correct" JSON that was never malformed. At the
                    # ceiling the budget itself is the failure — typed and terminal.
                    if max_tokens < _MAX_TOKEN_CEILING:
                        max_tokens = min(max_tokens * 2, _MAX_TOKEN_CEILING)
                        _log(
                            "reply truncated at max_tokens; retrying with "
                            f"max_tokens={max_tokens}"
                        )
                        continue
                    budget_exhausted = True
                    break
            else:
                if validate is None:
                    if cache_path is not None:
                        try:
                            cache.write_atomic_text(cache_path, json.dumps(obj))
                        except OSError as exc:
                            _log(f"cache write failed ({type(exc).__name__}); continuing without")
                    return obj
                try:
                    result = validate(obj)
                except Exception as exc:  # schema violation / semantic invalidity
                    last_error = f"{type(exc).__name__}: {exc}"
                else:
                    if cache_path is not None:
                        try:
                            cache.write_atomic_text(cache_path, json.dumps(obj))
                        except OSError as exc:
                            _log(f"cache write failed ({type(exc).__name__}); continuing without")
                    return result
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
        reason = "budget_exhausted" if budget_exhausted else "attempts_exhausted"
        raise LLMRecoveryError(reason, last_error)

    def _supports_structured(self) -> bool:
        """True only when a configured provider declares schema support (RF-12).

        'Not established' is never 'supported': without an explicit
        ``capabilities['structured_output'] = true`` the robust extraction path
        is used instead of ``response_format``.
        """
        self._ensure_providers()
        return any(bool(p.capabilities.get("structured_output")) for p in self.providers)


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
        with _open_service(req, timeout=timeout) as resp:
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
    allow_cloud_fallback: bool | None = None,
) -> list[Provider]:
    """Resolve usable LLM endpoints, lazily and deterministically.

    1. explicit CLI/env overrides (no probing)
    2. cached probe result (work/discovery.json, TTL 1 h)
    3. concurrent local probe in fixed precedence order
    4. cloud API fallbacks — ONLY when explicitly authorized (RF-11):
       allow_cloud_fallback (config/env/parameter), never silently.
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
    if allow_cloud_fallback is None:
        allow_cloud_fallback = _config.FeatureSettings.from_env().llm_allow_cloud_fallback
    if allow_cloud_fallback:
        cloud = _cloud_providers()
        if cloud:
            return [Provider(**spec) for spec in cloud]
    raise LLMError(
        "no LLM endpoint resolved. Start llama.cpp (:8080), Ollama (:11434), vLLM (:8000) "
        "or LM Studio (:1234), set REELFORGE_LLM_URL, or export OPENAI_API_KEY / "
        "OPENROUTER_API_KEY together with REELFORGE_ALLOW_CLOUD_FALLBACK=1 "
        "(cloud fallback is explicit-only)."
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
