# RF-11 — Provider configuration, capability discovery and routing (design)

Spec: master spec §RF-11. Owner's two local providers (primary LLM, secondary
LLM) and the remote Ming host live in the OWNER'S config, never in code. The
Windows-local Ming sidecar stays a separate provider type (RF-14).

## 1. What exists today (verified, kept)

- `engine/llm.py`: `Provider(name, base_url, api_key, model, timeout)`;
  `LLM(providers=..., llm_url=..., llm_secondary_url=..., stream=..., discover=...)`;
  lazy `_ensure_providers()`; `available()` probes `GET /models` with liveness
  memory (`_alive`/`_dead`); `mark_dead()`; `chat()` picks first available;
  `json()` bounded repair loop (attempts, max_tokens doubling on truncation).
- Explicit override isolation already holds: when `llm_url` is set explicitly,
  `llm_secondary_url` is suppressed at every call site (`pipeline.py:909,1132,1488`
  pass secondary only `if not llm_url`), and `discover=False` paths never probe.
- `config.py`: `LlmSettings` (per-name override dict from `~/.config/reelforge/llm.json`),
  `llm_env_override()` ($REELFORGE_LLM_URL + $REELFORGE_LLM_KEY/$REELFORGE_LLM_MODEL),
  `DEFAULT_LLM_PROVIDERS`/`DISCOVERY_ENDPOINTS` (loopback built-ins), `CLOUD_PROVIDERS`
  (OPENAI_API_KEY / OPENROUTER_API_KEY, consulted only when nothing local answers).
- Discovery cache `work/discovery.json` (TTL 1 h), sanitized `_endpoint_origin()`
  for logging, `jobs.py` sanitizes `llm_secondary_url` into the manifest.
- Scheduler llm lane (RF-09) bounds global LLM concurrency.

## 2. Design

### 2.1 Provider model (extend, no parallel clients)

`Provider` gains optional fields (all defaulted → backward compatible):
- `roles: tuple[str, ...]` — subset of `plan|generate|review|repair|overflow|tts`;
  default `(plan, generate, review, repair, overflow)` for built-ins.
- `max_concurrency: int | None` — per-provider permit count (default None =
  unbounded within the global llm lane).
- `capabilities: dict` — established feature flags (`streaming`, `schema`,
  `context_budget`); empty = not established ("not established is not supported").

`llm.json` gains an optional `providers` list (id/base_url/model/roles/
max_concurrency/timeout/api_key_ref) and routing keys `routing_mode`,
`allow_cloud_fallback`, `generation_failover`. Legacy per-name override dicts
keep working (normalized mapping in `config.provider_specs()`).

### 2.2 Health and capability state (separated)

`ProviderHealth` per provider, bounded in-memory registry with TTL:
- reachability (HTTP answered), discovery (`/models` returned usable IDs),
  model availability (selected model ID present in the list), capabilities
  (streaming/schema/context — established only from real observed calls, never
  probed with user content).
- Circuit breaker per provider: `closed → open` after `failure_threshold`
  (default 3) consecutive connection-level failures; `open → half-open` after
  `cooldown_s` (default 60) allowing ONE probe; success closes, failure re-opens.
  Half-open probe is serialized (single-flight) — no thundering herd.
- Health probes never carry user input; credentials only sent to the same host
  they belong to.

### 2.3 Routing

`route(task)` returns deterministic candidate order:
1. role eligibility (task → provider roles),
2. configured precedence (explicit/env > file order),
3. breaker not open (or half-open slot available),
4. per-provider capacity permit (`max_concurrency`) + global llm lane.

`routing_mode`: `primary_only` (default, legacy behaviour) or
`primary_with_compatible_secondary` (secondary eligible only for its roles and
only when explicitly configured). `generation_failover: opt_in` — no automatic
mid-generation destination switch; connection-level retry under policy only
(detailed in RF-12).

### 2.4 Privacy

- Local-only remains the default. Cloud fallback requires explicit
  `allow_cloud_fallback: true` (or env `REELFORGE_ALLOW_CLOUD_FALLBACK=1`);
  without it, cloud keys are never consulted. Documented behaviour change vs
  the old automatic-when-local-dead fallback.
- Manifests/doctor log sanitized provider id + origin + attempt outcome/timing;
  never path/query/credentials/prompt content. Legacy redaction kept.

## 3. Tests (spec list)

single configured URL; discovered local provider; explicit override isolation;
both healthy; primary unavailable at discovery; invalid/empty models; both
down; capability mismatch; capacity full; breaker opens/half-opens/recovers;
keys never crossed across hosts; secrets/URLs sanitized in records; no implicit
cloud request. Health probes verified to send no user content.

## 4. Acceptance mapping

- old pathways compatible (explicit URL, legacy llm.json, env override);
- approved tasks use eligible providers (role routing);
- failure observable and bounded (breaker + attempt records);
- live endpoints tested only when reachable and configured (doctor/RF-11 live
  probe gated by config presence; no unsolicited network contact in tests).