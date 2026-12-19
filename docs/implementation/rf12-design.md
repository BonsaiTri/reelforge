# RF-12 — Structured responses, bounded recovery and cache identity (design)

Spec: master spec §RF-12. Contract: structured JSON stays the renderer's
contract; provider replies are never trusted, never executed, never partially
accepted.

## 1. What exists today (verified, kept)

- `engine/llm.py` `json()`: bounded repair loop (attempts=3), `extract_json()`
  defensive extraction (fences/trailing prose tolerated), validator feedback
  convo (assistant reply ≤4000 chars + sanitized validator error), budget
  doubling on `finish_reason == "length"` and on "whole budget thinking"
  (reasoning-only replies), ceiling 32768.
- `engine/openai_stream.py` `parse_sse_stream(resp, max_bytes)`: strict SSE —
  invalid UTF-8 / invalid JSON frame / non-object frame / error frame / bad
  delta types all raise `StreamProtocolError`; stream ending before `[DONE]`
  or missing `finish_reason` raises; 8 MiB byte cap; partial streams are never
  returned as complete. Tests: `tests/unit/test_openai_stream.py`.
- RF-11: routing/failover on pre-body connection failures, breaker, sanitized
  attempt records (`llm_attempts` in job manifest, bounded 20).

## 2. What RF-12 adds

### 2.1 Typed bounded recovery (`LLMRecoveryError`)

`LLMRecoveryError(LLMError)` with `reason` ∈ {`attempts_exhausted`,
`wall_time_exhausted`, `budget_exhausted`, `cancelled`} and sanitized `detail`
(validator error class names only — never prompts/transcripts). `json()` gained:

- `schema=` — structured output ONLY when the selected provider declares
  `capabilities["structured_output"]` (`_supports_structured()`; "not
  established is never supported"). Otherwise the robust extraction path runs.
  The payload carries `response_format={"type": "json_schema", "json_schema":
  schema}` only in the declared case.
- `deadline_s=` — total wall-time cap for the whole recovery loop; checked
  between attempts → `wall_time_exhausted`.
- `cancel_event=` — checked between attempts and before each POST →
  `cancelled` (chat raises `LLMError("…: cancelled before request")` when set
  before any request).
- Budget escalation unchanged in spirit: doubling on truncation up to the
  32768 ceiling; at the ceiling a still-truncated reply is `budget_exhausted`
  (typed, terminal) instead of an untyped loop.
- Exhaustion now raises `LLMRecoveryError` (still an `LLMError`, so every
  existing `except LLMError` handler keeps working).

### 2.2 HTTP classification (the RF-11 bug this task fixes)

`urllib.error.HTTPError` subclasses `URLError`; the old code caught `URLError`
first, so an HTTP 4xx/5xx was treated as "unreachable" and failed over — a
definitive rejection (auth, model-incompatible, policy) silently moved to
another destination. `chat()` now catches `HTTPError` FIRST:

- transient statuses {408, 425, 429, 500, 502, 503, 504}: bounded SAME-provider
  retry — `_TRANSIENT_MAX_RETRIES=2`, exponential backoff from 0.5 s + up to
  0.25 s jitter, cancellation-aware sleep slices; attempt records classified
  `transient_retry`. Retries exhausted or any other status: definitive typed
  failure `LLMError("<name> rejected the request (HTTP <code>)")`, breaker
  marked, NO destination switch.
- `URLError` (pre-body connection failure): unchanged RF-11 failover to a
  compatible next provider (`unreachable` record).
- `OSError`/`http.client.HTTPException` mid-transmission: ambiguous — never
  replayed, never failed over, typed `request failed (<type>)` (RF-12 split:
  post-transmission ambiguity assumes the provider may have processed it).

### 2.3 Cache identity (validated-complete-only)

`stage_identity(*parts)` — sha256 digest over provider/model/prompt/schema/
context parts; the digest never contains the raw prompt or transcript
(prompts/transcripts stay private; only the hash is persisted).

`json(..., cache=<Cache>, cache_key=...)` reads/writes
`cache.root/"llm"/<key>.json` via `Cache.write_atomic_text`:

- a cache hit is re-validated when a validator is present (stale against a new
  validator → regenerate);
- corrupt/partial cache files are never trusted → regenerate;
- ONLY validated complete results are written; a failed validation leaves no
  cache file; cache write failure never breaks generation;
- no credentials and no partial streams are ever stored (only the final parsed
  object).

Caller wiring (director/pipeline stage caches keyed by `stage_identity`) is
deliberately out of scope for this task: the mechanism exists and is tested;
per-stage adoption follows the RF-13 provider integration where planning
prompts become stable.

## 3. Tests (`tests/unit/test_llm_recovery.py`, 20 tests)

valid JSON; fenced/trailing text; malformed JSON → `attempts_exhausted` with
exact POST count (no failover); schema mismatch propagates validator class in
`detail`; malicious returned content (shell/import/path traversal) rejected by
validator and never executed (no marker file); HTTP 401 definitive — no retry,
no failover; HTTP 429 bounded retry then success (exactly 2 POSTs); HTTP 503
budget bounded (1 + `_TRANSIENT_MAX_RETRIES` POSTs); ambiguous OSError — single
POST, no failover; URLError still fails over (RF-11 regression guard);
cancellation before request (0 POSTs) and in the recovery loop; wall-time
budget; token-budget exhaustion at ceiling; structured mode present only with
declared capability; cache roundtrip (second call = 0 POSTs); corrupt cache
regenerated; failed validation never cached; `stage_identity` deterministic and
private; cache write failure tolerated. Full suite after RF-12: **805 passed,
3 skipped**.

## 4. Not covered / known limits

- Mid-stream cancellation of an in-flight SSE read is bounded by the request
  timeout (urlopen), not instant; the scheduler lane permit and the between-
  attempt cancel checks are the cancellation surfaces this task owns.
- No provider in owner config declares `structured_output` yet, so structured
  mode is dormant until the owner declares it (correct per spec: capability
  must be established, not assumed).
- Director/pipeline do not yet pass `cache`/`cache_key` — mechanism tested,
  adoption deferred (see §2.3).