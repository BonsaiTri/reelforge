# RF-18 — Security & privacy audit (P0)

Status: DONE (2026-12-19). Audit performed against the actual code (server,
desktop, logging, cache, job manifests), not against documentation. Every
finding below cites the code that produced it.

## 1. Web API surface — verified enforcement + two hardening fixes

### 1.1 Loopback-only enforcement (verified, was already correct)

- `reelforge/web/server.py:186` — `LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"}`; `is_loopback()` at `:223` is literal-only (no DNS resolution), so a hostname that *resolves* to loopback is still refused.
- `reelforge/desktop.py:394` — the desktop app refuses non-loopback binds before ever starting the server; uvicorn binds `127.0.0.1` by default.
- Consequence for the spec's "explicitly approved LAN service mode": **no LAN mode exists or is offered**. The API serves loopback only; there is no flag that exposes it to the network. Documented in the README (new "Where your data lives" section) rather than implemented, because inventing an authenticated LAN mode would be a new product surface, not an audit remediation.

### 1.2 DNS-rebinding / cross-origin guard (NEW fix)

Gap: the job API had no Host or Origin checks. A malicious page could POST
cross-origin (CSRF) or, via DNS rebinding, reach the loopback API from a
non-loopback origin.

Fix — `_guard_browser_abuse(request, call_next)` middleware in
`create_app` (registered right after `_reject_oversize`):

1. `Host` header must parse (`urlsplit(f"//{host}").hostname`) and be
   loopback, else `403 "refusing request with Host …: the job API serves
   loopback only"`. Literal `"testserver"` is exempt (Starlette TestClient
   convention; `Host` is a forbidden header name in browsers, so a web page
   cannot forge it — the exemption cannot be abused from a browser).
2. `POST/PUT/PATCH/DELETE` with a present `Origin` must equal
   `str(request.base_url).rstrip("/")`, else `403 "cross-origin request
   refused: Origin …"`. Headerless CLI/desktop requests pass (no Origin).

Design note: `Origin` check alone is insufficient against DNS rebinding (the
rebound page is same-origin as the resolved target), hence the Host check too.
Middleware returns `JSONResponse` directly — raising `HTTPException` inside
user middleware would bypass Starlette's `ExceptionMiddleware` and surface as
a 500.

Tests: `tests/test_web.py` — 5 new tests (foreign Host 403; loopback Hosts
accepted incl. port and IPv6; cross-origin POST 403; same-origin POST passes
and completes a job; headerless CLI request unaffected).

### 1.3 Preview-artifact integrity (NEW fix)

Gap: `_adopt_from_manifest` in `reelforge/web/server.py` adopted the manifest
`output` path into the job registry without containment — a doctored manifest
could point the preview endpoint at any readable file on disk.

Fix: adoption now requires `job.work_dir.resolve() in out_path.resolve().parents`
(`OSError` → not contained); non-contained paths are dropped (`out_path=None`)
so the preview 404s. Everything else about the manifest is still adopted (the
QA disposition is read-only metadata and stays useful).

Test: `tests/test_web_resume.py::test_manifest_output_outside_work_dir_is_not_adopted` —
manifest with `output` pointing outside the job dir: QA disposition adopted,
preview 404.

### 1.4 Already-verified controls (no change needed)

- Path traversal on uploads/filenames: covered by RF-16-era work —
  `tests/test_web.py::test_traversal_filename_stays_inside_work_root`.
- Payload limits: `413` oversize rejection (`tests/test_web.py:129`, `:361`).
- Upload size cap (`max_upload_mb`) and worker cap (`max_workers`) are
  factory parameters with defaults.

## 2. Credential logging (NEW fix)

Gap: provider API keys could reach log sinks verbatim — an upstream error body
or a provider URL with an embedded key would be persisted to
`user_data_dir()/logs/desktop.log` and echoed to console.

Fix — `reelforge/logging.py`:

- `_redact(msg)` applied in `_emit`, so console, file, and
  `on_progress` listener sinks all see redacted text.
- Patterns: `Bearer <token>` → `Bearer [redacted]`; prefixed keys
  (`sk-…`, `ghp_/gho_/ghu_/ghs_/ghr_…`, `github_pat_…`, `AIza…`, `xox?…`) →
  `[redacted]`; `api_key=`/`access_token=`/`auth_token=`/`secret_key=`/
  `password=` style assignments keep the name, mask the value
  (`api_key=[redacted]`).

Tests: `tests/unit/test_logging_redaction.py` — 6 tests (bearer, prefixed
keys, kv form, non-secret messages untouched, `_emit` reaches file+console,
redaction reaches progress listeners).

Note: `reelforge config show` already redacted `llm_url`/`llm_secondary_url`
(`tests/unit/test_llm_url_settings.py:23`) — unchanged.

## 3. RF-16 ledger item closed — stale artifacts

RF-16 recorded: "Stale-artifact detection beyond existence/size: full
mtime-vs-manifest comparison deferred to the RF-18 audit."

Closed with reason: not needed. Exposure is already bounded by three
mechanisms — (a) job isolation (fresh job dir per run, RF-06), (b) preview
serves registry-set paths only (RF-16), (c) manifest adoption is now
contained (§1.3). A same-job artifact cannot go stale between creation and
preview because nothing else writes into a job dir. An mtime/hash comparison
would add cost without a reachable failure mode. Recorded in the PROGRESS
ledger.

## 4. Supply-chain audit of locked dependencies

Method: `scripts/audit_lock.py` (new, permanent) — parses every
`name==version` pin from `uv export --all-extras --all-groups --format
requirements-txt` and queries the OSV API (`https://api.osv.dev/v1/query`,
PyPI ecosystem) concurrently. Exit 0 = clean, 1 = vulnerabilities found,
2 = query failure.

Why not pip-audit: `uvx pip-audit --lock uv.lock` reports "no lockfiles
found in uv.lock" (this pip-audit does not parse uv.lock), and `-r` mode
shells out to pip, which fails metadata generation for the sdist-only
`deepfilterlib` on Windows. The OSV API is the same source pip-audit uses,
and it audits the **full** lock including optional extras a plain
`uv sync` never installs.

Initial result: **116 vulnerabilities in 4 packages** (of ~230 pinned).

Remediated:

| Package | Was | Now | Notes |
|---|---|---|---|
| semver | 3.1.0 (GHSA-3qgw-g8j9-rcg4, ReDoS, HIGH) | 3.2.1/3.2.2 | fixed in 3.1.3; pure-Python, no interpreter risk |
| filelock (py≥3.11 pin) | 4.2.5 | 4.7.0 | via `uv lock --upgrade-package filelock` |

Residual (documented, with exact reasons):

| Package | Pin | Advisories | Why not remediated here |
|---|---|---|---|
| torch | 2.8.0 | 9 (incl. GHSA-63cw-57p8-fm3p RCE via untrusted checkpoint, HIGH; fixed in torch 2.10.0) | Pinned by **our own** `[tool.uv]` override (pyproject.toml:89–95) to keep the whisperx 3.3.1/ctranslate2 stack resolvable on Python 3.13. Bumping the pinned trio (torch/torchaudio/torchvision) re-resolves the entire optional ASR/diarization stack — its own verification cycle + an owner decision on the support matrix. Exposure is bounded: torch ships only in the optional `asr`/`align`/`reframe` extras — absent from CI, from the web/dev environment, and from the desktop installer (desktop = web + CPU-only whisper, no torch). The RCE vector is loading an untrusted checkpoint file, which requires the user to have installed those extras and fetched a model. |
| filelock | 4.1.0 (py<3.11 pin) | 44 GHSA | No fixed release exists for the Python 3.10 line (filelock ≥4.2 requires py≥3.11). Unreachable on CI (Python 3.12), on the dev machine (3.13.14), and in shipped installers (PyInstaller bundles the build machine's interpreter, currently 3.13). Resolution = owner decision to drop 3.10 support. |
| pillow | 12.3.0 (py<3.11 pin) | ~62 (incl. PYSEC-2026-4326…4343/4363) | Same as filelock: the fix shipped only in pillow 13.0.0, which requires py≥3.11 (verified via PyPI `requires_python`). Same interpreter-line reasoning. |

Final audit state: **115 vulnerabilities, 0 query failures** — exactly the
three documented residuals above. `requirements-audit.txt` is regenerated
with `scripts/audit_lock.py`'s companion export command; the file is a
generated artifact (gitignored).

## 5. Data locations & offline/LAN statement (README)

Added "Where your data lives" to the README: inputs are never moved; jobs and
cache live under the work root (`REELFORGE_WORK`, else `CWD/work` for the CLI,
`<user data>/work` for the frozen desktop app); HF model weights in
`REELFORGE_HF_CACHE` or `~/.cache/huggingface/hub`; desktop logs in
`<user data>/logs/desktop.log`; cache retention defaults 8 GiB / 2 GiB free
floor / 30 days (`REELFORGE_CACHE_MAX_BYTES`, `REELFORGE_CACHE_FREE_FLOOR_BYTES`,
`REELFORGE_CACHE_RETENTION_DAYS`). The API serves loopback only — there is no
LAN mode; cloud LLM/TTS calls happen only when a remote provider is explicitly
configured.

## 6. Test evidence

- New tests: 5 (web Host/Origin) + 1 (manifest containment) + 6 (log
  redaction) = 12.
- Full suite: **946 passed, 3 skipped** (91 s), lean environment matching CI
  (`uv sync --extra web --extra dev`). Note: a bare `uv sync` drops the
  optional `web`/`dev` extras — the venv must be synced with both extras (as
  CI does at `.github/workflows/ci.yml:47`).