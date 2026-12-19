# RF-19 — Offline mode + prerequisites (P1)

Status: DONE (this task). Commit: see PROGRESS.md ledger row.
Spec section: "RF-19 — Offline/local-provider guarantees and prerequisite
provisioning".

## 1. What the spec requires → what was built

| Spec requirement | Implementation |
|---|---|
| Operating modes (strict offline / approved LAN / explicit external) | `reelforge/engine/network.py`: `NetworkMode` enum + `resolve_mode()` + `current_mode()`. Pin `REELFORGE_NETWORK_MODE` (aliases accepted, invalid value **raises** — never silently defaults); otherwise derived from configured endpoints + `allow_cloud_fallback` + asset-fetch flag. |
| Inventory runtime downloads | `doctor.preflight()["downloads"]`: ASR model (blocking), alignment model (warning), diarization model (warning), YOLO weights (warning), hyperframes npm (warning). Each entry: id, purpose, provision check, remediation text. |
| Verify dependencies provisioned in designated offline cache | `hf_model_provisioned(model_id, hf_cache)` scans `models--{id with / → --}/snapshots/`; cache root = `REELFORGE_HF_CACHE` or default (`config.default_hf_cache()`). |
| Fail preflight with exact remedy before expensive synthesis | `reelforge preflight` CLI (exit 0/1, `--json`); pipeline gates raise `PipelineError` with the remediation string before the expensive stage runs (transcription/alignment/ASR). |
| Network-denied integration tests + approved-LAN stubs | `tests/integration/test_offline_run.py`: socket-level deny guard (conftest) records every attempt; strict-offline end-to-end run with stub LLM/transcriber → valid MP4, zero non-loopback egress; approved-LAN loopback stub server works; external attempt refused AND recorded. |
| Record external/loopback behavior, provenance, mode | Job manifest now carries `network_mode` (`pipeline._state()`); doctor report carries `network_mode` + classified endpoints; egress attempts recorded in test guard; HF cache location recorded in preflight. |

## 2. Mode resolution (`engine/network.py`)

- `NetworkMode`: `STRICT_OFFLINE`, `APPROVED_LAN`, `EXTERNAL`.
- Pin: env `REELFORGE_NETWORK_MODE` (accepts `strict`, `strict-offline`, `offline`, `lan`, `approved-lan`, `external`, `off`). Invalid → `ValueError` (fail closed, not default).
- Derived (no pin): any endpoint classified EXTERNAL → `EXTERNAL`; else any LAN endpoint → `APPROVED_LAN`; else → `STRICT_OFFLINE`.
- Classification is **DNS-free by design**: a bare hostname can only be resolved by contacting a resolver, and that lookup is itself egress — hostnames fail open to EXTERNAL. Loopback = 127.0.0.0/8, ::1, localhost. LAN = RFC1918 + CGNAT 100.64.0.0/10. Everything else EXTERNAL.
- `gate_blocks(mode, provisioned)`: True when mode is not EXTERNAL and the dependency is not provisioned — the single predicate every gate uses.

## 3. Gates (fail closed, exact remedy, before the expensive stage)

| Site | Gate | Behavior |
|---|---|---|
| `engine/transcribe.py` (ASR) | `network.current_mode()` + `hf_model_provisioned(DEFAULT_ASR_MODEL)` | Outside external: model must be in the HF cache, else `PipelineError` naming the model + `provisioning_remediation()` (exact `hf download` command). No silent fallback. |
| `engine/alignment.py` | same, wav2vec2-base-960h | Same pattern. |
| `engine/diarization.py` | same, pyannote speaker-diarization-3.1 | Same pattern. |
| `engine/motion.py` (`_probe_prerequisites`) | mode + `_hyperframes_provisioned()` | Outside external: hyperframes must already be installed (global `hyperframes` on PATH or npm `_npx` cache scan). The `npx --yes hyperframes` fetch is external egress — refused with remediation. Provisioned → `(True, "hyperframes provisioned locally ...")`. |
| `engine/reframe.py` (YOLO) | mode + weights provisioned | Same pattern. |
| `doctor.py` | `check_llm`/`check_tts` probe only loopback in non-external modes; `preflight()` classifies all endpoints | Non-loopback endpoint probes are skipped (reported as blocked) outside external mode. |
| `engine/assets.py` | remote asset fetch | Requires `REELFORGE_ASSET_FETCH=1` **and** explicit `allow_remote=True` (pre-existing RF-18 gate, unchanged). |

TTS/LLM endpoints are classified, not blocked wholesale: approved-LAN mode lets
loopback/LAN stub endpoints work (spec: "approved-LAN paths work as
configured"); only genuinely external endpoints are refused outside external
mode.

## 4. Preflight CLI

`reelforge preflight [--json]` → `doctor.preflight()`:
```
mode: strict-offline (pinned)
downloads:
  [BLOCKING] asr-model  <id>  provisioned=no   remedy: hf download <id>
  [warning ] align-model ...
endpoints: llm=loopback tts=none
doctor: 0 blocking checks
ready: no  → exit 1
```
Exit 0 only when `ready` (no blocking items). Printed **before** any synthesis;
the pipeline gates enforce the same policy at run time, so a job cannot skip
the CLI and still fetch.

## 5. Tests (37 new)

- `tests/unit/test_network_mode.py` (16): classification matrix (loopback/LAN/external/hostnames-fail-open), resolve_mode matrix, bad pin raises, pin wins over settings, derived-from-settings, hf_model_provisioned cache scan, gate_blocks, remediation text names the tool + command, configured_endpoints (explicit args isolate secondary — RF-11 rule; env fallback).
- `tests/unit/test_offline_gates.py` (9): transcribe/alignment/diarize gates block when unprovisioned and pass when provisioned; motion gate (no-npx + provisioned paths); doctor preflight reports endpoint classes without touching the network (LLM.available stubbed).
- `tests/integration/test_offline_run.py` (12): socket-level deny guard; strict-offline short run end-to-end → valid output >10 KB, manifest `network_mode == "strict-offline"`, zero non-loopback egress attempts; approved-LAN loopback stub server answers, external socket attempt refused + recorded; preflight blocks before synthesis.
- `tests/unit/test_motion_composition.py` (+2): offline gate tests for the prerequisites probe.

Suite: 985 passed, 3 skipped (ruff clean).

## 6. Honest limitations (not faked)

- **Real model weights were not downloaded in CI** — the strict-offline
  end-to-end test uses a stub transcriber/LLM. The gates are proven against the
  real code paths (same provision check), but a full real-weights offline run
  requires the owner to provision the HF cache once while online. Recorded, not
  claimed.
- **Approved-LAN "works as configured"** is proven against a loopback stub
  OpenAI-compatible server, not a real LAN TTS/LLM box (no LAN server available
  in this environment).
- CDN/runtime asset replacement (spec: "replace CDN/runtime dependencies where
  appropriate") is bounded by the existing `REELFORGE_ASSET_FETCH` gate; HyperFrames
  renderer internals may still fetch CDN assets at render time — outside
  external mode the motion gate requires local provisioning, which is the
  enforceable boundary here.
- Diarization/YOLO provisioning checks are cache-scan based; they fail closed
  (block) rather than guess.

## 7. Decisions

- Pin raises on invalid value instead of defaulting: a typo'd mode must not
  silently downgrade to a more permissive mode.
- Hostname classification fails open to EXTERNAL (DNS-free): resolving a
  hostname is itself egress, so an unclassified host is treated as external.
- Mode recorded on every job manifest (`network_mode`) for provenance; additive
  schema field, old manifests still readable.
- Gates raise `PipelineError` (typed, manifest-recorded) rather than exiting —
  the job lifecycle stays intact and the reason is queryable.