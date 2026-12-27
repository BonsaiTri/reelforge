# ReelForge 0.2.2 interface snapshot — `5fd4b08`

Companion to [the compatibility audit](v2-audit.md). Generated from an isolated archive with Python 3.12.11, empty HOME and no ReelForge settings. These are **accepted inputs**, not proof each flag affects execution. References below are relative to `reelforge/` at that commit. No real configuration or media is embedded.

## CLI: 20 subcommands

From `cli.build_parser()` in declaration order; each command also accepts `-h/--help`, root accepts `--version`. Each subcommand’s module `--help` exited 0. `required` marks required input, `None` generally means unspecified. Defaults are parser values **before** dispatch. Slash-separated options on one row share a destination. `?` and `*` mean optional and zero-or-more; `toggle`/`switch` take no value. Includes hidden options.

### `run` → `commands.py:786` `cmd_run`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--mode` | short, longform | `'short'` |
| `-o/--output` | str | `None` |
| `--aspect` | source, 16:9, 9:16, 1:1, 4:5, 4:3 | `None` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--profile` | gaming, talking, generic, vertical-short | `'gaming'` |
| `--target` | float | `None` |
| `--retain` | float | `None` |
| `--note` | str | `''` |
| `--dry-run` | switch | `False` |
| `--preset/--style` | str | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--subtitle-engine` | ass, hyperframes | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |
| `--diarize/--no-diarize` | toggle | `None` |
| `--diarization-engine` | whisperx, pyannote, none | `None` |
| `--auto-reframe/--no-auto-reframe` | toggle | `None` |
| `--reframe-stride` | int | `None` |
| `--reframe-confidence` | float | `None` |
| `--reframe-model` | str | `None` |
| `--clean-audio/--no-clean-audio` | toggle | `None` |
| `--llm` | str | `None` |
| `--no-captions` | switch | `False` |
| `--crf` | int | `18` |
| `--encoder` | libx264, auto, h264_nvenc, h264_amf, h264_qsv, h264_videotoolbox, h264_vaapi | `None` |
| `--encoder-hw-fallback/--no-encoder-hw-fallback` | toggle | `None` |
| `--no-qa` | switch | `False` |
| `--vo-script` | str | `None` |
| `--vo-ref` | str | `None` |
| `--vo-mode` | duck, mix, replace | `'duck'` |
| `--tts-url` | str | `None` |

### `resume` → `commands.py:849` `cmd_resume`

| Input | Type / choices | Default |
|---|---|---|
| `job_dir` | str | `required` |
| `-o/--output` | str | `None` |

### `motion` → `commands.py:871` `cmd_motion`

| Input | Type / choices | Default |
|---|---|---|
| `prompt` | str | `required` |
| `-o/--output` | str | `None` |
| `--aspect` | 9:16, 16:9, 1:1, 4:5, 4:3 | `'9:16'` |
| `--target` | float | `30.0` |
| `--style` | ink, ember, teal, paper, violet | `None` |
| `--vo-ref` | str | `None` |
| `--tts-url` | str | `None` |
| `--llm-url` | str | `None` |
| `--dry-run` | switch | `False` |
| `--no-qa` | switch | `False` |

### `probe` → `commands.py:108` `cmd_probe`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--json` | switch | `False` |

### `transcribe` → `commands.py:133` `cmd_transcribe`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--json` | switch | `False` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |

### `caption` → `commands.py:180` `cmd_caption`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `-o/--out` | str | `None` |
| `--font` | str | `None` |
| `--size-ratio` | float | `None` |
| `--max-chars` | int | `None` |
| `--max-lines` | int | `None` |
| `--margin-v` | float | `None` |
| `--no-karaoke` | switch | `False` |
| `--uppercase` | switch | `None` |
| `--no-uppercase` | switch | `True` |
| `--no-burn` | switch | `False` |
| `--x264-preset` | str | `'medium'` |
| `--list-cues` | switch | `False` |
| `--preset/--style` | str | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--subtitle-engine` | ass, hyperframes | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |
| `--diarize/--no-diarize` | toggle | `None` |
| `--diarization-engine` | whisperx, pyannote, none | `None` |
| `--auto-reframe/--no-auto-reframe` | toggle | `None` |
| `--reframe-stride` | int | `None` |
| `--reframe-confidence` | float | `None` |
| `--reframe-model` | str | `None` |
| `--llm` | str | `None` |
| `--crf` | int | `18` |

### `edit` → `commands.py:471` `cmd_edit`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--profile` | gaming, talking, generic, vertical-short | `'gaming'` |
| `--candidates` | int | `24` |
| `--format (hidden)` | short, recap, longform | `'short'` |
| `--target` | float | `None` |
| `-o/--preview` | str | `None` |
| `--edl` | str | `None` |
| `--aspect` | source, 16:9, 9:16, 1:1, 4:5, 4:3 | `None` |
| `--note` | str | `''` |
| `--llm-concurrency` | int | `2` |
| `--trim-silence` | auto, on, off | `'auto'` |
| `--preset/--style` | str | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--subtitle-engine` | ass, hyperframes | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |
| `--diarize/--no-diarize` | toggle | `None` |
| `--diarization-engine` | whisperx, pyannote, none | `None` |
| `--auto-reframe/--no-auto-reframe` | toggle | `None` |
| `--reframe-stride` | int | `None` |
| `--reframe-confidence` | float | `None` |
| `--reframe-model` | str | `None` |
| `--clean-audio/--no-clean-audio` | toggle | `None` |
| `--llm` | str | `None` |
| `--no-captions` | switch | `False` |
| `--crf` | int | `18` |
| `--encoder` | libx264, auto, h264_nvenc, h264_amf, h264_qsv, h264_videotoolbox, h264_vaapi | `None` |
| `--encoder-hw-fallback/--no-encoder-hw-fallback` | toggle | `None` |

### `highlight` → `commands.py:471` `cmd_edit`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--profile` | gaming, talking, generic, vertical-short | `'gaming'` |
| `--candidates` | int | `24` |
| `--format (hidden)` | short, recap, longform | `'short'` |
| `--target` | float | `None` |
| `-o/--preview` | str | `None` |
| `--edl` | str | `None` |
| `--aspect` | source, 16:9, 9:16, 1:1, 4:5, 4:3 | `None` |
| `--note` | str | `''` |
| `--llm-concurrency` | int | `2` |
| `--trim-silence` | auto, on, off | `'auto'` |
| `--preset/--style` | str | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--subtitle-engine` | ass, hyperframes | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |
| `--diarize/--no-diarize` | toggle | `None` |
| `--diarization-engine` | whisperx, pyannote, none | `None` |
| `--auto-reframe/--no-auto-reframe` | toggle | `None` |
| `--reframe-stride` | int | `None` |
| `--reframe-confidence` | float | `None` |
| `--reframe-model` | str | `None` |
| `--clean-audio/--no-clean-audio` | toggle | `None` |
| `--llm` | str | `None` |
| `--no-captions` | switch | `False` |
| `--crf` | int | `18` |
| `--encoder` | libx264, auto, h264_nvenc, h264_amf, h264_qsv, h264_videotoolbox, h264_vaapi | `None` |
| `--encoder-hw-fallback/--no-encoder-hw-fallback` | toggle | `None` |

### `render` → `commands.py:577` `cmd_render`

| Input | Type / choices | Default |
|---|---|---|
| `edl` | str | `required` |
| `-o/--out` | str | `required` |
| `--source` | str | `None` |
| `--aspect` | source, 16:9, 9:16, 1:1, 4:5, 4:3 | `None` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--no-loudnorm` | switch | `False` |
| `--preset/--style` | str | `None` |
| `--asr-quality` | high, balanced, fast | `None` |
| `--asr-backend` | auto, voxtral, faster-whisper, whisperx | `None` |
| `--subtitle-engine` | ass, hyperframes | `None` |
| `--alignment` | auto, fine, coarse | `'auto'` |
| `--diarize/--no-diarize` | toggle | `None` |
| `--diarization-engine` | whisperx, pyannote, none | `None` |
| `--auto-reframe/--no-auto-reframe` | toggle | `None` |
| `--reframe-stride` | int | `None` |
| `--reframe-confidence` | float | `None` |
| `--reframe-model` | str | `None` |
| `--clean-audio/--no-clean-audio` | toggle | `None` |
| `--llm` | str | `None` |
| `--no-captions` | switch | `False` |
| `--crf` | int | `18` |
| `--encoder` | libx264, auto, h264_nvenc, h264_amf, h264_qsv, h264_videotoolbox, h264_vaapi | `None` |
| `--encoder-hw-fallback/--no-encoder-hw-fallback` | toggle | `None` |
| `--no-qa` | switch | `False` |
| `--vo-script` | str | `None` |
| `--vo-ref` | str | `None` |
| `--vo-mode` | duck, mix, replace | `'duck'` |
| `--tts-url` | str | `None` |

### `candidates` → `commands.py:713` `cmd_candidates`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--model` | str | `'mistralai/Voxtral-Mini-4B-Realtime-2602'` |
| `--lang` | str | `None` |
| `--profile` | gaming, talking, generic, vertical-short | `'gaming'` |
| `--candidates` | int | `24` |

### `cache` → `commands.py:724` `cmd_cache`

| Input | Type / choices | Default |
|---|---|---|
| `--dry-run` | switch | `False` |

### `bench` → `commands.py:747` `cmd_bench`

| Input | Type / choices | Default |
|---|---|---|
| `--workloads` | str | `''` |
| `--samples` | int | `None` |
| `--out` | str | `'bench-results'` |
| `--label` | str | `None` |
| `--live` | switch | `False` |

### `qa` → `commands.py:914` `cmd_qa`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--edl` | str | `None` |
| `--target-lufs` | float | `-14.0` |
| `--tol-lufs` | float | `0.7` |
| `--samples` | int | `None` |
| `--accent` | str | `None` |
| `--no-purity` | switch | `False` |
| `--report` | str | `None` |
| `--quiet` | switch | `False` |

### `review` → `commands.py:946` `cmd_review`

| Input | Type / choices | Default |
|---|---|---|
| `file` | str | `required` |
| `--edl` | str | `None` |
| `--report` | str | `None` |
| `--llm-url` | str | `None` |
| `--no-qa` | switch | `False` |

### `doctor` → `commands.py:1021` `cmd_doctor`

| Input | Type / choices | Default |
|---|---|---|
| `--json` | switch | `False` |

### `preflight` → `commands.py:1039` `cmd_preflight`

| Input | Type / choices | Default |
|---|---|---|
| `--json` | switch | `False` |

### `config` → `commands.py:1096` `cmd_config`

| Input | Type / choices | Default |
|---|---|---|
| `action` | show, set, unset | `required` |
| `key?` | str | `None` |
| `value?` | str | `None` |

### `tts-voices` → `commands.py:1249` `cmd_tts_voices`

| Input | Type / choices | Default |
|---|---|---|
| `--tts-url` | str | `None` |

### `serve` → `commands.py:1000` `cmd_serve`

| Input | Type / choices | Default |
|---|---|---|
| `--host` | str | `'127.0.0.1'` |
| `--port` | int | `8000` |
| `--work` | str | `None` |

### `assets` → `commands.py:1058` `cmd_assets`

| Input | Type / choices | Default |
|---|---|---|
| `action?` | list, search, path | `'list'` |
| `query*` | str | `None` |
| `--kind` | audio, video, image | `None` |
| `--limit` | int | `20` |

## HTTP: 34 registrations

From `web.server.create_app(...).routes`, not just OpenAPI. Methods sorted within each registration. Locations are decorator starts, so stacked decorators share a line. Fields are framework parameter names in signature order (path, query, body/form/file); `!` marks required. Request-object reads such as headers and voice multipart fields need the [audit](v2-audit.md). Responses and middleware are not inferred from these declarations.

| Method | Path | Handler | Fields |
|---|---|---|---|
| GET, HEAD | `/openapi.json` | FastAPI default | — |
| GET, HEAD | `/docs` | FastAPI default | — |
| GET, HEAD | `/docs/oauth2-redirect` | FastAPI default | — |
| GET, HEAD | `/redoc` | FastAPI default | — |
| GET | `/dashboard.js` | `web/server.py:757` `dashboard_js` | — |
| GET | `/health` | `web/server.py:762` `health` | — |
| GET | `/api/options` | `web/server.py:767` `options` | — |
| GET | `/api/doctor` | `web/server.py:808` `doctor` | — |
| GET | `/` | `web/server.py:820` `index` | — |
| GET | `/studio` | `web/server.py:820` `index` | — |
| POST | `/run` | `web/server.py:834` `run` | `file!`, `mode`, `preset`, `profile`, `target`, `retain`, `aspect`, `note`, `model`, `language`, `no_captions`, `crf`, `dry_run`, `subtitle_engine`, `asr_backend`, `asr_quality`, `auto_reframe`, `clean_audio`, `diarize`, `vo_script`, `vo_ref`, `vo_mode`, `llm_url`, `tts_url` |
| POST | `/motion` | `web/server.py:991` `create_motion` | `prompt`, `aspect`, `target`, `style`, `theme`, `dry_run`, `vo_ref`, `tts_url`, `llm_url`, `script_text`, `voice_backend`, `ref_text`, `instructions` |
| GET | `/jobs` | `web/server.py:1128` `list_jobs` | — |
| GET | `/jobs/{job_id}` | `web/server.py:1134` `get_job` | `job_id!` |
| POST | `/jobs/{job_id}/cancel` | `web/server.py:1141` `cancel_job` | `job_id!` |
| POST | `/jobs/{job_id}/resume` | `web/server.py:1155` `resume_job_endpoint` | `job_id!` |
| GET | `/edl/{job_id}` | `web/server.py:1190` `get_edl` | `job_id!` |
| GET | `/preview/{job_id}` | `web/server.py:1199` `get_preview` | `job_id!` |
| GET | `/studio/api` | `web/studio.py:265` `dashboard` | — |
| GET | `/studio/api/library` | `web/studio.py:282` `library` | `q`, `kind` |
| POST | `/studio/api/library` | `web/studio.py:291` `configure` | `sources!` |
| GET | `/studio/api/library/{asset_id}` | `web/studio.py:299` `audition` | `asset_id!` |
| POST | `/studio/api/probe` | `web/studio.py:315` `probe` | — |
| GET | `/api/setup` | `web/studio.py:332` `setup` | — |
| POST | `/studio/api/voice` | `web/studio.py:338` `voice` | — |
| GET | `/studio/api/p/{name}` | `web/studio.py:359` `project` | `name!` |
| POST | `/studio/api/p/{name}` | `web/studio.py:377` `submit` | `name!`, `job!` |
| GET | `/jobs/{key}/artifact` | `web/studio.py:384` `artifact` | `key!` |
| GET | `/studio/api/p/{name}/{file}` | `web/studio.py:395` `asset` | `name!`, `file!` |
| GET | `/api/session` | `web/queue_api.py:48` `session` | — |
| DELETE | `/jobs/{key}` | `web/queue_api.py:83` `delete` | `key!` |
| POST | `/jobs/delete` | `web/queue_api.py:90` `bulk` | `body!` |
| GET | `/api/system` | `web/lifecycle.py:42` `system` | — |
| POST | `/api/system/shutdown` | `web/lifecycle.py:73` `stop` | `body!` |

## Feature settings: `config.py:369–476`

From `FeatureSettings.from_env()` and the AST of its constructor call. Each row is a settings key, not necessarily writable via `config set`. Empty strings and unset sources fall through; see the audit for boolean/legacy aliases, separate provider files and platform paths. `llm_allow_cloud_fallback` uses `llm.json` rather than `settings.json`. `None` scheduler values defer to the engine.

| Field | Environment | Resolved clean default |
|---|---|---|
| `asr_backend` | `REELFORGE_ASR_BACKEND` | `'auto'` |
| `asr_quality` | `REELFORGE_ASR_QUALITY` | `'balanced'` |
| `subtitle_engine` | `REELFORGE_SUBTITLE_ENGINE` | `'ass'` |
| `alignment_precision` | `REELFORGE_ALIGNMENT_PRECISION` | `'auto'` |
| `clean_audio` | `REELFORGE_AUDIO_CLEAN` | `False` |
| `diarize` | `REELFORGE_DIARIZATION`, `REELFORGE_DIARIZATION_ENABLED` | `False` |
| `diarization_engine` | `REELFORGE_DIARIZATION_ENGINE` | `'whisperx'` |
| `auto_reframe` | `REELFORGE_AUTO_REFRAME` | `False` |
| `hyperframes_cli` | `HYPERFRAMES_CLI_PATH` | `'npx hyperframes'` |
| `reframe_stride` | — | `15` |
| `reframe_confidence` | — | `0.25` |
| `reframe_model` | `REELFORGE_REFRAME_MODEL` | `None` |
| `llm_url` | `REELFORGE_LLM_URL` | `None` |
| `llm_secondary_url` | `REELFORGE_LLM_SECONDARY_URL` | `None` |
| `llm_stream` | `REELFORGE_LLM_STREAM` | `False` |
| `llm_routing_mode` | `REELFORGE_LLM_ROUTING_MODE` | `'primary_only'` |
| `llm_allow_cloud_fallback` | `REELFORGE_ALLOW_CLOUD_FALLBACK` | `False` |
| `llm_generation_failover` | `REELFORGE_LLM_GENERATION_FAILOVER` | `'off'` |
| `encoder_mode` | `REELFORGE_ENCODER_MODE` | `'software'` |
| `encoder_hw_fallback` | `REELFORGE_ENCODER_HW_FALLBACK` | `False` |
| `sched_cpu` | `REELFORGE_SCHED_CPU` | `None` |
| `sched_asr` | `REELFORGE_SCHED_ASR` | `None` |
| `sched_align` | `REELFORGE_SCHED_ALIGN` | `None` |
| `sched_llm` | `REELFORGE_SCHED_LLM` | `None` |
| `sched_tts` | `REELFORGE_SCHED_TTS` | `None` |
| `sched_render` | `REELFORGE_SCHED_RENDER` | `None` |
| `sched_encoder` | `REELFORGE_SCHED_ENCODER` | `None` |
| `sched_io` | `REELFORGE_SCHED_IO` | `None` |
| `sched_queue_limit` | `REELFORGE_SCHED_QUEUE_LIMIT` | `16` |
| `sched_memory_ceiling_mb` | `REELFORGE_SCHED_MEMORY_CEILING_MB` | `0` |
| `cache_max_bytes` | `REELFORGE_CACHE_MAX_BYTES` | `None` |
| `cache_free_floor_bytes` | `REELFORGE_CACHE_FREE_FLOOR_BYTES` | `None` |
| `cache_retention_days` | `REELFORGE_CACHE_RETENTION_DAYS` | `None` |
| `editorial_review` | `REELFORGE_EDITORIAL_REVIEW` | `True` |
| `repair_enabled` | `REELFORGE_REPAIR` | `False` |
| `repair_attempts` | `REELFORGE_REPAIR_ATTEMPTS` | `1` |
| `repair_budget_s` | `REELFORGE_REPAIR_BUDGET_S` | `300.0` |
