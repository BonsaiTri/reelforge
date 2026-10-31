# ReelForge — local-first "raw video in, finished edit out"

Input: one video file. Output: a finished edited video + an editable JSON plan
(EDL) + a fast captioned preview.

Everything runs locally. Speech recognition is **Voxtral** (Mistral) through
Transformers; planning uses any OpenAI-compatible LLM endpoint. The pipeline
and tests run on Windows, macOS (Apple Silicon and Intel), and Linux.

---

## 1. The one architectural rule

**The LLM never touches pixels. It emits a validated JSON timeline (an EDL).**

Every creative decision (which clips, in what order, what text) becomes data.
A deterministic renderer turns that data into frames. This gives you:

- re-render without re-running any model (seconds vs minutes)
- human review/edit of the plan *before* the expensive render
- swappable renderers (ffmpeg today, Resolve tomorrow)
- no hallucinated ffmpeg filter strings that fail at minute 9

---

## 2. Pipeline as built (DAG of cached stages)

Short-form:

```
probe → transcribe (Voxtral) → proxy → scenes → signals
      → candidates (local scoring) → director (LLM) → EDL
      → captions (.ass) → preview (640px) → final render
```

Long-form:

```
probe → proxy → scenes → signals → transcribe (Voxtral)
      → outline (LLM sections) → trim (silence/filler) → director (LLM)
      → chapter titles (LLM) → EDL → captions → preview → final render
```

Each stage writes into a content-addressed cache under
`work/jobs/job-NNN/` keyed by (source fingerprint, stage config, model
version). Completed stages are never re-run; interrupted runs resume from the
earliest incomplete stage. The `render` command consumes only an EDL — no ASR,
no LLM.

---

## 3. Stage → tool (as built vs roadmap)

| Stage | Tool | Status |
|---|---|---|
| Decode / probe | ffmpeg / ffprobe (libass build) | built |
| Proxy / normalize | ffmpeg `-vf fps,scale` (360p/10fps CFR) | built |
| ASR | **Voxtral-Mini-4B-Realtime** via Transformers (local) or vLLM endpoint | built |
| Word timestamps | model output timestamps; never token-index arithmetic | built |
| Scene cuts | **PySceneDetect** (content-aware) | built |
| "Interesting" signals | 10 Hz off proxy: RMS, spectral flux, HF ratio, motion, brightness (numpy) | built |
| Clip ranking | weighted z-scores per profile (gaming/talking/generic) + greedy NMS | built |
| Director / EDL | OpenAI-compatible LLM + schema validation with error feedback (≤4 attempts) | built |
| Subtitles | libass via ffmpeg `.ass`, pixel-measured word layout | built |
| Audio finish | ffmpeg `loudnorm` (-14 LUFS, TP -1.5, LRA 11) | built |
| Longform trims | silence + filler-word spans cut from the EDL | built |
| Forced alignment (≤30 ms) | wav2vec2-base CTC + dependency-free Viterbi over the 16 kHz WAV | built (Phase C) |
| Denoise | DeepFilterNet over the normalized WAV (`--clean-audio`) | built (Phase H2) |
| Diarization | WhisperX / pyannote turns → `Word.provenance` speaker tags | built (Phase H1) |
| Kinetic captions | HyperFrames: one transparent WebM per segment, composited in the render pass | built (Phase G) |
| Auto-reframe | ultralytics YOLO every 15th frame at 540p → per-clip crop expression | built (Phase I) |
| Asset library | tag/filename index over `REELFORGE_ASSET_DIR`, opt-in yt-dlp | built (Phase J) |
| VAD, CLIP embeds, face tracking, TTS, `.otio` export, review UI | see roadmap (PLAN.md) | **roadmap, not shipped** |

---

## 4. The EDL contract (`*.edl.json`)

The implemented schema (frozen — tooling and tests depend on it):

```jsonc
{
  "source":  { "path": "in.mp4", "duration": 312.4, "fps": 30, "width": 1920, "height": 1080 },
  "output":  { "aspect": "9:16", "width": 1080, "height": 1920 },
  "mode":    "short" | "longform",          // omitted for legacy short files
  "hook":    "…", "title": "…", "rationale": "…",
  "clips":   [ { "start": 12.32, "end": 19.90, "score": 0.87, "text": "…", "why": "…" } ],
  "sections":[ { "at": 0.0, "duration": 41.2, "title": "…" } ]   // longform only
}
```

Rules enforced by `reelforge/edl.py`: clips sorted and non-overlapping, within
source bounds, per-clip and total-duration limits per output format, numeric
fields validated, JSON round-trips. Longform adds ordered sections covering the
timeline.

---

## 5. Where this actually breaks (mitigate up front)

1. **LLM timelines are plausibly wrong.** → schema validation + a 640px proof
   render a human approves before the full-quality pass. Two-step render is
   non-negotiable.
2. **Caption drift.** Segment-level timestamps are not enough; captions are
   built from word-level ASR timestamps.
3. **ASR timestamps can be fake.** Timestamps must carry provenance
   (`measured` / `estimated` / `distributed`); no derived value may masquerade
   as measured.
4. **Cache corruption after interruption.** Every stage completes via atomic
   write + completion metadata; a torn cache entry is discarded and re-run,
   never "repaired".
5. **Timing/render nondeterminism.** Pin fps, CFR everywhere, `-fps_mode cfr`,
   fixed encoder settings per stage.
6. **LLM output is untrusted input.** It is validated as data, never executed
   as instructions.

---

## 6. Roadmap

Current work is tracked in [PLAN.md](PLAN.md) (phases A–E: repo hygiene,
structural migration, unified pipeline + Voxtral, optional web job API, build
packaging + CI). Feature phases after that:

| Phase | Deliverable |
|---|---|
| F2 | TTS voiceover + music ducking |
| F4 | review UI, `.otio` / OpenReel export (job API shipped in Phase D) |

Shipped beyond the original A–E plan: F (lazy LLM discovery), G (HyperFrames
overlays), H (diarization + denoise), I (auto-reframe), J (asset library).

---

## 7. Repo layout

```
reelforge/            Python package
├── cli.py            argparse CLI (thin dispatcher)
├── pipeline.py       run_short / run_longform / render_from_edl
├── config.py         config precedence: CLI > env > defaults
├── logging.py        structured logging
├── edl.py            EDL schema + validation
├── format.py         output format presets (short/longform limits)
├── commands.py       one function per subcommand
├── engine/           media, ASR (Voxtral / faster-whisper / WhisperX),
│                     alignment, audio_clean, diarization, hyperframes,
│                     reframe, assets, LLM, proxy, scenes, signals,
│                     candidates, director, outline, trim, captions, cache
│   └── stages.py     normalize → clean → ASR → align → diarize bundle
├── web/              (Phase D) FastAPI job API
└── presets/          caption style presets (gaming-hud, doc-clean, shorts-punchy)
examples/csgo-p1/     reference EDL fixtures (short + longform)
tests/                unit / integration / smoke / platform
scripts/              build helpers (PowerShell + Makefile)
.github/workflows/    CI (test + build)
```

---

## 8. Implementation notes (learned the hard way)

Deviations and findings from actually building it:

1. **`libass` ships only in full builds.** Minimal ffmpeg builds have no
   `ass`/`subtitles` filter at all. On macOS that means `brew install
   ffmpeg-full` (keg-only), so the ffmpeg resolver prefers
   `/opt/homebrew/opt/ffmpeg-full/bin/{ffmpeg,ffprobe}` over `$PATH`, with
   `REELFORGE_FFMPEG` / `REELFORGE_FFPROBE` overrides. Side effect: installing
   `ffmpeg-full` upgrades `x265` and can break the other bottle's dylib link —
   `brew reinstall ffmpeg` fixes it.
2. **Caption layout must be measured, not counted.** `max_chars` is not a
   layout algorithm: Arial Black at 81px fits ~16 chars in a 962px safe area,
   not 30. Font resolution (fontconfig → FreeType) and line breaking pack words
   by measured pixel width; character counts survive only as a hard cap.
3. **Balancing lines must respect the width limit.** Any rebalancing move
   re-measures the receiving line — the first `_balance()` reintroduced
   overflow.
4. **Greedy cue splitting creates orphan tails.** Phrase runs are partitioned
   into *k* chunks at the word boundaries nearest `i·total/k`, where *k* comes
   from both pixel budget and duration.
5. **`WrapStyle: 0`, not `2`.** With 2, libass never wraps and any measurement
   error becomes visible overflow.
6. **Pass ffmpeg a relative `.ass` path.** Filter-graph escaping of absolute
   paths is a losing game; render with `cwd` set to the subtitle directory.
7. **Measured speed (M5 Pro, 48 GB):** local ASR ≈ 5× realtime (cache hit
   afterwards); 1080p burn-in ≈ 0.9s per 15s; a full caption re-style is under
   2 seconds.

---

## 9. The director, as built

**Signal layer** (`engine/signals.py`), 10 Hz off the 360p/10fps proxy:
short-term RMS, spectral flux (impacts/screams), high-frequency ratio
(gunfire), frame-to-frame motion, brightness. One cheap decode feeds scene
detection and motion together.

**Candidates** (`engine/candidates.py`): scene-aligned windows plus a
two-scale sliding grid, scored by weighted z-scores per profile, greedy NMS
so near-duplicates don't eat the reel. Deterministic and inspectable:
`reelforge candidates video.mp4`.

**The LLM sees candidate windows with their transcript text**, never raw
frames and never ffmpeg. It returns `{hook, title, rationale, clips[]}`,
validated by `edl.py` (overlaps, source bounds, 1–45s per clip, total runtime
window) with the error fed back for up to 4 attempts.

**Render** (`engine/render.py`): per-clip extraction with input-seek, concat
demuxer with `-c copy`, then ONE final pass that burns captions and
loudnorms. Cues are built on the *full* transcript and remapped onto the
concatenated timeline by `captions.remap()` — verified exact: source 418.8s
"how was that noise, then?" lands at 7.80s in the finished edit.

Measured on the 16-min CSGO test file (M5 Pro): transcribe 23s (42× realtime,
cached after), scenes+signals 11s, director 103s (hermes agent), preview 4s,
1080p final 9s.

### Gotchas hit
- ffmpeg 9 removed `-vsync`; use `-fps_mode cfr`.
- `loudnorm` resamples to 192 kHz internally — the render silently came out
  at 96 kHz until `-ar 48000` was added.
- Gaming footage needs a higher `margin_v` (0.20) or captions collide with the
  killfeed HUD → `presets/gaming-hud.json`, single line.
- The local hermes gateway is OpenAI-compatible at `127.0.0.1:8642/v1` (model
  `hermes-agent`, needs `API_SERVER_KEY`; `/models` 404s without the `/v1`
  prefix). It is an *agent*, so ~15s minimum per call — fine for one director
  call, wrong for inner-loop retries at scale.
