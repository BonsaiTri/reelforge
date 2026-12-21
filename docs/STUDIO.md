# Motion Studio

Starting with 0.2.0 Motion Studio is the default workspace inside the main dashboard. Use the tabs to switch to Footage editor, Quick motion, Jobs or Settings. `/studio` is a compatibility entry, not another application. Windows Offline builds include the local Ming worker, YOLO and DeepFilterNet. See [RF-28](implementation/rf28-design.md) before following the source-only instructions below. There is no need to start a separate Ming service in the full build.

## Studio ADR 01 — isolate the motion compiler (historical)

Baseline 43a21de9 + local edits. Backup: work/studio-audit/initial-source.zip and preexisting.patch. Decision: substantial refactor, not a rewrite of the footage editor.

* `pipeline.run_motion` already measures audio before drawing, checkpoints script/voice, and exposes jobs, cancellation and legacy CLI/web contracts. But it resets a supplied resume script and hashes the entire composition: changing one title invalidates the film. Don't migrate existing job manifests or remove the existing editor. Add a separate versioned production document, independent scene renders, and atomic final publication.
* `engine.motion` safely escapes copy but primarily animates a fixed text stack. Its CDN fallback and a global composition do not guarantee offline rebuilds. Compile bounded data into trusted SVG + paused GSAP timelines in local HyperFrames projects. Never run model HTML or URLs. Reuse FFmpeg for assembly rather than capturing sound in Chrome.
* Existing `engine.llm` provides health, concurrency permits, routing and retries. Add task-specific discovery, context admission and measured JSON capability; keep the endpoint policy. Don't assume /models implies chat works. Use supplied notes as evidence, not autonomous web browsing. A saved board must be sufficient to render without either model server.
* Keep local Ming's loopback-only reference handling separate from remote TTS settings. Reuse the audio cache pattern, local CTC alignment, encoder probing and final `engine.qa`; add scene motion/silence checks. GPU VRAM is shared with other workloads; serialize heavy jobs and prefer CPU over evicting unrelated models. Per-clip browser startup is the cost of independent edits. One local operator, not a distributed multi-tenant scheduler.
* The web UI currently launches jobs rather than editing measured scenes. Add a studio alongside it under the same origin guard; no arbitrary filesystem paths or model code from the browser. Persist edits separately from derived timelines; retry from verified artifacts rather than trust a completion flag.

Reference study: https://www.youtube.com/watch?v=wTyEjeo80FY (sampled frames, not source assets). The opening builds a two-object metaphor, changes scale for a price tag around 18s, uses a date and numbered sequence at 33–51s, a comparison around 51s and a checklist near 60s. High contrast, sparse accent, small editorial labels, graphic evidence instead of a wall of subtitles. Apply the principle of revealing a relationship on the spoken beat, not the original illustrations or copy.

## Running this checkout

`work/` is local data, ignored by Git. Keep a separate backup of projects and any authorized references. From the repository root in Git Bash on this workstation, run the following in two terminals **only if the services aren't already running**. Check `http://127.0.0.1:18765/health` and `http://127.0.0.1:8787/studio` first.

```bash
# Terminal 1: CPU tested. Use --device cuda:0 only with sufficient free VRAM.
OMP_NUM_THREADS=6 HF_HUB_OFFLINE=1 work/ming-venv/Scripts/python.exe -u tools/ming_local_server.py \
  --checkpoint work/ming-model --upstream work/ming-upstream --device cpu --speaker UK_George

# Terminal 2: same data directory as the CLI and example films.
export REELFORGE_LLM_URL=http://192.168.68.100:8080/v1
export REELFORGE_LLM_SECONDARY_URL=http://100.91.60.109:8000/v1
export REELFORGE_NETWORK_MODE=approved-lan REELFORGE_WORK=work HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6
.venv312/Scripts/python.exe -m reelforge.web.server
```

The studio is unauthenticated: keep both processes on loopback. Visit `/studio`. **Local servers → Test connections** actually sends a small JSON probe, not just a ping. **Build storyboard** pauses after the director pass; **Produce film** runs all stages. **Edit script offline** makes a manual board from one spoken line per scene, even with no LLM. Supply English narration and spell out numbers for Ming. To disable LAN, set `REELFORGE_NETWORK_MODE=strict-offline` before starting; for AI in that mode point the two variables at loopback models or set an unused endpoint to the empty string. These are app transport restrictions, not an operating system firewall. Provision all weights and browser binaries before disconnecting.

In the board, edit the narration on the timeline, select a scene by number, then edit its title, labels, reveal anchor, motion, sound, rate or tail pause. Bars need a nonnegative value per label and a nonzero maximum. The pronunciation override is a complete alternative spoken line; keep it phonetically close or English alignment may reject it. Increment **Take** for a fresh recording; a graphic-only change reuses voice. Save, preview or render. The timeline and player describe the last measured render, not a live simulation of unsaved edits. A preview does not replace the master. Avoid running CLI and browser exports on the same project simultaneously.

### Local audio library and non-destructive remixing

1. In `/studio` expand **Local audio library**. Enter one absolute local file or directory per line per role (effects, music, ambience). Use folders outside the Studio work tree. Select **Save & rescan**. Blank lists clear the configuration; originals are never moved, edited or deleted. Without sources, new renders have narration only. Previous videos are unchanged until you export again.
2. Search by filename, mood or tag and click to audition up to 15 seconds. Search shows the top 60 matches; narrow the query to find more specific sounds. To work manually, select a scene, open **Audio timeline & mixer**, then **Add selected sound**. Ambience is opt-in via manual clips. A manual SFX clip reserves that scene; any manual music clip overrides automatic music. **Local music → off** silences even assigned music, without removing it.
3. For automatic editing, leave **Local AI director** enabled and describe the desired sound in **Sound direction**. The director chooses moments across the entire film, then selects only from ranked IDs. **Max auto FX** is a ceiling, not a quota: 0 adapts to pacing; disable **Automatic effects** for none. Increment **New selection** to reconsider choices. If there is no accessible model, local metadata matching is available; a rejected or invalid model selection never supplies a filename. Model-based tagging and mix review are optional. They use metadata and measurements, not listening comprehension. Local or approved LAN models may receive storyboard text, asset names, tags and levels, not audio bytes. Disable enrichment, director and review for a model-free audio edit.
4. **Render master** creates a picture lock. **Edit last mix as manual clips** copies the working placements into the board and disables both automatic selectors. Replace, remove, loop, trim, fade, change gain, or move clips relative to scene entry, reveal or exit. Scene numbers start at one. Length zero means natural duration or, with loop enabled, fill the remaining region. Offset and trim are in seconds. The event time is adjusted for estimated attack on automatic effects. Music tempo, phase and mood are estimates, not guaranteed beat or semantic matches. Unbounded adjacent music cues crossfade; use explicit lengths for hard edits.
5. Each bus has gain, solo, mute, shift, trims, fades, bass/treble EQ and optional compression. **Voice duck** on backing buses is the fractional reduction during speech (0 off, 1 full). Gain multiplies the music/effects master settings. Mute wins over solo. Solo/mute affect the exported movie; the WAV buttons audition post-processing **before** mute/solo and master loudness normalization. The lanes and level report describe the last mix, not an unsaved edit. Shifting or trimming voice does not retime existing captions or graphics. Leave it at zero to preserve speech sync.
6. Save or choose **Remix only**. Remix verifies locked clip and voice checksums and stream-copies the picture. It needs no Ming or browser render. If narration, shot design, frame settings or cached media changed, render a new master. Existing releases can be locked on first save if the original board and timeline match. For a pre-upgrade CLI project, run a master render before editing `project.json` if there is no `picture.json` and the board no longer matches the release. Missing manual assets block delivery until replaced or removed. Automatic effects can be skipped. Do not run CLI and web exports on the same project concurrently.

The index is `work/studio/.sound-library.json` (the parent of the project directory). It contains source paths: keep it private. The scanner walks WAV, MP3, FLAC, OGG/Opus, M4A, AAC, AIFF, WMA, CAF, MKA and WebM, subject to local FFmpeg support. It rejects network shares and linked roots, skips linked folders and excludes Studio’s own tree. It checks size and file timestamps on rescan and before every mix; it is not a background watcher. New or changed files are probed and analyzed using up to 60 seconds of PCM. Replacements preserving all cached stat fields can require clearing and rebuilding the index. Missing, invalid or silent sources are omitted. No additional Python dependency or external sound service is required.

CLI example `sources.json` (replace paths with your own):

```json
{"sfx":["D:/Audio/Foley","D:/Audio/UI"],"music":["D:/Music/bed.flac"],"ambience":[],"describe":false}
```

```sh
python -m reelforge.studio library work/studio/my-story --sources sources.json
python -m reelforge.studio library work/studio/my-story --search whoosh
python -m reelforge.studio remix work/studio/my-story
```

`project.json` is editable; `audio-edit.json` records resolved IDs, offsets, actual sample positions, decisions and measured levels. `voice.wav`, `sfx.wav`, `music.wav`, `ambience.wav` and `mix.wav` are aligned 48 kHz stereo working stems. The project voice cache retains the original isolated takes. A preview or failed mastering attempt may replace working files, not the last successful master. Use only sources you have rights to publish.

### Personal voice

Prefer **5–10 seconds** of clear, uninterrupted speech. Ming shares a 512-position decoding window between reference audio, text and newly generated audio. For a recording over 10 seconds or transcript over 180 characters, Studio runs its offline English aligner and uses a short matching audio/transcript excerpt, preferring a complete phrase. It does not modify the registered files or fall back to a built-in speaker. If alignment fails, register a shorter recording with its matching transcript. Reopen the saved project and use **Render master** to retry; there is no need to rebuild the storyboard.

Under **Voice library**, register a clean 1–60 second mono/stereo PCM WAV (≤6 MiB) you have permission to use, with the exact spoken transcript. Select that ID in the brief or **Master & mix**. Reference-conditioned synthesis is zero-shot, not fine-tuning. The unencrypted recording and transcript live at `work/studio/voices/voice-<id>.{wav,json}`; they go only to the loopback sidecar, never into model prompts or downloads. Delete both files when retiring a profile; deleting a profile doesn't remove synthesized takes or exports. The synthetic-reference test does not establish similarity to the owner's voice. Do not expose the work tree through a static server.

### CLI

```bash
py=.venv312/Scripts/python.exe
$py -m reelforge.studio probe
$py -m reelforge.studio plan work/studio/my-story --topic 'Why do leaves change colour?'
# edit work/studio/my-story/project.json; or use produce instead of plan to run through export
$py -m reelforge.studio preview work/studio/my-story
$py -m reelforge.studio render work/studio/my-story
$py -m reelforge.studio register work/studio/my-story --reference my.wav --transcript 'Exact words here.' --authorized
# Pass --voice voice-<returned-id> to render, or select that profile in the studio.
```

Use `--brief path.json` instead of `--topic` for `{ "topic":"...", "audience":"...", "seconds":24, "notes":"source facts", "style":"midnight", "script":["Optional exact first line."] }`. Omit `script` for writing. The duration is a pacing target, not a guaranteed runtime. Choose a new ID for a new brief. `--timeout` (seconds per request) and `--retries` (additional passes over eligible nodes) apply to planning. A failed plan can resume the same brief; once `project.json` exists, use render rather than produce. After a web server restart, interrupted jobs require explicit resubmission. Projects are the source of truth; `script.json` is the initial script, not a second editable master.

### Clean video frames

Quick Motion and Studio keep scene numbers in the editor and logs, not in the picture. Neither renderer adds intro/outro labels, figure numbers or scene counters. Flow diagrams use dots instead of automatic step numbers. Numbers supplied in titles, narration, captions and chart data are preserved. For an older Studio project, use **Render master** to rebuild the picture; **Remix only** intentionally reuses the old frames. Existing video files do not change on upgrade.

### Longer videos

**Target seconds** and Quick Motion’s **Target length (s)** accept 5 seconds or more with no fixed upper duration limit. Use `600` for ten minutes or `3600` for an hour. Quick Motion splits prompts over 180 seconds into successive script sections with one opening and one conclusion. The footage editor also accepts longer targets; its actual cut depends on the source material and editing preset. For targets above 180 seconds without a supplied script, Studio outlines the film, writes and edits chapters of roughly 90 seconds, and checkpoints them under `plans/` before directing individual scenes. To resume an interrupted plan, submit the same project ID and unchanged brief. A supplied script bypasses automatic writing: enter one scene per line, with at most 250 characters each. The target does not pad, stretch or rewrite a supplied script or an existing storyboard. Narration rate, pauses and actual speech determine the final length. Use a new ID to ask for a longer AI rewrite.

Long productions can take hours, especially with CPU synthesis. Allow space for shot caches, exports and five stereo WAVs (about 1.7 GB for the WAVs alone at 30 minutes); the mixer also holds full-length PCM buffers in memory. Start with **Build storyboard** to review length and structure before rendering.

## Pipeline contract and reliability

1. `studio/__init__.py`: version 1, bounded fields and no extra model keys. `director.py`: parallel `/models` plus constrained chat probe, JSON fallback and Pydantic validation, context admission, round-robin shot assignment and one request per node per plan. Probe results in `servers.json` are observations, not a guarantee of model accuracy or effective context. The supplied endpoints returned `qwen4-35b-a3b-gsq-rco-iq3_xxs` (131072 reported) and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (262144 configured vs 1048576 metadata). Neither maximum was stress tested. Reprobe on each plan. Models receive the brief/script and notes; no web research or external fact checking is invoked.
2. `plans/` caches draft, edited script and shot contracts. `project.json` contains editable scene data, never arbitrary generated HTML. Settings: 540/1080/1440/2160 short side, 16:9/9:16/1:1, 24/25/30/50/60 fps and MP4/MOV. Project revisions reject stale web writes. The web worker serializes heavy jobs; pending plans/previews have priority over pending masters. The queue isn't a distributed lock or a multi-user service.
3. `voice.py`: replaceable `Speaker.identity` and `speak(text, out)`; SHA-keyed takes, normalized 48 kHz PCM, 20 ms activity windows, local Wav2Vec2 character matching, interpolation flagged per word and rejection of poor matches. The clock rounds cuts up to integer frames. `timeline.json` records frame spans, cues and local timing provenance. An unrecognized anchor uses 40% of narration duration. This is alignment, not a word-perfect transcription guarantee.
4. `motion.py`: escaped SVG/DOM with local GSAP, seeded by the versioned board and measured timing. `shots/<hash>/check.json` records HyperFrames runtime, layout, contrast and craft findings; hard errors stop the job. A motion sample test rejects frozen renders. `verified.json` authenticates a cached clip by SHA-256 and records whether the GPU flag succeeded. The browser and encoder have distinct acceleration paths. A failed GPU encode retries without the GPU flag. Independent scene files cost extra browser startups but allow selective edits.
5. `library.py` analyzes read-only assets; `sound.py` validates editorial decisions; `mixer.py` places only local PCM, applying ducking and fades. Ming handles spoken copy only. `finish.py` runs two-pass FFmpeg loudness targeting −14 LUFS / −2 dBTP, stereo AAC, SRT and frame-checked video stream copy. An isolated encoded true-peak failure gets one retry from PCM with additional oversampled limiting and a fresh full QA pass. No stock track or reference audio from YouTube is in these films. Inspect `qa.json` **and** visual warnings, not just `verdict`. Technical QA doesn't certify meaning, artistic quality, exact duration or publication rights. A failed candidate is not promoted; the previous video stays available. `release.json` identifies the last successful master. `mix.wav`, `timeline.json` and `subtitles.srt` are working files and can change on a later preview or unsuccessful export.

## Reprovisioning on another machine

The app uses Python 3.12, `.[web,align,dev]`, FFmpeg/ffprobe (tested 9.0.2 with loudnorm), Node 22.23.3 and a locally installed browser. Install `hyperframes@0.10.55` under `tools/hyperframes-pkg` with npm or set `REELFORGE_MOTION_HYPERFRAMES_DIR` to the package directory containing `bin/hyperframes.mjs` and `dist/vendor/npm/gsap@3.15.0/dist/gsap.min.js`. Cache `facebook/wav2vec2-base-960h` in `REELFORGE_HF_CACHE` (default `~/.cache/huggingface/hub`). Run the live test while provisioning to populate browser tools. A packaged desktop build alone does not provision these dependencies.

Ming must be isolated from the main Transformers environment. This machine used `https://github.com/inclusionAI/Ming-3.0-tts.git` at `c88c023ea6ccc08fd1e7a1d289cb6246c21deff1` under `work/ming-upstream` and a Python 3.12 venv at `work/ming-venv`. Install upstream requirements except torch, torchaudio and huggingface_hub, substituting matching `torch==2.8.0` and `torchaudio==2.8.0` cu128 wheels plus `huggingface_hub>=0.34,<1`. This avoids the older CUDA wheel on the RTX 5080. Use `huggingface_hub.snapshot_download('inclusionAI/Ming-3.0-tts-0.5B', revision='ffd36ab5764c39c7e5565dfed66a3aeeced58ab9', local_dir='work/ming-model', allow_patterns=['*.json','*.txt','*.onnx','*.safetensors','LICENSE'])` during setup. Review model terms before publishing. CPU synthesis uses bfloat16 decoder autocast but leaves CAMPPlus preprocessing in float32. The sidecar returns a WAV, not a path. Remote Ming is not the studio default or a fallback.

## Verification and gaps

Run `python -m pytest tests/unit/test_studio.py tests/unit/test_sound_studio.py tests/integration/test_studio_remix.py tests/integration/test_qa_audio.py -q`. The remix test uses local FFmpeg test signals and compares the encoded video stream and narration before and after a music edit. For an actual 24 fps portrait preview, title edit and rerender, start Ming and both models, then `REELFORGE_IT=1 python -m pytest tests/integration/test_studio_live.py -s -q`. That test does real work, including verification that only the edited shot is rendered again. A GPU flag or selectable export size is not certification of every device/format combination.

Demonstrations under `work/studio/`: `storm/film.mp4` (four shots, 760 frames at 1080p30, 59 word starts matched; 25.33 s vs a 20 s brief), `gears/film.mp4` (automatic queued brief, 500 frames), `eclipse/film.mp4` (topic + 16 s target only, 423 frames, subsequently recompiled with a better eclipse illustration). These use built-in UK_George, **not** a user clone. `storm/preview.mp4` is the 540p browser-queued preview. Read each release's timing and advisory details. No user voice, full export matrix, natural emphasis controls, general fact verification, AI-selected third-party music, arbitrary keyframe editor, remote clone validation, or professional human review has been certified here.
