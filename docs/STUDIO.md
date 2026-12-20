# Studio ADR 01 — isolate the motion compiler (before implementation)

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

### Personal voice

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

## Pipeline contract and reliability

1. `studio/__init__.py`: version 1, bounded fields and no extra model keys. `director.py`: parallel `/models` plus constrained chat probe, JSON fallback and Pydantic validation, context admission, round-robin shot assignment and one request per node per plan. Probe results in `servers.json` are observations, not a guarantee of model accuracy or effective context. The supplied endpoints returned `qwen4-35b-a3b-gsq-rco-iq3_xxs` (131072 reported) and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (262144 configured vs 1048576 metadata). Neither maximum was stress tested. Reprobe on each plan. Models receive the brief/script and notes; no web research or external fact checking is invoked.
2. `plans/` caches draft, edited script and shot contracts. `project.json` contains editable scene data, never arbitrary generated HTML. Settings: 540/1080/1440/2160 short side, 16:9/9:16/1:1, 24/25/30/50/60 fps and MP4/MOV. Project revisions reject stale web writes. The web worker serializes heavy jobs; pending plans/previews have priority over pending masters. The queue isn't a distributed lock or a multi-user service.
3. `voice.py`: replaceable `Speaker.identity` and `speak(text, out)`; SHA-keyed takes, normalized 48 kHz PCM, 20 ms activity windows, local Wav2Vec2 character matching, interpolation flagged per word and rejection of poor matches. The clock rounds cuts up to integer frames. `timeline.json` records frame spans, cues and local timing provenance. An unrecognized anchor uses 40% of narration duration. This is alignment, not a word-perfect transcription guarantee.
4. `motion.py`: escaped SVG/DOM with local GSAP, seeded by the versioned board and measured timing. `shots/<hash>/check.json` records HyperFrames runtime, layout, contrast and craft findings; hard errors stop the job. A motion sample test rejects frozen renders. `verified.json` authenticates a cached clip by SHA-256 and records whether the GPU flag succeeded. The browser and encoder have distinct acceleration paths. A failed GPU encode retries without the GPU flag. Independent scene files cost extra browser startups but allow selective edits.
5. `finish.py`: original synthesized music and sound cues, voice-activity ducking, fades, two-pass FFmpeg loudness targeting −14 LUFS / −2 dBTP, stereo AAC, SRT and frame-checked video stream copy. No stock track or reference audio from YouTube is in these films. Inspect `qa.json` **and** visual warnings, not just `verdict`. Technical QA doesn't certify meaning, artistic quality, exact duration or publication rights. A failed candidate is not promoted; the previous video stays available. `release.json` identifies the last successful master. `mix.wav`, `timeline.json` and `subtitles.srt` are working files and can change on a later preview or unsuccessful export.

## Reprovisioning on another machine

The app uses Python 3.12, `.[web,align,dev]`, FFmpeg/ffprobe (tested 9.0.2 with loudnorm), Node 22.23.3 and a locally installed browser. Install `hyperframes@0.10.55` under `tools/hyperframes-pkg` with npm or set `REELFORGE_MOTION_HYPERFRAMES_DIR` to the package directory containing `bin/hyperframes.mjs` and `dist/vendor/npm/gsap@3.15.0/dist/gsap.min.js`. Cache `facebook/wav2vec2-base-960h` in `REELFORGE_HF_CACHE` (default `~/.cache/huggingface/hub`). Run the live test while provisioning to populate browser tools. A packaged desktop build alone does not provision these dependencies.

Ming must be isolated from the main Transformers environment. This machine used `https://github.com/inclusionAI/Ming-3.0-tts.git` at `c88c023ea6ccc08fd1e7a1d289cb6246c21deff1` under `work/ming-upstream` and a Python 3.12 venv at `work/ming-venv`. Install upstream requirements except torch, torchaudio and huggingface_hub, substituting matching `torch==2.8.0` and `torchaudio==2.8.0` cu128 wheels plus `huggingface_hub>=0.34,<1`. This avoids the older CUDA wheel on the RTX 5080. Use `huggingface_hub.snapshot_download('inclusionAI/Ming-3.0-tts-0.5B', revision='ffd36ab5764c39c7e5565dfed66a3aeeced58ab9', local_dir='work/ming-model', allow_patterns=['*.json','*.txt','*.onnx','*.safetensors','LICENSE'])` during setup. Review model terms before publishing. CPU synthesis uses bfloat16 decoder autocast but leaves CAMPPlus preprocessing in float32. The sidecar returns a WAV, not a path. Remote Ming is not the studio default or a fallback.

## Verification and gaps

Run `python -m pytest tests/unit/test_studio.py -q`. For an actual 24 fps portrait preview, title edit and rerender, start Ming and both models, then `REELFORGE_IT=1 python -m pytest tests/integration/test_studio_live.py -s -q`. That test does real work, including verification that only the edited shot is rendered again. A GPU flag or selectable export size is not certification of every device/format combination.

Demonstrations under `work/studio/`: `storm/film.mp4` (four shots, 760 frames at 1080p30, 59 word starts matched; 25.33 s vs a 20 s brief), `gears/film.mp4` (automatic queued brief, 500 frames), `eclipse/film.mp4` (topic + 16 s target only, 423 frames, subsequently recompiled with a better eclipse illustration). These use built-in UK_George, **not** a user clone. `storm/preview.mp4` is the 540p browser-queued preview. Read each release's timing and advisory details. No user voice, full export matrix, natural emphasis controls, general fact verification, AI-selected third-party music, arbitrary keyframe editor, remote clone validation, or professional human review has been certified here.
