# RF-07 Design spike — Incremental scene rendering

Date: 2026-12-19 · Branch: `rf/hardening-implementation` · Spec: RF-07 (Incremental scene rendering, P1, deps RF-02/03/06)

## 1. What the spike inspected (actual support, no assumptions)

### 1.1 Current render architecture (two paths)

**EDL path (short/longform)** — `reelforge/engine/render.py::render_edl`:
1. Cache dir `render-<key>` where key = `{src fingerprint, ALL clip (start,end) pairs, aspect, w, crf, preset, ass digests, lufs, overlay_key, vf_key (hash of every per-clip chain), tts (off,digest) pairs, vo_mode, vo_vol, v:7}`.
2. Per-clip parts `part_{i:02d}.mp4` cut by `cut_clip` (`-ss/-to` before `-i`, libx264 crf/preset, source's own fps — deliberately no `-r`, yuv420p, aac 192k, `-ar 48000 -ac 2`, `+faststart`), each guarded by `Cache.hit(p, min_bytes=1000)`.
3. `joined.mp4` = `concat` of parts via `-f concat -c copy`.
4. One `_measure_loudnorm` analysis pass on joined (feeds precompression decision + recorded measurement, RF-05).
5. Final pass: one ffmpeg invocation writing `out` — caption burn (ASS), optional HyperFrames overlay graph (transparent WebM inputs 1..N), optional TTS mix (`_tts_graph`: duck/mix/replace + adelay at final-timeline offsets), loudnorm, re-encode.

**Motion path** — `pipeline.run_motion` step 3/4: a single HyperFrames composition (`composition_html` → `scaffold_project` → `render_video`) cached whole via `motion-render` key `{html_sha256, per-scene wav sha256s, width, height}`; then `assemble_narration` + `mux`.

### 1.2 Verified experiment (FFmpeg 9.0.2, local, 2026-12-19)

Generated a 4 s 1080p30 test source, cut two 1.5 s parts with exactly `cut_clip`'s parameters, concatenated with the current `-f concat -c copy` path:

- Result: joined duration **3.021 s** (= 1.5 + 1.5, no gap/hold/frame loss), all streams compatible — h264 1920×1080 yuv420p 30/1 + aac 48000 Hz stereo on every part and the join.
- Conclusion: parts cut from one source with identical encoder settings are **genuinely independent** and concat-compatible; `-c copy` join is sound *when* compatibility is established by probing, not assumed.

### 1.3 Feature support verdicts (spec's spike list)

| Feature | Supported? | Evidence / consequence |
|---|---|---|
| Independent scene (clip) rendering | **Yes** | Each part is cut from the source alone; no cross-clip state. Experiment §1.2. |
| Inter-clip transitions | **None exist** | EDL path joins with hard cuts (`concat -c copy`); no transition filter between clips. No transition-edge dependencies to model. |
| Global effects | **Yes, at final pass** | Captions (ASS), loudnorm, TTS mix are timeline-wide final-pass operations — they do not touch parts. |
| Continuity | **Yes via source fps** | `cut_clip` deliberately keeps source timing (no forced `-r`); all parts share fps/timebase because they share the source. |
| Alpha overlays (HyperFrames) | **Yes, but global** | Overlays are transparent WebMs composited over the *joined* video in the final pass (`overlay_graph`, inputs 1..N). They never enter per-clip parts → overlay changes invalidate the final pass only, never parts. |
| Per-scene rendering in HyperFrames (motion) | **No** | One HTML composition rendered as a whole (`render_video`); the renderer has no scene-level entry point. → **full-composition fallback, reason recorded** (§3.3). |

### 1.4 The defect RF-07 fixes

Parts live in a dir keyed by the **whole clip list** + every global parameter. One clip's range or vf chain changing moves the whole directory → **all** parts re-cut, even untouched ones. Caption/TTS/overlay changes likewise re-cut all parts. That is the "regenerating unaffected media" the spec targets.

## 2. Design

### 2.1 Scene identity and ordered placement

A logical scene (EDL clip) identity is **position-independent** and contains exactly what the part's bytes depend on:

```
part_identity = {
  src:      cache.fingerprint(source),        # path+size+mtime_ns (RF-06 jobs.input_fingerprint semantics)
  start, end,                                 # clip range on the source
  aspect, w, h,                               # output geometry (crop_scale result)
  vf:       <the clip's own filter chain>,    # incl. auto-reframe chain or its <error> state
  crf, preset,                                # encode settings
  v:        PART_SCHEMA_VERSION,              # bump on identity-rule changes
}
```

Ordered timeline placement (clip order, offsets) is **not** part of the identity — it belongs to the assembly layer (`joined` key = ordered list of part identities; TTS offsets key the final mix). Consequence: reordering unchanged independent scenes reuses every part and only rebuilds the assembly.

### 2.2 Per-stage fingerprints / invalidation rules

| Stage | Artifact | Key | Invalidated by |
|---|---|---|---|
| Visual (per clip) | `render-part/<key>/part.mp4` | part_identity above | source bytes, clip range, that clip's vf chain, geometry, crf/preset |
| Visual assembly | `render/<key>/joined.mp4` | `{src, ordered part identities, aspect, w, h, v}` | any part identity; reorder; geometry |
| Captions | part of final assembly | ass digests | caption file bytes |
| Audio mix / TTS | part of final assembly | tts `(round(off,3), digest)` list, vo_mode, vo_vol | narration bytes, offsets, mode/vol |
| Overlays | part of final assembly | overlay_key + overlay input digests | overlay plan/files |
| Final assembly | `render-final/<key>/final.mp4` + `audio.json` | `{joined digest, ass digests, overlay key+inputs, lufs, crf, preset, preview, vo_mode, vo_vol, tts, v}` | anything above |

Rules the spec demands, mapped:
- **Visual-only change** (one clip's vf/geometry) → that part + joined + final recompute; narration untouched (TTS digests unchanged).
- **Narration text / voice reference change** → that scene's TTS wav digest changes → final assembly invalidates; video parts untouched unless offsets shift (offsets depend on preceding scene durations → only when runtime changed).
- **Earlier-scene runtime change** → later TTS offsets shift → `tts` list in the final key changes → final mix recomputes; parts reused (their identities are position-independent). Position-dependent per-clip effects (auto-reframe vf) are part of the part identity, so a re-planned crop track re-cuts exactly the clips whose chain changed (the existing `vf_key` error-state rule is preserved per clip).
- **Global resolution/renderer/codec change** → `w/h/crf/preset/aspect` are in every part identity → every impacted part re-renders.
- **Cross-scene effects** → none exist in the EDL path (§1.3); if one is added it must enter the part identity or force the full path — recorded here as the rule.

### 2.3 Concat safety (no blind stream copy)

`concat_safe(parts, out)`:
1. Probe every part (`ff.ffprobe`): video signature = {codec_name, width, height, pix_fmt, r_frame_rate}, audio signature = {codec_name, sample_rate, channels}.
2. All parts probe OK **and** signatures identical across parts → `-f concat -c copy` (stream copy).
3. Otherwise (probe failure or divergence) → re-encode concat (`-c:v libx264 -crf -preset -pix_fmt yuv420p -c:a aac ...`) — correct output, recorded reason in the job detail.

### 2.4 Corruption repair

- Cached part trusted only when `Cache.hit` (presence/size) **and** `ffprobe` succeeds **and** probed duration is within ±0.5 s of the clip's expected duration (truncated/tail-corrupt files fail one of these).
- Repaired parts are re-cut; only the affected dependency recomputes; final assembly is always validated after rebuild (probe `out`).
- New parts are staged to a unique `.tmp` (owner-PID named, RF-03 convention) and committed via `Cache.write_file` (streamed digest + atomic replace) — a crash mid-cut leaves the old part or nothing, never a truncated part.

### 2.5 Concurrency

Two identical concurrent renders: each producer stages to its own unique temp and commits with atomic replace; last-writer-wins with identical bytes; no torn artifact, no leaked temp (RF-03 `cleanup_temps` reclaims dead-owner temps). One *valid* producer result always exists; the other reuses it. No extra lock needed beyond RF-03's atomic commit; stage-level locks already serialize `write_file` targets where required.

### 2.6 Narrowly scoped rerender operation

`reelforge resume <job_dir>` (RF-06) is the scoped rerender: same job dir, attempts+1, unchanged upstream stages reuse via fingerprints (cache + manifest), changed stages recompute. No new CLI verb added — existing pipeline/CLI conventions carry it. The web `POST /jobs/{id}/resume` is the same operation.

### 2.7 Compatibility with current defaults

`render_edl` keeps its exact signature and return contract (`{out,size,duration,clips,bytes,workdir,audio}`); the EDL/script paths and pipeline call sites are unchanged. Old behavior is retained until the equivalence matrix (tests, §3.2) demonstrates: same outputs, fewer producer calls.

## 3. Fallbacks and recorded reasons

### 3.1 Inseparable groups
No transition edges or shared timed assets exist between EDL clips (§1.3), so no scene grouping is required. If transitions are ever added, the affected parts must either carry the transition in their identity or the render must take the full-composition path.

### 3.2 Motion path — full-composition fallback (reason recorded)
HyperFrames renders one composition (`render_video`); there is no per-scene entry point. The motion path therefore keeps its whole-render cache (`motion-render` key) and records the fallback reason in the job detail (`incremental: false, fallback: "hyperframes renders a single composition; per-scene caching not supported"`). Narration WAVs remain individually cached upstream (TTS stage), so a single-scene text change still avoids re-synthesizing the other scenes' audio — only the composition render redoes.

### 3.3 Preview renders
Preview (crf 30 / ultrafast / 640-wide) participates in the same caches (geometry+crf in every key) — no special-casing, no cross-contamination with full renders.

## 4. Test matrix (implemented in `tests/unit/test_render_incremental.py`)

| Case | Expected |
|---|---|
| Exact rerun | 0 cut/concat/final producer calls; output copied from cache |
| One clip's vf changes | only that clip re-cut; joined + final rebuild; others reused |
| One clip range changes | only that clip re-cut |
| Global crf/preset/geometry change | every part re-cut |
| Source change | every part re-cut |
| Caption change | parts + joined reused; final rebuild |
| TTS offset/bytes change | parts + joined reused; final rebuild |
| Reorder unchanged clips | all parts reused; assembly rebuilt in new order |
| Corrupt cached part (garbage, size-OK) | only that part repaired; assembly validated |
| Incompatible parts (divergent probe) | re-encode concat fallback, not stream copy |
| Concurrent identical reruns | single valid artifact, no temp leak (RF-03 atomicity) |

## 5. Risks / out of scope

- Per-clip `ffprobe` on cache hits adds a small probe cost per clip per render (bounded, ~10–50 ms/file); accepted for corruption safety.
- libx264 encodes are deterministic for identical inputs/settings/threading; concurrent producers may differ in threading but produce equivalent media — cache validity is byte-level (atomic replace), not cross-producer byte equality.
- GUI timeline editing: not required by the spec; EDL/script/settings remain the edit surface.
- Live end-to-end rerender on real media: owner-gated (real workloads); the matrix is proven with mocked producers.