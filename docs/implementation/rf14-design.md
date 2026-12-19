# RF-14 — Ming audio-return and voice fidelity (design)

Status: implemented 2026-12-19. Evidence: `PROGRESS.md` RF-14 section.

## Problem

The TTS path treated "endpoint answers" as "audio works", accepted any
response bytes as speech, and could silently send a voice-cloning reference to
an unapproved remote endpoint. Remote validation is impossible on this machine
(`http://192.168.68.102:8765` actively refused connections, WinError 10061),
so every claim must be machine-verifiable or explicitly recorded as blocked.

## Design

1. **Provider types** (`engine/tts_transport.py`): an endpoint is classified
   by what it actually returns, never by its name:
   `AUDIO_BYTES_VERIFIED` (bounded synthesis returns real audio),
   `NATIVE_PATH_ONLY` (200 + server-local path JSON — unsupported transport;
   the server-side file is never read), `CATALOG_ONLY` (models/voices list),
   `OPENAI_UNVERIFIED` (models answer; synthesis capability unverified),
   `UNREACHABLE`, `NOT_CONFIGURED`. Probing is sanitized: JSON bodies are
   summarized (schema + kind), raw previews are dropped, credentials are only
   sent to the configured origin.

2. **Audio validation**: content-type gate, 64 MiB byte ceiling enforced during
   the read (bounded chunks, cancel checks), container magic sniffing
   (RIFF+WAVE / fLaC / OggS / ID3), WAV parse (fmt + data chunks; truncated,
   zero-data, implausible rates rejected). Result is an `AudioReceipt`
   (container, channels, sample rate, duration).

3. **Typed transport errors**: 404 → "does not implement /v1/audio/speech"
   (definitive, never retried); 401/403 → credentials; 429/503 → cancel-aware
   backoff retry; other 5xx definitive; invalid JSON / empty body raise. The
   default opener disables proxies and redirects so credentials never cross
   origins.

4. **Voice fidelity accounting**: each `VoiceTrack` carries its stable
   `clip_index` and MEASURED wav duration; cache identity includes ref
   CONTENT hash (raw path never stored) and a normalization version, so a
   changed reference or policy invalidates reuse deterministically.

5. **Cloning consent**: a voice-cloning reference is sent to a remote endpoint
   only when loopback or owner-authorized (`allow_remote_ref` config /
   `REELFORGE_TTS_ALLOW_REMOTE_REF`). When withheld, nothing is sent and doctor
   reports the state. Synthesis success is never presented as a similarity
   claim.

6. **Narration integrity**: pasted script text is placed as-is (sentence
   distribution only); empty/truncated chunks raise instead of passing
   silently; planning never calls the LLM.

## Boundaries

- No new editor UI; all reporting flows through existing doctor/status paths.
- Local Ming behaviour unchanged (loopback, frozen settings, no key).
- Remote end-to-end validation: BLOCKED on this machine (endpoint refused);
  covered instead by deterministic stub + real-local-HTTPServer tests.