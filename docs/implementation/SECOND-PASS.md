# ReelForge second hardening pass

This document supersedes the release qualification claims in the first-pass handoff and gate report. Those are historical snapshots. Generate current evidence from a clean checkout using the command below. This branch is for review, not release.

| Area | Status | What the evidence covers |
| --- | --- | --- |
| Cache locking, staging, integrity, eviction | Implemented and tested on Windows | Cross-process producer and reader hold activity while eviction runs; owner death releases the producer lock; old live/unknown temps are preserved; same-size corruption over 64 MiB is rejected. Retention is opt-in. Kernel locks are for local filesystems; do not mix old and new binaries on the same cache concurrently. |
| Concurrent jobs | Partially verified | Fixed a shared concat list/output race and serialized normalized audio publication. Existing concurrent jobs test passed in subsequent runs; the original failure stack was unavailable, so the original flake is not conclusively attributed. |
| Release checks | Implemented | `--enforce` exits 2 on blocked gates and 1 on failures; ordinary development mode may exit 0 with blocked gates. Exact Git SHA and dirty state are recorded. Automatic tag publication is disabled; the workflow may still build test artifacts. |
| Locked dependencies | Verified audit, remediation blocked | Fresh OSV audit of an all-extras/all-groups export returned 115 records across Filelock 4.1.0 (44), Pillow 12.3.0 (62), and PyTorch 2.8.0 (9), including optional profiles. These are advisory records, not necessarily distinct vulnerabilities. A separate Python 3.12+ lock experiment selected Filelock 4.7.0 and Pillow 13.0.0, but retained PyTorch 2.8.0. Do not treat the experiment as a clean audit or change the supported minimum before testing the affected profiles across OSes. |
| Network and ASR | Partially verified | Explicit strict-offline pins reject LAN URLs for managed HTTP clients; approved-LAN pins accept only configured LAN origins. Restricted HTTP transport does not follow redirects or use environment proxies. Faster-Whisper real CPU inference passed with Python socket/DNS calls denied. This is not OS-level isolation for native libraries, Chromium or Node. |
| Motion renderer | Implemented; benchmark separately | For restricted Motion runs set `REELFORGE_MOTION_HYPERFRAMES_DIR` to the root of a trusted local HyperFrames npm package with `bin/hyperframes.mjs` and bundled GSAP 3.15.0. The renderer invokes local Node directly without npx and references the copied local GSAP asset. Chromium must already be provisioned. This is not a guarantee that a renderer subprocess cannot reach the network. |
| LLM recovery | Partially verified | Failover is limited to typed DNS/refused connections for URL transport errors; ambiguous reset or timeout failures are not replayed. The recovery budget bounds attempt/socket timeouts and retries, not every possible blocking native/socket operation. Both real endpoints remain to be tested together. |
| Other acceptance checks | Open | Live Ming synthesis/cloning/final mux, interrupted real render and resume, end-to-end frozen media rendering, signed installers/disposable install, redistribution decisions, Windows/macOS/Linux CI on this revision, caption and editorial QA, and remaining mypy debt. |

## Regenerate exact-revision evidence

Run from the root of a clean checkout using the same interpreter and dependency profile throughout. Write the report outside the checkout so the candidate SHA remains the one being tested. With `--frozen`, install the package/desktop build extras in the isolated environment first.

```text
python -m pytest -q
python scripts/release_gate.py --enforce --frozen --report PATH_OUTSIDE_CHECKOUT
```

Run the opt-in ASR check with `REELFORGE_LIVE_OFFLINE_ASR=1`, a cached Systran Faster-Whisper base model, and FFmpeg with `flite`. Use a network-denied VM or equivalent OS-level sandbox for full offline qualification; do not use this Python audit test as a substitute.
