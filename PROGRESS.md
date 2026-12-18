# Progress

**Current gate: not ready to release.** Source integration is on `rf/validation`; the user's `master` and installed application remain unchanged. See [implementation plan](IMPLEMENTATION_PLAN.md) for RF-01–14 and [validation](VALIDATION_REPORT.md) for run evidence. Previous project history is in [pre-review progress](PROGRESS.pre-review.md).

| Work | Verified checkpoint | Follow-up |
|---|---|---|
| RF-01, B | Bundle gate integrated; actual missing-FFprobe case blocked an installer; restoring it allowed Inno Setup to compile. The unpacked frozen app started and found staged tools with FFmpeg absent from PATH. | Use a disposable Windows account/VM for fresh and upgrade checks. |
| RF-03, B | Frozen build ID, Environment/manifest fields, installer filename and SHA-256 sidecar verified on `0.1.1+728411d3a169`. | Verify the installed shortcut opens the expected build after an upgrade. |
| RF-02, A | Explicit URL resolution integrated, covered by targeted regression tests and real calls from Forge/Motion. | Add deliberate real failure/failover scenarios when runtime settings are integrated. |
| RF-04, A/B | Motion dry-run now completes without querying TTS or probing an absent video. The long-form retain fix and conditional peak-limited audio correction are integrated. A new source render from each LLM passed all six video QA checks with captions. | Frozen short and long also passed technical QA. Short landed at 24 s for 18 s requested; long landed at 86.8 s for about 86.7 s requested. Silent HyperFrames render and ten offline composition tests pass; narrated Motion mux, short target adherence and editorial benchmark remain open. |
| RF-06, A | Streaming is integrated, opt-in, and verified with both local services. Motion CLI respected saved streaming settings. A saved unreachable primary fell back to the real secondary and generated a Motion plan; a job-level unreachable override failed alone as intended. LLM URL settings are redacted in CLI output. | No automatic POST replay. Model/parameter selection, desktop controls, strict offline and secure credential storage not verified. |
| RF-07, A/B | Native Ming health, voice catalog, and synthesis metadata verified. | Need a documented way to retrieve the actual audio bytes. Motion narration, voices UI, preview, and timed mux not validated. |

Agents are the two project-specified local inference services. The supervisor supplies bounded source context, reviews proposals, runs tests, and integrates approved changes. Rejected proposals and validation failures are recorded rather than treated as progress.
