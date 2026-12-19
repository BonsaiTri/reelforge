# Benchmark report

- Schema v1 · samples per workload disclosed below
- Machine: Windows 11 (AMD64) · CPU 24 · RAM 33433124864
- FFmpeg: ffmpeg version 9.0.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers
- GPU: {'utilization_pct': 5, 'memory_used_mib': 14875, 'memory_total_mib': 16303, 'scope': 'system-wide'}
- Build: {"version": "0.1.1", "commit": "unknown", "dirty": null, "build_id": "0.1.1+unknown"}

| Workload | Name | Samples | Key metrics (median [min–max]) |
|---|---|---|---|
| B1 | short talking clip, cold cache | 3 | wall_s 5.316 [5.3–5.594] |
| B2 | longform stage scaling | 1 | wall_s 16.66 [16.66–16.66] |
| B3 | motion pasted script (4 scenes) | 1 | — |
| B4 | motion long script (8 scenes) | 1 | — |
| B5 | warm rerun of B1 | 3 | wall_s 1.566 [1.54–1.582]; warm_wall_s 1.566 [1.54–1.582] |
| B6 | one-scene change, fixed EDL | 3 | wall_s_base 5.861 [5.86–6.062]; wall_s_changed 4.735 [4.73–4.738]; regenerated_dependencies 2.0 [2.0–2.0] |
| B7 | 3 queued jobs concurrent | 1 | wall_s_total 4.059 [4.059–4.059]; throughput_jobs_per_s 0.493 [0.493–0.493] |
| B8 | hardware vs software encode | 3 | latency_ratio_hw_vs_sw 0.255 [0.248–0.259] |
| B9 | provider failure + resume | 3 | wall_s_fail 0.962 [0.942–0.981]; wall_s_resume 4.681 [4.65–4.727] |

## Notes

- B3 sample 1: hyperframes prerequisites not met: hyperframes not provisioned: strict-offline/approved-lan mode does not fetch npm packages. Provision once while online (`npx --yes hyperframes --version`), or set REELFORGE_NETWORK_MODE=external for this run.
- B4 sample 1: hyperframes prerequisites not met: hyperframes not provisioned: strict-offline/approved-lan mode does not fetch npm packages. Provision once while online (`npx --yes hyperframes --version`), or set REELFORGE_NETWORK_MODE=external for this run.
- B5 sample 1: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
- B5 sample 2: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
- B5 sample 3: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
