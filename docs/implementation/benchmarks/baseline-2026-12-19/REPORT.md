# Benchmark report

- Schema v1 · samples per workload disclosed below
- Machine: Windows 11 (AMD64) · CPU 24 · RAM 33433124864
- FFmpeg: ffmpeg version 9.0.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers
- GPU: {'utilization_pct': 0, 'memory_used_mib': 14979, 'memory_total_mib': 16303, 'scope': 'system-wide'}
- Build: {"version": "0.1.1", "commit": "unknown", "dirty": null, "build_id": "0.1.1+unknown"}

| Workload | Name | Samples | Key metrics (median [min–max]) |
|---|---|---|---|
| B1 | short talking clip, cold cache | 3 | wall_s 5.321 [5.124–5.331] |
| B2 | longform stage scaling | 1 | wall_s 16.257 [16.257–16.257] |
| B3 | motion pasted script (4 scenes) | 1 | wall_s 18.63 [18.63–18.63] |
| B4 | motion long script (8 scenes) | 1 | wall_s 28.992 [28.992–28.992] |
| B5 | warm rerun of B1 | 3 | wall_s 1.551 [1.404–1.564]; warm_wall_s 1.551 [1.404–1.564] |
| B6 | one-scene change, fixed EDL | 3 | wall_s_base 5.55 [5.539–5.784]; wall_s_changed 4.652 [4.627–4.793]; regenerated_dependencies 2.0 [2.0–2.0] |
| B7 | 3 queued jobs concurrent | 1 | wall_s_total 3.815 [3.815–3.815]; throughput_jobs_per_s 0.524 [0.524–0.524] |
| B8 | hardware vs software encode | 3 | latency_ratio_hw_vs_sw 0.246 [0.241–0.308] |
| B9 | provider failure + resume | 3 | wall_s_fail 0.913 [0.888–0.926]; wall_s_resume 4.445 [4.401–4.55] |

## Notes

- B5 sample 1: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
- B5 sample 2: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
- B5 sample 3: warm rerun re-invokes the ASR/LLM stub backends: injected stubs bypass the engine/transcribe.py ASR cache and LLM planning has no stage cache; render-part reuse is served via Cache.hit (not counted in the instance hit counter), so avoided work is measured as wall time
