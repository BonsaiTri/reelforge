"""Shot boundary detection on the analysis proxy."""

from __future__ import annotations

from pathlib import Path

from ..core.cache import Cache


def detect(
    proxy: Path,
    *,
    cache: Cache,
    threshold: float = 27.0,
    min_scene: float = 0.6,
    fps: float = 10.0,
) -> list[tuple[float, float]]:
    """Return [(start, end)] in seconds. Falls back to the whole file if none found."""
    d = cache.dir_for(
        "scenes",
        {"proxy": cache.digest_file(proxy), "thr": threshold, "min": min_scene, "v": 1},
    )
    out = d / "scenes.json"

    if not Cache.hit(out, min_bytes=3):
        from scenedetect import ContentDetector, SceneManager, open_video

        video = open_video(str(proxy))
        manager = SceneManager()
        manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=max(2, int(fps * min_scene)))
        )
        manager.detect_scenes(video, show_progress=False)
        scenes = [(s.get_seconds(), e.get_seconds()) for s, e in manager.get_scene_list()]
        import json

        out.write_text(json.dumps(scenes))

    import json

    return [(float(a), float(b)) for a, b in json.loads(out.read_text())]
