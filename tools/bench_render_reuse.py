"""Offline five-run render fixture. Run via python -m tools.bench_render_reuse."""
from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from reelforge.edl import Clip, Edl
from reelforge.engine import ffmpeg as ff
from reelforge.engine.cache import Cache
from reelforge.engine.render import render_edl


def measure(root: Path) -> dict:
    source = root / 'fixture.mp4'
    ff.ffmpeg(['-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=30:d=4', '-c:v', 'libx264', str(source)])
    clips = tuple(Clip(start=i / 2, end=(i + 1) / 2) for i in range(8))
    samples = {}
    for run in range(5):
        cache = Cache(root / str(run))
        for label, sequence in [('cold', clips), ('warm', clips), ('reorder', clips[::-1])]:
            edl = Edl(source={'width': 320, 'height': 180, 'has_audio': False}, clips=sequence)
            out = root / 'export.mp4'
            with patch.object(ff, 'ffprobe', wraps=ff.ffprobe) as probe, patch.object(
                ff, 'ffmpeg', wraps=ff.ffmpeg
            ) as encode:
                start = time.perf_counter()
                render_edl(source=source, edl=edl, out=out, cache=cache, target_lufs=None)
                seconds = time.perf_counter() - start
            assert abs(float(ff.ffprobe(out)['format']['duration']) - 4) < 0.1
            samples.setdefault(label, []).append((seconds, probe.call_count, encode.call_count))
    keys = ('seconds', 'ffprobe', 'ffmpeg')
    return {
        label: dict(zip(keys, map(statistics.median, zip(*rows, strict=True)), strict=True))
        for label, rows in samples.items()
    }


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(measure(Path(tmp)), indent=2))
