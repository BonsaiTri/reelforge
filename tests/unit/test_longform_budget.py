from types import SimpleNamespace

from reelforge.engine import director
from reelforge.engine import outline as outline_mod
from reelforge.engine.trim import Span
from reelforge.format import get


def test_plan_longform_prunes_to_target(monkeypatch):
    duration = 123.894
    target = duration * 0.70
    fmt = get("longform", target=target)

    monkeypatch.setattr(
        outline_mod, "plan",
        lambda **kw: ([SimpleNamespace(start=0, end=duration, quality=3,
                                       segments=[Span(20, 50)])], []),
    )

    media = SimpleNamespace(duration=duration, path="fake.mp4", fps_float=30.0,
                            width=1920, height=1080)

    edl = director.plan_longform(
        media=media, transcript=None, llm=None, fmt=fmt, silence=[], verbose=False,
    )

    assert len(edl.clips) == 1
    assert abs(edl.duration - target) < 0.002
    assert fmt.min_total <= edl.duration <= fmt.max_total
