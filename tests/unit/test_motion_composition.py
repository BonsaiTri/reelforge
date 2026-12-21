"""Tests for the motion-graphics composition builder (B31)."""

from unittest.mock import Mock

import pytest

import reelforge.engine.motion as motion_engine
from reelforge.engine.motion import (
    ASPECT_SIZES,
    PALETTES,
    MotionScene,
    MotionScript,
    _normalize_script,
    composition_html,
    pick_palette,
    prerequisites,
)

# ── 1. Validation: malformed dicts raise ValueError ──────────────────────


def test_normalize_rejects_non_dict():
    with pytest.raises(ValueError):
        _normalize_script("not a dict")


def test_normalize_rejects_short_title():
    obj = {
        "title": "ab",
        "scenes": [
            {"text": "First narration line here.", "visual": "One"},
            {"text": "Second narration line here.", "visual": "Two"},
            {"text": "Third narration line here.", "visual": "Three"},
        ],
    }
    with pytest.raises(ValueError):
        _normalize_script(obj)


def test_normalize_rejects_too_few_scenes():
    obj = {
        "title": "Valid Title Length",
        "scenes": [
            {"text": "Only one scene here.", "visual": "Solo"},
            {"text": "Two scenes total ok.", "visual": "Pair"},
        ],
    }
    with pytest.raises(ValueError):
        _normalize_script(obj)


# ── 2. Valid script: HTML escaping in composition output ────────────────


def test_composition_escapes_html_in_text():
    scenes = [
        MotionScene(text="Opening narration line.", visual="Title Card", kind="title", duration=2.0),
        MotionScene(text="Middle narration line.", visual="<i>Some words</i>", kind="beat", duration=3.0),
        MotionScene(text="Closing narration line.", visual="End card", kind="outro", duration=4.0),
    ]
    script = MotionScript(title="<b>Hi & Bye</b>", scenes=scenes)
    html_out = composition_html(script, 1920, 1080, palette_key="ink")

    # Raw unescaped markup must not appear
    assert "<b>Hi & Bye</b>" not in html_out
    assert "<i>Some words</i>" not in html_out

    # Escaped forms must be present
    assert "&lt;b&gt;Hi &amp; Bye&lt;/b&gt;" in html_out
    assert "&lt;i&gt;Some words&lt;/i&gt;" in html_out


# ── 3. All ASPECT_SIZES produce correct data-width / data-height ────────


@pytest.mark.parametrize("aspect,expected", list(ASPECT_SIZES.items()))
def test_aspect_sizes_in_composition(aspect, expected):
    w, h = expected
    scenes = [
        MotionScene(text="First scene narration.", visual="Title Card", kind="title", duration=2.0),
        MotionScene(text="Second scene narration.", visual="Middle Beat", kind="beat", duration=3.0),
        MotionScene(text="Third scene narration.", visual="Outro Card", kind="outro", duration=4.0),
    ]
    script = MotionScript(title="Aspect Test Film", scenes=scenes)
    html_out = composition_html(script, w, h, palette_key="ink")

    assert f'data-width="{w}"' in html_out
    assert f'data-height="{h}"' in html_out


# ── 4. Scene offsets and total duration ─────────────────────────────────


@pytest.mark.parametrize('size', ASPECT_SIZES.values())
def test_visible_text_is_only_the_copy_even_at_the_bookends(size):
    import re

    script = MotionScript(title='Tides in 24 hours', scenes=[
        MotionScene(text='The water rises.', visual='Tides', kind='title', duration=2),
        MotionScene(text='The water falls.', visual='Low tide', kind='beat', duration=2),
        MotionScene(text='Watch it return.', visual='12 hours later', kind='outro', duration=2),
    ])
    page = composition_html(script, *size, palette_key='ink')
    sections = re.findall(r'<section\b[^>]*>(.*?)</section>', page, re.S)
    assert [' '.join(re.sub('<[^>]+>', ' ', s).split()) for s in sections] == [
        'Tides in 24 hours The water rises.', 'Low tide The water falls.',
        '12 hours later Watch it return.',
    ]
    assert '.kicker' not in page


def test_scene_offsets_and_total_duration():
    scenes = [
        MotionScene(text="First scene narration.", visual="Title Card", kind="title", duration=2.0),
        MotionScene(text="Second scene narration.", visual="Middle Beat", kind="beat", duration=3.0),
        MotionScene(text="Third scene narration.", visual="Outro Card", kind="outro", duration=4.0),
    ]
    script = MotionScript(title="Timing Test Film", scenes=scenes)
    html_out = composition_html(script, 1920, 1080, palette_key="ink")

    # Scene 0: starts at 0, duration 2s
    assert 'id="s0"' in html_out
    assert 'data-start="0.000"' in html_out
    assert 'data-duration="2.000"' in html_out

    # Scene 1: starts at 2s, duration 3s
    assert 'id="s1"' in html_out
    assert 'data-start="2.000"' in html_out
    assert 'data-duration="3.000"' in html_out

    # Scene 2: starts at 5s, duration 4s
    assert 'id="s2"' in html_out
    assert 'data-start="5.000"' in html_out
    assert 'data-duration="4.000"' in html_out

    # Root total = 9s
    assert 'data-duration="9.000"' in html_out


# ── 5. Deterministic palette selection ───────────────────────────────────


def test_pick_palette_deterministic():
    seed = "Docker in 5 Minutes"
    results = [pick_palette(None, seed) for _ in range(5)]
    assert len(set(results)) == 1

    assert pick_palette("auto", seed) == pick_palette(None, seed)
    assert pick_palette("ink", "anything") == "ink"

    for s in ["a", "b", "c", "Docker", "42"]:
        assert pick_palette(None, s) in PALETTES


# ── 6. Prerequisites caching ─────────────────────────────────────────────


def test_prerequisites_cached(monkeypatch):
    from reelforge.engine import network

    motion_engine._reset_prerequisites_cache()
    # RF-19: the npx probe only runs in external mode; pin that so this test
    # keeps exercising the cache, not the offline gate.
    monkeypatch.setattr(network, "current_mode", lambda: network.NetworkMode.EXTERNAL)
    monkeypatch.setattr("reelforge.engine.motion._npx", lambda: "C:/fake/npx.CMD")

    counter = {"calls": 0}

    def fake_run(*args, **kwargs):
        counter["calls"] += 1
        import types
        return types.SimpleNamespace(returncode=0, stdout="0.10.49\n", stderr="")

    monkeypatch.setattr(motion_engine.subprocess, "run", fake_run)

    r1 = prerequisites()
    r2 = prerequisites()

    assert counter["calls"] == 1
    assert r1 == (True, "hyperframes 0.10.49 via C:/fake/npx.CMD")
    assert r2 == r1


def test_prerequisites_offline_gate_no_npx(monkeypatch):
    """RF-19: outside external mode the npx fetch is refused unless provisioned."""
    from reelforge.engine import network

    motion_engine._reset_prerequisites_cache()
    monkeypatch.setattr(network, "current_mode", lambda: network.NetworkMode.STRICT_OFFLINE)
    monkeypatch.setattr(motion_engine, "_hyperframes_provisioned", lambda: False)
    monkeypatch.setattr("reelforge.engine.motion._npx", lambda: "C:/fake/npx.CMD")

    def _explode(*a, **k):
        raise AssertionError("npx must not be probed outside external mode")

    monkeypatch.setattr(motion_engine.subprocess, "run", _explode)
    ok, detail = motion_engine.prerequisites()
    assert ok is False
    assert "not provisioned" in detail


def test_prerequisites_offline_gate_provisioned(monkeypatch):
    """RF-19: provisioned hyperframes is usable without any network."""
    from reelforge.engine import network

    motion_engine._reset_prerequisites_cache()
    monkeypatch.setattr(network, "current_mode", lambda: network.NetworkMode.APPROVED_LAN)
    monkeypatch.setattr(motion_engine, "_hyperframes_provisioned", lambda: True)
    monkeypatch.setattr("reelforge.engine.motion._npx", lambda: "C:/fake/npx.CMD")

    def _explode(*a, **k):
        raise AssertionError("provisioned path must not invoke npx")

    monkeypatch.setattr(motion_engine.subprocess, "run", _explode)
    ok, detail = motion_engine.prerequisites()
    assert ok is True
    assert "provisioned locally" in detail


def test_pick_palette_explicit_style_wins():
    assert pick_palette("paper", "fire volcano", "warm sunset") == "paper"


def test_pick_palette_inferred_from_theme():
    assert pick_palette(None, "tides of the moon", "warm desert sunset") == "ember"
    assert pick_palette(None, "a film about the ocean", "") == "teal"
    assert pick_palette(None, "", "vintage paper editorial") == "paper"
    assert pick_palette(None, "a cosmic journey", "") == "violet"


def test_pick_palette_no_hint_is_deterministic():
    assert pick_palette(None, "xyzzy", "") == pick_palette(None, "xyzzy", "")
    assert pick_palette(None, "xyzzy", "") in PALETTES


def test_generate_script_injects_theme():
    from reelforge.engine.motion import generate_script

    llm = Mock()
    generate_script("tides of the moon", llm, target_seconds=30.0, theme="warm desert sunset")
    user = llm.json.call_args.args[0][-1]["content"]
    assert "Theme and design direction: warm desert sunset" in user
