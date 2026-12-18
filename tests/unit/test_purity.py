"""Purity gate (engine.purity) — ported from hyper-video core/purity.py.

Offline: the marker list and scrub rules are pure string logic. The EDL lint
(`scan_edl`) is duck-typed, so SimpleNamespace stands in for a real Edl.
"""

from __future__ import annotations

from types import SimpleNamespace

from reelforge.engine import purity


def _clean_edl():
    return SimpleNamespace(
        hook="The clutch at minute 89 was insane",
        title="Best moments of the final",
        rationale="kept the highest-energy windows",
        clips=[SimpleNamespace(text="What a save!", why="peak energy"),
               SimpleNamespace(text="", why="")],
        sections=[SimpleNamespace(title="The equaliser")],
    )


# --- markers ----------------------------------------------------------------
def test_marker_list_is_the_hyper_video_set():
    # drift guard: the port must keep hyper-video's exact marker list
    assert "review notes" in purity.INTERNAL_MARKERS
    assert "bookend" in purity.INTERNAL_MARKERS
    assert "needs confirmation" in purity.INTERNAL_MARKERS
    assert len(purity.INTERNAL_MARKERS) == 17


def test_contains_marker_is_case_insensitive():
    assert purity.contains_marker("Needs Confirmation pending")
    assert not purity.contains_marker("the final was clean")


# --- copy scrubbing ------------------------------------------------------------
def test_sanitize_copy_drops_review_clauses():
    assert purity.sanitize_copy("Winner (review notes, needs verification)") == "Winner"
    assert purity.sanitize_copy("Winner (review notes, crowd shot)") == "Winner (crowd shot)"


def test_sanitize_copy_leaves_clean_text_byte_identical():
    clean = "Title  with   deliberate   spacing"
    assert purity.sanitize_copy(clean) == clean


def test_sanitize_note_nulls_marked_notes():
    assert purity.sanitize_note("needs confirmation before approval") is None
    assert purity.sanitize_note("fade in over 300ms") == "fade in over 300ms"
    assert purity.sanitize_note(None) is None


def test_sanitize_scene_walks_nested_fields():
    scene = {"id": "s1", "big": "Status (confirm support)", "note": "spoken idea",
             "items": ["clean item", "peak moment (rules of thumb)"]}
    out, stripped = purity.sanitize_scene(scene)
    assert out["big"] == "Status"
    assert out["note"] is None
    # scrubbing strips PARENTHESIZED disclosures only; bare marker text is
    # flagged by scan_manifest_scenes, not silently rewritten
    assert out["items"] == ["clean item", "peak moment"]
    assert set(stripped) == {"big", "note", "items"}


def test_scan_manifest_scenes_reports_offenders():
    scenes = [{"id": "a", "title": "Clean title"},
              {"id": "b", "text": "needs verification: check repo tag"}]
    offenders = purity.scan_manifest_scenes(scenes)
    assert len(offenders) == 1
    assert "b.text" in offenders[0]


# --- ReelForge EDL lint -------------------------------------------------------
def test_scan_edl_clean_is_empty():
    assert purity.scan_edl(_clean_edl()) == []


def test_scan_edl_catches_markers_in_every_field():
    edl = _clean_edl()
    edl.hook = "The opener (review notes inside)"
    edl.clips[0].text = "Goal! (needs confirmation)"
    edl.sections[0].title = "Finale — spoken idea"
    offenders = purity.scan_edl(edl)
    assert len(offenders) == 3
    assert any(o.startswith("hook:") for o in offenders)
    assert any(o.startswith("clip[0].text:") for o in offenders)
    assert any(o.startswith("section[0].title:") for o in offenders)


def test_sanitize_edl_scrubs_in_place():
    edl = _clean_edl()
    edl.rationale = "kept peaks (bookend with the intro)"
    stripped = purity.sanitize_edl(edl)
    assert stripped == ["rationale"]
    assert edl.rationale == "kept peaks"
    assert purity.scan_edl(edl) == []


def test_scan_edl_tolerates_missing_fields():
    # duck-typed: an EDL without hook/title/sections must not explode
    edl = SimpleNamespace(clips=[SimpleNamespace(text="clean")], sections=[])
    assert purity.scan_edl(edl) == []
