"""Rendered-copy purity: review-room notes must never reach on-screen text.

Ported from hyper-video's ``production/core/purity.py`` (BonsaiTri/hyper-video)
so both projects share ONE marker list and ONE set of scrub rules — the marker
list is the single source of truth for the review-room leak class (2026-12-07:
AMD confirmation status, spoken-syntax mapping notes and repo/tag reminders
resurfaced on screen because SCENE ``note:``/copy fields doubled as a
review-room scratchpad and hand-edited manifests regenerated dirty).

ReelForge additions on top of the port:
  * ``scan_edl(edl)`` — the EDL equivalent of hyper-video's
    ``scan_manifest_scenes()``: lints every on-screen text field of a validated
    EDL (hook, title, rationale, per-clip text/why, section titles). The QA
    gate (engine.qa) runs this before a render is cleared to ship.
  * ``sanitize_edl(edl)`` — in-place scrub of the same fields, for callers
    that want to CLEAN an EDL rather than just lint it.

Rules (identical to hyper-video, validated there byte-for-byte):
  * copy fields: a parenthesised clause containing a marker is dropped; if a
    clause list empties, the whole parenthesised segment is dropped.
  * ``note`` fields: a note carrying ANY marker is production guidance, not
    viewer copy — it becomes None.
"""
from __future__ import annotations

import re

# Review-room markers: text fragments that identify editorial/meta content.
# KEEP IN SYNC WITH hyper-video production/core/purity.py — the rf_bridge in
# hyper-video cross-checks the union of both lists, and tests import from here.
INTERNAL_MARKERS = (
    "review notes",
    "review-notes",
    "before approval",
    "confirm support",
    "needs confirmation",
    "needs verification",
    "from script;",
    "not verified here",
    "not measured benchmarks",
    "explicitly an example",
    "rules of thumb",
    "deliberately not shown",
    "spoken idea",
    "fabricated terminal output",
    "spoken \"",
    "phrasing lives",
    "bookend",
)

RENDERED_FIELDS = ("big", "sub", "heading", "note", "title", "body", "text",
                   "item", "label", "left", "right")

_PAREN_RE = re.compile(r"\(([^()]*)\)")


def contains_marker(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in INTERNAL_MARKERS)


def _clause_is_review(clause: str) -> bool:
    low = clause.lower()
    return any(m in low for m in INTERNAL_MARKERS)


def sanitize_copy(text: str) -> str:
    """Scrub review clauses out of on-screen copy; never touches clean text."""
    def repl(m: re.Match) -> str:
        clauses = [c.strip() for c in m.group(1).split(",")]
        keep = [c for c in clauses if c and not _clause_is_review(c)]
        if not keep:
            return ""
        return "(" + ", ".join(keep) + ")"

    out = _PAREN_RE.sub(repl, text)
    if out != text:
        # only normalize spacing when a clause was actually removed — clean
        # copy (incl. deliberate multi-space alignment like checklist columns)
        # must survive byte-identical
        out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def sanitize_note(text: str | None) -> str | None:
    """A note carrying a review marker is production guidance -> not rendered."""
    if text is None:
        return None
    return None if contains_marker(text) else text


def sanitize_scene(scene: dict) -> tuple[dict, list[str]]:
    """Return (scene, stripped_fields). `note` is nulled when it carries a
    marker; every other string field gets copy-scrubbed. Nested lists/dicts
    (lines, items, steps, nodes) are walked recursively."""
    stripped: list[str] = []

    def walk(value, key: str):
        if isinstance(value, str):
            if key == "note":
                cleaned = sanitize_note(value)
                if cleaned != value:
                    stripped.append(key)
                return cleaned
            cleaned = sanitize_copy(value)
            if cleaned != value:
                stripped.append(key)
            return cleaned
        if isinstance(value, list):
            return [walk(v, key) for v in value]
        if isinstance(value, dict):
            return {k: walk(v, k) for k, v in value.items()}
        return value

    out = {k: walk(v, k) for k, v in scene.items()}
    return out, stripped


def scan_manifest_scenes(scenes: list[dict]) -> list[str]:
    """Purity lint over a loaded manifest's scene dicts (emit gate + tests)."""
    offenders = []
    for scene in scenes:
        sid = scene.get("id", "?")

        def walk(value, key: str, sid: str = sid):
            if isinstance(value, str):
                if contains_marker(value):
                    offenders.append(f"scene {sid}.{key}: marker in {value[:60]!r}")
            elif isinstance(value, list):
                for v in value:
                    walk(v, key)
            elif isinstance(value, dict):
                for k, v in value.items():
                    walk(v, k)

        for k, v in scene.items():
            walk(v, k)
    return offenders


# ------------------------------------------------------------------ ReelForge EDL
def _edl_text_fields(edl) -> list[tuple[str, str]]:
    """Every on-screen text field of an Edl, as (label, text) pairs.

    Duck-typed (no import of reelforge.edl) so this module stays import-cheap
    and free of cycles; `edl` may be any object with the Edl shape.
    """
    fields: list[tuple[str, str]] = []
    for attr, label in (("hook", "hook"), ("title", "title"),
                        ("rationale", "rationale")):
        value = getattr(edl, attr, "")
        if isinstance(value, str) and value:
            fields.append((label, value))
    for i, clip in enumerate(getattr(edl, "clips", ()) or ()):
        for attr in ("text", "why"):
            value = getattr(clip, attr, "")
            if isinstance(value, str) and value:
                fields.append((f"clip[{i}].{attr}", value))
    for i, section in enumerate(getattr(edl, "sections", ()) or ()):
        value = getattr(section, "title", "")
        if isinstance(value, str) and value:
            fields.append((f"section[{i}].title", value))
    return fields


def scan_edl(edl) -> list[str]:
    """Purity lint over an EDL's on-screen text fields (QA gate + tests)."""
    offenders = []
    for label, text in _edl_text_fields(edl):
        if contains_marker(text):
            offenders.append(f"{label}: marker in {text[:60]!r}")
    return offenders


def sanitize_edl(edl) -> list[str]:
    """Scrub review clauses out of an EDL's text fields in place.

    Returns the list of field labels that were modified. `why` fields are
    director rationale (not rendered verbatim) but still scrubbed — the QA
    gate treats them as on-screen-adjacent copy.
    """
    stripped: list[str] = []
    for attr in ("hook", "title", "rationale"):
        value = getattr(edl, attr, "")
        if isinstance(value, str):
            cleaned = sanitize_copy(value)
            if cleaned != value:
                setattr(edl, attr, cleaned)
                stripped.append(attr)
    for i, clip in enumerate(getattr(edl, "clips", ()) or ()):
        for attr in ("text", "why"):
            value = getattr(clip, attr, "")
            if isinstance(value, str):
                cleaned = sanitize_copy(value)
                if cleaned != value:
                    setattr(clip, attr, cleaned)
                    stripped.append(f"clip[{i}].{attr}")
    for i, section in enumerate(getattr(edl, "sections", ()) or ()):
        value = getattr(section, "title", "")
        if isinstance(value, str):
            cleaned = sanitize_copy(value)
            if cleaned != value:
                section.title = cleaned
                stripped.append(f"section[{i}].title")
    return stripped
