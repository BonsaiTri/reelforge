"""Build metadata for ReelForge."""
import json
import os
import re
import sys

from reelforge import __version__

_SHA_RE = re.compile(r"[0-9a-f]{12,64}")


def get_build_info() -> dict[str, object]:
    """Return version, commit, dirty, build_id; safe fallback on any issue."""
    fb: dict[str, object] = {"version": __version__, "commit": "unknown", "dirty": None,
                             "build_id": f"{__version__}+unknown"}
    if not getattr(sys, "frozen", False):
        return fb
    try:
        p = os.path.join(os.path.dirname(__file__), "_build_info.json")
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
        if not isinstance(d, dict):
            return fb
        v, c, dr = d.get("version"), d.get("commit"), d.get("dirty")
        if v != __version__ or not isinstance(c, str) \
                or not _SHA_RE.fullmatch(c) or not isinstance(dr, bool):
            return fb
    except (OSError, ValueError, UnicodeError):
        return fb
    bid = f"{__version__}+{c}" + (".dirty" if dr else "")
    return {"version": __version__, "commit": c, "dirty": dr, "build_id": bid}
