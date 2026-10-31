"""Font resolution and text measurement.

Captions must be laid out against the *measured* width of the actual font, not a
guessed character count — otherwise a 96px display face silently overflows the
frame. Everything here answers one question: how many pixels is this string?
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

# Family names that map to shorter file stems (mainly Windows system fonts),
# so "Arial Black" resolves to ariblk.ttf without fontconfig.
_NAME_ALIASES = {
    "arialblack": "ariblk",
    "arialbold": "arialbd",
    "arialitalic": "ariali",
    "arial": "arial",
    "impact": "impact",
    "verdana": "verdana",
    "verdanabold": "verdanab",
    # no Helvetica on Windows; Arial is the standard substitute and is
    # wider, so measured layouts stay conservative.
    "helvetica": "arial",
    "comicsansms": "comic",
    "segoeui": "segoeui",
    "segoeuiblack": "segoeuib",
    "calibri": "calibri",
    "calibrilight": "calibril",
    "timesnewroman": "times",
    "georgia": "georgia",
    "trebuchetms": "trebuc",
}

_FONT_DIRS = (
    "C:/Windows/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/System/Library/Fonts",
    "/Library/Fonts",
    Path.home() / "Library/Fonts",
    "/usr/share/fonts",
)


@lru_cache(maxsize=64)
def resolve(font_name: str) -> Path | None:
    """Best-effort font file for a family name, via fontconfig then by filename."""
    try:
        proc = subprocess.run(
            ["fc-match", "-f", "%{file}", font_name],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and (out := proc.stdout.strip()):
            p = Path(out)
            if p.is_file() and font_name.split()[0].lower() in p.name.lower():
                return p
            # fontconfig always returns *something*; only trust a real family hit.
            if p.is_file() and p.name.lower().startswith(font_name.lower().replace(" ", "")):
                return p
    except (OSError, subprocess.SubprocessError):
        pass

    wanted = font_name.lower().replace(" ", "").replace("-", "")
    for d in _FONT_DIRS:
        root = Path(d)
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.ttf")) + sorted(root.glob("*.otf")) + sorted(root.glob("*.ttc")):
            stem = p.stem.lower().replace(" ", "").replace("-", "")
            if stem == wanted or stem.startswith(wanted) or stem == _NAME_ALIASES.get(wanted):
                return p
    return None


class Measurer:
    """Pixel width of a string at a given font size.

    Falls back to an approximation if the font file is unreadable, so layout is
    always correct-ish rather than crashing on a missing font.
    """

    APPROX_EM = 0.62  # mean advance width in em for a heavy sans

    def __init__(self, font_path: Path | None, size: int) -> None:
        self.size = size
        self.path = font_path
        self._font = None
        self._cache: dict[str, float] = {}
        if font_path is not None:
            try:
                from PIL import ImageFont

                self._font = ImageFont.truetype(str(font_path), size)
            except (OSError, ImportError):
                self._font = None

    @property
    def exact(self) -> bool:
        return self._font is not None

    def width(self, text: str) -> float:
        if not text:
            return 0.0
        if (cached := self._cache.get(text)) is not None:
            return cached
        if self._font is not None:
            try:
                w = float(self._font.getlength(text))
            except Exception:  # pragma: no cover - defensive
                w = self.APPROX_EM * self.size * len(text)
        else:
            w = self.APPROX_EM * self.size * len(text)
        self._cache[text] = w
        return w
