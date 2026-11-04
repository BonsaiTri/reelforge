"""Word-level captions: cue segmentation, ASS/SSA layout, SRT sidecar.

ASS is the canonical artifact (it opens in Resolve, Kdenlive, OpenReel, mpv).
Burn-in is libass via ffmpeg; the karaoke highlight uses ASS `\\k` timings, so no
per-frame raster work is needed.

Layout is measured, not guessed: line breaking packs words until the *rendered*
pixel width exceeds the safe area for the resolved font at the final size.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from .transcribe import Word

PRESET_DIR = Path(__file__).resolve().parent.parent / "presets"

SENTENCE_END = ".!?…。！？"
CJK_RE = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")


# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Style:
    name: str = "shorts-punchy"
    font: str = "Arial Black"
    font_ratio: float = 0.042      # font size as fraction of frame height
    primary: str = "#FFFFFF"       # spoken word
    secondary: str = "#FFFFFF"     # not-yet-spoken word
    secondary_alpha: int = 0x66    # ASS alpha, 00 opaque .. FF invisible
    outline_color: str = "#000000"
    back_color: str = "#000000"
    back_alpha: int = 0x80
    outline: float = 0.050         # as fraction of font size
    shadow: float = 0.0
    bold: bool = True
    italic: bool = False
    uppercase: bool = False
    border_style: int = 1          # 1 = outline+shadow, 3 = opaque box
    alignment: int = 2             # numpad: 2 = bottom centre
    margin_v_ratio: float = 0.110
    margin_h_ratio: float = 0.055
    max_lines: int = 2
    max_chars: int = 90            # hard safety cap, width does the real work
    max_dur: float = 2.8           # per cue
    min_dur: float = 0.65
    gap_split: float = 0.42        # silence that forces a new cue
    hold: float = 0.10             # extra tail after last word
    fade_ms: int = 60
    karaoke: bool = True

    @classmethod
    def load(cls, name: str | Path | None = None, *, default: str = "shorts-punchy") -> "Style":
        """Load a preset by file path, or by name from the bundled presets."""
        p = Path(str(name or default)).expanduser()
        if not p.is_file():
            p = PRESET_DIR / f"{name or default}"
            if not p.suffix:
                p = p.with_suffix(".json")
        if not p.is_file():
            available = ", ".join(sorted(q.stem for q in PRESET_DIR.glob("*.json")))
            raise FileNotFoundError(f"style preset not found: {name or default} (available: {available})")
        data = json.loads(p.read_text())
        known = set(cls.__dataclass_fields__)
        if unknown := set(data) - known:
            raise ValueError(f"unknown keys in {p.name}: {', '.join(sorted(unknown))}")
        return cls(**data)


def _ass_color(hex_rgb: str, alpha: int = 0x00) -> str:
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{bb.upper()}{gg.upper()}{rr.upper()}"


# --------------------------------------------------------------------------
# layout
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    px: int
    py: int
    font_size: int
    outline: float
    shadow: float
    margin_h: int
    margin_v: int
    measurer: Measurer = field(compare=False, repr=False)

    @property
    def safe_width(self) -> int:
        return max(1, self.px - 2 * self.margin_h)

    @property
    def exact(self) -> bool:
        return self.measurer.exact


def layout_for(style: Style, play_res: tuple[int, int]) -> Layout:
    px, py = play_res
    font_size = max(8, round(style.font_ratio * py))
    return Layout(
        px=px,
        py=py,
        font_size=font_size,
        outline=round(style.outline * font_size, 1),
        shadow=round(style.shadow * font_size, 1),
        margin_h=round(style.margin_h_ratio * px),
        margin_v=round(style.margin_v_ratio * py),
        measurer=Measurer(resolve(style.font), font_size),
    )


def _display(text: str, style: Style) -> str:
    return text.upper() if style.uppercase else text


# --------------------------------------------------------------------------
# cues
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Cue:
    words: tuple[Word, ...]
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def _is_cjk(words) -> bool:
    return any(CJK_RE.search(w.text) for w in words)


def _sep(words) -> str:
    return "" if _is_cjk(words) else " "


def _seg(style: Style, lay: Layout) -> float:
    """Pixel budget for one cue across all its lines."""
    return lay.safe_width * max(1, style.max_lines) * 0.94


def _ends_sentence(text: str) -> bool:
    return bool(text) and text[-1] in SENTENCE_END


def _join_display(words, style: Style) -> str:
    return _sep(words).join(_display(w.text, style) for w in words)


def _runs(words, style: Style) -> list[list[Word]]:
    """Hard phrase boundaries: sentence punctuation, or a real pause."""
    if not words:
        return []
    runs: list[list[Word]] = [[words[0]]]
    for w in words[1:]:
        prev = runs[-1][-1]
        if (w.start - prev.end) >= style.gap_split or _ends_sentence(prev.text):
            runs.append([w])
        else:
            runs[-1].append(w)
    return runs


def _split_run(run: list[Word], style: Style, lay: Layout) -> list[list[Word]]:
    """Split a phrase into k roughly equal chunks that fit the pixel budget.

    Greedy filling produces orphan tails ('timing.'); balancing by measured width
    and duration gives k even chunks instead.
    """
    if len(run) <= 1:
        return [run]

    budget = _seg(style, lay)
    total_w = lay.measurer.width(_join_display(run, style))
    dur = run[-1].end - run[0].start
    k = max(1, math.ceil(total_w / budget), math.ceil(dur / max(0.1, style.max_dur) * 0.98))
    k = min(k, len(run))
    if k <= 1:
        return [run]

    sep_w = lay.measurer.width(_sep(run))
    cum: list[float] = []
    acc = 0.0
    for w in run:
        acc += lay.measurer.width(_display(w.text, style)) + sep_w
        cum.append(acc)

    groups: list[list[Word]] = []
    start = 0
    n = len(run)
    for i in range(1, k):
        target = total_w * i / k
        lo, hi = start + 1, n - (k - i)
        if lo > hi:
            break
        cut = min(range(lo, hi + 1), key=lambda j: abs(cum[j - 1] - target))
        groups.append(run[start:cut])
        start = cut
    groups.append(run[start:])
    return groups


def _segment(words, style: Style, lay: Layout) -> list[list[Word]]:
    groups: list[list[Word]] = []
    for run in _runs(words, style):
        groups.extend(_split_run(run, style, lay))
    return groups


def _rebalance(groups: list[list[Word]], style: Style, lay: Layout) -> list[list[Word]]:
    """Merge micro-cues and extend short ones so nothing flashes on screen."""
    budget = _seg(style, lay)
    out: list[list[Word]] = []
    for g in groups:
        if not out:
            out.append(g)
            continue
        prev = out[-1]
        prev_dur = prev[-1].end - prev[0].start
        gap = g[0].start - prev[-1].end
        merged = prev + g
        text = _join_display(merged, style)
        # Absorb orphan cues too, even if the phrase was long -- but never past budget.
        orphan = len(g) <= 2 and len(prev) >= 3
        if (
            (prev_dur < style.min_dur or orphan)
            and gap < 0.30
            and lay.measurer.width(text) <= budget
            and (g[-1].end - prev[0].start) <= style.max_dur * 1.25
        ):
            out[-1] = merged
        else:
            out.append(g)
    return out


def build_cues(words, style: Style | None = None, play_res: tuple[int, int] = (1920, 1080)) -> list[Cue]:
    style = style or Style.load()
    lay = layout_for(style, play_res)

    # Punctuation-only tokens never stand alone.
    cleaned: list[Word] = []
    for w in words:
        if not w.text or all(c in ".,;:!?…-" for c in w.text):
            if cleaned:
                p = cleaned[-1]
                cleaned[-1] = Word(p.text + w.text, p.start, max(p.end, w.end), p.prob)
            continue
        cleaned.append(w)

    groups = _rebalance(_segment(cleaned, style, lay), style, lay)

    cues: list[Cue] = []
    for i, g in enumerate(groups):
        start = g[0].start
        end = g[-1].end + style.hold
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0].start - 0.02)
        if end - start < style.min_dur:
            limit = groups[i + 1][0].start - 0.02 if i + 1 < len(groups) else start + style.min_dur
            end = min(max(end, start + style.min_dur), max(limit, start + 0.20))
        if cues and start < cues[-1].end:
            start = cues[-1].end
        if end > start:
            cues.append(Cue(tuple(g), start, end))
    return cues


# --------------------------------------------------------------------------
# line breaking (measured)
# --------------------------------------------------------------------------
def _split_lines(words: tuple[Word, ...], style: Style, lay: Layout) -> list[list[int]]:
    n = len(words)
    sep = _sep(words)
    texts = [_display(w.text, style) for w in words]

    if n <= 1:
        return [list(range(n))]

    lines: list[list[int]] = []
    cur: list[int] = []
    cur_w = 0.0
    for i, t in enumerate(texts):
        tw = lay.measurer.width(t)
        add = tw + (lay.measurer.width(sep) if cur else 0.0)
        if cur and cur_w + add > lay.safe_width:
            lines.append(cur)
            cur, cur_w = [i], tw
        else:
            cur.append(i)
            cur_w += add
    lines.append(cur)

    # Too many lines: rebalance by splitting the total width evenly.
    while len(lines) > max(1, style.max_lines):
        lines[-2].extend(lines.pop())
    if len(lines) > 1 and len(lines) == style.max_lines:
        _balance(lines, texts, sep, lay)
    return lines


def _balance(lines: list[list[int]], texts: list[str], sep: str, lay: Layout) -> None:
    """Shift edge words from the longest line to a short neighbour.

    Every move is re-checked against the safe width: balancing must never be able
    to push a line out of frame (that was a real overflow bug).
    """
    def width(line: list[int]) -> float:
        return lay.measurer.width(sep.join(texts[i] for i in line))

    for _ in range(4):
        widths = [width(line) for line in lines]
        hi = widths.index(max(widths))
        lo = widths.index(min(widths))
        if hi == lo or abs(hi - lo) != 1:
            return
        if max(widths) - min(widths) < lay.safe_width * 0.18:
            return
        if len(lines[hi]) < 2:
            return

        donor = lines[hi][:-1] if hi < lo else lines[hi][1:]
        if hi < lo:
            receiver = [lines[hi][-1], *lines[lo]]
        else:
            receiver = [*lines[lo], lines[hi][0]]

        if width(receiver) > lay.safe_width:
            return
        lines[hi][:] = donor
        lines[lo][:] = receiver


# --------------------------------------------------------------------------
# emitters
# --------------------------------------------------------------------------
def _ts_ass(t: float) -> str:
    total = int(round(max(0.0, t) * 100))
    h, rem = divmod(total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ts_srt(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _esc(text: str) -> str:
    return text.replace("{", "(").replace("}", ")").replace("\n", " ")


def to_ass(
    cues: list[Cue],
    style: Style | None = None,
    *,
    play_res: tuple[int, int] = (1920, 1080),
    title: str = "ReelForge",
) -> str:
    style = style or Style.load()
    lay = layout_for(style, play_res)

    head = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",            # smart wrap as a safety net inside margins
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {lay.px}",
        f"PlayResY: {lay.py}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: {name},{font},{size},{primary},{secondary},{outline_c},{back_c},"
        "{bold},{italic},0,0,100,100,0,0,{bs},{outline},{shadow},{align},"
        "{ml},{mr},{mv},1".format(
            name=style.name,
            font=style.font,
            size=lay.font_size,
            primary=_ass_color(style.primary, 0x00),
            secondary=_ass_color(style.secondary, style.secondary_alpha),
            outline_c=_ass_color(style.outline_color, 0x00),
            back_c=_ass_color(style.back_color, style.back_alpha),
            bold=-1 if style.bold else 0,
            italic=-1 if style.italic else 0,
            bs=style.border_style,
            outline=lay.outline,
            shadow=lay.shadow,
            align=style.alignment,
            ml=lay.margin_h,
            mr=lay.margin_h,
            mv=lay.margin_v,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for cue in cues:
        lines = _split_lines(cue.words, style, lay)
        sep = _sep(cue.words)
        rendered: list[str] = []
        for line in lines:
            parts: list[str] = []
            for j, idx in enumerate(line):
                w = cue.words[idx]
                txt = _esc(_display(w.text, style))
                tail = sep if j < len(line) - 1 else ""
                if style.karaoke:
                    cs = max(1, int(round(w.duration * 100)))
                    parts.append(rf"{{\k{cs}}}{txt}{tail}")
                else:
                    parts.append(f"{txt}{tail}")
            rendered.append("".join(parts))

        text = r"\N".join(rendered)
        if style.fade_ms > 0:
            text = rf"{{\fad({style.fade_ms},{style.fade_ms})}}" + text
        events.append(f"Dialogue: 0,{_ts_ass(cue.start)},{_ts_ass(cue.end)},{style.name},,0,0,0,,{text}")

    return "\n".join(head + events) + "\n"


def to_srt(cues: list[Cue], style: Style | None = None, play_res: tuple[int, int] = (1920, 1080)) -> str:
    style = style or Style.load()
    srt_style = replace(style, max_lines=2, karaoke=False)
    lay = layout_for(srt_style, play_res)
    blocks = []
    for i, cue in enumerate(cues, 1):
        lines = _split_lines(cue.words, srt_style, lay)
        sep = _sep(cue.words)
        body = "\n".join(sep.join(_display(cue.words[j].text, srt_style) for j in line) for line in lines)
        blocks.append(f"{i}\n{_ts_srt(cue.start)} --> {_ts_srt(cue.end)}\n{body}\n")
    return "\n".join(blocks)


def to_plain(cues: list[Cue]) -> str:
    return "\n".join(c.text for c in cues) + "\n"


def to_titles_ass(
    sections,
    *,
    play_res: tuple[int, int],
    font: str = "Helvetica",
    size_ratio: float = 0.040,
    color: str = "#FFFFFF",
    box_alpha: int = 0x99,
    margin_ratio: float = 0.070,
    height_ratio: float = 0.66,
    title: str = "ReelForge chapters",
) -> str:
    """Chapter cards as ASS, so long-form edits get lower-thirds without a
    compositor. Rendered as a second libass pass over the same frame."""
    px, py = play_res
    size = max(10, round(size_ratio * py))
    x = round(margin_ratio * px)
    y = round(height_ratio * py)

    head = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {px}",
        f"PlayResY: {py}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Section,{font},{size},{_ass_color(color, 0x00)},{_ass_color(color, 0x00)},"
        f"{_ass_color('#000000', box_alpha)},{_ass_color('#000000', box_alpha)},"
        f"-1,0,0,0,100,100,0,0,3,{round(size * 0.34, 1)},0,7,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events = [
        f"Dialogue: 1,{_ts_ass(s.at)},{_ts_ass(s.at + s.duration)},Section,,0,0,0,,"
        rf"{{\an7\pos({x},{y})\fad(180,180)}}{_esc(s.title.upper())}"
        for s in sections
    ]
    return "\n".join(head + events) + "\n"


def remap(cues: list[Cue], segments: list[tuple[float, float]]) -> list[Cue]:
    """Project cues from source time onto a concatenated timeline.

    Needed as soon as clips are cut and rejoined: an ASS file carries absolute
    times, so every cue inside a clip has to be shifted by that clip's offset in
    the finished edit.
    """
    out: list[Cue] = []
    acc = 0.0
    for seg_start, seg_end in segments:
        seg_len = max(0.0, seg_end - seg_start)
        for cue in cues:
            if cue.end <= seg_start or cue.start >= seg_end:
                continue
            words = tuple(
                Word(
                    w.text,
                    acc + max(0.0, w.start - seg_start),
                    acc + min(seg_len, w.end - seg_start),
                    w.prob,
                )
                for w in cue.words
                if w.end > seg_start and w.start < seg_end
            )
            if not words:
                continue
            start = acc + max(0.0, cue.start - seg_start)
            end = acc + min(seg_len, cue.end - seg_start)
            if end <= start:
                continue
            out.append(Cue(words, start, end))
        acc += seg_len
    return out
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
    substitute: Path | None = None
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
            # Keep the substitute as a last resort: the ASS renderer resolves
            # the family through fontconfig too, so this is the file the user
            # actually sees - strictly better than the em approximation.
            if p.is_file():
                substitute = p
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
    return substitute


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
