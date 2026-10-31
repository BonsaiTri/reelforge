"""Layout regression tests.

The bug these exist for: captions looked fine in a 46-character ASS file and then
overflowed the frame, because line breaking used a character count instead of the
measured width of the actual font at the actual size.
"""

from __future__ import annotations

import unittest

from reelforge.engine.captions import (
    Style,
    _display,
    _sep,
    _split_lines,
    build_cues,
    layout_for,
    to_ass,
)
from reelforge.engine.transcribe import Word

SPEECH = (
    "Hey everyone welcome back to the channel today I am going to show you three "
    "ways to make your captions look incredible first we need clean audio second we "
    "need accurate word timing and third we need a style that actually pops lets get "
    "into it"
).split()


def synth(words=SPEECH, rate=2.8, gap_every=None) -> list[Word]:
    """Fake ASR output at a realistic ~2.8 words/second, non-overlapping."""
    out: list[Word] = []
    t = 0.0
    for i, w in enumerate(words):
        dur = 1.0 / rate
        if gap_every and i % gap_every == 0 and i:
            t += 0.6
        out.append(Word(w, t, t + dur, 0.9))
        t += dur + 0.02
    return out


class LayoutFits(unittest.TestCase):
    """Every rendered line must fit inside the safe area, for every preset."""

    def check(self, style_name: str, play_res: tuple[int, int]) -> None:
        style = Style.load(style_name)
        lay = layout_for(style, play_res)
        self.assertTrue(lay.exact, f"font {style.font!r} could not be measured")

        cues = build_cues(synth(), style, play_res)
        self.assertGreater(len(cues), 0)

        em = lay.measurer.width("M")
        for cue in cues:
            lines = _split_lines(cue.words, style, lay)
            self.assertLessEqual(
                len(lines), style.max_lines, f"too many lines in cue: {cue.text!r}"
            )
            for line in lines:
                text = _sep(cue.words).join(_display(cue.words[j].text, style) for j in line)
                width = lay.measurer.width(text)
                self.assertLessEqual(
                    width,
                    lay.safe_width + em,  # one glyph of tolerance for kerning
                    f"line overflows {lay.safe_width}px safe area ({width:.0f}px): {text!r} "
                    f"[{style_name} @ {lay.font_size}px]",
                )

    def test_shorts_portrait(self) -> None:
        self.check("shorts-punchy", (1080, 1920))

    def test_shorts_landscape(self) -> None:
        self.check("shorts-punchy", (1920, 1080))

    def test_doc_landscape(self) -> None:
        self.check("doc-clean", (1920, 1080))

    def test_shorts_4k(self) -> None:
        self.check("shorts-punchy", (2160, 3840))

    def test_square(self) -> None:
        self.check("shorts-punchy", (1080, 1080))


class CueShape(unittest.TestCase):
    def setUp(self) -> None:
        self.style = Style.load("shorts-punchy")
        self.cues = build_cues(synth(), self.style, (1080, 1920))

    def test_monotonic_and_non_overlapping(self) -> None:
        prev_end = 0.0
        for cue in self.cues:
            self.assertGreaterEqual(cue.start, prev_end - 1e-6, "cues overlap")
            self.assertGreater(cue.end, cue.start, "zero-length cue")
            prev_end = cue.end

    def test_no_orphan_tails(self) -> None:
        """A 1-2 word cue is a sign the splitter clipped a phrase badly."""
        for cue in self.cues[:-1]:
            self.assertGreaterEqual(len(cue.words), 3, f"orphan cue: {cue.text!r}")

    def test_covers_all_words(self) -> None:
        rendered = set(w.text for c in self.cues for w in c.words)
        self.assertEqual(rendered, set(SPEECH))

    def test_durations_within_bounds(self) -> None:
        for cue in self.cues:
            self.assertLessEqual(cue.duration, self.style.max_dur * 1.30, cue.text)
            self.assertGreaterEqual(cue.duration, self.style.min_dur - 1e-6, cue.text)


class AssOutput(unittest.TestCase):
    def test_header_matches_play_res(self) -> None:
        style = Style.load("shorts-punchy")
        ass = to_ass(build_cues(synth(), style, (1080, 1920)), style, play_res=(1080, 1920))
        self.assertIn("PlayResX: 1080", ass)
        self.assertIn("PlayResY: 1920", ass)
        self.assertIn("Style: shorts-punchy,Arial Black,", ass)

    def test_karaoke_timing_present(self) -> None:
        style = Style.load("shorts-punchy")
        ass = to_ass(build_cues(synth(), style, (1080, 1920)), style, play_res=(1080, 1920))
        self.assertIn(r"{\k", ass)

    def test_braces_escaped(self) -> None:
        style = Style.load("shorts-punchy")
        words = [Word("hi{evil}", 0.0, 1.0), Word("there", 1.0, 2.0), Word("friend", 2.0, 3.0)]
        ass = to_ass(build_cues(words, style, (1080, 1920)), style, play_res=(1080, 1920))
        self.assertNotIn("{evil}", ass)


class StyleLoading(unittest.TestCase):
    def test_unknown_preset_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            Style.load("does-not-exist")

    def test_bundled_presets_load(self) -> None:
        for name in ("shorts-punchy", "doc-clean"):
            self.assertIsInstance(Style.load(name), Style)


if __name__ == "__main__":
    unittest.main(verbosity=2)
