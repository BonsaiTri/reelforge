"""Phase C gate: the 30 ms forced-alignment pass.

Everything here is deterministic and offline. The CTC aligner is tested against
synthetic emission sequences (no wav2vec2 download), then the whole pass is
driven through `refine_words` with an injected fake aligner so the *fallback
contract* is nailed down: a missing model, a broken audio file or a degenerate
path must never lose the transcript.
"""

from __future__ import annotations

import pytest

from conftest import write_wav

from reelforge.engine import alignment as aln
from reelforge.engine.interfaces import Word


# --------------------------------------------------------------------------
# CTC Viterbi
# --------------------------------------------------------------------------
def test_viterbi_perfect_match_finds_every_token():
    # frames: a b c -> tokens a b c on the matching frames
    path = aln.ctc_viterbi([1, 2, 3], [1, 2, 3])
    assert path == [0, 1, 2]


def test_viterbi_skips_blank_and_repeated_frames():
    # a a a (blank) b b  with targets a b
    path = aln.ctc_viterbi([1, 1, 1, 0, 2, 2], [1, 2])
    assert path is not None and len(path) == 2
    assert path[0] < path[1]


def test_viterbi_tolerates_mismatched_frames():
    """Arg-max emissions are noisy; the DP must still place the tokens."""
    path = aln.ctc_viterbi([1, 9, 2, 9, 3], [1, 2, 3])
    assert path is not None and path == sorted(path)


def test_viterbi_returns_none_on_empty_inputs():
    assert aln.ctc_viterbi([], [1, 2]) is None
    assert aln.ctc_viterbi([1, 2], []) is None


def test_viterbi_rejects_impossible_targets():
    """Ten target tokens in two frames cannot be placed — say so, don't lie."""
    assert aln.ctc_viterbi([1, 2], [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) is None


# --------------------------------------------------------------------------
# vocabulary / precision helpers
# --------------------------------------------------------------------------
def test_precision_ms_measures_boundary_gaps():
    # boundaries: 0.00 0.10 0.13 0.20 0.25 0.30 -> gaps 100/30/70/50/50 ms
    words = [Word("a", 0.0, 0.10), Word("b", 0.13, 0.20), Word("c", 0.25, 0.30)]
    assert aln.precision_ms(words) == pytest.approx(50.0)


def test_precision_ms_improves_with_tighter_timings():
    loose = [Word("a", 0.0, 0.40), Word("b", 0.80, 1.20)]
    tight = [Word("a", 0.00, 0.38), Word("b", 0.40, 0.78)]
    assert aln.precision_ms(tight) < aln.precision_ms(loose)


def test_precision_ms_of_a_single_word_is_its_duration():
    assert aln.precision_ms([Word("a", 0.0, 0.25)]) == pytest.approx(250.0)


def test_precision_ms_of_nothing_is_infinite():
    assert aln.precision_ms([]) == float("inf")


def test_clean_strips_punctuation_and_lowercases():
    assert aln._clean("Hello, World!") == "helloworld"


# --------------------------------------------------------------------------
# refine_words: graceful degradation is the contract
# --------------------------------------------------------------------------
def _words():
    return [Word("hello", 0.0, 0.25), Word("world", 0.26, 0.50)]


def test_refine_words_disabled_is_a_noop():
    words, report = aln.refine_words(_words(), "audio.wav", enabled=False)
    assert report.aligned is False
    assert report.reason == "alignment disabled"
    assert [w.text for w in words] == ["hello", "world"]


def test_refine_words_without_audio_is_a_noop():
    words, report = aln.refine_words(_words(), None)
    assert report.aligned is False and "no normalized audio" in report.reason


def test_refine_words_without_a_model_keeps_the_transcript(monkeypatch):
    monkeypatch.setattr(aln.Wav2Vec2Aligner, "available", staticmethod(lambda: (False, "no-model")))
    words, report = aln.refine_words(_words(), "audio.wav")
    assert report.aligned is False
    assert report.reason == "no-model"
    assert words == _words()


def test_refine_words_uses_an_injected_aligner(tmp_path):
    wav = write_wav(tmp_path / "a.wav", seconds=1.0)

    class FakeAligner:
        def align(self, audio_path, words):
            moved = [Word(w.text, w.start + 0.01, w.end + 0.01, w.prob, "aligned") for w in words]
            return moved, aln.AlignmentReport(True, model="fake", precision_ms=20.0, frames=50)

    words, report = aln.refine_words(_words(), wav, aligner=FakeAligner())
    assert report.aligned and report.precision_ms == 20.0
    assert all(w.provenance == "aligned" for w in words)
    assert words[0].start == pytest.approx(0.01)


def test_refine_words_survives_a_failing_aligner(tmp_path):
    wav = write_wav(tmp_path / "a.wav", seconds=1.0)

    class Boom:
        def align(self, audio_path, words):
            raise RuntimeError("CUDA out of memory")

    words, report = aln.refine_words(_words(), wav, aligner=Boom())
    assert report.aligned is False
    assert "CUDA out of memory" in report.reason
    assert words == _words()


def test_align_with_emissions_retimes_words():
    # 8 frames at 20 ms: "ab" fires on frames 0/2, "cd" on frames 4/6.
    emissions = [1, 0, 2, 0, 3, 0, 4, 0]
    words = [Word("ab", 0.00, 0.08), Word("cd", 0.08, 0.16)]
    out, report = aln.align_with_emissions(words, emissions, 0.02)
    assert report.aligned is True
    assert report.frames == len(emissions)
    assert out[0].start == pytest.approx(0.00)   # frame 0
    assert out[0].end == pytest.approx(0.06)     # after frame 2
    assert out[1].start == pytest.approx(0.08)   # frame 4
    assert all(w.provenance == "aligned" for w in out)


def test_align_with_emissions_does_not_collapse_repeated_words():
    """The bug this windowing fixes: aligning every word against the whole
    recording matched the *first* occurrence of the text, so a repeated word
    both landed at 0.0 s and words could come out out of order."""
    # 60 frames (1.2 s): "go" fires at 0.0 s and again at 0.6 s, with filler
    emissions = [0] * 60
    emissions[0], emissions[1] = 1, 2      # "ab" first
    emissions[30], emissions[31] = 1, 2    # "ab" again
    words = [Word("ab", 0.00, 0.06), Word("ab", 0.60, 0.66)]
    out, report = aln.align_with_emissions(words, emissions, 0.02)
    assert report.aligned is True
    assert out[0].start == pytest.approx(0.00, abs=1e-6)
    assert out[1].start == pytest.approx(0.60, abs=1e-6), "second 'ab' must not move to 0.0"
    assert out[0].start < out[1].start, "words must stay in order"


def test_align_stays_local_so_long_recordings_are_cheap():
    """A 20-minute recording must not cost 20 minutes of DP."""
    frames = 60_000  # 1200 s at 20 ms
    emissions = [0] * frames
    for i in range(0, frames, 400):
        emissions[i], emissions[i + 1] = 1, 2
    words = [Word("ab", i * 0.02, i * 0.02 + 0.04) for i in range(0, frames - 2, 400)]
    out, report = aln.align_with_emissions(words, emissions, 0.02)
    assert report.aligned is True
    # each word found its own onset, in order
    starts = [w.start for w in out]
    assert starts == sorted(starts)
    assert starts[-1] > 1000.0


def test_align_with_emissions_refuses_an_empty_transcript():
    out, report = aln.align_with_emissions([], [1, 2, 3], 0.02)
    assert out == [] and report.aligned is False


def test_align_with_emissions_refuses_no_emissions():
    out, report = aln.align_with_emissions([Word("a", 0, 1)], [], 0.02)
    assert report.aligned is False and "no emissions" in report.reason.lower()


def test_report_serialises_to_the_manifest_shape():
    d = aln.AlignmentReport(True, model="wav2vec2", precision_ms=21.5, frames=250).as_dict()
    assert d == {"aligned": True, "model": "wav2vec2", "precision_ms": 21.5, "reason": "", "frames": 250}


def test_wav2vec2_aligner_reports_a_clean_availability_answer():
    """Whether or not wav2vec2 is installed here, the check must not raise."""
    ok, reason = aln.Wav2Vec2Aligner.available()
    assert isinstance(ok, bool)
    assert isinstance(reason, str)
    if not ok:
        assert reason, "an unavailable aligner must say why"
