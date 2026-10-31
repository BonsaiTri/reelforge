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
def test_target_ids_map_text_to_ctc_tokens():
    vocab = {"a": 1, "b": 2, "'": 27}
    # Spaces are dropped (the default CTC vocabulary has no space token).
    assert aln._target_ids("ab a", vocab.get) == [1, 2, 1]
    assert aln._target_ids("don't", vocab.get) == [27]


def test_target_ids_drop_none_from_dict_get():
    """`dict.get` returns None out-of-vocabulary; None must not enter the DP."""
    assert aln._target_ids("azb", {"a": 1, "b": 2}.get) == [1, 2]


def test_target_ids_drop_unknown_characters():
    vocab = {" ": 0, "a": 1}
    assert aln._target_ids("a#!a", vocab.get) == [1, 1]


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
    # "ab" as arg-max frames: a=1, blank, b=2, then "cd": c=3, blank, d=4
    emissions = [1, 0, 2, 0, 3, 0, 4, 0]
    words = [Word("ab", 0.0, 0.5), Word("cd", 0.5, 1.0)]
    out, report = aln.align_with_emissions(words, emissions, 0.02)
    assert report.aligned is True
    assert report.frames == len(emissions)
    # first word starts on its first emitted frame, second on frame 4
    assert out[0].start == pytest.approx(0.0)
    assert out[1].start == pytest.approx(0.08)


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
