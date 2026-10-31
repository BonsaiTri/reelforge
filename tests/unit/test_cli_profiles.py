"""Phase I gate (CLI half): `--profile vertical-short` must be the documented
one-flag recipe — short mode, 9:16, auto-reframe — without loading any model.
"""

from __future__ import annotations

import pytest

from reelforge import cli


def _args(argv):
    return cli.build_parser().parse_args(argv)


def test_vertical_short_profile_parses():
    a = _args(["run", "clip.mp4", "--profile", "vertical-short"])
    assert a.profile == "vertical-short"
    assert a.aspect is None  # expanded in cmd_run, not by the parser


def test_vertical_short_profile_is_not_a_reelforge_scoring_profile():
    """The scoring profiles are content types; vertical-short is a recipe."""
    from reelforge.engine import candidates

    assert "vertical-short" not in candidates.PROFILES


@pytest.mark.parametrize("flag", ["--auto-reframe", "--diarize", "--clean-audio"])
def test_phase_flags_exist_on_run(flag):
    assert getattr(_args(["run", "clip.mp4", flag]), flag.replace("--", "").replace("-", "_")) is True


def test_preset_alias_keeps_style_working():
    """`--style` was the old spelling; both must reach the same destination."""
    assert _args(["run", "clip.mp4", "--preset", "doc-clean"]).preset == "doc-clean"
    assert _args(["run", "clip.mp4", "--style", "doc-clean"]).preset == "doc-clean"


def test_probe_has_no_preset_flag():
    """`probe` must not accept caption flags (it never touches captions)."""
    with pytest.raises(SystemExit):
        _args(["probe", "clip.mp4", "--preset", "doc-clean"])
