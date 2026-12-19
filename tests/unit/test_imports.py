"""Phase A/B gate: `--help` (and probe/render) must not import heavy stacks.

Runs each command in a *subprocess* so `sys.modules` is pristine, then checks
what got imported. Anything heavy appearing here is a regression that would
turn a 0.2 s CLI into a 20 s torch import.

Marked `slow_process` by convention only — the whole file runs in ~3 s because
nothing heavy is ever imported (that is the point of the test).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# NOTE: the check below diffs `sys.modules` against a *pre-import baseline*
# rather than testing membership absolutely. PEP 420 namespace packages
# (pyannote.*, shipped with `nspkg.pth` files) auto-register their top-level
# namespace at interpreter STARTUP — before any reelforge import — so an
# absolute `in sys.modules` test would false-positive on `pyannote` even
# though ReelForge never imports it. Baseline-diffing measures exactly the
# thing the gate is for: did importing the module/command pull in a heavy
# optional stack?
HEAVY = [
    "torch",
    "transformers",
    "numpy",
    "cv2",
    "scenedetect",
    "soundfile",
    "fastapi",
    "uvicorn",
    "PIL",
    "mistral_common",
    "whisperx",
    "pyannote",
    "ultralytics",
]

PROBE_SCRIPT = """
import json, sys
import reelforge.cli as cli
code = cli.main(["--help"])
"""

MODULES_SCRIPT = """
import json, sys
base = set(sys.modules)
sys.argv = ["reelforge"] + {argv!r}
import reelforge.cli as cli
try:
    code = cli.main(sys.argv[1:])
except SystemExit as exc:
    code = exc.code or 0
heavy = [m for m in {heavy!r} if m in sys.modules and m not in base]
print("RESULT " + json.dumps({{"code": code, "heavy": heavy}}))
"""


def _run(argv: list[str], timeout: float = 120.0) -> dict:
    script = MODULES_SCRIPT.format(argv=argv, heavy=HEAVY)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line is not None, f"no RESULT line\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return json.loads(line[len("RESULT "):])


# --- the gate ------------------------------------------------------------
def test_help_imports_nothing_heavy():
    result = _run(["--help"])
    assert result["code"] == 0
    assert result["heavy"] == [], f"--help imported {result['heavy']}"


def test_version_flag_is_cheap():
    out = subprocess.run(
        [sys.executable, "-m", "reelforge", "--version"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0
    assert "reelforge" in (out.stdout + out.stderr).lower()


def test_probe_does_not_import_torch(tmp_path):
    """`probe` is a metadata read — it must stay a pure ffprobe call."""
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"not a real video")
    result = _run(["probe", str(media)])
    assert "torch" not in result["heavy"]
    assert "transformers" not in result["heavy"]


def test_render_of_a_missing_edl_fails_cheaply(tmp_path):
    result = _run(["render", str(tmp_path / "nope.edl.json"), "--out", str(tmp_path / "o.mp4")])
    assert result["code"] != 0
    assert "torch" not in result["heavy"]


def test_import_reelforge_package_is_lazy():
    mods = ", ".join(ENGINE_MODULES)
    script = (
        "import json, sys; "
        "base = set(sys.modules); "
        f"from reelforge.engine import {mods}; "
        f"heavy = [m for m in {HEAVY!r} if m in sys.modules and m not in base "
        f"and m not in ('numpy', 'PIL')]; "
        "print('RESULT ' + json.dumps(heavy))"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=120)
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT "))
    assert json.loads(line[7:]) == []


ENGINE_MODULES = (
    "alignment", "assets", "audio_clean", "cache", "captions", "diarization",
    "ffmpeg", "hyperframes", "interfaces", "llm", "media", "reframe",
    "stages", "transcribe",
)


def test_engine_modules_import_without_optional_stacks():
    """Every engine module must import cleanly with only the core deps.

    Runs in a subprocess: `sys.modules` in the pytest process is polluted by
    earlier tests (fastapi, numpy, ...), so an in-process check would be
    meaningless here.
    """
    mods = ", ".join(ENGINE_MODULES)
    script = (
        "import json, sys; "
        "base = set(sys.modules); "
        f"from reelforge.engine import {mods}; "
        f"heavy = [m for m in {HEAVY!r} if m in sys.modules and m not in base "
        f"and m not in ('numpy', 'PIL')]; "
        "print('RESULT ' + json.dumps(heavy))"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=180)
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT "))
    assert json.loads(line[7:]) == [], proc.stdout + proc.stderr


def test_cli_is_under_the_line_budget():
    """CLI stays a thin dispatcher.

    Rev-18 Phase B gate was < 250 lines; raised to 300 when the `qa` gate
    subcommand landed, then to 320 when RF-10 added the `bench` subcommand,
    then to 360 when RF-17 enforced E501 (line-length 110) and wrapped long
    help strings across lines — honest growth; bodies still live in
    reelforge.commands, not in the parser layer.
    """
    cli = ROOT / "reelforge" / "cli.py"
    lines = [ln for ln in cli.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) < 360, f"cli.py has {len(lines)} non-blank lines"


@pytest.mark.parametrize(
    "command",
    ["run", "probe", "transcribe", "caption", "candidates", "edit", "render", "serve", "assets"],
)
def test_every_subcommand_is_registered(command):
    from reelforge import cli

    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest in ("cmd", "command"))
    assert command in sub.choices, f"{command} missing from {sorted(sub.choices)}"
