"""RF-20 release gate — qualify real artifacts, not just source tests.

Runs the locally verifiable gates and reports PASS / BLOCKED / FAIL per gate
with exact reasons. Gates that need an owner (disposable environments,
signing credentials, remote CI triggers) are reported BLOCKED with the reason,
never silently passed. The spec is explicit: "Unavailable runner == BLOCKED,
not PASSED" and "If any gate is unverified, label as development candidate or
not release-qualified with reason."

Usage:
    uv run python scripts/release_gate.py [--frozen] [--report PATH]

    --frozen   also build the desktop bundle and validate the frozen runtime
               (startup + /health + /api/options + /api/doctor). Heavy.

Development mode exits 1 on FAIL and 0 otherwise. With --enforce, any
non-PASS gate exits nonzero (2 for BLOCKED, 1 for FAIL).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
REPO = "BonsaiTri/reelforge"

PASS, BLOCKED, FAIL = "PASS", "BLOCKED", "FAIL"


class Gate:
    def __init__(self, name: str) -> None:
        self.name = name
        self.status = BLOCKED
        self.detail = ""

    def ok(self, detail: str) -> Gate:
        self.status, self.detail = PASS, detail
        return self

    def blocked(self, detail: str) -> Gate:
        self.status, self.detail = BLOCKED, detail
        return self

    def fail(self, detail: str) -> Gate:
        self.status, self.detail = FAIL, detail
        return self


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def _py_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _read_version() -> str:
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


# ---------------------------------------------------------------- gates

def gate_source_build() -> Gate:
    """G1 — clean lockfile install + source build (wheel + sdist)."""
    g = Gate("G1 clean source build (wheel + sdist)")
    r = _run(["uv", "build", "--out-dir", str(DIST)])
    if r.returncode != 0:
        return g.fail(f"uv build failed: {r.stderr.strip()[-300:]}")
    wheels = sorted(DIST.glob("reelforge-*-py3-none-any.whl"))
    sdists = sorted(DIST.glob("reelforge-*.tar.gz"))
    if not wheels or not sdists:
        return g.fail(f"missing artifacts: wheel={wheels} sdist={sdists}")
    ver = _read_version()
    want_wheel = f"reelforge-{ver}-py3-none-any.whl"
    if wheels[-1].name != want_wheel:
        return g.fail(f"wheel name {wheels[-1].name} != {want_wheel}")
    return g.ok(f"{wheels[-1].name} ({wheels[-1].stat().st_size} bytes) + "
                f"{sdists[-1].name} ({sdists[-1].stat().st_size} bytes) built. "
                "See Source provenance for checkout status; locked OS tests are separate.")


def gate_checksums() -> Gate:
    """G2 — portable SHA-256 sidecars, independently verified."""
    g = Gate("G2 SHA-256 sidecars + independent verification")
    artifacts = sorted(p for p in DIST.glob("reelforge-*")
                       if p.is_file() and not p.name.endswith(".sha256"))
    if not artifacts:
        return g.fail("no dist artifacts to checksum")
    lines = []
    for art in artifacts:
        digest = hashlib.sha256(art.read_bytes()).hexdigest()
        side = Path(str(art) + ".sha256")
        side.write_text(f"{digest}  {art.name}\n", encoding="utf-8")
        # Independent verification: re-read the sidecar and recompute.
        recorded = side.read_text(encoding="utf-8").split()[0]
        again = hashlib.sha256(art.read_bytes()).hexdigest()
        if recorded != again or recorded != digest:
            return g.fail(f"sidecar mismatch for {art.name}")
        lines.append(f"{digest}  {art.name}")
    return g.ok(f"{len(artifacts)} sidecars written + re-verified:\n" + "\n".join(lines))


def gate_stamp() -> Gate:
    """G3 — build identity: version consistency, no ambiguous build IDs."""
    g = Gate("G3 stamp / build identity")
    ver = _read_version()
    sys.path.insert(0, str(ROOT))
    try:
        from reelforge import __version__, build_info
    except Exception as exc:  # pragma: no cover
        return g.fail(f"cannot import build_info: {exc}")
    problems = []
    if __version__ != ver:
        problems.append(f"package __version__ {__version__} != pyproject {ver}")
    info = build_info.get_build_info()  # non-frozen: safe fallback
    # Outside a frozen context the identity must fall back to "unknown" —
    # a frozen build with a malformed/ambiguous _build_info.json gets the same
    # fallback (12-64 hex enforced), covered by tests/unit/test_build_info.py.
    if info.get("commit") != "unknown":
        problems.append(f"non-frozen build must fall back to unknown identity, "
                        f"got {info.get('build_id')}")
    if not problems:
        return g.blocked(f"Source version {ver} consistent and unfrozen fallback checked; "
                         "packaged identity/profile/filename matching not verified by this gate.")
    return g.fail("; ".join(problems))


def gate_ffmpeg() -> Gate:
    """G4 — pinned FFmpeg/FFprobe resolved + required features (libass)."""
    g = Gate("G4 FFmpeg/FFprobe + libass")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return g.blocked("ffprobe not on PATH (external prerequisite; "
                         "installers stage a pinned static build via "
                         "`python -m reelforge.package ffmpeg`)")
    r = subprocess.run([ffprobe, "-version"], capture_output=True, text=True)
    version_line = r.stdout.splitlines()[0] if r.stdout else "unknown"
    f = subprocess.run([ffprobe, "-hide_banner", "-filters"],
                       capture_output=True, text=True)
    has_ass = f.returncode == 0 and any(
        line.split()[1:2] == ["ass"] for line in f.stdout.splitlines()
    )
    if not has_ass:
        return g.fail("ffprobe present but no ASS/libass subtitle filter")
    return g.blocked(f"Host tool only: {version_line}; ASS filter present. "
                     "Pinned bundle resolution and bundled tool provenance not verified here.")


def gate_contents_audit() -> Gate:
    """G5 — artifacts contain no user workdirs, caches, credentials, media."""
    g = Gate("G5 artifact contents audit")
    bad = []
    suspicious = ("work/", "cache/", ".env", "credentials", "id_rsa", ".pem",
                  "personal", "voice_ref", "manifest.json")
    # `.env.example` is an intentional template with empty values (the repo's
    # .gitignore explicitly un-ignores it); it is not a credential.
    allowed = {".env.example"}
    wheels = sorted(DIST.glob("reelforge-*-py3-none-any.whl"))
    if not wheels:
        return g.fail("no wheel to audit")
    with zipfile.ZipFile(wheels[-1]) as zf:
        names = zf.namelist()
        for n in names:
            low = n.lower()
            if Path(n).name in allowed:
                continue
            if any(s in low for s in suspicious):
                bad.append(n)
    sdists = sorted(DIST.glob("reelforge-*.tar.gz"))
    if sdists:
        import tarfile
        with tarfile.open(sdists[-1]) as tf:
            for n in tf.getnames():
                low = n.lower()
                if Path(n).name in allowed:
                    continue
                if any(s in low for s in suspicious):
                    bad.append(n)
    if bad:
        return g.fail(f"suspicious entries: {bad[:10]}")
    return g.blocked(f"Wheel ({len(names)} entries) and sdist passed filename screening; "
                     "content/secret scan and installer inventory not verified by this gate.")


def gate_profiles() -> Gate:
    """G6 — minimal vs configured-full profiles (import success only)."""
    g = Gate("G6 profile matrix (minimal / full)")
    # Minimal: fresh venv, no extras. Import must succeed without torch etc.
    with tempfile.TemporaryDirectory() as td:
        venv = Path(td) / "venv"
        r = _run(["uv", "venv", str(venv)])
        if r.returncode != 0:
            return g.fail(f"minimal venv failed: {r.stderr.strip()[-200:]}")
        py = str(venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
        wheels = sorted(DIST.glob("reelforge-*-py3-none-any.whl"))
        if not wheels:
            return g.blocked("No wheel was built for this run.")
        r = _run(["uv", "pip", "install", "--python", py, "--quiet", str(wheels[-1])])
        if r.returncode != 0:
            return g.fail(f"minimal wheel install failed: {r.stderr.strip()[-200:]}")
        r = subprocess.run([py, "-I", "-c", "import reelforge; print(reelforge.__version__)"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return g.fail(f"minimal import failed: {r.stderr.strip()[-200:]}")
        minimal_ver = r.stdout.strip()
    # Full: current env has all extras synced; verify the heavy imports resolve.
    r = _run([sys.executable, "-c",
              "import reelforge, reelforge.web.server, reelforge.engine.transcribe"])
    if r.returncode != 0:
        return g.fail(f"full-profile import failed: {r.stderr.strip()[-200:]}")
    return g.blocked(f"Minimal wheel imports in an isolated interpreter ({minimal_ver}); "
                     "source web/transcribe imports passed. Full-profile inference was not tested.")


def gate_frozen_runtime() -> Gate:
    """G7 — frozen desktop runtime: build, start, validate endpoints."""
    g = Gate("G7 frozen runtime smoke")
    try:
        from reelforge import package as pkg
    except Exception as exc:
        return g.blocked(f"package module unavailable: {exc}")
    try:
        exe = pkg.build_app()
        if sys.platform == 'win32':
            pkg.fetch_ffmpeg()
            pkg.verify_bundled_tools(pkg.app_dir(exe))
        pkg.self_test(exe)
        pkg.verify_windowed(exe)
        pkg.verify_endpoints(exe)
    except Exception as exc:
        return g.fail(f"desktop build or endpoint smoke failed: {exc}")
    return g.blocked(f"Built {exe.name}; startup and /health, /api/options, /api/doctor, / passed. "
                     "Isolated bundled-tool and frozen media workflows are not qualified.")


def gate_installer(*, reuse: bool = False) -> Gate:
    """G8 — Windows installer (Inno Setup)."""
    g = Gate("G8 Windows installer")
    iscc = (shutil.which('ISCC') or Path(r'C:\Program Files (x86)\Inno Setup 6\ISCC.exe').is_file()
            or (Path(os.getenv('LOCALAPPDATA', '')) / 'Programs/Inno Setup 6/ISCC.exe').is_file())
    if not iscc:
        return g.blocked("Inno Setup (ISCC) not installed — winget install "
                         "JRSoftware.InnoSetup; installer build needs it")
    args = [sys.executable, '-m', 'reelforge.package', 'windows']
    if reuse:
        args.append('--no-build')
    r = _run(args)
    if r.returncode != 0:
        return g.fail(f"installer build failed: {r.stderr.strip()[-300:]}")
    revision = _run(['git', 'rev-parse', '--short=12', 'HEAD'], check=True).stdout.strip()
    setup = DIST / f'ReelForge-Setup-{_read_version()}+{revision}.exe'
    if not setup.is_file():
        return g.fail('installer missing or not stamped with this clean revision')
    with setup.open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    check = setup.with_suffix('.exe.sha256')
    if not check.exists() or check.read_text().strip() != f'{digest.hexdigest()}  {setup.name}':
        return g.fail('installer SHA256 missing or mismatched')
    return g.ok(f'{setup.name} built, SHA256 {digest.hexdigest()}')


def gate_disposable_install() -> Gate:
    """G9 — fresh install / upgrade / uninstall in a disposable environment."""
    g = Gate("G9 fresh install / upgrade / uninstall")
    return g.blocked(
        "no disposable clean environment on this host; the spec forbids "
        "executing a candidate Setup against the user's real installation "
        "without direct owner approval. Needs a VM/container or owner "
        "approval + disposable Windows image.")


def gate_other_os() -> Gate:
    """G10 — macOS / Linux artifacts."""
    g = Gate("G10 macOS / Linux artifacts")
    if platform.system() == "Windows":
        return g.blocked(
            "host is Windows; spec requires building on the target OS, not "
            "claimed cross-compilation. macOS/Linux bundles are produced by "
            ".github/workflows/build.yml + gui-release.yml on runners — "
            "not verified from this host.")
    return g.blocked("non-Windows host path not exercised in this run")


def gate_ci(commit: str) -> Gate:
    """G11 — required CI green for the artifact commit."""
    g = Gate("G11 required CI green")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/actions/workflows/ci.yml/runs"
        f"?head_sha={commit}&per_page=50",
        headers={"User-Agent": "reelforge-release-gate"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            runs = json.load(resp).get("workflow_runs", [])
    except Exception as exc:
        return g.blocked(f"cannot query CI status: {exc}")
    latest = next((run for run in runs if run.get("head_sha") == commit), None)
    if latest is None:
        return g.blocked("No ci.yml run for this exact commit. A PR merge-ref run for another SHA "
                         "does not qualify these artifacts; dispatch CI on the candidate branch.")
    detail = f"{latest.get('conclusion') or latest.get('status')}: {latest.get('html_url')}"
    if latest.get("conclusion") == "success":
        return g.ok(detail)
    return g.blocked(detail)


def gate_signing() -> Gate:
    """G12 — signing / notarization."""
    g = Gate("G12 signing / notarization")
    return g.blocked(
        "unsigned: no owner-authorized signing/notarization credentials "
        "available. Spec: add signing only through owner-authorized "
        "workflows; otherwise report unsigned status (this report).")


def gate_licensing() -> Gate:
    """G13 — licensing audit for bundled optional models/code."""
    g = Gate("G13 licensing audit")
    bundled = {
        "faster-whisper": "MIT", "ctranslate2": "MIT", "transformers": "Apache-2.0",
        "torch": "MIT (BSD-derived ops)", "opencv-python-headless": "Apache-2.0",
        "scenedetect": "MIT", "ultralytics": "AGPL-3.0 (commercial-use question)",
        "pyannote (gated weights)": "research/non-commercial license — gated, "
        "NOT bundled; owner decision required before redistribution",
        "pywebview": "BSD-3-Clause", "fastapi": "MIT", "numpy": "BSD-3-Clause",
    }
    lines = [f"  {k}: {v}" for k, v in bundled.items()]
    return g.blocked("Preliminary inventory only; redistribution review incomplete:\n" + "\n".join(lines)
                + "\n  UNRESOLVED (owner): ultralytics AGPL redistribution; "
                "pyannote gated-weights license. Neither is bundled by default; "
                "both need owner sign-off before any public redistribution.")


# ---------------------------------------------------------------- report

def gate_exit_code(gates: list[Gate], *, enforce: bool) -> int:
    if not gates or any(g.status == FAIL for g in gates):
        return 1
    return 2 if enforce and any(g.status != PASS for g in gates) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", action="store_true",
                    help="build + validate the frozen desktop runtime (heavy)")
    ap.add_argument("--report", default=None, help="write markdown report here")
    ap.add_argument("--enforce", action="store_true", help="require PASS on every release gate")
    args = ap.parse_args()

    commit = _run(["git", "rev-parse", "HEAD"], check=True).stdout.strip()
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], check=True).stdout.strip()
    status = _run(["git", "status", "--porcelain"], check=True).stdout.strip()
    source = Gate("Source provenance")
    gates = [source.blocked("Working tree is dirty; these artifacts do not identify a clean commit.")
             if status else source.ok("Clean Git working tree before build.")]
    global DIST
    with tempfile.TemporaryDirectory(prefix="reelforge-release-source-") as source_dist:
        DIST = Path(source_dist)
        gates.extend([gate_source_build(), gate_checksums(), gate_stamp(), gate_ffmpeg(),
                      gate_contents_audit(), gate_profiles()])
    DIST = ROOT / "dist"
    frozen = (gate_frozen_runtime() if args.frozen else
              Gate('G7 frozen runtime smoke').blocked('Not run; requires --frozen.'))
    installer = (Gate('G8 Windows installer').blocked('Frozen build failed; refusing stale bundle')
                 if frozen.status == FAIL else gate_installer(reuse=args.frozen and frozen.detail.startswith('Built ')))
    gates.extend([frozen, installer, gate_disposable_install(), gate_other_os(), gate_ci(commit),
                  gate_signing(), gate_licensing()])
    if (_run(["git", "rev-parse", "HEAD"], check=True).stdout.strip() != commit
            or _run(["git", "status", "--porcelain"], check=True).stdout.strip() != status):
        source.fail("Source revision or working-tree status changed during the run.")

    failed = [g for g in gates if g.status == FAIL]
    blocked = [g for g in gates if g.status == BLOCKED]
    passed = [g for g in gates if g.status == PASS]
    verdict = ("development candidate — NOT release-qualified"
               if blocked or failed else "release-qualified")

    lines = [
        "# RF-20 release gate report",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Host: {platform.system()} {platform.machine()}, "
        f"Python {_py_version()}, FFmpeg external",
        f"- Commit: `{commit}` (ref `{branch}`)",
        f"- Mode: {'release enforcement' if args.enforce else 'development check'}",
        f"- Exit code: {gate_exit_code(gates, enforce=args.enforce)}",
        f"- Verdict: **{verdict}**",
        f"- {len(passed)} PASS / {len(blocked)} BLOCKED / {len(failed)} FAIL",
        "",
    ]
    for g in gates:
        lines.append(f"## {g.name} — {g.status}")
        lines.append("")
        lines.append(g.detail or "(no detail)")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"\nreport written to {args.report}")
    return gate_exit_code(gates, enforce=args.enforce)


if __name__ == "__main__":
    raise SystemExit(main())
