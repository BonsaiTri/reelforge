#!/usr/bin/env bash
#
# ReelForge native build helper for macOS — the counterpart of scripts/build.ps1.
#
# Validates tooling, then runs the requested build target. FFmpeg is staged
# into the bundle by `reelforge.package` (a pinned static build with libass),
# so the shipped .dmg does not depend on the user's system FFmpeg.
#
# Targets:
#   build        wheel + sdist (uv build)
#   app          PyInstaller CLI onedir executable (dist/reelforge)
#   app-onefile  PyInstaller CLI onefile executable (dist/reelforge)
#   desktop      the GUI app bundle (dist/ReelForge.app) + staged FFmpeg, self-tested
#   installer    the one-click installer for this machine (dist/ReelForge-<ver>.dmg)
#   test         pytest
#   clean        stop a running ReelForge, remove build artifacts
#
# Usage:
#   bash scripts/build-macos.sh                    # build (wheel + sdist)
#   bash scripts/build-macos.sh -Target desktop
#   bash scripts/build-macos.sh -Target installer

set -euo pipefail

TARGET="build"
while [ $# -gt 0 ]; do
  case "$1" in
    -Target|--target|-t)
      TARGET="${2:-}"
      if [ -z "$TARGET" ]; then echo "missing value for $1" >&2; exit 2; fi
      shift 2
      ;;
    *)
      echo "unknown argument: $1 (usage: -Target build|app|app-onefile|desktop|installer|test|clean)" >&2
      exit 2
      ;;
  esac
done
case "$TARGET" in
  build|app|app-onefile|desktop|installer|test|clean) ;;
  *)
    echo "unknown target: $TARGET" >&2
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

step() { printf '\n==> %s\n' "$1"; }

# --- 1. Validate uv -----------------------------------------------------------
# uv comes first because it can provision a managed Python when the system
# one is too old (macOS ships 3.9; the project needs 3.10+).
step "Validating uv"
UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
  echo "uv is required. Install: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
"$UV" --version

# --- 2. Validate Python -------------------------------------------------------
step "Validating Python"
PY=""
for cand in python3 python; do
  c="$(command -v "$cand" || true)"
  [ -n "$c" ] || continue
  if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"
    break
  fi
done
if [ -z "$PY" ]; then
  # No usable system interpreter: fall back to what uv can see (managed
  # interpreters included). `uv sync` provisions one automatically if needed.
  PY="$("$UV" python find '>=3.10' 2>/dev/null || true)"
fi
if [ -z "$PY" ]; then
  echo "Python 3.10+ is required (on PATH, or installable via: uv python install 3.12)." >&2
  exit 1
fi
"$PY" --version

# --- 3. Sync dependencies -------------------------------------------------------
step "Synchronizing dependencies"
"$UV" sync --no-install-project --extra dev || { echo "uv sync failed." >&2; exit 1; }
case "$TARGET" in
  app|app-onefile|desktop|installer)
    "$UV" pip install pyinstaller || { echo "failed to install pyinstaller." >&2; exit 1; }
    ;;
esac

# --- 4. Run target ----------------------------------------------------------------
case "$TARGET" in
  build)
    step "Building wheel + sdist"
    "$UV" build || { echo "build failed." >&2; exit 1; }
    ;;
  app)
    step "Building PyInstaller onedir app"
    "$UV" run pyinstaller reelforge.spec --noconfirm || { echo "pyinstaller failed." >&2; exit 1; }
    step "Smoke test: --help"
    ./dist/reelforge/reelforge --help || { echo "smoke test failed." >&2; exit 1; }
    ;;
  app-onefile)
    step "Building PyInstaller onefile app"
    # onefile is selected inside the spec (PyInstaller rejects --onefile with a .spec).
    REELFORGE_ONEFILE=1 "$UV" run pyinstaller reelforge.spec --noconfirm \
      || { echo "pyinstaller failed." >&2; exit 1; }
    step "Smoke test: --help"
    ./dist/reelforge --help || { echo "smoke test failed." >&2; exit 1; }
    ;;
  desktop)
    step "Installing web + desktop extras"
    "$UV" sync --extra web --extra desktop || { echo "uv sync failed." >&2; exit 1; }
    step "Building the desktop app + staging FFmpeg"
    # The step that matters: this self-tests the bundle (starts it, requires
    # a live URL, GETs /, /health, /api/options, /api/doctor). A bundle that
    # starts but serves a blank window fails here instead of shipping.
    "$UV" run python -m reelforge.package app \
      || { echo "desktop build failed." >&2; exit 1; }
    ;;
  installer)
    step "Installing web + desktop + packaging extras"
    "$UV" sync --extra web --extra desktop --extra package \
      || { echo "uv sync failed." >&2; exit 1; }
    step "Building the desktop app, FFmpeg and the .dmg"
    if ! "$UV" run python -m reelforge.package macos; then
      echo "installer build failed. hdiutil (Xcode Command Line Tools) is required:" >&2
      echo "    xcode-select --install" >&2
      exit 1
    fi
    step "Artifacts"
    ls -lh dist | tail -n +2
    ;;
  test)
    step "Running pytest"
    "$UV" run pytest -q || { echo "tests failed." >&2; exit 1; }
    ;;
  clean)
    step "Stopping a running ReelForge (it locks dist/ReelForge.app)"
    pkill -x ReelForge 2>/dev/null || true
    step "Cleaning build artifacts"
    rm -rf build dist reelforge.egg-info .pytest_cache
    ;;
esac

printf '\nDone: %s\n' "$TARGET"
exit 0
