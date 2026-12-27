#!/bin/bash
# Finder starts with a minimal PATH. Never source a generated file or shell profile.
set -eu
export PATH="$HOME/.local/bin:/opt/homebrew/opt/ffmpeg-full/bin:/usr/local/opt/ffmpeg-full/bin:/opt/homebrew/opt/node@22/bin:/usr/local/opt/node@22/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
fail() {
  printf '\n%s\n' "$1" >&2
  if [[ -t 0 ]]; then read -r -p 'Press Return to close…' _ || true; fi
  exit 1
}
if [[ $1 == start ]]; then
  state=.venv-reelforge/profile
  [[ -f $state ]] || fail 'Double-click Setup ReelForge.command and select a profile first.'
  profile=$(<"$state")
  [[ $profile =~ ^[ABC]$ ]] || fail 'Invalid profile. Run Setup again.'
  python=".venv-reelforge/$profile/bin/python"
  [[ -x $python ]] || fail 'Profile missing. Double-click Repair ReelForge.command.'
else
  if ! command -v uv >/dev/null; then
    command -v brew >/dev/null || fail 'Install Homebrew from https://brew.sh first, then run Setup.'
    brew install uv || fail 'Homebrew could not install uv.'
  fi
  python=$(uv python find 3.11 2>/dev/null) || {
    uv python install 3.11 || fail 'Could not install Python 3.11.'
    python=$(uv python find 3.11)
  }
fi
"$python" -m scripts.mac_setup "$@" || fail 'ReelForge stopped. See the error above and docs/MAC_SETUP.md.'
