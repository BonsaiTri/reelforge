#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
case "${1:-}" in
  start|repair|setup) action=$1; shift ;;
  *) action=setup ;;
esac
if [ "$action" = start ]; then
  profile=$(cat .venv-reelforge/profile 2>/dev/null || true)
  case "$profile" in A|B|C) ;; *) echo 'Run ./setup-reelforge.sh first.' >&2; exit 1 ;; esac
  exec ".venv-reelforge/$profile/bin/python" -m scripts.setup start "$@"
fi
command -v uv >/dev/null || { echo 'Install uv, then run setup again. See docs/SETUP.md.' >&2; exit 1; }
exec uv run --no-project --python 3.11 -m scripts.setup "$action" "$@"
