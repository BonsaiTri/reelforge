# ReelForge — cross-platform distribution (Phase E)
#
# make build        wheel + sdist (uv build)
# make app          PyInstaller onedir executable
# make app-onefile  PyInstaller onefile executable (optional)
# make build-windows / build-macos / build-linux   native build on that OS
# make test         pytest
# make clean        remove build artifacts
#
# Cross-compilation is intentionally NOT attempted: each platform target
# must run on that platform.

ifeq ($(OS),Windows_NT)
  HOST := windows
else
  HOST := $(shell uname -s 2>/dev/null | tr A-Z a-z)
endif

PY ?= $(shell command -v uv >/dev/null 2>&1 && echo "uv run python" || echo python3)

.PHONY: build app app-onefile build-windows build-macos build-linux test clean

build:
	uv build

app:
	uv pip install pyinstaller
	uv run pyinstaller reelforge.spec --noconfirm

app-onefile:
	uv pip install pyinstaller
	uv run pyinstaller reelforge.spec --noconfirm --onefile

build-windows:
ifeq ($(HOST),windows)
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1 -Target app
else
	@echo "Windows builds must run on Windows (no cross-compilation)." >&2
	@exit 1
endif

build-macos:
ifeq ($(HOST),darwin)
	uv pip install pyinstaller
	uv run pyinstaller reelforge.spec --noconfirm
else
	@echo "macOS builds must run on macOS (no cross-compilation)." >&2
	@exit 1
endif

build-linux:
ifeq ($(HOST),linux)
	uv pip install pyinstaller
	uv run pyinstaller reelforge.spec --noconfirm
else
	@echo "Linux builds must run on Linux (no cross-compilation)." >&2
	@exit 1
endif

test:
	uv run pytest -q

clean:
	rm -rf build dist reelforge.egg-info *.spec.bak
	rm -rf .pytest_cache
