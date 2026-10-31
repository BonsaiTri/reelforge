<#
.SYNOPSIS
  ReelForge native build helper (Phase E).

.DESCRIPTION
  Validates tooling, then runs the requested build target.
  FFmpeg is an external prerequisite — it is never bundled.

.PARAMETER Target
  build | app | app-onefile | test | clean

.EXAMPLE
  .\scripts\build.ps1 -Target build
#>
param(
    [ValidateSet("build", "app", "app-onefile", "test", "clean")]
    [string]$Target = "build"
)

$ErrorActionPreference = "Stop"

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# --- 1. Validate Python -------------------------------------------------
Step "Validating Python"
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
if (-not $py) {
    Write-Error "Python 3.11+ is required but was not found on PATH."
    exit 1
}
$pyPath = $py.Source
if ($pyPath -like "*py.exe" -and $Target -ne "clean") {
    # `py` is a launcher; prefer `python` for scripts
    $pyPath = (Get-Command python.exe -ErrorAction SilentlyContinue).Source
}
& $pyPath -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python 3.11+ is required."
    exit 1
}
& $pyPath --version

# --- 2. Validate uv ------------------------------------------------------
Step "Validating uv"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Error "uv is required. Install: powershell -c 'irm https://astral.sh/uv/install.ps1 | iex'"
    exit 1
}
& uv --version

# --- 3. Sync dependencies -------------------------------------------------
Step "Synchronizing dependencies"
& uv sync --no-install-project --extra dev
if ($LASTEXITCODE -ne 0) { Write-Error "uv sync failed."; exit 1 }
if ($Target -eq "app" -or $Target -eq "app-onefile") {
    & uv pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { Write-Error "failed to install pyinstaller."; exit 1 }
}

# --- 4. Run target ---------------------------------------------------------
switch ($Target) {
    "build" {
        Step "Building wheel + sdist"
        & uv build
        if ($LASTEXITCODE -ne 0) { Write-Error "build failed."; exit 1 }
    }
    "app" {
        Step "Building PyInstaller onedir app"
        & uv run pyinstaller reelforge.spec --noconfirm
        if ($LASTEXITCODE -ne 0) { Write-Error "pyinstaller failed."; exit 1 }
        Step "Smoke test: --help"
        & .\dist\reelforge\reelforge.exe --help
        if ($LASTEXITCODE -ne 0) { Write-Error "smoke test failed."; exit 1 }
    }
    "app-onefile" {
        Step "Building PyInstaller onefile app"
        & uv run pyinstaller reelforge.spec --noconfirm --onefile
        if ($LASTEXITCODE -ne 0) { Write-Error "pyinstaller failed."; exit 1 }
        Step "Smoke test: --help"
        & .\dist\reelforge.exe --help
        if ($LASTEXITCODE -ne 0) { Write-Error "smoke test failed."; exit 1 }
    }
    "test" {
        Step "Running pytest"
        & uv run pytest -q
        if ($LASTEXITCODE -ne 0) { Write-Error "tests failed."; exit 1 }
    }
    "clean" {
        Step "Cleaning build artifacts"
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue build, dist, reelforge.egg-info
    }
}

Write-Host "`nDone: $Target" -ForegroundColor Green
exit 0
