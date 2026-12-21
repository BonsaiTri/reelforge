<#
.SYNOPSIS
  ReelForge native build helper (Phase E).

.DESCRIPTION
  Validates tooling, then runs the requested build target.
  FFmpeg is an external prerequisite — it is never bundled.

.PARAMETER Target
  build | app | app-onefile | desktop | installer | test | clean

  desktop   the GUI app bundle (dist\ReelForge) + bundled FFmpeg, self-tested
  installer the one-click installer for this machine (dist\ReelForge-Setup-*.exe)

.EXAMPLE
  .\scripts\build.ps1 -Target build
#>
param(
    [ValidateSet("build", "app", "app-onefile", "desktop", "installer", "test", "clean")]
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
if ($Target -in @("app", "app-onefile", "desktop", "installer")) {
    & uv pip install pyinstaller
    if ($LASTEXITCODE -ne 0) { Write-Error "failed to install pyinstaller."; exit 1 }
}

# --- 4. Run target ---------------------------------------------------------
# DeepFilterLib falls back to Rust on Windows. Do not embed the builder's
# personal Cargo registry path in native diagnostics (also checked at packaging).
if ($Target -in @('desktop', 'installer') -and -not $env:CARGO_ENCODED_RUSTFLAGS) {
    $env:CARGO_ENCODED_RUSTFLAGS = "--remap-path-prefix=$env:USERPROFILE=C:\build"
}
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
        # onefile is selected inside the spec (PyInstaller rejects --onefile with a .spec).
        $env:REELFORGE_ONEFILE = "1"
        & uv run pyinstaller reelforge.spec --noconfirm
        if ($LASTEXITCODE -ne 0) { Write-Error "pyinstaller failed."; exit 1 }
        Remove-Item Env:\REELFORGE_ONEFILE
        Step "Smoke test: --help"
        & .\dist\reelforge.exe --help
        if ($LASTEXITCODE -ne 0) { Write-Error "smoke test failed."; exit 1 }
    }
    "desktop" {
        Step "Installing locked desktop and inference dependencies"
        & uv sync --locked --extra desktop --extra clean --extra reframe --extra align --extra package
        if ($LASTEXITCODE -ne 0) { Write-Error "uv sync failed."; exit 1 }
        Step "Building the desktop app + staging FFmpeg"
        # The step that matters: this self-tests the bundle (starts it, requires
        # a live URL, GETs /, /health, /api/options, /api/doctor). A bundle that
        # starts but serves a blank window fails here instead of shipping.
        & uv run python -m reelforge.package app
        if ($LASTEXITCODE -ne 0) { Write-Error "desktop build failed."; exit 1 }
    }
    "installer" {
        Step "Installing locked desktop and inference dependencies"
        & uv sync --locked --extra desktop --extra clean --extra reframe --extra align --extra package
        if ($LASTEXITCODE -ne 0) { Write-Error "uv sync failed."; exit 1 }
        Step "Building the desktop app, FFmpeg and the installer"
        $offline = @()
        if ($env:REELFORGE_BUILD_PACK) { $offline = @('--local-pack', $env:REELFORGE_BUILD_PACK) }
        & uv run --no-sync python -m reelforge.package windows @offline
        if ($LASTEXITCODE -ne 0) {
            Write-Error "installer build failed. Inno Setup is required: winget install JRSoftware.InnoSetup"
            exit 1
        }
        Step "Artifacts"
        Get-ChildItem dist -File | Select-Object Name, @{N = "MB"; E = { [math]::Round($_.Length / 1MB, 1) } }
    }
    "test" {
        Step "Running pytest"
        & uv run pytest -q
        if ($LASTEXITCODE -ne 0) { Write-Error "tests failed."; exit 1 }
    }
    "clean" {
        Step "Stopping a running ReelForge (it locks dist\ReelForge)"
        Get-Process ReelForge -ErrorAction SilentlyContinue | Stop-Process -Force
        Step "Cleaning build artifacts"
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue build, dist, reelforge.egg-info
    }
}

Write-Host "`nDone: $Target" -ForegroundColor Green
exit 0
