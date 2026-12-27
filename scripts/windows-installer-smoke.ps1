# Runs a real installer lifecycle under a new, disposable standard Windows account.
# See docs/implementation/windows-installer-qualification.md before running.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Fresh', 'Upgrade')][string]$Scenario,
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$CandidateSha256,
    [Parameter(Mandatory)][string]$CandidateVersion,
    [Parameter(Mandatory)][string]$Evidence,
    [string]$Previous,
    [ValidatePattern('^[0-9a-fA-F]{64}$')][string]$PreviousSha256,
    [string]$PreviousVersion
)

$ErrorActionPreference = 'Stop'
function Require($Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}
function Pass([string]$Message) { Write-Output "PASS $Message" }

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
Require (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) 'Use a disposable standard user, not an administrator.'
Require ($env:USERPROFILE -and $env:LOCALAPPDATA -and $env:APPDATA) 'Windows user profile is not loaded.'
Require ($env:REELFORGE_DISPOSABLE_INSTALL_SMOKE -ceq $identity.User.Value) 'Set the disposable-account opt-in to the current test account SID.'
Require (-not (Test-Path -LiteralPath $Evidence)) 'Use a new evidence directory.'
$Evidence = (New-Item -ItemType Directory -Path $Evidence).FullName

# Do not let configured providers or system-wide developer tools satisfy checks.
Get-ChildItem Env: | Where-Object Name -like 'REELFORGE_*' | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
$env:Path = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\Wbem"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Set-Location -LiteralPath $Evidence

$app = Join-Path $env:LOCALAPPDATA 'Programs\ReelForge'
$data = Join-Path $env:LOCALAPPDATA 'ReelForge'
$exe = Join-Path $app 'ReelForge.exe'
$page = Join-Path $app '_internal\reelforge\web\ui\index.html'
$registry = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{8F3A5C1E-2B47-4E19-9C6A-7D5E01B2A4C7}_is1'
$startLink = Join-Path ([Environment]::GetFolderPath('Programs')) 'ReelForge\ReelForge.lnk'
$desktopLink = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'ReelForge.lnk'
$startUninstall = Join-Path (Split-Path $startLink) 'Uninstall ReelForge.lnk'
foreach ($p in @($app, $data, $registry, $startLink, $desktopLink, $startUninstall)) {
    Require (-not (Test-Path -LiteralPath $p)) "Profile is not clean: $p"
}
Require (-not (Get-Command git,ffprobe,ffmpeg,node,uv -ErrorAction SilentlyContinue)) 'Developer tools unexpectedly resolve on the smoke test PATH.'
Pass 'clean profile, standard user, no Git or external rendering tools on PATH'

function Check-Digest([string]$Path, [string]$Digest) {
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash
    Require ($actual -eq $Digest) "Unexpected setup hash for $Path ($actual)"
    Pass "installer SHA256 $actual"
}
function Invoke-Setup([string]$File, [string]$Step) {
    $log = Join-Path $Evidence "$Step.inno.log"
    $proc = Start-Process -FilePath $File -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/TASKS=desktopicon', "/LOG=`"$log`"" -Wait -PassThru
    return $proc.ExitCode
}
function Check-Registration([string]$Version) {
    $info = Get-ItemProperty -LiteralPath $registry
    Require ($info.DisplayVersion -ceq $Version) "Expected version $Version, received $($info.DisplayVersion)."
    Require ($info.InstallLocation.TrimEnd('\') -eq $app) "Unexpected install location $($info.InstallLocation)."
    Require ((Test-Path -LiteralPath $exe) -and (Test-Path -LiteralPath $page)) 'Missing installed EXE or UI.'
}
function Check-Links {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($link in @($startLink, $desktopLink)) {
        Require (Test-Path -LiteralPath $link) "Missing shortcut $link"
        Require ($shell.CreateShortcut($link).TargetPath -eq $exe) "Shortcut does not target installed app: $link"
    }
    Require (Test-Path -LiteralPath $startUninstall) 'Missing Start Menu uninstall shortcut.'
    Pass 'Start Menu and desktop shortcuts point to the per-user installation'
}
function Start-App([string]$Step) {
    $ready = Join-Path $Evidence "$Step.ready"
    $proc = Start-Process -FilePath $exe -ArgumentList '--no-window', '--ready-file', "`"$ready`"" -PassThru
    $script:spawned += $proc
    $deadline = [DateTime]::UtcNow.AddSeconds(90)
    do {
        Require (-not ($proc.HasExited -and $proc.ExitCode -ne 0)) "Installed app exited with $($proc.ExitCode) at $Step."
        if (Test-Path -LiteralPath $ready) {
            $url = (Get-Content -LiteralPath $ready -Raw).Trim()
            if ($url -match '^http://127\.0\.0\.1:\d+/?$') {
                return @{ Proc = $proc; Url = $url.TrimEnd('/') }
            }
        }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "No loopback ready URL for $Step."
}
function Check-App([string]$Step) {
    $primary = Start-App "$Step-primary"
    $url = $primary.Url
    $health = Invoke-WebRequest -UseBasicParsing -Uri "$url/health" -TimeoutSec 30
    Require ($health.StatusCode -eq 200) 'Installed app health route did not respond.'
    $html = (Invoke-WebRequest -UseBasicParsing -Uri "$url/" -TimeoutSec 30).Content
    $dashboard = (Invoke-WebRequest -UseBasicParsing -Uri "$url/dashboard.js" -TimeoutSec 30).Content
    Require (($html -match 'Motion Studio') -and ($dashboard -match 'Stop ReelForge')) 'Installed UI is missing the Studio or lifecycle controls.'
    $initial = Invoke-RestMethod -Uri "$url/api/system" -TimeoutSec 30
    Require ($initial.owner.pid -eq $primary.Proc.Id) 'The ready URL is not owned by the just-started executable.'
    $again = Start-App "$Step-duplicate"
    Require ($again.Url -eq $url) 'Duplicate launch did not reconnect to the same instance.'
    Require ($again.Proc.WaitForExit(30000) -and $again.Proc.ExitCode -eq 0) 'Duplicate launcher did not exit cleanly.'
    $current = Invoke-RestMethod -Uri "$url/api/system" -TimeoutSec 30
    Require ($initial.owner.instance -ceq $current.owner.instance) 'Duplicate launch replaced the owner.'
    $session = Invoke-RestMethod -Uri "$url/api/session" -TimeoutSec 30
    $body = @{ policy = 'idle'; intent = $current.intent } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Post -Uri "$url/api/system/shutdown" -TimeoutSec 30 -ContentType 'application/json' -Body $body -Headers @{ Origin = $url; 'X-ReelForge-Session' = $session.token } | Out-Null
    Require ($primary.Proc.WaitForExit(30000) -and $primary.Proc.ExitCode -eq 0) 'Installed app did not stop cleanly.'
    Pass "$Step health, Studio UI, duplicate launch and graceful shutdown"
}
function New-Fixture {
    $dir = Join-Path $data 'work\installer-test-fixture'
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $file = Join-Path $dir 'user-project.txt'
    Set-Content -LiteralPath $file -Value 'Synthetic project: preserve this file across setup and uninstall.' -Encoding UTF8
    return @{ Path = $file; Hash = (Get-FileHash -LiteralPath $file).Hash }
}
function Check-Fixture($Fixture) {
    Require ((Get-FileHash -LiteralPath $Fixture.Path).Hash -eq $Fixture.Hash) 'The per-user project fixture changed.'
}
function Invoke-Uninstall($Fixture) {
    $uninstall = (Get-ItemProperty -LiteralPath $registry).UninstallString.Trim('"')
    Require ((Split-Path $uninstall) -eq $app) "Unexpected uninstaller path: $uninstall"
    $log = Join-Path $Evidence 'uninstall.inno.log'
    $proc = Start-Process -FilePath $uninstall -ArgumentList '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$log`"" -Wait -PassThru
    Require ($proc.ExitCode -eq 0) "Uninstall returned $($proc.ExitCode)."
    foreach ($p in @($registry, $exe, $page, $startLink, $startUninstall, $desktopLink)) {
        Require (-not (Test-Path -LiteralPath $p)) "Uninstall left an installed component: $p"
    }
    Check-Fixture $Fixture
    Pass 'uninstall removed installed executable, registration and shortcuts; user project retained'
}

$script:spawned = @()
try {
    Check-Digest $Candidate $CandidateSha256
    if ($Scenario -eq 'Upgrade') {
        Require ($Previous -and $PreviousSha256 -and $PreviousVersion) 'Upgrade requires the previous artifact, digest and version.'
        Check-Digest $Previous $PreviousSha256
        Require ((Invoke-Setup $Previous 'previous-install') -eq 0) 'Previous installer failed.'
        Check-Registration $PreviousVersion
        Check-App 'previous'
        $fixture = New-Fixture
        $uiHash = (Get-FileHash -LiteralPath $page).Hash
        $lock = [IO.File]::Open($exe, 'Open', 'Read', 'Read')
        try { $code = Invoke-Setup $Candidate 'locked-upgrade' } finally { $lock.Dispose() }
        Require ($code -eq 7) "Expected installer preflight rejection (7) while executable is locked; got $code."
        Check-Registration $PreviousVersion
        Check-Fixture $fixture
        Require ((Get-FileHash -LiteralPath $page).Hash -eq $uiHash) 'Rejected upgrade modified the existing UI.'
        Pass 'locked upgrade rejected before changing the existing installation or project'
    }

    Require ((Invoke-Setup $Candidate 'candidate-install') -eq 0) 'Candidate installer failed.'
    Check-Registration $CandidateVersion
    Check-Links
    Check-App 'candidate'
    if ($Scenario -eq 'Upgrade') {
        Check-Fixture $fixture
        Pass "in-place upgrade $PreviousVersion -> $CandidateVersion preserved the project"
        Remove-Item -LiteralPath $page
        Require ((Invoke-Setup $Candidate 'repair') -eq 0) 'Repair via installer rerun failed.'
        Check-Registration $CandidateVersion
        Check-Links
        Check-App 'repaired'
        Check-Fixture $fixture
        Pass 'installer rerun restored the missing UI and preserved the project'
    } else {
        $fixture = New-Fixture
        $proc = Start-Process -FilePath $exe -ArgumentList '--no-window', '--verify-local' -PassThru
        $script:spawned += $proc
        Require ($proc.WaitForExit(600000) -and $proc.ExitCode -eq 0) 'Installed CPU inference self-test did not pass.'
        $desktopLog = Join-Path $data 'logs\desktop.log'
        Require ((Get-Content -LiteralPath $desktopLog -Raw) -match 'Offline inference: .*ming_seconds') 'CPU inference success was not recorded.'
        Pass 'installed CPU inference: YOLO, DeepFilterNet and Ming'
    }
    Invoke-Uninstall $fixture
    Pass "$Scenario lifecycle complete"
} finally {
    foreach ($proc in $script:spawned) {
        if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    }
    $logs = Join-Path $data 'logs'
    if (Test-Path -LiteralPath $logs) { Copy-Item -LiteralPath $logs -Destination $Evidence -Recurse }
}
