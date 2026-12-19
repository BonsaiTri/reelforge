param(
    [Parameter(Mandatory)][string]$RuntimeRoot,
    [Parameter(Mandatory)][string]$ReelForgeExe,
    [int]$Port = 18765,
    [switch]$NoWindow,
    [string]$ReadyFile,
    [string]$ProfileRoot
)
$ErrorActionPreference = 'Stop'
$srv = $null
try {
    if ($Port -lt 1 -or $Port -gt 65535) { throw "Port must be 1..65535" }
    if ($ReadyFile -and $ReadyFile.Contains('"')) { throw "ReadyFile must not contain double quotes" }
    $rt = (Resolve-Path -LiteralPath $RuntimeRoot).Path
    $exe = (Resolve-Path -LiteralPath $ReelForgeExe).Path
    $py = Join-Path $rt 'ming-venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $py)) { throw "Python not found: $py" }
    $ffDir = Join-Path (Split-Path $exe) 'bin'
    $ffmpeg = Join-Path $ffDir 'ffmpeg.exe'
    $ffprobe = Join-Path $ffDir 'ffprobe.exe'
    foreach ($f in @($ffmpeg, $ffprobe)) {
        if (-not (Test-Path -LiteralPath $f)) { throw "Missing: $f" }
    }
    $upstream = Join-Path $rt 'ming-upstream'
    $checkpoint = Join-Path $rt 'ming-model'
    $guid = [System.Guid]::NewGuid().ToString('N').Substring(0, 8)
    $logOut = Join-Path $rt "ming-server-$guid.log"
    $logErr = Join-Path $rt "ming-server-$guid.err"
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
    try { $listener.Start() } catch { throw "Port $Port is unavailable" } finally { $listener.Stop() }
    Write-Host "Tip: Motion > Script to video > Narration voice > Local Ming TTS or Auto"
    $saved = @{}
    foreach ($key in @(
        'HYPERFRAMES_FFMPEG_PATH', 'HYPERFRAMES_FFPROBE_PATH',
        'REELFORGE_TTS_URL', 'REELFORGE_TTS_MODEL', 'REELFORGE_MOTION_VOICE', 'REELFORGE_LOCAL_MING_PORT',
        'REELFORGE_TTS_KEY', 'REELFORGE_TTS_VOICE', 'REELFORGE_TTS_REF', 'REELFORGE_TTS_REF_TEXT',
        'LOCALAPPDATA', 'npm_config_cache'
    )) { $saved[$key] = [System.Environment]::GetEnvironmentVariable($key) }
    try {
        $env:HYPERFRAMES_FFMPEG_PATH = $ffmpeg
        $env:HYPERFRAMES_FFPROBE_PATH = $ffprobe
        $env:REELFORGE_TTS_URL = "http://127.0.0.1:$Port"
        $env:REELFORGE_TTS_MODEL = 'inclusionAI/Ming-3.0-tts-0.5B'
        $env:REELFORGE_MOTION_VOICE = 'ming'
        Remove-Item Env:REELFORGE_TTS_KEY -ErrorAction SilentlyContinue
        Remove-Item Env:REELFORGE_TTS_VOICE -ErrorAction SilentlyContinue
        Remove-Item Env:REELFORGE_TTS_REF -ErrorAction SilentlyContinue
        Remove-Item Env:REELFORGE_TTS_REF_TEXT -ErrorAction SilentlyContinue
        $pyArgs = "-u `"$PSScriptRoot\ming_local_server.py`" --upstream `"$upstream`" --checkpoint `"$checkpoint`" --port $Port"
        $srv = Start-Process -FilePath $py -ArgumentList $pyArgs -PassThru -NoNewWindow -RedirectStandardOutput $logOut -RedirectStandardError $logErr
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $ready = $false
        while ($sw.Elapsed.TotalSeconds -lt 120) {
            Start-Sleep -Milliseconds 500
            if ($srv.HasExited) { throw "Ming server exited (code $($srv.ExitCode)). See $logErr" }
            try {
                $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port/health")
                $req.Timeout = 2000; $req.ReadWriteTimeout = 2000
                $req.Proxy = $null; $req.AllowAutoRedirect = $false
                $resp = $req.GetResponse()
                try {
                    $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
                    $body = $reader.ReadToEnd(); $reader.Close()
                } finally { $resp.Close(); $resp.Dispose() }
                $json = $body | ConvertFrom-Json
                if ($json.model -ne 'inclusionAI/Ming-3.0-tts-0.5B' -or $json.status -ne 'ok') {
                    throw "Unexpected health response"
                }
                $ready = $true; break
            } catch [System.Net.WebException] { }
        }
        if (-not $ready) { throw "Ming server not ready after 120s. See $logErr" }
        Write-Host "Ming TTS healthy on port $Port"
        $env:REELFORGE_LOCAL_MING_PORT = [string]$Port
        if ($ProfileRoot) {
            if (-not (Test-Path -LiteralPath $ProfileRoot)) { New-Item -ItemType Directory -Path $ProfileRoot -Force | Out-Null }
            $ProfileRoot = (Resolve-Path -LiteralPath $ProfileRoot).Path
            if (-not $env:npm_config_cache) {
                $laDir = [System.Environment]::GetEnvironmentVariable('LOCALAPPDATA')
                if ($laDir) {
                    $candidate = Join-Path $laDir 'npm-cache'
                    if (Test-Path -LiteralPath $candidate) { $env:npm_config_cache = $candidate }
                }
            }
            $env:LOCALAPPDATA = $ProfileRoot
        }
        $appArgs = @()
        if ($NoWindow) { $appArgs += '--no-window' }
        if ($ReadyFile) { $appArgs += "--ready-file `"$ReadyFile`"" }
        $app = if ($appArgs.Count -gt 0) {
            Start-Process -FilePath $exe -ArgumentList $appArgs -PassThru
        } else {
            Start-Process -FilePath $exe -PassThru
        }
        $app.WaitForExit()
    } finally {
        foreach ($key in @(
            'HYPERFRAMES_FFMPEG_PATH', 'HYPERFRAMES_FFPROBE_PATH',
            'REELFORGE_TTS_URL', 'REELFORGE_TTS_MODEL', 'REELFORGE_MOTION_VOICE', 'REELFORGE_LOCAL_MING_PORT',
            'REELFORGE_TTS_KEY', 'REELFORGE_TTS_VOICE', 'REELFORGE_TTS_REF', 'REELFORGE_TTS_REF_TEXT',
            'LOCALAPPDATA', 'npm_config_cache'
        )) {
            if ($null -ne $saved[$key]) { [System.Environment]::SetEnvironmentVariable($key, $saved[$key]) }
            else { Remove-Item "Env:$key" -ErrorAction SilentlyContinue }
        }
    }
} finally {
    if ($srv -and -not $srv.HasExited) {
        & "$env:SystemRoot\System32\taskkill.exe" /PID $srv.Id /T /F 2>$null
    }
}
