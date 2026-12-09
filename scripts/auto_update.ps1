param(
    [switch]$Check,
    [switch]$Apply,
    [switch]$Restart,
    [switch]$Force,
    [switch]$ExitCodeOnUpdate,
    [string]$InstallDir = "",
    [string]$Repo = "nhatanh6900/PQminer",
    [string]$Branch = "main",
    [string]$GpuProfile = "auto"
)

$ErrorActionPreference = "Stop"

if (-not $Check -and -not $Apply) { $Check = $true }

if (-not $InstallDir) {
    if ($PSScriptRoot -and (Test-Path (Join-Path (Split-Path $PSScriptRoot -Parent) ".pqminer_release_state.json"))) {
        $InstallDir = Split-Path $PSScriptRoot -Parent
    } elseif ($PSScriptRoot -and (Test-Path (Join-Path (Split-Path $PSScriptRoot -Parent) "profit_guard_v110.py"))) {
        $InstallDir = Split-Path $PSScriptRoot -Parent
    } else {
        $InstallDir = "C:\PQminer"
    }
}

$ts = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$latestUrl = "https://raw.githubusercontent.com/$Repo/$Branch/release/latest.json?ts=$ts"
$apiLatestUrl = "https://api.github.com/repos/$Repo/releases/latest"
$stateFile = Join-Path $InstallDir ".pqminer_release_state.json"

$manifest = $null
try {
    $manifest = Invoke-RestMethod -Uri $latestUrl -Headers @{"User-Agent" = "pqminer-win-updater"; "Cache-Control" = "no-cache"} -TimeoutSec 20
} catch {
    Write-Warning "Raw latest.json fetch failed, falling back to GitHub Releases API..."
    $gh = Invoke-RestMethod -Uri $apiLatestUrl -Headers @{"User-Agent" = "pqminer-win-updater"} -TimeoutSec 20
    $winAsset = $gh.assets | Where-Object { $_.name -like "*-Win64.zip" } | Select-Object -First 1
    if (-not $winAsset) { throw "No Win64.zip asset found in latest GitHub Release" }
    $manifest = [pscustomobject]@{
        tag         = $gh.tag_name
        code_commit = $gh.target_commitish
        assets      = [pscustomobject]@{
            win64 = [pscustomobject]@{
                name   = $winAsset.name
                url    = $winAsset.browser_download_url
                sha256 = ""
            }
        }
    }
}

$latestTag = [string]$manifest.tag
$latestCommit = [string]$manifest.code_commit
$winInfo = $manifest.assets.win64
if (-not $winInfo -or -not $winInfo.url) {
    throw "Release $latestTag does not include a Win64 asset yet."
}
$assetUrl = [string]$winInfo.url
$assetSha = ([string]$winInfo.sha256).ToLowerInvariant()

$curTag = ""
$curSha = ""
if (Test-Path $stateFile) {
    try {
        $st = Get-Content $stateFile -Raw | ConvertFrom-Json
        $curTag = [string]$st.tag
        $curSha = ([string]$st.win64_sha256).ToLowerInvariant()
    } catch {}
}

$needsUpdate = ($latestTag -ne $curTag) -or ($assetSha -and $curSha -and ($assetSha -ne $curSha))
$updFlag = if ($needsUpdate) { "1" } else { "0" }
Write-Host ("INSTALL_DIR=" + $InstallDir + " CURRENT_TAG=" + $(if ($curTag) { $curTag } else { "none" }) + " LATEST_TAG=" + $latestTag + " LATEST_COMMIT=" + $latestCommit + " UPDATE_AVAILABLE=" + $updFlag)

if (-not $Apply) {
    if ($needsUpdate -and $ExitCodeOnUpdate) { exit 10 }
    exit 0
}

if (-not $needsUpdate -and -not $Force) {
    Write-Host "[AUTO-UPDATE] Already up to date ($latestTag). Pass -Force to reinstall."
    exit 0
}

$tmpDir = Join-Path $env:TEMP ("pqminer_win_upd_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir | Out-Null
try {
    $zipPath = Join-Path $tmpDir "release-win64.zip"
    Invoke-WebRequest -Uri $assetUrl -OutFile $zipPath -UseBasicParsing -TimeoutSec 120
    if ($assetSha) {
        $gotSha = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
        if ($gotSha -ne $assetSha) {
            throw "SHA-256 mismatch: expected=$assetSha got=$gotSha"
        }
    }

    $extDir = Join-Path $tmpDir "pkg"
    Expand-Archive -Path $zipPath -DestinationPath $extDir -Force

    $sumsFile = Join-Path $extDir "SHA256SUMS.txt"
    if (Test-Path $sumsFile) {
        foreach ($line in (Get-Content $sumsFile)) {
            if ($line -match '^\s*([0-9a-fA-F]{64})\s+(.+?)\s*$') {
                $exp = $Matches[1].ToLowerInvariant()
                $rel = ($Matches[2] -replace '^\*+', '') -replace '/', '\'
                $fp = Join-Path $extDir $rel
                if (-not (Test-Path $fp)) { throw "Missing file from SHA256SUMS: $rel" }
                $act = (Get-FileHash -Algorithm SHA256 $fp).Hash.ToLowerInvariant()
                if ($act -ne $exp) { throw "Inner SHA256 mismatch for ${rel}: expected=$exp got=$act" }
            }
        }
    }

    $binDir = Join-Path $InstallDir "bin"
    $buildDir = Join-Path $InstallDir "build"
    $scriptsDir = Join-Path $InstallDir "scripts"
    foreach ($d in @($InstallDir, $binDir, $buildDir, $scriptsDir)) {
        if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
    }

    function Install-Atomic([string]$Src, [string]$Dst) {
        $tmpDst = "$Dst.tmp"
        Copy-Item -Path $Src -Destination $tmpDst -Force
        Move-Item -Path $tmpDst -Destination $Dst -Force
    }

    foreach ($exe in @("neb-combined-miner.exe", "neb-tess-miner.exe")) {
        $srcExe = Join-Path $extDir ("bin\" + $exe)
        if (Test-Path $srcExe) {
            Install-Atomic $srcExe (Join-Path $binDir $exe)
            Install-Atomic $srcExe (Join-Path $buildDir $exe)
        }
    }

    $extScripts = Join-Path $extDir "scripts"
    if (Test-Path $extScripts) {
        Get-ChildItem $extScripts -File | ForEach-Object {
            Install-Atomic $_.FullName (Join-Path $scriptsDir $_.Name)
        }
    }

    # Verify executables run cleanly
    $combExe = Join-Path $binDir "neb-combined-miner.exe"
    if (Test-Path $combExe) {
        & $combExe --version | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "neb-combined-miner.exe --version failed" }
    }
    $tessExe = Join-Path $binDir "neb-tess-miner.exe"
    if (Test-Path $tessExe) {
        & $tessExe --version | Out-Null
    }

    $newState = [ordered]@{
        tag             = $latestTag
        code_commit     = $latestCommit
        win64_sha256    = $assetSha
        applied_at_unix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    }
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($stateFile, ($newState | ConvertTo-Json -Depth 4), $utf8NoBom)
    Write-Host "[AUTO-UPDATE] Applied Windows release $latestTag cleanly to $InstallDir"

    if ($Restart) {
        $pyScript = Join-Path $scriptsDir "profit_guard_v110.py"
        if (Test-Path $pyScript) {
            Get-CimInstance Win32_Process -Filter "CommandLine LIKE '%profit_guard_v110.py%'" -ErrorAction SilentlyContinue | ForEach-Object {
                Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
            }
            $logOut = Join-Path $InstallDir "profit_guard_v110.log"
            $p = Start-Process -FilePath "python" -ArgumentList @($pyScript, "--gpu-profile", $GpuProfile, "--combined-bin", $combExe, "--prefork-bin", $tessExe) -RedirectStandardOutput $logOut -RedirectStandardError "$logOut.err" -WindowStyle Hidden -PassThru
            Write-Host "[AUTO-UPDATE] Restarted profit_guard_v110.py pid=$($p.Id)"
        }
    }
}
finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
