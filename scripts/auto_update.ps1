param(
    [switch]$Check,
    [switch]$Apply,
    [switch]$Restart,
    [switch]$Force,
    [switch]$ExitCodeOnUpdate,
    [switch]$RequireGpg,
    [string]$InstallDir = "",
    [string]$Repo = "nhatanh6900/PQminer",
    [string]$Branch = "main",
    [string]$GpuProfile = "auto",
    [string]$GpgFingerprint = "FFF244B0A4A2B64F4773F3055A75545D7BB619B6"
)

$ErrorActionPreference = "Stop"

if (-not $Check -and -not $Apply) { $Check = $true }

function Test-InstallMarkers([string]$Dir) {
    if ([string]::IsNullOrWhiteSpace($Dir) -or -not (Test-Path $Dir)) { return $false }
    foreach ($m in @(".pqminer_release_state.json", "smart_dual_config.json", "neb-combined-miner.exe", "profit_guard_v110.py")) {
        if (Test-Path (Join-Path $Dir $m)) { return $true }
    }
    foreach ($m in @("bin\neb-combined-miner.exe", "build\neb-combined-miner.exe", "scripts\smart_dual_win.ps1")) {
        if (Test-Path (Join-Path $Dir $m)) { return $true }
    }
    return $false
}

if (-not $InstallDir) {
    $cwd = (Get-Location).Path
    $scriptParent = if ($PSScriptRoot) { Split-Path $PSScriptRoot -Parent } else { "" }
    $scriptLeaf = if ($PSScriptRoot) { Split-Path $PSScriptRoot -Leaf } else { "" }
    if ($scriptParent -and ($scriptLeaf -ieq "scripts") -and (Test-InstallMarkers $scriptParent)) {
        $InstallDir = $scriptParent
    } elseif ($PSScriptRoot -and (Test-InstallMarkers $PSScriptRoot)) {
        $InstallDir = $PSScriptRoot
    } elseif ($scriptParent -and (Test-InstallMarkers $scriptParent)) {
        $InstallDir = $scriptParent
    } elseif (Test-InstallMarkers $cwd) {
        $InstallDir = $cwd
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
    $sumsAsset = $gh.assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1
    $sigAsset  = $gh.assets | Where-Object { $_.name -eq "SHA256SUMS.txt.asc" } | Select-Object -First 1
    $apiSha = ""
    if ($sumsAsset) {
        $sumsTxt = Invoke-RestMethod -Uri $sumsAsset.browser_download_url -Headers @{"User-Agent" = "pqminer-win-updater"} -TimeoutSec 20
        foreach ($ln in ($sumsTxt -split "`r?`n")) {
            if ($ln -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                if ($Matches[2] -eq $winAsset.name) {
                    $apiSha = $Matches[1].ToLowerInvariant()
                    break
                }
            }
        }
    }
    $assetsObj = [pscustomobject]@{
        win64 = [pscustomobject]@{
            name   = $winAsset.name
            url    = $winAsset.browser_download_url
            sha256 = $apiSha
        }
    }
    if ($sumsAsset) {
        $assetsObj | Add-Member -NotePropertyName sha256sums -NotePropertyValue ([pscustomobject]@{ name = "SHA256SUMS.txt"; url = $sumsAsset.browser_download_url })
    }
    if ($sigAsset) {
        $assetsObj | Add-Member -NotePropertyName sha256sums_sig -NotePropertyValue ([pscustomobject]@{ name = "SHA256SUMS.txt.asc"; url = $sigAsset.browser_download_url })
    }
    $manifest = [pscustomobject]@{
        tag         = $gh.tag_name
        code_commit = $gh.target_commitish
        assets      = $assetsObj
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
if ($assetSha -notmatch '^[0-9a-f]{64}$') {
    throw "Refusing unverified update for ${latestTag}: expected 64-hex SHA256 digest in manifest/SHA256SUMS.txt."
}

$curTag = ""
$curSha = ""
if (Test-Path $stateFile) {
    try {
        $st = Get-Content $stateFile -Raw | ConvertFrom-Json
        $curTag = [string]$st.tag
        $curSha = ([string]$st.win64_sha256).ToLowerInvariant()
    } catch {}
}

$needsUpdate = ($latestTag -ne $curTag) -or ($assetSha -ne $curSha)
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
$backupDir = Join-Path $tmpDir "backup"
New-Item -ItemType Directory -Path $tmpDir, $backupDir | Out-Null
$backups = @()

function Stop-LockedMinersInDir([string]$Dir) {
    $esc = [regex]::Escape($Dir)
    $stopped = $false
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | ForEach-Object {
        $nm = ([string]$_.Name).ToLowerInvariant()
        $cmd = [string]$_.CommandLine
        $exe = [string]$_.ExecutablePath
        $inDir = ($exe -match $esc) -or ($cmd -match $esc)
        if ($inDir -and (
            ($nm -eq "powershell.exe" -and $cmd -match "smart_dual_win\.ps1") -or
            $nm -eq "neb-combined-miner.exe" -or
            $nm -eq "neb-tess-miner.exe" -or
            $nm -eq "peakminer.exe"
        )) {
            Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
            $stopped = $true
        }
    }
    if ($stopped) { Start-Sleep -Milliseconds 600 }
    return $stopped
}

try {
    $gpgCmd = Get-Command gpg -ErrorAction SilentlyContinue
    if ($gpgCmd -or $RequireGpg) {
        if (-not $gpgCmd) {
            throw "Refusing update: -RequireGpg specified but 'gpg' is not available on PATH."
        }
        $sumsUrl = if ($manifest.assets.sha256sums -and $manifest.assets.sha256sums.url) { [string]$manifest.assets.sha256sums.url } else { "https://github.com/$Repo/releases/download/$latestTag/SHA256SUMS.txt" }
        $sigUrl  = if ($manifest.assets.sha256sums_sig -and $manifest.assets.sha256sums_sig.url) { [string]$manifest.assets.sha256sums_sig.url } else { "https://github.com/$Repo/releases/download/$latestTag/SHA256SUMS.txt.asc" }
        $outerSums = Join-Path $tmpDir "outer_SHA256SUMS.txt"
        $outerSig  = Join-Path $tmpDir "outer_SHA256SUMS.txt.asc"
        $pubAsc    = Join-Path $tmpDir "pqminer-release-signing.asc"
        $gpgHome   = Join-Path $tmpDir "gnupghome"
        New-Item -ItemType Directory -Path $gpgHome | Out-Null
        Invoke-WebRequest -Uri $sumsUrl -OutFile $outerSums -UseBasicParsing -TimeoutSec 30
        Invoke-WebRequest -Uri $sigUrl  -OutFile $outerSig  -UseBasicParsing -TimeoutSec 30
        $localPub1 = if ($PSScriptRoot) { Join-Path (Split-Path $PSScriptRoot -Parent) "KEYS\pqminer-release-signing.asc" } else { "" }
        $localPub2 = Join-Path $InstallDir "KEYS\pqminer-release-signing.asc"
        if ($localPub1 -and (Test-Path $localPub1)) {
            Copy-Item $localPub1 $pubAsc -Force
        } elseif (Test-Path $localPub2) {
            Copy-Item $localPub2 $pubAsc -Force
        } else {
            Invoke-WebRequest -Uri "https://raw.githubusercontent.com/$Repo/$Branch/KEYS/pqminer-release-signing.asc" -OutFile $pubAsc -UseBasicParsing -TimeoutSec 30
        }
        $null = & $gpgCmd.Source --homedir $gpgHome --batch --import $pubAsc 2>&1
        $fprOut = & $gpgCmd.Source --homedir $gpgHome --with-colons --fingerprint 2>$null
        $impFpr = ""
        foreach ($fln in $fprOut) {
            if ($fln -match '^fpr:+([0-9A-Fa-f]{40}):') { $impFpr = $Matches[1].ToUpperInvariant(); break }
        }
        $expFpr = $GpgFingerprint.ToUpperInvariant()
        if ($impFpr -ne $expFpr) {
            throw "GPG key fingerprint mismatch: expected=$expFpr got=$impFpr"
        }
        $null = & $gpgCmd.Source --homedir $gpgHome --batch --verify $outerSig $outerSums 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "GPG signature verification failed for SHA256SUMS.txt.asc"
        }
        $signedSha = ""
        foreach ($sln in (Get-Content $outerSums)) {
            if ($sln -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
                if ($Matches[2] -eq $winInfo.name) { $signedSha = $Matches[1].ToLowerInvariant(); break }
            }
        }
        if (-not $signedSha -or $signedSha -ne $assetSha) {
            throw "Win64 SHA256 ($assetSha) does not match GPG-signed SHA256SUMS.txt ($signedSha)"
        }
        Write-Host "[AUTO-UPDATE] Verified GPG signature (fpr=$impFpr) + signed SHA256 for $($winInfo.name)"
    } else {
        Write-Warning "[AUTO-UPDATE] gpg.exe not found on PATH; proceeding with SHA-256 verification only (pass -RequireGpg to enforce GPG)."
    }

    $zipPath = Join-Path $tmpDir "release-win64.zip"
    Invoke-WebRequest -Uri $assetUrl -OutFile $zipPath -UseBasicParsing -TimeoutSec 120
    $gotSha = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
    if ($gotSha -ne $assetSha) {
        throw "SHA-256 mismatch: expected=$assetSha got=$gotSha"
    }

    $extDir = Join-Path $tmpDir "pkg"
    Expand-Archive -Path $zipPath -DestinationPath $extDir -Force

    $sumsFile = Join-Path $extDir "SHA256SUMS.txt"
    if (-not (Test-Path $sumsFile)) {
        throw "Extracted Win64 archive is missing SHA256SUMS.txt"
    }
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

    # Verify extracted binaries BEFORE touching live InstallDir!
    $extComb = Join-Path $extDir "bin\neb-combined-miner.exe"
    if (Test-Path $extComb) {
        & $extComb --version | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Staged neb-combined-miner.exe --version failed (rc=$LASTEXITCODE)" }
    }
    $extTess = Join-Path $extDir "bin\neb-tess-miner.exe"
    if (Test-Path $extTess) {
        & $extTess --version | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Staged neb-tess-miner.exe --version failed (rc=$LASTEXITCODE)" }
    }

    $binDir = Join-Path $InstallDir "bin"
    $buildDir = Join-Path $InstallDir "build"
    $scriptsDir = Join-Path $InstallDir "scripts"
    foreach ($d in @($InstallDir, $binDir, $buildDir, $scriptsDir)) {
        if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }
    }

    $wasRunning = Stop-LockedMinersInDir $InstallDir

    function Install-AtomicWithBackup([string]$Src, [string]$Dst) {
        if (Test-Path $Dst) {
            $bakPath = Join-Path $backupDir ([Guid]::NewGuid().ToString("N"))
            Copy-Item -Path $Dst -Destination $bakPath -Force
            $script:backups += @{ Dst = $Dst; Bak = $bakPath }
        } else {
            $script:backups += @{ Dst = $Dst; Bak = "" }
        }
        $tmpDst = "$Dst.tmp"
        Copy-Item -Path $Src -Destination $tmpDst -Force
        Move-Item -Path $tmpDst -Destination $Dst -Force
    }

    foreach ($exe in @("neb-combined-miner.exe", "neb-tess-miner.exe")) {
        $srcExe = Join-Path $extDir ("bin\" + $exe)
        if (Test-Path $srcExe) {
            Install-AtomicWithBackup $srcExe (Join-Path $binDir $exe)
            Install-AtomicWithBackup $srcExe (Join-Path $buildDir $exe)
            if (Test-Path (Join-Path $InstallDir $exe)) {
                Install-AtomicWithBackup $srcExe (Join-Path $InstallDir $exe)
            }
        }
    }

    $extScripts = Join-Path $extDir "scripts"
    if (Test-Path $extScripts) {
        Get-ChildItem $extScripts -File | ForEach-Object {
            Install-AtomicWithBackup $_.FullName (Join-Path $scriptsDir $_.Name)
            if (Test-Path (Join-Path $InstallDir $_.Name)) {
                Install-AtomicWithBackup $_.FullName (Join-Path $InstallDir $_.Name)
            }
        }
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

    if ($Restart -or $wasRunning) {
        $vbs = Join-Path $InstallDir "smart_dual_hidden.vbs"
        $cfgJson = Join-Path $InstallDir "smart_dual_config.json"
        if ((Test-Path $vbs) -and (Test-Path $cfgJson)) {
            Start-Process -FilePath "wscript.exe" -ArgumentList @("//B", "//NoLogo", $vbs) -WindowStyle Hidden | Out-Null
            Write-Host "[AUTO-UPDATE] Restarted Smart Dual Watchdog via $vbs"
        } elseif ($Restart) {
            Write-Warning "[AUTO-UPDATE] Skipping -Restart: no configured smart_dual_config.json + smart_dual_hidden.vbs found in $InstallDir. Run smart_dual_win.ps1 -InstallWatchdog with your wallets first."
        }
    }
}
catch {
    if ($backups.Count -gt 0) {
        Write-Warning "[AUTO-UPDATE] Rolling back $($backups.Count) modified file(s) due to error: $_"
        for ($i = $backups.Count - 1; $i -ge 0; $i--) {
            $b = $backups[$i]
            try {
                if ($b.Bak -and (Test-Path $b.Bak)) {
                    Copy-Item -Path $b.Bak -Destination $b.Dst -Force
                } elseif (-not $b.Bak -and (Test-Path $b.Dst)) {
                    Remove-Item -Path $b.Dst -Force -ErrorAction SilentlyContinue
                }
            } catch {}
        }
    }
    throw
}
finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
