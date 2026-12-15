param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $true)]
    [string]$Title,

    [string]$Notes = "",
    [string]$RepoRoot = "",
    [string]$RepoSlug = "nhatanh6900/PQminer",
    [string]$Branch = "main",
    [string]$NebBin = "/tmp/pqminer_release_stage/v3.1.0-p5/bin/neb-combined-miner",
    [string]$PqhopBin = "/root/pqminer_v3_hop/build/pqminer-v3-hop",
    [string]$TessBin = "/root/neb_tess_v3_oss/build/neb-tess-miner",
    [string]$WinNebBin = "",
    [string]$WinTessBin = "",
    [string[]]$StagePaths = @(),
    [string]$BenchSummaryJson = "{}",
    [string]$GpgFingerprint = "FFF244B0A4A2B64F4773F3055A75545D7BB619B6"
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
    $RepoRoot = Split-Path -Parent $PSScriptRoot
}

function Get-GitHubToken {
    $gcm = "C:\Program Files\Git\ucrt64\bin\git-credential-manager.exe"
    if (-not (Test-Path $gcm)) {
        $cmd = Get-Command git-credential-manager -ErrorAction SilentlyContinue
        if ($cmd) { $gcm = $cmd.Source } else { throw "git-credential-manager.exe not found" }
    }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $gcm
    $psi.Arguments = "get"
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $psi.EnvironmentVariables["GCM_INTERACTIVE"] = "never"
    $p = [System.Diagnostics.Process]::Start($psi)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $bytes = $utf8NoBom.GetBytes("protocol=https`nhost=github.com`n`n")
    $p.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
    $p.StandardInput.BaseStream.Close()
    $out = $p.StandardOutput.ReadToEnd()
    $p.WaitForExit()
    $tok = ($out -split "`r?`n" | Where-Object { $_ -like "password=*" } | ForEach-Object { $_.Substring(9) } | Select-Object -First 1)
    if (-not $tok) { throw "Failed to retrieve GitHub token from GCM (exit=$($p.ExitCode))" }
    return $tok
}

function Invoke-WslBash([string]$ScriptText) {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $b64 = [Convert]::ToBase64String($utf8NoBom.GetBytes(($ScriptText -replace "`r`n", "`n")))
    wsl -d Ubuntu-22.04 -u root -- bash -c "echo $b64 | base64 -d | bash"
    if ($LASTEXITCODE -ne 0) { throw "WSL bash step failed with exit code $LASTEXITCODE" }
}

function Convert-WinPathToWsl([string]$WinPath) {
    $full = [System.IO.Path]::GetFullPath($WinPath)
    return "/mnt/" + $full.Substring(0, 1).ToLower() + ($full.Substring(2) -replace '\\', '/')
}

Push-Location $RepoRoot
try {
    if ($StagePaths.Count -gt 0) {
        foreach ($sp in $StagePaths) {
            git add -- $sp
            if ($LASTEXITCODE -ne 0) { throw "git add failed for $sp" }
        }
        $staged = git diff --cached --name-only
        if ($staged) {
            git commit -m "$Title ($Tag)"
            if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
        }
    }

    $codeCommit = (git rev-parse HEAD).Trim()
    $publishedAt = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $relDir = Join-Path $RepoRoot "release"
    if (-not (Test-Path $relDir)) { New-Item -ItemType Directory -Path $relDir | Out-Null }

    $stageWin = Join-Path $env:TEMP ("pqminer_rel_" + ($Tag -replace '[^A-Za-z0-9._-]', '_'))
    if (Test-Path $stageWin) { Remove-Item -Recurse -Force $stageWin }
    New-Item -ItemType Directory -Path $stageWin | Out-Null

    $winToWslStage = "/mnt/" + $stageWin.Substring(0, 1).ToLower() + ($stageWin.Substring(2) -replace '\\', '/')
    $winToWslRepo = "/mnt/" + $RepoRoot.Substring(0, 1).ToLower() + ($RepoRoot.Substring(2) -replace '\\', '/')

    $assetLinuxName  = "PQminer-Release-$Tag-Linux-x64.tar.gz"
    $assetHiveName   = "PQminer-Release-$Tag-HiveOS.tar.gz"
    $assetWinName    = "PQminer-Release-$Tag-Win64.zip"
    $assetSrcName    = "PQminer-Release-$Tag-Source.tar.gz"

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $pkgArgsPath = Join-Path $stageWin "pkg_args.json"
    $pkgArgsObj = [ordered]@{
        tag          = $Tag
        title        = $Title
        code_commit  = $codeCommit
        published_at = $publishedAt
        neb_bin      = $NebBin
        pqhop_bin    = $PqhopBin
        tess_bin     = $TessBin
        wsl_repo     = $winToWslRepo
        wsl_stage    = $winToWslStage
        linux_asset  = $assetLinuxName
        hive_asset   = $assetHiveName
        src_asset    = $assetSrcName
        bench_json   = $BenchSummaryJson
    }
    [System.IO.File]::WriteAllText($pkgArgsPath, ($pkgArgsObj | ConvertTo-Json -Depth 6), $utf8NoBom)
    $winToWslArgs = "$winToWslStage/pkg_args.json"

    $pkgScript = @'
set -euo pipefail
ARGS_JSON="__ARGS_JSON__"
eval "$(python3 - "$ARGS_JSON" <<'PY'
import json, shlex, sys
a = json.load(open(sys.argv[1]))
for k in ("tag", "title", "code_commit", "published_at", "neb_bin", "pqhop_bin", "tess_bin", "wsl_repo", "wsl_stage", "linux_asset", "hive_asset", "src_asset", "bench_json"):
    print(f"ARG_{k.upper()}={shlex.quote(str(a[k]))}")
PY
)"

PKG="/tmp/pqminer_pkg_${ARG_TAG}"
HIVE_PKG="/tmp/pqminer_hive_${ARG_TAG}"
rm -rf "$PKG" "$HIVE_PKG"
mkdir -p "$PKG/bin" "$PKG/scripts" "$PKG/hiveos" "$HIVE_PKG/neb_tess_dual_v3"

for f in "$ARG_NEB_BIN" "$ARG_PQHOP_BIN" "$ARG_TESS_BIN"; do
  if [ ! -f "$f" ]; then echo "Missing binary: $f" >&2; exit 2; fi
done

install -m 0755 "$ARG_NEB_BIN"   "$PKG/bin/neb-combined-miner"
install -m 0755 "$ARG_PQHOP_BIN" "$PKG/bin/pqminer-v3-hop"
install -m 0755 "$ARG_TESS_BIN"  "$PKG/bin/neb-tess-miner"

"$PKG/bin/neb-combined-miner" --version >/dev/null
"$PKG/bin/pqminer-v3-hop" --self-test >/dev/null

for sf in profit_guard_v110.py test_profit_guard_v110.py test_stability.py auto_update.sh start-dual-v3.sh neb_solo_bridge.py; do
  if [ -f "${ARG_WSL_REPO}/scripts/${sf}" ]; then
    python3 -c '
import sys
b = open(sys.argv[1], "rb").read().replace(b"\r\n", b"\n")
open(sys.argv[2], "wb").write(b)
' "${ARG_WSL_REPO}/scripts/${sf}" "$PKG/scripts/${sf}"
    chmod 0755 "$PKG/scripts/${sf}"
  fi
done

for hf in h-config.sh h-manifest.conf h-run.sh h-stats.sh; do
  if [ -f "${ARG_WSL_REPO}/hiveos/${hf}" ]; then
    python3 -c '
import sys
b = open(sys.argv[1], "rb").read().replace(b"\r\n", b"\n")
open(sys.argv[2], "wb").write(b)
' "${ARG_WSL_REPO}/hiveos/${hf}" "$PKG/hiveos/${hf}"
    chmod 0755 "$PKG/hiveos/${hf}"
  fi
done

if [ -f "${ARG_WSL_REPO}/patches/neb_node_late_ahead.patch" ]; then
  mkdir -p "$PKG/patches"
  python3 -c '
import sys
b = open(sys.argv[1], "rb").read().replace(b"\r\n", b"\n")
open(sys.argv[2], "wb").write(b)
' "${ARG_WSL_REPO}/patches/neb_node_late_ahead.patch" "$PKG/patches/neb_node_late_ahead.patch"
fi

if [ -d "${ARG_WSL_REPO}/configs" ]; then
  mkdir -p "$PKG/configs"
  for cf in "${ARG_WSL_REPO}/configs/"*.json; do
    [ -f "$cf" ] || continue
    python3 -c '
import sys
b = open(sys.argv[1], "rb").read().replace(b"\r\n", b"\n")
open(sys.argv[2], "wb").write(b)
' "$cf" "$PKG/configs/$(basename "$cf")"
  done
fi

python3 - "$PKG/release_manifest.json" "$ARG_TAG" "$ARG_TITLE" "$ARG_CODE_COMMIT" "$ARG_PUBLISHED_AT" "$ARG_BENCH_JSON" <<'PY'
import json, sys
bench = {}
try:
    bench = json.loads(sys.argv[6])
except Exception:
    bench = {}
m = {
    "tag": sys.argv[2],
    "title": sys.argv[3],
    "code_commit": sys.argv[4],
    "published_at": sys.argv[5],
    "fork_height": 30420,
    "default_elec_usd_kwh": 0.0,
    "gpu_profiles_count": 37,
    "benchmarks": bench,
}
json.dump(m, open(sys.argv[1], "w"), indent=2)
PY

TAR_DIRS=(bin scripts hiveos release_manifest.json SHA256SUMS.txt)
if [ -d "$PKG/patches" ]; then
  TAR_DIRS+=(patches)
fi
if [ -d "$PKG/configs" ]; then
  TAR_DIRS+=(configs)
fi
(cd "$PKG" && {
  SUM_ARGS=(bin/* scripts/* hiveos/*)
  if [ -d patches ]; then
    SUM_ARGS+=(patches/*)
  fi
  if [ -d configs ]; then
    SUM_ARGS+=(configs/*)
  fi
  sha256sum "${SUM_ARGS[@]}" release_manifest.json > SHA256SUMS.txt
})
mkdir -p "${ARG_WSL_STAGE}"
tar -C "$PKG" -czf "${ARG_WSL_STAGE}/${ARG_LINUX_ASSET}" "${TAR_DIRS[@]}"
cp -f "$PKG/release_manifest.json" "${ARG_WSL_STAGE}/release_manifest.json"

# Build HiveOS custom miner package (top-level neb_tess_dual_v3/)
cp -f "$PKG/hiveos/"* "$HIVE_PKG/neb_tess_dual_v3/"
cp -f "$PKG/bin/neb-combined-miner" "$PKG/bin/neb-tess-miner" "$PKG/bin/pqminer-v3-hop" "$HIVE_PKG/neb_tess_dual_v3/"
cp -f "$PKG/scripts/profit_guard_v110.py" "$PKG/scripts/auto_update.sh" "$PKG/release_manifest.json" "$HIVE_PKG/neb_tess_dual_v3/"
chmod 0755 "$HIVE_PKG/neb_tess_dual_v3/"{neb-combined-miner,neb-tess-miner,pqminer-v3-hop,h-config.sh,h-run.sh,h-stats.sh,profit_guard_v110.py,auto_update.sh}
(cd "$HIVE_PKG/neb_tess_dual_v3" && sha256sum * > SHA256SUMS.txt)
tar -C "$HIVE_PKG" -czf "${ARG_WSL_STAGE}/${ARG_HIVE_ASSET}" neb_tess_dual_v3

# Source tarball generated natively by Windows git (supports Windows worktrees cleanly)
rm -rf "$PKG" "$HIVE_PKG"
'@.Replace("__ARGS_JSON__", $winToWslArgs)
    Invoke-WslBash $pkgScript

    $linuxArchivePath = Join-Path $stageWin $assetLinuxName
    $hiveArchivePath  = Join-Path $stageWin $assetHiveName
    $srcArchivePath   = Join-Path $stageWin $assetSrcName
    $sumsPath         = Join-Path $stageWin "SHA256SUMS.txt"
    $manifestPath     = Join-Path $stageWin "release_manifest.json"

    git archive --format=tar.gz --prefix="PQminer-$Tag/" HEAD -o $srcArchivePath
    if ($LASTEXITCODE -ne 0) { throw "git archive failed" }

    $hasWin = ($WinNebBin -and (Test-Path $WinNebBin) -and $WinTessBin -and (Test-Path $WinTessBin))
    $winArchivePath = Join-Path $stageWin $assetWinName
    if ($hasWin) {
        $winPkgDir = Join-Path $stageWin "win_pkg"
        New-Item -ItemType Directory -Path (Join-Path $winPkgDir "bin"), (Join-Path $winPkgDir "scripts") -Force | Out-Null
        Copy-Item $WinNebBin (Join-Path $winPkgDir "bin\neb-combined-miner.exe") -Force
        Copy-Item $WinTessBin (Join-Path $winPkgDir "bin\neb-tess-miner.exe") -Force
        Copy-Item $manifestPath (Join-Path $winPkgDir "release_manifest.json") -Force
        foreach ($ws in @("profit_guard_v110.py", "test_profit_guard_v110.py", "test_stability.py", "auto_update.ps1", "smart_dual_win.ps1", "start-combined-v110.bat", "start-dual-v3.bat", "neb_solo_bridge.py")) {
            $sp = Join-Path $RepoRoot ("scripts\" + $ws)
            if (Test-Path $sp) { Copy-Item $sp (Join-Path $winPkgDir ("scripts\" + $ws)) -Force }
        }
        $patchSrc = Join-Path $RepoRoot "patches\neb_node_late_ahead.patch"
        if (Test-Path $patchSrc) {
            New-Item -ItemType Directory -Path (Join-Path $winPkgDir "patches") -Force | Out-Null
            Copy-Item $patchSrc (Join-Path $winPkgDir "patches\neb_node_late_ahead.patch") -Force
        }
        $cfgDirSrc = Join-Path $RepoRoot "configs"
        if (Test-Path $cfgDirSrc) {
            $cfgDst = Join-Path $winPkgDir "configs"
            New-Item -ItemType Directory -Path $cfgDst -Force | Out-Null
            Get-ChildItem $cfgDirSrc -Filter "*.json" -File | ForEach-Object {
                Copy-Item $_.FullName (Join-Path $cfgDst $_.Name) -Force
            }
        }
        Push-Location $winPkgDir
        try {
            $innerLines = Get-ChildItem -Recurse -File | Where-Object { $_.Name -ne "SHA256SUMS.txt" } | Sort-Object FullName | ForEach-Object {
                $rel = $_.FullName.Substring($winPkgDir.Length + 1) -replace '\\', '/'
                $h = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant()
                "$h  $rel"
            }
            [System.IO.File]::WriteAllText((Join-Path $winPkgDir "SHA256SUMS.txt"), (($innerLines -join "`n") + "`n"), $utf8NoBom)
            Compress-Archive -Path (Join-Path $winPkgDir "*") -DestinationPath $winArchivePath -CompressionLevel Optimal -Force
        }
        finally { Pop-Location }
        Remove-Item -Recurse -Force $winPkgDir
    }

    # Generate outer SHA256SUMS.txt across all release files
    $sumTargets = @($linuxArchivePath, $hiveArchivePath, $srcArchivePath, $manifestPath)
    if ($hasWin) { $sumTargets = @($linuxArchivePath, $winArchivePath, $hiveArchivePath, $srcArchivePath, $manifestPath) }
    $outerLines = foreach ($stPath in $sumTargets) {
        $h = (Get-FileHash -Algorithm SHA256 $stPath).Hash.ToLowerInvariant()
        "$h  $([System.IO.Path]::GetFileName($stPath))"
    }
    [System.IO.File]::WriteAllText($sumsPath, (($outerLines -join "`n") + "`n"), $utf8NoBom)

    # Detach-sign outer SHA256SUMS.txt using external GPG signing key & verify immediately
    $sumsSigPath = Join-Path $stageWin "SHA256SUMS.txt.asc"
    $pubKeyWin = Join-Path $RepoRoot "KEYS\pqminer-release-signing.asc"
    if (-not (Test-Path $pubKeyWin)) {
        throw "Missing public GPG key at $pubKeyWin"
    }
    $signArgs = (@{
        sums_wsl = (Convert-WinPathToWsl $sumsPath)
        sig_wsl  = (Convert-WinPathToWsl $sumsSigPath)
        pub_wsl  = (Convert-WinPathToWsl $pubKeyWin)
        fpr      = $GpgFingerprint.ToUpperInvariant()
    } | ConvertTo-Json -Compress)
    $signScript = @'
set -euo pipefail
eval "$(python3 -c '
import json, shlex, sys
d = json.loads(sys.stdin.read())
for k, v in d.items(): print(f"SIGN_{k.upper()}={shlex.quote(str(v))}")
' <<'JSON_EOF'
__SIGN_JSON__
JSON_EOF
)"
export GNUPGHOME="${GNUPGHOME:-/root/.gnupg}"
rm -f "$SIGN_SIG_WSL"
gpg --batch --yes --armor --local-user "$SIGN_FPR" --output "$SIGN_SIG_WSL" --detach-sign "$SIGN_SUMS_WSL"

TMP_VFY="$(mktemp -d)"
trap 'rm -rf "$TMP_VFY"' EXIT
chmod 700 "$TMP_VFY"
GNUPGHOME="$TMP_VFY" gpg --batch --import "$SIGN_PUB_WSL" >/dev/null 2>&1
IMP_FPR=$(GNUPGHOME="$TMP_VFY" gpg --with-colons --fingerprint | awk -F: '/^fpr:/ {print $10; exit}')
if [ "$IMP_FPR" != "$SIGN_FPR" ]; then
  echo "GPG fingerprint mismatch: expected=$SIGN_FPR got=$IMP_FPR" >&2
  exit 1
fi
GNUPGHOME="$TMP_VFY" gpg --batch --verify "$SIGN_SIG_WSL" "$SIGN_SUMS_WSL"
echo "GPG_SIG_VERIFIED=$IMP_FPR"
'@.Replace("__SIGN_JSON__", $signArgs)
    Invoke-WslBash $signScript
    if (-not (Test-Path $sumsSigPath)) {
        throw "Failed to create $sumsSigPath"
    }

    $linuxSha  = (Get-FileHash -Algorithm SHA256 $linuxArchivePath).Hash.ToLowerInvariant()
    $linuxSize = (Get-Item $linuxArchivePath).Length
    $hiveSha   = (Get-FileHash -Algorithm SHA256 $hiveArchivePath).Hash.ToLowerInvariant()
    $hiveSize  = (Get-Item $hiveArchivePath).Length
    $srcSha    = (Get-FileHash -Algorithm SHA256 $srcArchivePath).Hash.ToLowerInvariant()
    $srcSize   = (Get-Item $srcArchivePath).Length

    $benchObj = @{}
    try { $benchObj = ($BenchSummaryJson | ConvertFrom-Json) } catch { $benchObj = @{} }

    $assetsMap = [ordered]@{
        linux_x64 = [ordered]@{
            name   = $assetLinuxName
            url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetLinuxName"
            sha256 = $linuxSha
            size   = $linuxSize
        }
        hiveos = [ordered]@{
            name   = $assetHiveName
            url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetHiveName"
            sha256 = $hiveSha
            size   = $hiveSize
        }
        source = [ordered]@{
            name   = $assetSrcName
            url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetSrcName"
            sha256 = $srcSha
            size   = $srcSize
        }
        sha256sums = [ordered]@{
            name = "SHA256SUMS.txt"
            url  = "https://github.com/$RepoSlug/releases/download/$Tag/SHA256SUMS.txt"
        }
        sha256sums_sig = [ordered]@{
            name = "SHA256SUMS.txt.asc"
            url  = "https://github.com/$RepoSlug/releases/download/$Tag/SHA256SUMS.txt.asc"
        }
    }

    if ($hasWin) {
        $winSha = (Get-FileHash -Algorithm SHA256 $winArchivePath).Hash.ToLowerInvariant()
        $winSize = (Get-Item $winArchivePath).Length
        $assetsMap["win64"] = [ordered]@{
            name   = $assetWinName
            url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetWinName"
            sha256 = $winSha
            size   = $winSize
        }
    }

    $latestObj = [ordered]@{
        schema               = "pqminer.release.v1"
        tag                  = $Tag
        title                = $Title
        code_commit          = $codeCommit
        published_at         = $publishedAt
        fork_height          = 30420
        default_elec_usd_kwh = 0.0
        gpu_profiles_count   = 37
        gpg_fingerprint      = $GpgFingerprint.ToUpperInvariant()
        benchmarks           = $benchObj
        auto_update_cmd      = "curl -fsSL https://raw.githubusercontent.com/$RepoSlug/$Branch/scripts/auto_update.sh | bash -s -- --apply"
        auto_update_cmd_linux = "curl -fsSL https://raw.githubusercontent.com/$RepoSlug/$Branch/scripts/auto_update.sh | bash -s -- --apply"
        auto_update_cmd_win  = "irm https://raw.githubusercontent.com/$RepoSlug/$Branch/scripts/auto_update.ps1 -OutFile auto_update.ps1; powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply"
        hiveos_custom_url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetHiveName"
        assets               = $assetsMap
    }

    $latestJsonPath = Join-Path $relDir "latest.json"
    [System.IO.File]::WriteAllText($latestJsonPath, (($latestObj | ConvertTo-Json -Depth 8) -replace "`r`n", "`n") + "`n", $utf8NoBom)

    git add -- "release/latest.json"
    git commit -m "Release manifest ${Tag} (code ${codeCommit})"
    if ($LASTEXITCODE -ne 0) { throw "git commit release/latest.json failed" }

    git tag -a $Tag -m "$Title"
    if ($LASTEXITCODE -ne 0) { throw "git tag $Tag failed" }

    git push origin "HEAD:$Branch"
    if ($LASTEXITCODE -ne 0) { throw "git push origin HEAD:$Branch failed" }

    git push origin $Tag
    if ($LASTEXITCODE -ne 0) { throw "git push origin $Tag failed" }

    $tok = Get-GitHubToken
    $headers = @{
        "Authorization" = "Bearer $tok"
        "Accept"        = "application/vnd.github+json"
        "User-Agent"    = "pqminer-release-publisher"
    }

    $bodyJson = (@{
        tag_name         = $Tag
        target_commitish = $Branch
        name             = $Title
        body             = $Notes
        draft            = $false
        prerelease       = $false
    } | ConvertTo-Json -Depth 4)

    $relResp = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$RepoSlug/releases" -Headers $headers -Body ([System.Text.Encoding]::UTF8.GetBytes($bodyJson)) -ContentType "application/json; charset=utf-8"
    $uploadBase = ($relResp.upload_url -replace '\{\?name,label\}$', '')

    $uploadList = @(
        @{ path = $linuxArchivePath; name = $assetLinuxName; ctype = "application/gzip" },
        @{ path = $hiveArchivePath;  name = $assetHiveName;  ctype = "application/gzip" },
        @{ path = $srcArchivePath;   name = $assetSrcName;   ctype = "application/gzip" },
        @{ path = $sumsPath;         name = "SHA256SUMS.txt"; ctype = "text/plain" },
        @{ path = $sumsSigPath;      name = "SHA256SUMS.txt.asc"; ctype = "text/plain" },
        @{ path = $manifestPath;     name = "release_manifest.json"; ctype = "application/json" }
    )
    if ($hasWin) {
        $uploadList = @(@{ path = $winArchivePath; name = $assetWinName; ctype = "application/zip" }) + $uploadList
    }

    foreach ($asset in $uploadList) {
        $u = "${uploadBase}?name=$([Uri]::EscapeDataString($asset.name))"
        $bytes = [System.IO.File]::ReadAllBytes($asset.path)
        $null = Invoke-RestMethod -Method Post -Uri $u -Headers $headers -Body $bytes -ContentType $asset.ctype
        Write-Host ("Uploaded asset: " + $asset.name + " (" + $bytes.Length + " bytes)")
    }

    Write-Host ("RELEASE_PUBLISHED=" + $relResp.html_url)
    Remove-Item -Recurse -Force $stageWin -ErrorAction SilentlyContinue
}
finally {
    Pop-Location
}
