param(
    [Parameter(Mandatory = $true)]
    [string]$Tag,

    [Parameter(Mandatory = $true)]
    [string]$Title,

    [string]$Notes = "",
    [string]$RepoRoot = "C:\Users\ng\.gemini\antigravity\scratch\PQminer-opensource",
    [string]$RepoSlug = "nhatanh6900/PQminer",
    [string]$Branch = "main",
    [string]$NebBin = "/tmp/pqminer_release_stage/v3.1.0-p5/bin/neb-combined-miner",
    [string]$PqhopBin = "/root/pqminer_v3_hop/build/pqminer-v3-hop",
    [string]$TessBin = "/root/neb_tess_v3_oss/build/neb-tess-miner",
    [string[]]$StagePaths = @(),
    [string]$BenchSummaryJson = "{}"
)

$ErrorActionPreference = "Stop"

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

Push-Location $RepoRoot
try {
    # Ensure strict LF on Linux shell/python files if staged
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

    $assetLinuxName = "PQminer-Release-$Tag-Linux-x64.tar.gz"
    $assetSrcName = "PQminer-Release-$Tag-Source.tar.gz"

    $pkgArgsPath = Join-Path $stageWin "pkg_args.json"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $pkgArgsObj = [ordered]@{
        tag         = $Tag
        title       = $Title
        code_commit = $codeCommit
        published_at = $publishedAt
        neb_bin     = $NebBin
        pqhop_bin   = $PqhopBin
        tess_bin    = $TessBin
        wsl_repo    = $winToWslRepo
        wsl_stage   = $winToWslStage
        linux_asset = $assetLinuxName
        src_asset   = $assetSrcName
        bench_json  = $BenchSummaryJson
    }
    [System.IO.File]::WriteAllText($pkgArgsPath, ($pkgArgsObj | ConvertTo-Json -Depth 6), $utf8NoBom)
    $winToWslArgs = "$winToWslStage/pkg_args.json"

    $pkgScript = @'
set -euo pipefail
ARGS_JSON="__ARGS_JSON__"
eval "$(python3 - "$ARGS_JSON" <<'PY'
import json, shlex, sys
a = json.load(open(sys.argv[1]))
for k in ("tag", "title", "code_commit", "published_at", "neb_bin", "pqhop_bin", "tess_bin", "wsl_repo", "wsl_stage", "linux_asset", "src_asset", "bench_json"):
    print(f"ARG_{k.upper()}={shlex.quote(str(a[k]))}")
PY
)"

PKG="/tmp/pqminer_pkg_${ARG_TAG}"
rm -rf "$PKG"
mkdir -p "$PKG/bin" "$PKG/scripts" "$PKG/hiveos"

for f in "$ARG_NEB_BIN" "$ARG_PQHOP_BIN" "$ARG_TESS_BIN"; do
  if [ ! -f "$f" ]; then echo "Missing binary: $f" >&2; exit 2; fi
done

install -m 0755 "$ARG_NEB_BIN" "$PKG/bin/neb-combined-miner"
install -m 0755 "$ARG_PQHOP_BIN" "$PKG/bin/pqminer-v3-hop"
install -m 0755 "$ARG_TESS_BIN" "$PKG/bin/neb-tess-miner"

# Verify non-GPU self-tests before packaging
"$PKG/bin/neb-combined-miner" --version >/dev/null
"$PKG/bin/pqminer-v3-hop" --self-test >/dev/null

for sf in profit_guard_v110.py test_profit_guard_v110.py auto_update.sh start-dual-v3.sh; do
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

(cd "$PKG" && sha256sum bin/* scripts/* hiveos/* release_manifest.json > SHA256SUMS.txt)
mkdir -p "${ARG_WSL_STAGE}"
tar -C "$PKG" -czf "${ARG_WSL_STAGE}/${ARG_LINUX_ASSET}" bin scripts hiveos release_manifest.json SHA256SUMS.txt
cp -f "$PKG/release_manifest.json" "${ARG_WSL_STAGE}/release_manifest.json"
(cd "${ARG_WSL_REPO}" && git archive --format=tar.gz --prefix="PQminer-${ARG_TAG}/" HEAD > "${ARG_WSL_STAGE}/${ARG_SRC_ASSET}")
(cd "${ARG_WSL_STAGE}" && sha256sum "${ARG_LINUX_ASSET}" "${ARG_SRC_ASSET}" release_manifest.json > SHA256SUMS.txt)
rm -rf "$PKG"
'@.Replace("__ARGS_JSON__", $winToWslArgs)
    Invoke-WslBash $pkgScript

    $linuxArchivePath = Join-Path $stageWin $assetLinuxName
    $srcArchivePath = Join-Path $stageWin $assetSrcName
    $sumsPath = Join-Path $stageWin "SHA256SUMS.txt"
    $manifestPath = Join-Path $stageWin "release_manifest.json"

    $linuxSha = (Get-FileHash -Algorithm SHA256 $linuxArchivePath).Hash.ToLowerInvariant()
    $linuxSize = (Get-Item $linuxArchivePath).Length
    $srcSha = (Get-FileHash -Algorithm SHA256 $srcArchivePath).Hash.ToLowerInvariant()
    $srcSize = (Get-Item $srcArchivePath).Length

    $benchObj = @{}
    try { $benchObj = ($BenchSummaryJson | ConvertFrom-Json) } catch { $benchObj = @{} }

    $latestObj = [ordered]@{
        schema               = "pqminer.release.v1"
        tag                  = $Tag
        title                = $Title
        code_commit          = $codeCommit
        published_at         = $publishedAt
        fork_height          = 30420
        default_elec_usd_kwh = 0.0
        gpu_profiles_count   = 37
        benchmarks           = $benchObj
        auto_update_cmd      = "curl -fsSL https://raw.githubusercontent.com/$RepoSlug/$Branch/scripts/auto_update.sh | bash -s -- --apply --restart"
        assets               = [ordered]@{
            linux_x64 = [ordered]@{
                name   = $assetLinuxName
                url    = "https://github.com/$RepoSlug/releases/download/$Tag/$assetLinuxName"
                sha256 = $linuxSha
                size   = $linuxSize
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
        }
    }

    $latestJsonPath = Join-Path $relDir "latest.json"
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($latestJsonPath, (($latestObj | ConvertTo-Json -Depth 8) -replace "`r`n", "`n") + "`n", $utf8NoBom)

    git add -- "release/latest.json"
    git commit -m "Release manifest ${Tag} (code ${codeCommit})"
    if ($LASTEXITCODE -ne 0) { throw "git commit release/latest.json failed" }

    git tag -a $Tag -m "$Title"
    if ($LASTEXITCODE -ne 0) { throw "git tag $Tag failed" }

    git push origin $Branch
    if ($LASTEXITCODE -ne 0) { throw "git push origin $Branch failed" }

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

    $relResp = Invoke-RestMethod -Method Post -Uri "https://api.github.com/repos/$RepoSlug/releases" -Headers $headers -Body $bodyJson -ContentType "application/json; charset=utf-8"
    $uploadBase = ($relResp.upload_url -replace '\{\?name,label\}$', '')

    foreach ($asset in @(
        @{ path = $linuxArchivePath; name = $assetLinuxName; ctype = "application/gzip" },
        @{ path = $srcArchivePath;   name = $assetSrcName;   ctype = "application/gzip" },
        @{ path = $sumsPath;         name = "SHA256SUMS.txt"; ctype = "text/plain" },
        @{ path = $manifestPath;     name = "release_manifest.json"; ctype = "application/json" }
    )) {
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
