param(
    [string]$BaseDir = $PSScriptRoot,
    [int]$GpuId = 0,
    [int]$ApiPort = 12001,
    [string]$ApiKey = "pqdual_local_key",
    [string]$PearlMiner = "",
    [string]$NebMiner = "",
    [string]$PearlWallet = "prl1pd8kf68ql9lhyh3c43r5spe3d9zktuphvmk5pyl9l0rqaq4ul3dkqacdfp7.home5070ti",
    [string]$NebWallet = "neb1en3hq6qx4yzwm03s6zr800j4n6akle246lxh6hzum00c7cjs8wnql55spw.home5070ti",
    [string]$NebPool = "tls://fast-hk1.innovlab.cc:4370",
    [string]$NebPoolFailover = "tls://hk.innovlab.cc:4370",
    [string]$Strategy = "auto",
    [double]$FallbackPearlTh = 180.5,
    [double]$PearlPoolFee = 0.01,
    [double]$PearlDevFee = 0.01,
    [double]$NebReward = 19.0,
    [double]$NebFee = 0.03,
    [double]$EnterEdge = 1.05,
    [double]$ExitEdge = 1.00,
    [int]$MarketPollSeconds = 60,
    [switch]$InstallWatchdog,
    [switch]$UninstallWatchdog,
    [string]$TaskName = "PQminerSmartDualWin",
    [switch]$RunOnce
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ([string]::IsNullOrWhiteSpace($BaseDir)) {
    $BaseDir = (Get-Location).Path
}
if ((Split-Path -Leaf $BaseDir) -eq "scripts") {
    $ParentDir = Split-Path -Parent $BaseDir
    if (Test-Path (Join-Path $ParentDir "build\neb-combined-miner.exe")) {
        $BaseDir = $ParentDir
    }
}

if ([string]::IsNullOrWhiteSpace($PearlMiner)) {
    foreach ($cand in @(
        (Join-Path $BaseDir "miners\peakminer.exe"),
        (Join-Path $BaseDir "peakminer.exe"),
        "C:\Users\ng\.gemini\antigravity\scratch\neb_win_5070ti\miners\peakminer.exe"
    )) {
        if (Test-Path $cand) { $PearlMiner = $cand; break }
    }
}
if ([string]::IsNullOrWhiteSpace($NebMiner)) {
    foreach ($cand in @(
        (Join-Path $BaseDir "neb-combined-miner.exe"),
        (Join-Path $BaseDir "build\neb-combined-miner.exe"),
        "C:\Users\ng\.gemini\antigravity\scratch\neb_win_5070ti\neb-combined-miner.exe"
    )) {
        if (Test-Path $cand) { $NebMiner = $cand; break }
    }
}

$ScriptSelf = $PSCommandPath
$ConfigJson = Join-Path $BaseDir "smart_dual_config.json"
$VbsLauncher = Join-Path $BaseDir "smart_dual_hidden.vbs"
$WatchdogLog = Join-Path $BaseDir "smart_dual_watchdog.log"
$PeakLog = Join-Path $BaseDir "peak_live.log"
$NebLog = Join-Path $BaseDir "neb_smart_live.log"
$MarketJson = Join-Path $BaseDir "smart_dual_market.json"

function Write-WLog {
    param([string]$Msg)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Write-Output $line
    try {
        Add-Content -Path $WatchdogLog -Value $line -Encoding ASCII
    } catch {}
}

if ($UninstallWatchdog) {
    try {
        schtasks.exe /Delete /TN "$TaskName" /F 2>$null | Out-Null
        Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name $TaskName -ErrorAction SilentlyContinue
        Remove-Item -Path $VbsLauncher -Force -ErrorAction SilentlyContinue
        Write-WLog "Uninstalled Scheduled Task '$TaskName' and HKCU Run entry"
    } catch {
        Write-WLog "WARN uninstall task failed: $_"
    }
    exit 0
}

if ($InstallWatchdog) {
    $cfgObj = [ordered]@{
        BaseDir = $BaseDir
        GpuId = $GpuId
        ApiPort = $ApiPort
        ApiKey = $ApiKey
        PearlWallet = $PearlWallet
        NebWallet = $NebWallet
        NebPool = $NebPool
        NebPoolFailover = $NebPoolFailover
        Strategy = $Strategy
        FallbackPearlTh = $FallbackPearlTh
        NebFee = $NebFee
        EnterEdge = $EnterEdge
        ExitEdge = $ExitEdge
    }
    [System.IO.File]::WriteAllText($ConfigJson, (($cfgObj | ConvertTo-Json -Compress) + "`n"), (New-Object System.Text.UTF8Encoding $false))
    $vbsLines = @(
        'Set sh = CreateObject("WScript.Shell")',
        ('sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""' + $ScriptSelf + '""", 0, False')
    ) -join "`r`n"
    [System.IO.File]::WriteAllText($VbsLauncher, $vbsLines + "`r`n", (New-Object System.Text.UTF8Encoding $false))
    $vbsArg = if ($VbsLauncher -match '\s') { "`"$VbsLauncher`"" } else { $VbsLauncher }
    $trCmd = "wscript.exe //B //NoLogo $vbsArg"
    try {
        $regRun = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
        if (-not (Test-Path $regRun)) { New-Item -Path $regRun -Force | Out-Null }
        Set-ItemProperty -Path $regRun -Name $TaskName -Value $trCmd
    } catch {}
    $outSch = & schtasks.exe /Create /F /TN "$TaskName" /SC MINUTE /MO 5 /TR "$trCmd" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "schtasks /Create failed (rc=$LASTEXITCODE): $outSch"
    }
    try {
        $stSet = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Seconds 0) -MultipleInstances IgnoreNew
        Set-ScheduledTask -TaskName $TaskName -Settings $stSet -ErrorAction SilentlyContinue | Out-Null
    } catch {}
    Write-WLog "Registered Scheduled Task '$TaskName' (5-min watchdog + HKCU Run logon via wscript.exe silent VBS, non-admin)"
    & schtasks.exe /Run /TN "$TaskName" | Out-Null
    Write-WLog "Triggered Scheduled Task '$TaskName'"
    exit 0
}

if (Test-Path $ConfigJson) {
    try {
        $cfg = (Get-Content -Path $ConfigJson -Raw) | ConvertFrom-Json
        if ($cfg.PSObject.Properties["GpuId"] -and -not $PSBoundParameters.ContainsKey("GpuId")) { $GpuId = [int]$cfg.GpuId }
        if ($cfg.PSObject.Properties["ApiPort"] -and -not $PSBoundParameters.ContainsKey("ApiPort")) { $ApiPort = [int]$cfg.ApiPort }
        if ($cfg.PSObject.Properties["ApiKey"] -and -not $PSBoundParameters.ContainsKey("ApiKey")) { $ApiKey = [string]$cfg.ApiKey }
        if ($cfg.PSObject.Properties["PearlWallet"] -and -not $PSBoundParameters.ContainsKey("PearlWallet")) { $PearlWallet = [string]$cfg.PearlWallet }
        if ($cfg.PSObject.Properties["NebWallet"] -and -not $PSBoundParameters.ContainsKey("NebWallet")) { $NebWallet = [string]$cfg.NebWallet }
        if ($cfg.PSObject.Properties["NebPool"] -and -not $PSBoundParameters.ContainsKey("NebPool")) { $NebPool = [string]$cfg.NebPool }
        if ($cfg.PSObject.Properties["NebPoolFailover"] -and -not $PSBoundParameters.ContainsKey("NebPoolFailover")) { $NebPoolFailover = [string]$cfg.NebPoolFailover }
        if ($cfg.PSObject.Properties["Strategy"] -and -not $PSBoundParameters.ContainsKey("Strategy")) { $Strategy = [string]$cfg.Strategy }
        if ($cfg.PSObject.Properties["FallbackPearlTh"] -and -not $PSBoundParameters.ContainsKey("FallbackPearlTh")) { $FallbackPearlTh = [double]$cfg.FallbackPearlTh }
        if ($cfg.PSObject.Properties["NebFee"] -and -not $PSBoundParameters.ContainsKey("NebFee")) { $NebFee = [double]$cfg.NebFee }
        if ($cfg.PSObject.Properties["EnterEdge"] -and -not $PSBoundParameters.ContainsKey("EnterEdge")) { $EnterEdge = [double]$cfg.EnterEdge }
        if ($cfg.PSObject.Properties["ExitEdge"] -and -not $PSBoundParameters.ContainsKey("ExitEdge")) { $ExitEdge = [double]$cfg.ExitEdge }
    } catch {}
}

$createdNew = $false
$mutex = New-Object System.Threading.Mutex($false, "Global\PQminerSmartDualWin", [ref]$createdNew)
try {
    if (-not $mutex.WaitOne(0, $false)) {
        Write-WLog "Another smart_dual_win.ps1 instance holds Global\PQminerSmartDualWin; exiting cleanly."
        exit 0
    }
} catch [System.Threading.AbandonedMutexException] {
    Write-WLog "Recovered abandoned mutex Global\PQminerSmartDualWin."
}

if (-not (Test-Path $PearlMiner)) { throw "PeakMiner not found: $PearlMiner" }
if (-not (Test-Path $NebMiner)) { throw "neb-combined-miner not found: $NebMiner" }
$DatasetPath = Join-Path $BaseDir "Cache\neb-datasets.bin"
if (-not (Test-Path $DatasetPath)) { throw "NEB dataset not found: $DatasetPath" }

function Fetch-JsonUrl {
    param([string]$Url, [int]$TimeoutSec = 10, [hashtable]$Headers = @{})
    if ($Url.StartsWith("https://") -and (Get-Command "curl.exe" -ErrorAction SilentlyContinue)) {
        $curlArgs = @("-4", "-sS", "--max-time", "$TimeoutSec", "-A", "profit-guard-v110/1.0")
        foreach ($k in $Headers.Keys) {
            $curlArgs += "-H"
            $curlArgs += ("{0}: {1}" -f $k, [string]$Headers[$k])
        }
        $curlArgs += $Url
        $txt = (& curl.exe @curlArgs 2>$null) -join "`n"
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($txt)) {
            return ($txt | ConvertFrom-Json)
        }
    }
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = "GET"
    $req.Timeout = $TimeoutSec * 1000
    $req.ReadWriteTimeout = $TimeoutSec * 1000
    $req.UserAgent = "profit-guard-v110/1.0"
    foreach ($k in $Headers.Keys) {
        $req.Headers[$k] = [string]$Headers[$k]
    }
    $resp = $req.GetResponse()
    try {
        $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
        try {
            $txt = $sr.ReadToEnd()
            return ($txt | ConvertFrom-Json)
        } finally {
            $sr.Close()
        }
    } finally {
        $resp.Close()
    }
}

$script:LastValidMarket = $null
$script:LastPearlTh = $FallbackPearlTh
$script:LastNebUsd = 0.0
$script:LastNebReward = $NebReward

function Get-LivePeakPearlTh {
    try {
        $sum = Fetch-JsonUrl -Url "http://127.0.0.1:$ApiPort/summary" -TimeoutSec 2 -Headers @{ "X-API-Key" = $ApiKey }
        if ($null -ne $sum -and $null -ne $sum.gpus -and $sum.gpus.Count -gt 0) {
            $hs = 0.0
            foreach ($g in $sum.gpus) {
                if ($null -ne $g.hashrate) { $hs += [double]$g.hashrate }
            }
            $th = $hs / 1e12
            if ($th -gt 10.0) {
                $script:LastPearlTh = $th
                return $th
            }
        } elseif ($null -ne $sum -and $null -ne $sum.hashrate) {
            $th = ([double]$sum.hashrate) / 1e12
            if ($th -gt 10.0) {
                $script:LastPearlTh = $th
                return $th
            }
        }
    } catch {}
    return $script:LastPearlTh
}

function Update-MarketJson {
    $pearlTh = Get-LivePeakPearlTh
    $prlUsdDay = 0.0
    $prlUsd = 0.0
    $nebUsd = $script:LastNebUsd
    $nebRew = $script:LastNebReward
    $ok = $false

    try {
        $hp = Fetch-JsonUrl -Url "https://pearl.herominers.com/api/stats" -TimeoutSec 10
        $prlNetHs = [double]$hp.network.networkHashps
        $prlRew = [double]$hp.lastblock.reward / [double]$hp.config.coinUnits
        $prlBt = if ($null -ne $hp.network.difficultyTarget -and [double]$hp.network.difficultyTarget -gt 0) { [double]$hp.network.difficultyTarget } else { [double]$hp.config.coinDifficultyTarget }
        $prlUsd = [double]$hp.charts.price[-1][1]
        $feeMult = [Math]::Max(0.0, (1.0 - $PearlPoolFee) * (1.0 - $PearlDevFee))
        if ($pearlTh -gt 0 -and $prlNetHs -gt 0 -and $prlRew -gt 0 -and $prlBt -gt 0 -and $prlUsd -gt 0) {
            $prlUsdDay = $pearlTh * (86400.0 / $prlBt) * $prlRew * (1e12 / $prlNetHs) * $feeMult * $prlUsd
        }

        try {
            $hn = Fetch-JsonUrl -Url "https://neb.herominers.com/api/stats" -TimeoutSec 8
            if ($null -ne $hn.charts -and $null -ne $hn.charts.price -and $hn.charts.price.Count -gt 0) {
                $p = [double]$hn.charts.price[-1][1]
                if ($p -gt 0) { $nebUsd = $p }
            }
        } catch {}
        if ($nebUsd -le 0) {
            try {
                $cg = Fetch-JsonUrl -Url "https://api.coingecko.com/api/v3/simple/price?ids=neural-engine-byte&vs_currencies=usd" -TimeoutSec 8
                $p = [double]$cg.'neural-engine-byte'.usd
                if ($p -gt 0) { $nebUsd = $p }
            } catch {}
        }
        try {
            $in = Fetch-JsonUrl -Url "https://neb.innovlab.cc/api/v1/stats" -TimeoutSec 6
            if ($null -ne $in.network -and $null -ne $in.network.reward_to_miners -and [double]$in.network.reward_to_miners -gt 0) {
                $nebRew = [double]$in.network.reward_to_miners / 1e8
            }
        } catch {}

        if ($prlUsdDay -gt 0 -and $nebUsd -gt 0 -and $nebRew -gt 0) {
            $script:LastNebUsd = $nebUsd
            $script:LastNebReward = $nebRew
            $ok = $true
        }
    } catch {
        Write-WLog "WARN Market poll failed: $_"
    }

    if ($ok) {
        $obj = [ordered]@{
            enabled = $true
            prl_usd_day = [Math]::Round($prlUsdDay, 6)
            neb_usd = [Math]::Round($nebUsd, 6)
            neb_reward = [Math]::Round($nebRew, 4)
            neb_fee = $NebFee
            enter_edge = $EnterEdge
            exit_edge = $ExitEdge
            prl_th = [Math]::Round($pearlTh, 3)
            prl_usd = [Math]::Round($prlUsd, 6)
            updated_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        }
        $script:LastValidMarket = $obj
    } elseif ($null -ne $script:LastValidMarket) {
        $obj = $script:LastValidMarket
    } else {
        $obj = [ordered]@{
            enabled = $false
            prl_usd_day = 0.0
            neb_usd = 0.0
            neb_reward = $NebReward
            neb_fee = $NebFee
            enter_edge = $EnterEdge
            exit_edge = $ExitEdge
            prl_th = $pearlTh
            prl_usd = 0.0
            updated_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        }
    }

    $tmp = "$MarketJson.tmp"
    $jsonTxt = $obj | ConvertTo-Json -Compress
    [System.IO.File]::WriteAllText($tmp, $jsonTxt + "`n", (New-Object System.Text.UTF8Encoding $false))
    Move-Item -Path $tmp -Destination $MarketJson -Force
    Write-WLog ('Market sync: enabled={0} prl_th={1:F1} prl=${2:F2}/d neb_usd=${3:F4} rew={4:F1} fee={5:F2}' -f $obj.enabled, $obj.prl_th, $obj.prl_usd_day, $obj.neb_usd, $obj.neb_reward, $obj.neb_fee)
}

function Ensure-PeakMiner {
    param([ref]$ProcRef)
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    Get-Process -Name "peakminer" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
    $args = @(
        "-c", "pearl",
        "-o", "stratum+ssl://sg.pearl.herominers.com:1200",
        "-o", "stratum+ssl://jp.pearl.herominers.com:1200",
        "-o", "stratum+ssl://hk.pearl.herominers.com:1200",
        "-u", $PearlWallet,
        "--keepalive", "-d", "$GpuId", "-i", "15", "--no-color", "--no-tips",
        "-a", "$ApiPort", "--api-key", $ApiKey, "--api-control", "pause",
        "-f", $PeakLog
    )
    $argStr = ($args | ForEach-Object {
        $s = [string]$_
        if ($s -match '[\s"]') { '"' + ($s -replace '"', '\"') + '"' } else { $s }
    }) -join ' '
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $PearlMiner
    $psi.Arguments = $argStr
    $psi.WorkingDirectory = $BaseDir
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $ProcRef.Value = $p
    Write-WLog "Started PeakMiner pid=$($p.Id) on GPU $GpuId (API=127.0.0.1:$ApiPort, --api-control pause)"
}

function Ensure-NebMiner {
    param([ref]$ProcRef)
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    Get-Process -Name "neb-combined-miner" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
    $args = @(
        "--dataset", "Cache\neb-datasets.bin",
        "--pool", $NebPool,
        "--pool", $NebPoolFailover,
        "--wallet", $NebWallet,
        "--gpu", "$GpuId",
        "--strategy", $Strategy,
        "--pause-mode", "api",
        "--pearl-api-port", "$ApiPort",
        "--pearl-api-key", $ApiKey,
        "--smart-dual-file", $MarketJson
    )
    $p = Start-Process -FilePath $NebMiner -ArgumentList $args -WorkingDirectory $BaseDir -WindowStyle Hidden -RedirectStandardOutput $NebLog -RedirectStandardError ($NebLog + ".err") -PassThru
    $ProcRef.Value = $p
    Write-WLog "Started neb-combined-miner pid=$($p.Id) on GPU $GpuId (--smart-dual-file $MarketJson)"
}

Write-WLog "Smart Dual Windows Watchdog starting in $BaseDir (GPU=$GpuId, enter=$EnterEdge, exit=$ExitEdge)"
Update-MarketJson

if ($RunOnce) {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
    exit 0
}

$peakProc = $null
$nebProc = $null
$lastMarketPoll = Get-Date

try {
    Ensure-PeakMiner ([ref]$peakProc)
    Start-Sleep -Seconds 2
    Ensure-NebMiner ([ref]$nebProc)

    while ($true) {
        Start-Sleep -Seconds 5
        Ensure-PeakMiner ([ref]$peakProc)
        Ensure-NebMiner ([ref]$nebProc)
        if (((Get-Date) - $lastMarketPoll).TotalSeconds -ge $MarketPollSeconds) {
            Update-MarketJson
            $lastMarketPoll = Get-Date
        }
    }
} finally {
    try { $mutex.ReleaseMutex() } catch {}
    $mutex.Dispose()
}
