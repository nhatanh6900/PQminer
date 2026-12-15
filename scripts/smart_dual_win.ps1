param(
    [string]$BaseDir = $PSScriptRoot,
    [ValidateRange(0, 1023)][int]$GpuId = 0,
    [int]$ApiPort = -1,
    [string]$ApiKey = "",
    [string]$PearlMiner = "",
    [string]$NebMiner = "",
    [string]$PearlWallet = "",
    [string]$NebWallet = "",
    [string]$NebPool = "tls://fast-hk1.innovlab.cc:4370",
    [string]$NebPoolFailover = "tls://hk.innovlab.cc:4370",
    [string]$LateSoloPool = "tls://solo-neb.2miners.com:19595",
    [string]$LateSoloWallet = "",
    [double]$LateSoloFee = 0.015,
    [double]$LateEnterEdge = 1.15,
    [int]$LateFromHeight = 41940,
    [string]$ExtNebMiner = "",
    [int]$ExtNebApiPort = (4068 + $GpuId),
    [double]$ExtNebScale = 1.22,
    [double]$EnterEdgeLight = 1.08,
    [int]$LightM0Max = 4600,
    [string]$LocalSoloBridgePool = "",
    [string]$LocalNebNodeExe = "",
    [string]$LocalNebNodeMinerLock = "",
    [int]$LocalNebWorkPort = (18333 + 2 * $GpuId),
    [string]$LocalSoloBridgeScript = "",
    [string]$Strategy = "auto",
    [double]$FallbackPearlTh = 180.5,
    [double]$PearlPoolFee = 0.01,
    [double]$PearlDevFee = 0.02,
    [double]$NebReward = 19.0,
    [double]$NebFee = 0.03,
    [double]$EnterEdge = 1.15,
    [double]$ExitEdge = 1.00,
    [int]$MarketPollSeconds = 60,
    [switch]$InstallWatchdog,
    [switch]$UninstallWatchdog,
    [string]$TaskName = "",
    [switch]$CheckConfig,
    [switch]$RunOnce
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if ([string]::IsNullOrWhiteSpace($BaseDir)) {
    $BaseDir = (Get-Location).Path
}
$GpuSuffix = if ($GpuId -eq 0) { "" } else { "_gpu$GpuId" }
$ConfigName = "smart_dual_config" + $GpuSuffix + ".json"
if ((Split-Path -Leaf $BaseDir) -eq "scripts") {
    $ParentDir = Split-Path -Parent $BaseDir
    if ((Test-Path (Join-Path $ParentDir "build\neb-combined-miner.exe")) -or
        (Test-Path (Join-Path $ParentDir "bin\neb-combined-miner.exe")) -or
        (Test-Path (Join-Path $ParentDir "neb-combined-miner.exe")) -or
        (Test-Path (Join-Path $ParentDir $ConfigName))) {
        $BaseDir = $ParentDir
    }
}

$ScriptSelf = $PSCommandPath
$ConfigJson = Join-Path $BaseDir $ConfigName

# Load existing config BEFORE -InstallWatchdog / -UninstallWatchdog so CLI flags only override bound params,
# and fail closed on corrupt JSON instead of silently falling back.
if (Test-Path $ConfigJson) {
    try {
        $cfgRaw = Get-Content -Path $ConfigJson -Raw
        $cfg = $cfgRaw | ConvertFrom-Json
    } catch {
        throw "Corrupt config JSON at ${ConfigJson}: $_"
    }
    if ($null -eq $cfg) {
        throw "Empty or invalid config JSON at $ConfigJson"
    }
    if ($cfg.PSObject.Properties["GpuId"] -and [int]$cfg.GpuId -ne $GpuId) {
        throw "GPU mismatch in $ConfigJson. Move the old file to the correct GPU-specific path before continuing."
    }
    if ($cfg.PSObject.Properties["ApiPort"] -and -not $PSBoundParameters.ContainsKey("ApiPort")) { $ApiPort = [int]$cfg.ApiPort }
    if ($cfg.PSObject.Properties["ApiKey"] -and -not $PSBoundParameters.ContainsKey("ApiKey")) { $ApiKey = [string]$cfg.ApiKey }
    if ($cfg.PSObject.Properties["PearlWallet"] -and -not $PSBoundParameters.ContainsKey("PearlWallet")) { $PearlWallet = [string]$cfg.PearlWallet }
    if ($cfg.PSObject.Properties["NebWallet"] -and -not $PSBoundParameters.ContainsKey("NebWallet")) { $NebWallet = [string]$cfg.NebWallet }
    if ($cfg.PSObject.Properties["NebPool"] -and -not $PSBoundParameters.ContainsKey("NebPool")) { $NebPool = [string]$cfg.NebPool }
    if ($cfg.PSObject.Properties["NebPoolFailover"] -and -not $PSBoundParameters.ContainsKey("NebPoolFailover")) { $NebPoolFailover = [string]$cfg.NebPoolFailover }
    if ($cfg.PSObject.Properties["LateSoloPool"] -and -not $PSBoundParameters.ContainsKey("LateSoloPool")) { $LateSoloPool = [string]$cfg.LateSoloPool }
    if ($cfg.PSObject.Properties["LateSoloWallet"] -and -not $PSBoundParameters.ContainsKey("LateSoloWallet")) { $LateSoloWallet = [string]$cfg.LateSoloWallet }
    if ($cfg.PSObject.Properties["LateSoloFee"] -and -not $PSBoundParameters.ContainsKey("LateSoloFee")) { $LateSoloFee = [double]$cfg.LateSoloFee }
    if ($cfg.PSObject.Properties["LateEnterEdge"] -and -not $PSBoundParameters.ContainsKey("LateEnterEdge")) { $LateEnterEdge = [double]$cfg.LateEnterEdge }
    if ($cfg.PSObject.Properties["LateFromHeight"] -and -not $PSBoundParameters.ContainsKey("LateFromHeight")) { $LateFromHeight = [int]$cfg.LateFromHeight }
    if ($cfg.PSObject.Properties["ExtNebMiner"] -and -not $PSBoundParameters.ContainsKey("ExtNebMiner")) { $ExtNebMiner = [string]$cfg.ExtNebMiner }
    if ($cfg.PSObject.Properties["ExtNebApiPort"] -and -not $PSBoundParameters.ContainsKey("ExtNebApiPort")) { $ExtNebApiPort = [int]$cfg.ExtNebApiPort }
    if ($cfg.PSObject.Properties["ExtNebScale"] -and -not $PSBoundParameters.ContainsKey("ExtNebScale")) { $ExtNebScale = [double]$cfg.ExtNebScale }
    if ($cfg.PSObject.Properties["EnterEdgeLight"] -and -not $PSBoundParameters.ContainsKey("EnterEdgeLight")) { $EnterEdgeLight = [double]$cfg.EnterEdgeLight }
    if ($cfg.PSObject.Properties["LightM0Max"] -and -not $PSBoundParameters.ContainsKey("LightM0Max")) { $LightM0Max = [int]$cfg.LightM0Max }
    if ($cfg.PSObject.Properties["LocalSoloBridgePool"] -and -not $PSBoundParameters.ContainsKey("LocalSoloBridgePool")) { $LocalSoloBridgePool = [string]$cfg.LocalSoloBridgePool }
    if ($cfg.PSObject.Properties["LocalNebNodeExe"] -and -not $PSBoundParameters.ContainsKey("LocalNebNodeExe")) { $LocalNebNodeExe = [string]$cfg.LocalNebNodeExe }
    if ($cfg.PSObject.Properties["LocalNebNodeMinerLock"] -and -not $PSBoundParameters.ContainsKey("LocalNebNodeMinerLock")) { $LocalNebNodeMinerLock = [string]$cfg.LocalNebNodeMinerLock }
    if ($cfg.PSObject.Properties["LocalNebWorkPort"] -and -not $PSBoundParameters.ContainsKey("LocalNebWorkPort")) { $LocalNebWorkPort = [int]$cfg.LocalNebWorkPort }
    if ($cfg.PSObject.Properties["LocalSoloBridgeScript"] -and -not $PSBoundParameters.ContainsKey("LocalSoloBridgeScript")) { $LocalSoloBridgeScript = [string]$cfg.LocalSoloBridgeScript }
    if ($cfg.PSObject.Properties["Strategy"] -and -not $PSBoundParameters.ContainsKey("Strategy")) { $Strategy = [string]$cfg.Strategy }
    if ($cfg.PSObject.Properties["FallbackPearlTh"] -and -not $PSBoundParameters.ContainsKey("FallbackPearlTh")) { $FallbackPearlTh = [double]$cfg.FallbackPearlTh }
    if ($cfg.PSObject.Properties["PearlPoolFee"] -and -not $PSBoundParameters.ContainsKey("PearlPoolFee")) { $PearlPoolFee = [double]$cfg.PearlPoolFee }
    if ($cfg.PSObject.Properties["PearlDevFee"] -and -not $PSBoundParameters.ContainsKey("PearlDevFee")) { $PearlDevFee = [double]$cfg.PearlDevFee }
    if ($cfg.PSObject.Properties["NebFee"] -and -not $PSBoundParameters.ContainsKey("NebFee")) { $NebFee = [double]$cfg.NebFee }
    if ($cfg.PSObject.Properties["EnterEdge"] -and -not $PSBoundParameters.ContainsKey("EnterEdge")) { $EnterEdge = [double]$cfg.EnterEdge }
    if ($cfg.PSObject.Properties["ExitEdge"] -and -not $PSBoundParameters.ContainsKey("ExitEdge")) { $ExitEdge = [double]$cfg.ExitEdge }
    if ($cfg.PSObject.Properties["TaskName"] -and -not $PSBoundParameters.ContainsKey("TaskName")) { $TaskName = [string]$cfg.TaskName }
}

if ($ApiPort -le 0) {
    $ApiPort = 12001 + $GpuId
}
if ([string]::IsNullOrWhiteSpace($TaskName)) {
    $TaskName = if ($GpuId -eq 0) { "PQminerSmartDualWin" } else { "PQminerSmartDualWin_GPU$GpuId" }
}

$VbsLauncher = Join-Path $BaseDir ("smart_dual_hidden" + $GpuSuffix + ".vbs")
$WatchdogLog = Join-Path $BaseDir ("smart_dual_watchdog" + $GpuSuffix + ".log")
$PeakLog = Join-Path $BaseDir ("peak_live" + $GpuSuffix + ".log")
$NebLog = Join-Path $BaseDir ("neb_smart_live" + $GpuSuffix + ".log")
$MarketJson = Join-Path $BaseDir ("smart_dual_market" + $GpuSuffix + ".json")

$NodeData = Join-Path $BaseDir ("neb_node_data" + $GpuSuffix)
$BridgePort = 19596 + $GpuId
if ($LocalSoloBridgePool -match ':(\d+)$') { $BridgePort = [int]$matches[1] }

if ($CheckConfig) {
    # Resolve settings without starting miners, writing files or exposing secrets.
    return [pscustomobject]@{
        GpuId = $GpuId
        ConfigPath = $ConfigJson
        MarketPath = $MarketJson
        TaskName = $TaskName
        ApiPort = $ApiPort
        ExtNebApiPort = $ExtNebApiPort
        WorkPort = $LocalNebWorkPort
        BridgePort = $BridgePort
        HasWallets = [bool]($PearlWallet -and $NebWallet)
    }
}

function Write-WLog {
    param([string]$Msg)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Write-Output $line
    try {
        Add-Content -Path $WatchdogLog -Value $line -Encoding ASCII
    } catch {}
}

function Assert-ValidWallets {
    param([string]$Pw, [string]$Nw)
    $badTokens = @("YOUR_", "<YOUR_", "<VI_")
    if ([string]::IsNullOrWhiteSpace($Pw) -or -not $Pw.StartsWith("prl1") -or ($badTokens | Where-Object { $Pw.Contains($_) })) {
        throw "Missing or invalid -PearlWallet (expected prl1...; pass -PearlWallet or configure $ConfigJson)."
    }
    if ([string]::IsNullOrWhiteSpace($Nw) -or -not $Nw.StartsWith("neb1") -or ($badTokens | Where-Object { $Nw.Contains($_) })) {
        throw "Missing or invalid -NebWallet (expected neb1...; pass -NebWallet or configure $ConfigJson)."
    }
}

function Stop-MatchingMinerProcesses {
    param([switch]$IncludeWatchdog)
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    if (-not $procs) { return }
    foreach ($pr in $procs) {
        if ([int]$pr.ProcessId -eq $PID) { continue }
        $nm = ([string]$pr.Name).ToLowerInvariant()
        $cmd = [string]$pr.CommandLine
        $hit = $false
        if ($IncludeWatchdog -and $nm -eq "powershell.exe" -and $cmd -match [regex]::Escape($ScriptSelf)) {
            $id = if ($cmd -match '(?:^|\s)-GpuId\s+(\d+)(?:\s|$)') { [int]$matches[1] } else { 0 }
            $hit = $id -eq $GpuId
        } elseif ($nm -eq "neb-combined-miner.exe") {
            $hit = $cmd -match [regex]::Escape($MarketJson)
        } elseif ($nm -eq "peakminer.exe") {
            $hit = $cmd -match [regex]::Escape($PeakLog)
        } elseif ($nm -eq "suprminer-neptune.exe") {
            $hit = $cmd -match "(?:^|\s)-b\s+$ExtNebApiPort(?:\s|$)" -and $cmd -match "(?:^|\s)-d\s+$GpuId(?:\s|$)"
        } elseif ($nm -eq "neb-node.exe") {
            $hit = $cmd -match ([regex]::Escape($NodeData) + '(?="|\s|$)')
        } elseif ($nm -match "^python" -and $cmd -match "neb_solo_bridge\.py") {
            $hit = $cmd -match [regex]::Escape($MarketJson)
        }
        if ($hit) {
            Stop-Process -Id ([int]$pr.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
}

if ($UninstallWatchdog) {
    try {
        schtasks.exe /Delete /TN "$TaskName" /F 2>$null | Out-Null
        Remove-ItemProperty -Path "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" -Name $TaskName -ErrorAction SilentlyContinue
        Remove-Item -Path $VbsLauncher -Force -ErrorAction SilentlyContinue
        Stop-MatchingMinerProcesses -IncludeWatchdog
        Write-WLog "Uninstalled Scheduled Task '$TaskName', HKCU Run entry, VBS launcher, and stopped GPU $GpuId miner/watchdog processes"
    } catch {
        Write-WLog "WARN uninstall task failed: $_"
    }
    exit 0
}

Assert-ValidWallets -Pw $PearlWallet -Nw $NebWallet

if ([string]::IsNullOrWhiteSpace($PearlMiner)) {
    foreach ($cand in @(
        (Join-Path $BaseDir "miners\peakminer.exe"),
        (Join-Path $BaseDir "peakminer.exe")
    )) {
        if (Test-Path $cand) { $PearlMiner = $cand; break }
    }
}
if ([string]::IsNullOrWhiteSpace($NebMiner)) {
    foreach ($cand in @(
        (Join-Path $BaseDir "neb-combined-miner.exe"),
        (Join-Path $BaseDir "bin\neb-combined-miner.exe"),
        (Join-Path $BaseDir "build\neb-combined-miner.exe")
    )) {
        if (Test-Path $cand) { $NebMiner = $cand; break }
    }
}

if ($InstallWatchdog) {
    if ([string]::IsNullOrWhiteSpace($ApiKey)) {
        $bytes = New-Object byte[] 12
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        $ApiKey = -join ($bytes | ForEach-Object { $_.ToString("x2") })
    }
    $cfgObj = [ordered]@{
        BaseDir = $BaseDir
        GpuId = $GpuId
        ApiPort = $ApiPort
        ApiKey = $ApiKey
        PearlWallet = $PearlWallet
        NebWallet = $NebWallet
        NebPool = $NebPool
        NebPoolFailover = $NebPoolFailover
        LateSoloPool = $LateSoloPool
        LateSoloWallet = $LateSoloWallet
        LateSoloFee = $LateSoloFee
        LateEnterEdge = $LateEnterEdge
        LateFromHeight = $LateFromHeight
        ExtNebMiner = $ExtNebMiner
        ExtNebApiPort = $ExtNebApiPort
        ExtNebScale = $ExtNebScale
        EnterEdgeLight = $EnterEdgeLight
        LightM0Max = $LightM0Max
        LocalSoloBridgePool = $LocalSoloBridgePool
        LocalNebNodeExe = $LocalNebNodeExe
        LocalNebNodeMinerLock = $LocalNebNodeMinerLock
        LocalNebWorkPort = $LocalNebWorkPort
        LocalSoloBridgeScript = $LocalSoloBridgeScript
        Strategy = $Strategy
        FallbackPearlTh = $FallbackPearlTh
        PearlPoolFee = $PearlPoolFee
        PearlDevFee = $PearlDevFee
        NebFee = $NebFee
        EnterEdge = $EnterEdge
        ExitEdge = $ExitEdge
        TaskName = $TaskName
    }
    [System.IO.File]::WriteAllText($ConfigJson, (($cfgObj | ConvertTo-Json -Compress) + "`n"), (New-Object System.Text.UTF8Encoding $false))
    $extraFlag = if ($GpuId -eq 0) { "" } else { " -GpuId $GpuId" }
    $vbsLines = @(
        'Set sh = CreateObject("WScript.Shell")',
        ('sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""' + $ScriptSelf + '""' + $extraFlag + '", 0, False')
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

if ([string]::IsNullOrWhiteSpace($PearlMiner) -or -not (Test-Path $PearlMiner)) { throw "PeakMiner not found under $BaseDir (expected miners\peakminer.exe)" }
if ([string]::IsNullOrWhiteSpace($NebMiner) -or -not (Test-Path $NebMiner)) { throw "neb-combined-miner not found under $BaseDir" }
$DatasetPath = Join-Path $BaseDir "Cache\neb-datasets.bin"
if (-not (Test-Path $DatasetPath)) { throw "NEB dataset not found: $DatasetPath" }

$mutexName = "Global\PQminerSmartDualWin_GPU$GpuId"
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($false, $mutexName, [ref]$createdNew)
try {
    if (-not $mutex.WaitOne(0, $false)) {
        Write-WLog "Another smart_dual_win.ps1 instance holds $mutexName; exiting cleanly."
        exit 0
    }
} catch [System.Threading.AbandonedMutexException] {
    Write-WLog "Recovered abandoned mutex $mutexName."
}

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
$script:LowPearlStreak = 0
$script:LastNebUsd = 0.0
$script:LastNebPriceAt = 0
$script:LastNebReward = $NebReward
$script:BlockTimeMap = @{}
$script:TipHeight = 0

function Get-LivePeakPearlTh {
    try {
        $hdrs = @{}
        if (-not [string]::IsNullOrWhiteSpace($ApiKey)) { $hdrs["X-API-Key"] = $ApiKey }
        $sum = Fetch-JsonUrl -Url "http://127.0.0.1:$ApiPort/summary" -TimeoutSec 2 -Headers $hdrs
        if ($null -eq $sum) { return $script:LastPearlTh }
        if (($sum.PSObject.Properties["paused"] -and [bool]$sum.paused) -or
            ($sum.PSObject.Properties["state"] -and [string]$sum.state -eq "paused")) {
            return $script:LastPearlTh
        }
        $th = 0.0
        if ($null -ne $sum.gpus -and $sum.gpus.Count -gt 0) {
            if (($sum.gpus[0].PSObject.Properties["paused"] -and [bool]$sum.gpus[0].paused) -or
                ($sum.gpus[0].PSObject.Properties["active"] -and -not [bool]$sum.gpus[0].active)) {
                return $script:LastPearlTh
            }
            $hs = 0.0
            foreach ($g in $sum.gpus) {
                if ($null -ne $g.hashrate) { $hs += [double]$g.hashrate }
            }
            $th = $hs / 1e12
        } elseif ($null -ne $sum.hashrate) {
            $th = ([double]$sum.hashrate) / 1e12
        }
        if ($th -gt 10.0) {
            $floorTh = 0.90 * [Math]::Max($FallbackPearlTh, $script:LastPearlTh)
            if ($th -ge $floorTh) {
                $script:LastPearlTh = $th
                $script:LowPearlStreak = 0
            } else {
                $script:LowPearlStreak++
                if ($script:LowPearlStreak -ge 3) {
                    $script:LastPearlTh = $th
                    $script:LowPearlStreak = 0
                }
            }
            return $script:LastPearlTh
        }
    } catch {}
    return $script:LastPearlTh
}

function Update-BlockTimeRing {
    param([int]$TipH, [long]$TipTs, $HeroBlocktimes)
    if ($TipH -gt 0 -and $TipTs -gt 0) {
        $script:TipHeight = $TipH
        $script:BlockTimeMap[$TipH] = [long]$TipTs
    }
    if ($script:BlockTimeMap.Count -lt 11 -and $TipH -gt 0 -and $TipTs -gt 0 -and $null -ne $HeroBlocktimes -and $HeroBlocktimes.Count -gt 0) {
        # Backfill up to 10 predecessor block timestamps from HeroMiners delta list ([height, dt_sec])
        $dtByH = @{}
        foreach ($pair in $HeroBlocktimes) {
            if ($pair.Count -ge 2) {
                $dtByH[[int]$pair[0]] = [long]$pair[1]
            }
        }
        $curH = $TipH
        $curTs = [long]$TipTs
        for ($step = 0; $step -lt 10 -and $curH -gt 1; $step++) {
            $dt = if ($dtByH.ContainsKey($curH)) { [long]$dtByH[$curH] } else { 60 }
            $prevH = $curH - 1
            $prevTs = $curTs - [Math]::Max(1, $dt)
            if (-not $script:BlockTimeMap.ContainsKey($prevH)) {
                $script:BlockTimeMap[$prevH] = $prevTs
            }
            $curH = $prevH
            $curTs = $prevTs
        }
    }
    if ($script:BlockTimeMap.Count -gt 11) {
        $keysToKeep = $script:BlockTimeMap.Keys | Sort-Object -Descending | Select-Object -First 11
        $trimmed = @{}
        foreach ($k in $keysToKeep) { $trimmed[$k] = $script:BlockTimeMap[$k] }
        $script:BlockTimeMap = $trimmed
    }
    $newest = [long]0
    foreach ($v in $script:BlockTimeMap.Values) {
        if ([long]$v -gt $newest) { $newest = [long]$v }
    }
    return $newest
}

function Update-MarketJson {
    $nowUnix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $pearlTh = Get-LivePeakPearlTh
    $prlUsdDay = 0.0
    $prlUsd = 0.0
    $nebUsd = 0.0
    $nebRew = $script:LastNebReward
    $heroBlocktimes = $null
    $innovH = 0
    $innovTs = [long]0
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
            if ($null -ne $hn.network -and $null -ne $hn.network.blocktimes) {
                $heroBlocktimes = $hn.network.blocktimes
            }
            if ($null -ne $hn.charts -and $null -ne $hn.charts.price -and $hn.charts.price.Count -gt 0) {
                $p = [double]$hn.charts.price[-1][1]
                if ($p -gt 0) {
                    $nebUsd = $p
                    $script:LastNebPriceAt = $nowUnix
                }
            }
        } catch {}
        if ($nebUsd -le 0) {
            try {
                $cg = Fetch-JsonUrl -Url "https://api.coingecko.com/api/v3/simple/price?ids=neural-engine-byte&vs_currencies=usd" -TimeoutSec 8
                $p = [double]$cg.'neural-engine-byte'.usd
                if ($p -gt 0) {
                    $nebUsd = $p
                    $script:LastNebPriceAt = $nowUnix
                }
            } catch {}
        }
        $nebPriceAge = if ($script:LastNebPriceAt -gt 0) { [int][Math]::Max(0, $nowUnix - $script:LastNebPriceAt) } else { 999999 }
        if ($nebUsd -le 0 -and $script:LastNebUsd -gt 0) {
            if ($nebPriceAge -le 600) {
                $nebUsd = $script:LastNebUsd
                Write-WLog "WARN Using cached NEB price (`$${nebUsd}, age=${nebPriceAge}s)"
            } else {
                Write-WLog "WARN NEB price stale (age=${nebPriceAge}s > 600s); holding Pure Pearl"
            }
        }
        try {
            $in = Fetch-JsonUrl -Url "https://neb.innovlab.cc/api/v1/stats" -TimeoutSec 6
            if ($null -ne $in.network) {
                if ($null -ne $in.network.reward_to_miners -and [double]$in.network.reward_to_miners -gt 0) {
                    $nebRew = [double]$in.network.reward_to_miners / 1e8
                }
                if ($null -ne $in.network.height -and [int]$in.network.height -gt 0) {
                    $innovH = [int]$in.network.height
                }
                if ($null -ne $in.network.last_block_time -and [long]$in.network.last_block_time -gt 0) {
                    $innovTs = [long]$in.network.last_block_time
                }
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

    $newest11Ts = Update-BlockTimeRing -TipH $innovH -TipTs $innovTs -HeroBlocktimes $heroBlocktimes
    $blockAgeS = if ($newest11Ts -gt 0 -and $nowUnix -gt $newest11Ts) { [int]($nowUnix - $newest11Ts) } else { 0 }
    $nebPriceAgeOut = if ($script:LastNebPriceAt -gt 0) { [int][Math]::Max(0, $nowUnix - $script:LastNebPriceAt) } else { 999999 }
    $ppsVsTheo = 1.0
    try {
        if ($null -ne $in -and $null -ne $in.network -and
            $null -ne $in.network.pps_units_per_hs_day -and
            $null -ne $in.network.difficulty -and [double]$in.network.difficulty -gt 0 -and
            $null -ne $in.network.reward_to_miners -and [double]$in.network.reward_to_miners -gt 0) {
            $theoUnits = (86400.0 * [double]$in.network.reward_to_miners) / [double]$in.network.difficulty
            if ($theoUnits -gt 0) {
                $ppsVsTheo = [Math]::Round(([double]$in.network.pps_units_per_hs_day / $theoUnits), 4)
            }
        }
    } catch {}
    if ($ok) {
        $obj = [ordered]@{
            enabled = $true
            prl_usd_day = [Math]::Round($prlUsdDay, 6)
            neb_usd = [Math]::Round($nebUsd, 6)
            neb_reward = [Math]::Round($nebRew, 4)
            neb_fee = $NebFee
            enter_edge = $EnterEdge
            enter_edge_light = $EnterEdgeLight
            light_m0_max = $LightM0Max
            exit_edge = $ExitEdge
            ext_neb_scale = $ExtNebScale
            late_solo_fee = $LateSoloFee
            late_enter_edge = $LateEnterEdge
            late_from = $LateFromHeight
            newest11_ts = $newest11Ts
            tip_height = $script:TipHeight
            pps_vs_theo = $ppsVsTheo
            prl_th = [Math]::Round($pearlTh, 3)
            prl_usd = [Math]::Round($prlUsd, 6)
            prl_dev_fee = $PearlDevFee
            neb_price_age_s = $nebPriceAgeOut
            updated_at = $nowUnix
        }
        $script:LastValidMarket = $obj
    } elseif ($null -ne $script:LastValidMarket -and $nebPriceAgeOut -le 600) {
        $obj = $script:LastValidMarket
        $obj.neb_price_age_s = $nebPriceAgeOut
        if ($newest11Ts -gt 0) { $obj.newest11_ts = $newest11Ts }
        if ($script:TipHeight -gt 0) { $obj.tip_height = $script:TipHeight }
    } else {
        $obj = [ordered]@{
            enabled = $false
            prl_usd_day = 0.0
            neb_usd = 0.0
            neb_reward = $NebReward
            neb_fee = $NebFee
            enter_edge = $EnterEdge
            enter_edge_light = $EnterEdgeLight
            light_m0_max = $LightM0Max
            exit_edge = $ExitEdge
            ext_neb_scale = $ExtNebScale
            late_solo_fee = $LateSoloFee
            late_enter_edge = $LateEnterEdge
            late_from = $LateFromHeight
            newest11_ts = $newest11Ts
            tip_height = $script:TipHeight
            pps_vs_theo = $ppsVsTheo
            prl_th = $pearlTh
            prl_usd = 0.0
            prl_dev_fee = $PearlDevFee
            neb_price_age_s = $nebPriceAgeOut
            updated_at = $nowUnix
        }
    }

    $tmp = "$MarketJson.tmp"
    $jsonTxt = $obj | ConvertTo-Json -Compress
    [System.IO.File]::WriteAllText($tmp, $jsonTxt + "`n", (New-Object System.Text.UTF8Encoding $false))
    Move-Item -Path $tmp -Destination $MarketJson -Force
    Write-WLog ('Market sync: enabled={0} prl_th={1:F1} prl=${2:F2}/d (dev={3:P0}) neb_usd=${4:F4} (age={5}s) rew={6:F1} tip={7} blk_age={8}s pps_theo={9:F3} late_from={10}' -f $obj.enabled, $obj.prl_th, $obj.prl_usd_day, $PearlDevFee, $obj.neb_usd, $obj.neb_price_age_s, $obj.neb_reward, $obj.tip_height, $blockAgeS, $ppsVsTheo, $LateFromHeight)
}

function Ensure-PeakMiner {
    param([ref]$ProcRef)
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    Get-CimInstance Win32_Process -Filter "Name='peakminer.exe'" -ErrorAction SilentlyContinue | ForEach-Object {
        if ([string]$_.CommandLine -match [regex]::Escape($PeakLog)) {
            Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 300
    $args = @(
        "-c", "pearl",
        "-o", "stratum+ssl://sg.pearl.herominers.com:1200",
        "-o", "stratum+ssl://jp.pearl.herominers.com:1200",
        "-o", "stratum+ssl://hk.pearl.herominers.com:1200",
        "-u", $PearlWallet,
        "--keepalive", "-d", "$GpuId", "-i", "15", "--no-color", "--no-tips",
        "-a", "$ApiPort"
    )
    if (-not [string]::IsNullOrWhiteSpace($ApiKey)) {
        $args += @("--api-key", $ApiKey)
    }
    $args += @("--api-control", "pause", "-f", $PeakLog)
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

function Resolve-RelPath {
    param([string]$P)
    if ([string]::IsNullOrWhiteSpace($P)) { return "" }
    if ([System.IO.Path]::IsPathRooted($P)) { return $P }
    return (Join-Path $BaseDir $P)
}

function Join-WinArgs {
    param([string[]]$ArgList)
    return ($ArgList | ForEach-Object {
        $s = [string]$_
        if ($s -match '[\s"]') { '"' + ($s -replace '(\\*)"', '$1$1\"') + '"' } else { $s }
    }) -join ' '
}

function Ensure-LocalNebNode {
    param([ref]$ProcRef)
    if ([string]::IsNullOrWhiteSpace($LocalNebNodeExe) -or [string]::IsNullOrWhiteSpace($LocalNebNodeMinerLock)) { return }
    $nodePath = Resolve-RelPath $LocalNebNodeExe
    if (-not (Test-Path $nodePath)) { return }
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    $escNode = [regex]::Escape($NodeData) + '(?="|\s|$)'
    Get-CimInstance Win32_Process -Filter "Name='neb-node.exe'" -ErrorAction SilentlyContinue | ForEach-Object {
        if ([string]$_.CommandLine -match $escNode) {
            Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 200
    $dataDir = $NodeData
    $rpcPort = $LocalNebWorkPort + 1
    $nodeOut = Join-Path $BaseDir ("neb_node" + $GpuSuffix + ".log")
    $nodeErr = Join-Path $BaseDir ("neb_node" + $GpuSuffix + ".log.err")
    $nArgs = Join-WinArgs @("--run", "--dataset", $DatasetPath, "--datadir", $dataDir, "--work-port", "$LocalNebWorkPort", "--rpc-port", "$rpcPort", "--miner-lock", $LocalNebNodeMinerLock)
    $prevEnv = $env:NEB_LATE_AHEAD_SECS
    try {
        $env:NEB_LATE_AHEAD_SECS = "115"
        $p = Start-Process -FilePath $nodePath -ArgumentList $nArgs -WorkingDirectory $BaseDir -WindowStyle Hidden -RedirectStandardOutput $nodeOut -RedirectStandardError $nodeErr -PassThru
        $ProcRef.Value = $p
        Write-WLog "Started local neb-node pid=$($p.Id) (NEB_LATE_AHEAD_SECS=115, work=127.0.0.1:$LocalNebWorkPort, lock=$($LocalNebNodeMinerLock.Substring(0,12))...)"
    } finally {
        $env:NEB_LATE_AHEAD_SECS = $prevEnv
    }
}

function Ensure-LocalSoloBridge {
    param([ref]$ProcRef)
    if ([string]::IsNullOrWhiteSpace($LocalSoloBridgeScript)) { return }
    $brPath = Resolve-RelPath $LocalSoloBridgeScript
    if (-not (Test-Path $brPath)) { return }
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    $pyCmd = Get-Command "python.exe" -ErrorAction SilentlyContinue
    if (-not $pyCmd) { $pyCmd = Get-Command "python" -ErrorAction SilentlyContinue }
    if (-not $pyCmd) { return }
    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "^python" -and $_.CommandLine -match "neb_solo_bridge\.py" -and $_.CommandLine -match [regex]::Escape($MarketJson) } | ForEach-Object {
        Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 200
    $listenPort = $BridgePort
    $brOut = Join-Path $BaseDir ("neb_solo_bridge" + $GpuSuffix + ".log")
    $brErr = Join-Path $BaseDir ("neb_solo_bridge" + $GpuSuffix + ".log.err")
    $bArgs = Join-WinArgs @($brPath, "--work-port", "$LocalNebWorkPort", "--listen-port", "$listenPort", "--market-json", $MarketJson)
    $p = Start-Process -FilePath $pyCmd.Source -ArgumentList $bArgs -WorkingDirectory $BaseDir -WindowStyle Hidden -RedirectStandardOutput $brOut -RedirectStandardError $brErr -PassThru
    $ProcRef.Value = $p
    Write-WLog "Started local neb_solo_bridge pid=$($p.Id) (work=$LocalNebWorkPort -> stratum=127.0.0.1:$listenPort)"
}

function Ensure-NebMiner {
    param([ref]$ProcRef)
    if ($null -ne $ProcRef.Value -and -not $ProcRef.Value.HasExited) { return }
    Get-CimInstance Win32_Process -Filter "Name='neb-combined-miner.exe'" -ErrorAction SilentlyContinue | ForEach-Object {
        if ([string]$_.CommandLine -match [regex]::Escape($MarketJson)) {
            Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
    Get-CimInstance Win32_Process -Filter "Name='suprminer-neptune.exe'" -ErrorAction SilentlyContinue | ForEach-Object {
        if ([string]$_.CommandLine -match "(?:^|\s)-b\s+$ExtNebApiPort(?:\s|$)" -and
            [string]$_.CommandLine -match "(?:^|\s)-d\s+$GpuId(?:\s|$)") {
            Stop-Process -Id ([int]$_.ProcessId) -Force -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 300
    $args = @(
        "--dataset", "Cache\neb-datasets.bin",
        "--pool", $NebPool,
        "--pool", $NebPoolFailover,
        "--wallet", $NebWallet,
        "--gpu", "$GpuId",
        "--strategy", $Strategy,
        "--pause-mode", "api",
        "--pearl-api-port", "$ApiPort"
    )
    if (-not [string]::IsNullOrWhiteSpace($ApiKey)) {
        $args += @("--pearl-api-key", $ApiKey)
    }
    $hasAnySolo = $false
    if (-not [string]::IsNullOrWhiteSpace($LocalSoloBridgePool)) {
        $args += @("--late-solo-pool", $LocalSoloBridgePool)
        $hasAnySolo = $true
    }
    if (-not [string]::IsNullOrWhiteSpace($LateSoloPool)) {
        $args += @("--late-solo-pool", $LateSoloPool)
        $hasAnySolo = $true
    }
    if ($hasAnySolo) {
        $args += @("--late-from", "$LateFromHeight")
        if (-not [string]::IsNullOrWhiteSpace($LateSoloWallet)) {
            $args += @("--late-solo-wallet", $LateSoloWallet)
        }
    }
    $extPath = Resolve-RelPath $ExtNebMiner
    $hasExt = (-not [string]::IsNullOrWhiteSpace($extPath)) -and (Test-Path $extPath)
    $hasExtSolo = $false
    if ($hasExt) {
        $extPoolUrl = ($NebPool -replace '^tls://', 'stratum+ssl://' -replace '^ssl://', 'stratum+ssl://' -replace '^tcp://', 'stratum+tcp://')
        $extCmd = Join-WinArgs @($extPath, "-a", "neb", "-o", $extPoolUrl, "-u", $NebWallet, "-p", "x", "-d", "$GpuId", "--neb-dataset", $DatasetPath, "-b", "$ExtNebApiPort", "--api", "--api-port", "$ExtNebApiPort")
        $args += @("--ext-neb-cmd", $extCmd, "--ext-neb-api-port", "$ExtNebApiPort", "--ext-neb-scale", "$ExtNebScale")
        if ($hasAnySolo) {
            $soloUser = if (-not [string]::IsNullOrWhiteSpace($LateSoloWallet)) { $LateSoloWallet } else { $NebWallet }
            $extSoloCmd = Join-WinArgs @($extPath, "-a", "neb", "-o", "{SOLO_URL}", "-u", $soloUser, "-p", "x", "-d", "$GpuId", "--neb-dataset", $DatasetPath, "-b", "$ExtNebApiPort", "--api", "--api-port", "$ExtNebApiPort")
            $args += @("--ext-neb-solo-cmd", $extSoloCmd)
            $hasExtSolo = $true
        }
    }
    $args += @("--smart-dual-file", $MarketJson)
    $argStr = Join-WinArgs $args
    $p = Start-Process -FilePath $NebMiner -ArgumentList $argStr -WorkingDirectory $BaseDir -WindowStyle Hidden -RedirectStandardOutput $NebLog -RedirectStandardError ($NebLog + ".err") -PassThru
    $ProcRef.Value = $p
    Write-WLog "Started neb-combined-miner pid=$($p.Id) on GPU $GpuId (ext=$hasExt, ext_solo=$hasExtSolo, --smart-dual-file $MarketJson)"
}

Write-WLog "Smart Dual Windows Watchdog starting in $BaseDir (GPU=$GpuId, ApiPort=$ApiPort, dev_fee=$PearlDevFee, enter=$EnterEdge, exit=$ExitEdge)"
Update-MarketJson

if ($RunOnce) {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
    exit 0
}

$peakProc = $null
$nebProc = $null
$nodeProc = $null
$bridgeProc = $null
$lastMarketPoll = Get-Date
$idleZeroStreak = 0

try {
    Ensure-LocalNebNode ([ref]$nodeProc)
    Ensure-LocalSoloBridge ([ref]$bridgeProc)
    Ensure-PeakMiner ([ref]$peakProc)
    Start-Sleep -Seconds 2
    Ensure-NebMiner ([ref]$nebProc)

    while ($true) {
        Start-Sleep -Seconds 5
        $leaseLock = Join-Path $BaseDir ".bench_lease.lock"
        $leaseActive = (Test-Path $leaseLock) -and (((Get-Date).ToUniversalTime() - (Get-Item $leaseLock).LastWriteTimeUtc).TotalMinutes -lt 5.0)
        Ensure-LocalNebNode ([ref]$nodeProc)
        Ensure-LocalSoloBridge ([ref]$bridgeProc)
        Ensure-PeakMiner ([ref]$peakProc)
        if (-not $leaseActive) {
            Ensure-NebMiner ([ref]$nebProc)
        } else {
            $idleZeroStreak = 0
        }
        if ($null -ne $peakProc -and -not $peakProc.HasExited) {
            try {
                if ($leaseActive) {
                    $idleZeroStreak = 0
                } else {
                    $uRaw = & nvidia-smi -i $GpuId --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>$null
                    $uVal = [int][double](($uRaw | Select-Object -First 1).Trim())
                    if ($uVal -lt 5) {
                        $idleZeroStreak++
                        if ($idleZeroStreak -ge 6) {
                            $hdrs = @{}
                            if (-not [string]::IsNullOrWhiteSpace($ApiKey)) { $hdrs["X-API-Key"] = $ApiKey }
                            $rcCode = 0
                            try {
                                $r = Invoke-WebRequest -Method Post -Uri "http://127.0.0.1:$ApiPort/control/resume" -Headers $hdrs -Body "{}" -ContentType "application/json" -TimeoutSec 3 -UseBasicParsing
                                $rcCode = [int]$r.StatusCode
                            } catch {
                                if ($_.Exception.Response) { $rcCode = [int]$_.Exception.Response.StatusCode }
                            }
                            Write-WLog "[WATCHDOG] GPU $GpuId idle >=30s (util=$uVal%) -> recovery /control/resume http=$rcCode"
                            $idleZeroStreak = 0
                        }
                    } else {
                        $idleZeroStreak = 0
                    }
                }
            } catch {
                $idleZeroStreak = 0
            }
        }
        if (((Get-Date) - $lastMarketPoll).TotalSeconds -ge $MarketPollSeconds) {
            Update-MarketJson
            $lastMarketPoll = Get-Date
        }
    }
} finally {
    try { $mutex.ReleaseMutex() } catch {}
    $mutex.Dispose()
}
