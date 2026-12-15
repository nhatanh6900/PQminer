# No GPU, task registration, network, or third-party miners required.
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path (Split-Path -Parent $PSScriptRoot) 'scripts/smart_dual_win.ps1'
$dir = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    $path0 = Join-Path $dir 'smart_dual_config.json'
    $path1 = Join-Path $dir 'smart_dual_config_gpu1.json'
    $json0 = '{"GpuId":0,"PearlWallet":"prl1test","NebWallet":"neb1test","ApiPort":13100,"TaskName":"GPU0"}'
    [IO.File]::WriteAllText($path0, $json0)
    $zero = & $scriptPath -CheckConfig -BaseDir $dir
    $one = & $scriptPath -CheckConfig -BaseDir $dir -GpuId 1
    if ($zero.ConfigPath -ne $path0 -or !$zero.HasWallets -or $zero.ApiPort -ne 13100) {
        throw 'GPU 0 must retain its legacy file'
    }
    if ($one.ConfigPath -ne $path1 -or $one.HasWallets -or $one.ApiPort -ne 12002) {
        throw 'GPU 1 inherited another GPU configuration'
    }
    foreach ($field in 'MarketPath','TaskName','ExtNebApiPort','WorkPort','BridgePort') {
        if ($zero.$field -eq $one.$field) { throw "Collision in $field" }
    }
    [IO.File]::WriteAllText($path1, '{"GpuId":1,"ApiPort":15000,"TaskName":"GPU1"}')
    $one = & $scriptPath -CheckConfig -BaseDir $dir -GpuId 1 -ApiPort 16000
    if ($one.TaskName -ne 'GPU1' -or $one.ApiPort -ne 16000) { throw 'CLI precedence failed' }
    [IO.File]::WriteAllText($path1, '{"GpuId":0}')
    $rejected = $false
    try { & $scriptPath -CheckConfig -BaseDir $dir -GpuId 1 } catch {
        if ($_.Exception.Message -notmatch 'GPU mismatch') { throw }
        $rejected = $true
    }
    if (!$rejected -or [IO.File]::ReadAllText($path0) -ne $json0) { throw 'Cross-GPU config accepted' }
    Write-Output 'PASS: watchdog GPU isolation, legacy path, CLI precedence and mismatch handling'
} finally {
    Remove-Item -LiteralPath $dir -Recurse -Force
}
