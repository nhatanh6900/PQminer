@echo off
setlocal enabledelayedexpansion

set "DIR=%~dp0"
set "ROOT=%DIR%.."
cd /d "%ROOT%"

set "CUDA_DEVICE_ORDER=PCI_BUS_ID"

REM Dataset: https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin
set "NEB_WALLET=YOUR_NEB_WALLET.rig01"
set "NEB_PASS=pps"
set "NEB_DATASET=%ROOT%\Cache\neb-datasets.bin"
set "NEB_POOL_1=tls://fast-hk1.innovlab.cc:4370"
set "NEB_POOL_2=tls://fast-hk2.innovlab.cc:4370"
set "NEB_POOL_3=tls://neb.innovlab.cc:4370"
set "NEB_STRATEGY=auto"
set "GPU_ID=0"

REM Optional Pearl companion (peakminer.exe or none for NEB-only)
set "PEARL_MODE=none"
set "PEARL_POOL=stratum+ssl://sg.pearl.herominers.com:1200"
set "PEARL_WALLET=YOUR_PEARL_WALLET.rig01"
set "PEARL_API_PORT=12001"
set "PEARL_BIN=%ROOT%\miners\peakminer.exe"

set "NEB_BIN=%ROOT%\bin\neb-combined-miner.exe"
if not exist "%NEB_BIN%" set "NEB_BIN=%ROOT%\build\neb-combined-miner.exe"
if not exist "%NEB_BIN%" set "NEB_BIN=%ROOT%\neb-combined-miner.exe"

if not "%NEB_WALLET:YOUR_NEB_WALLET=%"=="%NEB_WALLET%" (
  echo ERROR: Set NEB_WALLET in scripts\start-combined-v110.bat before running.
  exit /b 1
)
if not exist "%NEB_BIN%" (
  echo ERROR: Missing %NEB_BIN% ^(run build_win.bat or scripts\auto_update.ps1 -Apply first^)
  exit /b 1
)
if not exist "%NEB_DATASET%" (
  echo ERROR: Missing dataset %NEB_DATASET%
  exit /b 1
)

set "PEARL_FLAG="
if /i "%PEARL_MODE%"=="peakminer" (
  if exist "%PEARL_BIN%" (
    set "PEARL_FLAG=--pearl-cmd \"%PEARL_BIN% -c pearl -o %PEARL_POOL% -u %PEARL_WALLET% -i 15 --no-color --no-tips -a %PEARL_API_PORT%\""
  )
)

"%NEB_BIN%" ^
  --dataset "%NEB_DATASET%" ^
  --pool "%NEB_POOL_1%" ^
  --pool "%NEB_POOL_2%" ^
  --pool "%NEB_POOL_3%" ^
  --wallet "%NEB_WALLET%" ^
  --pass "%NEB_PASS%" ^
  --gpu %GPU_ID% ^
  --strategy %NEB_STRATEGY% ^
  %PEARL_FLAG%
