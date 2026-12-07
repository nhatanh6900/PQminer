@echo off
setlocal enabledelayedexpansion

set "DIR=%~dp0"
set "ROOT=%DIR%.."
cd /d "%ROOT%"

REM Keeps GPU index consistent across NEB and Pearl companion on multi-GPU rigs
set "CUDA_DEVICE_ORDER=PCI_BUS_ID"

REM Dataset: https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin
REM --- User Configuration ---
set "NEB_WALLET=YOUR_NEB_WALLET.rig01"
set "NEB_PASS=x"
set "NEB_DATASET=%ROOT%\Cache\neb-datasets.bin"
set "NEB_POOL_1=fast-hk1.innovlab.cc:4370"
set "NEB_POOL_2=hk.innovlab.cc:4370"
set "NEB_POOL_3=neb.innovlab.cc:4370"
set "NEB_MODE=fused"
set "GPU_ID=0"

REM Pearl dual-mining companion:
REM   v3   -> PeakMiner (for cert_version=3 pools)
REM   v4   -> pqminer-v4 drop-in (when pools activate cert_version=4)
REM   none -> Standalone NEB TESS without a Pearl child process
set "PEARL_MODE=v3"
set "PEARL_POOL=stratum+ssl://prl-hk.kryptex.network:8048"
set "PEARL_WALLET=YOUR_PEARL_WALLET.rig01"
set "PEARL_PASS=x"
set "PEARL_API_PORT=12001"
set "PEARL_V3_BIN=%ROOT%\miners\peakminer.exe"
set "PEARL_V4_BIN=%ROOT%\pqminer-v4.exe"
set "NEB_BIN=%ROOT%\build\neb-tess-miner.exe"
if not exist "%NEB_BIN%" set "NEB_BIN=%ROOT%\neb-tess-miner.exe"
REM --------------------------

if not "%NEB_WALLET:YOUR_NEB_WALLET=%"=="%NEB_WALLET%" (
  echo ERROR: Set NEB_WALLET in start-dual-v3.bat before running.
  exit /b 1
)

if not exist "%NEB_BIN%" (
  echo ERROR: Missing executable %NEB_BIN% ^(run build_win.bat first^)
  exit /b 1
)

if not exist "%NEB_DATASET%" (
  echo ERROR: Missing dataset file %NEB_DATASET%
  exit /b 1
)

set "PEARL_ARGS="
if /i not "%PEARL_MODE%"=="none" (
  if not "%PEARL_WALLET:YOUR_PEARL_WALLET=%"=="%PEARL_WALLET%" (
    echo ERROR: Set PEARL_WALLET in start-dual-v3.bat ^(or set PEARL_MODE=none^).
    exit /b 1
  )
  if /i "%PEARL_MODE%"=="v3" (
    if not exist "%PEARL_V3_BIN%" (
      echo ERROR: Missing PeakMiner binary at %PEARL_V3_BIN%
      exit /b 1
    )
    set "PEARL_ARGS=--pearl-cmd \"%PEARL_V3_BIN% -c pearl -o %PEARL_POOL% -u %PEARL_WALLET% -i 15 --no-color --no-tips -a %PEARL_API_PORT%\""
  ) else if /i "%PEARL_MODE%"=="v4" (
    if not exist "%PEARL_V4_BIN%" (
      echo ERROR: Missing pqminer-v4.exe at %PEARL_V4_BIN%
      exit /b 1
    )
    set "PEARL_ARGS=--pearl-cmd \"%PEARL_V4_BIN% --pool %PEARL_POOL% --user %PEARL_WALLET% --pass %PEARL_PASS% --gpu %GPU_ID% --v4-profile peak --v4-graph auto --api-port %PEARL_API_PORT%\""
  ) else (
    echo ERROR: Unsupported PEARL_MODE=%PEARL_MODE% ^(use v3, v4, or none^).
    exit /b 1
  )
)

"%NEB_BIN%" ^
  --dataset "%NEB_DATASET%" ^
  --pool "%NEB_POOL_1%" ^
  --pool "%NEB_POOL_2%" ^
  --pool "%NEB_POOL_3%" ^
  --wallet "%NEB_WALLET%" ^
  --password "%NEB_PASS%" ^
  --gpu "%GPU_ID%" ^
  --mode "%NEB_MODE%" ^
  %PEARL_ARGS%
