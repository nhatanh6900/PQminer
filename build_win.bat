@echo off
setlocal enabledelayedexpansion

set "DIR=%~dp0"
cd /d "%DIR%"

where cl >nul 2>&1
if errorlevel 1 (
  echo ERROR: MSVC cl.exe not found. Run from "x64 Native Tools Command Prompt for VS 2022".
  exit /b 1
)

if not defined NVCC (
  where nvcc >nul 2>&1
  if not errorlevel 1 (
    set "NVCC=nvcc"
  ) else if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" (
    set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
  ) else (
    for /d %%D in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*") do (
      if exist "%%~fD\bin\nvcc.exe" set "NVCC=%%~fD\bin\nvcc.exe"
    )
  )
)

if not defined NVCC (
  echo ERROR: nvcc.exe not found. Install CUDA 12.x Toolkit or set CUDA_PATH.
  exit /b 1
)

if not defined ARCH_FLAGS (
  set "ARCH_FLAGS=-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120"
)

if not exist build mkdir build

echo [1/3] Compiling reference C POW sources...
cl /nologo /O2 /MT /TC /D_CRT_SECURE_NO_WARNINGS /Isrc /c src\pow\ref\blake3_min.c /Fobuild\blake3_min.obj || exit /b 1
cl /nologo /O2 /MT /TC /D_CRT_SECURE_NO_WARNINGS /Isrc /c src\pow\ref\chacha8.c    /Fobuild\chacha8.obj    || exit /b 1
cl /nologo /O2 /MT /TC /D_CRT_SECURE_NO_WARNINGS /Isrc /c src\pow\ref\nebhash2.c   /Fobuild\nebhash2.obj   || exit /b 1
cl /nologo /O2 /MT /TC /D_CRT_SECURE_NO_WARNINGS /Isrc /c src\pow\ref\shares.c     /Fobuild\shares.obj     || exit /b 1

echo [2/3] Compiling C++ host orchestrator...
cl /nologo /O2 /MT /EHsc /std:c++17 /D_CRT_SECURE_NO_WARNINGS /Isrc /c src\main.cpp /Fobuild\main.obj || exit /b 1

echo [3/3] Compiling CUDA engine (%ARCH_FLAGS%) and linking...
"%NVCC%" -O3 -std=c++17 -Isrc %ARCH_FLAGS% ^
  -Xcompiler "/O2 /MT /EHsc /D_CRT_SECURE_NO_WARNINGS" ^
  src\neb_tess_engine.cu ^
  build\main.obj build\blake3_min.obj build\chacha8.obj build\nebhash2.obj build\shares.obj ^
  -Xlinker "ws2_32.lib secur32.lib crypt32.lib" ^
  -o build\neb-tess-miner.exe || exit /b 1

echo Built build\neb-tess-miner.exe
