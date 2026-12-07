#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
CC="${CC:-gcc}"

ARCH_FLAGS="${ARCH_FLAGS:--gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120}"

mkdir -p build

$CC -O3 -std=c11 -Isrc -c src/pow/ref/blake3_min.c -o build/blake3_min.o
$CC -O3 -std=c11 -Isrc -c src/pow/ref/chacha8.c    -o build/chacha8.o
$CC -O3 -std=c11 -Isrc -c src/pow/ref/nebhash2.c   -o build/nebhash2.o
$CC -O3 -std=c11 -Isrc -c src/pow/ref/shares.c     -o build/shares.o

$CXX -O3 -std=c++17 -Isrc -c src/main.cpp -o build/main.o

# shellcheck disable=SC2086
$NVCC -O3 -std=c++17 -Isrc $ARCH_FLAGS \
  src/neb_tess_engine.cu \
  build/main.o build/blake3_min.o build/chacha8.o build/nebhash2.o build/shares.o \
  -lssl -lcrypto -lpthread \
  -o build/neb-tess-miner

echo "Built build/neb-tess-miner"
