#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
echo "[BUILD] Compiling multi-arch pqminer-v3-hop (sm_75, sm_86, sm_89, sm_120a) + test suite..."
make -j"$(nproc)" PTXAS_V="${PTXAS_V:-0}" all
echo "[BUILD] Running CPU + protocol + hopping control-plane unit tests..."
./build/test-pearl-v3-hop
echo "[BUILD] Running --self-test..."
./build/pqminer-v3-hop --self-test
echo "[BUILD] Done: $(pwd)/build/pqminer-v3-hop"
