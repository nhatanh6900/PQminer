#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${DIR}/.." && pwd)"
cd "$ROOT"

# Keeps GPU index consistent across NEB and Pearl companion on multi-GPU rigs
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Dataset: https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin
# --- User Configuration ---
NEB_WALLET="YOUR_NEB_WALLET.rig01"
NEB_PASS="x"
NEB_DATASET="${ROOT}/Cache/neb-datasets.bin"
NEB_POOLS=(
  "fast-hk1.innovlab.cc:4370"
  "hk.innovlab.cc:4370"
  "neb.innovlab.cc:4370"
)
NEB_MODE="fused"
GPU_ID="0"

# Pearl dual-mining companion:
#   "v3"   -> PeakMiner (for cert_version=3 pools)
#   "v4"   -> pqminer-v4 drop-in (when pools activate cert_version=4)
#   "none" -> Standalone NEB TESS without a Pearl child process
PEARL_MODE="v3"
PEARL_POOL="stratum+ssl://prl-hk.kryptex.network:8048"
PEARL_WALLET="YOUR_PEARL_WALLET.rig01"
PEARL_PASS="x"
PEARL_API_PORT="12001"
PEARL_V3_BIN="${ROOT}/miners/peakminer"
PEARL_V4_BIN="${ROOT}/pqminer-v4"
# --------------------------

if [[ "$NEB_WALLET" == *"YOUR_NEB_WALLET"* ]]; then
  echo "ERROR: Set NEB_WALLET in start-dual-v3.sh before running." >&2
  exit 1
fi

NEB_BIN="${ROOT}/build/neb-tess-miner"
if [[ ! -x "$NEB_BIN" && -x "${ROOT}/neb-tess-miner" ]]; then
  NEB_BIN="${ROOT}/neb-tess-miner"
fi

if [[ ! -x "$NEB_BIN" ]]; then
  echo "ERROR: Missing executable ${ROOT}/build/neb-tess-miner (run ./build_linux.sh first)" >&2
  exit 1
fi

if [[ ! -f "$NEB_DATASET" ]]; then
  echo "ERROR: Missing dataset file $NEB_DATASET" >&2
  exit 1
fi

ARGS=(
  --dataset "$NEB_DATASET"
  --wallet "$NEB_WALLET"
  --password "$NEB_PASS"
  --gpu "$GPU_ID"
  --mode "$NEB_MODE"
)

for pool in "${NEB_POOLS[@]}"; do
  ARGS+=(--pool "$pool")
done

if [[ "$PEARL_MODE" != "none" ]]; then
  if [[ "$PEARL_WALLET" == *"YOUR_PEARL_WALLET"* ]]; then
    echo "ERROR: Set PEARL_WALLET in start-dual-v3.sh (or set PEARL_MODE=none)." >&2
    exit 1
  fi
  if [[ "$PEARL_MODE" == "v3" ]]; then
    if [[ ! -x "$PEARL_V3_BIN" ]]; then
      echo "ERROR: Missing PeakMiner binary at $PEARL_V3_BIN" >&2
      exit 1
    fi
    PEARL_CMD="${PEARL_V3_BIN} -c pearl -o ${PEARL_POOL} -u ${PEARL_WALLET} -i 15 --no-color --no-tips -a ${PEARL_API_PORT}"
  elif [[ "$PEARL_MODE" == "v4" ]]; then
    if [[ ! -x "$PEARL_V4_BIN" ]]; then
      echo "ERROR: Missing pqminer-v4 binary at $PEARL_V4_BIN" >&2
      exit 1
    fi
    PEARL_CMD="${PEARL_V4_BIN} --pool ${PEARL_POOL} --user ${PEARL_WALLET} --pass ${PEARL_PASS} --gpu ${GPU_ID} --v4-profile peak --v4-graph auto --api-port ${PEARL_API_PORT}"
  else
    echo "ERROR: Unsupported PEARL_MODE=${PEARL_MODE} (use v3, v4, or none)." >&2
    exit 1
  fi
  ARGS+=(--pearl-cmd "$PEARL_CMD")
fi

exec "$NEB_BIN" "${ARGS[@]}"
