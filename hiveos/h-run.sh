#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")" || exit 1
source h-manifest.conf

mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"

NEB_BIN="./neb-tess-miner"
[[ ! -x $NEB_BIN && -x ./neb_tess_miner ]] && NEB_BIN="./neb_tess_miner"

[[ ! -f $CUSTOM_CONFIG_FILENAME ]] && echo "Missing config: $CUSTOM_CONFIG_FILENAME" && exit 1
[[ ! -x $NEB_BIN ]] && echo "Missing binary: ./neb-tess-miner" && exit 1

# shellcheck disable=SC1090
source "$CUSTOM_CONFIG_FILENAME"

ARGS=(--wallet "$NEB_WALLET" --password "${NEB_PASS:-x}")
for pool in "${NEB_POOLS[@]}"; do
  ARGS+=(--pool "$pool")
done

EXTRA_ARGS=()
if [[ -n ${NEB_EXTRA_CONFIG:-} ]]; then
  eval "EXTRA_ARGS=(${NEB_EXTRA_CONFIG})"
fi

HAS_DATASET=0
HAS_MODE=0
for arg in "${EXTRA_ARGS[@]}"; do
  [[ $arg == "--dataset" ]] && HAS_DATASET=1
  [[ $arg == "--mode" ]] && HAS_MODE=1
done

[[ $HAS_DATASET -eq 0 ]] && ARGS+=(--dataset "./Cache/neb-datasets.bin")
[[ $HAS_MODE -eq 0 ]] && ARGS+=(--mode "fused")
ARGS+=("${EXTRA_ARGS[@]}")

"$NEB_BIN" "${ARGS[@]}" 2>&1 | tee -a "${CUSTOM_LOG_BASENAME}.log"
