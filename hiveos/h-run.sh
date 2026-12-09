#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")" || exit 1
source h-manifest.conf

mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"

[[ ! -f $CUSTOM_CONFIG_FILENAME ]] && echo "Missing config: $CUSTOM_CONFIG_FILENAME" && exit 1

# shellcheck disable=SC1090
source "$CUSTOM_CONFIG_FILENAME"

EXTRA_ARGS=()
USE_LEGACY=0
if [[ -n ${NEB_EXTRA_CONFIG:-} ]]; then
  eval "EXTRA_ARGS=(${NEB_EXTRA_CONFIG})"
  for arg in "${EXTRA_ARGS[@]}"; do
    [[ $arg == "--legacy-prefork" ]] && USE_LEGACY=1
  done
fi

if [[ $USE_LEGACY -eq 0 && -x ./neb-combined-miner ]]; then
  MINER_BIN="./neb-combined-miner"
  IS_COMBINED=1
else
  MINER_BIN="./neb-tess-miner"
  [[ ! -x $MINER_BIN && -x ./neb_tess_miner ]] && MINER_BIN="./neb_tess_miner"
  IS_COMBINED=0
fi

[[ ! -x $MINER_BIN ]] && echo "Missing binary: $MINER_BIN" && exit 1

ARGS=(--wallet "$NEB_WALLET" --password "${NEB_PASS:-x}")
for pool in "${NEB_POOLS[@]}"; do
  ARGS+=(--pool "$pool")
done

HAS_DATASET=0
HAS_MODE=0
HAS_STRATEGY=0
CLEAN_EXTRA=()
for arg in "${EXTRA_ARGS[@]}"; do
  [[ $arg == "--legacy-prefork" ]] && continue
  [[ $arg == "--dataset" ]] && HAS_DATASET=1
  [[ $arg == "--mode" ]] && HAS_MODE=1
  [[ $arg == "--strategy" ]] && HAS_STRATEGY=1
  CLEAN_EXTRA+=("$arg")
done

[[ $HAS_DATASET -eq 0 ]] && ARGS+=(--dataset "./Cache/neb-datasets.bin")
if [[ $IS_COMBINED -eq 1 ]]; then
  [[ $HAS_STRATEGY -eq 0 ]] && ARGS+=(--strategy "auto")
else
  [[ $HAS_MODE -eq 0 ]] && ARGS+=(--mode "fused")
fi
ARGS+=("${CLEAN_EXTRA[@]}")

"$MINER_BIN" "${ARGS[@]}" 2>&1 | tee -a "${CUSTOM_LOG_BASENAME}.log"
