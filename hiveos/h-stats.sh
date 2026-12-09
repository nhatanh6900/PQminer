#!/usr/bin/env bash
# HiveOS custom stats script for PQminer NEB v1.1.0 Combined & Pre-Fork Dual (sourced by HiveOS agent; never call exit)

MANIFEST_PATH="$(dirname "${BASH_SOURCE[0]}")/h-manifest.conf"
if [[ -f $MANIFEST_PATH ]]; then
  # shellcheck source=h-manifest.conf
  source "$MANIFEST_PATH"
fi

LOG_FILE="${CUSTOM_LOG_BASENAME}.log"
VER="${CUSTOM_VERSION:-3.1.1}"

GPU_IDS="0"
if [[ -n ${CUSTOM_CONFIG_FILENAME:-} && -f $CUSTOM_CONFIG_FILENAME ]]; then
  # shellcheck disable=SC1090
  source "$CUSTOM_CONFIG_FILENAME" 2>/dev/null || true
  if [[ ${NEB_EXTRA_CONFIG:-} =~ --gpu[[:space:]]+([0-9]+) ]]; then
    GPU_IDS="${BASH_REMATCH[1]}"
  fi
fi

khs=0
stats=""

UPTIME=0
PID=$(pgrep -n -f "neb[-_](combined|tess)[-_]miner" 2>/dev/null || true)
if [[ -n $PID ]]; then
  UPTIME=$(ps -p "$PID" -o etimes= 2>/dev/null | awk '{print int($1)}' || echo 0)
fi
[[ -z $UPTIME ]] && UPTIME=0

ACC=0
REJ=0
EFF_MHS="0"
ALGO="neb-combined-v110"
if [[ -f $LOG_FILE ]]; then
  LAST_STAT=$(grep -E "\[(STATS|BURST)\]" "$LOG_FILE" 2>/dev/null | tail -n 1 || true)
  if [[ $LAST_STAT == *"[STATS]"* ]]; then
    ALGO="neb-combined-v110"
    if [[ $LAST_STAT =~ EFF=([0-9]+(\.[0-9]+)?)[[:space:]]*MH/s ]]; then
      EFF_MHS="${BASH_REMATCH[1]}"
    fi
    if [[ $LAST_STAT =~ A=([0-9]+)[[:space:]]+R=([0-9]+) ]]; then
      ACC="${BASH_REMATCH[1]}"
      REJ="${BASH_REMATCH[2]}"
    fi
  elif [[ -n $LAST_STAT ]]; then
    ALGO="neb-tess-dual"
    if [[ $LAST_STAT =~ active_eff=([0-9]+(\.[0-9]+)?)[[:space:]]*MH/s ]]; then
      EFF_MHS="${BASH_REMATCH[1]}"
    fi
    if [[ $LAST_STAT =~ total[[:space:]]+A=([0-9]+)[[:space:]]+R=([0-9]+) ]]; then
      ACC="${BASH_REMATCH[1]}"
      REJ="${BASH_REMATCH[2]}"
    fi
  fi
fi

if [[ -n $PID || -f $LOG_FILE ]]; then
  # Convert MH/s -> kH/s for HiveOS khs
  khs=$(awk -v m="$EFF_MHS" 'BEGIN { printf "%.0f", m * 1000 }')
  HS_ARR="[$khs]"

  TEMP_ARR="[]"
  FAN_ARR="[]"
  BUS_ARR="[]"
  if command -v nvidia-smi >/dev/null 2>&1; then
    SMI_OUT=$(nvidia-smi -i "$GPU_IDS" --query-gpu=temperature.gpu,fan.speed,pci.bus --format=csv,noheader,nounits 2>/dev/null || true)
    if [[ -n $SMI_OUT ]]; then
      TEMP_ARR=$(echo "$SMI_OUT" | awk -F',' '{gsub(/ /,"",$1); print ($1 ~ /^[0-9]+$/ ? $1 : 0)}' | jq -sc '.')
      FAN_ARR=$(echo "$SMI_OUT" | awk -F',' '{gsub(/ /,"",$2); print ($2 ~ /^[0-9]+$/ ? $2 : 0)}' | jq -sc '.')
      BUS_ARR=$(while IFS=',' read -r _ _ b; do
        b="${b// /}"
        b="${b#0x}"
        [[ $b =~ ^[0-9a-fA-F]+$ ]] && echo $((16#$b)) || echo 0
      done <<< "$SMI_OUT" | jq -sc '.')
    fi
  fi

  stats=$(jq -nc \
    --argjson hs "$HS_ARR" \
    --argjson temp "$TEMP_ARR" \
    --argjson fan "$FAN_ARR" \
    --argjson bus "$BUS_ARR" \
    --argjson uptime "$UPTIME" \
    --argjson acc "$ACC" \
    --argjson rej "$REJ" \
    --arg algo "$ALGO" \
    --arg ver "PQminer NEB ${VER}" \
    '{
      hs: $hs,
      hs_units: "khs",
      temp: $temp,
      fan: $fan,
      uptime: $uptime,
      ar: [$acc, $rej, 0],
      bus_numbers: $bus,
      algo: $algo,
      ver: $ver
    }')
fi

echo "$khs"
echo "$stats"
