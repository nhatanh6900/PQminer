#!/usr/bin/env bash
# HiveOS custom miner config generator for NEB + Pearl Dual Miner v3

[[ -z ${CUSTOM_TEMPLATE:-} ]] && echo -e "${YELLOW}CUSTOM_TEMPLATE is empty${NOCOLOR}" && return 1
[[ -z ${CUSTOM_URL:-} ]] && echo -e "${YELLOW}CUSTOM_URL is empty${NOCOLOR}" && return 1

NEB_POOLS=()
while IFS= read -r pool_line; do
  pool_line="${pool_line//[$'\r\t ']/}"
  [[ -z $pool_line ]] && continue
  pool_line="${pool_line#stratum+ssl://}"
  pool_line="${pool_line#stratum+tls://}"
  pool_line="${pool_line#stratum+tcp://}"
  NEB_POOLS+=("$pool_line")
done <<< "${CUSTOM_URL//,/$'\n'}"

if [[ ${#NEB_POOLS[@]} -eq 0 ]]; then
  echo -e "${YELLOW}No valid NEB pools parsed from CUSTOM_URL${NOCOLOR}"
  return 1
fi

PASS_VAL="${CUSTOM_PASS:-x}"
[[ -z $PASS_VAL ]] && PASS_VAL="x"

mkdir -p "$(dirname "$CUSTOM_CONFIG_FILENAME")"
{
  printf 'NEB_WALLET=%q\n' "$CUSTOM_TEMPLATE"
  printf 'NEB_PASS=%q\n' "$PASS_VAL"
  printf 'NEB_POOLS=('
  for p in "${NEB_POOLS[@]}"; do
    printf '%q ' "$p"
  done
  printf ')\n'
  printf 'NEB_EXTRA_CONFIG=%q\n' "${CUSTOM_USER_CONFIG:-}"
} > "$CUSTOM_CONFIG_FILENAME"
