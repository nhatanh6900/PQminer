#!/usr/bin/env bash
set -euo pipefail

# PQminer Automated Pull & Apply Updater
# Designed for both human operators and autonomous rig agents.
# Usage:
#   ./auto_update.sh --check
#   ./auto_update.sh --apply [--restart] [--gpu-profile auto]
#   curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh | bash -s -- --apply --restart

REPO="nhatanh6900/PQminer"
BRANCH="main"
MODE="check"
HIVEOS=0
RESTART=0
FORCE=0
FALLBACK_BUILD=0
EXIT_ON_UPDATE=0
GPU_PROFILE="auto"
INSTALL_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE="check"; shift ;;
    --apply) MODE="apply"; shift ;;
    --hiveos) HIVEOS=1; shift ;;
    --restart) RESTART=1; shift ;;
    --force) FORCE=1; shift ;;
    --fallback-build) FALLBACK_BUILD=1; shift ;;
    --exit-code-on-update) EXIT_ON_UPDATE=1; shift ;;
    --repo) REPO="${2:?}"; shift 2 ;;
    --branch) BRANCH="${2:?}"; shift 2 ;;
    --install-dir) INSTALL_DIR="${2:?}"; shift 2 ;;
    --gpu-profile) GPU_PROFILE="${2:?}"; shift 2 ;;
    -h|--help)
      sed -n '3,12p' "$0"
      exit 0
      ;;
    *)
      echo "[AUTO-UPDATE] Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [ -z "$INSTALL_DIR" ]; then
  if [ -d "/root/neb_tess_v3_oss" ] && [ -w "/root/neb_tess_v3_oss" ]; then
    INSTALL_DIR="/root/neb_tess_v3_oss"
  elif [ -w "/opt" ] || [ "$(id -u)" -eq 0 ]; then
    INSTALL_DIR="/opt/pqminer"
  else
    INSTALL_DIR="$HOME/pqminer"
  fi
fi

LATEST_URL="https://raw.githubusercontent.com/${REPO}/${BRANCH}/release/latest.json"
API_LATEST_URL="https://api.github.com/repos/${REPO}/releases/latest"
STATE_FILE="${INSTALL_DIR}/.pqminer_release_state.json"

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

MANIFEST_JSON="${TMP_DIR}/latest.json"
if ! curl -fsSL --retry 2 --connect-timeout 15 -H "Cache-Control: no-cache" "${LATEST_URL}?ts=$(date +%s)" -o "$MANIFEST_JSON"; then
  echo "[AUTO-UPDATE] WARN raw latest.json fetch failed, trying GitHub Releases API..." >&2
  curl -fsSL --retry 2 --connect-timeout 15 "$API_LATEST_URL" -o "${TMP_DIR}/gh_latest.json"
  python3 - "${TMP_DIR}/gh_latest.json" "$MANIFEST_JSON" <<'PY'
import json, sys
gh = json.load(open(sys.argv[1]))
assets = {a["name"]: a for a in gh.get("assets", [])}
tar_a = next((a for n, a in assets.items() if n.endswith("-Linux-x64.tar.gz")), None)
if not tar_a:
    raise SystemExit("No Linux-x64.tar.gz asset in GitHub latest release")
out = {
    "tag": gh["tag_name"],
    "code_commit": gh.get("target_commitish", ""),
    "assets": {"linux_x64": {"name": tar_a["name"], "url": tar_a["browser_download_url"], "sha256": ""}},
}
json.dump(out, open(sys.argv[2], "w"), indent=2)
PY
fi

eval "$(python3 - "$MANIFEST_JSON" "$STATE_FILE" "$HIVEOS" <<'PY'
import json, os, shlex, sys
m = json.load(open(sys.argv[1]))
s_path = sys.argv[2]
hiveos = (sys.argv[3] == "1")
cur_tag = ""
cur_sha = ""
if os.path.exists(s_path):
    try:
        st = json.load(open(s_path))
        cur_tag = st.get("tag", "")
        cur_sha = st.get("hiveos_sha256" if hiveos else "linux_x64_sha256", "") or st.get("asset_sha256", "")
    except Exception:
        pass
a_key = "hiveos" if hiveos else "linux_x64"
l64 = m.get("assets", {}).get(a_key, {})
src = m.get("assets", {}).get("source", {})
tag = m.get("tag", "")
commit = m.get("code_commit", "")
url = l64.get("url", "")
sha = l64.get("sha256", "")
src_url = src.get("url", "")
needs = (tag != cur_tag) or (bool(sha) and bool(cur_sha) and sha != cur_sha)
for k, v in {
    "LATEST_TAG": tag,
    "LATEST_COMMIT": commit,
    "ASSET_URL": url,
    "ASSET_SHA256": sha,
    "SOURCE_URL": src_url,
    "CUR_TAG": cur_tag,
    "CUR_SHA256": cur_sha,
    "NEEDS_UPDATE": "1" if needs else "0",
}.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
)"

echo "INSTALL_DIR=${INSTALL_DIR} CURRENT_TAG=${CUR_TAG:-none} LATEST_TAG=${LATEST_TAG} LATEST_COMMIT=${LATEST_COMMIT} UPDATE_AVAILABLE=${NEEDS_UPDATE}"

if [ "$MODE" = "check" ]; then
  if [ "$NEEDS_UPDATE" = "1" ] && [ "$EXIT_ON_UPDATE" -eq 1 ]; then
    exit 10
  fi
  exit 0
fi

if [ "$NEEDS_UPDATE" = "0" ] && [ "$FORCE" -eq 0 ]; then
  echo "[AUTO-UPDATE] Already up to date (${LATEST_TAG}). Pass --force to reinstall."
  exit 0
fi

PKG_TGZ="${TMP_DIR}/release-linux-x64.tar.gz"
DOWNLOAD_OK=0
if [ -n "$ASSET_URL" ] && curl -fL --retry 3 --connect-timeout 20 -o "$PKG_TGZ" "$ASSET_URL"; then
  if [ -n "$ASSET_SHA256" ]; then
    GOT_SHA="$(sha256sum "$PKG_TGZ" | awk '{print $1}')"
    if [ "$GOT_SHA" != "$ASSET_SHA256" ]; then
      echo "[AUTO-UPDATE] ERROR sha256 mismatch: expected=$ASSET_SHA256 got=$GOT_SHA" >&2
      exit 3
    fi
  fi
  DOWNLOAD_OK=1
elif [ "$FALLBACK_BUILD" -eq 1 ]; then
  echo "[AUTO-UPDATE] Binary asset download failed -> --fallback-build from git source..." >&2
  mkdir -p "${TMP_DIR}/src"
  git clone --depth 1 --branch "$BRANCH" "https://github.com/${REPO}.git" "${TMP_DIR}/src"
  (cd "${TMP_DIR}/src" && bash ./build_linux.sh)
  (cd "${TMP_DIR}/src/pqminer-v3-hop" && bash ./build_linux.sh)
else
  echo "[AUTO-UPDATE] ERROR failed to download ${ASSET_URL} (use --fallback-build to compile from source)" >&2
  exit 4
fi

if [ "$DOWNLOAD_OK" -eq 1 ]; then
  mkdir -p "${TMP_DIR}/pkg"
  tar -xzf "$PKG_TGZ" -C "${TMP_DIR}/pkg"
  PKG_ROOT="${TMP_DIR}/pkg"
  if [ ! -f "${PKG_ROOT}/SHA256SUMS.txt" ]; then
    SUB="$(find "${TMP_DIR}/pkg" -mindepth 1 -maxdepth 1 -type d | head -n 1 || true)"
    [ -n "$SUB" ] && PKG_ROOT="$SUB"
  fi
  if [ -f "${PKG_ROOT}/SHA256SUMS.txt" ]; then
    (cd "$PKG_ROOT" && sha256sum -c SHA256SUMS.txt)
  fi

  mkdir -p "${INSTALL_DIR}/bin" "${INSTALL_DIR}/build" "${INSTALL_DIR}/scripts" "${INSTALL_DIR}/hiveos" "${INSTALL_DIR}/src"

  atomic_install() {
    local src="$1" dst="$2" mode="$3"
    local tmp="${dst}.tmp.$$"
    install -m "$mode" "$src" "$tmp"
    mv -f "$tmp" "$dst"
  }

  for f in "${PKG_ROOT}/bin/"*; do
    [ -f "$f" ] || continue
    b="$(basename "$f")"
    atomic_install "$f" "${INSTALL_DIR}/bin/${b}" 0755
  done
  if [ "$HIVEOS" -eq 1 ]; then
    for f in "${PKG_ROOT}/"*; do
      [ -f "$f" ] || continue
      b="$(basename "$f")"
      [ "$b" = "SHA256SUMS.txt" ] && continue
      m=0644
      case "$b" in neb-*|pqminer-*|*.sh|*.py) m=0755 ;; esac
      atomic_install "$f" "${INSTALL_DIR}/${b}" "$m"
    done
  fi
  [ -f "${INSTALL_DIR}/bin/neb-tess-miner" ] && atomic_install "${INSTALL_DIR}/bin/neb-tess-miner" "${INSTALL_DIR}/build/neb-tess-miner" 0755

  # Keep standard sibling build paths updated too if present on multi-repo / WSL2 setups
  if [ -d "/root/neb_v110_combined/build" ] && [ -f "${PKG_ROOT}/bin/neb-combined-miner" ]; then
    atomic_install "${PKG_ROOT}/bin/neb-combined-miner" "/root/neb_v110_combined/build/neb-combined-miner" 0755
  fi
  if [ -d "/root/pqminer_v3_hop/build" ] && [ -f "${PKG_ROOT}/bin/pqminer-v3-hop" ]; then
    atomic_install "${PKG_ROOT}/bin/pqminer-v3-hop" "/root/pqminer_v3_hop/build/pqminer-v3-hop" 0755
  fi

  for f in profit_guard_v110.py test_profit_guard_v110.py auto_update.sh start-dual-v3.sh; do
    if [ -f "${PKG_ROOT}/scripts/${f}" ]; then
      local_mode=0644
      case "$f" in *.sh|*.py) local_mode=0755 ;; esac
      atomic_install "${PKG_ROOT}/scripts/${f}" "${INSTALL_DIR}/scripts/${f}" "$local_mode"
      atomic_install "${PKG_ROOT}/scripts/${f}" "${INSTALL_DIR}/${f}" "$local_mode"
    fi
  done

  if [ -d "${PKG_ROOT}/hiveos" ]; then
    cp -f "${PKG_ROOT}/hiveos/"* "${INSTALL_DIR}/hiveos/" 2>/dev/null || true
    chmod +x "${INSTALL_DIR}/hiveos/"*.sh 2>/dev/null || true
  fi

  # Run non-GPU self-tests before marking applied
  if [ -f "${INSTALL_DIR}/bin/pqminer-v3-hop" ]; then
    "${INSTALL_DIR}/bin/pqminer-v3-hop" --self-test
  fi
  if [ -f "${INSTALL_DIR}/scripts/test_profit_guard_v110.py" ]; then
    (cd "${INSTALL_DIR}/scripts" && python3 -m unittest test_profit_guard_v110.py >/dev/null)
  fi

  python3 - "$STATE_FILE" "$LATEST_TAG" "$LATEST_COMMIT" "$ASSET_SHA256" "${PKG_ROOT}/release_manifest.json" "$HIVEOS" <<'PY'
import json, os, sys, time
key = "hiveos_sha256" if sys.argv[6] == "1" else "linux_x64_sha256"
out = {
    "tag": sys.argv[2],
    "code_commit": sys.argv[3],
    key: sys.argv[4],
    "applied_at_unix": int(time.time()),
}
if os.path.exists(sys.argv[5]):
    try:
        out["manifest"] = json.load(open(sys.argv[5]))
    except Exception:
        pass
tmp = sys.argv[1] + ".tmp"
json.dump(out, open(tmp, "w"), indent=2)
os.replace(tmp, sys.argv[1])
PY
  echo "[AUTO-UPDATE] Applied release ${LATEST_TAG} cleanly to ${INSTALL_DIR}"
fi

if [ "$RESTART" -eq 1 ]; then
  echo "[AUTO-UPDATE] Restarting profit_guard_v110.py --gpu-profile ${GPU_PROFILE}..."
  if [ -x "${INSTALL_DIR}/stop_dual.sh" ]; then
    bash "${INSTALL_DIR}/stop_dual.sh" || true
  fi
  if [ -f "${INSTALL_DIR}/.profit_guard.pid" ]; then
    OLD_PID="$(cat "${INSTALL_DIR}/.profit_guard.pid" 2>/dev/null || true)"
    [ -n "$OLD_PID" ] && kill -TERM "$OLD_PID" 2>/dev/null || true
    sleep 1
  fi
  COMB_BIN="${INSTALL_DIR}/bin/neb-combined-miner"
  PQHOP_BIN="${INSTALL_DIR}/bin/pqminer-v3-hop"
  PREF_BIN="${INSTALL_DIR}/bin/neb-tess-miner"
  [ -x /root/neb_v110_combined/build/neb-combined-miner ] && COMB_BIN="/root/neb_v110_combined/build/neb-combined-miner"
  [ -x /root/pqminer_v3_hop/build/pqminer-v3-hop ] && PQHOP_BIN="/root/pqminer_v3_hop/build/pqminer-v3-hop"
  nohup python3 "${INSTALL_DIR}/profit_guard_v110.py" \
    --gpu-profile "$GPU_PROFILE" \
    --combined-bin "$COMB_BIN" \
    --pqhop-bin "$PQHOP_BIN" \
    --prefork-bin "$PREF_BIN" \
    >"${INSTALL_DIR}/profit_guard_v110.log" 2>&1 &
  NEW_PID=$!
  echo "$NEW_PID" > "${INSTALL_DIR}/.profit_guard.pid"
  echo "[AUTO-UPDATE] Started profit_guard_v110 pid=${NEW_PID}"
fi
