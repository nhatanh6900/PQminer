#!/usr/bin/env bash
set -euo pipefail

# PQminer Automated Pull & Apply Updater
# Designed for both human operators and autonomous rig agents.
# Usage:
#   ./auto_update.sh --check
#   ./auto_update.sh --apply [--gpu-profile auto] [--require-gpg]
#   ./auto_update.sh --apply --restart   # requires PQMINER_PEARL_WALLET & PQMINER_NEB_WALLET or profit_guard_config.json

REPO="nhatanh6900/PQminer"
BRANCH="main"
MODE="check"
HIVEOS=0
RESTART=0
FORCE=0
FALLBACK_BUILD=0
EXIT_ON_UPDATE=0
REQUIRE_GPG=0
GPU_PROFILE="auto"
INSTALL_DIR=""
GPG_FINGERPRINT="FFF244B0A4A2B64F4773F3055A75545D7BB619B6"

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE="check"; shift ;;
    --apply) MODE="apply"; shift ;;
    --hiveos) HIVEOS=1; shift ;;
    --restart) RESTART=1; shift ;;
    --force) FORCE=1; shift ;;
    --fallback-build) FALLBACK_BUILD=1; shift ;;
    --exit-code-on-update) EXIT_ON_UPDATE=1; shift ;;
    --require-gpg) REQUIRE_GPG=1; shift ;;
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
BACKUP_DIR="${TMP_DIR}/backup"
mkdir -p "$BACKUP_DIR"
APPLIED_STARTED=0
ROLLBACK_NEEDED=0

rollback_and_cleanup() {
  local rc=$?
  if [ "$ROLLBACK_NEEDED" -eq 1 ] && [ -f "${BACKUP_DIR}/.list" ]; then
    echo "[AUTO-UPDATE] ERROR during install (rc=${rc}); rolling back modified files..." >&2
    while IFS=$'\t' read -r kind dst bak; do
      [ -z "$dst" ] && continue
      if [ "$kind" = "EXISTED" ] && [ -f "$bak" ]; then
        cp -f "$bak" "$dst" || true
      elif [ "$kind" = "NEW" ]; then
        rm -f "$dst" || true
      fi
    done < "${BACKUP_DIR}/.list"
  fi
  rm -rf "$TMP_DIR"
}
trap rollback_and_cleanup EXIT

MANIFEST_JSON="${TMP_DIR}/latest.json"
if ! curl -fsSL --retry 2 --connect-timeout 15 -H "Cache-Control: no-cache" "${LATEST_URL}?ts=$(date +%s)" -o "$MANIFEST_JSON"; then
  echo "[AUTO-UPDATE] WARN raw latest.json fetch failed, trying GitHub Releases API..." >&2
  curl -fsSL --retry 2 --connect-timeout 15 "$API_LATEST_URL" -o "${TMP_DIR}/gh_latest.json"
  SUMS_URL="$(python3 - "${TMP_DIR}/gh_latest.json" <<'PY'
import json, sys
gh = json.load(open(sys.argv[1]))
sa = next((a for a in gh.get("assets", []) if a.get("name") == "SHA256SUMS.txt"), None)
print(sa["browser_download_url"] if sa else "")
PY
)"
  if [ -n "$SUMS_URL" ]; then
    curl -fsSL --retry 2 --connect-timeout 15 "$SUMS_URL" -o "${TMP_DIR}/gh_SHA256SUMS.txt" || true
  fi
  python3 - "${TMP_DIR}/gh_latest.json" "$MANIFEST_JSON" "${TMP_DIR}/gh_SHA256SUMS.txt" "$HIVEOS" <<'PY'
import json, os, re, sys
gh = json.load(open(sys.argv[1]))
hiveos = (sys.argv[4] == "1")
suffix = "-HiveOS.tar.gz" if hiveos else "-Linux-x64.tar.gz"
assets = {a["name"]: a for a in gh.get("assets", [])}
tar_a = next((a for n, a in assets.items() if n.endswith(suffix)), None)
if not tar_a:
    raise SystemExit(f"No {suffix} asset in GitHub latest release")
sha_map = {}
if os.path.exists(sys.argv[3]):
    for ln in open(sys.argv[3], encoding="utf-8", errors="ignore"):
        m = re.match(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", ln)
        if m:
            sha_map[m.group(2)] = m.group(1).lower()
a_key = "hiveos" if hiveos else "linux_x64"
sums_a = assets.get("SHA256SUMS.txt")
sig_a = assets.get("SHA256SUMS.txt.asc")
out_assets = {
    a_key: {"name": tar_a["name"], "url": tar_a["browser_download_url"], "sha256": sha_map.get(tar_a["name"], "")},
}
if sums_a:
    out_assets["sha256sums"] = {"name": "SHA256SUMS.txt", "url": sums_a["browser_download_url"]}
if sig_a:
    out_assets["sha256sums_sig"] = {"name": "SHA256SUMS.txt.asc", "url": sig_a["browser_download_url"]}
out = {
    "tag": gh["tag_name"],
    "code_commit": gh.get("target_commitish", ""),
    "assets": out_assets,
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
sums_info = m.get("assets", {}).get("sha256sums", {})
sig_info = m.get("assets", {}).get("sha256sums_sig", {})
tag = m.get("tag", "")
commit = m.get("code_commit", "")
name = l64.get("name", "")
url = l64.get("url", "")
sha = l64.get("sha256", "").lower()
src_url = src.get("url", "")
sums_url = sums_info.get("url", "")
sig_url = sig_info.get("url", "")
needs = (tag != cur_tag) or (sha != cur_sha)
for k, v in {
    "LATEST_TAG": tag,
    "LATEST_COMMIT": commit,
    "ASSET_NAME": name,
    "ASSET_URL": url,
    "ASSET_SHA256": sha,
    "SOURCE_URL": src_url,
    "SUMS_URL": sums_url,
    "SUMS_SIG_URL": sig_url,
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

if ! echo "$ASSET_SHA256" | grep -Eq '^[0-9a-f]{64}$'; then
  echo "[AUTO-UPDATE] ERROR refusing unverified update for ${LATEST_TAG}: missing 64-hex SHA256 digest." >&2
  exit 3
fi

if [ "$NEEDS_UPDATE" = "0" ] && [ "$FORCE" -eq 0 ]; then
  echo "[AUTO-UPDATE] Already up to date (${LATEST_TAG}). Pass --force to reinstall."
  exit 0
fi

verify_gpg_sums() {
  local has_gpg=0
  if command -v gpg >/dev/null 2>&1; then
    has_gpg=1
  fi
  if [ "$has_gpg" -eq 0 ]; then
    if [ "$REQUIRE_GPG" -eq 1 ]; then
      echo "[AUTO-UPDATE] ERROR --require-gpg set but 'gpg' binary not found." >&2
      exit 3
    fi
    echo "[AUTO-UPDATE] WARN 'gpg' not installed; skipping PGP signature check (SHA-256 only)." >&2
    return 0
  fi

  local sums_u="$SUMS_URL"
  local sig_u="$SUMS_SIG_URL"
  [ -z "$sums_u" ] && [ -n "$LATEST_TAG" ] && sums_u="https://github.com/${REPO}/releases/download/${LATEST_TAG}/SHA256SUMS.txt"
  [ -z "$sig_u" ] && [ -n "$LATEST_TAG" ] && sig_u="https://github.com/${REPO}/releases/download/${LATEST_TAG}/SHA256SUMS.txt.asc"

  local outer_sums="${TMP_DIR}/outer_SHA256SUMS.txt"
  local outer_sig="${TMP_DIR}/outer_SHA256SUMS.txt.asc"
  local pub_asc="${TMP_DIR}/pqminer-release-signing.asc"
  if ! curl -fsSL --retry 2 --connect-timeout 15 -o "$outer_sums" "$sums_u"; then
    echo "[AUTO-UPDATE] ERROR failed to download release SHA256SUMS.txt from ${sums_u}" >&2
    exit 3
  fi
  if ! curl -fsSL --retry 2 --connect-timeout 15 -o "$outer_sig" "$sig_u"; then
    echo "[AUTO-UPDATE] ERROR failed to download PGP signature SHA256SUMS.txt.asc from ${sig_u}" >&2
    exit 3
  fi

  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
  if [ -n "$script_dir" ] && [ -f "${script_dir}/../KEYS/pqminer-release-signing.asc" ]; then
    cp -f "${script_dir}/../KEYS/pqminer-release-signing.asc" "$pub_asc"
  elif [ -f "${INSTALL_DIR}/KEYS/pqminer-release-signing.asc" ]; then
    cp -f "${INSTALL_DIR}/KEYS/pqminer-release-signing.asc" "$pub_asc"
  else
    curl -fsSL --retry 2 --connect-timeout 15 "https://raw.githubusercontent.com/${REPO}/${BRANCH}/KEYS/pqminer-release-signing.asc" -o "$pub_asc"
  fi

  local gpg_home="${TMP_DIR}/gnupghome"
  mkdir -p "$gpg_home"
  chmod 700 "$gpg_home"
  GNUPGHOME="$gpg_home" gpg --batch --import "$pub_asc" >/dev/null 2>&1
  local imp_fpr
  imp_fpr="$(GNUPGHOME="$gpg_home" gpg --with-colons --fingerprint | awk -F: '/^fpr:/ {print $10; exit}')"
  if [ "$imp_fpr" != "$GPG_FINGERPRINT" ]; then
    echo "[AUTO-UPDATE] ERROR GPG key fingerprint mismatch: expected=${GPG_FINGERPRINT} got=${imp_fpr}" >&2
    exit 3
  fi
  if ! GNUPGHOME="$gpg_home" gpg --batch --verify "$outer_sig" "$outer_sums" >/dev/null 2>&1; then
    echo "[AUTO-UPDATE] ERROR GPG signature verification failed for SHA256SUMS.txt.asc" >&2
    exit 3
  fi

  local asset_fname="${ASSET_NAME}"
  [ -z "$asset_fname" ] && asset_fname="$(basename "${ASSET_URL%%\?*}")"
  local signed_sha
  signed_sha="$(python3 - "$outer_sums" "$asset_fname" <<'PY'
import re, sys
sums_p, target = sys.argv[1], sys.argv[2]
for ln in open(sums_p, encoding="utf-8", errors="ignore"):
    m = re.match(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", ln)
    if m and m.group(2) == target:
        print(m.group(1).lower())
        sys.exit(0)
sys.exit(1)
PY
)" || true
  if [ -z "$signed_sha" ] || [ "$signed_sha" != "$ASSET_SHA256" ]; then
    echo "[AUTO-UPDATE] ERROR asset SHA256 (${ASSET_SHA256}) does not match GPG-signed SHA256SUMS.txt (${signed_sha:-missing}) for ${asset_fname}" >&2
    exit 3
  fi
  echo "[AUTO-UPDATE] Verified GPG signature (fpr=${imp_fpr}) + signed SHA256 for ${asset_fname}"
}

verify_gpg_sums

PKG_TGZ="${TMP_DIR}/release-linux-x64.tar.gz"
DOWNLOAD_OK=0
if [ -n "$ASSET_URL" ] && curl -fL --retry 3 --connect-timeout 20 -o "$PKG_TGZ" "$ASSET_URL"; then
  GOT_SHA="$(sha256sum "$PKG_TGZ" | awk '{print $1}')"
  if [ "$GOT_SHA" != "$ASSET_SHA256" ]; then
    echo "[AUTO-UPDATE] ERROR sha256 mismatch: expected=$ASSET_SHA256 got=$GOT_SHA" >&2
    exit 3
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
  if [ ! -f "${PKG_ROOT}/SHA256SUMS.txt" ]; then
    echo "[AUTO-UPDATE] ERROR extracted package is missing SHA256SUMS.txt" >&2
    exit 3
  fi
  (cd "$PKG_ROOT" && sha256sum -c SHA256SUMS.txt)

  # Verify staged binaries & unit tests BEFORE overwriting INSTALL_DIR
  if [ -f "${PKG_ROOT}/bin/neb-combined-miner" ]; then
    "${PKG_ROOT}/bin/neb-combined-miner" --version >/dev/null
  fi
  if [ -f "${PKG_ROOT}/bin/pqminer-v3-hop" ]; then
    "${PKG_ROOT}/bin/pqminer-v3-hop" --self-test >/dev/null
  elif [ -f "${PKG_ROOT}/pqminer-v3-hop" ]; then
    "${PKG_ROOT}/pqminer-v3-hop" --self-test >/dev/null
  fi
  if [ -f "${PKG_ROOT}/scripts/test_profit_guard_v110.py" ]; then
    (cd "${PKG_ROOT}/scripts" && python3 -m unittest discover -s . >/dev/null)
  fi

  mkdir -p "${INSTALL_DIR}/bin" "${INSTALL_DIR}/build" "${INSTALL_DIR}/scripts" "${INSTALL_DIR}/hiveos" "${INSTALL_DIR}/src"
  ROLLBACK_NEEDED=1

  atomic_install() {
    local src="$1" dst="$2" mode="$3"
    if [ -f "$dst" ]; then
      local bak="${BACKUP_DIR}/bak_${APPLIED_STARTED}"
      APPLIED_STARTED=$((APPLIED_STARTED + 1))
      cp -f "$dst" "$bak"
      printf 'EXISTED\t%s\t%s\n' "$dst" "$bak" >> "${BACKUP_DIR}/.list"
    else
      printf 'NEW\t%s\t-\n' "$dst" >> "${BACKUP_DIR}/.list"
    fi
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

  if [ -d "/root/neb_v110_combined/build" ] && [ -f "${PKG_ROOT}/bin/neb-combined-miner" ]; then
    atomic_install "${PKG_ROOT}/bin/neb-combined-miner" "/root/neb_v110_combined/build/neb-combined-miner" 0755
  fi
  if [ -d "/root/pqminer_v3_hop/build" ] && [ -f "${PKG_ROOT}/bin/pqminer-v3-hop" ]; then
    atomic_install "${PKG_ROOT}/bin/pqminer-v3-hop" "/root/pqminer_v3_hop/build/pqminer-v3-hop" 0755
  fi

  for f in profit_guard_v110.py test_profit_guard_v110.py test_stability.py neb_solo_bridge.py auto_update.sh start-dual-v3.sh; do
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
  ROLLBACK_NEEDED=0
  echo "[AUTO-UPDATE] Applied release ${LATEST_TAG} cleanly to ${INSTALL_DIR}"
fi

if [ "$RESTART" -eq 1 ]; then
  CFG_JSON="${INSTALL_DIR}/profit_guard_config.json"
  HAS_ENV_WALLETS=0
  if [ -n "${PQMINER_PEARL_WALLET:-}" ] && [ -n "${PQMINER_NEB_WALLET:-}" ]; then
    HAS_ENV_WALLETS=1
  fi
  if [ ! -f "$CFG_JSON" ] && [ "$HAS_ENV_WALLETS" -eq 0 ]; then
    echo "[AUTO-UPDATE] WARN skipping --restart: configure PQMINER_PEARL_WALLET & PQMINER_NEB_WALLET (or ${CFG_JSON}) before starting profit_guard_v110.py." >&2
    exit 0
  fi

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
  PG_ARGS=(--gpu-profile "$GPU_PROFILE" --combined-bin "$COMB_BIN" --pqhop-bin "$PQHOP_BIN" --prefork-bin "$PREF_BIN")
  [ -f "$CFG_JSON" ] && PG_ARGS+=(--config "$CFG_JSON")
  nohup python3 "${INSTALL_DIR}/profit_guard_v110.py" \
    "${PG_ARGS[@]}" \
    >"${INSTALL_DIR}/profit_guard_v110.log" 2>&1 &
  NEW_PID=$!
  echo "$NEW_PID" > "${INSTALL_DIR}/.profit_guard.pid"
  echo "[AUTO-UPDATE] Started profit_guard_v110 pid=${NEW_PID}"
fi
