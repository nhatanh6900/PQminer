# PQminer - Open-Source NEB v1.2.0 / Pearl Smart Dual Miner (`v4.9.1`)

> **Latest Release / Phiên bản mới nhất:** `v4.9.1` (External `suprminer` Late-Block SOLO Routing, Dual-Protocol Bridge, Market Sync & 3-Bucket `EffCalib`)
> **License / Giấy phép:** MIT (100% open source C++17 / CUDA / Python / PowerShell, **0% dev fee** in `neb-combined-miner` & `pqminer-v3-hop`, no telemetry)
> **Supported GPUs / GPU hỗ trợ:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50)
> **Releases:** [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases) | **Manifest:** [`release/latest.json`](release/latest.json) *(64-hex `code_commit` — this repository uses native Git SHA-256 `objectformat=sha256`)*

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

### v4.9.2 stability changes (unreleased)

- **Windows.** GPU 0 keeps `smart_dual_config.json`. GPU 1 uses `smart_dual_config_gpu1.json` and separate logs, calibration, ports and task names. Use the same `-GpuId` for configuration and removal. If an old unsuffixed file contains a nonzero GPU ID, back it up and move it to the matching GPU file before configuring GPU 0. Review any saved task name and port overrides for conflicts. Check a GPU without starting anything with `./scripts/smart_dual_win.ps1 -GpuId 1 -CheckConfig`.
- **Linux.** Rebuild both engines with `make all` and deploy them with the updated guard. The guard stops only its own process groups. Standalone worker pause mode requires an owned `--pearl-cmd` or a dedicated Pearl session identified by `PQMINER_PEARL_SID`. Use separate paths and ports if overriding the GPU-specific defaults.
- **Prices.** In automatic mode, a failed refresh can reuse a price for up to 600 seconds from the last successful fetch. After that the guard returns to Pearl and disables NEB warm standby until prices recover. Explicit forced modes still take precedence.
- **SOLO reconnect.** The bridge drops old jobs and reports interrupted submissions as errors. A disconnected request may already have reached the node. Its outcome is unknown and the bridge does not replay it.

Run `make test-cpu` on Linux and `./tests/test_watchdog_config.ps1` in PowerShell for the offline regressions. On an RTX 3060 Ti with CUDA, run `make test-gpu-smoke ARCH_FLAGS=-arch=sm_86` in a fresh checkout. This checks both slots against the CPU reference using generated samples, without a wallet or pool. The full GPU reference suite still requires its dataset and test fixtures.

---

<a id="english"></a>

## English

### Why PQminer? (Core Differentiators)

1. **100% Open-Source CUDA NEB v1.1.0 Engine (`0%` dev fee):** Inspectable CUDA/PTX implementation for RTX 20/30/40/50 (`sm_75`, `sm_86`, `sm_89`, `sm_120`) alongside a built-in CPU bit-exact verification harness (`test-combined-ref`).
2. **Automated PRL <-> NEB Smart Dual Switcher:** Continuously prices Pearl (`PRL`, accounting for `1%` HeroMiners pool fee + `2%` PeakMiner dev fee, or `0%` with `pqminer-v3-hop`) vs NEB v1.1.0 using live network difficulty, exact per-block `(M0, M1)` CPU-counted lookup rates, enter/exit hysteresis (`1.15 / 1.00`), and fail-closed stale-price protection. Note: default InnovLab PPS uses `3%` fee; 1% PPLNS pools (HeroMiners / 2Miners / InnovLab `x`) can also be configured via `-NebFee` / `--neb-fee`.
3. **What's New in `v4.9.1` & `v4.9.0` (NEB `v1.2.0` Fork Ready + External `suprminer` Orchestration):**
   - **External `suprminer` for Late-Block SOLO (`--ext-neb-solo-cmd` with dynamic `{SOLO_URL}`):** Routes Late-Block SOLO rounds (`block >= 41940`) directly to an external `StratumV1` miner (e.g., `suprminer v1.9.87`), dynamically substituting `{SOLO_URL}` with whichever SOLO endpoint currently wins highest `late_shift` (`stratum+tcp://127.0.0.1:19596` `+115s` local bridge or `stratum+ssl://solo-neb.2miners.com:19595` failover). Verified in 15s smoke test on `127.0.0.1:19596` (`400.75 MH/s`, `16/16 EXACT`, zero Stratum errors) and overnight live run (`39/39` clean switches, `0.9 ms` max, `0` bridge errors).
   - **Dual-Protocol Local SOLO Bridge (`scripts/neb_solo_bridge.py` + `patches/neb_node_late_ahead.patch`):** Speaks both `neb-pool/1` (for `PQminer`) and 15-element `StratumV1` with `mining.set_difficulty` (for `suprminer`), gated behind live `tip_height` and socket disconnect hardening.
   - **Market Sync (`smart_dual_market.json` -> [`configs/smart_dual_market.example.json`](configs/smart_dual_market.example.json)):** `smart_dual_win.ps1` continuously polls and writes `prl_th` (with ramp-down filter on resume), `prl_usd`, `prl_dev_fee` (`2%`), `neb_usd`, `tip_height`, `newest11_ts`, `pps_vs_theo`, `enter_edge_light` (`1.08` for `M0 <= 4600`), and `late_from` (`41940`).
   - **3-Bucket `EffCalib` (`smart_dual_calib.json` -> [`configs/smart_dual_calib.example.json`](configs/smart_dual_calib.example.json)):** EWMA auto-calibration across light (`M0 < 4600` / bucket 0), mid (bucket 1), and heavy (bucket 2) blocks shared across both PPS and Late-Block SOLO EV scoring. Measured overnight multipliers on `RTX 5070 Ti` (`suprminer v1.9.87` vs PQminer baseline): `ext0=1.365x`, `ext1=1.254x`, `ext2=1.322x` (`1.134 GH/s` live on light block `M0=4194`).
   - **External NEB Backend Safety (`--ext-neb-cmd`, `--ext-neb-api-port`, `--ext-neb-scale`):** Manages external process via Windows JobObject with automatic 3-strike fallback back to PQminer's built-in CUDA engine. Closed-source third-party binaries (`suprminer`, `PeakMiner`) are **NOT bundled**; download them separately and pass `-ExtNebMiner <path>` to `scripts\smart_dual_win.ps1`.

4. **Previous Core Engine Upgrades (`v4.8.0` / `v4.8.1`):**
   - **RTX 5070 Ti (`sm_120`) Light-Block `lut23` (`M0=4116, M1=996`):** **`915.97 MH/s`** 2-run average (`936.39 MH/s` peak, `12.75 GH/s` raw scan) vs `790.62 MH/s` in `v4.7.1` (**`+15.85%`**); `heavy_hybrid43` (`M0=5352, M1=1346`) jumped from `257.19` -> **`292.89 MH/s`** (**`+13.9%`**).
   - **RTX 5060 Ti 8 GB (`sm_120`) Light-Block `lut23`:** **`415.68 MH/s`** vs `375.30 MH/s` (**`+10.76%`**).
   - **Stage-1 Architecture Upgrades:** 100% 2-op `IMAD` (`mad.lo.u32`) Stage-1 ALU/FMA pipe split, 1 KB SMEM `wq_r` `(k0, r0, r1)` packing (eliminating duplicate `ChaCha8<0>` in `c_lut23_eval_slot`), and rolled `ChaCha8<1>` (`#pragma unroll 1`) with **`0 B` hot spill across `sm_75 / sm_86 / sm_89 / sm_120`**.
   - **8 GB GPU `R1` VRAM Unlock:** On `<= 9 GiB` GPUs (`RTX 5060 Ti 8G / 2080 / 4060 Ti`), tightens VRAM reserve (`256 MiB`) and right-sizes `d_pair` (`M + 128`) so `d_triple1` reaches full `R1 = 996` (`keep: 7.079% -> 7.346%`, `+3.77%` keep).
4. **Hardened Switching & Verified GPG Supply Chain:**
   - **Independent Ed25519 GPG Release Signing:** Every release publishes `SHA256SUMS.txt.asc` signed by pinned fingerprint `FFF244B0A4A2B64F4773F3055A75545D7BB619B6` ([`KEYS/pqminer-release-signing.asc`](KEYS/pqminer-release-signing.asc)). Updaters support strict GPG enforcement (`--require-gpg` / `-RequireGpg`).
   - **Fail-Closed Switching & Sticky Resume:** `pearl_pause()` retries HTTP 429/503 responses with progressive backoff (`400ms`, `800ms`, `1200ms`, `1200ms`) and aborts NEB mining if PeakMiner refuses to pause (eliminating dual-miner GPU contention). `pearl_resume()` keeps retrying until HTTP 2xx confirms PeakMiner resumed, backed by a 30s idle-GPU recovery check in `smart_dual_win.ps1`.
   - **Switch Latency Telemetry & Hysteresis:** Every switch writes `smart_dual_switches.csv` (`ts_utc,direction,ok,elapsed_ms,attempts,http_code,height,neb_hold_s`). Default `EnterEdge` is raised from `1.05` -> `1.15` to cover short light-block switch overhead.
   - **Linux `profit_guard_v110.py` Scope Note:** Linux `profit_guard_v110.py` uses a **static** NEB hashrate setting for macro difficulty-dip switching (NOT per-block light-block hopping like `neb-combined-miner` + `smart_dual_win.ps1`).
   - **Zero hardcoded wallets & rollback updater:** Scripts refuse to start if wallets are missing/corrupt; `auto_update.ps1` / `auto_update.sh` verify SHA-256 (+ optional GPG), stage-test binaries before swapping, and roll back on failure.

### Independent GPG Release Signing Verification

- **Public Key File:** [`KEYS/pqminer-release-signing.asc`](KEYS/pqminer-release-signing.asc)
- **Pinned Ed25519 Fingerprint:** `FFF244B0A4A2B64F4773F3055A75545D7BB619B6`

Manual verification before extracting:
```bash
gpg --import KEYS/pqminer-release-signing.asc
gpg --verify SHA256SUMS.txt.asc SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

Auto-updater strict GPG verification:
- **Linux:** `./auto_update.sh --apply --require-gpg`
- **Windows:** `powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply -RequireGpg`

### Quick Start — Windows x64 Smart Dual (Silent Watchdog, Zero Popups)

1. Verify & update binaries into your install directory (does NOT auto-start without wallets):
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply -RequireGpg
   ```
2. Place `Cache\neb-datasets.bin` (see [Dataset Download](#dataset-download-neb-datasetsbin)) and your companion `miners\peakminer.exe` in the same folder.
3. Install & start the silent watchdog with your own explicit wallets (`MainWindowHandle = 0`, no Admin required):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<YOUR_PRL_WALLET>.rig01" `
     -NebWallet "<YOUR_NEB_WALLET>.rig01"
   ```
   Always verify both addresses inside `smart_dual_config.json`, monitor `smart_dual_switches.csv`, and check your pool dashboards. For additional GPUs use the v4.9.2 source instructions above. The v4.9.1 release shares one configuration file per directory.
   To stop the watchdog & miners and remove all startup hooks:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Quick Start — Linux & HiveOS

- **Linux Update (does not auto-launch until wallets are configured via `PQMINER_PEARL_WALLET` / `PQMINER_NEB_WALLET` or `profit_guard_config.json`; static-hashrate macro difficulty-dip guard only):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh -o auto_update.sh
  chmod +x auto_update.sh && ./auto_update.sh --apply --require-gpg
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, version `4.9.1`):**
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.9.1/PQminer-Release-v4.9.1-HiveOS.tar.gz
  ```
  Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`. Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Honest 3-Hour Simultaneous Twin-GPU Crossover A/B (`PQminer` vs `suprminer v1.9.83`)

To eliminate single-block luck and hardware differences, both miners ran **simultaneously** on the same Clore host (`#110679`, `2x RTX 5060 Ti`, driver `595.112.07`, symmetric `180 W` host power limit, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) on `neb.2miners.com:9494` (`1%` PPLNS) across a `90m + 90m` GPU-swap crossover (`2026-12-10 07:27:36Z -> 10:27:58Z`, `5411s + 5411s`):

- **Hardware asymmetry & crossover cancellation:** Host GPU 0 boosted to `~2212–2215 MHz` while GPU 1 boosted to `~1845–1849 MHz`. Swapping GPUs at `t = 90m` balanced average core clocks over 3 hours (`PQminer`: `2030.9 MHz` vs `suprminer v1.9.83`: `2029.3 MHz`).
- **Share reconciliation note:** `2Miners` pool snapshots over the exact A/B window recorded **`1288` valid / `5` stale / `0` invalid** for `ab_pq` and **`1277` valid / `3` stale / `0` invalid** for `ab_supr` (`suprminer` Phase 2 log also printed a `634th` `ACCEPTED` line 4s after its last `A:633` summary line right before shutdown). Both `1277` (pool/summary) and `1278` (accepted lines) are noted below.

| Phase / Metric | `PQminer v4.7.1` (`0%` fee, open-source) | `suprminer v1.9.83` (`0%` fee, closed-source) |
| --- | --- | --- |
| **Phase 1 (`90m`, `65` blocks, M0 avg `4550`)** | GPU0 (`2212.0 MHz`, `84.04 W`, `55.3°C`): `625 A / 4 R` (`0.636%`), **204.19 MH/s** diff-sum (`192.25` log mean) | GPU1 (`1845.0 MHz`, `74.16 W`, `59.4°C`): `644 A / 2 R` (`0.310%`), **207.96 MH/s** diff-sum (`202.45` session avg) |
| **Phase 2 (`90m`, `52` blocks, M0 avg `4397`)** | GPU1 (`1848.7 MHz`, `62.11 W`, `59.5°C`): `663 A / 1 R` (`0.151%`), **217.88 MH/s** diff-sum (`210.84` log mean) | GPU0 (`2214.5 MHz`, `104.68 W`, `59.0°C`): `633` pool (`634` log) `A / 1 R` (`0.157%`), **318.09 MH/s** diff-sum (`325.66` session avg) |
| **3h Combined Shares (Pool Delta)** | **`1288 A / 5 R`** (`0` invalid, `0.387%`, 95% Wilson CI `[0.165%, 0.902%]`) | **`1277 A / 3 R`** (`1278` log `A`, `0` invalid, `0.234%`, 95% Wilson CI `[0.080%, 0.686%]`) |
| **3h Combined Diff-Sum Hashrate** | **211.04 MH/s** | **263.03 MH/s** (**+24.6%** vs PQminer) |
| **2Miners 3h Avg Hashrate (`hr2`)** | **241.54 MH/s** | **271.67 MH/s** (**+12.5%** vs PQminer) |
| **Avg Power & Efficiency (`3h`)** | **73.10 W** / **2.887 MH/W** | **89.38 W** / **2.943 MH/W** (`+1.9%` MH/W, `+22.3%` W) |
| **2Miners Wallet NEB Credited (`3h`)** | Total `+0.4834 NEB` (`48,339,768` units); diff-sum split **~0.215 NEB** | Shared wallet `+0.4834 NEB`; diff-sum split **~0.268 NEB** |

**Takeaway (no spin):** On pure continuous NEB mining (`RTX 5060 Ti`, mainly `lut23` blocks), **`suprminer v1.9.83` beats `PQminer v4.7.1` by `+24.6%` diff-sum MH/s** (`+12.5%` on pool 3h `hr2`, `+1.9%` MH/W, lower reject rate `0.234%` vs `0.387%`). `PQminer`'s remaining edges today are **100% open-source auditability** and **automated Pearl <-> NEB Smart Dual light-block switching** (`EnterEdge=1.15`). Closing this `lut23` Stage-1 throughput gap is the active engineering target for `v4.8.0`.

### Single-GPU Offline Benchmarks & Smoke Tests (`v4.7.0` / `v4.7.1` Engine)

- Offline `--bench` figures below use fixed heavy reference sizes `(M0=5352, M1=1346)` (where `hybrid43`/`hybrid33` lead); light blocks `(M0=4116, M1=996)` select `lut23`.

| GPU | Arch | `--bench` Snapshot (`M0=5352, M1=1346`) | Power / Efficiency | Live Smoke Test (25–35s, `R=0`) | Parity & Spills |
| --- | --- | --- | --- | --- | --- |
| **RTX 5070 Ti** (`v4.8.0`) | `sm_120` | `light_lut23` (`M0=4116,M1=996`) **915.97 MH/s** (`936.39` R1 / `895.55` R2) · `heavy_hybrid43` **292.89 MH/s** | ~276–285 W | Same `test-combined-ref` engine | `100% BIT-EXACT`, `0 B` hot spill (`sm_75/86/89/120`) |
| **RTX 5060 Ti 8G** (`v4.8.0`) | `sm_120` | `light_lut23` **415.68 MH/s** · `heavy_hybrid43` **134.49 MH/s** (`+8GB R1=996 unlock`) | ~138.5 W (`2696 MHz`) | Clore 180W PL | `100% BIT-EXACT`, `0 B` hot spill |
| **RTX 5070 Ti** (`v4.7.0/4.7.1`) | `sm_120` | `hybrid43` **257.19 MH/s** / `hybrid33` **252.68 MH/s** / `hybrid42` **248.04 MH/s** / `cross43` **243.99 MH/s** / `lut23` **155.01–169.35 MH/s** | ~280–288 W bench (**0.89–0.92 MH/W** hybrid, **0.58–0.60 MH/W** lut23) | `auto/hybrid43` (`h=31193 M0=5593 M1=932`, 25s): **268.64 MH/s** (`A=16 R=0`) | `TEST_REF_RC=0`, `R900_TEST_REF_RC=0`, `0` new spills (`sm_75/86/89/120`) |
| **RTX 2080 8 GB** (Clore `sm_75`) | `sm_75` | `hybrid33` **76.24 MH/s** / `hybrid43(all)` **73.36 MH/s** (`72.84`) / `cross43(all)` **71.79 MH/s** / `hybrid42` **69.48 MH/s** / `lut23` **57.89 MH/s** | `223.37 W` live (**0.341 MH/W** peak `hybrid33`, **0.305 MH/W** live) | `auto/hybrid42` (`h=31198 M0=5593 M1=935`, 35s): **68.23 MH/s** (`A=20 R=0`, `1472/8192 MiB`) | `TEST_REF_RC=0` |

### Dataset Download (`neb-datasets.bin`)

- **Direct download:** https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin (`16,087,037` bytes)
- **SHA256:** `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`

### Build from Source

- **Linux / HiveOS** (requires GCC `C++17`, `libssl-dev`, CUDA Toolkit 12.x):
  ```bash
  chmod +x build_linux.sh && ./build_linux.sh
  ```
- **Windows 10 / 11 x64** (from **x64 Native Tools Command Prompt for VS 2022** with CUDA 12.x):
  ```bat
  build_win.bat
  ```
  Outputs: `build\neb-combined-miner.exe` and `build\neb-tess-miner.exe` (system-DLL-only binary: `WS2_32.dll`, `Secur32.dll`, `KERNEL32.dll`).

---

<a id="tiếng-việt"></a>

## Tiếng Việt

### Điểm Khác Biệt & Cập Nhật Chính (`v4.9.1` & `v4.9.0`)

1. **Điều Phối External `suprminer` Cho Cả PPS Lẫn Late-Block SOLO (`v4.9.1`):**
   - **Chuyển thẳng nhánh Late-Block SOLO sang external miner (`--ext-neb-solo-cmd` với `{SOLO_URL}` động):** Khi chạm cửa sổ Late-Block (`block >= 41940`), `PQminer` tự thay `{SOLO_URL}` bằng cổng SOLO có `late_shift` cao nhất (`stratum+tcp://127.0.0.1:19596` `+115s` hoặc failover `stratum+ssl://solo-neb.2miners.com:19595`) để chạy `suprminer`. Đã chạy live xuyên đêm `11h14m` trên `RTX 5070 Ti`: **`39/39` lần chuyển mạch `HTTP 200` (tối đa `0,9 ms`)**, `0` lỗi bridge.
   - **Cầu nối SOLO 2 giao thức (`scripts/neb_solo_bridge.py` + `patches/neb_node_late_ahead.patch`):** Hỗ trợ song song `neb-pool/1` (`PQminer`) và mảng 15 phần tử `StratumV1` + `mining.set_difficulty` (`suprminer`), chặn job khi `neb-node` chưa bắt kịp `tip_height` và tự bắt sạch ngắt kết nối socket.
   - **Đồng bộ Thị trường (`smart_dual_market.json` -> [`configs/smart_dual_market.example.json`](configs/smart_dual_market.example.json)):** `smart_dual_win.ps1` tự ghi đủ `prl_th` (có lọc ramp-down khi resume), `prl_usd`, `prl_dev_fee` (`2%`), `neb_usd`, `tip_height`, `newest11_ts`, `pps_vs_theo`, `enter_edge_light` (`1.08`), và `late_from` (`41940`).
   - **Tự hiệu chỉnh 3 vùng `M0` (`EffCalib` -> `smart_dual_calib.json` -> [`configs/smart_dual_calib.example.json`](configs/smart_dual_calib.example.json)):** EWMA tự học hệ số tốc độ cho 3 vùng nhẹ/vừa/nặng, áp dụng chung cho cả định giá PPS lẫn SOLO EV. Số thực đo sau `11h14m` trên `RTX 5070 Ti`: `ext0=1,365x`, `ext1=1,254x`, `ext2=1,322x` (đạt **`1,134 GH/s`** live ở block nhẹ `M0=4194`).
   - **Lưu ý quan trọng:** Repo và các gói phát hành **không đóng gói kèm binary mã nguồn đóng** (`suprminer`, `PeakMiner`). Người dùng tự tải bản chính chủ và truyền qua `-ExtNebMiner` trong `scripts\smart_dual_win.ps1`.
2. **Tăng tốc Stage-1 & Mở khóa VRAM 8 GB (`v4.8.0` / `v4.8.1`):**
   - **RTX 5070 Ti (`sm_120`):** `light_lut23` (`M0=4116, M1=996`) đạt **`915.97 MH/s`** TB 2 lần chạy (đỉnh **`936.39 MH/s`**) so với `790.62 MH/s` bản `v4.7.1` (**`+15.85%`**); `heavy_hybrid43` (`M0=5352, M1=1346`) tăng từ `257.19` lên **`292.89 MH/s`** (**`+13.9%`**).
   - **RTX 5060 Ti 8 GB:** `light_lut23` tăng từ `375.30` lên **`415.68 MH/s`** (**`+10.76%`**).
   - **Mở khóa `R1 = 996` cho card 8 GB (`RTX 5060 Ti / 2080 / 4060 Ti`):** Giảm VRAM reserve xuống `256 MiB` và cấp phát `d_pair` vừa khít `M + 128` trên GPU `<= 9 GiB`, nâng tỷ lệ giữ mẫu `keep` trên block nhẹ từ `7.079% -> 7.346%` (`+3.77%`).
   - Toàn bộ tối ưu (`IMAD` 100% ở Stage-1, gói 1 KB `wq_r`, cuộn `ChaCha8<1>`) đều đạt **`0 B` hot spill trên cả 4 kiến trúc (`sm_75/86/89/120`)** và **`100% BIT-EXACT`**.
2. **Mã nguồn mở 100% (`0%` dev fee ở `neb-combined-miner` & `pqminer-v3-hop`):** Hỗ trợ đầy đủ NVIDIA RTX 20/30/40/50 (`sm_75`, `sm_86`, `sm_89`, `sm_120`) kèm bộ kiểm thử đối chiếu CPU bit-exact (`test-combined-ref`).
2. **Ký phát hành GPG Ed25519 độc lập:** Mọi bản phát hành đều kèm `SHA256SUMS.txt.asc` ký bằng khóa công khai ghim sẵn trong repo ([`KEYS/pqminer-release-signing.asc`](KEYS/pqminer-release-signing.asc), fingerprint `FFF244B0A4A2B64F4773F3055A75545D7BB619B6`). Script cập nhật hỗ trợ bật kiểm tra GPG bắt buộc (`--require-gpg` / `-RequireGpg`).
3. **Sửa triệt để lỗi chuyển coin trên Windows Smart Dual:**
   - **Fail-closed `pearl_pause()`:** Thử lại có backoff (`400ms`, `800ms`, `1200ms`, `1200ms`) khi gặp HTTP 429/503; nếu PeakMiner từ chối tạm dừng thì hủy đào NEB trên block đó để tránh 2 miner tranh giành GPU.
   - **Sticky `pearl_resume()` & watchdog 30s:** Không xóa trạng thái tạm dừng nếu resume thất bại, tiếp tục thử lại mỗi 1 giây; kèm cơ chế tự phục hồi trong `smart_dual_win.ps1` nếu GPU nhàn rỗi quá 30 giây.
   - **Ghi log độ trễ chuyển coin (`smart_dual_switches.csv`) & nâng `EnterEdge=1.15`:** Giúp bù trừ độ trễ dừng/bật miner trên các block nhẹ ngắn.
   - **Lưu ý riêng cho Linux (`profit_guard_v110.py`):** Script Linux dùng **1 mức hashrate NEB tĩnh**, chỉ phù hợp chuyển theo chu kỳ độ khó giảm dài, **không** hỗ trợ bắt từng block nhẹ như Smart Dual trên Windows.

### Xác Thực Chữ Ký GPG Phát Hành

- **Khóa công khai:** [`KEYS/pqminer-release-signing.asc`](KEYS/pqminer-release-signing.asc)
- **Fingerprint ghim cứng:** `FFF244B0A4A2B64F4773F3055A75545D7BB619B6`

Kiểm tra thủ công:
```bash
gpg --import KEYS/pqminer-release-signing.asc
gpg --verify SHA256SUMS.txt.asc SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

Hoặc dùng qua updater:
- **Linux:** `./auto_update.sh --apply --require-gpg`
- **Windows:** `powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply -RequireGpg`

### Hướng Dẫn Chạy Nhanh Trên Windows (Ẩn Hoàn Toàn, Không Hiện Cửa Sổ)

1. Cập nhật binary về thư mục hiện tại (không tự chạy khi chưa cấu hình ví):
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply -RequireGpg
   ```
2. Đặt `Cache\neb-datasets.bin` (SHA-256: `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`) và `miners\peakminer.exe` vào cùng thư mục.
3. Cài đặt & chạy Watchdog Smart Dual với ví của bạn (không cần quyền Admin):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<VI_PEARL_CUA_BAN>.rig01" `
     -NebWallet "<VI_NEB_CUA_BAN>.rig01"
   ```
   Từ mã nguồn v4.9.2, GPU 0 dùng `smart_dual_config.json`, GPU 1 dùng `smart_dual_config_gpu1.json`. Nếu tệp cũ chứa `GpuId` khác 0, hãy sao lưu và đổi tên tệp theo GPU đó, rồi kiểm tra lại tên tác vụ và cổng. Dùng cùng `-GpuId` khi cài hoặc gỡ.

   Kiểm tra lại hai ví trong `smart_dual_config.json`, file log chuyển coin `smart_dual_switches.csv` và dashboard pool. Khi cần dừng hoàn toàn cả watchdog lẫn miner:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Hướng Dẫn Trên Linux & HiveOS

- **Linux (tải & xác thực bản mới; `profit_guard_v110.py` chỉ dùng hashrate NEB tĩnh cho macro difficulty-dip):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh -o auto_update.sh
  chmod +x auto_update.sh && ./auto_update.sh --apply --require-gpg
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, bản `4.9.1`):**
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.9.1/PQminer-Release-v4.9.1-HiveOS.tar.gz
  ```

### Kết Quả A/B Thực Chiến 3 Giờ Song Song (`PQminer` vs `suprminer v1.9.83`)

Hai miner chạy **đồng thời** trên cùng rig Clore `#110679` (`2x RTX 5060 Ti`, driver `595.112.07`, khóa trần điện đối xứng `180 W`, pool `neb.2miners.com:9494` PPLNS `1%`), đổi GPU sau `90 phút` (`5411s + 5411s` từ `2026-12-10 07:27:36Z -> 10:27:58Z`):

- **Cân bằng phần cứng:** GPU 0 chạy `~2212–2215 MHz`, GPU 1 chạy `~1845–1849 MHz`. Nhờ hoán đổi vị trí ở giữa bài test, xung nhịp trung bình 3 giờ của hai miner cân bằng nhau (`2030.9 MHz` vs `2029.3 MHz`).
- **Đối soát share pool:** `2Miners` ghi nhận đúng **`1288` valid / `5` stale / `0` invalid** cho `ab_pq` và **`1277` valid / `3` stale / `0` invalid** cho `ab_supr` (log Phase 2 của `suprminer` có thêm 1 dòng `ACCEPTED` cuối ở `10:27:44Z` ngay sát lúc tắt tiến trình nên tổng log là `1278`).

| Giai đoạn / Chỉ số | `PQminer v4.7.1` (`0%` phí, mã nguồn mở) | `suprminer v1.9.83` (`0%` phí, mã nguồn đóng) |
| --- | --- | --- |
| **Phase 1 (`90m`, GPU0 vs GPU1)** | GPU0 (`2212.0 MHz`, `84.04 W`): `625 A / 4 R` (`0.636%`), **204.19 MH/s** diff-sum (`192.25` log) | GPU1 (`1845.0 MHz`, `74.16 W`): `644 A / 2 R` (`0.310%`), **207.96 MH/s** diff-sum (`202.45` session avg) |
| **Phase 2 (`90m`, GPU1 vs GPU0)** | GPU1 (`1848.7 MHz`, `62.11 W`): `663 A / 1 R` (`0.151%`), **217.88 MH/s** diff-sum (`210.84` log) | GPU0 (`2214.5 MHz`, `104.68 W`): `633` pool (`634` log) `A / 1 R` (`0.157%`), **318.09 MH/s** diff-sum (`325.66` session avg) |
| **Tổng 3h — Share (Pool Delta)** | **`1288 A / 5 R`** (`0.387%`, 95% Wilson CI `[0.165%, 0.902%]`) | **`1277 A / 3 R`** (`1278` log `A`, `0.234%`, 95% Wilson CI `[0.080%, 0.686%]`) |
| **Tổng 3h — Diff-Sum Hashrate** | **211.04 MH/s** | **263.03 MH/s** (**+24.6%** so với PQminer) |
| **2Miners 3h `hr2`** | **241.54 MH/s** | **271.67 MH/s** (**+12.5%** so với PQminer) |
| **Công suất TB & MH/W (`3h`)** | **73.10 W** / **2.887 MH/W** | **89.38 W** / **2.943 MH/W** (`+1.9%` MH/W, ăn thêm `22.3%` điện) |
| **NEB Pool Ghi Nhận (`3h`, chung ví)** | Tổng ví `+0.4834 NEB` (`48,339,768` đơn vị); tỷ lệ ~**0.215 NEB** | Chung ví `+0.4834 NEB`; tỷ lệ diff-sum ~**0.268 NEB** |

**Kết luận thẳng thắn:** Khi đào NEB liên tục thuần túy trên RTX 5060 Ti (chủ yếu block `lut23`), **`suprminer v1.9.83` đang nhanh hơn `PQminer v4.7.1` khoảng `+24.6%` diff-sum MH/s** (`+12.5%` trên `hr2` 3h của 2Miners, `+1.9%` MH/W). Lợi thế hiện tại của `PQminer` là **mã nguồn mở 100%** và **Smart Dual tự động nhảy PRL <-> NEB theo từng block nhẹ** (`EnterEdge=1.15`). Thu hẹp khoảng cách `lut23` Stage-1 này là mục tiêu trọng tâm cho nhánh `v4.8.0`.

### Benchmark Chuẩn & Smoke Test (`v4.7.0` / `v4.7.1` / `v4.8.0`)

- **Ghi chú:** Số `--bench` chạy trên kích thước nặng `(M0=5352, M1=1346)` (nơi `hybrid43`/`hybrid33` mạnh nhất); block nhẹ `(M0=4116, M1=996)` sẽ tự chọn `lut23`. *(Repo dùng Git SHA-256 nên `code_commit` dài 64 ký tự hex).*

| Card GPU | Kiến trúc | Bench chuẩn (`M0=5352, M1=1346`) & `light_lut23` | Công suất & MH/W | Live Smoke Test (25–35s, `R=0`) | Parity & Spill |
| --- | --- | --- | --- | --- | --- |
| **RTX 5070 Ti** (`v4.8.0`) | `sm_120` | `light_lut23` **915.97 MH/s** (`936.39` R1 / `895.55` R2) · `heavy_hybrid43` **292.89 MH/s** | ~276–285 W | Đã test đối chiếu `test-combined-ref` | `100% BIT-EXACT`, `0 B` hot spill (`sm_75/86/89/120`) |
| **RTX 5060 Ti 8G** (`v4.8.0`) | `sm_120` | `light_lut23` **415.68 MH/s** · `heavy_hybrid43` **134.49 MH/s** | ~138.5 W (`2696 MHz`) | Clore 180W PL | `100% BIT-EXACT`, `0 B` hot spill |
| **RTX 5070 Ti** (`v4.7.1`) | `sm_120` | `hybrid43` **257.19** / `hybrid33` **252.68** / `hybrid42` **248.04** / `cross43` **243.99** / `lut23` **155.01–169.35 MH/s** | ~280–288 W (**0.89–0.92 MH/W** hybrid, **0.58–0.60 MH/W** lut23) | `auto/hybrid43` (`h=31193 M0=5593 M1=932`, 25s): **268.64 MH/s** (`A=16 R=0`) | `TEST_REF_RC=0`, `R900_TEST_REF_RC=0`, `0` spill mới (`sm_75/86/89/120`) |
| **RTX 2080 8 GB** (Clore) | `sm_75` | `hybrid33` **76.24** / `hybrid43(all)` **73.36** (`72.84`) / `cross43(all)` **71.79** / `hybrid42` **69.48** / `lut23` **57.89 MH/s** | `223.37 W` live (**0.341 MH/W** đỉnh `hybrid33`, **0.305 MH/W** live) | `auto/hybrid42` (`h=31198 M0=5593 M1=935`, 35s): **68.23 MH/s** (`A=20 R=0`, `1472/8192 MiB`) | `TEST_REF_RC=0` |
