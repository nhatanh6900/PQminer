# PQminer — NEB v1.1.0 & Pearl Dual Miner (`v4.6.0-p17-all`)

> **Latest Release / Phiên bản mới nhất:** `v4.6.0-p17-all` (Phase 17A `lut23` Slot-1-First Overlap & Phase 17B `cross43`)
> **License / Giấy phép:** MIT (100% open source C++17 / CUDA, **0% dev fee**, no telemetry)
> **Supported GPUs / GPU hỗ trợ:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50)
> **Releases:** [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases) | **Manifest:** [`release/latest.json`](release/latest.json)

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

<a id="english"></a>

## English

### Overview

`PQminer` provides an open-source, 0% dev-fee suite for mining **Neural Engine Byte (NEB v1.1.0 Combined Kepler+TESS)** and maximizing rig profit alongside **Pearl (PRL)**:

- **Phase 17 (`v4.6.0-p17-all` — `lut23` Slot-1-First Overlap & `cross43` Hybrid Strategy):**
  - **Phase 17A (`c_lut23_eval_slot`):** Reordered Slot 1 (`ChaCha8<1>`, `k1 > 3`, `c2 >= R1` / duplicate check) BEFORE `ChaCha8<0>`, overlapping `dig1` (`d_triple1` / `d_pair1`) DRAM fetches with `ChaCha8<0>` (`s_b0` SMEM) — avoids wasted Slot-0 `ChaCha8<0>` + `d_pair0` traffic (`+0.40%` hNorm `lut23`, `+1.26%` `hybrid43`, `+1.02%` `hybrid33`, **0 new spills**).
  - **Phase 17B (`COMB_CROSS_43` / `--strategy cross43`):** Adds disjoint coverage `(k0 <= 4 && k1 <= 3_covered) || (k0 <= 2 && (k1 == 3_uncovered || k1 == 4))` with zero `d_triple1` duplication via existing `SWAP_SLOTS` Stage-2 queues (`eval1_q3`, `eval1_q4`), zero bit-31 `a1_k` collision (`out_qid`), and `64 regs / 0 B spill` across `sm_75`, `sm_86`, `sm_89`, `sm_120`.
  - **100% Bit-Exact & Multi-Arch Zero-Spill (`NEW_SPILLS_VS_P16A = 0`):** Verified on RTX 5070 Ti `sm_120` (default `R1` + `NEB_TRIPLE_R1=900`, live `cross43` `h=31118` **351.62 MH/s**, `A=19 R=0`) and Clore RTX 2080 8 GB `sm_75` (`TEST_REF_RC=0`, live `A=10 R=0`).
- **Phase 16 Highlights Retained (`v4.5.0-p16-all`):**
  - 50/50 `IADD3:IMAD` balanced Stage-2 & drain BLAKE3 (`c_b3_header_key_s1` + `c_b3_combined_le_fast_s1`), plus zero-popup native Windows Smart Dual (`smart_dual_hidden.vbs` + `wscript.exe //B //NoLogo` + `ProcessStartInfo` `CreateNoWindow=true`, `MainWindowHandle=0`).
- **Phase 15 Highlights Retained:**
  - `lut23` 8 KB SMEM `wq_k` key caching + `no_key_mask` in `k_stage1_lut23_fused`, fast CPU `(M0, M1)` counter (`comb_count_active_cpu`) for instant zero-GPU dual switching (`--smart-dual-file`), and hardened `sub_q` stale-share prevention (`R = 0`).
  - Also includes `pqminer-v3-hop` (open-source 0% fee Pearl miner) and `neb-tess-miner` (legacy pre-30420 Slot-1 TESS miner).

### Quick Start — Native Windows Smart Dual (Zero Window Popups)

1. Download `PQminer-Release-v4.6.0-p17-all-Win64.zip` from [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), or auto-update an existing folder:
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Place `Cache\neb-datasets.bin` (see [Dataset Download](#dataset-download-neb-datasetsbin)) and your companion `miners\peakminer.exe` in the folder.
3. Install & start the silent native Windows Smart Dual watchdog:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<YOUR_PRL_WALLET>.rig01" `
     -NebWallet "<YOUR_NEB_WALLET>.rig01"
   ```
   To stop and remove the Scheduled Task watchdog + VBS launcher later:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Quick Start — Linux & HiveOS Auto-Update

- **Linux (`neb-combined-miner` + `profit_guard_v110.py`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh | bash -s -- --apply --restart
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, version `4.6.0`):**
  Set custom miner install URL to:
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.6.0-p17-all/PQminer-Release-v4.6.0-p17-all-HiveOS.tar.gz
  ```
  Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`. Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Verified Benchmarks (`v4.6.0-p17-all`, Post-Fork Combined Ticket)

| GPU | Arch | Benchmark (`M0=5352, M1=1346`) | Live Mainnet | Notes |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid33` **236.09 MH/s** / `hybrid42` **233.41 MH/s** / `hybrid43` **233.32 MH/s** / `cross43(all)` **231.76 MH/s** (`cross43` **222.94**) / `lut23` **141.58 MH/s** | `cross43` (`h=31118 M0=3956 M1=882`): **351.62 MH/s** (`A=19 R=0`) + Win64 Smart Dual (`MainWindowHandle=0`, GPU `98% @ 3105 MHz`) | Zero new spills on `sm_75/86/89/120`, `TEST_REF_RC=0` & `R900_TEST_REF_RC=0` |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **75.80 MH/s** / `hybrid43` **72.07 MH/s** (`all=72.68`) / `cross43(all)` **71.73 MH/s** / `hybrid42` **69.50 MH/s** / `lut23` **57.78 MH/s** / `lut11` **7.04 GH/s** scan | `auto/lut23` (`h=31140..31141 M0=3843 M1=922..933`): **69.39–207.88 MH/s** (`5678 / 8192 MiB`, `A=10 R=0`) | Clore 8 GB `sm_75` parity `TEST_REF_RC=0` |

### Dataset Download (`neb-datasets.bin`)

- **Direct download:** https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin (`16,087,037` bytes)
- **SHA256:** `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`

Place the file at `Cache/neb-datasets.bin` (or pass `--dataset <path>`).

### Key CLI Flags (`neb-combined-miner`)

- `--dataset <path>`: Path to `neb-datasets.bin` (default `Cache/neb-datasets.bin`)
- `--pool <host:port>`: NEB TLS endpoint (`tls://fast-hk1.innovlab.cc:4370`, repeatable for failover)
- `--wallet <addr.worker>`: NEB payout address and worker name
- `--gpu <id>`: NVIDIA GPU device index (`0`, `1`, ...)
- `--strategy <name>`: Solver strategy (`auto`, `cross43`, `lut23`, `hybrid43`, `hybrid33`, `hybrid42`, `cross_l`, `lut11`, ...)
- `--pause-mode <api|worker|nopause>`: How companion Pearl miner is paused (`api` uses `--pearl-api-port` + `--pearl-api-key`)
- `--smart-dual-file <path>`: JSON market snapshot written by `smart_dual_win.ps1` for `(M0, M1, diff_G)` switching
- `--asert-max-diff <G>` / `--asert-dip-pct <pct>`: Optional ASERT difficulty filter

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

### Tổng Quan (`v4.6.0-p17-all`)

`PQminer` là bộ phần mềm đào mã nguồn mở **0% phí dev** dành cho **Neural Engine Byte (NEB v1.1.0 sau hard fork block 30420)** và chuyển đổi lợi nhuận thông minh với **Pearl (PRL)**:

- **Tối ưu mới ở `v4.6.0-p17-all` (Phase 17A Slot-1-First Overlap & Phase 17B `cross43`):**
  - **`lut23` kiểm tra Slot 1 trước + gối đầu tải DRAM `d_triple1` (Phase 17A):** Đảo `ChaCha8<1>` + kiểm tra `k1 > 3` / `c2 >= R1` lên trước `ChaCha8<0>` trong `c_lut23_eval_slot`, và tải trước `dig1` gối lên `ChaCha8<0>` (`s_b0` SMEM), cắt toàn bộ phép `ChaCha8<0>` + tải `d_pair0` thừa (`+0.40%` `hNorm` `lut23`, `+1.26%` `hybrid43`, `+1.02%` `hybrid33`, **0 spill mới**).
  - **Chiến lược mới `cross43` (`COMB_CROSS_43`, Phase 17B):** Gom cả nhánh `(k0 <= 4 && k1 <= 3_covered)` lẫn `(k0 <= 2 && (k1 == 3_uncovered || k1 == 4))` dùng lại hàng đợi `SWAP_SLOTS` (`eval1_q3`, `eval1_q4`), giữ **0 tràn thanh ghi (`64 regs / 0 B spill`)** trên cả 4 kiến trúc `sm_75 / sm_86 / sm_89 / sm_120`.
  - **Watchdog Windows ẩn 100% từ Phase 16:** [smart_dual_win.ps1](scripts/smart_dual_win.ps1) tạo `smart_dual_hidden.vbs` chạy qua `wscript.exe //B //NoLogo` và khởi chạy `peakminer.exe` với `CreateNoWindow = true` — **0 cửa sổ đen hiện ra màn hình** (`MainWindowHandle = 0`).
- **Các tính năng nền tảng từ `v4.5.0`:**
  - Đường băm Stage-2/drain cân bằng 50/50 `IADD3:IMAD` (`c_b3_header_key_s1` + `c_b3_combined_le_fast_s1`), `lut23` SMEM `wq_k`, đếm `(M0, M1)` trên CPU (`comb_count_active_cpu`) để tự chuyển PRL ↔ NEB theo giá live (`--smart-dual-file`, hysteresis `enter=1.05` / `exit=1.00`), chống ngập hàng đợi share `sub_q` (`R = 0`).

### Hướng Dẫn Chạy Nhanh Trên Windows (Smart Dual PRL ↔ NEB Ẩn Hoàn Toàn)

1. Tải bản `PQminer-Release-v4.6.0-p17-all-Win64.zip` tại [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), hoặc chạy lệnh cập nhật tự động:
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Đặt file dataset `Cache\neb-datasets.bin` (SHA256: `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`) và `miners\peakminer.exe` vào cùng thư mục.
3. Cài đặt & chạy Watchdog Smart Dual ẩn (không cần quyền Admin, không hiện cửa sổ Terminal):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<VI_PEARL_CUA_BAN>.rig01" `
     -NebWallet "<VI_NEB_CUA_BAN>.rig01"
   ```
   - Xem log: `smart_dual_watchdog.log`, `neb_smart_live.log`, `peak_live.log`, `smart_dual_market.json`.
   - Gỡ watchdog khi cần dừng:
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -UninstallWatchdog
     ```

### Hướng Dẫn Trên Linux & HiveOS

- **Linux (cập nhật tự động):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh | bash -s -- --apply --restart
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, bản `4.6.0`):**
  - URL cài đặt Custom Miner:
    ```text
    https://github.com/nhatanh6900/PQminer/releases/download/v4.6.0-p17-all/PQminer-Release-v4.6.0-p17-all-HiveOS.tar.gz
    ```
  - Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`
  - Đặt `neb-datasets.bin` tại `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Hiệu Năng Đo Thực Tế (`v4.6.0-p17-all`)

| Card GPU | Kiến trúc | Bench chuẩn (`M0=5352, M1=1346`) | Live Mainnet | Ghi chú |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid33` **236.09 MH/s** / `hybrid42` **233.41 MH/s** / `hybrid43` **233.32 MH/s** / `cross43(all)` **231.76 MH/s** (`cross43` **222.94**) / `lut23` **141.58 MH/s** | `cross43` (`h=31118 M0=3956 M1=882`): **351.62 MH/s** (`A=19 R=0`) + Win64 Smart Dual ẩn 100% (`98% @ 3105 MHz`) | **0** spill mới trên `sm_75/86/89/120`, `TEST_REF_RC=0` & `R900_TEST_REF_RC=0` |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **75.80 MH/s** / `hybrid43` **72.07 MH/s** (`all=72.68`) / `cross43(all)` **71.73 MH/s** / `hybrid42` **69.50 MH/s** / `lut23` **57.78 MH/s** / `lut11` **7.04 GH/s** | `auto/lut23` (`h=31140..31141 M0=3843 M1=922..933`): **69.39–207.88 MH/s** (`5678 / 8192 MiB`, `A=10 R=0`) | Đạt 100% bit-exact parity (`TEST_REF_RC=0`) |

### Tự Biên Dịch Từ Mã Nguồn

- **Linux / HiveOS** (cần `build-essential`, `libssl-dev`, CUDA Toolkit 12.x):
  ```bash
  chmod +x build_linux.sh && ./build_linux.sh
  ```
- **Windows 10 / 11 x64** (mở **x64 Native Tools Command Prompt for VS 2022**, đã cài CUDA 12.x):
  ```bat
  build_win.bat
  ```
  File xuất ra: `build\neb-combined-miner.exe` và `build\neb-tess-miner.exe` (chỉ phụ thuộc DLL hệ thống `WS2_32.dll`, `Secur32.dll`, `KERNEL32.dll`).
