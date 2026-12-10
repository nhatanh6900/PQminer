# PQminer — NEB v1.1.0 & Pearl Dual Miner (`v4.5.0-p16-all`)

> **Latest Release / Phiên bản mới nhất:** `v4.5.0-p16-all` (Phase 16A Dual-Pipe Speedup & Silent Windows Watchdog)
> **License / Giấy phép:** MIT (100% open source C++17 / CUDA, **0% dev fee**, no telemetry)
> **Supported GPUs / GPU hỗ trợ:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50)
> **Releases:** [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases) | **Manifest:** [`release/latest.json`](release/latest.json)

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

<a id="english"></a>

## English

### Overview

`PQminer` provides an open-source, 0% dev-fee suite for mining **Neural Engine Byte (NEB v1.1.0 Combined Kepler+TESS)** and maximizing rig profit alongside **Pearl (PRL)**:

- **Phase 16A (`v4.5.0-p16-all` — Zero-Spill Stage-2 & Drain 50/50 Dual-Pipe Speedup):**
  - Switched Stage-2 verification kernels and Stage-1 drain paths (`c_stage1_eval_cand`, `k_stage2_lut_eval`, `k_stage2_ie3_m0_thread`, `k_stage2_pair_single_k3_sm120`, `k_stage2_hybrid_k4_warp`, `k_stage2_ie2_k3_warp`, and `k_stage2_hybrid_p6_sm120` on `sm_120+`) to `c_b3_header_key_s1` + `c_b3_combined_le_fast_s1` for balanced `IADD3:IMAD` instruction issue.
  - Verified **0 new spills** across all 4 CUDA architectures (`sm_75`, `sm_86`, `sm_89`, `sm_120`) and **100% bit-exact CPU parity** (`TEST_REF_RC=0`).
  - Same-clock RTX 5070 Ti gains over `v4.4.0-p15-all`: `lut22` **+7.08%** raw (`91.72 -> 98.21 MH/s`, `+4.61%` clock-normalized), `hybrid33` **+6.18%** (`253.04 -> 268.67 MH/s`, `+3.73%` hNorm), `ie3_lut3` **+5.09%**, `lut23` **+4.84%** (`160.27 -> 168.02 MH/s`, `+2.42%` hNorm), `ie2_k3` **+4.27%–4.57%**, `hybrid42` **+3.14%**, `hybrid43` **+2.23%–2.74%**.
- **Phase 16 Silent Windows Smart Dual Watchdog (`scripts/smart_dual_win.ps1`):**
  - `-InstallWatchdog` now generates `smart_dual_hidden.vbs` and registers `wscript.exe //B //NoLogo` in both `HKCU\...\Run` and Task Scheduler (`PQminerSmartDualWin`), and launches `peakminer.exe` via `ProcessStartInfo` (`CreateNoWindow = true`).
  - Completely eliminates the Windows 11 Terminal console popup window (`MainWindowHandle = 0` for watchdog and both miners).
- **Phase 15 Highlights Retained:**
  - `lut23` 8 KB SMEM `wq_k` key caching + `no_key_mask` in `k_stage1_lut23_fused`, fast CPU `(M0, M1)` counter (`comb_count_active_cpu`) for instant zero-GPU dual switching (`--smart-dual-file`), and hardened `sub_q` stale-share prevention (`R = 0`).
  - Also includes `pqminer-v3-hop` (open-source 0% fee Pearl miner) and `neb-tess-miner` (legacy pre-30420 Slot-1 TESS miner).

### Quick Start — Native Windows Smart Dual (Zero Window Popups)

1. Download `PQminer-Release-v4.5.0-p16-all-Win64.zip` from [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), or auto-update an existing folder:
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
- **HiveOS Custom Miner (`neb_tess_dual_v3`, version `4.5.0`):**
  Set custom miner install URL to:
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.5.0-p16-all/PQminer-Release-v4.5.0-p16-all-HiveOS.tar.gz
  ```
  Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`. Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Verified Benchmarks (`v4.5.0-p16-all`, Post-Fork Combined Ticket)

| GPU | Arch | Benchmark (`M0=5352, M1=1346`) | Live Mainnet (`auto`) | Notes |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid43` **275.48–276.49 MH/s** / `hybrid33` **268.67 MH/s** / `hybrid42` **241.88 MH/s** / `lut23` **168.02 MH/s** / `lut22` **98.21 MH/s** / `lut11` **15.27 GH/s** scan | `hybrid43` (`h=31043 M0=7244 M1=993`, `A=14 R=0`) + Win64 Smart Dual silent (`MainWindowHandle=0`, GPU `98%`) | Zero new spills on `sm_75/86/89/120`, `TEST_REF_RC=0` |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **75.26 MH/s** / `hybrid43` **72.11 MH/s** (`all=72.75`) / `hybrid42` **69.55 MH/s** / `lut23` **57.81 MH/s** / `lut11` **7.04 GH/s** scan | `cross_l` (`h=31044 M0=7244 M1=993`, `1754 / 8192 MiB`, `A=19 R=0`) | Clore 8 GB `sm_75` parity `TEST_REF_RC=0` |

### Dataset Download (`neb-datasets.bin`)

- **Direct download:** https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin (`16,087,037` bytes)
- **SHA256:** `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`

Place the file at `Cache/neb-datasets.bin` (or pass `--dataset <path>`).

### Key CLI Flags (`neb-combined-miner`)

- `--dataset <path>`: Path to `neb-datasets.bin` (default `Cache/neb-datasets.bin`)
- `--pool <host:port>`: NEB TLS endpoint (`tls://fast-hk1.innovlab.cc:4370`, repeatable for failover)
- `--wallet <addr.worker>`: NEB payout address and worker name
- `--gpu <id>`: NVIDIA GPU device index (`0`, `1`, ...)
- `--strategy <name>`: Solver strategy (`auto`, `lut23`, `hybrid43`, `hybrid33`, `hybrid42`, `cross_l`, `lut11`, ...)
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

### Tổng Quan (`v4.5.0-p16-all`)

`PQminer` là bộ phần mềm đào mã nguồn mở **0% phí dev** dành cho **Neural Engine Byte (NEB v1.1.0 sau hard fork block 30420)** và chuyển đổi lợi nhuận thông minh với **Pearl (PRL)**:

- **Tối ưu mới ở `v4.5.0-p16-all` (Phase 16A Dual-Pipe & Watchdog Windows chạy ẩn 100%):**
  - **Cân bằng ống lệnh 50/50 `IADD3:IMAD` cho Stage-2 & drain (Phase 16A):** Chuyển các đường băm BLAKE3 trong `c_stage1_eval_cand` và toàn bộ kernel `k_stage2_*` (`k_stage2_hybrid_p6_sm120` guard `__CUDA_ARCH__ >= 1200`) sang `c_b3_header_key_s1` + `c_b3_combined_le_fast_s1`, giữ **0 tràn thanh ghi mới** trên cả 4 kiến trúc `sm_75 / sm_86 / sm_89 / sm_120`.
  - **Tốc độ tăng đo kiểm trực tiếp trên RTX 5070 Ti:** `lut22` **+7.08%** (`91.72 -> 98.21 MH/s`), `hybrid33` **+6.18%** (`253.04 -> 268.67 MH/s`), `ie3_lut3` **+5.09%**, `lut23` **+4.84%** (`160.27 -> 168.02 MH/s`), `ie2_k3` **+4.27%–4.57%**, `hybrid42` **+3.14%**, `hybrid43` **+2.23%–2.74%**, `lut11` **15.27 GH/s**.
  - **Sửa triệt để lỗi bật cửa sổ Terminal trên Windows 11:** [smart_dual_win.ps1](scripts/smart_dual_win.ps1) khi `-InstallWatchdog` sẽ tạo file `smart_dual_hidden.vbs` và chạy qua `wscript.exe //B //NoLogo`, đồng thời khởi chạy `peakminer.exe` với `CreateNoWindow = true` — **0 cửa sổ đen hiện ra màn hình** (`MainWindowHandle = 0`), log lưu tại `smart_dual_watchdog.log`.
- **Các tính năng nền tảng từ `v4.4.0`:**
  - `lut23` block nhẹ tối ưu Shared Memory `wq_k` + `no_key_mask`, đếm `(M0, M1)` siêu nhanh trên CPU (`comb_count_active_cpu`) để tự chuyển PRL ↔ NEB theo giá live (`--smart-dual-file`, hysteresis `enter=1.05` / `exit=1.00`), chống ngập hàng đợi share `sub_q` (`R = 0`).

### Hướng Dẫn Chạy Nhanh Trên Windows (Smart Dual PRL ↔ NEB Ẩn Hoàn Toàn)

1. Tải bản `PQminer-Release-v4.5.0-p16-all-Win64.zip` tại [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), hoặc chạy lệnh cập nhật tự động:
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
- **HiveOS Custom Miner (`neb_tess_dual_v3`, bản `4.5.0`):**
  - URL cài đặt Custom Miner:
    ```text
    https://github.com/nhatanh6900/PQminer/releases/download/v4.5.0-p16-all/PQminer-Release-v4.5.0-p16-all-HiveOS.tar.gz
    ```
  - Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`
  - Đặt `neb-datasets.bin` tại `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Hiệu Năng Đo Thực Tế (`v4.5.0-p16-all`)

| Card GPU | Kiến trúc | Bench chuẩn (`M0=5352, M1=1346`) | Live Mainnet (`auto`) | Ghi chú |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid43` **275.48–276.49 MH/s** / `hybrid33` **268.67 MH/s** / `hybrid42` **241.88 MH/s** / `lut23` **168.02 MH/s** / `lut22` **98.21 MH/s** / `lut11` **15.27 GH/s** | `hybrid43` (`h=31043 M0=7244 M1=993`, `A=14 R=0`) + Win64 Smart Dual ẩn 100% (`98%` GPU) | **0** spill mới trên `sm_75/86/89/120`, `TEST_REF_RC=0` |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **75.26 MH/s** / `hybrid43` **72.11 MH/s** (`all=72.75`) / `hybrid42` **69.55 MH/s** / `lut23` **57.81 MH/s** / `lut11` **7.04 GH/s** | `cross_l` (`h=31044 M0=7244 M1=993`, `1754 / 8192 MiB`, `A=19 R=0`) | Đạt 100% bit-exact parity (`TEST_REF_RC=0`) |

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
