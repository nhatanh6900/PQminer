# PQminer — NEB v1.1.0 & Pearl Dual Miner (`v4.4.0-p15-all`)

> **Latest Release / Phiên bản mới nhất:** `v4.4.0-p15-all` (Phase 15A + Phase 15B)
> **License / Giấy phép:** MIT (100% open source C++17 / CUDA, **0% dev fee**, no telemetry)
> **Supported GPUs / GPU hỗ trợ:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50)
> **Releases:** [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases) | **Manifest:** [`release/latest.json`](release/latest.json)

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

<a id="english"></a>

## English

### Overview

`PQminer` provides an open-source, 0% dev-fee suite for mining **Neural Engine Byte (NEB v1.1.0 Combined Kepler+TESS)** and maximizing rig profit alongside **Pearl (PRL)**:

- **`neb-combined-miner` (Post-Fork 30420 Main Binary):** Full CUDA Stage-1/Stage-2 solver (`lut23`, `hybrid43`, `hybrid33`, `hybrid42`, `cross_l`, `lut11`, etc.) with 100% bit-exact CPU reference verification before share submission, adaptive `auto` strategy selection, dual-endpoint TLS Stratum failover, and zero-GPU wait loops when yielding to Pearl.
- **Phase 15A (`lut23` Light-Block Turbo & Zero-GPU Estimator):**
  - Eliminated redundant BLAKE3 recomputation and `d_bits0` DRAM reads in `k_stage1_lut23_fused` (`sm_120`/`sm_89`/`sm_86`) via 8 KB shared-memory `wq_k` caching and `no_key_mask` bitmask optimization (`<= 64` registers, `0 B` spill/stack across `sm_75/86/89/120`).
  - Added fast CPU forward-only active-sample counter (`comb_count_active_cpu`) and exact `(M0, M1)` effective hashrate estimator (`comb_estimate_eff_mhs_from_M`).
- **Phase 15B (Native Windows Smart Dual PRL ↔ NEB + Task Scheduler Watchdog):**
  - `scripts/smart_dual_win.ps1` runs natively on Windows (outside WSL, immune to WSL Restart Manager resets) via Windows Task Scheduler (`PQminerSmartDualWin`, 5-minute watchdog + logon startup).
  - Keeps NEB Stratum active at ~0% GPU while GPU 0 mines PRL (`PeakMiner` with `--api-control pause`), evaluates live `(M0, M1, net_diff_G)` vs live Pearl/NEB market prices (`--smart-dual-file`), and switches seamlessly between `MINE NEB` (`POST /control/pause`) and `HOLD PEARL` (`POST /control/resume`) with hysteresis (`enter=1.05`, `exit=1.00`).
  - Hardened share submission queue (`sub_q` cap + `job_gen`/`expiry` guards) against low-vardiff burst rejections.
- **Additional Binaries Included in Releases:**
  - `pqminer-v3-hop`: Open-source Pearl miner (`0%` dev fee).
  - `neb-tess-miner`: Legacy pre-30420 Slot-1 TESS miner (`v3.x`).

### Quick Start — Native Windows Smart Dual (Recommended for Win10/11)

1. Download `PQminer-Release-v4.4.0-p15-all-Win64.zip` from [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), or auto-update an existing folder:
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Place `Cache\neb-datasets.bin` (see [Dataset Download](#dataset-download-neb-datasetsbin)) and your companion `miners\peakminer.exe` in the folder.
3. Install & start the native Windows Smart Dual watchdog:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<YOUR_PRL_WALLET>.rig01" `
     -NebWallet "<YOUR_NEB_WALLET>.rig01"
   ```
   To stop and remove the Scheduled Task watchdog later:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Quick Start — Linux & HiveOS Auto-Update

- **Linux (`neb-combined-miner` + `profit_guard_v110.py`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh | bash -s -- --apply --restart
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, version `4.4.0`):**
  Set custom miner install URL to:
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.4.0-p15-all/PQminer-Release-v4.4.0-p15-all-HiveOS.tar.gz
  ```
  Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`. Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Verified Benchmarks (`v4.4.0-p15-all`, Post-Fork Combined Ticket)

| GPU | Arch | Benchmark (`M0=5352, M1=1346`) | Live Mainnet (`auto`) | Notes |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid43` **269.02 MH/s** / `hybrid33` **254.15 MH/s** / `lut23` **161.76 MH/s** (`13.74 GH/s` scan) / `lut11` **14.43 GH/s** scan | `lut23` **473.4–478.3 MH/s** (`12.69 GH/s` scan, `h=30977 M0=4704 M1=933`) | Win64 Smart Dual (`A=47 R=0` & PRL `187.4 TH/s` resume) + WSL2 verified |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **74.94 MH/s** / `hybrid43` **71.90 MH/s** / `lut23` **57.71 MH/s** / `lut11` **7.04 GH/s** scan | `lut23` **202.94 MH/s** (`5.10 GH/s` scan, `h=30996 M0=4631 M1=991`, `6404 / 8192 MiB`, `A=10 R=0`) | Clore 8 GB `sm_75` parity `TEST_REF_RC=0` |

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

### Tổng Quan (`v4.4.0-p15-all`)

`PQminer` là bộ phần mềm đào mã nguồn mở **0% phí dev** dành cho **Neural Engine Byte (NEB v1.1.0 sau hard fork block 30420)** và chuyển đổi lợi nhuận thông minh với **Pearl (PRL)**:

- **`neb-combined-miner` (Bản chính sau fork 30420):** Tối ưu sâu cho bài toán Combined Kepler + TESS (`lut23`, `hybrid43`, `hybrid33`, `lut11`, ...), tự chọn chiến lược (`--strategy auto`), đối chiếu CPU bit-exact 100% trước khi gửi share, kết nối TLS đồng thời nhiều pool (`fast-hk1.innovlab.cc`, `hk.innovlab.cc`, `sg.neb.herominers.com`, ...).
- **Cải tiến nổi bật ở `v4.4.0-p15-all` (Phase 15A & Phase 15B):**
  - **Tăng tốc `lut23` block nhẹ (Phase 15A):** Giảm đọc DRAM lặp và gom từ `wq_k` vào Shared Memory 8 KB + tối ưu bitmask `no_key_mask` trong `k_stage1_lut23_fused`, giữ nguyên `<= 64` thanh ghi và `0 B` spill/stack trên cả 4 kiến trúc `sm_75 / sm_86 / sm_89 / sm_120`. Bổ sung hàm đếm nhanh `M0, M1` trên CPU (`comb_count_active_cpu`) không tốn GPU để ước lượng trước hashrate thật.
  - **Smart Dual PRL ↔ NEB chạy thẳng trên Windows (Phase 15B):** [smart_dual_win.ps1](scripts/smart_dual_win.ps1) chạy qua **Windows Task Scheduler** (`PQminerSmartDualWin`, chu kỳ watchdog 5 phút + tự khởi động khi đăng nhập), độc lập hoàn toàn với WSL (không còn bị Windows Restart Manager tắt ngang WSL làm đứng máy).
  - **Cơ chế chuyển mượt 0% lag GPU:** `PeakMiner` chạy PRL toàn thời gian với `--api-control pause`; `neb-combined-miner` giữ Stratum NEB ở mức ~0% GPU, đếm `(M0, M1)` trên CPU mỗi lần đổi model và so sánh doanh thu `NEB(M0, M1, diff)` với `PRL` mỗi 10–60 giây. Khi NEB vượt PRL ≥ 5% (`enter=1.05`) mới gọi API `POST /control/pause` để đào NEB; khi hết block nhẹ hoặc PRL thắng (`exit=1.00`) lập tức gọi `/control/resume` trả GPU về đào Pearl.
  - **Chống ngập hàng đợi share khi pool hạ vardiff (`sub_q`):** Tự động loại bỏ ngay share hết hạn/cũ theo `job_gen` & `expiry` và giới hạn hàng đợi `<= 64`, tránh lỗi `error 21: job not found or past its expiry`.

### Hướng Dẫn Chạy Nhanh Trên Windows (Smart Dual PRL ↔ NEB)

1. Tải bản `PQminer-Release-v4.4.0-p15-all-Win64.zip` tại [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases), hoặc chạy lệnh cập nhật tự động:
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Đặt file dataset `Cache\neb-datasets.bin` (SHA256: `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`) và `miners\peakminer.exe` vào cùng thư mục.
3. Cài đặt & chạy Watchdog Smart Dual (không cần quyền Admin):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<VI_PEARL_CUA_BAN>.rig01" `
     -NebWallet "<VI_NEB_CUA_BAN>.rig01"
   ```
   - Log theo dõi: `smart_dual_watchdog.log`, `neb_smart_live.log`, `peak_live.log`, và file trạng thái thị trường `smart_dual_market.json`.
   - Khi muốn gỡ watchdog hoàn toàn:
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File .\smart_dual_win.ps1 -UninstallWatchdog
     ```

### Hướng Dẫn Trên Linux & HiveOS

- **Linux (cập nhật tự động):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh | bash -s -- --apply --restart
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, bản `4.4.0`):**
  - URL cài đặt Custom Miner:
    ```text
    https://github.com/nhatanh6900/PQminer/releases/download/v4.4.0-p15-all/PQminer-Release-v4.4.0-p15-all-HiveOS.tar.gz
    ```
  - Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`
  - Đặt `neb-datasets.bin` tại `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Hiệu Năng Đo Thực Tế (`v4.4.0-p15-all`)

| Card GPU | Kiến trúc | Bench chuẩn (`M0=5352, M1=1346`) | Live Mainnet (`auto`) | Ghi chú |
| --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid43` **269.02 MH/s** / `hybrid33` **254.15 MH/s** / `lut23` **161.76 MH/s** (quét thô `13.74 GH/s`) / `lut11` **14.43 GH/s** | `lut23` **473.4–478.3 MH/s** (block nhẹ `M0=4704, M1=933`) | Đã test chuyển PRL (`187.4 TH/s`) ↔ NEB (`A=47 R=0`) trên Win64 |
| **RTX 2080 8 GB** | `sm_75` | `hybrid33` **74.94 MH/s** / `hybrid43` **71.90 MH/s** / `lut23` **57.71 MH/s** | `lut23` **202.94 MH/s** (`h=30996 M0=4631 M1=991`, `6404 / 8192 MiB`, `A=10 R=0`) | Đạt 100% bit-exact parity (`TEST_REF_RC=0`) |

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
