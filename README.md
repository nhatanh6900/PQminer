# PQminer — Open-Source NEB v1.1.0 CUDA Miner & Pearl Smart Dual (`v4.7.0-p18-all`)

> **Latest Release / Phiên bản mới nhất:** `v4.7.0-p18-all` (Security/Updater Hardening + Phase 18A Stage-1 SASS/ILP Speedup)
> **License / Giấy phép:** MIT (100% open source C++17 / CUDA / Python / PowerShell, **0% dev fee** in `neb-combined-miner` & `pqminer-v3-hop`, no telemetry)
> **Supported GPUs / GPU hỗ trợ:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50)
> **Releases:** [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases) | **Manifest:** [`release/latest.json`](release/latest.json) *(64-hex `code_commit` — this repository uses native Git SHA-256 `objectformat=sha256`)*

[English](#english) | [Tiếng Việt](#tiếng-việt)

---

<a id="english"></a>

## English

### Why PQminer? (Core Differentiators)

1. **100% Open-Source CUDA NEB v1.1.0 Engine (`0%` dev fee):** Inspectable CUDA/PTX implementation for RTX 20/30/40/50 (`sm_75`, `sm_86`, `sm_89`, `sm_120`) alongside a built-in CPU bit-exact verification harness (`test-combined-ref`).
2. **Automated PRL <-> NEB Smart Dual Switcher:** Continuously prices Pearl (`PRL`, accounting for `1%` HeroMiners pool fee + `2%` PeakMiner dev fee, or `0%` with `pqminer-v3-hop`) vs NEB v1.1.0 using live network difficulty, exact per-block `(M0, M1)` CPU-counted lookup rates, enter/exit hysteresis (`1.05 / 1.00`), and fail-closed stale-price protection. Note: default InnovLab PPS uses `3%` fee; 1% PPLNS pools (HeroMiners / 2Miners / InnovLab `x`) can also be configured via `-NebFee` / `--neb-fee`.
3. **Hardened Windows & Linux Tooling (`v4.7.0-p18-all`):**
   - **Zero hardcoded wallets & fail-closed config:** Scripts contain no embedded wallets and refuse to start if payout addresses are missing, placeholder-like, or if config JSON is corrupt.
   - **Verified Atomic Auto-Updater with Rollback:** Both `auto_update.ps1` and `auto_update.sh` enforce 64-hex SHA-256 verification (including `SHA256SUMS.txt` fetch on GitHub API fallback — zero-hash bypasses are rejected), stage-verify executables (`--version`, `--self-test`, `unittest`) BEFORE overwriting live files, stop locked binaries on Windows, and roll back automatically on error.
   - **Clean Watchdog Lifecycle & Multi-GPU Isolation:** `-UninstallWatchdog` stops matching watchdog + miner processes; `-InstallWatchdog` preserves existing config wallets when flags are omitted; separate per-GPU mutexes (`Global\PQminerSmartDualWin_GPU<id>`), API ports, logs, and market files support multi-GPU Windows rigs.
   - **Phase 18A Stage-1 Optimization:** Converted `s_b0` via `__cvta_generic_to_shared` + `mul.hi.u32` + `ld.shared.u8` and replaced sequential byte accumulation with a 3-ary `IADD3` reduction tree in `c_chacha8_count_s1_zerooff` (-22 loop instructions on `sm_120`, `0` new register spills across `sm_75/86/89/120`, **+2.47% ± 1.03%** 3-run `lut23` speedup).

### Quick Start — Windows x64 Smart Dual (Silent Watchdog, Zero Popups)

1. Verify & update binaries into your install directory (does NOT auto-start without wallets):
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Place `Cache\neb-datasets.bin` (see [Dataset Download](#dataset-download-neb-datasetsbin)) and your companion `miners\peakminer.exe` in the same folder.
3. Install & start the silent watchdog with your own explicit wallets (`MainWindowHandle = 0`, no Admin required):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<YOUR_PRL_WALLET>.rig01" `
     -NebWallet "<YOUR_NEB_WALLET>.rig01"
   ```
   Always verify both addresses inside `smart_dual_config.json` and on your pool dashboards. Add `-GpuId 1` (and explicit `-ApiPort` if needed) for additional GPUs.
   To stop the watchdog & miners and remove all startup hooks:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Quick Start — Linux & HiveOS

- **Linux Update (does not auto-launch until wallets are configured via `PQMINER_PEARL_WALLET` / `PQMINER_NEB_WALLET` or `profit_guard_config.json`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh -o auto_update.sh
  chmod +x auto_update.sh && ./auto_update.sh --apply
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, version `4.7.0`):**
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.7.0-p18-all/PQminer-Release-v4.7.0-p18-all-HiveOS.tar.gz
  ```
  Pool URL: `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`. Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin`.

### Verified Benchmarks & Telemetry (`v4.7.0-p18-all`)

- **Methodology notes:**
  - Offline `--bench` figures use fixed reference sizes `(M0=5352, M1=1346)`. Different live blocks shift strategy ranking (`lut23` / `hybrid33` / `hybrid43` / `cross43`).
  - Live pool lines below are **short 25s–35s stratum smoke tests** proving share validity (`R=0`), not multi-hour pool-credited A/B comparisons.
  - RTX 5070 Ti 3-run bracketed ablation (mean ± stdev vs `v4.6.0-p17-all`): `lut23` **+2.47% ± 1.03%** (`164.51 MH/s @ ~286 W` avg = `0.575 MH/W`, peak `169.35 MH/s @ 280.5 W`), `hybrid33` **+0.55% ± 0.49%** (`264.76 MH/s`), `hybrid43` `+0.06% ± 0.17%` (`272.31 MH/s`).

| GPU | Arch | `--bench` Snapshot (`M0=5352, M1=1346`) | Power / Efficiency | Live Smoke Test (25–35s, `R=0`) | Parity & Spills |
| --- | --- | --- | --- | --- | --- |
| **RTX 5070 Ti** (`3105–3135 MHz`) | `sm_120` | `hybrid43` **257.19 MH/s** / `hybrid33` **252.68 MH/s** / `hybrid42` **248.04 MH/s** / `cross43` **243.99 MH/s** / `lut23` **155.01–169.35 MH/s** | ~280–288 W bench (**0.89–0.92 MH/W** hybrid, **0.58–0.60 MH/W** lut23) | `auto/hybrid43` (`h=31193 M0=5593 M1=932`, 25s): **268.64 MH/s** (`A=16 R=0`) | `TEST_REF_RC=0`, `R900_TEST_REF_RC=0`, `0` new spills (`sm_75/86/89/120`) |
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

### Điểm Khác Biệt Cốt Lõi Của PQminer

1. **Mã nguồn mở 100% (`0%` dev fee ở `neb-combined-miner` & `pqminer-v3-hop`):** Hỗ trợ đầy đủ NVIDIA RTX 20/30/40/50 (`sm_75`, `sm_86`, `sm_89`, `sm_120`) kèm bộ kiểm thử đối chiếu CPU bit-exact (`test-combined-ref`).
2. **Tự động chuyển đổi PRL <-> NEB v1.1.0 thông minh:** Tự đếm `(M0, M1)` trên CPU không tốn GPU, tính đúng phí PeakMiner **2%** (`1%` phí pool HeroMiners) hoặc `pqminer-v3-hop` **0%**, áp dụng ngưỡng hysteresis vào/ra (`1.05 / 1.00`) và khóa an toàn khi giá NEB quá hạn. Lưu ý: mặc định InnovLab PPS thu phí `3%`; người dùng có thể chọn pool PPLNS `1%` (HeroMiners / 2Miners / password `x`) và chỉnh `--neb-fee 0.01`.
3. **Bản `v4.7.0-p18-all` vá triệt để các lỗi bảo mật & vận hành script:**
   - **Xóa sạch 100% ví cá nhân & đường dẫn cục bộ:** Script fail-closed ngay lập tức nếu thiếu ví, còn placeholder hoặc file cấu hình JSON bị hỏng (không tự quay về ví mặc định).
   - **Auto-update có kiểm tra SHA-256 bắt buộc & rollback:** Cả `auto_update.ps1` và `auto_update.sh` đều tải `SHA256SUMS.txt` khi fallback qua GitHub API, từ chối cập nhật nếu thiếu SHA-256, chạy kiểm thử binary mới TRƯỚC khi ghi đè, tự dừng `.exe` đang chạy ở thư mục cài (trên Windows), và hoàn tác toàn bộ file cũ nếu có lỗi.
   - **Watchdog gọn & đa GPU:** `-UninstallWatchdog` dừng luôn watchdog + miner đang chạy; `-InstallWatchdog` giữ nguyên cấu hình cũ nếu không truyền lại tham số; tách riêng Mutex (`Global\PQminerSmartDualWin_GPU<id>`), cổng API và log theo từng GPU.
   - **Tối ưu kernel Stage-1 Phase 18A:** Dùng `__cvta_generic_to_shared(s_b0)` + `mul.hi.u32` + `ld.shared.u8` và cây cộng 3 ngôi `IADD3` (`-22` lệnh SASS vòng lặp nóng, `0` spill mới trên `sm_75/86/89/120`, `lut23` tăng **+2.47% ± 1.03%** qua 3 vòng đo).

### Hướng Dẫn Chạy Nhanh Trên Windows (Ẩn Hoàn Toàn, Không Hiện Cửa Sổ)

1. Cập nhật binary về thư mục hiện tại (không tự chạy khi chưa cấu hình ví):
   ```powershell
   irm https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.ps1 -OutFile auto_update.ps1
   powershell -ExecutionPolicy Bypass -File .\auto_update.ps1 -Apply
   ```
2. Đặt `Cache\neb-datasets.bin` (SHA-256: `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`) và `miners\peakminer.exe` vào cùng thư mục.
3. Cài đặt & chạy Watchdog Smart Dual với ví của bạn (không cần quyền Admin):
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -InstallWatchdog `
     -PearlWallet "<VI_PEARL_CUA_BAN>.rig01" `
     -NebWallet "<VI_NEB_CUA_BAN>.rig01"
   ```
   Kiểm tra lại hai ví trong `smart_dual_config.json` và trên dashboard pool. Khi cần dừng hoàn toàn cả watchdog lẫn miner:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smart_dual_win.ps1 -UninstallWatchdog
   ```

### Hướng Dẫn Trên Linux & HiveOS

- **Linux (tải & xác thực bản mới, không tự chạy khi chưa cấu hình `PQMINER_PEARL_WALLET`/`PQMINER_NEB_WALLET` hoặc `profit_guard_config.json`):**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/nhatanh6900/PQminer/main/scripts/auto_update.sh -o auto_update.sh
  chmod +x auto_update.sh && ./auto_update.sh --apply
  ```
- **HiveOS Custom Miner (`neb_tess_dual_v3`, bản `4.7.0`):**
  ```text
  https://github.com/nhatanh6900/PQminer/releases/download/v4.7.0-p18-all/PQminer-Release-v4.7.0-p18-all-HiveOS.tar.gz
  ```

### Hiệu Năng Đo Thực Tế (`v4.7.0-p18-all`)

- **Ghi chú phương pháp đo:** Số `--bench` chạy trên kích thước chuẩn `(M0=5352, M1=1346)`. Các bài live bên dưới là **smoke test ngắn 25–35 giây** để xác nhận share hợp lệ (`R=0`), không phải A/B dài giờ so sản lượng NEB trên pool. *(Repo sử dụng chuẩn Git SHA-256 `objectformat=sha256` nên `code_commit` có 64 ký tự hex).*
- Ablation 3 vòng trên RTX 5070 Ti (`mean ± stdev` so với `v4.6.0-p17-all`): `lut23` **+2.47% ± 1.03%** (`164.51 MH/s @ ~286 W`, đỉnh `169.35 MH/s @ 280.5 W`), `hybrid33` **+0.55% ± 0.49%** (`264.76 MH/s`).

| Card GPU | Kiến trúc | Bench chuẩn (`M0=5352, M1=1346`) | Công suất & MH/W | Live Smoke Test (25–35s, `R=0`) | Parity & Spill |
| --- | --- | --- | --- | --- | --- |
| **RTX 5070 Ti** | `sm_120` | `hybrid43` **257.19** / `hybrid33` **252.68** / `hybrid42` **248.04** / `cross43` **243.99** / `lut23` **155.01–169.35 MH/s** | ~280–288 W (**0.89–0.92 MH/W** hybrid, **0.58–0.60 MH/W** lut23) | `auto/hybrid43` (`h=31193 M0=5593 M1=932`, 25s): **268.64 MH/s** (`A=16 R=0`) | `TEST_REF_RC=0`, `R900_TEST_REF_RC=0`, `0` spill mới (`sm_75/86/89/120`) |
| **RTX 2080 8 GB** (Clore) | `sm_75` | `hybrid33` **76.24** / `hybrid43(all)` **73.36** (`72.84`) / `cross43(all)` **71.79** / `hybrid42` **69.48** / `lut23` **57.89 MH/s** | `223.37 W` live (**0.341 MH/W** đỉnh `hybrid33`, **0.305 MH/W** live) | `auto/hybrid42` (`h=31198 M0=5593 M1=935`, 35s): **68.23 MH/s** (`A=20 R=0`, `1472/8192 MiB`) | `TEST_REF_RC=0` |
