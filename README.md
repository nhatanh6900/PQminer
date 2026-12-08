# NEB + Pearl Dual Miner v3 (Open Source, 0% Dev Fee)

> **License:** MIT (100% open source C++17 / CUDA)
> **Dev Fee:** **0%** — pure open-source build with no telemetry, no binary seal, and no background fee session.
> **Supported GPUs:** NVIDIA Consumer GPUs (`sm_75` RTX 20, `sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50).
> **Prebuilt Releases:** Earlier prebuilt release archives are available under [GitHub Releases](https://github.com/nhatanh6900/PQminer/releases); the `main` branch contains the clean, self-buildable 0% dev-fee source tree.

## Overview

`neb-tess-miner` pairs a GPU-Direct sub-20 ms NEB TESS (Slot 1) solver with zero-stall pause/resume orchestration (`SIGSTOP`/`SIGCONT` on Linux/HiveOS; `NtSuspendProcess`/`NtResumeProcess` on Windows) for any companion Pearl (`PRL`) miner via `--pearl-cmd`:

- **Simultaneous Multi-Endpoint TLS Stratum (`first-packet-wins`):** Connects over TLS (`TCP_NODELAY`, OpenSSL on Linux / Schannel on Windows) to multiple InnovLab endpoints concurrently (`neb-pool/1` JSON-object Stratum) and switches GPUs to TESS Slot 1 blocks immediately.
- **Zero-Stall Dual Orchestration:** Keeps your Pearl companion mining continuously during Kepler Slot 0 blocks, pauses the child process during NEB TESS Slot 1 bursts, drains & syncs GPU execution, and resumes Pearl immediately when Slot 0 returns.
- **Exact Bit-for-Bit Verification:** Every candidate share is verified on CPU against the reference `src/pow/ref/nebhash2.c` implementation before `mining.submit`.

---

## Requirements

- **OS:**
  - **Linux / HiveOS:** Linux x64, GCC/G++ (`C++17`), OpenSSL development headers (`libssl-dev`), CUDA Toolkit 12.x (`nvcc`)
  - **Windows 10 / 11 x64:** Visual Studio 2022 (`cl.exe` x64), CUDA Toolkit 12.x (`nvcc.exe`, WDDM driver)
- **Dataset (`Cache/neb-datasets.bin`):** Required at runtime (not stored in git).

### Dataset Download (`neb-datasets.bin`)

Download the pinned dataset from the official Neural Engine Byte (NEB) release:

- **Direct download:** https://github.com/SilasEigen/neb/releases/download/v1.1.0/neb-datasets.bin (`16,087,037` bytes)
- **Releases page:** https://github.com/SilasEigen/neb/releases
- **SHA256:** `57E22A4B8AACECB2EBAE62F76307DDCCB04198ED5C4BA15C1DEE90CA7A7C2174`

Place the file at `Cache/neb-datasets.bin` (or pass `--dataset <path>`). Verify on Windows PowerShell or Linux:

```powershell
Get-FileHash .\Cache\neb-datasets.bin -Algorithm SHA256
```

```bash
sha256sum Cache/neb-datasets.bin
```

---

## Build from Source

### Linux (Ubuntu / Debian / HiveOS)

Install prerequisites (`build-essential`, `libssl-dev`, CUDA Toolkit 12.x), then build:

```bash
chmod +x build_linux.sh
./build_linux.sh
# Or via Make:
make
```

Output binary: `build/neb-tess-miner`.

To compile for a single architecture (faster build), override `ARCH_FLAGS`:

```bash
ARCH_FLAGS="-gencode arch=compute_89,code=sm_89" ./build_linux.sh
```

### Windows 10 / 11 (x64)

Open **x64 Native Tools Command Prompt for VS 2022** with CUDA 12.x installed (`CUDA_PATH` set or installed in default `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*`):

```bat
build_win.bat
```

Output binary: `build\neb-tess-miner.exe`.

---

## Pool Compatibility

Both **HeroMiners NEB** (Stratum v1, 1% fee, 1 NEB min payout) and **InnovLab** (`neb-pool/1`, 1% PPLNS / 3% PPS, 2 NEB min payout) are auto-detected over TLS:

- **HeroMiners NEB (`--pool`, 1% fee):**
  - `sg.neb.herominers.com:1120`
  - `hk.neb.herominers.com:1120`
  - `jp.neb.herominers.com:1120`
  - `de.neb.herominers.com:1120`
  - `us.neb.herominers.com:1120`
- **InnovLab NEB (`--pool`):**
  - `fast-hk1.innovlab.cc:4370`
  - `hk.innovlab.cc:4370`
  - `neb.innovlab.cc:4370`
- **Pearl Companion (`--pearl-cmd`):** Runs any external Pearl miner (`PeakMiner`, `pqminer`, etc.) and works with any Pearl pool (HeroMiners, Kryptex, etc.).

---

## Usage

### Single GPU

```bash
./build/neb-tess-miner \
  --dataset Cache/neb-datasets.bin \
  --pool fast-hk1.innovlab.cc:4370 \
  --pool hk.innovlab.cc:4370 \
  --pool neb.innovlab.cc:4370 \
  --wallet <YOUR_NEB_WALLET>.rig01 \
  --password x \
  --gpu 0 \
  --mode fused \
  --pearl-cmd "./miners/peakminer -c pearl -o stratum+ssl://sg.pearl.herominers.com:1120 -u <YOUR_PRL_WALLET>.rig01 -i 15 --no-color --no-tips -a 12001"
```

Helper launcher scripts are provided in [`scripts/start-dual-v3.sh`](scripts/start-dual-v3.sh) and [`scripts/start-dual-v3.bat`](scripts/start-dual-v3.bat).

### Multi-GPU Rigs (1:1 Paired Processes)

Because each `neb-tess-miner` process drives one GPU and suspends/resumes its child Pearl process during NEB Slot 1 bursts, run **one `neb-tess-miner` instance per GPU** paired with **one single-GPU Pearl process** on a distinct `--api-port`:

- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so `--gpu 0`, `1`, `2`, ... maps identically between `neb-tess-miner` and your Pearl companion.
- Give each GPU a distinct Pearl API port (`12001`, `12002`, ...) and NEB worker suffix (`.gpu0`, `.gpu1`, ...).
- Keeping per-GPU pairs isolated ensures that a Slot 1 burst on one card never pauses Pearl mining on the other GPUs.

### Common Flags

- `--dataset <path>`: Path to `neb-datasets.bin` (default `Cache/neb-datasets.bin`)
- `--pool <host:port>`: NEB TLS `neb-pool/1` endpoint (repeat for multi-endpoint failover)
- `--wallet <addr.worker>`: NEB payout address and worker name
- `--password <pass>`: Pool password (default `x`)
- `--gpu <id>`: NVIDIA GPU device index (default `0`)
- `--mode <fused|decoupled>`: Solver kernel mode (default `fused`)
- `--threads <n>`: CPU threads used for `--bench` parity check (default `32`)
- `--batch <nonces>`: Batch size per async launch (default `67108864`)
- `--pearl-cmd <cmd>`: Child Pearl miner command managed during Slot 0 / Slot 1 transitions
- `--pearl-api-port <port>`: Optional local loopback HTTP API port for PeakMiner `--api-control pause` (env `PEARL_API_PORT`; sends `POST /control/pause` and `/control/resume` with `429 Retry-After` handling, avoiding raw `SIGSTOP` on WSL2 `/dev/dxg`)
- `--pearl-api-key <secret>`: API key sent in `X-API-Key` header when `--pearl-api-port` is enabled (env `PEARL_API_KEY`)
- `--bench <models.json>`: Run CPU-vs-GPU-Direct parity test, self-test, and sustained micro-benchmark
- `--version` / `-V`: Print miner version

---

## HiveOS Custom Miner Setup

The `hiveos/` directory contains `h-manifest.conf`, `h-config.sh`, `h-run.sh`, and `h-stats.sh`:

- **Miner Name:** `neb_tess_dual_v3`
- **Pool URL:** `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370`
- **Dataset:** Place `neb-datasets.bin` at `/hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin` (or override with `--dataset`).

---

## Reference Benchmarks (NEB Slot 1 TESS)

| GPU | Architecture | Active NEB TESS Eff. | Notes |
| --- | --- | --- | --- |
| RTX 5070 Ti | `sm_120` | `~3,889 MH/s` eff. (`~9,962 MH/s` scan) | Win64 Dual verified |
| RTX 3080 (280W) | `sm_86` | `~3,205 MH/s` eff. (`~8,210 MH/s` scan) | Linux x64 Dual verified |
| RTX 40-series | `sm_89` | Supported (`SM89_V30` L2-pinned `D_PAIR`) | Dual Pause/Resume |
| RTX 20-series | `sm_75` | Supported (`SM75_V30`) | Dual Pause/Resume |
