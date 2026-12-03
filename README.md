# NEB + Pearl Dual Miner v3 — Consumer NVIDIA GPU Release

> **Architecture:** 100% NVIDIA consumer GPUs (`sm_75` / `sm_86` / `sm_89` / `sm_120`, 0 embedded PTX, SASS-only).
> **Integrity & Dev Fee:** **1.0% NEB-only dev fee** (0% dev/orchestrator fee added to PeakMiner v3 companion), verified by runtime Ed25519 binary self-seal and `SHA256SUMS.txt`.

## Overview

`neb-tess-miner` (`neb-tess-miner.exe` on Windows x64) pairs a GPU-Direct sub-20 ms NEB TESS solver with seamless pause/resume orchestration (`SIGSTOP`/`SIGCONT` on Linux/HiveOS; `NtSuspendProcess`/`NtResumeProcess` on Windows) for a dual-mined Pearl (`PRL`) worker:

- **Simultaneous Multi-Endpoint TLS Stratum (`first-packet-wins`):** Connects over OpenSSL TLS (`TCP_NODELAY`) to multiple InnovLab endpoints concurrently and switches GPUs to TESS Slot 1 blocks with minimal latency.
- **Zero-Stall Dual Orchestration:** Keeps Pearl mining continuously on Slot 0 (Kepler), pauses Pearl only during NEB TESS Slot 1 bursts, and resumes Pearl immediately when TESS finishes.
- **Flexible Pearl Companion (`--pearl-cmd`):**
  - **Current `cert_version=3` pools:** Pair with `PeakMiner` (`miners/peakminer` or `miners\peakminer.exe`).
  - **Upcoming `cert_version=4` (`ancestor`) pools:** Drop in `pqminer-v4` without changing your NEB configuration.

## Requirements

- **OS:**
  - **Linux / HiveOS:** Linux x64 (`glibc >= 2.34`, OpenSSL 3 / `libssl.so.3`, Ubuntu 22.04 / 24.04 or HiveOS Custom Miner)
  - **Windows:** Windows 10 / 11 x64 (WDDM driver, single self-contained `neb-tess-miner.exe` with static CRT & static CUDA)
- **GPU & Driver:** Consumer NVIDIA RTX 20 / 30 / 40 / 50 series (`sm_75`, `sm_86`, `sm_89`, `sm_120`) with a CUDA 12.x-compatible NVIDIA driver (`nvidia-smi` working)
- **Dataset:** `Cache/neb-datasets.bin` placed alongside or pointed to via `--dataset`

## Quick Start (Linux x64)

1. Verify archive integrity before running:

```bash
sha256sum -c SHA256SUMS.txt
```

2. Edit wallet addresses and pool endpoints at the top of `start-dual-v3.sh`, ensure the binary and dataset are executable/present, and run:

```bash
chmod +x neb-tess-miner start-dual-v3.sh
./start-dual-v3.sh
```

## Quick Start (Windows 10/11 x64)

1. Verify checksums with PowerShell (`Get-FileHash`) or `CertUtil`:

```powershell
Get-FileHash .\neb-tess-miner.exe -Algorithm SHA256
```

2. Edit `NEB_WALLET`, `PEARL_WALLET`, and `NEB_DATASET` in `start-dual-v3.bat`, place `Cache\neb-datasets.bin` in the folder, and run `start-dual-v3.bat`.

### Manual CLI Reference

```bash
# PeakMiner v3 companion (for cert_version=3 pools)
./neb-tess-miner \
  --dataset Cache/neb-datasets.bin \
  --pool fast-hk1.innovlab.cc:4370 \
  --pool hk.innovlab.cc:4370 \
  --pool neb.innovlab.cc:4370 \
  --wallet <YOUR_NEB_WALLET>.rig01 \
  --password x \
  --gpu 0 \
  --mode fused \
  --pearl-cmd "./miners/peakminer -c pearl -o stratum+ssl://prl-hk.kryptex.network:8048 -u <YOUR_PRL_WALLET>.rig01 -i 15 --no-color --no-tips -a 12001"

# Drop-in pqminer-v4 companion (when pools enable cert_version=4)
./neb-tess-miner \
  --dataset Cache/neb-datasets.bin \
  --pool fast-hk1.innovlab.cc:4370 \
  --pool hk.innovlab.cc:4370 \
  --pool neb.innovlab.cc:4370 \
  --wallet <YOUR_NEB_WALLET>.rig01 \
  --password x \
  --gpu 0 \
  --mode fused \
  --pearl-cmd "./pqminer-v4 --pool stratum+ssl://prl-hk.kryptex.network:8048 --user <YOUR_PRL_WALLET>.rig01 --pass x --v4-profile peak --v4-graph auto --api-port 21552"
```

Common flags:
- `--dataset <path>`: Path to `neb-datasets.bin` (default `Cache/neb-datasets.bin`)
- `--pool <host:port>`: NEB Stratum endpoint (repeat for multi-endpoint TLS failover)
- `--wallet <addr.worker>`: NEB payout address and worker name
- `--password <pass>`: Pool password (default `x`)
- `--gpu <id>`: NVIDIA GPU device index (default `0`)
- `--mode <fused|decoupled>`: Solver kernel mode (default `fused`)
- `--pearl-cmd <cmd>`: Shell/process command for the Pearl dual-mining companion

## HiveOS Custom Miner Setup

The HiveOS package (`NEB-Pearl-Dual-V3.0-HiveOS.tar.gz`) contains `h-manifest.conf`, `h-config.sh`, `h-run.sh`, and `h-stats.sh`:

- **Miner Name:** `neb_tess_dual_v3`
- **Installation URL:** Point HiveOS Custom Miner to `NEB-Pearl-Dual-V3.0-HiveOS.tar.gz` (place `Cache/neb-datasets.bin` and your chosen Pearl binary on the rig, or adjust paths in Extra Config).
- **Wallet and Worker Template:** `%WAL%.%WORKER_NAME%`
- **Pool URL:** `fast-hk1.innovlab.cc:4370,hk.innovlab.cc:4370,neb.innovlab.cc:4370` (comma or newline separated)
- **Extra Config Arguments Example:**

```text
--mode fused --dataset /hive/miners/custom/neb_tess_dual_v3/Cache/neb-datasets.bin --pearl-cmd "/hive/miners/custom/neb_tess_dual_v3/miners/peakminer -c pearl -o stratum+ssl://prl-hk.kryptex.network:8048 -u <YOUR_PRL_WALLET>.%WORKER_NAME% -i 15 --no-color --no-tips -a 12001"
```

## Reference Benchmarks (Verified Gate 7/8 Silicon)

| GPU | Architecture | Active NEB TESS Eff. | Pearl Companion Status |
| --- | --- | --- | --- |
| RTX 5070 Ti | `sm_120` | `3,889.4 MH/s` (`9,962.2 MH/s` scan, Win64) | Dual Pause/Resume verified (`16/16` live shares) |
| RTX 3080 (280W) | `sm_86` | `3,205.5 MH/s` (`8,210.5 MH/s` scan, Linux x64) | PeakMiner v2.22.2 Dual verified (`70.0 TH/s`) |
| RTX 40-series | `sm_89` | Supported (`sm_89` SASS-only cubin sealed, 0 spills) | Dual Pause/Resume |
| RTX 20-series | `sm_75` | Supported (`sm_75` SASS-only cubin sealed, 0 spills) | Dual Pause/Resume |

## Troubleshooting

- **Missing binary or dataset:** Verify `neb-tess-miner` (`chmod +x` on Linux) / `neb-tess-miner.exe` and `Cache/neb-datasets.bin` exist at the configured paths.
- **Integrity exit code `77`:** Re-download the official archive and verify `SHA256SUMS.txt`; any binary modification invalidates the Ed25519 self-seal.
- **HiveOS `0 kH/s` on startup:** HiveOS `h-stats.sh` parses the `[BURST]` TESS summary lines emitted when Slot 1 blocks complete; while NEB is waiting on Slot 0, the Pearl companion mines continuously.
