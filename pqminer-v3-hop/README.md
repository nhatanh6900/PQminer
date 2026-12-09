# PQMiner V3 Hop (`pqminer-v3-hop`)

Ultra-low-latency hopping **Pearl v3 (`cert_version = 3`)** GPU miner built on the **PQMiner v3** CUDA IMMA architecture, engineered for seamless switching alongside **NEB `v1.1.0` Combined-Ticket** (`profit_guard_v110.py` + `neb-combined-miner`) with **0.0% dev fee**.

## Key Features

- **Multi-Arch Native INT8 Tensor Cores (single binary, 0% dev fee):**
  - **Blackwell `sm_120a`** (RTX 5070 Ti, RTX 5060, RTX 5080, RTX 5090): warp-specialized TMA + IMMA `m16n8k32` (`pearl_gemm16_hop`, `PerThread8x24`, dynamic tiles, `setmaxnreg 232/40`, `PQ_SIGNAL=63`), K=4096 for >=48 MB L2 (5070 Ti) and K=2048 for 32 MB L2 (5060).
  - **Ampere / Ada `sm_86` / `sm_89`** (RTX 3070, RTX 3090, RTX 4060 Ti, RTX 4090): persistent `cp.async` + `ldmatrix.x4` + IMMA `m16n8k32` (`pearl_gemm_sm80_hop`, 0 register spills).
  - **Turing `sm_75`** (RTX 2080 Ti, RTX 2080S, RTX 2080): persistent vectorized smem + Turing native IMMA `m8n8k16` (`pearl_gemm_sm75_hop`, 0 register spills, safe L2-persist no-op).
- **Sub-Millisecond Hopping Abort & Zero Stale Shares:**
  - Zero-copy host-mapped `d_abort` flag (`cudaHostAllocMapped`) polled cleanly per CTA tile via `__ldcg(d_abort)` — **0% overhead on `sm_120a` MMA warps** (polled by TMA producer warp only).
  - High-priority compute stream + low-priority shadow-prep stream with double-buffered `A'` matrix + `cudaDeviceScheduleBlockingSync` + `CUDA_MODULE_LOADING=LAZY` + `CUDA_DEVICE_ORDER=PCI_BUS_ID` (~0–1% host CPU on multi-GPU rigs).
  - Per-SKU L2 persistence window (`cudaLimitPersistingL2CacheSize` + `cudaStreamAttributeAccessPolicyWindow`) pins `A'` in L2 on `sm_80+` while leaving `sm_75` safe no-op.
  - Dedicated off-hot-path **CPU Proof Worker** (verifies every share via full `verify_plain_proof` before submission) and dedicated **NVML Sensor Cache** thread (polls every 2 s, never touches NVML on the GPU hot path).
  - **Warm Stratum+SSL Keepalive:** Stratum TLS thread stays connected and updates `current_job` while GPU is paused, dropping stale shares pre-submit so resume begins on the latest block immediately.
  - **Bit-Exact Golden-Vector Startup Gate:** Verifies GPU-vs-CPU parity and immediate `d_abort` behavior at startup before mining live pool work.

## Hopping Control Plane (3 Simultaneous Interfaces)

1. **Local HTTP API** (`127.0.0.1:12001` via `-a` / `--api-port`, optional `--api-key`):
   - `POST /pause` or `POST /control/pause` (directly compatible with `neb-combined-miner --pause-mode api`)
   - `POST /resume` or `POST /control/resume`
   - `GET /summary` (PeakMiner / HiveOS / `profit_guard_v110.py` compatible JSON + `hopping` latency telemetry + NVML sensors)
2. **Unix Domain Socket** (`--ctl-sock /tmp/pqminer-v3-hop.sock`):
   - Line commands: `PAUSE`, `RESUME`, `SUMMARY`, `STATUS`, `PING`
3. **POSIX Signals:**
   - `SIGUSR1` -> instant clean pause
   - `SIGUSR2` -> instant clean resume

## Build & Verify (Linux / WSL2)

```bash
./build_linux.sh
# Inspect register counts across all 4 archs:
PTXAS_V=1 make clean all
# Run GPU-vs-CPU parity test (all 3 backends can be tested individually):
./build/pqminer-v3-hop --gpu-test --gpu 0 --backend sm120
./build/pqminer-v3-hop --gpu-test --gpu 0 --backend sm80
./build/pqminer-v3-hop --gpu-test --gpu 0 --backend sm75
# Measure real GPU zero-copy pause latency over 10 hop cycles:
./build/pqminer-v3-hop --hop-test --gpu 0 --cycles 10
# Offline benchmark:
./build/pqminer-v3-hop --bench --gpu 0 --seconds 15
```

## Drop-In Usage with HeroMiners & `profit_guard_v110.py`

```bash
./build/pqminer-v3-hop -c pearl \
  -o stratum+ssl://sg.pearl.herominers.com:1200 \
  -o stratum+ssl://hk.pearl.herominers.com:1200 \
  -u prl1pd8kf68ql9lhyh3c43r5spe3d9zktuphvmk5pyl9l0rqaq4ul3dkqacdfp7.home5070ti \
  --keepalive -d 0 -i 15 -a 12001 \
  --ctl-sock /tmp/pqminer-v3-hop.sock \
  -f /root/pqminer_v3_hop/pqminer_live.log
```
