#!/usr/bin/env python3
"""Production NEB v1.1.0 Block-30420 Cutover & ASERT Difficulty Dip-Sniper Guard.

Manages uninterrupted 24/7 Pearl mining alongside:
  1. Pre-30420 (height < 30420): legacy Auto +5% / <+3% dual-mining with
     `neb-tess-miner` (matching `/root/neb_tess_v3_oss/profit_guard.py`).
  2. Exact Block-30420 cutover (height >= 30420): immediately stops
     `neb-tess-miner`, resumes Pearl workers (`SIGCONT`), stays on 100% Pure
     Pearl across the block 30,420 difficulty shock trap, and enters
     Post-30420 ASERT Dip-Sniper Mode.
  3. Post-30420 ASERT Dip-Sniper: polls NEB network stats every 5s (InnovLab
     primary with timeout/backoff + HeroMiners fallback) and Pearl/NEB market
     stats every 60s (cached safely on API errors), computes exact per-GPU
     breakeven difficulty `D_be`, and switches `neb-combined-miner` using
     hysteresis (`D < D_be / 1.03` enter, `D > D_be / 0.98` exit) with
     `--min-hold-s` anti-thrashing, CUDA/worker health monitoring
     (`worker -> nopause -> PURE` fallback), and InnovLab PPS -> failover pool
     switching.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Protocol & Policy Constants
# ---------------------------------------------------------------------------
FORK_HEIGHT = 30420
DEFAULT_NEB_BLOCK_REWARD = 19.0  # reward_to_miners = 19 NEB (1,900,000,000 units)
NEB_ATOMIC_UNITS = 1e8

# Pre-fork Auto +5% constants (matching /root/neb_tess_v3_oss/profit_guard.py)
LOSS_BY_MODE: Dict[str, float] = {"worker": 0.05, "nopause": 0.03}
NEB_RATIO_BY_MODE: Dict[str, float] = {"worker": 1.00, "nopause": 0.70}
PREFORK_ENTER_GAIN_PCT = 5.0
PREFORK_EXIT_GAIN_PCT = 3.0
PREFORK_CHECK_INTERVAL_S = 300.0
PREFORK_STREAK_REQUIRED = 2

# Post-30420 ASERT Dip-Sniper defaults
DEFAULT_NEB_POLL_S = 5.0
DEFAULT_MARKET_POLL_S = 60.0
MAX_MARKET_AGE_S = 600.0  # Match the Windows watchdog.
DEFAULT_ENTER_EDGE = 1.03   # Enter NEB when D < D_be / 1.03 (>= +3% net edge)
DEFAULT_EXIT_EDGE = 0.98    # Exit NEB when D > D_be / 0.98 (<= -2% vs Pearl)
DEFAULT_MIN_HOLD_S = 15.0
DEFAULT_NEB_FEE = 0.03      # InnovLab PPS 3%
DEFAULT_FAILOVER_FEE = 0.01 # HeroMiners 1% (0.00 for local solo node)
DEFAULT_PEARL_FEE = 0.01    # HeroMiners Pearl 1%
DEFAULT_PEAK_DEV_FEE = 0.02  # PeakMiner 2% dev fee
DEFAULT_PQHOP_DEV_FEE = 0.00 # pqminer-v3-hop 0% dev fee
DEFAULT_ELEC_USD_KWH = 0.0  # Free electricity (override via --elec-usd-kwh)

# API endpoints
INNOVLAB_STATS_URL = "https://neb.innovlab.cc/api/v1/stats"
HEROMINERS_NEB_STATS_URL = "https://neb.herominers.com/api/stats"
HEROMINERS_PEARL_STATS_URL = "https://pearl.herominers.com/api/stats"
COINGECKO_NEB_PRICE_URL = (
    "https://api.coingecko.com/api/v3/simple/price"
    "?ids=neural-engine-byte&vs_currencies=usd"
)

# Exact default paths, wallets, and pools matching /root/neb_tess_v3_oss/profit_guard.py
DEFAULT_LOG_PATH = "/root/neb_tess_v3_oss/profit_guard_v110.log"
DEFAULT_PEAK_LOG = "/root/neb_tess_v3_oss/peak_live.log"
DEFAULT_PEAK_BOOT_LOG = "/root/neb_tess_v3_oss/peak_boot.log"
DEFAULT_NEB_LOG = "/root/neb_tess_v3_oss/neb_live.log"

DEFAULT_PEAK_BIN = "/root/neb_tess_v2/miners/peakminer"
DEFAULT_PQHOP_BIN = "/root/pqminer_v3_hop/build/pqminer-v3-hop"
DEFAULT_PQHOP_CTL_SOCK = "/tmp/pqminer-v3-hop.sock"
DEFAULT_PREFORK_BIN = "/root/neb_tess_v3_oss/build/neb-tess-miner"
DEFAULT_COMBINED_BIN = "/root/neb_v110_combined/build/neb-combined-miner"
DEFAULT_DATASET_PATH = "/root/neb_tess_v2/Cache/neb-datasets.bin"

# Pearl HeroMiners pools ordered by measured Stratum RTT from host (sg 239ms < jp 249ms < hk 306ms)
DEFAULT_PEARL_POOLS: Tuple[str, ...] = (
    "stratum+ssl://sg.pearl.herominers.com:1200",
    "stratum+ssl://jp.pearl.herominers.com:1200",
    "stratum+ssl://hk.pearl.herominers.com:1200",
)
DEFAULT_PEARL_WALLET = ""
DEFAULT_NEB_POOLS: Tuple[str, ...] = (
    "tls://fast-hk1.innovlab.cc:4370",
)
# Pure neb-pool/1 failovers ordered by measured Stratum RTT (fast-hk2 308ms < neb 528ms < lproute 569ms < 2miners 668ms)
DEFAULT_NEB_FAILOVER_POOLS: Tuple[str, ...] = (
    "tls://fast-hk2.innovlab.cc:4370",
    "tls://neb.innovlab.cc:4370",
    "tls://hk.lproute.com:3370",
    "tls://neb.2miners.com:19494",
)
DEFAULT_NEB_WALLET = ""

CUDA_BAD_MARKERS: Tuple[str, ...] = (
    "CUDA unknown error",
    "CUDA_700",
    "illegal address",
    "[CUDA ERR]",
    "an illegal memory access",
    "out of memory",
)
FATAL_LOG_MARKERS: Tuple[str, ...] = (
    "[FATAL:",
    "dataset_hash mismatch",
)
STRATUM_FAIL_MARKERS: Tuple[str, ...] = (
    "Disconnected -> yielding GPU",
    "Connect failed",
    "PPS paused",
    "pps disabled",
    "Authorization failed",
)
STRATUM_OK_MARKERS: Tuple[str, ...] = (
    "Subscribed (",
    "ACCEPTED!",
    "MINING",
)


# ---------------------------------------------------------------------------
# GPU Presets (All 37 Desktop RTX 20/30/40/50 SKUs, overridable via CLI)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GpuProfile:
    name: str
    arch: str
    pearl_th: float                  # PeakMiner gross Pearl hashrate (TH/s)
    neb_mh: float                    # Post-30420 Combined-Ticket P5 cross_l MH/s
    prefork_neb_mh: float            # Pre-30420 single-slot average NEB MH/s
    power_delta_w: float             # P_NEB_W - P_PEARL_W with peakminer
    pqhop_power_delta_w: float = 0.0 # P_NEB_W - P_PEARL_W with pqminer-v3-hop
    pqhop_th: float = 0.0            # pqminer-v3-hop Net Pearl TH/s (0% dev fee)
    sm: int = 0
    l2_mb: float = 0.0
    vram_gb: int = 0
    supports_fp8: bool = False
    notes: str = ""

    def effective_pearl_th(self, pearl_miner: str) -> float:
        if pearl_miner == "pqminer-v3-hop" and self.pqhop_th > 0.0:
            return self.pqhop_th
        return self.pearl_th


GPU_PROFILES: Dict[str, GpuProfile] = {
    # --- RTX 20-Series (Turing sm_75; P11 lut23 >=8GB calibrated to Clore 2070S = 278.7 MH/s live NEB; 6GB 2060 kept on P10) ---
    "2060": GpuProfile(
        name="2060", arch="sm_75", pearl_th=46.5, neb_mh=36.8, prefork_neb_mh=31.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=19.2,
        sm=30, l2_mb=3.0, vram_gb=6, supports_fp8=False,
        notes="RTX 2060 6G (30 SM, 3MB L2, 6GB G6; <=6GB VRAM stays on P10 fallback, lut23 needs >=8GB)",
    ),
    "2060_12g": GpuProfile(
        name="2060_12g", arch="sm_75", pearl_th=52.5, neb_mh=218.5, prefork_neb_mh=35.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=21.8,
        sm=34, l2_mb=3.0, vram_gb=12, supports_fp8=False,
        notes="RTX 2060 12G (34 SM, 3MB L2, 12GB G6, P11 lut23)",
    ),
    "2060s": GpuProfile(
        name="2060s", arch="sm_75", pearl_th=53.0, neb_mh=233.6, prefork_neb_mh=37.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=22.8,
        sm=34, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 2060 SUPER (34 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "2070": GpuProfile(
        name="2070", arch="sm_75", pearl_th=56.0, neb_mh=248.3, prefork_neb_mh=39.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=24.1,
        sm=36, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 2070 (36 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "2070s": GpuProfile(
        name="2070s", arch="sm_75", pearl_th=63.0, neb_mh=279.7, prefork_neb_mh=44.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=26.8,
        sm=40, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 2070 SUPER (40 SM, 4MB L2, 8GB G6; Clore P12B hybrid33=69.31MH bench, live auto 90.18MH@h=30664, 279.7 conservative)",
    ),
    "2080": GpuProfile(
        name="2080", arch="sm_75", pearl_th=72.5, neb_mh=322.2, prefork_neb_mh=50.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=30.8,
        sm=46, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 2080 (46 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "2080s": GpuProfile(
        name="2080s", arch="sm_75", pearl_th=76.5, neb_mh=335.8, prefork_neb_mh=53.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=32.3,
        sm=48, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 2080 SUPER (48 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "2080ti": GpuProfile(
        name="2080ti", arch="sm_75", pearl_th=105.0, neb_mh=475.7, prefork_neb_mh=75.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=45.55,
        sm=68, l2_mb=5.5, vram_gb=11, supports_fp8=False,
        notes="RTX 2080 Ti (68 SM, 5.5MB L2, 11GB G6, P11 lut23)",
    ),
    # --- RTX 30-Series (Ampere sm_86; P11 lut23 calibrated from P10 3080 Ti) ---
    "3060_12g": GpuProfile(
        name="3060_12g", arch="sm_86", pearl_th=50.0, neb_mh=167.0, prefork_neb_mh=34.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=32.6,
        sm=28, l2_mb=3.0, vram_gb=12, supports_fp8=False,
        notes="RTX 3060 12G (28 SM, 3MB L2, 12GB G6, P11 lut23)",
    ),
    "3060_8g": GpuProfile(
        name="3060_8g", arch="sm_86", pearl_th=49.5, neb_mh=138.8, prefork_neb_mh=30.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=31.4,
        sm=28, l2_mb=3.0, vram_gb=8, supports_fp8=False,
        notes="RTX 3060 8G (28 SM, 3MB L2, 8GB G6 128b, P11 lut23)",
    ),
    "3060ti": GpuProfile(
        name="3060ti", arch="sm_86", pearl_th=68.0, neb_mh=237.7, prefork_neb_mh=48.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=44.3,
        sm=38, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 3060 Ti (38 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "3070": GpuProfile(
        name="3070", arch="sm_86", pearl_th=82.0, neb_mh=277.3, prefork_neb_mh=56.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=53.8,
        sm=46, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 3070 (46 SM, 4MB L2, 8GB G6, P11 lut23)",
    ),
    "3070ti": GpuProfile(
        name="3070ti", arch="sm_86", pearl_th=87.0, neb_mh=311.3, prefork_neb_mh=61.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=56.9,
        sm=48, l2_mb=4.0, vram_gb=8, supports_fp8=False,
        notes="RTX 3070 Ti (48 SM, 4MB L2, 8GB G6X, P11 lut23)",
    ),
    "3080_10g": GpuProfile(
        name="3080_10g", arch="sm_86", pearl_th=120.0, neb_mh=452.7, prefork_neb_mh=88.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=79.3,
        sm=68, l2_mb=5.0, vram_gb=10, supports_fp8=False,
        notes="RTX 3080 10G (68 SM, 5MB L2, 10GB G6X, P11 lut23)",
    ),
    "3080_12g": GpuProfile(
        name="3080_12g", arch="sm_86", pearl_th=124.0, neb_mh=498.1, prefork_neb_mh=95.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=82.0,
        sm=70, l2_mb=6.0, vram_gb=12, supports_fp8=False,
        notes="RTX 3080 12G (70 SM, 6MB L2, 12GB G6X, P11 lut23)",
    ),
    "3080ti": GpuProfile(
        name="3080ti", arch="sm_86", pearl_th=139.0, neb_mh=554.6, prefork_neb_mh=106.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=92.6,
        sm=80, l2_mb=6.0, vram_gb=12, supports_fp8=False,
        notes="RTX 3080 Ti (80 SM, 6MB L2, 12GB G6X; P11 lut23 + 92.6 TH/s pqhop-v4)",
    ),
    "3090": GpuProfile(
        name="3090", arch="sm_86", pearl_th=141.0, neb_mh=571.4, prefork_neb_mh=110.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=94.2,
        sm=82, l2_mb=6.0, vram_gb=24, supports_fp8=False,
        notes="RTX 3090 (82 SM, 6MB L2, 24GB G6X, P11 lut23)",
    ),
    "3090ti": GpuProfile(
        name="3090ti", arch="sm_86", pearl_th=152.0, neb_mh=616.8, prefork_neb_mh=120.0,
        power_delta_w=0.0, pqhop_power_delta_w=0.0, pqhop_th=102.0,
        sm=84, l2_mb=6.0, vram_gb=24, supports_fp8=False,
        notes="RTX 3090 Ti (84 SM, 6MB L2, 24GB G6X, P11 lut23)",
    ),
    # --- RTX 40-Series (Ada Lovelace sm_89; P11 lut23 calibration) ---
    "4060": GpuProfile(
        name="4060", arch="sm_89", pearl_th=61.8, neb_mh=188.4, prefork_neb_mh=28.8,
        power_delta_w=-10.0, pqhop_power_delta_w=-15.0, pqhop_th=53.3,
        sm=24, l2_mb=24.0, vram_gb=8, supports_fp8=False,
        notes="RTX 4060 (24 SM, 24MB L2, 8GB G6, P11 lut23)",
    ),
    "4060ti": GpuProfile(
        name="4060ti", arch="sm_89", pearl_th=89.5, neb_mh=288.0, prefork_neb_mh=44.1,
        power_delta_w=-12.0, pqhop_power_delta_w=-20.0, pqhop_th=77.1,
        sm=34, l2_mb=32.0, vram_gb=8, supports_fp8=False,
        notes="RTX 4060 Ti 8G (34 SM, 32MB L2, 8GB G6, P11 lut23)",
    ),
    "4060ti16g": GpuProfile(
        name="4060ti16g", arch="sm_89", pearl_th=89.5, neb_mh=288.0, prefork_neb_mh=44.1,
        power_delta_w=-12.0, pqhop_power_delta_w=-20.0, pqhop_th=77.1,
        sm=34, l2_mb=32.0, vram_gb=16, supports_fp8=False,
        notes="RTX 4060 Ti 16G (34 SM, 32MB L2, 16GB G6, P11 lut23)",
    ),
    "4070": GpuProfile(
        name="4070", arch="sm_89", pearl_th=121.5, neb_mh=409.6, prefork_neb_mh=62.6,
        power_delta_w=-15.0, pqhop_power_delta_w=-25.0, pqhop_th=104.7,
        sm=46, l2_mb=36.0, vram_gb=12, supports_fp8=False,
        notes="RTX 4070 (46 SM, 36MB L2, 12GB G6X, P11 lut23)",
    ),
    "4070s": GpuProfile(
        name="4070s", arch="sm_89", pearl_th=148.4, neb_mh=515.3, prefork_neb_mh=78.9,
        power_delta_w=-15.0, pqhop_power_delta_w=-28.0, pqhop_th=127.9,
        sm=56, l2_mb=48.0, vram_gb=12, supports_fp8=False,
        notes="RTX 4070 SUPER (56 SM, 48MB L2, 12GB G6X, P11 lut23)",
    ),
    "4070ti": GpuProfile(
        name="4070ti", arch="sm_89", pearl_th=161.8, neb_mh=561.7, prefork_neb_mh=86.0,
        power_delta_w=-18.0, pqhop_power_delta_w=-32.0, pqhop_th=139.5,
        sm=60, l2_mb=48.0, vram_gb=12, supports_fp8=False,
        notes="RTX 4070 Ti (60 SM, 48MB L2, 12GB G6X, P11 lut23)",
    ),
    "4070tis": GpuProfile(
        name="4070tis", arch="sm_89", pearl_th=177.4, neb_mh=613.9, prefork_neb_mh=93.9,
        power_delta_w=-18.0, pqhop_power_delta_w=-32.0, pqhop_th=152.9,
        sm=66, l2_mb=48.0, vram_gb=16, supports_fp8=False,
        notes="RTX 4070 Ti SUPER (66 SM, 48MB L2, 16GB G6X, P11 lut23)",
    ),
    "4080": GpuProfile(
        name="4080", arch="sm_89", pearl_th=202.8, neb_mh=709.3, prefork_neb_mh=108.5,
        power_delta_w=-20.0, pqhop_power_delta_w=-38.0, pqhop_th=174.8,
        sm=76, l2_mb=64.0, vram_gb=16, supports_fp8=False,
        notes="RTX 4080 (76 SM, 64MB L2, 16GB G6X, P11 lut23)",
    ),
    "4080s": GpuProfile(
        name="4080s", arch="sm_89", pearl_th=215.0, neb_mh=752.1, prefork_neb_mh=115.0,
        power_delta_w=-20.0, pqhop_power_delta_w=-38.0, pqhop_th=185.3,
        sm=80, l2_mb=64.0, vram_gb=16, supports_fp8=False,
        notes="RTX 4080 SUPER (80 SM, 64MB L2, 16GB G6X, P11 lut23)",
    ),
    "4090": GpuProfile(
        name="4090", arch="sm_89", pearl_th=334.5, neb_mh=1208.7, prefork_neb_mh=184.9,
        power_delta_w=-30.0, pqhop_power_delta_w=-55.0, pqhop_th=288.3,
        sm=128, l2_mb=72.0, vram_gb=24, supports_fp8=False,
        notes="RTX 4090 (128 SM, 72MB L2, 24GB G6X, P11 lut23)",
    ),
    "4090d": GpuProfile(
        name="4090d", arch="sm_89", pearl_th=283.1, neb_mh=1009.2, prefork_neb_mh=154.4,
        power_delta_w=-25.0, pqhop_power_delta_w=-45.0, pqhop_th=244.0,
        sm=114, l2_mb=72.0, vram_gb=24, supports_fp8=False,
        notes="RTX 4090 D (114 SM, 72MB L2, 24GB G6X, 425W PL, P11 lut23)",
    ),
    # --- RTX 50-Series (Blackwell sm_120; P11 lut23 calibrated to RTX 5070 Ti = 850.0 MH/s live NEB (862.9 measured), ~200 TH/s Peak / 192.4 TH/s pqhop) ---
    "5060": GpuProfile(
        name="5060", arch="sm_120", pearl_th=86.9, neb_mh=351.5, prefork_neb_mh=53.8,
        power_delta_w=-10.0, pqhop_power_delta_w=-18.0, pqhop_th=83.6,
        sm=30, l2_mb=32.0, vram_gb=8, supports_fp8=True,
        notes="RTX 5060 (30 SM, 32MB L2, 8GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5060ti": GpuProfile(
        name="5060ti", arch="sm_120", pearl_th=105.6, neb_mh=428.4, prefork_neb_mh=65.5,
        power_delta_w=-12.0, pqhop_power_delta_w=-22.0, pqhop_th=101.6,
        sm=36, l2_mb=32.0, vram_gb=8, supports_fp8=True,
        notes="RTX 5060 Ti 8G (36 SM, 32MB L2, 8GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5060ti16g": GpuProfile(
        name="5060ti16g", arch="sm_120", pearl_th=105.6, neb_mh=428.4, prefork_neb_mh=65.5,
        power_delta_w=-12.0, pqhop_power_delta_w=-22.0, pqhop_th=101.6,
        sm=36, l2_mb=32.0, vram_gb=16, supports_fp8=True,
        notes="RTX 5060 Ti 16G (36 SM, 32MB L2, 16GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5070": GpuProfile(
        name="5070", arch="sm_120", pearl_th=139.9, neb_mh=596.7, prefork_neb_mh=91.3,
        power_delta_w=-16.0, pqhop_power_delta_w=-28.0, pqhop_th=134.6,
        sm=48, l2_mb=48.0, vram_gb=12, supports_fp8=True,
        notes="RTX 5070 (48 SM, 48MB L2, 12GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5070ti": GpuProfile(
        name="5070ti", arch="sm_120", pearl_th=200.0, neb_mh=875.0, prefork_neb_mh=130.0,
        power_delta_w=-20.0, pqhop_power_delta_w=-35.0, pqhop_th=192.4,
        sm=70, l2_mb=48.0, vram_gb=16, supports_fp8=True,
        notes="RTX 5070 Ti (70 SM, 48MB L2, 16GB G7; P12B hybrid33=257.99MH bench, live auto 319.71MH@h=30648, MAX_M_PAIR=8191, 875.0 conservative)",
    ),
    "5080": GpuProfile(
        name="5080", arch="sm_120", pearl_th=248.1, neb_mh=1067.9, prefork_neb_mh=163.4,
        power_delta_w=-24.0, pqhop_power_delta_w=-42.0, pqhop_th=238.6,
        sm=84, l2_mb=64.0, vram_gb=16, supports_fp8=True,
        notes="RTX 5080 (84 SM, 64MB L2, 16GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5090": GpuProfile(
        name="5090", arch="sm_120", pearl_th=448.2, neb_mh=2069.7, prefork_neb_mh=316.5,
        power_delta_w=-40.0, pqhop_power_delta_w=-70.0, pqhop_th=431.2,
        sm=170, l2_mb=96.0, vram_gb=32, supports_fp8=True,
        notes="RTX 5090 (170 SM, 96MB L2, 32GB G7; 2x FP8 V4, P11 lut23)",
    ),
    "5090d": GpuProfile(
        name="5090d", arch="sm_120", pearl_th=318.2, neb_mh=2033.7, prefork_neb_mh=311.0,
        power_delta_w=-20.0, pqhop_power_delta_w=-35.0, pqhop_th=306.1,
        sm=170, l2_mb=96.0, vram_gb=32, supports_fp8=True,
        notes="RTX 5090 D / v2 (170 SM, 96MB L2, 32/24GB G7; export-capped TC on Pearl, full NEB P11 lut23)",
    ),
}

GPU_PROFILE_ALIASES: Dict[str, str] = {
    "2060_6g": "2060",
    "3060": "3060_12g",
    "3080": "3080_10g",
    "4060ti8g": "4060ti",
    "5060ti8g": "5060ti",
}


def match_gpu_profile_from_nvidia_smi(gpu_name: str, vram_mib: int = 0) -> Optional[str]:
    """Map an `nvidia-smi` GPU name and total VRAM (MiB) to a `GPU_PROFILES` key.

    Matches longest/most-specific SKU strings first so `RTX 4070 Ti SUPER` never
    collides with `RTX 4070 Ti` or `RTX 4070`, and disambiguates VRAM variants
    (`2060 12G`, `3060 8G/12G`, `3080 10G/12G`, `4060 Ti 8G/16G`, `5060 Ti 8G/16G`).
    """
    norm = " ".join(gpu_name.upper().replace("-", " ").split())
    if not norm:
        return None

    # 50-series
    if "5090 D" in norm or "5090D" in norm:
        return "5090d"
    if "5090" in norm:
        return "5090"
    if "5080" in norm:
        return "5080"
    if "5070 TI" in norm:
        return "5070ti"
    if "5070" in norm:
        return "5070"
    if "5060 TI" in norm:
        return "5060ti16g" if ("16G" in norm or vram_mib >= 14000) else "5060ti"
    if "5060" in norm:
        return "5060"

    # 40-series
    if "4090 D" in norm or "4090D" in norm:
        return "4090d"
    if "4090" in norm:
        return "4090"
    if "4080 SUPER" in norm:
        return "4080s"
    if "4080" in norm:
        return "4080"
    if "4070 TI SUPER" in norm:
        return "4070tis"
    if "4070 TI" in norm:
        return "4070ti"
    if "4070 SUPER" in norm:
        return "4070s"
    if "4070" in norm:
        return "4070"
    if "4060 TI" in norm:
        return "4060ti16g" if ("16G" in norm or vram_mib >= 14000) else "4060ti"
    if "4060" in norm:
        return "4060"

    # 30-series
    if "3090 TI" in norm:
        return "3090ti"
    if "3090" in norm:
        return "3090"
    if "3080 TI" in norm:
        return "3080ti"
    if "3080" in norm:
        return "3080_12g" if ("12G" in norm or vram_mib >= 11500) else "3080_10g"
    if "3070 TI" in norm:
        return "3070ti"
    if "3070" in norm:
        return "3070"
    if "3060 TI" in norm:
        return "3060ti"
    if "3060" in norm:
        if "8G" in norm or (0 < vram_mib < 10000):
            return "3060_8g"
        return "3060_12g"

    # 20-series
    if "2080 TI" in norm:
        return "2080ti"
    if "2080 SUPER" in norm:
        return "2080s"
    if "2080" in norm:
        return "2080"
    if "2070 SUPER" in norm:
        return "2070s"
    if "2070" in norm:
        return "2070"
    if "2060 SUPER" in norm:
        return "2060s"
    if "2060" in norm:
        return "2060_12g" if ("12G" in norm or vram_mib >= 10000) else "2060"

    return None


def detect_gpu_profile_via_nvidia_smi(gpu_id: int = 0) -> Tuple[str, str]:
    """Query `nvidia-smi` for CUDA device `gpu_id` and return `(profile_key, raw_desc)`."""
    bins = ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi")
    cmd_args = ["--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"]
    out = ""
    for b in bins:
        try:
            proc = subprocess.run(
                [b] + cmd_args,
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                out = proc.stdout.strip()
                break
        except (OSError, subprocess.SubprocessError):
            continue

    if not out:
        return "5070ti", "fallback(nvidia-smi unavailable)"

    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        if idx != gpu_id:
            continue
        name = parts[1]
        try:
            vram_mib = int(float(parts[2]))
        except ValueError:
            vram_mib = 0
        matched = match_gpu_profile_from_nvidia_smi(name, vram_mib)
        if matched and matched in GPU_PROFILES:
            return matched, f"{name} ({vram_mib} MiB)"
        return "5070ti", f"fallback(unmapped:{name} {vram_mib} MiB)"

    return "5070ti", f"fallback(gpu {gpu_id} not found)"


# ---------------------------------------------------------------------------
# Configuration & Telemetry Snapshots
# ---------------------------------------------------------------------------
@dataclass
class GuardConfig:
    gpu_profile: str = "5070ti"
    gpu_id: int = 0
    pearl_th: float = 200.0
    neb_mh: float = 850.0
    prefork_neb_mh: float = 130.0
    power_delta_w: float = -20.0
    auto_detected_gpu: str = ""
    elec_usd_kwh: float = DEFAULT_ELEC_USD_KWH

    fork_height: int = FORK_HEIGHT
    neb_poll_s: float = DEFAULT_NEB_POLL_S
    market_poll_s: float = DEFAULT_MARKET_POLL_S
    prefork_check_s: float = PREFORK_CHECK_INTERVAL_S
    enter_edge: float = DEFAULT_ENTER_EDGE
    exit_edge: float = DEFAULT_EXIT_EDGE
    min_hold_s: float = DEFAULT_MIN_HOLD_S

    neb_fee: float = DEFAULT_NEB_FEE
    neb_failover_fee: float = DEFAULT_FAILOVER_FEE
    pearl_fee: float = DEFAULT_PEARL_FEE
    pearl_dev_fee: float = DEFAULT_PEAK_DEV_FEE

    pearl_miner: str = "peakminer"  # "peakminer" | "pqminer-v3-hop"
    strategy: str = "auto"
    pause_mode: str = "worker"
    pearl_proc_name: str = "peakminer"
    pearl_api_port: int = 12001
    pearl_api_key: str = ""
    pearl_ctl_sock: str = ""
    neb_keep_warm: bool = False
    asert_max_diff_drift_pct: float = 10.0

    pearl_pools: List[str] = field(default_factory=lambda: list(DEFAULT_PEARL_POOLS))
    pearl_wallet: str = DEFAULT_PEARL_WALLET
    neb_pools: List[str] = field(default_factory=lambda: list(DEFAULT_NEB_POOLS))
    neb_wallet: str = DEFAULT_NEB_WALLET
    neb_password: str = "pps"
    neb_failover_pools: List[str] = field(default_factory=lambda: list(DEFAULT_NEB_FAILOVER_POOLS))
    neb_failover_wallet: str = ""
    neb_failover_password: str = "x"

    peak_bin: str = DEFAULT_PEAK_BIN
    prefork_bin: str = DEFAULT_PREFORK_BIN
    combined_bin: str = DEFAULT_COMBINED_BIN
    dataset_path: str = DEFAULT_DATASET_PATH

    log_path: str = DEFAULT_LOG_PATH
    peak_log: str = DEFAULT_PEAK_LOG
    peak_boot_log: str = DEFAULT_PEAK_BOOT_LOG
    neb_log: str = DEFAULT_NEB_LOG

    failover_api_threshold: int = 3
    failback_api_threshold: int = 3
    stratum_failover_s: float = 30.0
    api_outage_exit_s: float = 60.0
    max_neb_crashes: int = 3
    crash_cooldown_s: float = 120.0

    force_mode: str = ""  # Optional: "PURE", "DUAL", "NEB"
    dry_run: bool = False
    status_only: bool = False
    json_output: bool = False
    max_ticks: int = 0  # 0 = infinite


@dataclass
class NebNetworkSnapshot:
    height: int
    difficulty: float
    reward_neb: float = DEFAULT_NEB_BLOCK_REWARD
    pps_units_per_hs_day: Optional[float] = None
    pps_enabled: bool = True
    pool_fee_pps: Optional[float] = None
    source: str = "innovlab"
    fetched_at: float = 0.0


@dataclass
class MarketSnapshot:
    prl_usd: float
    neb_usd: float
    prl_net_hs: float
    prl_rew: float
    prl_bt: float
    prl_usd_day: float
    fetched_at: float = 0.0
    source: str = "herominers"


@dataclass
class Decision:
    phase: str                   # "PREFORK" or "POSTFORK"
    target_mode: str             # "PURE", "PREFORK_DUAL", "POSTFORK_NEB"
    reason: str
    d_be: float = 0.0
    enter_diff: float = 0.0
    exit_diff: float = 0.0
    edge_pct: float = 0.0
    prefork_gain_pct: Optional[float] = None
    use_failover: bool = False
    held_by_min_hold: bool = False
    cutover_triggered: bool = False
    asert_max_diff_gh: float = 0.0


# ---------------------------------------------------------------------------
# Pure Economics & Breakeven Math
# ---------------------------------------------------------------------------
def compute_pearl_usd_day(
    pearl_th: float,
    prl_net_hs: float,
    prl_rew: float,
    prl_bt: float,
    prl_usd: float,
    pearl_fee: float = DEFAULT_PEARL_FEE,
    pearl_dev_fee: float = 0.0,
) -> float:
    """Compute net daily Pearl USD revenue for a GPU with `pearl_th` TH/s."""
    if pearl_th <= 0.0 or prl_net_hs <= 0.0 or prl_rew <= 0.0 or prl_bt <= 0.0 or prl_usd <= 0.0:
        return 0.0
    fee_mult = max(0.0, 1.0 - pearl_fee) * max(0.0, 1.0 - pearl_dev_fee)
    return pearl_th * (86400.0 / prl_bt) * prl_rew * (1e12 / prl_net_hs) * fee_mult * prl_usd


def compute_power_delta_usd_day(power_delta_w: float, elec_usd_kwh: float) -> float:
    """Daily electricity cost delta (USD/day) when switching from Pearl to NEB.

    Positive `power_delta_w` means NEB draws more watts than Pearl (cost penalty).
    Negative `power_delta_w` means NEB draws fewer watts than Pearl (cost saving).
    """
    return (power_delta_w / 1000.0) * 24.0 * max(0.0, elec_usd_kwh)


def compute_breakeven_difficulty(
    neb_mh: float,
    reward_neb: float,
    neb_usd: float,
    neb_fee: float,
    pearl_net_usd_day: float,
    power_delta_w: float = 0.0,
    elec_usd_kwh: float = DEFAULT_ELEC_USD_KWH,
) -> float:
    """Compute exact per-GPU breakeven difficulty `D_be`.

    Canonical formula (when power_delta_w == 0):
        D_be = (H_gpu_hs * reward_neb * 86400 * P_NEB * (1 - neb_fee)) / R_PRL_net_usd_day

    With power delta `dW = P_NEB - P_PRL`:
        target_neb_usd_day = R_PRL_net_usd_day + (dW / 1000) * 24 * elec_usd_kwh
        D_be = (H_gpu_hs * reward_neb * 86400 * P_NEB * (1 - neb_fee)) / target_neb_usd_day

    Returns 0.0 if inputs are invalid (so caller safely stays on Pure Pearl).
    """
    if neb_mh <= 0.0 or reward_neb <= 0.0 or neb_usd <= 0.0 or pearl_net_usd_day <= 0.0:
        return 0.0
    fee_mult = max(0.0, 1.0 - neb_fee)
    if fee_mult <= 0.0:
        return 0.0
    h_gpu_hs = neb_mh * 1e6
    numerator = h_gpu_hs * reward_neb * 86400.0 * neb_usd * fee_mult
    power_delta_usd = compute_power_delta_usd_day(power_delta_w, elec_usd_kwh)
    effective_prl_usd_day = pearl_net_usd_day + power_delta_usd
    if effective_prl_usd_day <= 0.0:
        # Electricity savings alone exceed Pearl revenue -> NEB always wins if price > 0
        return float("inf")
    return numerator / effective_prl_usd_day


def compute_neb_usd_day_at_diff(
    neb_mh: float,
    difficulty: float,
    reward_neb: float,
    neb_usd: float,
    neb_fee: float,
) -> float:
    """Expected net NEB USD/day at a given network difficulty."""
    if neb_mh <= 0.0 or difficulty <= 0.0 or reward_neb <= 0.0 or neb_usd <= 0.0:
        return 0.0
    h_gpu_hs = neb_mh * 1e6
    return (h_gpu_hs * 86400.0 / difficulty) * reward_neb * neb_usd * max(0.0, 1.0 - neb_fee)


def compute_prefork_eval(
    market: MarketSnapshot,
    neb_snap: NebNetworkSnapshot,
    prefork_neb_mh: float,
    pause_mode: str,
    neb_fee: float = DEFAULT_NEB_FEE,
) -> Optional[Dict[str, float]]:
    """Pre-30420 dual-mining profitability evaluation matching `profit_guard.py`."""
    if market.prl_usd_day <= 0.0 or market.neb_usd <= 0.0 or prefork_neb_mh <= 0.0:
        return None
    if neb_snap.pps_units_per_hs_day is not None and neb_snap.pps_units_per_hs_day > 0.0:
        # Exact formula from /root/neb_tess_v3_oss/profit_guard.py line 103
        neb_per_mh_day = (neb_snap.pps_units_per_hs_day * 1e6 / NEB_ATOMIC_UNITS) * (0.99 / 0.97)
        neb_full_usd_day = prefork_neb_mh * neb_per_mh_day * market.neb_usd
    elif neb_snap.difficulty > 0.0:
        neb_full_usd_day = compute_neb_usd_day_at_diff(
            prefork_neb_mh, neb_snap.difficulty, neb_snap.reward_neb, market.neb_usd, neb_fee
        )
    else:
        return None

    loss = LOSS_BY_MODE.get(pause_mode, 0.03)
    neb_ratio = NEB_RATIO_BY_MODE.get(pause_mode, 1.0)
    neb_usd_day = neb_full_usd_day * neb_ratio
    dual_usd_day = market.prl_usd_day * (1.0 - loss) + neb_usd_day
    net_gain_pct = ((dual_usd_day - market.prl_usd_day) / market.prl_usd_day) * 100.0
    return {
        "prl_usd": market.prl_usd,
        "neb_usd": market.neb_usd,
        "prl_usd_day": market.prl_usd_day,
        "neb_usd_day": neb_usd_day,
        "dual_usd_day": dual_usd_day,
        "net_gain_pct": net_gain_pct,
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class GuardLogger:
    def __init__(self, log_path: Optional[str], write_file: bool = True) -> None:
        self.log_path = log_path
        self.write_file = write_file and bool(log_path)

    def log(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if self.write_file and self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError:
                pass


# ---------------------------------------------------------------------------
# HTTP Telemetry Client with Caching, HeroMiners Fallback & Backoff
# ---------------------------------------------------------------------------
def default_fetch_json(url: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "profit-guard-v110/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


class TelemetryClient:
    """Resilient telemetry client for NEB (5s) and Pearl/Price market data (60s)."""

    def __init__(
        self,
        config: GuardConfig,
        logger: GuardLogger,
        fetcher: Optional[Callable[[str, float], dict]] = None,
    ) -> None:
        self.cfg = config
        self.logger = logger
        self.fetcher = (
            fetcher
            if fetcher is not None
            else (lambda url, timeout: default_fetch_json(url, timeout))
        )

        self.last_neb: Optional[NebNetworkSnapshot] = None
        self.last_market: Optional[MarketSnapshot] = None
        self.last_market_attempt: float = -1e18

        self.innovlab_fail_streak: int = 0
        self.innovlab_ok_streak: int = 0
        self.innovlab_backoff_until: float = 0.0

        self.all_neb_fail_since: Optional[float] = None
        self.all_neb_fail_streak: int = 0

    def _parse_innovlab(self, data: dict, now: float) -> NebNetworkSnapshot:
        net = data.get("network") or {}
        pool = data.get("pool") or {}
        height = int(net["height"])
        difficulty = float(net["difficulty"])
        raw_rew = net.get("reward_to_miners")
        if raw_rew is not None and float(raw_rew) > 0.0:
            val = float(raw_rew)
            reward_neb = val / NEB_ATOMIC_UNITS if val > 1e4 else val
        else:
            reward_neb = DEFAULT_NEB_BLOCK_REWARD

        pps_units = net.get("pps_units_per_hs_day")
        pps_val = float(pps_units) if pps_units is not None else None

        # Detect PPS paused / disabled signals from InnovLab pool stats
        pps_enabled = True
        if pool.get("pps_enabled") is False:
            pps_enabled = False
        if pool.get("pps_paused") is True:
            pps_enabled = False
        if pool.get("payouts_enabled") is False:
            pps_enabled = False

        fee_pps_pct = pool.get("fee_pps_pct")
        pool_fee_pps = (float(fee_pps_pct) / 100.0) if fee_pps_pct is not None else None

        return NebNetworkSnapshot(
            height=height,
            difficulty=difficulty,
            reward_neb=reward_neb,
            pps_units_per_hs_day=pps_val,
            pps_enabled=pps_enabled,
            pool_fee_pps=pool_fee_pps,
            source="innovlab",
            fetched_at=now,
        )

    def _parse_herominers_neb(self, data: dict, now: float) -> NebNetworkSnapshot:
        net = data.get("network") or {}
        height = int(net["height"])
        difficulty = float(net["difficulty"])
        reward_neb = DEFAULT_NEB_BLOCK_REWARD
        try:
            lb = data.get("lastblock") or {}
            cfg = data.get("config") or {}
            if lb.get("reward") and cfg.get("coinUnits"):
                r = float(lb["reward"]) / float(cfg["coinUnits"])
                if 1.0 <= r <= 100.0:
                    reward_neb = r
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        return NebNetworkSnapshot(
            height=height,
            difficulty=difficulty,
            reward_neb=reward_neb,
            pps_units_per_hs_day=None,
            pps_enabled=True,
            pool_fee_pps=None,
            source="herominers",
            fetched_at=now,
        )

    def poll_neb_stats(self, now: float) -> Optional[NebNetworkSnapshot]:
        """Poll InnovLab every 5s with clean backoff & HeroMiners fallback."""
        snap: Optional[NebNetworkSnapshot] = None

        # Try InnovLab primary unless currently in short backoff window
        if now >= self.innovlab_backoff_until:
            try:
                raw = self.fetcher(INNOVLAB_STATS_URL, 6.0)
                snap = self._parse_innovlab(raw, now)
                self.innovlab_fail_streak = 0
                self.innovlab_ok_streak += 1
                self.innovlab_backoff_until = 0.0
            except Exception as exc:
                self.innovlab_fail_streak += 1
                self.innovlab_ok_streak = 0
                backoff_s = min(30.0, self.cfg.neb_poll_s * (2 ** min(self.innovlab_fail_streak - 1, 3)))
                self.innovlab_backoff_until = now + backoff_s
                self.logger.log(
                    f"WARN InnovLab stats poll failed (streak={self.innovlab_fail_streak}, "
                    f"backoff={backoff_s:.0f}s): {exc}"
                )

        # HeroMiners fallback whenever InnovLab failed or is in backoff
        if snap is None:
            try:
                raw_hm = self.fetcher(HEROMINERS_NEB_STATS_URL, 6.0)
                snap = self._parse_herominers_neb(raw_hm, now)
            except Exception as exc:
                self.logger.log(f"WARN HeroMiners NEB fallback poll failed: {exc}")

        if snap is not None:
            self.last_neb = snap
            self.all_neb_fail_since = None
            self.all_neb_fail_streak = 0
            return snap

        # Both NEB APIs failed
        self.all_neb_fail_streak += 1
        if self.all_neb_fail_since is None:
            self.all_neb_fail_since = now
        return self.last_neb

    def neb_outage_duration_s(self, now: float) -> float:
        if self.all_neb_fail_since is None:
            return 0.0
        return max(0.0, now - self.all_neb_fail_since)

    def _fresh_market(self, now: float) -> Optional[MarketSnapshot]:
        if self.last_market and now - self.last_market.fetched_at <= MAX_MARKET_AGE_S:
            return self.last_market
        return None

    def poll_market(self, now: float, force: bool = False) -> Optional[MarketSnapshot]:
        """Fetch Pearl stats & P_PRL / P_NEB every 60s, caching safely on error."""
        if (
            not force
            and self.last_market is not None
            and (now - self.last_market_attempt) < self.cfg.market_poll_s
        ):
            return self._fresh_market(now)

        self.last_market_attempt = now
        try:
            hp = self.fetcher(HEROMINERS_PEARL_STATS_URL, 10.0)
            prl_net_hs = float(hp["network"]["networkHashps"])
            prl_rew = float(hp["lastblock"]["reward"]) / float(hp["config"]["coinUnits"])
            prl_bt = float(
                hp["network"].get("difficultyTarget")
                or hp["config"]["coinDifficultyTarget"]
            )
            prl_usd = float(hp["charts"]["price"][-1][1])
            prl_usd_day = compute_pearl_usd_day(
                self.cfg.pearl_th,
                prl_net_hs,
                prl_rew,
                prl_bt,
                prl_usd,
                self.cfg.pearl_fee,
                self.cfg.pearl_dev_fee,
            )

            neb_usd: Optional[float] = None
            src = "herominers"
            price_time = now
            try:
                hn = self.fetcher(HEROMINERS_NEB_STATS_URL, 8.0)
                neb_usd = float(hn["charts"]["price"][-1][1])
            except Exception:
                try:
                    cg = self.fetcher(COINGECKO_NEB_PRICE_URL, 8.0)
                    neb_usd = float(cg["neural-engine-byte"]["usd"])
                    src = "coingecko"
                except Exception:
                    cached = self._fresh_market(now)
                    if cached is not None:
                        neb_usd = cached.neb_usd
                        price_time = cached.fetched_at
                        src = "cached-neb-price"
                    else:
                        raise

            if not all(math.isfinite(x) and x > 0 for x in (neb_usd, prl_usd_day)):
                raise ValueError(f"invalid market values prl_usd_day={prl_usd_day} neb_usd={neb_usd}")

            snap = MarketSnapshot(
                prl_usd=prl_usd,
                neb_usd=neb_usd,
                prl_net_hs=prl_net_hs,
                prl_rew=prl_rew,
                prl_bt=prl_bt,
                prl_usd_day=prl_usd_day,
                fetched_at=price_time,
                source=src,
            )
            self.last_market = snap
            return snap
        except Exception as exc:
            self.logger.log(
                f"WARN market poll failed (using cached={self._fresh_market(now) is not None}): {exc}"
            )
            return self._fresh_market(now)


# ---------------------------------------------------------------------------
# Deterministic Cutover + ASERT Dip-Sniper State Machine
# ---------------------------------------------------------------------------
class ProfitGuardController:
    """Pure, deterministic state machine for Pre-30420 -> 30420 -> ASERT Dip-Sniper."""

    def __init__(self, config: GuardConfig) -> None:
        self.cfg = config
        self.phase: str = "PREFORK"
        self.fork_reached: bool = False
        self.mode: str = "PURE"  # "PURE" | "PREFORK_DUAL" | "POSTFORK_NEB"
        self.pause_mode: str = config.pause_mode
        self.initialized: bool = False

        self.last_switch_ts: float = -1e18
        self.market_available = False
        self.last_prefork_eval_ts: float = -1e18
        self.prefork_up_streak: int = 0
        self.prefork_down_streak: int = 0

        self.use_failover: bool = False
        self.crash_count: int = 0
        self.crash_cooldown_until: float = 0.0

    def active_neb_fee(self) -> float:
        return self.cfg.neb_failover_fee if self.use_failover else self.cfg.neb_fee

    def _update_failover_state(
        self,
        neb_snap: Optional[NebNetworkSnapshot],
        innovlab_fail_streak: int,
        innovlab_ok_streak: int,
        stratum_unhealthy: bool,
    ) -> None:
        if not self.cfg.neb_failover_pools:
            self.use_failover = False
            return

        pps_paused = (
            neb_snap is not None
            and neb_snap.source == "innovlab"
            and not neb_snap.pps_enabled
        )
        primary_down = (
            innovlab_fail_streak >= self.cfg.failover_api_threshold
            or pps_paused
            or stratum_unhealthy
        )
        if primary_down:
            self.use_failover = True
        elif (
            self.use_failover
            and not stratum_unhealthy
            and not pps_paused
            and innovlab_ok_streak >= self.cfg.failback_api_threshold
        ):
            self.use_failover = False

    def handle_health_failure(self, now: float, reason: str, fatal: bool = False) -> str:
        """Apply worker -> nopause -> PURE fallback on CUDA error or worker crash."""
        if fatal:
            self.mode = "PURE"
            self.last_switch_ts = now
            self.crash_cooldown_until = now + self.cfg.crash_cooldown_s
            return f"FALLBACK_PURE_FATAL ({reason})"

        if self.pause_mode == "worker":
            self.pause_mode = "nopause"
            return f"FALLBACK_NOPAUSE ({reason})"

        self.crash_count += 1
        self.mode = "PURE"
        self.last_switch_ts = now
        self.crash_cooldown_until = now + self.cfg.crash_cooldown_s
        return f"FALLBACK_PURE_COOLDOWN ({reason}, crashes={self.crash_count})"

    def record_neb_crash(self, now: float, returncode: Optional[int]) -> str:
        """Handle unexpected miner exit."""
        if returncode == 2:
            # main_combined.cpp returns 2 on fatal dataset_hash mismatch
            return self.handle_health_failure(now, f"fatal exit rc={returncode}", fatal=True)
        self.crash_count += 1
        if self.crash_count >= self.cfg.max_neb_crashes:
            if self.pause_mode == "worker":
                self.pause_mode = "nopause"
                self.crash_count = 0
                return f"CRASH_FALLBACK_NOPAUSE (rc={returncode})"
            self.mode = "PURE"
            self.last_switch_ts = now
            self.crash_cooldown_until = now + self.cfg.crash_cooldown_s
            self.crash_count = 0
            return f"CRASH_FALLBACK_PURE (rc={returncode})"
        return f"RESTART_NEB (rc={returncode}, crash={self.crash_count}/{self.cfg.max_neb_crashes})"

    def step(
        self,
        neb_snap: Optional[NebNetworkSnapshot],
        market_snap: Optional[MarketSnapshot],
        now: float,
        innovlab_fail_streak: int = 0,
        innovlab_ok_streak: int = 0,
        all_api_down_s: float = 0.0,
        stratum_unhealthy: bool = False,
    ) -> Decision:
        """Advance controller by one tick and return target state & diagnostics."""
        self._update_failover_state(
            neb_snap, innovlab_fail_streak, innovlab_ok_streak, stratum_unhealthy
        )

        # 1. Detect Block 30,420 Cutover (latched once reached to ignore lagging APIs)
        cutover_triggered = False
        if neb_snap is not None and neb_snap.height >= self.cfg.fork_height:
            if not self.fork_reached:
                self.fork_reached = True
                self.phase = "POSTFORK"
                cutover_triggered = True
                self.prefork_up_streak = 0
                self.prefork_down_streak = 0
                # Always reset hold timer at exact fork boundary for instant shock-trap/dip decision
                self.last_switch_ts = -1e18
                if self.mode == "PREFORK_DUAL":
                    # Immediately stop pre-fork neb-tess-miner and enter Pure Pearl
                    self.mode = "PURE"

        # An expired price overrides the hold timer and warm standby in auto mode.
        self.market_available = market_snap is not None
        if not self.market_available and not self.cfg.force_mode:
            if self.mode != "PURE":
                self.last_switch_ts = now
            self.mode = "PURE"
            self.prefork_up_streak = self.prefork_down_streak = 0
            return Decision(self.phase, "PURE", "market unavailable or stale -> fail-safe PURE",
                            use_failover=self.use_failover, cutover_triggered=cutover_triggered)

        # 2. Pre-30420 Legacy Auto +5% / <+3% Logic
        if not self.fork_reached:
            self.phase = "PREFORK"
            return self._step_prefork(neb_snap, market_snap, now)

        # 3. Post-30420 ASERT Difficulty Dip-Sniper Mode
        self.phase = "POSTFORK"
        return self._step_postfork(
            neb_snap,
            market_snap,
            now,
            all_api_down_s=all_api_down_s,
            cutover_triggered=cutover_triggered,
        )

    def _step_prefork(
        self,
        neb_snap: Optional[NebNetworkSnapshot],
        market_snap: Optional[MarketSnapshot],
        now: float,
    ) -> Decision:
        force = self.cfg.force_mode.upper()
        if force == "PURE":
            self.mode = "PURE"
            self.initialized = True
            return Decision("PREFORK", "PURE", "forced PURE", use_failover=self.use_failover)
        if force in ("DUAL", "NEB"):
            self.mode = "PREFORK_DUAL"
            self.initialized = True
            return Decision(
                "PREFORK", "PREFORK_DUAL", f"forced {force}", use_failover=self.use_failover
            )

        if now < self.crash_cooldown_until:
            self.mode = "PURE"
            return Decision("PREFORK", "PURE", "crash cooldown active", use_failover=self.use_failover)

        if neb_snap is None or market_snap is None:
            return Decision(
                "PREFORK",
                self.mode,
                "telemetry unavailable -> holding state",
                use_failover=self.use_failover,
            )

        due = (not self.initialized) or ((now - self.last_prefork_eval_ts) >= self.cfg.prefork_check_s)
        ev = compute_prefork_eval(
            market_snap, neb_snap, self.cfg.prefork_neb_mh, self.pause_mode, self.active_neb_fee()
        )
        if ev is None:
            return Decision(
                "PREFORK",
                self.mode,
                "prefork eval invalid -> holding state",
                use_failover=self.use_failover,
            )

        gain = ev["net_gain_pct"]
        if not self.initialized:
            self.initialized = True
            self.last_prefork_eval_ts = now
            if gain >= PREFORK_ENTER_GAIN_PCT:
                self.mode = "PREFORK_DUAL"
                self.last_switch_ts = now
                reason = f"prefork init net_gain={gain:+.2f}% >= +{PREFORK_ENTER_GAIN_PCT:.1f}%"
            else:
                self.mode = "PURE"
                reason = f"prefork init net_gain={gain:+.2f}% < +{PREFORK_ENTER_GAIN_PCT:.1f}%"
            return Decision(
                "PREFORK",
                self.mode,
                reason,
                prefork_gain_pct=gain,
                use_failover=self.use_failover,
            )

        if not due:
            return Decision(
                "PREFORK",
                self.mode,
                f"prefork steady net_gain={gain:+.2f}%",
                prefork_gain_pct=gain,
                use_failover=self.use_failover,
            )

        self.last_prefork_eval_ts = now
        if self.mode == "PURE":
            if gain >= PREFORK_ENTER_GAIN_PCT:
                self.prefork_up_streak += 1
                self.prefork_down_streak = 0
                if self.prefork_up_streak >= PREFORK_STREAK_REQUIRED:
                    self.prefork_up_streak = 0
                    self.mode = "PREFORK_DUAL"
                    self.last_switch_ts = now
                    reason = f"prefork PURE->DUAL net_gain={gain:+.2f}%"
                else:
                    reason = (
                        f"prefork PURE->DUAL streak={self.prefork_up_streak}/"
                        f"{PREFORK_STREAK_REQUIRED} gain={gain:+.2f}%"
                    )
            else:
                self.prefork_up_streak = 0
                reason = f"prefork stay PURE net_gain={gain:+.2f}%"
        else:
            if gain < PREFORK_EXIT_GAIN_PCT:
                self.prefork_down_streak += 1
                self.prefork_up_streak = 0
                if self.prefork_down_streak >= PREFORK_STREAK_REQUIRED:
                    self.prefork_down_streak = 0
                    self.mode = "PURE"
                    self.last_switch_ts = now
                    reason = f"prefork DUAL->PURE net_gain={gain:+.2f}%"
                else:
                    reason = (
                        f"prefork DUAL->PURE streak={self.prefork_down_streak}/"
                        f"{PREFORK_STREAK_REQUIRED} gain={gain:+.2f}%"
                    )
            else:
                self.prefork_down_streak = 0
                reason = f"prefork stay DUAL net_gain={gain:+.2f}%"

        return Decision(
            "PREFORK",
            self.mode,
            reason,
            prefork_gain_pct=gain,
            use_failover=self.use_failover,
        )

    def _step_postfork(
        self,
        neb_snap: Optional[NebNetworkSnapshot],
        market_snap: Optional[MarketSnapshot],
        now: float,
        all_api_down_s: float,
        cutover_triggered: bool,
    ) -> Decision:
        force = self.cfg.force_mode.upper()
        if force == "PURE":
            self.mode = "PURE"
            self.initialized = True
            return Decision(
                "POSTFORK",
                "PURE",
                "forced PURE",
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )
        if force in ("DUAL", "NEB"):
            self.mode = "POSTFORK_NEB"
            self.initialized = True
            return Decision(
                "POSTFORK",
                "POSTFORK_NEB",
                f"forced {force}",
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )

        if now < self.crash_cooldown_until:
            self.mode = "PURE"
            return Decision(
                "POSTFORK",
                "PURE",
                f"health cooldown ({self.crash_cooldown_until - now:.0f}s left)",
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )

        # Prolonged total API outage -> never mine NEB blind
        if all_api_down_s >= self.cfg.api_outage_exit_s:
            if self.mode != "PURE":
                self.mode = "PURE"
                self.last_switch_ts = now
            return Decision(
                "POSTFORK",
                "PURE",
                f"API outage {all_api_down_s:.0f}s >= {self.cfg.api_outage_exit_s:.0f}s -> fail-safe PURE",
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )

        if neb_snap is None or market_snap is None:
            return Decision(
                "POSTFORK",
                self.mode,
                "awaiting telemetry -> holding state",
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )

        d_be = compute_breakeven_difficulty(
            neb_mh=self.cfg.neb_mh,
            reward_neb=neb_snap.reward_neb,
            neb_usd=market_snap.neb_usd,
            neb_fee=self.active_neb_fee(),
            pearl_net_usd_day=market_snap.prl_usd_day,
            power_delta_w=self.cfg.power_delta_w,
            elec_usd_kwh=self.cfg.elec_usd_kwh,
        )
        if d_be <= 0.0 or neb_snap.difficulty <= 0.0:
            if self.mode != "PURE":
                self.mode = "PURE"
                self.last_switch_ts = now
            return Decision(
                "POSTFORK",
                "PURE",
                "invalid D_be or difficulty -> fail-safe PURE",
                d_be=d_be,
                use_failover=self.use_failover,
                cutover_triggered=cutover_triggered,
            )

        enter_diff = d_be / self.cfg.enter_edge
        exit_diff = d_be / self.cfg.exit_edge
        cur_d = neb_snap.difficulty
        edge_pct = ((d_be / cur_d) - 1.0) * 100.0 if math.isfinite(d_be) else 9999.0

        # Ensure pre-fork mode cannot survive past block 30,420
        if self.mode == "PREFORK_DUAL":
            self.mode = "PURE"
            self.last_switch_ts = -1e18

        hold_elapsed = now - self.last_switch_ts
        can_switch = (not self.initialized) or (hold_elapsed >= self.cfg.min_hold_s)
        self.initialized = True
        held_by_min_hold = False

        if self.mode == "PURE":
            if cur_d < enter_diff:
                if can_switch:
                    self.mode = "POSTFORK_NEB"
                    self.last_switch_ts = now
                    reason = (
                        f"ASERT DIP ENTER: h={neb_snap.height} D={cur_d/1e9:.2f}G "
                        f"< enter={enter_diff/1e9:.2f}G (D_be={d_be/1e9:.2f}G, edge={edge_pct:+.2f}%)"
                    )
                else:
                    held_by_min_hold = True
                    reason = (
                        f"ASERT dip detected but min-hold active "
                        f"({hold_elapsed:.1f}s/{self.cfg.min_hold_s:.1f}s)"
                    )
            else:
                if cutover_triggered:
                    reason = (
                        f"CUTOVER h={neb_snap.height} >= {self.cfg.fork_height}: "
                        f"shock-trap guard PURE Pearl (D={cur_d/1e9:.2f}G >= enter={enter_diff/1e9:.2f}G)"
                    )
                else:
                    reason = (
                        f"PURE Pearl: h={neb_snap.height} D={cur_d/1e9:.2f}G "
                        f">= enter={enter_diff/1e9:.2f}G (D_be={d_be/1e9:.2f}G, edge={edge_pct:+.2f}%)"
                    )
        else:  # POSTFORK_NEB
            if cur_d > exit_diff:
                if can_switch:
                    self.mode = "PURE"
                    self.last_switch_ts = now
                    reason = (
                        f"ASERT REBOUND EXIT: h={neb_snap.height} D={cur_d/1e9:.2f}G "
                        f"> exit={exit_diff/1e9:.2f}G (D_be={d_be/1e9:.2f}G, edge={edge_pct:+.2f}%)"
                    )
                else:
                    held_by_min_hold = True
                    reason = (
                        f"ASERT rebound detected but min-hold active "
                        f"({hold_elapsed:.1f}s/{self.cfg.min_hold_s:.1f}s)"
                    )
            else:
                reason = (
                    f"HOLD NEB: h={neb_snap.height} D={cur_d/1e9:.2f}G "
                    f"<= exit={exit_diff/1e9:.2f}G (D_be={d_be/1e9:.2f}G, edge={edge_pct:+.2f}%)"
                )

        asert_max_diff_gh = 0.0
        if self.mode == "POSTFORK_NEB" and math.isfinite(exit_diff):
            asert_max_diff_gh = exit_diff / 1e9
        elif self.mode == "PURE" and self.cfg.neb_keep_warm:
            asert_max_diff_gh = 0.0001

        return Decision(
            phase="POSTFORK",
            target_mode=self.mode,
            reason=reason,
            d_be=d_be,
            enter_diff=enter_diff,
            exit_diff=exit_diff,
            edge_pct=edge_pct,
            use_failover=self.use_failover,
            held_by_min_hold=held_by_min_hold,
            cutover_triggered=cutover_triggered,
            asert_max_diff_gh=asert_max_diff_gh,
        )


# ---------------------------------------------------------------------------
# Command Builders (exact compatibility with peakminer, neb-tess-miner, neb-combined-miner)
# ---------------------------------------------------------------------------
def build_pearl_cmd(cfg: GuardConfig) -> List[str]:
    cmd = [cfg.peak_bin, "-c", "pearl"]
    for pool in cfg.pearl_pools:
        cmd.extend(["-o", pool])
    cmd.extend([
        "-u", cfg.pearl_wallet,
        "--keepalive",
        "-d", str(cfg.gpu_id),
        "-i", "15",
        "--no-color",
        "--no-tips",
        "-a", str(cfg.pearl_api_port),
        "-f", cfg.peak_log,
    ])
    if cfg.pearl_miner == "pqminer-v3-hop":
        if cfg.pearl_api_key:
            cmd.extend(["--api-key", cfg.pearl_api_key])
        if cfg.pearl_ctl_sock:
            cmd.extend(["--ctl-sock", cfg.pearl_ctl_sock])
    return cmd


def strip_pool_scheme(pool: str) -> str:
    """Strip URL scheme (e.g. tls://, stratum+ssl://) for pre-fork neb-tess-miner."""
    for prefix in (
        "stratum+tls://",
        "stratum+ssl://",
        "stratum+tcp://",
        "tls://",
        "ssl://",
        "tcp://",
    ):
        if pool.lower().startswith(prefix):
            return pool[len(prefix) :]
    if "://" in pool:
        return pool.split("://", 1)[1]
    return pool


def build_prefork_neb_cmd(cfg: GuardConfig, pause_mode: str, use_failover: bool = False) -> List[str]:
    pools = cfg.neb_failover_pools if (use_failover and cfg.neb_failover_pools) else cfg.neb_pools
    wallet = (
        cfg.neb_failover_wallet
        if (use_failover and cfg.neb_failover_wallet)
        else cfg.neb_wallet
    )
    cmd = [cfg.prefork_bin, "--dataset", cfg.dataset_path]
    for pool in pools:
        cmd.extend(["--pool", strip_pool_scheme(pool)])
    cmd.extend([
        "--wallet", wallet,
        "--gpu", str(cfg.gpu_id),
        "--mode", "fused",
        "--pause-mode", pause_mode,
        "--pearl-proc-name", cfg.pearl_proc_name,
    ])
    if pause_mode == "api":
        cmd.extend(["--pearl-api-port", str(cfg.pearl_api_port)])
        if cfg.pearl_api_key:
            cmd.extend(["--pearl-api-key", cfg.pearl_api_key])
    return cmd


def build_combined_neb_cmd(
    cfg: GuardConfig,
    pause_mode: str,
    use_failover: bool = False,
    asert_max_diff_gh: float = 0.0,
) -> List[str]:
    pools = cfg.neb_failover_pools if (use_failover and cfg.neb_failover_pools) else cfg.neb_pools
    wallet = (
        cfg.neb_failover_wallet
        if (use_failover and cfg.neb_failover_wallet)
        else cfg.neb_wallet
    )
    password = (
        cfg.neb_failover_password
        if (use_failover and cfg.neb_failover_pools)
        else cfg.neb_password
    )
    cmd = [cfg.combined_bin, "--dataset", cfg.dataset_path]
    for pool in pools:
        cmd.extend(["--pool", pool])
    cmd.extend([
        "--wallet", wallet,
        "--password", password,
        "--gpu", str(cfg.gpu_id),
        "--strategy", cfg.strategy,
        "--pause-mode", pause_mode,
        "--pearl-proc-name", cfg.pearl_proc_name,
    ])
    if asert_max_diff_gh > 0.0 and math.isfinite(asert_max_diff_gh):
        cmd.extend(["--asert-max-diff", f"{asert_max_diff_gh:.4f}"])
    if pause_mode == "api":
        cmd.extend(["--pearl-api-port", str(cfg.pearl_api_port)])
        if cfg.pearl_api_key:
            cmd.extend(["--pearl-api-key", cfg.pearl_api_key])
    return cmd


def send_pearl_api_resume(api_port: int, api_key: str = "", timeout: float = 1.5) -> bool:
    """Best-effort HTTP POST /control/resume so API-paused Pearl miners never stay paused."""
    if api_port <= 0:
        return False
    url = f"http://127.0.0.1:{api_port}/control/resume"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Process & Health Supervisor (Linux/WSL2 live + safe dry-run)
# ---------------------------------------------------------------------------
def find_peak_worker_pids(sup_pid: int, proc_name: str = "peakminer") -> Set[int]:
    workers: Set[int] = set()
    if not os.path.isdir("/proc"):
        return workers
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == sup_pid:
                continue
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8", errors="ignore") as fh:
                    s = fh.read()
                rp = s.rfind(")")
                lp = s.find("(")
                if rp <= lp:
                    continue
                comm = s[lp + 1 : rp]
                if comm != proc_name:
                    continue
                parts = s[rp + 2 :].split()
                if len(parts) >= 2 and int(parts[1]) == sup_pid:
                    workers.add(pid)
            except OSError:
                continue
    except OSError:
        pass
    return workers


def read_new_text(path: str, pos: int) -> Tuple[str, int]:
    if not os.path.exists(path):
        return "", pos
    try:
        sz = os.path.getsize(path)
    except OSError:
        return "", pos
    if sz <= pos:
        return "", sz if sz < pos else pos
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            fh.seek(pos)
            txt = fh.read()
            return txt, fh.tell()
    except OSError:
        return "", pos


def kill_proc_group(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(30):
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


class ProcessManager:
    """Supervises PeakMiner (24/7) and active NEB miner (prefork or v1.1.0 combined)."""

    def __init__(self, cfg: GuardConfig, logger: GuardLogger) -> None:
        self.cfg = cfg
        self.logger = logger

        self.pearl_proc: Optional[subprocess.Popen] = None
        self.pearl_boot_fh = None
        self.peak_workers: Set[int] = set()
        self.peak_log_pos: int = 0

        self.neb_proc: Optional[subprocess.Popen] = None
        self.neb_log_fh = None
        self.neb_log_pos: int = 0
        self.active_neb_kind: str = ""  # "", "PREFORK_DUAL", "POSTFORK_NEB"
        self.active_neb_pause_mode: str = ""
        self.active_neb_failover: bool = False
        self.active_neb_asert_max_diff_gh: float = 0.0
        self.active_neb_warm_yield: bool = False

        self.stratum_bad_since: Optional[float] = None

    def resume_pearl_workers(self) -> None:
        if self.cfg.dry_run:
            return
        if (
            self.cfg.pause_mode == "api"
            or self.active_neb_pause_mode == "api"
            or self.cfg.pearl_miner == "pqminer-v3-hop"
        ):
            send_pearl_api_resume(self.cfg.pearl_api_port, self.cfg.pearl_api_key)
        if not hasattr(signal, "SIGCONT"):
            return
        if (
            self.pearl_proc is not None
            and hasattr(self.pearl_proc, "poll")
            and self.pearl_proc.poll() is None
        ):
            self.peak_workers = find_peak_worker_pids(self.pearl_proc.pid, self.cfg.pearl_proc_name)
        else:
            self.peak_workers.clear()
        for w in list(self.peak_workers):
            try:
                os.kill(w, signal.SIGCONT)
            except OSError:
                pass

    def ensure_pearl_running(self) -> None:
        if self.cfg.dry_run:
            if self.pearl_proc is None:
                self.logger.log(f"[DRY-RUN] WOULD START PEARL: {' '.join(build_pearl_cmd(self.cfg))}")
                self.pearl_proc = True  # type: ignore[assignment]
            return

        if self.pearl_proc is not None and self.pearl_proc.poll() is None:
            return
        if self.pearl_boot_fh is not None:
            try:
                self.pearl_boot_fh.close()
            except Exception:
                pass
        try:
            os.remove(self.cfg.peak_log)
        except FileNotFoundError:
            pass
        self.peak_log_pos = 0
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        self.pearl_boot_fh = open(self.cfg.peak_boot_log, "w", encoding="utf-8")
        self.pearl_proc = subprocess.Popen(
            build_pearl_cmd(self.cfg),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.pearl_boot_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        for _ in range(10):
            time.sleep(0.35)
            self.peak_workers = find_peak_worker_pids(self.pearl_proc.pid, self.cfg.pearl_proc_name)
            if self.peak_workers:
                break
        self.logger.log(
            f"PEARL started sup_pid={self.pearl_proc.pid} workers={sorted(self.peak_workers)}"
        )

    def stop_pearl(self) -> None:
        if self.cfg.dry_run:
            self.logger.log("[DRY-RUN] WOULD STOP PEARL")
            self.pearl_proc = None
            return
        kill_proc_group(self.pearl_proc)
        self.pearl_proc = None
        self.peak_workers = set()
        if self.pearl_boot_fh is not None:
            try:
                self.pearl_boot_fh.close()
            except Exception:
                pass
            self.pearl_boot_fh = None

    def stop_neb(self) -> None:
        if self.cfg.dry_run:
            if self.active_neb_kind:
                self.logger.log(
                    f"[DRY-RUN] WOULD STOP NEB ({self.active_neb_kind}) + resume Pearl"
                )
            self.active_neb_kind = ""
            self.active_neb_pause_mode = ""
            self.active_neb_failover = False
            self.active_neb_asert_max_diff_gh = 0.0
            self.active_neb_warm_yield = False
            self.stratum_bad_since = None
            return

        prev_pause_mode = self.active_neb_pause_mode
        kill_proc_group(self.neb_proc)
        self.neb_proc = None
        if self.neb_log_fh is not None:
            try:
                self.neb_log_fh.close()
            except Exception:
                pass
            self.neb_log_fh = None
        self.active_neb_kind = ""
        self.active_neb_pause_mode = prev_pause_mode
        self.active_neb_failover = False
        self.active_neb_asert_max_diff_gh = 0.0
        self.active_neb_warm_yield = False
        self.stratum_bad_since = None
        self.resume_pearl_workers()
        self.active_neb_pause_mode = ""

    def start_neb(
        self,
        kind: str,
        pause_mode: str,
        use_failover: bool,
        asert_max_diff_gh: float = 0.0,
        warm_yield: bool = False,
    ) -> None:
        """Start either `PREFORK_DUAL` (`neb-tess-miner`) or `POSTFORK_NEB` (`neb-combined-miner`)."""
        self.stop_neb()
        cmd = (
            build_combined_neb_cmd(
                self.cfg,
                pause_mode,
                use_failover=use_failover,
                asert_max_diff_gh=asert_max_diff_gh,
            )
            if kind == "POSTFORK_NEB"
            else build_prefork_neb_cmd(self.cfg, pause_mode, use_failover=use_failover)
        )
        tier = "FAILOVER" if use_failover else "PRIMARY"
        if self.cfg.dry_run:
            self.active_neb_kind = kind
            self.active_neb_pause_mode = pause_mode
            self.active_neb_failover = use_failover
            self.active_neb_asert_max_diff_gh = asert_max_diff_gh
            self.active_neb_warm_yield = warm_yield
            self.logger.log(
                f"[DRY-RUN] WOULD START {kind} ({tier}, pause_mode={pause_mode}, "
                f"warm_yield={warm_yield}): {' '.join(cmd)}"
            )
            return

        try:
            os.remove(self.cfg.neb_log)
        except FileNotFoundError:
            pass
        self.neb_log_pos = 0
        if os.path.exists(self.cfg.peak_log):
            self.peak_log_pos = os.path.getsize(self.cfg.peak_log)
        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if pause_mode == "worker":
            if self.pearl_proc is None or self.pearl_proc.poll() is not None:
                self.logger.log("WARN Pearl session unavailable, deferring NEB start")
                return
            # Pearl is launched with start_new_session=True. Both NEB engines
            # must restrict worker discovery to this guard's Pearl session.
            env["PQMINER_PEARL_SID"] = str(self.pearl_proc.pid)
        self.neb_log_fh = open(self.cfg.neb_log, "a", encoding="utf-8", buffering=1)
        self.neb_proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.neb_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.active_neb_kind = kind
        self.active_neb_pause_mode = pause_mode
        self.active_neb_failover = use_failover
        self.active_neb_asert_max_diff_gh = asert_max_diff_gh
        self.active_neb_warm_yield = warm_yield
        self.stratum_bad_since = None
        self.logger.log(
            f"NEB started kind={kind} pid={self.neb_proc.pid} tier={tier} "
            f"pause_mode={pause_mode} asert_max_diff={asert_max_diff_gh:.2f}G warm_yield={warm_yield}"
        )

    def check_health(self, now: float) -> Tuple[bool, bool, str, bool]:
        """Inspect logs and worker PIDs.

        Returns `(healthy, fatal, reason, stratum_unhealthy)`.
        """
        if self.cfg.dry_run:
            return True, False, "", False

        ptxt, self.peak_log_pos = read_new_text(self.cfg.peak_log, self.peak_log_pos)
        ntxt, self.neb_log_pos = read_new_text(self.cfg.neb_log, self.neb_log_pos)

        for marker in FATAL_LOG_MARKERS:
            if marker in ntxt:
                return False, True, f"neb log fatal marker '{marker}'", False

        for marker in CUDA_BAD_MARKERS:
            if marker in ptxt or marker in ntxt:
                return False, False, f"CUDA marker '{marker}'", False

        if self.pearl_proc is not None and self.pearl_proc.poll() is None and self.peak_workers:
            cur_w = find_peak_worker_pids(self.pearl_proc.pid, self.cfg.pearl_proc_name)
            if cur_w and cur_w != self.peak_workers:
                old_w = sorted(self.peak_workers)
                self.peak_workers = cur_w
                return False, False, f"peakminer worker PID changed {old_w}->{sorted(cur_w)}", False

        # Stratum disconnect detection for InnovLab -> failover switching
        if any(m in ntxt for m in STRATUM_OK_MARKERS):
            self.stratum_bad_since = None
        elif any(m in ntxt for m in STRATUM_FAIL_MARKERS):
            if self.stratum_bad_since is None:
                self.stratum_bad_since = now

        stratum_unhealthy = (
            self.stratum_bad_since is not None
            and (now - self.stratum_bad_since) >= self.cfg.stratum_failover_s
        )
        return True, False, "", stratum_unhealthy


# ---------------------------------------------------------------------------
# Status / Inspection Report (Read-Only)
# ---------------------------------------------------------------------------
def build_status_report(
    cfg: GuardConfig,
    neb_snap: Optional[NebNetworkSnapshot],
    market_snap: Optional[MarketSnapshot],
) -> dict:
    ctrl = ProfitGuardController(cfg)
    dec = ctrl.step(neb_snap, market_snap, now=time.monotonic())

    # Always compute selected-config post-30420 D_be preview (helpful even pre-fork!)
    preview_d_be = dec.d_be
    preview_enter = dec.enter_diff
    preview_exit = dec.exit_diff
    preview_edge = dec.edge_pct
    if preview_d_be <= 0.0 and market_snap is not None:
        rew = neb_snap.reward_neb if neb_snap is not None else DEFAULT_NEB_BLOCK_REWARD
        preview_d_be = compute_breakeven_difficulty(
            neb_mh=cfg.neb_mh,
            reward_neb=rew,
            neb_usd=market_snap.neb_usd,
            neb_fee=cfg.neb_fee,
            pearl_net_usd_day=market_snap.prl_usd_day,
            power_delta_w=cfg.power_delta_w,
            elec_usd_kwh=cfg.elec_usd_kwh,
        )
        if preview_d_be > 0.0:
            preview_enter = preview_d_be / cfg.enter_edge
            preview_exit = preview_d_be / cfg.exit_edge
            if neb_snap is not None and neb_snap.difficulty > 0.0:
                preview_edge = (
                    ((preview_d_be / neb_snap.difficulty) - 1.0) * 100.0
                    if math.isfinite(preview_d_be)
                    else 9999.0
                )

    gpu_rows = []
    for key, prof in GPU_PROFILES.items():
        dw = prof.pqhop_power_delta_w if cfg.pearl_miner == "pqminer-v3-hop" else prof.power_delta_w
        p_th = prof.effective_pearl_th(cfg.pearl_miner)
        if market_snap is not None:
            prl_day = compute_pearl_usd_day(
                p_th,
                market_snap.prl_net_hs,
                market_snap.prl_rew,
                market_snap.prl_bt,
                market_snap.prl_usd,
                cfg.pearl_fee,
                cfg.pearl_dev_fee,
            )
            rew = neb_snap.reward_neb if neb_snap is not None else DEFAULT_NEB_BLOCK_REWARD
            d_be = compute_breakeven_difficulty(
                neb_mh=prof.neb_mh,
                reward_neb=rew,
                neb_usd=market_snap.neb_usd,
                neb_fee=cfg.neb_fee,
                pearl_net_usd_day=prl_day,
                power_delta_w=dw,
                elec_usd_kwh=cfg.elec_usd_kwh,
            )
        else:
            prl_day = 0.0
            d_be = 0.0
        enter_d = d_be / cfg.enter_edge if d_be > 0.0 else 0.0
        exit_d = d_be / cfg.exit_edge if d_be > 0.0 else 0.0
        gpu_rows.append({
            "profile": key,
            "arch": prof.arch,
            "pearl_th": p_th,
            "neb_mh": prof.neb_mh,
            "power_delta_w": dw,
            "supports_fp8": prof.supports_fp8,
            "pearl_usd_day": round(prl_day, 4),
            "d_be_gh": round(d_be / 1e9, 2) if math.isfinite(d_be) else None,
            "enter_gh": round(enter_d / 1e9, 2) if math.isfinite(enter_d) else None,
            "exit_gh": round(exit_d / 1e9, 2) if math.isfinite(exit_d) else None,
        })

    blocks_to_fork = (
        max(0, cfg.fork_height - neb_snap.height) if neb_snap is not None else None
    )
    return {
        "fork_height": cfg.fork_height,
        "phase": dec.phase,
        "recommended_mode": dec.target_mode,
        "reason": dec.reason,
        "selected_profile": cfg.gpu_profile,
        "auto_detected_gpu": cfg.auto_detected_gpu,
        "selected_config": {
            "pearl_miner": cfg.pearl_miner,
            "pause_mode": cfg.pause_mode,
            "pearl_th": cfg.pearl_th,
            "neb_mh": cfg.neb_mh,
            "prefork_neb_mh": cfg.prefork_neb_mh,
            "power_delta_w": cfg.power_delta_w,
            "elec_usd_kwh": cfg.elec_usd_kwh,
            "neb_fee": cfg.neb_fee,
            "pearl_fee": cfg.pearl_fee,
            "pearl_dev_fee": cfg.pearl_dev_fee,
            "enter_edge": cfg.enter_edge,
            "exit_edge": cfg.exit_edge,
            "min_hold_s": cfg.min_hold_s,
        },
        "neb_network": None if neb_snap is None else {
            "height": neb_snap.height,
            "blocks_to_fork": blocks_to_fork,
            "difficulty": neb_snap.difficulty,
            "difficulty_gh": round(neb_snap.difficulty / 1e9, 2),
            "reward_neb": neb_snap.reward_neb,
            "pps_enabled": neb_snap.pps_enabled,
            "source": neb_snap.source,
        },
        "market": None if market_snap is None else {
            "prl_usd": market_snap.prl_usd,
            "neb_usd": market_snap.neb_usd,
            "prl_usd_day": round(market_snap.prl_usd_day, 4),
            "source": market_snap.source,
        },
        "decision": {
            "d_be_gh": round(preview_d_be / 1e9, 2) if math.isfinite(preview_d_be) else None,
            "enter_gh": round(preview_enter / 1e9, 2) if math.isfinite(preview_enter) else None,
            "exit_gh": round(preview_exit / 1e9, 2) if math.isfinite(preview_exit) else None,
            "edge_pct": round(preview_edge, 2),
            "prefork_gain_pct": None if dec.prefork_gain_pct is None else round(dec.prefork_gain_pct, 2),
        },
        "gpu_profiles_table": gpu_rows,
    }


def print_status_report(report: dict, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    nn = report["neb_network"]
    mk = report["market"]
    dc = report["decision"]
    sc = report["selected_config"]

    print("=== NEB v1.1.0 Profit Guard Status (Read-Only) ===")
    if nn:
        print(
            f"NEB Network ({nn['source']}): height={nn['height']} "
            f"(blocks_to_30420={nn['blocks_to_fork']}) | "
            f"D={nn['difficulty_gh']:,.2f} GH | reward={nn['reward_neb']:.2f} NEB | "
            f"pps_enabled={nn['pps_enabled']}"
        )
    else:
        print("NEB Network: UNAVAILABLE")

    if mk:
        print(
            f"Market ({mk['source']}): PRL=${mk['prl_usd']:.6f} "
            f"(${mk['prl_usd_day']:.3f}/d on {report['selected_profile']} via "
            f"{sc.get('pearl_miner', 'peakminer')} dev_fee={sc.get('pearl_dev_fee', 0.0)*100:.1f}%) | "
            f"NEB=${mk['neb_usd']:.6f} | elec=${sc['elec_usd_kwh']:.3f}/kWh"
        )
    else:
        print("Market: UNAVAILABLE")

    print(
        f"Phase={report['phase']} | Recommended={report['recommended_mode']} | "
        f"Reason: {report['reason']}"
    )
    if dc["d_be_gh"] is not None and dc["d_be_gh"] > 0:
        auto_note = f" [auto: {report['auto_detected_gpu']}]" if report.get("auto_detected_gpu") else ""
        print(
            f"Selected ({report['selected_profile']}{auto_note} @ {sc['neb_mh']} MH/s NEB, "
            f"{sc['pearl_th']} TH/s PRL, dW={sc['power_delta_w']:+.0f}W): "
            f"D_be={dc['d_be_gh']:,.2f} GH | enter<{dc['enter_gh']:,.2f} GH | "
            f"exit>{dc['exit_gh']:,.2f} GH | edge={dc['edge_pct']:+.2f}%"
        )

    print("\nPer-GPU Breakeven Difficulty Table (Post-30420 Combined Ticket):")
    print(
        f"  {'Profile':<10} {'Arch':<7} {'PRL TH':>7} {'NEB MH':>7} {'dW':>5} "
        f"{'PRL $/d':>8} {'D_be GH':>10} {'Enter GH':>10} {'Exit GH':>10}"
    )
    for row in report["gpu_profiles_table"]:
        dbe = f"{row['d_be_gh']:,.2f}" if row["d_be_gh"] is not None else "inf"
        ent = f"{row['enter_gh']:,.2f}" if row["enter_gh"] is not None else "inf"
        ext = f"{row['exit_gh']:,.2f}" if row["exit_gh"] is not None else "inf"
        print(
            f"  {row['profile']:<10} {row['arch']:<7} {row['pearl_th']:>7.1f} "
            f"{row['neb_mh']:>7.1f} {row['power_delta_w']:>+5.0f} "
            f"{row['pearl_usd_day']:>8.3f} {dbe:>10} {ent:>10} {ext:>10}"
        )


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Loop
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> GuardConfig:
    parser = argparse.ArgumentParser(
        description="NEB v1.1.0 Block-30420 Cutover & ASERT Difficulty Dip-Sniper Guard"
    )
    valid_profiles = sorted(set(GPU_PROFILES.keys()) | set(GPU_PROFILE_ALIASES.keys()) | {"auto"})
    parser.add_argument(
        "--gpu-profile",
        choices=valid_profiles,
        default="5070ti",
        help="Built-in GPU preset or 'auto' via nvidia-smi (default: 5070ti)",
    )
    parser.add_argument("--gpu", type=int, default=0, help="CUDA GPU index (default: 0)")
    parser.add_argument("--neb-mh", type=float, default=None, help="Override post-30420 NEB MH/s")
    parser.add_argument("--prefork-neb-mh", type=float, default=None, help="Override pre-30420 NEB MH/s")
    parser.add_argument("--pearl-th", type=float, default=None, help="Override pure Pearl TH/s")
    parser.add_argument(
        "--power-delta-w",
        type=float,
        default=None,
        help="Override power delta in Watts (P_NEB - P_PEARL)",
    )
    parser.add_argument(
        "--elec-usd-kwh",
        type=float,
        default=DEFAULT_ELEC_USD_KWH,
        help="Electricity cost in USD/kWh (default: 0.0 = free electricity)",
    )
    parser.add_argument("--fork-height", type=int, default=FORK_HEIGHT)
    parser.add_argument("--neb-poll-s", type=float, default=DEFAULT_NEB_POLL_S)
    parser.add_argument("--market-poll-s", type=float, default=DEFAULT_MARKET_POLL_S)
    parser.add_argument("--enter-edge", type=float, default=DEFAULT_ENTER_EDGE)
    parser.add_argument("--exit-edge", type=float, default=DEFAULT_EXIT_EDGE)
    parser.add_argument("--min-hold-s", type=float, default=DEFAULT_MIN_HOLD_S)
    parser.add_argument("--neb-fee", type=float, default=DEFAULT_NEB_FEE)
    parser.add_argument("--neb-failover-fee", type=float, default=DEFAULT_FAILOVER_FEE)
    parser.add_argument("--pearl-fee", type=float, default=DEFAULT_PEARL_FEE)
    parser.add_argument(
        "--pearl-dev-fee",
        type=float,
        default=None,
        help="Override Pearl miner dev fee (default: 0.02 for peakminer, 0.00 for pqminer-v3-hop)",
    )

    parser.add_argument(
        "--pearl-miner",
        choices=("peakminer", "pqminer-v3-hop"),
        default="peakminer",
        help="Pearl companion miner (default: peakminer; pqminer-v3-hop auto-enables api pause & 0%% dev fee)",
    )
    parser.add_argument("--strategy", default="auto", help="neb-combined-miner --strategy")
    parser.add_argument(
        "--pause-mode",
        choices=("worker", "nopause", "api", "pgid"),
        default=None,
        help="Pause mode (default: worker for peakminer, api for pqminer-v3-hop)",
    )
    parser.add_argument("--pearl-proc-name", default=None)
    parser.add_argument("--pearl-api-port", type=int, default=None, help="Default: 12001 + GPU index")
    parser.add_argument("--pearl-api-key", default="")
    parser.add_argument(
        "--pearl-ctl-sock",
        default=None,
        help="Unix socket path for pqminer-v3-hop (default: /tmp/pqminer-v3-hop[_gpuN].sock; 'none' disables)",
    )
    parser.add_argument(
        "--neb-keep-warm",
        action="store_true",
        help="Keep neb-combined-miner warm in ASERT-YIELD post-30420 when PURE Pearl is active",
    )

    parser.add_argument("--config", default="", help="Optional JSON config file (e.g. smart_dual_config.json)")
    parser.add_argument("--pearl-wallet", default=None, help="Pearl payout wallet (or env PQMINER_PEARL_WALLET / --config)")
    parser.add_argument("--pearl-pool", action="append", default=None)
    parser.add_argument("--neb-wallet", default=None, help="NEB payout wallet (or env PQMINER_NEB_WALLET / --config)")
    parser.add_argument(
        "--neb-password",
        default="pps",
        help="Primary NEB pool password (default: pps for InnovLab PPS 3%%; use x for PPLNS 1%%)",
    )
    parser.add_argument("--neb-pool", action="append", default=None)
    parser.add_argument(
        "--neb-failover-pool",
        action="append",
        default=None,
        help=(
            "Failover pure neb-pool/1 stratum pool(s) (default: "
            "tls://fast-hk2.innovlab.cc:4370, tls://neb.innovlab.cc:4370, "
            "tls://hk.lproute.com:3370, tls://neb.2miners.com:19494; "
            "pass 'none' to disable)"
        ),
    )
    parser.add_argument(
        "--neb-failover-wallet",
        default="",
        help="Optional wallet override for failover pool (e.g. solo:<addr>.worker)",
    )
    parser.add_argument("--neb-failover-password", default="x")

    parser.add_argument("--peak-bin", default=None)
    parser.add_argument("--prefork-bin", default=DEFAULT_PREFORK_BIN)
    parser.add_argument("--combined-bin", default=DEFAULT_COMBINED_BIN)
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH)

    parser.add_argument("--log-path", default=None)
    parser.add_argument("--peak-log", default=None)
    parser.add_argument("--peak-boot-log", default=None)
    parser.add_argument("--neb-log", default=None)

    parser.add_argument("--force-mode", default="", help="Optional override: PURE | DUAL | NEB")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without touching miners")
    parser.add_argument("--status", action="store_true", help="Print live status & GPU table and exit")
    parser.add_argument("--json", action="store_true", help="Output --status as JSON")
    parser.add_argument("--max-ticks", type=int, default=0, help="Stop after N ticks (0 = run forever)")

    ns = parser.parse_args(argv)
    if ns.gpu < 0:
        parser.error("--gpu must be non-negative")

    def gpu_path(path: str) -> str:
        root, ext = os.path.splitext(path)
        return f"{root}_gpu{ns.gpu}{ext}" if ns.gpu else path

    auto_detected_gpu = ""
    if ns.gpu_profile == "auto":
        profile_key, auto_detected_gpu = detect_gpu_profile_via_nvidia_smi(ns.gpu)
    else:
        profile_key = GPU_PROFILE_ALIASES.get(ns.gpu_profile, ns.gpu_profile)
    prof = GPU_PROFILES[profile_key]
    is_pqhop = ns.pearl_miner == "pqminer-v3-hop"

    if ns.pearl_dev_fee is not None:
        pearl_dev_fee = max(0.0, ns.pearl_dev_fee)
    else:
        pearl_dev_fee = DEFAULT_PQHOP_DEV_FEE if is_pqhop else DEFAULT_PEAK_DEV_FEE

    pause_mode = ns.pause_mode if ns.pause_mode is not None else ("api" if is_pqhop else "worker")
    pearl_proc_name = (
        ns.pearl_proc_name
        if ns.pearl_proc_name is not None
        else ("pqminer-v3-hop" if is_pqhop else "peakminer")
    )
    peak_bin = (
        ns.peak_bin
        if ns.peak_bin is not None
        else (DEFAULT_PQHOP_BIN if is_pqhop else DEFAULT_PEAK_BIN)
    )
    if ns.pearl_ctl_sock is not None:
        ctl_sock = "" if ns.pearl_ctl_sock.strip().lower() in ("none", "off", "disable") else ns.pearl_ctl_sock
    else:
        ctl_sock = gpu_path(DEFAULT_PQHOP_CTL_SOCK) if is_pqhop else ""

    default_dw = prof.pqhop_power_delta_w if is_pqhop else prof.power_delta_w

    if ns.neb_failover_pool is None:
        failover_pools = list(DEFAULT_NEB_FAILOVER_POOLS)
    else:
        failover_pools = []
        for item in ns.neb_failover_pool:
            for part in item.split(","):
                p = part.strip()
                if p and p.lower() not in ("none", "off", "disable"):
                    failover_pools.append(p)

    env_force = os.environ.get("PROFIT_GUARD_FORCE_MODE", "").strip().upper()
    force_mode = (ns.force_mode or env_force).strip().upper()
    if force_mode not in ("PURE", "DUAL", "NEB"):
        force_mode = ""

    cfg_data: Dict[str, object] = {}
    if ns.config:
        try:
            with open(ns.config, "r", encoding="utf-8") as cf:
                loaded = json.load(cf)
            if not isinstance(loaded, dict):
                raise ValueError("config root must be a JSON object")
            cfg_data = loaded
        except Exception as exc:
            raise SystemExit(f"ERROR failed to load --config '{ns.config}': {exc}") from exc

    pearl_wallet = ns.pearl_wallet
    if pearl_wallet is None:
        pearl_wallet = str(
            cfg_data.get("pearl_wallet")
            or cfg_data.get("PearlWallet")
            or os.environ.get("PQMINER_PEARL_WALLET", DEFAULT_PEARL_WALLET)
        ).strip()
    neb_wallet = ns.neb_wallet
    if neb_wallet is None:
        neb_wallet = str(
            cfg_data.get("neb_wallet")
            or cfg_data.get("NebWallet")
            or os.environ.get("PQMINER_NEB_WALLET", DEFAULT_NEB_WALLET)
        ).strip()
    pearl_api_key = ns.pearl_api_key or str(cfg_data.get("pearl_api_key") or cfg_data.get("ApiKey") or "")

    return GuardConfig(
        gpu_profile=profile_key,
        gpu_id=ns.gpu,
        pearl_th=prof.effective_pearl_th(ns.pearl_miner) if ns.pearl_th is None else ns.pearl_th,
        neb_mh=prof.neb_mh if ns.neb_mh is None else ns.neb_mh,
        prefork_neb_mh=prof.prefork_neb_mh if ns.prefork_neb_mh is None else ns.prefork_neb_mh,
        power_delta_w=default_dw if ns.power_delta_w is None else ns.power_delta_w,
        auto_detected_gpu=auto_detected_gpu,
        elec_usd_kwh=ns.elec_usd_kwh,
        fork_height=ns.fork_height,
        neb_poll_s=max(1.0, ns.neb_poll_s),
        market_poll_s=max(5.0, ns.market_poll_s),
        enter_edge=ns.enter_edge,
        exit_edge=ns.exit_edge,
        min_hold_s=max(0.0, ns.min_hold_s),
        neb_fee=ns.neb_fee,
        neb_failover_fee=ns.neb_failover_fee,
        pearl_fee=ns.pearl_fee,
        pearl_dev_fee=pearl_dev_fee,
        pearl_miner=ns.pearl_miner,
        strategy=ns.strategy,
        pause_mode=pause_mode,
        pearl_proc_name=pearl_proc_name,
        pearl_api_port=ns.pearl_api_port if ns.pearl_api_port is not None else 12001 + ns.gpu,
        pearl_api_key=pearl_api_key,
        pearl_ctl_sock=ctl_sock,
        neb_keep_warm=ns.neb_keep_warm,
        pearl_pools=ns.pearl_pool if ns.pearl_pool else list(DEFAULT_PEARL_POOLS),
        pearl_wallet=pearl_wallet,
        neb_pools=ns.neb_pool if ns.neb_pool else list(DEFAULT_NEB_POOLS),
        neb_wallet=neb_wallet,
        neb_password=ns.neb_password,
        neb_failover_pools=failover_pools,
        neb_failover_wallet=ns.neb_failover_wallet,
        neb_failover_password=ns.neb_failover_password,
        peak_bin=peak_bin,
        prefork_bin=ns.prefork_bin,
        combined_bin=ns.combined_bin,
        dataset_path=ns.dataset,
        log_path=ns.log_path or gpu_path(DEFAULT_LOG_PATH),
        peak_log=ns.peak_log or gpu_path(DEFAULT_PEAK_LOG),
        peak_boot_log=ns.peak_boot_log or gpu_path(DEFAULT_PEAK_BOOT_LOG),
        neb_log=ns.neb_log or gpu_path(DEFAULT_NEB_LOG),
        force_mode=force_mode,
        dry_run=ns.dry_run,
        status_only=ns.status,
        json_output=ns.json,
        max_ticks=ns.max_ticks,
    )


def should_keep_neb_warm(
    cfg: GuardConfig,
    controller: ProfitGuardController,
    now: float,
) -> bool:
    """Return True iff post-30420 ASERT-YIELD warm standby should remain active."""
    return (
        cfg.neb_keep_warm
        and controller.market_available
        and controller.fork_reached
        and controller.mode == "PURE"
        and now >= controller.crash_cooldown_until
        and cfg.force_mode.upper() != "PURE"
    )


def run_guard(cfg: GuardConfig) -> int:
    stop_flag = {"stop": False}

    def _on_sig(signum, _frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    write_log = not (cfg.dry_run or cfg.status_only)
    logger = GuardLogger(cfg.log_path, write_file=write_log)
    telemetry = TelemetryClient(cfg, logger)

    if cfg.status_only:
        now = time.monotonic()
        neb_snap = telemetry.poll_neb_stats(now)
        market_snap = telemetry.poll_market(now, force=True)
        report = build_status_report(cfg, neb_snap, market_snap)
        print_status_report(report, as_json=cfg.json_output)
        return 0

    logger.log(
        f"START profit_guard_v110 profile={cfg.gpu_profile} gpu={cfg.gpu_id} "
        f"pearl_miner={cfg.pearl_miner} (dev_fee={cfg.pearl_dev_fee*100:.1f}% pause={cfg.pause_mode}) "
        f"pearl={cfg.pearl_th:.1f}TH neb_v110={cfg.neb_mh:.1f}MH dW={cfg.power_delta_w:+.0f}W "
        f"elec=${cfg.elec_usd_kwh:.3f}/kWh fork={cfg.fork_height} "
        f"enter=/{cfg.enter_edge:.2f} exit=/{cfg.exit_edge:.2f} "
        f"min_hold={cfg.min_hold_s:.0f}s keep_warm={cfg.neb_keep_warm} dry_run={cfg.dry_run}"
    )

    controller = ProfitGuardController(cfg)
    procs = ProcessManager(cfg, logger)
    procs.ensure_pearl_running()

    tick = 0
    last_logged_summary = ""
    try:
        while not stop_flag["stop"]:
            tick += 1
            now = time.monotonic()

            # 1. Ensure Pearl stays running 24/7
            if not cfg.dry_run and (procs.pearl_proc is None or procs.pearl_proc.poll() is not None):
                rc = None if procs.pearl_proc is None else procs.pearl_proc.returncode
                logger.log(f"WARN {cfg.pearl_proc_name} exited rc={rc}; restarting")
                if procs.active_neb_pause_mode == "worker":
                    procs.stop_neb()  # Rebind the NEB process to the new session.
                procs.ensure_pearl_running()

            # 2. Check active NEB process crash & health
            stratum_unhealthy = False
            if procs.active_neb_kind:
                if not cfg.dry_run and (procs.neb_proc is None or procs.neb_proc.poll() is not None):
                    rc = None if procs.neb_proc is None else procs.neb_proc.returncode
                    was_warm_yield = procs.active_neb_warm_yield
                    action = controller.record_neb_crash(now, rc)
                    logger.log(f"WARN NEB exited rc={rc} -> {action}")
                    if controller.mode == "PURE" and not (
                        was_warm_yield and should_keep_neb_warm(cfg, controller, now)
                    ):
                        procs.stop_neb()
                    elif controller.mode == "PURE":
                        procs.start_neb(
                            "POSTFORK_NEB",
                            controller.pause_mode,
                            controller.use_failover,
                            asert_max_diff_gh=0.0001,
                            warm_yield=True,
                        )
                    else:
                        procs.start_neb(
                            controller.mode,
                            controller.pause_mode,
                            controller.use_failover,
                            asert_max_diff_gh=procs.active_neb_asert_max_diff_gh,
                        )
                else:
                    healthy, fatal, reason, stratum_unhealthy = procs.check_health(now)
                    if not healthy:
                        action = controller.handle_health_failure(now, reason, fatal=fatal)
                        logger.log(f"WARN health failure: {reason} -> {action}")
                        if controller.mode == "PURE":
                            procs.stop_neb()
                        else:
                            procs.start_neb(
                                controller.mode,
                                controller.pause_mode,
                                controller.use_failover,
                                asert_max_diff_gh=procs.active_neb_asert_max_diff_gh,
                            )

            # 3. Poll telemetry (NEB every 5s, market every 60s)
            neb_snap = telemetry.poll_neb_stats(now)
            market_snap = telemetry.poll_market(now, force=(tick == 1))

            # 4. Run state machine decision
            dec = controller.step(
                neb_snap=neb_snap,
                market_snap=market_snap,
                now=now,
                innovlab_fail_streak=telemetry.innovlab_fail_streak,
                innovlab_ok_streak=telemetry.innovlab_ok_streak,
                all_api_down_s=telemetry.neb_outage_duration_s(now),
                stratum_unhealthy=stratum_unhealthy,
            )

            # 5. Reconcile miner processes with decision (zero Pearl restart across cutover!)
            if dec.target_mode == "PURE":
                if should_keep_neb_warm(cfg, controller, now):
                    need_warm = (
                        procs.active_neb_kind != "POSTFORK_NEB"
                        or not procs.active_neb_warm_yield
                        or procs.active_neb_pause_mode != controller.pause_mode
                        or procs.active_neb_failover != dec.use_failover
                    )
                    if need_warm:
                        logger.log(f"SWITCH -> PURE Pearl (NEB warm-yield) | {dec.reason}")
                        procs.start_neb(
                            "POSTFORK_NEB",
                            controller.pause_mode,
                            dec.use_failover,
                            asert_max_diff_gh=0.0001,
                            warm_yield=True,
                        )
                elif procs.active_neb_kind:
                    logger.log(f"SWITCH -> PURE Pearl | {dec.reason}")
                    procs.stop_neb()
            else:
                asert_drifted = False
                if dec.target_mode == "POSTFORK_NEB" and dec.asert_max_diff_gh > 0.0:
                    cur_amd = procs.active_neb_asert_max_diff_gh
                    if cur_amd <= 0.0:
                        asert_drifted = True
                    else:
                        drift_pct = abs(dec.asert_max_diff_gh - cur_amd) / cur_amd * 100.0
                        asert_drifted = drift_pct > cfg.asert_max_diff_drift_pct
                need_start = (
                    procs.active_neb_kind != dec.target_mode
                    or procs.active_neb_warm_yield
                    or procs.active_neb_pause_mode != controller.pause_mode
                    or procs.active_neb_failover != dec.use_failover
                    or asert_drifted
                )
                if need_start:
                    logger.log(
                        f"SWITCH -> {dec.target_mode} "
                        f"(pause={controller.pause_mode}, failover={dec.use_failover}, "
                        f"asert_max_diff={dec.asert_max_diff_gh:.2f}G) | {dec.reason}"
                    )
                    procs.start_neb(
                        dec.target_mode,
                        controller.pause_mode,
                        dec.use_failover,
                        asert_max_diff_gh=dec.asert_max_diff_gh,
                        warm_yield=False,
                    )

            summary = f"{dec.phase}|{dec.target_mode}|failover={dec.use_failover}|{dec.reason}"
            if summary != last_logged_summary or (tick % 12 == 1):
                logger.log(f"TICK#{tick} {dec.phase} mode={dec.target_mode} | {dec.reason}")
                last_logged_summary = summary

            if cfg.max_ticks > 0 and tick >= cfg.max_ticks:
                break

            # Sleep in short increments for responsive signal shutdown
            deadline = time.monotonic() + cfg.neb_poll_s
            while not stop_flag["stop"] and time.monotonic() < deadline:
                time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
    finally:
        logger.log("Shutting down profit_guard_v110...")
        procs.stop_neb()
        procs.stop_pearl()

    return 0


def validate_wallets(cfg: GuardConfig) -> None:
    """Fail closed unless explicit non-placeholder Pearl and NEB wallets are configured."""
    placeholders = ("YOUR_", "<YOUR_", "<VI_")
    pw = (cfg.pearl_wallet or "").strip()
    nw = (cfg.neb_wallet or "").strip()
    if not pw or any(p in pw for p in placeholders) or not pw.startswith("prl1"):
        raise ValueError(
            "Missing or invalid Pearl wallet (--pearl-wallet, PQMINER_PEARL_WALLET, or --config; expected prl1...)"
        )
    if not nw or any(p in nw for p in placeholders) or not nw.startswith("neb1"):
        raise ValueError(
            "Missing or invalid NEB wallet (--neb-wallet, PQMINER_NEB_WALLET, or --config; expected neb1...)"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    if not cfg.status_only:
        try:
            validate_wallets(cfg)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    return run_guard(cfg)


if __name__ == "__main__":
    sys.exit(main())
