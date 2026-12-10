#!/usr/bin/env python3
"""Comprehensive unit test suite for `profit_guard_v110.py`.

Covers:
  1. Pre-30420 Auto +5% / <+3% hysteresis -> Block 30,420 shock-trap cutover
     (must stop `neb-tess-miner` and stay 100% Pure Pearl when D >= D_be)
     -> Block 30,425 ASERT dip (`D < D_be / 1.03` enters `POSTFORK_NEB`)
     -> Hysteresis deadband (`D_be / 1.03 <= D <= D_be / 0.98` holds NEB)
     -> Block 30,440 ASERT rebound (`D > D_be / 0.98` returns to `PURE` Pearl).
  2. `--min-hold-s` anti-thrashing protection in both enter & exit directions.
  3. Exact per-GPU breakeven difficulty `D_be` math across all 6 GPU profiles
     (`5070ti`, `5060`, `4060ti`, `3070`, `2080ti`, `2080`) with power delta
     and `$0.115/kWh` electricity adjustments.
  4. Telemetry API resilience: InnovLab timeout/backoff + HeroMiners fallback,
     60s market/price caching on HTTP errors, CoinGecko fallback, and prolonged
     total API outage fail-safe return to Pure Pearl.
  5. Health monitoring & failover: `worker -> nopause -> PURE` CUDA/worker crash
     fallback, fatal dataset mismatch exit handling, and InnovLab PPS pause /
     stratum disconnect failover + failback.
  6. CLI flags (`--status --json`, `--dry-run --max-ticks`, overrides) and
     command-line builders (`peakminer`, `neb-tess-miner`, `neb-combined-miner`).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import profit_guard_v110 as pg


def make_market(
    prl_usd_day: float = 3.00,
    neb_usd: float = 0.22,
    prl_usd: float = 1.34,
    prl_net_hs: float = 8.4e19,
    prl_rew: float = 1000.0,
    prl_bt: float = 150.0,
) -> pg.MarketSnapshot:
    return pg.MarketSnapshot(
        prl_usd=prl_usd,
        neb_usd=neb_usd,
        prl_net_hs=prl_net_hs,
        prl_rew=prl_rew,
        prl_bt=prl_bt,
        prl_usd_day=prl_usd_day,
        fetched_at=0.0,
        source="test",
    )


def make_neb(
    height: int,
    difficulty: float,
    reward_neb: float = 19.0,
    pps_units_per_hs_day: float = 0.405,
    pps_enabled: bool = True,
    source: str = "innovlab",
) -> pg.NebNetworkSnapshot:
    return pg.NebNetworkSnapshot(
        height=height,
        difficulty=difficulty,
        reward_neb=reward_neb,
        pps_units_per_hs_day=pps_units_per_hs_day,
        pps_enabled=pps_enabled,
        source=source,
    )


class TestBreakevenMath(unittest.TestCase):
    def test_exact_canonical_formula_zero_power_delta(self) -> None:
        # D_be = (H_gpu_hs * 19 * 86400 * P_NEB * (1 - neb_fee)) / R_PRL_net_usd_day
        neb_mh = 48.0
        reward = 19.0
        p_neb = 0.22
        fee = 0.03
        r_prl = 3.00
        expected = (48.0e6 * 19.0 * 86400.0 * 0.22 * 0.97) / 3.00
        actual = pg.compute_breakeven_difficulty(
            neb_mh=neb_mh,
            reward_neb=reward,
            neb_usd=p_neb,
            neb_fee=fee,
            pearl_net_usd_day=r_prl,
            power_delta_w=0.0,
            elec_usd_kwh=0.115,
        )
        self.assertAlmostEqual(actual, expected, places=4)

        # Verify revenue parity at D = D_be
        neb_usd_day = pg.compute_neb_usd_day_at_diff(neb_mh, actual, reward, p_neb, fee)
        self.assertAlmostEqual(neb_usd_day, r_prl, places=8)

    def test_all_37_gpu_profiles_d_be(self) -> None:
        expected_profiles = {
            # RTX 20-series (8)
            "2060", "2060_12g", "2060s", "2070", "2070s", "2080", "2080s", "2080ti",
            # RTX 30-series (10)
            "3060_12g", "3060_8g", "3060ti", "3070", "3070ti",
            "3080_10g", "3080_12g", "3080ti", "3090", "3090ti",
            # RTX 40-series (11)
            "4060", "4060ti", "4060ti16g", "4070", "4070s", "4070ti", "4070tis",
            "4080", "4080s", "4090", "4090d",
            # RTX 50-series (8)
            "5060", "5060ti", "5060ti16g", "5070", "5070ti", "5080", "5090", "5090d",
        }
        self.assertEqual(len(pg.GPU_PROFILES), 37)
        self.assertEqual(set(pg.GPU_PROFILES.keys()), expected_profiles)

        prl_net_hs = 8.43e19
        prl_rew = 1000.0
        prl_bt = 216.28
        prl_usd = 1.34
        neb_usd = 0.22
        fee = 0.03
        elec = 0.115

        results_peak = {}
        results_pqhop = {}
        for name, prof in pg.GPU_PROFILES.items():
            self.assertGreater(prof.sm, 0, msg=name)
            self.assertGreater(prof.l2_mb, 0.0, msg=name)
            self.assertGreater(prof.vram_gb, 0, msg=name)
            self.assertGreater(prof.pqhop_th, 0.0, msg=name)
            expected_fp8 = name.startswith("50")
            self.assertEqual(prof.supports_fp8, expected_fp8, msg=name)

            # PeakMiner D_be parity
            prl_day = pg.compute_pearl_usd_day(
                prof.effective_pearl_th("peakminer"), prl_net_hs, prl_rew, prl_bt, prl_usd, pearl_fee=0.01
            )
            d_be = pg.compute_breakeven_difficulty(
                neb_mh=prof.neb_mh,
                reward_neb=19.0,
                neb_usd=neb_usd,
                neb_fee=fee,
                pearl_net_usd_day=prl_day,
                power_delta_w=prof.power_delta_w,
                elec_usd_kwh=elec,
            )
            self.assertGreater(prl_day, 0.0, msg=name)
            self.assertGreater(d_be, 0.0, msg=name)
            neb_rev = pg.compute_neb_usd_day_at_diff(prof.neb_mh, d_be, 19.0, neb_usd, fee)
            power_delta_cost = pg.compute_power_delta_usd_day(prof.power_delta_w, elec)
            self.assertAlmostEqual(neb_rev - power_delta_cost, prl_day, places=6, msg=name)
            results_peak[name] = d_be

            # pqminer-v3-hop D_be parity (0% dev fee, pqhop_th)
            hop_day = pg.compute_pearl_usd_day(
                prof.effective_pearl_th("pqminer-v3-hop"),
                prl_net_hs,
                prl_rew,
                prl_bt,
                prl_usd,
                pearl_fee=0.01,
                pearl_dev_fee=0.0,
            )
            d_be_hop = pg.compute_breakeven_difficulty(
                neb_mh=prof.neb_mh,
                reward_neb=19.0,
                neb_usd=neb_usd,
                neb_fee=fee,
                pearl_net_usd_day=hop_day,
                power_delta_w=prof.pqhop_power_delta_w,
                elec_usd_kwh=elec,
            )
            self.assertGreater(d_be_hop, 0.0, msg=name)
            results_pqhop[name] = d_be_hop

        # Verify calibrated P12B reference anchors (>=8GB vs 6GB 2060 P10 fallback)
        self.assertEqual(pg.GPU_PROFILES["5070ti"].neb_mh, 875.0)
        self.assertEqual(pg.GPU_PROFILES["5070ti"].pqhop_th, 192.4)
        self.assertEqual(pg.GPU_PROFILES["2070s"].neb_mh, 279.7)
        self.assertEqual(pg.GPU_PROFILES["2060"].neb_mh, 36.8)
        self.assertEqual(pg.GPU_PROFILES["3080ti"].neb_mh, 554.6)
        self.assertEqual(pg.GPU_PROFILES["3080ti"].pqhop_th, 92.6)
        # 5090D has cut-down compute/Pearl TH (318.2 vs 448.2) so its NEB breakeven D_be is higher than 5090
        self.assertGreater(results_peak["5090d"], results_peak["5090"])
        # Under pqminer-v3-hop (no Turing/Ampere INT8 IMMA parity), 2080 Ti has higher NEB D_be than 5070 Ti
        self.assertGreater(results_pqhop["2080ti"], results_pqhop["5070ti"])

    def test_invalid_inputs_return_zero_safely(self) -> None:
        self.assertEqual(pg.compute_breakeven_difficulty(0.0, 19.0, 0.22, 0.03, 3.0), 0.0)
        self.assertEqual(pg.compute_breakeven_difficulty(48.0, 19.0, 0.0, 0.03, 3.0), 0.0)
        self.assertEqual(pg.compute_breakeven_difficulty(48.0, 19.0, 0.22, 0.03, 0.0), 0.0)
        self.assertEqual(pg.compute_breakeven_difficulty(48.0, 19.0, 0.22, 1.0, 3.0), 0.0)


class TestCutoverAndAsertHysteresis(unittest.TestCase):
    def _make_ctrl(self, min_hold_s: float = 15.0) -> tuple[pg.ProfitGuardController, pg.MarketSnapshot, float]:
        cfg = pg.GuardConfig(
            gpu_profile="5070ti",
            pearl_th=228.0,
            neb_mh=48.0,
            prefork_neb_mh=130.0,
            power_delta_w=0.0,
            min_hold_s=min_hold_s,
            prefork_check_s=300.0,
        )
        ctrl = pg.ProfitGuardController(cfg)
        market = make_market(prl_usd_day=3.00, neb_usd=0.22)
        d_be = pg.compute_breakeven_difficulty(48.0, 19.0, 0.22, 0.03, 3.00, 0.0, 0.115)
        return ctrl, market, d_be

    def test_full_cutover_shock_trap_dip_hysteresis_rebound(self) -> None:
        ctrl, market, d_be = self._make_ctrl(min_hold_s=15.0)
        enter_d = d_be / 1.03
        exit_d = d_be / 0.98

        # 1) Pre-30420 (h=30418): high PPS yields > +5% -> PREFORK_DUAL
        # pps_units=2.0 -> ~3.31 NEB/MH/d -> >$18/d >> +5% over $3/d
        dec = ctrl.step(make_neb(30418, difficulty=2.2e14, pps_units_per_hs_day=2.0), market, now=0.0)
        self.assertEqual(dec.phase, "PREFORK")
        self.assertEqual(dec.target_mode, "PREFORK_DUAL")
        self.assertFalse(dec.cutover_triggered)

        # 2) Pre-30420 (h=30419): holds PREFORK_DUAL
        dec = ctrl.step(make_neb(30419, difficulty=2.2e14, pps_units_per_hs_day=2.0), market, now=5.0)
        self.assertEqual(dec.phase, "PREFORK")
        self.assertEqual(dec.target_mode, "PREFORK_DUAL")

        # 3) Block 30,420 shock trap: D=227,000 GH >> D_be (~5,600 GH)
        # MUST stop neb-tess-miner and stay 100% PURE Pearl!
        dec = ctrl.step(make_neb(30420, difficulty=2.27e14), market, now=10.0)
        self.assertEqual(dec.phase, "POSTFORK")
        self.assertEqual(dec.target_mode, "PURE")
        self.assertTrue(dec.cutover_triggered)

        # Even if an API briefly lags back to 30419, fork_reached stays latched!
        dec = ctrl.step(make_neb(30419, difficulty=2.27e14, pps_units_per_hs_day=2.0), market, now=15.0)
        self.assertEqual(dec.phase, "POSTFORK")
        self.assertEqual(dec.target_mode, "PURE")

        # 4) Still high difficulty at 30421..30424, and right at enter_d boundary -> stay PURE
        dec = ctrl.step(make_neb(30424, difficulty=enter_d * 1.001), market, now=20.0)
        self.assertEqual(dec.target_mode, "PURE")

        # 5) Block 30,425 ASERT dip: D < D_be / 1.03 -> enters POSTFORK_NEB immediately
        dec = ctrl.step(make_neb(30425, difficulty=enter_d * 0.99), market, now=25.0)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")
        self.assertGreater(dec.edge_pct, 3.0)

        # 6) Hysteresis deadband [D_be/1.03, D_be/0.98] -> MUST HOLD POSTFORK_NEB
        # Test right inside lower edge, exact D_be, and just below exit_d
        for t, d_val in [
            (45.0, enter_d * 1.01),
            (50.0, d_be),
            (55.0, exit_d * 0.999),
        ]:
            dec = ctrl.step(make_neb(30430, difficulty=d_val), market, now=t)
            self.assertEqual(dec.target_mode, "POSTFORK_NEB", msg=f"failed to hold at D={d_val}")

        # 7) Block 30,440 ASERT rebound: D > D_be / 0.98 -> returns to PURE Pearl
        dec = ctrl.step(make_neb(30440, difficulty=exit_d * 1.001), market, now=60.0)
        self.assertEqual(dec.target_mode, "PURE")

    def test_min_hold_prevents_thrashing(self) -> None:
        ctrl, market, d_be = self._make_ctrl(min_hold_s=15.0)
        enter_d = d_be / 1.03
        exit_d = d_be / 0.98

        # Cutover at t=0 in PURE
        dec = ctrl.step(make_neb(30420, difficulty=d_be * 10.0), market, now=0.0)
        self.assertEqual(dec.target_mode, "PURE")

        # Enter NEB at t=20
        dec = ctrl.step(make_neb(30425, difficulty=enter_d * 0.90), market, now=20.0)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")

        # Sudden spike at t=25 (only 5s held < 15s min_hold) -> held_by_min_hold=True
        dec = ctrl.step(make_neb(30426, difficulty=exit_d * 1.20), market, now=25.0)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")
        self.assertTrue(dec.held_by_min_hold)

        # At t=35 (15s elapsed) -> allowed to exit to PURE
        dec = ctrl.step(make_neb(30427, difficulty=exit_d * 1.20), market, now=35.0)
        self.assertEqual(dec.target_mode, "PURE")
        self.assertFalse(dec.held_by_min_hold)

        # Dip again at t=40 (only 5s since exit) -> held in PURE until t=50
        dec = ctrl.step(make_neb(30428, difficulty=enter_d * 0.90), market, now=40.0)
        self.assertEqual(dec.target_mode, "PURE")
        self.assertTrue(dec.held_by_min_hold)

        dec = ctrl.step(make_neb(30429, difficulty=enter_d * 0.90), market, now=50.0)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")
        self.assertFalse(dec.held_by_min_hold)

    def test_prefork_streak_hysteresis(self) -> None:
        ctrl, market, _ = self._make_ctrl()
        # Init below +5% -> PURE (pps=0.405 -> ~-0.96%)
        dec = ctrl.step(make_neb(29843, difficulty=2.2e14, pps_units_per_hs_day=0.405), market, now=0.0)
        self.assertEqual(dec.target_mode, "PURE")

        # Spike > +5% at 300s -> streak 1/2 stays PURE
        dec = ctrl.step(make_neb(29844, difficulty=2.2e14, pps_units_per_hs_day=2.0), market, now=300.0)
        self.assertEqual(dec.target_mode, "PURE")
        # Second consecutive check >= +5% at 600s -> switches to PREFORK_DUAL
        dec = ctrl.step(make_neb(29845, difficulty=2.2e14, pps_units_per_hs_day=2.0), market, now=600.0)
        self.assertEqual(dec.target_mode, "PREFORK_DUAL")

        # Drop < +3% -> needs 2 checks to return PURE
        dec = ctrl.step(make_neb(29846, difficulty=2.2e14, pps_units_per_hs_day=0.405), market, now=900.0)
        self.assertEqual(dec.target_mode, "PREFORK_DUAL")
        dec = ctrl.step(make_neb(29847, difficulty=2.2e14, pps_units_per_hs_day=0.405), market, now=1200.0)
        self.assertEqual(dec.target_mode, "PURE")


class TestApiResilienceAndFailover(unittest.TestCase):
    def test_innovlab_outage_falls_back_to_herominers_and_caches_market(self) -> None:
        cfg = pg.GuardConfig(neb_poll_s=5.0, market_poll_s=60.0)
        logger = pg.GuardLogger(None, write_file=False)

        state = {"innovlab_down": False, "market_down": False}

        def fake_fetch(url: str, timeout: float) -> dict:
            if url == pg.INNOVLAB_STATS_URL:
                if state["innovlab_down"]:
                    raise TimeoutError("innovlab timeout")
                return {
                    "network": {"height": 30425, "difficulty": 4.0e12, "reward_to_miners": 1900000000},
                    "pool": {"pps_enabled": True, "fee_pps_pct": 3.0},
                }
            if url == pg.HEROMINERS_NEB_STATS_URL:
                return {
                    "network": {"height": 30426, "difficulty": 4.1e12},
                    "lastblock": {"reward": 1900000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 0.22]]},
                }
            if url == pg.HEROMINERS_PEARL_STATS_URL:
                if state["market_down"]:
                    raise ConnectionError("herominers pearl down")
                return {
                    "network": {"networkHashps": 8.4e19, "difficultyTarget": 216.0},
                    "lastblock": {"reward": 100000000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.34]]},
                }
            raise RuntimeError(f"unexpected url {url}")

        client = pg.TelemetryClient(cfg, logger, fetcher=fake_fetch)

        # Healthy poll
        n1 = client.poll_neb_stats(0.0)
        m1 = client.poll_market(0.0, force=True)
        self.assertIsNotNone(n1)
        self.assertIsNotNone(m1)
        self.assertEqual(n1.source, "innovlab")
        self.assertEqual(n1.height, 30425)

        # InnovLab goes down + market API errors -> HeroMiners NEB fallback + cached market!
        state["innovlab_down"] = True
        state["market_down"] = True
        n2 = client.poll_neb_stats(5.0)
        m2 = client.poll_market(65.0)
        self.assertIsNotNone(n2)
        self.assertEqual(n2.source, "herominers")
        self.assertEqual(n2.height, 30426)
        self.assertGreater(client.innovlab_fail_streak, 0)
        self.assertEqual(m2, m1)  # cached market preserved safely

        # Recover after backoff expires
        state["innovlab_down"] = False
        n3 = client.poll_neb_stats(20.0)
        self.assertIsNotNone(n3)
        self.assertEqual(n3.source, "innovlab")
        self.assertEqual(client.innovlab_fail_streak, 0)

    def test_total_api_outage_triggers_failsafe_pure(self) -> None:
        cfg = pg.GuardConfig(
            gpu_profile="5070ti",
            min_hold_s=0.0,
            api_outage_exit_s=60.0,
            neb_poll_s=5.0,
        )
        logger = pg.GuardLogger(None, write_file=False)

        mode = {"down": False}

        def fake_fetch(url: str, timeout: float) -> dict:
            if mode["down"] and ("innovlab" in url or "neb.herominers" in url):
                raise OSError("network unreachable")
            if url == pg.INNOVLAB_STATS_URL:
                return {"network": {"height": 30425, "difficulty": 3.0e12, "reward_to_miners": 1900000000}}
            if url == pg.HEROMINERS_NEB_STATS_URL:
                return {"charts": {"price": [[0, 0.22]]}}
            if url == pg.HEROMINERS_PEARL_STATS_URL:
                return {
                    "network": {"networkHashps": 8.4e19, "difficultyTarget": 216.0},
                    "lastblock": {"reward": 100000000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.34]]},
                }
            raise RuntimeError(url)

        client = pg.TelemetryClient(cfg, logger, fetcher=fake_fetch)
        ctrl = pg.ProfitGuardController(cfg)

        n = client.poll_neb_stats(0.0)
        m = client.poll_market(0.0, force=True)
        dec = ctrl.step(n, m, now=0.0)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")

        # Both NEB APIs go dark: cached snapshot keeps NEB briefly, then >=60s forces PURE
        mode["down"] = True
        n_cached = client.poll_neb_stats(10.0)
        dec = ctrl.step(n_cached, m, now=10.0, all_api_down_s=client.neb_outage_duration_s(10.0))
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")

        n_cached2 = client.poll_neb_stats(75.0)
        dec = ctrl.step(n_cached2, m, now=75.0, all_api_down_s=client.neb_outage_duration_s(75.0))
        self.assertEqual(dec.target_mode, "PURE")

    def test_failover_pool_activation_and_health_fallback(self) -> None:
        cfg = pg.GuardConfig(
            gpu_profile="5070ti",
            neb_failover_pools=["tls://sg.neb.herominers.com:1120"],
            neb_failover_wallet="solo:neb1test.worker",
            neb_fee=0.03,
            neb_failover_fee=0.01,
            failover_api_threshold=2,
            failback_api_threshold=2,
            max_neb_crashes=2,
        )
        ctrl = pg.ProfitGuardController(cfg)
        market = make_market(prl_usd_day=3.00, neb_usd=0.22)

        # PPS paused on InnovLab -> switches to failover pool and 1% failover fee
        dec = ctrl.step(make_neb(30425, 3.0e12, pps_enabled=False), market, now=0.0)
        self.assertTrue(dec.use_failover)
        self.assertEqual(ctrl.active_neb_fee(), 0.01)

        cmd = pg.build_combined_neb_cmd(cfg, ctrl.pause_mode, use_failover=dec.use_failover)
        self.assertIn("tls://sg.neb.herominers.com:1120", cmd)
        self.assertIn("solo:neb1test.worker", cmd)
        self.assertIn("--strategy", cmd)
        self.assertIn("--pause-mode", cmd)

        # Failback when InnovLab PPS recovers for failback_api_threshold polls
        ctrl.step(make_neb(30426, 3.0e12, pps_enabled=True), market, now=5.0, innovlab_ok_streak=1)
        self.assertTrue(ctrl.use_failover)
        ctrl.step(make_neb(30427, 3.0e12, pps_enabled=True), market, now=10.0, innovlab_ok_streak=2)
        self.assertFalse(ctrl.use_failover)

        # Health fallback: worker -> nopause -> PURE cooldown
        act1 = ctrl.handle_health_failure(15.0, "CUDA_700")
        self.assertIn("FALLBACK_NOPAUSE", act1)
        self.assertEqual(ctrl.pause_mode, "nopause")

        act2 = ctrl.handle_health_failure(20.0, "CUDA unknown error")
        self.assertIn("FALLBACK_PURE_COOLDOWN", act2)
        self.assertEqual(ctrl.mode, "PURE")


class TestCliAndLogHealth(unittest.TestCase):
    def test_cli_parse_and_cmd_builders(self) -> None:
        default_cfg = pg.parse_args([])
        self.assertEqual(
            default_cfg.pearl_pools,
            [
                "stratum+ssl://sg.pearl.herominers.com:1200",
                "stratum+ssl://jp.pearl.herominers.com:1200",
                "stratum+ssl://hk.pearl.herominers.com:1200",
            ],
        )
        self.assertEqual(default_cfg.neb_pools, ["tls://fast-hk1.innovlab.cc:4370"])
        self.assertEqual(default_cfg.neb_password, "pps")
        self.assertEqual(
            default_cfg.neb_failover_pools,
            [
                "tls://fast-hk2.innovlab.cc:4370",
                "tls://neb.innovlab.cc:4370",
                "tls://hk.lproute.com:3370",
                "tls://neb.2miners.com:19494",
            ],
        )
        for p in default_cfg.neb_pools + default_cfg.neb_failover_pools:
            self.assertNotIn("herominers.com", p)

        disabled_fo = pg.parse_args(["--neb-failover-pool", "none"])
        self.assertEqual(disabled_fo.neb_failover_pools, [])

        cfg = pg.parse_args([
            "--gpu-profile", "2080ti",
            "--neb-mh", "29.5",
            "--pearl-th", "27.0",
            "--power-delta-w", "10",
            "--elec-usd-kwh", "0.12",
            "--min-hold-s", "20",
            "--neb-failover-pool", "tls://neb.2miners.com:19494",
            "--pearl-wallet", "prl1testwallet.rig0",
            "--neb-wallet", "neb1testwallet.rig0",
            "--pearl-api-key", "secret123",
            "--dry-run",
        ])
        self.assertEqual(cfg.gpu_profile, "2080ti")
        self.assertEqual(cfg.neb_mh, 29.5)
        self.assertEqual(cfg.pearl_th, 27.0)
        self.assertEqual(cfg.power_delta_w, 10.0)
        self.assertEqual(cfg.elec_usd_kwh, 0.12)
        self.assertEqual(cfg.min_hold_s, 20.0)
        self.assertEqual(cfg.neb_failover_pools, ["tls://neb.2miners.com:19494"])

        self.assertEqual(cfg.neb_password, "pps")
        self.assertEqual(cfg.neb_failover_password, "x")

        pearl_cmd = pg.build_pearl_cmd(cfg)
        self.assertEqual(pearl_cmd[0], pg.DEFAULT_PEAK_BIN)
        self.assertIn("prl1testwallet.rig0", pearl_cmd)

        prefork_cmd = pg.build_prefork_neb_cmd(cfg, "worker", use_failover=False)
        self.assertEqual(prefork_cmd[0], pg.DEFAULT_PREFORK_BIN)
        self.assertIn("--mode", prefork_cmd)
        self.assertIn("fused", prefork_cmd)
        self.assertEqual(prefork_cmd[prefork_cmd.index("--pool") + 1], "fast-hk1.innovlab.cc:4370")

        prefork_fo_cmd = pg.build_prefork_neb_cmd(cfg, "worker", use_failover=True)
        self.assertEqual(prefork_fo_cmd[prefork_fo_cmd.index("--pool") + 1], "neb.2miners.com:19494")
        self.assertEqual(pg.strip_pool_scheme("stratum+ssl://hk.lproute.com:3370"), "hk.lproute.com:3370")

        comb_cmd = pg.build_combined_neb_cmd(cfg, "worker", use_failover=False)
        self.assertEqual(comb_cmd[0], pg.DEFAULT_COMBINED_BIN)
        self.assertIn("--strategy", comb_cmd)
        self.assertIn("auto", comb_cmd)
        self.assertEqual(comb_cmd[comb_cmd.index("--password") + 1], "pps")
        self.assertEqual(comb_cmd[comb_cmd.index("--pool") + 1], "tls://fast-hk1.innovlab.cc:4370")

        api_cmd = pg.build_combined_neb_cmd(cfg, "api", use_failover=False)
        self.assertEqual(api_cmd[api_cmd.index("--pearl-api-port") + 1], "12001")
        self.assertEqual(api_cmd[api_cmd.index("--pearl-api-key") + 1], "secret123")

        failover_cmd = pg.build_combined_neb_cmd(cfg, "worker", use_failover=True)
        self.assertEqual(failover_cmd[failover_cmd.index("--password") + 1], "x")
        self.assertEqual(failover_cmd[failover_cmd.index("--pool") + 1], "tls://neb.2miners.com:19494")

    def test_status_json_and_dry_run_with_mocked_fetch(self) -> None:
        def fake_fetch(url: str, timeout: float = 8.0) -> dict:
            if url == pg.INNOVLAB_STATS_URL:
                return {
                    "network": {"height": 30425, "difficulty": 4.2e12, "reward_to_miners": 1900000000},
                    "pool": {"pps_enabled": True, "fee_pps_pct": 3.0},
                }
            if url == pg.HEROMINERS_NEB_STATS_URL:
                return {"charts": {"price": [[0, 0.22]]}}
            if url == pg.HEROMINERS_PEARL_STATS_URL:
                return {
                    "network": {"networkHashps": 8.43e19, "difficultyTarget": 216.28},
                    "lastblock": {"reward": 100000000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.34]]},
                }
            raise RuntimeError(url)

        with mock.patch.object(pg, "default_fetch_json", side_effect=fake_fetch):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = pg.main(["--gpu-profile", "5070ti", "--status", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["phase"], "POSTFORK")
            self.assertEqual(payload["recommended_mode"], "POSTFORK_NEB")
            self.assertEqual(len(payload["gpu_profiles_table"]), 37)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = pg.main([
                    "--gpu-profile", "5070ti",
                    "--pearl-wallet", "prl1testwallet.rig0",
                    "--neb-wallet", "neb1testwallet.rig0",
                    "--dry-run", "--max-ticks", "1", "--neb-poll-s", "1",
                ])
            self.assertEqual(rc2, 0)
            self.assertIn("[DRY-RUN] WOULD START POSTFORK_NEB", buf2.getvalue())

    def test_no_hardcoded_wallets_and_fail_closed(self) -> None:
        self.assertEqual(pg.DEFAULT_PEARL_WALLET, "")
        self.assertEqual(pg.DEFAULT_NEB_WALLET, "")
        with mock.patch.dict(os.environ, {}, clear=True):
            rc_fail = pg.main(["--dry-run", "--max-ticks", "1"])
            self.assertEqual(rc_fail, 2)
        with tempfile.TemporaryDirectory() as td:
            bad_cfg = os.path.join(td, "bad.json")
            with open(bad_cfg, "w", encoding="utf-8") as f:
                f.write("{broken json")
            with self.assertRaises(SystemExit):
                pg.parse_args(["--config", bad_cfg])

            good_cfg = os.path.join(td, "good.json")
            with open(good_cfg, "w", encoding="utf-8") as f:
                json.dump({"PearlWallet": "prl1cfgwallet.rig0", "NebWallet": "neb1cfgwallet.rig0", "ApiKey": "k9"}, f)
            parsed = pg.parse_args(["--config", good_cfg])
            self.assertEqual(parsed.pearl_wallet, "prl1cfgwallet.rig0")
            self.assertEqual(parsed.neb_wallet, "neb1cfgwallet.rig0")
            self.assertEqual(parsed.pearl_api_key, "k9")
            pg.validate_wallets(parsed)

            for bad_pw, bad_nw in [
                ("", "neb1ok.rig0"),
                ("YOUR_PRL.rig0", "neb1ok.rig0"),
                ("prl1ok.rig0", "<YOUR_NEB>.rig0"),
                ("neb1wrongprefix.rig0", "neb1ok.rig0"),
            ]:
                with self.assertRaises(ValueError):
                    pg.validate_wallets(pg.GuardConfig(pearl_wallet=bad_pw, neb_wallet=bad_nw))

    def test_log_health_cuda_and_stratum_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            peak_log = os.path.join(td, "peak.log")
            neb_log = os.path.join(td, "neb.log")
            with open(peak_log, "w", encoding="utf-8") as f:
                f.write("mining ok\n")
            with open(neb_log, "w", encoding="utf-8") as f:
                f.write("[STRATUM:0] Disconnected -> yielding GPU until reconnect\n")

            cfg = pg.GuardConfig(
                peak_log=peak_log,
                neb_log=neb_log,
                stratum_failover_s=30.0,
                dry_run=False,
            )
            pm = pg.ProcessManager(cfg, pg.GuardLogger(None, write_file=False))
            ok, fatal, _reason, s_bad = pm.check_health(now=100.0)
            self.assertTrue(ok)
            self.assertFalse(fatal)
            self.assertFalse(s_bad)

            # Still disconnected after 35s -> stratum_unhealthy=True
            ok, fatal, _reason, s_bad = pm.check_health(now=135.0)
            self.assertTrue(ok)
            self.assertTrue(s_bad)

            # CUDA error injected -> unhealthy
            with open(neb_log, "a", encoding="utf-8") as f:
                f.write("[CUDA ERR] illegal address\n")
            ok, fatal, reason, _ = pm.check_health(now=140.0)
            self.assertFalse(ok)
            self.assertFalse(fatal)
            self.assertIn("CUDA marker", reason)

    def test_resume_pearl_workers_refreshes_pids_and_sends_sigcont(self) -> None:
        cfg = pg.GuardConfig(dry_run=False)
        pm = pg.ProcessManager(cfg, pg.GuardLogger(None, write_file=False))
        fake_proc = mock.MagicMock()
        fake_proc.pid = 1000
        fake_proc.poll.return_value = None
        pm.pearl_proc = fake_proc
        pm.peak_workers = {1001}

        sigcont = getattr(pg.signal, "SIGCONT", 18)
        with (
            mock.patch.object(pg.signal, "SIGCONT", sigcont, create=True),
            mock.patch.object(pg, "find_peak_worker_pids", return_value={1001, 1002}) as m_find,
            mock.patch.object(pg.os, "kill") as m_kill,
        ):
            pm.resume_pearl_workers()

        m_find.assert_called_once_with(1000, cfg.pearl_proc_name)
        self.assertEqual(pm.peak_workers, {1001, 1002})
        killed_pids = {call.args for call in m_kill.call_args_list}
        self.assertEqual(killed_pids, {(1001, sigcont), (1002, sigcont)})

    def test_pqminer_v3_hop_profile_api_resume_and_zero_dev_fee(self) -> None:
        cfg_hop = pg.parse_args(["--gpu-profile", "5070ti", "--pearl-miner", "pqminer-v3-hop"])
        self.assertEqual(cfg_hop.pearl_miner, "pqminer-v3-hop")
        self.assertEqual(cfg_hop.pause_mode, "api")
        self.assertEqual(cfg_hop.pearl_dev_fee, 0.0)
        self.assertEqual(cfg_hop.peak_bin, pg.DEFAULT_PQHOP_BIN)
        self.assertEqual(cfg_hop.pearl_proc_name, "pqminer-v3-hop")
        self.assertEqual(cfg_hop.pearl_ctl_sock, pg.DEFAULT_PQHOP_CTL_SOCK)
        self.assertEqual(cfg_hop.power_delta_w, pg.GPU_PROFILES["5070ti"].pqhop_power_delta_w)

        cfg_peak = pg.parse_args(["--gpu-profile", "5070ti", "--pearl-miner", "peakminer"])
        self.assertEqual(cfg_peak.pause_mode, "worker")
        self.assertEqual(cfg_peak.pearl_dev_fee, 0.02)
        self.assertEqual(cfg_peak.peak_bin, pg.DEFAULT_PEAK_BIN)

        # 0% dev fee yields higher net Pearl USD/day by 1 / 0.98 than 2% dev fee
        r_hop = pg.compute_pearl_usd_day(228.0, 8.4e19, 1000.0, 150.0, 1.34, 0.01, cfg_hop.pearl_dev_fee)
        r_peak = pg.compute_pearl_usd_day(228.0, 8.4e19, 1000.0, 150.0, 1.34, 0.01, cfg_peak.pearl_dev_fee)
        self.assertAlmostEqual(r_hop * 0.98, r_peak, places=8)

        pearl_cmd = pg.build_pearl_cmd(cfg_hop)
        self.assertEqual(pearl_cmd[0], pg.DEFAULT_PQHOP_BIN)
        self.assertIn("--ctl-sock", pearl_cmd)
        self.assertEqual(pearl_cmd[pearl_cmd.index("-a") + 1], "12001")

        prefork_cmd = pg.build_prefork_neb_cmd(cfg_hop, cfg_hop.pause_mode)
        self.assertEqual(prefork_cmd[prefork_cmd.index("--pause-mode") + 1], "api")
        self.assertEqual(prefork_cmd[prefork_cmd.index("--pearl-api-port") + 1], "12001")

        comb_cmd = pg.build_combined_neb_cmd(
            cfg_hop, cfg_hop.pause_mode, use_failover=False, asert_max_diff_gh=18500.0
        )
        self.assertEqual(comb_cmd[comb_cmd.index("--pause-mode") + 1], "api")
        self.assertEqual(comb_cmd[comb_cmd.index("--pearl-api-port") + 1], "12001")
        self.assertEqual(comb_cmd[comb_cmd.index("--asert-max-diff") + 1], "18500.0000")

        # API pause mode must call send_pearl_api_resume on resume_pearl_workers()
        pm = pg.ProcessManager(cfg_hop, pg.GuardLogger(None, write_file=False))
        with mock.patch.object(pg, "send_pearl_api_resume", return_value=True) as m_api_res:
            pm.resume_pearl_workers()
        m_api_res.assert_called_once_with(12001, "")

    def test_cutover_resets_min_hold_and_keep_warm_dry_run(self) -> None:
        # Even if prefork switched 3s before block 30,420, cutover resets min_hold cleanly
        cfg = pg.GuardConfig(
            gpu_profile="5070ti",
            neb_mh=103.9,
            pearl_th=228.0,
            power_delta_w=0.0,
            min_hold_s=15.0,
            prefork_check_s=300.0,
            neb_keep_warm=True,
        )
        ctrl = pg.ProfitGuardController(cfg)
        market = make_market(prl_usd_day=3.00, neb_usd=0.35)
        d_be = pg.compute_breakeven_difficulty(103.9, 19.0, 0.35, 0.03, 3.00, 0.0, 0.115)

        # Init PREFORK_DUAL at t=0, then block 30,420 arrives with deep dip at t=3 (< 15s min_hold!)
        ctrl.step(make_neb(30419, difficulty=2.0e14, pps_units_per_hs_day=2.0), market, now=0.0)
        self.assertEqual(ctrl.mode, "PREFORK_DUAL")
        dec = ctrl.step(make_neb(30420, difficulty=(d_be / 1.03) * 0.8), market, now=3.0)
        self.assertTrue(dec.cutover_triggered)
        self.assertEqual(dec.target_mode, "POSTFORK_NEB")
        self.assertFalse(dec.held_by_min_hold)
        self.assertAlmostEqual(dec.asert_max_diff_gh, (d_be / 0.98) / 1e9, places=3)

        # Dry-run with --neb-keep-warm on shock-trap (PURE post-30420 -> warm-yield) then dip (active)
        polls = iter([
            {"network": {"height": 30420, "difficulty": 1.0e15, "reward_to_miners": 1900000000}},
            {"network": {"height": 30425, "difficulty": 4.0e12, "reward_to_miners": 1900000000}},
        ])

        def fake_fetch(url: str, timeout: float = 8.0) -> dict:
            if url == pg.INNOVLAB_STATS_URL:
                return next(polls)
            if url == pg.HEROMINERS_NEB_STATS_URL:
                return {"charts": {"price": [[0, 0.35]]}}
            if url == pg.HEROMINERS_PEARL_STATS_URL:
                return {
                    "network": {"networkHashps": 8.43e19, "difficultyTarget": 216.28},
                    "lastblock": {"reward": 100000000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.37]]},
                }
            raise RuntimeError(url)

        with mock.patch.object(pg, "default_fetch_json", side_effect=fake_fetch):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = pg.main([
                    "--gpu-profile", "5070ti",
                    "--pearl-miner", "pqminer-v3-hop",
                    "--pearl-wallet", "prl1testwallet.rig0",
                    "--neb-wallet", "neb1testwallet.rig0",
                    "--neb-keep-warm",
                    "--min-hold-s", "0",
                    "--neb-poll-s", "1",
                    "--max-ticks", "2",
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("WOULD START PEARL: /root/pqminer_v3_hop/build/pqminer-v3-hop", out)
            self.assertIn("warm_yield=True", out)
            self.assertIn("--asert-max-diff 0.0001", out)
            self.assertIn("warm_yield=False", out)

    def test_keep_warm_respects_fatal_exit_and_crash_cooldown(self) -> None:
        cfg = pg.GuardConfig(
            gpu_profile="5070ti",
            neb_keep_warm=True,
            dry_run=False,
            neb_poll_s=1.0,
            max_ticks=3,
            crash_cooldown_s=120.0,
        )
        ctrl = pg.ProfitGuardController(cfg)
        market = make_market(prl_usd_day=3.00, neb_usd=0.35)
        ctrl.step(make_neb(30420, difficulty=1.0e15), market, now=10.0)
        self.assertTrue(pg.should_keep_neb_warm(cfg, ctrl, now=10.0))

        # Fatal rc=2 sets crash_cooldown_until -> should_keep_neb_warm must immediately turn False
        ctrl.record_neb_crash(now=15.0, returncode=2)
        self.assertFalse(pg.should_keep_neb_warm(cfg, ctrl, now=15.0))
        self.assertFalse(pg.should_keep_neb_warm(cfg, ctrl, now=100.0))
        self.assertTrue(pg.should_keep_neb_warm(cfg, ctrl, now=140.0))

        # End-to-end run_guard check: warm-yield hits rc=2 on tick 2 -> must stop_neb and NOT respawn
        def fake_fetch(url: str, timeout: float = 8.0) -> dict:
            if url == pg.INNOVLAB_STATS_URL:
                return {"network": {"height": 30420, "difficulty": 1.0e15, "reward_to_miners": 1900000000}}
            if url == pg.HEROMINERS_NEB_STATS_URL:
                return {"charts": {"price": [[0, 0.35]]}}
            if url == pg.HEROMINERS_PEARL_STATS_URL:
                return {
                    "network": {"networkHashps": 8.43e19, "difficultyTarget": 216.28},
                    "lastblock": {"reward": 100000000000},
                    "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.37]]},
                }
            raise RuntimeError(url)

        fake_pearl = mock.MagicMock()
        fake_pearl.poll.return_value = None
        fake_neb = mock.MagicMock()
        fake_neb.poll.side_effect = [2, 2]  # exited rc=2 on tick 2
        fake_neb.returncode = 2

        start_calls = []
        stop_calls = []

        def fake_ensure_pearl(self_pm):
            self_pm.pearl_proc = fake_pearl

        def fake_start_neb(self_pm, kind, pause_mode, use_failover, asert_max_diff_gh=0.0, warm_yield=False):
            start_calls.append((kind, warm_yield, asert_max_diff_gh))
            self_pm.neb_proc = fake_neb
            self_pm.active_neb_kind = kind
            self_pm.active_neb_pause_mode = pause_mode
            self_pm.active_neb_failover = use_failover
            self_pm.active_neb_asert_max_diff_gh = asert_max_diff_gh
            self_pm.active_neb_warm_yield = warm_yield

        def fake_stop_neb(self_pm):
            stop_calls.append(self_pm.active_neb_kind)
            self_pm.neb_proc = None
            self_pm.active_neb_kind = ""
            self_pm.active_neb_pause_mode = ""
            self_pm.active_neb_failover = False
            self_pm.active_neb_asert_max_diff_gh = 0.0
            self_pm.active_neb_warm_yield = False

        # Monotonic clock advancing 2s per tick (< 120s cooldown)
        mono_vals = iter([0.0, 1.0, 1.1, 2.0, 2.1, 3.0, 3.1, 4.0, 4.1, 5.0])
        with (
            mock.patch.object(pg, "default_fetch_json", side_effect=fake_fetch),
            mock.patch.object(pg.ProcessManager, "ensure_pearl_running", fake_ensure_pearl),
            mock.patch.object(pg.ProcessManager, "start_neb", fake_start_neb),
            mock.patch.object(pg.ProcessManager, "stop_neb", fake_stop_neb),
            mock.patch.object(pg.ProcessManager, "stop_pearl", lambda self_pm: None),
            mock.patch.object(pg.GuardLogger, "log", lambda self_lg, msg: None),
            mock.patch.object(pg.time, "monotonic", side_effect=lambda: next(mono_vals, 6.0)),
            mock.patch.object(pg.time, "sleep", lambda _s: None),
        ):
            rc = pg.run_guard(cfg)

        self.assertEqual(rc, 0)
        # Only started warm_yield ONCE on tick 1; rc=2 on tick 2 must stop and never respawn
        self.assertEqual(start_calls, [("POSTFORK_NEB", True, 0.0001)])
        self.assertIn("POSTFORK_NEB", stop_calls)

    def test_gpu_profile_aliases_and_nvidia_smi_matching(self) -> None:
        # Aliases resolve cleanly in parse_args
        for alias, canonical in pg.GPU_PROFILE_ALIASES.items():
            cfg = pg.parse_args(["--gpu-profile", alias])
            self.assertEqual(cfg.gpu_profile, canonical)
            self.assertEqual(cfg.pearl_th, pg.GPU_PROFILES[canonical].pearl_th)

        # Exact nvidia-smi name + VRAM matching (all tricky variants across 20/30/40/50)
        cases = [
            ("NVIDIA GeForce RTX 5090 D", 32607, "5090d"),
            ("NVIDIA GeForce RTX 5090", 32607, "5090"),
            ("NVIDIA GeForce RTX 5080", 16303, "5080"),
            ("NVIDIA GeForce RTX 5070 Ti", 16303, "5070ti"),
            ("NVIDIA GeForce RTX 5070", 12282, "5070"),
            ("NVIDIA GeForce RTX 5060 Ti", 16311, "5060ti16g"),
            ("NVIDIA GeForce RTX 5060 Ti", 8151, "5060ti"),
            ("NVIDIA GeForce RTX 5060", 8151, "5060"),
            ("NVIDIA GeForce RTX 4090 D", 24564, "4090d"),
            ("NVIDIA GeForce RTX 4090", 24564, "4090"),
            ("NVIDIA GeForce RTX 4080 SUPER", 16376, "4080s"),
            ("NVIDIA GeForce RTX 4070 Ti SUPER", 16376, "4070tis"),
            ("NVIDIA GeForce RTX 4070 Ti", 12282, "4070ti"),
            ("NVIDIA GeForce RTX 4070 SUPER", 12282, "4070s"),
            ("NVIDIA GeForce RTX 4060 Ti", 16380, "4060ti16g"),
            ("NVIDIA GeForce RTX 4060 Ti", 8188, "4060ti"),
            ("NVIDIA GeForce RTX 4060", 8188, "4060"),
            ("NVIDIA GeForce RTX 3090 Ti", 24564, "3090ti"),
            ("NVIDIA GeForce RTX 3080 Ti", 12288, "3080ti"),
            ("NVIDIA GeForce RTX 3080", 12288, "3080_12g"),
            ("NVIDIA GeForce RTX 3080", 10240, "3080_10g"),
            ("NVIDIA GeForce RTX 3070 Ti", 8192, "3070ti"),
            ("NVIDIA GeForce RTX 3060 Ti", 8192, "3060ti"),
            ("NVIDIA GeForce RTX 3060", 12288, "3060_12g"),
            ("NVIDIA GeForce RTX 3060", 8192, "3060_8g"),
            ("NVIDIA GeForce RTX 2080 Ti", 11264, "2080ti"),
            ("NVIDIA GeForce RTX 2080 SUPER", 8192, "2080s"),
            ("NVIDIA GeForce RTX 2070 SUPER", 8192, "2070s"),
            ("NVIDIA GeForce RTX 2060 SUPER", 8192, "2060s"),
            ("NVIDIA GeForce RTX 2060", 12288, "2060_12g"),
            ("NVIDIA GeForce RTX 2060", 6144, "2060"),
        ]
        for raw_name, vram_mib, expected in cases:
            self.assertEqual(
                pg.match_gpu_profile_from_nvidia_smi(raw_name, vram_mib),
                expected,
                msg=f"{raw_name} ({vram_mib} MiB)",
            )
        self.assertIsNone(pg.match_gpu_profile_from_nvidia_smi("NVIDIA GTX 1080 Ti", 11264))

        # Mocked nvidia-smi subprocess multi-GPU selection + parse_args("--gpu-profile auto")
        fake_stdout = "0, NVIDIA GeForce RTX 5070 Ti, 16303\n1, NVIDIA GeForce RTX 3060, 12288\n"
        fake_proc = mock.MagicMock(returncode=0, stdout=fake_stdout)
        with mock.patch.object(pg.subprocess, "run", return_value=fake_proc):
            key0, desc0 = pg.detect_gpu_profile_via_nvidia_smi(0)
            key1, desc1 = pg.detect_gpu_profile_via_nvidia_smi(1)
            self.assertEqual(key0, "5070ti")
            self.assertIn("5070 Ti", desc0)
            self.assertEqual(key1, "3060_12g")
            self.assertIn("3060", desc1)

            cfg_auto = pg.parse_args(["--gpu-profile", "auto", "--gpu", "1"])
            self.assertEqual(cfg_auto.gpu_profile, "3060_12g")
            self.assertEqual(cfg_auto.pearl_th, pg.GPU_PROFILES["3060_12g"].pearl_th)
            self.assertEqual(cfg_auto.neb_mh, pg.GPU_PROFILES["3060_12g"].neb_mh)
            self.assertIn("3060", cfg_auto.auto_detected_gpu)

        # Fallback when nvidia-smi is missing
        with mock.patch.object(pg.subprocess, "run", side_effect=OSError("missing")):
            key_fb, desc_fb = pg.detect_gpu_profile_via_nvidia_smi(0)
            self.assertEqual(key_fb, "5070ti")
            self.assertIn("unavailable", desc_fb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
