"""Offline regressions for v4.9.2. Never contact a pool or signal a real miner."""
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import neb_solo_bridge as bridge
import profit_guard_v110 as pg


class BridgeReconnectTest(unittest.TestCase):
    def test_disconnect_fails_pending_and_queued_before_reconnect(self):
        b = bridge.SoloBridge("mock", 0, "mock", 0, "", "")
        old, unsent, fresh = Mock(), Mock(), Mock()
        first, second = Mock(), Mock()
        b.submit_q.put((old, 101, 1, b"", 1, 1))

        def drop(_):
            b.models[0] = ("old", "model")
            b.latest_job = b.job_map["1"] = Mock()
            b.submit_q.put((unsent, 102, 1, b"", 1, 1))
            return b""

        def reply(_):
            b.stop_ev.set()
            return bridge.pack_frame(bridge.MSG_RESULT, bytes([1, 0]))

        def connect(*args, **kwargs):
            if not first.recv.called:
                return first
            b.submit_q.put((fresh, 202, 2, b"", 2, 2))
            return second

        first.recv.side_effect = drop
        second.recv.side_effect = reply
        with patch.object(bridge.socket, "create_connection", side_effect=connect), \
             patch.object(bridge.time, "sleep"), patch.object(b.stop_ev, "wait"):
            b.node_loop()
        for cli, rid, result in ((old, 101, False), (unsent, 102, False), (fresh, 202, True)):
            cli.send_lines.assert_called_once()
            msg = json.loads(cli.send_lines.call_args.args[0][0])
            self.assertEqual((msg["id"], msg["result"]), (rid, result))
        self.assertEqual(second.sendall.call_count, 2)  # hello + new submission only
        self.assertTrue(b.pending_results.empty())
        self.assertIsNone(b.latest_job)
        self.assertFalse(b.job_map or b.models)

    def test_partial_send_ends_session(self):
        b = bridge.SoloBridge("mock", 0, "mock", 0, "", "")
        cli, sock = Mock(), Mock()
        b.submit_q.put((cli, 77, 1, b"", 1, 1))
        sock.sendall.side_effect = [None, ConnectionError("partial write")]
        def stop(*args):
            b.stop_ev.set()
            return b""
        sock.recv.side_effect = stop
        with patch.object(bridge.socket, "create_connection", return_value=sock), \
             patch.object(bridge.time, "sleep", side_effect=stop), patch.object(b.stop_ev, "wait", side_effect=stop):
            b.node_loop()
        sock.recv.assert_not_called()
        cli.send_lines.assert_called_once()
        self.assertFalse(json.loads(cli.send_lines.call_args.args[0][0])["result"])


class GuardIsolationTest(unittest.TestCase):
    def setUp(self):
        self.pm = pg.ProcessManager(pg.GuardConfig(), pg.GuardLogger(None, write_file=False))

    def test_shutdown_targets_owned_groups_only(self):
        for kind in ("", "PREFORK_DUAL", "POSTFORK_NEB"):
            with self.subTest(kind=kind), patch.object(pg.subprocess, "run") as run, \
                 patch.object(pg, "kill_proc_group") as stop, patch.object(pg.os, "kill") as signal:
                self.pm.active_neb_kind = kind
                neb = self.pm.neb_proc = Mock() if kind else None
                pearl = self.pm.pearl_proc = Mock() if kind else None
                self.pm.peak_workers = {999}
                self.pm.stop_neb()
                self.pm.stop_pearl()
                self.assertEqual([c.args[0] for c in stop.call_args_list], [neb, pearl])
                run.assert_not_called()
                signal.assert_not_called()

    def test_resume_revalidates_worker_ids(self):
        self.pm.pearl_proc = Mock(pid=111)
        self.pm.pearl_proc.poll.return_value = None
        self.pm.peak_workers = {222}
        with patch.object(pg, "find_peak_worker_pids", return_value={333}), \
             patch.object(pg.signal, "SIGCONT", 18, create=True), patch.object(pg.os, "kill") as signal:
            self.pm.resume_pearl_workers()
            signal.assert_called_once_with(333, 18)

    def test_per_gpu_defaults_and_overrides(self):
        zero, one = [pg.parse_args(["--pearl-miner", "pqminer-v3-hop", "--gpu", str(i)]) for i in (0, 1)]
        for key in ("pearl_api_port", "pearl_ctl_sock", "peak_log", "peak_boot_log", "neb_log", "log_path"):
            self.assertNotEqual(getattr(zero, key), getattr(one, key), key)
        cfg = pg.parse_args(["--gpu", "2", "--pearl-api-port", "14111", "--neb-log", "chosen.log"])
        self.assertEqual((cfg.pearl_api_port, cfg.neb_log), (14111, "chosen.log"))

    def test_both_engines_receive_pearl_session(self):
        self.pm.pearl_proc = Mock(pid=1234)
        self.pm.pearl_proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as d, patch.object(pg.subprocess, "Popen") as spawn, \
             patch.object(pg.subprocess, "run"), patch.object(self.pm, "resume_pearl_workers"), \
             patch.object(pg, "kill_proc_group"):
            self.pm.cfg.neb_log = os.path.join(d, "neb.log")
            try:
                for kind in ("PREFORK_DUAL", "POSTFORK_NEB"):
                    self.pm.start_neb(kind, "worker", False)
                    self.assertEqual(spawn.call_args.kwargs["env"].get("PQMINER_PEARL_SID"), "1234")
            finally:
                self.pm.stop_neb()


class MarketExpiryTest(unittest.TestCase):
    def setUp(self):
        self.failed = set()
        self.cfg = pg.GuardConfig(neb_keep_warm=True)
        self.client = pg.TelemetryClient(self.cfg, pg.GuardLogger(None, write_file=False), self.fetch)
        self.ctrl = pg.ProfitGuardController(self.cfg)
        self.neb = pg.NebNetworkSnapshot(43000, 1e12)
        self.start = self.client.poll_market(0)
        self.assertEqual(self.ctrl.step(self.neb, self.start, 0).target_mode, "POSTFORK_NEB")

    def fetch(self, url, timeout):
        if url in self.failed:
            raise TimeoutError(url)
        if url == pg.HEROMINERS_PEARL_STATS_URL:
            return {"network": {"networkHashps": 8.4e19, "difficultyTarget": 216},
                    "lastblock": {"reward": 100000000000}, "config": {"coinUnits": 100000000},
                    "charts": {"price": [[0, 1.34]]}}
        if url == pg.COINGECKO_NEB_PRICE_URL:
            return {"neural-engine-byte": {"usd": 0.23}}
        return {"charts": {"price": [[0, 0.22]]}}

    def test_partial_neb_outage_does_not_refresh_price_age(self):
        self.failed.update((pg.HEROMINERS_NEB_STATS_URL, pg.COINGECKO_NEB_PRICE_URL))
        for t in range(60, 601, 60):
            self.assertEqual(self.client.poll_market(t).fetched_at, 0)
        self.check_expiry()
        self.failed.remove(pg.COINGECKO_NEB_PRICE_URL)
        recovered = self.client.poll_market(700)
        self.assertEqual((recovered.source, recovered.fetched_at), ("coingecko", 700))
        self.assertEqual(self.ctrl.step(self.neb, recovered, 700).target_mode, "POSTFORK_NEB")

    def test_pearl_outage_expires_between_polls(self):
        self.failed.add(pg.HEROMINERS_PEARL_STATS_URL)
        self.assertEqual(self.client.poll_market(600), self.start)
        self.check_expiry()
        self.assertIsNone(self.client.poll_market(3600))

    def check_expiry(self):
        self.assertIsNone(self.client.poll_market(601))
        self.assertEqual(self.ctrl.step(self.neb, None, 601).target_mode, "PURE")
        self.assertFalse(pg.should_keep_neb_warm(self.cfg, self.ctrl, 601))


if __name__ == "__main__":
    unittest.main()
