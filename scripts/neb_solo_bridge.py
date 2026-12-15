#!/usr/bin/env python3
"""Local neb-node binary work service (<-> neb-pool/1 JSON-RPC) SOLO bridge.

Speaks SilasEigen/neb spec/node.md section 7.1 binary frames on 127.0.0.1:<work_port>
and serves neb-pool/1 JSON-RPC on 127.0.0.1:<listen_port> for PQminer.
Gates job forwarding behind smart_dual_market.json tip_height so an unsynced
node never feeds stale blocks.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

MSG_HELLO = 1
MSG_JOB = 2
MSG_SET_SHARE_TARGET = 3
MSG_SUBMIT = 4
MSG_RESULT = 5
MSG_SHARE = 6
MSG_MODEL = 7
MAX_FRAME = 2 * 1024 * 1024

CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
BECH32M_CONST = 0x2BC830A3
GEN = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]


def _polymod(values: List[int]) -> int:
    chk = 1
    for v in values:
        top = chk >> 25
        chk = ((chk & 0x01FFFFFF) << 5) ^ v
        for i in range(5):
            if (top >> i) & 1:
                chk ^= GEN[i]
    return chk


def _hrp_expand(hrp: str) -> List[int]:
    return [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]


def _convert_bits(data: List[int], from_bits: int, to_bits: int, pad: bool) -> Optional[List[int]]:
    acc = 0
    bits = 0
    out: List[int] = []
    max_v = (1 << from_bits) - 1
    max_out = (1 << to_bits) - 1
    for v in data:
        if v < 0 or v > max_v:
            return None
        acc = (acc << from_bits) | v
        bits += from_bits
        while bits >= to_bits:
            bits -= to_bits
            out.append((acc >> bits) & max_out)
    if pad:
        if bits > 0:
            out.append((acc << (to_bits - bits)) & max_out)
    elif bits >= from_bits or ((acc << (to_bits - bits)) & max_out) != 0:
        return None
    return out


def decode_neb_address(addr: str) -> bytes:
    """Decode a bech32m neb1... type-1 address into 32-byte lock_data."""
    base = addr.strip().split(".", 1)[0]
    if not base or (base != base.lower() and base != base.upper()):
        raise ValueError("mixed-case or empty address")
    low = base.lower()
    pos = low.rfind("1")
    if pos <= 0 or pos + 7 > len(low):
        raise ValueError("missing separator")
    hrp = low[:pos]
    if hrp != "neb":
        raise ValueError(f"wrong prefix {hrp!r}")
    vals = []
    for ch in low[pos + 1 :]:
        idx = CHARSET.find(ch)
        if idx < 0:
            raise ValueError(f"bad char {ch!r}")
        vals.append(idx)
    if _polymod(_hrp_expand(hrp) + vals) != BECH32M_CONST:
        raise ValueError("bad bech32m checksum")
    raw = _convert_bits(vals[:-6], 5, 8, False)
    if raw is None or len(raw) != 32:
        raise ValueError(f"expected 32-byte lock, got {0 if raw is None else len(raw)}")
    return bytes(raw)


def encode_neb_address(lock_data: bytes) -> str:
    if len(lock_data) != 32:
        raise ValueError("lock_data must be 32 bytes")
    data5 = _convert_bits(list(lock_data), 8, 5, True)
    assert data5 is not None
    mod = _polymod(_hrp_expand("neb") + data5 + [0] * 6) ^ BECH32M_CONST
    chk = [(mod >> (5 * (5 - i))) & 31 for i in range(6)]
    return "neb1" + "".join(CHARSET[v] for v in (data5 + chk))


def pack_varint(v: int) -> bytes:
    if v < 0xFD:
        return struct.pack("<B", v)
    if v <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", v)
    if v <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", v)
    return b"\xff" + struct.pack("<Q", v)


def unpack_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    if pos >= len(buf):
        raise ValueError("unexpected end reading varint")
    b = buf[pos]
    pos += 1
    if b < 0xFD:
        return b, pos
    if b == 0xFD:
        if pos + 2 > len(buf):
            raise ValueError("truncated u16 varint")
        v = struct.unpack_from("<H", buf, pos)[0]
        if v < 0xFD:
            raise ValueError("non-canonical u16 varint")
        return v, pos + 2
    if b == 0xFE:
        if pos + 4 > len(buf):
            raise ValueError("truncated u32 varint")
        v = struct.unpack_from("<I", buf, pos)[0]
        if v <= 0xFFFF:
            raise ValueError("non-canonical u32 varint")
        return v, pos + 4
    if pos + 8 > len(buf):
        raise ValueError("truncated u64 varint")
    v = struct.unpack_from("<Q", buf, pos)[0]
    if v <= 0xFFFFFFFF:
        raise ValueError("non-canonical u64 varint")
    return v, pos + 8


def pack_bytes(b: bytes) -> bytes:
    return pack_varint(len(b)) + b


def unpack_bytes(buf: bytes, pos: int) -> Tuple[bytes, int]:
    n, pos = unpack_varint(buf, pos)
    if n > MAX_FRAME or pos + n > len(buf):
        raise ValueError(f"bad bytes len={n}")
    return buf[pos : pos + n], pos + n


def pack_frame(msg_type: int, payload: bytes) -> bytes:
    return struct.pack("<IB", 1 + len(payload), msg_type) + payload


def parse_frame(buf: bytearray) -> Optional[Tuple[int, bytes]]:
    if len(buf) < 4:
        return None
    length = struct.unpack_from("<I", buf, 0)[0]
    if length == 0 or length > MAX_FRAME:
        raise ValueError(f"invalid frame length {length}")
    if len(buf) < 4 + length:
        return None
    msg_type = buf[4]
    payload = bytes(buf[5 : 4 + length])
    del buf[: 4 + length]
    return msg_type, payload


def encode_hello(name: str = "pqminer-solo-bridge/1.2") -> bytes:
    payload = struct.pack("<H", 1) + pack_bytes(name.encode("utf-8"))
    return pack_frame(MSG_HELLO, payload)


def encode_submit(job_id: int, extranonce: bytes, ntime: int, nonce: int) -> bytes:
    payload = struct.pack("<Q", job_id) + pack_bytes(extranonce) + struct.pack("<II", ntime, nonce)
    return pack_frame(MSG_SUBMIT, payload)


def decode_result(payload: bytes) -> Tuple[bool, int]:
    if len(payload) != 2:
        raise ValueError("result must be 2 bytes")
    return (payload[0] == 1), payload[1]


def decode_model(payload: bytes) -> Tuple[int, bytes, bytes]:
    if len(payload) < 33:
        raise ValueError("model too short")
    return payload[0], payload[1:33], payload[33:]


@dataclass
class NodeJob:
    job_id: int
    clean: bool
    version: int
    parent: bytes
    time_start: int
    time_window: int
    bits: int
    target: bytes
    share_target: bytes
    cb_prefix: bytes
    cb_suffix: bytes
    extranonce_size: int
    branch: List[bytes]
    tx_count: int
    shares_root: bytes
    height: int
    expiry: int


def decode_job(p: bytes) -> NodeJob:
    pos = 0
    job_id, clean_u8, version = struct.unpack_from("<QBI", p, pos)
    pos += 13
    parent = p[pos : pos + 32]
    pos += 32
    time_start, time_window, bits = struct.unpack_from("<III", p, pos)
    pos += 12
    target = p[pos : pos + 32]
    pos += 32
    share_target = p[pos : pos + 32]
    pos += 32
    cb_prefix, pos = unpack_bytes(p, pos)
    cb_suffix, pos = unpack_bytes(p, pos)
    extranonce_size = p[pos]
    pos += 1
    br_cnt, pos = unpack_varint(p, pos)
    if br_cnt > 4096:
        raise ValueError(f"branch too long: {br_cnt}")
    branch = []
    for _ in range(br_cnt):
        branch.append(p[pos : pos + 32])
        pos += 32
    tx_count = struct.unpack_from("<I", p, pos)[0]
    pos += 4
    shares_root = p[pos : pos + 32]
    pos += 32
    height, expiry = struct.unpack_from("<II", p, pos)
    pos += 8
    if pos != len(p):
        raise ValueError(f"trailing bytes in job: {len(p) - pos}")
    return NodeJob(
        job_id=job_id,
        clean=(clean_u8 == 1),
        version=version,
        parent=parent,
        time_start=time_start,
        time_window=time_window,
        bits=bits,
        target=target,
        share_target=share_target,
        cb_prefix=cb_prefix,
        cb_suffix=cb_suffix,
        extranonce_size=extranonce_size,
        branch=branch,
        tx_count=tx_count,
        shares_root=shares_root,
        height=height,
        expiry=expiry,
    )


def encode_job_for_test(j: NodeJob) -> bytes:
    out = bytearray()
    out += struct.pack("<QBI", j.job_id, 1 if j.clean else 0, j.version)
    out += j.parent
    out += struct.pack("<III", j.time_start, j.time_window, j.bits)
    out += j.target
    out += j.share_target
    out += pack_bytes(j.cb_prefix)
    out += pack_bytes(j.cb_suffix)
    out += struct.pack("<B", j.extranonce_size)
    out += pack_varint(len(j.branch))
    for b in j.branch:
        out += b
    out += struct.pack("<I", j.tx_count)
    out += j.shares_root
    out += struct.pack("<II", j.height, j.expiry)
    return pack_frame(MSG_JOB, bytes(out))


def target_to_diff(target: bytes) -> float:
    t_int = int.from_bytes(target, "little")
    return float((1 << 256) / t_int) if t_int > 0 else 1.0


class SoloBridge:
    def __init__(self, work_host: str, work_port: int, listen_host: str, listen_port: int,
                 market_json: str, dataset_hash_hex: str) -> None:
        self.work_host = work_host
        self.work_port = work_port
        self.listen_host = listen_host
        self.listen_port = listen_port
        self.market_json = market_json
        self.dataset_hash_hex = dataset_hash_hex
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.models: Dict[int, Tuple[str, str]] = {}  # slot -> (wh_hex, b64)
        self.latest_job: Optional[NodeJob] = None
        self.job_map: Dict[str, NodeJob] = {}
        self.node_sock: Optional[socket.socket] = None
        self.submit_q: "queue.Queue[Tuple[ClientConn, int, int, bytes, int, int]]" = queue.Queue()
        self.pending_results: "queue.Queue[Tuple[ClientConn, int, int, int]]" = queue.Queue()
        self.clients: List["ClientConn"] = []
        self.ex1_seq = 1
        self.last_sync_log_t = 0.0

    def read_market_tip_height(self) -> int:
        if not self.market_json or not os.path.exists(self.market_json):
            return 0
        try:
            with open(self.market_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            return int(data.get("tip_height", 0) or 0)
        except Exception:
            return 0

    def build_model_msgs(self) -> List[str]:
        out = []
        for slot in sorted(self.models.keys()):
            wh_hex, b64 = self.models[slot]
            out.append(json.dumps({"id": None, "method": "mining.set_model", "params": [wh_hex, slot, b64]}))
        return out

    def build_job_msgs(self, j: NodeJob, proto: str = "neb-pool/1") -> List[str]:
        wh0 = self.models.get(0, ("", ""))[0]
        wh1 = self.models.get(1, ("", ""))[0]
        if not wh0 or not wh1:
            return []
        tgt_msg = json.dumps({"id": None, "method": "mining.set_target", "params": [j.target.hex()]})
        if proto == "stratum_v1":
            diff = target_to_diff(j.target)
            diff_msg = json.dumps({"id": None, "method": "mining.set_difficulty", "params": [diff]})
            notify = {
                "id": None,
                "method": "mining.notify",
                "params": [
                    str(j.job_id),
                    j.parent.hex(),
                    j.cb_prefix.hex(),
                    j.cb_suffix.hex(),
                    [b.hex() for b in j.branch],
                    f"{j.version:08x}",
                    f"{j.bits:08x}",
                    f"{j.time_start:08x}",
                    bool(j.clean),
                    int(j.height),
                    [wh0, wh1],
                    [0, 1],
                    f"{j.tx_count:08x}",
                    j.shares_root.hex(),
                    f"{j.expiry:08x}",
                ],
            }
            return [diff_msg, tgt_msg, json.dumps(notify)]
        notify = {
            "id": None,
            "method": "mining.notify",
            "params": [{
                "job_id": str(j.job_id),
                "slots": [0, 1],
                "weights_hashes": [wh0, wh1],
                "height": j.height,
                "version": j.version,
                "time_start": j.time_start,
                "time_window": j.time_window,
                "bits": j.bits,
                "tx_count": j.tx_count,
                "expiry": j.expiry,
                "clean": j.clean,
                "parent": j.parent.hex(),
                "shares_root": j.shares_root.hex(),
                "coinbase_prefix": j.cb_prefix.hex(),
                "coinbase_suffix": j.cb_suffix.hex(),
                "share_target": j.share_target.hex(),
                "branch": [b.hex() for b in j.branch],
            }],
        }
        return [tgt_msg, json.dumps(notify)]

    def broadcast(self, lines: List[str]) -> None:
        with self.lock:
            targets = list(self.clients)
        for c in targets:
            if c.subscribed:
                c.send_lines(lines)

    def broadcast_job(self, j: NodeJob) -> bool:
        with self.lock:
            model_msgs = self.build_model_msgs()
            targets = list(self.clients)
            by_proto: Dict[str, List[str]] = {}
            for p_name in ("neb-pool/1", "stratum_v1"):
                jm = self.build_job_msgs(j, p_name)
                if jm:
                    by_proto[p_name] = model_msgs + jm
        if not by_proto:
            return False
        for c in targets:
            if c.subscribed:
                lines = by_proto.get(c.proto) or by_proto.get("neb-pool/1")
                if lines:
                    c.send_lines(lines)
        return True

    def end_session(self) -> None:
        # MSG_RESULT carries no request ID. A FIFO is valid for one socket only.
        # Job lookup and enqueue take this same lock, so no old job can slip
        # into the next session while we invalidate this one.
        with self.lock:
            self.node_sock = None
            self.latest_job = None
            self.job_map.clear()
            self.models.clear()
            unsent, self.submit_q = self.submit_q, queue.Queue()
        for requests, reason in ((self.pending_results, "node disconnected, outcome unknown"),
                                 (unsent, "node disconnected before submission")):
            while True:
                try:
                    cli, rid, *_ = requests.get_nowait()
                except queue.Empty:
                    break
                cli.send_lines([json.dumps({"id": rid, "result": False, "error": [1, reason]})])

    def node_loop(self) -> None:
        buf = bytearray()
        while not self.stop_ev.is_set():
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.work_host, self.work_port), timeout=5.0)
                sock.settimeout(0.5)
                sock.sendall(encode_hello())
                with self.lock:
                    self.node_sock = sock
                buf.clear()
                print(f"[BRIDGE] Connected to neb-node work service {self.work_host}:{self.work_port}", flush=True)
                while not self.stop_ev.is_set():
                    while not self.submit_q.empty():
                        cli, rpc_id, n_jid, full_ex, ntime, nonce = self.submit_q.get_nowait()
                        # A failed write can be partial. Retire the whole session.
                        self.pending_results.put((cli, rpc_id, n_jid, nonce))
                        sock.sendall(encode_submit(n_jid, full_ex, ntime, nonce))
                    try:
                        chunk = sock.recv(65536)
                        if not chunk:
                            raise ConnectionError("neb-node closed work socket")
                        buf.extend(chunk)
                    except socket.timeout:
                        continue
                    while True:
                        parsed = parse_frame(buf)
                        if parsed is None:
                            break
                        mtype, payload = parsed
                        if mtype == MSG_MODEL:
                            slot, wh, packed = decode_model(payload)
                            b64 = base64.b64encode(packed).decode("ascii")
                            with self.lock:
                                self.models[slot] = (wh.hex(), b64)
                        elif mtype == MSG_JOB:
                            j = decode_job(payload)
                            ext_tip = self.read_market_tip_height()
                            with self.lock:
                                self.latest_job = j
                                self.job_map[str(j.job_id)] = j
                                if len(self.job_map) > 64:
                                    oldest = next(iter(self.job_map))
                                    del self.job_map[oldest]
                            if ext_tip > 0 and j.height + 1 < ext_tip:
                                now_t = time.time()
                                if now_t - self.last_sync_log_t >= 30.0:
                                    self.last_sync_log_t = now_t
                                    print(f"[BRIDGE] Node syncing: local h={j.height} < mainnet tip={ext_tip} (holding back jobs)", flush=True)
                            else:
                                if self.broadcast_job(j):
                                    print(f"[BRIDGE] Forwarded SOLO job h={j.height} id={j.job_id} tstart={j.time_start}", flush=True)
                        elif mtype == MSG_RESULT:
                            acc, code = decode_result(payload)
                            if not self.pending_results.empty():
                                cli, rpc_id, n_jid, nonce = self.pending_results.get_nowait()
                                print(f"[BRIDGE] Block Submit result job={n_jid} nonce={nonce} accepted={acc} code={code}", flush=True)
                                err = None if acc else [int(code), f"node_code_{code}"]
                                cli.send_lines([json.dumps({"id": rpc_id, "result": acc, "error": err})])
            except Exception as e:
                print(f"[BRIDGE] neb-node work connection error: {e} -> retry in 3s", flush=True)
            finally:
                self.end_session()
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

            self.stop_ev.wait(3.0)

    def serve(self) -> None:
        t = threading.Thread(target=self.node_loop, daemon=True)
        t.start()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.listen_port))
        srv.listen(8)
        srv.settimeout(1.0)
        print(f"[BRIDGE] Listening neb-pool/1 SOLO Stratum on {self.listen_host}:{self.listen_port}", flush=True)
        try:
            while not self.stop_ev.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                    break
                with self.lock:
                    ex1_bytes = struct.pack("<I", self.ex1_seq)
                    self.ex1_seq += 1
                cc = ClientConn(self, conn, ex1_bytes)
                with self.lock:
                    self.clients.append(cc)
                threading.Thread(target=cc.run, daemon=True).start()
        finally:
            srv.close()


class ClientConn:
    def __init__(self, bridge: SoloBridge, conn: socket.socket, ex1_bytes: bytes) -> None:
        self.bridge = bridge
        self.conn = conn
        self.ex1_bytes = ex1_bytes
        self.send_mu = threading.Lock()
        self.subscribed = False
        self.proto = "neb-pool/1"

    def send_lines(self, lines: List[str]) -> None:
        data = ("\n".join(lines) + "\n").encode("utf-8")
        with self.send_mu:
            try:
                self.conn.sendall(data)
            except Exception:
                pass

    def run(self) -> None:
        buf = b""
        self.conn.settimeout(1.0)
        try:
            while not self.bridge.stop_ev.is_set():
                try:
                    chunk = self.conn.recv(16384)
                    if not chunk:
                        break
                    buf += chunk
                except socket.timeout:
                    continue
                except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
                    break
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    s = line_b.decode("utf-8", errors="ignore").strip()
                    if not s:
                        continue
                    try:
                        req = json.loads(s)
                    except Exception:
                        continue
                    rid = req.get("id")
                    method = req.get("method", "")
                    params = req.get("params") or []
                    if method == "mining.subscribe":
                        is_np1 = any(isinstance(x, str) and x.lower() == "neb-pool/1" for x in params)
                        if is_np1:
                            self.proto = "neb-pool/1"
                            with self.bridge.lock:
                                ex2_sz = 12
                                if self.bridge.latest_job is not None:
                                    ex2_sz = max(4, min(28, self.bridge.latest_job.extranonce_size - len(self.ex1_bytes)))
                            self.subscribed = True
                            sess = self.ex1_bytes.hex()
                            self.send_lines([json.dumps({
                                "id": rid,
                                "result": {
                                    "session": sess,
                                    "extranonce1": sess,
                                    "extranonce2_size": ex2_sz,
                                    "chain_id": "da2f5af7bb4c5e2bcc8d558b2f4f01d4c88557a943e6cff9cd035638fe9439ae",
                                    "dataset_hash": self.bridge.dataset_hash_hex,
                                },
                                "error": None,
                            })])
                        else:
                            self.proto = "stratum_v1"
                            if len(self.ex1_bytes) < 8:
                                self.ex1_bytes = self.ex1_bytes + b"\x00" * (8 - len(self.ex1_bytes))
                            with self.bridge.lock:
                                job_ex_sz = self.bridge.latest_job.extranonce_size if self.bridge.latest_job is not None else 16
                                ex2_sz = max(4, min(28, job_ex_sz - len(self.ex1_bytes)))
                            self.subscribed = True
                            sess = self.ex1_bytes.hex()
                            self.send_lines([json.dumps({
                                "id": rid,
                                "result": [[["mining.set_difficulty", sess], ["mining.notify", sess]], sess, ex2_sz],
                                "error": None,
                            })])
                    elif method == "mining.authorize":
                        self.send_lines([json.dumps({"id": rid, "result": True, "error": None})])
                        ext_tip = self.bridge.read_market_tip_height()
                        with self.bridge.lock:
                            j = self.bridge.latest_job
                            msgs = []
                            if j is not None and not (ext_tip > 0 and j.height + 1 < ext_tip):
                                jm = self.bridge.build_job_msgs(j, self.proto)
                                if jm:
                                    msgs = self.bridge.build_model_msgs() + jm
                        if msgs:
                            self.send_lines(msgs)
                    elif method == "mining.submit" and len(params) >= 5:
                        jid_str = str(params[1])
                        ex2_hex = str(params[2])
                        ntime = int(params[3], 16) if isinstance(params[3], str) else int(params[3])
                        nonce = int(params[4], 16) if isinstance(params[4], str) else int(params[4])
                        with self.bridge.lock:
                            j = self.bridge.job_map.get(jid_str)
                            if j is not None:
                                full_ex = (self.ex1_bytes + bytes.fromhex(ex2_hex))[: j.extranonce_size]
                                self.bridge.submit_q.put((self, rid, j.job_id, full_ex, ntime, nonce))
                        if j is None:
                            self.send_lines([json.dumps({"id": rid, "result": False, "error": [21, "unknown job"]})])
        finally:
            with self.bridge.lock:
                if self in self.bridge.clients:
                    self.bridge.clients.remove(self)
            try:
                self.conn.close()
            except Exception:
                pass


def run_selftest() -> int:
    sample_addr = encode_neb_address(bytes(range(32))) + ".rig01"
    lock = decode_neb_address(sample_addr)
    assert len(lock) == 32
    reenc = encode_neb_address(lock)
    assert reenc == sample_addr.split(".", 1)[0], f"roundtrip mismatch {reenc}"

    for v in (0, 252, 253, 65535, 65536, 0xFFFFFFFF, 0x100000000):
        enc = pack_varint(v)
        dec, p = unpack_varint(enc, 0)
        assert dec == v and p == len(enc)

    j = NodeJob(
        job_id=42,
        clean=True,
        version=1,
        parent=b"\x11" * 32,
        time_start=1800000900,
        time_window=119,
        bits=0xBA123456,
        target=b"\x22" * 32,
        share_target=b"\x33" * 32,
        cb_prefix=b"\x01\x02\x03",
        cb_suffix=b"\x04\x05",
        extranonce_size=16,
        branch=[b"\x44" * 32],
        tx_count=2,
        shares_root=b"\x55" * 32,
        height=41940,
        expiry=1800001200,
    )
    fb = bytearray(encode_job_for_test(j))
    mtype, pl = parse_frame(fb)  # type: ignore[misc]
    assert mtype == MSG_JOB and len(fb) == 0
    j2 = decode_job(pl)
    assert j2 == j

    sb = bytearray(encode_submit(42, b"\xaa" * 16, 1800000901, 123456))
    mt2, pl2 = parse_frame(sb)  # type: ignore[misc]
    assert mt2 == MSG_SUBMIT
    assert pl2[:8] == struct.pack("<Q", 42)

    rb = bytearray(pack_frame(MSG_RESULT, b"\x01\x00"))
    mt3, pl3 = parse_frame(rb)  # type: ignore[misc]
    assert mt3 == MSG_RESULT and decode_result(pl3) == (True, 0)

    innov_tgt = bytes.fromhex("00000000000000000000000000000000000000000000e830c2883be655000000")
    assert abs(target_to_diff(innov_tgt) - 50000000.0) < 1e-3
    br = SoloBridge("127.0.0.1", 18333, "127.0.0.1", 19596, "", "")
    br.models[0] = ("aa" * 32, "AQ==")
    br.models[1] = ("bb" * 32, "Ag==")
    sv1_msgs = br.build_job_msgs(j, "stratum_v1")
    assert len(sv1_msgs) == 3
    m_notify = json.loads(sv1_msgs[2])
    assert m_notify["method"] == "mining.notify" and len(m_notify["params"]) == 15
    assert m_notify["params"][10] == ["aa" * 32, "bb" * 32] and m_notify["params"][11] == [0, 1]

    print(f"[PASS] neb_solo_bridge selftest OK (lock={lock.hex()})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-host", default="127.0.0.1")
    ap.add_argument("--work-port", type=int, default=18333)
    ap.add_argument("--listen-host", default="127.0.0.1")
    ap.add_argument("--listen-port", type=int, default=19596)
    ap.add_argument("--market-json", default="")
    ap.add_argument("--dataset-hash", default="790b57fbd830f3dcbe7de9d1146aa89a0a20799118e30dd48a343a5c98f19e72")
    ap.add_argument("--decode-address", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    if args.decode_address:
        print(decode_neb_address(args.decode_address).hex())
        return 0
    SoloBridge(args.work_host, args.work_port, args.listen_host, args.listen_port,
               args.market_json, args.dataset_hash).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
