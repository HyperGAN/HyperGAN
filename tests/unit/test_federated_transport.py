"""Unit tests for HyperGAN zero-pickle federated binary TCP transport & coordinator queue."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from hypergan.federated.transport import (
    DEFAULT_MAX_PAYLOAD_BYTES,
    MAGIC,
    PROTOCOL_VERSION,
    ActiveResponse,
    AuthenticationError,
    FederatedClient,
    FederatedCoordinatorServer,
    HandshakeMismatchError,
    PayloadTooLargeError,
    PendingSync,
    RegisterResponse,
    SyncResponse,
    TransportError,
    pack_payload,
    parse_bind_address,
    parse_master_uri,
    recv_frame,
    send_frame,
    unpack_payload,
)


# ==============================================================================
# Helpers
# ==============================================================================


class _FragmentedSocket:
    """Wraps a real socket to return at most ``max_chunk`` bytes per recv_into."""

    def __init__(self, sock: socket.socket, max_chunk: int = 3) -> None:
        self._sock = sock
        self._max_chunk = max_chunk

    def recv_into(self, buf: memoryview | bytearray, nbytes: int = 0) -> int:
        view = memoryview(buf)
        limit = len(view) if nbytes == 0 else min(nbytes, len(view))
        step = min(limit, self._max_chunk)
        return self._sock.recv_into(view[:step], step)

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        self._sock.sendall(data)


def _assert_tensors_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.dtype == b.dtype
    assert a.shape == b.shape
    assert a.device.type == "cpu"
    if a.dtype.is_floating_point:
        assert torch.equal(torch.isnan(a), torch.isnan(b))
        mask = ~torch.isnan(a)
        assert torch.equal(a[mask], b[mask])
    else:
        assert torch.equal(a, b)


# ==============================================================================
# 1. Zero-Pickle & Torch-Free Import Contracts
# ==============================================================================


def test_transport_import_is_torch_and_pickle_free() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    src_path = repo_root / "src"
    transport_source = (src_path / "hypergan" / "federated" / "transport.py").read_text(encoding="utf-8")
    assert "import pickle" not in transport_source
    assert "from pickle" not in transport_source

    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hypergan.federated.transport as t; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
                "assert 'pickle' not in sys.modules, 'pickle imported'; "
                "meta, blob = t.pack_payload({'a': [1, 2], 'b': (3, 4), 'c': {0: 'x'}}); "
                "assert 'torch' not in sys.modules; "
                "out = t.unpack_payload(meta['payload'], meta['tensors'], blob); "
                "assert out == {'a': [1, 2], 'b': (3, 4), 'c': {0: 'x'}}"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_pack_payload_rejects_arbitrary_objects_without_pickle() -> None:
    class _ArbitraryObject:
        pass

    with pytest.raises(TypeError, match="zero-pickle"):
        pack_payload({"bad": _ArbitraryObject()})


def test_uri_and_bind_parsers() -> None:
    assert parse_bind_address("0.0.0.0:29600") == ("0.0.0.0", 29600)
    assert parse_bind_address("127.0.0.1:0") == ("127.0.0.1", 0)
    assert parse_bind_address("[::1]:29600") == ("::1", 29600)
    assert parse_master_uri("tcp://127.0.0.1:29600") == ("127.0.0.1", 29600)
    assert parse_master_uri("tcp://[::1]:29600") == ("::1", 29600)

    with pytest.raises(ValueError):
        parse_master_uri("http://127.0.0.1:29600")
    with pytest.raises(ValueError):
        parse_master_uri("tcp://127.0.0.1:0")
    with pytest.raises(ValueError):
        parse_bind_address("127.0.0.1")


# ==============================================================================
# 2. pack_payload / unpack_payload Round-Trip & PyTorch Optimizer State Dicts
# ==============================================================================


def test_pack_unpack_all_dtypes_shapes_and_containers() -> None:
    base_slice = torch.arange(10, dtype=torch.float32)
    sliced_with_offset = base_slice[3:7]
    non_contiguous = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    grad_tensor = torch.randn(2, 3, dtype=torch.float32, requires_grad=True)
    special_floats = torch.tensor([0.0, -1.5, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)

    original = {
        "fp32": torch.randn(3, 5, dtype=torch.float32),
        "fp16": torch.randn(2, 4, dtype=torch.float16),
        "bf16": torch.randn(2, 4, dtype=torch.bfloat16),
        "fp64": torch.randn(2, 2, dtype=torch.float64),
        "i64": torch.tensor([-(2**40), 0, 2**40], dtype=torch.int64),
        "i32": torch.tensor([-7, 0, 42], dtype=torch.int32),
        "i16": torch.tensor([-3, 12], dtype=torch.int16),
        "i8": torch.tensor([-128, 127], dtype=torch.int8),
        "u8": torch.tensor([0, 128, 255], dtype=torch.uint8),
        "bool": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        "scalar_0d_fp32": torch.tensor(3.25, dtype=torch.float32),
        "scalar_0d_i64": torch.tensor(99, dtype=torch.int64),
        "scalar_0d_bf16": torch.tensor(-0.5, dtype=torch.bfloat16),
        "scalar_0d_bool": torch.tensor(True, dtype=torch.bool),
        "empty_1d": torch.empty((0,), dtype=torch.float32),
        "empty_2d_bf16": torch.empty((0, 4), dtype=torch.bfloat16),
        "sliced_offset": sliced_with_offset,
        "non_contiguous": non_contiguous,
        "requires_grad": grad_tensor,
        "special_tensor": special_floats,
        "tuple_of_tensors": (torch.tensor([1, 5, 17], dtype=torch.int64), torch.randn(3, 8, dtype=torch.bfloat16)),
        "list_nested": [1, "two", 3.5, True, False, None, (10, 20), {"nested_int": {0: "zero", 7: "seven"}}],
        "special_py_floats": [float("nan"), float("inf"), float("-inf")],
        "raw_bytes": b"\x00\x01\xffhello",
        "escaped_sentinel": {"__hg_t__": "not-a-tensor"},
        "mixed_key_dict": {1: "one", "two": 2, (3, 4): "pair"},
        "bool_key_dict": {True: "yes", False: "no"},
        "empty_dict": {},
    }

    packed, blob = pack_payload(original)
    assert isinstance(packed, dict)
    assert "payload" in packed and "tensors" in packed
    # Verify header metadata is strictly RFC-8259 JSON serializable.
    json_str = json.dumps(packed, allow_nan=False)
    assert "__hg_t__" in json_str
    assert "__hg_int_dict__" in json_str
    assert len(blob) == sum(spec["nbytes"] for spec in packed["tensors"])

    # Verify zero UserWarnings on both writable memoryview and read-only bytes!
    for candidate_blob in (blob, bytes(blob)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            restored = unpack_payload(packed["payload"], packed["tensors"], candidate_blob)

        for key in (
            "fp32",
            "fp16",
            "bf16",
            "fp64",
            "i64",
            "i32",
            "i16",
            "i8",
            "u8",
            "bool",
            "scalar_0d_fp32",
            "scalar_0d_i64",
            "scalar_0d_bf16",
            "scalar_0d_bool",
            "empty_1d",
            "empty_2d_bf16",
            "sliced_offset",
            "non_contiguous",
            "requires_grad",
            "special_tensor",
        ):
            _assert_tensors_equal(restored[key], original[key].detach().cpu())

        assert isinstance(restored["tuple_of_tensors"], tuple)
        _assert_tensors_equal(restored["tuple_of_tensors"][0], original["tuple_of_tensors"][0])
        _assert_tensors_equal(restored["tuple_of_tensors"][1], original["tuple_of_tensors"][1])

        assert isinstance(restored["list_nested"], list)
        assert isinstance(restored["list_nested"][6], tuple)
        assert restored["list_nested"][6] == (10, 20)
        int_dict = restored["list_nested"][7]["nested_int"]
        assert list(int_dict.keys()) == [0, 7]
        assert all(type(k) is int for k in int_dict.keys())
        assert int_dict == {0: "zero", 7: "seven"}

        assert restored["special_py_floats"][0] != restored["special_py_floats"][0]  # NaN
        assert restored["special_py_floats"][1] == float("inf")
        assert restored["special_py_floats"][2] == float("-inf")
        assert restored["raw_bytes"] == b"\x00\x01\xffhello"
        assert restored["escaped_sentinel"] == {"__hg_t__": "not-a-tensor"}
        assert restored["mixed_key_dict"] == {1: "one", "two": 2, (3, 4): "pair"}
        assert restored["bool_key_dict"] == {True: "yes", False: "no"}
        assert all(type(k) is bool for k in restored["bool_key_dict"].keys())
        assert restored["empty_dict"] == {}


def test_pack_unpack_pytorch_optimizer_state_dict_preserves_int_keys_and_tuples() -> None:
    model1 = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    opt1 = torch.optim.AdamW(model1.parameters(), lr=3e-4, betas=(0.85, 0.995), weight_decay=0.01)

    for _ in range(2):
        opt1.zero_grad()
        loss = model1(torch.randn(5, 4)).pow(2).mean()
        loss.backward()
        opt1.step()

    sd = opt1.state_dict()
    assert sd["state"] and all(type(k) is int for k in sd["state"].keys())
    assert isinstance(sd["param_groups"][0]["betas"], tuple)

    packed, blob = pack_payload({"optimizers": [sd]})
    # Verify int-keyed optimizer state uses __hg_int_dict__ in JSON payload.
    assert "__hg_int_dict__" in json.dumps(packed["payload"])

    restored_sd = unpack_payload(packed["payload"], packed["tensors"], bytes(blob))["optimizers"][0]
    assert list(restored_sd["state"].keys()) == list(sd["state"].keys())
    assert all(type(k) is int for k in restored_sd["state"].keys())
    assert isinstance(restored_sd["param_groups"][0]["betas"], tuple)
    assert restored_sd["param_groups"][0]["betas"] == (0.85, 0.995)

    for param_idx, orig_entry in sd["state"].items():
        rest_entry = restored_sd["state"][param_idx]
        assert set(rest_entry.keys()) == set(orig_entry.keys())
        for field_name, orig_val in orig_entry.items():
            if isinstance(orig_val, torch.Tensor):
                _assert_tensors_equal(rest_entry[field_name], orig_val)
            else:
                assert rest_entry[field_name] == orig_val

    # Verify a fresh PyTorch AdamW optimizer accepts the round-tripped state dict cleanly!
    model2 = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    opt2 = torch.optim.AdamW(model2.parameters(), lr=3e-4, betas=(0.85, 0.995), weight_decay=0.01)
    opt2.load_state_dict(restored_sd)
    assert len(opt2.state) == len(opt1.state)


def test_unpack_payload_rejects_malformed_tensor_specs() -> None:
    with pytest.raises(TransportError, match="dtype"):
        unpack_payload({"__hg_t__": 0}, [{"shape": [2], "dtype": "__class__", "offset": 0, "nbytes": 8}], b"\x00" * 8)

    with pytest.raises(TransportError, match="nbytes"):
        unpack_payload({"__hg_t__": 0}, [{"shape": [2], "dtype": "float32", "offset": 0, "nbytes": 4}], b"\x00" * 8)

    with pytest.raises(TransportError, match="exceeds blob"):
        unpack_payload({"__hg_t__": 0}, [{"shape": [2], "dtype": "float32", "offset": 4, "nbytes": 8}], b"\x00" * 8)

    with pytest.raises(TransportError, match="reference"):
        unpack_payload({"__hg_t__": 1}, [{"shape": [1], "dtype": "float32", "offset": 0, "nbytes": 4}], b"\x00" * 4)

    with pytest.raises(TransportError, match="shape"):
        unpack_payload({"__hg_t__": 0}, [{"shape": [-1], "dtype": "float32", "offset": 0, "nbytes": 4}], b"\x00" * 4)


# ==============================================================================
# 3. Binary Wire Framing, Integrity, Bad Magic, Oversize, Fragmentation
# ==============================================================================


def test_frame_exact_binary_layout_and_fragmented_reads() -> None:
    s1, s2 = socket.socketpair()
    try:
        header = {"op": "PING", "seq": 42}
        blob = b"\xde\xad\xbe\xef" * 10
        written = send_frame(s1, header, blob)

        # Peek at raw wire bytes by reading via a second pair to verify exact layout.
        raw_s1, raw_s2 = socket.socketpair()
        try:
            send_frame(raw_s1, header, blob)
            raw_s1.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                data = raw_s2.recv(4096)
                if not data:
                    break
                chunks.append(data)
            wire = b"".join(chunks)
        finally:
            raw_s1.close()
            raw_s2.close()

        assert len(wire) == written
        assert wire[:4] == MAGIC
        proto_ver, header_len = struct.unpack(">HI", wire[4:10])
        assert proto_ver == PROTOCOL_VERSION
        header_bytes = wire[10 : 10 + header_len]
        assert json.loads(header_bytes.decode("utf-8")) == header
        (blob_len,) = struct.unpack(">Q", wire[10 + header_len : 18 + header_len])
        assert blob_len == len(blob)
        assert wire[18 + header_len : 18 + header_len + blob_len] == blob
        expected_digest = hashlib.sha256(wire[:-32]).digest()
        assert wire[-32:] == expected_digest

        # Also verify fragmented 3-byte reads on s2!
        recv_hdr, recv_blob = recv_frame(_FragmentedSocket(s2, max_chunk=3))  # type: ignore[arg-type]
        assert recv_hdr == header
        assert bytes(recv_blob) == blob
    finally:
        s1.close()
        s2.close()


def test_recv_frame_rejects_sha256_corruption() -> None:
    def _build_valid_frame(header: dict, blob: bytes) -> bytearray:
        s1, s2 = socket.socketpair()
        try:
            send_frame(s1, header, blob)
            s1.shutdown(socket.SHUT_WR)
            buf = bytearray()
            while True:
                chunk = s2.recv(4096)
                if not chunk:
                    break
                buf.extend(chunk)
            return buf
        finally:
            s1.close()
            s2.close()

    valid = _build_valid_frame({"op": "SYNC", "v": 1}, b"0123456789abcdef")

    # Corrupt 1 bit in header, 1 bit in blob, and 1 bit in trailing digest.
    for flip_pos in (12, len(valid) - 36, len(valid) - 1):
        corrupted = bytearray(valid)
        corrupted[flip_pos] ^= 0x01
        s1, s2 = socket.socketpair()
        try:
            s1.sendall(corrupted)
            s1.shutdown(socket.SHUT_WR)
            with pytest.raises(TransportError, match="SHA-256"):
                recv_frame(s2)
        finally:
            s1.close()
            s2.close()


def test_recv_frame_rejects_bad_magic_version_and_truncation() -> None:
    # Bad magic
    s1, s2 = socket.socketpair()
    try:
        s1.sendall(struct.pack(">4sHI", b"NOPE", PROTOCOL_VERSION, 2) + b"{}")
        s1.shutdown(socket.SHUT_WR)
        with pytest.raises(TransportError, match="magic"):
            recv_frame(s2)
    finally:
        s1.close()
        s2.close()

    # Bad protocol version
    s1, s2 = socket.socketpair()
    try:
        s1.sendall(struct.pack(">4sHI", MAGIC, 99, 2) + b"{}")
        s1.shutdown(socket.SHUT_WR)
        with pytest.raises(TransportError, match="protocol version"):
            recv_frame(s2)
    finally:
        s1.close()
        s2.close()

    # Truncated frame
    s1, s2 = socket.socketpair()
    try:
        s1.sendall(struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, 10) + b'{"a":')
        s1.shutdown(socket.SHUT_WR)
        with pytest.raises(TransportError, match="Truncated"):
            recv_frame(s2)
    finally:
        s1.close()
        s2.close()


def test_max_payload_bytes_rejected_before_allocation() -> None:
    # 1. send_frame rejects oversize before sending
    s1, s2 = socket.socketpair()
    try:
        with pytest.raises(PayloadTooLargeError):
            send_frame(s1, {"op": "SYNC"}, b"x" * 200, max_payload_bytes=128)
    finally:
        s1.close()
        s2.close()

    # 2. recv_frame rejects forged 1 GiB header_len immediately without allocating
    s1, s2 = socket.socketpair()
    try:
        s1.sendall(struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, 1024 * 1024 * 1024))
        s1.shutdown(socket.SHUT_WR)
        with pytest.raises(PayloadTooLargeError):
            recv_frame(s2, max_payload_bytes=256)
    finally:
        s1.close()
        s2.close()

    # 3. recv_frame rejects forged 1 TiB blob_len immediately without allocating
    s1, s2 = socket.socketpair()
    try:
        hdr = b'{"op":"SYNC"}'
        s1.sendall(struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, len(hdr)))
        s1.sendall(hdr)
        s1.sendall(struct.pack(">Q", 1024 * 1024 * 1024 * 1024))
        s1.shutdown(socket.SHUT_WR)
        with pytest.raises(PayloadTooLargeError):
            recv_frame(s2, max_payload_bytes=256)
    finally:
        s1.close()
        s2.close()


# ==============================================================================
# 4. Bearer Token Authentication & REGISTER Handshake Mismatch
# ==============================================================================


def test_bearer_token_allow_and_reject() -> None:
    secret = "hg-secret-token-✓"
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg_abc",
        frozen_sha256="frz_123",
        token=secret,
    ) as server:
        # Raw frame without token receives clean status="unauthorized" JSON frame
        host, port = server.bound_address
        with socket.create_connection((host, port), timeout=5.0) as raw_sock:
            send_frame(raw_sock, {"op": "STATUS"})
            reply_hdr, reply_blob = recv_frame(raw_sock)
            assert reply_hdr["status"] == "unauthorized"
            assert len(reply_blob) == 0

        # Client with no token -> AuthenticationError (subclass of TransportError)
        no_tok_client = FederatedClient(server.uri, token=None)
        with pytest.raises(AuthenticationError):
            no_tok_client.status()
        with pytest.raises(AuthenticationError):
            no_tok_client.register("cfg_abc", "frz_123")

        # Client with wrong token -> AuthenticationError
        bad_tok_client = FederatedClient(server.uri, token="wrong-token")
        with pytest.raises(AuthenticationError):
            bad_tok_client.register("cfg_abc", "frz_123")

        # Client with matching token -> succeeds
        ok_client = FederatedClient(server.uri, token=secret)
        reg = ok_client.register("cfg_abc", "frz_123")
        assert isinstance(reg, RegisterResponse)
        assert reg.worker_id == 1
        assert reg.phase == "warmup"
        st = ok_client.status()
        assert st["status"] == "ok"
        assert st["active_workers"] == 1


def test_register_handshake_mismatch_and_worker_ids() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg_expected",
        frozen_sha256="frozen_expected",
    ) as server:
        # Raw frame mismatch check on config_sha256
        host, port = server.bound_address
        with socket.create_connection((host, port), timeout=5.0) as sock:
            send_frame(
                sock,
                {"op": "REGISTER", "config_sha256": "cfg_wrong", "frozen_sha256": "frozen_expected"},
            )
            hdr, _ = recv_frame(sock)
            assert hdr["status"] == "mismatch"
            assert hdr["config_match"] is False
            assert hdr["frozen_match"] is True

        client = FederatedClient(server.uri)
        with pytest.raises(HandshakeMismatchError, match="config_sha256"):
            client.register("cfg_wrong", "frozen_expected")

        with pytest.raises(HandshakeMismatchError, match="frozen_sha256"):
            client.register("cfg_expected", "frozen_wrong")

        # Valid registration assigns monotonic IDs and honors unused requested_worker_id
        r1 = client.register("cfg_expected", "frozen_expected", metadata={"device": "cuda:0"})
        assert r1.worker_id == 1
        r7 = client.register("cfg_expected", "frozen_expected", requested_worker_id=7)
        assert r7.worker_id == 7
        # Duplicate active requested_worker_id rejected
        with pytest.raises(TransportError, match="already in use"):
            client.register("cfg_expected", "frozen_expected", requested_worker_id=7)
        # Next auto ID skips past 7
        r8 = client.register("cfg_expected", "frozen_expected")
        assert r8.worker_id == 8

        # Late joiner after publish_active immediately pulls state snapshot!
        v0 = {"params": {"graph.w": torch.tensor([1.0, 2.0, 3.0])}}
        server.publish_active(master_version=1, master_step=25, effective_steps=25, state_payload=v0)
        r9 = client.register("cfg_expected", "frozen_expected")
        assert r9.worker_id == 9
        assert r9.phase == "active"
        assert r9.master_version == 1
        assert r9.master_step == 25
        assert r9.effective_steps == 25
        _assert_tensors_equal(r9.state_payload["params"]["graph.w"], v0["params"]["graph.w"])


def test_register_retries_transient_connection_refused() -> None:
    # Reserve an ephemeral port, release it, start client.register() first, then start server!
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", 0))
    reserved_port = probe.getsockname()[1]
    probe.close()

    server = FederatedCoordinatorServer(
        "127.0.0.1",
        reserved_port,
        config_sha256="cfg",
        frozen_sha256="frz",
    )
    started_evt = threading.Event()

    def _delayed_start() -> None:
        time.sleep(0.15)
        server.start()
        started_evt.set()

    starter = threading.Thread(target=_delayed_start, daemon=True)
    starter.start()
    try:
        client = FederatedClient(f"tcp://127.0.0.1:{reserved_port}", connect_timeout=5.0)
        reg = client.register("cfg", "frz")
        assert reg.worker_id == 1
        assert started_evt.is_set()
    finally:
        starter.join(timeout=2.0)
        server.stop()


def test_register_retries_transient_timeout_until_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    real_create_connection = socket.create_connection
    attempts: list[float | None] = []

    def _flaky_create_connection(address: tuple[str, int], timeout: float | None = None):
        attempts.append(timeout)
        if len(attempts) <= 2:
            raise TimeoutError("transient connect timeout")
        return real_create_connection(address, timeout=timeout)

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
    ) as server:
        monkeypatch.setattr(socket, "create_connection", _flaky_create_connection)
        client = FederatedClient(server.uri, connect_timeout=5.0)
        reg = client.register("cfg", "frz")
        assert reg.worker_id == 1
        assert len(attempts) == 3

        # Persistent TimeoutError retries multiple times until connect_timeout expires.
        always_timeout_attempts = 0

        def _always_timeout(address: tuple[str, int], timeout: float | None = None):
            nonlocal always_timeout_attempts
            always_timeout_attempts += 1
            raise TimeoutError("still timing out")

        monkeypatch.setattr(socket, "create_connection", _always_timeout)
        short_client = FederatedClient(server.uri, connect_timeout=0.18)
        t0 = time.monotonic()
        with pytest.raises(TransportError, match="connect"):
            short_client.register("cfg", "frz")
        elapsed = time.monotonic() - t0
        assert always_timeout_attempts >= 2
        assert elapsed >= 0.14


# ==============================================================================
# 5. POLL_WARMUP Instant Wake-Up & stop_check
# ==============================================================================


def test_poll_warmup_wakes_immediately_on_publish_active() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        poll_timeout=5.0,
    ) as server:
        client = FederatedClient(server.uri)
        w1 = client.register("cfg", "frz")
        w2 = client.register("cfg", "frz")
        assert w1.phase == "warmup" and w2.phase == "warmup"

        v0_state = {
            "params": {"graph.weight": torch.randn(4, 4), "prior.z": torch.randn(16, 8)},
            "optimizers": [{"state": {0: {"step": torch.tensor(10.0)}}, "param_groups": [{"betas": (0.9, 0.999)}]}],
        }

        results: dict[int, tuple[ActiveResponse, float]] = {}
        errors: list[BaseException] = []

        def _waiter(wid: int) -> None:
            try:
                t0 = time.monotonic()
                resp = FederatedClient(server.uri).wait_for_active(wid, poll_interval=5.0)
                results[wid] = (resp, time.monotonic() - t0)
            except BaseException as exc:  # pragma: no cover - test failure capture
                errors.append(exc)

        t1 = threading.Thread(target=_waiter, args=(w1.worker_id,), daemon=True)
        t2 = threading.Thread(target=_waiter, args=(w2.worker_id,), daemon=True)
        t1.start()
        t2.start()

        # Let both workers enter long-poll wait, then flip active!
        time.sleep(0.12)
        pub_t = time.monotonic()
        server.publish_active(master_version=1, master_step=100, effective_steps=100, state_payload=v0_state)

        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        wake_elapsed = time.monotonic() - pub_t

        assert not errors
        assert not t1.is_alive() and not t2.is_alive()
        # Both must wake up almost instantly after publish_active (far shorter than 5s poll_interval).
        assert wake_elapsed < 1.5
        for wid in (w1.worker_id, w2.worker_id):
            resp, _ = results[wid]
            assert resp.phase == "active"
            assert resp.master_version == 1
            assert resp.master_step == 100
            assert resp.effective_steps == 100
            _assert_tensors_equal(resp.state_payload["params"]["graph.weight"], v0_state["params"]["graph.weight"])
            _assert_tensors_equal(resp.state_payload["params"]["prior.z"], v0_state["params"]["prior.z"])
            assert 0 in resp.state_payload["optimizers"][0]["state"]
            assert isinstance(resp.state_payload["optimizers"][0]["param_groups"][0]["betas"], tuple)


def test_poll_warmup_respects_stop_check() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        poll_timeout=5.0,
    ) as server:
        client = FederatedClient(server.uri)
        reg = client.register("cfg", "frz")

        stop_flag = threading.Event()

        def _trigger_stop() -> None:
            time.sleep(0.12)
            stop_flag.set()

        threading.Thread(target=_trigger_stop, daemon=True).start()
        resp = client.wait_for_active(reg.worker_id, poll_interval=0.1, stop_check=stop_flag.is_set)
        assert resp.phase == "stopped"
        assert resp.state_payload is None


# ==============================================================================
# 6. Concurrent Multi-Client SYNC FIFO Queue + Master Drain + Complete
# ==============================================================================


def test_concurrent_multi_client_sync_fifo_and_telemetry() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
    ) as server:
        num_workers = 4
        clients = [FederatedClient(server.uri) for _ in range(num_workers)]
        worker_ids = [c.register("cfg", "frz").worker_id for c in clients]
        assert worker_ids == [1, 2, 3, 4]

        sync_results: dict[int, SyncResponse] = {}
        sync_errors: list[BaseException] = []

        def _do_sync(idx: int, wid: int) -> None:
            try:
                payload = {
                    "delta_params": {"graph.w": torch.full((3, 3), float(wid), dtype=torch.bfloat16)},
                    "sparse_delta_params": {
                        "prior.z": (
                            torch.tensor([wid, wid + 10], dtype=torch.int64),
                            torch.full((2, 4), float(wid) * 0.5, dtype=torch.float32),
                        )
                    },
                    "optimizers": [{"state": {0: {"step": torch.tensor(float(wid * 10))}}}],
                }
                resp = clients[idx].sync(
                    wid,
                    base_version=1,
                    local_steps=25 * wid,
                    payload_kind="delta",
                    payload=payload,
                )
                sync_results[wid] = resp
            except BaseException as exc:  # pragma: no cover
                sync_errors.append(exc)

        # Launch workers sequentially with slight stagger to observe deterministic FIFO order!
        threads: list[threading.Thread] = []
        for idx, wid in enumerate(worker_ids):
            t = threading.Thread(target=_do_sync, args=(idx, wid), daemon=True)
            t.start()
            threads.append(t)
            # Wait until this worker's PendingSync lands in queue before starting next
            deadline = time.monotonic() + 3.0
            while server.queue_depth < idx + 1 and time.monotonic() < deadline:
                time.sleep(0.01)

        assert server.queue_depth == num_workers

        # Drain first 2 with max_items=2, then drain the remaining 2 -> strict FIFO!
        batch1 = server.drain_pending(quorum=1, max_items=2)
        batch2 = server.drain_pending(quorum=1)
        assert [p.worker_id for p in batch1] == [1, 2]
        assert [p.worker_id for p in batch2] == [3, 4]
        assert server.queue_depth == 0

        version = 1
        step = 100
        eff = 100
        expected_replies: dict[int, torch.Tensor] = {}

        for pending in batch1 + batch2:
            assert isinstance(pending, PendingSync)
            assert pending.base_version == 1
            assert pending.local_steps == 25 * pending.worker_id
            assert pending.payload_kind == "delta"
            assert pending.bytes_in > 0
            # Verify received tensors and int-keyed optimizer dict
            _assert_tensors_equal(
                pending.payload["delta_params"]["graph.w"],
                torch.full((3, 3), float(pending.worker_id), dtype=torch.bfloat16),
            )
            idx_t, rows_t = pending.payload["sparse_delta_params"]["prior.z"]
            assert isinstance(pending.payload["sparse_delta_params"]["prior.z"], tuple)
            _assert_tensors_equal(idx_t, torch.tensor([pending.worker_id, pending.worker_id + 10], dtype=torch.int64))
            _assert_tensors_equal(rows_t, torch.full((2, 4), float(pending.worker_id) * 0.5, dtype=torch.float32))
            assert 0 in pending.payload["optimizers"][0]["state"]

            version += 1
            step += 10
            eff += pending.local_steps
            updated_w = torch.full((3, 3), float(version) * 10.0, dtype=torch.float32)
            expected_replies[pending.worker_id] = updated_w
            reply_state = {"params": {"graph.w": updated_w}, "version_tag": version}
            server.update_snapshot(version, step, eff, reply_state)
            server.complete_sync(
                pending,
                merge_status="merged",
                master_version=version,
                master_step=step,
                effective_steps=eff,
                phase="active",
                reply_state_payload=reply_state,
            )

        for t in threads:
            t.join(timeout=3.0)
            assert not t.is_alive()

        assert not sync_errors
        assert len(sync_results) == num_workers
        for wid in worker_ids:
            resp = sync_results[wid]
            assert isinstance(resp, SyncResponse)
            assert resp.phase == "active"
            assert resp.merge_status == "merged"
            assert resp.bytes_sent > 0
            assert resp.bytes_received > 0
            _assert_tensors_equal(resp.state_payload["params"]["graph.w"], expected_replies[wid])

        # Verify STATUS telemetry and WorkerRecord stats
        st = clients[0].status()
        assert st["active_workers"] == num_workers
        assert st["queue_depth"] == 0
        assert st["total_syncs"] == num_workers
        assert st["master_version"] == version
        assert st["master_step"] == step
        assert st["effective_steps"] == eff
        assert st["bytes_in"] > 0
        assert st["bytes_out"] > 0

        workers = server.workers
        for wid in worker_ids:
            assert workers[wid].active is True
            assert workers[wid].sync_count == 1
            assert workers[wid].total_local_steps == 25 * wid

        # Deregister worker 1 cleanly
        assert clients[0].deregister(1) is True
        assert server.workers[1].active is False
        assert server.workers[1].disconnected_at is not None
        assert clients[1].status()["active_workers"] == num_workers - 1


# ==============================================================================
# 7. Quorum Batching & Grace Fallback Release
# ==============================================================================


def test_drain_pending_quorum_and_grace_fallback() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
    ) as server:
        client = FederatedClient(server.uri)
        wids = [client.register("cfg", "frz").worker_id for _ in range(3)]

        # --- Part A: Quorum satisfied once 3 items arrive ---
        with ThreadPoolExecutor(max_workers=3) as pool:
            f1 = pool.submit(
                FederatedClient(server.uri).sync,
                wids[0],
                base_version=0,
                local_steps=10,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.drain_pending(quorum=3, grace_seconds=10.0) == []

            f2 = pool.submit(
                FederatedClient(server.uri).sync,
                wids[1],
                base_version=0,
                local_steps=10,
                payload_kind="delta",
                payload={"x": torch.tensor([2.0])},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.drain_pending(quorum=3, grace_seconds=10.0) == []

            f3 = pool.submit(
                FederatedClient(server.uri).sync,
                wids[2],
                base_version=0,
                local_steps=10,
                payload_kind="delta",
                payload={"x": torch.tensor([3.0])},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 3 and time.monotonic() < deadline:
                time.sleep(0.01)

            drained = server.drain_pending(quorum=3, grace_seconds=10.0)
            assert len(drained) == 3
            shared_state = {"w": torch.tensor([42.0])}
            server.update_snapshot(2, 30, 30, shared_state)
            for p in drained:
                server.complete_sync(
                    p,
                    merge_status="merged",
                    master_version=2,
                    master_step=30,
                    effective_steps=30,
                    phase="active",
                    reply_state_payload=shared_state,
                )

            for fut in (f1, f2, f3):
                resp = fut.result(timeout=3.0)
                assert resp.master_version == 2
                _assert_tensors_equal(resp.state_payload["w"], shared_state["w"])

        # --- Part B: Quorum NOT reached, grace_seconds fallback releases batch ---
        with ThreadPoolExecutor(max_workers=1) as pool:
            f_grace = pool.submit(
                FederatedClient(server.uri).sync,
                wids[0],
                base_version=2,
                local_steps=10,
                payload_kind="delta",
                payload={"x": torch.tensor([9.0])},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            # Immediately before grace window elapses -> held back!
            assert server.drain_pending(quorum=3, grace_seconds=0.15) == []

            # Wait past grace_seconds -> released!
            time.sleep(0.18)
            grace_batch = server.drain_pending(quorum=3, grace_seconds=0.15)
            assert len(grace_batch) == 1
            assert grace_batch[0].worker_id == wids[0]
            server.complete_sync(
                grace_batch[0],
                merge_status="merged",
                master_version=3,
                master_step=40,
                effective_steps=40,
                phase="active",
                reply_state_payload={"w": torch.tensor([99.0])},
            )
            resp = f_grace.result(timeout=3.0)
            assert resp.master_version == 3
            _assert_tensors_equal(resp.state_payload["w"], torch.tensor([99.0]))


# ==============================================================================
# 8. Graceful Cooldown & Shutdown Waking All Blocked Workers
# ==============================================================================


def test_set_phase_cooldown_wakes_queued_sync_and_warmup_waiters() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="warmup",
        poll_timeout=10.0,
        sync_timeout=10.0,
    ) as server:
        client = FederatedClient(server.uri)
        w_poll = client.register("cfg", "frz").worker_id
        w_sync = client.register("cfg", "frz").worker_id

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_poll = pool.submit(
                FederatedClient(server.uri).wait_for_active,
                w_poll,
                poll_interval=10.0,
            )
            fut_sync = pool.submit(
                FederatedClient(server.uri).sync,
                w_sync,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"t": torch.tensor([1.0])},
            )

            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)

            t0 = time.monotonic()
            server.set_phase("cooldown")

            poll_resp = fut_poll.result(timeout=2.0)
            sync_resp = fut_sync.result(timeout=2.0)
            elapsed = time.monotonic() - t0

        assert elapsed < 1.5
        assert poll_resp.phase == "cooldown"
        assert poll_resp.state_payload is None
        assert sync_resp.phase == "cooldown"
        assert sync_resp.merge_status == "phase_ended"
        assert sync_resp.state_payload is None

        # Any new SYNC arriving during cooldown returns phase_ended immediately without queuing.
        late_sync = client.sync(
            w_sync,
            base_version=0,
            local_steps=5,
            payload_kind="delta",
            payload={"t": torch.tensor([2.0])},
        )
        assert late_sync.phase == "cooldown"
        assert late_sync.merge_status == "phase_ended"
        assert server.queue_depth == 0


def test_server_stop_wakes_inflight_drained_and_queued_workers_without_hanging() -> None:
    server = FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        sync_timeout=30.0,
    ).start()
    uri = server.uri
    client = FederatedClient(uri, sync_timeout=30.0)
    w1 = client.register("cfg", "frz").worker_id
    w2 = client.register("cfg", "frz").worker_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_drained = pool.submit(
            FederatedClient(uri, sync_timeout=30.0).sync,
            w1,
            base_version=0,
            local_steps=5,
            payload_kind="delta",
            payload={"a": torch.tensor([1.0])},
        )
        deadline = time.monotonic() + 2.0
        while server.queue_depth < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        # Pop w1 out of sync_queue (simulate master mid-merge when shutdown hits!).
        drained = server.drain_pending()
        assert len(drained) == 1

        # Enqueue w2 still sitting in sync_queue.
        f_queued = pool.submit(
            FederatedClient(uri, sync_timeout=30.0).sync,
            w2,
            base_version=0,
            local_steps=5,
            payload_kind="delta",
            payload={"b": torch.tensor([2.0])},
        )
        deadline = time.monotonic() + 2.0
        while server.queue_depth < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        t0 = time.monotonic()
        server.stop()
        stop_elapsed = time.monotonic() - t0

        r_drained = f_drained.result(timeout=2.0)
        r_queued = f_queued.result(timeout=2.0)

    assert stop_elapsed < 2.0
    assert r_drained.phase == "stopped"
    assert r_drained.merge_status == "phase_ended"
    assert r_queued.phase == "stopped"
    assert r_queued.merge_status == "phase_ended"

    # Best-effort deregister after server stopped returns False without raising.
    assert client.deregister(w1) is False


# ==============================================================================
# 9. Additional Edge Cases: Large Chunked Payloads, Timeouts, Snapshot Safety
# ==============================================================================


def test_large_multi_chunk_tensor_sync_roundtrip() -> None:
    # > 9 MiB float32 tensor exercises multi-chunk _sendall_chunked and _recv_exact_into (> 4 MiB chunk).
    big_tensor = torch.linspace(-5.0, 5.0, steps=2_400_000, dtype=torch.float32).reshape(2400, 1000)
    reply_tensor = big_tensor * -0.5

    with FederatedCoordinatorServer(
        bind="127.0.0.1:0",
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
    ) as server:
        client = FederatedClient(server.uri)
        wid = client.register("cfg", "frz").worker_id

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                client.sync,
                wid,
                base_version=0,
                local_steps=10,
                payload_kind="weights",
                payload={"params": {"big": big_tensor}},
            )
            deadline = time.monotonic() + 5.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            drained = server.drain_pending()
            assert len(drained) == 1
            _assert_tensors_equal(drained[0].payload["params"]["big"], big_tensor)

            server.complete_sync(
                drained[0],
                merge_status="merged",
                master_version=1,
                master_step=10,
                effective_steps=10,
                phase="active",
                reply_state_payload={"params": {"big": reply_tensor}},
            )
            resp = fut.result(timeout=10.0)

        assert resp.bytes_sent > 9_600_000
        assert resp.bytes_received > 9_600_000
        _assert_tensors_equal(resp.state_payload["params"]["big"], reply_tensor)


def test_server_sync_timeout_cleans_queue_and_reports_error() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        sync_timeout=0.15,
    ) as server:
        client = FederatedClient(server.uri, sync_timeout=5.0)
        wid = client.register("cfg", "frz").worker_id

        with pytest.raises(TransportError, match="timed out"):
            client.sync(
                wid,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
            )
        assert server.queue_depth == 0


def test_server_end_to_end_max_payload_bytes_and_recovery() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        max_payload_bytes=512,
    ) as server:
        # Client allows larger payloads, server enforces 512B ceiling before allocating.
        client = FederatedClient(server.uri, max_payload_bytes=1024 * 1024)
        wid = client.register("cfg", "frz").worker_id

        with pytest.raises(TransportError):
            client.sync(
                wid,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"too_big": torch.zeros(1024, dtype=torch.float32)},
            )

        # Server remains completely healthy for subsequent valid RPCs.
        st = client.status()
        assert st["status"] == "ok"
        assert st["queue_depth"] == 0


def test_snapshot_isolation_and_rejected_merge_telemetry_and_lifecycle() -> None:
    server = FederatedCoordinatorServer(
        bind="127.0.0.1:0",
        config_sha256="cfg",
        frozen_sha256="frz",
    )
    with pytest.raises(RuntimeError, match="not been started"):
        _ = server.bound_address
    with pytest.raises(RuntimeError, match="not been started"):
        _ = server.uri

    server.start()
    try:
        # Idempotent start
        assert server.start() is server

        # Verify OrderedDict module state_dict packs cleanly and snapshots are mutation-isolated
        mod = torch.nn.Linear(4, 3)
        expected_w = mod.weight.detach().clone()
        snap = {"module_sd": mod.state_dict()}
        server.publish_active(1, 10, 10, snap)
        # Mutate live module tensor AFTER publish_active -> cached wire snapshot must stay intact!
        with torch.no_grad():
            mod.weight.fill_(777.0)

        client = FederatedClient(server.uri)
        reg = client.register("cfg", "frz")
        assert reg.phase == "active"
        _assert_tensors_equal(reg.state_payload["module_sd"]["weight"], expected_w)

        mod2 = torch.nn.Linear(4, 3)
        mod2.load_state_dict(reg.state_payload["module_sd"], strict=True)
        _assert_tensors_equal(mod2.weight.detach(), expected_w)

        # Rejected merge updates sync_count without adding rejected local_steps
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                client.sync,
                reg.worker_id,
                base_version=1,
                local_steps=50,
                payload_kind="delta",
                payload={"delta": torch.tensor([float("nan")])},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            pending = server.drain_pending()[0]
            server.complete_sync(
                pending,
                merge_status="rejected_nonfinite",
                master_version=1,
                master_step=10,
                effective_steps=10,
                phase="active",
                reply_state_payload=server.latest_state_payload,
            )
            resp = fut.result(timeout=3.0)

        assert resp.merge_status == "rejected_nonfinite"
        _assert_tensors_equal(resp.state_payload["module_sd"]["weight"], expected_w)
        rec = server.workers[reg.worker_id]
        assert rec.sync_count == 1
        assert rec.total_local_steps == 0
    finally:
        server.stop()
        # Idempotent stop
        server.stop()

    with pytest.raises(RuntimeError, match="cannot be restarted"):
        server.start()
