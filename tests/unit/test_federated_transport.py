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

from hypergan.federated.config import (
    FEDERATED_FIELDS,
    FEDERATED_LAUNCH_KEYS,
    OPT_SYNC_MODES,
    QUORUM_AGGREGATORS,
    STEP_SCALE_MODES,
    TLS_MODES,
    FederatedConfig,
    resolve_federated_config,
    validate_federated_table,
)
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
    ReRegisterRequiredError,
    SyncResponse,
    TransportError,
    WorkerQuarantinedError,
    pack_payload,
    parse_bind_address,
    parse_master_uri,
    parse_master_uri_full,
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


# ==============================================================================
# 10. Swarm Resilience: Config Schema, TLS + Pinning, Leases, Idempotency & 3-Tier
# ==============================================================================


def test_swarm_config_schema_defaults_launch_keys_and_validation() -> None:
    assert OPT_SYNC_MODES == ("merge", "moments_only", "master", "local")
    assert STEP_SCALE_MODES == ("auto", "linear", "sqrt", "none")
    assert QUORUM_AGGREGATORS == ("mean", "trimmed_mean")
    assert TLS_MODES == ("off", "auto", "cert")

    expected_new_launch_keys = {
        "heartbeat_interval",
        "worker_lease_seconds",
        "reconnect_max_seconds",
        "reconnect_max_backoff",
        "preemption_flush_timeout",
        "min_flush_steps",
        "max_snapshot_lag",
        "max_connections",
        "label",
        "tls",
        "tls_cert",
        "tls_key",
        "tls_pin",
    }
    assert expected_new_launch_keys.issubset(set(FEDERATED_LAUNCH_KEYS))
    assert set(FEDERATED_LAUNCH_KEYS) < set(FEDERATED_FIELDS)

    cfg = FederatedConfig()
    assert cfg.heartbeat_interval == 10.0
    assert cfg.worker_lease_seconds == 45.0
    assert cfg.reconnect_max_seconds == 600.0
    assert cfg.reconnect_max_backoff == 30.0
    assert cfg.preemption_flush_timeout == 20.0
    assert cfg.min_flush_steps == 5
    assert cfg.max_snapshot_lag == 25
    assert cfg.max_connections == 256
    assert cfg.label is None
    assert cfg.max_round_seconds == 0.0
    assert cfg.min_round_steps == 5
    assert cfg.step_scale_mode == "auto"
    assert cfg.allow_heterogeneous_batch_size is True
    assert cfg.allow_heterogeneous_precision is True
    assert cfg.strict_config_parity is False
    assert cfg.outlier_mad_sigma == 5.0
    assert cfg.outlier_soft_sigma == 3.5
    assert cfg.max_gp_spike_ratio == 20.0
    assert cfg.worker_strike_limit == 3
    assert cfg.quorum_aggregator == "mean"
    assert cfg.tls == "off"
    assert cfg.tls_cert is None
    assert cfg.tls_key is None
    assert cfg.tls_pin is None

    as_dict = cfg.to_dict()
    assert set(as_dict.keys()) == set(FEDERATED_FIELDS)
    assert json.loads(json.dumps(as_dict)) == as_dict

    numerical = cfg.numerical_dict()
    for key in expected_new_launch_keys:
        assert key not in numerical
    for key in (
        "max_round_seconds",
        "min_round_steps",
        "step_scale_mode",
        "allow_heterogeneous_batch_size",
        "allow_heterogeneous_precision",
        "strict_config_parity",
        "outlier_mad_sigma",
        "outlier_soft_sigma",
        "max_gp_spike_ratio",
        "worker_strike_limit",
        "quorum_aggregator",
    ):
        assert key in numerical

    # Valid full swarm table + TLS URI + uppercase pin normalization
    upper_pin = "sha256:" + "AB" * 32
    lower_pin = upper_pin.lower()
    resolved = resolve_federated_config(
        {
            "role": "worker",
            "master": f"tls://master.example.com:29600?pin={upper_pin}",
            "sync_optimizer_state": "moments_only",
            "heartbeat_interval": 5.0,
            "worker_lease_seconds": 20.0,
            "reconnect_max_seconds": 0.0,
            "reconnect_max_backoff": 15.0,
            "preemption_flush_timeout": 12.5,
            "min_flush_steps": 3,
            "max_snapshot_lag": 0,
            "max_connections": 64,
            "label": "  spot-4090-a  ",
            "max_round_seconds": 180.0,
            "min_round_steps": 4,
            "step_scale_mode": "sqrt",
            "allow_heterogeneous_batch_size": False,
            "allow_heterogeneous_precision": False,
            "strict_config_parity": True,
            "outlier_mad_sigma": 6.0,
            "outlier_soft_sigma": 4.0,
            "max_gp_spike_ratio": 15.0,
            "worker_strike_limit": 0,
            "quorum_aggregator": "trimmed_mean",
            "tls": "cert",
            "tls_cert": "/tmp/cert.pem",
            "tls_key": "/tmp/key.pem",
            "tls_pin": upper_pin,
        }
    )
    assert resolved is not None
    assert resolved.master == f"tls://master.example.com:29600?pin={lower_pin}"
    assert resolved.tls_pin == lower_pin
    assert resolved.label == "spot-4090-a"
    assert resolved.sync_optimizer_state == "moments_only"
    assert resolved.step_scale_mode == "sqrt"
    assert resolved.quorum_aggregator == "trimmed_mean"
    assert resolved.tls == "cert"
    assert validate_federated_table(resolved.to_dict()) == resolved.to_dict()

    # IPv6 tls:// without pin
    v_ipv6 = validate_federated_table({"role": "worker", "master": "tls://[::1]:29600"})
    assert v_ipv6["master"] == "tls://[::1]:29600"

    # Reject invalid values for all new fields
    bad_cases: list[tuple[dict, str]] = [
        ({"heartbeat_interval": 0.0}, "heartbeat_interval"),
        ({"heartbeat_interval": -1.0}, "heartbeat_interval"),
        ({"worker_lease_seconds": 0.0}, "worker_lease_seconds"),
        ({"heartbeat_interval": 10.0, "worker_lease_seconds": 10.0}, "must be greater than"),
        ({"heartbeat_interval": 15.0, "worker_lease_seconds": 10.0}, "must be greater than"),
        ({"reconnect_max_seconds": -1.0}, "reconnect_max_seconds"),
        ({"reconnect_max_backoff": 0.0}, "reconnect_max_backoff"),
        ({"preemption_flush_timeout": 0.0}, "preemption_flush_timeout"),
        ({"min_flush_steps": 0}, "min_flush_steps"),
        ({"max_snapshot_lag": -1}, "max_snapshot_lag"),
        ({"max_connections": 0}, "max_connections"),
        ({"label": "   "}, "federated.label"),
        ({"label": 123}, "federated.label"),
        ({"max_round_seconds": -0.5}, "max_round_seconds"),
        ({"min_round_steps": 0}, "min_round_steps"),
        ({"step_scale_mode": "cubic"}, "step_scale_mode"),
        ({"allow_heterogeneous_batch_size": "yes"}, "allow_heterogeneous_batch_size"),
        ({"allow_heterogeneous_precision": 1}, "allow_heterogeneous_precision"),
        ({"strict_config_parity": 0}, "strict_config_parity"),
        ({"outlier_mad_sigma": -1.0}, "outlier_mad_sigma"),
        ({"outlier_soft_sigma": -0.1}, "outlier_soft_sigma"),
        ({"max_gp_spike_ratio": -2.0}, "max_gp_spike_ratio"),
        ({"worker_strike_limit": -1}, "worker_strike_limit"),
        ({"quorum_aggregator": "median"}, "quorum_aggregator"),
        ({"tls": "strict"}, "federated.tls"),
        ({"tls": "cert"}, "tls_cert and federated.tls_key are required"),
        ({"tls": "cert", "tls_cert": "/tmp/c.pem"}, "tls_cert and federated.tls_key are required"),
        ({"tls": "cert", "tls_key": "/tmp/k.pem"}, "tls_cert and federated.tls_key are required"),
        ({"tls_cert": "   "}, "federated.tls_cert"),
        ({"tls_key": ""}, "federated.tls_key"),
        ({"tls_pin": "md5:" + "a" * 64}, "sha256"),
        ({"tls_pin": "sha256:short"}, "sha256"),
        ({"tls_pin": "sha256:" + "g" * 64}, "sha256"),
        ({"master": "tcp://127.0.0.1:29600?pin=" + lower_pin}, "query string"),
        ({"master": "tls://127.0.0.1:29600?foo=bar"}, "only supports"),
        ({"master": "tls://127.0.0.1:29600?pin=bad"}, "sha256"),
        ({"master": "tls://127.0.0.1:0"}, "between 1 and 65535"),
        (
            {
                "role": "worker",
                "master": f"tls://127.0.0.1:29600?pin={lower_pin}",
                "tls_pin": "sha256:" + "00" * 32,
            },
            "Conflicting TLS pins",
        ),
    ]
    for raw_bad, match_pat in bad_cases:
        with pytest.raises(ValueError, match=match_pat):
            validate_federated_table(raw_bad)


def test_parse_master_uri_full_tcp_and_tls_pin() -> None:
    pin_upper = "sha256:" + "DEADBEEF" * 8
    pin_lower = pin_upper.lower()

    assert parse_master_uri_full("tcp://10.0.0.5:29600") == ("tcp", "10.0.0.5", 29600, None)
    assert parse_master_uri_full("tcp://[::1]:29600") == ("tcp", "::1", 29600, None)
    assert parse_master_uri_full("tls://10.0.0.5:29600") == ("tls", "10.0.0.5", 29600, None)
    assert parse_master_uri_full(f"tls://[::1]:29600?pin={pin_upper}") == ("tls", "::1", 29600, pin_lower)
    assert parse_master_uri(f"tls://127.0.0.1:29600?pin={pin_upper}") == ("127.0.0.1", 29600)

    with pytest.raises(ValueError):
        parse_master_uri_full(f"tcp://127.0.0.1:29600?pin={pin_lower}")
    with pytest.raises(ValueError):
        parse_master_uri_full("tls://127.0.0.1:29600?pin=not-a-pin")
    with pytest.raises(ValueError):
        parse_master_uri_full("tls://127.0.0.1:29600?other=1")


def test_tls_auto_self_signed_and_cert_pinning_good_bad_and_openssl_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import hypergan.federated.transport as transport_mod

    secret = "tls-bearer-token-secret"
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        token=secret,
        tls="auto",
        initial_phase="active",
    ) as server:
        assert server.tls_enabled is True
        assert server.uri.startswith("tls://127.0.0.1:")
        assert server.tls_pin is not None and server.tls_pin.startswith("sha256:")
        assert len(server.tls_pin) == len("sha256:") + 64
        tempdir_path = server._tls_tempdir
        assert tempdir_path is not None and Path(tempdir_path).is_dir()

        # 1. Bad pin (via kwarg and via URI) fails BEFORE sending any frame/token!
        bad_pin = "sha256:" + ("0" if server.tls_pin[-1] != "0" else "1") * 64
        bad_client_arg = FederatedClient(server.uri, token=secret, tls_pin=bad_pin)
        with pytest.raises(AuthenticationError, match="pin mismatch"):
            bad_client_arg.status()
        bad_client_uri = FederatedClient(f"{server.uri}?pin={bad_pin}", token=secret)
        with pytest.raises(AuthenticationError, match="pin mismatch"):
            bad_client_uri.register("cfg", "frz")
        # Crucial security invariant: zero application bytes received from bad-pin clients.
        assert server.status_snapshot()["bytes_in"] == 0

        # 2. Good pin via kwarg succeeds end-to-end (REGISTER + SYNC + tensor roundtrip)
        ok_client = FederatedClient(server.uri, token=secret, tls_pin=server.tls_pin)
        assert ok_client.use_tls is True
        assert ok_client.tls_pin == server.tls_pin
        reg = ok_client.register("cfg", "frz")
        assert reg.worker_id == 1
        assert reg.coordinator_epoch == server.coordinator_epoch

        # 3. Good pin via URI ?pin= succeeds too (including uppercase hex normalization)
        pinned_uri_client = FederatedClient(f"{server.uri}?pin={server.tls_pin.upper()}", token=secret)
        st = pinned_uri_client.status()
        assert st["status"] == "ok"
        assert st["tls_enabled"] is True
        assert st["active_workers"] == 1

        # 4. Reject tls_pin on tcp:// or conflicting pin
        with pytest.raises(ValueError, match="tls://"):
            FederatedClient("tcp://127.0.0.1:29600", tls_pin=server.tls_pin)
        with pytest.raises(ValueError, match="Conflicting"):
            FederatedClient(f"{server.uri}?pin={server.tls_pin}", tls_pin=bad_pin)

    # Ephemeral TLS tempdir cleaned up on stop()
    assert not Path(tempdir_path).exists()

    # 5. Exercise openssl CLI fallback path AND explicit tls="cert" path
    cert_path, key_path, openssl_pin = transport_mod._generate_ephemeral_cert_with_openssl(
        str(tmp_path), "127.0.0.1"
    )
    assert openssl_pin.startswith("sha256:") and len(openssl_pin) == 7 + 64

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        tls="cert",
        tls_cert=cert_path,
        tls_key=key_path,
    ) as cert_server:
        assert cert_server.tls_pin == openssl_pin
        c = FederatedClient(cert_server.pinned_uri)
        assert c.status()["tls_enabled"] is True

    def _no_crypto(*_args, **_kwargs):
        raise ImportError("simulated missing cryptography")

    monkeypatch.setattr(transport_mod, "_generate_ephemeral_cert_with_cryptography", _no_crypto)
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        tls="auto",
    ) as fallback_server:
        assert fallback_server.tls_enabled is True
        assert fallback_server.tls_pin is not None
        assert FederatedClient(fallback_server.pinned_uri).status()["status"] == "ok"


def test_mid_frame_blackhole_socket_timeout_and_bounded_concurrency_no_thread_leak() -> None:
    baseline_threads = threading.active_count()
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        sync_timeout=10.0,
        socket_timeout=0.18,
        max_connections=4,
    ) as server:
        # Verify default socket_timeout is bounded (not None) on another server instance.
        default_srv = FederatedCoordinatorServer("127.0.0.1", 0, sync_timeout=120.0)
        assert default_srv._socket_timeout == 60.0
        short_srv = FederatedCoordinatorServer("127.0.0.1", 0, sync_timeout=15.0)
        assert short_srv._socket_timeout == 15.0

        host, port = server.bound_address
        # Open 10 blackhole sockets (> max_connections=4), each sending only a partial frame header.
        blackholes: list[socket.socket] = []
        try:
            for _ in range(10):
                s = socket.create_connection((host, port), timeout=2.0)
                try:
                    s.sendall(struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, 128) + b'{"op":"SY')
                except OSError:
                    pass
                blackholes.append(s)

            # Active connections must NEVER exceed max_connections!
            time.sleep(0.03)
            assert server.active_connections <= 4
            assert threading.active_count() <= baseline_threads + 12

            # Wait past socket_timeout -> all blackhole handlers exit cleanly and release slots!
            deadline = time.monotonic() + 2.0
            while server.active_connections > 0 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.active_connections == 0
        finally:
            for s in blackholes:
                try:
                    s.close()
                except OSError:
                    pass

        # Server remains completely healthy and responsive!
        client = FederatedClient(server.uri)
        assert client.status()["status"] == "ok"

        # Verify TCP keepalive is enabled on client sockets from connect_with_backoff.
        with client.connect_with_backoff(max_seconds=2.0) as live_sock:
            assert live_sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0


def test_lease_expiry_sweeper_heartbeat_and_node_id_reclaim() -> None:
    events: list[dict] = []
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        heartbeat_interval=0.08,
        worker_lease_seconds=0.32,
        next_worker_id=5,
        on_swarm_event=events.append,
    ) as server:
        client = FederatedClient(server.uri)
        # Worker with next_worker_id persistence starts at 5
        r_auto = client.register(
            "cfg",
            "frz",
            label="gpu-node-a",
            hostname="host-a",
            capabilities={"gpu_name": "RTX 4090", "gpu_count": 1, "batch_size": 32, "precision": "bf16"},
        )
        assert r_auto.worker_id == 5
        assert server.next_worker_id == 6
        assert r_auto.session_id
        assert r_auto.coordinator_epoch == server.coordinator_epoch

        # Worker with explicit node_id=2 stays alive via HEARTBEAT while worker 5 goes silent.
        r_hb = client.register("cfg", "frz", requested_worker_id=2, label="gpu-node-b")
        assert r_hb.worker_id == 2

        # Send heartbeat with progress & throughput telemetry
        hb1 = client.heartbeat(
            r_hb.worker_id,
            session_id=r_hb.session_id,
            coordinator_epoch=r_hb.coordinator_epoch,
            round_progress_steps=25,
            round_target_steps=100,
            local_steps_per_second=14.5,
            rtt_ms=12.0,
        )
        assert hb1["status"] == "ok"
        assert hb1["coordinator_epoch"] == server.coordinator_epoch
        assert hb1["lease_remaining_s"] > 0.0
        assert hb1["echo_ts"] is not None
        assert hb1["rtt_ms"] >= 0.0

        # Wait until worker 5 becomes stale (~0.16s) then dropped (~0.32s), while heartbeating worker 2
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            client.heartbeat(
                r_hb.worker_id,
                session_id=r_hb.session_id,
                coordinator_epoch=r_hb.coordinator_epoch,
                round_progress_steps=50,
                round_target_steps=100,
                local_steps_per_second=15.0,
            )
            if server.workers[5].state == "dropped":
                break
            time.sleep(0.05)

        rec5 = server.workers[5]
        assert rec5.active is False
        assert rec5.state == "dropped"
        assert rec5.disconnect_reason == "lease_expired"
        assert rec5.disconnected_at is not None

        # Worker 2 stayed active with updated telemetry
        rec2 = server.workers[2]
        assert rec2.active is True
        assert rec2.state == "training"
        assert rec2.round_progress_steps == 50
        assert rec2.round_target_steps == 100
        assert rec2.local_steps_per_second == 15.0
        assert rec2.rtt_ms_ema is not None

        event_types = [e["event"] for e in events]
        assert "worker_registered" in event_types
        assert "worker_dropped" in event_types

        # Dropped worker 5 gets ReRegisterRequiredError on both HEARTBEAT and SYNC
        with pytest.raises(ReRegisterRequiredError):
            client.heartbeat(5, session_id=r_auto.session_id, coordinator_epoch=r_auto.coordinator_epoch)
        with pytest.raises(ReRegisterRequiredError):
            client.sync(
                5,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
                session_id=r_auto.session_id,
                coordinator_epoch=r_auto.coordinator_epoch,
            )

        # Freed node_id=5 can now be reclaimed by a fresh worker!
        r_reclaimed = client.register("cfg", "frz", requested_worker_id=5, label="reclaimed-5")
        assert r_reclaimed.worker_id == 5
        assert r_reclaimed.session_id != r_auto.session_id
        assert server.workers[5].active is True
        assert server.workers[5].label == "reclaimed-5"

        # Old stale session cannot deregister the newly reclaimed worker 5
        assert client.deregister(5, session_id=r_auto.session_id) is False
        assert server.workers[5].active is True

        # Roster snapshot is JSON-serializable and exposes rich telemetry
        server.record_worker_sync_metrics(2, staleness=3, delta_norm=6.35, local_steps=100, rejected=False)
        roster = server.roster_snapshot()
        assert json.loads(json.dumps(roster)) == roster
        by_id = {entry["worker_id"]: entry for entry in roster}
        assert by_id[2]["last_staleness"] == 3
        assert by_id[2]["last_delta_norm"] == pytest.approx(6.35)
        assert by_id[2]["last_local_steps"] == 100
        assert by_id[2]["last_step_delta_norm"] == pytest.approx(0.635)

        # Rejection without delta_norm must not overwrite last_local_steps or last_step_delta_norm
        server.record_worker_sync_metrics(2, local_steps=50, delta_norm=None, rejected=True)
        by_id = {entry["worker_id"]: entry for entry in server.roster_snapshot()}
        assert by_id[2]["last_local_steps"] == 100
        assert by_id[2]["last_step_delta_norm"] == pytest.approx(0.635)

        # Updating delta_norm without local_steps/step_delta_norm clears stale step norm cleanly
        server.record_worker_sync_metrics(2, staleness=3, delta_norm=1.25, rejected=False)
        by_id = {entry["worker_id"]: entry for entry in server.roster_snapshot()}
        assert by_id[2]["last_delta_norm"] == 1.25
        assert by_id[2]["last_local_steps"] is None
        assert by_id[2]["last_step_delta_norm"] is None

        # Prune inactive history beyond 256 records
        now = time.time()
        with server._cond:
            for fake_id in range(1000, 1300):
                server._workers[fake_id] = type(rec5)(
                    worker_id=fake_id,
                    remote_addr="127.0.0.1:1",
                    registered_at=now - 100.0,
                    last_seen=now - 50.0,
                    active=False,
                    disconnected_at=now - (1300 - fake_id),
                    state="dropped",
                    disconnect_reason="lease_expired",
                )
        server.sweep_expired_workers(now=now)
        inactive_count = sum(1 for r in server.workers.values() if not r.active)
        assert inactive_count <= 256


def test_coordinator_epoch_mismatch_raises_reregister_required() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        coordinator_epoch="epoch-alpha",
    ) as server:
        client = FederatedClient(server.uri)
        reg = client.register("cfg", "frz")
        assert reg.coordinator_epoch == "epoch-alpha"

        # Simulate stale epoch from a previous Master incarnation before restart
        with pytest.raises(ReRegisterRequiredError, match="epoch"):
            client.heartbeat(
                reg.worker_id,
                session_id=reg.session_id,
                coordinator_epoch="epoch-old-dead-master",
            )
        with pytest.raises(ReRegisterRequiredError, match="epoch"):
            client.sync(
                reg.worker_id,
                base_version=0,
                local_steps=10,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
                session_id=reg.session_id,
                coordinator_epoch="epoch-old-dead-master",
                sync_id="sync-wrong-epoch",
            )
        with pytest.raises(ReRegisterRequiredError, match="epoch"):
            client.wait_for_active(
                reg.worker_id,
                poll_interval=0.2,
                session_id=reg.session_id,
                coordinator_epoch="epoch-old-dead-master",
            )
        assert server.queue_depth == 0


def test_sync_id_idempotency_duplicate_applied_and_inflight_dedup() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
    ) as server:
        v0 = {"params": {"w": torch.tensor([1.0, 2.0])}}
        server.publish_active(1, 10, 10, v0)

        client = FederatedClient(server.uri)
        reg = client.register("cfg", "frz")
        sync_id = "worker1-round1-uuid"

        # 1. Submit two concurrent requests with the SAME sync_id -> only ONE PendingSync queued!
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                FederatedClient(server.uri).sync,
                reg.worker_id,
                base_version=1,
                local_steps=20,
                payload_kind="delta",
                payload={"delta": torch.tensor([0.5, 0.5])},
                sync_id=sync_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
                base_master_step=10,
                round_metrics={"gp_max": 1.2, "nan_steps": 0},
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            f2 = pool.submit(
                FederatedClient(server.uri).sync,
                reg.worker_id,
                base_version=1,
                local_steps=20,
                payload_kind="delta",
                payload={"delta": torch.tensor([0.5, 0.5])},
                sync_id=sync_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )
            time.sleep(0.08)
            assert server.queue_depth == 1

            drained = server.drain_pending()
            assert len(drained) == 1
            pending = drained[0]
            assert pending.sync_id == sync_id
            assert pending.session_id == reg.session_id
            assert pending.base_master_step == 10
            assert pending.round_metrics == {"gp_max": 1.2, "nan_steps": 0}

            v1 = {"params": {"w": torch.tensor([10.0, 20.0])}}
            server.update_snapshot(2, 30, 50, v1)
            server.complete_sync(
                pending,
                merge_status="merged",
                master_version=2,
                master_step=30,
                effective_steps=50,
                reply_state_payload=v1,
            )

            r1 = f1.result(timeout=3.0)
            r2 = f2.result(timeout=3.0)
            assert r1.merge_status == "merged"
            assert r2.merge_status == "merged"
            _assert_tensors_equal(r1.state_payload["params"]["w"], v1["params"]["w"])
            _assert_tensors_equal(r2.state_payload["params"]["w"], v1["params"]["w"])

        # 2. Retry the SAME sync_id AFTER completion -> immediate duplicate_applied without queuing!
        v2 = {"params": {"w": torch.tensor([99.0, 100.0])}}
        server.update_snapshot(3, 40, 70, v2)
        dup_resp = client.sync(
            reg.worker_id,
            base_version=1,
            local_steps=20,
            payload_kind="delta",
            payload={"delta": torch.tensor([0.5, 0.5])},
            sync_id=sync_id,
            session_id=reg.session_id,
            coordinator_epoch=reg.coordinator_epoch,
            want_state=True,
        )
        assert dup_resp.merge_status == "duplicate_applied"
        assert dup_resp.master_version == 3
        assert dup_resp.master_step == 40
        assert dup_resp.effective_steps == 70
        assert server.queue_depth == 0
        _assert_tensors_equal(dup_resp.state_payload["params"]["w"], v2["params"]["w"])

        # Same duplicate with want_state=False omits reply payload
        dup_no_state = client.sync(
            reg.worker_id,
            base_version=1,
            local_steps=20,
            payload_kind="delta",
            payload={"delta": torch.tensor([0.5, 0.5])},
            sync_id=sync_id,
            session_id=reg.session_id,
            coordinator_epoch=reg.coordinator_epoch,
            want_state=False,
        )
        assert dup_no_state.merge_status == "duplicate_applied"
        assert dup_no_state.state_payload is None


def test_preemption_final_flush_want_state_false_and_quarantine() -> None:
    events: list[dict] = []
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        on_swarm_event=events.append,
    ) as server:
        big_state = {"params": {"w": torch.randn(100, 100)}}
        server.publish_active(1, 10, 10, big_state)

        client = FederatedClient(server.uri)
        r1 = client.register("cfg", "frz", label="spot-preempted")
        r2 = client.register("cfg", "frz", label="bad-gpu")

        # 1. Preemption fast-path: final_flush=True, want_state=False
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                client.sync,
                r1.worker_id,
                base_version=1,
                local_steps=12,
                payload_kind="delta",
                payload={"delta": torch.tensor([0.1, 0.2])},
                sync_id="flush-sync-1",
                session_id=r1.session_id,
                coordinator_epoch=r1.coordinator_epoch,
                final_flush=True,
                want_state=False,
                disconnect_reason="sigterm_spot_preemption",
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)

            pending = server.drain_pending()[0]
            assert pending.final_flush is True
            assert pending.want_state is False
            assert pending.disconnect_reason == "sigterm_spot_preemption"

            server.complete_sync(
                pending,
                merge_status="merged",
                master_version=2,
                master_step=22,
                effective_steps=22,
                reply_state_payload=big_state,
            )
            resp = fut.result(timeout=3.0)

        assert resp.merge_status == "merged"
        assert resp.state_payload is None
        assert resp.bytes_received < 1024  # Did not transmit the 40KB reply state!

        rec1 = server.workers[r1.worker_id]
        assert rec1.active is False
        assert rec1.state == "deregistered"
        assert rec1.disconnect_reason == "sigterm_spot_preemption"
        assert any(e["event"] == "worker_deregistered" and e["worker_id"] == r1.worker_id for e in events)

        # Retrying the exact same final_flush sync_id returns duplicate_applied cleanly
        retry_flush = client.sync(
            r1.worker_id,
            base_version=1,
            local_steps=12,
            payload_kind="delta",
            payload={"delta": torch.tensor([0.1, 0.2])},
            sync_id="flush-sync-1",
            session_id=r1.session_id,
            coordinator_epoch=r1.coordinator_epoch,
            final_flush=True,
            want_state=False,
        )
        assert retry_flush.merge_status == "duplicate_applied"
        assert retry_flush.state_payload is None

        # 2. Quarantine worker 2 -> SYNC raises WorkerQuarantinedError & wire carries merge_status="quarantined"
        assert server.quarantine_worker(r2.worker_id, reason="repeated_mad_outlier") is True
        assert server.workers[r2.worker_id].state == "quarantined"
        assert server.workers[r2.worker_id].active is False
        assert any(e["event"] == "worker_quarantined" and e["worker_id"] == r2.worker_id for e in events)

        # Raw frame verifies exact wire contract (merge_status="quarantined", phase="stopped")
        host, port = server.bound_address
        with socket.create_connection((host, port), timeout=3.0) as raw_sock:
            send_frame(
                raw_sock,
                {
                    "op": "SYNC",
                    "worker_id": r2.worker_id,
                    "session_id": r2.session_id,
                    "coordinator_epoch": r2.coordinator_epoch,
                    "base_version": 1,
                    "local_steps": 5,
                    "payload_kind": "delta",
                },
            )
            q_hdr, _ = recv_frame(raw_sock)
            assert q_hdr["status"] == "quarantined"
            assert q_hdr["merge_status"] == "quarantined"
            assert q_hdr["phase"] == "stopped"

        with pytest.raises(WorkerQuarantinedError, match="repeated_mad_outlier"):
            client.sync(
                r2.worker_id,
                base_version=1,
                local_steps=5,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
                session_id=r2.session_id,
                coordinator_epoch=r2.coordinator_epoch,
            )
        # HEARTBEAT for quarantined worker returns quarantined (never re_register_required, preventing bypass)
        with pytest.raises(WorkerQuarantinedError, match="repeated_mad_outlier"):
            client.heartbeat(
                r2.worker_id,
                session_id=r2.session_id,
                coordinator_epoch=r2.coordinator_epoch,
            )
        # Cannot reclaim a quarantined worker_id
        with pytest.raises(WorkerQuarantinedError):
            client.register("cfg", "frz", requested_worker_id=r2.worker_id)


def test_fetch_contract_three_tier_handshake_and_snapshot_lag_refresh() -> None:
    contract_doc = {
        "format": "hypergan-model/1",
        "name": "demo/swarm",
        "model_toml": "[train]\nsteps = 1000\n",
    }
    policy = {
        "sync_every_steps": 50,
        "stagger_offset": 10,
        "max_round_seconds": 120.0,
        "wire_dtype": "bfloat16",
    }
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="legacy_cfg_master",
        frozen_sha256="frz_sha",
        model_contract_sha256="model_tier1_sha",
        data_contract_sha256="data_tier2_sha",
        strict_config_parity=False,
        allow_heterogeneous_batch_size=True,
        allow_heterogeneous_precision=False,
        master_batch_size=64,
        master_precision="bf16",
        token="swarm-secret",
        initial_phase="active",
        max_snapshot_lag=10,
        snapshot_refresh_timeout=1.0,
        stagger_offset=10,
        swarm_policy=policy,
        contract_payload=contract_doc,
    ) as server:
        v0 = {"params": {"w": torch.tensor([1.0])}}
        server.publish_active(1, 100, 100, v0)

        # 1. FETCH_CONTRACT requires bearer token and returns full contract + digests + policy
        with pytest.raises(AuthenticationError):
            FederatedClient(server.uri, token="wrong").fetch_contract(retry_connect=False)

        client = FederatedClient(server.uri, token="swarm-secret")
        fetched = client.fetch_contract()
        assert fetched["status"] == "ok"
        assert fetched["phase"] == "active"
        assert fetched["coordinator_epoch"] == server.coordinator_epoch
        assert fetched["contract"] == contract_doc
        assert fetched["swarm_policy"] == policy
        assert fetched["model_contract_sha256"] == "model_tier1_sha"
        assert fetched["frozen_sha256"] == "frz_sha"
        assert fetched["data_contract_sha256"] == "data_tier2_sha"
        assert fetched["master_version"] == 1
        assert fetched["master_step"] == 100

        # 2. 3-tier handshake succeeds even with different legacy config_sha256 and different batch_size!
        r1 = client.register(
            config_sha256="different_local_worker_config_sha",
            frozen_sha256="frz_sha",
            model_contract_sha256="model_tier1_sha",
            data_contract_sha256="data_tier2_sha",
            capabilities={"batch_size": 16, "precision": "bf16", "gpu_name": "RTX 3090", "gpu_count": 1},
        )
        assert r1.worker_id == 1
        assert r1.initial_stagger_steps == 0
        assert r1.swarm_policy == policy
        assert r1.snapshot_step == 100

        # Mismatches on model_contract, data_contract, frozen, or disallowed precision rejected
        with pytest.raises(HandshakeMismatchError, match="model_contract_sha256"):
            client.register(
                frozen_sha256="frz_sha",
                model_contract_sha256="wrong_model",
                data_contract_sha256="data_tier2_sha",
                capabilities={"batch_size": 16, "precision": "bf16"},
            )
        with pytest.raises(HandshakeMismatchError, match="data_contract_sha256"):
            client.register(
                frozen_sha256="frz_sha",
                model_contract_sha256="model_tier1_sha",
                data_contract_sha256="wrong_data",
                capabilities={"batch_size": 16, "precision": "bf16"},
            )
        with pytest.raises(HandshakeMismatchError, match="precision"):
            client.register(
                frozen_sha256="frz_sha",
                model_contract_sha256="model_tier1_sha",
                data_contract_sha256="data_tier2_sha",
                capabilities={"batch_size": 16, "precision": "fp32"},
            )

        # 3. Snapshot lag refresh: advance master_step beyond max_snapshot_lag=10, then register worker 2
        server.set_step_progress(master_step=140, effective_steps=200)
        assert server.consume_snapshot_refresh_request() is False

        v_fresh = {"params": {"w": torch.tensor([140.0])}}
        refreshed_evt = threading.Event()

        def _master_refresh_loop() -> None:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if server.consume_snapshot_refresh_request():
                    server.update_snapshot(2, 140, 200, v_fresh)
                    refreshed_evt.set()
                    return
                time.sleep(0.01)

        t = threading.Thread(target=_master_refresh_loop, daemon=True)
        t.start()
        r2 = client.register(
            frozen_sha256="frz_sha",
            model_contract_sha256="model_tier1_sha",
            data_contract_sha256="data_tier2_sha",
            capabilities={"batch_size": 32, "precision": "bf16"},
        )
        t.join(timeout=2.0)

        assert refreshed_evt.is_set()
        assert r2.worker_id == 2
        assert r2.snapshot_step == 140
        assert r2.master_version == 2
        assert r2.initial_stagger_steps == 10
        _assert_tensors_equal(r2.state_payload["params"]["w"], v_fresh["params"]["w"])


def test_strict_config_parity_and_connect_with_backoff() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="strict_cfg",
        frozen_sha256="strict_frz",
        model_contract_sha256="model_tier1_sha",
        strict_config_parity=True,
    ) as server:
        client = FederatedClient(server.uri)
        # Even though model_contract_sha256 matches, strict_config_parity enforces legacy config_sha256
        with pytest.raises(HandshakeMismatchError, match="config_sha256"):
            client.register(
                config_sha256="different_cfg",
                frozen_sha256="strict_frz",
                model_contract_sha256="model_tier1_sha",
            )
        reg = client.register(config_sha256="strict_cfg", frozen_sha256="strict_frz")
        assert reg.worker_id == 1

    # connect_with_backoff retries transient TransportError, stops immediately on AuthenticationError & stop_check
    client_dead = FederatedClient("tcp://127.0.0.1:1", connect_timeout=0.5, reconnect_max_backoff=0.05)
    attempts = 0

    def _flaky_fn() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TransportError("transient")
        return "recovered"

    assert client_dead.connect_with_backoff(_flaky_fn, max_seconds=2.0, base_backoff=0.01) == "recovered"
    assert attempts == 3

    auth_attempts = 0

    def _auth_fail() -> str:
        nonlocal auth_attempts
        auth_attempts += 1
        raise AuthenticationError("bad token")

    with pytest.raises(AuthenticationError):
        client_dead.connect_with_backoff(_auth_fail, max_seconds=2.0, base_backoff=0.01)
    assert auth_attempts == 1

    stop_flag = threading.Event()
    stop_flag.set()
    with pytest.raises(TransportError, match="cancelled"):
        client_dead.connect_with_backoff(max_seconds=0.0, stop_check=stop_flag.is_set)


def test_sync_timeout_marks_pending_abandoned_and_config_stays_torch_free() -> None:
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        sync_timeout=0.15,
    ) as server:
        client = FederatedClient(server.uri, sync_timeout=5.0)
        reg = client.register("cfg", "frz")

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                client.sync,
                reg.worker_id,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"x": torch.tensor([1.0])},
                sync_id="abandoned-sync-1",
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            # Drain it so Master holds a reference, but never call complete_sync -> triggers server timeout!
            drained = server.drain_pending()
            assert len(drained) == 1
            pending = drained[0]
            with pytest.raises(TransportError, match="timed out"):
                fut.result(timeout=3.0)
            assert pending.abandoned is True
            assert "abandoned-sync-1" not in server._inflight_sync_ids

    # Verify config.py stays 100% torch-free and pickle-free in a fresh subprocess
    repo_root = Path(__file__).resolve().parents[2]
    src_path = repo_root / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_path) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hypergan.federated.config as c; "
                "cfg = c.resolve_federated_config({'role': 'worker', 'master': 'tls://127.0.0.1:29600', 'tls': 'auto'}); "
                "assert cfg.tls == 'auto'; "
                "assert 'torch' not in sys.modules; "
                "assert 'numpy' not in sys.modules; "
                "assert 'pickle' not in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ==============================================================================
# 11. In-Flight Transfer Lease Protection, Bounded Transfer Concurrency & GPU Events
# ==============================================================================


def test_inflight_slow_transfer_prevents_lease_expiry_and_dead_socket_cap_sweeps() -> None:
    events: list[dict[str, object]] = []
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        worker_lease_seconds=0.35,
        heartbeat_interval=0.1,
        sync_timeout=10.0,
        dead_socket_timeout=20.0,
        on_swarm_event=events.append,
    ) as server:
        snap = {"params": {"w": torch.randn(32, 32)}}
        server.publish_active(1, 10, 10, snap)

        orig_send_reply = server._send_reply
        entered_slow_send = threading.Event()
        release_slow_send = threading.Event()

        def _slow_send_reply(sock, header, blob=b"", *, worker_id=None):
            if header.get("has_state") and worker_id == 1:
                entered_slow_send.set()
                release_slow_send.wait(timeout=5.0)
            return orig_send_reply(sock, header, blob, worker_id=worker_id)

        server._send_reply = _slow_send_reply  # type: ignore[method-assign]

        client = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=10.0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            reg_fut = pool.submit(
                client.register,
                "cfg",
                "frz",
                capabilities={"gpu_name": "RTX 4090", "gpu_count": 1},
            )
            assert entered_slow_send.wait(timeout=3.0)
            assert server.workers[1].active_rpc_count >= 1

            # Stretch the in-flight REGISTER download well past worker_lease_seconds=0.35s
            # while actively running the lease sweeper!
            for _ in range(5):
                time.sleep(0.11)
                swept = server.sweep_expired_workers()
                assert swept == []
                assert server.workers[1].active is False
                assert server.workers[1].state == "joining"

            send_done_ref = time.time()
            release_slow_send.set()
            reg = reg_fut.result(timeout=5.0)

        assert reg.worker_id == 1
        assert reg.state_payload is not None
        _assert_tensors_equal(reg.state_payload["params"]["w"], snap["params"]["w"])

        rec = server.workers[1]
        assert rec.active_rpc_count == 0
        assert rec.active is True
        assert rec.state == "training"
        # Lease was refreshed AFTER the slow outbound send completed!
        assert rec.last_seen >= send_done_ref - 0.05
        assert rec.lease_deadline > send_done_ref
        assert not any(e["event"] in ("worker_stale", "worker_dropped") for e in events)

        # Same lease protection applies to a slow SYNC reply write!
        entered_slow_send.clear()
        release_slow_send.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sync_fut = pool.submit(
                client.sync,
                reg.worker_id,
                base_version=1,
                local_steps=5,
                payload_kind="delta",
                payload={"delta_params": {"w": torch.zeros(32, 32)}},
                sync_id="slow-sync-reply-1",
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )
            deadline = time.monotonic() + 3.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            pending = server.drain_pending()[0]
            server.complete_sync(
                pending,
                merge_status="merged",
                master_version=2,
                master_step=15,
                effective_steps=15,
                phase="active",
                reply_state_payload=snap,
            )
            assert entered_slow_send.wait(timeout=3.0)
            for _ in range(5):
                time.sleep(0.11)
                assert server.sweep_expired_workers() == []
                assert server.workers[1].active is True
            release_slow_send.set()
            sync_resp = sync_fut.result(timeout=5.0)
            assert sync_resp.merge_status == "merged"
            assert server.workers[1].active_rpc_count == 0

        # Truly wedged socket (active_rpc_count > 0 past dead_socket_timeout=20s) IS still swept!
        with server._cond:
            server._workers[1].active_rpc_count = 1
            wedged_now = server._workers[1].last_seen + 25.0
        swept_wedged = server.sweep_expired_workers(now=wedged_now)
        assert swept_wedged == [1]
        assert server.workers[1].active is False
        assert server.workers[1].state == "dropped"
        dropped_ev = [e for e in events if e["event"] == "worker_dropped" and e["worker_id"] == 1]
        assert len(dropped_ev) == 1
        assert dropped_ev[0]["gpu_name"] == "RTX 4090"
        assert dropped_ev[0]["gpu_count"] == 1


def test_bounded_concurrent_transfers_semaphore_and_heartbeat_bypass() -> None:
    assert FederatedConfig().max_concurrent_transfers == 4
    with pytest.raises(ValueError, match="max_concurrent_transfers"):
        validate_federated_table({"role": "master", "max_concurrent_transfers": 0})

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        worker_lease_seconds=10.0,
        max_concurrent_transfers=2,
    ) as server:
        snap = {"params": {"w": torch.randn(64, 64)}}
        server.publish_active(1, 20, 20, snap)

        # Register 1 control worker up front before saturating the heavy transfer slots.
        ctrl_client = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=10.0)
        ctrl_reg = ctrl_client.register("cfg", "frz")

        orig_send_reply = server._send_reply
        lock = threading.Lock()
        in_flight_heavy = 0
        peak_heavy = 0
        saturated_evt = threading.Event()

        def _counting_send_reply(sock, header, blob=b"", *, worker_id=None):
            nonlocal in_flight_heavy, peak_heavy
            is_heavy = bool(header.get("has_state"))
            if is_heavy:
                with lock:
                    in_flight_heavy += 1
                    if in_flight_heavy > peak_heavy:
                        peak_heavy = in_flight_heavy
                    if in_flight_heavy >= 2:
                        saturated_evt.set()
                try:
                    time.sleep(0.14)
                    return orig_send_reply(sock, header, blob, worker_id=worker_id)
                finally:
                    with lock:
                        in_flight_heavy -= 1
            return orig_send_reply(sock, header, blob, worker_id=worker_id)

        server._send_reply = _counting_send_reply  # type: ignore[method-assign]

        def _join_worker(idx: int) -> RegisterResponse:
            c = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=10.0)
            return c.register("cfg", "frz", label=f"herd-{idx}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_join_worker, i) for i in range(6)]
            assert saturated_evt.wait(timeout=3.0)

            # While both heavy transfer slots are saturated, HEARTBEAT and STATUS must NOT block!
            t0 = time.monotonic()
            hb = ctrl_client.heartbeat(
                ctrl_reg.worker_id,
                session_id=ctrl_reg.session_id,
                coordinator_epoch=ctrl_reg.coordinator_epoch,
            )
            st = ctrl_client.status()
            ctrl_elapsed = time.monotonic() - t0
            assert hb["status"] == "ok"
            assert st["status"] == "ok"
            assert st["max_concurrent_transfers"] == 2
            assert ctrl_elapsed < 0.12

            regs = [f.result(timeout=10.0) for f in futs]

        assert len(regs) == 6
        for reg in regs:
            assert reg.state_payload is not None
            _assert_tensors_equal(reg.state_payload["params"]["w"], snap["params"]["w"])
        assert peak_heavy == 2
        assert server.active_transfers == 0
        assert server.max_concurrent_transfers == 2


def test_disconnect_drop_and_quarantine_events_include_gpu_metadata() -> None:
    events: list[dict[str, object]] = []
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        worker_lease_seconds=0.25,
        heartbeat_interval=0.05,
        on_swarm_event=events.append,
    ) as server:
        client = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=5.0)
        r_dereg = client.register("cfg", "frz", label="w-dereg", capabilities={"gpu_name": "RTX 4090", "gpu_count": 1})
        r_flush = client.register("cfg", "frz", label="w-flush", capabilities={"gpu_name": "H100 80GB", "gpu_count": 2})
        r_drop = client.register("cfg", "frz", label="w-drop", capabilities={"gpu_name": "A100-SXM4", "gpu_count": 4})
        r_quar = client.register("cfg", "frz", label="w-quar", capabilities={"gpu_name": "RTX 3090", "gpu_count": 1})

        # 1. Explicit DEREGISTER
        assert client.deregister(
            r_dereg.worker_id,
            reason="graceful_exit",
            session_id=r_dereg.session_id,
            coordinator_epoch=r_dereg.coordinator_epoch,
        ) is True

        # 2. Preemption final_flush SYNC deregistration
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                client.sync,
                r_flush.worker_id,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"delta_params": {"w": torch.tensor([0.1])}},
                sync_id="flush-gpu-ev",
                session_id=r_flush.session_id,
                coordinator_epoch=r_flush.coordinator_epoch,
                final_flush=True,
                want_state=False,
                disconnect_reason="sigterm",
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            pending = server.drain_pending()[0]
            server.complete_sync(
                pending,
                merge_status="merged",
                master_version=1,
                master_step=5,
                effective_steps=5,
                phase="active",
            )
            fut.result(timeout=3.0)

        # 3. Lease expiry -> stale then dropped
        stale_now = server.workers[r_drop.worker_id].last_seen + 0.16
        server.sweep_expired_workers(now=stale_now)
        drop_now = server.workers[r_drop.worker_id].last_seen + 0.35
        assert r_drop.worker_id in server.sweep_expired_workers(now=drop_now)

        # 4. Quarantine
        assert server.quarantine_worker(r_quar.worker_id, reason="nan_strikes") is True

        dereg_ev = [e for e in events if e["event"] == "worker_deregistered" and e["worker_id"] == r_dereg.worker_id]
        flush_ev = [e for e in events if e["event"] == "worker_deregistered" and e["worker_id"] == r_flush.worker_id]
        stale_ev = [e for e in events if e["event"] == "worker_stale" and e["worker_id"] == r_drop.worker_id]
        drop_ev = [e for e in events if e["event"] == "worker_dropped" and e["worker_id"] == r_drop.worker_id]
        quar_ev = [e for e in events if e["event"] == "worker_quarantined" and e["worker_id"] == r_quar.worker_id]

        assert len(dereg_ev) == 1 and dereg_ev[0]["gpu_name"] == "RTX 4090" and dereg_ev[0]["gpu_count"] == 1
        assert len(flush_ev) == 1 and flush_ev[0]["gpu_name"] == "H100 80GB" and flush_ev[0]["gpu_count"] == 2
        assert len(stale_ev) == 1 and stale_ev[0]["gpu_name"] == "A100-SXM4" and stale_ev[0]["gpu_count"] == 4
        assert len(drop_ev) == 1 and drop_ev[0]["gpu_name"] == "A100-SXM4" and drop_ev[0]["gpu_count"] == 4
        assert len(quar_ev) == 1 and quar_ev[0]["gpu_name"] == "RTX 3090" and quar_ev[0]["gpu_count"] == 1


# ==============================================================================
# 12. Non-Terminal Phase "restarting" & Per-Version Pre-Packed Snapshot Cache
# ==============================================================================


def test_set_phase_restarting_wakes_waiters_and_stop_preserves_restarting() -> None:
    server = FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="warmup",
        poll_timeout=10.0,
        sync_timeout=10.0,
    ).start()
    try:
        uri = server.uri
        client = FederatedClient(uri, sync_timeout=10.0)
        r_poll = client.register("cfg", "frz")
        r_drained = client.register("cfg", "frz")
        r_queued = client.register("cfg", "frz")

        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_poll = pool.submit(
                FederatedClient(uri, sync_timeout=10.0).wait_for_active,
                r_poll.worker_id,
                poll_interval=10.0,
                session_id=r_poll.session_id,
                coordinator_epoch=r_poll.coordinator_epoch,
            )
            fut_drained = pool.submit(
                FederatedClient(uri, sync_timeout=10.0).sync,
                r_drained.worker_id,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"t": torch.tensor([1.0])},
                sync_id="restart-drained-1",
                session_id=r_drained.session_id,
                coordinator_epoch=r_drained.coordinator_epoch,
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            drained = server.drain_pending()
            assert len(drained) == 1

            fut_queued = pool.submit(
                FederatedClient(uri, sync_timeout=10.0).sync,
                r_queued.worker_id,
                base_version=0,
                local_steps=5,
                payload_kind="delta",
                payload={"t": torch.tensor([2.0])},
                sync_id="restart-queued-1",
                session_id=r_queued.session_id,
                coordinator_epoch=r_queued.coordinator_epoch,
            )
            deadline = time.monotonic() + 2.0
            while server.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)

            server.set_phase("restarting")

            poll_resp = fut_poll.result(timeout=2.0)
            drained_resp = fut_drained.result(timeout=2.0)
            queued_resp = fut_queued.result(timeout=2.0)

        assert poll_resp.phase == "restarting"
        assert poll_resp.state_payload is None
        assert drained_resp.phase == "restarting"
        assert drained_resp.merge_status == "restarting"
        assert drained_resp.state_payload is None
        assert queued_resp.phase == "restarting"
        assert queued_resp.merge_status == "restarting"
        assert queued_resp.state_payload is None

        # HEARTBEAT, REGISTER, and late SYNC during "restarting" all observe phase="restarting"
        # and do not increment total_syncs or record applied sync_ids.
        hb = client.heartbeat(
            r_poll.worker_id,
            session_id=r_poll.session_id,
            coordinator_epoch=r_poll.coordinator_epoch,
        )
        assert hb["phase"] == "restarting"
        late_reg = client.register("cfg", "frz")
        assert late_reg.phase == "restarting"
        assert late_reg.state_payload is None
        late_sync = client.sync(
            r_queued.worker_id,
            base_version=0,
            local_steps=5,
            payload_kind="delta",
            payload={"t": torch.tensor([3.0])},
            sync_id="restart-late-1",
            session_id=r_queued.session_id,
            coordinator_epoch=r_queued.coordinator_epoch,
        )
        assert late_sync.phase == "restarting"
        assert late_sync.merge_status == "restarting"
        assert server.status_snapshot()["total_syncs"] == 0
        assert "restart-drained-1" not in server._applied_syncs
        assert "restart-queued-1" not in server._applied_syncs

        # stop() without explicit phase MUST preserve phase="restarting" instead of clobbering to "stopped".
        server.stop()
        assert server.phase == "restarting"
    finally:
        if not server._stopped:
            server.stop()

    # Also verify server.stop(phase="restarting") wakes inflight workers directly with phase="restarting".
    server2 = FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="active",
        sync_timeout=10.0,
    ).start()
    try:
        c2 = FederatedClient(server2.uri, sync_timeout=10.0)
        w = c2.register("cfg", "frz")
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                FederatedClient(server2.uri, sync_timeout=10.0).sync,
                w.worker_id,
                base_version=0,
                local_steps=3,
                payload_kind="delta",
                payload={"t": torch.tensor([4.0])},
                session_id=w.session_id,
                coordinator_epoch=w.coordinator_epoch,
            )
            deadline = time.monotonic() + 2.0
            while server2.queue_depth < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            server2.stop(phase="restarting")
            resp = fut.result(timeout=2.0)
        assert resp.phase == "restarting"
        assert resp.merge_status == "restarting"
        assert server2.phase == "restarting"
    finally:
        if not server2._stopped:
            server2.stop()


def test_coordinator_per_version_snapshot_cache_packs_once_and_invalidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hypergan.federated.transport as transport_mod

    pack_lock = threading.Lock()
    pack_calls = 0
    orig_pack_payload = transport_mod.pack_payload

    def _counting_pack_payload(obj):
        nonlocal pack_calls
        # Only count snapshot-shaped dicts (ignore client-side SYNC delta uploads).
        if isinstance(obj, dict) and obj.get("kind") == "trainable_state":
            with pack_lock:
                pack_calls += 1
        return orig_pack_payload(obj)

    monkeypatch.setattr(transport_mod, "pack_payload", _counting_pack_payload)

    snap_v1 = {
        "kind": "trainable_state",
        "wire_dtype": "float32",
        "params": {"graph.w": torch.arange(64, dtype=torch.float32).reshape(8, 8)},
        "buffers": {},
        "ema_params": None,
        "optimizers": [{"state": {0: {"exp_avg": torch.ones(8, 8)}}}],
        "prior_regularizer": {"row_n": torch.tensor([1.0, 2.0])},
        "prior_touched_rows": None,
        "stats": {"ver": 1},
    }
    snap_v2 = {
        "kind": "trainable_state",
        "wire_dtype": "float32",
        "params": {"graph.w": torch.full((8, 8), 42.0, dtype=torch.float32)},
        "buffers": {},
        "ema_params": None,
        "optimizers": [{"state": {0: {"exp_avg": torch.full((8, 8), 2.0)}}}],
        "prior_regularizer": {"row_n": torch.tensor([3.0, 4.0])},
        "prior_touched_rows": None,
        "stats": {"ver": 2},
    }

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="warmup",
        sync_timeout=10.0,
    ) as server:
        # 1. Lazy publish does zero packing on Master's thread.
        server.publish_active(1, 10, 10, snap_v1, lazy=True)
        assert pack_calls == 0
        assert server.snapshot_pack_count == 0

        # 2. 4 concurrent REGISTERs at master_version=1 pack ONCE and reuse read-only bytes.
        with ThreadPoolExecutor(max_workers=4) as pool:
            reg_futs = [
                pool.submit(FederatedClient(server.uri, sync_timeout=10.0).register, "cfg", "frz")
                for _ in range(4)
            ]
            regs = [f.result(timeout=5.0) for f in reg_futs]

        assert pack_calls == 1
        assert server.snapshot_pack_count == 1
        assert server.snapshot_cache_hits >= 3
        cached_full = server._packed_snapshot_cache[(1, False)]
        assert cached_full.blob.readonly is True
        for r in regs:
            assert r.master_version == 1
            _assert_tensors_equal(r.state_payload["params"]["graph.w"], snap_v1["params"]["graph.w"])
            _assert_tensors_equal(
                r.state_payload["optimizers"][0]["state"][0]["exp_avg"],
                snap_v1["optimizers"][0]["state"][0]["exp_avg"],
            )

        # 3. 3 concurrent SYNC replies at master_version=1 (strip_reply_optimizers=False) -> 0 extra packs!
        def _run_sync(reg_resp: RegisterResponse, sid: str) -> SyncResponse:
            return FederatedClient(server.uri, sync_timeout=10.0).sync(
                reg_resp.worker_id,
                base_version=1,
                local_steps=4,
                payload_kind="delta",
                payload={"delta_params": {"graph.w": torch.zeros(8, 8)}},
                sync_id=sid,
                session_id=reg_resp.session_id,
                coordinator_epoch=reg_resp.coordinator_epoch,
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            sync_futs = [pool.submit(_run_sync, regs[i], f"cache-full-{i}") for i in range(3)]
            deadline = time.monotonic() + 3.0
            while server.queue_depth < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            batch = server.drain_pending()
            assert len(batch) == 3
            for p in batch:
                server.complete_sync(
                    p,
                    merge_status="merged",
                    master_version=1,
                    master_step=10,
                    effective_steps=10,
                    reply_state_payload=snap_v1,
                    strip_reply_optimizers=False,
                )
            full_resps = [f.result(timeout=5.0) for f in sync_futs]

        assert pack_calls == 1
        assert server.snapshot_pack_count == 1
        for resp in full_resps:
            _assert_tensors_equal(resp.state_payload["params"]["graph.w"], snap_v1["params"]["graph.w"])
            assert resp.state_payload["optimizers"] is not None

        # 4. 3 concurrent SYNC replies at master_version=1 with strip_reply_optimizers=True -> packs ONCE for (1, True)!
        with ThreadPoolExecutor(max_workers=3) as pool:
            sync_futs = [pool.submit(_run_sync, regs[i], f"cache-strip-{i}") for i in range(3)]
            deadline = time.monotonic() + 3.0
            while server.queue_depth < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            batch = server.drain_pending()
            assert len(batch) == 3
            for p in batch:
                server.complete_sync(
                    p,
                    merge_status="merged",
                    master_version=1,
                    master_step=10,
                    effective_steps=10,
                    reply_state_payload=snap_v1,
                    strip_reply_optimizers=True,
                )
            strip_resps = [f.result(timeout=5.0) for f in sync_futs]

        assert pack_calls == 2
        assert server.snapshot_pack_count == 2
        assert (1, True) in server._packed_snapshot_cache
        assert server._packed_snapshot_cache[(1, True)].blob.readonly is True
        for resp in strip_resps:
            _assert_tensors_equal(resp.state_payload["params"]["graph.w"], snap_v1["params"]["graph.w"])
            assert resp.state_payload["optimizers"] is None
            assert resp.state_payload["prior_regularizer"] is None

        # 5. Advancing master_version invalidates previous cache cleanly and packs v2 once!
        server.update_snapshot(2, 20, 20, snap_v2, lazy=True)
        assert len(server._packed_snapshot_cache) == 0

        with ThreadPoolExecutor(max_workers=3) as pool:
            reg_v2_futs = [
                pool.submit(FederatedClient(server.uri, sync_timeout=10.0).register, "cfg", "frz")
                for _ in range(3)
            ]
            regs_v2 = [f.result(timeout=5.0) for f in reg_v2_futs]

        assert pack_calls == 3
        assert server.snapshot_pack_count == 3
        assert (1, False) not in server._packed_snapshot_cache
        assert (2, False) in server._packed_snapshot_cache
        for r in regs_v2:
            assert r.master_version == 2
            _assert_tensors_equal(r.state_payload["params"]["graph.w"], snap_v2["params"]["graph.w"])

    # 6. Verify bit-for-bit HGFD v1 wire compatibility between _PrepackedReplyHeader and plain send_frame!
    snap_obj = transport_mod._pack_snapshot(snap_v1)
    envelope = {"status": "ok", "phase": "active", "master_version": 1, "has_state": True}
    plain_header = {
        **envelope,
        "payload": snap_obj.packed_meta["payload"],
        "tensors": snap_obj.packed_meta["tensors"],
    }
    prepacked_header = transport_mod._build_prepacked_reply_header(envelope, snap_obj)

    def _capture_wire(hdr, blob) -> bytes:
        s1, s2 = socket.socketpair()
        try:
            send_frame(s1, hdr, blob)
            s1.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                data = s2.recv(65536)
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)
        finally:
            s1.close()
            s2.close()

    assert _capture_wire(prepacked_header, snap_obj.blob) == _capture_wire(plain_header, snap_obj.blob)
