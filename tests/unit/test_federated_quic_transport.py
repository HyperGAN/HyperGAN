"""Wave 2 unit & integration test suite for QUIC multi-stream transport, dual-stack
TCP/TLS+QUIC coordinator, keep-alive connection pooling, wire compression (zstd/zlib),
Master->Worker delta replies, and REGISTER phantom-active quorum fix.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import logging
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Any
import warnings
import zlib

import pytest
import torch

from hypergan.config import resolve_config
from hypergan.federated.config import FederatedConfig
from hypergan.federated.local import LocalFederatedLauncher
from hypergan.federated.master import FederatedMasterExecution
from hypergan.federated.quic_transport import is_quic_available
from hypergan.federated.state import (
    TrainableState,
    apply_delta_to_state,
    compute_delta,
)
from hypergan.federated.transport import (
    MAGIC,
    PROTOCOL_VERSION,
    AuthenticationError,
    FederatedClient,
    FederatedCoordinatorServer,
    TransportError,
    _decompress_received_frame_blob,
    compress_blob,
    decompress_blob,
    is_zstd_available,
    pack_payload,
    recv_frame,
    send_frame,
    unpack_payload,
)
from hypergan.federated.worker import FederatedWorkerRunner, _decode_reply_state
from hypergan.web_schema import schemas as web_schemas


def _assert_tensors_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert torch.equal(a, b)


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


_DEFAULT_PARTICLEGAN_PRESET = _default_particlegan_preset()


def _make_fast_mlp_config(
    *,
    steps: int = 24,
    batch_size: int = 4,
    num_particles: int = 32,
    z_dim: int = 4,
    seed: int = 17,
) -> dict[str, Any]:
    return resolve_config(
        {
            "schema_version": 1,
            "defaults": _DEFAULT_PARTICLEGAN_PRESET,
            "training": {
                "steps": steps,
                "batch_size": batch_size,
                "device": "cpu",
                "precision": "float32",
                "seed": seed,
                "lr_floor": 1.0,
            },
            "prior": {"kind": "particles", "args": {"num_particles": num_particles, "z_dim": z_dim}},
            "optimizer": {"lr": 0.0006},
            "components": {
                "generator": {
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": z_dim, "output_dim": 2, "hidden": [12]},
                },
                "discriminator": {
                    "factory": "mlp",
                    "inputs": {"x": "candidate"},
                    "args": {"input_dim": 2, "output_dim": 1, "hidden": [12]},
                },
            },
            "data": {"factory": "gaussian_grid", "args": {"side": 4}},
        }
    )


# ==============================================================================
# 1. Loopback QUIC Full RPC Lifecycle
# ==============================================================================


def test_quic_full_rpc_lifecycle() -> None:
    pytest.importorskip("aioquic")
    assert is_quic_available() is True

    contract = {"schema_version": 1, "data": {"factory": "gaussian_grid"}}
    snap_v1 = {
        "params": {
            "graph.w": torch.randn(32, 32),
            "prior.z": torch.randn(64, 8),
        },
        "buffers": {"graph.step": torch.tensor([1], dtype=torch.int64)},
    }
    snap_v2 = {
        "params": {
            "graph.w": torch.randn(32, 32),
            "prior.z": torch.randn(64, 8),
        },
        "buffers": {"graph.step": torch.tensor([2], dtype=torch.int64)},
    }

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-quic",
        frozen_sha256="frz-quic",
        token="quic-secret",
        initial_phase="active",
        transport="quic",
        quic_streams=4,
        wire_compression="auto",
        contract_payload=contract,
        swarm_policy={"merge_rule": "diloco", "wire_compression": "auto"},
    ) as server:
        assert server.uri.startswith("quic://")
        assert server.quic_uri is not None
        assert server.quic_uri.startswith("quic://")
        assert "?pin=sha256:" in server.quic_uri
        assert server.tls_pin is not None
        server.publish_active(1, 10, 10, snap_v1)

        with FederatedClient(
            server.quic_uri,
            token="quic-secret",
            quic_streams=4,
            quic_fallback=False,
            wire_compression="auto",
        ) as client:
            # FETCH_CONTRACT
            fc = client.fetch_contract()
            assert fc["status"] == "ok"
            assert fc["contract"] == contract
            assert fc["transport"] == "quic"
            assert fc["quic_uri"] == server.quic_uri
            assert client.active_transport_proto == "quic"

            # REGISTER
            reg = client.register(
                "cfg-quic",
                "frz-quic",
                label="quic-worker-1",
                capabilities={"gpu_name": "RTX 4090", "gpu_count": 1},
            )
            assert reg.worker_id == 1
            assert reg.master_version == 1
            assert reg.state_payload is not None
            _assert_tensors_equal(reg.state_payload["params"]["graph.w"], snap_v1["params"]["graph.w"])
            _assert_tensors_equal(reg.state_payload["params"]["prior.z"], snap_v1["params"]["prior.z"])

            # HEARTBEAT
            hb = client.heartbeat(
                reg.worker_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
                round_progress_steps=3,
                round_target_steps=10,
                local_steps_per_second=12.5,
            )
            assert hb["status"] == "ok"
            assert hb["phase"] == "active"

            # STATUS + roster transport_proto
            st = client.status()
            assert st["status"] == "ok"
            assert st["transport"] == "quic"
            assert st["active_workers"] == 1
            roster = server.roster_snapshot()
            assert len(roster) == 1
            assert roster[0]["transport_proto"] == "quic"

            # SYNC
            delta = {"delta_params": {"graph.w": torch.randn(32, 32) * 0.01}}
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    client.sync,
                    reg.worker_id,
                    base_version=1,
                    local_steps=4,
                    payload_kind="delta",
                    payload=delta,
                    sync_id="quic-sync-1",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                )
                deadline = time.monotonic() + 5.0
                while server.queue_depth < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                pending = server.drain_pending()[0]
                _assert_tensors_equal(pending.payload["delta_params"]["graph.w"], delta["delta_params"]["graph.w"])
                server.update_snapshot(2, 14, 14, snap_v2)
                server.complete_sync(
                    pending,
                    merge_status="merged",
                    master_version=2,
                    master_step=14,
                    effective_steps=14,
                    reply_state_payload=snap_v2,
                )
                sync_resp = fut.result(timeout=5.0)
            assert sync_resp.merge_status == "merged"
            assert sync_resp.master_version == 2
            assert sync_resp.state_payload is not None
            _assert_tensors_equal(sync_resp.state_payload["params"]["graph.w"], snap_v2["params"]["graph.w"])

            # DEREGISTER
            assert client.deregister(
                reg.worker_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
                reason="done",
            ) is True
            assert server.status_snapshot()["active_workers"] == 0


# ==============================================================================
# 2. QUIC TLS 1.3 Cert Pin Verification & Rejection (No Fallback on Bad Pin!)
# ==============================================================================


def test_quic_tls_pin_verification_and_no_fallback_on_bad_pin() -> None:
    pytest.importorskip("aioquic")

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-pin",
        frozen_sha256="frz-pin",
        initial_phase="active",
        transport="dual",
    ) as server:
        assert server.quic_uri is not None
        assert server.tls_pin is not None
        host, port = server.bound_address

        # Valid pin succeeds over QUIC
        with FederatedClient(
            server.quic_uri,
            quic_fallback=False,
        ) as ok_client:
            st = ok_client.status()
            assert st["status"] == "ok"
            assert ok_client.active_transport_proto == "quic"

        # Bad pin MUST raise AuthenticationError and NEVER fall back to TLS even with quic_fallback=True!
        bad_pin = "sha256:" + ("0" * 64)
        assert bad_pin != server.tls_pin
        bad_uri = f"quic://{host}:{port}?pin={bad_pin}"
        with FederatedClient(
            bad_uri,
            quic_fallback=True,
            connect_timeout=3.0,
        ) as bad_client:
            with pytest.raises(AuthenticationError, match="pin mismatch"):
                bad_client.status()
            assert bad_client.active_transport_proto == "quic"

        # Self-signed cert without any pin MUST also be rejected as AuthenticationError (CERT_REQUIRED)
        unpinned_uri = f"quic://{host}:{port}"
        with FederatedClient(
            unpinned_uri,
            quic_fallback=True,
            connect_timeout=3.0,
        ) as unpinned_client:
            with pytest.raises(AuthenticationError):
                unpinned_client.status()


# ==============================================================================
# 3. Multi-Stream Parallel Chunked Bulk Transfer + Zero-HoL Concurrent Heartbeat
# ==============================================================================


def test_quic_multistream_chunked_bulk_and_concurrent_heartbeat_zero_hol() -> None:
    pytest.importorskip("aioquic")

    # 8 MiB of incompressible random float32 (> 2 MiB HGCK multi-stream threshold)
    upload_tensor = torch.randn(2 * 1024 * 1024, dtype=torch.float32)
    reply_tensor = torch.randn(2 * 1024 * 1024, dtype=torch.float32)
    snap_reply = {"params": {"big": reply_tensor}}

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-bulk",
        frozen_sha256="frz-bulk",
        initial_phase="active",
        transport="quic",
        quic_streams=4,
        wire_compression="none",
        sync_timeout=30.0,
    ) as server:
        assert server.quic_uri is not None
        with FederatedClient(
            server.quic_uri,
            quic_streams=4,
            quic_fallback=False,
            connect_timeout=5.0,
            sync_timeout=30.0,
        ) as client:
            reg = client.register("cfg-bulk", "frz-bulk")

            hb_latencies_ms: list[float] = []
            hb_errors: list[Exception] = []
            stop_hb = threading.Event()

            def _hb_loop() -> None:
                while not stop_hb.is_set():
                    t0 = time.monotonic()
                    try:
                        resp = client.heartbeat(
                            reg.worker_id,
                            session_id=reg.session_id,
                            coordinator_epoch=reg.coordinator_epoch,
                            timeout=5.0,
                        )
                        assert resp["status"] == "ok"
                        hb_latencies_ms.append((time.monotonic() - t0) * 1000.0)
                    except Exception as exc:
                        hb_errors.append(exc)
                        return
                    time.sleep(0.01)

            def _master_drain() -> None:
                deadline = time.monotonic() + 20.0
                while server.queue_depth < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                pending = server.drain_pending()[0]
                _assert_tensors_equal(pending.payload["delta_params"]["big"], upload_tensor)
                server.update_snapshot(2, 10, 10, snap_reply)
                server.complete_sync(
                    pending,
                    merge_status="merged",
                    master_version=2,
                    master_step=10,
                    effective_steps=10,
                    reply_state_payload=snap_reply,
                )

            hb_thread = threading.Thread(target=_hb_loop, daemon=True)
            master_thread = threading.Thread(target=_master_drain, daemon=True)
            hb_thread.start()
            master_thread.start()
            try:
                sync_resp = client.sync(
                    reg.worker_id,
                    base_version=0,
                    local_steps=5,
                    payload_kind="delta",
                    payload={"delta_params": {"big": upload_tensor}},
                    sync_id="big-bulk-1",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                )
            finally:
                stop_hb.set()
                hb_thread.join(timeout=5.0)
                master_thread.join(timeout=5.0)

            assert not hb_errors
            assert sync_resp.merge_status == "merged"
            assert sync_resp.state_payload is not None
            _assert_tensors_equal(sync_resp.state_payload["params"]["big"], reply_tensor)
            # Concurrent heartbeats ran over independent QUIC streams with low latency!
            assert len(hb_latencies_ms) >= 3
            hb_latencies_ms.sort()
            median_ms = hb_latencies_ms[len(hb_latencies_ms) // 2]
            assert median_ms < 500.0, f"Unexpectedly high concurrent heartbeat median: {median_ms:.1f}ms"


# ==============================================================================
# 4. Dual-Stack Master: TCP/TLS + QUIC Workers Training Simultaneously
# ==============================================================================


def test_dual_stack_master_tcp_and_quic_workers_simultaneous(tmp_path: Path) -> None:
    pytest.importorskip("aioquic")

    cfg = _make_fast_mlp_config(steps=16, batch_size=4, num_particles=32, z_dim=4, seed=23)
    master_dir = tmp_path / "master-dual"
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="dual-tok",
        transport="dual",
        tls="auto",
        quic_streams=4,
        wire_compression="auto",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        stop_on="effective_steps",
        sync_optimizer_state="local",
        delta_reply_ring_size=8,
        quorum=1,
        heartbeat_interval=0.2,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None
        coord = master.coordinator
        assert coord.uri.startswith("tls://")
        assert coord.quic_uri is not None and coord.quic_uri.startswith("quic://")
        # Both TCP/TLS and UDP/QUIC co-bound on the exact same ephemeral port with identical pin!
        host, port = coord.bound_address
        assert f":{port}" in coord.pinned_uri
        assert f":{port}" in coord.quic_uri
        assert coord.tls_pin in coord.pinned_uri
        assert coord.tls_pin in coord.quic_uri

        fed_doc_init = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        assert fed_doc_init["quic_uri"] == coord.quic_uri
        assert fed_doc_init["transport"] == "dual"
        assert fed_doc_init["wire_compression"] == "auto"

        # Spawn 1 TCP/TLS worker and 1 QUIC worker concurrently against the exact same Master!
        worker_receipts: dict[str, dict[str, Any]] = {}
        worker_errors: list[BaseException] = []

        def _run_worker(name: str, uri: str) -> None:
            try:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / f"worker-{name}",
                    federated_config={
                        "role": "worker",
                        "master": uri,
                        "token": "dual-tok",
                        "label": name,
                        "transport": "quic" if uri.startswith("quic://") else "tcp",
                        "tls": "auto" if uri.startswith("quic://") else "off",
                        "quic_fallback": False,
                        "sync_every_steps": 2,
                        "heartbeat_interval": 0.2,
                        "connect_timeout": 5.0,
                        "sync_timeout": 15.0,
                    },
                    stop_after_steps=6,
                    quiet=True,
                )
                worker_receipts[name] = runner.run()
            except BaseException as exc:
                worker_errors.append(exc)

        t_tls = threading.Thread(target=_run_worker, args=("tls-worker", coord.pinned_uri), daemon=True)
        t_quic = threading.Thread(target=_run_worker, args=("quic-worker", coord.quic_uri), daemon=True)
        t_tls.start()
        t_quic.start()

        deadline = time.monotonic() + 20.0
        while not master.training_complete and time.monotonic() < deadline:
            master.update()
            if worker_errors:
                raise worker_errors[0]
            if not t_tls.is_alive() and not t_quic.is_alive() and master._syncs_applied >= 2:
                break
            time.sleep(0.01)

        t_tls.join(timeout=10.0)
        t_quic.join(timeout=10.0)
        assert not worker_errors
        assert set(worker_receipts.keys()) == {"tls-worker", "quic-worker"}
        assert worker_receipts["tls-worker"]["transport_proto"] == "tls"
        assert worker_receipts["quic-worker"]["transport_proto"] == "quic"
        assert worker_receipts["tls-worker"]["sync_count"] >= 1
        assert worker_receipts["quic-worker"]["sync_count"] >= 1
        assert master._syncs_applied >= 2

        master._write_federated_json(force=True)
        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        protos = {w["label"]: w["transport_proto"] for w in fed_doc["workers"]}
        assert protos["tls-worker"] == "tls"
        assert protos["quic-worker"] == "quic"
        assert "delta_replies_sent" in fed_doc["summary"]
        assert "bytes_saved_compression" in fed_doc["summary"]

        # Verify web_schema declares all new fields cleanly
        sc = web_schemas()
        assert "transport_proto" in sc["FederatedWorker"]["properties"]
        assert "quic_uri" in sc["FederatedSummary"]["properties"]
        assert "delta_replies_sent" in sc["FederatedSummary"]["properties"]
        assert "bytes_saved_delta" in sc["FederatedSummary"]["properties"]
        assert "bytes_saved_compression" in sc["FederatedSummary"]["properties"]
        assert "quic_uri" in sc["FederatedSnapshot"]["properties"]
    finally:
        master.shutdown()


# ==============================================================================
# 5. Graceful QUIC -> TLS Fallback (Blocked UDP & Missing aioquic)
# ==============================================================================


def test_quic_fallback_when_udp_blocked_and_hard_fail_when_disabled(caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("aioquic")

    # Coordinator listens ONLY on TCP/TLS (UDP port has no QUIC listener -> blocked/unreachable!)
    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-fb",
        frozen_sha256="frz-fb",
        initial_phase="active",
        transport="tcp",
        tls="auto",
    ) as server:
        assert server.tls_pin is not None
        host, port = server.bound_address
        quic_target = f"quic://{host}:{port}?pin={server.tls_pin}"

        # quic_fallback=True -> seamlessly falls back to tls:// and succeeds!
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="hypergan.federated.transport"):
            with FederatedClient(
                quic_target,
                connect_timeout=0.5,
                sync_timeout=5.0,
                quic_fallback=True,
            ) as client:
                st = client.status()
                assert st["status"] == "ok"
                assert client.active_transport_proto == "tls"
                reg = client.register("cfg-fb", "frz-fb", label="fallback-worker")
                assert reg.worker_id == 1
                assert server.workers[1].transport_proto == "tls"
        assert any("falling back to tls://" in rec.getMessage() for rec in caplog.records)

        # quic_fallback=False -> raises TransportError cleanly without falling back!
        with FederatedClient(
            quic_target,
            connect_timeout=0.4,
            sync_timeout=5.0,
            quic_fallback=False,
        ) as strict_client:
            with pytest.raises(TransportError):
                strict_client.status()
            assert strict_client.active_transport_proto == "quic"


def test_quic_fallback_when_aioquic_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import hypergan.federated.quic_transport as quic_mod

    monkeypatch.setattr(quic_mod, "is_quic_available", lambda: False)

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-noaio",
        frozen_sha256="frz-noaio",
        initial_phase="active",
        transport="tcp",
        tls="auto",
    ) as server:
        assert server.tls_pin is not None
        host, port = server.bound_address
        quic_target = f"quic://{host}:{port}?pin={server.tls_pin}"

        # With quic_fallback=True -> falls back to TLS immediately with zero UDP wait!
        with FederatedClient(
            quic_target,
            connect_timeout=2.0,
            quic_fallback=True,
        ) as client:
            st = client.status()
            assert st["status"] == "ok"
            assert client.active_transport_proto == "tls"

        # With quic_fallback=False -> fails clearly mentioning aioquic!
        with FederatedClient(
            quic_target,
            connect_timeout=2.0,
            quic_fallback=False,
        ) as strict_client:
            with pytest.raises(TransportError, match="aioquic"):
                strict_client.status()


# ==============================================================================
# 6. Wire Compression (zstd/zlib/auto), Auto-Downgrade & Zip-Bomb DoS Guard
# ==============================================================================


@pytest.mark.parametrize("codec", ["zlib", "auto", "zstd", "none"])
def test_wire_compression_roundtrip_and_savings(codec: str) -> None:
    if codec == "zstd" and not is_zstd_available():
        pytest.skip("zstd not available in this Python environment")

    # Sparse / zero-heavy tensor compresses by > 99%
    sparse_blob = bytes(256 * 1024)
    out_blob, used_codec, raw_len = compress_blob(sparse_blob, codec)
    assert raw_len == len(sparse_blob)
    if codec == "none":
        assert used_codec == "none"
        assert len(out_blob) == len(sparse_blob)
    else:
        expected_codec = "zstd" if (codec in ("zstd", "auto") and is_zstd_available()) else "zlib"
        assert used_codec == expected_codec
        assert len(out_blob) < len(sparse_blob) // 20
        decompressed = decompress_blob(out_blob, used_codec, len(sparse_blob))
        assert bytes(decompressed) == sparse_blob

    # Incompressible random payload automatically skips compression ("none")
    random_blob = torch.randint(0, 256, (65536,), dtype=torch.uint8).numpy().tobytes()
    out_rand, rand_codec, _ = compress_blob(random_blob, codec)
    assert rand_codec == "none"
    assert len(out_rand) == len(random_blob)

    # Small payload <= 4096 bytes automatically skips compression ("none")
    small_blob = bytes(2048)
    out_small, small_codec, _ = compress_blob(small_blob, codec)
    assert small_codec == "none"
    assert len(out_small) == len(small_blob)


def test_wire_compression_tcp_and_auto_downgrade() -> None:
    # Sparse 1 MiB zero-heavy snapshot saves huge bytes over the wire
    sparse_tensor = torch.zeros(256 * 1024, dtype=torch.float32)
    sparse_tensor[0] = 3.25
    sparse_tensor[-1] = -7.5
    snap = {"params": {"w": sparse_tensor}}

    with FederatedCoordinatorServer(
        "127.0.0.1",
        0,
        config_sha256="cfg-comp",
        frozen_sha256="frz-comp",
        initial_phase="active",
        wire_compression="auto",
    ) as server:
        server.publish_active(1, 5, 5, snap)

        # Normal client (supports zstd on Py 3.14)
        with FederatedClient(server.uri, wire_compression="auto") as client:
            reg = client.register("cfg-comp", "frz-comp")
            assert reg.state_payload is not None
            _assert_tensors_equal(reg.state_payload["params"]["w"], sparse_tensor)
            # Wire bytes received must be a tiny fraction of raw 1 MiB!
            assert reg.bytes_received < 64 * 1024
            st = server.status_snapshot()
            assert st["bytes_saved_compression"] > 900 * 1024

        # Worker without zstd (supports_zstd=False) seamlessly receives zlib-compressed snapshot!
        s1 = socket.create_connection(server.bound_address, timeout=5.0)
        try:
            send_frame(
                s1,
                {
                    "op": "REGISTER",
                    "config_sha256": "cfg-comp",
                    "frozen_sha256": "frz-comp",
                    "supports_zstd": False,
                },
            )
            hdr, blob = recv_frame(s1)
            assert hdr["status"] == "ok"
            assert hdr.get("blob_compression") == "zlib"
            unpacked = unpack_payload(hdr["payload"], hdr.get("tensors", []), blob)
            _assert_tensors_equal(unpacked["params"]["w"], sparse_tensor)
        finally:
            s1.close()


def test_wire_compression_zip_bomb_dos_guard() -> None:
    def _build_valid_hgfd_frame(header: dict[str, Any], blob: bytes) -> bytes:
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        prefix = struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, len(hdr_bytes))
        blob_len_b = struct.pack(">Q", len(blob))
        sig = hashlib.sha256(prefix + hdr_bytes + blob_len_b + blob).digest()
        return prefix + hdr_bytes + blob_len_b + blob + sig

    # Create a tiny compressed payload that expands to 512 KiB of zeros!
    raw_bomb = bytes(512 * 1024)
    compressed_bomb = zlib.compress(raw_bomb, level=9)
    assert len(compressed_bomb) < 2048  # Tiny on the wire!

    # Case 1: Declared raw_blob_len > max_payload_bytes -> rejected BEFORE allocation/decompression!
    s1, s2 = socket.socketpair()
    try:
        frame = _build_valid_hgfd_frame(
            {
                "op": "SYNC",
                "blob_compression": "zlib",
                "raw_blob_len": len(raw_bomb),
            },
            compressed_bomb,
        )
        s1.sendall(frame)

        with pytest.raises(TransportError, match="raw_blob_len.*exceeds max_payload_bytes"):
            recv_frame(s2, max_payload_bytes=64 * 1024)
    finally:
        s1.close()
        s2.close()

    # Case 2: Forged frame LYING about raw_blob_len (claims 4096B, actually expands to 512 KiB!)
    # Streaming bounded decompressor MUST stop immediately and reject without OOM!
    s1, s2 = socket.socketpair()
    try:
        frame = _build_valid_hgfd_frame(
            {
                "op": "SYNC",
                "blob_compression": "zlib",
                "raw_blob_len": 4096,
            },
            compressed_bomb,
        )
        s1.sendall(frame)

        with pytest.raises(TransportError, match="exceeds declared raw_blob_len|exceeds max_payload_bytes|mismatch"):
            recv_frame(s2, max_payload_bytes=64 * 1024)
    finally:
        s1.close()
        s2.close()

    # Case 3: Direct unit check on shared QUIC/TCP decompressor guard with zstd too
    if is_zstd_available():
        zstd_bomb, used, _ = compress_blob(raw_bomb, "zstd")
        assert used == "zstd"
        assert len(zstd_bomb) < 1024
        # Declared oversize
        with pytest.raises(TransportError, match="exceeds max_payload_bytes"):
            _decompress_received_frame_blob(
                {"blob_compression": "zstd", "raw_blob_len": len(raw_bomb)},
                64,
                bytearray(zstd_bomb),
                max_payload_bytes=64 * 1024,
            )
        # Lying raw_blob_len
        with pytest.raises(TransportError, match="exceeds declared raw_blob_len|exceeds max_payload_bytes|mismatch"):
            _decompress_received_frame_blob(
                {"blob_compression": "zstd", "raw_blob_len": 4096},
                64,
                bytearray(zstd_bomb),
                max_payload_bytes=64 * 1024,
            )


def test_quic_hgck_out_of_order_reassembly_sha256_and_dos_guards() -> None:
    import asyncio
    from hypergan.federated.quic_transport import (
        _BLOB_LEN_STRUCT,
        _PREFIX_STRUCT,
        _InboundTransfer,
        _install_chunk_into_attached,
        _recv_quic_frame,
    )

    payload = b"ABCD" * 1000
    digest = hashlib.sha256(payload).hexdigest()

    async def _run() -> None:
        # Out-of-order chunk reassembly into pre-allocated bytearray + SHA-256 verification
        tr = _InboundTransfer(
            transfer_id=7,
            created_at=time.monotonic(),
            attached=True,
            blob_len=len(payload),
            num_chunks=3,
            blob_sha256=digest,
            buf=bytearray(len(payload)),
        )
        _install_chunk_into_attached(tr, 2, 2500, payload[2500:])
        assert not tr.done_event.is_set()
        _install_chunk_into_attached(tr, 0, 0, payload[:1000])
        assert not tr.done_event.is_set()
        _install_chunk_into_attached(tr, 1, 1000, payload[1000:2500])
        assert tr.done_event.is_set()
        assert tr.error is None
        assert tr.buf is not None and bytes(tr.buf) == payload

        # SHA-256 tamper MUST fail the transfer!
        tr_bad = _InboundTransfer(
            transfer_id=9,
            created_at=time.monotonic(),
            attached=True,
            blob_len=len(payload),
            num_chunks=1,
            blob_sha256="0" * 64,
            buf=bytearray(len(payload)),
        )
        _install_chunk_into_attached(tr_bad, 0, 0, payload)
        assert tr_bad.done_event.is_set()
        assert isinstance(tr_bad.error, TransportError)
        assert "SHA-256 mismatch" in str(tr_bad.error)

        # Oversize stream_mux blob_len MUST be rejected in _recv_quic_frame BEFORE calling await_transfer!
        mux_hdr = json.dumps(
            {
                "op": "SYNC",
                "stream_mux": {
                    "transfer_id": 1,
                    "num_chunks": 2,
                    "blob_len": 10 * 1024 * 1024,
                    "blob_sha256": digest,
                },
            },
            separators=(",", ":"),
        ).encode("utf-8")
        prefix = _PREFIX_STRUCT.pack(MAGIC, PROTOCOL_VERSION, len(mux_hdr))
        blob_len_b = _BLOB_LEN_STRUCT.pack(0)
        sig = hashlib.sha256(prefix + mux_hdr + blob_len_b).digest()
        reader = asyncio.StreamReader()
        reader.feed_data(prefix + mux_hdr + blob_len_b + sig)
        reader.feed_eof()

        class _BoomProto:
            async def await_transfer(self, **_kw: Any) -> Any:
                raise AssertionError("await_transfer must NOT be called for oversize stream_mux!")

        with pytest.raises(TransportError, match="exceeds max_payload_bytes"):
            await _recv_quic_frame(reader, _BoomProto(), max_payload_bytes=4096)

    asyncio.run(_run())


# ==============================================================================
# 7. REGISTER Phantom-Active Quorum Inflation Fix
# ==============================================================================


def test_register_phantom_active_quorum_fix_and_failed_transfer(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=4, num_particles=32, z_dim=4, seed=29)
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="quorum-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        merge_rule="quorum_diloco",
        quorum=2,
        quorum_grace_seconds=30.0,  # Very long grace so a phantom quorum=2 would stall!
        quorum_grace_adaptive=False,
        heartbeat_interval=0.2,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=tmp_path / "master-quorum")
    try:
        master.start()
        assert master.coordinator is not None
        coord = master.coordinator

        # Worker 1 registers cleanly and becomes active.
        c1 = FederatedClient(coord.uri, token="quorum-tok", sync_timeout=10.0)
        r1 = c1.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
            label="ready-w1",
        )
        # Wait briefly for server finally block to promote w1.
        deadline = time.monotonic() + 2.0
        while not coord.workers[r1.worker_id].active and time.monotonic() < deadline:
            time.sleep(0.005)
        assert coord.workers[r1.worker_id].active is True
        assert coord.status_snapshot()["active_workers"] == 1

        # Intercept Worker 2's REGISTER snapshot send mid-transfer so it stays in state="joining"!
        orig_send_reply = coord._send_reply
        w2_mid_transfer = threading.Event()
        w2_release = threading.Event()

        def _gated_send_reply(responder, header, blob=b"", *, worker_id=None):
            if header.get("has_state") and worker_id == 2:
                w2_mid_transfer.set()
                w2_release.wait(timeout=10.0)
            return orig_send_reply(responder, header, blob, worker_id=worker_id)

        coord._send_reply = _gated_send_reply  # type: ignore[method-assign]

        c2 = FederatedClient(coord.uri, token="quorum-tok", sync_timeout=10.0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_reg2 = pool.submit(
                c2.register,
                master._info["config_sha256"],
                master._info["frozen_sha256"],
                model_contract_sha256=master._info["model_contract_sha256"],
                data_contract_sha256=master._info["data_contract_sha256"],
                label="joining-w2",
            )
            assert w2_mid_transfer.wait(timeout=5.0)

            # Worker 2 is mid-REGISTER snapshot download: MUST be state="joining", active=False!
            assert coord.workers[2].state == "joining"
            assert coord.workers[2].active is False
            assert coord.status_snapshot()["active_workers"] == 1

            # Worker 1 submits a SYNC while Worker 2 is STILL joining:
            # Because live_active == 1 (NOT inflated to 2!), quorum_size MUST stay 1 and merge IMMEDIATELY!
            base_state = TrainableState.from_wire_dict(r1.state_payload)
            cur_state = base_state.clone()
            for k in cur_state.params:
                cur_state.params[k] = cur_state.params[k] + 0.005
            delta_wire = compute_delta(cur_state, base_state, master.island.state_spec).to_wire_dict()

            f_sync1 = pool.submit(
                c1.sync,
                r1.worker_id,
                base_version=r1.master_version,
                local_steps=2,
                payload_kind="delta",
                payload=delta_wire,
                sync_id="w1-no-phantom-stall",
                session_id=r1.session_id,
                coordinator_epoch=r1.coordinator_epoch,
                round_metrics={"nan_steps": 0, "gp_mean": 1.0},
            )
            dl_q = time.monotonic() + 3.0
            while coord.queue_depth < 1 and time.monotonic() < dl_q:
                time.sleep(0.01)
            master._drain_and_merge(master._current_step())
            sync1_resp = f_sync1.result(timeout=5.0)
            assert sync1_resp.merge_status == "merged"
            assert master._merge_rule.quorum == 1
            assert master._syncs_applied == 1

            # Release Worker 2's REGISTER download -> promotes to active=True, state="training"!
            w2_release.set()
            r2 = f_reg2.result(timeout=5.0)
            assert r2.worker_id == 2
            dl_p = time.monotonic() + 2.0
            while not coord.workers[2].active and time.monotonic() < dl_p:
                time.sleep(0.005)
            assert coord.workers[2].active is True
            assert coord.workers[2].state == "training"
            assert coord.status_snapshot()["active_workers"] == 2

        # Failed REGISTER transfer MUST mark worker active=False, state="disconnected"
        def _failing_send_reply(responder, header, blob=b"", *, worker_id=None):
            if header.get("has_state") and worker_id == 3:
                return False
            return orig_send_reply(responder, header, blob, worker_id=worker_id)

        coord._send_reply = _failing_send_reply  # type: ignore[method-assign]
        c3 = FederatedClient(coord.uri, token="quorum-tok", connect_timeout=2.0, sync_timeout=2.0)
        with pytest.raises(TransportError):
            c3.register(
                master._info["config_sha256"],
                master._info["frozen_sha256"],
                model_contract_sha256=master._info["model_contract_sha256"],
                data_contract_sha256=master._info["data_contract_sha256"],
                label="broken-w3",
            )
        dl_f = time.monotonic() + 2.0
        while (3 not in coord.workers or coord.workers[3].state == "joining") and time.monotonic() < dl_f:
            time.sleep(0.005)
        assert coord.workers[3].active is False
        assert coord.workers[3].state == "disconnected"
        assert coord.workers[3].disconnect_reason == "register_transfer_failed"
        assert coord.status_snapshot()["active_workers"] == 2

        c1.close()
        c2.close()
        c3.close()
    finally:
        master.shutdown()


# ==============================================================================
# 8. Master->Worker Delta Replies End-to-End (Sync + Async-Overlap, TCP + QUIC)
# ==============================================================================


@pytest.mark.parametrize("transport_mode", ["tcp", "quic"])
@pytest.mark.parametrize("async_sync_mode", [False, True])
def test_master_to_worker_delta_replies_end_to_end(
    tmp_path: Path,
    transport_mode: str,
    async_sync_mode: bool,
) -> None:
    if transport_mode == "quic":
        pytest.importorskip("aioquic")

    # Large particle table (128 x 16 = 8 KiB) where only batch_size=4 particles move per step,
    # guaranteeing Master->Worker sparse delta reply is dramatically smaller than full snapshot!
    cfg = _make_fast_mlp_config(steps=16, batch_size=4, num_particles=128, z_dim=16, seed=31)
    master_dir = tmp_path / f"master-delta-{transport_mode}-{async_sync_mode}"
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="delta-tok",
        transport=transport_mode,
        tls="auto" if transport_mode == "quic" else "off",
        wire_compression="none",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        stop_on="effective_steps",
        sync_optimizer_state="local",
        delta_reply_ring_size=8,
        async_sync=async_sync_mode,
        heartbeat_interval=0.2,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None
        coord = master.coordinator
        target_uri = coord.quic_uri if transport_mode == "quic" else coord.uri
        assert target_uri is not None

        worker_out: list[dict[str, Any]] = []
        worker_err: list[BaseException] = []

        def _run_w() -> None:
            try:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / f"worker-delta-{transport_mode}-{async_sync_mode}",
                    federated_config={
                        "role": "worker",
                        "master": target_uri,
                        "token": "delta-tok",
                        "transport": transport_mode,
                        "tls": "auto" if transport_mode == "quic" else "off",
                        "quic_fallback": False,
                        "sync_every_steps": 2,
                        "sync_optimizer_state": "local",
                        "async_sync": async_sync_mode,
                        "heartbeat_interval": 0.2,
                        "connect_timeout": 5.0,
                        "sync_timeout": 15.0,
                    },
                    stop_after_steps=8,
                    quiet=True,
                )
                worker_out.append(runner.run())
            except BaseException as exc:
                worker_err.append(exc)

        t_w = threading.Thread(target=_run_w, daemon=True)
        t_w.start()

        deadline = time.monotonic() + 20.0
        while not master.training_complete and time.monotonic() < deadline:
            master.update()
            if worker_err:
                raise worker_err[0]
            if not t_w.is_alive() and master._syncs_applied >= 2:
                break
            time.sleep(0.01)

        t_w.join(timeout=10.0)
        assert not worker_err
        assert len(worker_out) == 1
        assert worker_out[0]["sync_count"] >= 2
        assert worker_out[0]["async_sync_enabled"] is async_sync_mode
        assert worker_out[0]["transport_proto"] == transport_mode

        st = coord.status_snapshot()
        assert st["delta_replies_sent"] >= 1
        assert st["bytes_saved_delta"] > 0
    finally:
        master.shutdown()


def test_delta_reply_exact_parity_mismatch_guard_and_fallbacks(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=4, num_particles=128, z_dim=16, seed=37)
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="delta-check",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        sync_optimizer_state="local",
        delta_reply_ring_size=2,
        wire_compression="none",
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=tmp_path / "master-delta-exact")
    try:
        master.start()
        assert master.coordinator is not None
        coord = master.coordinator
        spec = master.island.state_spec

        with FederatedClient(coord.uri, token="delta-check", sync_timeout=10.0) as client:
            reg = client.register(
                master._info["config_sha256"],
                master._info["frozen_sha256"],
                model_contract_sha256=master._info["model_contract_sha256"],
                data_contract_sha256=master._info["data_contract_sha256"],
            )
            # REGISTER is ALWAYS full snapshot with optimizers
            assert reg.state_payload is not None
            assert reg.state_payload.get("optimizers") is not None
            base_state = TrainableState.from_wire_dict(reg.state_payload)

            # Submit a sparse delta touching only 4 particle rows -> Master sends a compact delta reply!
            cur = base_state.clone()
            for k in spec.prior_particle_keys:
                cur.params[k] = cur.params[k].clone()
                cur.params[k][:4] += 0.01
            delta_wire = compute_delta(cur, base_state, spec).to_wire_dict()

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    client.sync,
                    reg.worker_id,
                    base_version=0,
                    local_steps=2,
                    payload_kind="delta",
                    payload=delta_wire,
                    sync_id="delta-exact-1",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                    round_metrics={"nan_steps": 0, "gp_mean": 1.0},
                )
                dl = time.monotonic() + 3.0
                while coord.queue_depth < 1 and time.monotonic() < dl:
                    time.sleep(0.01)
                master._drain_and_merge(master._current_step())
                resp1 = fut.result(timeout=5.0)

            assert resp1.merge_status == "merged"
            assert resp1.state_kind == "delta"
            assert resp1.delta_base_version == 0
            assert coord.status_snapshot()["delta_replies_sent"] == 1
            assert coord.status_snapshot()["bytes_saved_delta"] > 0

            # Exact state parity vs Master's full snapshot!
            reconstructed = _decode_reply_state(
                resp1.state_payload,
                base_state,
                spec,
                expected_base_version=0,
                reply_state_kind=resp1.state_kind,
                reply_delta_base_version=resp1.delta_base_version,
            )
            assert reconstructed is not None
            master_full = master._extract_master_snapshot(for_join=False)
            for k in spec.canonical_trainable_param_keys:
                assert torch.allclose(reconstructed.params[k], master_full.params[k], atol=1e-6)

            # Mismatch guard: wrong expected_base_version MUST raise TransportError!
            with pytest.raises(TransportError, match="base version mismatch"):
                _decode_reply_state(
                    resp1.state_payload,
                    base_state,
                    spec,
                    expected_base_version=99,
                    reply_state_kind=resp1.state_kind,
                    reply_delta_base_version=resp1.delta_base_version,
                )

            # Rejected sync (nan_steps=1) MUST fall back to full snapshot (never delta!)
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_rej = pool.submit(
                    client.sync,
                    reg.worker_id,
                    base_version=1,
                    local_steps=2,
                    payload_kind="delta",
                    payload=delta_wire,
                    sync_id="delta-rej-1",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                    round_metrics={"nan_steps": 1, "gp_mean": 1.0},
                )
                dl = time.monotonic() + 3.0
                while coord.queue_depth < 1 and time.monotonic() < dl:
                    time.sleep(0.01)
                master._drain_and_merge(master._current_step())
                resp_rej = fut_rej.result(timeout=5.0)
            assert resp_rej.merge_status.startswith("rejected:nan_steps")
            assert resp_rej.state_kind == "full"
            assert resp_rej.delta_base_version is None

            # Advance 2 more versions so base_version=0 is evicted from ring (size=2) ->
            # stale sync with base_version=0 transparently falls back to full snapshot!
            for i in range(2, 4):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut_adv = pool.submit(
                        client.sync,
                        reg.worker_id,
                        base_version=master._master_version,
                        local_steps=2,
                        payload_kind="delta",
                        payload=delta_wire,
                        sync_id=f"delta-adv-{i}",
                        session_id=reg.session_id,
                        coordinator_epoch=reg.coordinator_epoch,
                        round_metrics={"nan_steps": 0, "gp_mean": 1.0},
                    )
                    dl = time.monotonic() + 3.0
                    while coord.queue_depth < 1 and time.monotonic() < dl:
                        time.sleep(0.01)
                    master._drain_and_merge(master._current_step())
                    r_adv = fut_adv.result(timeout=5.0)
                    assert r_adv.merge_status == "merged"

            assert 0 not in master._version_ring
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_miss = pool.submit(
                    client.sync,
                    reg.worker_id,
                    base_version=0,
                    local_steps=2,
                    payload_kind="delta",
                    payload=delta_wire,
                    sync_id="delta-ring-miss",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                    round_metrics={"nan_steps": 0, "gp_mean": 1.0},
                )
                dl = time.monotonic() + 3.0
                while coord.queue_depth < 1 and time.monotonic() < dl:
                    time.sleep(0.01)
                master._drain_and_merge(master._current_step())
                resp_miss = fut_miss.result(timeout=5.0)
            assert resp_miss.merge_status == "merged"
            assert resp_miss.state_kind == "full"
            assert resp_miss.delta_base_version is None
            assert coord.status_snapshot()["full_replies_sent"] >= 1
    finally:
        master.shutdown()


# ==============================================================================
# 9. Keep-Alive TCP/TLS Socket Pooling, Stale Retry & Zero ResourceWarnings
# ==============================================================================


@pytest.mark.parametrize("tls_mode", ["off", "auto"])
def test_tcp_keepalive_pooling_reuse_stale_recovery_and_no_resource_warnings(tls_mode: str) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)

        with FederatedCoordinatorServer(
            "127.0.0.1",
            0,
            config_sha256="cfg-pool",
            frozen_sha256="frz-pool",
            initial_phase="active",
            tls=tls_mode,
        ) as server:
            uri = server.pinned_uri if tls_mode == "auto" else server.uri
            client = FederatedClient(uri, connect_timeout=5.0, sync_timeout=10.0)
            reg = client.register("cfg-pool", "frz-pool")

            # Multiple control RPCs reuse the pooled "control" socket!
            for _ in range(5):
                assert client.status()["status"] == "ok"
                assert client.heartbeat(
                    reg.worker_id,
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                )["status"] == "ok"

            assert client._tcp_transport.reused_count >= 8
            fresh_before = client._tcp_transport.fresh_count

            # Force server to close all idle connections; client MUST transparently reconnect!
            assert server._tcp_server is not None
            server._tcp_server.close_active_connections()
            with server._tcp_server._active_lock:
                server._tcp_server._closing = False
            time.sleep(0.05)

            assert client.status()["status"] == "ok"
            assert client._tcp_transport.fresh_count > fresh_before

            # Separate control and bulk slots: HEARTBEAT runs immediately while bulk SYNC is pending!
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut_sync = pool.submit(
                    client.sync,
                    reg.worker_id,
                    base_version=0,
                    local_steps=2,
                    payload_kind="delta",
                    payload={"x": torch.zeros(4)},
                    sync_id="pool-conc-1",
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                )
                dl = time.monotonic() + 3.0
                while server.queue_depth < 1 and time.monotonic() < dl:
                    time.sleep(0.01)

                t0 = time.monotonic()
                hb = client.heartbeat(
                    reg.worker_id,
                    session_id=reg.session_id,
                    coordinator_epoch=reg.coordinator_epoch,
                )
                assert hb["status"] == "ok"
                assert (time.monotonic() - t0) < 1.0

                pending = server.drain_pending()[0]
                server.complete_sync(
                    pending,
                    merge_status="merged",
                    master_version=1,
                    master_step=2,
                    effective_steps=2,
                    reply_state_payload=None,
                )
                assert fut_sync.result(timeout=5.0).merge_status == "merged"

            # Explicit close + implicit GC (__del__) must emit ZERO ResourceWarnings
            client.close()

            client2 = FederatedClient(uri, connect_timeout=5.0, sync_timeout=10.0)
            assert client2.status()["status"] == "ok"
            del client2
            gc.collect()

        res_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        assert res_warnings == [], f"Unexpected ResourceWarnings: {[str(w.message) for w in res_warnings]}"


# ==============================================================================
# 10. LocalFederatedLauncher End-to-End with QUIC + Async-Sync + Compression + Delta
# ==============================================================================


def test_local_federated_launcher_quic_async_compression_delta(tmp_path: Path) -> None:
    pytest.importorskip("aioquic")

    cfg = _make_fast_mlp_config(steps=16, batch_size=4, num_particles=256, z_dim=8, seed=41)
    run_dir = tmp_path / "local-quic-run"
    fed_cfg = FederatedConfig(
        role="local",
        bind="127.0.0.1:0",
        islands=("cpu", "cpu"),
        transport="quic",
        tls="auto",
        quic_streams=4,
        quic_fallback=False,
        wire_compression="auto",
        async_sync=True,
        delta_reply_ring_size=16,
        sync_optimizer_state="local",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        stop_on="effective_steps",
        heartbeat_interval=0.25,
        worker_lease_seconds=15.0,
        connect_timeout=15.0,
        sync_timeout=20.0,
    )
    launcher = LocalFederatedLauncher(
        cfg,
        run_dir,
        steps=16,
        federated_config=fed_cfg,
        checkpoint_every=100,
        preview_every=0,
    )
    result = launcher.run()

    local_info = result["local_federated"]
    assert local_info["master_returncode"] == 0
    assert local_info["worker_returncodes"] == [0]
    assert str(local_info["uri"]).startswith("quic://")

    receipts = local_info["worker_receipts"]
    assert len(receipts) == 1
    assert receipts[0]["transport_proto"] == "quic"
    assert receipts[0]["async_sync_enabled"] is True
    assert receipts[0]["sync_count"] >= 1

    fed_doc = json.loads((run_dir / "federated.json").read_text(encoding="utf-8"))
    assert fed_doc["transport"] == "quic"
    assert fed_doc["wire_compression"] == "auto"
    assert str(fed_doc["quic_uri"]).startswith("quic://")
    assert fed_doc["summary"]["merged_worker_steps"] > 0
    assert fed_doc["summary"]["syncs"] >= 1
    assert any(w.get("transport_proto") == "quic" for w in fed_doc["workers"])
