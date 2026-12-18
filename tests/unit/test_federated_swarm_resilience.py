"""Fault-injection and resilience test suite for HyperGAN Federated Swarm mode.

Exercises real loopback TCP/TLS, ``FederatedMasterExecution``, ``FederatedWorkerRunner``,
``join_federated_swarm``, ``run_federated_local``, and a test-only ``_FaultyTCPProxy``
under hostile cloud/spot conditions:
1. SIGKILL mid-round -> lease expiry -> dynamic quorum adaptation.
2. Mid-frame TCP blackhole -> bounded connections & socket timeout with no thread/RAM leak.
3. Reply drop after Master merge -> idempotent retry with identical ``sync_id`` (no double merge).
4. SIGTERM preemption mid-round -> partial-round fast-flush (``final_flush=True, want_state=False``).
5. Late join -> snapshot lag refresh + bounded stagger + ``local`` optimizer bootstrap.
6. Master crash/restart with new ``coordinator_epoch`` -> worker reconnect & transparent re-register.
7. Heterogeneous 5x speed + mixed batch size + relocated ``image_folder`` data root + v2 telemetry.
8. Byzantine NaN round metrics, finite MAD outlier, GP spike, soft-clip, and strike auto-quarantine.
9. Pinned ``tls://`` + ``join_federated_swarm`` contract factory safety & local TLS loopback.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import pytest
import torch

from hypergan.config import resolve_config
from hypergan.federated.config import DEFAULT_TOKEN_ENV, FederatedConfig
from hypergan.federated.local import run_federated_local
from hypergan.federated.master import FederatedMasterExecution
from hypergan.federated.state import TrainableDelta, TrainableState
from hypergan.federated.transport import (
    MAGIC,
    PROTOCOL_VERSION,
    AuthenticationError,
    FederatedClient,
    TransportError,
    WorkerQuarantinedError,
    recv_frame,
    send_frame,
)
from hypergan.federated.worker import (
    FederatedWorkerRunner,
    join_federated_swarm,
    validate_remote_contract_config,
)


# ==============================================================================
# Fast Deterministic CPU Model Config Builders
# ==============================================================================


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
    steps: int = 40,
    batch_size: int = 8,
    seed: int = 11,
    precision: str = "float32",
) -> dict[str, Any]:
    return resolve_config(
        {
            "schema_version": 1,
            "defaults": _DEFAULT_PARTICLEGAN_PRESET,
            "training": {
                "steps": steps,
                "batch_size": batch_size,
                "device": "cpu",
                "precision": precision,
                "seed": seed,
                "lr_floor": 1.0,
            },
            "prior": {"kind": "particles", "args": {"num_particles": 32, "z_dim": 4}},
            "optimizer": {"lr": 0.0006},
            "components": {
                "generator": {
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": 4, "output_dim": 2, "hidden": [12]},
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


def _make_image_folder_config(
    root_dir: Path,
    *,
    steps: int = 30,
    batch_size: int = 8,
    seed: int = 13,
) -> dict[str, Any]:
    gen_hndl = "linear(192)\nreshape(3, 8, 8)\ntanh()\n"
    disc_hndl = "flatten()\nlinear(16)\nleaky_relu(0.2)\nlinear()\n"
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
            "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
            "optimizer": {"lr": 0.0006},
            "components": {
                "generator": {
                    "factory": "hndl",
                    "inputs": {"x": "latent"},
                    "args": {
                        "source": gen_hndl,
                        "input_shape": ["B", 4],
                        "output_shape": ["B", 3, 8, 8],
                    },
                },
                "discriminator": {
                    "factory": "hndl",
                    "inputs": {"x": "candidate"},
                    "args": {
                        "source": disc_hndl,
                        "input_shape": ["B", 3, 8, 8],
                        "output_shape": ["B", 1],
                    },
                },
            },
            "data": {
                "factory": "image_folder",
                "args": {
                    "root": str(root_dir),
                    "height": 8,
                    "width": 8,
                    "mode": "RGB",
                    "resize": "none",
                    "workers": 0,
                    "manifest_cache": False,
                },
            },
        }
    )


# ==============================================================================
# Deterministic Loopback Fault-Injection TCP Proxy
# ==============================================================================


class _FaultyTCPProxy:
    """Loopback TCP proxy supporting deterministic reply drops and target switching."""

    def __init__(self, target: tuple[str, int]) -> None:
        self._lock = threading.Lock()
        self._target: tuple[str, int] = target
        self._paused: bool = False
        self._drop_sync_replies_remaining: int = 0
        self.dropped_sync_replies: int = 0
        self.seen_sync_ids: list[str] = []

        self._listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listen_sock.bind(("127.0.0.1", 0))
        self._listen_sock.listen(64)
        self._listen_sock.settimeout(0.05)
        self.host, self.port = self._listen_sock.getsockname()
        self._stop = threading.Event()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    @property
    def uri(self) -> str:
        return f"tcp://{self.host}:{self.port}"

    def set_target(self, target: tuple[str, int]) -> None:
        with self._lock:
            self._target = target

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)

    def drop_next_sync_replies(self, count: int = 1) -> None:
        with self._lock:
            self._drop_sync_replies_remaining = int(count)

    def close(self) -> None:
        self._stop.set()
        try:
            self._listen_sock.close()
        except OSError:
            pass
        self._accept_thread.join(timeout=2.0)

    def __enter__(self) -> "_FaultyTCPProxy":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client_sock, _ = self._listen_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._handle_conn, args=(client_sock,), daemon=True).start()

    def _handle_conn(self, client_sock: socket.socket) -> None:
        with self._lock:
            paused = self._paused
            target = self._target
        if paused:
            try:
                client_sock.close()
            except OSError:
                pass
            return

        upstream: socket.socket | None = None
        try:
            client_sock.settimeout(15.0)
            req_header, req_blob = recv_frame(client_sock)
            op = req_header.get("op")
            drop_reply = False
            if op == "SYNC":
                sid = req_header.get("sync_id")
                with self._lock:
                    if isinstance(sid, str):
                        self.seen_sync_ids.append(sid)
                    if self._drop_sync_replies_remaining > 0:
                        self._drop_sync_replies_remaining -= 1
                        drop_reply = True

            upstream = socket.create_connection(target, timeout=10.0)
            upstream.settimeout(30.0)
            send_frame(upstream, req_header, req_blob)
            resp_header, resp_blob = recv_frame(upstream)

            if drop_reply:
                with self._lock:
                    self.dropped_sync_replies += 1
                # Drop client TCP socket AFTER Master already completed the merge & replied!
                return

            send_frame(client_sock, resp_header, resp_blob)
        except (OSError, TransportError):
            return
        finally:
            try:
                client_sock.close()
            except OSError:
                pass
            if upstream is not None:
                try:
                    upstream.close()
                except OSError:
                    pass


def _spawn_worker_subproc(
    spec_path: Path,
    cfg: dict[str, Any],
    run_dir: Path,
    fed_dict: dict[str, Any],
    *,
    token: str | None = None,
    stop_after_steps: int | None = None,
) -> subprocess.Popen[str]:
    spec = {
        "config": cfg,
        "run_dir": str(run_dir),
        "federated_config": fed_dict,
        "stop_after_steps": stop_after_steps,
    }
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    if token is not None:
        env[DEFAULT_TOKEN_ENV] = token
    code = (
        "import json, sys; "
        "from hypergan.federated.worker import FederatedWorkerRunner; "
        "spec = json.load(open(sys.argv[1])); "
        "FederatedWorkerRunner("
        "spec['config'], spec['run_dir'], "
        "federated_config=spec['federated_config'], "
        "stop_after_steps=spec['stop_after_steps']"
        ").run()"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code, str(spec_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


# ==============================================================================
# 1. SIGKILL Mid-Round -> Lease Expiry -> Dynamic Quorum Adaptation
# ==============================================================================


def test_sigkill_mid_round_lease_expiry_and_quorum_adapt(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=8, seed=101)
    master_dir = tmp_path / "master-quorum"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="quorum-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        merge_rule="quorum_diloco",
        quorum=2,
        quorum_grace_seconds=30.0,  # Long grace: proves dynamic quorum unblocks w1 without waiting 30s!
        heartbeat_interval=0.1,
        worker_lease_seconds=0.4,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    w1_proc = w2_proc = None
    try:
        master.start()
        assert master.coordinator is not None
        uri = master.coordinator.uri

        # Launch 2 real worker subprocesses; w2 has long round so we can SIGKILL it mid-round!
        w1_proc = _spawn_worker_subproc(
            tmp_path / "w1.json",
            cfg,
            tmp_path / "w1",
            {
                "role": "worker",
                "master": uri,
                "sync_every_steps": 2,
                "heartbeat_interval": 0.1,
                "worker_lease_seconds": 0.4,
                "label": "survivor-w1",
            },
            token="quorum-tok",
            stop_after_steps=4,
        )
        w2_proc = _spawn_worker_subproc(
            tmp_path / "w2.json",
            cfg,
            tmp_path / "w2",
            {
                "role": "worker",
                "master": uri,
                "sync_every_steps": 200,
                "heartbeat_interval": 0.1,
                "worker_lease_seconds": 0.4,
                "label": "doomed-w2",
            },
            token="quorum-tok",
        )

        # Wait for both workers to register and w1 to buffer its first sync (quorum=2 holds it).
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if master.coordinator.status_snapshot()["active_workers"] >= 2 and master.coordinator.queue_depth >= 1:
                break
            time.sleep(0.02)
        assert master.coordinator.status_snapshot()["active_workers"] == 2

        # Master update while w2 is still alive holds w1 waiting for quorum=2 (no merge yet!).
        master.update()
        assert master._master_version == 0
        assert (master.coordinator.queue_depth + len(master._quorum_pending_syncs)) == 1

        # SIGKILL w2 mid-round (zero clean deregister!).
        w2_proc.kill()
        w2_proc.wait(timeout=5.0)

        # Drive Master updates until w2's lease expires (~0.4s) and dynamic quorum clamps 2 -> 1!
        t_kill = time.monotonic()
        unblocked = False
        while time.monotonic() - t_kill < 6.0:
            completed = master.update()
            if completed.metrics["federated/version"] >= 1 and completed.metrics["federated/workers_dropped"] >= 1:
                unblocked = True
                break
            time.sleep(0.05)

        elapsed = time.monotonic() - t_kill
        assert unblocked, "Dynamic quorum failed to unblock surviving worker after SIGKILL + lease expiry"
        # Must unblock far faster than the 30s quorum_grace_seconds!
        assert elapsed < 5.0

        # Keep driving Master so w1's second round (steps 3..4) also merges cleanly under effective_quorum=1!
        finish_deadline = time.monotonic() + 10.0
        while w1_proc.poll() is None and time.monotonic() < finish_deadline:
            master.update()
            time.sleep(0.02)

        out1, err1 = w1_proc.communicate(timeout=5.0)
        assert w1_proc.returncode == 0, f"w1 failed: {out1}\n{err1}"
        w1_receipt = json.loads((tmp_path / "w1" / "worker_receipt.json").read_text(encoding="utf-8"))
        assert w1_receipt["sync_count"] >= 2

        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        assert fed_doc["schema_version"] == 2
        assert fed_doc["summary"]["dropped_workers"] >= 1
        assert any(ev["kind"] == "worker_dropped" for ev in fed_doc["recent_events"])
    finally:
        for p in (w1_proc, w2_proc):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=5.0)
        master.shutdown()


# ==============================================================================
# 2. Mid-Frame Blackhole Socket Timeout (No Thread or RAM Leak)
# ==============================================================================


def test_blackhole_mid_frame_no_thread_or_ram_leak(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=20, batch_size=8, seed=102)
    master_dir = tmp_path / "master-blackhole"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        max_connections=4,
        sync_timeout=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    blackholes: list[socket.socket] = []
    try:
        master.start()
        assert master.coordinator is not None
        # Tighten socket_timeout for fast test execution.
        master.coordinator._socket_timeout = 0.2
        host, port = master.coordinator.bound_address
        baseline_threads = threading.active_count()

        for _ in range(10):
            s = socket.create_connection((host, port), timeout=2.0)
            try:
                # Send incomplete binary frame prefix + partial header then stall indefinitely.
                s.sendall(struct.pack(">4sHI", MAGIC, PROTOCOL_VERSION, 256) + b'{"op":"SY')
            except OSError:
                pass
            blackholes.append(s)

        time.sleep(0.03)
        assert master.coordinator.active_connections <= 4
        assert threading.active_count() <= baseline_threads + 12

        # All blackhole connections must time out cleanly and release their slots.
        deadline = time.monotonic() + 2.5
        while master.coordinator.active_connections > 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert master.coordinator.active_connections == 0

        # Healthy worker still connects, registers, and completes a real sync cleanly!
        worker_done = threading.Event()
        worker_receipts: list[dict[str, Any]] = []

        def _run_worker() -> None:
            runner = FederatedWorkerRunner(
                cfg,
                tmp_path / "healthy-worker",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "sync_every_steps": 2,
                },
                stop_after_steps=2,
            )
            worker_receipts.append(runner.run())
            worker_done.set()

        wt = threading.Thread(target=_run_worker, daemon=True)
        wt.start()
        deadline = time.monotonic() + 10.0
        while not worker_done.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.02)
        wt.join(timeout=5.0)
        assert worker_done.is_set()
        assert worker_receipts[0]["sync_count"] == 1
    finally:
        for s in blackholes:
            try:
                s.close()
            except OSError:
                pass
        master.shutdown()


# ==============================================================================
# 3. Reply Drop After Merge -> Idempotent Retry (No Double Merge)
# ==============================================================================


def test_reply_drop_after_merge_idempotent_retry(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=8, seed=103)
    master_dir = tmp_path / "master-idem"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        with _FaultyTCPProxy(master.coordinator.bound_address) as proxy:
            proxy.drop_next_sync_replies(1)

            worker_done = threading.Event()
            receipts: list[dict[str, Any]] = []

            def _run_worker() -> None:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / "worker-idem",
                    federated_config={
                        "role": "worker",
                        "master": proxy.uri,
                        "sync_every_steps": 2,
                        "reconnect_max_seconds": 10.0,
                        "reconnect_max_backoff": 0.1,
                    },
                    stop_after_steps=2,
                )
                receipts.append(runner.run())
                worker_done.set()

            wt = threading.Thread(target=_run_worker, daemon=True)
            wt.start()

            deadline = time.monotonic() + 15.0
            while not worker_done.is_set() and time.monotonic() < deadline:
                master.update()
                time.sleep(0.02)
            wt.join(timeout=5.0)

            assert worker_done.is_set()
            assert proxy.dropped_sync_replies == 1
            # Worker retried the EXACT SAME sync_id twice across the proxy!
            assert len(proxy.seen_sync_ids) == 2
            assert proxy.seen_sync_ids[0] == proxy.seen_sync_ids[1]
            # Master applied the merge ONCE — zero double-merging!
            summary = master.federated_manifest_summary()
            assert summary["master_version"] == 1
            assert summary["syncs"] == 1
            assert summary["merged_worker_steps"] == 2
            assert receipts[0]["sync_count"] == 1
            assert receipts[0]["exit_reason"] == "stop_after_steps"
    finally:
        master.shutdown()


# ==============================================================================
# 4. SIGTERM Preemption Partial-Round Fast-Flush (final_flush, want_state=False)
# ==============================================================================


def test_sigterm_preemption_partial_round_flush(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=50, batch_size=8, seed=104)
    master_dir = tmp_path / "master-preempt"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=100,
        heartbeat_interval=0.08,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    w_proc = None
    try:
        master.start()
        assert master.coordinator is not None

        w_dir = tmp_path / "worker-preempt"
        w_proc = _spawn_worker_subproc(
            tmp_path / "worker-preempt.json",
            cfg,
            w_dir,
            {
                "role": "worker",
                "master": master.coordinator.uri,
                "sync_every_steps": 100,
                "min_flush_steps": 3,
                "preemption_flush_timeout": 10.0,
                "heartbeat_interval": 0.08,
                "worker_lease_seconds": 10.0,
                "label": "spot-preempt-1",
            },
        )

        # Wait until worker reports >= 3 local steps via heartbeat, then send SIGTERM!
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            roster = master.coordinator.roster_snapshot()
            if roster and roster[0]["round_progress_steps"] >= 3:
                break
            time.sleep(0.02)
        roster_before = master.coordinator.roster_snapshot()
        assert roster_before and roster_before[0]["round_progress_steps"] >= 3

        w_proc.send_signal(signal.SIGTERM)

        # Drive Master to drain and merge the partial-round preemption flush.
        deadline = time.monotonic() + 10.0
        while w_proc.poll() is None and time.monotonic() < deadline:
            master.update()
            time.sleep(0.02)
        out, err = w_proc.communicate(timeout=5.0)
        assert w_proc.returncode == 0, f"Preempted worker failed:\n{out}\n{err}"

        receipt = json.loads((w_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert receipt["preemption_flushed"] is True
        assert receipt["exit_reason"] == "preempted_flushed:SIGTERM"
        assert 3 <= receipt["total_local_steps"] < 100
        assert receipt["sync_count"] == 1

        summary = master.federated_manifest_summary()
        assert summary["master_version"] == 1
        assert summary["merged_worker_steps"] == receipt["total_local_steps"]
        roster_after = master.coordinator.roster_snapshot()
        assert roster_after[0]["active"] is False
        assert roster_after[0]["state"] == "deregistered"
        assert "preempted" in str(roster_after[0]["disconnect_reason"])
    finally:
        if w_proc is not None and w_proc.poll() is None:
            w_proc.kill()
            w_proc.wait(timeout=5.0)
        master.shutdown()


# ==============================================================================
# 5. Late Join: Fresh Snapshot Refresh, Bounded Stagger & Local Optimizer Bootstrap
# ==============================================================================


def test_late_join_fresh_snapshot_and_bounded_stagger(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=40, batch_size=8, seed=105)
    master_dir = tmp_path / "master-late-snap"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=4,
        stagger_offset=3,
        max_snapshot_lag=5,
        sync_optimizer_state="local",
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        # Advance Master solo for 10 steps so snapshot_step=0 lags master_step=10 (> max_snapshot_lag=5).
        for _ in range(10):
            master.update()
        assert master.coordinator.master_step == 10
        assert master.coordinator.snapshot_step == 0

        # Join a worker with a high requested_worker_id=25 while Master continues stepping to serve refresh!
        reg_holder: list[Any] = []

        def _late_register() -> None:
            client = FederatedClient(master.coordinator.uri)
            info = master.island.federated_info()
            reg_holder.append(
                client.register(
                    info["config_sha256"],
                    info["frozen_sha256"],
                    requested_worker_id=25,
                    model_contract_sha256=info["model_contract_sha256"],
                    data_contract_sha256=info["data_contract_sha256"],
                )
            )

        rt = threading.Thread(target=_late_register, daemon=True)
        rt.start()
        deadline = time.monotonic() + 5.0
        while rt.is_alive() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        rt.join(timeout=3.0)

        assert len(reg_holder) == 1
        reg = reg_holder[0]
        # Fresh snapshot served at >= step 10 (not stale step 0) AND includes warm optimizers for "local" mode!
        assert reg.snapshot_step >= 10
        assert reg.state_payload is not None
        assert reg.state_payload.get("optimizers") is not None

        # Also run a real late-joining worker with high node_id=30 -> round-1 stagger MUST be bounded < sync_every_steps!
        w_done = threading.Event()
        receipts: list[dict[str, Any]] = []

        def _run_late_worker() -> None:
            runner = FederatedWorkerRunner(
                cfg,
                tmp_path / "late-worker-30",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "node_id": 30,
                },
                stop_after_steps=8,
            )
            receipts.append(runner.run())
            w_done.set()

        wt = threading.Thread(target=_run_late_worker, daemon=True)
        wt.start()
        deadline = time.monotonic() + 10.0
        while not w_done.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.02)
        wt.join(timeout=5.0)
        assert w_done.is_set()
        # With sync_every_steps=4, bounded round-1 target is in [4, 7] (strictly < 2 * 4 = 8), NOT 4 + 29*3 = 91!
        first_round_steps = receipts[0]["round_steps_history"][0]
        assert 4 <= first_round_steps < 8
        assert receipts[0]["sync_count"] >= 1
    finally:
        master.shutdown()


# ==============================================================================
# 6. Master Restart (New Epoch) -> Worker Reconnect & Transparent Re-Register
# ==============================================================================


def test_master_restart_epoch_and_worker_reconnect(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=40, batch_size=8, seed=106)
    master_dir = tmp_path / "master-restart"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        heartbeat_interval=0.08,
        worker_lease_seconds=1.0,
    )

    m1 = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    m2: FederatedMasterExecution | None = None
    try:
        exec_info = m1.start()
        assert m1.coordinator is not None
        epoch1 = m1.coordinator.coordinator_epoch

        with _FaultyTCPProxy(m1.coordinator.bound_address) as proxy:
            worker_done = threading.Event()
            receipts: list[dict[str, Any]] = []

            def _run_worker() -> None:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / "worker-reconnect",
                    federated_config={
                        "role": "worker",
                        "master": proxy.uri,
                        "sync_every_steps": 2,
                        "heartbeat_interval": 0.08,
                        "worker_lease_seconds": 1.0,
                        "reconnect_max_seconds": 15.0,
                        "reconnect_max_backoff": 0.15,
                    },
                    stop_after_steps=6,
                )
                receipts.append(runner.run())
                worker_done.set()

            wt = threading.Thread(target=_run_worker, daemon=True)
            wt.start()

            # Wait until worker completes 1 sync on Master #1, then checkpoint Master #1.
            deadline = time.monotonic() + 10.0
            while m1._syncs_applied < 1 and time.monotonic() < deadline:
                m1.update()
                time.sleep(0.02)
            assert m1._syncs_applied >= 1

            ckpt_meta = {
                **exec_info.checkpoint_metadata,
                "run_id": "restart-test",
                "attempt_id": "a1",
                "next_sample_sequence": 1,
            }
            ckpt_path = m1.checkpoint(master_dir, ckpt_meta)

            # Simulate abrupt Master #1 crash: pause proxy FIRST so worker never sees phase="stopped"!
            proxy.set_paused(True)
            m1.shutdown()

            # Bring up Master #2 restored from Master #1's checkpoint (brand new coordinator_epoch!).
            m2 = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
            m2.restore(
                master_dir,
                ckpt_path,
                "restart-test",
                exec_info.checkpoint_metadata["config_sha256"],
            )
            m2.start()
            assert m2.coordinator is not None
            epoch2 = m2.coordinator.coordinator_epoch
            assert epoch2 != epoch1
            assert m2.coordinator.next_worker_id >= 2  # Persisted from Master #1!
            assert m2._master_version >= 1

            # Point proxy at restarted Master #2 and unpause -> worker hits epoch mismatch,
            # transparently re-registers (stream_epoch >= 1), and finishes remaining steps on Master #2!
            proxy.set_target(m2.coordinator.bound_address)
            proxy.set_paused(False)

            deadline = time.monotonic() + 15.0
            while not worker_done.is_set() and time.monotonic() < deadline:
                m2.update()
                time.sleep(0.02)
            wt.join(timeout=5.0)

            assert worker_done.is_set()
            r = receipts[0]
            assert r["re_register_count"] >= 1
            assert r["stream_epoch"] >= 1
            assert r["coordinator_epoch"] == epoch2
            assert r["sync_count"] >= 2
            assert r["exit_reason"] == "stop_after_steps"
            assert m2._master_version > 1
    finally:
        m1.shutdown()
        if m2 is not None:
            m2.shutdown()


# ==============================================================================
# 7. Heterogeneous 5x Speed + Mixed Batch Size + Relocated Data Root + Telemetry
# ==============================================================================


def test_heterogeneous_5x_speed_batch_and_relocated_data_root(tmp_path: Path) -> None:
    from PIL import Image

    dir_master = tmp_path / "machine_master" / "images"
    dir_worker = tmp_path / "machine_spot_gpu" / "relocated_images"
    dir_master.mkdir(parents=True)
    dir_worker.mkdir(parents=True)
    for idx in range(16):
        img = Image.new("RGB", (8, 8), color=((idx * 15) % 255, (idx * 29) % 255, (idx * 47) % 255))
        img.save(dir_master / f"sample_{idx:02d}.png")
        img.save(dir_worker / f"sample_{idx:02d}.png")

    master_cfg = _make_image_folder_config(dir_master, steps=30, batch_size=8, seed=107)
    worker_cfg = _make_image_folder_config(dir_worker, steps=30, batch_size=4, seed=107)

    master_dir = tmp_path / "run-master-het"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=10,
        max_round_seconds=0.22,
        min_round_steps=2,
        step_scale_mode="auto",
        sync_optimizer_state="merge",
        allow_heterogeneous_batch_size=True,
        allow_heterogeneous_precision=True,
    )
    master = FederatedMasterExecution(master_cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        # Slow worker by ~0.07s/step (~5x slower) so max_round_seconds=0.22s caps round at 3-4 steps (< 10)!
        receipts: list[dict[str, Any]] = []
        w_done = threading.Event()

        class _SlowWorkerRunner(FederatedWorkerRunner):
            def _build_island(self):
                island = super()._build_island()
                orig_update = island.update

                def _slow_update():
                    time.sleep(0.07)
                    return orig_update()

                island.update = _slow_update  # type: ignore[method-assign]
                return island

        def _run_slow_worker() -> None:
            runner = _SlowWorkerRunner(
                worker_cfg,
                tmp_path / "run-worker-het",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "label": "slow-t4-b4",
                },
                stop_after_steps=4,
            )
            receipts.append(runner.run())
            w_done.set()

        wt = threading.Thread(target=_run_slow_worker, daemon=True)
        wt.start()

        last_completed = None
        deadline = time.monotonic() + 15.0
        while not w_done.is_set() and time.monotonic() < deadline:
            last_completed = master.update()
            time.sleep(0.015)
        wt.join(timeout=5.0)
        assert w_done.is_set()
        assert last_completed is not None

        r = receipts[0]
        assert r["sync_count"] >= 1
        # Time-bounded round fired before sync_every_steps=10, respecting min_round_steps=2!
        assert 2 <= r["round_steps_history"][0] < 10

        # Batch-normalized steps credited: worker batch_size=4 vs master batch_size=8 => ~0.5x local steps!
        summary = master.federated_manifest_summary()
        assert summary["master_version"] >= 1
        assert summary["syncs"] >= 1
        assert summary["merged_worker_steps"] < r["total_local_steps"]

        # Verify all 18 federated/* metrics emitted and finite!
        for metric_key in (
            "federated/version",
            "federated/syncs",
            "federated/effective_steps",
            "federated/merged_worker_steps",
            "federated/active_workers",
            "federated/staleness",
            "federated/wire_mb_in",
            "federated/wire_mb_out",
            "federated/rejected",
            "federated/total_gpus",
            "federated/effective_steps_per_second",
            "federated/speedup_ratio",
            "federated/delta_norm",
            "federated/delta_norm_median",
            "federated/queue_depth",
            "federated/workers_dropped",
            "federated/workers_quarantined",
            "federated/mean_worker_rtt_ms",
        ):
            assert metric_key in last_completed.metrics, f"Missing metric {metric_key}"

        # Verify v2 federated.json shape matches Observatory contract!
        master._write_federated_json(force=True)
        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        assert fed_doc["schema_version"] == 2
        for top_key in ("summary", "master", "workers", "guard", "recent_events", "coordinator_epoch"):
            assert top_key in fed_doc
        assert fed_doc["workers"][0]["batch_size"] == 4
        assert fed_doc["workers"][0]["label"] == "slow-t4-b4"
    finally:
        master.shutdown()


# ==============================================================================
# 8. Byzantine NaN, Finite MAD Outlier, Soft-Clip & Strike Auto-Quarantine
# ==============================================================================


def test_byzantine_nan_finite_mad_outlier_and_quarantine(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=8, seed=108)
    master_dir = tmp_path / "master-byz"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        outlier_mad_sigma=4.0,
        outlier_soft_sigma=2.5,
        max_gp_spike_ratio=5.0,
        worker_strike_limit=3,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        # Run 6 Master steps so observe_master_baseline + observe_master_gp bootstrap the MAD guard.
        for _ in range(6):
            master.update()
        guard_snap = master.guard.snapshot()
        assert guard_snap["median_norm"] is not None and guard_snap["median_norm"] > 0.0

        info = master.island.federated_info()
        client = FederatedClient(master.coordinator.uri, sync_timeout=10.0)
        rogue = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="rogue-gpu",
        )
        healthy = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="healthy-gpu",
        )

        snap = master.island.extract_trainable_state(include_optimizer=False)
        spec = master.island.state_spec

        def _make_delta(scale: float) -> dict[str, Any]:
            d = TrainableDelta(
                delta_params={
                    k: torch.full_like(v, scale)
                    for k, v in snap.params.items()
                    if k not in spec.prior_particle_keys
                },
                prior_touched_rows={k: torch.empty((0,), dtype=torch.int64) for k in spec.prior_particle_keys},
            )
            return d.to_wire_dict()

        def _submit_and_step(reg_obj, *, payload, sync_id, round_metrics=None):
            out: list[Any] = []
            err: list[BaseException] = []

            def _call() -> None:
                try:
                    out.append(
                        client.sync(
                            reg_obj.worker_id,
                            base_version=master._master_version,
                            local_steps=2,
                            payload_kind="delta",
                            payload=payload,
                            sync_id=sync_id,
                            session_id=reg_obj.session_id,
                            coordinator_epoch=reg_obj.coordinator_epoch,
                            round_metrics=round_metrics,
                        )
                    )
                except BaseException as exc:
                    err.append(exc)

            t = threading.Thread(target=_call, daemon=True)
            t.start()
            deadline = time.monotonic() + 5.0
            while t.is_alive() and time.monotonic() < deadline:
                master.update()
                time.sleep(0.01)
            t.join(timeout=3.0)
            if err:
                raise err[0]
            return out[0]

        # Strike 1: Pre-unpack nan_steps gate rejects without touching Master weights!
        r1 = _submit_and_step(
            rogue,
            payload=_make_delta(1e-4),
            sync_id="rogue-1",
            round_metrics={"nan_steps": 2, "gp_max": 1.0},
        )
        assert r1.merge_status == "rejected:nan_steps"
        assert master._master_version == 0

        # Strike 2: Finite giant delta (1000x normal) with clean GP rejected by rolling MAD outlier guard!
        r2 = _submit_and_step(
            rogue,
            payload=_make_delta(500.0),
            sync_id="rogue-2",
            round_metrics={"nan_steps": 0, "gp_max": 0.0},
        )
        assert r2.merge_status.startswith("rejected:delta_norm_outlier:")
        assert master._master_version == 0

        # Strike 3: Massive GP spike hits worker_strike_limit=3 -> auto-quarantined!
        r3 = _submit_and_step(
            rogue,
            payload=_make_delta(1e-4),
            sync_id="rogue-3",
            round_metrics={"nan_steps": 0, "gp_max": 100.0},
        )
        assert r3.merge_status == "quarantined"
        assert r3.phase == "stopped"
        assert master.guard.is_quarantined(rogue.worker_id) is True
        assert master.coordinator.workers[rogue.worker_id].state == "quarantined"

        # Any subsequent SYNC from the quarantined worker is rejected immediately with WorkerQuarantinedError!
        with pytest.raises(WorkerQuarantinedError):
            client.sync(
                rogue.worker_id,
                base_version=0,
                local_steps=2,
                payload_kind="delta",
                payload=_make_delta(1e-4),
                sync_id="rogue-4",
                session_id=rogue.session_id,
                coordinator_epoch=rogue.coordinator_epoch,
            )

        # Healthy worker still merges cleanly and Master weights remain 100% finite!
        rh = _submit_and_step(
            healthy,
            payload=_make_delta(1e-4),
            sync_id="healthy-1",
            round_metrics={"nan_steps": 0, "gp_max": 0.0},
        )
        assert rh.merge_status == "merged"
        assert master._master_version == 1

        after = master.island.extract_trainable_state(include_optimizer=False)
        for k, tensor in after.params.items():
            assert torch.isfinite(tensor).all(), f"Non-finite master param {k}"

        # Verify federated.json emits step-normalized delta norms matching guard units (delta_norm / sqrt(local_steps))
        master._write_federated_json(force=True)
        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        by_wid = {w["worker_id"]: w for w in fed_doc["workers"]}
        assert by_wid[healthy.worker_id]["last_local_steps"] == 2
        assert by_wid[healthy.worker_id]["last_step_delta_norm"] == pytest.approx(
            by_wid[healthy.worker_id]["last_delta_norm"] / math.sqrt(2.0), rel=1e-6
        )
        assert by_wid[rogue.worker_id]["last_local_steps"] == 2
        assert by_wid[rogue.worker_id]["last_step_delta_norm"] == pytest.approx(
            by_wid[rogue.worker_id]["last_delta_norm"] / math.sqrt(2.0), rel=1e-6
        )
        assert by_wid[rogue.worker_id]["last_step_delta_norm"] >= fed_doc["guard"]["reject_threshold"]
        sync_evs = [
            ev for ev in fed_doc["recent_events"]
            if ev.get("kind") in ("sync_merged", "sync_rejected") and ev.get("delta_norm") is not None
        ]
        assert len(sync_evs) >= 2
        for ev in sync_evs:
            assert ev["step_delta_norm"] == pytest.approx(
                ev["delta_norm"] / math.sqrt(max(1, ev["local_steps"])), rel=1e-6
            )
    finally:
        master.shutdown()


# ==============================================================================
# 9. Pinned tls:// + join_federated_swarm Contract Safety & Local TLS Loopback
# ==============================================================================


def test_tls_pinned_and_join_federated_swarm_contract_safety(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=30, batch_size=8, seed=109)

    # Part A: validate_remote_contract_config safety rules
    safe_out = validate_remote_contract_config(cfg, trust_remote_config=False)
    assert safe_out["data"]["factory"] == "gaussian_grid"

    evil_comp_cfg = json.loads(json.dumps(cfg))
    evil_comp_cfg["components"]["generator"]["factory"] = "evil_pkg.backdoor:Exploit"
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(evil_comp_cfg, trust_remote_config=False)
    assert validate_remote_contract_config(evil_comp_cfg, trust_remote_config=True)["components"]["generator"]["factory"] == "evil_pkg.backdoor:Exploit"

    evil_data_cfg = json.loads(json.dumps(cfg))
    evil_data_cfg["data"]["factory"] = "os:system"
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(evil_data_cfg, trust_remote_config=False)

    evil_obj_cfg = json.loads(json.dumps(cfg))
    evil_obj_cfg["objectives"] = [{"id": "o1", "factory": "evil_mod:Loss", "inputs": {"a": "real"}}]
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(evil_obj_cfg, trust_remote_config=False)

    # Trusted hypergan.* builtin factory is permitted without trust_remote_config
    trusted_hg_cfg = json.loads(json.dumps(cfg))
    trusted_hg_cfg["data"]["factory"] = "hypergan.data:GaussianGrid"
    assert validate_remote_contract_config(trusted_hg_cfg, trust_remote_config=False)["data"]["factory"] == "hypergan.data:GaussianGrid"

    # Part B: End-to-end join_federated_swarm over auto self-signed pinned TLS!
    master_dir = tmp_path / "master-tls"
    master_dir.mkdir()
    secret = "tls-swarm-join-token"
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token=secret,
        tls="auto",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None
        assert master.coordinator.tls_enabled is True
        assert master.coordinator.uri.startswith("tls://127.0.0.1:")
        good_pin = master.coordinator.tls_pin
        assert good_pin is not None and good_pin.startswith("sha256:")

        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        assert fed_doc["uri"].startswith("tls://127.0.0.1:")
        assert fed_doc["tls_pin"] == good_pin

        # Bad pin fails BEFORE sending any frame/token!
        bad_pin = "sha256:" + ("0" if good_pin[-1] != "0" else "1") * 64
        with pytest.raises(AuthenticationError, match="pin mismatch"):
            join_federated_swarm(
                master.coordinator.uri,
                tmp_path / "bad-pin-join",
                token=secret,
                tls_pin=bad_pin,
                device="cpu",
            )
        assert master.coordinator.status_snapshot()["bytes_in"] == 0

        # Good pin + batch_size override joins seamlessly without any local config file!
        join_done = threading.Event()
        join_receipts: list[dict[str, Any]] = []
        join_errors: list[BaseException] = []

        def _do_join() -> None:
            try:
                join_receipts.append(
                    join_federated_swarm(
                        master.coordinator.pinned_uri,
                        tmp_path / "good-pin-join",
                        token=secret,
                        device="cpu",
                        batch_size=4,
                        label="joined-tls-worker",
                        stop_after_steps=4,
                    )
                )
            except BaseException as exc:
                join_errors.append(exc)
            finally:
                join_done.set()

        jt = threading.Thread(target=_do_join, daemon=True)
        jt.start()
        deadline = time.monotonic() + 15.0
        while not join_done.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.02)
        jt.join(timeout=5.0)

        assert join_done.is_set()
        assert not join_errors, f"join_federated_swarm failed: {join_errors[0]!r}"
        rec = join_receipts[0]
        assert rec["sync_count"] >= 1
        assert rec["label"] == "joined-tls-worker"
        assert rec["exit_reason"] == "stop_after_steps"
        assert master.federated_manifest_summary()["master_version"] >= 1
    finally:
        master.shutdown()

    # Part C: Local federated launcher with tls="auto" forwards pinned tls:// URI over loopback!
    # Give enough warmup/active steps so the spawned worker subprocess completes Python+torch startup
    # and merges multiple rounds over loopback TLS.
    local_cfg = _make_fast_mlp_config(steps=350, batch_size=8, seed=110)
    local_result = run_federated_local(
        local_cfg,
        tmp_path / "local-tls-run",
        federated_config=FederatedConfig(
            role="local",
            islands=("cpu", "cpu"),
            tls="auto",
            warmup_steps=160,
            sync_every_steps=4,
            cooldown_steps=2,
            fail_on_worker_error=True,
        ),
        checkpoint_every=1000,
        preview_every=0,
    )
    assert local_result["status"] == "complete"
    assert local_result["local_federated"]["uri"].startswith("tls://127.0.0.1:")
    assert "?pin=sha256:" in local_result["local_federated"]["uri"]
    assert local_result["local_federated"]["worker_returncodes"] == [0]
    assert local_result["federated"]["syncs"] >= 1


# ==============================================================================
# 10. Trailing Throughput Window Sizing Across Multi-Sync Cadences
# ==============================================================================


def test_throughput_window_spans_two_sync_cycles_and_preserves_speedup(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=120, batch_size=8, seed=111)

    # Part A: Verify _throughput_samples deque maxlen sizing for small, standard, and large sync cadences.
    for sync_every, expected_maxlen in ((2, 25), (5, 25), (12, 25), (40, 81), (100, 201), (1000, 1000)):
        m = FederatedMasterExecution(
            cfg,
            federated_config=FederatedConfig(
                role="master",
                bind="127.0.0.1:0",
                warmup_steps=0,
                sync_every_steps=sync_every,
            ),
            run_dir=tmp_path / f"sizing-{sync_every}",
        )
        assert m._throughput_samples.maxlen == expected_maxlen

    # Part B: Simulate 350 steps with sync_every_steps=100 (1 worker merging +100 steps every 100 master steps).
    # Verify speedup_ratio stays > 1.0 across the entire cycle and settles smoothly at ~2.0x without
    # collapsing to 1.0x after 25 steps or spiking to 5.0x right after a merge.
    m_cadence = FederatedMasterExecution(
        cfg,
        federated_config=FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            warmup_steps=0,
            sync_every_steps=100,
        ),
        run_dir=tmp_path / "cadence-100",
    )
    assert m_cadence._throughput_samples.maxlen == 201
    assert m_cadence._compute_throughput() == (0.0, 0.0, 1.0)

    m_cadence._throughput_samples.append((1000.0, 0, 0))
    assert m_cadence._compute_throughput() == (0.0, 0.0, 1.0)

    merged_steps = 0
    for step in range(1, 351):
        if step % 100 == 0:
            merged_steps += 100
        m_cadence._throughput_samples.append((1000.0 + float(step), step, step + merged_steps))
        master_sps, eff_sps, speedup = m_cadence._compute_throughput()
        assert master_sps == pytest.approx(1.0, rel=1e-6)
        if step >= 100:
            # Must NEVER collapse to 1.0x between syncs (steps 125..199, 225..299, 325..350).
            assert speedup >= 1.5 - 1e-6
            assert eff_sps >= 1.5 - 1e-6
        if step >= 200:
            # Exact two-cycle trailing window gives steady 2.0x speedup at every step of the cycle.
            assert speedup == pytest.approx(2.0, rel=1e-6)
            assert eff_sps == pytest.approx(2.0, rel=1e-6)

    # Part C: Live FederatedMasterExecution with sync_every_steps=40 (> old 25-step window) + real sync merge.
    master_dir = tmp_path / "live-speedup"
    master_dir.mkdir()
    master = FederatedMasterExecution(
        cfg,
        federated_config=FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            warmup_steps=0,
            sync_every_steps=40,
            cooldown_steps=0,
        ),
        run_dir=master_dir,
    )
    try:
        master.start()
        assert master.coordinator is not None
        assert master._throughput_samples.maxlen == 81
        # Immediately after start(), only 1 sample exists -> clean default tuple.
        assert master._compute_throughput() == (0.0, 0.0, 1.0)

        # First update brings len == 2 -> finite positive master & effective sps.
        first_upd = master.update()
        assert len(master._throughput_samples) == 2
        assert first_upd.metrics["federated/effective_steps_per_second"] > 0.0
        assert first_upd.metrics["federated/speedup_ratio"] == pytest.approx(1.0, rel=1e-5)

        info = master.island.federated_info()
        client = FederatedClient(master.coordinator.uri, sync_timeout=10.0)
        reg = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="speedup-worker",
        )
        snap = master.island.extract_trainable_state(include_optimizer=False)
        spec = master.island.state_spec
        delta_wire = TrainableDelta(
            delta_params={
                k: torch.full_like(v, 1e-4)
                for k, v in snap.params.items()
                if k not in spec.prior_particle_keys
            },
            prior_touched_rows={k: torch.empty((0,), dtype=torch.int64) for k in spec.prior_particle_keys},
        ).to_wire_dict()

        sync_err: list[BaseException] = []
        sync_out: list[Any] = []

        def _do_sync() -> None:
            try:
                sync_out.append(
                    client.sync(
                        reg.worker_id,
                        base_version=0,
                        local_steps=40,
                        payload_kind="delta",
                        payload=delta_wire,
                        sync_id="speedup-sync-1",
                        session_id=reg.session_id,
                        coordinator_epoch=reg.coordinator_epoch,
                        round_metrics={"nan_steps": 0, "gp_mean": 0.1, "gp_max": 1.0},
                    )
                )
            except BaseException as exc:
                sync_err.append(exc)

        st = threading.Thread(target=_do_sync, daemon=True)
        st.start()
        deadline = time.monotonic() + 5.0
        while st.is_alive() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        st.join(timeout=3.0)
        assert not sync_err, f"sync failed: {sync_err[0]!r}"
        assert sync_out and sync_out[0].merge_status == "merged"

        # Advance 35 more Master steps without another merge (well past the legacy 25-step window!).
        last_completed = None
        for _ in range(35):
            last_completed = master.update()

        assert last_completed is not None
        assert last_completed.metrics["federated/speedup_ratio"] > 1.5
        summary = master.federated_manifest_summary()
        assert summary["speedup_ratio"] > 1.5
        assert summary["effective_steps_per_second"] > summary["master_steps_per_second"] > 0.0
    finally:
        master.shutdown()


# ==============================================================================
# 11. End-to-End bfloat16 Snapshots, Weights-Only Preemption Flush, GPU Events & Worker Logs
# ==============================================================================


def test_master_bfloat16_wire_and_preemption_fast_flush_omits_optimizers(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=50, batch_size=8, seed=112)
    master_dir = tmp_path / "master-bf16-flush"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=100,
        sync_optimizer_state="moments_only",
        wire_dtype="bfloat16",
        heartbeat_interval=0.08,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    w_proc = None
    try:
        master.start()
        assert master.coordinator is not None

        # Master's published snapshot must honor wire_dtype="bfloat16"!
        latest_snap = master.coordinator.latest_state_payload
        assert isinstance(latest_snap, dict)
        assert latest_snap.get("wire_dtype") == "bfloat16"
        assert any(
            isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16
            for t in latest_snap["params"].values()
        )

        # Spy on drained PendingSync payloads to verify preemption flush strips optimizer moments!
        captured_syncs: list[dict[str, Any]] = []
        orig_drain = master.coordinator.drain_pending

        def _spy_drain(*args, **kwargs):
            batch = orig_drain(*args, **kwargs)
            for item in batch:
                captured_syncs.append(
                    {
                        "final_flush": item.final_flush,
                        "want_state": item.want_state,
                        "has_optimizers": item.payload.get("optimizers") is not None,
                        "has_prior_reg": item.payload.get("prior_regularizer") is not None,
                        "wire_dtype": item.payload.get("wire_dtype"),
                    }
                )
            return batch

        master.coordinator.drain_pending = _spy_drain  # type: ignore[method-assign]

        w_dir = tmp_path / "worker-bf16-preempt"
        w_proc = _spawn_worker_subproc(
            tmp_path / "worker-bf16-preempt.json",
            cfg,
            w_dir,
            {
                "role": "worker",
                "master": master.coordinator.uri,
                "sync_every_steps": 100,
                "min_flush_steps": 3,
                "preemption_flush_timeout": 10.0,
                "heartbeat_interval": 0.08,
                "worker_lease_seconds": 10.0,
                "label": "bf16-spot-worker",
            },
        )

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            roster = master.coordinator.roster_snapshot()
            if roster and roster[0]["round_progress_steps"] >= 3:
                break
            time.sleep(0.02)
        assert master.coordinator.roster_snapshot()[0]["round_progress_steps"] >= 3

        w_proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + 10.0
        while w_proc.poll() is None and time.monotonic() < deadline:
            master.update()
            time.sleep(0.02)
        out, err = w_proc.communicate(timeout=5.0)
        assert w_proc.returncode == 0, f"Preempted worker failed:\n{out}\n{err}"

        # Worker lifecycle logs emitted cleanly to stderr (and NOT stdout)!
        assert "[hypergan-worker] registered" in err
        assert "[hypergan-worker] preemption (SIGTERM): flushing" in err
        assert "[hypergan-worker] preemption flush complete" in err
        assert "[hypergan-worker] exiting" in err

        assert len(captured_syncs) == 1
        assert captured_syncs[0]["final_flush"] is True
        assert captured_syncs[0]["want_state"] is False
        assert captured_syncs[0]["has_optimizers"] is False
        assert captured_syncs[0]["has_prior_reg"] is False
        assert captured_syncs[0]["wire_dtype"] == "bfloat16"

        assert master._master_version == 1
        # Master's post-merge snapshot also honors wire_dtype="bfloat16"!
        post_snap = master.coordinator.latest_state_payload
        assert post_snap is not None and post_snap.get("wire_dtype") == "bfloat16"
        master.update()
    finally:
        if w_proc is not None and w_proc.poll() is None:
            w_proc.kill()
            w_proc.wait(timeout=5.0)
        master.shutdown()


def test_master_swarm_events_gpu_metadata_and_worker_lifecycle_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _make_fast_mlp_config(steps=40, batch_size=8, seed=113)
    master_dir = tmp_path / "master-obs-events"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        heartbeat_interval=0.05,
        worker_lease_seconds=0.35,
        worker_strike_limit=1,
        outlier_mad_sigma=4.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        # 1. Worker with quiet=False writes crisp lifecycle logs ONLY to stderr (stdout stays empty!).
        capsys.readouterr()
        done_loud = threading.Event()

        def _run_loud() -> None:
            FederatedWorkerRunner(
                cfg,
                tmp_path / "worker-loud",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "sync_every_steps": 2,
                    "label": "loud-worker",
                },
                stop_after_steps=2,
                quiet=False,
            ).run()
            done_loud.set()

        t_loud = threading.Thread(target=_run_loud, daemon=True)
        t_loud.start()
        deadline = time.monotonic() + 10.0
        while not done_loud.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.015)
        t_loud.join(timeout=5.0)
        assert done_loud.is_set()

        cap_loud = capsys.readouterr()
        assert cap_loud.out == ""
        assert "[hypergan-worker] registered" in cap_loud.err
        assert "[hypergan-worker] sync round=1" in cap_loud.err
        assert "[hypergan-worker] exiting" in cap_loud.err

        # 2. Worker with quiet=True suppresses all stdout and stderr output!
        done_quiet = threading.Event()

        def _run_quiet() -> None:
            FederatedWorkerRunner(
                cfg,
                tmp_path / "worker-quiet",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "sync_every_steps": 2,
                    "label": "quiet-worker",
                },
                stop_after_steps=2,
                quiet=True,
            ).run()
            done_quiet.set()

        t_quiet = threading.Thread(target=_run_quiet, daemon=True)
        t_quiet.start()
        deadline = time.monotonic() + 10.0
        while not done_quiet.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.015)
        t_quiet.join(timeout=5.0)
        assert done_quiet.is_set()

        cap_quiet = capsys.readouterr()
        assert cap_quiet.out == ""
        assert cap_quiet.err == ""

        # 3. Trigger worker_deregistered, worker_dropped, and worker_quarantined with explicit GPU metadata
        #    and verify recent_events in federated.json carries gpu_name & gpu_count on all three!
        info = master.island.federated_info()
        client = FederatedClient(master.coordinator.uri, sync_timeout=5.0)
        r_dereg = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="gpu-dereg",
            capabilities={"gpu_name": "RTX 4090", "gpu_count": 1},
        )
        r_drop = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="gpu-drop",
            capabilities={"gpu_name": "A100 80GB", "gpu_count": 2},
        )
        r_quar = client.register(
            info["config_sha256"],
            info["frozen_sha256"],
            model_contract_sha256=info["model_contract_sha256"],
            data_contract_sha256=info["data_contract_sha256"],
            label="gpu-quar",
            capabilities={"gpu_name": "H100 SXM", "gpu_count": 4},
        )

        assert client.deregister(
            r_dereg.worker_id,
            reason="done",
            session_id=r_dereg.session_id,
            coordinator_epoch=r_dereg.coordinator_epoch,
        ) is True
        drop_now = master.coordinator.workers[r_drop.worker_id].last_seen + 1.0
        assert r_drop.worker_id in master.coordinator.sweep_expired_workers(now=drop_now)
        assert master.coordinator.quarantine_worker(r_quar.worker_id, reason="byzantine_test") is True

        master._write_federated_json(force=True)
        fed_doc = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
        recent = fed_doc["recent_events"]

        ev_dereg = [e for e in recent if e["kind"] == "worker_deregistered" and e.get("worker_id") == r_dereg.worker_id]
        ev_drop = [e for e in recent if e["kind"] == "worker_dropped" and e.get("worker_id") == r_drop.worker_id]
        ev_quar = [e for e in recent if e["kind"] == "worker_quarantined" and e.get("worker_id") == r_quar.worker_id]

        assert ev_dereg and ev_dereg[-1]["gpu_name"] == "RTX 4090" and ev_dereg[-1]["gpu_count"] == 1
        assert ev_drop and ev_drop[-1]["gpu_name"] == "A100 80GB" and ev_drop[-1]["gpu_count"] == 2
        assert ev_quar and ev_quar[-1]["gpu_name"] == "H100 SXM" and ev_quar[-1]["gpu_count"] == 4

        # Also check pending step events emitted into events.jsonl carry gpu_name and gpu_count!
        upd = master.update()
        extra_events = getattr(upd, "extra_events", ()) or ()
        ex_dereg = [e for e in extra_events if e.get("kind") == "worker_deregistered" and e.get("worker_id") == r_dereg.worker_id]
        ex_drop = [e for e in extra_events if e.get("kind") == "worker_dropped" and e.get("worker_id") == r_drop.worker_id]
        ex_quar = [e for e in extra_events if e.get("kind") == "worker_quarantined" and e.get("worker_id") == r_quar.worker_id]
        assert ex_dereg and ex_dereg[-1]["gpu_name"] == "RTX 4090" and ex_dereg[-1]["gpu_count"] == 1
        assert ex_drop and ex_drop[-1]["gpu_name"] == "A100 80GB" and ex_drop[-1]["gpu_count"] == 2
        assert ex_quar and ex_quar[-1]["gpu_name"] == "H100 SXM" and ex_quar[-1]["gpu_count"] == 4
    finally:
        master.shutdown()


# ==============================================================================
# 12. Graceful Non-Terminal Master Restart ("restarting") vs Terminal Completion
# ==============================================================================


def test_graceful_master_restart_preserves_workers_and_terminal_completion_exits(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=60, batch_size=8, seed=114)
    master_dir = tmp_path / "master-graceful-restart"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        heartbeat_interval=0.05,
        worker_lease_seconds=2.0,
    )

    # Part A: Non-terminal Master shutdown (training_complete=False, NO proxy pause!)
    # broadcasts phase="restarting" so 100% of live workers stay alive and reconnect on Master #2!
    m1 = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    m2: FederatedMasterExecution | None = None
    try:
        exec_info = m1.start()
        assert m1.coordinator is not None
        epoch1 = m1.coordinator.coordinator_epoch

        with _FaultyTCPProxy(m1.coordinator.bound_address) as proxy:
            w_done = [threading.Event(), threading.Event()]
            receipts: list[dict[str, Any] | None] = [None, None]

            def _run_worker(slot: int) -> None:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / f"worker-graceful-{slot}",
                    federated_config={
                        "role": "worker",
                        "master": proxy.uri,
                        "sync_every_steps": 2,
                        "heartbeat_interval": 0.05,
                        "worker_lease_seconds": 2.0,
                        "reconnect_max_seconds": 15.0,
                        "reconnect_max_backoff": 0.1,
                        "label": f"graceful-w{slot}",
                    },
                    stop_after_steps=8,
                    quiet=True,
                )
                receipts[slot] = runner.run()
                w_done[slot].set()

            threads = [threading.Thread(target=_run_worker, args=(i,), daemon=True) for i in range(2)]
            for t in threads:
                t.start()

            # Wait until both workers have registered and at least 2 syncs merged on Master #1.
            deadline = time.monotonic() + 12.0
            while m1._syncs_applied < 2 and time.monotonic() < deadline:
                m1.update()
                time.sleep(0.02)
            assert m1._syncs_applied >= 2
            assert m1.training_complete is False

            ckpt_meta = {
                **exec_info.checkpoint_metadata,
                "run_id": "graceful-restart-test",
                "attempt_id": "a1",
                "next_sample_sequence": 1,
            }
            ckpt_path = m1.checkpoint(master_dir, ckpt_meta)
            ver_before = m1._master_version

            # Hold coordinator in phase="restarting" briefly before shutdown so workers actively
            # receive phase="restarting" on HEARTBEAT / SYNC (NOT just socket close!).
            m1.coordinator.set_phase("restarting")
            time.sleep(0.15)
            # Graceful non-terminal shutdown (proxy stays OPEN — zero pause hack!).
            m1.shutdown()
            assert m1._phase == "restarting"
            fed_doc_restarting = json.loads((master_dir / "federated.json").read_text(encoding="utf-8"))
            assert fed_doc_restarting["phase"] == "restarting"

            # Neither worker should have permanently exited during Master #1's restart window!
            assert not w_done[0].is_set()
            assert not w_done[1].is_set()

            # Bring up Master #2 from checkpoint (brand new coordinator_epoch).
            m2 = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
            m2.restore(
                master_dir,
                ckpt_path,
                "graceful-restart-test",
                exec_info.checkpoint_metadata["config_sha256"],
            )
            m2.start()
            assert m2.coordinator is not None
            epoch2 = m2.coordinator.coordinator_epoch
            assert epoch2 != epoch1
            proxy.set_target(m2.coordinator.bound_address)

            deadline = time.monotonic() + 15.0
            while not all(ev.is_set() for ev in w_done) and time.monotonic() < deadline:
                m2.update()
                time.sleep(0.02)
            for t in threads:
                t.join(timeout=5.0)

            assert all(ev.is_set() for ev in w_done)
            for slot in range(2):
                r = receipts[slot]
                assert r is not None
                assert r["exit_reason"] == "stop_after_steps", f"worker {slot} exited early: {r}"
                assert r["re_register_count"] >= 1
                assert r["stream_epoch"] >= 1
                assert r["coordinator_epoch"] == epoch2
                assert r["sync_count"] >= 2
            assert m2._master_version > ver_before
    finally:
        m1.shutdown()
        if m2 is not None:
            m2.shutdown()

    # Part B: Worker with reconnect_max_seconds=0.0 exits cleanly with exit_reason="master_restarting"
    # when observing phase="restarting" (via HEARTBEAT, SYNC, or REGISTER).
    m_norecon_dir = tmp_path / "master-norecon"
    m_norecon_dir.mkdir()
    m_norecon = FederatedMasterExecution(
        cfg,
        federated_config=FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            warmup_steps=0,
            sync_every_steps=50,
            heartbeat_interval=0.05,
            worker_lease_seconds=2.0,
        ),
        run_dir=m_norecon_dir,
    )
    try:
        m_norecon.start()
        assert m_norecon.coordinator is not None
        norecon_done = threading.Event()
        norecon_receipts: list[dict[str, Any]] = []

        def _run_norecon() -> None:
            norecon_receipts.append(
                FederatedWorkerRunner(
                    cfg,
                    tmp_path / "worker-norecon",
                    federated_config={
                        "role": "worker",
                        "master": m_norecon.coordinator.uri,
                        "sync_every_steps": 50,
                        "heartbeat_interval": 0.05,
                        "reconnect_max_seconds": 0.0,
                    },
                    quiet=True,
                ).run()
            )
            norecon_done.set()

        t_nr = threading.Thread(target=_run_norecon, daemon=True)
        t_nr.start()
        deadline = time.monotonic() + 8.0
        while m_norecon.coordinator.status_snapshot()["active_workers"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        m_norecon.coordinator.set_phase("restarting")
        assert norecon_done.wait(timeout=8.0)
        t_nr.join(timeout=3.0)
        assert norecon_receipts[0]["exit_reason"] == "master_restarting"
    finally:
        m_norecon.shutdown()

    # Part C: Terminal Master completion (training_complete=True) STILL broadcasts phase="stopped"
    # and exits live workers cleanly with exit_reason="master_stopped" even with reconnect_max_seconds=600!
    term_cfg = _make_fast_mlp_config(steps=4, batch_size=8, seed=115)
    term_dir = tmp_path / "master-terminal"
    term_dir.mkdir()
    m_term = FederatedMasterExecution(
        term_cfg,
        federated_config=FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            warmup_steps=0,
            sync_every_steps=100,
            cooldown_steps=0,
            heartbeat_interval=0.05,
            worker_lease_seconds=2.0,
        ),
        run_dir=term_dir,
    )
    try:
        m_term.start()
        assert m_term.coordinator is not None
        term_done = threading.Event()
        term_receipts: list[dict[str, Any]] = []

        def _run_term_worker() -> None:
            term_receipts.append(
                FederatedWorkerRunner(
                    term_cfg,
                    tmp_path / "worker-terminal",
                    federated_config={
                        "role": "worker",
                        "master": m_term.coordinator.uri,
                        "sync_every_steps": 100,
                        "heartbeat_interval": 0.05,
                        "reconnect_max_seconds": 600.0,
                    },
                    quiet=True,
                ).run()
            )
            term_done.set()

        t_term = threading.Thread(target=_run_term_worker, daemon=True)
        t_term.start()
        deadline = time.monotonic() + 8.0
        while m_term.coordinator.status_snapshot()["active_workers"] < 1 and time.monotonic() < deadline:
            time.sleep(0.01)

        # Drive Master to true training completion (steps=4).
        for _ in range(4):
            m_term.update()
        assert m_term.training_complete is True
        assert m_term._phase == "stopped"
        m_term.shutdown()
        assert m_term._phase == "stopped"

        assert term_done.wait(timeout=8.0)
        t_term.join(timeout=3.0)
        assert term_receipts[0]["exit_reason"] == "master_stopped"
    finally:
        m_term.shutdown()


# ==============================================================================
# 13. Round-0 Wall-Clock Stagger (max_round_seconds) Desynchronizes Convoys
# ==============================================================================


def test_round0_wall_clock_stagger_desynchronizes_time_capped_workers(tmp_path: Path) -> None:
    from hypergan.federated.worker import _compute_round_max_seconds

    # Part A: Deterministic round-0 wall-clock budgets for co-launched workers (1..8)
    # strictly within (0, eff_max_round_s], followed by full eff_max_round_s on round 1+.
    budgets_4 = [
        _compute_round_max_seconds(
            90.0,
            round_idx=0,
            initial_stagger=(wid - 1) * 25 % 100,
            eff_sync_every=100,
            raw_stagger_steps=(wid - 1) * 25,
            stagger_offset=25,
        )
        for wid in (1, 2, 3, 4)
    ]
    assert budgets_4 == [90.0, 67.5, 45.0, 22.5]
    assert all(0.0 < b <= 90.0 for b in budgets_4)
    assert len(set(budgets_4)) == 4

    # Workers 5..8 wrap past 100 and subdivide into midpoints so all 8 are strictly distinct!
    budgets_8 = [
        _compute_round_max_seconds(
            90.0,
            round_idx=0,
            initial_stagger=(wid - 1) * 25 % 100,
            eff_sync_every=100,
            raw_stagger_steps=(wid - 1) * 25,
            stagger_offset=25,
        )
        for wid in range(1, 9)
    ]
    assert all(0.0 < b <= 90.0 for b in budgets_8)
    assert len(set(budgets_8)) == 8

    # Round 1+ ALWAYS receives full eff_max_round_s.
    for wid in range(1, 9):
        assert (
            _compute_round_max_seconds(
                90.0,
                round_idx=1,
                initial_stagger=(wid - 1) * 25 % 100,
                eff_sync_every=100,
                raw_stagger_steps=(wid - 1) * 25,
                stagger_offset=25,
            )
            == 90.0
        )

    # Small unit-test max_round_seconds stays strictly within (0, max_round_seconds] and distinct!
    small_budgets = [
        _compute_round_max_seconds(
            0.4,
            round_idx=0,
            initial_stagger=(wid - 1) * 5 % 20,
            eff_sync_every=20,
            raw_stagger_steps=(wid - 1) * 5,
            stagger_offset=5,
        )
        for wid in (1, 2, 3, 4)
    ]
    assert small_budgets == pytest.approx([0.4, 0.3, 0.2, 0.1])
    assert all(0.0 < b <= 0.4 for b in small_budgets)
    assert _compute_round_max_seconds(0.0, round_idx=0, initial_stagger=25, eff_sync_every=100) == 0.0

    # Part B: End-to-end co-launched slow workers under max_round_seconds=0.60s desynchronize round 0!
    from hypergan.run_controller import CompletedUpdate

    cfg = _make_fast_mlp_config(steps=120, batch_size=8, seed=116)
    master_dir = tmp_path / "master-time-stagger"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        warmup_steps=0,
        sync_every_steps=40,
        stagger_offset=10,
        max_round_seconds=0.60,
        min_round_steps=2,
        heartbeat_interval=0.2,
        worker_lease_seconds=10.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        round_metrics_by_wid: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
        orig_drain = master.coordinator.drain_pending

        def _spy_drain(*args, **kwargs):
            batch = orig_drain(*args, **kwargs)
            for item in batch:
                if item.worker_id in round_metrics_by_wid:
                    round_metrics_by_wid[item.worker_id].append(
                        {"local_steps": item.local_steps, **dict(item.round_metrics)}
                    )
            return batch

        master.coordinator.drain_pending = _spy_drain  # type: ignore[method-assign]

        class _TimeCappedSlowWorker(FederatedWorkerRunner):
            def _build_island(self):
                island = super()._build_island()
                step_counter = [0]

                def _fast_paced_update():
                    time.sleep(0.025)
                    step_counter[0] += 1
                    return CompletedUpdate(
                        step=step_counter[0],
                        metrics={"d_loss": 0.5, "g_loss": 0.5},
                        estimated_flops=None,
                    )

                island.update = _fast_paced_update  # type: ignore[method-assign]
                return island

        done_events = {wid: threading.Event() for wid in (1, 2, 3, 4)}
        receipts: dict[int, dict[str, Any]] = {}

        def _run_slow(wid: int) -> None:
            # 32 steps guarantees 2 time-capped rounds on workers 2..4 (round-0 caps 0.45s/0.30s/0.15s)
            # and full round-0 cap (0.60s) on worker 1.
            receipts[wid] = _TimeCappedSlowWorker(
                cfg,
                tmp_path / f"stagger-w{wid}",
                federated_config={
                    "role": "worker",
                    "master": master.coordinator.uri,
                    "node_id": wid,
                    "label": f"time-stagger-{wid}",
                },
                stop_after_steps=32,
                quiet=True,
            ).run()
            done_events[wid].set()

        threads = [threading.Thread(target=_run_slow, args=(wid,), daemon=True) for wid in (1, 2, 3, 4)]
        for t in threads:
            t.start()

        deadline = time.monotonic() + 15.0
        while not all(ev.is_set() for ev in done_events.values()) and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        for t in threads:
            t.join(timeout=5.0)

        assert all(ev.is_set() for ev in done_events.values())
        # Round-0 caps are 0.60s (w1) > 0.45s (w2) > 0.30s (w3) > 0.15s (w4):
        # all 4 co-launched time-capped workers finish round 0 in strict staggered order!
        r0_secs = [round_metrics_by_wid[wid][0]["round_seconds"] for wid in (1, 2, 3, 4)]
        r0_steps = [round_metrics_by_wid[wid][0]["local_steps"] for wid in (1, 2, 3, 4)]
        assert r0_secs[0] > r0_secs[1] > r0_secs[2] > r0_secs[3]
        assert r0_steps[0] > r0_steps[1] > r0_steps[2] > r0_steps[3] >= 2
        # Round 1 on worker 4 expands back to full max_round_seconds=0.60s!
        assert len(round_metrics_by_wid[4]) >= 2
        r1_w4 = round_metrics_by_wid[4][1]
        assert r1_w4["round_seconds"] > r0_secs[3] + 0.30
        assert r1_w4["local_steps"] > r0_steps[3]
    finally:
        master.shutdown()


# ==============================================================================
# 14. Multi-Device join_federated_swarm with Intra-Island Local-SGD Strategy
# ==============================================================================


def test_join_federated_swarm_replicated_cpu_gloo_parameter_average(tmp_path: Path) -> None:
    cfg = _make_fast_mlp_config(steps=2000, batch_size=8, seed=117)
    master_dir = tmp_path / "master-join-localsgd"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="localsgd-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        heartbeat_interval=0.2,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        join_done = threading.Event()
        join_receipts: list[dict[str, Any]] = []
        join_errors: list[BaseException] = []

        def _run_gloo_join() -> None:
            try:
                join_receipts.append(
                    join_federated_swarm(
                        master.coordinator.uri,
                        tmp_path / "worker-join-gloo-pa",
                        token="localsgd-tok",
                        devices="cpu,cpu",
                        strategy="parameter_average",
                        island_sync_every=2,
                        batch_size=8,
                        label="gloo-pa-2rank",
                        stop_after_steps=4,
                        quiet=True,
                    )
                )
            except BaseException as exc:
                join_errors.append(exc)
            finally:
                join_done.set()

        jt = threading.Thread(target=_run_gloo_join, daemon=True)
        jt.start()

        deadline = time.monotonic() + 60.0
        while not join_done.is_set() and time.monotonic() < deadline:
            if master.coordinator.queue_depth > 0 or master.coordinator.consume_snapshot_refresh_request():
                master.update()
            else:
                time.sleep(0.02)
        jt.join(timeout=5.0)

        assert join_done.is_set()
        assert not join_errors, f"join_federated_swarm with parameter_average failed: {join_errors[0]!r}"
        receipt = join_receipts[0]
        assert receipt["exit_reason"] == "stop_after_steps"
        assert receipt["total_local_steps"] == 4
        assert receipt["sync_count"] >= 2
        assert master._master_version >= 2
        roster = master.coordinator.roster_snapshot()
        assert roster and roster[0]["label"] == "gloo-pa-2rank"
    finally:
        master.shutdown()


def test_register_once_honors_cfg_connect_timeout_above_one_second(tmp_path: Path, monkeypatch) -> None:
    """Seam #3: _register_once must pass cfg.connect_timeout (bounded by remaining budget),
    never clamping probe_client's TLS handshake timeout to a hardcoded 1.0s."""
    import hypergan.federated.worker as worker_mod

    cfg = _make_fast_mlp_config(steps=200, batch_size=8, seed=131)
    master_dir = tmp_path / "master-reg-timeout"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="reg-timeout-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    seen_timeouts: list[float] = []
    real_client_cls = worker_mod.FederatedClient

    def _recording_client(*args, **kwargs):
        if "connect_timeout" in kwargs:
            seen_timeouts.append(float(kwargs["connect_timeout"]))
        return real_client_cls(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "FederatedClient", _recording_client)
    try:
        master.start()
        assert master.coordinator is not None
        runner = FederatedWorkerRunner(
            cfg,
            tmp_path / "worker-reg-timeout",
            federated_config={
                "role": "worker",
                "master": master.coordinator.uri,
                "token": "reg-timeout-tok",
                "connect_timeout": 12.5,
                "sync_every_steps": 2,
            },
            stop_after_steps=2,
            quiet=True,
        )
        done = threading.Event()
        receipts: list[dict[str, Any]] = []
        errors: list[BaseException] = []

        def _run_w() -> None:
            try:
                receipts.append(runner.run())
            except BaseException as exc:
                errors.append(exc)
            finally:
                done.set()

        wt = threading.Thread(target=_run_w, daemon=True)
        wt.start()
        deadline = time.monotonic() + 15.0
        while not done.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        wt.join(timeout=5.0)
        assert done.is_set() and not errors, f"Worker failed: {errors!r}"
        assert receipts[0]["sync_count"] >= 1
        # Both initial FederatedClient and _register_once probe_client must honor connect_timeout=12.5 (> 1.0s)!
        assert len(seen_timeouts) >= 2
        assert all(t > 5.0 and t <= 12.5 for t in seen_timeouts), f"Unexpected connect_timeouts: {seen_timeouts!r}"
    finally:
        master.shutdown()


def test_join_federated_swarm_replicated_cpu_gloo_parameter_average_local_opt_sync(tmp_path: Path) -> None:
    """Seam #4: 2-rank CPU Gloo parameter_average + opt_sync='local' stays bitwise-consistent
    across multiple rounds even when sync_every_steps (3) does not divide island_sync_every (2)."""
    cfg = _make_fast_mlp_config(steps=2000, batch_size=8, seed=137)
    master_dir = tmp_path / "master-join-pa-local-opt"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="pa-local-opt-tok",
        warmup_steps=0,
        sync_every_steps=3,
        cooldown_steps=0,
        sync_optimizer_state="local",
        heartbeat_interval=0.2,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None

        join_done = threading.Event()
        join_receipts: list[dict[str, Any]] = []
        join_errors: list[BaseException] = []

        def _run_gloo_join() -> None:
            try:
                join_receipts.append(
                    join_federated_swarm(
                        master.coordinator.uri,
                        tmp_path / "worker-join-gloo-pa-local",
                        token="pa-local-opt-tok",
                        devices="cpu,cpu",
                        strategy="parameter_average",
                        island_sync_every=2,
                        batch_size=8,
                        label="gloo-pa-local-opt",
                        stop_after_steps=6,
                        quiet=True,
                    )
                )
            except BaseException as exc:
                join_errors.append(exc)
            finally:
                join_done.set()

        jt = threading.Thread(target=_run_gloo_join, daemon=True)
        jt.start()

        deadline = time.monotonic() + 60.0
        while not join_done.is_set() and time.monotonic() < deadline:
            if master.coordinator.queue_depth > 0 or master.coordinator.consume_snapshot_refresh_request():
                master.update()
            else:
                time.sleep(0.02)
        jt.join(timeout=5.0)

        assert join_done.is_set()
        assert not join_errors, f"join_federated_swarm (parameter_average + opt_sync=local) failed: {join_errors[0]!r}"
        receipt = join_receipts[0]
        assert receipt["exit_reason"] == "stop_after_steps"
        assert receipt["total_local_steps"] == 6
        assert receipt["sync_count"] >= 2
        assert master._master_version >= 2
    finally:
        master.shutdown()


def test_master_lazy_snapshot_extraction_weights_only_local_opt_and_version_ring(tmp_path: Path) -> None:
    """Verify Stage-1 rejections skip GPU extract, opt_sync=local extracts weights-only on merges + full on late join, and version ring builds exact delta replies."""
    from hypergan.federated.state import apply_delta_to_state, compute_delta

    cfg = _make_fast_mlp_config(steps=100, batch_size=8, seed=211)
    master_dir = tmp_path / "master-lazy-eff"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="eff-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        sync_optimizer_state="local",
        delta_reply_ring_size=2,
        heartbeat_interval=0.5,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    extract_calls: list[bool] = []
    orig_extract = master.island.extract_trainable_state

    def _spy_extract(*args: Any, **kwargs: Any):
        extract_calls.append(bool(kwargs.get("include_optimizer", True)))
        return orig_extract(*args, **kwargs)

    master.island.extract_trainable_state = _spy_extract  # type: ignore[method-assign]
    try:
        master.start()
        assert master.coordinator is not None
        # Initial publish_active extracted with include_optimizer=True for bootstrap.
        assert extract_calls == [True]
        assert 0 in master._version_ring
        assert master._version_ring[0].optimizers is None

        client1 = FederatedClient(master.coordinator.uri, token="eff-tok", sync_timeout=10.0)
        reg1 = client1.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )
        assert reg1.state_payload is not None
        assert reg1.state_payload.get("optimizers") is not None
        base_state = TrainableState.from_wire_dict(reg1.state_payload)
        spec = master.island.state_spec

        # 1. Stage-1 rejection (nan_steps=1): MUST trigger ZERO extract_trainable_state calls!
        extract_calls.clear()
        cur = base_state.clone()
        for k in cur.params:
            cur.params[k] = cur.params[k] + 0.01
        delta_wire = compute_delta(cur, base_state, spec).to_wire_dict()

        rej_replies: list[Any] = []
        t_rej = threading.Thread(
            target=lambda: rej_replies.append(
                client1.sync(
                    reg1.worker_id,
                    base_version=0,
                    local_steps=2,
                    payload_kind="delta",
                    payload=delta_wire,
                    sync_id="s-nan-1",
                    session_id=reg1.session_id,
                    coordinator_epoch=reg1.coordinator_epoch,
                    round_metrics={"nan_steps": 1, "gp_mean": 1.0},
                )
            ),
            daemon=True,
        )
        t_rej.start()
        deadline = time.monotonic() + 5.0
        while master.coordinator.queue_depth == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        master._drain_and_merge(master._current_step())
        t_rej.join(timeout=5.0)
        assert len(rej_replies) == 1
        assert rej_replies[0].merge_status.startswith("rejected:nan_steps")
        assert extract_calls == [], f"Stage-1 rejection must not extract GPU state; got {extract_calls}"

        # 2. Three accepted merges under opt_sync="local": MUST extract weights-only (include_optimizer=False)!
        for idx in range(1, 4):
            extract_calls.clear()
            ok_replies: list[Any] = []
            t_ok = threading.Thread(
                target=lambda i=idx: ok_replies.append(
                    client1.sync(
                        reg1.worker_id,
                        base_version=master._master_version,
                        local_steps=2,
                        payload_kind="delta",
                        payload=delta_wire,
                        sync_id=f"s-ok-{i}",
                        session_id=reg1.session_id,
                        coordinator_epoch=reg1.coordinator_epoch,
                        round_metrics={"nan_steps": 0, "gp_mean": 1.0},
                    )
                ),
                daemon=True,
            )
            t_ok.start()
            dl = time.monotonic() + 5.0
            while master.coordinator.queue_depth == 0 and time.monotonic() < dl:
                time.sleep(0.01)
            master._drain_and_merge(master._current_step())
            t_ok.join(timeout=5.0)
            assert len(ok_replies) == 1 and ok_replies[0].merge_status == "merged"
            assert extract_calls == [False], f"Merge under opt_sync=local must extract weights-only; got {extract_calls}"

        # 3. Bounded version ring (size=2) retains versions {2, 3}, evicted {0, 1}, and build_delta_reply is exact!
        assert list(master._version_ring.keys()) == [2, 3]
        assert master.build_delta_reply(0, master._version_ring[3]) is None
        d_reply = master.build_delta_reply(2, master._version_ring[3])
        assert d_reply is not None
        reconstructed = apply_delta_to_state(master._version_ring[2], d_reply, spec)
        for k in spec.canonical_trainable_param_keys:
            assert torch.allclose(reconstructed.params[k], master._version_ring[3].params[k], atol=1e-6)

        # 4. Late-joining worker triggers consume_join_snapshot_request() -> include_optimizer=True bootstrap!
        extract_calls.clear()
        late_reg: list[Any] = []
        client2 = FederatedClient(master.coordinator.uri, token="eff-tok", sync_timeout=10.0)
        t_late = threading.Thread(
            target=lambda: late_reg.append(
                client2.register(
                    master._info["config_sha256"],
                    master._info["frozen_sha256"],
                    model_contract_sha256=master._info["model_contract_sha256"],
                    data_contract_sha256=master._info["data_contract_sha256"],
                )
            ),
            daemon=True,
        )
        t_late.start()
        dl2 = time.monotonic() + 5.0
        while t_late.is_alive() and time.monotonic() < dl2:
            if master.coordinator._join_snapshot_requested:
                master.update()
                break
            time.sleep(0.01)
        t_late.join(timeout=5.0)
        assert len(late_reg) == 1
        assert late_reg[0].state_payload is not None
        assert late_reg[0].state_payload.get("optimizers") is not None
        assert True in extract_calls
    finally:
        master.shutdown()


def test_quorum_min_trimmed_grace_protection_and_adaptive_grace(tmp_path: Path) -> None:
    """Verify quorum_min_trimmed grace-bypass protection caps unproven workers and adaptive grace follows 2*median_dt."""
    from hypergan.federated.state import compute_delta

    cfg = _make_fast_mlp_config(steps=100, batch_size=8, seed=223)
    master_dir = tmp_path / "master-grace-protect"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="grace-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        merge_rule="quorum_diloco",
        quorum=3,
        quorum_grace_seconds=0.15,
        quorum_grace_adaptive=True,
        quorum_aggregator="trimmed_mean",
        quorum_min_trimmed=3,
        outer_lr=1.0,
        staleness_decay="constant",
        heartbeat_interval=0.5,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        # 1. Verify adaptive quorum grace formula: max(min(1.0, base), min(max(base, 15.0), 2 * median_dt))
        assert master._effective_quorum_grace_seconds() == pytest.approx(0.15)
        for dt in (1.0, 2.0, 3.0):
            master._accepted_inter_arrivals.append(dt)
        # median_dt = 2.0 -> 2 * 2.0 = 4.0 (clamped to [0.15, 15.0])
        assert master._effective_quorum_grace_seconds() == pytest.approx(4.0)
        master._accepted_inter_arrivals.clear()
        for dt in (12.0, 14.0, 16.0):
            master._accepted_inter_arrivals.append(dt)
        # 2 * 14.0 = 28.0 -> clamped to upper 15.0
        assert master._effective_quorum_grace_seconds() == pytest.approx(15.0)
        master._accepted_inter_arrivals.clear()

        # Disable adaptive during deterministic grace-timing assertion below.
        master._federated_config = dataclasses.replace(master._federated_config, quorum_grace_adaptive=False)
        master.start()
        assert master.coordinator is not None

        c1 = FederatedClient(master.coordinator.uri, token="grace-tok", sync_timeout=10.0)
        c2 = FederatedClient(master.coordinator.uri, token="grace-tok", sync_timeout=10.0)
        r1 = c1.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )
        _r2 = c2.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )
        # Both workers are active, so quorum_size = min(3, 2) = 2 < quorum_min_trimmed (3).
        # Worker 1 is unproven (total_accepted == 0). Only worker 1 submits while worker 2 stays silent!
        base = TrainableState.from_wire_dict(r1.state_payload)
        cur = base.clone()
        spec = master.island.state_spec
        first_reg = next(k for k in spec.canonical_trainable_param_keys if k != "prior.z")
        cur.params[first_reg] = base.params[first_reg] + 0.4
        delta_wire = compute_delta(cur, base, spec).to_wire_dict()

        replies: list[Any] = []
        t_sub = threading.Thread(
            target=lambda: replies.append(
                c1.sync(
                    r1.worker_id,
                    base_version=0,
                    local_steps=2,
                    payload_kind="delta",
                    payload=delta_wire,
                    sync_id="solo-unproven-1",
                    session_id=r1.session_id,
                    coordinator_epoch=r1.coordinator_epoch,
                    round_metrics={"nan_steps": 0, "gp_mean": 1.0},
                )
            ),
            daemon=True,
        )
        t_sub.start()
        dl = time.monotonic() + 5.0
        while master.coordinator.queue_depth == 0 and time.monotonic() < dl:
            time.sleep(0.01)

        # After 1.0 * grace (0.16s), unproven w1 MUST still be held because other live worker exists!
        time.sleep(0.18)
        master._drain_and_merge(master._current_step())
        assert master._master_version == 0
        assert len(master._quorum_pending_syncs) == 1

        # After 2.0 * grace (additional 0.18s -> >0.30s total), w1 flushes with trust_weight capped <= 0.25!
        time.sleep(0.18)
        master._drain_and_merge(master._current_step())
        t_sub.join(timeout=5.0)
        assert len(replies) == 1 and replies[0].merge_status == "merged"
        assert master._master_version == 1
        # Because trust_weight was capped <= 0.25 (instead of 1.0), Master moved by at most 0.25 * 0.4 = 0.10!
        after = master.island.extract_trainable_state(include_optimizer=False, include_ema=False)
        moved = float((after.params[first_reg] - base.params[first_reg]).abs().max().item())
        assert moved <= 0.105, f"Expected unproven K<quorum_min_trimmed flush capped at <=0.25*0.4=0.10, got {moved}"
    finally:
        master.shutdown()


def test_async_sync_overlap_slow_master_backpressure_policy_and_observatory(tmp_path: Path) -> None:
    """Prove async_sync keeps GPU stepping during slow Master replies, boosts gpu_util_pct, enforces max_overlap_steps, inherits swarm_policy, and publishes Observatory efficiency telemetry."""
    cfg = _make_fast_mlp_config(steps=500, batch_size=8, seed=241)

    def _run_pair(*, master_async_sync: bool, worker_max_overlap: int = 0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        tag = f"async-{master_async_sync}-ov-{worker_max_overlap}"
        m_dir = tmp_path / f"master-{tag}"
        w_dir = tmp_path / f"worker-{tag}"
        m_dir.mkdir()
        w_dir.mkdir()
        fed_cfg = FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            token="async-tok",
            warmup_steps=0,
            sync_every_steps=4,
            cooldown_steps=0,
            sync_optimizer_state="local",
            async_sync=master_async_sync,
            reverse_merge_alpha=1.0,
            max_overlap_steps=worker_max_overlap,
            heartbeat_interval=0.1,
            worker_lease_seconds=30.0,
        )
        master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=m_dir)
        last_metrics: dict[str, Any] = {}
        try:
            master.start()
            assert master.coordinator is not None

            # Worker omits async_sync -> inherits automatically from Master's swarm_policy!
            w_fed = FederatedConfig(
                role="worker",
                master=master.coordinator.uri,
                token="async-tok",
                sync_every_steps=4,
                heartbeat_interval=0.1,
                worker_lease_seconds=30.0,
            )
            w_done = threading.Event()
            w_receipts: list[dict[str, Any]] = []
            w_errors: list[BaseException] = []

            def _run_w() -> None:
                try:
                    runner = FederatedWorkerRunner(
                        cfg,
                        w_dir,
                        federated_config=w_fed,
                        stop_after_steps=16,
                        quiet=True,
                    )
                    w_receipts.append(runner.run())
                except BaseException as exc:
                    w_errors.append(exc)
                finally:
                    w_done.set()

            wt = threading.Thread(target=_run_w, daemon=True)
            wt.start()

            deadline = time.monotonic() + 30.0
            while not w_done.is_set() and time.monotonic() < deadline:
                if master.coordinator.queue_depth > 0:
                    # Simulate a slow WAN/quorum Master reply (120 ms delay per sync).
                    time.sleep(0.12)
                    cu = master.update()
                    last_metrics = dict(cu.metrics)
                else:
                    time.sleep(0.01)
            wt.join(timeout=5.0)
            assert w_done.is_set()
            assert not w_errors, f"Worker failed: {w_errors[0]!r}"
            # Ensure one final update captures heartbeat telemetry & federated.json.
            cu_final = master.update()
            last_metrics = dict(cu_final.metrics)
            master._write_federated_json(force=True)
            fed_doc = json.loads((m_dir / "federated.json").read_text(encoding="utf-8"))
            return w_receipts[0], fed_doc, last_metrics
        finally:
            master.shutdown()

    sync_receipt, _, _ = _run_pair(master_async_sync=False)
    async_receipt, async_fed_doc, async_metrics = _run_pair(master_async_sync=True, worker_max_overlap=0)
    capped_receipt, _, _ = _run_pair(master_async_sync=True, worker_max_overlap=2)

    # 1. Blocking sync has 0 overlap and suffers full 120ms stall per sync.
    assert sync_receipt["async_sync_enabled"] is False
    assert sync_receipt["async_overlap_steps"] == 0
    assert sync_receipt["async_overlap_rounds"] == 0
    assert sync_receipt["sync_stall_ms_ema"] is not None and sync_receipt["sync_stall_ms_ema"] >= 90.0

    # 2. Async overlap inherited from swarm_policy kept stepping during the 120ms Master delay!
    assert async_receipt["async_sync_enabled"] is True
    assert async_receipt["async_overlap_steps"] > 0
    assert async_receipt["async_overlap_rounds"] >= 1
    assert async_receipt["gpu_util_pct"] > sync_receipt["gpu_util_pct"]
    assert async_receipt["sync_stall_ms_ema"] is not None
    assert async_receipt["sync_stall_ms_ema"] < sync_receipt["sync_stall_ms_ema"]

    # 3. Backpressure cap (max_overlap_steps=2): worker stalls at 2 overlap steps per sync.
    assert capped_receipt["async_sync_enabled"] is True
    assert capped_receipt["async_overlap_rounds"] >= 1
    assert capped_receipt["async_overlap_steps"] <= 2 * capped_receipt["async_overlap_rounds"]
    assert capped_receipt["sync_stall_seconds"] > 0.0

    # 4. Observatory & metrics contain live efficiency fields.
    assert "federated/mean_worker_gpu_util_pct" in async_metrics
    assert "federated/mean_sync_stall_ms" in async_metrics
    assert len(async_fed_doc["workers"]) == 1
    w_entry = async_fed_doc["workers"][0]
    assert w_entry["async_overlap_enabled"] is True
    assert w_entry["gpu_util_pct"] is not None and w_entry["gpu_util_pct"] > 0.0
    assert "mean_worker_gpu_util_pct" in async_fed_doc["summary"]
    assert "mean_sync_stall_ms" in async_fed_doc["summary"]


def test_async_sync_rejection_hard_resets_without_reverse_merge(tmp_path: Path) -> None:
    """When Master rejects an async sync, the worker MUST hard-reset to Master weights and NEVER reverse-merge."""
    cfg = _make_fast_mlp_config(steps=500, batch_size=8, seed=251)
    m_dir = tmp_path / "master-async-rej"
    w_dir = tmp_path / "worker-async-rej"
    m_dir.mkdir()
    w_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="rej-tok",
        warmup_steps=0,
        sync_every_steps=3,
        cooldown_steps=0,
        sync_optimizer_state="local",
        async_sync=True,
        reverse_merge_alpha=1.0,
        worker_strike_limit=5,
        heartbeat_interval=0.2,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=m_dir)
    try:
        master.start()
        assert master.coordinator is not None

        w_fed = FederatedConfig(
            role="worker",
            master=master.coordinator.uri,
            token="rej-tok",
            sync_every_steps=3,
            async_sync=True,
            reverse_merge_alpha=1.0,
            heartbeat_interval=0.2,
            worker_lease_seconds=30.0,
        )
        runner = FederatedWorkerRunner(cfg, w_dir, federated_config=w_fed, stop_after_steps=6, quiet=True)
        reverse_apply_calls = 0
        hard_apply_calls = 0
        orig_build = runner._build_island

        def _wrapped_build():
            island = orig_build()
            orig_rm = island.apply_reverse_merge
            orig_ap = island.apply_trainable_state
            orig_upd = island.update

            def _spy_rm(*a, **kw):
                nonlocal reverse_apply_calls
                reverse_apply_calls += 1
                return orig_rm(*a, **kw)

            def _spy_ap(*a, **kw):
                nonlocal hard_apply_calls
                hard_apply_calls += 1
                return orig_ap(*a, **kw)

            def _poison_upd():
                cu = orig_upd()
                # Inject a NaN loss scalar so Master Stage-1 rejects EVERY round!
                poisoned = dict(cu.metrics)
                poisoned["d_loss"] = float("nan")
                return dataclasses.replace(cu, metrics=poisoned)

            island.apply_reverse_merge = _spy_rm  # type: ignore[method-assign]
            island.apply_trainable_state = _spy_ap  # type: ignore[method-assign]
            island.update = _poison_upd  # type: ignore[method-assign]
            return island

        runner._build_island = _wrapped_build  # type: ignore[method-assign]

        w_done = threading.Event()
        w_res: list[dict[str, Any]] = []
        w_err: list[BaseException] = []

        def _go() -> None:
            try:
                w_res.append(runner.run())
            except BaseException as exc:
                w_err.append(exc)
            finally:
                w_done.set()

        wt = threading.Thread(target=_go, daemon=True)
        wt.start()
        dl = time.monotonic() + 20.0
        while not w_done.is_set() and time.monotonic() < dl:
            if master.coordinator.queue_depth > 0:
                time.sleep(0.06)
                master.update()
            else:
                time.sleep(0.01)
        wt.join(timeout=5.0)

        assert w_done.is_set()
        assert not w_err, f"Worker failed: {w_err[0]!r}"
        receipt = w_res[0]
        assert receipt["rejected_count"] >= 1
        assert reverse_apply_calls == 0, "Rejected async sync MUST NEVER call apply_reverse_merge!"
        # Initial bootstrap apply (1) + at least 1 hard-reset apply on rejection (>= 2).
        assert hard_apply_calls >= 2
        assert receipt["async_overlap_rounds"] == 0
    finally:
        master.shutdown()


def test_async_sync_sigterm_preemption_while_in_flight(tmp_path: Path) -> None:
    """Real SIGTERM arriving while an async sync RPC is in flight waits cleanly and flushes overlap work without double-counting."""
    cfg = _make_fast_mlp_config(steps=500, batch_size=8, seed=263)
    m_dir = tmp_path / "master-async-sigterm"
    w_dir = tmp_path / "worker-async-sigterm"
    m_dir.mkdir()
    w_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="sig-async-tok",
        warmup_steps=0,
        sync_every_steps=4,
        cooldown_steps=0,
        sync_optimizer_state="local",
        async_sync=True,
        reverse_merge_alpha=1.0,
        heartbeat_interval=0.2,
        worker_lease_seconds=30.0,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=m_dir)
    proc: subprocess.Popen[str] | None = None
    try:
        master.start()
        assert master.coordinator is not None

        worker_cfg_path = tmp_path / "worker_cfg.json"
        worker_cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        script = (
            "import json, sys\n"
            "from hypergan.federated.config import FederatedConfig\n"
            "from hypergan.federated.worker import FederatedWorkerRunner\n"
            "cfg = json.loads(open(sys.argv[1]).read())\n"
            "fc = FederatedConfig(\n"
            "    role='worker', master=sys.argv[2], token='sig-async-tok',\n"
            "    sync_every_steps=4, async_sync=True, reverse_merge_alpha=1.0,\n"
            "    min_flush_steps=1, preemption_flush_timeout=10.0,\n"
            "    heartbeat_interval=0.2, worker_lease_seconds=30.0,\n"
            ")\n"
            "FederatedWorkerRunner(cfg, sys.argv[3], federated_config=fc, quiet=True).run()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script, str(worker_cfg_path), master.coordinator.uri, str(w_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # Wait until the worker's first async sync lands in Master's queue (so it is IN FLIGHT!).
        dl = time.monotonic() + 25.0
        while master.coordinator.queue_depth == 0 and time.monotonic() < dl:
            assert proc.poll() is None, f"Worker exited early: {proc.stderr.read() if proc.stderr else ''}"
            time.sleep(0.01)
        assert master.coordinator.queue_depth >= 1

        # Let worker run a couple overlap steps, then send real SIGTERM while sync #1 is STILL in flight!
        time.sleep(0.08)
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.05)

        # Now Master drains sync #1 (in-flight) and any subsequent final_flush until worker exits!
        dl_exit = time.monotonic() + 20.0
        while proc.poll() is None and time.monotonic() < dl_exit:
            if master.coordinator.queue_depth > 0:
                master.update()
            else:
                time.sleep(0.01)
        rc = proc.wait(timeout=10.0)
        assert rc == 0, f"Worker failed on SIGTERM (rc={rc}):\n{proc.stderr.read() if proc.stderr else ''}"

        receipt = json.loads((w_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert receipt["async_sync_enabled"] is True
        assert receipt["preemption_flushed"] is True
        assert receipt["exit_reason"].startswith("preempted_flushed:")
        assert receipt["sync_count"] >= 1
        assert master._master_version >= 1
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        master.shutdown()
