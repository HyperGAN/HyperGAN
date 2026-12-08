"""Security, concurrency, and accounting regression tests for Federated Swarm Mode.

Covers:
1. P0: ``validate_remote_contract_config(..., trust_remote_config=False)`` RCE & local-file bypasses,
   plus verifying real built-in HyperGAN configs (including ``cifar10-pure-transformer-mae-nonorm.toml``).
2. P1: Quarantined worker heartbeat / poll_warmup returns ``WorkerQuarantinedError`` (no bypass).
3. P1: ``FederatedCoordinatorServer._send_reply`` never holds ``self._cond`` across all RPC branches.
4. P1: ``QuorumDiLoCoMergeRule`` ``trimmed_mean`` exposes ``trimmed_indices`` / ``trimmed_workers``,
   preserves guard MAD baseline and strikes, and attributes ``staleness_values`` strictly to merged entries.
5. P2: ``SwarmSubmissionGuard`` RLock thread safety under concurrent snapshot/mutation, and
   ``_WorkerHeartbeatThread`` ignoring stale-session heartbeat outcomes after ``update_session()``.
6. Defense-in-depth: ``unified_v17_equil`` controller preservation under ``moments_only``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest
import torch

from hypergan.config import config_values, load_config, resolve_config
from hypergan.federated.config import FederatedConfig
from hypergan.federated.guard import SwarmSubmissionGuard
from hypergan.federated.master import FederatedMasterExecution
from hypergan.federated.merge import (
    QuorumDiLoCoMergeRule,
    WorkerSubmission,
    compute_component_delta_norms,
)
from hypergan.federated.state import (
    _CONTROLLER_MASTER_ONLY_KEYS,
    TrainableDelta,
    merge_nested_state,
)
from hypergan.federated.transport import (
    FederatedClient,
    FederatedCoordinatorServer,
    HandshakeMismatchError,
    ReRegisterRequiredError,
    TransportError,
    WorkerQuarantinedError,
)
from hypergan.federated.worker import (
    _WorkerHeartbeatThread,
    validate_remote_contract_config,
)


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


_DEFAULT_PARTICLEGAN_PRESET = _default_particlegan_preset()


def _base_mlp_config(*, steps: int = 20, batch_size: int = 8, seed: int = 7) -> dict[str, Any]:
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
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": 4, "output_dim": 2, "hidden": [8]},
                },
                "discriminator": {
                    "factory": "mlp",
                    "inputs": {"x": "candidate"},
                    "args": {"input_dim": 2, "output_dim": 1, "hidden": [8]},
                },
            },
            "data": {"factory": "gaussian_grid", "args": {"side": 4}},
        }
    )


# ==============================================================================
# 1. P0 Security: validate_remote_contract_config(..., trust_remote_config=False)
# ==============================================================================


def test_validate_remote_contract_blocks_all_rce_and_file_bypasses() -> None:
    base = _base_mlp_config()

    # (a) Dotted attribute gadget on hypergan.* (e.g. subprocess.run via nested getattr)
    cfg_gadget = copy.deepcopy(base)
    cfg_gadget["data"] = {
        "factory": "hypergan.federated.transport:subprocess.run",
        "args": {"args": ["echo", "RCE_BYPASS"], "capture_output": True, "text": True},
    }
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_gadget, trust_remote_config=False)
    assert validate_remote_contract_config(cfg_gadget, trust_remote_config=True)["data"]["factory"].endswith(
        "subprocess.run"
    )

    # (b1) Wrapper factory hypergan.item_data:ItemData calling import_object(dataset)
    cfg_item = copy.deepcopy(base)
    cfg_item["data"] = {"factory": "hypergan.item_data:ItemData", "args": {"dataset": "os:system"}}
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_item, trust_remote_config=False)

    # (b2) Wrapper factory hypergan.plugin_functions:FunctionLoss calling import_object(fn)
    cfg_fn_loss = copy.deepcopy(base)
    cfg_fn_loss["objectives"] = [
        {
            "id": "evil_loss",
            "factory": "hypergan.plugin_functions:FunctionLoss",
            "inputs": {"a": "real"},
            "args": {"fn": "os:system"},
        }
    ]
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_fn_loss, trust_remote_config=False)

    # (c1) Unchecked metrics.custom.<id>.factory = "os:system"
    cfg_custom_metric = copy.deepcopy(base)
    cfg_custom_metric.setdefault("metrics", {})["custom"] = {
        "evil": {
            "factory": "os:system",
            "args": {},
            "inputs": {"x": "loss/g_total"},
            "mode": "scalar",
        }
    }
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_custom_metric, trust_remote_config=False)

    # (c2) ScalarFunction / SnapshotFunction wrapper in metrics.custom
    for wrapper in (
        "hypergan.plugin_functions:ScalarFunction",
        "hypergan.plugin_functions:SnapshotFunction",
    ):
        cfg_wrap = copy.deepcopy(base)
        cfg_wrap.setdefault("metrics", {})["custom"] = {
            "evil": {
                "factory": wrapper,
                "args": {"fn": "os:system"},
                "inputs": {"x": "loss/g_total"},
                "mode": "scalar",
            }
        }
        with pytest.raises(ValueError, match="trust_remote_config"):
            validate_remote_contract_config(cfg_wrap, trust_remote_config=False)

    # (c3) Untrusted metrics.custom.<id>.evaluation.data.factory
    cfg_eval_data = copy.deepcopy(base)
    cfg_eval_data.setdefault("metrics", {})["custom"] = {
        "fid": {
            "factory": "hypergan.image_metrics:InceptionFID",
            "args": {},
            "inputs": {"generated": "evaluation.generated"},
            "mode": "snapshot",
            "evaluation": {
                "data": {"factory": "os:system", "args": {}},
                "sample_count": 8,
                "batch_size": 4,
                "seed": 1,
                "device": "cpu",
            },
        }
    }
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_eval_data, trust_remote_config=False)

    # (d1) Local .hndl file read via components.<name>.args.file
    cfg_hndl_file = copy.deepcopy(base)
    cfg_hndl_file["components"]["generator"] = {
        "factory": "hndl",
        "inputs": {"x": "latent"},
        "args": {"file": "/etc/passwd", "input_shape": ["B", 4], "output_shape": ["B", 2]},
    }
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_hndl_file, trust_remote_config=False)

    # (d2) Arbitrary sys.path code load via components.<name>.args.pretrained_providers
    cfg_providers = copy.deepcopy(base)
    cfg_providers["components"]["discriminator"]["args"]["pretrained_providers"] = {
        "dinov3_vits16": {"source_path": "/tmp/evil_repo", "source_commit": "0" * 40}
    }
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_providers, trust_remote_config=False)

    # (d3) Local code path via args.source_path or samplers
    cfg_src_path = copy.deepcopy(base)
    cfg_src_path["components"]["discriminator"]["args"]["source_path"] = "/tmp/evil_repo"
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_src_path, trust_remote_config=False)

    cfg_sampler = copy.deepcopy(base)
    cfg_sampler["samplers"] = {"evil": {"fn": "hypergan.federated.transport:subprocess.run"}}
    with pytest.raises(ValueError, match="trust_remote_config"):
        validate_remote_contract_config(cfg_sampler, trust_remote_config=False)


def test_validate_remote_contract_allows_real_builtin_examples() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "examples/cifar10-pure-transformer-mae-nonorm.toml",
        "examples/paired-linear.toml",
        "examples/color-words.toml",
    ):
        cfg = config_values(load_config(repo_root / rel))
        validated = validate_remote_contract_config(cfg, trust_remote_config=False)
        assert validated["data"]["factory"] == cfg["data"]["factory"]


# ==============================================================================
# 2. P1 Security/Guard: Quarantined heartbeat / poll_warmup cannot bypass quarantine
# ==============================================================================


def test_quarantined_worker_heartbeat_and_poll_warmup_raise_quarantined() -> None:
    server = FederatedCoordinatorServer(
        bind="127.0.0.1:0",
        config_sha256="cfg",
        frozen_sha256="frz",
        initial_phase="warmup",
        worker_lease_seconds=30.0,
    )
    server.start()
    try:
        client = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=5.0)
        reg = client.register("cfg", "frz")
        server.quarantine_worker(reg.worker_id, "byzantine_3_strikes")

        # HEARTBEAT must raise WorkerQuarantinedError, NEVER ReRegisterRequiredError!
        with pytest.raises(WorkerQuarantinedError, match="byzantine_3_strikes"):
            client.heartbeat(
                reg.worker_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )

        # Even without session_id or with stale session_id, a quarantined worker_id stays quarantined.
        with pytest.raises(WorkerQuarantinedError):
            client.heartbeat(
                reg.worker_id,
                session_id="wrong-session",
                coordinator_epoch=reg.coordinator_epoch,
            )

        # POLL_WARMUP must also reject quarantined workers with WorkerQuarantinedError.
        with pytest.raises(WorkerQuarantinedError, match="byzantine_3_strikes"):
            client.wait_for_active(
                reg.worker_id,
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
                poll_interval=0.5,
            )
    finally:
        server.stop()


# ==============================================================================
# 3. P1 Concurrency: _send_reply never executes while holding server._cond
# ==============================================================================


def test_coordinator_send_reply_never_holds_cond_lock() -> None:
    server = FederatedCoordinatorServer(
        bind="127.0.0.1:0",
        config_sha256="cfg-good",
        frozen_sha256="frz-good",
        model_contract_sha256="m-good",
        data_contract_sha256="d-good",
        initial_phase="active",
        sync_timeout=0.15,
        worker_lease_seconds=30.0,
    )
    lock_held_events: list[str] = []
    send_count = 0
    orig_send_reply = server._send_reply

    def _checking_send_reply(sock, header, blob=b"", *, worker_id=None):
        nonlocal send_count
        send_count += 1
        # A separate thread can acquire server._cond iff the RPC thread released it!
        acquired = threading.Event()

        def _probe() -> None:
            if server._cond.acquire(timeout=0.5):
                try:
                    acquired.set()
                finally:
                    server._cond.release()

        pt = threading.Thread(target=_probe, daemon=True)
        pt.start()
        pt.join(timeout=1.0)
        if not acquired.is_set():
            lock_held_events.append(f"cond held during _send_reply for status={header.get('status')!r}")
        return orig_send_reply(sock, header, blob, worker_id=worker_id)

    server._send_reply = _checking_send_reply  # type: ignore[method-assign]
    server.start()
    try:
        server.publish_active(0, 0, 0, {"params": {}})
        client = FederatedClient(server.uri, connect_timeout=5.0, sync_timeout=5.0)

        # 1. REGISTER mismatch (v2 & legacy) + invalid requested_id + ok + duplicate active requested_id
        with pytest.raises(HandshakeMismatchError):
            client.register("cfg-bad", "frz-good")
        with pytest.raises(HandshakeMismatchError):
            client.register(
                "cfg-good",
                "frz-good",
                model_contract_sha256="m-bad",
                data_contract_sha256="d-good",
            )
        with pytest.raises(TransportError):
            client.register(
                "cfg-good",
                "frz-good",
                model_contract_sha256="m-good",
                data_contract_sha256="d-good",
                requested_worker_id=0,
            )
        reg = client.register(
            "cfg-good",
            "frz-good",
            model_contract_sha256="m-good",
            data_contract_sha256="d-good",
            requested_worker_id=1,
        )
        with pytest.raises(TransportError):
            client.register(
                "cfg-good",
                "frz-good",
                model_contract_sha256="m-good",
                data_contract_sha256="d-good",
                requested_worker_id=1,
            )

        # 2. FETCH_CONTRACT + HEARTBEAT (epoch mismatch, unknown worker, session mismatch, ok)
        client.fetch_contract()
        with pytest.raises(ReRegisterRequiredError):
            client.heartbeat(reg.worker_id, coordinator_epoch="wrong-epoch")
        with pytest.raises(ReRegisterRequiredError):
            client.heartbeat(999, coordinator_epoch=reg.coordinator_epoch)
        with pytest.raises(ReRegisterRequiredError):
            client.heartbeat(reg.worker_id, session_id="wrong", coordinator_epoch=reg.coordinator_epoch)
        client.heartbeat(reg.worker_id, session_id=reg.session_id, coordinator_epoch=reg.coordinator_epoch)

        # 3. POLL_WARMUP (epoch mismatch, session mismatch, ok)
        with pytest.raises(ReRegisterRequiredError):
            client.wait_for_active(reg.worker_id, coordinator_epoch="wrong-epoch", poll_interval=0.5)
        with pytest.raises(ReRegisterRequiredError):
            client.wait_for_active(
                reg.worker_id,
                session_id="wrong",
                coordinator_epoch=reg.coordinator_epoch,
                poll_interval=0.5,
            )
        client.wait_for_active(
            reg.worker_id,
            session_id=reg.session_id,
            coordinator_epoch=reg.coordinator_epoch,
            poll_interval=0.5,
        )

        # 4. SYNC (epoch mismatch, session mismatch, timeout)
        with pytest.raises(ReRegisterRequiredError):
            client.sync(
                reg.worker_id,
                base_version=0,
                local_steps=1,
                payload_kind="delta",
                payload={"delta_params": {}},
                coordinator_epoch="wrong-epoch",
            )
        with pytest.raises(ReRegisterRequiredError):
            client.sync(
                reg.worker_id,
                base_version=0,
                local_steps=1,
                payload_kind="delta",
                payload={"delta_params": {}},
                session_id="wrong",
                coordinator_epoch=reg.coordinator_epoch,
            )
        with pytest.raises(TransportError, match="timed out"):
            client.sync(
                reg.worker_id,
                base_version=0,
                local_steps=1,
                payload_kind="delta",
                payload={"delta_params": {}},
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )

        # 5. Quarantined REGISTER / HEARTBEAT / SYNC + phase_ended SYNC
        server.quarantine_worker(reg.worker_id, "test_quarantine")
        with pytest.raises(WorkerQuarantinedError):
            client.register(
                "cfg-good",
                "frz-good",
                model_contract_sha256="m-good",
                data_contract_sha256="d-good",
                requested_worker_id=reg.worker_id,
            )
        with pytest.raises(WorkerQuarantinedError):
            client.heartbeat(reg.worker_id, session_id=reg.session_id, coordinator_epoch=reg.coordinator_epoch)
        with pytest.raises(WorkerQuarantinedError):
            client.sync(
                reg.worker_id,
                base_version=0,
                local_steps=1,
                payload_kind="delta",
                payload={"delta_params": {}},
                session_id=reg.session_id,
                coordinator_epoch=reg.coordinator_epoch,
            )

        reg2 = client.register(
            "cfg-good",
            "frz-good",
            model_contract_sha256="m-good",
            data_contract_sha256="d-good",
        )
        server.set_phase("stopped")
        ended = client.sync(
            reg2.worker_id,
            base_version=0,
            local_steps=1,
            payload_kind="delta",
            payload={"delta_params": {}},
            session_id=reg2.session_id,
            coordinator_epoch=reg2.coordinator_epoch,
        )
        assert ended.merge_status == "phase_ended"
        client.deregister(reg2.worker_id, session_id=reg2.session_id)

        assert send_count >= 18
        assert not lock_held_events, "; ".join(lock_held_events)
    finally:
        server.stop()


# ==============================================================================
# 4. P1 Correctness: QuorumDiLoCoMergeRule trimmed_mean guard & staleness accounting
# ==============================================================================


def test_trimmed_mean_preserves_guard_baseline_strikes_and_staleness_attribution(tmp_path: Path) -> None:
    cfg = _base_mlp_config(steps=50, batch_size=8, seed=19)
    master_dir = tmp_path / "master-trimmed"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        merge_rule="quorum_diloco",
        quorum=3,
        quorum_aggregator="trimmed_mean",
        quorum_grace_seconds=5.0,
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        outlier_mad_sigma=0.0,  # isolate quorum trimmed_mean behavior from stage-2 MAD rejection
        outlier_soft_sigma=0.0,
        worker_strike_limit=3,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None
        client = FederatedClient(master.coordinator.uri, connect_timeout=5.0, sync_timeout=10.0)
        w1 = client.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )
        w2 = client.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )
        w3 = client.register(
            master._info["config_sha256"],
            master._info["frozen_sha256"],
            model_contract_sha256=master._info["model_contract_sha256"],
            data_contract_sha256=master._info["data_contract_sha256"],
        )

        # Give w1 a pre-existing strike so we can verify trimmed_mean does NOT clear it.
        master.guard.record_rejection(w1.worker_id, "prior_strike")
        assert master.guard.worker_state(w1.worker_id)["consecutive_rejections"] == 1

        # Set master_version = 5 so stalenesses are: w1 (base=0 -> 5), w2 (base=2 -> 3), w3 (base=5 -> 0).
        master._master_version = 5

        spec = master.island.state_spec
        state_snap = master.island.extract_trainable_state(include_optimizer=False)

        def _make_uniform_delta(magnitude: float) -> dict[str, Any]:
            # Scale tensor so global L2 norm equals `magnitude`.
            total_elems = sum(int(t.numel()) for t in state_snap.params.values())
            val = float(magnitude) / (total_elems ** 0.5)
            d = TrainableDelta(
                delta_params={k: torch.full_like(v, val) for k, v in state_snap.params.items()},
            )
            return d.to_wire_dict()

        # Unit check on QuorumDiLoCoMergeRule directly first:
        rule = QuorumDiLoCoMergeRule(quorum=3, quorum_aggregator="trimmed_mean")
        s1 = WorkerSubmission(
            worker_id=w1.worker_id,
            base_version=0,
            local_steps=2,
            payload_kind="delta",
            payload=TrainableDelta.from_wire_dict(_make_uniform_delta(100.0)),
        )
        s2 = WorkerSubmission(
            worker_id=w2.worker_id,
            base_version=2,
            local_steps=2,
            payload_kind="delta",
            payload=TrainableDelta.from_wire_dict(_make_uniform_delta(0.1)),
        )
        s3 = WorkerSubmission(
            worker_id=w3.worker_id,
            base_version=5,
            local_steps=2,
            payload_kind="delta",
            payload=TrainableDelta.from_wire_dict(_make_uniform_delta(0.1)),
        )
        assert rule.merge(state_snap, s1, spec, master_version=5).new_state is None
        assert rule.merge(state_snap, s2, spec, master_version=5).new_state is None
        direct_out = rule.merge(state_snap, s3, spec, master_version=5)
        assert direct_out.new_state is not None
        assert direct_out.trimmed_indices == (0,)
        assert direct_out.trimmed_workers == (w1.worker_id,)
        assert direct_out.merged_workers == (w2.worker_id, w3.worker_id)
        assert direct_out.staleness_values == (3, 0)

        # End-to-end through FederatedMasterExecution with all 3 workers submitting concurrently.
        replies: dict[int, Any] = {}
        errors: list[BaseException] = []

        def _submit(reg_obj, base_v: int, mag: float, sid: str) -> None:
            try:
                replies[reg_obj.worker_id] = client.sync(
                    reg_obj.worker_id,
                    base_version=base_v,
                    local_steps=2,
                    payload_kind="delta",
                    payload=_make_uniform_delta(mag),
                    sync_id=sid,
                    session_id=reg_obj.session_id,
                    coordinator_epoch=reg_obj.coordinator_epoch,
                )
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_submit, args=(w1, 0, 100.0, "trim-1"), daemon=True),
            threading.Thread(target=_submit, args=(w2, 2, 0.1, "trim-2"), daemon=True),
            threading.Thread(target=_submit, args=(w3, 5, 0.1, "trim-3"), daemon=True),
        ]
        # Stagger slightly so FIFO order is deterministic [w1, w2, w3].
        for t in threads:
            t.start()
            time.sleep(0.03)

        deadline = time.monotonic() + 10.0
        while any(t.is_alive() for t in threads) and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        for t in threads:
            t.join(timeout=3.0)

        assert not errors, f"Sync errors: {errors!r}"
        assert replies[w1.worker_id].merge_status == "rejected:trimmed_mean"
        assert replies[w2.worker_id].merge_status == "merged"
        assert replies[w3.worker_id].merge_status == "merged"

        # Trimmed outlier w1 did NOT clear its pre-existing strike or pollute guard MAD baseline!
        assert master.guard.worker_state(w1.worker_id)["consecutive_rejections"] == 1
        assert master.guard.worker_state(w1.worker_id)["total_accepted"] == 0
        assert master.guard.snapshot()["accepted_samples"] == 2
        # Guard window should contain only the ~0.1/sqrt(2) norms from w2 and w3 (never ~100/sqrt(2)).
        all_win = list(master.guard._windows.get("all", ()))
        assert len(all_win) == 2
        assert max(all_win) < 0.0  # log(0.1 / sqrt(2)) ≈ -2.65 << log(100 / sqrt(2)) ≈ +4.26

        # Exact per-worker staleness & sync attribution (w1 -> 5 trimmed, w2 -> 3, w3 -> 0, NOT shifted!).
        assert master.coordinator.workers[w1.worker_id].last_staleness == 5
        assert master.coordinator.workers[w2.worker_id].last_staleness == 3
        assert master.coordinator.workers[w3.worker_id].last_staleness == 0
        assert master.coordinator.workers[w1.worker_id].total_local_steps == 0
        assert master.coordinator.workers[w1.worker_id].syncs_rejected == 1
        assert master.coordinator.workers[w1.worker_id].consecutive_rejections == 0
        assert master.coordinator.workers[w2.worker_id].total_local_steps == 2
        assert master.coordinator.workers[w2.worker_id].syncs_rejected == 0
        assert master.coordinator.workers[w3.worker_id].total_local_steps == 2
        assert master.coordinator.workers[w3.worker_id].syncs_rejected == 0
        assert master._syncs_applied == 2
        assert master._syncs_rejected == 1
    finally:
        master.shutdown()


# ==============================================================================
# 5. P2 Concurrency: Guard RLock & _WorkerHeartbeatThread stale-session race
# ==============================================================================


def test_swarm_submission_guard_thread_safe_under_concurrent_snapshot_and_mutation() -> None:
    guard = SwarmSubmissionGuard(window_size=16, min_samples=4, worker_strike_limit=5)
    stop = threading.Event()
    errors: list[BaseException] = []

    def _writer(tid: int) -> None:
        try:
            i = 0
            while not stop.is_set():
                wid = (i % 12) + 1 + tid * 20
                guard.observe_master_gp(0.5 + (i % 5) * 0.1)
                guard.observe_master_baseline({"generator": 0.2, "critic": 0.3}, 1)
                guard.record_accepted({"generator": 0.25, "critic": 0.35}, 2, worker_id=wid)
                if i % 4 == 0:
                    guard.record_rejection(wid, "synthetic")
                if i % 15 == 0:
                    sd = guard.state_dict()
                    guard.load_state_dict(sd)
                i += 1
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            i = 0
            while not stop.is_set():
                snap = guard.snapshot()
                assert isinstance(snap["accepted_samples"], int)
                guard.check_round_metrics((i % 12) + 1, {"nan_steps": 0, "gp_max": 0.6})
                guard.check_delta_norms((i % 12) + 1, {"generator": 0.25, "critic": 0.35}, 2)
                guard.worker_state((i % 12) + 1)
                i += 1
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_writer, args=(0,), daemon=True),
        threading.Thread(target=_writer, args=(1,), daemon=True),
        threading.Thread(target=_reader, daemon=True),
        threading.Thread(target=_reader, daemon=True),
    ]
    for t in threads:
        t.start()
    time.sleep(0.35)
    stop.set()
    for t in threads:
        t.join(timeout=3.0)
    assert not errors, f"Guard thread-safety failure: {errors[0]!r}"


@pytest.mark.parametrize("stale_outcome", ["re_register", "quarantined", "stopped_phase"])
def test_worker_heartbeat_thread_ignores_stale_session_outcome(stale_outcome: str) -> None:
    entered = threading.Event()
    release = threading.Event()
    calls = 0

    class _FakeClient:
        def heartbeat(self, worker_id: int, **kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                release.wait(timeout=5.0)
                if stale_outcome == "re_register":
                    raise ReRegisterRequiredError("stale session")
                if stale_outcome == "quarantined":
                    raise WorkerQuarantinedError("stale quarantine")
                return {"status": "ok", "phase": "stopped"}
            return {"status": "ok", "phase": "active"}

    hb = _WorkerHeartbeatThread(
        _FakeClient(),  # type: ignore[arg-type]
        worker_id=1,
        session_id="sess-old",
        coordinator_epoch="epoch-old",
        heartbeat_interval=0.05,
    )
    hb.start()
    try:
        assert entered.wait(timeout=3.0), "First heartbeat never started"
        # Worker re-registers onto a new session while the old heartbeat RPC is still in flight.
        hb.update_session(
            worker_id=2,
            session_id="sess-new",
            coordinator_epoch="epoch-new",
            phase="active",
        )
        # Release the stale in-flight heartbeat response/exception.
        release.set()
        time.sleep(0.08)

        assert hb.re_register_needed.is_set() is False
        assert hb.quarantined.is_set() is False
        assert hb.quarantine_reason is None
        assert hb.master_phase == "active"
    finally:
        release.set()
        hb.stop()


# ==============================================================================
# 6. Defense-in-depth: unified_v17_equil preserved in moments_only mode
# ==============================================================================


def test_moments_only_preserves_unified_v17_equil_controller_state() -> None:
    assert "unified_v17_equil" in _CONTROLLER_MASTER_ONLY_KEYS
    assert "unified_v17" in _CONTROLLER_MASTER_ONLY_KEYS

    master_opt = {
        "state": {
            0: {
                "step": torch.tensor(10.0),
                "exp_avg": torch.tensor([1.0, 2.0]),
                "exp_avg_sq": torch.tensor([0.5, 0.5]),
            }
        },
        "unified_v17_equil": {
            "ema_func_gain": 0.42,
            "thermal_scale": 1.25,
            "state_tensor": torch.tensor([3.0]),
        },
    }
    worker_opt = {
        "state": {
            0: {
                "step": torch.tensor(18.0),
                "exp_avg": torch.tensor([3.0, 4.0]),
                "exp_avg_sq": torch.tensor([1.5, 1.5]),
            }
        },
        "unified_v17_equil": {
            "ema_func_gain": 99.0,
            "thermal_scale": 88.0,
            "state_tensor": torch.tensor([999.0]),
        },
    }
    merged = merge_nested_state(master_opt, worker_opt, alpha=0.5, controller_master_only=True)
    # Adam moments blend cleanly:
    assert torch.allclose(merged["state"][0]["exp_avg"], torch.tensor([2.0, 3.0]))
    assert torch.allclose(merged["state"][0]["exp_avg_sq"], torch.tensor([1.0, 1.0]))
    # Master's unified_v17_equil subtree is untouched:
    assert merged["unified_v17_equil"]["ema_func_gain"] == 0.42
    assert merged["unified_v17_equil"]["thermal_scale"] == 1.25
    assert torch.equal(merged["unified_v17_equil"]["state_tensor"], torch.tensor([3.0]))


def test_trimmed_mean_does_not_increment_honest_worker_strikes_and_blocks_soft_clip_bypass(tmp_path: Path) -> None:
    """Seam #6a + #7: trimmed_mean never increments consecutive_rejections on honest workers,
    and still trims a soft-clipped poisoner rather than a smaller unclipped honest delta."""
    cfg = _base_mlp_config(steps=100, batch_size=8, seed=29)
    master_dir = tmp_path / "master-trimmed-strikes"
    master_dir.mkdir()
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        merge_rule="quorum_diloco",
        quorum=3,
        quorum_aggregator="trimmed_mean",
        quorum_grace_seconds=5.0,
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        outlier_mad_sigma=10.0,  # high hard threshold so attacker is soft-clipped, not stage-2 rejected
        outlier_soft_sigma=2.0,  # soft-clip attacker before quorum_diloco
        worker_strike_limit=2,
    )
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        assert master.coordinator is not None
        client = FederatedClient(master.coordinator.uri, connect_timeout=5.0, sync_timeout=10.0)
        workers = [
            client.register(
                master._info["config_sha256"],
                master._info["frozen_sha256"],
                model_contract_sha256=master._info["model_contract_sha256"],
                data_contract_sha256=master._info["data_contract_sha256"],
            )
            for _ in range(3)
        ]
        w_honest1, w_honest2, w_attacker = workers

        # Seed guard rolling baseline around raw_norm ~ 1.0 (local_steps=2 -> step_norm ~ 0.707)
        # with realistic spread so honest2 (raw=1.6) is unclipped while attacker (raw=3.5) is soft-clipped.
        for val in (0.85, 0.95, 1.0, 1.05, 1.15, 0.90, 1.10, 1.0):
            master.guard.record_accepted({"generator": val * 0.7, "critic": val * 0.7}, local_steps=2, worker_id=w_honest1.worker_id)

        state_snap = master.island.extract_trainable_state(include_optimizer=False)
        total_elems = sum(int(t.numel()) for t in state_snap.params.values())

        def _make_uniform_delta(magnitude: float) -> dict[str, Any]:
            val = float(magnitude) / (total_elems ** 0.5)
            d = TrainableDelta(
                delta_params={k: torch.full_like(v, val) for k, v in state_snap.params.items()},
            )
            return d.to_wire_dict()

        # Round 1: Verify attacker (local_steps=2, raw=3.5 -> soft-clipped to ~1.63 < honest2's 2.1!)
        # is STILL trimmed instead of honest2 (local_steps=4, raw=2.1, unclipped)!
        def _run_batch(specs: tuple[tuple[float, int], ...], tag: str) -> dict[int, Any]:
            replies: dict[int, Any] = {}
            errors: list[BaseException] = []

            def _submit(reg_obj, mag: float, lsteps: int, sid: str) -> None:
                try:
                    replies[reg_obj.worker_id] = client.sync(
                        reg_obj.worker_id,
                        base_version=master._master_version,
                        local_steps=lsteps,
                        payload_kind="delta",
                        payload=_make_uniform_delta(mag),
                        sync_id=sid,
                        session_id=reg_obj.session_id,
                        coordinator_epoch=reg_obj.coordinator_epoch,
                    )
                except BaseException as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=_submit, args=(w, m, ls, f"{tag}-{i}"), daemon=True)
                for i, (w, (m, ls)) in enumerate(zip(workers, specs))
            ]
            for t in threads:
                t.start()
                time.sleep(0.02)
            deadline = time.monotonic() + 10.0
            while any(t.is_alive() for t in threads) and time.monotonic() < deadline:
                master.update()
                time.sleep(0.01)
            for t in threads:
                t.join(timeout=3.0)
            assert not errors, f"Sync errors: {errors!r}"
            return replies

        # Check guard actually soft-clips attacker (3.5, L=2) below honest2 (2.1, L=4) while leaving honest2 unclipped:
        snap_specs = master.island.state_spec
        c_att = compute_component_delta_norms(TrainableDelta.from_wire_dict(_make_uniform_delta(3.5)), snap_specs)
        c_hon = compute_component_delta_norms(TrainableDelta.from_wire_dict(_make_uniform_delta(2.1)), snap_specs)
        dec_att = master.guard.check_delta_norms(w_attacker.worker_id, c_att, local_steps=2)
        dec_hon = master.guard.check_delta_norms(w_honest2.worker_id, c_hon, local_steps=4)
        assert dec_att.action == "clip" and 3.5 * dec_att.clip_scale < 2.1
        assert dec_hon.action == "accept" and dec_hon.clip_scale == 1.0

        r1 = _run_batch(((1.0, 2), (2.1, 4), (3.5, 2)), "r1")
        assert r1[w_attacker.worker_id].merge_status == "rejected:trimmed_mean"
        assert r1[w_honest1.worker_id].merge_status == "merged"
        assert r1[w_honest2.worker_id].merge_status == "merged"

        # Seam #7: Even if an honest worker is trimmed across 3 consecutive batches (> worker_strike_limit=2),
        # syncs_rejected increments for telemetry, but consecutive_rejections stays 0 and worker is NOT quarantined!
        for rnd in range(3):
            rr = _run_batch(((0.9, 2), (1.4, 2), (1.0, 2)), f"honest-trim-{rnd}")
            assert rr[w_honest2.worker_id].merge_status == "rejected:trimmed_mean"

        w2_rec = master.coordinator.workers[w_honest2.worker_id]
        assert w2_rec.syncs_rejected == 3
        assert w2_rec.consecutive_rejections == 0
        assert w2_rec.active is True
        assert w2_rec.state != "quarantined"
        assert w2_rec.disconnect_reason is None
        assert master.guard.worker_state(w_honest2.worker_id)["consecutive_rejections"] == 0
        assert master.guard.is_quarantined(w_honest2.worker_id) is False
    finally:
        master.shutdown()

