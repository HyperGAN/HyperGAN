"""End-to-end multi-process runtime tests for hierarchical asynchronous federated training.

Exercises real separate OS subprocesses communicating over real loopback TCP
using ``particlegan:unified_v18`` with a frozen submodule and learned particle prior.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

import pytest
import torch
from torch import nn

# Ensure direct subprocess entrypoints can import repository fixtures cleanly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hypergan.config import load_config, resolve_config
from hypergan.federated.config import DEFAULT_TOKEN_ENV, FederatedConfig, resolve_federated_config
from hypergan.federated.island import SingleDeviceIsland
from hypergan.federated.local import run_federated_local
from hypergan.federated.master import (
    FederatedMasterExecution,
    FederatedMasterExecutionFactory,
    resume_federated_master,
    run_federated_master,
)
from hypergan.federated.state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    compute_delta,
    extract_trainable_state,
)
from hypergan.federated.transport import FederatedClient
from hypergan.federated.worker import run_federated_worker
from hypergan.metrics import FEDERATED_METRICS, metric_catalog, validate_update_scalars


# ==============================================================================
# Tiny particlegan:unified_v18 Model with Frozen Submodule + Particle Prior
# ==============================================================================


class TinyVecGenerator(nn.Module):
    """Tiny trainable MLP generator producing 4D vectors."""

    def __init__(self, z_dim: int = 4, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 16),
            nn.ReLU(),
            nn.Linear(16, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyFrozenDiscriminator(nn.Module):
    """Discriminator with a large frozen backbone + frozen buffer and tiny trainable head.

    Contains no training-mode BatchNorm so it runs identically on both
    ``SingleDeviceIsland`` and multi-rank CPU Gloo ``ReplicatedIsland``.
    """

    def __init__(self, in_dim: int = 4, frozen_dim: int = 96) -> None:
        super().__init__()
        self.frozen_backbone = nn.Sequential(
            nn.Linear(in_dim, frozen_dim),
            nn.Tanh(),
            nn.Linear(frozen_dim, frozen_dim),
            nn.Tanh(),
        )
        self.frozen_backbone.register_buffer("frozen_scale", torch.ones(frozen_dim))
        for p in self.frozen_backbone.parameters():
            p.requires_grad_(False)
        self.frozen_backbone.eval()

        self.head = nn.Sequential(
            nn.Linear(frozen_dim, 8),
            nn.LeakyReLU(0.2),
            nn.Linear(8, 1),
        )

    def train(self, mode: bool = True) -> "TinyFrozenDiscriminator":
        super().train(mode)
        self.frozen_backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.frozen_backbone(x) * self.frozen_backbone.frozen_scale
        return self.head(h)


class TinyVecData:
    """Stateless, deterministic 4D vector generator backed solely by the caller's RNG."""

    resume_stateless = True

    def __init__(self, dim: int = 4) -> None:
        self.dim = int(dim)

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        real = torch.randn(batch_size, self.dim, generator=generator) * 0.5
        return {"real": real}


class _TinyIndexedDataset:
    def __init__(self, n: int = 64, dim: int = 4) -> None:
        self.n = int(n)
        self.dim = int(dim)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.full((self.dim,), float(idx), dtype=torch.float32)


_THIS_MOD = "tests.reference.test_federated_runtime"


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


_DEFAULT_PARTICLEGAN_PRESET = _default_particlegan_preset()


def _make_v18_config(*, steps: int = 24, batch_size: int = 8, seed: int = 17, num_particles: int = 32) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "schema_version": 1,
        "defaults": _DEFAULT_PARTICLEGAN_PRESET,
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "device": "cpu",
            "seed": seed,
            "lr_floor": 1.0,
        },
        "prior": {
            "kind": "particles",
            "args": {"num_particles": num_particles, "z_dim": 4},
        },
        "components": {
            "generator": {
                "factory": f"{_THIS_MOD}:TinyVecGenerator",
                "inputs": {"x": "latent"},
                "args": {"z_dim": 4, "out_dim": 4},
            },
            "discriminator": {
                "factory": f"{_THIS_MOD}:TinyFrozenDiscriminator",
                "inputs": {"x": "candidate"},
                "args": {"in_dim": 4, "frozen_dim": 96},
            },
        },
        "data": {
            "factory": f"{_THIS_MOD}:TinyVecData",
            "args": {"dim": 4},
        },
        "sampling": {"count": 4, "seed": 99},
        "metrics": {"every_steps": 1},
    }
    return resolve_config(raw)


# ==============================================================================
# Real OS Subprocess Helpers for Master & Worker Processes
# ==============================================================================


def _spawn_test_proc(payload: dict[str, Any], tmp_dir: Path, name: str, *, token: str | None = None) -> tuple[subprocess.Popen[Any], Path]:
    spec_path = tmp_dir / f"{name}.spec.json"
    log_path = tmp_dir / f"{name}.log"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    if token is not None:
        env[DEFAULT_TOKEN_ENV] = token
    else:
        env.pop(DEFAULT_TOKEN_ENV, None)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--_run-test-proc", str(spec_path)],
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    proc._test_log_fh = log_fh  # type: ignore[attr-defined]
    return proc, log_path


def _close_proc_log(proc: subprocess.Popen[Any]) -> None:
    fh = getattr(proc, "_test_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except OSError:
            pass


def _wait_for_federated_json(
    run_dir: Path,
    master_proc: subprocess.Popen[Any],
    master_log: Path,
    *,
    expected_pid: int | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    fed_json = run_dir / "federated.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if master_proc.poll() is not None:
            raise AssertionError(
                f"Master exited early (rc={master_proc.returncode}).\nLog:\n{master_log.read_text(encoding='utf-8', errors='replace')}"
            )
        if fed_json.is_file():
            try:
                doc = json.loads(fed_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                doc = None
            if (
                isinstance(doc, dict)
                and type(doc.get("port")) is int
                and doc["port"] > 0
                and (expected_pid is None or doc.get("pid") == expected_pid)
            ):
                return doc
        time.sleep(0.02)
    raise TimeoutError(
        f"Timed out waiting for {fed_json}.\nMaster log:\n{master_log.read_text(encoding='utf-8', errors='replace')}"
    )


def _assert_proc_ok(proc: subprocess.Popen[Any], log_path: Path, label: str, *, timeout: float = 60.0) -> None:
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
        raise AssertionError(
            f"{label} timed out after {timeout}s.\nLog:\n{log_path.read_text(encoding='utf-8', errors='replace')}"
        ) from None
    finally:
        _close_proc_log(proc)
    if rc != 0:
        raise AssertionError(
            f"{label} exited with rc={rc}.\nLog:\n{log_path.read_text(encoding='utf-8', errors='replace')}"
        )


def _cleanup_procs(*procs: subprocess.Popen[Any]) -> None:
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        _close_proc_log(proc)


class _PacedMasterExecution(FederatedMasterExecution):
    """Test-only pacing subclass that deterministically coordinates worker arrival in fast CPU tests."""

    def __init__(self, config: dict[str, Any], *, pace: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._pace = dict(pace)
        self._waited_active = False

    def _wait_coord(self, predicate, timeout: float = 25.0) -> None:
        if self._coordinator is None:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate(self._coordinator.status_snapshot()):
                return
            time.sleep(0.03)

    def update(self):
        # Wait for expected workers to register during warmup before crossing warmup boundary.
        wait_workers = int(self._pace.get("wait_for_workers_at_step", 0))
        wait_step = int(self._pace.get("wait_step", 1))
        if wait_workers > 0 and not self._waited_active and self._current_step() + 1 >= wait_step:
            self._waited_active = True
            self._wait_coord(lambda st: st.get("active_workers", 0) >= wait_workers)

        # Optionally wait for a late-joining worker or minimum syncs before taking a step that would end training.
        min_total = int(self._pace.get("wait_total_workers", 0))
        min_syncs = int(self._pace.get("wait_min_syncs", 0))
        wait_wid = int(self._pace.get("wait_worker_id_synced", 0))
        if self._phase == "active" and (min_total > 0 or min_syncs > 0 or wait_wid > 0):
            eff_next = (self._current_step() + 1) + self._federated_merged_steps
            threshold = self._target_steps - self._federated_config.cooldown_steps - 2
            if eff_next >= threshold:
                def _ready_pred(st: dict[str, Any]) -> bool:
                    if st.get("total_workers", 0) < min_total:
                        return False
                    if (self._syncs_applied + st.get("queue_depth", 0)) < min_syncs:
                        return False
                    if wait_wid > 0 and self._coordinator is not None:
                        rec = self._coordinator.workers.get(wait_wid)
                        in_q = any(p.worker_id == wait_wid for p in list(self._coordinator.sync_queue))
                        if not ((rec is not None and rec.sync_count >= 1) or in_q):
                            return False
                    return True

                self._wait_coord(_ready_pred, timeout=25.0)

        completed = super().update()

        # Also wait after warmup publish if we want workers to sync before Master finishes.
        if min_syncs > 0 and self._phase == "active" and self._syncs_applied < min_syncs:
            step_sleep = float(self._pace.get("step_sleep", 0.0))
            if step_sleep > 0.0:
                time.sleep(step_sleep)
        else:
            step_sleep = float(self._pace.get("step_sleep", 0.0))
            if step_sleep > 0.0:
                time.sleep(step_sleep)
        return completed


class _PacedMasterFactory(FederatedMasterExecutionFactory):
    def __init__(self, *args: Any, pace: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pace = dict(pace)

    def __call__(self, config: dict[str, Any]) -> FederatedMasterExecution:
        return _PacedMasterExecution(
            config,
            pace=self._pace,
            federated_config=self.federated_config,
            inner_profile=self.inner_profile,
            service_policy=self.service_policy,
            run_dir=self.run_dir,
        )


def _child_entrypoint(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    kind = spec["kind"]
    fed_cfg = resolve_federated_config(spec["federated_config"])
    assert fed_cfg is not None

    if kind in ("master", "resume_master"):
        pace = {
            "step_sleep": float(spec.get("step_sleep", 0.0)),
            "wait_for_workers_at_step": int(spec.get("wait_for_workers_at_step", 0)),
            "wait_step": int(spec.get("wait_step", 1)),
            "wait_total_workers": int(spec.get("wait_total_workers", 0)),
            "wait_min_syncs": int(spec.get("wait_min_syncs", 0)),
            "wait_worker_id_synced": int(spec.get("wait_worker_id_synced", 0)),
        }
        use_paced = any(v > 0 for v in pace.values())
        if use_paced:
            from hypergan.federated.master import _resolve_inner_profile
            from hypergan.run_controller import run_resume as ctrl_resume, run_train as ctrl_train

            resolved_profile = None
            if spec.get("inner_profile") is not None:
                cfg_for_prof = load_config(spec["config"]) if spec.get("config") is not None else resolve_config(
                    json.loads((Path(spec["run_dir"]) / "manifest.json").read_text(encoding="utf-8")).get("config", {})
                )
                resolved_profile = _resolve_inner_profile(spec["inner_profile"], cfg_for_prof)

            factory = _PacedMasterFactory(
                fed_cfg,
                pace=pace,
                inner_profile=resolved_profile,
                run_dir=spec["run_dir"],
            )
            if kind == "master":
                ctrl_train(
                    spec["config"],
                    spec["run_dir"],
                    spec.get("steps"),
                    checkpoint_every=int(spec.get("checkpoint_every", 100)),
                    stop_after_steps=spec.get("stop_after_steps"),
                    preview_every=0,
                    execution_factory=factory,
                )
            else:
                ctrl_resume(
                    spec["run_dir"],
                    None,
                    spec.get("config"),
                    checkpoint_every=spec.get("checkpoint_every"),
                    stop_after_steps=spec.get("stop_after_steps"),
                    preview_every=0,
                    steps=spec.get("steps"),
                    execution_factory=factory,
                )
            return 0

        if kind == "master":
            run_federated_master(
                spec["config"],
                spec["run_dir"],
                steps=spec.get("steps"),
                federated_config=fed_cfg,
                inner_profile=spec.get("inner_profile"),
                checkpoint_every=int(spec.get("checkpoint_every", 100)),
                stop_after_steps=spec.get("stop_after_steps"),
                preview_every=0,
            )
        else:
            resume_federated_master(
                spec["run_dir"],
                config_path=spec.get("config"),
                federated_config=fed_cfg,
                inner_profile=spec.get("inner_profile"),
                checkpoint_every=spec.get("checkpoint_every"),
                stop_after_steps=spec.get("stop_after_steps"),
                preview_every=0,
                steps=spec.get("steps"),
            )
        return 0

    if kind == "worker":
        run_federated_worker(
            spec["config"],
            spec["run_dir"],
            steps=spec.get("steps"),
            federated_config=fed_cfg,
            inner_profile=spec.get("inner_profile"),
            max_seconds=spec.get("max_seconds"),
            stop_after_steps=spec.get("stop_after_steps"),
        )
        return 0

    raise ValueError(f"Unknown test subprocess kind: {kind!r}")


# ==============================================================================
# Unit-Level Checks for Metrics, Seeding, Frozen Wire Exclusion & Rejection
# ==============================================================================


def test_federated_metrics_catalog_and_validation() -> None:
    plain_cfg = resolve_config({})
    plain_catalog = metric_catalog(plain_cfg)
    assert not any(k.startswith("federated/") for k in plain_catalog["metrics"])

    fed_cfg = resolve_config({"federated": {"role": "master"}})
    fed_catalog = metric_catalog(fed_cfg)
    for key in FEDERATED_METRICS:
        assert key in fed_catalog["metrics"]
        assert fed_catalog["metrics"][key]["view"]["panel"] == "Federated"

    valid_row = {
        "d_loss": 0.5,
        "g_loss": 0.4,
        "d_adversarial": 0.3,
        "g_adversarial": 0.2,
        "d_adversarial_weighted": 0.3,
        "g_adversarial_weighted": 0.2,
        "prior_loss": 0.1,
        "gradient_penalty": 0.05,
        "lr_scale": 1.0,
        "objectives": [],
        "federated/version": 2,
        "federated/syncs": 3,
        "federated/effective_steps": 14,
        "federated/merged_worker_steps": 6,
        "federated/active_workers": 2,
        "federated/staleness": 0.5,
        "federated/wire_mb_in": 0.12,
        "federated/wire_mb_out": 0.15,
        "federated/rejected": 0,
    }
    validate_update_scalars(valid_row, 0)

    bad_row = dict(valid_row, **{"federated/staleness": float("nan")})
    with pytest.raises(ValueError, match="federated/staleness"):
        validate_update_scalars(bad_row, 0)


def test_island_seeding_produces_distinct_batches_and_excludes_frozen_bytes() -> None:
    cfg = _make_v18_config(steps=10, batch_size=8, seed=31)
    island_a = SingleDeviceIsland.from_config(cfg)
    island_b = SingleDeviceIsland.from_config(cfg)
    try:
        island_a.start()
        island_b.start()
        info_a = island_a.federated_info()
        info_b = island_b.federated_info()
        assert info_a["config_sha256"] == info_b["config_sha256"]
        assert info_a["frozen_sha256"] == info_b["frozen_sha256"]
        assert info_a["frozen_param_count"] > 0
        assert info_a["excluded_frozen_bytes"] > 30_000

        # Wire state & delta must contain ZERO frozen keys.
        ts0 = island_a.extract_trainable_state(include_optimizer=True, include_ema=True)
        for container in (ts0.params, ts0.buffers, ts0.ema_params or {}):
            assert not any("frozen_backbone" in k for k in container)
        island_a.update()
        ts1 = island_a.extract_trainable_state(base_buffers=ts0.buffers, include_optimizer=True)
        delta = compute_delta(ts1, ts0, island_a.state_spec)
        assert not any("frozen_backbone" in k for k in delta.delta_params)
        assert not any("frozen_backbone" in k for k in delta.buffers)

        # Distinct worker_ids produce distinct data batches.
        island_a.seed_island(1)
        island_b.seed_island(2)
        batch_a = island_a.trainer.batch()["real"]
        batch_b = island_b.trainer.batch()["real"]
        assert not torch.equal(batch_a, batch_b)

        # Stateful ItemData permutation resets cleanly on seed_island.
        from hypergan.item_data import ItemData

        item_a = ItemData(f"{_THIS_MOD}:_TinyIndexedDataset", args={"n": 64, "dim": 4}, shuffle=True)
        item_b = ItemData(f"{_THIS_MOD}:_TinyIndexedDataset", args={"n": 64, "dim": 4}, shuffle=True)
        island_a.trainer.data = item_a
        island_b.trainer.data = item_b
        # Advance both identically first so they hold the same cached epoch permutation.
        _ = island_a.trainer.batch()
        _ = island_b.trainer.batch()
        island_a.seed_island(1)
        island_b.seed_island(2)
        draw_a = island_a.trainer.batch()["real"]
        draw_b = island_b.trainer.batch()["real"]
        assert not torch.equal(draw_a, draw_b)
    finally:
        island_a.shutdown()
        island_b.shutdown()


def test_master_rejects_nonfinite_worker_without_mutating_master(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=10, batch_size=8, seed=19)
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="reject-tok",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        merge_rule="delta_sgd",
    )
    run_dir = tmp_path / "master-reject"
    run_dir.mkdir(parents=True)
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=run_dir)
    try:
        master.start()
        master.update()
        info = master.island.federated_info()
        assert master.coordinator is not None
        client = FederatedClient(master.coordinator.uri, token="reject-tok", connect_timeout=5.0, sync_timeout=10.0)
        reg = client.register(info["config_sha256"], info["frozen_sha256"])
        assert reg.phase == "active"
        healthy_before = master.island.extract_trainable_state(include_optimizer=False)

        # Build a corrupted delta containing NaN.
        nan_delta = TrainableDelta(
            delta_params={
                k: torch.full_like(v, float("nan"))
                for k, v in healthy_before.params.items()
                if k not in master.island.state_spec.prior_particle_keys
            },
            prior_touched_rows={
                k: torch.empty((0,), dtype=torch.int64)
                for k in master.island.state_spec.prior_particle_keys
            },
        )

        # Submit corrupted delta from a background thread while Master runs 1 update.
        import threading

        replies: list[Any] = []

        def _send() -> None:
            replies.append(
                client.sync(
                    reg.worker_id,
                    base_version=reg.master_version,
                    local_steps=2,
                    payload_kind="delta",
                    payload=nan_delta.to_wire_dict(),
                )
            )

        t = threading.Thread(target=_send, daemon=True)
        t.start()
        deadline = time.monotonic() + 5.0
        while master.coordinator.queue_depth == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert master.coordinator.queue_depth == 1

        completed = master.update()
        t.join(timeout=5.0)
        assert len(replies) == 1
        assert replies[0].merge_status.startswith("rejected:")
        assert replies[0].state_payload is not None
        assert completed.metrics["federated/rejected"] == 1
        assert completed.metrics["federated/version"] == 0

        # Master weights remain 100% finite and healthy.
        healthy_after = master.island.extract_trainable_state(include_optimizer=False)
        for k, tensor in healthy_after.params.items():
            assert torch.isfinite(tensor).all(), f"Non-finite master param {k} after rejected sync"
    finally:
        master.shutdown()


# ==============================================================================
# 1. Full Lifecycle Multi-Process Test (Warmup -> Staggered Syncs -> Cooldown)
# ==============================================================================


@pytest.mark.heavy
def test_full_lifecycle_multiprocess_tcp(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=22, batch_size=8, seed=21)
    master_dir = tmp_path / "master"
    w1_dir = tmp_path / "worker-1"
    w2_dir = tmp_path / "worker-2"
    token = "lifecycle-secret-token"

    master_fed = {
        "role": "master",
        "bind": "127.0.0.1:0",
        "warmup_steps": 2,
        "sync_every_steps": 2,
        "stagger_offset": 1,
        "cooldown_steps": 2,
        "stop_on": "effective_steps",
        "merge_rule": "delta_sgd",
        "outer_lr": 0.5,
    }
    master_proc, master_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": master_fed,
            "checkpoint_every": 100,
            "wait_for_workers_at_step": 2,
            "wait_step": 1,
            "step_sleep": 0.08,
        },
        tmp_path,
        "master",
        token=token,
    )
    w1_proc = w2_proc = None
    try:
        fed_doc = _wait_for_federated_json(master_dir, master_proc, master_log, expected_pid=master_proc.pid)
        assert fed_doc["role"] == "master"
        assert fed_doc["excluded_frozen_bytes"] > 30_000
        uri = f"tcp://127.0.0.1:{fed_doc['port']}"

        worker_fed_base = {
            "role": "worker",
            "master": uri,
            "sync_every_steps": 2,
            "stagger_offset": 1,
            "merge_rule": "delta_sgd",
        }
        w1_proc, w1_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w1_dir),
                "federated_config": {**worker_fed_base, "node_id": 1},
            },
            tmp_path,
            "worker1",
            token=token,
        )
        w2_proc, w2_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w2_dir),
                "federated_config": {**worker_fed_base, "node_id": 2},
            },
            tmp_path,
            "worker2",
            token=token,
        )

        _assert_proc_ok(master_proc, master_log, "master", timeout=90.0)
        _assert_proc_ok(w1_proc, w1_log, "worker1", timeout=30.0)
        _assert_proc_ok(w2_proc, w2_log, "worker2", timeout=30.0)

        manifest = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        fed_summary = manifest["federated"]
        assert fed_summary["phase"] == "stopped"
        assert fed_summary["master_version"] >= 2
        assert fed_summary["syncs"] >= 2
        assert fed_summary["merged_worker_steps"] >= 4
        assert fed_summary["effective_steps"] >= 22
        assert fed_summary["excluded_frozen_bytes"] > 30_000
        assert fed_summary["rejected"] == 0

        # Verify staggered first-round step counts (X + (worker_id - 1) * stagger_offset).
        r1 = json.loads((w1_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        r2 = json.loads((w2_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert r1["worker_id"] == 1
        assert r2["worker_id"] == 2
        assert r1["round_steps_history"][0] == 2
        assert r2["round_steps_history"][0] == 3
        assert r1["sync_count"] >= 1
        assert r2["sync_count"] >= 1
        assert r1["excluded_frozen_bytes"] == fed_doc["excluded_frozen_bytes"]
        assert r2["excluded_frozen_bytes"] == fed_doc["excluded_frozen_bytes"]

        # Verify valid exported EMA inference bundle exists and loads cleanly!
        bundle_path = Path(manifest["bundle_path"])
        assert bundle_path.is_file()
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        assert isinstance(bundle, dict)
        assert Path(manifest["sample_path"]).is_file()
    finally:
        procs = [p for p in (master_proc, w1_proc, w2_proc) if p is not None]
        _cleanup_procs(*procs)


# ==============================================================================
# 2. Merge Rules Smoke Tests (weight_average, delayed_nesterov, quorum_diloco)
# ==============================================================================


@pytest.mark.heavy
@pytest.mark.parametrize("merge_rule", ["weight_average", "delayed_nesterov", "quorum_diloco"])
def test_merge_rules_multiprocess_smoke(tmp_path: Path, merge_rule: str) -> None:
    cfg = _make_v18_config(steps=16, batch_size=8, seed=23)
    master_dir = tmp_path / f"master-{merge_rule}"
    num_workers = 2 if merge_rule == "quorum_diloco" else 1
    token = f"rule-{merge_rule}-tok"

    master_fed: dict[str, Any] = {
        "role": "master",
        "bind": "127.0.0.1:0",
        "warmup_steps": 1,
        "sync_every_steps": 2,
        "cooldown_steps": 1,
        "stop_on": "effective_steps",
        "merge_rule": merge_rule,
        "outer_lr": 0.4,
        "outer_momentum": 0.8,
        "mix_alpha": 0.25,
        "quorum": 2 if merge_rule == "quorum_diloco" else 1,
        "quorum_grace_seconds": 3.0,
    }
    master_proc, master_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": master_fed,
            "checkpoint_every": 100,
            "wait_for_workers_at_step": num_workers,
            "wait_step": 1,
            "step_sleep": 0.08,
        },
        tmp_path,
        f"master-{merge_rule}",
        token=token,
    )
    worker_procs: list[tuple[subprocess.Popen[Any], Path, Path]] = []
    try:
        fed_doc = _wait_for_federated_json(master_dir, master_proc, master_log, expected_pid=master_proc.pid)
        uri = f"tcp://127.0.0.1:{fed_doc['port']}"
        for wid in range(1, num_workers + 1):
            w_dir = tmp_path / f"worker-{merge_rule}-{wid}"
            w_proc, w_log = _spawn_test_proc(
                {
                    "kind": "worker",
                    "config": cfg,
                    "run_dir": str(w_dir),
                    "federated_config": {
                        "role": "worker",
                        "master": uri,
                        "node_id": wid,
                        "sync_every_steps": 2,
                        "merge_rule": merge_rule,
                    },
                },
                tmp_path,
                f"worker-{merge_rule}-{wid}",
                token=token,
            )
            worker_procs.append((w_proc, w_log, w_dir))

        _assert_proc_ok(master_proc, master_log, f"master-{merge_rule}", timeout=90.0)
        for wid, (w_proc, w_log, w_dir) in enumerate(worker_procs, start=1):
            _assert_proc_ok(w_proc, w_log, f"worker-{merge_rule}-{wid}", timeout=30.0)
            receipt = json.loads((w_dir / "worker_receipt.json").read_text(encoding="utf-8"))
            expected_kind = "weights" if merge_rule == "weight_average" else "delta"
            assert receipt["payload_kind"] == expected_kind
            assert receipt["sync_count"] >= 1

        manifest = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert manifest["federated"]["merge_rule"] == merge_rule
        assert manifest["federated"]["master_version"] >= 1
        assert manifest["federated"]["syncs"] >= num_workers

        if merge_rule in ("delayed_nesterov", "quorum_diloco"):
            ckpt_dir = Path(manifest["checkpoint_path"])
            outer_state = torch.load(ckpt_dir / "federated_outer.pt", map_location="cpu", weights_only=True)
            assert outer_state["rule"] == merge_rule
            assert len(outer_state.get("velocity", {})) > 0
    finally:
        _cleanup_procs(master_proc, *(p for p, _, _ in worker_procs))


# ==============================================================================
# 3. Worker Dropout Resilience (SIGKILL Worker 2 Mid-Run)
# ==============================================================================


@pytest.mark.heavy
def test_worker_dropout_resilience(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=20, batch_size=8, seed=29)
    master_dir = tmp_path / "master-dropout"
    w1_dir = tmp_path / "worker-dropout-1"
    w2_dir = tmp_path / "worker-dropout-2"
    token = "dropout-tok"

    master_proc, master_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": {
                "role": "master",
                "bind": "127.0.0.1:0",
                "warmup_steps": 1,
                "sync_every_steps": 2,
                "cooldown_steps": 1,
                "stop_on": "effective_steps",
                "merge_rule": "delta_sgd",
            },
            "checkpoint_every": 100,
            "wait_for_workers_at_step": 2,
            "wait_step": 1,
            "step_sleep": 0.1,
        },
        tmp_path,
        "master-dropout",
        token=token,
    )
    w1_proc = w2_proc = None
    try:
        fed_doc = _wait_for_federated_json(master_dir, master_proc, master_log, expected_pid=master_proc.pid)
        uri = f"tcp://127.0.0.1:{fed_doc['port']}"
        w1_proc, w1_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w1_dir),
                "federated_config": {"role": "worker", "master": uri, "node_id": 1, "sync_every_steps": 2},
            },
            tmp_path,
            "worker-dropout-1",
            token=token,
        )
        w2_proc, w2_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w2_dir),
                "federated_config": {"role": "worker", "master": uri, "node_id": 2, "sync_every_steps": 2},
            },
            tmp_path,
            "worker-dropout-2",
            token=token,
        )

        # Wait until both workers have registered, then abruptly kill Worker 2 mid-run!
        client = FederatedClient(uri, token=token, connect_timeout=5.0, sync_timeout=5.0)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if master_proc.poll() is not None:
                break
            try:
                st = client.status()
                if st.get("total_workers", 0) >= 2 and st.get("phase") == "active":
                    break
            except Exception:
                pass
            time.sleep(0.05)

        w2_proc.kill()
        w2_proc.wait(timeout=5.0)
        _close_proc_log(w2_proc)

        # Master and Worker 1 must complete cleanly despite Worker 2 dying mid-run.
        _assert_proc_ok(master_proc, master_log, "master-dropout", timeout=90.0)
        _assert_proc_ok(w1_proc, w1_log, "worker-dropout-1", timeout=30.0)

        manifest = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert manifest["federated"]["syncs"] >= 1
        r1 = json.loads((w1_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert r1["sync_count"] >= 1
    finally:
        procs = [p for p in (master_proc, w1_proc, w2_proc) if p is not None]
        _cleanup_procs(*procs)


# ==============================================================================
# 4. Dynamic Late-Joining Worker (Joins After Master version >= 1)
# ==============================================================================


@pytest.mark.heavy
def test_dynamic_late_joining_worker(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=36, batch_size=8, seed=37)
    master_dir = tmp_path / "master-late"
    w1_dir = tmp_path / "worker-late-1"
    w2_dir = tmp_path / "worker-late-2"
    token = "late-join-tok"

    master_proc, master_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": {
                "role": "master",
                "bind": "127.0.0.1:0",
                "warmup_steps": 1,
                "sync_every_steps": 2,
                "cooldown_steps": 1,
                "stop_on": "effective_steps",
                "merge_rule": "delta_sgd",
            },
            "checkpoint_every": 100,
            "wait_for_workers_at_step": 1,
            "wait_step": 1,
            "wait_total_workers": 2,
            "wait_min_syncs": 2,
            "wait_worker_id_synced": 2,
            "step_sleep": 0.15,
        },
        tmp_path,
        "master-late",
        token=token,
    )
    w1_proc = w2_proc = None
    try:
        fed_doc = _wait_for_federated_json(master_dir, master_proc, master_log, expected_pid=master_proc.pid)
        uri = f"tcp://127.0.0.1:{fed_doc['port']}"
        w1_proc, w1_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w1_dir),
                "federated_config": {"role": "worker", "master": uri, "node_id": 1, "sync_every_steps": 2},
            },
            tmp_path,
            "worker-late-1",
            token=token,
        )

        # Wait until Master has reached master_version >= 1 from Worker 1's merge.
        client = FederatedClient(uri, token=token, connect_timeout=5.0, sync_timeout=5.0)
        deadline = time.monotonic() + 30.0
        seen_version = 0
        while time.monotonic() < deadline:
            if master_proc.poll() is not None:
                break
            try:
                st = client.status()
                seen_version = int(st.get("master_version", 0))
                if seen_version >= 1:
                    break
            except Exception:
                pass
            time.sleep(0.05)
        assert seen_version >= 1, f"Master never reached version >= 1 before late joiner (saw {seen_version})"

        # Now spawn Worker 2 dynamically mid-run!
        w2_proc, w2_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w2_dir),
                "federated_config": {"role": "worker", "master": uri, "node_id": 2, "sync_every_steps": 2},
            },
            tmp_path,
            "worker-late-2",
            token=token,
        )

        _assert_proc_ok(master_proc, master_log, "master-late", timeout=90.0)
        _assert_proc_ok(w1_proc, w1_log, "worker-late-1", timeout=30.0)
        _assert_proc_ok(w2_proc, w2_log, "worker-late-2", timeout=30.0)

        manifest = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert manifest["federated"]["total_workers"] >= 2
        assert manifest["federated"]["master_version"] >= 2
        r2 = json.loads((w2_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert r2["worker_id"] == 2
        assert r2["sync_count"] >= 1
    finally:
        procs = [p for p in (master_proc, w1_proc, w2_proc) if p is not None]
        _cleanup_procs(*procs)


# ==============================================================================
# 5. Master Checkpoint & resume_federated_master Continuity
# ==============================================================================


@pytest.mark.heavy
def test_master_checkpoint_and_resume_continuity(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=44, batch_size=8, seed=41)
    master_dir = tmp_path / "master-resume"
    w1_dir = tmp_path / "worker-resume-1"
    w2_dir = tmp_path / "worker-resume-2"
    token = "resume-tok"

    master_fed = {
        "role": "master",
        "bind": "127.0.0.1:0",
        "warmup_steps": 2,
        "sync_every_steps": 2,
        "cooldown_steps": 1,
        "stop_on": "effective_steps",
        "merge_rule": "delayed_nesterov",
        "outer_lr": 0.4,
        "outer_momentum": 0.9,
    }

    # Attempt 1: stop after 5 Master updates (after warmup + at least 1 worker merge).
    m1_proc, m1_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": master_fed,
            "checkpoint_every": 3,
            "stop_after_steps": 5,
            "wait_for_workers_at_step": 1,
            "wait_step": 1,
            "step_sleep": 0.1,
        },
        tmp_path,
        "master-resume-1",
        token=token,
    )
    w1_proc = None
    try:
        fed_doc1 = _wait_for_federated_json(master_dir, m1_proc, m1_log, expected_pid=m1_proc.pid)
        uri1 = f"tcp://127.0.0.1:{fed_doc1['port']}"
        w1_proc, w1_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w1_dir),
                "federated_config": {
                    "role": "worker",
                    "master": uri1,
                    "node_id": 1,
                    "sync_every_steps": 2,
                    "merge_rule": "delayed_nesterov",
                    "reconnect_max_seconds": 0.0,
                },
            },
            tmp_path,
            "worker-resume-1",
            token=token,
        )
        _assert_proc_ok(m1_proc, m1_log, "master-resume-1", timeout=90.0)
        _assert_proc_ok(w1_proc, w1_log, "worker-resume-1", timeout=30.0)
    finally:
        _cleanup_procs(*(p for p in (m1_proc, w1_proc) if p is not None))

    manifest1 = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest1["status"] == "stopped"
    assert manifest1["steps"] == 5
    ckpt_dir = Path(manifest1["checkpoint_path"])
    saved_fed = json.loads((ckpt_dir / "federated_state.json").read_text(encoding="utf-8"))
    saved_outer = torch.load(ckpt_dir / "federated_outer.pt", map_location="cpu", weights_only=True)
    assert saved_fed["master_version"] >= 1
    assert saved_fed["federated_merged_steps"] >= 2
    assert saved_outer["rule"] == "delayed_nesterov"
    assert len(saved_outer["velocity"]) > 0
    saved_vel_norm = sum(float(v.pow(2).sum().item()) for v in saved_outer["velocity"].values())
    assert saved_vel_norm > 0.0

    # Attempt 2: resume Master — must skip completed warmup, preserve version & momentum, and finish!
    m2_proc, m2_log = _spawn_test_proc(
        {
            "kind": "resume_master",
            "config": None,
            "run_dir": str(master_dir),
            "federated_config": master_fed,
            "checkpoint_every": 10,
            "wait_for_workers_at_step": 1,
            "wait_step": 6,
            "wait_min_syncs": saved_fed["syncs_applied"] + 1,
            "step_sleep": 0.1,
        },
        tmp_path,
        "master-resume-2",
        token=token,
    )
    w2_proc = None
    try:
        fed_doc2 = _wait_for_federated_json(master_dir, m2_proc, m2_log, expected_pid=m2_proc.pid)
        # Skipped completed warmup immediately upon resume!
        assert fed_doc2["phase"] == "active"
        uri2 = f"tcp://127.0.0.1:{fed_doc2['port']}"
        w2_proc, w2_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(w2_dir),
                "federated_config": {
                    "role": "worker",
                    "master": uri2,
                    "node_id": 1,
                    "sync_every_steps": 2,
                    "merge_rule": "delayed_nesterov",
                },
            },
            tmp_path,
            "worker-resume-2",
            token=token,
        )
        _assert_proc_ok(m2_proc, m2_log, "master-resume-2", timeout=90.0)
        _assert_proc_ok(w2_proc, w2_log, "worker-resume-2", timeout=30.0)
    finally:
        _cleanup_procs(*(p for p in (m2_proc, w2_proc) if p is not None))

    manifest2 = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["status"] == "complete"
    assert manifest2["attempt_index"] == 2
    assert manifest2["federated"]["master_version"] > saved_fed["master_version"]
    assert manifest2["federated"]["merged_worker_steps"] > saved_fed["federated_merged_steps"]


# ==============================================================================
# 6. Hierarchical Megacluster Island Test (2-rank CPU Gloo Master + 1-rank Worker)
# ==============================================================================


@pytest.mark.heavy
def test_hierarchical_replicated_master_and_single_worker(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=16, batch_size=8, seed=47)
    master_dir = tmp_path / "master-replicated"
    worker_dir = tmp_path / "worker-single"
    token = "megacluster-tok"

    replicated_profile = {
        "schema_version": 1,
        "execution": {
            "name": "cpu-replicated-gloo",
            "world_size": 2,
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": 2,
            "accumulation_steps": 1,
        },
        "preflight": {
            "timeout": 60.0,
            "collective_timeout": 30.0,
        },
    }
    master_proc, master_log = _spawn_test_proc(
        {
            "kind": "master",
            "config": cfg,
            "run_dir": str(master_dir),
            "federated_config": {
                "role": "master",
                "bind": "127.0.0.1:0",
                "warmup_steps": 1,
                "sync_every_steps": 2,
                "cooldown_steps": 1,
                "stop_on": "effective_steps",
                "merge_rule": "delta_sgd",
                "outer_lr": 0.5,
            },
            "inner_profile": replicated_profile,
            "checkpoint_every": 100,
            "wait_for_workers_at_step": 1,
            "wait_step": 1,
            "wait_min_syncs": 1,
            "step_sleep": 0.08,
        },
        tmp_path,
        "master-replicated",
        token=token,
    )
    worker_proc = None
    try:
        fed_doc = _wait_for_federated_json(
            master_dir,
            master_proc,
            master_log,
            expected_pid=master_proc.pid,
            timeout=45.0,
        )
        uri = f"tcp://127.0.0.1:{fed_doc['port']}"
        assert fed_doc["excluded_frozen_bytes"] > 30_000

        worker_proc, worker_log = _spawn_test_proc(
            {
                "kind": "worker",
                "config": cfg,
                "run_dir": str(worker_dir),
                "federated_config": {
                    "role": "worker",
                    "master": uri,
                    "node_id": 1,
                    "sync_every_steps": 2,
                    "merge_rule": "delta_sgd",
                },
            },
            tmp_path,
            "worker-single",
            token=token,
        )

        _assert_proc_ok(master_proc, master_log, "master-replicated", timeout=120.0)
        _assert_proc_ok(worker_proc, worker_log, "worker-single", timeout=30.0)

        manifest = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert manifest["execution"]["name"] == "cpu-replicated-gloo"
        assert manifest["execution"]["world_size"] == 2
        # Master's fed-apply calls trainer._assert_replicas('federated apply') on every merge,
        # and final distributed checkpoint also asserts bitwise replica equality across both ranks.
        assert manifest["federated"]["master_version"] >= 1
        assert manifest["federated"]["syncs"] >= 1
        assert manifest["federated"]["excluded_frozen_bytes"] > 30_000

        receipt = json.loads((worker_dir / "worker_receipt.json").read_text(encoding="utf-8"))
        assert receipt["sync_count"] >= 1
        assert receipt["frozen_sha256"] == fed_doc["frozen_sha256"]
        assert Path(manifest["bundle_path"]).is_file()
    finally:
        _cleanup_procs(*(p for p in (master_proc, worker_proc) if p is not None))


# ==============================================================================
# 7. LocalFederatedLauncher End-to-End Test (Real PIDs + Zero Orphans)
# ==============================================================================


@pytest.mark.heavy
def test_local_federated_launcher_end_to_end(tmp_path: Path) -> None:
    cfg = _make_v18_config(steps=220, batch_size=8, seed=53)
    run_dir = tmp_path / "local-fed-run"
    fed_cfg = FederatedConfig(
        role="local",
        islands=("cpu", "cpu"),
        warmup_steps=80,
        sync_every_steps=4,
        cooldown_steps=2,
        stop_on="effective_steps",
        merge_rule="delta_sgd",
        outer_lr=0.5,
        fail_on_worker_error=True,
    )

    result = run_federated_local(
        cfg,
        run_dir,
        federated_config=fed_cfg,
        checkpoint_every=500,
        preview_every=0,
    )

    assert result["status"] == "complete"
    local_meta = result["local_federated"]
    assert local_meta["islands"] == ["cpu", "cpu"]
    assert local_meta["master_returncode"] == 0
    assert local_meta["worker_returncodes"] == [0]
    assert local_meta["uri"].startswith("tcp://127.0.0.1:")

    # Distinct real OS subprocess PIDs (Master, Worker, and Launcher parent).
    parent_pid = os.getpid()
    master_pid = local_meta["master_pid"]
    worker_pids = local_meta["worker_pids"]
    assert len(worker_pids) == 1
    assert len({parent_pid, master_pid, *worker_pids}) == 3

    # Zero orphan processes remain alive after run_federated_local returns.
    for pid in (master_pid, *worker_pids):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    # Ephemeral bearer token must NEVER be written to disk in launch specs or manifests.
    for path in (
        run_dir / "federated.json",
        run_dir / "manifest.json",
        run_dir / ".federated-launch" / "master.json",
        run_dir / ".federated-launch" / "worker-1.json",
        run_dir / "federated-workers" / "worker-1" / "worker_receipt.json",
    ):
        assert path.is_file(), f"Missing expected artifact: {path}"
        doc = json.loads(path.read_text(encoding="utf-8"))
        if "federated_config" in doc:
            assert doc["federated_config"].get("token") is None
        assert "token" not in doc or doc["token"] is None

    assert result["federated"]["excluded_frozen_bytes"] > 30_000
    assert result["federated"]["master_version"] >= 1
    assert result["federated"]["syncs"] >= 1
    assert len(local_meta["worker_receipts"]) == 1
    assert local_meta["worker_receipts"][0]["excluded_frozen_bytes"] > 30_000
    assert local_meta["worker_receipts"][0]["sync_count"] >= 1


def test_replicated_gloo_island_shm_ipc_and_reverse_apply_parity(tmp_path: Path) -> None:
    """Verify CPU Gloo ReplicatedIsland uses /dev/shm IPC when available, computes fed-reverse-apply with exact math and untouched prior rows, and cleans up /dev/shm on shutdown."""
    from hypergan.federated.island import ReplicatedIsland
    from hypergan.federated.state import compute_reverse_merge_tensors
    from hypergan.run_controller import AttemptContext

    cfg = _make_v18_config(steps=10, batch_size=8, seed=67)
    profile = {
        "schema_version": 1,
        "execution": {
            "name": "cpu-replicated-gloo",
            "world_size": 2,
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": 2,
            "accumulation_steps": 1,
        },
        "aggregation": {
            "strategy": "parameter_average",
            "sync_every_steps": 4,
        },
    }
    run_dir = tmp_path / "gloo-reverse-run"
    attempt_dir = run_dir / "attempts" / "0001-rev"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    island = ReplicatedIsland.from_config(cfg, profile)
    ctx = AttemptContext(
        run_id="run-gloo-rev",
        attempt_id="0001-rev",
        attempt_index=1,
        run_dir=run_dir,
        attempt_dir=attempt_dir,
    )
    island.execution.configure_attempt(ctx, preview_every=0, on_event=None)
    ipc_dir_created: Path | None = None
    try:
        island.start()
        spec = island.state_spec
        ipc_dir_created = island.execution._fed_ipc_dir
        if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK | os.X_OK):
            assert ipc_dir_created is not None
            assert str(ipc_dir_created).startswith("/dev/shm/hypergan-fed-ipc-")
            assert ipc_dir_created.is_dir()

        island.update()
        snap_state = island.extract_trainable_state(include_optimizer=False, include_ema=True)
        island.update()
        island.update()
        cur_state = island.extract_trainable_state(include_optimizer=False, include_ema=True)

        master_state = snap_state.clone()
        for k in spec.canonical_trainable_param_keys:
            master_state.params[k] = snap_state.params[k] + 0.05

        expected = compute_reverse_merge_tensors(
            cur_state.params,
            snap_state.params,
            master_state.params,
            spec,
            alpha=0.5,
        )
        island.apply_reverse_merge(
            master_state,
            snap_state,
            alpha=0.5,
            sync_step=3,
            sync_optimizer_mode="local",
            apply_ema=True,
        )
        applied = island.extract_trainable_state(include_optimizer=False, include_ema=False)
        for k in spec.canonical_trainable_param_keys:
            assert torch.allclose(applied.params[k], expected[k], atol=1e-5)
        if "prior.z" in spec.prior_particle_keys:
            changed = (cur_state.params["prior.z"] != snap_state.params["prior.z"]).any(dim=-1)
            untouched = torch.nonzero(~changed, as_tuple=False).reshape(-1)
            if untouched.numel() > 0:
                assert torch.equal(
                    applied.params["prior.z"][untouched],
                    master_state.params["prior.z"][untouched],
                )
        cu = island.update()
        assert cu.step == 4
    finally:
        island.shutdown()

    if ipc_dir_created is not None:
        assert not ipc_dir_created.exists()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_run-test-proc":
        raise SystemExit(_child_entrypoint(sys.argv[2]))
