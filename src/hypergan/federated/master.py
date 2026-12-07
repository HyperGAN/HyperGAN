"""Federated Master execution adapter, factory, and train/resume entrypoints.

Wraps either a ``SingleDeviceIsland`` (single GPU / CPU) or a ``ReplicatedIsland``
(multi-GPU NCCL or multi-node Gloo/NCCL megacluster island) behind HyperGAN's
standard ``run_controller.Execution`` contract while hosting the asynchronous
zero-pickle TCP ``FederatedCoordinatorServer``.
"""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import json
import os
from pathlib import Path
import time
from typing import Any
import uuid

import torch

from ..config import config_values, load_config, resolve_config
from ..metrics import validate_update_scalars
from ..previews import sample_name
from ..run_controller import CompletedUpdate
from ..run_state import atomic_json
from .config import (
    DEFAULT_MASTER_BIND,
    DEFAULT_TOKEN_ENV,
    FederatedConfig,
    resolve_federated_config,
)
from .island import ReplicatedIsland, SingleDeviceIsland
from .merge import (
    FederatedMergeRule,
    MergeOutcome,
    QuorumDiLoCoMergeRule,
    WorkerSubmission,
    create_federated_merge_rule,
)
from .state import TrainableDelta, TrainableState
from .transport import FederatedCoordinatorServer, PendingSync


def _normalize_master_federated_config(federated_config: FederatedConfig | Mapping[str, Any]) -> FederatedConfig:
    if isinstance(federated_config, Mapping):
        resolved = resolve_federated_config(dict(federated_config))
        if resolved is None:
            raise ValueError("federated_config must specify a valid federated configuration")
        cfg = resolved
    elif isinstance(federated_config, FederatedConfig):
        cfg = federated_config
    else:
        raise ValueError(
            f"federated_config must be a FederatedConfig or mapping, got {type(federated_config).__name__}"
        )

    if cfg.role == "worker":
        raise ValueError("FederatedMasterExecution requires role 'master' or 'local', not 'worker'")

    updates: dict[str, Any] = {}
    if cfg.bind is None:
        updates["bind"] = DEFAULT_MASTER_BIND
    if cfg.token is None:
        env_token = os.environ.get(DEFAULT_TOKEN_ENV)
        if env_token and env_token.strip():
            updates["token"] = env_token
    if updates:
        cfg = dataclasses.replace(cfg, **updates)
    return cfg


def _resolve_inner_profile(inner_profile: Any, config: Mapping[str, Any]) -> dict[str, Any] | None:
    if inner_profile is None:
        return None
    if isinstance(inner_profile, str) and inner_profile == "cpu-single":
        return None
    if isinstance(inner_profile, Mapping):
        exec_tbl = inner_profile.get("execution")
        if isinstance(exec_tbl, Mapping) and exec_tbl.get("name") == "cpu-single":
            return None
    from ..replicated_execution import _profile as resolve_replicated_profile

    return resolve_replicated_profile(inner_profile, config)


def _atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _unpack_worker_payload(pending: PendingSync) -> tuple[TrainableDelta | TrainableState | None, str]:
    raw = pending.payload
    if not isinstance(raw, Mapping):
        return None, f"invalid_payload: expected mapping, got {type(raw).__name__}"
    try:
        if pending.payload_kind == "delta":
            return TrainableDelta.from_wire_dict(raw), ""
        if pending.payload_kind == "weights":
            return TrainableState.from_wire_dict(raw), ""
        return None, f"unsupported_payload_kind: {pending.payload_kind!r}"
    except Exception as exc:
        return None, f"malformed_payload: {type(exc).__name__}: {exc}"


class FederatedMasterExecution:
    """``run_controller.Execution`` adapter driving a federated Master island."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        federated_config: FederatedConfig | Mapping[str, Any],
        inner_profile: Any = None,
        service_policy: dict[str, Any] | None = None,
        run_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self._federated_config = _normalize_master_federated_config(federated_config)
        self._resolved_inner_profile = _resolve_inner_profile(inner_profile, config)
        self._service_policy = service_policy
        self._run_dir: Path | None = Path(run_dir).resolve() if run_dir is not None else None

        if self._resolved_inner_profile is None:
            from ..single_execution import SingleProcessExecution

            self._inner_execution: Any = SingleProcessExecution(config)
            self._island: SingleDeviceIsland | ReplicatedIsland = SingleDeviceIsland(self._inner_execution)
            # Match native single-device controller contract: configure_attempt must be None.
            self.configure_attempt = None
        else:
            from ..replicated_execution import ReplicatedExecution

            self._inner_execution = ReplicatedExecution(
                config,
                self._resolved_inner_profile,
                service_policy=service_policy,
            )
            self._island = ReplicatedIsland(self._inner_execution)
            self.profile = self._resolved_inner_profile
            self.configure_attempt = self._configure_attempt_impl

        self.supports_elastic_resume = getattr(self._inner_execution, "supports_elastic_resume", True)
        self._merge_rule: FederatedMergeRule = create_federated_merge_rule(self._federated_config)
        self._coordinator: FederatedCoordinatorServer | None = None
        self._info: dict[str, Any] | None = None

        self._target_steps: int = int(config["training"]["steps"])
        self._master_version: int = 0
        self._federated_merged_steps: int = 0
        self._syncs_applied: int = 0
        self._syncs_rejected: int = 0
        self._last_staleness: float = 0.0
        self._phase: str = "warmup"
        self._cooldown_remaining: int = 0
        self._restored_federated: bool = False
        self._quorum_pending_syncs: list[PendingSync] = []
        self._closed: bool = False
        self.training_complete: bool = False

    @property
    def island(self) -> SingleDeviceIsland | ReplicatedIsland:
        return self._island

    @property
    def coordinator(self) -> FederatedCoordinatorServer | None:
        return self._coordinator

    @property
    def merge_rule(self) -> FederatedMergeRule:
        return self._merge_rule

    @property
    def federated_config(self) -> FederatedConfig:
        return self._federated_config

    def _configure_attempt_impl(self, context: Any, *, preview_every: Any, on_event: Any) -> dict[str, Any]:
        self._run_dir = Path(context.run_dir).resolve()
        return self._inner_execution.configure_attempt(
            context,
            preview_every=preview_every,
            on_event=on_event,
        )

    def environment(self) -> dict[str, Any]:
        return self._inner_execution.environment()

    def _current_step(self) -> int:
        return int(self._island.step)

    def _extract_master_snapshot(self) -> TrainableState:
        include_opt = self._federated_config.sync_optimizer_state in ("merge", "master")
        include_ema = self._federated_config.ema_mode == "merge"
        return self._island.extract_trainable_state(
            base_buffers=None,
            include_optimizer=include_opt,
            include_ema=include_ema,
        )

    def _write_federated_json(self) -> None:
        if self._run_dir is None or self._coordinator is None or self._info is None:
            return
        host, port = self._coordinator.bound_address
        doc = {
            "role": "master",
            "bind": self._federated_config.bind or DEFAULT_MASTER_BIND,
            "host": host,
            "port": int(port),
            "uri": self._coordinator.uri,
            "phase": self._phase,
            "config_sha256": self._info["config_sha256"],
            "frozen_sha256": self._info["frozen_sha256"],
            "trainable_bytes": int(self._info["trainable_bytes"]),
            "excluded_frozen_bytes": int(self._info["excluded_frozen_bytes"]),
            "pid": os.getpid(),
        }
        atomic_json(self._run_dir / "federated.json", doc)

    def _flush_or_cancel_quorum_buffer(self, master_step: int, *, flush_valid: bool) -> None:
        if not self._quorum_pending_syncs:
            return
        buffered = list(self._quorum_pending_syncs)
        if flush_valid and isinstance(self._merge_rule, QuorumDiLoCoMergeRule) and self._merge_rule.pending_count > 0:
            master_state = self._extract_master_snapshot()
            outcome = self._merge_rule.flush(
                master_state,
                self._island.state_spec,
                master_version=self._master_version,
            )
            self._quorum_pending_syncs.clear()
            if outcome.accepted and outcome.new_state is not None:
                self._commit_merge_outcome(outcome, buffered, master_step)
                return
        self._quorum_pending_syncs.clear()
        if isinstance(self._merge_rule, QuorumDiLoCoMergeRule):
            self._merge_rule._pending.clear()
        if self._coordinator is not None:
            eff_steps = master_step + self._federated_merged_steps
            for pending in buffered:
                if not pending.reply_event.is_set():
                    self._coordinator.complete_sync(
                        pending,
                        merge_status="phase_ended",
                        master_version=self._master_version,
                        master_step=master_step,
                        effective_steps=eff_steps,
                        phase=self._phase,
                        reply_state_payload=None,
                    )

    def _commit_merge_outcome(
        self,
        outcome: MergeOutcome,
        batch: list[PendingSync],
        master_step: int,
    ) -> tuple[TrainableState, dict[str, Any]]:
        assert outcome.new_state is not None
        assert self._coordinator is not None
        self._island.apply_trainable_state(
            outcome.new_state,
            sync_step=None,
            sync_optimizer_mode=self._federated_config.sync_optimizer_state,
            apply_ema=(self._federated_config.ema_mode == "merge"),
        )
        self._master_version += 1
        self._federated_merged_steps += int(outcome.merged_steps)
        self._syncs_applied += len(batch)
        if outcome.staleness_values:
            self._last_staleness = float(sum(outcome.staleness_values) / len(outcome.staleness_values))

        eff_steps = master_step + self._federated_merged_steps
        new_wire = outcome.new_state.to_wire_dict()
        self._coordinator.update_snapshot(self._master_version, master_step, eff_steps, new_wire)
        for pending in batch:
            self._coordinator.complete_sync(
                pending,
                merge_status="merged",
                master_version=self._master_version,
                master_step=master_step,
                effective_steps=eff_steps,
                reply_state_payload=new_wire,
            )
        return outcome.new_state, new_wire

    def _drain_and_merge(self, master_step: int) -> None:
        if self._coordinator is None:
            return
        cfg = self._federated_config
        is_quorum_rule = isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
        quorum_size = max(1, int(cfg.quorum)) if is_quorum_rule else 1
        grace_seconds = float(cfg.quorum_grace_seconds) if is_quorum_rule else 0.0

        now = time.monotonic()
        buffered_grace_expired = (
            is_quorum_rule
            and bool(self._quorum_pending_syncs)
            and (now - self._quorum_pending_syncs[0].enqueued_at) >= grace_seconds
        )
        needed = 1 if (not is_quorum_rule or buffered_grace_expired) else max(1, quorum_size - len(self._quorum_pending_syncs))
        drained = self._coordinator.drain_pending(quorum=needed, grace_seconds=grace_seconds)

        if not drained and not buffered_grace_expired:
            return

        master_state = self._extract_master_snapshot()
        master_wire: dict[str, Any] | None = None
        spec = self._island.state_spec

        for pending in drained:
            payload_obj, parse_err = _unpack_worker_payload(pending)
            if payload_obj is None:
                self._syncs_rejected += 1
                if master_wire is None:
                    master_wire = master_state.to_wire_dict()
                eff_steps = master_step + self._federated_merged_steps
                self._coordinator.complete_sync(
                    pending,
                    merge_status=f"rejected:{parse_err}",
                    master_version=self._master_version,
                    master_step=master_step,
                    effective_steps=eff_steps,
                    reply_state_payload=master_wire,
                )
                continue

            submission = WorkerSubmission(
                worker_id=pending.worker_id,
                base_version=pending.base_version,
                local_steps=pending.local_steps,
                payload_kind=pending.payload_kind,
                payload=payload_obj,
                received_at=pending.enqueued_at,
            )
            outcome = self._merge_rule.merge(
                master_state,
                submission,
                spec=spec,
                master_version=self._master_version,
            )

            if not outcome.accepted:
                self._syncs_rejected += 1
                if master_wire is None:
                    master_wire = master_state.to_wire_dict()
                eff_steps = master_step + self._federated_merged_steps
                reason = outcome.reason if outcome.reason.startswith("rejected") else f"rejected:{outcome.reason}"
                self._coordinator.complete_sync(
                    pending,
                    merge_status=reason,
                    master_version=self._master_version,
                    master_step=master_step,
                    effective_steps=eff_steps,
                    reply_state_payload=master_wire,
                )
                continue

            if outcome.new_state is None:
                # Buffered inside QuorumDiLoCoMergeRule until quorum or grace timeout.
                self._quorum_pending_syncs.append(pending)
                continue

            batch = [*self._quorum_pending_syncs, pending]
            self._quorum_pending_syncs.clear()
            master_state, master_wire = self._commit_merge_outcome(outcome, batch, master_step)

        if is_quorum_rule and self._quorum_pending_syncs:
            oldest_wait = time.monotonic() - self._quorum_pending_syncs[0].enqueued_at
            if oldest_wait >= grace_seconds:
                assert isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
                outcome = self._merge_rule.flush(
                    master_state,
                    spec,
                    master_version=self._master_version,
                )
                batch = list(self._quorum_pending_syncs)
                self._quorum_pending_syncs.clear()
                if outcome.accepted and outcome.new_state is not None:
                    self._commit_merge_outcome(outcome, batch, master_step)

    def start(self) -> Any:
        exec_info = self._island.start()
        self._info = self._island.federated_info()

        master_step = self._current_step()
        effective_steps = master_step + self._federated_merged_steps
        cfg = self._federated_config
        progress = effective_steps if cfg.stop_on == "effective_steps" else master_step

        if progress >= self._target_steps and not (self._restored_federated and self._phase == "cooldown" and self._cooldown_remaining > 0):
            self._phase = "stopped"
            self.training_complete = True
        elif self._restored_federated and self._phase == "cooldown":
            if self._cooldown_remaining <= 0 or master_step >= self._target_steps:
                self._phase = "stopped"
                self.training_complete = True
        elif master_step >= cfg.warmup_steps:
            if cfg.cooldown_steps > 0 and progress >= self._target_steps - cfg.cooldown_steps:
                if master_step >= self._target_steps:
                    self._phase = "stopped"
                    self.training_complete = True
                else:
                    self._phase = "cooldown"
                    self._cooldown_remaining = int(cfg.cooldown_steps)
            else:
                self._phase = "active"
        else:
            self._phase = "warmup"

        initial_coord_phase = self._phase if self._phase in ("warmup", "cooldown", "stopped") else "warmup"
        self._coordinator = FederatedCoordinatorServer(
            bind=cfg.bind or DEFAULT_MASTER_BIND,
            config_sha256=self._info["config_sha256"],
            frozen_sha256=self._info["frozen_sha256"],
            token=cfg.token,
            initial_phase=initial_coord_phase,
            max_payload_bytes=cfg.max_payload_bytes,
            sync_timeout=cfg.sync_timeout,
        )
        self._coordinator.start()

        if self._phase == "active":
            v0 = self._extract_master_snapshot()
            self._coordinator.publish_active(
                self._master_version,
                master_step,
                effective_steps,
                v0.to_wire_dict(),
            )
        elif self._phase in ("cooldown", "stopped"):
            self._coordinator.set_phase(self._phase)

        self._write_federated_json()
        return exec_info

    def restore(
        self,
        run_dir: str | Path,
        checkpoint: Any,
        run_id: str,
        config_sha256: str,
        *,
        allow_dependency_change: bool = False,
    ) -> Any:
        self._run_dir = Path(run_dir).resolve()
        if allow_dependency_change:
            restored = self._inner_execution.restore(
                run_dir,
                checkpoint,
                run_id,
                config_sha256,
                allow_dependency_change=True,
            )
        else:
            restored = self._inner_execution.restore(run_dir, checkpoint, run_id, config_sha256)

        ckpt_dir = Path(restored.checkpoint_path)
        fed_state_path = ckpt_dir / "federated_state.json"
        if fed_state_path.is_file():
            raw = json.loads(fed_state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid federated_state.json in {ckpt_dir}")
            self._master_version = max(0, int(raw.get("master_version", 0)))
            self._federated_merged_steps = max(0, int(raw.get("federated_merged_steps", 0)))
            self._syncs_applied = max(0, int(raw.get("syncs_applied", 0)))
            self._syncs_rejected = max(0, int(raw.get("syncs_rejected", 0)))
            self._last_staleness = float(raw.get("last_staleness", 0.0))
            saved_phase = str(raw.get("phase", "warmup"))
            if saved_phase in ("warmup", "active", "cooldown", "stopped"):
                self._phase = saved_phase
            self._cooldown_remaining = max(0, int(raw.get("cooldown_remaining", 0)))
            self._restored_federated = True

        outer_path = ckpt_dir / "federated_outer.pt"
        if outer_path.is_file():
            outer_state = torch.load(outer_path, map_location="cpu", weights_only=True)
            if isinstance(outer_state, dict) and outer_state.get("rule") in (None, self._merge_rule.name):
                self._merge_rule.load_state_dict(outer_state)

        return restored

    def update(self) -> CompletedUpdate:
        completed = self._island.update()
        master_step = int(completed.step)
        cfg = self._federated_config

        if self._phase == "warmup":
            effective_steps = master_step + self._federated_merged_steps
            progress = effective_steps if cfg.stop_on == "effective_steps" else master_step
            if progress >= self._target_steps:
                self._phase = "stopped"
                self.training_complete = True
                if self._coordinator is not None:
                    self._coordinator.set_phase("stopped")
                self._write_federated_json()
            elif master_step >= cfg.warmup_steps:
                if cfg.cooldown_steps > 0 and progress >= self._target_steps - cfg.cooldown_steps:
                    if master_step >= self._target_steps:
                        self._phase = "stopped"
                        self.training_complete = True
                        if self._coordinator is not None:
                            self._coordinator.set_phase("stopped")
                    else:
                        self._phase = "cooldown"
                        self._cooldown_remaining = int(cfg.cooldown_steps)
                        if self._coordinator is not None:
                            self._coordinator.set_phase("cooldown")
                else:
                    v0 = self._extract_master_snapshot()
                    self._phase = "active"
                    if self._coordinator is not None:
                        self._coordinator.publish_active(
                            self._master_version,
                            master_step,
                            effective_steps,
                            v0.to_wire_dict(),
                        )
                self._write_federated_json()
        elif self._phase == "active":
            self._drain_and_merge(master_step)
            effective_steps = master_step + self._federated_merged_steps
            progress = effective_steps if cfg.stop_on == "effective_steps" else master_step
            if progress >= self._target_steps - cfg.cooldown_steps:
                self._flush_or_cancel_quorum_buffer(master_step, flush_valid=True)
                effective_steps = master_step + self._federated_merged_steps
                if cfg.cooldown_steps > 0 and master_step < self._target_steps:
                    self._phase = "cooldown"
                    self._cooldown_remaining = int(cfg.cooldown_steps)
                    if self._coordinator is not None:
                        self._coordinator.set_phase("cooldown")
                else:
                    self._phase = "stopped"
                    self.training_complete = True
                    if self._coordinator is not None:
                        self._coordinator.set_phase("stopped")
                self._write_federated_json()
        elif self._phase == "cooldown":
            self._cooldown_remaining -= 1
            if self._cooldown_remaining <= 0 or master_step >= self._target_steps:
                self._phase = "stopped"
                self.training_complete = True
                if self._coordinator is not None:
                    self._coordinator.set_phase("stopped")
                self._write_federated_json()

        coord_stats = self._coordinator.status_snapshot() if self._coordinator is not None else {}
        effective_steps = master_step + self._federated_merged_steps
        merged_metrics = dict(completed.metrics)
        merged_metrics.update(
            {
                "federated/version": int(self._master_version),
                "federated/syncs": int(self._syncs_applied),
                "federated/effective_steps": int(effective_steps),
                "federated/merged_worker_steps": int(self._federated_merged_steps),
                "federated/active_workers": int(coord_stats.get("active_workers", 0)),
                "federated/staleness": float(self._last_staleness),
                "federated/wire_mb_in": float(coord_stats.get("bytes_in", 0)) / (1024.0 * 1024.0),
                "federated/wire_mb_out": float(coord_stats.get("bytes_out", 0)) / (1024.0 * 1024.0),
                "federated/rejected": int(self._syncs_rejected),
            }
        )
        validate_update_scalars(merged_metrics, len(self.config["objectives"]))
        return CompletedUpdate(
            step=completed.step,
            metrics=merged_metrics,
            estimated_flops=completed.estimated_flops,
        )

    def checkpoint(self, run_dir: str | Path, metadata: dict[str, Any]) -> Path:
        ckpt_path = Path(self._inner_execution.checkpoint(run_dir, metadata))
        outer_state = self._merge_rule.state_dict()
        outer_path = ckpt_path / "federated_outer.pt"
        _atomic_torch_save(outer_path, outer_state)
        fed_state = {
            "schema_version": 1,
            "master_version": int(self._master_version),
            "master_step": int(self._current_step()),
            "federated_merged_steps": int(self._federated_merged_steps),
            "syncs_applied": int(self._syncs_applied),
            "syncs_rejected": int(self._syncs_rejected),
            "last_staleness": float(self._last_staleness),
            "phase": self._phase,
            "cooldown_remaining": int(self._cooldown_remaining),
            "merge_rule": self._merge_rule.name,
            "has_outer_state": True,
        }
        atomic_json(ckpt_path / "federated_state.json", fed_state)
        return ckpt_path

    def federated_manifest_summary(self) -> dict[str, Any]:
        coord_stats = self._coordinator.status_snapshot() if self._coordinator is not None else {}
        master_step = self._current_step()
        uri = None
        if self._coordinator is not None and self._coordinator._bound_address is not None:
            uri = self._coordinator.uri
        return {
            "role": "master",
            "phase": self._phase,
            "merge_rule": self._federated_config.merge_rule,
            "stop_on": self._federated_config.stop_on,
            "warmup_steps": int(self._federated_config.warmup_steps),
            "sync_every_steps": int(self._federated_config.sync_every_steps),
            "stagger_offset": int(self._federated_config.stagger_offset),
            "cooldown_steps": int(self._federated_config.cooldown_steps),
            "master_version": int(self._master_version),
            "master_step": int(master_step),
            "merged_worker_steps": int(self._federated_merged_steps),
            "effective_steps": int(master_step + self._federated_merged_steps),
            "syncs": int(self._syncs_applied),
            "rejected": int(self._syncs_rejected),
            "active_workers": int(coord_stats.get("active_workers", 0)),
            "total_workers": int(coord_stats.get("total_workers", 0)),
            "bytes_in": int(coord_stats.get("bytes_in", 0)),
            "bytes_out": int(coord_stats.get("bytes_out", 0)),
            "trainable_bytes": int((self._info or {}).get("trainable_bytes", 0)),
            "excluded_frozen_bytes": int((self._info or {}).get("excluded_frozen_bytes", 0)),
            "config_sha256": (self._info or {}).get("config_sha256"),
            "frozen_sha256": (self._info or {}).get("frozen_sha256"),
            "uri": uri,
        }

    # --- Delegation of remaining Execution protocol & optional hooks ---

    def preview(self, run_dir: str | Path, identity: dict[str, Any], *, keep: int) -> Any:
        return self._inner_execution.preview(run_dir, identity, keep=keep)

    @property
    def preview_busy(self) -> bool:
        return bool(getattr(self._inner_execution, "preview_busy", False))

    def poll_preview(self, *, wait: bool = False) -> Any:
        fn = getattr(self._inner_execution, "poll_preview", None)
        return fn(wait=wait) if callable(fn) else None

    def close_previews(self) -> Any:
        fn = getattr(self._inner_execution, "close_previews", None)
        return fn() if callable(fn) else None

    def abort_previews(self) -> Any:
        fn = getattr(self._inner_execution, "abort_previews", None)
        return fn() if callable(fn) else False

    def evaluation_snapshot(self, run_dir: str | Path, identity: dict[str, Any]) -> Any:
        return self._inner_execution.evaluation_snapshot(run_dir, identity)

    def release_evaluation_memory(self) -> None:
        fn = getattr(self._inner_execution, "release_evaluation_memory", None)
        if callable(fn):
            fn()

    @property
    def inference_available(self) -> bool:
        return bool(self._inner_execution.inference_available)

    def inference(self, bundle_dir: str | Path, identity: dict[str, Any]) -> Any:
        return self._inner_execution.inference(bundle_dir, identity)

    def observe(self, callback: Any, event: dict[str, Any]) -> Any:
        return self._inner_execution.observe(callback, event)

    def set_observation_stop(self, stop_requested: Any) -> None:
        fn = getattr(self._inner_execution, "set_observation_stop", None)
        if callable(fn):
            fn(stop_requested)

    def observation_status(self) -> Any:
        fn = getattr(self._inner_execution, "observation_status", None)
        return fn() if callable(fn) else None

    def close_observers(self) -> None:
        fn = getattr(self._inner_execution, "close_observers", None)
        if callable(fn):
            fn()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        coord_err: BaseException | None = None
        try:
            self._phase = "stopped"
            self._flush_or_cancel_quorum_buffer(self._current_step(), flush_valid=False)
            if self._coordinator is not None:
                try:
                    self._coordinator.set_phase("stopped")
                finally:
                    try:
                        self._write_federated_json()
                    except Exception:
                        pass
                    self._coordinator.stop()
        except BaseException as exc:
            coord_err = exc
        finally:
            self._island.shutdown()
        if coord_err is not None:
            raise coord_err


class FederatedMasterExecutionFactory:
    """Factory passed to ``run_controller.run_train`` / ``run_controller.run_resume``."""

    def __init__(
        self,
        federated_config: FederatedConfig | Mapping[str, Any],
        *,
        inner_profile: Any = None,
        service_policy: dict[str, Any] | None = None,
        run_dir: str | Path | None = None,
    ) -> None:
        self.federated_config = _normalize_master_federated_config(federated_config)
        self.inner_profile = inner_profile
        self.service_policy = service_policy
        self.run_dir = Path(run_dir).resolve() if run_dir is not None else None
        if isinstance(inner_profile, Mapping) and isinstance(inner_profile.get("execution"), Mapping):
            if inner_profile["execution"].get("name") in ("cpu-replicated-gloo", "cuda-replicated-nccl"):
                self.profile = inner_profile

    def __call__(self, config: Mapping[str, Any]) -> FederatedMasterExecution:
        return FederatedMasterExecution(
            config,
            federated_config=self.federated_config,
            inner_profile=self.inner_profile,
            service_policy=self.service_policy,
            run_dir=self.run_dir,
        )


def run_federated_master(
    config_path: Any,
    run_dir: str | Path,
    steps: int | None = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any],
    inner_profile: Any = None,
    service_policy: dict[str, Any] | None = None,
    checkpoint_every: int = 1000,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    on_event: Any = None,
    preview_every: Any = "auto",
    preview_keep: int | None = None,
    preview_keep_source: str | None = None,
    preview_name: str | None = None,
) -> dict[str, Any]:
    """Run a federated Master node (single-device or replicated island) under ``run_controller``."""
    fed_cfg = _normalize_master_federated_config(federated_config)
    config = load_config(config_path)
    if steps is not None:
        config = load_config({**config, "training": {**config["training"], "steps": steps}})
    resolved_profile = _resolve_inner_profile(inner_profile, config)
    if resolved_profile is not None:
        if resolved_profile["execution"].get("node_rank", 0) > 0:
            from ..replicated_execution import run_follower

            return run_follower(
                config,
                run_dir,
                steps,
                profile=resolved_profile,
                service_policy=service_policy,
            )
        from ..execution_profiles import validate_checkpoint_cadence
        from ..replicated_execution import _warn_experimental

        validate_checkpoint_cadence(resolved_profile, checkpoint_every)
        _warn_experimental(resolved_profile)

    from ..run_controller import run_train as controller_train

    factory = FederatedMasterExecutionFactory(
        fed_cfg,
        inner_profile=resolved_profile,
        service_policy=service_policy,
        run_dir=run_dir,
    )
    return controller_train(
        config_path,
        run_dir,
        steps,
        checkpoint_every=checkpoint_every,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        on_event=on_event,
        preview_every=preview_every,
        preview_keep=preview_keep,
        preview_keep_source=preview_keep_source,
        preview_name=sample_name(preview_name),
        execution_factory=factory,
    )


def resume_federated_master(
    run_dir: str | Path,
    checkpoint: Any = None,
    config_path: Any = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any],
    inner_profile: Any = None,
    service_policy: dict[str, Any] | None = None,
    checkpoint_every: int | None = None,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    on_event: Any = None,
    preview_every: Any = None,
    preview_keep: int | None = None,
    preview_keep_source: str | None = None,
    preview_name: str | None = None,
    steps: int | None = None,
    require_same_config: bool = False,
    allow_device_change: bool = False,
    allow_batch_size_change: bool = False,
    allow_dependency_change: bool = False,
) -> dict[str, Any]:
    """Resume a federated Master run, preserving version, merged steps, and outer momentum."""
    fed_cfg = _normalize_master_federated_config(federated_config)
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    if inner_profile is None:
        saved_exec = manifest.get("execution", {})
        if isinstance(saved_exec, dict) and saved_exec.get("name") in ("cpu-replicated-gloo", "cuda-replicated-nccl"):
            from ..execution_profiles import profile_from_execution

            inner_profile = profile_from_execution(saved_exec)

    config = load_config(config_path) if config_path is not None else resolve_config(manifest.get("config", {}))
    if steps is not None:
        config = load_config({**config, "training": {**config["training"], "steps": steps}})
    resolved_profile = _resolve_inner_profile(inner_profile, config)
    if resolved_profile is not None:
        if resolved_profile["execution"].get("node_rank", 0) > 0:
            from ..replicated_execution import run_follower

            return run_follower(
                config,
                run_path,
                steps,
                profile=resolved_profile,
                service_policy=service_policy,
            )
        from ..execution_profiles import validate_checkpoint_cadence
        from ..replicated_execution import _warn_experimental

        eff_ckpt_every = manifest.get("checkpoint_every", 1000) if checkpoint_every is None else checkpoint_every
        validate_checkpoint_cadence(resolved_profile, eff_ckpt_every)
        _warn_experimental(resolved_profile)

    from ..run_controller import run_resume as controller_resume

    factory = FederatedMasterExecutionFactory(
        fed_cfg,
        inner_profile=resolved_profile,
        service_policy=service_policy,
        run_dir=run_path,
    )
    return controller_resume(
        run_path,
        checkpoint,
        config_path,
        checkpoint_every=checkpoint_every,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        on_event=on_event,
        preview_every=preview_every,
        preview_keep=preview_keep,
        preview_keep_source=preview_keep_source,
        preview_name=preview_name,
        steps=steps,
        require_same_config=require_same_config,
        allow_device_change=allow_device_change,
        allow_batch_size_change=allow_batch_size_change,
        allow_dependency_change=allow_dependency_change,
        execution_factory=factory,
    )


__all__ = [
    "FederatedMasterExecution",
    "FederatedMasterExecutionFactory",
    "resume_federated_master",
    "run_federated_master",
]
