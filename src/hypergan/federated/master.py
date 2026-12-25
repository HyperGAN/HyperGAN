"""Federated Master execution adapter, factory, and train/resume entrypoints.

Wraps either a ``SingleDeviceIsland`` (single GPU / CPU) or a ``ReplicatedIsland``
(multi-GPU NCCL or multi-node Gloo/NCCL megacluster island) behind HyperGAN's
standard ``run_controller.Execution`` contract while hosting the asynchronous
zero-pickle TCP ``FederatedCoordinatorServer``.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Mapping
import dataclasses
import json
import logging
import math
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any
import uuid

import torch

from ..config import config_values, load_config, resolve_config
from ..engine import resolve_engine
from ..metrics import validate_trainer_update_scalars, validate_update_scalars
from ..previews import sample_name
from ..run_controller import CompletedUpdate
from ..run_state import atomic_json
from .config import (
    DEFAULT_MASTER_BIND,
    DEFAULT_TOKEN_ENV,
    FederatedConfig,
    resolve_federated_config,
)
from .guard import SwarmSubmissionGuard, step_normalized_delta_norm
from .island import ReplicatedIsland, SingleDeviceIsland
from .merge import (
    FederatedMergeRule,
    MergeOutcome,
    QuorumDiLoCoMergeRule,
    WorkerSubmission,
    compute_component_delta_norms,
    create_federated_merge_rule,
    validate_payload_finite,
)
from .state import FederatedStateSpec, TrainableDelta, TrainableState, compute_delta
from .transport import FederatedCoordinatorServer, PendingSync

logger = logging.getLogger(__name__)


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
        self._configured_quorum: int = max(1, int(self._federated_config.quorum))
        self._guard: SwarmSubmissionGuard = SwarmSubmissionGuard(config=self._federated_config)
        self._coordinator: FederatedCoordinatorServer | None = None
        self._info: dict[str, Any] | None = None
        self._hostname: str = socket.gethostname()

        self._target_steps: int = int(config["training"]["steps"])
        self._master_version: int = 0
        self._federated_merged_steps: int = 0
        self._syncs_applied: int = 0
        self._syncs_rejected: int = 0
        self._last_staleness: float = 0.0
        self._last_delta_norm: float = 0.0
        self._last_step_delta_norm: float | None = None
        self._next_worker_id: int = 1
        self._phase: str = "warmup"
        self._cooldown_remaining: int = 0
        self._restored_federated: bool = False
        self._quorum_pending_syncs: list[PendingSync] = []
        self._quorum_pending_norms: dict[int, tuple[dict[str, float], float]] = {}
        self._quorum_pending_engine_states: dict[int, dict[str, Any]] = {}
        self._closed: bool = False
        self.training_complete: bool = False

        # Master-baseline observation for MAD guard bootstrap during warmup / early steps.
        self._baseline_prev_params: dict[str, torch.Tensor] | None = None
        self._baseline_step: int = 0
        self._master_baseline_samples: int = 0

        # Trailing throughput (sized to span at least two sync cycles so speedup stays smooth
        # between worker merges), discrete swarm event ring buffer, and throttled federated.json writes.
        throughput_window = min(1000, max(25, 2 * int(self._federated_config.sync_every_steps) + 1))
        self._throughput_samples: deque[tuple[float, int, int]] = deque(maxlen=throughput_window)
        self._events_lock = threading.Lock()
        self._fed_json_lock = threading.Lock()
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=200)
        self._pending_step_events: list[dict[str, Any]] = []
        self._seen_worker_identities: set[str] = set()
        self._last_federated_json_write: float = 0.0

        # Bounded weights-only Master state version ring (for Master->Worker delta replies)
        # and adaptive quorum grace inter-arrival tracking.
        self._version_ring: OrderedDict[int, TrainableState] = OrderedDict()
        self._ambiguous_ring_versions: set[int] = set()
        self._accepted_inter_arrivals: deque[float] = deque(maxlen=16)
        self._last_accepted_sync_ts: float | None = None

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
    def guard(self) -> SwarmSubmissionGuard:
        return self._guard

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

    def _extract_master_snapshot(self, *, for_join: bool = False) -> TrainableState:
        opt_mode = self._federated_config.sync_optimizer_state
        include_opt = opt_mode in ("merge", "moments_only", "master") or for_join
        include_ema = self._federated_config.ema_mode == "merge"
        return self._island.extract_trainable_state(
            base_buffers=None,
            include_optimizer=include_opt,
            include_ema=include_ema,
        )

    @staticmethod
    def _strip_optimizers_wire(wire_dict: dict[str, Any]) -> dict[str, Any]:
        stripped = dict(wire_dict)
        stripped["optimizers"] = None
        stripped["prior_regularizer"] = None
        return stripped

    def _record_version_ring(
        self,
        version: int,
        state: TrainableState,
        *,
        is_refresh: bool = False,
    ) -> None:
        """Retain a weights-only CPU snapshot in the bounded version ring for delta replies."""
        ring_size = int(self._federated_config.delta_reply_ring_size)
        if ring_size <= 0:
            return
        ver = int(version)
        if is_refresh and ver in self._version_ring:
            # Same version number was refreshed mid-version (e.g. lag/join refresh after
            # Master took local steps without incrementing master_version). Earlier workers
            # and late-joining workers now hold different snapshots tagged with ``ver``, so
            # mark ``ver`` ambiguous and fall back to full snapshots for deltas from ``ver``.
            self._ambiguous_ring_versions.add(ver)
        else:
            self._ambiguous_ring_versions.discard(ver)
        weights_only = TrainableState(
            params={k: v.detach().to(device="cpu").contiguous().clone() for k, v in state.params.items()},
            buffers={k: v.detach().to(device="cpu").contiguous().clone() for k, v in state.buffers.items()},
            ema_params=(
                None
                if (state.ema_params is None or self._federated_config.ema_mode != "merge")
                else {k: v.detach().to(device="cpu").contiguous().clone() for k, v in state.ema_params.items()}
            ),
            optimizers=None,
            prior_regularizer=None,
            prior_touched_rows=None,
            stats=dict(state.stats),
        )
        self._version_ring.pop(ver, None)
        self._version_ring[ver] = weights_only
        while len(self._version_ring) > ring_size:
            evicted_ver, _ = self._version_ring.popitem(last=False)
            self._ambiguous_ring_versions.discard(evicted_ver)

    def build_delta_reply(
        self,
        base_version: int,
        target_state: TrainableState,
        spec: FederatedStateSpec | None = None,
    ) -> TrainableDelta | None:
        """Compute a compact Master->Worker delta from ``base_version`` to ``target_state``.

        Returns ``None`` if ``delta_reply_ring_size == 0`` or ``base_version``
        has been evicted from the bounded version ring.
        """
        if int(self._federated_config.delta_reply_ring_size) <= 0:
            return None
        ver = int(base_version)
        if ver in self._ambiguous_ring_versions:
            return None
        base_state = self._version_ring.get(ver)
        if base_state is None:
            return None
        use_spec = self._island.state_spec if spec is None else spec
        effective_target = target_state
        if self._federated_config.sync_optimizer_state == "local" and (
            target_state.optimizers is not None or target_state.prior_regularizer is not None
        ):
            effective_target = TrainableState(
                params=target_state.params,
                buffers=target_state.buffers,
                ema_params=target_state.ema_params,
                optimizers=None,
                prior_regularizer=None,
                prior_touched_rows=target_state.prior_touched_rows,
                stats=target_state.stats,
                engine_state=target_state.engine_state,
            )
        delta = compute_delta(
            effective_target,
            base_state,
            use_spec,
            wire_dtype=self._federated_config.wire_dtype,
        )
        # Omit identically all-zero dense parameter deltas: apply_delta_to_state preserves
        # base_t bit-for-bit for omitted keys, saving wire bytes on unchanged layers.
        pruned_bytes = 0
        for key in list(delta.delta_params.keys()):
            tensor = delta.delta_params[key]
            if isinstance(tensor, torch.Tensor):
                is_all_zero = (
                    bool(torch.isfinite(tensor).all() and (tensor == 0).all())
                    if tensor.is_floating_point()
                    else bool((tensor == 0).all())
                )
                if is_all_zero:
                    pruned_bytes += int(tensor.numel()) * int(tensor.element_size())
                    del delta.delta_params[key]
        if pruned_bytes > 0 and isinstance(delta.stats, dict) and "trainable_bytes" in delta.stats:
            delta.stats["trainable_bytes"] = max(0, int(delta.stats["trainable_bytes"]) - pruned_bytes)
        return delta

    def _record_accepted_sync_arrival(self, now_mono: float | None = None) -> None:
        ts = time.monotonic() if now_mono is None else float(now_mono)
        if self._last_accepted_sync_ts is not None:
            dt = max(0.0, ts - self._last_accepted_sync_ts)
            self._accepted_inter_arrivals.append(dt)
        self._last_accepted_sync_ts = ts

    def _effective_quorum_grace_seconds(self) -> float:
        cfg = self._federated_config
        base = float(cfg.quorum_grace_seconds)
        if not cfg.quorum_grace_adaptive or not self._accepted_inter_arrivals:
            return base
        ordered = sorted(self._accepted_inter_arrivals)
        n = len(ordered)
        mid = n // 2
        median_dt = ordered[mid] if (n % 2 == 1) else 0.5 * (ordered[mid - 1] + ordered[mid])
        lower = min(1.0, base)
        upper = max(base, 15.0)
        return max(lower, min(upper, 2.0 * median_dt))

    def _build_swarm_policy(self) -> dict[str, Any]:
        cfg = self._federated_config
        return {
            "merge_rule": cfg.merge_rule,
            "payload_kind": str(self._merge_rule.payload_kind),
            "wire_dtype": cfg.wire_dtype,
            "sync_optimizer_state": cfg.sync_optimizer_state,
            "ema_mode": cfg.ema_mode,
            "sync_every_steps": int(cfg.sync_every_steps),
            "max_round_seconds": float(cfg.max_round_seconds),
            "min_round_steps": int(cfg.min_round_steps),
            "stagger_offset": int(cfg.stagger_offset),
            "step_scale_mode": cfg.step_scale_mode,
            "async_sync": bool(cfg.async_sync),
            "reverse_merge_alpha": float(cfg.reverse_merge_alpha),
            "max_overlap_steps": int(cfg.max_overlap_steps),
            "wire_compression": str(cfg.wire_compression),
        }

    def _record_swarm_event(
        self,
        kind: str,
        *,
        master_step: int | None = None,
        worker_id: int | None = None,
        worker_label: str | None = None,
        gpu_name: str | None = None,
        gpu_count: int | None = None,
        staleness: float | int | None = None,
        local_steps: int | None = None,
        delta_norm: float | None = None,
        step_delta_norm: float | None = None,
        effective_scale: float | None = None,
        rtt_ms: float | None = None,
        reason: str | None = None,
        ts: float | None = None,
    ) -> None:
        step_val = int(self._current_step() if master_step is None else master_step)
        eff_steps = int(step_val + self._federated_merged_steps)
        event_ts = float(time.time() if ts is None else ts)
        resolved_step_norm = step_delta_norm
        if resolved_step_norm is None and delta_norm is not None and local_steps is not None and int(local_steps) > 0:
            resolved_step_norm = step_normalized_delta_norm(delta_norm, local_steps)
        recent_entry = {
            "ts": event_ts,
            "step": step_val,
            "effective_steps": eff_steps,
            "master_version": int(self._master_version),
            "kind": str(kind),
            "worker_id": worker_id,
            "worker_label": worker_label,
            "gpu_name": gpu_name,
            "gpu_count": gpu_count,
            "staleness": staleness,
            "local_steps": local_steps,
            "delta_norm": delta_norm,
            "step_delta_norm": resolved_step_norm,
            "rtt_ms": rtt_ms,
            "reason": reason,
        }
        extra_entry = {
            "event": "federated",
            "kind": str(kind),
            "effective_steps": eff_steps,
            "master_version": int(self._master_version),
            "worker_id": worker_id,
            "worker_label": worker_label,
            "gpu_name": gpu_name,
            "gpu_count": gpu_count,
            "staleness": staleness,
            "local_steps": local_steps,
            "delta_norm": delta_norm,
            "step_delta_norm": resolved_step_norm,
            "effective_scale": effective_scale,
            "rtt_ms": rtt_ms,
            "reason": reason,
        }
        with self._events_lock:
            self._recent_events.append(recent_entry)
            self._pending_step_events.append(extra_entry)

    def _on_coordinator_swarm_event(self, ev: dict[str, Any]) -> None:
        ev_name = str(ev.get("event") or "")
        wid = ev.get("worker_id")
        label = ev.get("label")
        gpu_name = ev.get("gpu_name")
        gpu_count = ev.get("gpu_count")
        if (gpu_name is None or gpu_count is None) and self._coordinator is not None and isinstance(wid, int):
            w_rec = self._coordinator.workers.get(wid)
            if w_rec is not None:
                if gpu_name is None:
                    gpu_name = w_rec.gpu_name
                if gpu_count is None:
                    gpu_count = w_rec.gpu_count
        reason = ev.get("reason")
        ts = ev.get("timestamp")

        if ev_name == "worker_registered":
            identity_key = f"label:{label}" if label else f"id:{wid}"
            with self._events_lock:
                rejoined = identity_key in self._seen_worker_identities
                self._seen_worker_identities.add(identity_key)
            self._record_swarm_event(
                "worker_rejoined" if rejoined else "worker_joined",
                worker_id=wid,
                worker_label=label,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                ts=ts,
            )
            self._write_federated_json(force=True)
        elif ev_name == "worker_dropped":
            self._record_swarm_event(
                "worker_dropped",
                worker_id=wid,
                worker_label=label,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                reason=str(reason or "lease_expired"),
                ts=ts,
            )
            self._write_federated_json(force=True)
        elif ev_name == "worker_deregistered":
            self._record_swarm_event(
                "worker_deregistered",
                worker_id=wid,
                worker_label=label,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                reason=str(reason or "deregistered"),
                ts=ts,
            )
            self._write_federated_json(force=True)
        elif ev_name == "worker_quarantined":
            self._record_swarm_event(
                "worker_quarantined",
                worker_id=wid,
                worker_label=label,
                gpu_name=gpu_name,
                gpu_count=gpu_count,
                reason=str(reason or "quarantined"),
                ts=ts,
            )
            self._write_federated_json(force=True)

    def _compute_throughput(self) -> tuple[float, float, float]:
        if len(self._throughput_samples) < 2:
            return 0.0, 0.0, 1.0
        t0, m0, e0 = self._throughput_samples[0]
        t1, m1, e1 = self._throughput_samples[-1]
        dt = t1 - t0
        if dt <= 1e-6:
            return 0.0, 0.0, 1.0
        master_sps = max(0.0, float(m1 - m0) / dt)
        effective_sps = max(0.0, float(e1 - e0) / dt)
        speedup = (effective_sps / master_sps) if master_sps > 1e-9 else 1.0
        if not math.isfinite(master_sps):
            master_sps = 0.0
        if not math.isfinite(effective_sps):
            effective_sps = 0.0
        if not math.isfinite(speedup):
            speedup = 1.0
        return master_sps, effective_sps, speedup

    def _compute_swarm_topology_stats(
        self,
        roster: list[dict[str, Any]],
    ) -> tuple[int, int, int, dict[str, int], float]:
        info = self._info or {}
        master_gpu_name = str(info.get("gpu_name") or "CPU")
        master_gpu_count = max(0, int(info.get("gpu_count", 0)))

        active_roster = [w for w in roster if w.get("active") and w.get("state") != "joining"]
        active_islands = 1 + len(active_roster)
        active_swarm_gpus = master_gpu_count
        gpu_inventory: dict[str, int] = {}
        if master_gpu_count > 0:
            gpu_inventory[master_gpu_name] = gpu_inventory.get(master_gpu_name, 0) + master_gpu_count

        rtts: list[float] = []
        for w in active_roster:
            w_gpus = max(0, int(w.get("gpu_count") or 0))
            active_swarm_gpus += w_gpus
            if w_gpus > 0:
                gname = str(w.get("gpu_name") or "GPU")
                gpu_inventory[gname] = gpu_inventory.get(gname, 0) + w_gpus
            rtt_val = w.get("rtt_ms_ema")
            if rtt_val is not None and isinstance(rtt_val, (int, float)) and not isinstance(rtt_val, bool):
                rf = float(rtt_val)
                if math.isfinite(rf) and rf >= 0.0:
                    rtts.append(rf)

        mean_rtt_ms = (sum(rtts) / len(rtts)) if rtts else 0.0
        return master_gpu_count, active_swarm_gpus, active_islands, gpu_inventory, mean_rtt_ms

    @staticmethod
    def _compute_worker_efficiency_stats(
        roster: list[dict[str, Any]],
    ) -> tuple[float | None, float | None]:
        active_roster = [w for w in roster if w.get("active") and w.get("state") != "joining"]
        gpu_utils: list[float] = []
        stalls: list[float] = []
        for w in active_roster:
            gu = w.get("gpu_util_pct")
            if isinstance(gu, (int, float)) and not isinstance(gu, bool) and math.isfinite(float(gu)):
                gpu_utils.append(max(0.0, min(100.0, float(gu))))
            st = w.get("sync_stall_ms_ema")
            if isinstance(st, (int, float)) and not isinstance(st, bool) and math.isfinite(float(st)) and float(st) >= 0.0:
                stalls.append(float(st))
        mean_gpu_util = (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None
        mean_stall_ms = (sum(stalls) / len(stalls)) if stalls else None
        return mean_gpu_util, mean_stall_ms

    def _format_federated_json_workers(self, roster: list[dict[str, Any]]) -> list[dict[str, Any]]:
        lease_s = float(self._federated_config.worker_lease_seconds)
        formatted: list[dict[str, Any]] = []
        for rec in roster:
            sync_count = int(rec.get("sync_count", 0))
            syncs_rejected = int(rec.get("syncs_rejected", 0))
            formatted.append(
                {
                    "worker_id": int(rec["worker_id"]),
                    "session_id": str(rec.get("session_id") or ""),
                    "label": rec.get("label"),
                    "hostname": rec.get("hostname"),
                    "remote_addr": str(rec.get("remote_addr") or ""),
                    "gpu_name": rec.get("gpu_name"),
                    "gpu_count": int(rec.get("gpu_count") or 0),
                    "batch_size": rec.get("batch_size"),
                    "precision": rec.get("precision"),
                    "transport_proto": str(rec.get("transport_proto") or "tcp"),
                    "state": str(rec.get("state") or "training"),
                    "local_steps_per_second": float(rec.get("local_steps_per_second") or 0.0),
                    "round_progress_steps": int(rec.get("round_progress_steps") or 0),
                    "round_target_steps": int(rec.get("round_target_steps") or 0),
                    "last_seen_at": float(rec.get("last_seen") or 0.0),
                    "lease_seconds": lease_s,
                    "rtt_ms_ema": rec.get("rtt_ms_ema"),
                    "gpu_util_pct": rec.get("gpu_util_pct"),
                    "sync_stall_ms_ema": rec.get("sync_stall_ms_ema"),
                    "async_overlap_enabled": bool(rec.get("async_overlap_enabled", False)),
                    "last_staleness": int(rec.get("last_staleness") or 0),
                    "mean_staleness": float(rec.get("mean_staleness") or 0.0),
                    "last_delta_norm": rec.get("last_delta_norm"),
                    "last_local_steps": rec.get("last_local_steps"),
                    "last_step_delta_norm": rec.get("last_step_delta_norm"),
                    "syncs_accepted": max(0, sync_count - syncs_rejected),
                    "syncs_rejected": syncs_rejected,
                    "consecutive_rejections": int(rec.get("consecutive_rejections") or 0),
                    "total_local_steps": int(rec.get("total_local_steps") or 0),
                    "bytes_in": int(rec.get("bytes_in") or 0),
                    "bytes_out": int(rec.get("bytes_out") or 0),
                    "joined_at": float(rec.get("registered_at") or 0.0),
                    "disconnected_at": rec.get("disconnected_at"),
                    "disconnect_reason": rec.get("disconnect_reason"),
                }
            )
        return formatted

    def _write_federated_json(self, *, force: bool = False) -> None:
        if self._run_dir is None or self._coordinator is None or self._info is None:
            return
        with self._fed_json_lock:
            now_mono = time.monotonic()
            if not force and (now_mono - self._last_federated_json_write) < 1.0:
                return
            if self._coordinator._bound_address is None:
                return
            host, port = self._coordinator.bound_address
            roster = self._coordinator.roster_snapshot()
            summary = self.federated_manifest_summary()
            master_sps, _, _ = self._compute_throughput()
            guard_snap = self._guard.snapshot()
            with self._events_lock:
                recent = list(self._recent_events)

            doc = {
                "schema_version": 2,
                "role": "master",
                "bind": self._federated_config.bind or DEFAULT_MASTER_BIND,
                "host": host,
                "port": int(port),
                "uri": self._coordinator.uri,
                "quic_uri": self._coordinator.quic_uri,
                "transport": str(self._federated_config.transport),
                "wire_compression": str(self._federated_config.wire_compression),
                "phase": self._phase,
                "coordinator_epoch": self._coordinator.coordinator_epoch,
                "config_sha256": self._info["config_sha256"],
                "frozen_sha256": self._info["frozen_sha256"],
                "model_contract_sha256": self._info.get("model_contract_sha256", ""),
                "data_contract_sha256": self._info.get("data_contract_sha256", ""),
                "tls_pin": self._coordinator.tls_pin,
                "merge_rule": self._federated_config.merge_rule,
                "stop_on": self._federated_config.stop_on,
                "trainable_bytes": int(self._info["trainable_bytes"]),
                "excluded_frozen_bytes": int(self._info["excluded_frozen_bytes"]),
                "pid": os.getpid(),
                "updated_at": time.time(),
                "summary": summary,
                "master": {
                    "hostname": self._hostname,
                    "gpu_name": str(self._info.get("gpu_name") or "CPU"),
                    "gpu_count": int(self._info.get("gpu_count", 0)),
                    "steps_per_second": float(master_sps),
                    "batch_size": int(self._info.get("batch_size", 0)),
                    "precision": str(self._info.get("precision", "float32")),
                    "step": int(self._current_step()),
                },
                "workers": self._format_federated_json_workers(roster),
                "guard": {
                    "median_norm": guard_snap.get("median_norm"),
                    "mad_sigma": guard_snap.get("mad_sigma"),
                    "soft_threshold": guard_snap.get("soft_threshold"),
                    "reject_threshold": guard_snap.get("reject_threshold"),
                    "accepted_samples": int(guard_snap.get("accepted_samples", 0)),
                    "quarantined_workers": list(guard_snap.get("quarantined_workers", ())),
                },
                "recent_events": recent,
            }
            atomic_json(self._run_dir / "federated.json", doc)
            self._last_federated_json_write = now_mono

    def _observe_master_step_baseline(self, master_step: int, metrics: Mapping[str, Any]) -> None:
        gp_val = metrics.get("gradient_penalty")
        if gp_val is not None:
            self._guard.observe_master_gp(gp_val)

        # Capture Master's own local parameter movement during warmup / early steps so the
        # rolling MAD outlier guard has an immediate baseline before 8 worker syncs arrive.
        if self._master_baseline_samples >= max(8, self._guard.min_samples):
            return
        sample_stride = max(1, min(int(self._federated_config.sync_every_steps), 2))
        if self._baseline_prev_params is None:
            snap = self._island.extract_trainable_state(include_optimizer=False, include_ema=False)
            self._baseline_prev_params = {k: v.detach().cpu().clone() for k, v in snap.params.items()}
            self._baseline_step = master_step
            return
        steps_elapsed = master_step - self._baseline_step
        if steps_elapsed < sample_stride:
            return
        snap = self._island.extract_trainable_state(include_optimizer=False, include_ema=False)
        diffs: dict[str, torch.Tensor] = {}
        for k, cur_t in snap.params.items():
            prev_t = self._baseline_prev_params.get(k)
            if prev_t is not None and prev_t.shape == cur_t.shape and cur_t.is_floating_point():
                diffs[k] = cur_t.detach().to(device="cpu", dtype=torch.float32) - prev_t.to(dtype=torch.float32)
        if diffs:
            comp_norms = compute_component_delta_norms(diffs, self._island.state_spec)
            self._guard.observe_master_baseline(comp_norms, steps_elapsed)
            self._master_baseline_samples += 1
        self._baseline_prev_params = {k: v.detach().cpu().clone() for k, v in snap.params.items()}
        self._baseline_step = master_step

    def _handle_rejected_sync(
        self,
        pending: PendingSync,
        reason: str,
        *,
        master_step: int,
        master_state: TrainableState | None,
        master_wire: dict[str, Any] | None,
        delta_norm: float | None = None,
    ) -> dict[str, Any] | None:
        assert self._coordinator is not None
        self._syncs_rejected += 1
        clean_reason = reason[len("rejected:") :] if reason.startswith("rejected:") else reason
        strike = self._guard.record_rejection(pending.worker_id, clean_reason)
        step_norm = step_normalized_delta_norm(delta_norm, pending.local_steps)
        self._coordinator.record_worker_sync_metrics(
            pending.worker_id,
            delta_norm=delta_norm,
            local_steps=pending.local_steps,
            step_delta_norm=step_norm,
            rejected=True,
        )
        worker_rec = self._coordinator.workers.get(pending.worker_id)
        eff_steps = master_step + self._federated_merged_steps
        self._record_swarm_event(
            "sync_rejected",
            master_step=master_step,
            worker_id=pending.worker_id,
            worker_label=worker_rec.label if worker_rec is not None else None,
            gpu_name=worker_rec.gpu_name if worker_rec is not None else None,
            gpu_count=worker_rec.gpu_count if worker_rec is not None else None,
            local_steps=pending.local_steps,
            delta_norm=delta_norm,
            step_delta_norm=step_norm,
            rtt_ms=worker_rec.rtt_ms_ema if worker_rec is not None else None,
            reason=clean_reason,
        )
        if strike.quarantined:
            q_reason = strike.quarantine_reason or clean_reason
            self._coordinator.quarantine_worker(pending.worker_id, q_reason)
            self._coordinator.complete_sync(
                pending,
                merge_status="quarantined",
                master_version=self._master_version,
                master_step=master_step,
                effective_steps=eff_steps,
                phase="stopped",
                reply_state_payload=None,
            )
            self._write_federated_json(force=True)
            return master_wire

        if master_wire is None:
            cached_wire = self._coordinator.latest_snapshot_payload()
            if isinstance(cached_wire, dict):
                master_wire = cached_wire
            else:
                snap_for_reply = (
                    master_state
                    if master_state is not None
                    else self._extract_master_snapshot(for_join=False)
                )
                master_wire = snap_for_reply.to_wire_dict(wire_dtype=self._federated_config.wire_dtype)
                self._coordinator.update_snapshot(
                    self._master_version,
                    master_step,
                    eff_steps,
                    master_wire,
                    lazy=True,
                )
        status_reason = reason if reason.startswith("rejected") else f"rejected:{reason}"
        self._coordinator.complete_sync(
            pending,
            merge_status=status_reason,
            master_version=self._master_version,
            master_step=master_step,
            effective_steps=eff_steps,
            reply_state_payload=master_wire,
            strip_reply_optimizers=(self._federated_config.sync_optimizer_state == "local"),
        )
        self._write_federated_json(force=True)
        return master_wire

    def _is_unproven_worker(self, worker_id: int) -> bool:
        ws = self._guard.worker_state(worker_id)
        return float(ws.get("trust_weight", 1.0)) < 1.0 or int(ws.get("total_accepted", 0)) < 2

    def _other_live_workers_count(self, pending_list: list[PendingSync]) -> int:
        if self._coordinator is None:
            return 0
        pending_wids = {p.worker_id for p in pending_list}
        return sum(
            1
            for wid, rec in self._coordinator.workers.items()
            if rec.active and rec.state != "joining" and wid not in pending_wids
        )

    def _harden_under_trimmed_quorum_batch(
        self,
        pending_list: list[PendingSync],
        norms_map: Mapping[int, tuple[dict[str, float], float] | None],
    ) -> None:
        """Apply grace-bypass protection when trimmed_mean flushes with K < quorum_min_trimmed."""
        cfg = self._federated_config
        if (
            cfg.quorum_aggregator != "trimmed_mean"
            or len(pending_list) >= cfg.quorum_min_trimmed
            or not isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
        ):
            return
        tight_sigma = min(float(cfg.outlier_soft_sigma), 2.5) if float(cfg.outlier_soft_sigma) > 0.0 else 2.5
        for pending, sub in zip(pending_list, self._merge_rule._pending):
            if not self._is_unproven_worker(pending.worker_id):
                continue
            sub.trust_weight = min(float(sub.trust_weight), 0.25)
            norm_pair = norms_map.get(id(pending))
            if norm_pair is not None:
                c_norms, _ = norm_pair
                tight_dec = self._guard.check_delta_norms(
                    pending.worker_id,
                    c_norms,
                    pending.local_steps,
                    soft_sigma_override=tight_sigma,
                )
                if tight_dec.accepted and float(tight_dec.clip_scale) < float(sub.soft_clip_scale):
                    sub.soft_clip_scale = float(tight_dec.clip_scale)

    def _flush_or_cancel_quorum_buffer(self, master_step: int, *, flush_valid: bool) -> None:
        if not self._quorum_pending_syncs:
            return
        buffered = list(self._quorum_pending_syncs)
        buffered_norms = {id(p): self._quorum_pending_norms.pop(id(p), None) for p in buffered}
        buffered_engine_states = {id(p): self._quorum_pending_engine_states.pop(id(p), None) for p in buffered}
        if flush_valid and isinstance(self._merge_rule, QuorumDiLoCoMergeRule) and self._merge_rule.pending_count > 0:
            self._harden_under_trimmed_quorum_batch(buffered, buffered_norms)
            master_state = self._extract_master_snapshot(for_join=False)
            outcome = self._merge_rule.flush(
                master_state,
                self._island.state_spec,
                master_version=self._master_version,
                master_step=master_step,
            )
            self._quorum_pending_syncs.clear()
            if outcome.accepted and outcome.new_state is not None:
                self._commit_merge_outcome(
                    outcome,
                    buffered,
                    master_step,
                    batch_norms=buffered_norms,
                    batch_engine_states=buffered_engine_states,
                )
                return
            if not outcome.accepted and outcome.cosine_rejected_indices:
                m_wire: dict[str, Any] | None = None
                for pending in buffered:
                    m_wire = self._handle_rejected_sync(
                        pending,
                        outcome.reason,
                        master_step=master_step,
                        master_state=master_state,
                        master_wire=m_wire,
                    )
                return
        self._quorum_pending_syncs.clear()
        self._quorum_pending_norms.clear()
        self._quorum_pending_engine_states.clear()
        if isinstance(self._merge_rule, QuorumDiLoCoMergeRule):
            self._merge_rule._pending.clear()
        if self._coordinator is not None:
            eff_steps = master_step + self._federated_merged_steps
            cancel_status = "restarting" if self._phase == "restarting" else "phase_ended"
            for pending in buffered:
                if not pending.reply_event.is_set():
                    self._coordinator.complete_sync(
                        pending,
                        merge_status=cancel_status,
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
        *,
        batch_norms: Mapping[int, tuple[dict[str, float], float] | None] | None = None,
        batch_engine_states: Mapping[int, dict[str, Any] | None] | None = None,
    ) -> tuple[TrainableState, dict[str, Any]]:
        assert outcome.new_state is not None
        assert self._coordinator is not None
        cfg = self._federated_config
        credited_steps = (
            int(outcome.batch_normalized_steps)
            if int(outcome.batch_normalized_steps) > 0
            else int(outcome.merged_steps)
        )
        # In ema_mode="master", advance Master's ema_graph / ema_prior by the
        # effective multi-step decay (ema ** credited_steps) and align their
        # mutable BN buffers with the newly merged weights so ema_graph never
        # lags behind or mismatches trainer.graph's BatchNorm statistics.
        ema_update_decay: float | None = None
        if cfg.ema_mode == "master" and credited_steps > 0:
            raw_ema = (self.config.get("training") or {}).get("ema") if isinstance(self.config, Mapping) else None
            if (
                isinstance(raw_ema, (int, float))
                and not isinstance(raw_ema, bool)
                and math.isfinite(float(raw_ema))
            ):
                base_decay = max(0.0, min(1.0, float(raw_ema)))
                ema_update_decay = float(base_decay ** credited_steps)
        self._island.apply_trainable_state(
            outcome.new_state,
            sync_step=None,
            sync_optimizer_mode=cfg.sync_optimizer_state,
            apply_ema=(cfg.ema_mode == "merge"),
            ema_update_decay=ema_update_decay,
            engine_sync_role=None,
        )
        # Reset baseline anchor after applying a worker merge so Master's baseline diff
        # measures only Master's own local gradient steps.
        self._baseline_prev_params = None

        self._master_version += 1
        trimmed_idx_set = set(outcome.trimmed_indices)
        cosine_rej_set = set(outcome.cosine_rejected_indices)
        cosine_strike_set = set(outcome.cosine_strike_indices)
        merged_count = sum(
            1
            for i in range(len(batch))
            if i not in trimmed_idx_set and i not in cosine_rej_set
        )
        if batch_engine_states and merged_count > 0:
            peer_weight = float(outcome.effective_scale) / float(merged_count) if outcome.effective_scale else 1.0 / float(merged_count)
            applied_any_engine_state = False
            for idx, pending in enumerate(batch):
                if idx in cosine_rej_set or idx in trimmed_idx_set:
                    continue
                peer_engine_state = batch_engine_states.get(id(pending))
                if peer_engine_state is not None:
                    self._island.apply_engine_sync_state(
                        peer_engine_state,
                        role="master",
                        weight=peer_weight,
                    )
                    applied_any_engine_state = True
            if applied_any_engine_state:
                post_merge_engine_state = self._island.extract_engine_sync_state()
                if post_merge_engine_state is not None:
                    outcome.new_state.engine_state = post_merge_engine_state
        self._federated_merged_steps += credited_steps
        self._syncs_applied += merged_count
        if outcome.staleness_values:
            self._last_staleness = float(sum(outcome.staleness_values) / len(outcome.staleness_values))
        if math.isfinite(float(outcome.delta_norm)):
            self._last_delta_norm = float(outcome.delta_norm)

        strip_reply_opt = cfg.sync_optimizer_state == "local"
        delta_wire_by_base: dict[int, dict[str, Any] | None] = {}
        if strip_reply_opt and int(cfg.delta_reply_ring_size) > 0:
            # Compute Master->Worker deltas BEFORE inserting the new version into the
            # bounded ring so a worker sitting on the oldest retained base_version is
            # never evicted right before its delta is constructed.
            for idx, pending in enumerate(batch):
                if idx in cosine_rej_set or idx in trimmed_idx_set or not pending.want_state:
                    continue
                bv = int(pending.base_version)
                if bv in delta_wire_by_base:
                    continue
                delta_obj = self.build_delta_reply(bv, outcome.new_state)
                delta_wire_by_base[bv] = None if delta_obj is None else delta_obj.to_wire_dict()

        self._record_version_ring(self._master_version, outcome.new_state)
        eff_steps = master_step + self._federated_merged_steps
        snapshot_wire = outcome.new_state.to_wire_dict(wire_dtype=cfg.wire_dtype)
        self._coordinator.update_snapshot(
            self._master_version,
            master_step,
            eff_steps,
            snapshot_wire,
            lazy=True,
        )

        workers_map = self._coordinator.workers
        merged_pos = 0
        accepted_step_norms: list[float] = []
        for idx, pending in enumerate(batch):
            norm_pair = batch_norms.get(id(pending)) if batch_norms is not None else None
            if norm_pair is not None:
                c_norms, p_delta_norm = norm_pair
            else:
                c_norms = dict(outcome.component_delta_norms)
                p_delta_norm = float(outcome.delta_norm)
            p_step_delta_norm = step_normalized_delta_norm(p_delta_norm, pending.local_steps)
            w_rec = workers_map.get(pending.worker_id)
            if idx in cosine_rej_set:
                tau_cos = max(0, (self._master_version - 1) - int(pending.base_version))
                is_strike = idx in cosine_strike_set
                self._syncs_rejected += 1
                quarantined_now = False
                if is_strike:
                    strike = self._guard.record_rejection(pending.worker_id, "cosine_outlier")
                    quarantined_now = bool(strike.quarantined)
                    if quarantined_now:
                        q_reason = strike.quarantine_reason or "cosine_outlier"
                        self._coordinator.quarantine_worker(pending.worker_id, q_reason)
                self._coordinator.record_worker_sync_metrics(
                    pending.worker_id,
                    staleness=tau_cos,
                    delta_norm=p_delta_norm,
                    local_steps=pending.local_steps,
                    step_delta_norm=p_step_delta_norm,
                    rejected=True,
                    count_strike=is_strike,
                )
                self._record_swarm_event(
                    "sync_rejected",
                    master_step=master_step,
                    worker_id=pending.worker_id,
                    worker_label=w_rec.label if w_rec is not None else None,
                    gpu_name=w_rec.gpu_name if w_rec is not None else None,
                    gpu_count=w_rec.gpu_count if w_rec is not None else None,
                    staleness=tau_cos,
                    local_steps=pending.local_steps,
                    delta_norm=p_delta_norm,
                    step_delta_norm=p_step_delta_norm,
                    effective_scale=0.0,
                    rtt_ms=w_rec.rtt_ms_ema if w_rec is not None else None,
                    reason="cosine_outlier",
                )
                if quarantined_now:
                    self._coordinator.complete_sync(
                        pending,
                        merge_status="quarantined",
                        master_version=self._master_version,
                        master_step=master_step,
                        effective_steps=eff_steps,
                        phase="stopped",
                        reply_state_payload=None,
                    )
                else:
                    self._coordinator.complete_sync(
                        pending,
                        merge_status="rejected:cosine_outlier",
                        master_version=self._master_version,
                        master_step=master_step,
                        effective_steps=eff_steps,
                        reply_state_payload=snapshot_wire,
                        strip_reply_optimizers=strip_reply_opt,
                    )
                continue

            if idx in trimmed_idx_set:
                # Trimmed outlier: statistical batch trim, NOT a Byzantine guard strike.
                # Do NOT feed into guard MAD baseline, clear strikes, or increment
                # consecutive_rejections, and do NOT consume an entry from outcome.staleness_values.
                tau_trimmed = max(0, (self._master_version - 1) - int(pending.base_version))
                self._syncs_rejected += 1
                self._coordinator.record_worker_sync_metrics(
                    pending.worker_id,
                    staleness=tau_trimmed,
                    delta_norm=p_delta_norm,
                    local_steps=pending.local_steps,
                    step_delta_norm=p_step_delta_norm,
                    rejected=True,
                    count_strike=False,
                )
                self._record_swarm_event(
                    "sync_rejected",
                    master_step=master_step,
                    worker_id=pending.worker_id,
                    worker_label=w_rec.label if w_rec is not None else None,
                    gpu_name=w_rec.gpu_name if w_rec is not None else None,
                    gpu_count=w_rec.gpu_count if w_rec is not None else None,
                    staleness=tau_trimmed,
                    local_steps=pending.local_steps,
                    delta_norm=p_delta_norm,
                    step_delta_norm=p_step_delta_norm,
                    effective_scale=0.0,
                    rtt_ms=w_rec.rtt_ms_ema if w_rec is not None else None,
                    reason="trimmed_mean",
                )
                self._coordinator.complete_sync(
                    pending,
                    merge_status="rejected:trimmed_mean",
                    master_version=self._master_version,
                    master_step=master_step,
                    effective_steps=eff_steps,
                    reply_state_payload=snapshot_wire,
                    strip_reply_optimizers=strip_reply_opt,
                )
                continue

            self._guard.record_accepted(c_norms, pending.local_steps, worker_id=pending.worker_id)
            self._record_accepted_sync_arrival(pending.enqueued_at)
            if p_step_delta_norm is not None:
                accepted_step_norms.append(p_step_delta_norm)
            tau_i = (
                int(outcome.staleness_values[merged_pos])
                if merged_pos < len(outcome.staleness_values)
                else int(round(self._last_staleness))
            )
            merged_pos += 1
            self._coordinator.record_worker_sync_metrics(
                pending.worker_id,
                staleness=tau_i,
                delta_norm=p_delta_norm,
                local_steps=pending.local_steps,
                step_delta_norm=p_step_delta_norm,
                rejected=False,
            )
            self._record_swarm_event(
                "sync_merged",
                master_step=master_step,
                worker_id=pending.worker_id,
                worker_label=w_rec.label if w_rec is not None else None,
                gpu_name=w_rec.gpu_name if w_rec is not None else None,
                gpu_count=w_rec.gpu_count if w_rec is not None else None,
                staleness=tau_i,
                local_steps=pending.local_steps,
                delta_norm=p_delta_norm,
                step_delta_norm=p_step_delta_norm,
                effective_scale=float(outcome.effective_scale),
                rtt_ms=w_rec.rtt_ms_ema if w_rec is not None else None,
                reason="soft_clipped" if outcome.soft_clipped else None,
            )
            bv = int(pending.base_version)
            reply_delta_wire = delta_wire_by_base.get(bv) if (strip_reply_opt and pending.want_state) else None
            self._coordinator.complete_sync(
                pending,
                merge_status="merged",
                master_version=self._master_version,
                master_step=master_step,
                effective_steps=eff_steps,
                reply_state_payload=snapshot_wire,
                strip_reply_optimizers=strip_reply_opt,
                reply_delta_payload=reply_delta_wire,
                delta_base_version=(bv if reply_delta_wire is not None else None),
            )
        if accepted_step_norms:
            self._last_step_delta_norm = float(sum(accepted_step_norms) / len(accepted_step_norms))
        return outcome.new_state, snapshot_wire

    def _drain_and_merge(self, master_step: int) -> None:
        if self._coordinator is None:
            return
        cfg = self._federated_config
        self._coordinator.sweep_expired_workers()

        live_active = sum(
            1 for r in self._coordinator.workers.values() if r.active and r.state != "joining"
        )
        is_quorum_rule = isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
        if is_quorum_rule:
            quorum_size = min(self._configured_quorum, max(1, live_active))
            self._merge_rule.quorum = quorum_size
            grace_seconds = self._effective_quorum_grace_seconds()
        else:
            quorum_size = 1
            grace_seconds = 0.0

        now = time.monotonic()

        def _flush_grace_for(pending_list: list[PendingSync]) -> float:
            if (
                cfg.quorum_aggregator == "trimmed_mean"
                and len(pending_list) < cfg.quorum_min_trimmed
                and any(self._is_unproven_worker(p.worker_id) for p in pending_list)
                and self._other_live_workers_count(pending_list) > 0
            ):
                return 2.0 * grace_seconds
            return grace_seconds

        buffered_ready = is_quorum_rule and bool(self._quorum_pending_syncs) and (
            len(self._quorum_pending_syncs) >= quorum_size
            or (now - self._quorum_pending_syncs[0].enqueued_at) >= _flush_grace_for(self._quorum_pending_syncs)
        )
        needed = 1 if (not is_quorum_rule or buffered_ready) else max(1, quorum_size - len(self._quorum_pending_syncs))
        drained = self._coordinator.drain_pending(quorum=needed, grace_seconds=grace_seconds)

        if not drained and not buffered_ready:
            return

        # Lazy GPU->CPU snapshot extraction: do NOT extract until a submission actually
        # passes Stage-1/Stage-2 guards and requires a merge!
        master_state: TrainableState | None = None
        master_wire: dict[str, Any] | None = None
        spec = self._island.state_spec
        master_batch_size = int((self._info or {}).get("batch_size") or 0) or None
        master_precision = str((self._info or {}).get("precision") or "") or None

        def _ensure_master_state() -> TrainableState:
            nonlocal master_state
            if master_state is None:
                master_state = self._extract_master_snapshot(for_join=False)
            return master_state

        for pending in drained:
            if pending.abandoned:
                continue

            # Stage 1: pre-unpack round_metrics gate (nan_steps, non-finite metrics, GP spikes).
            rm_decision = self._guard.check_round_metrics(pending.worker_id, pending.round_metrics)
            if rm_decision.rejected:
                master_wire = self._handle_rejected_sync(
                    pending,
                    f"rejected:{rm_decision.reason}",
                    master_step=master_step,
                    master_state=master_state,
                    master_wire=master_wire,
                )
                continue

            payload_obj, parse_err = _unpack_worker_payload(pending)
            if payload_obj is None:
                master_wire = self._handle_rejected_sync(
                    pending,
                    f"rejected:{parse_err}",
                    master_step=master_step,
                    master_state=master_state,
                    master_wire=master_wire,
                )
                continue

            # Stage 2: finite payload check + per-component step-normalized rolling MAD guard.
            is_finite, fin_msg = validate_payload_finite(payload_obj, spec)
            if not is_finite:
                master_wire = self._handle_rejected_sync(
                    pending,
                    f"rejected:{fin_msg}",
                    master_step=master_step,
                    master_state=master_state,
                    master_wire=master_wire,
                )
                continue

            if isinstance(payload_obj, TrainableState):
                comp_norms = compute_component_delta_norms(
                    payload_obj, spec, master_state=_ensure_master_state()
                )
            else:
                comp_norms = compute_component_delta_norms(payload_obj, spec)
            raw_delta_norm = math.sqrt(sum(v * v for v in comp_norms.values()))
            norm_decision = self._guard.check_delta_norms(
                pending.worker_id,
                comp_norms,
                pending.local_steps,
            )
            if norm_decision.rejected:
                master_wire = self._handle_rejected_sync(
                    pending,
                    f"rejected:{norm_decision.reason}",
                    master_step=master_step,
                    master_state=master_state,
                    master_wire=master_wire,
                    delta_norm=raw_delta_norm,
                )
                continue

            worker_rec = self._coordinator.workers.get(pending.worker_id)
            rm = pending.round_metrics or {}
            w_batch_raw = rm.get("local_batch_size")
            if w_batch_raw is None and worker_rec is not None:
                w_batch_raw = worker_rec.batch_size
            w_batch: int | None = None
            if isinstance(w_batch_raw, int) and not isinstance(w_batch_raw, bool) and w_batch_raw > 0:
                w_batch = w_batch_raw

            w_prec_raw = rm.get("precision")
            if w_prec_raw is None and worker_rec is not None:
                w_prec_raw = worker_rec.precision
            w_prec = str(w_prec_raw) if w_prec_raw else None

            force_moments_only = False
            if cfg.sync_optimizer_state == "merge":
                if (w_batch is not None and master_batch_size is not None and w_batch != master_batch_size) or (
                    w_prec is not None and master_precision is not None and w_prec != master_precision
                ):
                    force_moments_only = True

            trust_w = self._guard.trust_weight(pending.worker_id)
            soft_clip = float(norm_decision.clip_scale)
            # If quorum_size == 1 under trimmed_mean with quorum_min_trimmed > 1 and unproven worker,
            # apply the same under-trimmed grace protection immediately.
            if (
                is_quorum_rule
                and cfg.quorum_aggregator == "trimmed_mean"
                and quorum_size < cfg.quorum_min_trimmed
                and len(self._quorum_pending_syncs) + 1 >= quorum_size
                and self._is_unproven_worker(pending.worker_id)
            ):
                trust_w = min(trust_w, 0.25)
                tight_sigma = min(float(cfg.outlier_soft_sigma), 2.5) if float(cfg.outlier_soft_sigma) > 0.0 else 2.5
                tight_dec = self._guard.check_delta_norms(
                    pending.worker_id,
                    comp_norms,
                    pending.local_steps,
                    soft_sigma_override=tight_sigma,
                )
                if tight_dec.accepted and float(tight_dec.clip_scale) < soft_clip:
                    soft_clip = float(tight_dec.clip_scale)

            submission = WorkerSubmission(
                worker_id=pending.worker_id,
                base_version=pending.base_version,
                local_steps=pending.local_steps,
                payload_kind=pending.payload_kind,
                payload=payload_obj,
                received_at=pending.enqueued_at,
                base_master_step=pending.base_master_step if pending.base_master_step > 0 else None,
                batch_size=w_batch,
                master_batch_size=master_batch_size,
                trust_weight=trust_w,
                force_moments_only=force_moments_only,
                round_metrics=dict(rm) if rm else None,
                soft_clip_scale=soft_clip,
                active_workers=max(1, live_active),
            )
            will_only_buffer = (
                is_quorum_rule
                and isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
                and (self._merge_rule.pending_count + 1) < self._merge_rule.quorum
            )
            if will_only_buffer:
                outcome = self._merge_rule.merge(
                    None,
                    submission,
                    spec=spec,
                    master_version=self._master_version,
                    master_step=master_step,
                )
            else:
                if is_quorum_rule and self._quorum_pending_syncs and (len(self._quorum_pending_syncs) + 1) < cfg.quorum_min_trimmed:
                    self._harden_under_trimmed_quorum_batch(self._quorum_pending_syncs, self._quorum_pending_norms)
                outcome = self._merge_rule.merge(
                    _ensure_master_state(),
                    submission,
                    spec=spec,
                    master_version=self._master_version,
                    master_step=master_step,
                )

            if not outcome.accepted:
                reason = outcome.reason if outcome.reason.startswith("rejected") else f"rejected:{outcome.reason}"
                if is_quorum_rule and self._quorum_pending_syncs and outcome.cosine_rejected_indices:
                    batch_rej = [*self._quorum_pending_syncs, pending]
                    self._quorum_pending_syncs.clear()
                    self._quorum_pending_norms.clear()
                    self._quorum_pending_engine_states.clear()
                    for p_rej in batch_rej:
                        master_wire = self._handle_rejected_sync(
                            p_rej,
                            reason,
                            master_step=master_step,
                            master_state=master_state,
                            master_wire=master_wire,
                        )
                else:
                    master_wire = self._handle_rejected_sync(
                        pending,
                        reason,
                        master_step=master_step,
                        master_state=master_state,
                        master_wire=master_wire,
                        delta_norm=raw_delta_norm,
                    )
                continue

            if outcome.new_state is None:
                # Buffered inside QuorumDiLoCoMergeRule until quorum or grace timeout.
                self._quorum_pending_syncs.append(pending)
                self._quorum_pending_norms[id(pending)] = (comp_norms, raw_delta_norm)
                if getattr(payload_obj, "engine_state", None) is not None:
                    self._quorum_pending_engine_states[id(pending)] = payload_obj.engine_state
                continue

            batch = [*self._quorum_pending_syncs, pending]
            batch_norms: dict[int, tuple[dict[str, float], float] | None] = {
                id(p): self._quorum_pending_norms.pop(id(p), None) for p in self._quorum_pending_syncs
            }
            batch_norms[id(pending)] = (comp_norms, raw_delta_norm)
            batch_engine_states: dict[int, dict[str, Any] | None] = {
                id(p): self._quorum_pending_engine_states.pop(id(p), None) for p in self._quorum_pending_syncs
            }
            if getattr(payload_obj, "engine_state", None) is not None:
                batch_engine_states[id(pending)] = payload_obj.engine_state
            self._quorum_pending_syncs.clear()
            master_state, master_wire = self._commit_merge_outcome(
                outcome,
                batch,
                master_step,
                batch_norms=batch_norms,
                batch_engine_states=batch_engine_states,
            )

        if is_quorum_rule and self._quorum_pending_syncs:
            oldest_wait = time.monotonic() - self._quorum_pending_syncs[0].enqueued_at
            eff_flush_grace = _flush_grace_for(self._quorum_pending_syncs)
            if len(self._quorum_pending_syncs) >= quorum_size or oldest_wait >= eff_flush_grace:
                assert isinstance(self._merge_rule, QuorumDiLoCoMergeRule)
                batch = list(self._quorum_pending_syncs)
                batch_norms = {id(p): self._quorum_pending_norms.pop(id(p), None) for p in batch}
                batch_engine_states = {id(p): self._quorum_pending_engine_states.pop(id(p), None) for p in batch}
                self._harden_under_trimmed_quorum_batch(batch, batch_norms)
                outcome = self._merge_rule.flush(
                    _ensure_master_state(),
                    spec,
                    master_version=self._master_version,
                    master_step=master_step,
                )
                self._quorum_pending_syncs.clear()
                if outcome.accepted and outcome.new_state is not None:
                    self._commit_merge_outcome(
                        outcome,
                        batch,
                        master_step,
                        batch_norms=batch_norms,
                        batch_engine_states=batch_engine_states,
                    )
                elif not outcome.accepted and outcome.cosine_rejected_indices:
                    for p_rej in batch:
                        master_wire = self._handle_rejected_sync(
                            p_rej,
                            outcome.reason,
                            master_step=master_step,
                            master_state=master_state,
                            master_wire=master_wire,
                        )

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
        master_batch = int(self._info.get("batch_size", 0)) or None
        master_prec = str(self._info.get("precision", "")) or None
        contract_payload = config_values(self.config)
        self._coordinator = FederatedCoordinatorServer(
            bind=cfg.bind or DEFAULT_MASTER_BIND,
            config_sha256=self._info["config_sha256"],
            frozen_sha256=self._info["frozen_sha256"],
            token=cfg.token,
            initial_phase=initial_coord_phase,
            max_payload_bytes=cfg.max_payload_bytes,
            sync_timeout=cfg.sync_timeout,
            tls=cfg.tls,
            tls_cert=cfg.tls_cert,
            tls_key=cfg.tls_key,
            transport=cfg.transport,
            quic_streams=cfg.quic_streams,
            wire_compression=cfg.wire_compression,
            max_connections=cfg.max_connections,
            max_concurrent_transfers=cfg.max_concurrent_transfers,
            next_worker_id=self._next_worker_id,
            worker_lease_seconds=cfg.worker_lease_seconds,
            heartbeat_interval=cfg.heartbeat_interval,
            max_snapshot_lag=cfg.max_snapshot_lag,
            stagger_offset=cfg.stagger_offset,
            model_contract_sha256=str(self._info.get("model_contract_sha256", "")),
            data_contract_sha256=str(self._info.get("data_contract_sha256", "")),
            strict_config_parity=cfg.strict_config_parity,
            allow_heterogeneous_batch_size=cfg.allow_heterogeneous_batch_size,
            allow_heterogeneous_precision=cfg.allow_heterogeneous_precision,
            master_batch_size=master_batch,
            master_precision=master_prec,
            swarm_policy=self._build_swarm_policy(),
            contract_payload=contract_payload,
            on_swarm_event=self._on_coordinator_swarm_event,
        )
        self._coordinator.start()
        if self._coordinator.quic_uri and self._coordinator.quic_uri != self._coordinator.uri:
            logger.info(
                "Federated coordinator listening (transport=%s, wire_compression=%s): tcp=%s quic=%s",
                cfg.transport,
                cfg.wire_compression,
                self._coordinator.pinned_uri,
                self._coordinator.quic_uri,
            )
        else:
            logger.info(
                "Federated coordinator listening (transport=%s, wire_compression=%s): uri=%s",
                cfg.transport,
                cfg.wire_compression,
                self._coordinator.pinned_uri,
            )
        self._coordinator.set_step_progress(master_step, effective_steps)

        if self._phase == "active":
            v0 = self._extract_master_snapshot(for_join=True)
            self._record_version_ring(self._master_version, v0)
            self._coordinator.publish_active(
                self._master_version,
                master_step,
                effective_steps,
                v0.to_wire_dict(wire_dtype=cfg.wire_dtype),
                lazy=True,
            )
        elif self._phase in ("cooldown", "stopped"):
            self._coordinator.set_phase(self._phase)

        self._throughput_samples.append((time.monotonic(), master_step, effective_steps))
        self._write_federated_json(force=True)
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
            self._last_delta_norm = float(raw.get("last_delta_norm", 0.0))
            raw_step_norm = raw.get("last_step_delta_norm")
            self._last_step_delta_norm = (
                float(raw_step_norm)
                if isinstance(raw_step_norm, (int, float))
                and not isinstance(raw_step_norm, bool)
                and math.isfinite(float(raw_step_norm))
                and float(raw_step_norm) >= 0.0
                else None
            )
            self._next_worker_id = max(1, int(raw.get("next_worker_id", 1)))
            saved_phase = str(raw.get("phase", "warmup"))
            if saved_phase in ("warmup", "active", "cooldown", "stopped"):
                self._phase = saved_phase
            self._cooldown_remaining = max(0, int(raw.get("cooldown_remaining", 0)))
            self._restored_federated = True

        outer_path = ckpt_dir / "federated_outer.pt"
        if outer_path.is_file():
            outer_state = torch.load(outer_path, map_location="cpu", weights_only=True)
            if isinstance(outer_state, dict):
                if outer_state.get("rule") in (None, self._merge_rule.name):
                    self._merge_rule.load_state_dict(outer_state)
                if isinstance(outer_state.get("guard"), Mapping):
                    self._guard.load_state_dict(outer_state["guard"])

        return restored

    def update(self) -> CompletedUpdate:
        completed = self._island.update()
        master_step = int(completed.step)
        cfg = self._federated_config
        prev_phase = self._phase
        prev_syncs = self._syncs_applied

        self._observe_master_step_baseline(master_step, completed.metrics)

        if self._coordinator is not None:
            self._coordinator.set_step_progress(master_step, master_step + self._federated_merged_steps)

        if self._phase == "warmup":
            effective_steps = master_step + self._federated_merged_steps
            progress = effective_steps if cfg.stop_on == "effective_steps" else master_step
            if progress >= self._target_steps:
                self._phase = "stopped"
                self.training_complete = True
                if self._coordinator is not None:
                    self._coordinator.set_phase("stopped")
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
                    v0 = self._extract_master_snapshot(for_join=True)
                    self._record_version_ring(self._master_version, v0)
                    self._phase = "active"
                    if self._coordinator is not None:
                        self._coordinator.publish_active(
                            self._master_version,
                            master_step,
                            effective_steps,
                            v0.to_wire_dict(wire_dtype=cfg.wire_dtype),
                            lazy=True,
                        )
        elif self._phase == "active":
            self._drain_and_merge(master_step)
            effective_steps = master_step + self._federated_merged_steps
            if self._coordinator is not None:
                self._coordinator.set_step_progress(master_step, effective_steps)
                need_lag = self._coordinator.consume_snapshot_refresh_request()
                need_join = self._coordinator.consume_join_snapshot_request()
                if need_lag or need_join:
                    fresh_snap = self._extract_master_snapshot(for_join=True)
                    self._record_version_ring(self._master_version, fresh_snap, is_refresh=True)
                    self._coordinator.update_snapshot(
                        self._master_version,
                        master_step,
                        effective_steps,
                        fresh_snap.to_wire_dict(wire_dtype=cfg.wire_dtype),
                        lazy=True,
                    )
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
        elif self._phase == "cooldown":
            self._cooldown_remaining -= 1
            if self._cooldown_remaining <= 0 or master_step >= self._target_steps:
                self._phase = "stopped"
                self.training_complete = True
                if self._coordinator is not None:
                    self._coordinator.set_phase("stopped")

        effective_steps = master_step + self._federated_merged_steps
        self._throughput_samples.append((time.monotonic(), master_step, effective_steps))

        phase_changed = self._phase != prev_phase
        if phase_changed:
            self._record_swarm_event(
                "phase_changed",
                master_step=master_step,
                reason=f"{prev_phase}->{self._phase}",
            )

        if self._coordinator is not None:
            self._coordinator.set_step_progress(master_step, effective_steps)
            self._write_federated_json(force=(phase_changed or self._syncs_applied != prev_syncs))

        coord_stats = self._coordinator.status_snapshot() if self._coordinator is not None else {}
        roster = self._coordinator.roster_snapshot() if self._coordinator is not None else []
        _, active_swarm_gpus, _, _, mean_rtt_ms = self._compute_swarm_topology_stats(roster)
        mean_gpu_util_pct, mean_sync_stall_ms = self._compute_worker_efficiency_stats(roster)
        _, effective_sps, speedup_ratio = self._compute_throughput()
        guard_snap = self._guard.snapshot()
        median_norm_val = guard_snap.get("median_norm")
        delta_norm_median = float(median_norm_val) if (median_norm_val is not None and math.isfinite(float(median_norm_val))) else 0.0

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
                "federated/total_gpus": int(active_swarm_gpus),
                "federated/effective_steps_per_second": float(effective_sps),
                "federated/speedup_ratio": float(speedup_ratio),
                "federated/delta_norm": float(self._last_delta_norm),
                "federated/delta_norm_median": float(delta_norm_median),
                "federated/queue_depth": int(coord_stats.get("queue_depth", 0)),
                "federated/workers_dropped": int(coord_stats.get("dropped_workers", 0)),
                "federated/workers_quarantined": int(coord_stats.get("quarantined_workers", 0)),
                "federated/mean_worker_rtt_ms": float(mean_rtt_ms),
                "federated/mean_worker_gpu_util_pct": float(0.0 if mean_gpu_util_pct is None else mean_gpu_util_pct),
                "federated/mean_sync_stall_ms": float(0.0 if mean_sync_stall_ms is None else mean_sync_stall_ms),
            }
        )
        validate_trainer_update_scalars(
            None, resolve_engine(self.config), merged_metrics, len(self.config["objectives"])
        )

        with self._events_lock:
            step_events = tuple(self._pending_step_events)
            self._pending_step_events.clear()

        if "extra_events" in CompletedUpdate.__dataclass_fields__:
            return CompletedUpdate(
                step=completed.step,
                metrics=merged_metrics,
                estimated_flops=completed.estimated_flops,
                extra_events=step_events,
            )
        return CompletedUpdate(
            step=completed.step,
            metrics=merged_metrics,
            estimated_flops=completed.estimated_flops,
        )

    def checkpoint(self, run_dir: str | Path, metadata: dict[str, Any]) -> Path:
        ckpt_path = Path(self._inner_execution.checkpoint(run_dir, metadata))
        outer_state = self._merge_rule.state_dict()
        outer_state["guard"] = self._guard.state_dict()
        outer_path = ckpt_path / "federated_outer.pt"
        _atomic_torch_save(outer_path, outer_state)
        next_wid = (
            int(self._coordinator.next_worker_id)
            if self._coordinator is not None
            else int(self._next_worker_id)
        )
        fed_state = {
            "schema_version": 2,
            "master_version": int(self._master_version),
            "master_step": int(self._current_step()),
            "federated_merged_steps": int(self._federated_merged_steps),
            "syncs_applied": int(self._syncs_applied),
            "syncs_rejected": int(self._syncs_rejected),
            "last_staleness": float(self._last_staleness),
            "last_delta_norm": float(self._last_delta_norm),
            "last_step_delta_norm": self._last_step_delta_norm,
            "next_worker_id": next_wid,
            "phase": self._phase,
            "cooldown_remaining": int(self._cooldown_remaining),
            "merge_rule": self._merge_rule.name,
            "has_outer_state": True,
            "federated_config": self._federated_config.non_secret_dict(),
        }
        atomic_json(ckpt_path / "federated_state.json", fed_state)
        return ckpt_path

    def federated_manifest_summary(self) -> dict[str, Any]:
        coord_stats = self._coordinator.status_snapshot() if self._coordinator is not None else {}
        roster = self._coordinator.roster_snapshot() if self._coordinator is not None else []
        master_gpu_count, active_swarm_gpus, active_islands, gpu_inventory, mean_rtt_ms = (
            self._compute_swarm_topology_stats(roster)
        )
        mean_gpu_util_pct, mean_sync_stall_ms = self._compute_worker_efficiency_stats(roster)
        master_sps, effective_sps, speedup_ratio = self._compute_throughput()
        master_step = self._current_step()
        uri = None
        quic_uri = None
        tls_pin = None
        coordinator_epoch = None
        if self._coordinator is not None:
            coordinator_epoch = self._coordinator.coordinator_epoch
            tls_pin = self._coordinator.tls_pin
            quic_uri = self._coordinator.quic_uri
            if self._coordinator._bound_address is not None:
                uri = self._coordinator.uri
        return {
            "role": "master",
            "phase": self._phase,
            "merge_rule": self._federated_config.merge_rule,
            "stop_on": self._federated_config.stop_on,
            "transport": str(self._federated_config.transport),
            "wire_compression": str(self._federated_config.wire_compression),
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
            "stale_workers": int(coord_stats.get("stale_workers", 0)),
            "dropped_workers": int(coord_stats.get("dropped_workers", 0)),
            "quarantined_workers": int(coord_stats.get("quarantined_workers", 0)),
            "total_workers": int(coord_stats.get("total_workers", 0)),
            "master_gpu_count": int(master_gpu_count),
            "active_swarm_gpus": int(active_swarm_gpus),
            "active_islands": int(active_islands),
            "gpu_inventory": gpu_inventory,
            "master_steps_per_second": float(master_sps),
            "effective_steps_per_second": float(effective_sps),
            "speedup_ratio": float(speedup_ratio),
            "last_staleness": float(self._last_staleness),
            "last_delta_norm": float(self._last_delta_norm),
            "last_step_delta_norm": self._last_step_delta_norm,
            "mean_worker_rtt_ms": float(mean_rtt_ms),
            "mean_worker_gpu_util_pct": mean_gpu_util_pct,
            "mean_sync_stall_ms": mean_sync_stall_ms,
            "bytes_in": int(coord_stats.get("bytes_in", 0)),
            "bytes_out": int(coord_stats.get("bytes_out", 0)),
            "delta_replies_sent": int(coord_stats.get("delta_replies_sent", 0)),
            "full_replies_sent": int(coord_stats.get("full_replies_sent", 0)),
            "bytes_saved_delta": int(coord_stats.get("bytes_saved_delta", 0)),
            "bytes_saved_compression": int(coord_stats.get("bytes_saved_compression", 0)),
            "trainable_bytes": int((self._info or {}).get("trainable_bytes", 0)),
            "excluded_frozen_bytes": int((self._info or {}).get("excluded_frozen_bytes", 0)),
            "config_sha256": (self._info or {}).get("config_sha256"),
            "frozen_sha256": (self._info or {}).get("frozen_sha256"),
            "model_contract_sha256": (self._info or {}).get("model_contract_sha256"),
            "data_contract_sha256": (self._info or {}).get("data_contract_sha256"),
            "coordinator_epoch": coordinator_epoch,
            "uri": uri,
            "quic_uri": quic_uri,
            "tls_pin": tls_pin,
            "config": self._federated_config.non_secret_dict(),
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
            is_terminal = bool(self.training_complete or self._phase == "stopped")
            shutdown_phase = "stopped" if is_terminal else "restarting"
            self._phase = shutdown_phase
            self._flush_or_cancel_quorum_buffer(self._current_step(), flush_valid=False)
            if self._coordinator is not None:
                try:
                    self._coordinator.set_phase(shutdown_phase)
                    try:
                        self._write_federated_json(force=True)
                    except Exception:
                        pass
                    # Brief bounded grace window on real training completion so live workers
                    # finishing their final local steps receive phase="stopped" cleanly instead
                    # of hitting connection refused. On non-terminal restart (SIGTERM/SIGINT),
                    # in-flight RPCs receive phase="restarting" via set_phase + stop(drain_timeout)
                    # and workers stay alive to reconnect after Master resumes.
                    if is_terminal:
                        grace = min(1.5, float(self._federated_config.sync_timeout))
                        grace_deadline = time.monotonic() + grace
                        while time.monotonic() < grace_deadline:
                            if self._coordinator.status_snapshot().get("active_workers", 0) <= 0:
                                break
                            time.sleep(0.02)
                finally:
                    try:
                        self._write_federated_json(force=True)
                    except Exception:
                        pass
                    self._coordinator.stop(phase=shutdown_phase)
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
    mirror: Any = None,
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
    mirror_kw: dict[str, Any] = {"mirror": mirror} if mirror is not None else {}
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
        **mirror_kw,
    )


def resume_federated_master(
    run_dir: str | Path,
    checkpoint: Any = None,
    config_path: Any = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any] | None = None,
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
    mirror: Any = None,
) -> dict[str, Any]:
    """Resume a federated Master run, preserving version, merged steps, saved swarm config, and outer momentum."""
    run_path = Path(run_dir).resolve()
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    if isinstance(federated_config, FederatedConfig):
        fed_cfg = _normalize_master_federated_config(federated_config)
    else:
        from ..execution import _load_saved_federated_config

        saved_fed = _load_saved_federated_config(run_path, manifest, checkpoint=checkpoint)
        overrides = dict(federated_config) if isinstance(federated_config, Mapping) else None
        if saved_fed is not None:
            resolved_fed = resolve_federated_config(saved_fed, cli_overrides=overrides)
            if resolved_fed is None:
                raise ValueError("Failed to resolve saved federated configuration for resume")
            fed_cfg = _normalize_master_federated_config(resolved_fed)
        elif federated_config is not None:
            fed_cfg = _normalize_master_federated_config(federated_config)
        else:
            raise ValueError(
                "federated_config is required when resuming a run without persisted federated configuration"
            )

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
    mirror_kw: dict[str, Any] = {"mirror": mirror} if mirror is not None else {}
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
        **mirror_kw,
    )


__all__ = [
    "FederatedMasterExecution",
    "FederatedMasterExecutionFactory",
    "resume_federated_master",
    "run_federated_master",
]
