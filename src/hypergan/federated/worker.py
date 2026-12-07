"""Federated Worker runner and entrypoint.

Drives either a ``SingleDeviceIsland`` (single GPU / CPU) or a ``ReplicatedIsland``
(multi-GPU NCCL or multi-node Gloo/NCCL megacluster island), registering with the
Master coordinator over zero-pickle binary TCP, running staggered local steps,
uploading strictly trainable deltas/weights (0 frozen bytes), and pulling merged
Master state until Master transitions to ``cooldown`` or ``stopped``.
"""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import os
from pathlib import Path
import time
from typing import Any
import uuid

from ..config import load_config
from ..run_controller import AttemptContext
from ..run_signals import GracefulStop
from ..run_state import atomic_json
from .config import (
    DEFAULT_TOKEN_ENV,
    FederatedConfig,
    resolve_federated_config,
)
from .island import ReplicatedIsland, SingleDeviceIsland
from .merge import create_federated_merge_rule
from .state import (
    TrainableState,
    compute_delta,
    compute_touched_prior_rows,
)
from .transport import (
    AuthenticationError,
    FederatedClient,
    HandshakeMismatchError,
    TransportError,
)


def _normalize_worker_federated_config(federated_config: FederatedConfig | Mapping[str, Any]) -> FederatedConfig:
    if isinstance(federated_config, Mapping):
        raw = dict(federated_config)
        raw.setdefault("role", "worker")
        resolved = resolve_federated_config(raw)
        if resolved is None:
            raise ValueError("federated_config must specify a valid worker federated configuration")
        cfg = resolved
    elif isinstance(federated_config, FederatedConfig):
        cfg = federated_config
    else:
        raise ValueError(
            f"federated_config must be a FederatedConfig or mapping, got {type(federated_config).__name__}"
        )

    if not cfg.master:
        raise ValueError("federated_config.master is required for federated worker (expected 'tcp://<host>:<port>')")

    if cfg.token is None:
        env_token = os.environ.get(DEFAULT_TOKEN_ENV)
        if env_token and env_token.strip():
            cfg = dataclasses.replace(cfg, token=env_token)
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


class FederatedWorkerRunner:
    """Runs an asynchronous federated worker island against a Master coordinator."""

    def __init__(
        self,
        config: Mapping[str, Any],
        run_dir: str | Path,
        *,
        federated_config: FederatedConfig | Mapping[str, Any],
        inner_profile: Any = None,
        service_policy: dict[str, Any] | None = None,
        max_seconds: float | None = None,
        stop_after_steps: int | None = None,
    ) -> None:
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.federated_config = _normalize_worker_federated_config(federated_config)
        self._resolved_inner_profile = _resolve_inner_profile(inner_profile, config)
        self._service_policy = service_policy
        self.max_seconds = None if max_seconds is None else float(max_seconds)
        self.stop_after_steps = None if stop_after_steps is None else int(stop_after_steps)
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be a finite positive number")
        if self.stop_after_steps is not None and self.stop_after_steps < 1:
            raise ValueError("stop_after_steps must be a positive integer")

        merge_rule = create_federated_merge_rule(self.federated_config)
        self._payload_kind: str = str(merge_rule.payload_kind)
        self._island: SingleDeviceIsland | ReplicatedIsland | None = None

    def _build_island(self) -> SingleDeviceIsland | ReplicatedIsland:
        if self._resolved_inner_profile is None:
            from ..single_execution import SingleProcessExecution

            return SingleDeviceIsland(SingleProcessExecution(self.config))

        from ..replicated_execution import ReplicatedExecution

        exec_obj = ReplicatedExecution(
            self.config,
            self._resolved_inner_profile,
            service_policy=self._service_policy,
        )
        run_id = f"fed-worker-{uuid.uuid4().hex[:12]}"
        attempt_id = f"0001-{uuid.uuid4().hex[:12]}"
        attempt_dir = self.run_dir / "attempts" / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        context = AttemptContext(
            run_id=run_id,
            attempt_id=attempt_id,
            attempt_index=1,
            run_dir=self.run_dir,
            attempt_dir=attempt_dir,
        )
        exec_obj.configure_attempt(context, preview_every=0, on_event=None)
        return ReplicatedIsland(exec_obj)

    def run(self) -> dict[str, Any]:
        started = time.monotonic()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.federated_config
        assert cfg.master is not None

        def _deadline_exceeded() -> bool:
            return self.max_seconds is not None and (time.monotonic() - started) >= self.max_seconds

        island = self._build_island()
        self._island = island
        client = FederatedClient(
            cfg.master,
            token=cfg.token,
            connect_timeout=cfg.connect_timeout,
            sync_timeout=cfg.sync_timeout,
            max_payload_bytes=cfg.max_payload_bytes,
        )

        worker_id: int | None = None
        total_local_steps = 0
        sync_count = 0
        rejected_count = 0
        bytes_sent = 0
        bytes_received = 0
        round_steps_history: list[int] = []
        exit_reason = "completed"
        info: dict[str, Any] = {
            "config_sha256": "",
            "frozen_sha256": "",
            "trainable_param_count": 0,
            "frozen_param_count": 0,
            "trainable_bytes": 0,
            "excluded_frozen_bytes": 0,
        }

        with GracefulStop() as stop:
            try:
                island.start()
                info = island.federated_info()
                spec = island.state_spec

                # Signal-aware registration retry loop up to cfg.connect_timeout so SIGTERM/SIGINT
                # interrupts connection retries promptly instead of hanging until connect_timeout.
                reg = None
                reg_deadline = time.monotonic() + float(cfg.connect_timeout)
                last_reg_err: TransportError | None = None
                while True:
                    if stop.reason:
                        exit_reason = f"signal:{stop.reason}"
                        break
                    if _deadline_exceeded():
                        exit_reason = "max_seconds"
                        break
                    remaining = reg_deadline - time.monotonic()
                    if remaining <= 0:
                        if last_reg_err is not None:
                            raise last_reg_err
                        raise TransportError(f"Failed to register with {cfg.master} within {cfg.connect_timeout}s")
                    probe_client = FederatedClient(
                        cfg.master,
                        token=cfg.token,
                        connect_timeout=min(0.5, max(0.05, remaining)),
                        sync_timeout=cfg.sync_timeout,
                        max_payload_bytes=cfg.max_payload_bytes,
                    )
                    try:
                        reg = probe_client.register(
                            info["config_sha256"],
                            info["frozen_sha256"],
                            requested_worker_id=cfg.node_id,
                            metadata={
                                "pid": os.getpid(),
                                "trainable_bytes": int(info["trainable_bytes"]),
                                "excluded_frozen_bytes": int(info["excluded_frozen_bytes"]),
                            },
                        )
                        break
                    except (AuthenticationError, HandshakeMismatchError):
                        raise
                    except TransportError as exc:
                        last_reg_err = exc
                        if time.monotonic() >= reg_deadline:
                            raise
                        time.sleep(min(0.1, max(0.0, reg_deadline - time.monotonic())))

                init_payload: Any = None
                base_version = 0
                master_step = 0
                if reg is not None:
                    worker_id = int(reg.worker_id)
                    bytes_sent += int(reg.bytes_sent)
                    bytes_received += int(reg.bytes_received)
                    base_version = int(reg.master_version)
                    master_step = int(reg.master_step)

                    if reg.phase in ("cooldown", "stopped"):
                        exit_reason = f"master_{reg.phase}"
                    elif reg.phase == "warmup":
                        try:
                            active = client.wait_for_active(
                                worker_id,
                                poll_interval=min(1.0, cfg.connect_timeout),
                                stop_check=lambda: bool(stop.reason) or _deadline_exceeded(),
                            )
                        except (AuthenticationError, HandshakeMismatchError):
                            raise
                        except TransportError:
                            exit_reason = "master_disconnected"
                        else:
                            bytes_sent += int(active.bytes_sent)
                            bytes_received += int(active.bytes_received)
                            if active.phase != "active":
                                if stop.reason:
                                    exit_reason = f"signal:{stop.reason}"
                                elif _deadline_exceeded():
                                    exit_reason = "max_seconds"
                                else:
                                    exit_reason = f"master_{active.phase}"
                            else:
                                init_payload = active.state_payload
                                base_version = int(active.master_version)
                                master_step = int(active.master_step)
                    elif reg.phase == "active":
                        init_payload = reg.state_payload

                if init_payload is not None:
                    v0 = TrainableState.from_wire_dict(init_payload)
                    island.seed_island(worker_id)
                    island.apply_trainable_state(
                        v0,
                        sync_step=master_step,
                        sync_optimizer_mode=cfg.sync_optimizer_state,
                        apply_ema=(cfg.ema_mode == "merge"),
                    )
                    base_state = v0

                    include_opt = cfg.sync_optimizer_state == "merge"
                    include_ema = cfg.ema_mode == "merge"
                    round_idx = 0

                    while True:
                        if stop.reason:
                            exit_reason = f"signal:{stop.reason}"
                            break
                        if _deadline_exceeded():
                            exit_reason = "max_seconds"
                            break
                        if self.stop_after_steps is not None and total_local_steps >= self.stop_after_steps:
                            exit_reason = "stop_after_steps"
                            break

                        if round_idx == 0:
                            round_target = int(cfg.sync_every_steps) + (worker_id - 1) * int(cfg.stagger_offset)
                        else:
                            round_target = int(cfg.sync_every_steps)
                        if self.stop_after_steps is not None:
                            round_target = min(round_target, self.stop_after_steps - total_local_steps)
                        if round_target <= 0:
                            exit_reason = "stop_after_steps"
                            break

                        local_steps_done = 0
                        for _ in range(round_target):
                            if stop.reason or _deadline_exceeded():
                                break
                            if self.stop_after_steps is not None and total_local_steps >= self.stop_after_steps:
                                break
                            island.update()
                            local_steps_done += 1
                            total_local_steps += 1

                        if local_steps_done == 0:
                            if stop.reason:
                                exit_reason = f"signal:{stop.reason}"
                            elif _deadline_exceeded():
                                exit_reason = "max_seconds"
                            else:
                                exit_reason = "stop_after_steps"
                            break

                        round_steps_history.append(local_steps_done)
                        cur_state = island.extract_trainable_state(
                            base_buffers=base_state.buffers,
                            include_optimizer=include_opt,
                            include_ema=include_ema,
                        )
                        if self._payload_kind == "delta":
                            delta = compute_delta(
                                cur_state,
                                base_state,
                                spec,
                                wire_dtype=cfg.wire_dtype,
                            )
                            wire_payload = delta.to_wire_dict()
                        else:
                            # CRITICAL for weight_average: annotate touched prior rows so
                            # untouched particle rows never drag toward stale weights.
                            cur_state.prior_touched_rows = compute_touched_prior_rows(
                                cur_state.params,
                                base_state.params,
                                spec,
                            )
                            wire_payload = cur_state.to_wire_dict()

                        try:
                            reply = client.sync(
                                worker_id,
                                base_version=base_version,
                                local_steps=local_steps_done,
                                payload_kind=self._payload_kind,
                                payload=wire_payload,
                            )
                        except (AuthenticationError, HandshakeMismatchError):
                            raise
                        except TransportError:
                            exit_reason = "master_disconnected"
                            break

                        bytes_sent += int(reply.bytes_sent)
                        bytes_received += int(reply.bytes_received)

                        if reply.phase in ("cooldown", "stopped") or reply.merge_status == "phase_ended":
                            exit_reason = f"master_{reply.phase}"
                            break

                        sync_count += 1
                        if str(reply.merge_status).startswith("rejected"):
                            rejected_count += 1

                        if reply.state_payload is not None:
                            new_state = TrainableState.from_wire_dict(reply.state_payload)
                            island.apply_trainable_state(
                                new_state,
                                sync_step=int(reply.master_step),
                                sync_optimizer_mode=cfg.sync_optimizer_state,
                                apply_ema=(cfg.ema_mode == "merge"),
                            )
                            base_state = new_state
                            base_version = int(reply.master_version)

                        round_idx += 1
            finally:
                if worker_id is not None:
                    client.deregister(worker_id)
                island.shutdown()

        receipt = {
            "role": "worker",
            "worker_id": worker_id,
            "pid": os.getpid(),
            "master": cfg.master,
            "merge_rule": cfg.merge_rule,
            "payload_kind": self._payload_kind,
            "total_local_steps": int(total_local_steps),
            "sync_count": int(sync_count),
            "rejected_count": int(rejected_count),
            "round_steps_history": round_steps_history,
            "bytes_sent": int(bytes_sent),
            "bytes_received": int(bytes_received),
            "trainable_bytes": int(info["trainable_bytes"]),
            "excluded_frozen_bytes": int(info["excluded_frozen_bytes"]),
            "config_sha256": info["config_sha256"],
            "frozen_sha256": info["frozen_sha256"],
            "exit_reason": exit_reason,
            "seconds": round(time.monotonic() - started, 4),
        }
        atomic_json(self.run_dir / "worker_receipt.json", receipt)
        return receipt


def run_federated_worker(
    config_path: Any,
    run_dir: str | Path,
    steps: int | None = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any],
    inner_profile: Any = None,
    service_policy: dict[str, Any] | None = None,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Run a federated Worker island until Master enters cooldown/stopped or a budget ends."""
    fed_cfg = _normalize_worker_federated_config(federated_config)
    config = load_config(config_path)
    if steps is not None:
        config = load_config({**config, "training": {**config["training"], "steps": steps}})
    resolved_profile = _resolve_inner_profile(inner_profile, config)
    if resolved_profile is not None and resolved_profile["execution"].get("node_rank", 0) > 0:
        from ..replicated_execution import run_follower

        return run_follower(
            config,
            run_dir,
            steps,
            profile=resolved_profile,
            service_policy=service_policy,
        )

    runner = FederatedWorkerRunner(
        config,
        run_dir,
        federated_config=fed_cfg,
        inner_profile=resolved_profile,
        service_policy=service_policy,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
    )
    return runner.run()


__all__ = [
    "FederatedWorkerRunner",
    "run_federated_worker",
]
