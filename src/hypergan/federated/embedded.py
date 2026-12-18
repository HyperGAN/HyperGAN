"""Asynchronous federation for a host that owns its optimizer, step loop and checkpoints.

Only named live parameters cross this boundary. The host decides which tensors
participate and supplies a contract binding the frozen model, data and recipe.
This API is for mutually trusted processes on a single machine.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import time
from typing import Any, Mapping

import torch

from ._heartbeat import _WorkerHeartbeatThread
from .merge import DeltaSGDMergeRule, WorkerSubmission
from .state import FederatedStateSpec, TrainableDelta, TrainableState
from .transport import (
    FederatedClient,
    FederatedCoordinatorServer,
    PendingSync,
    ReRegisterRequiredError,
    TransportError,
    WorkerQuarantinedError,
    parse_bind_address,
    parse_master_uri_full,
)

_SCHEMA = "hypergan-embedded-delta-sgd-v1"
_Tensors = dict[str, torch.Tensor]


def _natural(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_peer(host: str, token: str) -> None:
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError("Embedded federation requires a loopback address")
    if not isinstance(token, str) or len(token) < 16:
        raise ValueError("Supply a private run token of at least 16 characters")


def _valid_id(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 128 and value.isprintable() and bool(value.strip())


def _sync_id(epoch: str, session: str, base: int) -> str:
    return hashlib.sha256(f"{epoch}/{session}/{base}".encode()).hexdigest()


def _digest(tensors: _Tensors) -> str:
    digest = hashlib.sha256()
    for value in tensors.values():
        digest.update(value.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _checksum(state: dict[str, Any]) -> str:
    encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class _Parameters:
    def __init__(self, tensors: Mapping[str, torch.Tensor], contract: str):
        if not isinstance(contract, str) or not contract.strip():
            raise ValueError("A nonempty model, recipe and data contract is required")
        if not tensors or any(not isinstance(k, str) or not k for k in tensors):
            raise ValueError("Provide nonempty names and at least one live tensor")
        self.live = {f"owner.{k}": tensors[k] for k in sorted(tensors)}
        seen = set()
        for key, value in self.live.items():
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or not value.numel() or value.device.type not in ("cpu", "cuda")
                    or value.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
                raise ValueError(f"{key} must be a nonempty dense floating point tensor")
            storage = (value.device, value.untyped_storage().data_ptr())
            if storage in seen:
                raise ValueError(f"{key} aliases another tensor, supply each storage only once")
            seen.add(storage)
        schema = [(k, tuple(t.shape), str(t.dtype)) for k, t in self.live.items()]
        self.schema = hashlib.sha256(json.dumps([_SCHEMA, schema]).encode()).hexdigest()
        self.contract = hashlib.sha256(contract.encode()).hexdigest()
        self.byte_limit = sum(t.nbytes for t in self.live.values()) + 1024 * 1024 + 512 * len(self.live)

    def snapshot(self) -> _Tensors:
        return {
            name: tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
            for name, tensor in self.live.items()
        }

    def matches(self, state: Any) -> bool:
        return isinstance(state, dict) and state.keys() == self.live.keys() and all(
            isinstance(state[k], torch.Tensor)
            and state[k].dtype == t.dtype and state[k].shape == t.shape
            for k, t in self.live.items()
        )

    def validate(self, state: Any) -> None:
        if not self.matches(state) or not all(torch.isfinite(t).all().item() for t in state.values()):
            raise ValueError("Invalid embedded tensor schema or nonfinite values")

    @torch.no_grad()
    def install(self, state: _Tensors) -> None:
        for k, t in self.live.items():
            t.copy_(state[k])


class EmbeddedMaster:
    """Merge worker deltas between local steps using HyperGAN's delta SGD rule.

    Call advance once immediately after each local update. Save state_dict()
    and the corresponding native checkpoint as one committed generation.
    The owner calls advance, revoke and state_dict from its training thread.
    """

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        *,
        contract: str,
        token: str,
        step: int = 0,
        bind: str = "127.0.0.1:0",
        max_staleness: int = 16,
        max_workers: int = 8,
        worker_lease_seconds: float = 45.0,
        max_round_seconds: float = 300.0,
        checkpoint: Mapping[str, Any] | None = None,
    ) -> None:
        host, port = parse_bind_address(bind)
        _validate_peer(host, token)
        self._params = _Parameters(tensors, contract)
        self._snapshot = self._params.snapshot()
        self._params.validate(self._snapshot)
        self._step = _natural(step, "step")
        self._max_staleness = _natural(max_staleness, "max_staleness")
        self._max_workers = _natural(max_workers, "max_workers")
        if not math.isfinite(worker_lease_seconds) or worker_lease_seconds < 0.25:
            raise ValueError("worker_lease_seconds must be at least 0.25 seconds")
        if not math.isfinite(max_round_seconds) or max_round_seconds <= 0:
            raise ValueError("max_round_seconds must be positive")
        self._max_round_seconds = float(max_round_seconds)
        self._rule = DeltaSGDMergeRule(sync_optimizer_state="local", step_scale_mode="none")
        self._spec = FederatedStateSpec(
            trainable_param_keys=tuple(("owner", name) for name in sorted(tensors)),
            frozen_param_keys=(), frozen_buffer_keys=(), mutable_buffer_keys=(),
            prior_particle_keys=set(), prior_num_particles=None, critic_trainable_keys={},
        )
        self._accepted = self._rejected = self._credited = 0
        self._last_sync: dict[str, Any] | None = None
        self._revoked: set[str] = set()
        if checkpoint is not None:
            self._restore(checkpoint)
        self._server = FederatedCoordinatorServer(
            host, port, tls="auto", token=token,
            config_sha256=self._params.schema, frozen_sha256=self._params.contract,
            max_payload_bytes=self._params.byte_limit, admission_validator=self._admit,
            worker_lease_seconds=worker_lease_seconds, heartbeat_interval=min(10., worker_lease_seconds / 4),
        )

    def _admit(self, label: str | None, occupied: tuple[str | None, ...]) -> str | None:
        if not _valid_id(label) or label in self._revoked:
            return "Invalid or revoked allocation"
        if label in occupied:
            return "Allocation already registered"
        if len(occupied) >= self._max_workers:
            return "Worker limit reached"
        return None

    def __enter__(self) -> EmbeddedMaster:
        self._server.publish_active(self._step, self._step, self._step + self._credited, self._snapshot, lazy=True)
        self._server.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.stop()

    @property
    def uri(self) -> str:
        """Pinned TLS address. Distribute the run token separately."""
        return self._server.pinned_uri

    def revoke(self, allocation_id: str) -> None:
        """Reject queued and future work for this allocation."""
        if not _valid_id(allocation_id):
            raise ValueError("Invalid allocation_id")
        self._revoked.add(allocation_id)
        for wid, rec in self._server.workers.items():
            if rec.label == allocation_id:
                self._server.quarantine_worker(wid, reason="allocation revoked")

    def status(self) -> dict[str, Any]:
        """Bounded progress counters without session credentials or tensor data."""
        live = self._server.status_snapshot()
        return {
            "master_step": self._step, "effective_steps": self._step + self._credited,
            "worker_steps": self._credited, "accepted_syncs": self._accepted,
            "rejected_syncs": self._rejected, "active_workers": live["active_workers"],
            "queue_depth": live["queue_depth"], "phase": live["phase"],
            "last_sync": self._last_sync.copy() if self._last_sync else None,
        }

    def _binding(self) -> dict[str, Any]:
        return {
            "schema": _SCHEMA, "tensor_schema": self._params.schema,
            "contract": self._params.contract, "tensor_sha256": _digest(self._snapshot),
            "master_step": self._step, "max_staleness": self._max_staleness,
            "max_round_seconds": self._max_round_seconds,
        }

    def state_dict(self) -> dict[str, Any]:
        """JSON metadata for a native FULL checkpoint at the same step."""
        state = {
            **self._binding(), "worker_steps": self._credited, "accepted_syncs": self._accepted,
            "rejected_syncs": self._rejected, "revoked": sorted(self._revoked),
        }
        return {**state, "checksum": _checksum(state)}

    def _restore(self, state: Mapping[str, Any]) -> None:
        if any(state.get(k) != v for k, v in self._binding().items()):
            raise ValueError("Embedded checkpoint does not match host parameters, contract or step")
        self._accepted = _natural(state.get("accepted_syncs"), "accepted_syncs")
        self._rejected = _natural(state.get("rejected_syncs"), "rejected_syncs")
        self._credited = _natural(state.get("worker_steps"), "worker_steps")
        if not self._accepted <= self._credited <= (2**31 - 1) * self._accepted:
            raise ValueError("Inconsistent embedded checkpoint counters")
        revoked = state.get("revoked")
        if not isinstance(revoked, list) or not all(_valid_id(label) for label in revoked):
            raise ValueError("Invalid revoked allocations")
        self._revoked = set(revoked)
        if self.state_dict() != state:
            raise ValueError("Invalid embedded checkpoint checksum or fields")

    def _merge(self, pending: PendingSync, state: _Tensors) -> tuple[_Tensors, dict[str, Any]]:
        server = self._server
        worker = server.workers.get(pending.worker_id)
        base = pending.base_version
        staleness = self._step - base
        status = "rejected_invalid"
        norm = None
        if (worker is None or not worker.active or worker.label in self._revoked
                or pending.session_id != worker.session_id or pending.abandoned):
            status = "rejected_inactive"
        elif pending.sync_id != _sync_id(server.coordinator_epoch, worker.session_id, base):
            status = "rejected_sync_id"
        elif base < worker.last_reply_version:
            # A retry outlived the bounded transport reply cache.
            status = "rejected_duplicate"
        elif staleness < 0 or staleness > self._max_staleness or pending.base_master_step != base:
            status = "rejected_stale"
        elif pending.enqueued_at - worker.round_started > self._max_round_seconds:
            status = "rejected_stalled"
        elif (pending.payload_kind == "delta" and 0 < pending.local_steps <= 2**31 - 1
              and self._params.matches(pending.payload)):
            outcome = self._rule.merge(
                TrainableState(params=state, buffers={}),
                WorkerSubmission(pending.worker_id, base, pending.local_steps,
                                 "delta", TrainableDelta(delta_params=pending.payload)),
                self._spec, master_version=self._step,
            )
            if outcome.accepted and outcome.new_state is not None and math.isfinite(outcome.delta_norm):
                candidate = outcome.new_state.params
                # A finite delta can overflow on application to a narrow dtype.
                if all(torch.isfinite(t).all().item() for t in candidate.values()):
                    if any(not torch.equal(t, state[k]) for k, t in candidate.items()):
                        state, status, norm = candidate, "merged", outcome.delta_norm
                    else:
                        status, norm = "rejected_no_change", outcome.delta_norm

        accepted = status == "merged"
        credit = pending.local_steps if accepted else 0
        # Server-observed round wall time includes transfer but excludes queue wait.
        end_ms = int(pending.enqueued_at * 1000)
        start_ms = min(end_ms, int(worker.round_started * 1000)) if worker else end_ms
        self._credited += credit
        self._accepted += int(accepted)
        self._rejected += int(not accepted)
        server.record_worker_sync_metrics(
            pending.worker_id,
            staleness=max(0, staleness),
            delta_norm=norm,
            local_steps=pending.local_steps,
            rejected=not accepted,
        )
        event = {
            "sync_id": pending.sync_id, "allocation_id": worker.label if worker else None,
            "worker_id": pending.worker_id, "merge_status": status, "local_steps": pending.local_steps,
            "staleness": staleness, "master_step": self._step + 1,
            "effective_steps": self._step + 1 + self._credited, "worker_steps": self._credited,
            "credited_steps": credit, "bytes_in": pending.bytes_in, "delta_norm": norm,
            "start_ms": start_ms, "end_ms": end_ms, "elapsed_ms": end_ms - start_ms,
        }
        return state, event

    def advance(self, *, step: int) -> list[dict[str, Any]]:
        """Publish one local update, first merging ready rounds without waiting."""
        if _natural(step, "step") != self._step + 1 or self._server.phase != "active":
            raise ValueError("advance requires the next consecutive step of an active master")
        state = self._params.snapshot()
        self._params.validate(state)
        pending = self._server.drain_pending(claim=True)
        events = []
        for item in pending:
            state, event = self._merge(item, state)
            events.append(event)
        if any(e["merge_status"] == "merged" for e in events):
            self._params.install(state)
        if events:
            self._last_sync = events[-1].copy()
        self._step = step
        self._snapshot = state
        effective = step + self._credited
        self._server.update_snapshot(step, step, effective, state, lazy=True)
        for item, event in zip(pending, events):
            self._server.complete_sync(
                item, merge_status=event["merge_status"], master_version=step,
                master_step=step, effective_steps=effective, reply_state_payload=state,
            )
        # Heartbeats prove liveness, not progress. A stalled trainer must not
        # occupy a worker slot indefinitely or accrue credit for waiting.
        now = time.monotonic()
        for worker in self._server.workers.values():
            if (worker.active and worker.state != "syncing" and worker.label
                    and now - worker.round_started > self._max_round_seconds):
                self.revoke(worker.label)
        return events


class EmbeddedWorker:
    """Train a local owner against the last snapshot, then exchange its delta."""

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        *,
        contract: str,
        token: str,
        master_uri: str,
        allocation_id: str,
    ) -> None:
        scheme, host, _, pin = parse_master_uri_full(master_uri)
        _validate_peer(host, token)
        if scheme != "tls" or not pin:
            raise ValueError("An embedded worker requires the master's pinned TLS URI")
        if not _valid_id(allocation_id):
            raise ValueError("Invalid allocation_id")
        self._params = _Parameters(tensors, contract)
        self._allocation_id = allocation_id
        self._client = FederatedClient(
            master_uri, token=token, max_payload_bytes=self._params.byte_limit, connect_timeout=5,
        )

    def __enter__(self) -> EmbeddedWorker:
        try:
            self._join = self._client.register(
                self._params.schema, self._params.contract, label=self._allocation_id
            )
            self._heartbeat = _WorkerHeartbeatThread(
                self._client, worker_id=self._join.worker_id, session_id=self._join.session_id,
                coordinator_epoch=self._join.coordinator_epoch,
                heartbeat_interval=self._join.heartbeat_interval,
            )
            self._heartbeat.start()
            self._adopt(self._join.state_payload, self._join.master_version)
            return self
        except BaseException:
            if hasattr(self, "_heartbeat"):
                self.__exit__()
            else:
                self._client.close()
            raise

    def _adopt(self, state: _Tensors, version: int) -> None:
        self._params.validate(state)
        self._params.install(state)
        self._base = state
        self._version = version

    def __exit__(self, *exc: Any) -> None:
        try:
            self._heartbeat.stop()
            self._client.deregister(
                self._join.worker_id, session_id=self._join.session_id,
                coordinator_epoch=self._join.coordinator_epoch,
            )
        finally:
            self._client.close()

    def sync(self, *, local_steps: int) -> dict[str, Any]:
        """Submit one local round. Block until the next master boundary or shutdown."""
        if type(local_steps) is not int or not 1 <= local_steps <= 2**31 - 1:
            raise ValueError("local_steps must be a positive 32-bit integer")
        if self._heartbeat.quarantined.is_set():
            raise WorkerQuarantinedError(self._heartbeat.quarantine_reason or "Allocation revoked")
        if self._heartbeat.re_register_needed.is_set():
            raise ReRegisterRequiredError("Worker lease expired or master restarted")
        delta = self._params.snapshot()
        for key, t in delta.items():
            t.sub_(self._base[key])
        session = self._join
        sync_id = _sync_id(session.coordinator_epoch, session.session_id, self._version)
        self._heartbeat.update_progress(state="syncing")
        try:
            result = self._client.sync(
                session.worker_id, session_id=session.session_id, coordinator_epoch=session.coordinator_epoch,
                sync_id=sync_id, base_version=self._version, base_master_step=self._version,
                payload_kind="delta", payload=delta, local_steps=local_steps,
            )
        finally:
            self._heartbeat.update_progress(state="training")
        if result.coordinator_epoch != session.coordinator_epoch:
            raise TransportError("Master epoch changed during sync")
        if result.phase == "active":
            self._adopt(result.state_payload, result.master_version)
        return {
            "sync_id": sync_id, "allocation_id": self._allocation_id,
            "worker_id": session.worker_id, "merge_status": result.merge_status,
            "master_step": result.master_step, "effective_steps": result.effective_steps,
            "phase": result.phase,
        }
