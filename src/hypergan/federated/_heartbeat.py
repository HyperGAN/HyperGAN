"""Shared worker lease renewal, independent of trainer construction."""

from __future__ import annotations

import math
import threading

from .transport import (
    AuthenticationError,
    FederatedClient,
    HandshakeMismatchError,
    ReRegisterRequiredError,
    TransportError,
    WorkerQuarantinedError,
)


class _WorkerHeartbeatThread:
    """Background daemon thread keeping the worker's coordinator lease alive."""

    def __init__(
        self,
        client: FederatedClient,
        *,
        worker_id: int,
        session_id: str,
        coordinator_epoch: str,
        heartbeat_interval: float,
    ) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_id: int = int(worker_id)
        self._session_id: str = str(session_id)
        self._coordinator_epoch: str = str(coordinator_epoch)
        self._interval: float = max(0.05, float(heartbeat_interval))
        self._state: str = "training"
        self._local_step: int = 0
        self._round_steps_done: int = 0
        self._round_target: int = 0
        self._local_steps_per_second: float = 0.0
        self._gpu_util_pct: float | None = None
        self._sync_stall_ms_ema: float | None = None
        self._async_overlap_enabled: bool = False
        self._master_phase: str = "active"
        self.re_register_needed = threading.Event()
        self.quarantined = threading.Event()
        self.quarantine_reason: str | None = None
        self._thread: threading.Thread | None = None

    @property
    def master_phase(self) -> str:
        with self._lock:
            return self._master_phase

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"hypergan-fed-hb-{self._worker_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def update_session(
        self,
        worker_id: int,
        session_id: str,
        coordinator_epoch: str,
        *,
        heartbeat_interval: float | None = None,
        phase: str | None = None,
    ) -> None:
        with self._lock:
            self._worker_id = int(worker_id)
            self._session_id = str(session_id)
            self._coordinator_epoch = str(coordinator_epoch)
            if heartbeat_interval is not None and heartbeat_interval > 0:
                self._interval = max(0.05, float(heartbeat_interval))
            if phase is not None:
                self._master_phase = str(phase)
            self.re_register_needed.clear()

    def update_progress(
        self,
        *,
        state: str | None = None,
        local_step: int | None = None,
        round_steps_done: int | None = None,
        round_target: int | None = None,
        local_steps_per_second: float | None = None,
        gpu_util_pct: float | None = None,
        sync_stall_ms_ema: float | None = None,
        async_overlap_enabled: bool | None = None,
    ) -> None:
        with self._lock:
            if state is not None:
                self._state = str(state)
            if local_step is not None:
                self._local_step = int(local_step)
            if round_steps_done is not None:
                self._round_steps_done = int(round_steps_done)
            if round_target is not None:
                self._round_target = int(round_target)
            if local_steps_per_second is not None and math.isfinite(float(local_steps_per_second)):
                self._local_steps_per_second = max(0.0, float(local_steps_per_second))
            if gpu_util_pct is not None and math.isfinite(float(gpu_util_pct)):
                self._gpu_util_pct = max(0.0, min(100.0, float(gpu_util_pct)))
            if sync_stall_ms_ema is not None and math.isfinite(float(sync_stall_ms_ema)) and float(sync_stall_ms_ema) >= 0.0:
                self._sync_stall_ms_ema = float(sync_stall_ms_ema)
            if async_overlap_enabled is not None:
                self._async_overlap_enabled = bool(async_overlap_enabled)

    def _run(self) -> None:
        while True:
            with self._lock:
                interval = self._interval
            if self._stop_event.wait(timeout=interval):
                return
            if self.re_register_needed.is_set() or self.quarantined.is_set():
                continue
            with self._lock:
                wid = self._worker_id
                sid = self._session_id
                epoch = self._coordinator_epoch
                st = self._state
                prog = self._round_steps_done
                target = self._round_target
                sps = self._local_steps_per_second
                gu = self._gpu_util_pct
                stall_ms = self._sync_stall_ms_ema
                async_ov = self._async_overlap_enabled
            try:
                resp = self._client.heartbeat(
                    wid,
                    session_id=sid,
                    coordinator_epoch=epoch,
                    round_progress_steps=prog,
                    round_target_steps=target,
                    local_steps_per_second=sps,
                    state=st,
                    gpu_util_pct=gu,
                    sync_stall_ms_ema=stall_ms,
                    async_overlap_enabled=async_ov,
                    timeout=min(5.0, max(1.0, interval)),
                )
            except WorkerQuarantinedError as exc:
                with self._lock:
                    if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                        self.quarantine_reason = str(exc)
                        self.quarantined.set()
            except ReRegisterRequiredError:
                with self._lock:
                    if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                        self.re_register_needed.set()
            except (AuthenticationError, HandshakeMismatchError):
                return
            except (TransportError, OSError):
                # Transient failure; next heartbeat or SYNC reconnect loop will handle it.
                continue
            else:
                phase = resp.get("phase")
                if isinstance(phase, str):
                    with self._lock:
                        if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                            self._master_phase = phase
                            if phase == "restarting":
                                self.re_register_needed.set()
