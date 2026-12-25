"""Dual-lane, non-blocking Master uplink (`MirrorPublisher`) for HyperGAN Mirror.

Streams live training runs outbound over persistent HTTP(S) connections to a
remote Mirror without ever blocking or impacting the training hot path:

- **Lane 1 (Telemetry & Control)**: Handshake (`/register`), raw `\\n`-aligned
  gzipped `events.jsonl` slices (preserving byte-exact `event_boundary` hashes),
  coalesced small JSON/TOML state snapshots in strict dependency order
  (catalogs before events/manifest/evals, eval files before `stream.json`,
  previews before `previews/index.json`), periodic heartbeats, and inbound
  control command pickup via `run_requests.submit_request()`.
- **Lane 2 (Async Chunked Binary Artifacts)**: Independent keep-alive connection
  uploading large binary artifacts in resumable 2 MiB chunks with priority order
  P1 previews -> P2 EMA bundle (`model.pt`/`model.sha256`) -> P3 checkpoints
  (`checkpoints/<name>/*` and `distributed-checkpoints/<name>/*`) according to
  `config.checkpoints` (`latest`, `all`, `bundle`, `none`), with bounded upload
  pinning (`pinned_checkpoints()`) in `all` mode.
- **Total Fault Isolation**: Strictly Python stdlib + Torch-free + Starlette-free.
  `notify()` is a lock-free `threading.Event.set()` (<1 us, zero allocation).
  Network errors, timeouts, 4xx/5xx, and dead servers stay strictly inside
  daemon threads with jittered exponential backoff and bounded shutdown drain.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import gzip
import hashlib
import http.client
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import socket
import stat
import threading
import time
from typing import Any
from urllib.parse import quote, urlsplit

from .. import run_requests
from .protocol import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_LEASE_SECONDS,
    EMPTY_SHA256,
    HEADER_CHUNK_SHA256,
    HEADER_OFFSET,
    HEADER_PROTOCOL_VERSION,
    HEADER_SESSION,
    HEADER_SHA256,
    MAX_EVENT_BATCH_BYTES,
    MAX_EVENT_REQUEST_BYTES,
    MAX_STATE_FILE_BYTES,
    MIRROR_API_PREFIX,
    MIRROR_PROTOCOL_VERSION,
    MirrorConfig,
    MirrorProtocolError,
    PinnedHTTPSConnection,
    build_artifact_init_request,
    build_checkpoint_commit_request,
    build_finish_request,
    build_register_request,
    build_state_request,
    build_ssl_context,
    normalize_cert_pin,
    resolve_mirror_token,
    validate_mirror_url,
    validate_relative_path,
    validate_run_id,
)

__all__ = ["MirrorPublisher"]

logger = logging.getLogger(__name__)

_BACKOFF_INITIAL_SECONDS = 0.5
_BACKOFF_MAX_SECONDS = 30.0
_WARNING_INTERVAL_SECONDS = 30.0
_IDLE_POLL_SECONDS = 0.25
_LANE2_IDLE_POLL_SECONDS = 0.5
_MAX_TRAIN_LOG_STATE_BYTES = 1024 * 1024  # 1 MiB cap for optional train.log state sync

_CHECKPOINT_ROOTS = ("checkpoints", "distributed-checkpoints")
_BUNDLE_FILES = ("model.pt", "model.sha256")
_ROOT_STATE_FILES = (
    "hypergan.toml",
    "model.json",
    "init_transfer.json",
    "federated.json",
    "console.json",
    "samples.json",
    "manifest.json",
    "summary.json",
    "train.log",
)
_EVAL_SUPPORT_FILES = ("progress.json", "events.jsonl", "receipt.json")
_PREVIEW_GRID_FIELDS = (
    "image_grid",
    "real_image_grid",
    "input_image_grid_0",
    "input_image_grid_1",
    "input_image_grid_2",
    "input_image_grid_3",
    "extra_image_grid_0",
    "extra_image_grid_1",
    "extra_image_grid_2",
    "extra_image_grid_3",
    "comparison_image_grid",
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_STEP_RE = re.compile(r"-step-(\d+)-")
_VALID_CONTROL_ACTIONS = frozenset({"checkpoint", "sample", "stop"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_prefix(path: Path, length: int) -> tuple[int, str]:
    """Compute SHA-256 of the first ``length`` bytes of ``path`` (returns ``(bytes_read, hex)``)."""
    if length <= 0:
        return 0, EMPTY_SHA256
    digest = hashlib.sha256()
    remaining = length
    total = 0
    with path.open("rb") as handle:
        while remaining > 0:
            block = handle.read(min(1024 * 1024, remaining))
            if not block:
                break
            digest.update(block)
            n = len(block)
            remaining -= n
            total += n
    return total, digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_preview_ref(raw_path: str, run_dir: Path) -> str | None:
    """Resolve a preview path from ``previews/index.json`` to a run-relative POSIX path."""
    if not isinstance(raw_path, str) or not raw_path:
        return None
    norm = raw_path.replace("\\", "/")
    if not norm.startswith("/") and ":" not in norm:
        rel = norm
    else:
        local_prefix = run_dir.as_posix().rstrip("/") + "/"
        if norm.startswith(local_prefix):
            rel = norm[len(local_prefix) :]
        else:
            parts = PurePosixPath(norm).parts
            if "previews" in parts:
                rel = "/".join(parts[parts.index("previews") :])
            else:
                return None
    try:
        return validate_relative_path(rel)
    except MirrorProtocolError:
        return None


def _extract_preview_references(raw_index_bytes: bytes, run_dir: Path) -> list[str]:
    """Return all allowlisted relative preview file paths referenced by ``previews/index.json``."""
    try:
        doc = json.loads(raw_index_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    if not isinstance(doc, dict):
        return []
    previews = doc.get("previews")
    if not isinstance(previews, list):
        return []
    refs: list[str] = []
    seen: set[str] = set()
    for entry in previews:
        if not isinstance(entry, dict):
            continue
        raw_refs: list[str] = []
        if isinstance(entry.get("path"), str):
            raw_refs.append(entry["path"])
        for grid_field in _PREVIEW_GRID_FIELDS:
            grid = entry.get(grid_field)
            if isinstance(grid, dict) and isinstance(grid.get("path"), str):
                raw_refs.append(grid["path"])
        for raw_ref in raw_refs:
            rel = _normalize_preview_ref(raw_ref, run_dir)
            if rel is not None and rel != "previews/index.json" and rel not in seen:
                seen.add(rel)
                refs.append(rel)
    return refs


def _normalize_artifact_ref(raw_path: str, run_dir: Path) -> str | None:
    """Resolve an artifact path from ``artifacts/index.json`` to a run-relative POSIX path."""
    if not isinstance(raw_path, str) or not raw_path:
        return None
    norm = raw_path.replace("\\", "/")
    if not norm.startswith("/") and ":" not in norm:
        rel = norm
    else:
        local_prefix = run_dir.as_posix().rstrip("/") + "/"
        if norm.startswith(local_prefix):
            rel = norm[len(local_prefix) :]
        else:
            parts = PurePosixPath(norm).parts
            if "artifacts" in parts:
                rel = "/".join(parts[parts.index("artifacts") :])
            else:
                return None
    try:
        return validate_relative_path(rel)
    except MirrorProtocolError:
        return None


def _extract_artifact_references(raw_index_bytes: bytes, run_dir: Path) -> list[str]:
    """Return all allowlisted relative artifact file paths referenced by ``artifacts/index.json``."""
    try:
        doc = json.loads(raw_index_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return []
    if not isinstance(doc, dict):
        return []
    artifacts = doc.get("artifacts")
    entries: list[Any]
    if isinstance(artifacts, dict):
        entries = list(artifacts.values())
    elif isinstance(artifacts, list):
        entries = artifacts
    else:
        return []
    refs: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        raw_ref = entry.get("path")
        if not isinstance(raw_ref, str):
            continue
        rel = _normalize_artifact_ref(raw_ref, run_dir)
        if rel is not None and rel != "artifacts/index.json" and rel not in seen:
            seen.add(rel)
            refs.append(rel)
    return refs


def _read_json_file(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        return None


class _TransportError(RuntimeError):
    """Internal transport/HTTP error raised inside daemon lanes for backoff handling."""

    def __init__(self, message: str, *, status_code: int | None = None, code: str | None = None, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.payload = payload or {}


class _SessionExpiredError(_TransportError):
    """Raised when the server rejects an expired or unknown session ID."""


class _PublisherHTTPClient:
    """Independent persistent keep-alive HTTP(S) client for a single publisher lane.

    Each lane owns its own client so Lane 1 and Lane 2 never share sockets or
    contend on locks. Supports safe cross-thread socket abort on bounded shutdown.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        ca_cert: str | None = None,
        cert_pin: str | None = None,
        connect_timeout: float = 5.0,
        default_timeout: float = 15.0,
    ) -> None:
        self.base_url = validate_mirror_url(base_url)
        parsed = urlsplit(self.base_url)
        self._scheme = parsed.scheme
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._token = token
        self._cert_pin = normalize_cert_pin(cert_pin) if cert_pin is not None else None
        self._ssl_context = (
            build_ssl_context(ca_cert=ca_cert, cert_pin=self._cert_pin)
            if self._scheme == "https"
            else None
        )
        self._connect_timeout = float(connect_timeout)
        self._default_timeout = float(default_timeout)
        self._conn: http.client.HTTPConnection | None = None
        self._sock_lock = threading.Lock()
        self._active_sock: socket.socket | None = None
        self._aborted = False

    def _connect(self, *, connect_timeout: float, io_timeout: float) -> http.client.HTTPConnection:
        if self._conn is not None and self._conn.sock is not None:
            try:
                self._conn.sock.settimeout(io_timeout)
                return self._conn
            except OSError:
                self.close()
        elif self._conn is not None:
            self.close()

        if self._scheme == "https":
            conn: http.client.HTTPConnection = PinnedHTTPSConnection(
                self._host,
                self._port,
                timeout=connect_timeout,
                context=self._ssl_context,
                cert_pin=self._cert_pin,
            )
        else:
            conn = http.client.HTTPConnection(
                self._host,
                self._port,
                timeout=connect_timeout,
            )
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(io_timeout)
        with self._sock_lock:
            if self._aborted:
                try:
                    conn.close()
                except Exception:
                    pass
                raise OSError("Publisher HTTP client aborted")
            self._conn = conn
            self._active_sock = conn.sock
        return conn

    def close(self) -> None:
        with self._sock_lock:
            conn = self._conn
            self._conn = None
            self._active_sock = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def abort(self) -> None:
        """Unblock any in-flight socket I/O during bounded close()."""
        with self._sock_lock:
            self._aborted = True
            sock = self._active_sock
            conn = self._conn
            self._active_sock = None
            self._conn = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        session_id: str | None = None,
        timeout: float | None = None,
        retry_stale: bool = True,
    ) -> tuple[int, dict[str, str], dict[str, Any], bytes]:
        io_timeout = self._default_timeout if timeout is None else max(0.05, float(timeout))
        conn_timeout = min(self._connect_timeout, io_timeout)
        full_path = self._base_path + path

        req_headers: dict[str, str] = {
            "Accept": "application/json",
            "Connection": "keep-alive",
            "User-Agent": f"HyperGAN-MirrorPublisher/{MIRROR_PROTOCOL_VERSION}",
            HEADER_PROTOCOL_VERSION: str(MIRROR_PROTOCOL_VERSION),
        }
        if self._token:
            req_headers["Authorization"] = f"Bearer {self._token}"
        if session_id:
            req_headers[HEADER_SESSION] = session_id
        if headers:
            req_headers.update(headers)

        max_attempts = 2 if retry_stale else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            if self._aborted:
                raise OSError("Publisher HTTP client aborted")
            try:
                conn = self._connect(connect_timeout=conn_timeout, io_timeout=io_timeout)
                conn.request(method, full_path, body=body, headers=req_headers)
                resp = conn.getresponse()
                raw_body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                if resp_headers.get("connection", "").lower() == "close":
                    self.close()
                if resp_headers.get("content-encoding", "").lower() == "gzip" and raw_body:
                    try:
                        raw_body = gzip.decompress(raw_body)
                    except OSError:
                        pass
                payload: dict[str, Any] = {}
                if raw_body:
                    try:
                        parsed = json.loads(raw_body.decode("utf-8"))
                        if isinstance(parsed, dict):
                            payload = parsed
                    except (UnicodeDecodeError, ValueError):
                        payload = {}
                return resp.status, resp_headers, payload, raw_body
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                ConnectionResetError,
                BrokenPipeError,
            ) as exc:
                self.close()
                last_exc = exc
                if attempt + 1 < max_attempts and not self._aborted:
                    continue
                raise
            except Exception:
                self.close()
                raise
        assert last_exc is not None
        raise last_exc

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
        *,
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        status, headers, parsed, _ = self.request(
            method,
            path,
            body=encoded,
            headers={"Content-Type": "application/json"},
            session_id=session_id,
            timeout=timeout,
        )
        return status, headers, parsed


class MirrorPublisher:
    """Dual-lane background publisher pushing a local training run to a Mirror server."""

    def __init__(
        self,
        run_dir: str | Path,
        config: MirrorConfig,
        *,
        run_id: str | None = None,
        local_hostname: str | None = None,
        local_pid: int | None = None,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        telemetry_min_interval: float = 0.25,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        connect_timeout: float = 5.0,
        telemetry_timeout: float = 15.0,
        artifact_timeout: float = 30.0,
        pin_timeout: float = 300.0,
    ) -> None:
        raw_cfg = MirrorConfig(url=config) if isinstance(config, str) else config
        if not isinstance(raw_cfg, MirrorConfig):
            raise MirrorProtocolError(
                f"MirrorPublisher expects MirrorConfig or URL string, got {type(config).__name__}"
            )
        self._config: MirrorConfig = raw_cfg.validate(require_url=True, resolve_env=True)
        assert self._config.url is not None

        for label, value, allow_zero in (
            ("lease_seconds", lease_seconds, False),
            ("telemetry_min_interval", telemetry_min_interval, True),
            ("connect_timeout", connect_timeout, False),
            ("telemetry_timeout", telemetry_timeout, False),
            ("artifact_timeout", artifact_timeout, False),
            ("pin_timeout", pin_timeout, False),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or (value < 0.0 if allow_zero else value <= 0.0)
            ):
                bound = "nonnegative" if allow_zero else "positive"
                raise MirrorProtocolError(f"{label} must be a finite {bound} number, got {value!r}")

        if type(chunk_size) is not int or chunk_size < 1024:
            raise MirrorProtocolError(f"chunk_size must be an integer >= 1024, got {chunk_size!r}")

        self.run_dir: Path = Path(run_dir).resolve()
        self._run_id: str = self._resolve_run_id(run_id)
        self._enc_run_id: str = quote(self._run_id, safe="")
        self._local_hostname: str = (
            local_hostname.strip() if isinstance(local_hostname, str) and local_hostname.strip() else socket.gethostname()
        )
        self._local_pid: int = os.getpid() if local_pid is None else int(local_pid)
        self._lease_seconds: float = float(lease_seconds)
        self._explicit_lease_seconds: bool = float(lease_seconds) != float(DEFAULT_LEASE_SECONDS)
        self._negotiated_lease_seconds: float = self._lease_seconds
        self._telemetry_min_interval: float = float(telemetry_min_interval)
        self._chunk_size: int = int(chunk_size)
        self._connect_timeout: float = float(connect_timeout)
        self._telemetry_timeout: float = float(telemetry_timeout)
        self._artifact_timeout: float = float(artifact_timeout)
        self._pin_timeout: float = float(pin_timeout)

        # Resolve token eagerly (never stored in status(), logs, or mirror.json).
        self._token: str | None = resolve_mirror_token(
            token=self._config.token,
            token_file=self._config.token_file,
        )

        # Two completely independent keep-alive HTTP(S) clients: zero head-of-line blocking.
        self._lane1_client = _PublisherHTTPClient(
            self._config.url,
            token=self._token,
            ca_cert=self._config.ca_cert,
            cert_pin=self._config.cert_pin,
            connect_timeout=self._connect_timeout,
            default_timeout=self._telemetry_timeout,
        )
        self._lane2_client = _PublisherHTTPClient(
            self._config.url,
            token=self._token,
            ca_cert=self._config.ca_cert,
            cert_pin=self._config.cert_pin,
            connect_timeout=self._connect_timeout,
            default_timeout=self._artifact_timeout,
        )

        # Synchronization primitives.
        self._wake_event = threading.Event()
        self._lane2_wake = threading.Event()
        self._registered_event = threading.Event()
        self._closing = threading.Event()
        self._stop_event = threading.Event()
        self._lane1_flushed_events = threading.Event()
        self._lane1_done = threading.Event()
        self._lane2_done = threading.Event()
        self._state_lock = threading.Lock()

        # Thread handles.
        self._lane1_thread: threading.Thread | None = None
        self._lane2_thread: threading.Thread | None = None
        self._started: bool = False
        self._closed: bool = False

        # Close coordination state.
        self._close_deadline: float = 0.0
        self._finish_reserve: float = 0.0
        self._final_status: str = "complete"
        self._final_reason: str | None = None

        # Session & mirror tracking state (protected by _state_lock).
        self._session_id: str | None = None
        self._connected: bool = False
        self._heartbeat_interval: float = min(DEFAULT_HEARTBEAT_INTERVAL, max(0.5, self._lease_seconds / 3.0))
        self._events_offset: int = 0
        self._events_sha256: str = EMPTY_SHA256
        self._remote_files: dict[str, str] = {}  # relpath -> sha256 (local hash once synced or server hash on register)
        self._remote_staged_files: dict[str, str] = {}  # checkpoint member relpath -> sha256
        self._remote_checkpoints: set[str] = set()
        self._max_committed_ckpt_step: int = -1
        self._needed_artifacts: set[str] = set()
        self._seen_command_ids: set[str] = set()

        # Upload pinning state (used only when checkpoints == "all").
        self._pinned_checkpoint: str | None = None
        self._pinned_since_mono: float = 0.0
        self._expired_pins: set[str] = set()
        self._offline_pin_exhausted: bool = False

        # Per-lane stat/sha256 caches: (st_ino, st_mtime_ns, st_size, sha256) -> zero lock contention.
        self._lane1_stat_cache: dict[str, tuple[int, int, int, str]] = {}
        self._lane2_stat_cache: dict[str, tuple[int, int, int, str]] = {}

        # Observability counters (secret-free).
        self._bytes_sent: int = 0
        self._events_bytes_sent: int = 0
        self._state_files_sent: int = 0
        self._artifacts_uploaded: int = 0
        self._checkpoints_uploaded: int = 0
        self._commands_received: int = 0
        self._last_sync_at: str | None = None
        self._last_error: str | None = None
        self._last_lane1_error: str | None = None
        self._last_lane2_error: str | None = None
        self._consecutive_errors: int = 0
        self._last_warn_mono: dict[str, float] = {}

    def _resolve_run_id(self, run_id: str | None) -> str:
        if run_id is not None:
            return validate_run_id(run_id)
        manifest = _read_json_file(self.run_dir / "manifest.json")
        if manifest is not None and isinstance(manifest.get("run_id"), str):
            try:
                return validate_run_id(manifest["run_id"])
            except MirrorProtocolError:
                pass
        return validate_run_id(self.run_dir.name)

    def __enter__(self) -> MirrorPublisher:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.close(final_status="complete")
        elif exc_type in (KeyboardInterrupt, SystemExit):
            self.close(final_status="interrupted", reason=str(exc) if exc else None)
        else:
            self.close(final_status="failed", reason=f"{getattr(exc_type, '__name__', 'Error')}: {exc}"[:500])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start Lane 1 (telemetry/control) and Lane 2 (chunked artifacts) daemon threads."""
        with self._state_lock:
            if self._started or self._closed:
                return
            self._started = True
            self._lane1_done.clear()
            self._lane2_done.clear()
            self._lane1_flushed_events.clear()
            self._lane1_thread = threading.Thread(
                target=self._lane1_loop,
                name=f"hypergan-mirror-telemetry-{self._run_id[:8]}",
                daemon=True,
            )
            self._lane2_thread = threading.Thread(
                target=self._lane2_loop,
                name=f"hypergan-mirror-artifacts-{self._run_id[:8]}",
                daemon=True,
            )
            self._wake_event.set()
            self._lane2_wake.set()
            self._lane1_thread.start()
            self._lane2_thread.start()

    def notify(self) -> None:
        """Wake the publisher threads (lock-free, zero allocation, never blocks)."""
        if not self._wake_event.is_set():
            self._wake_event.set()

    def pinned_checkpoints(self) -> frozenset[str]:
        """Return currently pinned in-flight checkpoint name(s) (at most 1, only in `all` mode)."""
        if self._config.checkpoints != "all":
            return frozenset()
        now = time.monotonic()
        with self._state_lock:
            if self._pinned_checkpoint is None:
                return frozenset()
            if (now - self._pinned_since_mono) >= self._pin_timeout:
                self._expired_pins.add(self._pinned_checkpoint)
                self._pinned_checkpoint = None
                self._pinned_since_mono = 0.0
                if not self._connected:
                    self._offline_pin_exhausted = True
                return frozenset()
            return frozenset((self._pinned_checkpoint,))

    def status(self) -> dict[str, Any]:
        """Return a thread-safe, secret-free diagnostic status snapshot."""
        pinned = self.pinned_checkpoints()
        with self._state_lock:
            l1_alive = self._lane1_thread is not None and self._lane1_thread.is_alive()
            l2_alive = self._lane2_thread is not None and self._lane2_thread.is_alive()
            return {
                "running": (l1_alive or l2_alive) and not self._closed,
                "connected": self._connected,
                "url": self._config.url,
                "run_id": self._run_id,
                "session_id": self._session_id,
                "checkpoints_policy": self._config.checkpoints,
                "events_offset": self._events_offset,
                "bytes_sent": self._bytes_sent,
                "events_bytes_sent": self._events_bytes_sent,
                "state_files_sent": self._state_files_sent,
                "artifacts_uploaded": self._artifacts_uploaded,
                "checkpoints_uploaded": self._checkpoints_uploaded,
                "commands_received": self._commands_received,
                "pinned_checkpoints": sorted(pinned),
                "last_sync_at": self._last_sync_at,
                "last_error": self._last_error,
                "consecutive_errors": self._consecutive_errors,
                "closed": self._closed,
            }

    def close(
        self,
        *,
        final_status: str = "complete",
        reason: str | None = None,
        drain_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Perform a bounded best-effort final flush + `/finish` and stop daemon threads."""
        eff_timeout = self._config.drain_timeout if drain_timeout is None else float(drain_timeout)
        if not math.isfinite(eff_timeout) or eff_timeout < 0.0:
            eff_timeout = 0.0

        already_done = False
        with self._state_lock:
            if self._closed:
                already_done = True
            elif not self._started:
                self._closed = True
                self._connected = False
                self._pinned_checkpoint = None
                self._pinned_since_mono = 0.0
                already_done = True
            else:
                self._final_status = str(final_status)
                self._final_reason = str(reason) if reason is not None else None
                now = time.monotonic()
                self._close_deadline = now + eff_timeout
                self._finish_reserve = min(3.0, eff_timeout * 0.25)
                l1 = self._lane1_thread
                l2 = self._lane2_thread
        if already_done:
            return self.status()

        self._closing.set()
        if eff_timeout <= 0.0:
            self._stop_event.set()
            self._lane1_client.abort()
            self._lane2_client.abort()
        self._wake_event.set()
        self._lane2_wake.set()

        if l1 is not None and l1.is_alive():
            remaining = max(0.0, self._close_deadline - time.monotonic())
            l1.join(timeout=remaining)
        if l2 is not None and l2.is_alive():
            remaining = max(0.0, self._close_deadline - time.monotonic())
            l2.join(timeout=remaining)

        # If either daemon thread is still blocked on a dead/stalled socket after drain_timeout,
        # abort sockets so they unwind cleanly without ever hanging caller shutdown.
        still_alive = (l1 is not None and l1.is_alive()) or (l2 is not None and l2.is_alive())
        if still_alive:
            self._stop_event.set()
            self._wake_event.set()
            self._lane2_wake.set()
            self._lane1_client.abort()
            self._lane2_client.abort()
            if l1 is not None and l1.is_alive():
                l1.join(timeout=0.15)
            if l2 is not None and l2.is_alive():
                l2.join(timeout=0.15)
        else:
            self._stop_event.set()

        self._lane1_client.close()
        self._lane2_client.close()

        with self._state_lock:
            self._closed = True
            self._connected = False
            self._pinned_checkpoint = None
            self._pinned_since_mono = 0.0

        return self.status()

    # ------------------------------------------------------------------
    # Shared helpers (logging, backoff, session, commands)
    # ------------------------------------------------------------------

    def _rate_limited_warn(self, lane: str, exc: Exception) -> None:
        now = time.monotonic()
        msg = f"{type(exc).__name__}: {exc}"
        # Never risk leaking bearer token in error messages.
        if self._token and self._token in msg:
            msg = msg.replace(self._token, "<redacted>")
        with self._state_lock:
            last = self._last_warn_mono.get(lane, -_WARNING_INTERVAL_SECONDS)
            should_log = (now - last) >= _WARNING_INTERVAL_SECONDS
            if should_log:
                self._last_warn_mono[lane] = now
            self._last_error = msg
            if lane == "lane1":
                self._last_lane1_error = msg
            else:
                self._last_lane2_error = msg
        if should_log:
            logger.warning("HyperGAN Mirror publisher (%s, run=%s) error: %s", lane, self._run_id, msg)

    def _effective_timeout(self, default_timeout: float, *, reserve: float = 0.0) -> float:
        if not self._closing.is_set():
            return default_timeout
        remaining = (self._close_deadline - reserve) - time.monotonic()
        return max(0.1, min(default_timeout, remaining))

    def _deadline_exceeded(self, *, reserve: float = 0.0) -> bool:
        if self._stop_event.is_set():
            return True
        if not self._closing.is_set():
            return False
        return time.monotonic() >= (self._close_deadline - reserve)

    def _invalidate_session(self, expected_session: str | None = None) -> None:
        with self._state_lock:
            if expected_session is not None and self._session_id != expected_session:
                return
            self._session_id = None
            self._connected = False
            self._registered_event.clear()
        self._wake_event.set()

    def _current_session_id(self) -> str | None:
        with self._state_lock:
            return self._session_id

    def _process_commands(self, commands: Any) -> None:
        if not isinstance(commands, list) or not commands:
            return
        submitted_any = False
        for cmd in commands:
            if not isinstance(cmd, dict):
                continue
            req_id = cmd.get("request_id")
            action = cmd.get("action")
            cmd_run_id = cmd.get("run_id")
            cmd_attempt_id = cmd.get("attempt_id")
            if (
                not isinstance(req_id, str)
                or not req_id
                or action not in _VALID_CONTROL_ACTIONS
                or not isinstance(cmd_run_id, str)
                or not cmd_run_id
                or not isinstance(cmd_attempt_id, str)
                or not cmd_attempt_id
            ):
                continue

            with self._state_lock:
                if req_id in self._seen_command_ids:
                    continue

            receipt_file = self.run_dir / "checkpoint_requests" / "receipts" / f"request-{req_id}.json"
            if receipt_file.is_file():
                with self._state_lock:
                    self._seen_command_ids.add(req_id)
                self._wake_event.set()
                continue

            pending_file = self.run_dir / "checkpoint_requests" / "pending" / f"request-{req_id}.json"
            if pending_file.is_file():
                with self._state_lock:
                    self._seen_command_ids.add(req_id)
                continue

            try:
                run_requests.submit_request(
                    self.run_dir,
                    action=action,
                    run_id=cmd_run_id,
                    attempt_id=cmd_attempt_id,
                    request_id=req_id,
                )
            except RuntimeError:
                # Queue lock temporarily busy; leave unseen so next poll retries.
                continue
            except ValueError as exc:
                # Conflicting or invalid command: mark seen so we don't spin forever.
                with self._state_lock:
                    self._seen_command_ids.add(req_id)
                self._rate_limited_warn("lane1", exc)
                continue
            except OSError as exc:
                self._rate_limited_warn("lane1", exc)
                continue

            with self._state_lock:
                self._seen_command_ids.add(req_id)
                self._commands_received += 1
            submitted_any = True

        if submitted_any:
            self._wake_event.set()

    # ------------------------------------------------------------------
    # Lane 1: Telemetry & Control
    # ------------------------------------------------------------------

    def _lane1_loop(self) -> None:
        last_telemetry_mono = 0.0
        last_rpc_mono = 0.0
        err_count = 0
        try:
            while not self._stop_event.is_set():
                if self._closing.is_set():
                    self._lane1_drain_and_finish()
                    return

                try:
                    session_id = self._current_session_id()
                    if session_id is None:
                        session_id = self._register()
                        now_mono = time.monotonic()
                        last_rpc_mono = now_mono
                        last_telemetry_mono = 0.0  # push immediately after register
                        err_count = 0

                    now_mono = time.monotonic()
                    woken = self._wake_event.is_set()
                    since_telemetry = now_mono - last_telemetry_mono
                    if woken and since_telemetry < self._telemetry_min_interval:
                        # Burst throttling: coalesce rapid step writes within telemetry_min_interval.
                        wait_s = self._telemetry_min_interval - since_telemetry
                        if self._closing.wait(wait_s):
                            continue

                    self._wake_event.clear()
                    did_sync = self._lane1_sync_once(session_id)
                    now_mono = time.monotonic()
                    if did_sync:
                        last_telemetry_mono = now_mono
                        last_rpc_mono = now_mono
                        err_count = 0
                    else:
                        with self._state_lock:
                            hb_interval = self._heartbeat_interval
                        if (now_mono - last_rpc_mono) >= hb_interval:
                            self._send_heartbeat(session_id)
                            last_rpc_mono = time.monotonic()
                            err_count = 0

                    # Compute next wakeup timeout (idle poll or next heartbeat).
                    with self._state_lock:
                        hb_interval = self._heartbeat_interval
                    until_hb = max(0.02, hb_interval - (time.monotonic() - last_rpc_mono))
                    sleep_for = min(_IDLE_POLL_SECONDS, until_hb)
                    self._wake_event.wait(timeout=sleep_for)
                except _SessionExpiredError as exc:
                    self._invalidate_session()
                    self._lane1_client.close()
                    self._rate_limited_warn("lane1", exc)
                    # Immediate reconnect without long backoff on clean session expiry.
                    if self._closing.wait(0.05):
                        continue
                except Exception as exc:
                    err_count += 1
                    with self._state_lock:
                        self._connected = False
                        self._consecutive_errors = err_count
                    self._lane1_client.close()
                    self._rate_limited_warn("lane1", exc)
                    if self._closing.is_set() or self._stop_event.is_set():
                        continue
                    base_delay = min(_BACKOFF_MAX_SECONDS, _BACKOFF_INITIAL_SECONDS * (2 ** min(err_count - 1, 8)))
                    jittered = base_delay * random.uniform(0.75, 1.25)
                    # Sleep on _closing (NOT _wake_event) so rapid training notifications never spin on a dead server!
                    self._closing.wait(timeout=jittered)
        finally:
            self._lane1_flushed_events.set()
            self._lane1_done.set()
            self._lane2_wake.set()
            self._lane1_client.close()

    def _lane1_drain_and_finish(self) -> None:
        """Bounded final flush + wait for Lane 2 + `/finish` on close()."""
        try:
            if self._deadline_exceeded():
                return
            # Clear stat cache so any rapid end-of-run writes (even within the same mtime tick)
            # are freshly scanned and enqueued before Lane 2 drains and /finish is sent.
            self._lane1_stat_cache.clear()
            session_id = self._current_session_id()
            if session_id is None:
                try:
                    session_id = self._register(timeout=self._effective_timeout(self._telemetry_timeout))
                except Exception as exc:
                    self._rate_limited_warn("lane1", exc)
                    return

            # Phase 1: Flush catalogs, remaining events.jsonl, and current state snapshots
            # (also enqueuing newly written preview PNGs & artifacts referenced by index.json)
            # BEFORE Lane 2 commits final checkpoints (so validate_event_boundary passes).
            try:
                self._lane1_sync_once(session_id, closing=True)
            except _SessionExpiredError:
                self._invalidate_session(session_id)
                if not self._deadline_exceeded():
                    try:
                        session_id = self._register(timeout=self._effective_timeout(self._telemetry_timeout))
                        self._lane1_sync_once(session_id, closing=True)
                    except Exception as exc:
                        self._rate_limited_warn("lane1", exc)
                        return
            except Exception as exc:
                self._rate_limited_warn("lane1", exc)
                return

            self._lane1_flushed_events.set()
            self._lane2_wake.set()

            # Phase 2: Wait for Lane 2 to finish uploading pending previews/artifacts/bundles/checkpoints
            # while reserving time for final index/state sync + /finish, keeping the session alive.
            last_hb_mono = time.monotonic()
            while not self._lane2_done.is_set():
                l2_remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                if l2_remaining <= 0.0 or self._stop_event.is_set():
                    break
                cur_sid = self._current_session_id()
                if cur_sid is None:
                    try:
                        session_id = self._register(
                            timeout=self._effective_timeout(self._telemetry_timeout, reserve=self._finish_reserve)
                        )
                        last_hb_mono = time.monotonic()
                        self._lane2_wake.set()
                    except Exception as exc:
                        self._rate_limited_warn("lane1", exc)
                        self._lane2_done.wait(timeout=min(0.2, l2_remaining))
                        continue
                else:
                    session_id = cur_sid
                    with self._state_lock:
                        hb_interval = self._heartbeat_interval
                    now_mono = time.monotonic()
                    if (now_mono - last_hb_mono) >= hb_interval:
                        try:
                            self._send_heartbeat(session_id)
                            last_hb_mono = time.monotonic()
                        except _SessionExpiredError:
                            self._invalidate_session(session_id)
                            continue
                        except Exception as exc:
                            self._rate_limited_warn("lane1", exc)
                            last_hb_mono = time.monotonic()
                self._lane2_done.wait(timeout=min(0.25, l2_remaining))

            # Phase 3: Final fresh state/events sync (e.g. previews/index.json and
            # artifacts/index.json unblocked once Lane 2 finishes uploading PNGs/artifacts).
            phase4_reserve = min(1.0, self._finish_reserve * 0.35)
            if not self._deadline_exceeded(reserve=phase4_reserve):
                self._lane1_stat_cache.clear()
                try:
                    cur_sid = self._current_session_id()
                    if cur_sid is None:
                        session_id = self._register(
                            timeout=self._effective_timeout(self._telemetry_timeout, reserve=phase4_reserve)
                        )
                    else:
                        session_id = cur_sid
                    self._lane1_sync_once(session_id, closing=True, reserve=phase4_reserve)
                except _SessionExpiredError:
                    self._invalidate_session(session_id)
                    if not self._deadline_exceeded(reserve=phase4_reserve):
                        try:
                            session_id = self._register(
                                timeout=self._effective_timeout(self._telemetry_timeout, reserve=phase4_reserve)
                            )
                            self._lane1_sync_once(session_id, closing=True, reserve=phase4_reserve)
                        except Exception as exc:
                            self._rate_limited_warn("lane1", exc)
                except Exception as exc:
                    self._rate_limited_warn("lane1", exc)

            # Phase 4: Send /finish so Mirror releases .run.lock and marks run finished.
            if not self._deadline_exceeded():
                try:
                    cur_sid = self._current_session_id()
                    if cur_sid is None:
                        session_id = self._register(timeout=self._effective_timeout(self._telemetry_timeout))
                    else:
                        session_id = cur_sid
                    self._send_finish(session_id)
                except _SessionExpiredError:
                    self._invalidate_session(session_id)
                    if not self._deadline_exceeded():
                        try:
                            session_id = self._register(timeout=self._effective_timeout(self._telemetry_timeout))
                            self._send_finish(session_id)
                        except Exception as exc:
                            self._rate_limited_warn("lane1", exc)
                except Exception as exc:
                    self._rate_limited_warn("lane1", exc)
        finally:
            self._lane1_flushed_events.set()

    def _register(self, *, timeout: float | None = None) -> str:
        eff_timeout = self._telemetry_timeout if timeout is None else timeout
        req = build_register_request(
            self._run_id,
            remote_host=self._local_hostname,
            remote_pid=self._local_pid,
            remote_run_dir=str(self.run_dir),
            checkpoints_policy=self._config.checkpoints,
        )
        if self._explicit_lease_seconds:
            req["lease_seconds"] = self._lease_seconds

        status, _, payload = self._lane1_client.request_json(
            "POST",
            f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/register",
            req,
            timeout=eff_timeout,
        )
        if status != 200:
            raise _TransportError(
                payload.get("error") or f"Mirror register returned HTTP {status}",
                status_code=status,
                code=payload.get("code"),
                payload=payload,
            )
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise _TransportError("Mirror register response missing session_id")

        remote_offset = int(payload.get("events_offset") or 0)
        remote_sha = str(payload.get("events_sha256") or EMPTY_SHA256).lower()
        reconciled_offset, reconciled_sha = self._reconcile_events_cursor(remote_offset, remote_sha)

        raw_known = payload.get("known_files")
        known_hashes: dict[str, str] = {}
        if isinstance(raw_known, dict):
            for rel, meta in raw_known.items():
                if isinstance(rel, str) and isinstance(meta, dict) and isinstance(meta.get("sha256"), str):
                    known_hashes[rel] = meta["sha256"].lower()

        raw_ckpts = payload.get("committed_checkpoints")
        committed_ckpts = {c for c in raw_ckpts if isinstance(c, str)} if isinstance(raw_ckpts, list) else set()

        server_lease_raw = payload.get("lease_seconds")
        server_lease = (
            float(server_lease_raw)
            if isinstance(server_lease_raw, (int, float))
            and not isinstance(server_lease_raw, bool)
            and math.isfinite(server_lease_raw)
            and server_lease_raw > 0.0
            else self._lease_seconds
        )
        hb_raw = payload.get("heartbeat_interval_seconds")
        hb_interval = (
            float(hb_raw)
            if isinstance(hb_raw, (int, float))
            and not isinstance(hb_raw, bool)
            and math.isfinite(hb_raw)
            and hb_raw > 0.0
            else min(DEFAULT_HEARTBEAT_INTERVAL, max(0.05, server_lease / 3.0))
        )
        hb_interval = min(hb_interval, max(0.05, server_lease * 0.5))

        with self._state_lock:
            self._session_id = session_id
            self._connected = True
            self._offline_pin_exhausted = False
            self._consecutive_errors = 0
            self._last_error = None
            self._events_offset = reconciled_offset
            self._events_sha256 = reconciled_sha
            self._remote_files = known_hashes
            self._remote_staged_files = {}
            self._remote_checkpoints = committed_ckpts
            self._negotiated_lease_seconds = server_lease
            self._heartbeat_interval = hb_interval
            self._last_sync_at = _utc_now_iso()
            self._registered_event.set()

        self._process_commands(payload.get("commands"))
        self._lane2_wake.set()
        return session_id

    def _reconcile_events_cursor(self, remote_offset: int, remote_sha: str) -> tuple[int, str]:
        if remote_offset <= 0:
            return 0, EMPTY_SHA256
        events_path = self.run_dir / "events.jsonl"
        try:
            if events_path.is_symlink() or not events_path.is_file():
                return 0, EMPTY_SHA256
            local_size = events_path.stat().st_size
            if local_size >= remote_offset:
                n_read, prefix_sha = _sha256_prefix(events_path, remote_offset)
                if n_read == remote_offset and (not _HEX64_RE.fullmatch(remote_sha) or prefix_sha == remote_sha):
                    return remote_offset, prefix_sha
                logger.warning(
                    "Local events.jsonl prefix mismatch at offset %d (run=%s); reconciling from offset %d",
                    remote_offset,
                    self._run_id,
                    remote_offset,
                )
                return remote_offset, remote_sha
            # Local file shorter than remote offset (unusual): start at local_size so server 409 reconciles.
            _, local_sha = _sha256_prefix(events_path, local_size)
            return local_size, local_sha
        except OSError:
            return 0, EMPTY_SHA256

    def _send_heartbeat(self, session_id: str) -> None:
        timeout = self._effective_timeout(self._telemetry_timeout)
        body: dict[str, Any] = {"protocol_version": MIRROR_PROTOCOL_VERSION}
        if self._explicit_lease_seconds:
            body["lease_seconds"] = self._lease_seconds
        status, _, payload = self._lane1_client.request_json(
            "POST",
            f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/heartbeat",
            body,
            session_id=session_id,
            timeout=timeout,
        )
        if status == 409 and payload.get("code") == "session_mismatch":
            raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
        if status != 200:
            raise _TransportError(
                payload.get("error") or f"Mirror heartbeat returned HTTP {status}",
                status_code=status,
                code=payload.get("code"),
                payload=payload,
            )
        with self._state_lock:
            self._connected = True
            self._consecutive_errors = 0
            self._last_sync_at = _utc_now_iso()
        self._process_commands(payload.get("commands"))

    def _send_finish(self, session_id: str) -> None:
        timeout = self._effective_timeout(self._telemetry_timeout)
        req = build_finish_request(status=self._final_status, reason=self._final_reason)
        status, _, payload = self._lane1_client.request_json(
            "POST",
            f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/finish",
            req,
            session_id=session_id,
            timeout=timeout,
        )
        if status == 409 and payload.get("code") == "session_mismatch":
            raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
        if status == 200:
            with self._state_lock:
                self._last_sync_at = _utc_now_iso()

    def _lane1_sync_once(self, session_id: str, *, closing: bool = False, reserve: float = 0.0) -> bool:
        """Run one ordered telemetry sync cycle: catalogs -> events -> evals -> state -> preview index."""
        did_any = False
        has_binary_work = False

        # 1. Always upload any new metric catalogs BEFORE events.jsonl, manifest.json, or eval files.
        catalog_files = self._collect_catalog_files()
        if catalog_files:
            if self._push_state_batch(session_id, catalog_files, reserve=reserve):
                did_any = True

        # 2. Stream raw \n-aligned events.jsonl slices (draining multi-batch backlog cleanly).
        if self._stream_events(session_id, closing=closing, reserve=reserve):
            did_any = True

        if self._deadline_exceeded(reserve=reserve):
            return did_any

        # 3. Scan & push evaluation state files (events.jsonl + receipt.json + progress.json before stream.json).
        eval_files = self._collect_eval_state_files()
        if eval_files:
            if self._push_state_batch(session_id, eval_files, reserve=reserve):
                did_any = True

        if self._deadline_exceeded(reserve=reserve):
            return did_any

        # 4. Scan & push coalesced core mutable metadata + launch + attempt manifests + control receipts.
        core_files = self._collect_core_state_files()
        if core_files:
            if self._push_state_batch(session_id, core_files, reserve=reserve):
                did_any = True

        if self._deadline_exceeded(reserve=reserve):
            return did_any

        # 5. Push previews/index.json (and artifacts/index.json) only after referenced artifacts are on Mirror.
        index_pushed, needs_lane2 = self._sync_preview_index(session_id, reserve=reserve)
        if index_pushed:
            did_any = True
        if needs_lane2:
            has_binary_work = True

        # 6. Check if local binary artifacts (previews, EMA bundle, checkpoints) exist and nudge Lane 2.
        if has_binary_work or self._has_unsynced_binary_hint():
            self._lane2_wake.set()

        return did_any

    def _lane1_file_sha256(self, relpath: str, full_path: Path, st: os.stat_result) -> str | None:
        """Return SHA-256 of a local file using Lane 1's stat cache keyed by (ino, mtime_ns, size)."""
        cached = self._lane1_stat_cache.get(relpath)
        if cached is not None and cached[0] == st.st_ino and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
            return cached[3]
        try:
            digest = _sha256_file(full_path)
        except OSError:
            return None
        self._lane1_stat_cache[relpath] = (st.st_ino, st.st_mtime_ns, st.st_size, digest)
        return digest

    def _read_changed_state_file(self, relpath: str, full_path: Path, *, max_bytes: int = MAX_STATE_FILE_BYTES) -> tuple[str, bytes, str] | None:
        """Return ``(relpath, raw_bytes, sha256)`` iff file changed vs remote, using stat cache."""
        try:
            st = full_path.lstat()
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size > max_bytes:
            return None

        cached = self._lane1_stat_cache.get(relpath)
        if cached is not None and cached[0] == st.st_ino and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
            cached_sha = cached[3]
            with self._state_lock:
                if self._remote_files.get(relpath) == cached_sha:
                    return None

        try:
            raw = full_path.read_bytes()
        except OSError:
            return None
        if len(raw) > max_bytes:
            return None
        digest = hashlib.sha256(raw).hexdigest()
        self._lane1_stat_cache[relpath] = (st.st_ino, st.st_mtime_ns, len(raw), digest)

        with self._state_lock:
            if self._remote_files.get(relpath) == digest:
                return None
        return relpath, raw, digest

    def _collect_catalog_files(self) -> list[tuple[str, bytes, str]]:
        metrics_dir = self.run_dir / "metrics"
        if not metrics_dir.is_dir() or metrics_dir.is_symlink():
            return []
        items: list[tuple[str, bytes, str]] = []
        try:
            entries = sorted(metrics_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return []
        for entry in entries:
            name = entry.name
            if not name.startswith("catalog-") or not name.endswith(".json"):
                continue
            rel = f"metrics/{name}"
            try:
                validate_relative_path(rel)
            except MirrorProtocolError:
                continue
            changed = self._read_changed_state_file(rel, entry)
            if changed is not None:
                items.append(changed)
        return items

    def _collect_eval_state_files(self) -> list[tuple[str, bytes, str]]:
        evals_root = self.run_dir / "metrics" / "evaluations"
        if not evals_root.is_dir() or evals_root.is_symlink():
            return []
        items: list[tuple[str, bytes, str]] = []
        try:
            eval_dirs = sorted(evals_root.iterdir(), key=lambda p: p.name)
        except OSError:
            return []

        with self._state_lock:
            remote_snapshot = set(self._remote_files.keys())

        for eval_dir in eval_dirs:
            if eval_dir.name.startswith(".") or eval_dir.is_symlink() or not eval_dir.is_dir():
                continue
            eval_id = eval_dir.name
            batch_has: set[str] = set()
            for fname in _EVAL_SUPPORT_FILES:
                fpath = eval_dir / fname
                rel = f"metrics/evaluations/{eval_id}/{fname}"
                try:
                    validate_relative_path(rel)
                except MirrorProtocolError:
                    continue
                changed = self._read_changed_state_file(rel, fpath)
                if changed is not None:
                    items.append(changed)
                    batch_has.add(fname)

            stream_path = eval_dir / "stream.json"
            stream_rel = f"metrics/evaluations/{eval_id}/stream.json"
            try:
                validate_relative_path(stream_rel)
            except MirrorProtocolError:
                continue
            events_ready = (
                "events.jsonl" in batch_has
                or f"metrics/evaluations/{eval_id}/events.jsonl" in remote_snapshot
            )
            receipt_ready = (
                "receipt.json" in batch_has
                or f"metrics/evaluations/{eval_id}/receipt.json" in remote_snapshot
            )
            if events_ready and receipt_ready:
                changed = self._read_changed_state_file(stream_rel, stream_path)
                if changed is not None:
                    items.append(changed)
        return items

    def _collect_core_state_files(self) -> list[tuple[str, bytes, str]]:
        items: list[tuple[str, bytes, str]] = []

        # 1. Root small state files
        for fname in _ROOT_STATE_FILES:
            fpath = self.run_dir / fname
            limit = _MAX_TRAIN_LOG_STATE_BYTES if fname == "train.log" else MAX_STATE_FILE_BYTES
            changed = self._read_changed_state_file(fname, fpath, max_bytes=limit)
            if changed is not None:
                items.append(changed)

        # 2. launch/*.json
        launch_dir = self.run_dir / "launch"
        if launch_dir.is_dir() and not launch_dir.is_symlink():
            try:
                for entry in sorted(launch_dir.iterdir(), key=lambda p: p.name):
                    if entry.name.startswith(".") or not entry.name.endswith(".json"):
                        continue
                    rel = f"launch/{entry.name}"
                    try:
                        validate_relative_path(rel)
                    except MirrorProtocolError:
                        continue
                    changed = self._read_changed_state_file(rel, entry)
                    if changed is not None:
                        items.append(changed)
            except OSError:
                pass

        # 3. attempts/*/manifest.json
        attempts_dir = self.run_dir / "attempts"
        if attempts_dir.is_dir() and not attempts_dir.is_symlink():
            try:
                for att in sorted(attempts_dir.iterdir(), key=lambda p: p.name):
                    if att.name.startswith(".") or att.is_symlink() or not att.is_dir():
                        continue
                    rel = f"attempts/{att.name}/manifest.json"
                    try:
                        validate_relative_path(rel)
                    except MirrorProtocolError:
                        continue
                    changed = self._read_changed_state_file(rel, att / "manifest.json")
                    if changed is not None:
                        items.append(changed)
            except OSError:
                pass

        # 4. checkpoint_requests/receipts/request-*.json
        receipts_dir = self.run_dir / "checkpoint_requests" / "receipts"
        if receipts_dir.is_dir() and not receipts_dir.is_symlink():
            try:
                for entry in sorted(receipts_dir.iterdir(), key=lambda p: p.name):
                    if entry.name.startswith(".") or not entry.name.endswith(".json"):
                        continue
                    rel = f"checkpoint_requests/receipts/{entry.name}"
                    try:
                        validate_relative_path(rel)
                    except MirrorProtocolError:
                        continue
                    changed = self._read_changed_state_file(rel, entry)
                    if changed is not None:
                        items.append(changed)
            except OSError:
                pass

        return items

    def _sync_preview_index(self, session_id: str, *, reserve: float = 0.0) -> tuple[bool, bool]:
        """Sync ``previews/index.json`` and ``artifacts/index.json`` after referenced files exist on Mirror."""
        pushed = False
        needs_lane2 = False

        idx_path = self.run_dir / "previews" / "index.json"
        changed = self._read_changed_state_file("previews/index.json", idx_path)
        if changed is not None:
            rel, raw, digest = changed
            refs = _extract_preview_references(raw, self.run_dir)
            missing_local: list[str] = []
            with self._state_lock:
                remote_snapshot = dict(self._remote_files)
            for ref in refs:
                fpath = self.run_dir / PurePosixPath(ref)
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                remote_sha = remote_snapshot.get(ref)
                if remote_sha is None:
                    missing_local.append(ref)
                elif st.st_size <= MAX_STATE_FILE_BYTES:
                    local_sha = self._lane1_file_sha256(ref, fpath, st)
                    if local_sha is not None and local_sha != remote_sha:
                        missing_local.append(ref)
            if missing_local:
                with self._state_lock:
                    self._needed_artifacts.update(missing_local)
                needs_lane2 = True
            else:
                ok, missing_from_server = self._push_state_batch_handling_missing(
                    session_id,
                    [(rel, raw, digest)],
                    reserve=reserve,
                )
                if ok:
                    pushed = True
                elif missing_from_server:
                    with self._state_lock:
                        for ref in missing_from_server:
                            try:
                                canonical = validate_relative_path(ref)
                            except MirrorProtocolError:
                                continue
                            self._remote_files.pop(canonical, None)
                            if (self.run_dir / PurePosixPath(canonical)).is_file():
                                self._needed_artifacts.add(canonical)
                    needs_lane2 = True

        art_idx_path = self.run_dir / "artifacts" / "index.json"
        art_changed = self._read_changed_state_file("artifacts/index.json", art_idx_path)
        if art_changed is not None:
            art_rel, art_raw, art_digest = art_changed
            art_refs = _extract_artifact_references(art_raw, self.run_dir)
            art_missing: list[str] = []
            with self._state_lock:
                remote_snapshot = dict(self._remote_files)
            for ref in art_refs:
                fpath = self.run_dir / PurePosixPath(ref)
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    continue
                remote_sha = remote_snapshot.get(ref)
                if remote_sha is None:
                    art_missing.append(ref)
                elif st.st_size <= MAX_STATE_FILE_BYTES:
                    local_sha = self._lane1_file_sha256(ref, fpath, st)
                    if local_sha is not None and local_sha != remote_sha:
                        art_missing.append(ref)
            if art_missing:
                with self._state_lock:
                    self._needed_artifacts.update(art_missing)
                needs_lane2 = True
            else:
                ok, missing_from_server = self._push_state_batch_handling_missing(
                    session_id,
                    [(art_rel, art_raw, art_digest)],
                    reserve=reserve,
                )
                if ok:
                    pushed = True
                elif missing_from_server:
                    with self._state_lock:
                        for ref in missing_from_server:
                            try:
                                canonical = validate_relative_path(ref)
                            except MirrorProtocolError:
                                continue
                            self._remote_files.pop(canonical, None)
                            if (self.run_dir / PurePosixPath(canonical)).is_file():
                                self._needed_artifacts.add(canonical)
                    needs_lane2 = True

        return pushed, needs_lane2

    def _push_state_batch(self, session_id: str, items: list[tuple[str, bytes, str]], *, reserve: float = 0.0) -> bool:
        """Push a list of state files via ``PUT /state``, handling missing catalog prerequisites."""
        ok, missing = self._push_state_batch_handling_missing(session_id, items, reserve=reserve)
        if ok:
            return True
        if missing:
            # If server reported missing catalogs (e.g. written concurrently), upload them and retry once.
            missing_cats: list[tuple[str, bytes, str]] = []
            for rel in missing:
                if rel.startswith("metrics/catalog-"):
                    fpath = self.run_dir / PurePosixPath(rel)
                    changed = self._read_changed_state_file(rel, fpath)
                    if changed is not None:
                        missing_cats.append(changed)
            if missing_cats:
                cat_ok, _ = self._push_state_batch_handling_missing(session_id, missing_cats, reserve=reserve)
                if cat_ok:
                    retry_ok, _ = self._push_state_batch_handling_missing(session_id, items, reserve=reserve)
                    return retry_ok
        return False

    def _push_state_batch_handling_missing(
        self,
        session_id: str,
        items: list[tuple[str, bytes, str]],
        *,
        reserve: float = 0.0,
    ) -> tuple[bool, list[str]]:
        if not items:
            return False, []
        # Split into bounded HTTP requests so no single JSON body grows huge.
        batch_cap = 2 * 1024 * 1024
        cursor = 0
        any_pushed = False
        while cursor < len(items):
            if self._deadline_exceeded(reserve=reserve):
                return any_pushed, []
            chunk: list[tuple[str, bytes, str]] = []
            chunk_bytes = 0
            while cursor < len(items):
                rel, raw, digest = items[cursor]
                if chunk and chunk_bytes + len(raw) > batch_cap:
                    break
                chunk.append((rel, raw, digest))
                chunk_bytes += len(raw)
                cursor += 1

            entries = [
                {
                    "path": rel,
                    "content_b64": base64.b64encode(raw).decode("ascii"),
                    "sha256": digest,
                }
                for rel, raw, digest in chunk
            ]
            req_body = build_state_request(entries)
            timeout = self._effective_timeout(self._telemetry_timeout, reserve=reserve)
            status, _, payload = self._lane1_client.request_json(
                "PUT",
                f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/state",
                req_body,
                session_id=session_id,
                timeout=timeout,
            )
            if status == 409:
                code = payload.get("code")
                if code == "session_mismatch":
                    raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
                if code == "missing_artifacts":
                    missing = payload.get("missing_artifacts")
                    return any_pushed, [str(m) for m in missing] if isinstance(missing, list) else []
            if status != 200:
                raise _TransportError(
                    payload.get("error") or f"Mirror state upload returned HTTP {status}",
                    status_code=status,
                    code=payload.get("code"),
                    payload=payload,
                )

            with self._state_lock:
                for rel, raw, digest in chunk:
                    self._remote_files[rel] = digest
                self._bytes_sent += chunk_bytes
                self._state_files_sent += len(chunk)
                self._connected = True
                self._consecutive_errors = 0
                self._last_sync_at = _utc_now_iso()
            self._process_commands(payload.get("commands"))
            any_pushed = True

        return any_pushed, []

    def _read_events_batch(self, offset: int) -> bytes:
        events_path = self.run_dir / "events.jsonl"
        try:
            if events_path.is_symlink() or not events_path.is_file():
                return b""
            size = events_path.stat().st_size
            if size <= offset:
                return b""
            with events_path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.read(MAX_EVENT_BATCH_BYTES)
                if not raw:
                    return b""
                last_nl = raw.rfind(b"\n")
                if last_nl >= 0:
                    return raw[: last_nl + 1]
                # Oversized single event row (> MAX_EVENT_BATCH_BYTES, <= MAX_EVENT_REQUEST_BYTES).
                extra_budget = max(0, MAX_EVENT_REQUEST_BYTES - len(raw))
                rest = handle.readline(extra_budget + 1) if extra_budget > 0 else b""
                combined = raw + rest
                if combined.endswith(b"\n") and len(combined) <= MAX_EVENT_REQUEST_BYTES:
                    return combined
                # Incomplete line currently being appended: wait for newline.
                return b""
        except OSError:
            return b""

    def _stream_events(self, session_id: str, *, closing: bool = False, reserve: float = 0.0) -> bool:
        sent_any = False
        # Drain up to 64 batches per cycle (16 MiB catchup) so reconnect backlog clears fast.
        max_batches = 64 if not closing else 128
        for _ in range(max_batches):
            if self._deadline_exceeded(reserve=reserve):
                break
            with self._state_lock:
                offset = self._events_offset
            raw_slice = self._read_events_batch(offset)
            if not raw_slice:
                break

            raw_sha = hashlib.sha256(raw_slice).hexdigest()
            compressed = gzip.compress(raw_slice, compresslevel=1)
            timeout = self._effective_timeout(self._telemetry_timeout, reserve=reserve)
            status, _, payload, _ = self._lane1_client.request(
                "POST",
                f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/events",
                body=compressed,
                headers={
                    "Content-Type": "application/x-ndjson",
                    "Content-Encoding": "gzip",
                    HEADER_OFFSET: str(offset),
                    HEADER_SHA256: raw_sha,
                },
                session_id=session_id,
                timeout=timeout,
            )

            if status == 200:
                accepted = int(payload.get("accepted_offset", offset + len(raw_slice)))
                new_sha = str(payload.get("events_sha256") or "")
                with self._state_lock:
                    self._events_offset = max(self._events_offset, accepted)
                    if new_sha:
                        self._events_sha256 = new_sha
                    self._bytes_sent += len(compressed)
                    self._events_bytes_sent += len(raw_slice)
                    self._connected = True
                    self._consecutive_errors = 0
                    self._last_sync_at = _utc_now_iso()
                self._process_commands(payload.get("commands"))
                sent_any = True
                if len(raw_slice) < MAX_EVENT_BATCH_BYTES:
                    # Caught up to current EOF.
                    break
                continue

            if status == 409:
                code = payload.get("code")
                if code == "session_mismatch":
                    raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
                if code == "offset_mismatch":
                    expected = payload.get("expected_offset")
                    expected_sha = str(payload.get("events_sha256") or EMPTY_SHA256)
                    if type(expected) is int and expected >= 0:
                        reconciled_off, reconciled_sha = self._reconcile_events_cursor(expected, expected_sha)
                        with self._state_lock:
                            self._events_offset = reconciled_off
                            self._events_sha256 = reconciled_sha
                        continue
                if code == "missing_artifacts":
                    # Upload missing catalog(s) and retry immediately.
                    catalog_files = self._collect_catalog_files()
                    if catalog_files and self._push_state_batch(session_id, catalog_files):
                        continue
                    missing = payload.get("missing_artifacts")
                    if isinstance(missing, list):
                        extra_cats: list[tuple[str, bytes, str]] = []
                        for rel in missing:
                            if isinstance(rel, str) and rel.startswith("metrics/catalog-"):
                                fpath = self.run_dir / PurePosixPath(rel)
                                changed = self._read_changed_state_file(rel, fpath)
                                if changed is not None:
                                    extra_cats.append(changed)
                        if extra_cats and self._push_state_batch(session_id, extra_cats):
                            continue

            raise _TransportError(
                payload.get("error") or f"Mirror events upload returned HTTP {status}",
                status_code=status,
                code=payload.get("code"),
                payload=payload,
            )

        return sent_any

    def _has_unsynced_binary_hint(self) -> bool:
        """Cheap non-hashing check whether previews, bundle, or checkpoints exist for Lane 2."""
        with self._state_lock:
            if self._needed_artifacts:
                return True
            known_ckpts = set(self._remote_checkpoints)

        previews_dir = self.run_dir / "previews"
        if previews_dir.is_dir():
            return True
        if (self.run_dir / "artifacts").is_dir() or (self.run_dir / "samples").is_dir() or (self.run_dir / "samples.png").is_file():
            return True
        if self._config.checkpoints in ("latest", "all", "bundle"):
            if (self.run_dir / "model.pt").is_file() or (self.run_dir / "model.sha256").is_file():
                return True
        if self._config.checkpoints in ("latest", "all"):
            for root_name in _CHECKPOINT_ROOTS:
                croot = self.run_dir / root_name
                if croot.is_dir():
                    try:
                        for entry in croot.iterdir():
                            if not entry.name.startswith(".") and entry.is_dir() and entry.name not in known_ckpts:
                                return True
                    except OSError:
                        pass
        return False

    # ------------------------------------------------------------------
    # Lane 2: Async Chunked Binary Artifacts
    # ------------------------------------------------------------------

    def _lane2_loop(self) -> None:
        err_count = 0
        try:
            while not self._stop_event.is_set():
                # In `all` mode, maintain checkpoint pin even while offline (strictly bounded by pin_timeout).
                if self._config.checkpoints == "all":
                    self._refresh_offline_pin()

                if self._closing.is_set():
                    self._lane2_drain()
                    return

                session_id = self._current_session_id()
                if session_id is None:
                    self._lane2_wake.clear()
                    self._lane2_wake.wait(timeout=_LANE2_IDLE_POLL_SECONDS)
                    continue

                try:
                    did_work = self._lane2_process_one(session_id)
                    if did_work:
                        err_count = 0
                        continue
                    self._lane2_wake.clear()
                    self._lane2_wake.wait(timeout=_LANE2_IDLE_POLL_SECONDS)
                except _SessionExpiredError as exc:
                    self._invalidate_session(session_id)
                    self._lane2_client.close()
                    self._rate_limited_warn("lane2", exc)
                    self._closing.wait(timeout=0.05)
                except Exception as exc:
                    err_count += 1
                    self._lane2_client.close()
                    self._rate_limited_warn("lane2", exc)
                    if self._closing.is_set() or self._stop_event.is_set():
                        continue
                    base_delay = min(_BACKOFF_MAX_SECONDS, _BACKOFF_INITIAL_SECONDS * (2 ** min(err_count - 1, 8)))
                    jittered = base_delay * random.uniform(0.75, 1.25)
                    self._closing.wait(timeout=jittered)
        finally:
            self._lane2_done.set()
            self._lane2_client.close()

    def _lane2_drain(self) -> None:
        """Bounded best-effort artifact flush during close()."""
        # Wait briefly for Lane 1 registration if still starting up.
        while not self._registered_event.is_set():
            if self._lane1_done.is_set() or self._deadline_exceeded(reserve=self._finish_reserve):
                return
            self._registered_event.wait(timeout=0.05)

        # Invalidate Lane 2 stat cache once at drain start so any same-tick overwrites are detected.
        self._lane2_stat_cache.clear()
        drain_errors = 0

        # Drain pending P1 -> P2 -> P3 items while within close deadline minus finish reserve.
        while not self._deadline_exceeded(reserve=self._finish_reserve):
            session_id = self._current_session_id()
            if session_id is None:
                if self._lane1_done.is_set():
                    return
                remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                if remaining <= 0.0:
                    return
                self._registered_event.wait(timeout=min(0.05, remaining))
                continue

            lane1_flushed_before = self._lane1_flushed_events.is_set()
            try:
                did_work = self._lane2_process_one(session_id, closing=True)
                drain_errors = 0
                if not did_work:
                    # Guarantee at least one full scan & upload pass AFTER Lane 1 Phase 1 has
                    # flushed events.jsonl and populated _needed_artifacts from index.json files.
                    if lane1_flushed_before or self._lane1_done.is_set():
                        return
                    remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                    if remaining <= 0.0:
                        return
                    if self._lane1_flushed_events.wait(timeout=min(0.05, remaining)):
                        self._lane2_stat_cache.clear()
            except _SessionExpiredError as exc:
                drain_errors += 1
                self._invalidate_session(session_id)
                self._lane2_client.close()
                self._rate_limited_warn("lane2", exc)
                if drain_errors >= 3 or self._lane1_done.is_set():
                    return
                remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                if remaining <= 0.0:
                    return
                self._registered_event.wait(timeout=min(0.1, remaining))
            except _TransportError as exc:
                self._lane2_client.close()
                self._rate_limited_warn("lane2", exc)
                is_retryable = exc.status_code is None or exc.status_code >= 500 or exc.status_code == 429
                drain_errors += 1
                if not is_retryable or drain_errors >= 3:
                    return
                remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                if remaining <= 0.0:
                    return
                self._stop_event.wait(timeout=min(0.2 * drain_errors, remaining))
            except Exception as exc:
                self._lane2_client.close()
                self._rate_limited_warn("lane2", exc)
                drain_errors += 1
                if drain_errors >= 3:
                    return
                remaining = (self._close_deadline - self._finish_reserve) - time.monotonic()
                if remaining <= 0.0:
                    return
                self._stop_event.wait(timeout=min(0.2 * drain_errors, remaining))

    def _refresh_offline_pin(self) -> None:
        """Ensure at most 1 pending checkpoint is pinned in `all` mode (strictly bounded by pin_timeout)."""
        if self._config.checkpoints != "all":
            return
        # Expire existing pin if past pin_timeout.
        _ = self.pinned_checkpoints()
        pending = self._discover_pending_checkpoints()
        pending_names = {c["name"] for c in pending}
        with self._state_lock:
            if self._pinned_checkpoint is not None:
                if self._pinned_checkpoint not in pending_names:
                    self._pinned_checkpoint = None
                    self._pinned_since_mono = 0.0
                else:
                    return
            if self._offline_pin_exhausted and not self._connected:
                return
            for ckpt in pending:
                name = ckpt["name"]
                if name not in self._expired_pins:
                    self._pinned_checkpoint = name
                    self._pinned_since_mono = time.monotonic()
                    return

    def _set_active_pin(self, ckpt_name: str | None) -> None:
        if self._config.checkpoints != "all":
            return
        now = time.monotonic()
        with self._state_lock:
            if ckpt_name is None:
                self._pinned_checkpoint = None
                self._pinned_since_mono = 0.0
                return
            if self._pinned_checkpoint == ckpt_name:
                # Never refresh _pinned_since_mono for the same checkpoint so pin_timeout is a hard cap!
                if (now - self._pinned_since_mono) >= self._pin_timeout:
                    self._expired_pins.add(ckpt_name)
                    self._pinned_checkpoint = None
                    self._pinned_since_mono = 0.0
                return
            if ckpt_name in self._expired_pins:
                return
            self._pinned_checkpoint = ckpt_name
            self._pinned_since_mono = now

    def _clear_pin_if(self, ckpt_name: str) -> None:
        with self._state_lock:
            if self._pinned_checkpoint == ckpt_name:
                self._pinned_checkpoint = None
                self._pinned_since_mono = 0.0

    def _lane2_file_meta(self, relpath: str, full_path: Path) -> tuple[int, int, str] | None:
        """Return ``(size, mtime_ns, sha256)`` using Lane 2's local stat cache."""
        try:
            st = full_path.lstat()
        except OSError:
            return None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        cached = self._lane2_stat_cache.get(relpath)
        if cached is not None and cached[0] == st.st_ino and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
            return st.st_size, st.st_mtime_ns, cached[3]
        try:
            digest = _sha256_file(full_path)
        except OSError:
            return None
        self._lane2_stat_cache[relpath] = (st.st_ino, st.st_mtime_ns, st.st_size, digest)
        return st.st_size, st.st_mtime_ns, digest

    def _discover_p1_files(self) -> list[tuple[str, Path]]:
        """Discover Priority 1 preview/sample/artifact binary files not yet committed on Mirror."""
        with self._state_lock:
            remote_files = dict(self._remote_files)
            needed = sorted(self._needed_artifacts)

        candidates: list[tuple[str, Path]] = []
        seen: set[str] = set()

        def add_candidate(rel: str, fpath: Path) -> None:
            if rel in seen:
                return
            try:
                canonical = validate_relative_path(rel)
            except MirrorProtocolError:
                return
            meta = self._lane2_file_meta(canonical, fpath)
            if meta is None:
                return
            _, _, digest = meta
            if remote_files.get(canonical) == digest:
                with self._state_lock:
                    self._needed_artifacts.discard(canonical)
                return
            seen.add(canonical)
            candidates.append((canonical, fpath))

        # First: any explicitly needed artifacts requested by Lane 1 (e.g. previews/index.json refs).
        for rel in needed:
            add_candidate(rel, self.run_dir / PurePosixPath(rel))

        # Second: previews/<gen>/* (excluding previews/index.json and dot-prefixed dirs/files).
        previews_root = self.run_dir / "previews"
        if previews_root.is_dir() and not previews_root.is_symlink():
            try:
                for gen_dir in sorted(previews_root.iterdir(), key=lambda p: p.name):
                    if gen_dir.name.startswith(".") or gen_dir.is_symlink() or not gen_dir.is_dir():
                        continue
                    for entry in sorted(gen_dir.iterdir(), key=lambda p: p.name):
                        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
                            continue
                        add_candidate(f"previews/{gen_dir.name}/{entry.name}", entry)
            except OSError:
                pass

        # Third: samples/*, samples.png, artifacts/* (except artifacts/index.json).
        samples_png = self.run_dir / "samples.png"
        if samples_png.is_file() and not samples_png.is_symlink():
            add_candidate("samples.png", samples_png)

        samples_dir = self.run_dir / "samples"
        if samples_dir.is_dir() and not samples_dir.is_symlink():
            try:
                for entry in sorted(samples_dir.iterdir(), key=lambda p: p.name):
                    if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
                        continue
                    add_candidate(f"samples/{entry.name}", entry)
            except OSError:
                pass

        artifacts_dir = self.run_dir / "artifacts"
        if artifacts_dir.is_dir() and not artifacts_dir.is_symlink():
            try:
                for entry in sorted(artifacts_dir.iterdir(), key=lambda p: p.name):
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_file() and entry.name != "index.json":
                        add_candidate(f"artifacts/{entry.name}", entry)
                    elif entry.is_dir():
                        for sub in sorted(entry.iterdir(), key=lambda p: p.name):
                            if sub.name.startswith(".") or sub.is_symlink() or not sub.is_file():
                                continue
                            add_candidate(f"artifacts/{entry.name}/{sub.name}", sub)
            except OSError:
                pass

        return candidates

    def _discover_p2_bundle_files(self) -> list[tuple[str, Path]]:
        """Discover Priority 2 EMA inference bundle files (`model.pt`, `model.sha256`)."""
        if self._config.checkpoints == "none":
            return []
        with self._state_lock:
            remote_files = dict(self._remote_files)
        results: list[tuple[str, Path]] = []
        for fname in _BUNDLE_FILES:
            fpath = self.run_dir / fname
            meta = self._lane2_file_meta(fname, fpath)
            if meta is None:
                continue
            _, _, digest = meta
            if remote_files.get(fname) != digest:
                results.append((fname, fpath))
        return results

    def _discover_local_checkpoints(self) -> list[dict[str, Any]]:
        """Discover all completed local checkpoints across `checkpoints/` and `distributed-checkpoints/`."""
        results: list[dict[str, Any]] = []
        for root_name in _CHECKPOINT_ROOTS:
            root_path = self.run_dir / root_name
            if not root_path.is_dir() or root_path.is_symlink():
                continue
            latest_ptr = _read_json_file(root_path / "latest.json")
            latest_name = latest_ptr.get("checkpoint") if isinstance(latest_ptr, dict) else None
            try:
                entries = sorted(root_path.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                    continue
                manifest_path = entry / "manifest.json"
                info = _read_json_file(manifest_path)
                if info is None:
                    continue
                step = info.get("step")
                if type(step) is not int:
                    match = _STEP_RE.search(entry.name)
                    step = int(match.group(1)) if match else -1
                eb = info.get("event_boundary")
                boundary_offset = eb.get("offset") if isinstance(eb, dict) and type(eb.get("offset")) is int else 0
                sequence = eb.get("sequence") if isinstance(eb, dict) and type(eb.get("sequence")) is int else -1

                members: list[tuple[str, Path]] = []
                try:
                    for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
                        cur = Path(dirpath)
                        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and not (cur / d).is_symlink())
                        for fname in sorted(filenames):
                            if fname.startswith("."):
                                continue
                            fpath = cur / fname
                            if fpath.is_symlink():
                                continue
                            rel = fpath.relative_to(self.run_dir).as_posix()
                            try:
                                validate_relative_path(rel)
                            except MirrorProtocolError:
                                continue
                            members.append((rel, fpath))
                except OSError:
                    continue

                if not members:
                    continue
                # Upload large payloads first, manifest.json last (clean staging).
                members.sort(key=lambda item: (1 if item[0].endswith("/manifest.json") else 0, item[0]))
                results.append(
                    {
                        "name": entry.name,
                        "root": root_name,
                        "dir": entry,
                        "step": step,
                        "sequence": sequence,
                        "boundary_offset": boundary_offset,
                        "is_latest": entry.name == latest_name,
                        "members": members,
                    }
                )
        results.sort(key=lambda c: (c["step"], c["sequence"], 1 if c["is_latest"] else 0, c["name"]))
        return results

    def _discover_pending_checkpoints(self) -> list[dict[str, Any]]:
        if self._config.checkpoints not in ("latest", "all"):
            return []
        all_ckpts = self._discover_local_checkpoints()
        if not all_ckpts:
            return []
        with self._state_lock:
            committed = set(self._remote_checkpoints)
        if self._config.checkpoints == "latest":
            newest = all_ckpts[-1]
            return [] if newest["name"] in committed else [newest]
        return [c for c in all_ckpts if c["name"] not in committed]

    def _latest_checkpoint_name(self) -> str | None:
        all_ckpts = self._discover_local_checkpoints()
        if not all_ckpts:
            return None
        return all_ckpts[-1]["name"]

    def _lane2_process_one(self, session_id: str, *, closing: bool = False) -> bool:
        """Process the single highest-priority pending binary upload (P1 -> P2 -> P3)."""
        # P1: Preview / sample / artifact files
        p1_files = self._discover_p1_files()
        if p1_files:
            rel, fpath = p1_files[0]
            self._upload_file_chunked(session_id, rel, fpath, closing=closing)
            return True

        # P2: EMA bundle (model.pt, model.sha256)
        p2_files = self._discover_p2_bundle_files()
        if p2_files:
            rel, fpath = p2_files[0]
            self._upload_file_chunked(session_id, rel, fpath, closing=closing)
            return True

        # P3: Full checkpoints (`latest` or `all`)
        if self._config.checkpoints in ("latest", "all"):
            pending_ckpts = self._discover_pending_checkpoints()
            if pending_ckpts:
                target = pending_ckpts[-1] if self._config.checkpoints == "latest" else pending_ckpts[0]
                return self._upload_checkpoint(session_id, target, closing=closing)

        return False

    def _upload_file_chunked(
        self,
        session_id: str,
        relpath: str,
        full_path: Path,
        *,
        checkpoint_name: str | None = None,
        checkpoint_root: str | None = None,
        preempt_for_p1: bool = False,
        closing: bool = False,
    ) -> str:
        """Resumably upload one file in chunks. Returns ``'uploaded'``, ``'superseded'``, ``'preempted'``, or ``'vanished'``."""
        try:
            if full_path.is_symlink() or not full_path.is_file():
                return "vanished"
            # Hold one read-only descriptor so atomic replacement on disk never tears chunks.
            fh = full_path.open("rb")
        except OSError:
            return "vanished"

        try:
            st = os.fstat(fh.fileno())
            ino = st.st_ino
            size = st.st_size
            mtime_ns = st.st_mtime_ns
            cached = self._lane2_stat_cache.get(relpath)
            if cached is not None and cached[0] == ino and cached[1] == mtime_ns and cached[2] == size:
                file_sha = cached[3]
            else:
                digest = hashlib.sha256()
                for block in iter(lambda: fh.read(1024 * 1024), b""):
                    digest.update(block)
                file_sha = digest.hexdigest()
                self._lane2_stat_cache[relpath] = (ino, mtime_ns, size, file_sha)

            with self._state_lock:
                if checkpoint_name is not None:
                    if self._remote_staged_files.get(relpath) == file_sha:
                        return "uploaded"
                elif self._remote_files.get(relpath) == file_sha:
                    self._needed_artifacts.discard(relpath)
                    return "uploaded"

            init_req = build_artifact_init_request(
                path=relpath,
                size=size,
                sha256=file_sha,
                checkpoint_name=checkpoint_name,
                checkpoint_root=checkpoint_root,
            )
            reserve = self._finish_reserve if closing else 0.0
            status, _, payload = self._lane2_client.request_json(
                "POST",
                f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/artifacts/init",
                init_req,
                session_id=session_id,
                timeout=self._effective_timeout(self._artifact_timeout, reserve=reserve),
            )
            if status == 409 and payload.get("code") == "session_mismatch":
                raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
            if status != 200:
                raise _TransportError(
                    payload.get("error") or f"Artifact init for {relpath!r} returned HTTP {status}",
                    status_code=status,
                    code=payload.get("code"),
                    payload=payload,
                )

            if payload.get("already_exists"):
                with self._state_lock:
                    if payload.get("staged") or checkpoint_name is not None:
                        self._remote_staged_files[relpath] = file_sha
                    else:
                        self._remote_files[relpath] = file_sha
                        self._needed_artifacts.discard(relpath)
                        self._wake_event.set()
                return "uploaded"

            upload_id = payload.get("upload_id")
            if not isinstance(upload_id, str) or not upload_id:
                raise _TransportError(f"Artifact init for {relpath!r} missing upload_id")

            offset = int(payload.get("received_bytes", 0))
            server_chunk = int(payload.get("chunk_size") or self._chunk_size)
            eff_chunk_size = max(1024, min(self._chunk_size, server_chunk))

            while offset < size:
                if self._deadline_exceeded(reserve=reserve):
                    return "preempted"
                if checkpoint_name is not None and self._config.checkpoints == "latest":
                    latest_name = self._latest_checkpoint_name()
                    if latest_name is not None and latest_name != checkpoint_name:
                        return "superseded"
                if preempt_for_p1 and self._discover_p1_files():
                    return "preempted"

                fh.seek(offset)
                chunk = fh.read(eff_chunk_size)
                if not chunk:
                    break
                chunk_sha = hashlib.sha256(chunk).hexdigest()
                c_status, _, c_payload, _ = self._lane2_client.request(
                    "PUT",
                    f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/artifacts/{quote(upload_id, safe='')}/chunk",
                    body=chunk,
                    headers={
                        "Content-Type": "application/octet-stream",
                        HEADER_OFFSET: str(offset),
                        HEADER_CHUNK_SHA256: chunk_sha,
                    },
                    session_id=session_id,
                    timeout=self._effective_timeout(self._artifact_timeout, reserve=reserve),
                )
                if c_status == 200:
                    offset = int(c_payload.get("received_bytes", offset + len(chunk)))
                    with self._state_lock:
                        self._bytes_sent += len(chunk)
                        self._last_sync_at = _utc_now_iso()
                    continue
                if c_status == 409:
                    code = c_payload.get("code")
                    if code == "session_mismatch":
                        raise _SessionExpiredError(c_payload.get("error") or "Mirror session expired", status_code=c_status)
                    if code == "offset_mismatch" and type(c_payload.get("expected_offset")) is int:
                        offset = int(c_payload["expected_offset"])
                        continue
                raise _TransportError(
                    c_payload.get("error") or f"Artifact chunk upload for {relpath!r} returned HTTP {c_status}",
                    status_code=c_status,
                    code=c_payload.get("code"),
                    payload=c_payload,
                )

            if self._deadline_exceeded(reserve=reserve):
                return "preempted"

            commit_status, _, commit_payload = self._lane2_client.request_json(
                "POST",
                f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/artifacts/{quote(upload_id, safe='')}/commit",
                {"protocol_version": MIRROR_PROTOCOL_VERSION, "sha256": file_sha},
                session_id=session_id,
                timeout=self._effective_timeout(self._artifact_timeout, reserve=reserve),
            )
            if commit_status == 409 and commit_payload.get("code") == "session_mismatch":
                raise _SessionExpiredError(commit_payload.get("error") or "Mirror session expired", status_code=commit_status)
            if commit_status != 200:
                raise _TransportError(
                    commit_payload.get("error") or f"Artifact commit for {relpath!r} returned HTTP {commit_status}",
                    status_code=commit_status,
                    code=commit_payload.get("code"),
                    payload=commit_payload,
                )

            with self._state_lock:
                self._artifacts_uploaded += 1
                self._last_sync_at = _utc_now_iso()
                if commit_payload.get("staged") or checkpoint_name is not None:
                    self._remote_staged_files[relpath] = file_sha
                else:
                    self._remote_files[relpath] = file_sha
                    self._needed_artifacts.discard(relpath)
            if checkpoint_name is None:
                # Wake Lane 1 immediately so previews/index.json commits right after its PNGs!
                self._wake_event.set()
            return "uploaded"
        finally:
            try:
                fh.close()
            except Exception:
                pass

    def _upload_checkpoint(self, session_id: str, ckpt: dict[str, Any], *, closing: bool = False) -> bool:
        ckpt_name = ckpt["name"]
        ckpt_root = ckpt["root"]
        ckpt_step = ckpt["step"]
        boundary_offset = ckpt["boundary_offset"]
        reserve = self._finish_reserve if closing else 0.0

        if self._config.checkpoints == "all":
            self._set_active_pin(ckpt_name)

        # Upload every checkpoint member file into server staging.
        for rel, fpath in ckpt["members"]:
            if self._deadline_exceeded(reserve=reserve):
                return False
            outcome = self._upload_file_chunked(
                session_id,
                rel,
                fpath,
                checkpoint_name=ckpt_name,
                checkpoint_root=ckpt_root,
                preempt_for_p1=True,
                closing=closing,
            )
            if outcome == "superseded":
                # A newer checkpoint committed locally in `latest` mode: switch immediately!
                return True
            if outcome == "preempted":
                # P1 preview arrived or close deadline hit: let loop handle P1 first, then resume!
                return True
            if outcome == "vanished":
                # Checkpoint was pruned locally before/during upload (e.g. after pin_timeout): clean up pin.
                self._clear_pin_if(ckpt_name)
                return False

        # Ensure Lane 1 has flushed events.jsonl past this checkpoint's event_boundary before commit.
        if boundary_offset > 0:
            wait_deadline = min(
                time.monotonic() + (2.0 if not closing else max(0.2, (self._close_deadline - reserve) - time.monotonic())),
                self._close_deadline - reserve if closing else time.monotonic() + 2.0,
            )
            while True:
                with self._state_lock:
                    cur_offset = self._events_offset
                if cur_offset >= boundary_offset:
                    break
                self._wake_event.set()
                if time.monotonic() >= wait_deadline or self._stop_event.is_set() or self._lane1_done.is_set():
                    # Don't block Lane 2 forever; try again on next cycle once Lane 1 catches up.
                    return False
                time.sleep(0.02)

        # Final supersede check in `latest` mode before committing.
        if self._config.checkpoints == "latest":
            latest_name = self._latest_checkpoint_name()
            if latest_name is not None and latest_name != ckpt_name:
                return True

        with self._state_lock:
            update_latest = (
                self._config.checkpoints == "latest"
                or ckpt_step >= self._max_committed_ckpt_step
            )

        latest_doc = None
        if update_latest:
            local_latest = _read_json_file(self.run_dir / ckpt_root / "latest.json")
            if isinstance(local_latest, dict) and local_latest.get("checkpoint") == ckpt_name:
                latest_doc = local_latest

        commit_req = build_checkpoint_commit_request(
            checkpoint_name=ckpt_name,
            checkpoint_root=ckpt_root,
            update_latest=update_latest,
            latest=latest_doc,
        )
        status, _, payload = self._lane2_client.request_json(
            "POST",
            f"{MIRROR_API_PREFIX}/runs/{self._enc_run_id}/checkpoints/{quote(ckpt_name, safe='')}/commit",
            commit_req,
            session_id=session_id,
            timeout=self._effective_timeout(self._artifact_timeout, reserve=reserve),
        )
        if status == 409:
            code = payload.get("code")
            if code == "session_mismatch":
                raise _SessionExpiredError(payload.get("error") or "Mirror session expired", status_code=status)
            if code == "event_boundary_mismatch":
                # Lane 1 events.jsonl hasn't caught up yet; wake Lane 1 and retry cleanly.
                self._wake_event.set()
                return False
            if code == "missing_artifacts":
                # Clear staged cache for this checkpoint so missing members re-upload cleanly.
                prefix = f"{ckpt_root}/{ckpt_name}/"
                with self._state_lock:
                    for key in [k for k in self._remote_staged_files if k.startswith(prefix)]:
                        self._remote_staged_files.pop(key, None)
                return False
        if status != 200:
            raise _TransportError(
                payload.get("error") or f"Checkpoint commit for {ckpt_name!r} returned HTTP {status}",
                status_code=status,
                code=payload.get("code"),
                payload=payload,
            )

        prefix = f"{ckpt_root}/{ckpt_name}/"
        with self._state_lock:
            self._remote_checkpoints.add(ckpt_name)
            if ckpt_step > self._max_committed_ckpt_step:
                self._max_committed_ckpt_step = ckpt_step
            for rel in [k for k in self._remote_staged_files if k.startswith(prefix)]:
                self._remote_files[rel] = self._remote_staged_files.pop(rel)
            self._checkpoints_uploaded += 1
            self._last_sync_at = _utc_now_iso()
            if self._pinned_checkpoint == ckpt_name:
                self._pinned_checkpoint = None
                self._pinned_since_mono = 0.0

        self._process_commands(payload.get("commands"))
        return True
