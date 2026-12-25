"""Thread-safe local run materializer (RunRecorder) for HyperGAN Mirror.

Materializes remote training runs into standard HyperGAN run directories under
``runs_root`` with strict local fidelity invariants:
- Byte-exact ``events.jsonl`` append preserving ``validate_event_boundary()``
- Catalog-before-events, previews-before-``previews/index.json``,
  eval-files-before-``stream.json``
- Resumable chunked artifact upload with per-chunk and full-file SHA-256 checks
- Atomic checkpoint commit into ``checkpoints/<name>`` or
  ``distributed-checkpoints/<name>`` before ``latest.json``
- Preservation of local ``tag.json`` and remote path rewriting
- Lease-managed ``.run.lock`` + ``mirror.json`` (never containing secrets)
- Bidirectional control request relay via native ``checkpoint_requests/``

Strictly stdlib + core HyperGAN (zero torch, starlette, or uvicorn imports).
"""
from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import threading
import time
from typing import Any, BinaryIO
import uuid

from .._file_lock import lock_file, unlock_file
from .protocol import (
    CHECKPOINT_POLICIES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_LEASE_SECONDS,
    EMPTY_SHA256,
    MAX_EVENT_BATCH_BYTES,
    MAX_EVENT_REQUEST_BYTES,
    MAX_STATE_FILE_BYTES,
    MIRROR_PROTOCOL_VERSION,
    MIRROR_ROOT_MARKER,
    MIRROR_STATE_FILE,
    MirrorConflictError,
    MirrorNotFoundError,
    MirrorPayloadTooLargeError,
    MirrorProtocolError,
    build_artifact_init_response,
    build_events_response,
    build_heartbeat_response,
    build_register_response,
    build_state_response,
    rewrite_remote_paths,
    safe_resolve_under,
    validate_checkpoint_name,
    validate_relative_path,
    validate_run_id,
)

__all__ = ["RunRecorder"]

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}\Z")
_CHECKPOINT_ROOTS = ("checkpoints", "distributed-checkpoints")
_REWRITE_JSON_ROOTS = frozenset({"manifest.json", "summary.json", "previews/index.json"})
_RECEIPT_FILE_RE = re.compile(r"^checkpoint_requests/receipts/request-([A-Za-z0-9][A-Za-z0-9_-]{0,127})\.json\Z")
_ATTEMPT_MANIFEST_RE = re.compile(r"^attempts/([A-Za-z0-9][A-Za-z0-9_.-]{0,127})/manifest\.json\Z")
_EVAL_PATH_RE = re.compile(r"^metrics/evaluations/([A-Za-z0-9][A-Za-z0-9_.-]{0,127})/([A-Za-z0-9_.-]+)\Z")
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


def _parse_positive_float(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise MirrorProtocolError(f"{label} must be a finite positive number, got {value!r}")
    return float(value)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sync_directory(directory: Path) -> None:
    """Best-effort POSIX directory fsync (no-op on Windows)."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(directory), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _replace_file(source: str | Path, destination: str | Path) -> None:
    for attempt in range(11):
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            if (
                os.name != "nt"
                or getattr(error, "winerror", None) not in (5, 32, 33)
                or attempt == 10
            ):
                raise
            time.sleep(min(0.01 * (2**attempt), 0.1))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_file(temp_name, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_checkpoint_member(relpath: str) -> tuple[str, str, str] | None:
    """Return (checkpoint_root, checkpoint_name, member_relpath) for checkpoint member files."""
    parts = PurePosixPath(relpath).parts
    if len(parts) >= 3 and parts[0] in _CHECKPOINT_ROOTS:
        return parts[0], parts[1], "/".join(parts[2:])
    return None


def _state_file_order_key(relpath: str) -> tuple[int, str]:
    """Dependency-respecting sort key within a single put_state_files batch."""
    if relpath.startswith("metrics/catalog-"):
        return (10, relpath)
    if relpath.startswith("previews/") and relpath != "previews/index.json":
        return (20, relpath)
    if relpath.startswith("artifacts/") and relpath != "artifacts/index.json":
        return (20, relpath)
    if relpath.startswith("samples/"):
        return (20, relpath)
    if relpath.startswith("metrics/evaluations/") and not relpath.endswith("/stream.json"):
        return (30, relpath)
    if relpath.startswith("metrics/evaluations/") and relpath.endswith("/stream.json"):
        return (40, relpath)
    if relpath in ("previews/index.json", "artifacts/index.json"):
        return (50, relpath)
    if relpath.startswith("checkpoint_requests/receipts/"):
        return (60, relpath)
    if relpath in ("checkpoints/latest.json", "distributed-checkpoints/latest.json"):
        return (70, relpath)
    if relpath in ("manifest.json", "summary.json"):
        return (80, relpath)
    return (55, relpath)


@dataclass
class _SessionState:
    session_id: str
    run_id: str
    run_dir: Path
    remote_host: str | None
    remote_pid: int | None
    remote_run_dir: str | None
    checkpoints_policy: str
    lease_seconds: float
    lock_handle: BinaryIO
    connected_at: str
    last_heartbeat_mono: float
    last_heartbeat_at: str
    last_sync_at: str
    bytes_received: int = 0
    checkpoints_mirrored: int = 0
    state: str = "live"


class _EventHashCache:
    """Incremental SHA-256 tracker for byte-exact events.jsonl appends."""

    def __init__(self, offset: int, hasher: Any) -> None:
        self.offset = offset
        self.hasher = hasher

    def digest(self) -> str:
        return self.hasher.copy().hexdigest()

    def update(self, data: bytes) -> None:
        self.hasher.update(data)
        self.offset += len(data)


class RunRecorder:
    """Thread-safe materializer writing remote run streams into standard local run directories."""

    def __init__(
        self,
        runs_root: str | Path,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        max_upload_bytes: int | None = None,
        on_update: Callable[[str], None] | None = None,
    ) -> None:
        self.lease_seconds: float = _parse_positive_float(lease_seconds, label="lease_seconds")
        if max_upload_bytes is not None:
            if type(max_upload_bytes) is not int or max_upload_bytes <= 0:
                raise MirrorProtocolError("max_upload_bytes must be a positive integer or None")

        root = Path(runs_root)
        if root.is_symlink():
            raise MirrorProtocolError(f"Mirror runs_root must not be a symlink: {root}")
        root.mkdir(parents=True, exist_ok=True)
        self.runs_root: Path = root.resolve()
        self.max_upload_bytes: int | None = max_upload_bytes
        self._on_update = on_update

        self._global_lock = threading.RLock()
        self._run_locks: dict[str, threading.RLock] = {}
        self._sessions: dict[str, _SessionState] = {}
        self._event_hashes: dict[str, _EventHashCache] = {}
        self._file_sha_cache: dict[Path, tuple[int, int, str]] = {}
        self._closed = False

        marker_path = self.runs_root / MIRROR_ROOT_MARKER
        if not marker_path.exists():
            _atomic_write_json(
                marker_path,
                {
                    "schema_version": 1,
                    "protocol_version": MIRROR_PROTOCOL_VERSION,
                    "created_at": _utc_now_iso(),
                },
            )

    def __enter__(self) -> RunRecorder:
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal locking & helpers
    # ------------------------------------------------------------------

    def _run_lock(self, run_id: str) -> threading.RLock:
        with self._global_lock:
            lock = self._run_locks.get(run_id)
            if lock is None:
                lock = threading.RLock()
                self._run_locks[run_id] = lock
            return lock

    def _run_dir(self, run_id: str, *, create: bool = False) -> Path:
        validated = validate_run_id(run_id)
        candidate = self.runs_root / validated
        if candidate.is_symlink():
            raise MirrorProtocolError(f"Run directory must not be a symlink: {validated}")
        if create:
            candidate.mkdir(parents=True, exist_ok=True)
        elif not candidate.is_dir():
            raise MirrorNotFoundError(f"Run not found: {validated}")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.runs_root)
        except ValueError as exc:
            raise MirrorProtocolError(f"Run directory escapes runs_root: {validated}") from exc
        return resolved

    def _notify_update(self, run_id: str) -> None:
        callback = self._on_update
        if callback is None:
            return
        try:
            callback(run_id)
        except Exception:
            pass

    def _acquire_os_lock(
        self,
        run_dir: Path,
        *,
        existing_handle: BinaryIO | None,
        remote_host: str | None,
        remote_pid: int | None,
        session_id: str,
    ) -> BinaryIO:
        lock_path = run_dir / ".run.lock"
        if lock_path.is_symlink():
            raise MirrorProtocolError(f"Run lock must not be a symlink: {lock_path}")

        handle = existing_handle
        acquired_new = False
        if handle is None:
            flags = (
                os.O_RDWR
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_BINARY", 0)
            )
            fd = os.open(str(lock_path), flags, 0o644)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise MirrorProtocolError(f"Run lock must be a regular file: {lock_path}")
                try:
                    lock_file(fd, blocking=False)
                except OSError as exc:
                    raise MirrorConflictError(
                        f"Run is already locked by another process: {run_dir.name}",
                        code="run_locked",
                        details={"run_id": run_dir.name},
                    ) from exc
                handle = os.fdopen(fd, "r+b")
                fd = -1
                acquired_new = True
            finally:
                if fd >= 0:
                    os.close(fd)

        payload: dict[str, Any] = {
            "schema_version": 1,
            "mirrored": True,
            "session_id": session_id,
            "updated_at": _utc_now_iso(),
        }
        if isinstance(remote_host, str) and remote_host.strip():
            payload["hostname"] = remote_host.strip()
        if type(remote_pid) is int and remote_pid > 0:
            payload["pid"] = remote_pid
        # Prefix with a single ASCII space so byte 0 (locked via msvcrt.locking on Windows)
        # sits outside the JSON payload while remaining valid JSON on all platforms.
        encoded = b" " + (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")

        try:
            handle.seek(0)
            handle.truncate(0)
            handle.write(encoded)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        except Exception:
            if acquired_new:
                self._release_os_lock(handle)
            raise
        return handle

    @staticmethod
    def _release_os_lock(handle: BinaryIO | None, *, clear_mirrored: bool = True) -> None:
        if handle is None:
            return
        try:
            if not handle.closed:
                if clear_mirrored:
                    try:
                        cleared = (
                            b" "
                            + (
                                json.dumps(
                                    {
                                        "schema_version": 1,
                                        "mirrored": False,
                                        "released_at": _utc_now_iso(),
                                    },
                                    sort_keys=True,
                                    separators=(",", ":"),
                                    allow_nan=False,
                                )
                                + "\n"
                            ).encode("utf-8")
                        )
                        handle.seek(0)
                        handle.truncate(0)
                        handle.write(cleared)
                        handle.flush()
                        try:
                            os.fsync(handle.fileno())
                        except OSError:
                            pass
                    except OSError:
                        pass
                try:
                    unlock_file(handle.fileno())
                except OSError:
                    pass
                handle.close()
        except Exception:
            pass

    def _get_event_cache(self, run_id: str, run_dir: Path) -> _EventHashCache:
        events_path = run_dir / "events.jsonl"
        if events_path.is_symlink():
            raise MirrorProtocolError("events.jsonl must not be a symlink")
        disk_size = events_path.stat().st_size if events_path.is_file() else 0
        cached = self._event_hashes.get(run_id)
        if cached is not None and cached.offset == disk_size:
            return cached
        hasher = hashlib.sha256()
        if disk_size > 0:
            with events_path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
        cached = _EventHashCache(disk_size, hasher)
        self._event_hashes[run_id] = cached
        return cached

    def _cached_file_sha256(self, path: Path) -> tuple[int, str, int]:
        st = path.lstat()
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise MirrorProtocolError(f"Expected regular non-symlink file: {path.name}")
        cached = self._file_sha_cache.get(path)
        if cached is not None and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
            return st.st_size, cached[2], st.st_mtime_ns
        digest = _file_sha256(path)
        self._file_sha_cache[path] = (st.st_size, st.st_mtime_ns, digest)
        return st.st_size, digest, st.st_mtime_ns

    def _read_mirror_state(self, run_dir: Path) -> dict[str, Any]:
        path = run_dir / MIRROR_STATE_FILE
        if not path.is_file() or path.is_symlink():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_mirror_state(self, run_dir: Path, doc: dict[str, Any]) -> None:
        # Never persist secrets in mirror.json.
        clean = {k: v for k, v in doc.items() if "token" not in k.lower() and "secret" not in k.lower()}
        _atomic_write_json(run_dir / MIRROR_STATE_FILE, clean)

    def _sync_session_mirror_json(
        self,
        session: _SessionState,
        *,
        events_offset: int | None = None,
        events_sha256: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if events_offset is None or events_sha256 is None:
            ev = self._get_event_cache(session.run_id, session.run_dir)
            events_offset = ev.offset
            events_sha256 = ev.digest()
        doc: dict[str, Any] = {
            "schema_version": 1,
            "protocol_version": MIRROR_PROTOCOL_VERSION,
            "run_id": session.run_id,
            "state": session.state,
            "connected": session.state == "live",
            "session_id": session.session_id,
            "remote_host": session.remote_host,
            "remote_pid": session.remote_pid,
            "remote_run_dir": session.remote_run_dir,
            "checkpoints_policy": session.checkpoints_policy,
            "connected_at": session.connected_at,
            "last_heartbeat_at": session.last_heartbeat_at,
            "last_sync_at": session.last_sync_at,
            "lease_seconds": session.lease_seconds,
            "events_offset": int(events_offset),
            "events_sha256": str(events_sha256),
            "checkpoints_mirrored": int(session.checkpoints_mirrored),
            "bytes_received": int(session.bytes_received),
        }
        if extra:
            doc.update(extra)
        self._write_mirror_state(session.run_dir, doc)

    def _validate_session(self, run_id: str, session_id: str | None) -> _SessionState | None:
        session = self._sessions.get(run_id)
        if session_id is None:
            if session is not None and session.state == "live":
                now_iso = _utc_now_iso()
                session.last_heartbeat_mono = time.monotonic()
                session.last_heartbeat_at = now_iso
            return session
        if session is None or session.state != "live" or session.session_id != session_id:
            raise MirrorConflictError(
                f"Invalid or expired mirror session for run {run_id!r}",
                code="session_mismatch",
                details={"run_id": run_id},
            )
        now_iso = _utc_now_iso()
        session.last_heartbeat_mono = time.monotonic()
        session.last_heartbeat_at = now_iso
        return session

    def _known_remote_run_dir(self, run_id: str, run_dir: Path) -> str | None:
        session = self._sessions.get(run_id)
        if session is not None and session.remote_run_dir:
            return session.remote_run_dir
        persisted = self._read_mirror_state(run_dir)
        val = persisted.get("remote_run_dir")
        return val if isinstance(val, str) and val.strip() else None

    def _scan_run_files(
        self,
        run_dir: Path,
    ) -> tuple[dict[str, dict[str, Any]], list[str], list[dict[str, Any]]]:
        """Scan all allowlisted files and committed checkpoints under run_dir."""
        files: dict[str, dict[str, Any]] = {}
        committed_names: list[str] = []
        checkpoints_meta: list[dict[str, Any]] = []

        # Walk allowed subdirectories and root files without following symlinks.
        for dirpath, dirnames, filenames in os.walk(run_dir, followlinks=False):
            current = Path(dirpath)
            rel_dir = current.relative_to(run_dir)
            # Prune forbidden or dot-prefixed directories early.
            kept_dirs = []
            for dname in sorted(dirnames):
                if dname.startswith(".") or dname in ("views",):
                    continue
                if rel_dir == Path(".") and dname == "checkpoint_requests":
                    kept_dirs.append(dname)
                    continue
                if rel_dir == Path("checkpoint_requests") and dname != "receipts":
                    continue
                child = current / dname
                if child.is_symlink():
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full = current / fname
                if full.is_symlink():
                    continue
                rel_posix = full.relative_to(run_dir).as_posix()
                try:
                    validate_relative_path(rel_posix)
                except MirrorProtocolError:
                    continue
                try:
                    size, digest, mtime_ns = self._cached_file_sha256(full)
                except (OSError, MirrorProtocolError):
                    continue
                files[rel_posix] = {"bytes": size, "sha256": digest, "mtime_ns": mtime_ns}

        # Collect committed checkpoints across both checkpoint roots.
        for ckpt_root in _CHECKPOINT_ROOTS:
            root_path = run_dir / ckpt_root
            if not root_path.is_dir() or root_path.is_symlink():
                continue
            for entry in sorted(root_path.iterdir(), key=lambda p: p.name):
                if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                    continue
                manifest_path = entry / "manifest.json"
                if not manifest_path.is_file() or manifest_path.is_symlink():
                    continue
                step = None
                try:
                    info = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(info, dict) and type(info.get("step")) is int:
                        step = info["step"]
                except (OSError, ValueError):
                    pass
                prefix = f"{ckpt_root}/{entry.name}/"
                ckpt_files = {
                    rel: meta for rel, meta in files.items() if rel.startswith(prefix)
                }
                committed_names.append(entry.name)
                checkpoints_meta.append(
                    {
                        "name": entry.name,
                        "root": ckpt_root,
                        "path": f"{ckpt_root}/{entry.name}",
                        "step": step,
                        "files": ckpt_files,
                    }
                )

        checkpoints_meta.sort(key=lambda c: (c["step"] if c["step"] is not None else -1, c["name"]))
        committed_names = sorted(set(committed_names))
        return files, committed_names, checkpoints_meta

    # ------------------------------------------------------------------
    # Public Ingest & Lifecycle API
    # ------------------------------------------------------------------

    def register_run(
        self,
        run_id: str,
        *,
        remote_host: str | None = None,
        remote_pid: int | None = None,
        remote_run_dir: str | None = None,
        lease_seconds: float | None = None,
        session_id: str | None = None,
        checkpoints_policy: str = "latest",
    ) -> dict[str, Any]:
        """Register or reconnect a remote run session, acquiring `.run.lock` and writing `mirror.json`."""
        validated_id = validate_run_id(run_id)
        if checkpoints_policy not in CHECKPOINT_POLICIES:
            raise MirrorProtocolError(f"Invalid checkpoints_policy: {checkpoints_policy!r}")
        if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
            raise MirrorProtocolError("session_id must be a non-empty string")
        eff_lease = (
            self.lease_seconds
            if lease_seconds is None
            else _parse_positive_float(lease_seconds, label="lease_seconds")
        )

        with self._run_lock(validated_id):
            if self._closed:
                raise MirrorConflictError("RunRecorder is closed", code="recorder_closed")
            run_dir = self._run_dir(validated_id, create=True)
            prev = self._sessions.get(validated_id)
            existing_handle = prev.lock_handle if (prev is not None and prev.state == "live") else None
            new_session_id = session_id.strip() if isinstance(session_id, str) else uuid.uuid4().hex
            lock_handle = self._acquire_os_lock(
                run_dir,
                existing_handle=existing_handle,
                remote_host=remote_host,
                remote_pid=remote_pid,
                session_id=new_session_id,
            )

            ev = self._get_event_cache(validated_id, run_dir)
            files, committed_checkpoints, _ = self._scan_run_files(run_dir)
            known_files = {
                rel: {"bytes": meta["bytes"], "sha256": meta["sha256"]}
                for rel, meta in files.items()
            }

            now_iso = _utc_now_iso()
            now_mono = time.monotonic()
            persisted = self._read_mirror_state(run_dir)
            prev_bytes = prev.bytes_received if prev is not None else int(persisted.get("bytes_received") or 0)

            session = _SessionState(
                session_id=new_session_id,
                run_id=validated_id,
                run_dir=run_dir,
                remote_host=remote_host,
                remote_pid=remote_pid,
                remote_run_dir=remote_run_dir or (persisted.get("remote_run_dir") if isinstance(persisted.get("remote_run_dir"), str) else None),
                checkpoints_policy=checkpoints_policy,
                lease_seconds=eff_lease,
                lock_handle=lock_handle,
                connected_at=now_iso,
                last_heartbeat_mono=now_mono,
                last_heartbeat_at=now_iso,
                last_sync_at=now_iso,
                bytes_received=prev_bytes,
                checkpoints_mirrored=len(committed_checkpoints),
                state="live",
            )
            with self._global_lock:
                self._sessions[validated_id] = session

            self._sync_session_mirror_json(session, events_offset=ev.offset, events_sha256=ev.digest())
            commands = self.pending_commands(validated_id)
            self._notify_update(validated_id)

            hb_interval = min(DEFAULT_HEARTBEAT_INTERVAL, max(0.05, eff_lease / 3.0))
            return build_register_response(
                session_id=new_session_id,
                run_id=validated_id,
                events_offset=ev.offset,
                events_sha256=ev.digest(),
                known_files=known_files,
                committed_checkpoints=committed_checkpoints,
                lease_seconds=eff_lease,
                heartbeat_interval_seconds=hb_interval,
                commands=commands,
            )

    def append_events(
        self,
        run_id: str,
        data: bytes,
        *,
        offset: int,
        sha256: str | None = None,
        session_id: str | None = None,
        check_catalogs: bool = True,
    ) -> dict[str, Any]:
        """Append raw `\\n`-aligned JSONL bytes to `events.jsonl` with byte-exact offset & SHA-256 verification."""
        validated_id = validate_run_id(run_id)
        if type(offset) is not int or offset < 0:
            raise MirrorProtocolError("Event offset must be a nonnegative integer")
        if not isinstance(data, (bytes, bytearray)):
            raise MirrorProtocolError("Event payload must be bytes")
        raw = bytes(data)
        if len(raw) > MAX_EVENT_REQUEST_BYTES:
            raise MirrorPayloadTooLargeError(
                f"Event batch exceeds {MAX_EVENT_REQUEST_BYTES} bytes",
                details={"size": len(raw), "max_bytes": MAX_EVENT_REQUEST_BYTES},
            )
        if sha256 is not None:
            expected_sha = sha256.lower() if isinstance(sha256, str) else ""
            if not _HEX64_RE.fullmatch(expected_sha):
                raise MirrorProtocolError("Invalid event batch SHA-256 format", code="checksum_mismatch")
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != expected_sha:
                raise MirrorProtocolError(
                    f"Event batch SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
                    code="checksum_mismatch",
                )

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._validate_session(validated_id, session_id)
            ev = self._get_event_cache(validated_id, run_dir)
            current_size = ev.offset
            current_sha = ev.digest()

            if len(raw) == 0:
                if offset != current_size:
                    raise MirrorConflictError(
                        f"Event offset mismatch: got {offset}, expected {current_size}",
                        code="offset_mismatch",
                        details={"expected_offset": current_size, "events_sha256": current_sha},
                    )
                return build_events_response(
                    accepted_offset=current_size,
                    events_sha256=current_sha,
                    commands=self.pending_commands(validated_id),
                )

            if not raw.endswith(b"\n"):
                raise MirrorProtocolError(
                    "Event batch must end on a newline boundary",
                    code="invalid_events",
                )

            # Validate every row is UTF-8 JSON object and collect referenced metric catalogs.
            referenced_catalogs: set[str] = set()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise MirrorProtocolError("Event batch is not valid UTF-8", code="invalid_events") from exc
            for line in text.splitlines():
                if not line:
                    raise MirrorProtocolError("Event batch contains empty JSONL line", code="invalid_events")
                try:
                    row = json.loads(line)
                except ValueError as exc:
                    raise MirrorProtocolError(f"Malformed JSONL event row: {exc}", code="invalid_events") from exc
                if not isinstance(row, dict):
                    raise MirrorProtocolError("Each event row must be a JSON object", code="invalid_events")
                cat = row.get("catalog")
                if isinstance(cat, str) and _HEX64_RE.fullmatch(cat):
                    referenced_catalogs.add(cat)

            if check_catalogs and referenced_catalogs:
                missing_cats = [
                    rev for rev in sorted(referenced_catalogs)
                    if not (run_dir / "metrics" / f"catalog-{rev}.json").is_file()
                ]
                if missing_cats:
                    raise MirrorConflictError(
                        "Catalog file(s) must be committed before events referencing them",
                        code="missing_artifacts",
                        details={
                            "missing_artifacts": [f"metrics/catalog-{rev}.json" for rev in missing_cats],
                            "missing_catalogs": missing_cats,
                        },
                    )

            # Offset reconciliation: gap -> 409; idempotent retry -> 200; overlap -> verify & slice.
            if offset > current_size:
                raise MirrorConflictError(
                    f"Event offset {offset} ahead of local offset {current_size}",
                    code="offset_mismatch",
                    details={"expected_offset": current_size, "events_sha256": current_sha},
                )

            events_path = run_dir / "events.jsonl"
            if offset + len(raw) <= current_size:
                with events_path.open("rb") as handle:
                    handle.seek(offset)
                    existing = handle.read(len(raw))
                if existing != raw:
                    raise MirrorConflictError(
                        "Retried event bytes diverge from committed events.jsonl",
                        code="offset_mismatch",
                        details={"expected_offset": current_size, "events_sha256": current_sha},
                    )
                return build_events_response(
                    accepted_offset=current_size,
                    events_sha256=current_sha,
                    commands=self.pending_commands(validated_id),
                )

            if offset < current_size:
                overlap = current_size - offset
                with events_path.open("rb") as handle:
                    handle.seek(offset)
                    existing = handle.read(overlap)
                if existing != raw[:overlap]:
                    raise MirrorConflictError(
                        "Overlapping event bytes diverge from committed events.jsonl",
                        code="offset_mismatch",
                        details={"expected_offset": current_size, "events_sha256": current_sha},
                    )
                to_append = raw[overlap:]
            else:
                to_append = raw

            if to_append:
                with events_path.open("ab") as handle:
                    handle.write(to_append)
                    handle.flush()
                    os.fsync(handle.fileno())
                if current_size == 0:
                    _sync_directory(run_dir)
                ev.update(to_append)

                if session is not None:
                    session.bytes_received += len(to_append)
                    session.last_sync_at = _utc_now_iso()
                    self._sync_session_mirror_json(session, events_offset=ev.offset, events_sha256=ev.digest())
                self._notify_update(validated_id)

            return build_events_response(
                accepted_offset=ev.offset,
                events_sha256=ev.digest(),
                commands=self.pending_commands(validated_id),
            )

    def put_state_files(
        self,
        run_id: str,
        files: Sequence[Mapping[str, Any]] | Mapping[str, Any],
        *,
        session_id: str | None = None,
        rewrite_paths: bool = True,
    ) -> dict[str, Any]:
        """Atomically write small allowlisted state/metadata files with strict ordering enforcement."""
        validated_id = validate_run_id(run_id)
        normalized_items = self._normalize_state_file_inputs(files)

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._validate_session(validated_id, session_id)
            remote_run_dir = self._known_remote_run_dir(validated_id, run_dir) if rewrite_paths else None

            # Sort items in dependency order so combined batches (e.g. catalog + manifest,
            # or eval events + receipt + stream) validate and commit atomically in order.
            normalized_items.sort(key=lambda item: _state_file_order_key(item[0]))

            batch_bytes: dict[str, bytes] = {}
            prepared: list[tuple[str, bytes, Path, bool]] = []  # (relpath, final_bytes, target_path, is_receipt)

            for relpath, raw_bytes in normalized_items:
                if len(raw_bytes) > MAX_STATE_FILE_BYTES:
                    raise MirrorPayloadTooLargeError(
                        f"State file {relpath!r} exceeds {MAX_STATE_FILE_BYTES} bytes",
                        details={"path": relpath, "size": len(raw_bytes), "max_bytes": MAX_STATE_FILE_BYTES},
                    )
                if self.max_upload_bytes is not None and len(raw_bytes) > self.max_upload_bytes:
                    raise MirrorPayloadTooLargeError(
                        f"State file {relpath!r} exceeds max_upload_bytes",
                        details={"path": relpath, "size": len(raw_bytes), "max_upload_bytes": self.max_upload_bytes},
                    )

                parsed_ckpt = _parse_checkpoint_member(relpath)
                if parsed_ckpt is not None:
                    ckpt_root, ckpt_name, member_path = parsed_ckpt
                    target_path = self._checkpoint_staging_dir(run_dir, ckpt_root, ckpt_name) / member_path
                    final_bytes = raw_bytes
                    is_receipt = False
                else:
                    target_path = safe_resolve_under(run_dir, relpath)
                    final_bytes = self._validate_and_prepare_state_file(
                        run_dir=run_dir,
                        relpath=relpath,
                        raw_bytes=raw_bytes,
                        batch_bytes=batch_bytes,
                        remote_run_dir=remote_run_dir,
                    )
                    is_receipt = _RECEIPT_FILE_RE.fullmatch(relpath) is not None
                batch_bytes[relpath] = final_bytes
                prepared.append((relpath, final_bytes, target_path, is_receipt))

            written: list[str] = []
            total_written_bytes = 0
            for relpath, final_bytes, target_path, is_receipt in prepared:
                if is_receipt:
                    self._commit_control_receipt(run_dir, relpath, final_bytes)
                else:
                    _atomic_write_bytes(target_path, final_bytes)
                written.append(relpath)
                total_written_bytes += len(final_bytes)

            if session is not None and written:
                session.bytes_received += total_written_bytes
                session.last_sync_at = _utc_now_iso()
                self._sync_session_mirror_json(session)
            if written:
                self._notify_update(validated_id)

            return build_state_response(
                ok=True,
                written=written,
                commands=self.pending_commands(validated_id),
            )

    def _normalize_state_file_inputs(
        self,
        files: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> list[tuple[str, bytes]]:
        entries: list[tuple[str, bytes]] = []
        if isinstance(files, Mapping):
            raw_list: list[Mapping[str, Any]] = []
            for path_key, value in files.items():
                if isinstance(value, (bytes, bytearray)):
                    raw_list.append({"path": path_key, "data": bytes(value)})
                elif isinstance(value, str):
                    raw_list.append({"path": path_key, "content": value})
                elif isinstance(value, (dict, list)):
                    raw_list.append({"path": path_key, "json": value})
                else:
                    raise MirrorProtocolError(f"Unsupported value type for state file {path_key!r}")
        elif isinstance(files, Sequence) and not isinstance(files, (str, bytes, bytearray)):
            raw_list = list(files)
        else:
            raise MirrorProtocolError("files must be a list of file descriptors or a path->content mapping")

        seen: set[str] = set()
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                raise MirrorProtocolError("Each state file entry must be a mapping")
            relpath = validate_relative_path(str(entry.get("path", "")))
            if relpath in seen:
                raise MirrorProtocolError(f"Duplicate path in state batch: {relpath!r}")
            seen.add(relpath)

            if "data" in entry and entry["data"] is not None:
                if not isinstance(entry["data"], (bytes, bytearray)):
                    raise MirrorProtocolError(f"State file {relpath!r} 'data' must be bytes")
                raw = bytes(entry["data"])
            elif "content_b64" in entry and entry["content_b64"] is not None:
                if not isinstance(entry["content_b64"], str):
                    raise MirrorProtocolError(f"State file {relpath!r} 'content_b64' must be a base64 string")
                try:
                    raw = base64.b64decode(entry["content_b64"], validate=True)
                except ValueError as exc:
                    raise MirrorProtocolError(f"Invalid base64 payload for {relpath!r}: {exc}") from exc
            elif "content" in entry and entry["content"] is not None:
                if not isinstance(entry["content"], str):
                    raise MirrorProtocolError(f"State file {relpath!r} 'content' must be a string")
                raw = entry["content"].encode("utf-8")
            elif "json" in entry and entry["json"] is not None:
                raw = (json.dumps(entry["json"], indent=2, allow_nan=False) + "\n").encode("utf-8")
            else:
                raise MirrorProtocolError(f"State file {relpath!r} missing content/data/content_b64/json")

            expected_sha = entry.get("sha256")
            if expected_sha is not None:
                norm_sha = expected_sha.lower() if isinstance(expected_sha, str) else ""
                if not _HEX64_RE.fullmatch(norm_sha):
                    raise MirrorProtocolError(f"Invalid sha256 for {relpath!r}", code="checksum_mismatch")
                actual_sha = hashlib.sha256(raw).hexdigest()
                if actual_sha != norm_sha:
                    raise MirrorProtocolError(
                        f"SHA-256 mismatch for {relpath!r}: expected {norm_sha}, got {actual_sha}",
                        code="checksum_mismatch",
                    )
            entries.append((relpath, raw))
        return entries

    def _has_file_or_batch(self, run_dir: Path, relpath: str, batch_bytes: dict[str, bytes]) -> bool:
        if relpath in batch_bytes:
            return True
        try:
            target = safe_resolve_under(run_dir, relpath)
        except MirrorProtocolError:
            return False
        return target.is_file()

    def _read_file_or_batch(self, run_dir: Path, relpath: str, batch_bytes: dict[str, bytes]) -> bytes | None:
        if relpath in batch_bytes:
            return batch_bytes[relpath]
        try:
            target = safe_resolve_under(run_dir, relpath)
        except MirrorProtocolError:
            return None
        if not target.is_file():
            return None
        return target.read_bytes()

    def _normalize_preview_ref(
        self,
        raw_path: str,
        *,
        remote_run_dir: str | None,
        run_dir: Path,
    ) -> str | None:
        """Convert a preview index entry path to a run-relative POSIX path if possible."""
        if not isinstance(raw_path, str) or not raw_path:
            return None
        norm = raw_path.replace("\\", "/")
        if not norm.startswith("/") and ":" not in norm:
            return norm
        if remote_run_dir:
            prefix = remote_run_dir.replace("\\", "/").rstrip("/") + "/"
            if norm.startswith(prefix):
                return norm[len(prefix) :]
        local_prefix = run_dir.as_posix().rstrip("/") + "/"
        if norm.startswith(local_prefix):
            return norm[len(local_prefix) :]
        parts = PurePosixPath(norm).parts
        if "previews" in parts:
            idx = parts.index("previews")
            return "/".join(parts[idx:])
        return None

    def _validate_and_prepare_state_file(
        self,
        *,
        run_dir: Path,
        relpath: str,
        raw_bytes: bytes,
        batch_bytes: dict[str, bytes],
        remote_run_dir: str | None,
    ) -> bytes:
        # 1. Previews-before-index invariant
        if relpath == "previews/index.json":
            try:
                index_obj = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise MirrorProtocolError(f"Invalid JSON in previews/index.json: {exc}") from exc
            if not isinstance(index_obj, dict):
                raise MirrorProtocolError("previews/index.json must be a JSON object")

            missing: list[str] = []
            previews = index_obj.get("previews")
            if isinstance(previews, list):
                for entry in previews:
                    if not isinstance(entry, dict):
                        continue
                    refs: list[str] = []
                    if isinstance(entry.get("path"), str):
                        refs.append(entry["path"])
                    for field_name in _PREVIEW_GRID_FIELDS:
                        grid = entry.get(field_name)
                        if isinstance(grid, dict) and isinstance(grid.get("path"), str):
                            refs.append(grid["path"])
                    for ref in refs:
                        rel_ref = self._normalize_preview_ref(
                            ref, remote_run_dir=remote_run_dir, run_dir=run_dir
                        )
                        if rel_ref is None:
                            missing.append(ref)
                            continue
                        if not self._has_file_or_batch(run_dir, rel_ref, batch_bytes):
                            missing.append(rel_ref)
            if missing:
                unique_missing = sorted(set(missing))
                raise MirrorConflictError(
                    "Preview artifact files must be committed before previews/index.json",
                    code="missing_artifacts",
                    details={"missing_artifacts": unique_missing},
                )
            if remote_run_dir:
                rewritten = rewrite_remote_paths(index_obj, remote_run_dir, run_dir)
                if rewritten != index_obj:
                    return (json.dumps(rewritten, indent=2, allow_nan=False) + "\n").encode("utf-8")
            return raw_bytes

        # 2. Evaluation files ordering invariant (catalog + events.jsonl + receipt.json before stream.json)
        eval_match = _EVAL_PATH_RE.fullmatch(relpath)
        if eval_match:
            eval_id, fname = eval_match.group(1), eval_match.group(2)
            eval_prefix = f"metrics/evaluations/{eval_id}"
            if fname == "receipt.json":
                try:
                    receipt_obj = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise MirrorProtocolError(f"Invalid JSON in {relpath}: {exc}") from exc
                if isinstance(receipt_obj, dict):
                    cat = receipt_obj.get("catalog")
                    if isinstance(cat, str) and _HEX64_RE.fullmatch(cat):
                        cat_rel = f"metrics/catalog-{cat}.json"
                        if not self._has_file_or_batch(run_dir, cat_rel, batch_bytes):
                            raise MirrorConflictError(
                                "Evaluation catalog must be committed before receipt.json",
                                code="missing_artifacts",
                                details={"missing_artifacts": [cat_rel], "missing_catalogs": [cat]},
                            )
                return raw_bytes
            if fname == "events.jsonl":
                try:
                    lines = raw_bytes.decode("utf-8").splitlines()
                except UnicodeDecodeError as exc:
                    raise MirrorProtocolError(f"Invalid UTF-8 in {relpath}: {exc}") from exc
                missing_cats: set[str] = set()
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError as exc:
                        raise MirrorProtocolError(f"Invalid JSONL in {relpath}: {exc}") from exc
                    if isinstance(row, dict):
                        cat = row.get("catalog")
                        if isinstance(cat, str) and _HEX64_RE.fullmatch(cat):
                            cat_rel = f"metrics/catalog-{cat}.json"
                            if not self._has_file_or_batch(run_dir, cat_rel, batch_bytes):
                                missing_cats.add(cat)
                if missing_cats:
                    cats = sorted(missing_cats)
                    raise MirrorConflictError(
                        "Evaluation catalog must be committed before evaluation events.jsonl",
                        code="missing_artifacts",
                        details={
                            "missing_artifacts": [f"metrics/catalog-{c}.json" for c in cats],
                            "missing_catalogs": cats,
                        },
                    )
                return raw_bytes
            if fname == "stream.json":
                try:
                    stream_obj = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise MirrorProtocolError(f"Invalid JSON in {relpath}: {exc}") from exc
                if not isinstance(stream_obj, dict):
                    raise MirrorProtocolError(f"{relpath} must be a JSON object")
                missing = []
                events_rel = f"{eval_prefix}/events.jsonl"
                receipt_rel = f"{eval_prefix}/receipt.json"
                if not self._has_file_or_batch(run_dir, events_rel, batch_bytes):
                    missing.append(events_rel)
                if not self._has_file_or_batch(run_dir, receipt_rel, batch_bytes):
                    missing.append(receipt_rel)
                missing_cats_list: list[str] = []
                receipt_bytes = self._read_file_or_batch(run_dir, receipt_rel, batch_bytes)
                if receipt_bytes is not None:
                    try:
                        receipt_obj = json.loads(receipt_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        receipt_obj = None
                    if isinstance(receipt_obj, dict):
                        cat = receipt_obj.get("catalog")
                        if isinstance(cat, str) and _HEX64_RE.fullmatch(cat):
                            cat_rel = f"metrics/catalog-{cat}.json"
                            if not self._has_file_or_batch(run_dir, cat_rel, batch_bytes):
                                missing.append(cat_rel)
                                missing_cats_list.append(cat)
                if missing:
                    details: dict[str, Any] = {"missing_artifacts": sorted(set(missing))}
                    if missing_cats_list:
                        details["missing_catalogs"] = sorted(set(missing_cats_list))
                    raise MirrorConflictError(
                        "Evaluation events.jsonl, receipt.json, and catalog must be committed before stream.json",
                        code="missing_artifacts",
                        details=details,
                    )
                return raw_bytes
            return raw_bytes

        # 3. Checkpoints latest.json prerequisite
        if relpath in ("checkpoints/latest.json", "distributed-checkpoints/latest.json"):
            ckpt_root = relpath.split("/", 1)[0]
            try:
                latest_obj = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise MirrorProtocolError(f"Invalid JSON in {relpath}: {exc}") from exc
            if not isinstance(latest_obj, dict) or not isinstance(latest_obj.get("checkpoint"), str):
                raise MirrorProtocolError(f"{relpath} must be a JSON object naming 'checkpoint'")
            ckpt_name = validate_checkpoint_name(latest_obj["checkpoint"])
            ckpt_manifest_rel = f"{ckpt_root}/{ckpt_name}/manifest.json"
            if not self._has_file_or_batch(run_dir, ckpt_manifest_rel, batch_bytes):
                raise MirrorConflictError(
                    f"Checkpoint {ckpt_name!r} must be committed before updating {relpath}",
                    code="missing_artifacts",
                    details={"missing_artifacts": [ckpt_manifest_rel]},
                )
            return raw_bytes

        # 4. Manifest catalog prerequisite & remote path rewriting
        if relpath in _REWRITE_JSON_ROOTS or _ATTEMPT_MANIFEST_RE.fullmatch(relpath) or _RECEIPT_FILE_RE.fullmatch(relpath):
            try:
                obj = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise MirrorProtocolError(f"Invalid JSON in {relpath}: {exc}") from exc
            if not isinstance(obj, dict):
                raise MirrorProtocolError(f"{relpath} must be a JSON object")
            if relpath == "manifest.json":
                cat = obj.get("metrics_catalog")
                if isinstance(cat, str) and _HEX64_RE.fullmatch(cat):
                    cat_rel = f"metrics/catalog-{cat}.json"
                    if not self._has_file_or_batch(run_dir, cat_rel, batch_bytes):
                        raise MirrorConflictError(
                            "Metric catalog must be committed before manifest.json referencing it",
                            code="missing_artifacts",
                            details={"missing_artifacts": [cat_rel], "missing_catalogs": [cat]},
                        )
            if remote_run_dir:
                rewritten = rewrite_remote_paths(obj, remote_run_dir, run_dir)
                if rewritten != obj:
                    return (json.dumps(rewritten, indent=2, allow_nan=False) + "\n").encode("utf-8")
            return raw_bytes

        return raw_bytes

    def _commit_control_receipt(self, run_dir: Path, relpath: str, raw_bytes: bytes) -> None:
        from .. import run_requests

        match = _RECEIPT_FILE_RE.fullmatch(relpath)
        assert match is not None
        request_id = match.group(1)
        try:
            receipt_obj = json.loads(raw_bytes.decode("utf-8"))
            validated = run_requests._receipt(receipt_obj)
        except (UnicodeDecodeError, ValueError) as exc:
            raise MirrorProtocolError(f"Invalid control receipt {relpath}: {exc}") from exc
        if validated["request"]["request_id"] != request_id:
            raise MirrorProtocolError("Control receipt request_id differs from filename")

        control, pending, receipts = run_requests._paths(run_dir, create=True)
        receipt_path = run_requests._path(receipts, request_id)
        pending_path = run_requests._path(pending, request_id)

        # Retry briefly if web_server or trainer briefly holds queue.lock.
        deadline = time.monotonic() + 1.0
        while True:
            try:
                with run_requests._queue_lock(control):
                    if receipt_path.exists():
                        existing = run_requests._receipt(run_requests._read(receipt_path))
                        if existing != validated:
                            raise MirrorConflictError(
                                f"Conflicting immutable control receipt for {request_id!r}",
                                code="receipt_conflict",
                            )
                        run_requests._remove_pending(pending_path)
                        return
                    run_requests._publish(receipt_path, validated)
                    run_requests._remove_pending(pending_path)
                    return
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise MirrorConflictError("Control request queue is busy", code="queue_busy")
                time.sleep(0.02)

    # ------------------------------------------------------------------
    # Resumable Chunked Artifact Upload API
    # ------------------------------------------------------------------

    def _staging_root(self, run_dir: Path) -> Path:
        root = run_dir / ".mirror_staging"
        if root.is_symlink():
            raise MirrorProtocolError(".mirror_staging must not be a symlink")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _checkpoint_staging_dir(self, run_dir: Path, checkpoint_root: str, checkpoint_name: str) -> Path:
        validate_checkpoint_name(checkpoint_name)
        if checkpoint_root not in _CHECKPOINT_ROOTS:
            raise MirrorProtocolError(f"Invalid checkpoint_root: {checkpoint_root!r}")
        return self._staging_root(run_dir) / "checkpoints" / checkpoint_root / checkpoint_name

    def _upload_paths(self, run_dir: Path, upload_id: str) -> tuple[Path, Path]:
        if not isinstance(upload_id, str) or not _UPLOAD_ID_RE.fullmatch(upload_id):
            raise MirrorProtocolError(f"Invalid upload_id: {upload_id!r}")
        staging = self._staging_root(run_dir)
        return staging / f"{upload_id}.part", staging / f"{upload_id}.meta.json"

    def init_artifact(
        self,
        run_id: str,
        *,
        path: str,
        size: int,
        sha256: str,
        checkpoint_name: str | None = None,
        checkpoint_root: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Initialize or resume a chunked artifact upload in `.mirror_staging/`."""
        validated_id = validate_run_id(run_id)
        relpath = validate_relative_path(path)
        if type(size) is not int or size < 0:
            raise MirrorProtocolError("Artifact size must be a nonnegative integer")
        digest = sha256.lower() if isinstance(sha256, str) else ""
        if not _HEX64_RE.fullmatch(digest):
            raise MirrorProtocolError("Artifact sha256 must be a 64-character hex digest")
        if self.max_upload_bytes is not None and size > self.max_upload_bytes:
            raise MirrorPayloadTooLargeError(
                f"Artifact {relpath!r} ({size} bytes) exceeds max_upload_bytes ({self.max_upload_bytes})",
                details={"path": relpath, "size": size, "max_upload_bytes": self.max_upload_bytes},
            )

        parsed_ckpt = _parse_checkpoint_member(relpath)
        eff_ckpt_root: str | None = None
        eff_ckpt_name: str | None = None
        member_path: str | None = None
        if parsed_ckpt is not None:
            eff_ckpt_root, eff_ckpt_name, member_path = parsed_ckpt
            if checkpoint_name is not None and validate_checkpoint_name(checkpoint_name) != eff_ckpt_name:
                raise MirrorProtocolError("checkpoint_name does not match artifact path")
            if checkpoint_root is not None and checkpoint_root != eff_ckpt_root:
                raise MirrorProtocolError("checkpoint_root does not match artifact path")
        elif checkpoint_name is not None or checkpoint_root is not None:
            raise MirrorProtocolError("checkpoint_name/checkpoint_root only valid for checkpoint member paths")

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            self._validate_session(validated_id, session_id)

            # Check already committed final destination.
            final_dest = safe_resolve_under(run_dir, relpath)
            if final_dest.is_file():
                try:
                    existing_size, existing_sha, _ = self._cached_file_sha256(final_dest)
                    if existing_size == size and existing_sha == digest:
                        return build_artifact_init_response(already_exists=True, path=relpath, staged=False)
                except OSError:
                    pass

            # Check already staged checkpoint member.
            if eff_ckpt_root is not None and eff_ckpt_name is not None and member_path is not None:
                staged_dest = self._checkpoint_staging_dir(run_dir, eff_ckpt_root, eff_ckpt_name) / member_path
                if staged_dest.is_file() and not staged_dest.is_symlink():
                    try:
                        existing_size, existing_sha, _ = self._cached_file_sha256(staged_dest)
                        if existing_size == size and existing_sha == digest:
                            return build_artifact_init_response(already_exists=True, path=relpath, staged=True)
                    except OSError:
                        pass

            upload_id = hashlib.sha256(f"{relpath}\0{size}\0{digest}".encode("utf-8")).hexdigest()[:32]
            part_path, meta_path = self._upload_paths(run_dir, upload_id)

            received_bytes = 0
            if meta_path.is_file() and part_path.is_file() and not meta_path.is_symlink() and not part_path.is_symlink():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(meta, dict)
                        and meta.get("path") == relpath
                        and meta.get("size") == size
                        and meta.get("sha256") == digest
                    ):
                        part_size = part_path.stat().st_size
                        if 0 <= part_size <= size:
                            received_bytes = part_size
                except (OSError, ValueError):
                    received_bytes = 0

            if received_bytes == 0:
                part_path.write_bytes(b"")
                _atomic_write_json(
                    meta_path,
                    {
                        "upload_id": upload_id,
                        "path": relpath,
                        "size": size,
                        "sha256": digest,
                        "checkpoint_root": eff_ckpt_root,
                        "checkpoint_name": eff_ckpt_name,
                        "member_path": member_path,
                        "created_at": _utc_now_iso(),
                    },
                )

            return build_artifact_init_response(
                already_exists=False,
                path=relpath,
                upload_id=upload_id,
                received_bytes=received_bytes,
                chunk_size=DEFAULT_CHUNK_SIZE,
            )

    def append_artifact_chunk(
        self,
        run_id: str,
        upload_id: str,
        chunk: bytes,
        *,
        offset: int,
        chunk_sha256: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Append a verified chunk to an in-flight staged artifact upload."""
        validated_id = validate_run_id(run_id)
        if type(offset) is not int or offset < 0:
            raise MirrorProtocolError("Chunk offset must be a nonnegative integer")
        if not isinstance(chunk, (bytes, bytearray)):
            raise MirrorProtocolError("Chunk payload must be bytes")
        raw = bytes(chunk)

        if chunk_sha256 is not None:
            expected_chunk_sha = chunk_sha256.lower() if isinstance(chunk_sha256, str) else ""
            if not _HEX64_RE.fullmatch(expected_chunk_sha):
                raise MirrorProtocolError("Invalid chunk_sha256 format", code="checksum_mismatch")
            actual_chunk_sha = hashlib.sha256(raw).hexdigest()
            if actual_chunk_sha != expected_chunk_sha:
                raise MirrorProtocolError(
                    f"Chunk SHA-256 mismatch: expected {expected_chunk_sha}, got {actual_chunk_sha}",
                    code="checksum_mismatch",
                )

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._validate_session(validated_id, session_id)
            part_path, meta_path = self._upload_paths(run_dir, upload_id)
            if not meta_path.is_file() or not part_path.is_file():
                raise MirrorNotFoundError(f"Unknown artifact upload: {upload_id}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_size = int(meta["size"])

            if offset + len(raw) > expected_size:
                raise MirrorPayloadTooLargeError(
                    f"Chunk write exceeds declared artifact size ({offset + len(raw)} > {expected_size})",
                    details={"offset": offset, "chunk_bytes": len(raw), "expected_size": expected_size},
                )

            current_size = part_path.stat().st_size
            if offset > current_size:
                raise MirrorConflictError(
                    f"Chunk offset {offset} ahead of received_bytes {current_size}",
                    code="offset_mismatch",
                    details={"expected_offset": current_size},
                )

            if offset + len(raw) <= current_size:
                with part_path.open("rb") as handle:
                    handle.seek(offset)
                    existing = handle.read(len(raw))
                if existing != raw:
                    raise MirrorConflictError(
                        "Retried artifact chunk conflicts with previously uploaded bytes",
                        code="offset_mismatch",
                        details={"expected_offset": current_size},
                    )
                return {
                    "upload_id": upload_id,
                    "received_bytes": current_size,
                    "size": expected_size,
                }

            if offset < current_size:
                overlap = current_size - offset
                with part_path.open("rb") as handle:
                    handle.seek(offset)
                    existing = handle.read(overlap)
                if existing != raw[:overlap]:
                    raise MirrorConflictError(
                        "Overlapping artifact chunk conflicts with previously uploaded bytes",
                        code="offset_mismatch",
                        details={"expected_offset": current_size},
                    )
                to_append = raw[overlap:]
            else:
                to_append = raw

            if to_append:
                with part_path.open("ab") as handle:
                    handle.write(to_append)
                    handle.flush()
                current_size += len(to_append)
                if session is not None:
                    session.bytes_received += len(to_append)

            return {
                "upload_id": upload_id,
                "received_bytes": current_size,
                "size": expected_size,
            }

    def commit_artifact(
        self,
        run_id: str,
        upload_id: str,
        *,
        sha256: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify full-file size & SHA-256 and atomically move into place or checkpoint staging."""
        validated_id = validate_run_id(run_id)
        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._validate_session(validated_id, session_id)
            part_path, meta_path = self._upload_paths(run_dir, upload_id)
            if not meta_path.is_file() or not part_path.is_file():
                raise MirrorNotFoundError(f"Unknown artifact upload: {upload_id}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            relpath = validate_relative_path(meta["path"])
            expected_size = int(meta["size"])
            expected_sha = str(meta["sha256"]).lower()
            if sha256 is not None:
                provided_sha = sha256.lower() if isinstance(sha256, str) else ""
                if provided_sha != expected_sha:
                    raise MirrorProtocolError(
                        f"Commit SHA-256 {provided_sha!r} differs from initialized SHA-256 {expected_sha!r}",
                        code="checksum_mismatch",
                    )

            actual_size = part_path.stat().st_size
            if actual_size != expected_size:
                raise MirrorConflictError(
                    f"Incomplete artifact upload: received {actual_size} of {expected_size} bytes",
                    code="incomplete_upload",
                    details={"received_bytes": actual_size, "expected_size": expected_size},
                )

            actual_sha = _file_sha256(part_path)
            if actual_sha != expected_sha:
                # Discard corrupt staging payload so caller can re-upload cleanly.
                for p in (part_path, meta_path):
                    try:
                        p.unlink()
                    except OSError:
                        pass
                raise MirrorProtocolError(
                    f"Artifact SHA-256 mismatch for {relpath!r}: expected {expected_sha}, got {actual_sha}",
                    code="checksum_mismatch",
                )

            # Open with write access ("r+b") so os.fsync() works on Windows as well as POSIX.
            with part_path.open("r+b") as handle:
                os.fsync(handle.fileno())

            ckpt_root = meta.get("checkpoint_root")
            ckpt_name = meta.get("checkpoint_name")
            member_path = meta.get("member_path")

            if ckpt_root and ckpt_name and member_path:
                dest_dir = self._checkpoint_staging_dir(run_dir, ckpt_root, ckpt_name)
                dest_path = dest_dir / member_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                _replace_file(part_path, dest_path)
                _sync_directory(dest_path.parent)
                meta_path.unlink(missing_ok=True)
                st = dest_path.lstat()
                self._file_sha_cache[dest_path] = (st.st_size, st.st_mtime_ns, actual_sha)
                return {
                    "ok": True,
                    "staged": True,
                    "path": relpath,
                    "checkpoint_root": ckpt_root,
                    "checkpoint_name": ckpt_name,
                    "bytes": actual_size,
                    "sha256": actual_sha,
                }

            dest_path = safe_resolve_under(run_dir, relpath)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            _replace_file(part_path, dest_path)
            _sync_directory(dest_path.parent)
            meta_path.unlink(missing_ok=True)
            st = dest_path.lstat()
            self._file_sha_cache[dest_path] = (st.st_size, st.st_mtime_ns, actual_sha)

            if session is not None:
                session.last_sync_at = _utc_now_iso()
                self._sync_session_mirror_json(session)
            self._notify_update(validated_id)
            return {
                "ok": True,
                "staged": False,
                "path": relpath,
                "bytes": actual_size,
                "sha256": actual_sha,
            }

    # ------------------------------------------------------------------
    # Atomic Checkpoint Commit
    # ------------------------------------------------------------------

    def _verify_checkpoint_directory(self, run_dir: Path, ckpt_dir: Path, ckpt_root: str, ckpt_name: str) -> dict[str, Any]:
        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise MirrorConflictError(
                f"Staged checkpoint {ckpt_name!r} is missing manifest.json",
                code="missing_artifacts",
                details={"missing_artifacts": [f"{ckpt_root}/{ckpt_name}/manifest.json"]},
            )
        try:
            info = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MirrorProtocolError(f"Invalid checkpoint manifest.json: {exc}") from exc
        if not isinstance(info, dict):
            raise MirrorProtocolError("Checkpoint manifest.json must be a JSON object")

        kind = info.get("kind")
        missing: list[str] = []

        if kind == "hypergan-distributed-training-checkpoint":
            schema_ver = info.get("schema_version")
            is_v2 = schema_ver == 2 and not info.get("diverged_ranks", False)
            if is_v2:
                state_file = ckpt_dir / str(info.get("state_file") or "state.pt")
                if not state_file.is_file() or state_file.is_symlink():
                    missing.append(f"{ckpt_root}/{ckpt_name}/{state_file.name}")
                else:
                    if type(info.get("state_bytes")) is int and state_file.stat().st_size != info["state_bytes"]:
                        raise MirrorProtocolError("Distributed checkpoint state.pt size mismatch", code="checksum_mismatch")
                    expected_state_sha = info.get("state_sha256")
                    if isinstance(expected_state_sha, str) and expected_state_sha:
                        if _file_sha256(state_file) != expected_state_sha:
                            raise MirrorProtocolError("Distributed checkpoint state.pt SHA-256 mismatch", code="checksum_mismatch")
            ranks = info.get("ranks")
            if not isinstance(ranks, list) or not ranks:
                raise MirrorProtocolError("Distributed checkpoint manifest missing ranks list")
            for record in ranks:
                if not isinstance(record, dict) or not isinstance(record.get("file"), str):
                    raise MirrorProtocolError("Invalid distributed checkpoint rank entry")
                rel_member = record["file"]
                validate_relative_path(f"{ckpt_root}/{ckpt_name}/{rel_member}")
                rank_path = ckpt_dir / rel_member
                if not rank_path.is_file() or rank_path.is_symlink():
                    missing.append(f"{ckpt_root}/{ckpt_name}/{rel_member}")
                    continue
                if type(record.get("bytes")) is int and rank_path.stat().st_size != record["bytes"]:
                    raise MirrorProtocolError(f"Checkpoint rank file size mismatch: {rel_member}", code="checksum_mismatch")
                if isinstance(record.get("sha256"), str) and record["sha256"]:
                    if _file_sha256(rank_path) != record["sha256"]:
                        raise MirrorProtocolError(f"Checkpoint rank file SHA-256 mismatch: {rel_member}", code="checksum_mismatch")
        else:
            # Single-process training checkpoint (`hypergan-training-checkpoint`).
            state_file = ckpt_dir / "state.pt"
            if not state_file.is_file() or state_file.is_symlink():
                missing.append(f"{ckpt_root}/{ckpt_name}/state.pt")
            else:
                expected_sha = info.get("state_sha256")
                if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha.lower()):
                    raise MirrorProtocolError("Checkpoint manifest missing valid state_sha256")
                actual_sha = _file_sha256(state_file)
                if actual_sha != expected_sha.lower():
                    raise MirrorProtocolError(
                        f"Checkpoint state.pt SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
                        code="checksum_mismatch",
                    )

        if missing:
            raise MirrorConflictError(
                f"Staged checkpoint {ckpt_name!r} is missing required files",
                code="missing_artifacts",
                details={"missing_artifacts": sorted(missing)},
            )

        # Validate event_boundary against byte-exact local events.jsonl (using real run_state logic).
        if info.get("event_boundary") is not None:
            from ..run_state import validate_event_boundary

            try:
                validate_event_boundary(run_dir, info)
            except ValueError as exc:
                raise MirrorConflictError(
                    f"Checkpoint event boundary validation failed: {exc}",
                    code="event_boundary_mismatch",
                ) from exc

        return info

    def commit_checkpoint(
        self,
        run_id: str,
        checkpoint_name: str,
        *,
        checkpoint_root: str = "checkpoints",
        update_latest: bool = True,
        latest: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Verify all staged checkpoint members + checksums + event boundary, then atomically publish."""
        validated_id = validate_run_id(run_id)
        ckpt_name = validate_checkpoint_name(checkpoint_name)
        if checkpoint_root not in _CHECKPOINT_ROOTS:
            raise MirrorProtocolError(f"Invalid checkpoint_root: {checkpoint_root!r}")

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._validate_session(validated_id, session_id)

            target_root = run_dir / checkpoint_root
            if target_root.is_symlink():
                raise MirrorProtocolError(f"Checkpoint root must not be a symlink: {checkpoint_root}")
            target_dir = target_root / ckpt_name
            staged_dir = self._checkpoint_staging_dir(run_dir, checkpoint_root, ckpt_name)

            already_committed = False
            if target_dir.is_dir() and not staged_dir.exists():
                info = self._verify_checkpoint_directory(run_dir, target_dir, checkpoint_root, ckpt_name)
                already_committed = True
            else:
                if not staged_dir.is_dir():
                    raise MirrorConflictError(
                        f"Checkpoint {ckpt_name!r} has not been staged",
                        code="missing_artifacts",
                        details={"missing_artifacts": [f"{checkpoint_root}/{ckpt_name}/manifest.json"]},
                    )
                info = self._verify_checkpoint_directory(run_dir, staged_dir, checkpoint_root, ckpt_name)
                target_root.mkdir(parents=True, exist_ok=True)
                if (staged_dir / "ranks").is_dir():
                    _sync_directory(staged_dir / "ranks")
                _sync_directory(staged_dir)
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                os.rename(staged_dir, target_dir)
                _sync_directory(target_root)

            step = info.get("step")
            if update_latest:
                if latest is not None:
                    if not isinstance(latest, dict) or latest.get("checkpoint") != ckpt_name:
                        raise MirrorProtocolError("latest pointer must reference the committed checkpoint")
                    latest_doc = dict(latest)
                elif info.get("kind") == "hypergan-distributed-training-checkpoint":
                    latest_doc = {
                        "schema_version": int(info.get("schema_version", 2)),
                        "kind": "hypergan-distributed-training-checkpoint",
                        "checkpoint": ckpt_name,
                        "step": step,
                    }
                else:
                    latest_doc = {
                        "schema_version": int(info.get("schema_version", 1)),
                        "checkpoint": ckpt_name,
                        "step": step,
                    }
                _atomic_write_json(target_root / "latest.json", latest_doc)

            if session is not None:
                if not already_committed:
                    session.checkpoints_mirrored += 1
                session.last_sync_at = _utc_now_iso()
                self._sync_session_mirror_json(session)
            self._notify_update(validated_id)

            return {
                "ok": True,
                "already_committed": already_committed,
                "checkpoint": ckpt_name,
                "checkpoint_root": checkpoint_root,
                "path": f"{checkpoint_root}/{ckpt_name}",
                "step": step,
                "commands": self.pending_commands(validated_id),
            }

    # ------------------------------------------------------------------
    # Lease Heartbeat, Finish & Expiry Reaper
    # ------------------------------------------------------------------

    def heartbeat(
        self,
        run_id: str,
        *,
        session_id: str,
        lease_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Refresh an active mirror session lease and return pending control commands."""
        validated_id = validate_run_id(run_id)
        with self._run_lock(validated_id):
            session = self._validate_session(validated_id, session_id)
            assert session is not None
            if lease_seconds is not None:
                session.lease_seconds = _parse_positive_float(lease_seconds, label="lease_seconds")
            now_dt = datetime.now(timezone.utc)
            session.last_heartbeat_mono = time.monotonic()
            session.last_heartbeat_at = now_dt.isoformat()
            expires_at = (now_dt + timedelta(seconds=session.lease_seconds)).isoformat()
            self._sync_session_mirror_json(session)
            return build_heartbeat_response(
                ok=True,
                session_id=session.session_id,
                lease_seconds=session.lease_seconds,
                expires_at=expires_at,
                commands=self.pending_commands(validated_id),
            )

    def finish_run(
        self,
        run_id: str,
        *,
        session_id: str | None = None,
        status: str = "complete",
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Mark a mirrored run as finished and release its `.run.lock` handle."""
        validated_id = validate_run_id(run_id)
        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._sessions.get(validated_id)
            if session is not None and session_id is not None and session.session_id != session_id:
                raise MirrorConflictError(
                    f"Session mismatch finishing run {validated_id!r}",
                    code="session_mismatch",
                )
            now_iso = _utc_now_iso()
            ev = self._get_event_cache(validated_id, run_dir)
            if session is not None:
                session.state = "finished"
                session.last_sync_at = now_iso
                self._release_os_lock(session.lock_handle)
                self._sync_session_mirror_json(
                    session,
                    events_offset=ev.offset,
                    events_sha256=ev.digest(),
                    extra={
                        "finished_at": now_iso,
                        "finish_status": str(status),
                        "finish_reason": reason,
                    },
                )
                with self._global_lock:
                    self._sessions.pop(validated_id, None)
            else:
                persisted = self._read_mirror_state(run_dir)
                persisted.update(
                    {
                        "schema_version": 1,
                        "protocol_version": MIRROR_PROTOCOL_VERSION,
                        "run_id": validated_id,
                        "state": "finished",
                        "connected": False,
                        "last_sync_at": now_iso,
                        "events_offset": ev.offset,
                        "events_sha256": ev.digest(),
                        "finished_at": now_iso,
                        "finish_status": str(status),
                        "finish_reason": reason,
                    }
                )
                self._write_mirror_state(run_dir, persisted)

            self._notify_update(validated_id)
            return {
                "ok": True,
                "run_id": validated_id,
                "state": "finished",
            }

    def disconnect_run(
        self,
        run_id: str,
        *,
        session_id: str | None = None,
        reason: str = "disconnected",
    ) -> dict[str, Any]:
        """Release `.run.lock` and mark `mirror.json` disconnected (non-terminal)."""
        validated_id = validate_run_id(run_id)
        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            session = self._sessions.get(validated_id)
            if session is not None and session_id is not None and session.session_id != session_id:
                raise MirrorConflictError(
                    f"Session mismatch disconnecting run {validated_id!r}",
                    code="session_mismatch",
                )
            now_iso = _utc_now_iso()
            ev = self._get_event_cache(validated_id, run_dir)
            if session is not None:
                session.state = "disconnected"
                self._release_os_lock(session.lock_handle)
                self._sync_session_mirror_json(
                    session,
                    events_offset=ev.offset,
                    events_sha256=ev.digest(),
                    extra={
                        "disconnected_at": now_iso,
                        "disconnect_reason": str(reason),
                    },
                )
                with self._global_lock:
                    self._sessions.pop(validated_id, None)
            else:
                persisted = self._read_mirror_state(run_dir)
                persisted.update(
                    {
                        "schema_version": 1,
                        "protocol_version": MIRROR_PROTOCOL_VERSION,
                        "run_id": validated_id,
                        "state": "disconnected",
                        "connected": False,
                        "events_offset": ev.offset,
                        "events_sha256": ev.digest(),
                        "disconnected_at": now_iso,
                        "disconnect_reason": str(reason),
                    }
                )
                self._write_mirror_state(run_dir, persisted)
            self._notify_update(validated_id)
            return {
                "ok": True,
                "run_id": validated_id,
                "state": "disconnected",
            }

    def reap_expired_leases(self, *, now_monotonic: float | None = None) -> list[str]:
        """Release `.run.lock` and mark `mirror.json` disconnected for any expired leases."""
        now_mono = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._global_lock:
            candidate_ids = list(self._sessions.keys())

        reaped: list[str] = []
        for run_id in candidate_ids:
            with self._run_lock(run_id):
                session = self._sessions.get(run_id)
                if session is None or session.state != "live":
                    continue
                if (now_mono - session.last_heartbeat_mono) <= session.lease_seconds:
                    continue
                now_iso = _utc_now_iso()
                session.state = "disconnected"
                self._release_os_lock(session.lock_handle)
                ev = self._get_event_cache(run_id, session.run_dir)
                self._sync_session_mirror_json(
                    session,
                    events_offset=ev.offset,
                    events_sha256=ev.digest(),
                    extra={
                        "disconnected_at": now_iso,
                        "disconnect_reason": "lease_expired",
                    },
                )
                with self._global_lock:
                    self._sessions.pop(run_id, None)
                reaped.append(run_id)
                self._notify_update(run_id)
        return reaped

    # ------------------------------------------------------------------
    # Bidirectional Control Request Relay
    # ------------------------------------------------------------------

    def pending_commands(self, run_id: str, *, limit: int = 32) -> list[dict[str, Any]]:
        """Read pending control requests from `checkpoint_requests/pending/`."""
        from .. import run_requests

        validated_id = validate_run_id(run_id)
        run_dir = self._run_dir(validated_id)
        deadline = time.monotonic() + 0.5
        while True:
            try:
                return run_requests.pending_requests(run_dir, limit=limit)
            except RuntimeError:
                if time.monotonic() >= deadline:
                    return []
                time.sleep(0.02)

    def enqueue_command(self, run_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Durably enqueue a control request (`checkpoint`, `sample`, `stop`) via `run_requests.py`."""
        from .. import run_requests

        validated_id = validate_run_id(run_id)
        if not isinstance(payload, Mapping):
            raise MirrorProtocolError("Control command payload must be a JSON object")
        action = payload.get("action")
        if action not in ("checkpoint", "sample", "stop"):
            raise MirrorProtocolError(f"Unsupported control action: {action!r}")

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            manifest_path = run_dir / "manifest.json"
            manifest: dict[str, Any] = {}
            if manifest_path.is_file() and not manifest_path.is_symlink():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, ValueError):
                    pass

            target_run_id = payload.get("run_id") or manifest.get("run_id") or validated_id
            attempt_id = payload.get("attempt_id") or manifest.get("attempt_id")
            if not isinstance(attempt_id, str) or not attempt_id:
                raise MirrorConflictError(
                    f"Cannot enqueue control command for {validated_id!r}: attempt_id is unknown",
                    code="missing_attempt_id",
                )
            request_id = payload.get("request_id")
            if request_id is not None and not isinstance(request_id, str):
                raise MirrorProtocolError("request_id must be a string")

            deadline = time.monotonic() + 1.0
            while True:
                try:
                    receipt = run_requests.submit_request(
                        run_dir,
                        action=str(action),
                        run_id=str(target_run_id),
                        attempt_id=attempt_id,
                        request_id=request_id,
                    )
                    break
                except ValueError as exc:
                    msg = str(exc)
                    if "Conflicting" in msg or "full" in msg:
                        raise MirrorConflictError(msg, code="command_conflict") from exc
                    raise MirrorProtocolError(msg) from exc
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise MirrorConflictError("Control request queue is busy", code="queue_busy")
                    time.sleep(0.02)

            self._notify_update(validated_id)
            return receipt

    # ------------------------------------------------------------------
    # Downstream Feed / Pull Read API
    # ------------------------------------------------------------------

    def list_runs(self) -> list[dict[str, Any]]:
        """List all runs under runs_root for downstream MirrorFollower discovery."""
        results: list[dict[str, Any]] = []
        if not self.runs_root.is_dir():
            return results
        for entry in sorted(self.runs_root.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") or entry.is_symlink() or not entry.is_dir():
                continue
            try:
                validate_run_id(entry.name)
            except MirrorProtocolError:
                continue
            has_run_marker = any(
                (entry / name).is_file()
                for name in ("manifest.json", "summary.json", "events.jsonl", MIRROR_STATE_FILE)
            )
            if not has_run_marker:
                continue

            manifest: dict[str, Any] = {}
            if (entry / "manifest.json").is_file() and not (entry / "manifest.json").is_symlink():
                try:
                    loaded = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, ValueError):
                    pass

            summary: dict[str, Any] = {}
            if (entry / "summary.json").is_file() and not (entry / "summary.json").is_symlink():
                try:
                    loaded = json.loads((entry / "summary.json").read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        summary = loaded
                except (OSError, ValueError):
                    pass

            mirror_state = self._read_mirror_state(entry)
            events_path = entry / "events.jsonl"
            events_offset = events_path.stat().st_size if events_path.is_file() else 0

            step = manifest.get("steps")
            if step is None:
                step = summary.get("step", 0)

            results.append(
                {
                    "run_id": entry.name,
                    "manifest_run_id": manifest.get("run_id") or summary.get("run_id") or entry.name,
                    "name": summary.get("name") or manifest.get("name") or entry.name,
                    "status": manifest.get("status") or summary.get("status") or "unknown",
                    "step": step,
                    "events_offset": events_offset,
                    "mirror": mirror_state or None,
                    "updated_at": mirror_state.get("last_sync_at") or summary.get("updated_at"),
                }
            )
        return results

    def run_inventory(self, run_id: str) -> dict[str, Any]:
        """Return full manifest, events offset/sha256, file inventory, and checkpoints for a run."""
        validated_id = validate_run_id(run_id)
        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            ev = self._get_event_cache(validated_id, run_dir)
            files, committed_checkpoints, checkpoints_meta = self._scan_run_files(run_dir)
            manifest: dict[str, Any] | None = None
            manifest_path = run_dir / "manifest.json"
            if manifest_path.is_file() and not manifest_path.is_symlink():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, ValueError):
                    pass
            mirror_state = self._read_mirror_state(run_dir) or None
            return {
                "protocol_version": MIRROR_PROTOCOL_VERSION,
                "run_id": validated_id,
                "upstream_run_dir": str(run_dir),
                "events_offset": ev.offset,
                "events_sha256": ev.digest(),
                "manifest": manifest,
                "mirror": mirror_state,
                "files": files,
                "committed_checkpoints": committed_checkpoints,
                "checkpoints": checkpoints_meta,
            }

    def read_events_slice(
        self,
        run_id: str,
        *,
        offset: int = 0,
        max_bytes: int = MAX_EVENT_BATCH_BYTES,
    ) -> dict[str, Any]:
        """Read a newline-aligned slice of `events.jsonl` starting at `offset`."""
        validated_id = validate_run_id(run_id)
        if type(offset) is not int or offset < 0:
            raise MirrorProtocolError("offset must be a nonnegative integer")
        if type(max_bytes) is not int or max_bytes < 1:
            raise MirrorProtocolError("max_bytes must be a positive integer")

        with self._run_lock(validated_id):
            run_dir = self._run_dir(validated_id)
            events_path = run_dir / "events.jsonl"
            if events_path.is_symlink():
                raise MirrorProtocolError("events.jsonl must not be a symlink")
            if not events_path.is_file():
                if offset > 0:
                    raise MirrorConflictError(
                        f"Requested offset {offset} exceeds empty events.jsonl",
                        code="offset_mismatch",
                        details={"expected_offset": 0, "events_sha256": EMPTY_SHA256},
                    )
                return {
                    "offset": 0,
                    "next_offset": 0,
                    "total_bytes": 0,
                    "eof": True,
                    "data": b"",
                    "sha256": EMPTY_SHA256,
                }

            total_bytes = events_path.stat().st_size
            if offset > total_bytes:
                ev = self._get_event_cache(validated_id, run_dir)
                raise MirrorConflictError(
                    f"Requested offset {offset} exceeds events.jsonl size {total_bytes}",
                    code="offset_mismatch",
                    details={"expected_offset": total_bytes, "events_sha256": ev.digest()},
                )
            if offset == total_bytes:
                return {
                    "offset": offset,
                    "next_offset": offset,
                    "total_bytes": total_bytes,
                    "eof": True,
                    "data": b"",
                    "sha256": EMPTY_SHA256,
                }

            with events_path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.read(max_bytes)
                last_nl = raw.rfind(b"\n")
                if last_nl >= 0:
                    chunk = raw[: last_nl + 1]
                else:
                    # Single row larger than max_bytes: read until newline up to MAX_EVENT_REQUEST_BYTES.
                    extra_budget = max(0, MAX_EVENT_REQUEST_BYTES - len(raw))
                    rest = handle.readline(extra_budget + 1) if extra_budget > 0 else b""
                    combined = raw + rest
                    if combined.endswith(b"\n") and len(combined) <= MAX_EVENT_REQUEST_BYTES:
                        chunk = combined
                    else:
                        # Uncommitted partial line at EOF; do not stream partial lines.
                        chunk = b""

            next_offset = offset + len(chunk)
            return {
                "offset": offset,
                "next_offset": next_offset,
                "total_bytes": total_bytes,
                "eof": next_offset >= total_bytes,
                "data": chunk,
                "sha256": hashlib.sha256(chunk).hexdigest(),
            }

    def resolve_run_file(self, run_id: str, relpath: str) -> Path:
        """Resolve an allowlisted file inside a mirrored run directory safely (no symlinks)."""
        validated_id = validate_run_id(run_id)
        run_dir = self._run_dir(validated_id)
        target = safe_resolve_under(run_dir, relpath)
        if not target.is_file():
            raise MirrorNotFoundError(f"File not found in run {validated_id!r}: {relpath!r}")
        return target

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release all held `.run.lock` handles and mark active mirror sessions disconnected."""
        with self._global_lock:
            if self._closed:
                return
            self._closed = True
            active_ids = list(self._sessions.keys())

        for run_id in active_ids:
            with self._run_lock(run_id):
                session = self._sessions.get(run_id)
                if session is None:
                    continue
                was_live = session.state == "live"
                self._release_os_lock(session.lock_handle)
                if was_live:
                    now_iso = _utc_now_iso()
                    session.state = "disconnected"
                    ev = self._get_event_cache(run_id, session.run_dir)
                    self._sync_session_mirror_json(
                        session,
                        events_offset=ev.offset,
                        events_sha256=ev.digest(),
                        extra={
                            "disconnected_at": now_iso,
                            "disconnect_reason": "recorder_closed",
                        },
                    )
                with self._global_lock:
                    self._sessions.pop(run_id, None)
