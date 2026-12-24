"""Pure-stdlib downstream Mirror follower (`hypergan mirror --from <URL>`).

Pulls live runs from an upstream Mirror Feed API (`/api/mirror/v1/runs`,
`/manifest`, `/events`, `/files/{relpath}` with HTTP Range resume), materializes
them locally via `RunRecorder`, and forwards local pending control requests
upstream via `POST /api/mirror/v1/runs/{id}/commands`.

Strictly stdlib + Torch-free + Starlette-free.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import gzip
import hashlib
import http.client
import json
import math
import random
import threading
import time
from typing import Any
from urllib.parse import quote, urlsplit

from .protocol import (
    CHECKPOINT_POLICIES,
    DEFAULT_CHUNK_SIZE,
    HEADER_NEXT_OFFSET,
    HEADER_OFFSET,
    HEADER_SHA256,
    MAX_EVENT_BATCH_BYTES,
    MIRROR_API_PREFIX,
    MIRROR_PROTOCOL_VERSION,
    MirrorAuthError,
    MirrorConflictError,
    MirrorNotFoundError,
    MirrorProtocolError,
    PinnedHTTPSConnection,
    build_ssl_context,
    normalize_cert_pin,
    resolve_mirror_token,
    validate_mirror_url,
    validate_relative_path,
    validate_run_id,
)
from .recorder import RunRecorder

__all__ = ["MirrorFollower"]

_TERMINAL_STATUSES = frozenset({"complete", "completed", "stopped", "failed", "interrupted", "cancelled", "canceled"})
_CHECKPOINT_ROOTS = frozenset({"checkpoints", "distributed-checkpoints"})
_BUNDLE_FILES = frozenset({"model.pt", "model.sha256"})
_MUTABLE_ROOT_STATE_FILES = frozenset(
    {
        "manifest.json",
        "summary.json",
        "federated.json",
        "console.json",
        "samples.json",
        "train.log",
        "previews/index.json",
        "artifacts/index.json",
    }
)
_COMMAND_RETRY_SECONDS = 15.0


def _is_mutable_state_file(relpath: str) -> bool:
    """Return True for metadata/index files that legitimately update concurrently on a live run."""
    if relpath in _MUTABLE_ROOT_STATE_FILES:
        return True
    if relpath.startswith("attempts/") and relpath.endswith("/manifest.json"):
        return True
    if relpath.startswith("metrics/evaluations/") and (
        relpath.endswith("/progress.json") or relpath.endswith("/events.jsonl")
    ):
        return True
    return False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_checkpoint_file(relpath: str) -> bool:
    first = relpath.split("/", 1)[0]
    return first in _CHECKPOINT_ROOTS


def _is_binary_artifact(relpath: str, size: int) -> bool:
    lower = relpath.lower()
    if lower.endswith((".pt", ".png", ".jpg", ".jpeg", ".webp", ".bin", ".npy", ".npz")):
        return True
    if _is_checkpoint_file(relpath) and not relpath.endswith("/latest.json"):
        return True
    if size > 512 * 1024:
        return True
    return False


def _sync_order_key(relpath: str) -> tuple[int, str]:
    """Ensure local RunRecorder ordering invariants are always satisfied."""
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
        return (55, relpath)
    if relpath in ("manifest.json", "summary.json"):
        return (70, relpath)
    return (60, relpath)


class _FollowerHTTPClient:
    """Persistent keep-alive stdlib HTTP(S) client with optional Bearer auth and TLS pinning."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        ca_cert: str | None = None,
        cert_pin: str | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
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
        self._read_timeout = float(read_timeout)
        self._conn: http.client.HTTPConnection | None = None

    def _ensure_connection(self, timeout: float | None = None) -> http.client.HTTPConnection:
        eff_timeout = self._read_timeout if timeout is None else float(timeout)
        if self._conn is not None:
            if self._conn.sock is not None:
                try:
                    self._conn.sock.settimeout(eff_timeout)
                except OSError:
                    self.close()
                else:
                    return self._conn
            else:
                self.close()

        if self._scheme == "https":
            conn: http.client.HTTPConnection = PinnedHTTPSConnection(
                self._host,
                self._port,
                timeout=self._connect_timeout,
                context=self._ssl_context,
                cert_pin=self._cert_pin,
            )
        else:
            conn = http.client.HTTPConnection(
                self._host,
                self._port,
                timeout=self._connect_timeout,
            )
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(eff_timeout)
        self._conn = conn
        return conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        full_path = self._base_path + path
        req_headers: dict[str, str] = {
            "Accept": "*/*",
            "Connection": "keep-alive",
            "User-Agent": f"HyperGAN-MirrorFollower/{MIRROR_PROTOCOL_VERSION}",
        }
        if self._token:
            req_headers["Authorization"] = f"Bearer {self._token}"
        if headers:
            req_headers.update(headers)

        # Retry once on stale keep-alive socket close.
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                conn = self._ensure_connection(timeout=timeout)
                conn.request(method, full_path, body=body, headers=req_headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                if resp_headers.get("connection", "").lower() == "close":
                    self.close()
                if resp_headers.get("content-encoding", "").lower() == "gzip" and resp_body:
                    resp_body = gzip.decompress(resp_body)
                return resp.status, resp_headers, resp_body
            except (http.client.RemoteDisconnected, http.client.BadStatusLine, ConnectionResetError, BrokenPipeError) as exc:
                self.close()
                last_exc = exc
                if attempt == 0:
                    continue
                raise
            except Exception:
                self.close()
                raise
        assert last_exc is not None
        raise last_exc

    def get_json(self, path: str, *, timeout: float | None = None) -> dict[str, Any]:
        status, _, data = self.request("GET", path, headers={"Accept": "application/json"}, timeout=timeout)
        if status in (401, 403):
            raise MirrorAuthError(f"Upstream mirror rejected authentication ({status})")
        if status == 404:
            raise MirrorNotFoundError(f"Upstream resource not found: {path}")
        if status != 200:
            raise MirrorProtocolError(f"Upstream GET {path} returned HTTP {status}", status_code=status)
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise MirrorProtocolError(f"Invalid JSON from upstream GET {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise MirrorProtocolError(f"Expected JSON object from upstream GET {path}")
        return payload

    def post_json(self, path: str, payload: dict[str, Any], *, timeout: float | None = None) -> tuple[int, dict[str, Any]]:
        encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
        status, _, data = self.request(
            "POST",
            path,
            body=encoded,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=timeout,
        )
        if status in (401, 403):
            raise MirrorAuthError(f"Upstream mirror rejected authentication ({status})")
        parsed: dict[str, Any] = {}
        if data:
            try:
                loaded = json.loads(data.decode("utf-8"))
                if isinstance(loaded, dict):
                    parsed = loaded
            except (UnicodeDecodeError, ValueError):
                pass
        return status, parsed


class MirrorFollower:
    """Pulls live runs from an upstream Mirror into a local RunRecorder and forwards control requests."""

    def __init__(
        self,
        source_url: str,
        recorder: RunRecorder,
        *,
        token: str | None = None,
        token_file: str | None = None,
        ca_cert: str | None = None,
        cert_pin: str | None = None,
        runs: Sequence[str] = (),
        checkpoints: str = "latest",
        poll_interval: float = 0.5,
        follow_events: bool = True,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        backoff_initial: float = 0.5,
        backoff_max: float = 30.0,
    ) -> None:
        self.source_url = validate_mirror_url(source_url)
        if not isinstance(recorder, RunRecorder):
            raise MirrorProtocolError("MirrorFollower requires a RunRecorder instance")
        if checkpoints not in CHECKPOINT_POLICIES:
            raise MirrorProtocolError(
                f"checkpoints must be one of {', '.join(CHECKPOINT_POLICIES)}, got {checkpoints!r}"
            )
        if not math.isfinite(poll_interval) or poll_interval <= 0.0:
            raise MirrorProtocolError("poll_interval must be a positive finite number")
        if type(chunk_size) is not int or chunk_size < 1024:
            raise MirrorProtocolError("chunk_size must be an integer >= 1024")

        self._recorder = recorder
        self._checkpoints = checkpoints
        self._runs_filter = tuple(validate_run_id(r) for r in runs)
        self._poll_interval = float(poll_interval)
        self._follow_events = bool(follow_events)
        self._chunk_size = chunk_size
        self._backoff_initial = float(backoff_initial)
        self._backoff_max = float(backoff_max)

        resolved_token = resolve_mirror_token(token=token, token_file=token_file)
        self._client = _FollowerHTTPClient(
            self.source_url,
            token=resolved_token,
            ca_cert=ca_cert,
            cert_pin=cert_pin,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Per-run state: active local session ID, synced file digests, finished snapshots, forwarded commands.
        self._sessions: dict[str, str] = {}
        self._synced_files: dict[str, dict[str, str]] = {}
        self._settled_signatures: dict[str, tuple[str, int, tuple[tuple[str, str], ...]]] = {}
        self._forwarded_commands: dict[tuple[str, str], float] = {}

        # Observable status (never stores secrets).
        self._connected: bool = False
        self._last_sync_at: str | None = None
        self._last_error: str | None = None
        self._consecutive_errors: int = 0
        self._bytes_downloaded: int = 0
        self._commands_forwarded: int = 0
        self._runs_synced: set[str] = set()

    def __enter__(self) -> MirrorFollower:
        self.start()
        return self

    def __exit__(self, *unused: object) -> None:
        self.stop()

    def start(self) -> None:
        """Start the background follower daemon thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="hypergan-mirror-follower",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background follower thread and close upstream HTTP connections."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._client.close()
        with self._lock:
            self._connected = False

    def status(self) -> dict[str, Any]:
        """Return a thread-safe, secret-free status snapshot."""
        with self._lock:
            running = self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()
            return {
                "running": running,
                "source_url": self.source_url,
                "connected": self._connected,
                "checkpoints_policy": self._checkpoints,
                "runs_filter": list(self._runs_filter),
                "runs_synced": sorted(self._runs_synced),
                "bytes_downloaded": self._bytes_downloaded,
                "commands_forwarded": self._commands_forwarded,
                "last_sync_at": self._last_sync_at,
                "last_error": self._last_error,
                "consecutive_errors": self._consecutive_errors,
            }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.sync_once()
                with self._lock:
                    self._connected = True
                    self._consecutive_errors = 0
                    self._last_error = None
                    self._last_sync_at = _utc_now_iso()
                self._stop_event.wait(self._poll_interval)
            except Exception as exc:
                with self._lock:
                    self._connected = False
                    self._consecutive_errors += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    err_count = self._consecutive_errors
                self._client.close()
                base_delay = min(self._backoff_max, self._backoff_initial * (2 ** min(err_count - 1, 10)))
                jittered = base_delay * random.uniform(0.75, 1.25)
                self._stop_event.wait(jittered)

    def sync_once(self) -> dict[str, Any]:
        """Perform one full discovery + pull + command-forward cycle across matching upstream runs."""
        listing = self._client.get_json(f"{MIRROR_API_PREFIX}/runs")
        raw_runs = listing.get("runs", [])
        if not isinstance(raw_runs, list):
            raise MirrorProtocolError("Upstream /runs response missing 'runs' list")

        synced_now: list[str] = []
        for entry in raw_runs:
            if self._stop_event.is_set():
                break
            if not isinstance(entry, dict) or not isinstance(entry.get("run_id"), str):
                continue
            run_id = validate_run_id(entry["run_id"])
            if self._runs_filter and run_id not in self._runs_filter:
                continue
            self._sync_run(run_id, entry)
            synced_now.append(run_id)

        with self._lock:
            self._connected = True
            self._last_sync_at = _utc_now_iso()
            self._runs_synced.update(synced_now)
        return {"runs": synced_now}

    def _sync_run(self, run_id: str, listing_entry: dict[str, Any]) -> None:
        enc_run = quote(run_id, safe="")
        inventory = self._client.get_json(f"{MIRROR_API_PREFIX}/runs/{enc_run}/manifest")

        upstream_mirror = inventory.get("mirror") if isinstance(inventory.get("mirror"), dict) else {}
        upstream_manifest = inventory.get("manifest") if isinstance(inventory.get("manifest"), dict) else {}
        upstream_state = str(upstream_mirror.get("state") or "").lower()
        upstream_status = str(upstream_manifest.get("status") or listing_entry.get("status") or "").lower()
        is_finished = upstream_state == "finished" or (
            not upstream_state and upstream_status in _TERMINAL_STATUSES
        )
        is_disconnected = upstream_state == "disconnected"

        files_map = inventory.get("files") if isinstance(inventory.get("files"), dict) else {}
        events_offset = int(inventory.get("events_offset") or 0)
        files_sig = tuple(
            sorted(
                (rel, str(meta.get("sha256", "")))
                for rel, meta in files_map.items()
                if isinstance(meta, dict)
            )
        )
        settled_key = ("finished" if is_finished else ("disconnected" if is_disconnected else "live"), events_offset, files_sig)
        if (is_finished or is_disconnected) and self._settled_signatures.get(run_id) == settled_key:
            self._forward_pending_commands(run_id)
            return
        self._settled_signatures.pop(run_id, None)

        source_run_dir = (
            inventory.get("upstream_run_dir")
            if isinstance(inventory.get("upstream_run_dir"), str) and inventory.get("upstream_run_dir")
            else None
        ) or (
            upstream_manifest.get("run_dir")
            if isinstance(upstream_manifest.get("run_dir"), str) and upstream_manifest.get("run_dir")
            else None
        ) or upstream_mirror.get("remote_run_dir")

        session_id = self._sessions.get(run_id)
        if session_id is None:
            reg = self._recorder.register_run(
                run_id,
                remote_host=upstream_mirror.get("remote_host") or urlsplit(self.source_url).hostname,
                remote_pid=upstream_mirror.get("remote_pid"),
                remote_run_dir=source_run_dir,
                checkpoints_policy=self._checkpoints,
            )
            session_id = reg["session_id"]
            self._sessions[run_id] = session_id
            # Prime local digest cache from recorder inventory.
            self._synced_files[run_id] = {
                rel: meta["sha256"]
                for rel, meta in reg.get("known_files", {}).items()
                if isinstance(meta, dict) and isinstance(meta.get("sha256"), str)
            }
        else:
            try:
                self._recorder.heartbeat(run_id, session_id=session_id)
            except MirrorConflictError:
                reg = self._recorder.register_run(
                    run_id,
                    remote_host=upstream_mirror.get("remote_host") or urlsplit(self.source_url).hostname,
                    remote_pid=upstream_mirror.get("remote_pid"),
                    remote_run_dir=source_run_dir,
                    checkpoints_policy=self._checkpoints,
                )
                session_id = reg["session_id"]
                self._sessions[run_id] = session_id

        known_local = self._synced_files.setdefault(run_id, {})

        # 0. Forward any locally queued control requests immediately so stop/checkpoint
        #    commands are never starved behind file syncs or large checkpoint downloads.
        self._forward_pending_commands(run_id)

        # 1. Sync metric catalogs BEFORE pulling events.jsonl (catalog-before-events invariant).
        deferred_any = False
        catalog_paths = sorted(p for p in files_map if p.startswith("metrics/catalog-"))
        for relpath in catalog_paths:
            if not self._sync_single_file(run_id, relpath, files_map[relpath], known_local, session_id):
                deferred_any = True

        # 2. Pull byte-exact events.jsonl slices.
        self._sync_events(run_id, inventory, session_id)

        # 3. Sync non-checkpoint state & preview/eval/bundle files in strict dependency order.
        non_ckpt_paths: list[str] = []
        for relpath in files_map:
            if relpath.startswith("metrics/catalog-"):
                continue
            if _is_checkpoint_file(relpath):
                continue
            if relpath in _BUNDLE_FILES and self._checkpoints == "none":
                continue
            non_ckpt_paths.append(relpath)
        non_ckpt_paths.sort(key=_sync_order_key)

        for relpath in non_ckpt_paths:
            if self._stop_event.is_set():
                return
            if not self._sync_single_file(run_id, relpath, files_map[relpath], known_local, session_id):
                deferred_any = True

        # 4. Sync committed checkpoints according to policy (`latest` / `all` / `bundle` / `none`).
        if self._checkpoints in ("latest", "all"):
            self._sync_checkpoints(run_id, inventory, known_local, session_id)

        # 5. Forward any locally queued control requests that arrived during this sync pass.
        self._forward_pending_commands(run_id)

        # 6. If upstream is finished or disconnected and fully caught up, release local lock cleanly.
        if is_finished and not deferred_any and session_id is not None:
            self._recorder.finish_run(
                run_id,
                session_id=session_id,
                status=upstream_status or "complete",
                reason="upstream_finished",
            )
            self._sessions.pop(run_id, None)
            self._settled_signatures[run_id] = settled_key
        elif is_disconnected and not deferred_any and session_id is not None:
            self._recorder.disconnect_run(
                run_id,
                session_id=session_id,
                reason="upstream_disconnected",
            )
            self._sessions.pop(run_id, None)
            self._settled_signatures[run_id] = settled_key

    def _sync_events(self, run_id: str, inventory: dict[str, Any], session_id: str | None) -> None:
        upstream_offset = int(inventory.get("events_offset") or 0)
        local_inv = self._recorder.run_inventory(run_id)
        local_offset = int(local_inv["events_offset"])
        enc_run = quote(run_id, safe="")

        while local_offset < upstream_offset and not self._stop_event.is_set():
            follow_flag = 1 if self._follow_events else 0
            path = (
                f"{MIRROR_API_PREFIX}/runs/{enc_run}/events"
                f"?offset={local_offset}&follow={follow_flag}&max_bytes={MAX_EVENT_BATCH_BYTES}"
            )
            status, headers, body = self._client.request(
                "GET",
                path,
                headers={"Accept-Encoding": "gzip"},
            )
            if status in (401, 403):
                raise MirrorAuthError(f"Upstream mirror rejected authentication ({status})")
            if status == 204 or (status == 200 and not body):
                break
            if status != 200:
                raise MirrorProtocolError(f"Upstream events pull returned HTTP {status}", status_code=status)

            slice_offset = int(headers.get(HEADER_OFFSET.lower(), str(local_offset)))
            slice_sha = headers.get(HEADER_SHA256.lower())
            resp = self._recorder.append_events(
                run_id,
                body,
                offset=slice_offset,
                sha256=slice_sha,
                session_id=session_id,
            )
            with self._lock:
                self._bytes_downloaded += len(body)
            new_offset = int(resp["accepted_offset"])
            next_hdr = headers.get(HEADER_NEXT_OFFSET.lower())
            if new_offset <= local_offset:
                if next_hdr is not None and int(next_hdr) > local_offset:
                    local_offset = int(next_hdr)
                else:
                    break
            else:
                local_offset = new_offset

    def _sync_single_file(
        self,
        run_id: str,
        relpath: str,
        meta: Any,
        known_local: dict[str, str],
        session_id: str | None,
    ) -> bool:
        try:
            canonical = validate_relative_path(relpath)
        except MirrorProtocolError:
            return True
        if not isinstance(meta, dict):
            return True
        expected_sha = meta.get("sha256")
        expected_size = meta.get("bytes")
        if not isinstance(expected_sha, str) or type(expected_size) is not int:
            return True
        if known_local.get(canonical) == expected_sha:
            return True

        try:
            if _is_binary_artifact(canonical, expected_size):
                self._download_artifact_resumable(
                    run_id,
                    canonical,
                    size=expected_size,
                    sha256=expected_sha,
                    session_id=session_id,
                )
                synced_sha = expected_sha
            else:
                raw, synced_sha = self._download_small_file(run_id, canonical, expected_sha=expected_sha)
                self._recorder.put_state_files(
                    run_id,
                    [{"path": canonical, "data": raw, "sha256": synced_sha}],
                    session_id=session_id,
                )
        except MirrorNotFoundError:
            # File was pruned or rotated on upstream between /manifest and /files (e.g. old preview).
            return False
        except MirrorConflictError as exc:
            if exc.code == "missing_artifacts" and _is_mutable_state_file(canonical):
                # Mutable index/manifest advanced concurrently to reference a newer artifact not yet
                # in our /manifest snapshot; defer cleanly to the next poll pass.
                return False
            raise

        known_local[canonical] = synced_sha
        return True

    def _download_small_file(self, run_id: str, relpath: str, *, expected_sha: str) -> tuple[bytes, str]:
        enc_run = quote(run_id, safe="")
        enc_file = quote(relpath, safe="/")
        path = f"{MIRROR_API_PREFIX}/runs/{enc_run}/files/{enc_file}"
        status, resp_headers, data = self._client.request("GET", path, headers={"Accept-Encoding": "gzip"})
        if status in (401, 403):
            raise MirrorAuthError(f"Upstream mirror rejected authentication ({status})")
        if status == 404:
            raise MirrorNotFoundError(f"Upstream file disappeared: {relpath}")
        if status != 200:
            raise MirrorProtocolError(f"Upstream GET {path} returned HTTP {status}", status_code=status)
        actual_sha = hashlib.sha256(data).hexdigest()
        resp_sha = resp_headers.get(HEADER_SHA256.lower())
        if isinstance(resp_sha, str) and resp_sha.strip():
            norm_resp_sha = resp_sha.strip().lower()
            if actual_sha != norm_resp_sha:
                raise MirrorProtocolError(
                    f"Downloaded file {relpath!r} transport SHA-256 mismatch: "
                    f"header {norm_resp_sha}, got {actual_sha}",
                    code="checksum_mismatch",
                )
            if actual_sha != expected_sha.lower() and not _is_mutable_state_file(relpath):
                raise MirrorProtocolError(
                    f"Downloaded file {relpath!r} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
                    code="checksum_mismatch",
                )
        elif actual_sha != expected_sha.lower():
            raise MirrorProtocolError(
                f"Downloaded file {relpath!r} SHA-256 mismatch: expected {expected_sha}, got {actual_sha}",
                code="checksum_mismatch",
            )
        with self._lock:
            self._bytes_downloaded += len(data)
        return data, actual_sha

    def _download_artifact_resumable(
        self,
        run_id: str,
        relpath: str,
        *,
        size: int,
        sha256: str,
        session_id: str | None,
        checkpoint_name: str | None = None,
        checkpoint_root: str | None = None,
    ) -> None:
        init_resp = self._recorder.init_artifact(
            run_id,
            path=relpath,
            size=size,
            sha256=sha256,
            checkpoint_name=checkpoint_name,
            checkpoint_root=checkpoint_root,
            session_id=session_id,
        )
        if init_resp.get("already_exists"):
            return

        upload_id = str(init_resp["upload_id"])
        offset = int(init_resp.get("received_bytes", 0))
        enc_run = quote(run_id, safe="")
        enc_file = quote(relpath, safe="/")
        path = f"{MIRROR_API_PREFIX}/runs/{enc_run}/files/{enc_file}"

        while offset < size and not self._stop_event.is_set():
            end_byte = min(size - 1, offset + self._chunk_size - 1)
            headers = {"Range": f"bytes={offset}-{end_byte}"}
            status, _, data = self._client.request("GET", path, headers=headers)
            if status in (401, 403):
                raise MirrorAuthError(f"Upstream mirror rejected authentication ({status})")
            if status == 404:
                raise MirrorNotFoundError(f"Upstream file disappeared: {relpath}")

            if status == 206:
                if not data:
                    raise MirrorProtocolError(f"Empty 206 Partial Content response for {relpath!r}")
                chunk = data
                chunk_offset = offset
            elif status == 200:
                # Server ignored Range and returned the full body.
                if len(data) != size:
                    raise MirrorProtocolError(
                        f"Full response size mismatch for {relpath!r}: expected {size}, got {len(data)}"
                    )
                chunk = data[offset:]
                chunk_offset = offset
            else:
                raise MirrorProtocolError(f"Upstream file range GET returned HTTP {status}", status_code=status)

            # Feed chunk in bounded slices so each append matches chunk_size.
            cursor = 0
            while cursor < len(chunk):
                piece = chunk[cursor : cursor + self._chunk_size]
                piece_sha = hashlib.sha256(piece).hexdigest()
                resp = self._recorder.append_artifact_chunk(
                    run_id,
                    upload_id,
                    piece,
                    offset=chunk_offset + cursor,
                    chunk_sha256=piece_sha,
                    session_id=session_id,
                )
                with self._lock:
                    self._bytes_downloaded += len(piece)
                offset = int(resp["received_bytes"])
                cursor += len(piece)

        if not self._stop_event.is_set():
            self._recorder.commit_artifact(run_id, upload_id, sha256=sha256, session_id=session_id)

    def _sync_checkpoints(
        self,
        run_id: str,
        inventory: dict[str, Any],
        known_local: dict[str, str],
        session_id: str | None,
    ) -> None:
        raw_ckpts = inventory.get("checkpoints")
        if not isinstance(raw_ckpts, list) or not raw_ckpts:
            return
        local_inv = self._recorder.run_inventory(run_id)
        local_committed = set(local_inv.get("committed_checkpoints", []))

        ordered = sorted(
            (c for c in raw_ckpts if isinstance(c, dict) and isinstance(c.get("name"), str)),
            key=lambda c: (c.get("step") if isinstance(c.get("step"), int) else -1, c["name"]),
        )
        if not ordered:
            return
        selected = [ordered[-1]] if self._checkpoints == "latest" else ordered

        for idx, ckpt in enumerate(selected):
            if self._stop_event.is_set():
                return
            ckpt_name = ckpt["name"]
            ckpt_root = ckpt.get("root") or "checkpoints"
            if ckpt_name in local_committed:
                continue
            ckpt_files = ckpt.get("files") if isinstance(ckpt.get("files"), dict) else {}
            if not ckpt_files:
                continue
            for relpath, meta in sorted(ckpt_files.items()):
                if self._stop_event.is_set():
                    return
                if not isinstance(meta, dict):
                    continue
                f_size = meta.get("bytes")
                f_sha = meta.get("sha256")
                if type(f_size) is not int or not isinstance(f_sha, str):
                    continue
                self._download_artifact_resumable(
                    run_id,
                    relpath,
                    size=f_size,
                    sha256=f_sha,
                    session_id=session_id,
                    checkpoint_name=ckpt_name,
                    checkpoint_root=ckpt_root,
                )
                known_local[relpath] = f_sha

            is_newest = idx == len(selected) - 1
            self._recorder.commit_checkpoint(
                run_id,
                ckpt_name,
                checkpoint_root=ckpt_root,
                update_latest=is_newest,
                session_id=session_id,
            )

    def _forward_pending_commands(self, run_id: str) -> None:
        pending = self._recorder.pending_commands(run_id)
        if not pending:
            return
        now = time.monotonic()
        enc_run = quote(run_id, safe="")
        for req in pending:
            req_id = req.get("request_id")
            if not isinstance(req_id, str):
                continue
            key = (run_id, req_id)
            last_sent = self._forwarded_commands.get(key)
            if last_sent is not None and (now - last_sent) < _COMMAND_RETRY_SECONDS:
                continue
            status, _ = self._client.post_json(f"{MIRROR_API_PREFIX}/runs/{enc_run}/commands", req)
            if status in (200, 201, 202, 409):
                self._forwarded_commands[key] = now
                with self._lock:
                    self._commands_forwarded += 1
