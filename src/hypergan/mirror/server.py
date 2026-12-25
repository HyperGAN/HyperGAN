"""Starlette / Uvicorn Mirror Server and co-launched Web Observatory for HyperGAN Mirror.

Exposes the authenticated `/api/mirror/v1/*` ingest (push) and downstream feed
(pull / `--from`) HTTP API backed by `RunRecorder`, plus optional co-launched
FoldLiteDB `Projector`, `MirrorFollower`, and loopback Web Observatory (`--view`).

Strictly Torch-free (uses existing `hypergan[web]` deps: `starlette` and `uvicorn`).
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
import gzip
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
from typing import Any
import webbrowser
import zlib

from .follower import MirrorFollower
from .protocol import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MIRROR_PORT,
    DEFAULT_VIEWER_PORT,
    HEADER_CHUNK_SHA256,
    HEADER_NEXT_OFFSET,
    HEADER_OFFSET,
    HEADER_PROTOCOL_VERSION,
    HEADER_SESSION,
    HEADER_SHA256,
    HEADER_TOTAL_BYTES,
    MAX_EVENT_BATCH_BYTES,
    MAX_EVENT_REQUEST_BYTES,
    MAX_STATE_FILE_BYTES,
    MIRROR_API_PREFIX,
    MIRROR_PROTOCOL_VERSION,
    VALID_AUTH_MODES,
    MirrorAuthError,
    MirrorNotFoundError,
    MirrorPayloadTooLargeError,
    MirrorProtocolError,
    MirrorServerConfig,
    build_error_payload,
    is_loopback_host,
    resolve_mirror_token,
    validate_run_id,
    verify_bearer_token,
)
from .recorder import RunRecorder

__all__ = ["create_mirror_app", "MirrorServer", "serve_mirror"]

_MAX_SMALL_JSON_BYTES = 256 * 1024
_MAX_STATE_REQUEST_BYTES = max(32 * 1024 * 1024, MAX_STATE_FILE_BYTES * 2)
_MAX_CHUNK_REQUEST_BYTES = max(DEFAULT_CHUNK_SIZE * 4, MAX_EVENT_REQUEST_BYTES)
_FILE_STREAM_CHUNK_BYTES = 256 * 1024
_MAX_GZIP_FILE_BYTES = 4 * 1024 * 1024
_INT_RE = re.compile(r"^[0-9]+\Z")
_RANGE_RE = re.compile(r"^bytes=([0-9]*)-([0-9]*)\Z")

_TEXT_GZIP_MEDIA_TYPES = frozenset(
    {
        "application/json",
        "application/x-ndjson",
        "text/plain; charset=utf-8",
        "text/markdown; charset=utf-8",
        "text/csv; charset=utf-8",
    }
)


class _RangeNotSatisfiableError(Exception):
    def __init__(self, file_size: int) -> None:
        super().__init__(f"Requested byte range not satisfiable for size {file_size}")
        self.file_size = file_size


def _require_mirror_web() -> None:
    from ..web_launch import require_web

    require_web()


def _decompress_gzip_bounded(data: bytes, max_bytes: int) -> bytes:
    """Decompress gzip payload incrementally while strictly enforcing max_bytes (anti-gzip-bomb)."""
    if not data:
        return b""
    out = bytearray()
    remaining = memoryview(data)
    while remaining:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        budget = max_bytes - len(out) + 1
        try:
            chunk = decompressor.decompress(remaining, budget)
            if len(out) + len(chunk) > max_bytes or decompressor.unconsumed_tail:
                raise MirrorPayloadTooLargeError(
                    f"Decompressed payload exceeds {max_bytes} bytes",
                    details={"max_bytes": max_bytes},
                )
            out.extend(chunk)
            tail = decompressor.flush(max_bytes - len(out) + 1)
            if len(out) + len(tail) > max_bytes:
                raise MirrorPayloadTooLargeError(
                    f"Decompressed payload exceeds {max_bytes} bytes",
                    details={"max_bytes": max_bytes},
                )
            out.extend(tail)
            if not decompressor.eof:
                raise MirrorProtocolError("Truncated gzip request payload", code="invalid_encoding")
            remaining = memoryview(decompressor.unused_data)
        except zlib.error as exc:
            raise MirrorProtocolError(f"Invalid gzip request payload: {exc}", code="invalid_encoding") from exc
    return bytes(out)


async def _read_bounded_body(request: Any, max_bytes: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None and _INT_RE.fullmatch(content_length.strip()):
        if int(content_length.strip()) > max_bytes:
            raise MirrorPayloadTooLargeError(
                f"Request body exceeds {max_bytes} bytes",
                details={"max_bytes": max_bytes},
            )
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > max_bytes:
            raise MirrorPayloadTooLargeError(
                f"Request body exceeds {max_bytes} bytes",
                details={"max_bytes": max_bytes},
            )
        buf.extend(chunk)
    return bytes(buf)


async def _read_json_object(
    request: Any,
    *,
    max_bytes: int = _MAX_SMALL_JSON_BYTES,
    allow_empty: bool = False,
    allow_gzip: bool = False,
) -> dict[str, Any]:
    raw = await _read_bounded_body(request, max_bytes)
    encoding = (request.headers.get("content-encoding") or "").strip().lower()
    if encoding in ("", "identity"):
        pass
    elif encoding == "gzip" and allow_gzip:
        raw = await asyncio.to_thread(_decompress_gzip_bounded, raw, max_bytes)
    else:
        raise MirrorProtocolError(f"Unsupported Content-Encoding: {encoding!r}", code="invalid_encoding")

    if not raw or not raw.strip():
        if allow_empty:
            return {}
        raise MirrorProtocolError("Expected non-empty JSON object body", code="invalid_json")
    try:
        loaded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise MirrorProtocolError(f"Invalid JSON request body: {exc}", code="invalid_json") from exc
    if not isinstance(loaded, dict):
        raise MirrorProtocolError("Request body must be a JSON object", code="invalid_json")
    proto_ver = loaded.get("protocol_version")
    if proto_ver is not None and proto_ver != MIRROR_PROTOCOL_VERSION:
        raise MirrorProtocolError(
            f"Unsupported mirror protocol_version {proto_ver!r} (expected {MIRROR_PROTOCOL_VERSION})",
            code="unsupported_protocol_version",
        )
    return loaded


def _parse_optional_lease_seconds(raw: Any) -> float | None:
    if raw is None:
        return None
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(raw)
        or raw <= 0.0
    ):
        raise MirrorProtocolError(
            f"lease_seconds must be a positive finite number, got {raw!r}",
            code="invalid_parameter",
        )
    return float(raw)


def _parse_nonneg_int(raw: str | None, *, label: str, required: bool = True, default: int = 0) -> int:
    if raw is None or not raw.strip():
        if required:
            raise MirrorProtocolError(f"Missing required integer {label}", code="invalid_parameter")
        return default
    cleaned = raw.strip()
    if not _INT_RE.fullmatch(cleaned):
        raise MirrorProtocolError(f"{label} must be a nonnegative integer, got {raw!r}", code="invalid_parameter")
    return int(cleaned)


def _accepts_gzip(request: Any) -> bool:
    raw = request.headers.get("accept-encoding") or ""
    for part in raw.split(","):
        token = part.split(";", 1)[0].strip().lower()
        if token == "gzip":
            # Respect explicit q=0 rejection.
            params = part.split(";")[1:]
            rejected = any(
                p.strip().lower().replace(" ", "") in ("q=0", "q=0.0", "q=0.00", "q=0.000")
                for p in params
            )
            if not rejected:
                return True
    return False


def _open_regular_nofollow(path: Path) -> tuple[Any, int]:
    """Open a regular non-symlink file safely (eliminating symlink TOCTOU) and return (fileobj, size)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise MirrorNotFoundError(f"File not found or inaccessible: {path.name!r}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MirrorProtocolError(f"Requested file is not a regular file: {path.name!r}")
        return os.fdopen(fd, "rb"), st.st_size
    except BaseException:
        os.close(fd)
        raise


def _guess_media_type(path: Path) -> str:
    lower = path.name.lower()
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".jsonl"):
        return "application/x-ndjson"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith((".txt", ".sha256", ".log")):
        return "text/plain; charset=utf-8"
    if lower.endswith(".md"):
        return "text/markdown; charset=utf-8"
    if lower.endswith(".csv"):
        return "text/csv; charset=utf-8"
    return "application/octet-stream"


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    cleaned = range_header.strip()
    if "," in cleaned:
        raise _RangeNotSatisfiableError(file_size)
    match = _RANGE_RE.fullmatch(cleaned)
    if match is None or file_size <= 0:
        raise _RangeNotSatisfiableError(file_size)
    start_str, end_str = match.group(1), match.group(2)
    if not start_str and not end_str:
        raise _RangeNotSatisfiableError(file_size)
    if not start_str:
        suffix = int(end_str)
        if suffix <= 0:
            raise _RangeNotSatisfiableError(file_size)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
        if start >= file_size or start > end:
            raise _RangeNotSatisfiableError(file_size)
        end = min(end, file_size - 1)
    return start, end


def _format_host_url(host: str, port: int) -> str:
    cleaned = host.strip()
    if cleaned in ("0.0.0.0", ""):
        display = "127.0.0.1"
    elif cleaned in ("::", "[::]"):
        display = "[::1]"
    elif ":" in cleaned and not cleaned.startswith("["):
        display = f"[{cleaned}]"
    else:
        display = cleaned
    return f"http://{display}:{port}"


def _bind_tcp_socket(host: str, port: int) -> socket.socket:
    """Bind an IPv4 or IPv6 TCP socket cleanly, reporting occupied-port ownership."""
    if type(port) is not int or not (0 <= port <= 65535):
        raise MirrorProtocolError(f"Port must be in 0..65535, got {port!r}")
    bind_host = host.strip()
    if bind_host.startswith("[") and bind_host.endswith("]"):
        bind_host = bind_host[1:-1]

    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    listener = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        elif sys.platform.startswith("linux"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((bind_host, port))
        listener.listen(128)
        return listener
    except OSError as exc:
        listener.close()
        if port == 0:
            raise
        from ..web_autostart import get_port_owner

        owner = get_port_owner(port)
        if owner:
            pid, comm = owner
            raise OSError(
                f"Port {port} on {host!r} is already in use by PID {pid} ({comm}); "
                "choose another --port or stop the conflicting process"
            ) from exc
        raise OSError(
            f"Port {port} on {host!r} is already in use; "
            "choose another --port or stop the conflicting process"
        ) from exc
    except BaseException:
        listener.close()
        raise


def create_mirror_app(
    recorder: RunRecorder,
    *,
    auth: str = "token",
    token: str | None = None,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    lease_reap_interval: float = 2.0,
    event_follow_timeout: float = 5.0,
    close_recorder_on_shutdown: bool = True,
) -> Any:
    """Build the Starlette ASGI application serving `/api/mirror/v1/*` ingest and feed routes."""
    _require_mirror_web()
    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from starlette.middleware import Middleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    if not isinstance(recorder, RunRecorder):
        raise MirrorProtocolError("create_mirror_app requires a RunRecorder instance")
    if auth not in VALID_AUTH_MODES:
        raise MirrorProtocolError(f"auth must be one of {', '.join(VALID_AUTH_MODES)}, got {auth!r}")

    expected_token: str | None = None
    if auth == "token":
        if not isinstance(token, str) or not token.strip():
            raise MirrorAuthError("auth='token' requires a non-empty bearer token")
        expected_token = token.strip()

    # If the caller kept the default lease_seconds (30.0) while configuring a shorter
    # lease on RunRecorder (e.g. in tests), honor recorder.lease_seconds cleanly.
    effective_lease = (
        recorder.lease_seconds
        if lease_seconds == DEFAULT_LEASE_SECONDS and recorder.lease_seconds != DEFAULT_LEASE_SECONDS
        else float(lease_seconds)
    )
    if effective_lease <= 0.0:
        raise MirrorProtocolError("lease_seconds must be positive")
    reap_interval = min(float(lease_reap_interval), max(0.05, effective_lease / 4.0))
    follow_timeout = max(0.05, float(event_follow_timeout))

    waiters_lock = threading.Lock()
    follow_waiters: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
    shutdown_event: asyncio.Event | None = None
    shutdown_loop: asyncio.AbstractEventLoop | None = None

    def _wake_follow_waiters(run_id: str) -> None:
        with waiters_lock:
            targets = list(follow_waiters.get(run_id, ()))
            if run_id != "*":
                targets.extend(follow_waiters.get("*", ()))
        for loop, ev in targets:
            try:
                loop.call_soon_threadsafe(ev.set)
            except RuntimeError:
                pass

    def _register_waiter(run_id: str) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        entry = (loop, ev)
        with waiters_lock:
            follow_waiters.setdefault(run_id, set()).add(entry)
        return entry

    def _unregister_waiter(run_id: str, entry: tuple[asyncio.AbstractEventLoop, asyncio.Event]) -> None:
        with waiters_lock:
            bucket = follow_waiters.get(run_id)
            if bucket is not None:
                bucket.discard(entry)
                if not bucket:
                    follow_waiters.pop(run_id, None)

    prev_on_update: Callable[[str], None] | None = None

    def _chained_on_update(run_id: str) -> None:
        _wake_follow_waiters(run_id)
        if prev_on_update is not None:
            try:
                prev_on_update(run_id)
            except Exception:
                pass

    class _MirrorSecurityMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return

            path: str = scope.get("path", "")
            headers_map: dict[str, str] = {}
            has_origin = False
            for raw_k, raw_v in scope.get("headers", ()):
                key = raw_k.decode("latin-1").lower()
                if key == "origin":
                    has_origin = True
                headers_map[key] = raw_v.decode("latin-1")

            def _defensive_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
                merged = {
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    HEADER_PROTOCOL_VERSION: str(MIRROR_PROTOCOL_VERSION),
                }
                if extra:
                    merged.update(extra)
                return merged

            if path.startswith(MIRROR_API_PREFIX):
                # Reject ANY browser cross-site / Origin-bearing request on Mirror API.
                if has_origin:
                    resp = JSONResponse(
                        build_error_payload(
                            "Requests carrying a browser Origin header are forbidden on Mirror API",
                            code="origin_forbidden",
                        ),
                        status_code=403,
                        headers=_defensive_headers(),
                    )
                    await resp(scope, receive, send)
                    return

                is_health = path == f"{MIRROR_API_PREFIX}/health"
                if auth == "token" and not is_health:
                    if not verify_bearer_token(headers_map.get("authorization"), expected_token):
                        err = MirrorAuthError("Valid Bearer token required")
                        resp = JSONResponse(
                            err.to_payload(),
                            status_code=err.status_code,
                            headers=_defensive_headers({"WWW-Authenticate": "Bearer"}),
                        )
                        await resp(scope, receive, send)
                        return

            async def wrapped_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.start":
                    raw_headers = list(message.get("headers", []))
                    present = {k.lower() for k, _ in raw_headers}
                    if b"cache-control" not in present:
                        raw_headers.append((b"cache-control", b"no-store"))
                    if b"x-content-type-options" not in present:
                        raw_headers.append((b"x-content-type-options", b"nosniff"))
                    ver_key = HEADER_PROTOCOL_VERSION.lower().encode("ascii")
                    if ver_key not in present:
                        raw_headers.append((ver_key, str(MIRROR_PROTOCOL_VERSION).encode("ascii")))
                    message = dict(message, headers=raw_headers)
                await send(message)

            await self.app(scope, receive, wrapped_send)

    @asynccontextmanager
    async def lifespan(starlette_app: Starlette):
        nonlocal prev_on_update, shutdown_event, shutdown_loop
        shutdown_loop = asyncio.get_running_loop()
        shutdown_event = asyncio.Event()
        starlette_app.state.shutdown_event = shutdown_event
        prev_on_update = recorder._on_update
        recorder._on_update = _chained_on_update

        async def _reap_loop() -> None:
            while not shutdown_event.is_set():
                try:
                    await asyncio.wait_for(shutdown_event.wait(), timeout=reap_interval)
                    break
                except asyncio.TimeoutError:
                    pass
                try:
                    await asyncio.to_thread(recorder.reap_expired_leases)
                except Exception:
                    pass

        reaper_task = asyncio.create_task(_reap_loop(), name="hypergan-mirror-lease-reaper")
        try:
            yield
        finally:
            shutdown_event.set()
            _wake_follow_waiters("*")
            with waiters_lock:
                all_waiters = [entry for bucket in follow_waiters.values() for entry in bucket]
            for loop, ev in all_waiters:
                try:
                    loop.call_soon_threadsafe(ev.set)
                except RuntimeError:
                    pass
            reaper_task.cancel()
            await asyncio.gather(reaper_task, return_exceptions=True)
            if recorder._on_update is _chained_on_update:
                recorder._on_update = prev_on_update
            if close_recorder_on_shutdown:
                await asyncio.to_thread(recorder.close)

    # ------------------------------------------------------------------
    # Ingest (Push) endpoints
    # ------------------------------------------------------------------

    async def health(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "protocol_version": MIRROR_PROTOCOL_VERSION,
                "auth_required": auth == "token",
            }
        )

    async def register_run(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=True)
        body_run_id = body.get("run_id")
        if body_run_id is not None and body_run_id != run_id:
            raise MirrorProtocolError("Body run_id does not match URL run_id")
        raw_session_id = body.get("session_id")
        if raw_session_id is not None and (not isinstance(raw_session_id, str) or not raw_session_id.strip()):
            raise MirrorProtocolError("session_id must be a non-empty string", code="invalid_parameter")
        req_lease = _parse_optional_lease_seconds(body.get("lease_seconds"))
        eff_lease = effective_lease if req_lease is None else min(effective_lease, req_lease)
        result = await asyncio.to_thread(
            recorder.register_run,
            run_id,
            remote_host=body.get("remote_host"),
            remote_pid=body.get("remote_pid"),
            remote_run_dir=body.get("remote_run_dir"),
            lease_seconds=eff_lease,
            session_id=raw_session_id.strip() if isinstance(raw_session_id, str) else None,
            checkpoints_policy=body.get("checkpoints_policy") or "latest",
        )
        return JSONResponse(result)

    async def ingest_events(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        session_id = request.headers.get(HEADER_SESSION)
        offset = _parse_nonneg_int(request.headers.get(HEADER_OFFSET), label=HEADER_OFFSET, required=True)
        sha256 = request.headers.get(HEADER_SHA256)
        raw = await _read_bounded_body(request, MAX_EVENT_REQUEST_BYTES)
        encoding = (request.headers.get("content-encoding") or "").strip().lower()
        if encoding in ("", "identity"):
            payload = raw
        elif encoding == "gzip":
            payload = await asyncio.to_thread(_decompress_gzip_bounded, raw, MAX_EVENT_REQUEST_BYTES)
        else:
            raise MirrorProtocolError(f"Unsupported Content-Encoding: {encoding!r}", code="invalid_encoding")

        result = await asyncio.to_thread(
            recorder.append_events,
            run_id,
            payload,
            offset=offset,
            sha256=sha256,
            session_id=session_id,
        )
        return JSONResponse(result)

    async def put_state(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        session_id = request.headers.get(HEADER_SESSION)
        body = await _read_json_object(
            request,
            max_bytes=_MAX_STATE_REQUEST_BYTES,
            allow_empty=False,
            allow_gzip=True,
        )
        if "files" in body:
            files = body["files"]
        elif "path" in body:
            files = [body]
        else:
            raise MirrorProtocolError("State request must include 'files'", code="invalid_json")
        result = await asyncio.to_thread(
            recorder.put_state_files,
            run_id,
            files,
            session_id=session_id,
        )
        return JSONResponse(result)

    async def init_artifact(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        session_id = request.headers.get(HEADER_SESSION)
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=False)
        for field in ("path", "size", "sha256"):
            if field not in body:
                raise MirrorProtocolError(f"Missing required field {field!r}", code="invalid_json")
        result = await asyncio.to_thread(
            recorder.init_artifact,
            run_id,
            path=body["path"],
            size=body["size"],
            sha256=body["sha256"],
            checkpoint_name=body.get("checkpoint_name"),
            checkpoint_root=body.get("checkpoint_root"),
            session_id=session_id,
        )
        return JSONResponse(result)

    async def put_artifact_chunk(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        upload_id = request.path_params["upload_id"]
        session_id = request.headers.get(HEADER_SESSION)
        offset = _parse_nonneg_int(request.headers.get(HEADER_OFFSET), label=HEADER_OFFSET, required=True)
        chunk_sha = request.headers.get(HEADER_CHUNK_SHA256) or request.headers.get(HEADER_SHA256)
        chunk = await _read_bounded_body(request, _MAX_CHUNK_REQUEST_BYTES)
        result = await asyncio.to_thread(
            recorder.append_artifact_chunk,
            run_id,
            upload_id,
            chunk,
            offset=offset,
            chunk_sha256=chunk_sha,
            session_id=session_id,
        )
        return JSONResponse(result)

    async def commit_artifact(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        upload_id = request.path_params["upload_id"]
        session_id = request.headers.get(HEADER_SESSION)
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=True)
        result = await asyncio.to_thread(
            recorder.commit_artifact,
            run_id,
            upload_id,
            sha256=body.get("sha256"),
            session_id=session_id,
        )
        return JSONResponse(result)

    async def commit_checkpoint(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        ckpt_name = request.path_params["ckpt_name"]
        session_id = request.headers.get(HEADER_SESSION)
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=True)
        body_name = body.get("checkpoint_name")
        if body_name is not None and body_name != ckpt_name:
            raise MirrorProtocolError("Body checkpoint_name does not match URL checkpoint name")
        result = await asyncio.to_thread(
            recorder.commit_checkpoint,
            run_id,
            ckpt_name,
            checkpoint_root=body.get("checkpoint_root") or "checkpoints",
            update_latest=bool(body.get("update_latest", True)),
            latest=body.get("latest"),
            session_id=session_id,
        )
        return JSONResponse(result)

    async def heartbeat(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=True)
        session_id = request.headers.get(HEADER_SESSION) or body.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise MirrorProtocolError(f"Missing required {HEADER_SESSION} header", code="missing_session")
        req_lease = _parse_optional_lease_seconds(body.get("lease_seconds"))
        eff_lease = None if req_lease is None else min(effective_lease, req_lease)
        result = await asyncio.to_thread(
            recorder.heartbeat,
            run_id,
            session_id=session_id.strip(),
            lease_seconds=eff_lease,
        )
        return JSONResponse(result)

    async def finish_run(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=True)
        session_id = request.headers.get(HEADER_SESSION) or body.get("session_id")
        result = await asyncio.to_thread(
            recorder.finish_run,
            run_id,
            session_id=session_id.strip() if isinstance(session_id, str) and session_id.strip() else None,
            status=str(body.get("status") or "complete"),
            reason=body.get("reason"),
        )
        return JSONResponse(result)

    # ------------------------------------------------------------------
    # Downstream Feed (Pull / --from) endpoints
    # ------------------------------------------------------------------

    async def list_runs(request: Request) -> JSONResponse:
        runs = await asyncio.to_thread(recorder.list_runs)
        return JSONResponse({"protocol_version": MIRROR_PROTOCOL_VERSION, "runs": runs})

    async def run_manifest(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        inventory = await asyncio.to_thread(recorder.run_inventory, run_id)
        return JSONResponse(inventory)

    async def feed_events(request: Request) -> Response:
        run_id = validate_run_id(request.path_params["run_id"])
        offset = _parse_nonneg_int(
            request.query_params.get("offset"),
            label="offset",
            required=False,
            default=0,
        )
        raw_follow = (request.query_params.get("follow") or "0").strip().lower()
        if raw_follow in ("0", "false", ""):
            follow = False
        elif raw_follow in ("1", "true"):
            follow = True
        else:
            raise MirrorProtocolError("follow must be 0 or 1", code="invalid_parameter")

        max_bytes = _parse_nonneg_int(
            request.query_params.get("max_bytes"),
            label="max_bytes",
            required=False,
            default=MAX_EVENT_BATCH_BYTES,
        )
        if max_bytes < 1:
            raise MirrorProtocolError("max_bytes must be >= 1", code="invalid_parameter")
        max_bytes = min(max_bytes, MAX_EVENT_REQUEST_BYTES)

        wait_seconds = follow_timeout
        raw_wait = request.query_params.get("timeout")
        if raw_wait is not None and raw_wait.strip():
            try:
                parsed_wait = float(raw_wait)
            except ValueError as exc:
                raise MirrorProtocolError("timeout must be a finite number", code="invalid_parameter") from exc
            if not math.isfinite(parsed_wait) or parsed_wait < 0.0:
                raise MirrorProtocolError("timeout must be a finite nonnegative number", code="invalid_parameter")
            wait_seconds = min(follow_timeout, parsed_wait)

        if follow and wait_seconds > 0.0:
            entry = _register_waiter(run_id)
            _, waiter_ev = entry
            try:
                deadline = time.monotonic() + wait_seconds
                while True:
                    waiter_ev.clear()
                    ev_slice = await asyncio.to_thread(
                        recorder.read_events_slice,
                        run_id,
                        offset=offset,
                        max_bytes=max_bytes,
                    )
                    if ev_slice["data"]:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0 or (shutdown_event is not None and shutdown_event.is_set()):
                        break
                    if await request.is_disconnected():
                        break
                    try:
                        await asyncio.wait_for(waiter_ev.wait(), timeout=min(remaining, 0.5))
                    except asyncio.TimeoutError:
                        pass
            finally:
                _unregister_waiter(run_id, entry)
        else:
            ev_slice = await asyncio.to_thread(
                recorder.read_events_slice,
                run_id,
                offset=offset,
                max_bytes=max_bytes,
            )

        headers = {
            HEADER_OFFSET: str(ev_slice["offset"]),
            HEADER_NEXT_OFFSET: str(ev_slice["next_offset"]),
            HEADER_TOTAL_BYTES: str(ev_slice["total_bytes"]),
            HEADER_SHA256: str(ev_slice["sha256"]),
        }
        data: bytes = ev_slice["data"]
        if not data:
            return Response(status_code=204, headers=headers)

        if _accepts_gzip(request):
            compressed = await asyncio.to_thread(gzip.compress, data, 1)
            headers["Content-Encoding"] = "gzip"
            headers["Vary"] = "Accept-Encoding"
            return Response(compressed, status_code=200, media_type="application/x-ndjson", headers=headers)
        return Response(data, status_code=200, media_type="application/x-ndjson", headers=headers)

    async def feed_file(request: Request) -> Response:
        run_id = validate_run_id(request.path_params["run_id"])
        relpath = request.path_params["relpath"]
        target = await asyncio.to_thread(recorder.resolve_run_file, run_id, relpath)
        handle, file_size = await asyncio.to_thread(_open_regular_nofollow, target)
        media_type = _guess_media_type(target)
        range_header = request.headers.get("range")

        if range_header is not None:
            try:
                start, end = _parse_byte_range(range_header, file_size)
            except _RangeNotSatisfiableError:
                handle.close()
                return JSONResponse(
                    build_error_payload("Requested byte range not satisfiable", code="range_not_satisfiable"),
                    status_code=416,
                    headers={
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes */{file_size}",
                    },
                )
            length = end - start + 1

            async def stream_range():
                remaining = length
                try:
                    handle.seek(start)
                    while remaining > 0:
                        chunk = await asyncio.to_thread(handle.read, min(_FILE_STREAM_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk
                finally:
                    handle.close()

            return StreamingResponse(
                stream_range(),
                status_code=206,
                media_type=media_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Content-Length": str(length),
                },
            )

        if file_size <= _MAX_GZIP_FILE_BYTES:
            try:
                raw_bytes = await asyncio.to_thread(handle.read)
            finally:
                handle.close()
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if _accepts_gzip(request) and media_type in _TEXT_GZIP_MEDIA_TYPES:
                compressed = await asyncio.to_thread(gzip.compress, raw_bytes, 1)
                return Response(
                    compressed,
                    status_code=200,
                    media_type=media_type,
                    headers={
                        "Accept-Ranges": "bytes",
                        "Content-Encoding": "gzip",
                        "Vary": "Accept-Encoding",
                        HEADER_SHA256: actual_sha,
                    },
                )
            return Response(
                raw_bytes,
                status_code=200,
                media_type=media_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(len(raw_bytes)),
                    HEADER_SHA256: actual_sha,
                },
            )

        async def stream_full():
            try:
                while True:
                    chunk = await asyncio.to_thread(handle.read, _FILE_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    yield chunk
            finally:
                handle.close()

        return StreamingResponse(
            stream_full(),
            status_code=200,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Content-Length": str(file_size),
            },
        )

    async def enqueue_command(request: Request) -> JSONResponse:
        run_id = validate_run_id(request.path_params["run_id"])
        body = await _read_json_object(request, max_bytes=_MAX_SMALL_JSON_BYTES, allow_empty=False)
        receipt = await asyncio.to_thread(recorder.enqueue_command, run_id, body)
        return JSONResponse({"ok": True, "receipt": receipt}, status_code=202)

    async def handle_protocol_error(request: Request, exc: MirrorProtocolError) -> JSONResponse:
        return JSONResponse(
            exc.to_payload(),
            status_code=exc.status_code,
            headers={"Cache-Control": "no-store"},
        )

    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            build_error_payload(str(exc.detail), code=f"http_{exc.status_code}"),
            status_code=exc.status_code,
            headers={"Cache-Control": "no-store"},
        )

    prefix = MIRROR_API_PREFIX
    routes = [
        Route(f"{prefix}/health", health, methods=["GET"]),
        Route(f"{prefix}/runs", list_runs, methods=["GET"]),
        Route(f"{prefix}/runs/{{run_id}}/register", register_run, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/events", ingest_events, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/events", feed_events, methods=["GET"]),
        Route(f"{prefix}/runs/{{run_id}}/state", put_state, methods=["PUT"]),
        Route(f"{prefix}/runs/{{run_id}}/artifacts/init", init_artifact, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/artifacts/{{upload_id}}/chunk", put_artifact_chunk, methods=["PUT"]),
        Route(f"{prefix}/runs/{{run_id}}/artifacts/{{upload_id}}/commit", commit_artifact, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/checkpoints/{{ckpt_name}}/commit", commit_checkpoint, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/heartbeat", heartbeat, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/finish", finish_run, methods=["POST"]),
        Route(f"{prefix}/runs/{{run_id}}/manifest", run_manifest, methods=["GET"]),
        Route(f"{prefix}/runs/{{run_id}}/files/{{relpath:path}}", feed_file, methods=["GET"]),
        Route(f"{prefix}/runs/{{run_id}}/commands", enqueue_command, methods=["POST"]),
    ]

    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        middleware=[Middleware(_MirrorSecurityMiddleware)],
        exception_handlers={
            MirrorProtocolError: handle_protocol_error,
            StarletteHTTPException: handle_http_exception,
        },
    )
    app.state.recorder = recorder
    app.state.auth_mode = auth
    app.state.lease_seconds = effective_lease
    return app


class _EmbeddedUvicornServer:
    """Runs a Uvicorn ASGI server in a dedicated daemon thread with clean startup/shutdown hooks."""

    def __init__(self, app: Any, listener: socket.socket, *, host: str, port: int, name: str) -> None:
        import uvicorn

        self.app = app
        self.listener = listener
        self.host = host
        self.port = port
        self.name = name
        self.loop: asyncio.AbstractEventLoop | None = None
        self.error: BaseException | None = None
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None

        parent = self

        class _Server(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                return None

            async def startup(self, sockets: list[socket.socket] | None = None) -> None:
                parent.loop = asyncio.get_running_loop()
                await super().startup(sockets=sockets)
                parent._ready.set()

            async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
                sd = getattr(app.state, "shutdown_event", None)
                if sd is not None:
                    sd.set()
                await super().shutdown(sockets=sockets)

        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            access_log=False,
            log_level="warning",
            timeout_graceful_shutdown=1,
        )
        self._server = _Server(config)

    def start(self, timeout: float = 10.0) -> None:
        def _target() -> None:
            try:
                self._server.run(sockets=[self.listener])
            except BaseException as exc:
                self.error = exc
                self._ready.set()

        self._thread = threading.Thread(target=_target, name=self.name, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            self.stop(timeout=2.0)
            raise RuntimeError(f"Timed out starting {self.name} on {self.host}:{self.port}")
        if self.error is not None:
            raise RuntimeError(f"Failed to start {self.name}: {self.error}") from self.error

    def stop(self, timeout: float = 5.0) -> None:
        self._server.should_exit = True
        sd = getattr(self.app.state, "shutdown_event", None)
        if sd is not None and self.loop is not None:
            try:
                self.loop.call_soon_threadsafe(sd.set)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        try:
            self.listener.close()
        except OSError:
            pass


class MirrorServer:
    """Lifecycle manager for Mirror HTTP server + RunRecorder + optional Follower, Projector & Observatory."""

    def __init__(self, config: MirrorServerConfig) -> None:
        _require_mirror_web()
        self.config: MirrorServerConfig = config.validate()
        if (
            self.config.view
            and self.config.port != 0
            and self.config.view_port != 0
            and self.config.port == self.config.view_port
            and self.config.host == self.config.view_host
        ):
            raise MirrorProtocolError(
                f"Mirror port ({self.config.port}) and view_port ({self.config.view_port}) "
                "must differ when --view is enabled on the same host"
            )

        self.root: Path = Path(self.config.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

        explicit_or_env_token = resolve_mirror_token(
            token=self.config.token,
            token_file=self.config.token_file,
        )
        self._upstream_token: str | None = explicit_or_env_token
        self.token_generated: bool = False
        if self.config.auth == "token":
            if explicit_or_env_token is not None:
                self.token: str | None = explicit_or_env_token
            else:
                self.token = secrets.token_urlsafe(32)
                self.token_generated = True
        else:
            self.token = None

        max_upload_bytes = (
            int(self.config.max_upload_gb * (1024 ** 3))
            if self.config.max_upload_gb is not None
            else None
        )
        self.recorder = RunRecorder(
            self.root,
            lease_seconds=self.config.lease_seconds,
            max_upload_bytes=max_upload_bytes,
            on_update=self._on_recorder_update,
        )
        self.app = create_mirror_app(
            self.recorder,
            auth=self.config.auth,
            token=self.token,
            lease_seconds=self.config.lease_seconds,
            close_recorder_on_shutdown=False,
        )

        self.follower: MirrorFollower | None = None
        if self.config.source_url is not None:
            self.follower = MirrorFollower(
                self.config.source_url,
                self.recorder,
                token=self._upstream_token,
                ca_cert=self.config.ca_cert,
                cert_pin=self.config.cert_pin,
                runs=self.config.runs,
                checkpoints=self.config.checkpoints,
            )

        self._mirror_runner: _EmbeddedUvicornServer | None = None
        self._view_runner: _EmbeddedUvicornServer | None = None
        self._view_app: Any = None
        self._view_session: Any = None
        self._view_tempdir: tempfile.TemporaryDirectory[str] | None = None
        self.view_session_file: Path | None = None

        self._project_stop = threading.Event()
        self._project_wakeup = threading.Event()
        self._project_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._started = False
        self._lock = threading.Lock()

        self.bound_port: int | None = None
        self.bound_view_port: int | None = None
        self.url: str | None = None
        self.view_url: str | None = None
        self.view_browser_url: str | None = None
        self.view_auth_mode: str | None = None

    def _on_recorder_update(self, run_id: str) -> None:
        self._project_wakeup.set()
        view_app = self._view_app
        view_runner = self._view_runner
        if view_app is not None and view_runner is not None and view_runner.loop is not None:
            registry = getattr(view_app.state, "registry", None)
            if registry is not None:
                try:
                    view_runner.loop.call_soon_threadsafe(registry.wake_run, run_id)
                except RuntimeError:
                    pass

    def _start_projector(self) -> None:
        if not self.config.project:
            return
        from ..web_autostart import Projector

        self._project_stop.clear()
        self._project_wakeup.clear()

        def _loop() -> None:
            projector = Projector(self.root, poll_interval=0.25)
            while not self._project_stop.is_set():
                if (self.root / ".stop_projector").exists():
                    break
                self._project_wakeup.clear()
                try:
                    projected = projector.poll_once()
                    if projected:
                        view_app = self._view_app
                        view_runner = self._view_runner
                        if view_app is not None and view_runner is not None and view_runner.loop is not None:
                            registry = getattr(view_app.state, "registry", None)
                            if registry is not None:
                                for run_dir in projected:
                                    try:
                                        view_runner.loop.call_soon_threadsafe(registry.wake_run, run_dir.name)
                                    except RuntimeError:
                                        pass
                except Exception:
                    pass
                self._project_wakeup.wait(timeout=0.25)

        self._project_thread = threading.Thread(
            target=_loop,
            name="hypergan-mirror-projector",
            daemon=True,
        )
        self._project_thread.start()

    def _start_viewer(self) -> None:
        if not self.config.view:
            return
        from ..web_server import _quiet_send_deadline, create_app
        from ..web_session import LocalSession

        logging.getLogger("uvicorn.error").addFilter(_quiet_send_deadline)
        view_listener = _bind_tcp_socket(self.config.view_host, self.config.view_port)
        try:
            bound_view_port = view_listener.getsockname()[1]
            effective_view_auth = self.config.view_auth or (
                "none" if is_loopback_host(self.config.view_host) else "token"
            )
            session = LocalSession(
                bound_view_port,
                host=self.config.view_host,
                auth=effective_view_auth,
                public_origin=self.config.public_origin,
            )
            self._view_session = session
            self.view_auth_mode = effective_view_auth
            if effective_view_auth == "token":
                self._view_tempdir = tempfile.TemporaryDirectory(prefix="hypergan-mirror-viewer-")
                cred_path = Path(self._view_tempdir.name) / "session.json"
                session.write_credentials(cred_path)
                self.view_session_file = cred_path

            view_app = create_app(self.root, session)
            self._view_app = view_app
            runner = _EmbeddedUvicornServer(
                view_app,
                view_listener,
                host=self.config.view_host,
                port=bound_view_port,
                name="hypergan-mirror-observatory",
            )
            runner.start()
            self._view_runner = runner
            self.bound_view_port = bound_view_port
            self.view_url = session.origin
            self.view_browser_url = session.browser_origin
        except BaseException:
            try:
                view_listener.close()
            except OSError:
                pass
            raise

    def start(self) -> MirrorServer:
        """Bind sockets and start the Mirror server, optional projector, follower, and Observatory."""
        with self._lock:
            if self._started:
                return self
            self._stop_event.clear()
            mirror_listener = _bind_tcp_socket(self.config.host, self.config.port)
            try:
                bound_port = mirror_listener.getsockname()[1]
                self.bound_port = bound_port
                self.url = _format_host_url(self.config.host, bound_port)
                runner = _EmbeddedUvicornServer(
                    self.app,
                    mirror_listener,
                    host=self.config.host,
                    port=bound_port,
                    name="hypergan-mirror-server",
                )
                runner.start()
                self._mirror_runner = runner
                self._start_projector()
                if self.follower is not None:
                    self.follower.start()
                if self.config.view:
                    self._start_viewer()
                self._started = True
                return self
            except BaseException:
                try:
                    mirror_listener.close()
                except OSError:
                    pass
                self.stop()
                raise

    def stop(self) -> None:
        """Stop all MirrorServer subsystems cleanly and release `.run.lock` handles."""
        with self._lock:
            self._stop_event.set()
            self._project_stop.set()
            self._project_wakeup.set()

            if self.follower is not None:
                try:
                    self.follower.stop(timeout=5.0)
                except Exception:
                    pass

            if self._view_runner is not None:
                try:
                    self._view_runner.stop(timeout=5.0)
                except Exception:
                    pass
                self._view_runner = None
            self._view_app = None

            if self._mirror_runner is not None:
                try:
                    self._mirror_runner.stop(timeout=5.0)
                except Exception:
                    pass
                self._mirror_runner = None

            if self._project_thread is not None and self._project_thread.is_alive():
                self._project_thread.join(timeout=3.0)
            self._project_thread = None

            try:
                self.recorder.close()
            except Exception:
                pass

            if self._view_tempdir is not None:
                try:
                    self._view_tempdir.cleanup()
                except Exception:
                    pass
                self._view_tempdir = None
            self.view_session_file = None
            self._started = False

    def __enter__(self) -> MirrorServer:
        return self.start()

    def __exit__(self, *unused: object) -> None:
        self.stop()

    def startup_info(self, *, include_generated_token: bool = True) -> dict[str, Any]:
        """Return structured startup metadata (only includes auto-generated token if requested)."""
        info: dict[str, Any] = {
            "protocol_version": MIRROR_PROTOCOL_VERSION,
            "url": self.url,
            "host": self.config.host,
            "port": self.bound_port if self.bound_port is not None else self.config.port,
            "root": str(self.root),
            "auth": self.config.auth,
            "token_generated": self.token_generated,
            "project": self.config.project,
            "lease_seconds": self.config.lease_seconds,
        }
        if include_generated_token and self.token_generated and self.token is not None:
            info["token"] = self.token
        if self.config.view:
            info["view_url"] = self.view_url
            info["view_browser_url"] = self.view_browser_url
            info["view_auth"] = self.view_auth_mode
            if self.view_session_file is not None:
                info["view_session_file"] = str(self.view_session_file)
        if self.config.source_url is not None:
            info["source_url"] = self.config.source_url
            info["checkpoints"] = self.config.checkpoints
            if self.config.runs:
                info["runs"] = list(self.config.runs)
        return info

    def serve_forever(self) -> None:
        """Start and block until stopped via `stop()`, Ctrl-C, or SIGTERM."""
        self.start()
        try:
            while not self._stop_event.wait(timeout=0.5):
                if self._mirror_runner is not None and self._mirror_runner.error is not None:
                    raise self._mirror_runner.error
                if self._view_runner is not None and self._view_runner.error is not None:
                    raise self._view_runner.error
        finally:
            self.stop()


def _format_startup_banner(info: dict[str, Any]) -> str:
    lines = [
        f"HyperGAN Mirror listening on {info['url']} (bind {info['host']}:{info['port']})",
        f"  Runs root:  {info['root']}",
        f"  Auth mode:  {info['auth']}",
    ]
    if info.get("token_generated") and info.get("token"):
        lines.append(f"  Token (generated once): {info['token']}")
        lines.append(f"  Remote setup: export HYPERGAN_MIRROR_TOKEN={info['token']}")
    if info.get("source_url"):
        lines.append(f"  Following:  {info['source_url']} (checkpoints={info.get('checkpoints', 'latest')})")
    if info.get("view_url"):
        lines.append(f"  Observatory: {info['view_url']} (auth={info.get('view_auth')})")
        if info.get("view_session_file"):
            lines.append(f"  Viewer credentials: {info['view_session_file']}")
    lines.append(f"  Master CLI: hypergan train <config.toml> --mirror {info['url']}")
    return "\n".join(lines)


def serve_mirror(
    config: MirrorServerConfig | None = None,
    *,
    root: str = "runs",
    host: str = "127.0.0.1",
    port: int = DEFAULT_MIRROR_PORT,
    auth: str = "token",
    token: str | None = None,
    token_file: str | None = None,
    view: bool = False,
    view_host: str = "127.0.0.1",
    view_port: int = DEFAULT_VIEWER_PORT,
    view_auth: str | None = None,
    public_origin: str | None = None,
    open_browser: bool = False,
    source_url: str | None = None,
    runs: Sequence[str] = (),
    checkpoints: str = "latest",
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    max_upload_gb: float | None = None,
    project: bool = True,
    json_output: bool = False,
    ca_cert: str | None = None,
    cert_pin: str | None = None,
) -> int:
    """Launch a foreground MirrorServer until Ctrl-C / SIGTERM, returning 0 on clean exit."""
    _require_mirror_web()
    if config is None:
        config = MirrorServerConfig(
            root=str(root),
            host=host,
            port=port,
            auth=auth,
            token=token,
            token_file=token_file,
            view=view,
            view_host=view_host,
            view_port=view_port,
            view_auth=view_auth,
            public_origin=public_origin,
            open_browser=open_browser,
            source_url=source_url,
            runs=tuple(runs),
            checkpoints=checkpoints,
            lease_seconds=lease_seconds,
            max_upload_gb=max_upload_gb,
            project=project,
            json_output=json_output,
            ca_cert=ca_cert,
            cert_pin=cert_pin,
        )
    validated = config.validate()
    server = MirrorServer(validated)

    is_main_thread = threading.current_thread() is threading.main_thread()
    previous_sigint = signal.getsignal(signal.SIGINT) if is_main_thread else None
    previous_sigterm = signal.getsignal(signal.SIGTERM) if is_main_thread else None

    def _handle_stop(signum: int, frame: Any) -> None:
        server._stop_event.set()

    if is_main_thread:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

    try:
        server.start()
        info = server.startup_info(include_generated_token=True)
        if validated.json_output:
            print(json.dumps(info, sort_keys=False), flush=True)
        else:
            print(_format_startup_banner(info), flush=True)

        if validated.view and validated.open_browser and server.view_browser_url:
            webbrowser.open(server.view_browser_url)

        while not server._stop_event.wait(timeout=0.5):
            if server._mirror_runner is not None and server._mirror_runner.error is not None:
                raise server._mirror_runner.error
            if server._view_runner is not None and server._view_runner.error is not None:
                raise server._view_runner.error
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        if is_main_thread:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
    return 0
