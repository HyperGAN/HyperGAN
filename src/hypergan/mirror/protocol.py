"""Wire protocol constants, frozen configs, validation, TLS pinning, and envelopes for HyperGAN Mirror.

Strictly Python standard library only (zero torch, starlette, uvicorn, or optional
dependencies). Shared across Master uplink (MirrorPublisher), Mirror server
(MirrorServer), local materializer (RunRecorder), and downstream puller
(MirrorFollower).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import hmac
import http.client
import ipaddress
import math
import os
from pathlib import Path, PurePosixPath
import re
import ssl
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..ports import DEFAULT_MIRROR_PORT, DEFAULT_VIEWER_PORT

__all__ = [
    "MIRROR_PROTOCOL_VERSION",
    "MIRROR_API_PREFIX",
    "DEFAULT_MIRROR_PORT",
    "DEFAULT_VIEWER_PORT",
    "MIRROR_TOKEN_ENV",
    "MIRROR_URL_ENV",
    "MIRROR_CERT_PIN_ENV",
    "MIRROR_STATE_FILE",
    "MIRROR_ROOT_MARKER",
    "CHECKPOINT_POLICIES",
    "VALID_AUTH_MODES",
    "MIRROR_STATES",
    "DEFAULT_LEASE_SECONDS",
    "DEFAULT_HEARTBEAT_INTERVAL",
    "DEFAULT_CHUNK_SIZE",
    "MAX_EVENT_BATCH_BYTES",
    "MAX_EVENT_REQUEST_BYTES",
    "MAX_STATE_FILE_BYTES",
    "DEFAULT_DRAIN_TIMEOUT",
    "HEADER_SESSION",
    "HEADER_OFFSET",
    "HEADER_NEXT_OFFSET",
    "HEADER_TOTAL_BYTES",
    "HEADER_SHA256",
    "HEADER_CHUNK_SHA256",
    "HEADER_PROTOCOL_VERSION",
    "EMPTY_SHA256",
    "MirrorProtocolError",
    "MirrorAuthError",
    "MirrorNotFoundError",
    "MirrorConflictError",
    "MirrorPayloadTooLargeError",
    "MirrorConfig",
    "MirrorServerConfig",
    "PinnedHTTPSConnection",
    "validate_mirror_config",
    "validate_mirror_server_config",
    "validate_mirror_url",
    "validate_run_id",
    "validate_checkpoint_name",
    "validate_relative_path",
    "safe_resolve_under",
    "is_loopback_host",
    "resolve_mirror_token",
    "verify_bearer_token",
    "normalize_cert_pin",
    "build_ssl_context",
    "verify_cert_pin",
    "rewrite_remote_paths",
    "build_register_request",
    "build_register_response",
    "build_events_response",
    "build_events_conflict_payload",
    "build_state_request",
    "build_state_response",
    "build_missing_artifacts_payload",
    "build_artifact_init_request",
    "build_artifact_init_response",
    "build_checkpoint_commit_request",
    "build_heartbeat_response",
    "build_finish_request",
    "build_error_payload",
]

# ---------------------------------------------------------------------------
# Frozen protocol constants
# ---------------------------------------------------------------------------

MIRROR_PROTOCOL_VERSION: int = 1
MIRROR_API_PREFIX: str = "/api/mirror/v1"

MIRROR_TOKEN_ENV: str = "HYPERGAN_MIRROR_TOKEN"
MIRROR_URL_ENV: str = "HYPERGAN_MIRROR_URL"
MIRROR_CERT_PIN_ENV: str = "HYPERGAN_MIRROR_CERT_PIN"

MIRROR_STATE_FILE: str = "mirror.json"
MIRROR_ROOT_MARKER: str = ".hypergan-mirror-root"

CHECKPOINT_POLICIES: tuple[str, ...] = ("latest", "all", "bundle", "none")
VALID_AUTH_MODES: tuple[str, ...] = ("token", "none")
MIRROR_STATES: tuple[str, ...] = ("live", "disconnected", "finished")

DEFAULT_LEASE_SECONDS: float = 30.0
DEFAULT_HEARTBEAT_INTERVAL: float = 5.0
DEFAULT_CHUNK_SIZE: int = 2 * 1024 * 1024  # 2 MiB
MAX_EVENT_BATCH_BYTES: int = 256 * 1024  # 256 KiB target publisher batch size
MAX_EVENT_REQUEST_BYTES: int = 8 * 1024 * 1024  # 8 MiB hard per-request cap (allows oversized single rows)
MAX_STATE_FILE_BYTES: int = 16 * 1024 * 1024  # 16 MiB (matches PREVIEW_INDEX_BYTES / MAX_METADATA_BYTES)
DEFAULT_DRAIN_TIMEOUT: float = 30.0

HEADER_SESSION: str = "X-HyperGAN-Session"
HEADER_OFFSET: str = "X-HyperGAN-Offset"
HEADER_NEXT_OFFSET: str = "X-HyperGAN-Next-Offset"
HEADER_TOTAL_BYTES: str = "X-HyperGAN-Total-Bytes"
HEADER_SHA256: str = "X-HyperGAN-SHA256"
HEADER_CHUNK_SHA256: str = "X-HyperGAN-Chunk-SHA256"
HEADER_PROTOCOL_VERSION: str = "X-HyperGAN-Mirror-Version"

EMPTY_SHA256: str = hashlib.sha256(b"").hexdigest()

_MAX_TOKEN_FILE_BYTES: int = 8192
_MAX_RELPATH_LEN: int = 512

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_PIN_WITH_PREFIX_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})\Z", re.IGNORECASE)
_PIN_RAW_RE = re.compile(r"^([0-9a-fA-F]{64})\Z")
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_CONTROL_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_CATALOG_FILE_RE = re.compile(r"^catalog-[0-9a-f]{64}\.json\Z")
_RANK_FILE_RE = re.compile(r"^rank-\d{5}\.pt\Z")
_RECEIPT_FILE_RE = re.compile(r"^request-([A-Za-z0-9][A-Za-z0-9_-]{0,127})\.json\Z")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_ROOT_ALLOWED_FILES = frozenset(
    {
        "manifest.json",
        "summary.json",
        "federated.json",
        "model.json",
        "hypergan.toml",
        "model.pt",
        "model.sha256",
        "init_transfer.json",
        "console.json",
        "samples.json",
        "samples.png",
        "train.log",
    }
)

_EVAL_ALLOWED_FILES = frozenset(
    {
        "events.jsonl",
        "receipt.json",
        "stream.json",
        "progress.json",
    }
)

_CHECKPOINT_ROOTS = frozenset({"checkpoints", "distributed-checkpoints"})

_CHECKPOINT_ALLOWED_FILES = frozenset(
    {
        "manifest.json",
        "state.pt",
        "federated_state.json",
        "federated_outer.pt",
        "model.pt",
        "model.sha256",
    }
)

_ARTIFACT_ALLOWED_EXTENSIONS = frozenset(
    {
        ".json",
        ".jsonl",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pt",
        ".sha256",
        ".txt",
        ".md",
        ".csv",
        ".npy",
        ".npz",
        ".bin",
    }
)

_FORBIDDEN_ROOT_NAMES = frozenset(
    {
        ".run.lock",
        ".prune.lock",
        "tag.json",
        MIRROR_STATE_FILE,
        MIRROR_ROOT_MARKER,
        "views",
        ".mirror_staging",
    }
)

_PATH_REWRITE_KEYS = frozenset(
    {
        "run_dir",
        "checkpoint_path",
        "bundle_path",
        "exported_bundle_path",
        "sample_path",
        "resumed_from",
        "artifact_path",
        "preview_path",
        "path",
    }
)

_PATH_REWRITE_SKIP_SUBTREES = frozenset(
    {
        "config",
        "remote_run_dir",
    }
)


# ---------------------------------------------------------------------------
# Protocol errors
# ---------------------------------------------------------------------------


class MirrorProtocolError(ValueError):
    """Base protocol/validation error for HyperGAN Mirror operations."""

    default_status_code: int = 400
    default_code: str = "protocol_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code: int = self.default_status_code if status_code is None else int(status_code)
        self.code: str = self.default_code if code is None else str(code)
        self.details: dict[str, Any] = dict(details) if details else {}

    def to_payload(self) -> dict[str, Any]:
        return build_error_payload(str(self), code=self.code, details=self.details)


class MirrorAuthError(MirrorProtocolError):
    """Raised on missing/invalid bearer token, origin violation, or TLS pin mismatch."""

    default_status_code: int = 401
    default_code: str = "auth_error"


class MirrorNotFoundError(MirrorProtocolError):
    """Raised when a requested run, upload session, or file does not exist."""

    default_status_code: int = 404
    default_code: str = "not_found"


class MirrorConflictError(MirrorProtocolError):
    """Raised on event offset mismatch, missing prerequisites, lock/session conflict, or immutability clash."""

    default_status_code: int = 409
    default_code: str = "conflict"


class MirrorPayloadTooLargeError(MirrorProtocolError):
    """Raised when an event batch, state file, or artifact exceeds configured bounds."""

    default_status_code: int = 413
    default_code: str = "payload_too_large"


# ---------------------------------------------------------------------------
# Frozen configuration dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MirrorConfig:
    """Master-side outbound mirror uplink configuration."""

    url: str | None = None
    checkpoints: str = "latest"
    token: str | None = None
    token_file: str | None = None
    ca_cert: str | None = None
    cert_pin: str | None = None
    drain_timeout: float = DEFAULT_DRAIN_TIMEOUT

    def validate(
        self,
        *,
        require_url: bool = False,
        env: Mapping[str, str] | None = None,
        resolve_env: bool = False,
    ) -> MirrorConfig:
        """Validate and return a normalized MirrorConfig."""
        return validate_mirror_config(self, require_url=require_url, env=env, resolve_env=resolve_env)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize non-secret config fields (never exposes bearer token)."""
        return {
            "url": self.url,
            "checkpoints": self.checkpoints,
            "has_token": bool(self.token or self.token_file),
            "ca_cert": self.ca_cert,
            "cert_pin": self.cert_pin,
            "drain_timeout": self.drain_timeout,
        }


@dataclass(frozen=True)
class MirrorServerConfig:
    """Mirror server / follower CLI and programmatic configuration."""

    root: str = "runs"
    host: str = "127.0.0.1"
    port: int = DEFAULT_MIRROR_PORT
    auth: str = "token"
    token: str | None = None
    token_file: str | None = None
    view: bool = False
    view_host: str = "127.0.0.1"
    view_port: int = DEFAULT_VIEWER_PORT
    view_auth: str | None = None
    public_origin: str | None = None
    open_browser: bool = False
    source_url: str | None = None
    runs: tuple[str, ...] = ()
    checkpoints: str = "latest"
    lease_seconds: float = DEFAULT_LEASE_SECONDS
    max_upload_gb: float | None = None
    project: bool = True
    json_output: bool = False
    ca_cert: str | None = None
    cert_pin: str | None = None

    def validate(self) -> MirrorServerConfig:
        """Validate and return a normalized MirrorServerConfig."""
        return validate_mirror_server_config(self)

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize non-secret server config fields (never exposes bearer token)."""
        return {
            "root": self.root,
            "host": self.host,
            "port": self.port,
            "auth": self.auth,
            "has_token": bool(self.token or self.token_file),
            "view": self.view,
            "view_host": self.view_host,
            "view_port": self.view_port,
            "view_auth": self.view_auth,
            "public_origin": self.public_origin,
            "open_browser": self.open_browser,
            "source_url": self.source_url,
            "runs": list(self.runs),
            "checkpoints": self.checkpoints,
            "lease_seconds": self.lease_seconds,
            "max_upload_gb": self.max_upload_gb,
            "project": self.project,
            "json_output": self.json_output,
            "ca_cert": self.ca_cert,
            "cert_pin": self.cert_pin,
        }


def validate_mirror_config(
    config: MirrorConfig,
    *,
    require_url: bool = False,
    env: Mapping[str, str] | None = None,
    resolve_env: bool = False,
) -> MirrorConfig:
    """Validate a MirrorConfig and return a normalized copy."""
    if not isinstance(config, MirrorConfig):
        raise MirrorProtocolError("Expected a MirrorConfig instance")
    env_map = os.environ if env is None else env

    raw_url = config.url
    if raw_url is None and resolve_env:
        env_url = env_map.get(MIRROR_URL_ENV)
        if env_url and env_url.strip():
            raw_url = env_url
    if raw_url is not None:
        normalized_url: str | None = validate_mirror_url(raw_url)
    elif require_url:
        raise MirrorProtocolError("Mirror URL is required")
    else:
        normalized_url = None

    if config.checkpoints not in CHECKPOINT_POLICIES:
        raise MirrorProtocolError(
            f"Mirror checkpoints policy must be one of {', '.join(CHECKPOINT_POLICIES)}, got {config.checkpoints!r}"
        )

    if (
        isinstance(config.drain_timeout, bool)
        or not isinstance(config.drain_timeout, (int, float))
        or not math.isfinite(config.drain_timeout)
        or config.drain_timeout < 0.0
    ):
        raise MirrorProtocolError(
            f"Mirror drain_timeout must be a finite nonnegative number, got {config.drain_timeout!r}"
        )

    raw_pin = config.cert_pin
    if raw_pin is None and resolve_env:
        env_pin = env_map.get(MIRROR_CERT_PIN_ENV)
        if env_pin and env_pin.strip():
            raw_pin = env_pin
    normalized_pin = normalize_cert_pin(raw_pin) if raw_pin is not None else None

    ca_cert = config.ca_cert
    if ca_cert is not None:
        if not isinstance(ca_cert, str) or not ca_cert.strip():
            raise MirrorProtocolError("ca_cert must be a non-empty file path")
        ca_cert = ca_cert.strip()

    token_file = config.token_file
    if token_file is not None:
        if not isinstance(token_file, str) or not token_file.strip():
            raise MirrorProtocolError("token_file must be a non-empty file path")
        token_file = token_file.strip()

    return replace(
        config,
        url=normalized_url,
        ca_cert=ca_cert,
        cert_pin=normalized_pin,
        token_file=token_file,
        drain_timeout=float(config.drain_timeout),
    )


def validate_mirror_server_config(config: MirrorServerConfig) -> MirrorServerConfig:
    """Validate a MirrorServerConfig and return a normalized copy."""
    if not isinstance(config, MirrorServerConfig):
        raise MirrorProtocolError("Expected a MirrorServerConfig instance")
    if not isinstance(config.root, str) or not config.root.strip():
        raise MirrorProtocolError("Mirror root must be a non-empty directory path")
    if not isinstance(config.host, str) or not config.host.strip():
        raise MirrorProtocolError("Mirror host must be a non-empty string")
    host = config.host.strip()

    for label, port in (("port", config.port), ("view_port", config.view_port)):
        if type(port) is not int or not (0 <= port <= 65535):
            raise MirrorProtocolError(f"Mirror {label} must be an integer in 0..65535, got {port!r}")

    if config.auth not in VALID_AUTH_MODES:
        raise MirrorProtocolError(
            f"Mirror auth must be one of {', '.join(VALID_AUTH_MODES)}, got {config.auth!r}"
        )
    if config.auth == "none" and not is_loopback_host(host):
        raise MirrorAuthError(
            f"Refusing --auth none on non-loopback bind host {host!r}; use --auth token"
        )

    if config.view_auth is not None and config.view_auth not in VALID_AUTH_MODES:
        raise MirrorProtocolError(
            f"Mirror view_auth must be one of {', '.join(VALID_AUTH_MODES)}, got {config.view_auth!r}"
        )

    if config.checkpoints not in CHECKPOINT_POLICIES:
        raise MirrorProtocolError(
            f"Mirror checkpoints policy must be one of {', '.join(CHECKPOINT_POLICIES)}, got {config.checkpoints!r}"
        )

    if (
        isinstance(config.lease_seconds, bool)
        or not isinstance(config.lease_seconds, (int, float))
        or not math.isfinite(config.lease_seconds)
        or config.lease_seconds <= 0.0
    ):
        raise MirrorProtocolError(
            f"Mirror lease_seconds must be a finite positive number, got {config.lease_seconds!r}"
        )

    max_upload_gb = config.max_upload_gb
    if max_upload_gb is not None:
        if (
            isinstance(max_upload_gb, bool)
            or not isinstance(max_upload_gb, (int, float))
            or not math.isfinite(max_upload_gb)
            or max_upload_gb <= 0.0
        ):
            raise MirrorProtocolError(
                f"Mirror max_upload_gb must be a finite positive number, got {max_upload_gb!r}"
            )
        max_upload_gb = float(max_upload_gb)

    source_url = validate_mirror_url(config.source_url) if config.source_url is not None else None
    public_origin = validate_mirror_url(config.public_origin) if config.public_origin is not None else None
    cert_pin = normalize_cert_pin(config.cert_pin) if config.cert_pin is not None else None

    normalized_runs: list[str] = []
    for run_id in config.runs:
        normalized_runs.append(validate_run_id(run_id))

    return replace(
        config,
        root=config.root.strip(),
        host=host,
        source_url=source_url,
        public_origin=public_origin,
        runs=tuple(normalized_runs),
        lease_seconds=float(config.lease_seconds),
        max_upload_gb=max_upload_gb,
        cert_pin=cert_pin,
    )


# ---------------------------------------------------------------------------
# Security & validation helpers
# ---------------------------------------------------------------------------


def is_loopback_host(host: str) -> bool:
    """Return True iff host refers exclusively to a loopback interface."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_mirror_url(url: str) -> str:
    """Validate and normalize a Mirror HTTP/HTTPS base URL.

    Enforces:
    - http or https scheme only
    - no embedded username/password credentials
    - non-empty hostname and valid port (if present)
    - no query string, fragment, or control/whitespace characters
    - trailing slashes stripped from path
    """
    if not isinstance(url, str):
        raise MirrorProtocolError("Mirror URL must be a string")
    raw = url.strip()
    if not raw:
        raise MirrorProtocolError("Mirror URL must not be empty")
    if any(ch.isspace() for ch in raw) or _CONTROL_CHARS_RE.search(raw):
        raise MirrorProtocolError("Mirror URL must not contain whitespace or control characters")

    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise MirrorProtocolError(
            f"Mirror URL scheme must be 'http' or 'https', got {parsed.scheme!r}"
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise MirrorAuthError(
            "Mirror URL must not contain embedded credentials; use HYPERGAN_MIRROR_TOKEN or --mirror-token-file"
        )
    if not parsed.hostname:
        raise MirrorProtocolError("Mirror URL must include a hostname")
    try:
        port = parsed.port
    except ValueError as exc:
        raise MirrorProtocolError(f"Mirror URL has an invalid port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise MirrorProtocolError(f"Mirror URL port out of range: {port}")
    if parsed.query or parsed.fragment:
        raise MirrorProtocolError("Mirror URL must not contain a query string or fragment")

    path = parsed.path.rstrip("/")
    # Reconstruct canonical netloc with lowercase scheme/host
    host = parsed.hostname.lower()
    if ":" in host:  # IPv6 literal
        netloc = f"[{host}]"
    else:
        netloc = host
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urlunsplit((scheme, netloc, path, "", ""))


def _validate_safe_component(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MirrorProtocolError(f"{label} must be a non-empty string")
    if "\x00" in value or "/" in value or "\\" in value or ":" in value:
        raise MirrorProtocolError(f"{label} contains forbidden path characters: {value!r}")
    if value in (".", "..") or value.startswith(".") or ".." in value:
        raise MirrorProtocolError(f"{label} must not start with '.' or contain '..': {value!r}")
    if _CONTROL_CHARS_RE.search(value) or not _SAFE_COMPONENT_RE.fullmatch(value):
        raise MirrorProtocolError(
            f"{label} must be 1-128 ASCII letters/digits/underscores/dots/hyphens starting with a letter or digit: {value!r}"
        )
    return value


def validate_run_id(run_id: str) -> str:
    """Validate that run_id is a strict safe single path component."""
    return _validate_safe_component(run_id, label="run_id")


def validate_checkpoint_name(name: str) -> str:
    """Validate that a checkpoint directory name is a safe single non-dot component."""
    return _validate_safe_component(name, label="checkpoint_name")


def _has_allowed_extension(filename: str, extensions: frozenset[str]) -> bool:
    lower = filename.lower()
    return any(lower.endswith(ext) for ext in extensions)


def validate_relative_path(relpath: str, *, allow_events: bool = False) -> str:
    """Validate a run-relative POSIX path against the strict HyperGAN run-file allowlist.

    Rejects path traversal (`..`), absolute paths, backslashes, NUL/control bytes,
    dot-prefixed files/directories, `.run.lock`, `tag.json`, `mirror.json`,
    `views/*`, `.mirror_staging/*`, and `checkpoint_requests/pending/*`.
    """
    if not isinstance(relpath, str) or not relpath:
        raise MirrorProtocolError("Relative path must be a non-empty string")
    if len(relpath) > _MAX_RELPATH_LEN:
        raise MirrorProtocolError(f"Relative path exceeds {_MAX_RELPATH_LEN} characters")
    if (
        "\x00" in relpath
        or "\\" in relpath
        or ":" in relpath
        or relpath.startswith("/")
        or relpath.endswith("/")
        or "//" in relpath
        or _CONTROL_CHARS_RE.search(relpath)
    ):
        raise MirrorProtocolError(f"Invalid relative path: {relpath!r}")

    parts = PurePosixPath(relpath).parts
    if not parts or relpath != "/".join(parts):
        raise MirrorProtocolError(f"Non-canonical relative path: {relpath!r}")

    for part in parts:
        if part in (".", "..") or part.startswith(".") or ".." in part:
            raise MirrorProtocolError(f"Path component rejected: {relpath!r}")

    first = parts[0]
    if first in _FORBIDDEN_ROOT_NAMES:
        raise MirrorProtocolError(f"Forbidden local-only path: {relpath!r}")

    # 1. Root-level files
    if len(parts) == 1:
        if first == "events.jsonl":
            if allow_events:
                return relpath
            raise MirrorProtocolError("events.jsonl must be appended via the events endpoint")
        if first in _ROOT_ALLOWED_FILES:
            return relpath
        raise MirrorProtocolError(f"Disallowed run root file: {relpath!r}")

    # 2. launch/<file>.json
    if first == "launch" and len(parts) == 2:
        fname = _validate_safe_component(parts[1], label="launch filename")
        if fname.endswith(".json"):
            return relpath
        raise MirrorProtocolError(f"Disallowed launch file: {relpath!r}")

    # 3. attempts/<attempt_id>/manifest.json
    if first == "attempts" and len(parts) == 3:
        _validate_safe_component(parts[1], label="attempt_id")
        if parts[2] == "manifest.json":
            return relpath
        raise MirrorProtocolError(f"Disallowed attempt file: {relpath!r}")

    # 4. metrics/catalog-<64hex>.json & metrics/evaluations/<eval_id>/<file>
    if first == "metrics":
        if len(parts) == 2 and _CATALOG_FILE_RE.fullmatch(parts[1]):
            return relpath
        if len(parts) == 4 and parts[1] == "evaluations":
            _validate_safe_component(parts[2], label="evaluation_id")
            if parts[3] in _EVAL_ALLOWED_FILES:
                return relpath
        raise MirrorProtocolError(f"Disallowed metrics path: {relpath!r}")

    # 5. previews/index.json & previews/<generation>/<file>.{json,png}
    if first == "previews":
        if len(parts) == 2 and parts[1] == "index.json":
            return relpath
        if len(parts) == 3:
            _validate_safe_component(parts[1], label="preview generation")
            fname = _validate_safe_component(parts[2], label="preview filename")
            if _has_allowed_extension(fname, frozenset({".json", ".png"})):
                return relpath
        raise MirrorProtocolError(f"Disallowed preview path: {relpath!r}")

    # 6. artifacts/index.json & artifacts/<file> or artifacts/<subdir>/<file>
    if first == "artifacts":
        if len(parts) == 2:
            fname = _validate_safe_component(parts[1], label="artifact filename")
            if fname == "index.json" or _has_allowed_extension(fname, _ARTIFACT_ALLOWED_EXTENSIONS):
                return relpath
        elif len(parts) == 3:
            _validate_safe_component(parts[1], label="artifact subdir")
            fname = _validate_safe_component(parts[2], label="artifact filename")
            if _has_allowed_extension(fname, _ARTIFACT_ALLOWED_EXTENSIONS):
                return relpath
        raise MirrorProtocolError(f"Disallowed artifact path: {relpath!r}")

    # 7. samples/<file>.{json,png}
    if first == "samples" and len(parts) == 2:
        fname = _validate_safe_component(parts[1], label="sample filename")
        if _has_allowed_extension(fname, frozenset({".json", ".png"})):
            return relpath
        raise MirrorProtocolError(f"Disallowed sample path: {relpath!r}")

    # 8. checkpoints/* & distributed-checkpoints/*
    if first in _CHECKPOINT_ROOTS:
        if len(parts) == 2 and parts[1] == "latest.json":
            return relpath
        if len(parts) == 3:
            validate_checkpoint_name(parts[1])
            fname = _validate_safe_component(parts[2], label="checkpoint filename")
            if fname in _CHECKPOINT_ALLOWED_FILES or _RANK_FILE_RE.fullmatch(fname):
                return relpath
        if len(parts) == 4 and parts[2] == "ranks":
            validate_checkpoint_name(parts[1])
            if _RANK_FILE_RE.fullmatch(parts[3]):
                return relpath
        raise MirrorProtocolError(f"Disallowed checkpoint path: {relpath!r}")

    # 9. checkpoint_requests/receipts/request-<id>.json (pending/ and queue.lock are local-only)
    if first == "checkpoint_requests":
        if len(parts) == 3 and parts[1] == "receipts" and _RECEIPT_FILE_RE.fullmatch(parts[2]):
            return relpath
        raise MirrorProtocolError(f"Disallowed control request path: {relpath!r}")

    raise MirrorProtocolError(f"Path is not in mirror allowlist: {relpath!r}")


def safe_resolve_under(base_dir: Path | str, relpath: str, *, allow_events: bool = False) -> Path:
    """Resolve an allowlisted relative path under base_dir while rejecting symlinks at every segment."""
    canonical_rel = validate_relative_path(relpath, allow_events=allow_events)
    root = Path(base_dir)
    if root.is_symlink():
        raise MirrorProtocolError(f"Run directory must not be a symlink: {root}")
    root_resolved = root.resolve()

    cursor = root_resolved
    for part in PurePosixPath(canonical_rel).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise MirrorProtocolError(f"Symlink rejected in mirrored path: {canonical_rel!r}")
    try:
        resolved = cursor.resolve()
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise MirrorProtocolError(f"Resolved path escapes run directory: {canonical_rel!r}") from exc
    return cursor


def resolve_mirror_token(
    token: str | None = None,
    token_file: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve a mirror bearer token from explicit value, token_file, or HYPERGAN_MIRROR_TOKEN.

    Precedence: explicit ``token`` > ``token_file`` > ``env[HYPERGAN_MIRROR_TOKEN]``.
    Strips leading/trailing whitespace and rejects embedded control/newline chars.
    """
    raw: str | None = None
    source = "explicit"
    if token is not None:
        if not isinstance(token, str):
            raise MirrorAuthError("Mirror token must be a string")
        raw = token.strip()
        if not raw:
            raise MirrorAuthError("Mirror token must not be empty")
    elif token_file is not None:
        source = f"token_file ({token_file})"
        path = Path(token_file)
        try:
            if not path.is_file():
                raise MirrorAuthError(f"Mirror token file does not exist or is not a file: {path}")
            with path.open("rb") as handle:
                content = handle.read(_MAX_TOKEN_FILE_BYTES + 1)
        except MirrorAuthError:
            raise
        except OSError as exc:
            raise MirrorAuthError(f"Could not read mirror token file {path}: {exc}") from exc
        if len(content) > _MAX_TOKEN_FILE_BYTES:
            raise MirrorAuthError(f"Mirror token file exceeds {_MAX_TOKEN_FILE_BYTES} bytes: {path}")
        try:
            raw = content.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise MirrorAuthError(f"Mirror token file is not valid UTF-8: {path}") from exc
        if not raw:
            raise MirrorAuthError(f"Mirror token file is empty: {path}")
    else:
        env_map = os.environ if env is None else env
        env_val = env_map.get(MIRROR_TOKEN_ENV)
        if env_val is not None:
            stripped = env_val.strip()
            if stripped:
                source = MIRROR_TOKEN_ENV
                raw = stripped

    if raw is None:
        return None
    if _CONTROL_CHARS_RE.search(raw) or any(ch in ("\r", "\n") for ch in raw):
        raise MirrorAuthError(f"Mirror token from {source} contains forbidden control characters")
    return raw


def verify_bearer_token(header_value: str | None, expected_token: str | None) -> bool:
    """Constant-time verification of an HTTP Authorization: Bearer <token> header."""
    if not expected_token or not isinstance(expected_token, str):
        return False
    if not header_value or not isinstance(header_value, str):
        return False
    parts = header_value.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    presented = parts[1].strip()
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8"))


def normalize_cert_pin(pin: str) -> str:
    """Validate and normalize a certificate SHA-256 pin to 'sha256:<64 lowercase hex>'."""
    if not isinstance(pin, str):
        raise MirrorProtocolError("Certificate pin must be a string")
    cleaned = pin.strip()
    match = _PIN_WITH_PREFIX_RE.fullmatch(cleaned)
    if match:
        return "sha256:" + match.group(1).lower()
    match = _PIN_RAW_RE.fullmatch(cleaned)
    if match:
        return "sha256:" + match.group(1).lower()
    raise MirrorProtocolError(
        f"Certificate pin must be 'sha256:<64 hex>' or '<64 hex>', got {pin!r}"
    )


def build_ssl_context(
    ca_cert: str | Path | None = None,
    cert_pin: str | None = None,
) -> ssl.SSLContext:
    """Build a hardened TLS 1.2+ SSLContext for Mirror HTTPS connections.

    - If ``ca_cert`` is given: verifies server cert chain + hostname against ``ca_cert``.
    - If ``cert_pin`` is given without ``ca_cert``: allows self-signed leaf certificates
      to complete the handshake so ``verify_cert_pin(ssl_sock, expected_pin)`` can
      enforce exact SHA-256 leaf DER pinning.
    - If neither is given: uses system default trust store with hostname verification.
    """
    if cert_pin is not None:
        normalize_cert_pin(cert_pin)

    if ca_cert is not None:
        ca_path = Path(ca_cert)
        if not ca_path.is_file():
            raise MirrorProtocolError(f"CA certificate file not found: {ca_path}")
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_path))
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        return ctx

    if cert_pin is not None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def verify_cert_pin(ssl_sock: Any, expected_pin: str) -> str:
    """Verify the DER-encoded peer certificate's SHA-256 digest in constant time."""
    expected = normalize_cert_pin(expected_pin)
    getpeercert = getattr(ssl_sock, "getpeercert", None)
    if not callable(getpeercert):
        raise MirrorAuthError("Socket does not expose getpeercert() for certificate pinning")
    peer_der = getpeercert(binary_form=True)
    if not isinstance(peer_der, (bytes, bytearray)) or not peer_der:
        raise MirrorAuthError("TLS peer did not present a certificate for pin verification")
    actual = "sha256:" + hashlib.sha256(bytes(peer_der)).hexdigest()
    if not hmac.compare_digest(actual.encode("ascii"), expected.encode("ascii")):
        raise MirrorAuthError(f"TLS certificate pin mismatch: expected {expected}, got {actual}")
    return actual


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """stdlib HTTPSConnection that enforces optional SHA-256 leaf certificate pinning."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        timeout: float | None = None,
        context: ssl.SSLContext | None = None,
        cert_pin: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context, **kwargs)
        self._cert_pin = normalize_cert_pin(cert_pin) if cert_pin is not None else None

    def connect(self) -> None:
        super().connect()
        if self._cert_pin is not None:
            try:
                verify_cert_pin(self.sock, self._cert_pin)
            except Exception:
                self.close()
                raise


def _rewrite_single_path(value: str, remote_prefix: str, local_dir: Path) -> str:
    """Rewrite a single remote_run_dir-prefixed path string to local_dir, if it matches."""
    if not isinstance(value, str) or not value:
        return value
    norm_remote = remote_prefix.replace("\\", "/").rstrip("/")
    norm_value = value.replace("\\", "/")
    if not norm_remote:
        return value
    if norm_value == norm_remote:
        return str(local_dir)
    prefix_with_sep = norm_remote + "/"
    if norm_value.startswith(prefix_with_sep):
        rel = norm_value[len(prefix_with_sep) :]
        if not rel:
            return str(local_dir)
        parts = PurePosixPath(rel).parts
        if any(p in ("..", "") or ":" in p for p in parts):
            return value
        return str(local_dir.joinpath(*parts))
    return value


def rewrite_remote_paths(
    payload: dict[str, Any],
    remote_run_dir: str | None,
    local_run_dir: str | Path,
) -> dict[str, Any]:
    """Return a copy of payload with remote_run_dir-prefixed path fields rewritten to local_run_dir.

    Only known run path keys (`checkpoint_path`, `bundle_path`, `exported_bundle_path`,
    `sample_path`, `resumed_from`, `run_dir`, `artifact_path`, `preview_path`, `path`)
    are rewritten, and `config` / `remote_run_dir` subtrees are never mutated so
    `config_sha256` and provenance stay exact.
    """
    if not isinstance(payload, dict):
        raise MirrorProtocolError("rewrite_remote_paths expects a dict payload")
    local_path = Path(local_run_dir)
    remote_prefix = remote_run_dir.strip() if isinstance(remote_run_dir, str) else ""

    def transform(obj: Any, *, key_name: str | None = None) -> Any:
        if isinstance(obj, dict):
            result: dict[str, Any] = {}
            for k, v in obj.items():
                if k in _PATH_REWRITE_SKIP_SUBTREES:
                    result[k] = _deep_copy_json(v)
                else:
                    result[k] = transform(v, key_name=k)
            return result
        if isinstance(obj, list):
            return [transform(item, key_name=key_name) for item in obj]
        if isinstance(obj, str) and remote_prefix and key_name in _PATH_REWRITE_KEYS:
            return _rewrite_single_path(obj, remote_prefix, local_path)
        return obj

    return transform(payload)


def _deep_copy_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _deep_copy_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deep_copy_json(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# JSON envelope builders (shared contract for Wave 2 publisher & server)
# ---------------------------------------------------------------------------


def build_register_request(
    run_id: str,
    *,
    remote_host: str | None = None,
    remote_pid: int | None = None,
    remote_run_dir: str | None = None,
    checkpoints_policy: str = "latest",
    protocol_version: int = MIRROR_PROTOCOL_VERSION,
) -> dict[str, Any]:
    validate_run_id(run_id)
    if checkpoints_policy not in CHECKPOINT_POLICIES:
        raise MirrorProtocolError(f"Invalid checkpoints policy: {checkpoints_policy!r}")
    return {
        "protocol_version": int(protocol_version),
        "run_id": run_id,
        "remote_host": remote_host,
        "remote_pid": remote_pid,
        "remote_run_dir": remote_run_dir,
        "checkpoints_policy": checkpoints_policy,
    }


def build_register_response(
    *,
    session_id: str,
    run_id: str,
    events_offset: int,
    events_sha256: str,
    known_files: dict[str, dict[str, Any]],
    committed_checkpoints: list[str],
    lease_seconds: float,
    heartbeat_interval_seconds: float,
    commands: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    return {
        "protocol_version": MIRROR_PROTOCOL_VERSION,
        "session_id": session_id,
        "run_id": run_id,
        "events_offset": int(events_offset),
        "events_sha256": str(events_sha256),
        "known_files": dict(known_files),
        "committed_checkpoints": list(committed_checkpoints),
        "lease_seconds": float(lease_seconds),
        "heartbeat_interval_seconds": float(heartbeat_interval_seconds),
        "commands": list(commands),
    }


def build_events_response(
    *,
    accepted_offset: int,
    events_sha256: str,
    commands: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    return {
        "ok": True,
        "accepted_offset": int(accepted_offset),
        "events_sha256": str(events_sha256),
        "commands": list(commands),
    }


def build_events_conflict_payload(
    *,
    expected_offset: int,
    events_sha256: str,
    reason: str = "offset_mismatch",
) -> dict[str, Any]:
    return {
        "error": reason,
        "code": "offset_mismatch",
        "expected_offset": int(expected_offset),
        "events_sha256": str(events_sha256),
    }


def build_state_request(files: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "protocol_version": MIRROR_PROTOCOL_VERSION,
        "files": list(files),
    }


def build_state_response(
    *,
    ok: bool = True,
    written: list[str] | tuple[str, ...] = (),
    commands: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    return {
        "ok": bool(ok),
        "written": list(written),
        "commands": list(commands),
    }


def build_missing_artifacts_payload(
    missing_artifacts: list[str] | tuple[str, ...],
    *,
    missing_catalogs: list[str] | tuple[str, ...] = (),
    reason: str = "missing_artifacts",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "error": reason,
        "code": "missing_artifacts",
        "missing_artifacts": list(missing_artifacts),
    }
    if missing_catalogs:
        payload["missing_catalogs"] = list(missing_catalogs)
    return payload


def build_artifact_init_request(
    *,
    path: str,
    size: int,
    sha256: str,
    checkpoint_name: str | None = None,
    checkpoint_root: str | None = None,
) -> dict[str, Any]:
    rel = validate_relative_path(path)
    if type(size) is not int or size < 0:
        raise MirrorProtocolError("Artifact size must be a nonnegative integer")
    digest = sha256.lower() if isinstance(sha256, str) else ""
    if not _HEX64_RE.fullmatch(digest):
        raise MirrorProtocolError("Artifact sha256 must be a 64-character hex digest")
    req: dict[str, Any] = {
        "protocol_version": MIRROR_PROTOCOL_VERSION,
        "path": rel,
        "size": size,
        "sha256": digest,
    }
    if checkpoint_name is not None:
        req["checkpoint_name"] = validate_checkpoint_name(checkpoint_name)
    if checkpoint_root is not None:
        if checkpoint_root not in _CHECKPOINT_ROOTS:
            raise MirrorProtocolError(f"Invalid checkpoint_root: {checkpoint_root!r}")
        req["checkpoint_root"] = checkpoint_root
    return req


def build_artifact_init_response(
    *,
    already_exists: bool,
    path: str,
    upload_id: str | None = None,
    received_bytes: int = 0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    staged: bool = False,
) -> dict[str, Any]:
    if already_exists:
        return {
            "already_exists": True,
            "staged": bool(staged),
            "path": path,
        }
    return {
        "already_exists": False,
        "upload_id": upload_id,
        "path": path,
        "received_bytes": int(received_bytes),
        "chunk_size": int(chunk_size),
    }


def build_checkpoint_commit_request(
    *,
    checkpoint_name: str,
    checkpoint_root: str = "checkpoints",
    update_latest: bool = True,
    latest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validate_checkpoint_name(checkpoint_name)
    if checkpoint_root not in _CHECKPOINT_ROOTS:
        raise MirrorProtocolError(f"Invalid checkpoint_root: {checkpoint_root!r}")
    payload: dict[str, Any] = {
        "protocol_version": MIRROR_PROTOCOL_VERSION,
        "checkpoint_name": checkpoint_name,
        "checkpoint_root": checkpoint_root,
        "update_latest": bool(update_latest),
    }
    if latest is not None:
        payload["latest"] = dict(latest)
    return payload


def build_heartbeat_response(
    *,
    ok: bool = True,
    session_id: str,
    lease_seconds: float,
    expires_at: str,
    commands: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    return {
        "ok": bool(ok),
        "session_id": session_id,
        "lease_seconds": float(lease_seconds),
        "expires_at": expires_at,
        "commands": list(commands),
    }


def build_finish_request(
    *,
    status: str = "complete",
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": MIRROR_PROTOCOL_VERSION,
        "status": str(status),
        "reason": reason,
    }


def build_error_payload(
    error: str,
    *,
    code: str = "protocol_error",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "error": str(error),
        "code": str(code),
    }
    if details:
        for k, v in details.items():
            if k not in ("error", "code"):
                payload[k] = v
    return payload
