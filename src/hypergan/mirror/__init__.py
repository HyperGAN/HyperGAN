"""HyperGAN Mirror: live byte-faithful mirroring and fan-out for detached training runs.

Wave 1 exports (protocol, RunRecorder, MirrorFollower) are strictly stdlib +
Torch-free + Starlette-free. Wave 2 components (`MirrorPublisher`, `MirrorServer`,
`create_mirror_app`, `serve_mirror`) are resolved lazily via `__getattr__`.
"""
from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

from .follower import MirrorFollower
from .protocol import (
    CHECKPOINT_POLICIES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DRAIN_TIMEOUT,
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MIRROR_PORT,
    DEFAULT_VIEWER_PORT,
    EMPTY_SHA256,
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
    MIRROR_CERT_PIN_ENV,
    MIRROR_PROTOCOL_VERSION,
    MIRROR_ROOT_MARKER,
    MIRROR_STATE_FILE,
    MIRROR_STATES,
    MIRROR_TOKEN_ENV,
    MIRROR_URL_ENV,
    VALID_AUTH_MODES,
    MirrorAuthError,
    MirrorConfig,
    MirrorConflictError,
    MirrorNotFoundError,
    MirrorPayloadTooLargeError,
    MirrorProtocolError,
    MirrorServerConfig,
    PinnedHTTPSConnection,
    build_artifact_init_request,
    build_artifact_init_response,
    build_checkpoint_commit_request,
    build_error_payload,
    build_events_conflict_payload,
    build_events_response,
    build_finish_request,
    build_heartbeat_response,
    build_missing_artifacts_payload,
    build_register_request,
    build_register_response,
    build_ssl_context,
    build_state_request,
    build_state_response,
    is_loopback_host,
    normalize_cert_pin,
    resolve_mirror_token,
    rewrite_remote_paths,
    safe_resolve_under,
    validate_checkpoint_name,
    validate_mirror_config,
    validate_mirror_server_config,
    validate_mirror_url,
    validate_relative_path,
    validate_run_id,
    verify_bearer_token,
    verify_cert_pin,
)
from .recorder import RunRecorder

if TYPE_CHECKING:
    from .publisher import MirrorPublisher
    from .server import MirrorServer, create_mirror_app, serve_mirror

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MirrorPublisher": (".publisher", "MirrorPublisher"),
    "MirrorServer": (".server", "MirrorServer"),
    "create_mirror_app": (".server", "create_mirror_app"),
    "serve_mirror": (".server", "serve_mirror"),
}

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
    "RunRecorder",
    "MirrorFollower",
    "MirrorPublisher",
    "MirrorServer",
    "create_mirror_app",
    "serve_mirror",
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


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        import importlib

        module = importlib.import_module(module_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class _MirrorModule(types.ModuleType):
    """Callable subpackage wrapper allowing both ``hg.mirror(...)`` and ``hypergan.mirror.*`` imports."""

    def __call__(self, *args: Any, **kwargs: Any) -> int:
        from ..api import mirror as api_mirror

        return api_mirror(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<module '{self.__name__}' (callable mirror)>"


_self = sys.modules[__name__]
_self.__class__ = _MirrorModule
sys.modules[__name__] = _self
