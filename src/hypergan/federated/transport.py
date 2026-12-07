"""Zero-pickle binary TCP transport and thread-safe coordinator queue for federated training.

Wire frame layout (big-endian lengths):
    [4B magic b"HGFD"]
    [2B proto_ver uint16 BE (=1)]
    [4B header_len uint32 BE]
    [UTF-8 JSON header]
    [8B blob_len uint64 BE]
    [contiguous raw tensor bytes]
    [32B SHA-256 over all preceding bytes]

Design invariants:
- Zero pickle anywhere on the wire or in codec helpers.
- Importing this module does NOT eagerly import ``torch``; ``torch`` is only
  loaded when encoding or decoding tensors.
- ``max_payload_bytes`` is enforced BEFORE allocating header or blob buffers.
- Bearer token checks use constant-time ``hmac.compare_digest``.
- Coordinator RPC handlers run on per-connection worker threads and never block
  the master's training thread; master drains and completes syncs non-blockingly.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import socket
import socketserver
import struct
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import torch

__all__ = [
    "MAGIC",
    "PROTOCOL_VERSION",
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "VALID_PHASES",
    "TransportError",
    "ConnectionClosedError",
    "PayloadTooLargeError",
    "AuthenticationError",
    "HandshakeMismatchError",
    "WorkerRecord",
    "PendingSync",
    "RegisterResponse",
    "ActiveResponse",
    "SyncResponse",
    "parse_bind_address",
    "parse_master_uri",
    "pack_payload",
    "unpack_payload",
    "send_frame",
    "recv_frame",
    "FederatedCoordinatorServer",
    "FederatedClient",
]

MAGIC: bytes = b"HGFD"
PROTOCOL_VERSION: int = 1
DEFAULT_MAX_PAYLOAD_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB
VALID_PHASES: tuple[str, ...] = ("warmup", "active", "cooldown", "stopped")

_PREFIX_STRUCT = struct.Struct(">4sHI")  # magic (4B), proto_ver (2B), header_len (4B)
_BLOB_LEN_STRUCT = struct.Struct(">Q")  # blob_len (8B)
_DIGEST_SIZE = 32
_IO_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB chunks for sendall / recv_into

_SENTINEL_TENSOR = "__hg_t__"
_SENTINEL_INT_DICT = "__hg_int_dict__"
_SENTINEL_DICT = "__hg_dict__"
_SENTINEL_TUPLE = "__hg_tuple__"
_SENTINEL_FLOAT = "__hg_float__"
_SENTINEL_BYTES = "__hg_bytes__"
_SENTINEL_ESCAPE = "__hg_escape__"
_SENTINEL_KEYS = frozenset(
    {
        _SENTINEL_TENSOR,
        _SENTINEL_INT_DICT,
        _SENTINEL_DICT,
        _SENTINEL_TUPLE,
        _SENTINEL_FLOAT,
        _SENTINEL_BYTES,
        _SENTINEL_ESCAPE,
    }
)

_SUPPORTED_DTYPE_NAMES = (
    "float32",
    "float16",
    "bfloat16",
    "float64",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint8",
    "bool",
    "complex64",
    "complex128",
)


# ==============================================================================
# Exceptions
# ==============================================================================


class TransportError(RuntimeError):
    """Base error raised for wire framing, integrity, protocol, or I/O failures."""


class ConnectionClosedError(TransportError):
    """Raised when a peer closes the TCP connection cleanly on a frame boundary."""


class PayloadTooLargeError(TransportError):
    """Raised when a frame header or binary blob exceeds ``max_payload_bytes``."""


class AuthenticationError(TransportError):
    """Raised when the coordinator rejects a request due to an invalid bearer token."""


class HandshakeMismatchError(TransportError):
    """Raised when a worker's config or frozen-weight digest does not match master."""


# ==============================================================================
# Address & URI Helpers
# ==============================================================================


def parse_bind_address(bind: str) -> tuple[str, int]:
    """Parse ``host:port``, ``[ipv6]:port``, or ``tcp://host:port`` into ``(host, port)``."""
    raw = str(bind).strip()
    if raw.startswith("tcp://"):
        raw = raw[6:]
    if not raw:
        raise ValueError("Bind address must not be empty")
    if raw.startswith("["):
        close_idx = raw.find("]")
        if close_idx < 0 or close_idx + 1 >= len(raw) or raw[close_idx + 1] != ":":
            raise ValueError(f"Invalid IPv6 bind address: {bind!r}")
        host = raw[1:close_idx]
        port_str = raw[close_idx + 2 :]
    else:
        if raw.count(":") != 1:
            raise ValueError(f"Bind address must be 'host:port', got {bind!r}")
        host, port_str = raw.rsplit(":", 1)
    host = host.strip()
    if not host:
        raise ValueError(f"Bind address host must not be empty: {bind!r}")
    try:
        port = int(port_str)
    except ValueError:
        raise ValueError(f"Bind address port must be an integer: {bind!r}") from None
    if port < 0 or port > 65535:
        raise ValueError(f"Bind address port must be in 0..65535, got {port}")
    return host, port


def parse_master_uri(uri: str) -> tuple[str, int]:
    """Parse ``tcp://host:port`` or ``tcp://[ipv6]:port`` into ``(host, port)``."""
    raw = str(uri).strip()
    if not raw.startswith("tcp://"):
        raise ValueError(f"Master URI must start with 'tcp://', got {uri!r}")
    host, port = parse_bind_address(raw[6:])
    if port < 1:
        raise ValueError(f"Master URI port must be in 1..65535, got {port}")
    return host, port


def _format_tcp_uri(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"tcp://[{host}]:{port}"
    return f"tcp://{host}:{port}"


# ==============================================================================
# Lazy Torch Helpers & Zero-Pickle Tensor Payload Codec
# ==============================================================================


def _get_torch() -> Any:
    import torch

    return torch


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    return isinstance(obj, torch_mod.Tensor)


def _allowed_dtype_map(torch_mod: Any) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for name in _SUPPORTED_DTYPE_NAMES:
        dt = getattr(torch_mod, name, None)
        if dt is not None:
            mapping[name] = dt
    for extra in ("float8_e4m3fn", "float8_e5m2"):
        dt = getattr(torch_mod, extra, None)
        if dt is not None:
            mapping[extra] = dt
    return mapping


def _tensor_to_contiguous_u8(tensor: Any, torch_mod: Any) -> tuple[str, list[int], Any | None, int]:
    """Detach and normalize a tensor into a flat CPU uint8 view without numpy."""
    dtype_name = str(tensor.dtype).removeprefix("torch.")
    allowed = _allowed_dtype_map(torch_mod)
    if dtype_name not in allowed:
        raise TypeError(f"Unsupported torch.Tensor dtype for federated transport: {tensor.dtype}")
    shape = list(tensor.shape)
    if tensor.numel() == 0:
        return dtype_name, shape, None, 0
    cpu_contig = tensor.detach().cpu().contiguous()
    flat_u8 = cpu_contig.reshape(-1).view(torch_mod.uint8)
    return dtype_name, shape, flat_u8, int(flat_u8.numel())


def pack_payload(obj: Any) -> tuple[dict[str, Any], memoryview]:
    """Serialize arbitrary nested containers + torch.Tensors without pickle.

    Returns ``(packed_meta, blob_view)`` where:
    - ``packed_meta`` is ``{"payload": encoded_tree, "tensors": tensor_specs}``
      and is strictly RFC-8259 JSON serializable.
    - ``blob_view`` is a contiguous 1D ``memoryview`` of raw CPU tensor bytes.
    """
    tensor_specs: list[dict[str, Any]] = []
    u8_chunks: list[tuple[int, int, Any]] = []
    offset = 0
    torch_mod: Any | None = None

    def _encode(value: Any) -> Any:
        nonlocal offset, torch_mod

        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            if math.isfinite(value):
                return float(value)
            if math.isnan(value):
                return {_SENTINEL_FLOAT: "nan"}
            return {_SENTINEL_FLOAT: "inf" if value > 0 else "-inf"}
        if isinstance(value, str):
            return str(value)
        if isinstance(value, (bytes, bytearray)):
            return {_SENTINEL_BYTES: base64.b64encode(bytes(value)).decode("ascii")}

        if _is_torch_tensor(value):
            if torch_mod is None:
                torch_mod = sys.modules["torch"]
            dtype_name, shape, flat_u8, nbytes = _tensor_to_contiguous_u8(value, torch_mod)
            idx = len(tensor_specs)
            tensor_specs.append(
                {
                    "shape": shape,
                    "dtype": dtype_name,
                    "offset": offset,
                    "nbytes": nbytes,
                }
            )
            if nbytes > 0 and flat_u8 is not None:
                u8_chunks.append((offset, nbytes, flat_u8))
                offset += nbytes
            return {_SENTINEL_TENSOR: idx}

        if isinstance(value, tuple):
            return {_SENTINEL_TUPLE: [_encode(item) for item in value]}
        if isinstance(value, list):
            return [_encode(item) for item in value]
        if isinstance(value, dict):
            if not value:
                return {}
            all_str_keys = all(type(k) is str for k in value)
            if all_str_keys:
                encoded_dict = {k: _encode(v) for k, v in value.items()}
                if len(encoded_dict) == 1 and next(iter(encoded_dict)) in _SENTINEL_KEYS:
                    return {_SENTINEL_ESCAPE: encoded_dict}
                return encoded_dict
            all_int_keys = all(type(k) is int for k in value)
            if all_int_keys:
                return {_SENTINEL_INT_DICT: [[k, _encode(v)] for k, v in value.items()]}
            return {_SENTINEL_DICT: [[_encode(k), _encode(v)] for k, v in value.items()]}

        raise TypeError(
            f"Unsupported object type for zero-pickle federated payload: {type(value).__qualname__}"
        )

    encoded = _encode(obj)
    buf = bytearray(offset)
    if offset > 0 and u8_chunks:
        assert torch_mod is not None
        dst_u8 = torch_mod.frombuffer(buf, dtype=torch_mod.uint8)
        for chunk_offset, nbytes, flat_u8 in u8_chunks:
            dst_u8[chunk_offset : chunk_offset + nbytes].copy_(flat_u8)

    return {"payload": encoded, "tensors": tensor_specs}, memoryview(buf)


def unpack_payload(
    header_payload: Any,
    tensor_specs: list[dict[str, Any]],
    blob: bytes | bytearray | memoryview,
) -> Any:
    """Reconstruct Python objects and CPU torch.Tensors from wire metadata and raw bytes."""
    if not isinstance(tensor_specs, list):
        raise TransportError("tensor_specs must be a list")

    blob_view = memoryview(blob).cast("B") if len(blob) else memoryview(b"")
    blob_len = len(blob_view)
    tensors: list[Any] = []

    if tensor_specs:
        torch_mod = _get_torch()
        allowed_dtypes = _allowed_dtype_map(torch_mod)
        for spec_idx, spec in enumerate(tensor_specs):
            if not isinstance(spec, dict):
                raise TransportError(f"Tensor spec at index {spec_idx} must be a dict")
            dtype_name = spec.get("dtype")
            shape_raw = spec.get("shape")
            offset = spec.get("offset")
            nbytes = spec.get("nbytes")

            if not isinstance(dtype_name, str) or dtype_name not in allowed_dtypes:
                raise TransportError(f"Unsupported or invalid tensor dtype: {dtype_name!r}")
            if not isinstance(shape_raw, list) or any(
                type(dim) is not int or dim < 0 for dim in shape_raw
            ):
                raise TransportError(f"Invalid tensor shape: {shape_raw!r}")
            if type(offset) is not int or offset < 0:
                raise TransportError(f"Invalid tensor offset: {offset!r}")
            if type(nbytes) is not int or nbytes < 0:
                raise TransportError(f"Invalid tensor nbytes: {nbytes!r}")

            dtype = allowed_dtypes[dtype_name]
            shape = tuple(shape_raw)
            expected_numel = math.prod(shape)
            expected_nbytes = expected_numel * int(dtype.itemsize)
            if nbytes != expected_nbytes:
                raise TransportError(
                    f"Tensor spec {spec_idx} nbytes mismatch: expected {expected_nbytes}, got {nbytes}"
                )
            if offset + nbytes > blob_len:
                raise TransportError(
                    f"Tensor spec {spec_idx} range [{offset}:{offset + nbytes}] exceeds blob length {blob_len}"
                )

            if expected_numel == 0:
                tensors.append(torch_mod.empty(shape, dtype=dtype))
                continue

            slice_view = blob_view[offset : offset + nbytes]
            # Avoid PyTorch non-writable buffer UserWarning by copying read-only slices into bytearray.
            if slice_view.readonly:
                writable = bytearray(slice_view)
                raw_u8 = torch_mod.frombuffer(writable, dtype=torch_mod.uint8)
            else:
                raw_u8 = torch_mod.frombuffer(slice_view, dtype=torch_mod.uint8)
            try:
                reconstructed = raw_u8.view(dtype).reshape(shape).clone()
            except RuntimeError:
                # Fallback copy guarantees alignment on strict-alignment platforms.
                aligned = bytearray(slice_view)
                reconstructed = (
                    torch_mod.frombuffer(aligned, dtype=torch_mod.uint8)
                    .view(dtype)
                    .reshape(shape)
                    .clone()
                )
            tensors.append(reconstructed)

    used_tensor_indices: set[int] = set()

    def _decode(value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, list):
            return [_decode(item) for item in value]
        if isinstance(value, dict):
            if len(value) == 1:
                only_key = next(iter(value))
                only_val = value[only_key]
                if only_key == _SENTINEL_TENSOR:
                    if type(only_val) is not int or not (0 <= only_val < len(tensors)):
                        raise TransportError(f"Invalid tensor reference index: {only_val!r}")
                    tensor = tensors[only_val]
                    if only_val in used_tensor_indices:
                        return tensor.clone()
                    used_tensor_indices.add(only_val)
                    return tensor
                if only_key == _SENTINEL_INT_DICT:
                    if not isinstance(only_val, list):
                        raise TransportError("Invalid __hg_int_dict__ encoding")
                    out_int_dict: dict[int, Any] = {}
                    for pair in only_val:
                        if not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not int:
                            raise TransportError("Invalid entry in __hg_int_dict__")
                        out_int_dict[pair[0]] = _decode(pair[1])
                    return out_int_dict
                if only_key == _SENTINEL_DICT:
                    if not isinstance(only_val, list):
                        raise TransportError("Invalid __hg_dict__ encoding")
                    out_dict: dict[Any, Any] = {}
                    for pair in only_val:
                        if not isinstance(pair, list) or len(pair) != 2:
                            raise TransportError("Invalid entry in __hg_dict__")
                        out_dict[_decode(pair[0])] = _decode(pair[1])
                    return out_dict
                if only_key == _SENTINEL_TUPLE:
                    if not isinstance(only_val, list):
                        raise TransportError("Invalid __hg_tuple__ encoding")
                    return tuple(_decode(item) for item in only_val)
                if only_key == _SENTINEL_FLOAT:
                    if only_val == "nan":
                        return float("nan")
                    if only_val == "inf":
                        return float("inf")
                    if only_val == "-inf":
                        return float("-inf")
                    raise TransportError(f"Invalid __hg_float__ value: {only_val!r}")
                if only_key == _SENTINEL_BYTES:
                    if not isinstance(only_val, str):
                        raise TransportError("Invalid __hg_bytes__ encoding")
                    try:
                        return base64.b64decode(only_val.encode("ascii"), validate=True)
                    except Exception as exc:
                        raise TransportError(f"Corrupted __hg_bytes__ payload: {exc}") from exc
                if only_key == _SENTINEL_ESCAPE:
                    if not isinstance(only_val, dict):
                        raise TransportError("Invalid __hg_escape__ encoding")
                    return {k: _decode(v) for k, v in only_val.items()}
            return {k: _decode(v) for k, v in value.items()}
        raise TransportError(f"Unexpected decoded JSON value type: {type(value).__qualname__}")

    return _decode(header_payload)


# ==============================================================================
# Binary Frame I/O
# ==============================================================================


def _sendall_chunked(sock: socket.socket, data: bytes | bytearray | memoryview) -> None:
    view = memoryview(data).cast("B") if len(data) else memoryview(b"")
    total = len(view)
    pos = 0
    while pos < total:
        end = min(pos + _IO_CHUNK_BYTES, total)
        sock.sendall(view[pos:end])
        pos = end


def _recv_exact_into(
    sock: socket.socket,
    buf: bytearray,
    *,
    allow_clean_eof: bool = False,
) -> None:
    view = memoryview(buf)
    total = len(view)
    pos = 0
    while pos < total:
        end = min(pos + _IO_CHUNK_BYTES, total)
        try:
            n = sock.recv_into(view[pos:end])
        except TimeoutError as exc:
            raise TransportError(f"Socket timed out while reading frame ({pos}/{total} bytes)") from exc
        except OSError as exc:
            raise TransportError(f"Socket error while reading frame: {exc}") from exc
        if n == 0:
            if pos == 0 and allow_clean_eof:
                raise ConnectionClosedError("Peer closed connection cleanly")
            raise TransportError(f"Truncated frame: expected {total} bytes, got {pos}")
        pos += n


def send_frame(
    sock: socket.socket,
    header: dict[str, Any],
    blob: bytes | bytearray | memoryview = b"",
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> int:
    """Write a length-prefixed, SHA-256-authenticated binary frame to ``sock``.

    Returns the total number of wire bytes written.
    """
    if not isinstance(header, dict):
        raise TypeError("Frame header must be a dict")
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")

    try:
        header_bytes = json.dumps(
            header,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TransportError(f"Failed to serialize frame header to JSON: {exc}") from exc

    header_len = len(header_bytes)
    if header_len == 0 or header_len > 0xFFFFFFFF:
        raise PayloadTooLargeError(f"Header length out of uint32 range: {header_len}")

    blob_view = memoryview(blob).cast("B") if len(blob) else memoryview(b"")
    blob_len = len(blob_view)
    if header_len > max_payload_bytes or blob_len > max_payload_bytes or (header_len + blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Frame payload ({header_len}B header + {blob_len}B blob) exceeds max_payload_bytes={max_payload_bytes}"
        )

    prefix = _PREFIX_STRUCT.pack(MAGIC, PROTOCOL_VERSION, header_len)
    blob_len_bytes = _BLOB_LEN_STRUCT.pack(blob_len)

    hasher = hashlib.sha256()
    hasher.update(prefix)
    hasher.update(header_bytes)
    hasher.update(blob_len_bytes)
    if blob_len:
        hasher.update(blob_view)
    digest = hasher.digest()

    try:
        sock.sendall(prefix)
        _sendall_chunked(sock, header_bytes)
        sock.sendall(blob_len_bytes)
        if blob_len:
            _sendall_chunked(sock, blob_view)
        sock.sendall(digest)
    except TimeoutError as exc:
        raise TransportError("Socket timed out while sending frame") from exc
    except OSError as exc:
        raise TransportError(f"Socket error while sending frame: {exc}") from exc

    return _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + blob_len + _DIGEST_SIZE


def _recv_frame_with_size(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    allow_clean_eof: bool = False,
) -> tuple[dict[str, Any], bytearray, int]:
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")

    prefix_buf = bytearray(_PREFIX_STRUCT.size)
    _recv_exact_into(sock, prefix_buf, allow_clean_eof=allow_clean_eof)
    magic, proto_ver, header_len = _PREFIX_STRUCT.unpack(prefix_buf)

    if magic != MAGIC:
        raise TransportError(f"Invalid frame magic: expected {MAGIC!r}, got {bytes(magic)!r}")
    if proto_ver != PROTOCOL_VERSION:
        raise TransportError(
            f"Unsupported frame protocol version: expected {PROTOCOL_VERSION}, got {proto_ver}"
        )
    if header_len == 0:
        raise TransportError("Empty frame header")
    if header_len > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Frame header_len={header_len} exceeds max_payload_bytes={max_payload_bytes}"
        )

    header_buf = bytearray(header_len)
    _recv_exact_into(sock, header_buf)

    blob_len_buf = bytearray(_BLOB_LEN_STRUCT.size)
    _recv_exact_into(sock, blob_len_buf)
    (blob_len,) = _BLOB_LEN_STRUCT.unpack(blob_len_buf)

    if blob_len > max_payload_bytes or (header_len + blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Frame payload ({header_len}B header + {blob_len}B blob) exceeds max_payload_bytes={max_payload_bytes}"
        )

    blob_buf = bytearray(blob_len)
    if blob_len:
        _recv_exact_into(sock, blob_buf)

    digest_buf = bytearray(_DIGEST_SIZE)
    _recv_exact_into(sock, digest_buf)

    hasher = hashlib.sha256()
    hasher.update(prefix_buf)
    hasher.update(header_buf)
    hasher.update(blob_len_buf)
    if blob_len:
        hasher.update(blob_buf)
    actual_digest = hasher.digest()

    if not hmac.compare_digest(actual_digest, digest_buf):
        raise TransportError("Frame SHA-256 integrity check failed")

    try:
        header = json.loads(header_buf.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransportError(f"Corrupted JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise TransportError(f"Frame header JSON must decode to a dict, got {type(header).__name__}")

    total_wire_bytes = (
        _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + blob_len + _DIGEST_SIZE
    )
    return header, blob_buf, total_wire_bytes


def recv_frame(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], memoryview]:
    """Receive and verify a single binary frame from ``sock``.

    Enforces magic, protocol version, ``max_payload_bytes`` prior to allocation,
    exact reads, and trailing SHA-256 verification.
    """
    header, blob_buf, _ = _recv_frame_with_size(
        sock,
        max_payload_bytes=max_payload_bytes,
        allow_clean_eof=False,
    )
    return header, memoryview(blob_buf)


# ==============================================================================
# Coordinator & Client Data Records
# ==============================================================================


@dataclass
class WorkerRecord:
    """Server-side tracking record for a registered federated worker."""

    worker_id: int
    remote_addr: str
    registered_at: float
    last_seen: float
    sync_count: int = 0
    total_local_steps: int = 0
    active: bool = True
    disconnected_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingSync:
    """Queued worker sync request awaiting master drain and completion."""

    worker_id: int
    base_version: int
    local_steps: int
    payload_kind: str
    payload: Any
    bytes_in: int
    enqueued_at: float
    reply_event: threading.Event = field(default_factory=threading.Event)
    reply_header: dict[str, Any] | None = None
    reply_payload: Any = None
    _reply_packed: tuple[dict[str, Any], memoryview] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class RegisterResponse:
    """Result of ``FederatedClient.register(...)``."""

    worker_id: int
    phase: str
    master_version: int
    master_step: int
    effective_steps: int
    state_payload: Any = None
    bytes_sent: int = 0
    bytes_received: int = 0


@dataclass(frozen=True)
class ActiveResponse:
    """Result of ``FederatedClient.wait_for_active(...)``."""

    phase: str
    master_version: int
    master_step: int
    effective_steps: int
    state_payload: Any = None
    bytes_sent: int = 0
    bytes_received: int = 0


@dataclass(frozen=True)
class SyncResponse:
    """Result of ``FederatedClient.sync(...)``."""

    phase: str
    merge_status: str
    master_version: int
    master_step: int
    effective_steps: int
    state_payload: Any = None
    bytes_sent: int = 0
    bytes_received: int = 0


# ==============================================================================
# Coordinator Server
# ==============================================================================


class _CoordinatorTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[socketserver.BaseRequestHandler],
        coordinator: FederatedCoordinatorServer,
    ) -> None:
        self.coordinator = coordinator
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, handler_cls)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Suppress noisy stderr tracebacks when clients disconnect mid-shutdown.
        return


class _CoordinatorRequestHandler(socketserver.BaseRequestHandler):
    server: _CoordinatorTCPServer

    def handle(self) -> None:
        coord = self.server.coordinator
        sock: socket.socket = self.request
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if coord._socket_timeout is not None:
            sock.settimeout(coord._socket_timeout)

        remote_addr = (
            f"{self.client_address[0]}:{self.client_address[1]}"
            if isinstance(self.client_address, tuple) and len(self.client_address) >= 2
            else str(self.client_address)
        )

        while True:
            try:
                header, blob_buf, bytes_in = _recv_frame_with_size(
                    sock,
                    max_payload_bytes=coord._max_payload_bytes,
                    allow_clean_eof=True,
                )
            except ConnectionClosedError:
                return
            except TransportError as exc:
                try:
                    send_frame(
                        sock,
                        {"status": "error", "error": str(exc)},
                        max_payload_bytes=coord._max_payload_bytes,
                    )
                except (OSError, TransportError):
                    pass
                return
            except OSError:
                return

            keep_open = coord._dispatch_rpc(sock, remote_addr, header, blob_buf, bytes_in)
            if not keep_open:
                return


class FederatedCoordinatorServer:
    """Thread-safe binary TCP coordinator for hierarchical async federated training."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        bind: str | None = None,
        config_sha256: str = "",
        frozen_sha256: str = "",
        token: str | None = None,
        initial_phase: str = "warmup",
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        sync_timeout: float = 120.0,
        poll_timeout: float = 5.0,
        socket_timeout: float | None = None,
    ) -> None:
        if bind is not None:
            host, port = parse_bind_address(bind)
        if initial_phase not in VALID_PHASES:
            raise ValueError(f"Invalid initial_phase {initial_phase!r}; expected one of {VALID_PHASES}")
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")
        if sync_timeout <= 0:
            raise ValueError("sync_timeout must be positive")
        if poll_timeout <= 0:
            raise ValueError("poll_timeout must be positive")

        self._host = str(host)
        self._port = int(port)
        self._token_bytes: bytes | None = (
            token.encode("utf-8") if (token is not None and token != "") else None
        )
        self._max_payload_bytes = int(max_payload_bytes)
        self._sync_timeout = float(sync_timeout)
        self._poll_timeout = float(poll_timeout)
        self._socket_timeout = float(socket_timeout) if socket_timeout is not None else None

        self._cond = threading.Condition(threading.RLock())
        self._phase: str = initial_phase
        self._master_version: int = 0
        self._master_step: int = 0
        self._effective_steps: int = 0
        self._config_sha256: str = str(config_sha256)
        self._frozen_sha256: str = str(frozen_sha256)
        self._latest_state_payload: Any = None
        self._latest_state_packed: tuple[dict[str, Any], memoryview] | None = None

        self._workers: dict[int, WorkerRecord] = {}
        self._next_worker_id: int = 1
        self._sync_queue: deque[PendingSync] = deque()
        self._inflight_syncs: dict[int, PendingSync] = {}
        self._total_syncs: int = 0
        self._bytes_in: int = 0
        self._bytes_out: int = 0
        self._active_rpc_handlers: int = 0

        self._tcp_server: _CoordinatorTCPServer | None = None
        self._serve_thread: threading.Thread | None = None
        self._bound_address: tuple[str, int] | None = None
        self._stopped: bool = False

    # ------------------------------------------------------------------
    # Lifecycle & Properties
    # ------------------------------------------------------------------

    def start(self) -> FederatedCoordinatorServer:
        """Bind the TCP socket synchronously and launch the background accept loop."""
        with self._cond:
            if self._tcp_server is not None:
                return self
            if self._stopped:
                raise RuntimeError("FederatedCoordinatorServer cannot be restarted after stop()")
            tcp_server = _CoordinatorTCPServer(
                (self._host, self._port),
                _CoordinatorRequestHandler,
                self,
            )
            addr = tcp_server.server_address
            self._bound_address = (str(addr[0]), int(addr[1]))
            self._tcp_server = tcp_server
            thread = threading.Thread(
                target=tcp_server.serve_forever,
                kwargs={"poll_interval": 0.05},
                name=f"hypergan-fed-coord-{self._bound_address[1]}",
                daemon=True,
            )
            self._serve_thread = thread
            thread.start()
        return self

    def stop(self, *, drain_timeout: float = 1.0) -> None:
        """Transition to ``stopped``, wake all blocked workers cleanly, and shut down TCP."""
        self.set_phase("stopped")

        # Give woken RPC handlers a brief bounded window to finish sending phase_ended frames.
        if drain_timeout > 0:
            deadline = time.monotonic() + drain_timeout
            with self._cond:
                while self._active_rpc_handlers > 0:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)

        with self._cond:
            tcp_server = self._tcp_server
            serve_thread = self._serve_thread
            self._tcp_server = None
            self._serve_thread = None
            self._stopped = True

        if tcp_server is not None:
            try:
                tcp_server.shutdown()
            finally:
                tcp_server.server_close()
        if serve_thread is not None and serve_thread.is_alive():
            serve_thread.join(timeout=5.0)

    def __enter__(self) -> FederatedCoordinatorServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def bound_address(self) -> tuple[str, int]:
        if self._bound_address is None:
            raise RuntimeError("FederatedCoordinatorServer has not been started")
        return self._bound_address

    @property
    def uri(self) -> str:
        host, port = self.bound_address
        return _format_tcp_uri(host, port)

    @property
    def phase(self) -> str:
        with self._cond:
            return self._phase

    @property
    def master_version(self) -> int:
        with self._cond:
            return self._master_version

    @property
    def master_step(self) -> int:
        with self._cond:
            return self._master_step

    @property
    def effective_steps(self) -> int:
        with self._cond:
            return self._effective_steps

    @property
    def config_sha256(self) -> str:
        return self._config_sha256

    @property
    def frozen_sha256(self) -> str:
        return self._frozen_sha256

    @property
    def latest_state_payload(self) -> Any:
        with self._cond:
            return self._latest_state_payload

    @property
    def workers(self) -> dict[int, WorkerRecord]:
        with self._cond:
            return dict(self._workers)

    @property
    def sync_queue(self) -> deque[PendingSync]:
        return self._sync_queue

    @property
    def queue_depth(self) -> int:
        with self._cond:
            return len(self._sync_queue)

    def status_snapshot(self) -> dict[str, Any]:
        """Return a lightweight JSON-serializable summary of coordinator telemetry."""
        with self._cond:
            active_workers = sum(1 for rec in self._workers.values() if rec.active)
            return {
                "status": "ok",
                "phase": self._phase,
                "master_version": self._master_version,
                "master_step": self._master_step,
                "effective_steps": self._effective_steps,
                "active_workers": active_workers,
                "total_workers": len(self._workers),
                "queue_depth": len(self._sync_queue),
                "total_syncs": self._total_syncs,
                "bytes_in": self._bytes_in,
                "bytes_out": self._bytes_out,
            }

    # ------------------------------------------------------------------
    # Master-Side Non-Blocking Methods
    # ------------------------------------------------------------------

    def publish_active(
        self,
        master_version: int,
        master_step: int,
        effective_steps: int,
        state_payload: Any,
    ) -> None:
        """Flip phase to ``active``, cache snapshot, and immediately wake warmup waiters."""
        packed = pack_payload(state_payload) if state_payload is not None else None
        with self._cond:
            self._phase = "active"
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)
            self._latest_state_payload = state_payload
            self._latest_state_packed = packed
            self._cond.notify_all()

    def update_snapshot(
        self,
        master_version: int,
        master_step: int,
        effective_steps: int,
        state_payload: Any,
    ) -> None:
        """Update cached trainable state snapshot for late-joining workers."""
        packed = pack_payload(state_payload) if state_payload is not None else None
        with self._cond:
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)
            self._latest_state_payload = state_payload
            self._latest_state_packed = packed

    def drain_pending(
        self,
        *,
        quorum: int = 1,
        grace_seconds: float = 0.0,
        max_items: int | None = None,
    ) -> list[PendingSync]:
        """Non-blockingly pop pending worker syncs in FIFO order.

        When ``quorum > 1``, returns items only once ``len(sync_queue) >= quorum``
        or the oldest queued item has waited at least ``grace_seconds``.
        """
        with self._cond:
            if not self._sync_queue:
                return []
            if quorum > 1:
                oldest_wait = time.monotonic() - self._sync_queue[0].enqueued_at
                if len(self._sync_queue) < quorum and oldest_wait < grace_seconds:
                    return []
            if max_items is None:
                count = len(self._sync_queue)
            else:
                count = min(len(self._sync_queue), max(0, int(max_items)))
            return [self._sync_queue.popleft() for _ in range(count)]

    def complete_sync(
        self,
        pending: PendingSync,
        *,
        merge_status: str,
        master_version: int,
        master_step: int,
        effective_steps: int,
        phase: str | None = None,
        reply_state_payload: Any = None,
    ) -> None:
        """Populate ``pending``'s reply slot and wake its waiting worker handler thread."""
        with self._cond:
            self._inflight_syncs.pop(id(pending), None)
            resolved_phase = self._phase if phase is None else str(phase)
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)

            if merge_status != "phase_ended":
                self._total_syncs += 1
                rec = self._workers.get(pending.worker_id)
                if rec is not None:
                    rec.sync_count += 1
                    rec.last_seen = time.time()
                    if not str(merge_status).startswith("rejected"):
                        rec.total_local_steps += int(pending.local_steps)

            reused_packed: tuple[dict[str, Any], memoryview] | None = None
            if (
                reply_state_payload is not None
                and reply_state_payload is self._latest_state_payload
                and self._latest_state_packed is not None
            ):
                reused_packed = self._latest_state_packed

            pending._reply_packed = reused_packed
            pending.reply_payload = reply_state_payload
            pending.reply_header = {
                "status": "ok",
                "phase": resolved_phase,
                "merge_status": str(merge_status),
                "master_version": int(master_version),
                "master_step": int(master_step),
                "effective_steps": int(effective_steps),
                "has_state": reply_state_payload is not None,
            }
            pending.reply_event.set()

    def set_phase(self, phase: str) -> None:
        """Transition phase and wake any warmup or queued sync waiters cleanly."""
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase {phase!r}; expected one of {VALID_PHASES}")
        with self._cond:
            self._phase = phase
            if phase in ("cooldown", "stopped"):
                ended_header = {
                    "status": "ok",
                    "phase": phase,
                    "merge_status": "phase_ended",
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "has_state": False,
                }
                while self._sync_queue:
                    pending = self._sync_queue.popleft()
                    self._inflight_syncs.pop(id(pending), None)
                    if not pending.reply_event.is_set():
                        pending._reply_packed = None
                        pending.reply_payload = None
                        pending.reply_header = dict(ended_header)
                        pending.reply_event.set()
                if phase == "stopped":
                    # Wake any syncs already popped by drain_pending that were not completed.
                    for pending in list(self._inflight_syncs.values()):
                        if not pending.reply_event.is_set():
                            pending._reply_packed = None
                            pending.reply_payload = None
                            pending.reply_header = dict(ended_header)
                            pending.reply_event.set()
                    self._inflight_syncs.clear()
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # Internal RPC Handlers (Worker Handler Threads)
    # ------------------------------------------------------------------

    def _is_authorized(self, header: dict[str, Any]) -> bool:
        if self._token_bytes is None:
            return True
        provided = header.get("auth_token")
        if not isinstance(provided, str):
            return False
        return hmac.compare_digest(provided.encode("utf-8"), self._token_bytes)

    def _send_reply(
        self,
        sock: socket.socket,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
    ) -> bool:
        try:
            bytes_out = send_frame(
                sock,
                header,
                blob,
                max_payload_bytes=self._max_payload_bytes,
            )
        except (OSError, TransportError):
            return False
        with self._cond:
            self._bytes_out += bytes_out
        return True

    def _dispatch_rpc(
        self,
        sock: socket.socket,
        remote_addr: str,
        header: dict[str, Any],
        blob_buf: bytearray,
        bytes_in: int,
    ) -> bool:
        with self._cond:
            self._bytes_in += bytes_in
            self._active_rpc_handlers += 1

        try:
            if not self._is_authorized(header):
                self._send_reply(
                    sock,
                    {
                        "status": "unauthorized",
                        "error": "Invalid or missing federated bearer token",
                    },
                )
                return False

            op = header.get("op")
            if op == "REGISTER":
                return self._handle_register(sock, remote_addr, header)
            if op == "POLL_WARMUP":
                return self._handle_poll_warmup(sock, header)
            if op == "SYNC":
                return self._handle_sync(sock, header, blob_buf, bytes_in)
            if op == "DEREGISTER":
                return self._handle_deregister(sock, header)
            if op == "STATUS":
                return self._send_reply(sock, self.status_snapshot())

            self._send_reply(
                sock,
                {"status": "error", "error": f"Unknown federated RPC op: {op!r}"},
            )
            return False
        finally:
            with self._cond:
                self._active_rpc_handlers -= 1
                if self._active_rpc_handlers == 0:
                    self._cond.notify_all()

    def _handle_register(
        self,
        sock: socket.socket,
        remote_addr: str,
        header: dict[str, Any],
    ) -> bool:
        req_cfg = str(header.get("config_sha256", ""))
        req_frozen = str(header.get("frozen_sha256", ""))
        requested_id = header.get("requested_worker_id")
        metadata = header.get("metadata")
        meta_dict = dict(metadata) if isinstance(metadata, dict) else {}

        with self._cond:
            cfg_ok = hmac.compare_digest(
                req_cfg.encode("utf-8"),
                self._config_sha256.encode("utf-8"),
            )
            frozen_ok = hmac.compare_digest(
                req_frozen.encode("utf-8"),
                self._frozen_sha256.encode("utf-8"),
            )
            if not (cfg_ok and frozen_ok):
                reasons: list[str] = []
                if not cfg_ok:
                    reasons.append(
                        f"config_sha256 mismatch (worker={req_cfg!r}, master={self._config_sha256!r})"
                    )
                if not frozen_ok:
                    reasons.append(
                        f"frozen_sha256 mismatch (worker={req_frozen!r}, master={self._frozen_sha256!r})"
                    )
                reply = {
                    "status": "mismatch",
                    "error": "; ".join(reasons),
                    "config_match": cfg_ok,
                    "frozen_match": frozen_ok,
                    "expected_config_sha256": self._config_sha256,
                    "expected_frozen_sha256": self._frozen_sha256,
                }
                should_send_state = None
            else:
                if requested_id is not None:
                    if type(requested_id) is not int or requested_id < 1:
                        return self._send_reply(
                            sock,
                            {
                                "status": "error",
                                "error": f"requested_worker_id must be a positive int, got {requested_id!r}",
                            },
                        )
                    existing = self._workers.get(requested_id)
                    if existing is not None and existing.active:
                        return self._send_reply(
                            sock,
                            {
                                "status": "error",
                                "error": f"requested_worker_id {requested_id} is already in use",
                            },
                        )
                    worker_id = requested_id
                    if worker_id >= self._next_worker_id:
                        self._next_worker_id = worker_id + 1
                else:
                    while self._next_worker_id in self._workers:
                        self._next_worker_id += 1
                    worker_id = self._next_worker_id
                    self._next_worker_id += 1

                now = time.time()
                self._workers[worker_id] = WorkerRecord(
                    worker_id=worker_id,
                    remote_addr=remote_addr,
                    registered_at=now,
                    last_seen=now,
                    active=True,
                    disconnected_at=None,
                    metadata=meta_dict,
                )
                should_send_state = (
                    self._latest_state_packed if self._phase == "active" else None
                )
                reply = {
                    "status": "ok",
                    "worker_id": worker_id,
                    "phase": self._phase,
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "has_state": should_send_state is not None,
                }

        if should_send_state is not None:
            packed_meta, blob_view = should_send_state
            reply["payload"] = packed_meta["payload"]
            reply["tensors"] = packed_meta["tensors"]
            return self._send_reply(sock, reply, blob_view)
        return self._send_reply(sock, reply)

    def _handle_poll_warmup(self, sock: socket.socket, header: dict[str, Any]) -> bool:
        worker_id = header.get("worker_id")
        req_timeout = header.get("timeout")
        wait_timeout = self._poll_timeout
        if isinstance(req_timeout, (int, float)) and not isinstance(req_timeout, bool) and req_timeout > 0:
            wait_timeout = min(float(req_timeout), self._poll_timeout)

        deadline = time.monotonic() + wait_timeout
        with self._cond:
            if type(worker_id) is int and worker_id in self._workers:
                self._workers[worker_id].last_seen = time.time()
            while self._phase == "warmup":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

            should_send_state = (
                self._latest_state_packed if self._phase == "active" else None
            )
            reply = {
                "status": "ok",
                "phase": self._phase,
                "master_version": self._master_version,
                "master_step": self._master_step,
                "effective_steps": self._effective_steps,
                "has_state": should_send_state is not None,
            }

        if should_send_state is not None:
            packed_meta, blob_view = should_send_state
            reply["payload"] = packed_meta["payload"]
            reply["tensors"] = packed_meta["tensors"]
            return self._send_reply(sock, reply, blob_view)
        return self._send_reply(sock, reply)

    def _handle_sync(
        self,
        sock: socket.socket,
        header: dict[str, Any],
        blob_buf: bytearray,
        bytes_in: int,
    ) -> bool:
        worker_id = header.get("worker_id")
        base_version = header.get("base_version", 0)
        local_steps = header.get("local_steps", 0)
        payload_kind = str(header.get("payload_kind", "delta"))

        if type(worker_id) is not int:
            return self._send_reply(
                sock,
                {"status": "error", "error": f"SYNC requires integer worker_id, got {worker_id!r}"},
            )
        if type(base_version) is not int or type(local_steps) is not int:
            return self._send_reply(
                sock,
                {"status": "error", "error": "SYNC requires integer base_version and local_steps"},
            )

        with self._cond:
            rec = self._workers.get(worker_id)
            if rec is not None:
                rec.last_seen = time.time()
            if self._phase in ("cooldown", "stopped"):
                reply = {
                    "status": "ok",
                    "phase": self._phase,
                    "merge_status": "phase_ended",
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "has_state": False,
                }
                return self._send_reply(sock, reply)

        # Unpack tensors outside the coordinator condition lock so master never stalls.
        try:
            if "payload" in header:
                payload = unpack_payload(header["payload"], header.get("tensors", []), blob_buf)
            else:
                payload = None
        except TransportError as exc:
            return self._send_reply(sock, {"status": "error", "error": str(exc)})

        with self._cond:
            if self._phase in ("cooldown", "stopped"):
                reply = {
                    "status": "ok",
                    "phase": self._phase,
                    "merge_status": "phase_ended",
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "has_state": False,
                }
                return self._send_reply(sock, reply)

            pending = PendingSync(
                worker_id=worker_id,
                base_version=base_version,
                local_steps=local_steps,
                payload_kind=payload_kind,
                payload=payload,
                bytes_in=bytes_in,
                enqueued_at=time.monotonic(),
            )
            self._sync_queue.append(pending)
            self._inflight_syncs[id(pending)] = pending

        signaled = pending.reply_event.wait(timeout=self._sync_timeout)
        if not signaled:
            with self._cond:
                if not pending.reply_event.is_set():
                    self._inflight_syncs.pop(id(pending), None)
                    try:
                        self._sync_queue.remove(pending)
                    except ValueError:
                        pass
                    return self._send_reply(
                        sock,
                        {
                            "status": "timeout",
                            "error": f"SYNC timed out after {self._sync_timeout}s waiting for master",
                        },
                    )

        reply_header = dict(pending.reply_header or {"status": "error", "error": "Missing reply header"})
        reply_blob: bytes | memoryview = b""
        if reply_header.get("has_state"):
            if pending._reply_packed is not None:
                packed_meta, reply_blob = pending._reply_packed
            else:
                try:
                    packed_meta, reply_blob = pack_payload(pending.reply_payload)
                except (TypeError, TransportError) as exc:
                    return self._send_reply(
                        sock,
                        {"status": "error", "error": f"Failed to pack sync reply payload: {exc}"},
                    )
            reply_header["payload"] = packed_meta["payload"]
            reply_header["tensors"] = packed_meta["tensors"]

        return self._send_reply(sock, reply_header, reply_blob)

    def _handle_deregister(self, sock: socket.socket, header: dict[str, Any]) -> bool:
        worker_id = header.get("worker_id")
        found = False
        with self._cond:
            if type(worker_id) is int and worker_id in self._workers:
                rec = self._workers[worker_id]
                now = time.time()
                rec.active = False
                rec.disconnected_at = now
                rec.last_seen = now
                found = True
        return self._send_reply(
            sock,
            {"status": "ok", "worker_id": worker_id, "deregistered": found},
        )


# ==============================================================================
# Worker Client
# ==============================================================================


class FederatedClient:
    """Zero-pickle binary TCP client used by federated worker processes."""

    def __init__(
        self,
        master_uri: str,
        *,
        token: str | None = None,
        connect_timeout: float = 30.0,
        sync_timeout: float = 120.0,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        self._host, self._port = parse_master_uri(master_uri)
        if connect_timeout <= 0:
            raise ValueError("connect_timeout must be positive")
        if sync_timeout <= 0:
            raise ValueError("sync_timeout must be positive")
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")

        self._master_uri = _format_tcp_uri(self._host, self._port)
        self._token = token if (token is not None and token != "") else None
        self._connect_timeout = float(connect_timeout)
        self._sync_timeout = float(sync_timeout)
        self._max_payload_bytes = int(max_payload_bytes)

    @property
    def master_uri(self) -> str:
        return self._master_uri

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    def _connect(self, *, retry_transient: bool = False) -> socket.socket:
        deadline = time.monotonic() + self._connect_timeout
        backoff = 0.05
        last_exc: OSError | None = None

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TransportError(
                    f"Failed to connect to {self._master_uri} within {self._connect_timeout}s: {last_exc}"
                ) from last_exc
            attempt_timeout = min(remaining, 2.0) if retry_transient else remaining
            try:
                sock = socket.create_connection((self._host, self._port), timeout=attempt_timeout)
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                return sock
            except (ConnectionRefusedError, ConnectionResetError) as exc:
                last_exc = exc
                if not retry_transient:
                    raise TransportError(f"Failed to connect to {self._master_uri}: {exc}") from exc
                sleep_for = min(backoff, max(0.0, deadline - time.monotonic()))
                if sleep_for <= 0:
                    raise TransportError(
                        f"Failed to connect to {self._master_uri} within {self._connect_timeout}s: {exc}"
                    ) from exc
                time.sleep(sleep_for)
                backoff = min(backoff * 2.0, 0.5)
            except TimeoutError as exc:
                last_exc = exc
                remaining_after = deadline - time.monotonic()
                if not retry_transient or remaining_after <= 0:
                    raise TransportError(
                        f"Timed out connecting to {self._master_uri} after {self._connect_timeout}s"
                    ) from exc
                sleep_for = min(backoff, remaining_after)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                backoff = min(backoff * 2.0, 0.5)
            except OSError as exc:
                raise TransportError(f"Socket error connecting to {self._master_uri}: {exc}") from exc

    def _rpc(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        io_timeout: float,
        retry_connect: bool = False,
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        req_header = dict(header)
        if self._token is not None:
            req_header["auth_token"] = self._token

        sock = self._connect(retry_transient=retry_connect)
        with sock:
            sock.settimeout(io_timeout)
            bytes_sent = send_frame(
                sock,
                req_header,
                blob,
                max_payload_bytes=self._max_payload_bytes,
            )
            resp_header, resp_blob, bytes_received = _recv_frame_with_size(
                sock,
                max_payload_bytes=self._max_payload_bytes,
                allow_clean_eof=False,
            )

        status = resp_header.get("status")
        if status == "ok":
            return resp_header, resp_blob, bytes_sent, bytes_received
        if status == "unauthorized":
            raise AuthenticationError(str(resp_header.get("error", "Unauthorized")))
        if status == "mismatch":
            raise HandshakeMismatchError(str(resp_header.get("error", "Handshake mismatch")))
        if status == "timeout":
            raise TransportError(str(resp_header.get("error", "Coordinator request timed out")))
        if status == "error":
            raise TransportError(str(resp_header.get("error", "Coordinator returned error")))
        raise TransportError(f"Unexpected coordinator response status: {status!r}")

    @staticmethod
    def _unpack_response_state(resp_header: dict[str, Any], resp_blob: bytearray) -> Any:
        if not resp_header.get("has_state"):
            return None
        return unpack_payload(resp_header["payload"], resp_header.get("tensors", []), resp_blob)

    def register(
        self,
        config_sha256: str,
        frozen_sha256: str,
        *,
        requested_worker_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RegisterResponse:
        """Register with master, retrying transient connection refusals up to ``connect_timeout``."""
        req: dict[str, Any] = {
            "op": "REGISTER",
            "config_sha256": str(config_sha256),
            "frozen_sha256": str(frozen_sha256),
        }
        if requested_worker_id is not None:
            req["requested_worker_id"] = int(requested_worker_id)
        if metadata is not None:
            req["metadata"] = dict(metadata)

        resp_header, resp_blob, bytes_sent, bytes_received = self._rpc(
            req,
            io_timeout=max(self._connect_timeout, self._sync_timeout),
            retry_connect=True,
        )
        state_payload = self._unpack_response_state(resp_header, resp_blob)
        return RegisterResponse(
            worker_id=int(resp_header["worker_id"]),
            phase=str(resp_header["phase"]),
            master_version=int(resp_header["master_version"]),
            master_step=int(resp_header["master_step"]),
            effective_steps=int(resp_header["effective_steps"]),
            state_payload=state_payload,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
        )

    def wait_for_active(
        self,
        worker_id: int,
        *,
        poll_interval: float = 2.0,
        stop_check: Callable[[], bool] | None = None,
    ) -> ActiveResponse:
        """Long-poll ``POLL_WARMUP`` until master exits warmup or ``stop_check()`` fires."""
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")

        total_sent = 0
        total_received = 0
        last_version = 0
        last_step = 0
        last_effective = 0

        while True:
            if stop_check is not None and stop_check():
                return ActiveResponse(
                    phase="stopped",
                    master_version=last_version,
                    master_step=last_step,
                    effective_steps=last_effective,
                    state_payload=None,
                    bytes_sent=total_sent,
                    bytes_received=total_received,
                )

            req = {
                "op": "POLL_WARMUP",
                "worker_id": int(worker_id),
                "timeout": float(poll_interval),
            }
            resp_header, resp_blob, bytes_sent, bytes_received = self._rpc(
                req,
                io_timeout=max(float(poll_interval) + 10.0, self._sync_timeout),
                retry_connect=False,
            )
            total_sent += bytes_sent
            total_received += bytes_received

            phase = str(resp_header["phase"])
            last_version = int(resp_header["master_version"])
            last_step = int(resp_header["master_step"])
            last_effective = int(resp_header["effective_steps"])

            if phase != "warmup":
                state_payload = self._unpack_response_state(resp_header, resp_blob)
                return ActiveResponse(
                    phase=phase,
                    master_version=last_version,
                    master_step=last_step,
                    effective_steps=last_effective,
                    state_payload=state_payload,
                    bytes_sent=total_sent,
                    bytes_received=total_received,
                )

    def sync(
        self,
        worker_id: int,
        *,
        base_version: int,
        local_steps: int,
        payload_kind: str,
        payload: Any,
    ) -> SyncResponse:
        """Submit a worker delta/weights payload and await the coordinator's merged state."""
        if payload is not None:
            packed_meta, blob_view = pack_payload(payload)
            req: dict[str, Any] = {
                "op": "SYNC",
                "worker_id": int(worker_id),
                "base_version": int(base_version),
                "local_steps": int(local_steps),
                "payload_kind": str(payload_kind),
                "payload": packed_meta["payload"],
                "tensors": packed_meta["tensors"],
            }
        else:
            blob_view = b""
            req = {
                "op": "SYNC",
                "worker_id": int(worker_id),
                "base_version": int(base_version),
                "local_steps": int(local_steps),
                "payload_kind": str(payload_kind),
            }

        resp_header, resp_blob, bytes_sent, bytes_received = self._rpc(
            req,
            blob_view,
            io_timeout=self._sync_timeout,
            retry_connect=False,
        )
        state_payload = self._unpack_response_state(resp_header, resp_blob)
        return SyncResponse(
            phase=str(resp_header["phase"]),
            merge_status=str(resp_header["merge_status"]),
            master_version=int(resp_header["master_version"]),
            master_step=int(resp_header["master_step"]),
            effective_steps=int(resp_header["effective_steps"]),
            state_payload=state_payload,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
        )

    def deregister(self, worker_id: int) -> bool:
        """Best-effort worker deregistration on shutdown; never raises on network failure."""
        try:
            resp_header, _, _, _ = self._rpc(
                {"op": "DEREGISTER", "worker_id": int(worker_id)},
                io_timeout=min(self._connect_timeout, 5.0),
                retry_connect=False,
            )
            return bool(resp_header.get("deregistered", True))
        except (OSError, TransportError):
            return False

    def status(self) -> dict[str, Any]:
        """Fetch lightweight coordinator telemetry summary."""
        resp_header, _, _, _ = self._rpc(
            {"op": "STATUS"},
            io_timeout=min(self._connect_timeout, 10.0),
            retry_connect=False,
        )
        return resp_header
