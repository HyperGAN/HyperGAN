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
import ipaddress
import json
import logging
import math
import os
import random
import re
import select
import shutil
import socket
import socketserver
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zlib
from collections import OrderedDict, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeVar

if TYPE_CHECKING:
    import torch

_T = TypeVar("_T")
logger = logging.getLogger(__name__)

__all__ = [
    "MAGIC",
    "PROTOCOL_VERSION",
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "VALID_PHASES",
    "VALID_TRANSPORTS",
    "VALID_WIRE_COMPRESSIONS",
    "TransportError",
    "ConnectionClosedError",
    "PayloadTooLargeError",
    "AuthenticationError",
    "HandshakeMismatchError",
    "ReRegisterRequiredError",
    "WorkerQuarantinedError",
    "RpcResponder",
    "WorkerRecord",
    "PendingSync",
    "RegisterResponse",
    "ActiveResponse",
    "SyncResponse",
    "is_zstd_available",
    "resolve_compression_codec",
    "compress_blob",
    "decompress_blob",
    "parse_bind_address",
    "parse_master_uri",
    "parse_master_uri_full",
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
VALID_PHASES: tuple[str, ...] = ("warmup", "active", "cooldown", "restarting", "stopped")
VALID_TRANSPORTS: tuple[str, ...] = ("tcp", "quic", "dual")
VALID_WIRE_COMPRESSIONS: tuple[str, ...] = ("none", "auto", "zstd", "zlib")
_COMPRESS_MIN_BYTES: int = 4096
_COMPRESS_MAX_RATIO: float = 0.98

try:
    from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]
except ImportError:
    _stdlib_zstd = None

try:
    import zstandard as _zstandard_pkg  # type: ignore[import-not-found]
except ImportError:
    _zstandard_pkg = None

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


class ReRegisterRequiredError(TransportError):
    """Raised when coordinator epoch changed or worker session expired/dropped."""


class WorkerQuarantinedError(TransportError):
    """Raised when the coordinator has quarantined this worker."""


# ==============================================================================
# Address, URI, Socket & TLS Helpers
# ==============================================================================

_TLS_PIN_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$", re.IGNORECASE)
_VALID_TLS_MODES = ("off", "auto", "cert")
_MAX_APPLIED_SYNCS = 2048
_MAX_INACTIVE_WORKERS = 256


def _normalize_tls_pin(pin: str) -> str:
    if not isinstance(pin, str) or not _TLS_PIN_RE.fullmatch(pin):
        raise ValueError(f"TLS pin must be formatted as 'sha256:<64 hex characters>', got {pin!r}")
    return pin.lower()


def _configure_socket(sock: socket.socket) -> None:
    """Apply TCP_NODELAY and best-effort TCP keepalive options on a socket."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass
    if hasattr(socket, "TCP_KEEPIDLE"):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15)
        except OSError:
            pass
    elif hasattr(socket, "TCP_KEEPALIVE"):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 15)
        except OSError:
            pass
    if hasattr(socket, "TCP_KEEPINTVL"):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
        except OSError:
            pass
    if hasattr(socket, "TCP_KEEPCNT"):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        except OSError:
            pass


def _extract_first_pem_cert(pem_text: str) -> str:
    begin = "-----BEGIN CERTIFICATE-----"
    end = "-----END CERTIFICATE-----"
    start_idx = pem_text.find(begin)
    if start_idx < 0:
        raise TransportError("Certificate file does not contain a PEM certificate block")
    end_idx = pem_text.find(end, start_idx)
    if end_idx < 0:
        raise TransportError("Certificate file has unterminated PEM certificate block")
    return pem_text[start_idx : end_idx + len(end)]


def _cert_pem_to_pin(pem_text: str) -> str:
    leaf_pem = _extract_first_pem_cert(pem_text)
    der = ssl.PEM_cert_to_DER_cert(leaf_pem)
    return "sha256:" + hashlib.sha256(der).hexdigest()


def _write_private_file(path: str, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _generate_ephemeral_cert_with_cryptography(
    target_dir: str,
    bind_host: str,
) -> tuple[str, str, str]:
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "hypergan-federated-coordinator")]
    )
    now = datetime.datetime.now(datetime.timezone.utc)

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        x509.IPAddress(ipaddress.ip_address("::1")),
    ]
    cleaned_host = bind_host.strip("[]")
    if cleaned_host and cleaned_host not in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(cleaned_host)))
        except ValueError:
            san_entries.append(x509.DNSName(cleaned_host))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    cert_der = cert.public_bytes(serialization.Encoding.DER)
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    cert_path = os.path.join(target_dir, "cert.pem")
    key_path = os.path.join(target_dir, "key.pem")
    _write_private_file(cert_path, cert_pem)
    _write_private_file(key_path, key_pem)
    pin = "sha256:" + hashlib.sha256(cert_der).hexdigest()
    return cert_path, key_path, pin


def _generate_ephemeral_cert_with_openssl(
    target_dir: str,
    bind_host: str,
) -> tuple[str, str, str]:
    cert_path = os.path.join(target_dir, "cert.pem")
    key_path = os.path.join(target_dir, "key.pem")
    san_items = ["DNS:localhost", "IP:127.0.0.1", "IP:::1"]
    cleaned_host = bind_host.strip("[]")
    if cleaned_host and cleaned_host not in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
        try:
            ipaddress.ip_address(cleaned_host)
            san_items.append(f"IP:{cleaned_host}")
        except ValueError:
            if "," not in cleaned_host and not any(ch.isspace() for ch in cleaned_host):
                san_items.append(f"DNS:{cleaned_host}")

    commands = [
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            key_path,
            "-out",
            cert_path,
            "-days",
            "365",
            "-subj",
            "/CN=hypergan-federated-coordinator",
            "-addext",
            f"subjectAltName={','.join(san_items)}",
        ],
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            key_path,
            "-out",
            cert_path,
            "-days",
            "365",
            "-subj",
            "/CN=hypergan-federated-coordinator",
        ],
    ]
    last_err = ""
    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            last_err = str(exc)
            continue
        if proc.returncode == 0 and os.path.isfile(cert_path) and os.path.isfile(key_path):
            try:
                os.chmod(key_path, 0o600)
                os.chmod(cert_path, 0o600)
            except OSError:
                pass
            with open(cert_path, "r", encoding="utf-8") as fh:
                pin = _cert_pem_to_pin(fh.read())
            return cert_path, key_path, pin
        last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()

    raise TransportError(f"Failed to generate ephemeral TLS certificate via openssl: {last_err}")


def _generate_self_signed_tls_files(target_dir: str, bind_host: str) -> tuple[str, str, str]:
    try:
        return _generate_ephemeral_cert_with_cryptography(target_dir, bind_host)
    except ImportError:
        return _generate_ephemeral_cert_with_openssl(target_dir, bind_host)


def _build_server_ssl_context(cert_path: str, key_path: str) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    return ctx


def parse_bind_address(bind: str) -> tuple[str, int]:
    """Parse ``host:port``, ``[ipv6]:port``, ``tcp://host:port``, ``tls://host:port``, or ``quic://host:port``."""
    raw = str(bind).strip()
    if raw.startswith("tcp://"):
        raw = raw[6:]
    elif raw.startswith("tls://"):
        raw = raw[6:]
    elif raw.startswith("quic://"):
        raw = raw[7:]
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


def parse_master_uri_full(uri: str) -> tuple[str, str, int, str | None]:
    """Parse ``tcp://host:port``, ``tls://host:port[?pin=sha256:<64hex>]``, or ``quic://host:port[?pin=sha256:<64hex>]``.

    Returns ``(scheme, host, port, pin)`` where ``scheme`` is ``"tcp"``,
    ``"tls"``, or ``"quic"`` and ``pin`` is ``None`` or normalized lowercase
    ``"sha256:<64hex>"``.
    """
    raw = str(uri).strip()
    if not raw:
        raise ValueError("Master URI must not be empty")
    if any(ch.isspace() for ch in raw):
        raise ValueError(f"Master URI must not contain whitespace: {uri!r}")

    if raw.startswith("tcp://"):
        scheme = "tcp"
        remainder = raw[6:]
        if "?" in remainder:
            raise ValueError(f"tcp:// master URI must not contain query parameters: {uri!r}")
        pin: str | None = None
        addr_part = remainder
    elif raw.startswith("tls://") or raw.startswith("quic://"):
        scheme = "quic" if raw.startswith("quic://") else "tls"
        remainder = raw[len(scheme) + 3 :]
        if "#" in remainder:
            raise ValueError(f"Master URI must not contain fragment '#': {uri!r}")
        if "?" in remainder:
            addr_part, query = remainder.split("?", 1)
            if not query or "&" in query or "?" in query or "/" in query or "=" not in query:
                raise ValueError(f"Invalid {scheme}:// query string in master URI: {uri!r}")
            key, val = query.split("=", 1)
            if key != "pin":
                raise ValueError(f"Unsupported {scheme}:// query parameter {key!r} in master URI")
            pin = _normalize_tls_pin(val)
        else:
            addr_part = remainder
            pin = None
    else:
        raise ValueError(
            f"Master URI must start with 'tcp://', 'tls://', or 'quic://', got {uri!r}"
        )

    host, port = parse_bind_address(addr_part)
    if port < 1:
        raise ValueError(f"Master URI port must be in 1..65535, got {port}")
    return scheme, host, port, pin


def parse_master_uri(uri: str) -> tuple[str, int]:
    """Parse ``tcp://host:port`` or ``tls://host:port[?pin=...]`` into ``(host, port)``."""
    _, host, port, _ = parse_master_uri_full(uri)
    return host, port


def _format_master_uri(scheme: str, host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"{scheme}://[{host}]:{port}"
    return f"{scheme}://{host}:{port}"


def _format_tcp_uri(host: str, port: int) -> str:
    return _format_master_uri("tcp", host, port)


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
# Wire Blob Compression Helpers (zstd / zlib with Zip-Bomb DoS Guards)
# ==============================================================================


def is_zstd_available() -> bool:
    """Return True if Python 3.14+ stdlib ``compression.zstd`` or ``zstandard`` is available."""
    return _stdlib_zstd is not None or _zstandard_pkg is not None


def resolve_compression_codec(wire_compression: str, *, allow_zstd: bool = True) -> str:
    """Resolve ``"none" | "auto" | "zstd" | "zlib"`` to a concrete codec name."""
    if not isinstance(wire_compression, str) or wire_compression not in VALID_WIRE_COMPRESSIONS:
        raise ValueError(
            f"Invalid wire_compression {wire_compression!r}; expected one of {VALID_WIRE_COMPRESSIONS}"
        )
    if wire_compression == "none":
        return "none"
    if wire_compression == "zlib":
        return "zlib"
    if wire_compression in ("auto", "zstd"):
        if allow_zstd and is_zstd_available():
            return "zstd"
        return "zlib"
    return "none"


def compress_blob(
    blob: bytes | bytearray | memoryview,
    codec: str,
    *,
    min_bytes: int = _COMPRESS_MIN_BYTES,
    allow_zstd: bool = True,
) -> tuple[bytes | memoryview, str, int]:
    """Compress ``blob`` if ``len(blob) > min_bytes`` and compressed size < 98% of raw.

    Returns ``(wire_blob, applied_codec, raw_len)``.
    """
    raw_view = memoryview(blob).cast("B") if len(blob) else memoryview(b"")
    raw_len = len(raw_view)
    effective = resolve_compression_codec(codec, allow_zstd=allow_zstd)
    if effective == "none" or raw_len <= min_bytes:
        return raw_view, "none", raw_len

    if effective == "zstd":
        if _stdlib_zstd is not None:
            compressed = _stdlib_zstd.compress(raw_view, level=3)
        elif _zstandard_pkg is not None:
            compressed = _zstandard_pkg.ZstdCompressor(level=3).compress(raw_view)
        else:
            effective = "zlib"
            compressed = zlib.compress(raw_view, level=1)
    else:
        compressed = zlib.compress(raw_view, level=1)

    if len(compressed) < int(_COMPRESS_MAX_RATIO * raw_len):
        return compressed, effective, raw_len
    return raw_view, "none", raw_len


def decompress_blob(
    blob: bytes | bytearray | memoryview,
    codec: str,
    raw_blob_len: int,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> bytearray:
    """Decompress a frame blob with strict pre-allocation and streaming zip-bomb DoS guards."""
    if type(raw_blob_len) is not int or raw_blob_len < 0:
        raise TransportError(f"Invalid declared raw_blob_len: {raw_blob_len!r}")
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")
    if raw_blob_len > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Declared raw_blob_len={raw_blob_len} exceeds max_payload_bytes={max_payload_bytes}"
        )

    limit = raw_blob_len + 1
    wire_view = memoryview(blob).cast("B") if len(blob) else memoryview(b"")

    if codec == "zstd":
        if _stdlib_zstd is not None:
            try:
                decomp = _stdlib_zstd.ZstdDecompressor()
                out = decomp.decompress(wire_view, max_length=limit)
                if len(out) <= raw_blob_len and not decomp.eof:
                    extra = decomp.decompress(b"", max_length=1)
                    if extra:
                        out = out + extra
            except Exception as exc:
                raise TransportError(f"Failed to decompress zstd frame blob: {exc}") from exc
            if len(out) > raw_blob_len or not decomp.eof:
                if len(out) > max_payload_bytes or not decomp.eof:
                    raise PayloadTooLargeError(
                        f"Decompressed zstd blob exceeds declared raw_blob_len={raw_blob_len} "
                        f"(max_payload_bytes={max_payload_bytes})"
                    )
                raise TransportError(
                    f"Decompressed zstd blob size mismatch: declared {raw_blob_len}, actual > {raw_blob_len}"
                )
        elif _zstandard_pkg is not None:
            try:
                dctx = _zstandard_pkg.ZstdDecompressor()
                reader = dctx.stream_reader(bytes(wire_view), read_across_frames=False)
                try:
                    out = reader.read(limit)
                finally:
                    reader.close()
            except Exception as exc:
                raise TransportError(f"Failed to decompress zstd frame blob: {exc}") from exc
            if len(out) > raw_blob_len:
                if len(out) > max_payload_bytes:
                    raise PayloadTooLargeError(
                        f"Decompressed zstd blob exceeds max_payload_bytes={max_payload_bytes}"
                    )
                raise TransportError(
                    f"Decompressed zstd blob size mismatch: declared {raw_blob_len}, actual > {raw_blob_len}"
                )
        else:
            raise TransportError("Received zstd-compressed frame but no zstd codec is available")
    elif codec == "zlib":
        try:
            decomp_z = zlib.decompressobj()
            out = decomp_z.decompress(wire_view, limit)
            if len(out) <= raw_blob_len and not decomp_z.eof and decomp_z.unconsumed_tail:
                out += decomp_z.decompress(decomp_z.unconsumed_tail, 1)
            if len(out) <= raw_blob_len and not decomp_z.eof:
                out += decomp_z.flush(1)
        except zlib.error as exc:
            raise TransportError(f"Failed to decompress zlib frame blob: {exc}") from exc
        if len(out) > raw_blob_len or not decomp_z.eof or decomp_z.unconsumed_tail:
            if len(out) > max_payload_bytes or not decomp_z.eof:
                raise PayloadTooLargeError(
                    f"Decompressed zlib blob exceeds declared raw_blob_len={raw_blob_len} "
                    f"(max_payload_bytes={max_payload_bytes})"
                )
            raise TransportError(
                f"Decompressed zlib blob size mismatch: declared {raw_blob_len}, actual > {raw_blob_len}"
            )
    else:
        raise TransportError(f"Unsupported blob_compression codec: {codec!r}")

    if len(out) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Decompressed blob length {len(out)} exceeds max_payload_bytes={max_payload_bytes}"
        )
    if len(out) != raw_blob_len:
        raise TransportError(
            f"Decompressed {codec} blob size mismatch: declared {raw_blob_len}, actual {len(out)}"
        )
    return bytearray(out)


def _decompress_received_frame_blob(
    header: dict[str, Any],
    header_len: int,
    blob_buf: bytearray,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[bytearray, int]:
    """Validate and decompress ``blob_buf`` according to ``header['blob_compression']``.

    Enforces ``raw_blob_len <= max_payload_bytes`` and ``header_len + raw_blob_len <= max_payload_bytes``
    BEFORE allocating or invoking any decompressor. Returns ``(decompressed_buf, bytes_saved)``.
    """
    codec = header.get("blob_compression")
    if codec is None or codec == "none":
        return blob_buf, 0
    if not isinstance(codec, str) or codec not in ("zstd", "zlib"):
        raise TransportError(f"Unsupported frame blob_compression codec: {codec!r}")
    raw_blob_len = header.get("raw_blob_len")
    if type(raw_blob_len) is not int or raw_blob_len < 0:
        raise TransportError(
            f"Compressed frame ({codec}) requires non-negative integer raw_blob_len, got {raw_blob_len!r}"
        )
    if raw_blob_len > max_payload_bytes or (header_len + raw_blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Compressed frame declared raw_blob_len={raw_blob_len} (+ {header_len}B header) "
            f"exceeds max_payload_bytes={max_payload_bytes}"
        )
    wire_len = len(blob_buf)
    decompressed = decompress_blob(
        blob_buf,
        codec,
        raw_blob_len,
        max_payload_bytes=max_payload_bytes,
    )
    return decompressed, max(0, len(decompressed) - wire_len)


@dataclass(frozen=True)
class _PackedSnapshot:
    """Immutable pre-packed tensor payload and wire JSON fragment cached per snapshot version."""

    packed_meta: dict[str, Any]
    blob: memoryview
    payload_tensors_json_suffix: bytes
    blob_compression: str = "none"
    raw_blob_len: int = 0
    bytes_saved_compression: int = 0


class _PrepackedReplyHeader(dict):
    """Internal reply header carrying pre-encoded JSON suffix for 'payload' and 'tensors'."""

    __slots__ = ("_prepacked_suffix",)

    def __init__(self, envelope: dict[str, Any], prepacked_suffix: bytes) -> None:
        super().__init__(envelope)
        self._prepacked_suffix = prepacked_suffix


def _strip_optimizers_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        stripped = dict(payload)
        stripped["optimizers"] = None
        stripped["prior_regularizer"] = None
        return stripped
    return payload


def _pack_snapshot(
    obj: Any,
    *,
    wire_compression: str = "none",
    allow_zstd: bool = True,
) -> _PackedSnapshot:
    packed_meta, raw_blob_view = pack_payload(obj)
    raw_len = len(raw_blob_view)
    if wire_compression != "none":
        wire_blob, applied_codec, raw_len = compress_blob(
            raw_blob_view,
            wire_compression,
            allow_zstd=allow_zstd,
        )
        ro_blob = memoryview(wire_blob).cast("B").toreadonly()
        saved = max(0, raw_len - len(ro_blob)) if applied_codec != "none" else 0
    else:
        ro_blob = raw_blob_view.toreadonly()
        applied_codec = "none"
        saved = 0
    try:
        payload_json = json.dumps(
            packed_meta["payload"],
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        tensors_json = json.dumps(
            packed_meta["tensors"],
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TransportError(f"Failed to serialize packed snapshot metadata to JSON: {exc}") from exc
    suffix = b',"payload":' + payload_json + b',"tensors":' + tensors_json + b"}"
    return _PackedSnapshot(
        packed_meta=packed_meta,
        blob=ro_blob,
        payload_tensors_json_suffix=suffix,
        blob_compression=applied_codec,
        raw_blob_len=raw_len,
        bytes_saved_compression=saved,
    )


def _build_prepacked_reply_header(
    reply: dict[str, Any],
    snap: _PackedSnapshot,
) -> _PrepackedReplyHeader:
    envelope = {k: v for k, v in reply.items() if k not in ("payload", "tensors")}
    if snap.blob_compression != "none":
        envelope["blob_compression"] = snap.blob_compression
        envelope["raw_blob_len"] = snap.raw_blob_len
    else:
        envelope.pop("blob_compression", None)
        envelope.pop("raw_blob_len", None)
    return _PrepackedReplyHeader(envelope, snap.payload_tensors_json_suffix)


def _serialize_header_bytes(header: dict[str, Any]) -> bytes:
    """Serialize a plain dict or ``_PrepackedReplyHeader`` into compact UTF-8 JSON bytes."""
    try:
        if isinstance(header, _PrepackedReplyHeader) and header._prepacked_suffix:
            envelope_bytes = json.dumps(
                dict(header),
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            if envelope_bytes == b"{}":
                return b"{" + header._prepacked_suffix[1:]
            return envelope_bytes[:-1] + header._prepacked_suffix
        return json.dumps(
            header,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TransportError(f"Failed to serialize frame header to JSON: {exc}") from exc


def _prepare_outbound_frame(
    header: dict[str, Any],
    blob: bytes | bytearray | memoryview,
    *,
    max_payload_bytes: int,
    wire_compression: str = "none",
    allow_zstd: bool = True,
) -> tuple[bytes, memoryview]:
    """Optionally compress ``blob``, serialize ``header``, and enforce ``max_payload_bytes``."""
    if not isinstance(header, dict):
        raise TypeError("Frame header must be a dict")
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")

    raw_view = memoryview(blob).cast("B") if len(blob) else memoryview(b"")
    effective_header = header
    blob_view = raw_view
    declared_raw_len: int | None = None

    existing_codec = header.get("blob_compression")
    if existing_codec not in (None, "none"):
        raw_len_hdr = header.get("raw_blob_len")
        if type(raw_len_hdr) is int:
            declared_raw_len = raw_len_hdr
    elif wire_compression != "none" and len(raw_view) > _COMPRESS_MIN_BYTES:
        comp_blob, applied_codec, raw_len = compress_blob(
            raw_view,
            wire_compression,
            allow_zstd=allow_zstd,
        )
        if applied_codec != "none":
            blob_view = memoryview(comp_blob).cast("B")
            declared_raw_len = raw_len
            if isinstance(header, _PrepackedReplyHeader):
                env = dict(header)
                env["blob_compression"] = applied_codec
                env["raw_blob_len"] = raw_len
                effective_header = _PrepackedReplyHeader(env, header._prepacked_suffix)
            else:
                effective_header = dict(header)
                effective_header["blob_compression"] = applied_codec
                effective_header["raw_blob_len"] = raw_len

    header_bytes = _serialize_header_bytes(effective_header)
    header_len = len(header_bytes)
    if header_len == 0 or header_len > 0xFFFFFFFF:
        raise PayloadTooLargeError(f"Header length out of uint32 range: {header_len}")

    blob_len = len(blob_view)
    if header_len > max_payload_bytes or blob_len > max_payload_bytes or (header_len + blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Frame payload ({header_len}B header + {blob_len}B blob) exceeds max_payload_bytes={max_payload_bytes}"
        )
    if declared_raw_len is not None and (
        declared_raw_len > max_payload_bytes or (header_len + declared_raw_len) > max_payload_bytes
    ):
        raise PayloadTooLargeError(
            f"Compressed frame raw payload ({header_len}B header + {declared_raw_len}B raw blob) "
            f"exceeds max_payload_bytes={max_payload_bytes}"
        )
    return header_bytes, blob_view


# ==============================================================================
# Binary Frame I/O & RpcResponder Protocol
# ==============================================================================


class RpcResponder(Protocol):
    """Transport-agnostic reply sink shared by TCP/TLS and QUIC coordinator listeners."""

    @property
    def remote_addr(self) -> str: ...

    @property
    def transport_proto(self) -> str: ...

    def send_frame(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        on_chunk_sent: Callable[[int], None] | None = None,
    ) -> int: ...


class _TcpRpcResponder:
    """``RpcResponder`` implementation wrapping a TCP or TLS ``socket.socket``."""

    __slots__ = ("_sock", "_remote_addr", "_transport_proto")

    def __init__(self, sock: socket.socket, remote_addr: str, *, transport_proto: str = "tcp") -> None:
        self._sock = sock
        self._remote_addr = str(remote_addr)
        self._transport_proto = str(transport_proto)

    @property
    def remote_addr(self) -> str:
        return self._remote_addr

    @property
    def transport_proto(self) -> str:
        return self._transport_proto

    def send_frame(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        on_chunk_sent: Callable[[int], None] | None = None,
    ) -> int:
        return send_frame(
            self._sock,
            header,
            blob,
            max_payload_bytes=max_payload_bytes,
            on_chunk_sent=on_chunk_sent,
        )


def _sendall_chunked(
    sock: socket.socket,
    data: bytes | bytearray | memoryview,
    *,
    on_chunk_sent: Callable[[int], None] | None = None,
) -> None:
    view = memoryview(data).cast("B") if len(data) else memoryview(b"")
    total = len(view)
    pos = 0
    chunk_bytes = _IO_CHUNK_BYTES if on_chunk_sent is None else min(_IO_CHUNK_BYTES, 1024 * 1024)
    while pos < total:
        end = min(pos + chunk_bytes, total)
        sock.sendall(view[pos:end])
        chunk_len = end - pos
        pos = end
        if on_chunk_sent is not None:
            on_chunk_sent(chunk_len)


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
        except ssl.SSLEOFError as exc:
            if pos == 0 and allow_clean_eof:
                raise ConnectionClosedError("Peer closed TLS connection") from exc
            raise TransportError(f"Truncated TLS frame: expected {total} bytes, got {pos}") from exc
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
    on_chunk_sent: Callable[[int], None] | None = None,
    wire_compression: str = "none",
) -> int:
    """Write a length-prefixed, SHA-256-authenticated binary frame to ``sock``.

    Returns the total number of wire bytes written.
    """
    header_bytes, blob_view = _prepare_outbound_frame(
        header,
        blob,
        max_payload_bytes=max_payload_bytes,
        wire_compression=wire_compression,
    )
    header_len = len(header_bytes)
    blob_len = len(blob_view)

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
        _sendall_chunked(sock, header_bytes, on_chunk_sent=on_chunk_sent)
        sock.sendall(blob_len_bytes)
        if blob_len:
            _sendall_chunked(sock, blob_view, on_chunk_sent=on_chunk_sent)
        sock.sendall(digest)
    except TimeoutError as exc:
        raise TransportError("Socket timed out while sending frame") from exc
    except OSError as exc:
        raise TransportError(f"Socket error while sending frame: {exc}") from exc

    return _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + blob_len + _DIGEST_SIZE


def _recv_frame_full(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    allow_clean_eof: bool = False,
) -> tuple[dict[str, Any], bytearray, int, int]:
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

    blob_buf, bytes_saved = _decompress_received_frame_blob(
        header,
        header_len,
        blob_buf,
        max_payload_bytes=max_payload_bytes,
    )

    total_wire_bytes = (
        _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + blob_len + _DIGEST_SIZE
    )
    return header, blob_buf, total_wire_bytes, bytes_saved


def _recv_frame_with_size(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    allow_clean_eof: bool = False,
) -> tuple[dict[str, Any], bytearray, int]:
    header, blob_buf, total_wire_bytes, _ = _recv_frame_full(
        sock,
        max_payload_bytes=max_payload_bytes,
        allow_clean_eof=allow_clean_eof,
    )
    return header, blob_buf, total_wire_bytes


def recv_frame(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[dict[str, Any], memoryview]:
    """Receive and verify a single binary frame from ``sock``.

    Enforces magic, protocol version, ``max_payload_bytes`` prior to allocation,
    exact reads, trailing SHA-256 verification, and bounded decompression.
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
    session_id: str = ""
    label: str | None = None
    hostname: str | None = None
    gpu_name: str | None = None
    gpu_count: int = 0
    batch_size: int | None = None
    precision: str | None = None
    state: str = "training"
    lease_deadline: float = 0.0
    rtt_ms_ema: float | None = None
    local_steps_per_second: float = 0.0
    round_progress_steps: int = 0
    round_target_steps: int = 0
    last_staleness: int = 0
    staleness_sum: float = 0.0
    last_delta_norm: float | None = None
    last_local_steps: int | None = None
    last_step_delta_norm: float | None = None
    syncs_rejected: int = 0
    consecutive_rejections: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    disconnect_reason: str | None = None
    active_rpc_count: int = 0
    gpu_util_pct: float | None = None
    sync_stall_ms_ema: float | None = None
    async_overlap_enabled: bool = False
    transport_proto: str = "tcp"
    last_reply_version: int = 0
    round_started: float = field(default_factory=time.monotonic, repr=False, compare=False)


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
    _reply_snapshot: _PackedSnapshot | None = field(default=None, repr=False)
    _reply_snapshot_ref: tuple[int, int, bool] | None = field(default=None, repr=False)
    _reply_strip_opt: bool = field(default=False, repr=False)
    _reply_delta_payload: Any = field(default=None, repr=False)
    _reply_delta_base_version: int | None = field(default=None, repr=False)
    session_id: str | None = None
    sync_id: str | None = None
    base_master_step: int = 0
    final_flush: bool = False
    want_state: bool = True
    disconnect_reason: str | None = None
    round_metrics: dict[str, Any] = field(default_factory=dict)
    abandoned: bool = False
    claimed: bool = False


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
    session_id: str = ""
    coordinator_epoch: str = ""
    heartbeat_interval: float = 10.0
    worker_lease_seconds: float = 45.0
    swarm_policy: dict[str, Any] | None = None
    snapshot_step: int = 0
    initial_stagger_steps: int = 0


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
    coordinator_epoch: str = ""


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
    coordinator_epoch: str = ""
    state_kind: str = "full"
    delta_base_version: int | None = None


# ==============================================================================
# Coordinator Server
# ==============================================================================


class _CoordinatorTCPServer(socketserver.TCPServer):
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[socketserver.BaseRequestHandler],
        coordinator: FederatedCoordinatorServer,
        *,
        max_connections: int = 256,
    ) -> None:
        self.coordinator = coordinator
        self._max_connections = max(1, int(max_connections))
        self._conn_sem = threading.BoundedSemaphore(self._max_connections)
        self._active_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._active_count: int = 0
        self._closing: bool = False
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, handler_cls)
        bound_port = self.server_address[1]
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_connections,
            thread_name_prefix=f"hypergan-fed-conn-{bound_port}",
        )

    @property
    def active_connections(self) -> int:
        with self._active_lock:
            return self._active_count

    def register_socket_replacement(self, old_sock: socket.socket, new_sock: socket.socket) -> None:
        with self._active_lock:
            self._active_sockets.discard(old_sock)
            if not self._closing:
                self._active_sockets.add(new_sock)

    def process_request(self, request: Any, client_address: Any) -> None:
        if self._closing:
            self.shutdown_request(request)
            return
        if not self._conn_sem.acquire(blocking=False):
            self.coordinator._record_rejected_connection()
            self.shutdown_request(request)
            return
        with self._active_lock:
            if self._closing:
                self._conn_sem.release()
                self.shutdown_request(request)
                return
            self._active_sockets.add(request)
            self._active_count += 1
        try:
            self._executor.submit(self._run_request, request, client_address)
        except RuntimeError:
            with self._active_lock:
                self._active_sockets.discard(request)
                self._active_count = max(0, self._active_count - 1)
            self._conn_sem.release()
            self.shutdown_request(request)

    def _run_request(self, request: Any, client_address: Any) -> None:
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            try:
                self.shutdown_request(request)
            finally:
                with self._active_lock:
                    self._active_sockets.discard(request)
                    self._active_count = max(0, self._active_count - 1)
                self._conn_sem.release()

    def close_active_connections(self) -> None:
        with self._active_lock:
            self._closing = True
            socks = list(self._active_sockets)
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def server_close(self) -> None:
        self.close_active_connections()
        try:
            super().server_close()
        finally:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Suppress noisy stderr tracebacks when clients disconnect mid-shutdown.
        return


class _CoordinatorRequestHandler(socketserver.BaseRequestHandler):
    server: _CoordinatorTCPServer

    def handle(self) -> None:
        coord = self.server.coordinator
        raw_sock: socket.socket = self.request
        _configure_socket(raw_sock)
        raw_sock.settimeout(coord._socket_timeout)

        sock: socket.socket = raw_sock
        wrapped_tls = False
        if coord._ssl_context is not None:
            try:
                sock = coord._ssl_context.wrap_socket(raw_sock, server_side=True)
                wrapped_tls = True
                self.server.register_socket_replacement(raw_sock, sock)
            except (ssl.SSLError, TimeoutError, OSError):
                return

        remote_addr = (
            f"{self.client_address[0]}:{self.client_address[1]}"
            if isinstance(self.client_address, tuple) and len(self.client_address) >= 2
            else str(self.client_address)
        )
        responder = _TcpRpcResponder(
            sock,
            remote_addr,
            transport_proto="tls" if wrapped_tls else "tcp",
        )

        try:
            while True:
                try:
                    header, blob_buf, bytes_in, bytes_saved_in = _recv_frame_full(
                        sock,
                        max_payload_bytes=coord._max_payload_bytes,
                        allow_clean_eof=True,
                    )
                except ConnectionClosedError:
                    return
                except TransportError as exc:
                    if "timed out" not in str(exc).lower():
                        try:
                            sock.settimeout(min(coord._socket_timeout, 0.25))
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

                keep_open = coord._dispatch_rpc(
                    responder,
                    header,
                    blob_buf,
                    bytes_in,
                    bytes_saved_in=bytes_saved_in,
                )
                if not keep_open:
                    return
        finally:
            if wrapped_tls:
                try:
                    sock.close()
                except OSError:
                    pass


class FederatedCoordinatorServer:
    """Thread-safe binary TCP/TLS and QUIC coordinator for hierarchical async federated training."""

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
        tls: str | None = None,
        tls_cert: str | None = None,
        tls_key: str | None = None,
        transport: str = "tcp",
        quic_streams: int = 4,
        wire_compression: str = "none",
        max_connections: int = 256,
        max_concurrent_transfers: int = 4,
        dead_socket_timeout: float | None = None,
        coordinator_epoch: str | None = None,
        next_worker_id: int = 1,
        worker_lease_seconds: float = 45.0,
        heartbeat_interval: float = 10.0,
        max_snapshot_lag: int = 25,
        snapshot_refresh_timeout: float | None = None,
        stagger_offset: int = 0,
        model_contract_sha256: str = "",
        data_contract_sha256: str = "",
        strict_config_parity: bool = False,
        allow_heterogeneous_batch_size: bool = True,
        allow_heterogeneous_precision: bool = True,
        master_batch_size: int | None = None,
        master_precision: str | None = None,
        capability_validator: Callable[[dict[str, Any]], tuple[bool, str | None]] | None = None,
        admission_validator: Callable[[str | None, tuple[str | None, ...]], str | None] | None = None,
        swarm_policy: dict[str, Any] | None = None,
        contract_payload: dict[str, Any] | None = None,
        on_swarm_event: Callable[[dict[str, Any]], None] | None = None,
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
        if socket_timeout is not None and socket_timeout <= 0:
            raise ValueError("socket_timeout must be positive")
        if transport not in VALID_TRANSPORTS:
            raise ValueError(f"Invalid transport {transport!r}; expected one of {VALID_TRANSPORTS}")
        if type(quic_streams) is not int or quic_streams < 1 or quic_streams > 16:
            raise ValueError(f"quic_streams must be an int in 1..16, got {quic_streams!r}")
        if wire_compression not in VALID_WIRE_COMPRESSIONS:
            raise ValueError(
                f"Invalid wire_compression {wire_compression!r}; expected one of {VALID_WIRE_COMPRESSIONS}"
            )
        if tls is None:
            resolved_tls = "auto" if transport in ("quic", "dual") else "off"
        else:
            resolved_tls = str(tls)
        if resolved_tls not in _VALID_TLS_MODES:
            raise ValueError(f"Invalid tls mode {resolved_tls!r}; expected one of {_VALID_TLS_MODES}")
        if transport in ("quic", "dual") and resolved_tls == "off":
            raise ValueError(f"transport={transport!r} requires TLS (tls='auto' or tls='cert')")
        if resolved_tls == "cert" and (not tls_cert or not tls_key):
            raise ValueError("tls_cert and tls_key are required when tls == 'cert'")
        if max_connections < 1:
            raise ValueError("max_connections must be >= 1")
        if max_concurrent_transfers < 1:
            raise ValueError("max_concurrent_transfers must be >= 1")
        if dead_socket_timeout is not None and dead_socket_timeout <= 0:
            raise ValueError("dead_socket_timeout must be positive")
        if next_worker_id < 1:
            raise ValueError("next_worker_id must be >= 1")
        if worker_lease_seconds <= 0:
            raise ValueError("worker_lease_seconds must be positive")
        if heartbeat_interval <= 0:
            raise ValueError("heartbeat_interval must be positive")
        if max_snapshot_lag < 0:
            raise ValueError("max_snapshot_lag must be >= 0")
        if snapshot_refresh_timeout is not None and snapshot_refresh_timeout < 0:
            raise ValueError("snapshot_refresh_timeout must be >= 0")
        if stagger_offset < 0:
            raise ValueError("stagger_offset must be >= 0")

        self._host = str(host)
        self._port = int(port)
        self._transport = str(transport)
        self._quic_streams = int(quic_streams)
        self._wire_compression = str(wire_compression)
        self._token_bytes: bytes | None = (
            token.encode("utf-8") if (token is not None and token != "") else None
        )
        self._max_payload_bytes = int(max_payload_bytes)
        self._sync_timeout = float(sync_timeout)
        self._poll_timeout = float(poll_timeout)
        self._socket_timeout: float = (
            float(socket_timeout) if socket_timeout is not None else min(self._sync_timeout, 60.0)
        )
        self._max_connections = int(max_connections)
        self._max_concurrent_transfers = int(max_concurrent_transfers)
        self._transfer_sem = threading.BoundedSemaphore(self._max_concurrent_transfers)
        self._active_transfers: int = 0
        self._dead_socket_timeout: float = (
            float(dead_socket_timeout)
            if dead_socket_timeout is not None
            else max(300.0, float(sync_timeout), float(worker_lease_seconds) * 2.0)
        )

        self._tls_mode = resolved_tls
        self._tls_cert_path: str | None = str(tls_cert) if tls_cert else None
        self._tls_key_path: str | None = str(tls_key) if tls_key else None
        self._resolved_tls_cert_path: str | None = None
        self._resolved_tls_key_path: str | None = None
        self._tls_tempdir: str | None = None
        self._ssl_context: ssl.SSLContext | None = None
        self._tls_pin: str | None = None

        self._coordinator_epoch: str = (
            str(coordinator_epoch) if coordinator_epoch else uuid.uuid4().hex
        )
        self._worker_lease_seconds = float(worker_lease_seconds)
        self._heartbeat_interval = float(heartbeat_interval)
        self._max_snapshot_lag = int(max_snapshot_lag)
        self._snapshot_refresh_timeout = (
            float(snapshot_refresh_timeout)
            if snapshot_refresh_timeout is not None
            else min(1.0, self._poll_timeout, self._sync_timeout)
        )
        self._stagger_offset = int(stagger_offset)

        self._cond = threading.Condition(threading.RLock())
        self._stop_event = threading.Event()
        self._phase: str = initial_phase
        self._master_version: int = 0
        self._master_step: int = 0
        self._effective_steps: int = 0
        self._snapshot_step: int = 0
        self._snapshot_refresh_requested: bool = False
        self._join_snapshot_requested: bool = False
        self._expect_join_optimizers: bool = False
        self._config_sha256: str = str(config_sha256)
        self._frozen_sha256: str = str(frozen_sha256)
        self._model_contract_sha256: str = str(model_contract_sha256)
        self._data_contract_sha256: str = str(data_contract_sha256)
        self._strict_config_parity: bool = bool(strict_config_parity)
        self._allow_heterogeneous_batch_size: bool = bool(allow_heterogeneous_batch_size)
        self._allow_heterogeneous_precision: bool = bool(allow_heterogeneous_precision)
        self._master_batch_size: int | None = (
            int(master_batch_size) if master_batch_size is not None else None
        )
        self._master_precision: str | None = (
            str(master_precision) if master_precision is not None else None
        )
        self._capability_validator = capability_validator
        self._admission_validator = admission_validator
        self._swarm_policy: dict[str, Any] | None = (
            dict(swarm_policy) if swarm_policy is not None else None
        )
        self._contract_payload: dict[str, Any] | None = (
            dict(contract_payload) if contract_payload is not None else None
        )
        self._on_swarm_event = on_swarm_event

        self._latest_state_payload: Any = None
        self._latest_state_packed: tuple[dict[str, Any], memoryview] | None = None
        self._snapshot_seq: int = 0
        self._latest_state_version: int = 0
        self._snapshot_pack_lock = threading.Lock()
        self._packed_snapshot_cache: dict[tuple[int, bool], _PackedSnapshot] = {}
        self._packed_snapshot_zlib_cache: dict[tuple[int, bool], _PackedSnapshot] = {}
        self._packed_delta_cache: dict[tuple[int, int, bool], _PackedSnapshot] = {}
        self._snapshot_pack_count: int = 0
        self._snapshot_cache_hits: int = 0

        self._workers: dict[int, WorkerRecord] = {}
        self._next_worker_id: int = int(next_worker_id)
        self._sync_queue: deque[PendingSync] = deque()
        self._inflight_syncs: dict[int, PendingSync] = {}
        self._inflight_sync_ids: dict[str, PendingSync] = {}
        self._applied_syncs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_applied_syncs: int = _MAX_APPLIED_SYNCS
        self._total_syncs: int = 0
        self._bytes_in: int = 0
        self._bytes_out: int = 0
        self._delta_replies_sent: int = 0
        self._full_replies_sent: int = 0
        self._bytes_saved_delta: int = 0
        self._bytes_saved_compression: int = 0
        self._rejected_connections: int = 0
        self._active_rpc_handlers: int = 0

        self._tcp_server: _CoordinatorTCPServer | None = None
        self._quic_server: Any = None
        self._executor: ThreadPoolExecutor | None = None
        self._serve_thread: threading.Thread | None = None
        self._sweeper_thread: threading.Thread | None = None
        self._bound_address: tuple[str, int] | None = None
        self._stopped: bool = False

    # ------------------------------------------------------------------
    # Lifecycle & Properties
    # ------------------------------------------------------------------

    def _setup_tls(self) -> None:
        if self._tls_mode == "off":
            self._ssl_context = None
            self._tls_pin = None
            self._resolved_tls_cert_path = None
            self._resolved_tls_key_path = None
            return
        if self._tls_mode == "auto":
            tempdir = tempfile.mkdtemp(prefix="hypergan-fed-tls-")
            try:
                os.chmod(tempdir, 0o700)
            except OSError:
                pass
            self._tls_tempdir = tempdir
            try:
                cert_path, key_path, pin = _generate_self_signed_tls_files(tempdir, self._host)
                ctx = _build_server_ssl_context(cert_path, key_path)
            except Exception:
                shutil.rmtree(tempdir, ignore_errors=True)
                self._tls_tempdir = None
                raise
            self._ssl_context = ctx
            self._tls_pin = pin
            self._resolved_tls_cert_path = cert_path
            self._resolved_tls_key_path = key_path
            return
        if self._tls_mode == "cert":
            assert self._tls_cert_path is not None and self._tls_key_path is not None
            with open(self._tls_cert_path, "r", encoding="utf-8") as fh:
                pin = _cert_pem_to_pin(fh.read())
            self._ssl_context = _build_server_ssl_context(self._tls_cert_path, self._tls_key_path)
            self._tls_pin = pin
            self._resolved_tls_cert_path = self._tls_cert_path
            self._resolved_tls_key_path = self._tls_key_path

    def _cleanup_tls_tempdir(self) -> None:
        tempdir = self._tls_tempdir
        self._tls_tempdir = None
        if tempdir:
            shutil.rmtree(tempdir, ignore_errors=True)

    def _lease_sweeper_loop(self) -> None:
        interval = min(1.0, max(0.02, self._worker_lease_seconds / 4.0))
        while not self._stop_event.wait(timeout=interval):
            try:
                self.sweep_expired_workers()
            except Exception:
                pass

    def _emit_swarm_event(self, payload: dict[str, Any]) -> None:
        cb = self._on_swarm_event
        if cb is None:
            return
        try:
            cb(dict(payload))
        except Exception:
            pass

    def _record_rejected_connection(self) -> None:
        with self._cond:
            self._rejected_connections += 1

    def _start_quic_listener(self, host: str, port: int) -> Any:
        from .quic_transport import QuicCoordinatorServer

        assert self._resolved_tls_cert_path is not None and self._resolved_tls_key_path is not None
        quic_srv = QuicCoordinatorServer(
            host=host,
            port=port,
            coordinator=self,
            cert_path=self._resolved_tls_cert_path,
            key_path=self._resolved_tls_key_path,
            quic_streams=self._quic_streams,
            worker_lease_seconds=self._worker_lease_seconds,
            max_payload_bytes=self._max_payload_bytes,
            max_connections=self._max_connections,
        )
        quic_srv.start()
        return quic_srv

    def start(self) -> FederatedCoordinatorServer:
        """Bind TCP/TLS and/or QUIC sockets synchronously and launch accept + lease-sweeper loops."""
        with self._cond:
            if self._tcp_server is not None or self._quic_server is not None:
                return self
            if self._stopped:
                raise RuntimeError("FederatedCoordinatorServer cannot be restarted after stop()")
            self._setup_tls()
            tcp_server: _CoordinatorTCPServer | None = None
            quic_server: Any = None
            executor: ThreadPoolExecutor | None = None
            try:
                if self._transport == "tcp":
                    tcp_server = _CoordinatorTCPServer(
                        (self._host, self._port),
                        _CoordinatorRequestHandler,
                        self,
                        max_connections=self._max_connections,
                    )
                    addr = tcp_server.server_address
                    bound_host, bound_port = str(addr[0]), int(addr[1])
                elif self._transport == "quic":
                    executor = ThreadPoolExecutor(
                        max_workers=self._max_connections,
                        thread_name_prefix=f"hypergan-fed-quic-{self._port}",
                    )
                    self._executor = executor
                    quic_server = self._start_quic_listener(self._host, self._port)
                    bound_host, bound_port = quic_server.bound_address
                else:  # dual
                    executor = ThreadPoolExecutor(
                        max_workers=self._max_connections,
                        thread_name_prefix=f"hypergan-fed-dual-{self._port}",
                    )
                    self._executor = executor
                    max_attempts = 16 if self._port == 0 else 1
                    last_os_err: OSError | None = None
                    bound_host, bound_port = self._host, self._port
                    for _attempt in range(max_attempts):
                        cand_tcp = _CoordinatorTCPServer(
                            (self._host, self._port),
                            _CoordinatorRequestHandler,
                            self,
                            max_connections=self._max_connections,
                        )
                        addr = cand_tcp.server_address
                        cand_host, cand_port = str(addr[0]), int(addr[1])
                        try:
                            cand_quic = self._start_quic_listener(cand_host, cand_port)
                        except OSError as exc:
                            last_os_err = exc
                            try:
                                cand_tcp.server_close()
                            except Exception:
                                pass
                            if self._port != 0:
                                raise
                            continue
                        tcp_server = cand_tcp
                        quic_server = cand_quic
                        bound_host, bound_port = cand_host, cand_port
                        break
                    if tcp_server is None or quic_server is None:
                        raise OSError(
                            f"Failed to co-bind dual TCP+QUIC listeners on {self._host}:{self._port}: {last_os_err}"
                        )
            except Exception:
                if quic_server is not None:
                    try:
                        quic_server.stop()
                    except Exception:
                        pass
                if tcp_server is not None:
                    try:
                        tcp_server.server_close()
                    except Exception:
                        pass
                if executor is not None:
                    executor.shutdown(wait=False, cancel_futures=True)
                    self._executor = None
                self._cleanup_tls_tempdir()
                raise

            self._bound_address = (bound_host, bound_port)
            self._tcp_server = tcp_server
            self._quic_server = quic_server
            self._stop_event.clear()

            if tcp_server is not None:
                thread = threading.Thread(
                    target=tcp_server.serve_forever,
                    kwargs={"poll_interval": 0.05},
                    name=f"hypergan-fed-coord-{bound_port}",
                    daemon=True,
                )
                self._serve_thread = thread
                thread.start()

            sweeper = threading.Thread(
                target=self._lease_sweeper_loop,
                name=f"hypergan-fed-sweep-{bound_port}",
                daemon=True,
            )
            self._sweeper_thread = sweeper
            sweeper.start()
        return self

    def stop(self, *, drain_timeout: float = 1.0, phase: str | None = None) -> None:
        """Transition to ``stopped`` (or ``restarting``), wake blocked workers cleanly, and shut down TCP/TLS + QUIC."""
        self._stop_event.set()
        if phase is None:
            with self._cond:
                stop_phase = "restarting" if self._phase == "restarting" else "stopped"
        else:
            stop_phase = str(phase)
        self.set_phase(stop_phase)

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
            quic_server = self._quic_server
            executor = self._executor
            serve_thread = self._serve_thread
            sweeper_thread = self._sweeper_thread
            self._tcp_server = None
            self._quic_server = None
            self._executor = None
            self._serve_thread = None
            self._sweeper_thread = None
            self._stopped = True

        if tcp_server is not None:
            tcp_server._closing = True
            try:
                tcp_server.shutdown()
            finally:
                tcp_server.server_close()
        if quic_server is not None:
            try:
                quic_server.stop()
            except Exception:
                pass
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if serve_thread is not None and serve_thread.is_alive():
            serve_thread.join(timeout=5.0)
        if sweeper_thread is not None and sweeper_thread.is_alive():
            sweeper_thread.join(timeout=2.0)
        self._cleanup_tls_tempdir()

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
    def transport(self) -> str:
        return self._transport

    @property
    def wire_compression(self) -> str:
        return self._wire_compression

    @property
    def tls_enabled(self) -> bool:
        return self._ssl_context is not None

    @property
    def tls_pin(self) -> str | None:
        return self._tls_pin

    @property
    def quic_uri(self) -> str | None:
        if self._transport not in ("quic", "dual") or self._bound_address is None:
            return None
        host, port = self._bound_address
        base = _format_master_uri("quic", host, port)
        if self._tls_pin:
            return f"{base}?pin={self._tls_pin}"
        return base

    @property
    def uri(self) -> str:
        if self._transport == "quic":
            q = self.quic_uri
            assert q is not None
            return q
        host, port = self.bound_address
        scheme = "tls" if self._ssl_context is not None else "tcp"
        return _format_master_uri(scheme, host, port)

    @property
    def pinned_uri(self) -> str:
        base = self.uri
        if "?pin=" in base:
            return base
        if self._ssl_context is not None and self._tls_pin:
            return f"{base}?pin={self._tls_pin}"
        return base

    @property
    def coordinator_epoch(self) -> str:
        return self._coordinator_epoch

    @property
    def next_worker_id(self) -> int:
        with self._cond:
            return self._next_worker_id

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
    def snapshot_step(self) -> int:
        with self._cond:
            return self._snapshot_step

    @property
    def config_sha256(self) -> str:
        return self._config_sha256

    @property
    def frozen_sha256(self) -> str:
        return self._frozen_sha256

    @property
    def model_contract_sha256(self) -> str:
        return self._model_contract_sha256

    @property
    def data_contract_sha256(self) -> str:
        return self._data_contract_sha256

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

    @property
    def active_connections(self) -> int:
        tcp_server = self._tcp_server
        quic_server = self._quic_server
        tcp_cnt = tcp_server.active_connections if tcp_server is not None else 0
        quic_cnt = quic_server.active_connections if quic_server is not None else 0
        return tcp_cnt + quic_cnt

    @property
    def rejected_connections(self) -> int:
        with self._cond:
            return self._rejected_connections

    @property
    def max_concurrent_transfers(self) -> int:
        return self._max_concurrent_transfers

    @property
    def active_transfers(self) -> int:
        with self._cond:
            return self._active_transfers

    @property
    def snapshot_pack_count(self) -> int:
        with self._cond:
            return self._snapshot_pack_count

    @property
    def snapshot_cache_hits(self) -> int:
        with self._cond:
            return self._snapshot_cache_hits

    @property
    def delta_replies_sent(self) -> int:
        with self._cond:
            return self._delta_replies_sent

    @property
    def full_replies_sent(self) -> int:
        with self._cond:
            return self._full_replies_sent

    @property
    def bytes_saved_delta(self) -> int:
        with self._cond:
            return self._bytes_saved_delta

    @property
    def bytes_saved_compression(self) -> int:
        with self._cond:
            return self._bytes_saved_compression

    def status_snapshot(self) -> dict[str, Any]:
        """Return a lightweight JSON-serializable summary of coordinator telemetry."""
        with self._cond:
            active_workers = sum(
                1 for rec in self._workers.values() if rec.active and rec.state != "joining"
            )
            stale_workers = sum(1 for rec in self._workers.values() if rec.active and rec.state == "stale")
            quarantined_workers = sum(1 for rec in self._workers.values() if rec.state == "quarantined")
            dropped_workers = sum(1 for rec in self._workers.values() if rec.state == "dropped")
            return {
                "status": "ok",
                "phase": self._phase,
                "coordinator_epoch": self._coordinator_epoch,
                "master_version": self._master_version,
                "master_step": self._master_step,
                "effective_steps": self._effective_steps,
                "snapshot_step": self._snapshot_step,
                "active_workers": active_workers,
                "stale_workers": stale_workers,
                "quarantined_workers": quarantined_workers,
                "dropped_workers": dropped_workers,
                "total_workers": len(self._workers),
                "queue_depth": len(self._sync_queue),
                "total_syncs": self._total_syncs,
                "bytes_in": self._bytes_in,
                "bytes_out": self._bytes_out,
                "active_connections": self.active_connections,
                "max_connections": self._max_connections,
                "active_transfers": self._active_transfers,
                "max_concurrent_transfers": self._max_concurrent_transfers,
                "rejected_connections": self._rejected_connections,
                "snapshot_pack_count": self._snapshot_pack_count,
                "snapshot_cache_hits": self._snapshot_cache_hits,
                "tls_enabled": self._ssl_context is not None,
                "transport": self._transport,
                "quic_uri": self.quic_uri,
                "wire_compression": self._wire_compression,
                "delta_replies_sent": self._delta_replies_sent,
                "full_replies_sent": self._full_replies_sent,
                "bytes_saved_delta": self._bytes_saved_delta,
                "bytes_saved_compression": self._bytes_saved_compression,
            }

    def roster_snapshot(self) -> list[dict[str, Any]]:
        """Return a JSON-serializable list of worker telemetry records sorted by worker_id."""
        with self._cond:
            now = time.time()
            roster: list[dict[str, Any]] = []
            for wid in sorted(self._workers):
                rec = self._workers[wid]
                mean_staleness = (rec.staleness_sum / rec.sync_count) if rec.sync_count > 0 else 0.0
                lease_rem = (
                    max(0.0, rec.lease_deadline - now)
                    if (rec.active and rec.lease_deadline > 0.0)
                    else 0.0
                )
                roster.append(
                    {
                        "worker_id": rec.worker_id,
                        "session_id": rec.session_id,
                        "label": rec.label,
                        "hostname": rec.hostname,
                        "remote_addr": rec.remote_addr,
                        "transport_proto": rec.transport_proto,
                        "gpu_name": rec.gpu_name,
                        "gpu_count": rec.gpu_count,
                        "batch_size": rec.batch_size,
                        "precision": rec.precision,
                        "state": rec.state,
                        "active": rec.active,
                        "registered_at": rec.registered_at,
                        "last_seen": rec.last_seen,
                        "disconnected_at": rec.disconnected_at,
                        "disconnect_reason": rec.disconnect_reason,
                        "lease_deadline": rec.lease_deadline,
                        "lease_remaining_s": lease_rem,
                        "sync_count": rec.sync_count,
                        "syncs_rejected": rec.syncs_rejected,
                        "consecutive_rejections": rec.consecutive_rejections,
                        "total_local_steps": rec.total_local_steps,
                        "round_progress_steps": rec.round_progress_steps,
                        "round_target_steps": rec.round_target_steps,
                        "local_steps_per_second": rec.local_steps_per_second,
                        "rtt_ms_ema": rec.rtt_ms_ema,
                        "last_staleness": rec.last_staleness,
                        "mean_staleness": mean_staleness,
                        "last_delta_norm": rec.last_delta_norm,
                        "last_local_steps": rec.last_local_steps,
                        "last_step_delta_norm": rec.last_step_delta_norm,
                        "bytes_in": rec.bytes_in,
                        "bytes_out": rec.bytes_out,
                        "gpu_util_pct": rec.gpu_util_pct,
                        "sync_stall_ms_ema": rec.sync_stall_ms_ema,
                        "async_overlap_enabled": bool(rec.async_overlap_enabled),
                        "metadata": dict(rec.metadata),
                    }
                )
            return roster

    # ------------------------------------------------------------------
    # Master-Side Non-Blocking Methods
    # ------------------------------------------------------------------

    def set_step_progress(self, master_step: int, effective_steps: int) -> None:
        """Update live master/effective step counters without publishing a new snapshot."""
        with self._cond:
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)

    def consume_snapshot_refresh_request(self) -> bool:
        """Return True (once) if a late-joining worker requested a fresher snapshot."""
        with self._cond:
            requested = self._snapshot_refresh_requested
            self._snapshot_refresh_requested = False
            return requested

    def consume_join_snapshot_request(self) -> bool:
        """Return True (once) if a joining worker needs an optimizer-inclusive bootstrap snapshot."""
        with self._cond:
            requested = self._join_snapshot_requested
            self._join_snapshot_requested = False
            return requested

    def latest_snapshot_payload(self) -> Any:
        """Return the currently cached snapshot payload without triggering GPU extraction."""
        with self._cond:
            return self._latest_state_payload

    def _capture_latest_snapshot_locked(
        self,
        *,
        strip_opt: bool = False,
        allow_zstd: bool = True,
    ) -> tuple[_PackedSnapshot | None, tuple[int, int, bool, Any] | None]:
        """Capture cached snapshot entry or lazy-pack ref while holding ``self._cond``."""
        if self._latest_state_payload is None:
            return None, None
        key = (self._latest_state_version, bool(strip_opt))
        use_zlib_fallback = (
            not allow_zstd
            and self._wire_compression in ("auto", "zstd")
            and is_zstd_available()
        )
        cache = self._packed_snapshot_zlib_cache if use_zlib_fallback else self._packed_snapshot_cache
        cached = cache.get(key)
        if cached is not None:
            return cached, None
        return None, (
            self._snapshot_seq,
            self._latest_state_version,
            bool(strip_opt),
            self._latest_state_payload,
        )

    def _get_or_pack_snapshot(
        self,
        *,
        seq: int,
        version: int,
        strip_opt: bool,
        fallback_payload: Any,
        allow_zstd: bool = True,
    ) -> _PackedSnapshot:
        """Lazily pack and compress immutable snapshot bytes once per ``(version, strip_opt)``."""
        cache_key = (int(version), bool(strip_opt))
        use_zlib_fallback = (
            not allow_zstd
            and self._wire_compression in ("auto", "zstd")
            and is_zstd_available()
        )
        with self._cond:
            if self._snapshot_seq == seq:
                cache = self._packed_snapshot_zlib_cache if use_zlib_fallback else self._packed_snapshot_cache
                cached = cache.get(cache_key)
                if cached is not None:
                    self._snapshot_cache_hits += 1
                    return cached
        with self._snapshot_pack_lock:
            with self._cond:
                if self._snapshot_seq == seq:
                    cache = self._packed_snapshot_zlib_cache if use_zlib_fallback else self._packed_snapshot_cache
                    cached = cache.get(cache_key)
                    if cached is not None:
                        self._snapshot_cache_hits += 1
                        return cached
            source = _strip_optimizers_payload(fallback_payload) if strip_opt else fallback_payload
            if self._wire_compression == "none":
                packed = _pack_snapshot(source)
            else:
                packed = _pack_snapshot(
                    source,
                    wire_compression=self._wire_compression,
                    allow_zstd=not use_zlib_fallback,
                )
            with self._cond:
                self._snapshot_pack_count += 1
                if self._snapshot_seq == seq:
                    if use_zlib_fallback:
                        self._packed_snapshot_zlib_cache[cache_key] = packed
                    else:
                        self._packed_snapshot_cache[cache_key] = packed
                        if not strip_opt:
                            self._latest_state_packed = (packed.packed_meta, packed.blob)
            return packed

    def _get_or_pack_delta_reply(
        self,
        *,
        seq: int,
        base_version: int,
        target_version: int,
        delta_payload: Any,
        allow_zstd: bool = True,
    ) -> _PackedSnapshot:
        """Lazily pack and compress a Master->Worker delta once per ``(base_version, target_version)``."""
        use_zstd = not (
            not allow_zstd
            and self._wire_compression in ("auto", "zstd")
            and is_zstd_available()
        )
        cache_key = (int(base_version), int(target_version), bool(use_zstd))
        with self._cond:
            if self._snapshot_seq == seq:
                cached = self._packed_delta_cache.get(cache_key)
                if cached is not None:
                    return cached
        with self._snapshot_pack_lock:
            with self._cond:
                if self._snapshot_seq == seq:
                    cached = self._packed_delta_cache.get(cache_key)
                    if cached is not None:
                        return cached
            if self._wire_compression == "none":
                packed = _pack_snapshot(delta_payload)
            else:
                packed = _pack_snapshot(
                    delta_payload,
                    wire_compression=self._wire_compression,
                    allow_zstd=use_zstd,
                )
            with self._cond:
                if self._snapshot_seq == seq:
                    self._packed_delta_cache[cache_key] = packed
            return packed

    def _resolve_snapshot(
        self,
        cached: _PackedSnapshot | None,
        ref: tuple[int, int, bool, Any] | None,
        *,
        allow_zstd: bool = True,
    ) -> _PackedSnapshot | None:
        if cached is not None:
            with self._cond:
                self._snapshot_cache_hits += 1
            return cached
        if ref is None:
            return None
        seq, version, strip_opt, payload = ref
        return self._get_or_pack_snapshot(
            seq=seq,
            version=version,
            strip_opt=strip_opt,
            fallback_payload=payload,
            allow_zstd=allow_zstd,
        )

    def publish_active(
        self,
        master_version: int,
        master_step: int,
        effective_steps: int,
        state_payload: Any,
        *,
        lazy: bool = False,
    ) -> None:
        """Flip phase to ``active``, cache snapshot, and immediately wake warmup waiters."""
        if state_payload is not None and not lazy:
            packed = (
                _pack_snapshot(state_payload)
                if self._wire_compression == "none"
                else _pack_snapshot(state_payload, wire_compression=self._wire_compression)
            )
        else:
            packed = None
        with self._cond:
            now = time.time()
            self._phase = "active"
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)
            self._snapshot_step = int(master_step)
            self._snapshot_refresh_requested = False
            if isinstance(state_payload, Mapping) and state_payload.get("optimizers") is not None:
                self._expect_join_optimizers = True
                self._join_snapshot_requested = False
            self._snapshot_seq += 1
            self._latest_state_version = int(master_version)
            self._latest_state_payload = state_payload
            self._packed_snapshot_cache.clear()
            self._packed_snapshot_zlib_cache.clear()
            self._packed_delta_cache.clear()
            if packed is not None:
                self._packed_snapshot_cache[(int(master_version), False)] = packed
                self._latest_state_packed = (packed.packed_meta, packed.blob)
                self._snapshot_pack_count += 1
            else:
                self._latest_state_packed = None
            for rec in self._workers.values():
                if rec.active and rec.state == "warmup":
                    rec.state = "training"
                    rec.last_seen = now
                    rec.lease_deadline = now + self._worker_lease_seconds
            self._cond.notify_all()

    def update_snapshot(
        self,
        master_version: int,
        master_step: int,
        effective_steps: int,
        state_payload: Any,
        *,
        lazy: bool = False,
    ) -> None:
        """Update cached trainable state snapshot for late-joining workers and wake waiters."""
        if state_payload is not None and not lazy:
            packed = (
                _pack_snapshot(state_payload)
                if self._wire_compression == "none"
                else _pack_snapshot(state_payload, wire_compression=self._wire_compression)
            )
        else:
            packed = None
        with self._cond:
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)
            self._snapshot_step = int(master_step)
            self._snapshot_refresh_requested = False
            if isinstance(state_payload, Mapping) and state_payload.get("optimizers") is not None:
                self._expect_join_optimizers = True
                self._join_snapshot_requested = False
            self._snapshot_seq += 1
            self._latest_state_version = int(master_version)
            self._latest_state_payload = state_payload
            self._packed_snapshot_cache.clear()
            self._packed_snapshot_zlib_cache.clear()
            self._packed_delta_cache.clear()
            if packed is not None:
                self._packed_snapshot_cache[(int(master_version), False)] = packed
                self._latest_state_packed = (packed.packed_meta, packed.blob)
                self._snapshot_pack_count += 1
            else:
                self._latest_state_packed = None
            self._cond.notify_all()

    def sweep_expired_workers(self, now: float | None = None) -> list[int]:
        """Transition silent workers ``active -> stale -> dropped`` and prune inactive history."""
        events: list[dict[str, Any]] = []
        dropped_ids: list[int] = []
        ts = time.time() if now is None else float(now)

        with self._cond:
            stale_threshold = 2.0 * self._heartbeat_interval
            for wid, rec in list(self._workers.items()):
                if not rec.active:
                    continue
                silent_s = max(0.0, ts - rec.last_seen)
                if rec.active_rpc_count > 0 and silent_s < self._dead_socket_timeout:
                    # Worker has an active in-flight RPC/transfer (e.g. downloading a large
                    # REGISTER/POLL_WARMUP/SYNC snapshot or waiting for a transfer slot).
                    # Never mark stale or dropped during live RPCs unless silent past the
                    # generous dead-socket cap.
                    continue
                if rec.lease_deadline > 0.0 and ts >= rec.lease_deadline:
                    rec.active = False
                    rec.state = "dropped"
                    rec.disconnected_at = ts
                    rec.disconnect_reason = "lease_expired"
                    dropped_ids.append(wid)
                    events.append(
                        {
                            "event": "worker_dropped",
                            "timestamp": ts,
                            "worker_id": wid,
                            "session_id": rec.session_id,
                            "label": rec.label,
                            "gpu_name": rec.gpu_name,
                            "gpu_count": rec.gpu_count,
                            "reason": "lease_expired",
                            "silent_seconds": silent_s,
                        }
                    )
                elif rec.state not in ("stale", "dropped", "deregistered", "quarantined") and silent_s >= stale_threshold:
                    rec.state = "stale"
                    events.append(
                        {
                            "event": "worker_stale",
                            "timestamp": ts,
                            "worker_id": wid,
                            "session_id": rec.session_id,
                            "label": rec.label,
                            "gpu_name": rec.gpu_name,
                            "gpu_count": rec.gpu_count,
                            "silent_seconds": silent_s,
                        }
                    )

            # Prune inactive worker history beyond _MAX_INACTIVE_WORKERS (256)
            inactive = [
                (rec.disconnected_at if rec.disconnected_at is not None else rec.last_seen, wid)
                for wid, rec in self._workers.items()
                if not rec.active and rec.state != "joining"
            ]
            if len(inactive) > _MAX_INACTIVE_WORKERS:
                inactive.sort()
                for _, old_wid in inactive[: len(inactive) - _MAX_INACTIVE_WORKERS]:
                    self._workers.pop(old_wid, None)

        for ev in events:
            self._emit_swarm_event(ev)
        return dropped_ids

    def quarantine_worker(self, worker_id: int, reason: str = "quarantined") -> bool:
        """Mark a worker quarantined, reject its queued syncs, and emit an event."""
        event: dict[str, Any] | None = None
        wid = int(worker_id)
        with self._cond:
            rec = self._workers.get(wid)
            if rec is None:
                return False
            now = time.time()
            rec.active = False
            rec.state = "quarantined"
            rec.disconnected_at = now
            rec.disconnect_reason = str(reason)

            # Reject any queued syncs from this worker immediately.
            remaining_queue: deque[PendingSync] = deque()
            quarantined_header = {
                "status": "quarantined",
                "phase": "stopped",
                "merge_status": "quarantined",
                "master_version": self._master_version,
                "master_step": self._master_step,
                "effective_steps": self._effective_steps,
                "coordinator_epoch": self._coordinator_epoch,
                "has_state": False,
                "error": str(reason),
            }
            while self._sync_queue:
                pending = self._sync_queue.popleft()
                if pending.worker_id == wid:
                    self._inflight_syncs.pop(id(pending), None)
                    if pending.sync_id is not None and self._inflight_sync_ids.get(pending.sync_id) is pending:
                        self._inflight_sync_ids.pop(pending.sync_id, None)
                    if not pending.reply_event.is_set():
                        pending._reply_packed = None
                        pending._reply_snapshot = None
                        pending._reply_snapshot_ref = None
                        pending._reply_delta_payload = None
                        pending._reply_delta_base_version = None
                        pending.reply_payload = None
                        pending.reply_header = dict(quarantined_header)
                        pending.reply_event.set()
                else:
                    remaining_queue.append(pending)
            self._sync_queue = remaining_queue

            event = {
                "event": "worker_quarantined",
                "timestamp": now,
                "worker_id": wid,
                "session_id": rec.session_id,
                "label": rec.label,
                "gpu_name": rec.gpu_name,
                "gpu_count": rec.gpu_count,
                "reason": str(reason),
            }

        if event is not None:
            self._emit_swarm_event(event)
        return True

    def record_worker_sync_metrics(
        self,
        worker_id: int,
        *,
        staleness: int | float | None = None,
        delta_norm: float | None = None,
        local_steps: int | None = None,
        step_delta_norm: float | None = None,
        rejected: bool = False,
        count_strike: bool = True,
        local_steps_per_second: float | None = None,
    ) -> None:
        """Record per-worker staleness, delta norm, rejection, or throughput telemetry."""
        with self._cond:
            rec = self._workers.get(int(worker_id))
            if rec is None:
                return
            if staleness is not None:
                rec.last_staleness = int(staleness)
                rec.staleness_sum += float(staleness)
            valid_steps: int | None = None
            if local_steps is not None and not isinstance(local_steps, bool):
                steps_int = int(local_steps)
                if steps_int > 0:
                    valid_steps = steps_int
            if delta_norm is not None:
                rec.last_delta_norm = float(delta_norm)
            if delta_norm is not None or step_delta_norm is not None:
                rec.last_local_steps = valid_steps
            if step_delta_norm is not None:
                rec.last_step_delta_norm = float(step_delta_norm)
            elif delta_norm is not None:
                if valid_steps is not None:
                    rec.last_step_delta_norm = float(delta_norm) / math.sqrt(float(max(1, valid_steps)))
                else:
                    rec.last_step_delta_norm = None
            if local_steps_per_second is not None:
                rec.local_steps_per_second = float(local_steps_per_second)
            if rejected:
                rec.syncs_rejected += 1
                if count_strike:
                    rec.consecutive_rejections += 1
            else:
                rec.consecutive_rejections = 0

    def drain_pending(
        self,
        *,
        quorum: int = 1,
        grace_seconds: float = 0.0,
        max_items: int | None = None,
        claim: bool = False,
    ) -> list[PendingSync]:
        """Non-blockingly pop pending worker syncs in FIFO order.

        When ``quorum > 1``, returns items only once ``len(sync_queue) >= quorum``
        or the oldest queued item has waited at least ``grace_seconds``.
        With ``claim=True``, the caller commits to completing each item or
        stopping the coordinator. A timed-out wait cannot free its sync ID
        for resubmission while the training thread is applying the update.
        """
        with self._cond:
            # Drop any abandoned entries at the front before evaluating quorum/grace.
            while self._sync_queue and self._sync_queue[0].abandoned:
                stale_pending = self._sync_queue.popleft()
                self._inflight_syncs.pop(id(stale_pending), None)
                if stale_pending.sync_id is not None and self._inflight_sync_ids.get(stale_pending.sync_id) is stale_pending:
                    self._inflight_sync_ids.pop(stale_pending.sync_id, None)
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
            drained: list[PendingSync] = []
            for _ in range(count):
                item = self._sync_queue.popleft()
                if not item.abandoned:
                    item.claimed = claim
                    drained.append(item)
            return drained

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
        strip_reply_optimizers: bool = False,
        reply_delta_payload: Any = None,
        delta_base_version: int | None = None,
    ) -> None:
        """Populate ``pending``'s reply slot and wake its waiting worker handler thread."""
        deregister_event: dict[str, Any] | None = None
        is_unmerged = str(merge_status) in ("phase_ended", "restarting")
        with self._cond:
            self._inflight_syncs.pop(id(pending), None)
            if pending.sync_id is not None and self._inflight_sync_ids.get(pending.sync_id) is pending:
                self._inflight_sync_ids.pop(pending.sync_id, None)

            resolved_phase = self._phase if phase is None else str(phase)
            self._master_version = int(master_version)
            self._master_step = int(master_step)
            self._effective_steps = int(effective_steps)

            now = time.time()
            rec = self._workers.get(pending.worker_id)

            if pending.sync_id is not None and not is_unmerged:
                self._applied_syncs[pending.sync_id] = {
                    "worker_id": pending.worker_id,
                    "session_id": pending.session_id,
                    "merge_status": str(merge_status),
                    "master_version": int(master_version),
                    "master_step": int(master_step),
                    "effective_steps": int(effective_steps),
                    "applied_at": now,
                }
                self._applied_syncs.move_to_end(pending.sync_id)
                while len(self._applied_syncs) > self._max_applied_syncs:
                    self._applied_syncs.popitem(last=False)

            if not is_unmerged:
                self._total_syncs += 1
                if rec is not None:
                    rec.last_reply_version = max(rec.last_reply_version, int(master_version))
                    rec.round_started = time.monotonic()
                    rec.sync_count += 1
                    rec.last_seen = now
                    rec.lease_deadline = now + self._worker_lease_seconds
                    ms_str = str(merge_status)
                    if ms_str == "quarantined":
                        rec.active = False
                        rec.state = "quarantined"
                        rec.disconnected_at = now
                        rec.disconnect_reason = "quarantined"
                    elif ms_str.startswith("rejected"):
                        if rec.active:
                            rec.state = "training"
                    else:
                        rec.total_local_steps += int(pending.local_steps)
                        if rec.active:
                            rec.state = "training"

            if pending.final_flush and rec is not None and rec.state != "quarantined":
                reason = pending.disconnect_reason or "preempted"
                rec.active = False
                rec.state = "deregistered"
                rec.disconnected_at = now
                rec.disconnect_reason = reason
                deregister_event = {
                    "event": "worker_deregistered",
                    "timestamp": now,
                    "worker_id": rec.worker_id,
                    "session_id": rec.session_id,
                    "label": rec.label,
                    "gpu_name": rec.gpu_name,
                    "gpu_count": rec.gpu_count,
                    "reason": reason,
                }

            effective_reply_payload = reply_state_payload if pending.want_state else None
            strip_flag = bool(strip_reply_optimizers)
            reply_snap: _PackedSnapshot | None = None
            reply_snap_ref: tuple[int, int, bool] | None = None
            if (
                effective_reply_payload is not None
                and effective_reply_payload is self._latest_state_payload
                and int(master_version) == self._latest_state_version
            ):
                cached_snap = self._packed_snapshot_cache.get((self._latest_state_version, strip_flag))
                if cached_snap is not None:
                    reply_snap = cached_snap
                else:
                    reply_snap_ref = (self._snapshot_seq, self._latest_state_version, strip_flag)

            pending._reply_packed = (reply_snap.packed_meta, reply_snap.blob) if reply_snap is not None else None
            pending._reply_snapshot = reply_snap
            pending._reply_snapshot_ref = reply_snap_ref
            pending._reply_strip_opt = strip_flag
            if (
                pending.want_state
                and effective_reply_payload is not None
                and reply_delta_payload is not None
                and delta_base_version is not None
                and str(merge_status) == "merged"
            ):
                pending._reply_delta_payload = reply_delta_payload
                pending._reply_delta_base_version = int(delta_base_version)
            else:
                pending._reply_delta_payload = None
                pending._reply_delta_base_version = None
            pending.reply_payload = effective_reply_payload
            pending.reply_header = {
                "status": "ok",
                "phase": resolved_phase,
                "merge_status": str(merge_status),
                "master_version": int(master_version),
                "master_step": int(master_step),
                "effective_steps": int(effective_steps),
                "coordinator_epoch": self._coordinator_epoch,
                "has_state": effective_reply_payload is not None,
            }
            pending.reply_event.set()

        if deregister_event is not None:
            self._emit_swarm_event(deregister_event)

    def set_phase(self, phase: str) -> None:
        """Transition phase and wake any warmup or queued sync waiters cleanly."""
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid phase {phase!r}; expected one of {VALID_PHASES}")
        with self._cond:
            self._phase = phase
            if phase in ("cooldown", "restarting", "stopped"):
                ended_merge_status = "restarting" if phase == "restarting" else "phase_ended"
                ended_header = {
                    "status": "ok",
                    "phase": phase,
                    "merge_status": ended_merge_status,
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "coordinator_epoch": self._coordinator_epoch,
                    "has_state": False,
                }
                while self._sync_queue:
                    pending = self._sync_queue.popleft()
                    self._inflight_syncs.pop(id(pending), None)
                    if pending.sync_id is not None and self._inflight_sync_ids.get(pending.sync_id) is pending:
                        self._inflight_sync_ids.pop(pending.sync_id, None)
                    if not pending.reply_event.is_set():
                        pending._reply_packed = None
                        pending._reply_snapshot = None
                        pending._reply_snapshot_ref = None
                        pending._reply_delta_payload = None
                        pending._reply_delta_base_version = None
                        pending.reply_payload = None
                        pending.reply_header = dict(ended_header)
                        pending.reply_event.set()
                if phase in ("restarting", "stopped"):
                    # Wake any syncs already popped by drain_pending that were not completed.
                    for pending in list(self._inflight_syncs.values()):
                        if pending.sync_id is not None and self._inflight_sync_ids.get(pending.sync_id) is pending:
                            self._inflight_sync_ids.pop(pending.sync_id, None)
                        if not pending.reply_event.is_set():
                            pending._reply_packed = None
                            pending._reply_snapshot = None
                            pending._reply_snapshot_ref = None
                            pending._reply_delta_payload = None
                            pending._reply_delta_base_version = None
                            pending.reply_payload = None
                            pending.reply_header = dict(ended_header)
                            pending.reply_event.set()
                    self._inflight_syncs.clear()
                    self._inflight_sync_ids.clear()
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

    def _end_worker_rpc(self, worker_id: int) -> None:
        with self._cond:
            rec = self._workers.get(worker_id)
            if rec is not None:
                rec.active_rpc_count = max(0, rec.active_rpc_count - 1)

    def _touch_worker_lease(self, worker_id: int) -> None:
        with self._cond:
            rec = self._workers.get(worker_id)
            if rec is not None:
                now = time.time()
                rec.last_seen = now
                if rec.active:
                    rec.lease_deadline = now + self._worker_lease_seconds
                    if rec.state == "stale":
                        rec.state = "warmup" if self._phase == "warmup" else "training"

    def _acquire_transfer_slot(self) -> bool:
        while not self._stop_event.is_set():
            if self._transfer_sem.acquire(timeout=0.25):
                return True
        return False

    def _promote_joining_worker_locked(self, rec: WorkerRecord) -> dict[str, Any] | None:
        """Promote a ``state='joining'`` worker to active/ready once transfer succeeds (call under ``self._cond``)."""
        if rec.state != "joining":
            return None
        now_done = time.time()
        rec.active = True
        rec.state = "warmup" if self._phase == "warmup" else "training"
        rec.last_seen = now_done
        rec.lease_deadline = now_done + self._worker_lease_seconds
        return {
            "event": "worker_registered",
            "timestamp": now_done,
            "worker_id": rec.worker_id,
            "session_id": rec.session_id,
            "label": rec.label,
            "hostname": rec.hostname,
            "gpu_name": rec.gpu_name,
            "gpu_count": rec.gpu_count,
            "batch_size": rec.batch_size,
            "precision": rec.precision,
            "remote_addr": rec.remote_addr,
            "transport_proto": rec.transport_proto,
        }

    def _send_heavy_reply(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        worker_id: int | None = None,
    ) -> bool:
        if not self._acquire_transfer_slot():
            return False
        with self._cond:
            self._active_transfers += 1
        try:
            return self._send_reply(responder, header, blob, worker_id=worker_id)
        finally:
            with self._cond:
                self._active_transfers = max(0, self._active_transfers - 1)
            self._transfer_sem.release()

    def _send_reply(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        worker_id: int | None = None,
    ) -> bool:
        if worker_id is not None:
            self._touch_worker_lease(worker_id)

        last_touch = time.monotonic()

        def _on_chunk(_nbytes: int) -> None:
            nonlocal last_touch
            if worker_id is None:
                return
            now_mono = time.monotonic()
            if now_mono - last_touch >= 0.5:
                last_touch = now_mono
                self._touch_worker_lease(worker_id)

        chunk_cb = _on_chunk if (worker_id is not None and len(blob) > 0) else None
        eff_max_payload = (
            self._max_payload_bytes if len(blob) > 0 else max(self._max_payload_bytes, 64 * 1024)
        )
        try:
            bytes_out = responder.send_frame(
                header,
                blob,
                max_payload_bytes=eff_max_payload,
                on_chunk_sent=chunk_cb,
            )
        except (OSError, TransportError):
            return False

        with self._cond:
            now = time.time()
            self._bytes_out += bytes_out
            if worker_id is not None:
                rec = self._workers.get(worker_id)
                if rec is not None:
                    rec.bytes_out += bytes_out
                    rec.last_seen = now
                    if rec.active:
                        rec.lease_deadline = now + self._worker_lease_seconds
                        if rec.state == "stale":
                            rec.state = "warmup" if self._phase == "warmup" else "training"
        return True

    def _dispatch_rpc(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        blob_buf: bytearray,
        bytes_in: int,
        *,
        bytes_saved_in: int = 0,
    ) -> bool:
        with self._cond:
            self._bytes_in += bytes_in
            if bytes_saved_in > 0:
                self._bytes_saved_compression += int(bytes_saved_in)
            self._active_rpc_handlers += 1

        try:
            if not self._is_authorized(header):
                self._send_reply(
                    responder,
                    {
                        "status": "unauthorized",
                        "error": "Invalid or missing federated bearer token",
                    },
                )
                return False

            op = header.get("op")
            if op == "REGISTER":
                return self._handle_register(responder, header, bytes_in)
            if op == "FETCH_CONTRACT":
                return self._handle_fetch_contract(responder)
            if op == "HEARTBEAT":
                return self._handle_heartbeat(responder, header, bytes_in)
            if op == "POLL_WARMUP":
                return self._handle_poll_warmup(responder, header, bytes_in)
            if op == "SYNC":
                return self._handle_sync(responder, header, blob_buf, bytes_in)
            if op == "DEREGISTER":
                return self._handle_deregister(responder, header, bytes_in)
            if op == "STATUS":
                return self._send_reply(responder, self.status_snapshot())

            self._send_reply(
                responder,
                {"status": "error", "error": f"Unknown federated RPC op: {op!r}"},
            )
            return False
        finally:
            with self._cond:
                self._active_rpc_handlers -= 1
                if self._active_rpc_handlers == 0:
                    self._cond.notify_all()

    def _handle_fetch_contract(self, responder: RpcResponder) -> bool:
        with self._cond:
            reply = {
                "status": "ok",
                "phase": self._phase,
                "coordinator_epoch": self._coordinator_epoch,
                "contract": self._contract_payload,
                "swarm_policy": dict(self._swarm_policy) if self._swarm_policy is not None else None,
                "model_contract_sha256": self._model_contract_sha256,
                "frozen_sha256": self._frozen_sha256,
                "data_contract_sha256": self._data_contract_sha256,
                "master_version": self._master_version,
                "master_step": self._master_step,
                "transport": self._transport,
                "quic_uri": self.quic_uri,
                "wire_compression": self._wire_compression,
            }
        return self._send_reply(responder, reply)

    def _handle_register(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        bytes_in: int = 0,
    ) -> bool:
        remote_addr = responder.remote_addr
        transport_proto = responder.transport_proto
        allow_zstd = header.get("supports_zstd", True) is not False
        req_cfg = str(header.get("config_sha256", ""))
        req_frozen = str(header.get("frozen_sha256", ""))
        req_model_contract = str(header.get("model_contract_sha256", ""))
        req_data_contract = str(header.get("data_contract_sha256", ""))
        requested_id = header.get("requested_worker_id")
        metadata = header.get("metadata")
        meta_dict = dict(metadata) if isinstance(metadata, dict) else {}
        capabilities = header.get("capabilities")
        cap_dict = dict(capabilities) if isinstance(capabilities, dict) else {}

        assigned_wid: int | None = None
        assigned_session: str = ""
        state_snap_cached: _PackedSnapshot | None = None
        state_snap_ref: tuple[int, int, bool, Any] | None = None
        early_reply: dict[str, Any] | None = None
        immediate_reg_event: dict[str, Any] | None = None
        reply: dict[str, Any] = {}

        with self._cond:
            use_legacy = (
                self._strict_config_parity
                or not self._model_contract_sha256
                or (
                    "model_contract_sha256" not in header
                    and "data_contract_sha256" not in header
                    and bool(req_cfg)
                )
            )
            if use_legacy:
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
                    early_reply = {
                        "status": "mismatch",
                        "error": "; ".join(reasons),
                        "config_match": cfg_ok,
                        "frozen_match": frozen_ok,
                        "expected_config_sha256": self._config_sha256,
                        "expected_frozen_sha256": self._frozen_sha256,
                    }
            else:
                model_ok = hmac.compare_digest(
                    req_model_contract.encode("utf-8"),
                    self._model_contract_sha256.encode("utf-8"),
                )
                frozen_ok = hmac.compare_digest(
                    req_frozen.encode("utf-8"),
                    self._frozen_sha256.encode("utf-8"),
                )
                data_ok = (
                    hmac.compare_digest(
                        req_data_contract.encode("utf-8"),
                        self._data_contract_sha256.encode("utf-8"),
                    )
                    if self._data_contract_sha256
                    else True
                )
                w_batch = cap_dict.get("batch_size", meta_dict.get("batch_size"))
                w_prec = cap_dict.get("precision", meta_dict.get("precision"))
                batch_ok = True
                if (
                    not self._allow_heterogeneous_batch_size
                    and self._master_batch_size is not None
                    and w_batch is not None
                ):
                    try:
                        batch_ok = int(w_batch) == self._master_batch_size
                    except (TypeError, ValueError):
                        batch_ok = False
                prec_ok = True
                if (
                    not self._allow_heterogeneous_precision
                    and self._master_precision is not None
                    and w_prec is not None
                ):
                    prec_ok = str(w_prec) == self._master_precision

                cap_ok = True
                cap_reason: str | None = None
                if self._capability_validator is not None:
                    cap_ok, cap_reason = self._capability_validator(cap_dict)

                if not (model_ok and frozen_ok and data_ok and batch_ok and prec_ok and cap_ok):
                    reasons = []
                    if not model_ok:
                        reasons.append(
                            f"model_contract_sha256 mismatch (worker={req_model_contract!r}, master={self._model_contract_sha256!r})"
                        )
                    if not frozen_ok:
                        reasons.append(
                            f"frozen_sha256 mismatch (worker={req_frozen!r}, master={self._frozen_sha256!r})"
                        )
                    if not data_ok:
                        reasons.append(
                            f"data_contract_sha256 mismatch (worker={req_data_contract!r}, master={self._data_contract_sha256!r})"
                        )
                    if not batch_ok:
                        reasons.append(
                            f"batch_size mismatch (worker={w_batch!r}, master={self._master_batch_size!r}; heterogeneous batch_size disabled)"
                        )
                    if not prec_ok:
                        reasons.append(
                            f"precision mismatch (worker={w_prec!r}, master={self._master_precision!r}; heterogeneous precision disabled)"
                        )
                    if not cap_ok:
                        reasons.append(cap_reason or "worker capabilities rejected by coordinator policy")
                    early_reply = {
                        "status": "mismatch",
                        "error": "; ".join(reasons),
                        "model_contract_match": model_ok,
                        "frozen_match": frozen_ok,
                        "data_contract_match": data_ok,
                        "batch_size_match": batch_ok,
                        "precision_match": prec_ok,
                        "capabilities_match": cap_ok,
                        "expected_model_contract_sha256": self._model_contract_sha256,
                        "expected_frozen_sha256": self._frozen_sha256,
                        "expected_data_contract_sha256": self._data_contract_sha256,
                    }

            if early_reply is None and requested_id is not None:
                if type(requested_id) is not int or requested_id < 1:
                    early_reply = {
                        "status": "error",
                        "error": f"requested_worker_id must be a positive int, got {requested_id!r}",
                    }
                else:
                    existing = self._workers.get(requested_id)
                    if existing is not None and existing.state == "quarantined":
                        early_reply = {
                            "status": "quarantined",
                            "phase": "stopped",
                            "merge_status": "quarantined",
                            "coordinator_epoch": self._coordinator_epoch,
                            "error": existing.disconnect_reason
                            or f"requested_worker_id {requested_id} is quarantined",
                        }
                    elif existing is not None and (existing.active or existing.state == "joining"):
                        early_reply = {
                            "status": "error",
                            "error": f"requested_worker_id {requested_id} is already in use",
                        }

            if early_reply is None:
                if requested_id is not None:
                    worker_id = requested_id
                    if worker_id >= self._next_worker_id:
                        self._next_worker_id = worker_id + 1
                else:
                    while self._next_worker_id in self._workers:
                        self._next_worker_id += 1
                    worker_id = self._next_worker_id
                    self._next_worker_id += 1

                # Request a fresher snapshot from Master if cached snapshot lags beyond max_snapshot_lag
                # or lacks optimizer state needed to bootstrap a joining worker.
                needs_lag_refresh = (
                    self._phase == "active"
                    and (self._master_step - self._snapshot_step) > self._max_snapshot_lag
                )
                needs_opt_bootstrap = (
                    self._phase == "active"
                    and self._expect_join_optimizers
                    and (
                        not isinstance(self._latest_state_payload, Mapping)
                        or self._latest_state_payload.get("optimizers") is None
                    )
                )
                if needs_lag_refresh or needs_opt_bootstrap:
                    if needs_lag_refresh:
                        self._snapshot_refresh_requested = True
                    if needs_opt_bootstrap:
                        self._join_snapshot_requested = True
                    if self._snapshot_refresh_timeout > 0:
                        refresh_deadline = time.monotonic() + self._snapshot_refresh_timeout
                        while self._phase == "active":
                            still_lag = (self._master_step - self._snapshot_step) > self._max_snapshot_lag
                            still_no_opt = self._expect_join_optimizers and (
                                not isinstance(self._latest_state_payload, Mapping)
                                or self._latest_state_payload.get("optimizers") is None
                            )
                            if not still_lag and not still_no_opt:
                                break
                            remaining = refresh_deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            self._cond.wait(timeout=remaining)

            label_val = header.get("label") or cap_dict.get("label") or meta_dict.get("label")
            if early_reply is None and self._admission_validator is not None:
                # Admit under the roster lock after any snapshot wait. A joining
                # peer already occupies a slot during its initial transfer.
                occupied = tuple(
                    r.label for r in self._workers.values() if r.active or r.state == "joining"
                )
                reason = self._admission_validator(label_val, occupied)
                if reason is not None:
                    early_reply = {"status": "mismatch", "error": reason}

            if early_reply is None:
                now = time.time()
                session_id = uuid.uuid4().hex
                stagger_peers_before = sum(
                    1 for r in self._workers.values() if r.active or r.state == "joining"
                )

                hostname_val = header.get("hostname") or cap_dict.get("hostname") or meta_dict.get("hostname")
                gpu_name_val = cap_dict.get("gpu_name") or meta_dict.get("gpu_name")
                gpu_count_raw = cap_dict.get("gpu_count", meta_dict.get("gpu_count", 0))
                try:
                    gpu_count_val = int(gpu_count_raw) if gpu_count_raw is not None else 0
                except (TypeError, ValueError):
                    gpu_count_val = 0
                batch_raw = cap_dict.get("batch_size", meta_dict.get("batch_size"))
                try:
                    batch_val = int(batch_raw) if batch_raw is not None else None
                except (TypeError, ValueError):
                    batch_val = None
                prec_raw = cap_dict.get("precision", meta_dict.get("precision"))
                prec_val = str(prec_raw) if prec_raw is not None else None

                if self._phase == "active":
                    state_snap_cached, state_snap_ref = self._capture_latest_snapshot_locked(
                        strip_opt=False,
                        allow_zstd=allow_zstd,
                    )
                has_state = (state_snap_cached is not None) or (state_snap_ref is not None)

                # When streaming an initial snapshot via _send_heavy_reply, insert in
                # state="joining", active=False BEFORE transfer so mass joins never
                # inflate active_workers / live_active / quorum_size mid-transfer.
                # Only promote after _send_heavy_reply succeeds.
                initial_state = (
                    "joining" if has_state else ("warmup" if self._phase == "warmup" else "training")
                )
                rec = WorkerRecord(
                    worker_id=worker_id,
                    remote_addr=remote_addr,
                    registered_at=now,
                    last_seen=now,
                    active=(not has_state),
                    disconnected_at=None,
                    metadata=meta_dict,
                    session_id=session_id,
                    label=str(label_val) if label_val is not None else None,
                    hostname=str(hostname_val) if hostname_val is not None else None,
                    gpu_name=str(gpu_name_val) if gpu_name_val is not None else None,
                    gpu_count=gpu_count_val,
                    batch_size=batch_val,
                    precision=prec_val,
                    state=initial_state,
                    lease_deadline=now + self._worker_lease_seconds,
                    bytes_in=bytes_in,
                    active_rpc_count=1,
                    transport_proto=transport_proto,
                )
                self._workers[worker_id] = rec
                assigned_wid = worker_id
                assigned_session = session_id
                if not has_state:
                    immediate_reg_event = {
                        "event": "worker_registered",
                        "timestamp": now,
                        "worker_id": worker_id,
                        "session_id": session_id,
                        "label": rec.label,
                        "hostname": rec.hostname,
                        "gpu_name": rec.gpu_name,
                        "gpu_count": rec.gpu_count,
                        "batch_size": rec.batch_size,
                        "precision": rec.precision,
                        "remote_addr": remote_addr,
                        "transport_proto": transport_proto,
                    }

                stagger = self._stagger_offset
                if stagger == 0 and self._swarm_policy and isinstance(self._swarm_policy.get("stagger_offset"), int):
                    stagger = max(0, int(self._swarm_policy["stagger_offset"]))
                stagger_slot = (worker_id - 1) if requested_id is not None else stagger_peers_before
                initial_stagger_steps = stagger_slot * stagger
                reply = {
                    "status": "ok",
                    "worker_id": worker_id,
                    "session_id": session_id,
                    "coordinator_epoch": self._coordinator_epoch,
                    "phase": self._phase,
                    "master_version": self._master_version,
                    "master_step": self._master_step,
                    "effective_steps": self._effective_steps,
                    "snapshot_step": self._snapshot_step,
                    "heartbeat_interval": self._heartbeat_interval,
                    "worker_lease_seconds": self._worker_lease_seconds,
                    "swarm_policy": dict(self._swarm_policy) if self._swarm_policy is not None else None,
                    "initial_stagger_steps": initial_stagger_steps,
                    "has_state": has_state,
                }

        if early_reply is not None:
            return self._send_reply(responder, early_reply)
        if immediate_reg_event is not None:
            self._emit_swarm_event(immediate_reg_event)

        sent_ok = False
        sent_comp_saved = 0
        try:
            if state_snap_cached is not None or state_snap_ref is not None:
                try:
                    resolved_snap = self._resolve_snapshot(
                        state_snap_cached,
                        state_snap_ref,
                        allow_zstd=allow_zstd,
                    )
                except (TypeError, TransportError) as exc:
                    self._send_reply(
                        responder,
                        {"status": "error", "error": f"Failed to pack register snapshot: {exc}"},
                        worker_id=assigned_wid,
                    )
                    return False
                assert resolved_snap is not None
                sent_comp_saved = resolved_snap.bytes_saved_compression
                sent_ok = self._send_heavy_reply(
                    responder,
                    _build_prepacked_reply_header(reply, resolved_snap),
                    resolved_snap.blob,
                    worker_id=assigned_wid,
                )
            else:
                sent_ok = self._send_reply(responder, reply, worker_id=assigned_wid)
            return sent_ok
        finally:
            promoted_event: dict[str, Any] | None = None
            if assigned_wid is not None:
                with self._cond:
                    rec_after = self._workers.get(assigned_wid)
                    if rec_after is not None and rec_after.session_id == assigned_session:
                        if sent_ok:
                            if sent_comp_saved > 0:
                                self._bytes_saved_compression += sent_comp_saved
                            if rec_after.state == "joining":
                                promoted_event = self._promote_joining_worker_locked(rec_after)
                        else:
                            if rec_after.state in ("joining", "warmup", "training"):
                                rec_after.active = False
                                rec_after.state = "disconnected"
                                rec_after.disconnected_at = time.time()
                                rec_after.disconnect_reason = "register_transfer_failed"
                    if rec_after is not None:
                        rec_after.active_rpc_count = max(0, rec_after.active_rpc_count - 1)
            if promoted_event is not None:
                self._emit_swarm_event(promoted_event)

    def _handle_heartbeat(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        bytes_in: int = 0,
    ) -> bool:
        worker_id = header.get("worker_id")
        if type(worker_id) is not int:
            return self._send_reply(
                responder,
                {"status": "error", "error": f"HEARTBEAT requires integer worker_id, got {worker_id!r}"},
            )

        req_epoch = header.get("coordinator_epoch")
        req_session = header.get("session_id")
        echo_ts = header.get("client_ts")
        early_reply: dict[str, Any] | None = None
        early_wid: int | None = None
        promoted_event: dict[str, Any] | None = None
        reply: dict[str, Any] = {}

        with self._cond:
            if req_epoch is not None and not hmac.compare_digest(
                str(req_epoch).encode("utf-8"),
                self._coordinator_epoch.encode("utf-8"),
            ):
                early_reply = {
                    "status": "re_register_required",
                    "reason": "coordinator_epoch_mismatch",
                    "coordinator_epoch": self._coordinator_epoch,
                    "error": "Coordinator epoch mismatch; worker must re-register",
                }
            else:
                rec = self._workers.get(worker_id)
                if rec is None:
                    early_reply = {
                        "status": "re_register_required",
                        "reason": "unknown_worker",
                        "coordinator_epoch": self._coordinator_epoch,
                        "error": f"Unknown worker_id {worker_id}; worker must re-register",
                    }
                elif rec.state == "quarantined":
                    early_reply = {
                        "status": "quarantined",
                        "phase": "stopped",
                        "merge_status": "quarantined",
                        "coordinator_epoch": self._coordinator_epoch,
                        "error": rec.disconnect_reason or f"Worker {worker_id} is quarantined",
                    }
                    early_wid = worker_id
                elif (
                    req_session is not None
                    and rec.session_id
                    and not hmac.compare_digest(
                        str(req_session).encode("utf-8"),
                        rec.session_id.encode("utf-8"),
                    )
                ):
                    early_reply = {
                        "status": "re_register_required",
                        "reason": "session_mismatch",
                        "coordinator_epoch": self._coordinator_epoch,
                        "error": f"Session mismatch for worker_id {worker_id}; worker must re-register",
                    }
                else:
                    # If the worker already possesses the exact session_id returned in REGISTER
                    # before the REGISTER handler finished promoting, promote immediately.
                    if (
                        rec.state == "joining"
                        and req_session is not None
                        and rec.session_id
                        and hmac.compare_digest(str(req_session).encode("utf-8"), rec.session_id.encode("utf-8"))
                    ):
                        promoted_event = self._promote_joining_worker_locked(rec)

                    if not rec.active or rec.state in ("dropped", "deregistered", "disconnected"):
                        early_reply = {
                            "status": "re_register_required",
                            "reason": rec.state,
                            "coordinator_epoch": self._coordinator_epoch,
                            "error": f"Worker {worker_id} is {rec.state}; worker must re-register",
                        }
                    else:
                        now = time.time()
                        rec.last_seen = now
                        rec.lease_deadline = now + self._worker_lease_seconds
                        rec.bytes_in += bytes_in
                        rec.transport_proto = responder.transport_proto

                        if rec.state == "stale":
                            rec.state = "warmup" if self._phase == "warmup" else "training"
                        req_state = header.get("state")
                        if isinstance(req_state, str) and req_state in ("warmup", "training", "syncing"):
                            rec.state = req_state

                        prog = header.get("round_progress_steps")
                        if type(prog) is int and prog >= 0:
                            rec.round_progress_steps = prog
                        target = header.get("round_target_steps")
                        if type(target) is int and target >= 0:
                            rec.round_target_steps = target
                        sps = header.get("local_steps_per_second")
                        if isinstance(sps, (int, float)) and not isinstance(sps, bool) and math.isfinite(float(sps)) and float(sps) >= 0.0:
                            rec.local_steps_per_second = float(sps)
                        rtt_ms = header.get("rtt_ms")
                        if isinstance(rtt_ms, (int, float)) and not isinstance(rtt_ms, bool) and math.isfinite(float(rtt_ms)) and float(rtt_ms) >= 0.0:
                            rtt_val = float(rtt_ms)
                            rec.rtt_ms_ema = rtt_val if rec.rtt_ms_ema is None else (0.75 * rec.rtt_ms_ema + 0.25 * rtt_val)
                        gpu_util = header.get("gpu_util_pct")
                        if isinstance(gpu_util, (int, float)) and not isinstance(gpu_util, bool) and math.isfinite(float(gpu_util)):
                            rec.gpu_util_pct = max(0.0, min(100.0, float(gpu_util)))
                        stall_ms = header.get("sync_stall_ms_ema")
                        if isinstance(stall_ms, (int, float)) and not isinstance(stall_ms, bool) and math.isfinite(float(stall_ms)) and float(stall_ms) >= 0.0:
                            rec.sync_stall_ms_ema = float(stall_ms)
                        async_ov = header.get("async_overlap_enabled")
                        if type(async_ov) is bool:
                            rec.async_overlap_enabled = async_ov

                        reply = {
                            "status": "ok",
                            "phase": self._phase,
                            "master_version": self._master_version,
                            "master_step": self._master_step,
                            "effective_steps": self._effective_steps,
                            "coordinator_epoch": self._coordinator_epoch,
                            "lease_remaining_s": max(0.0, rec.lease_deadline - now),
                            "echo_ts": echo_ts,
                        }

        if promoted_event is not None:
            self._emit_swarm_event(promoted_event)
        if early_reply is not None:
            return self._send_reply(responder, early_reply, worker_id=early_wid)
        return self._send_reply(responder, reply, worker_id=worker_id)

    def _handle_poll_warmup(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        bytes_in: int = 0,
    ) -> bool:
        allow_zstd = header.get("supports_zstd", True) is not False
        worker_id = header.get("worker_id")
        req_epoch = header.get("coordinator_epoch")
        req_session = header.get("session_id")
        req_timeout = header.get("timeout")
        wait_timeout = self._poll_timeout
        if isinstance(req_timeout, (int, float)) and not isinstance(req_timeout, bool) and req_timeout > 0:
            wait_timeout = min(float(req_timeout), self._poll_timeout)

        deadline = time.monotonic() + wait_timeout
        wid_int = worker_id if type(worker_id) is int else None
        early_reply: dict[str, Any] | None = None
        early_wid: int | None = None
        promoted_event: dict[str, Any] | None = None
        poll_snap_cached: _PackedSnapshot | None = None
        poll_snap_ref: tuple[int, int, bool, Any] | None = None
        reply: dict[str, Any] = {}
        tracked_wid: int | None = None

        try:
            with self._cond:
                if req_epoch is not None and not hmac.compare_digest(
                    str(req_epoch).encode("utf-8"),
                    self._coordinator_epoch.encode("utf-8"),
                ):
                    early_reply = {
                        "status": "re_register_required",
                        "reason": "coordinator_epoch_mismatch",
                        "coordinator_epoch": self._coordinator_epoch,
                        "error": "Coordinator epoch mismatch; worker must re-register",
                    }
                elif wid_int is not None:
                    rec = self._workers.get(wid_int)
                    if rec is not None and rec.state == "quarantined":
                        early_reply = {
                            "status": "quarantined",
                            "phase": "stopped",
                            "merge_status": "quarantined",
                            "coordinator_epoch": self._coordinator_epoch,
                            "error": rec.disconnect_reason or f"Worker {wid_int} is quarantined",
                        }
                        early_wid = wid_int
                    else:
                        if (
                            rec is not None
                            and rec.state == "joining"
                            and req_session is not None
                            and rec.session_id
                            and hmac.compare_digest(str(req_session).encode("utf-8"), rec.session_id.encode("utf-8"))
                        ):
                            promoted_event = self._promote_joining_worker_locked(rec)
                        if req_session is not None and (
                            rec is None
                            or not rec.active
                            or (
                                rec.session_id
                                and not hmac.compare_digest(
                                    str(req_session).encode("utf-8"),
                                    rec.session_id.encode("utf-8"),
                                )
                            )
                        ):
                            early_reply = {
                                "status": "re_register_required",
                                "reason": "invalid_session" if rec is None else rec.state,
                                "coordinator_epoch": self._coordinator_epoch,
                                "error": f"Worker {wid_int} session invalid; re-registration required",
                            }
                        elif rec is not None and rec.active:
                            now = time.time()
                            rec.last_seen = now
                            rec.lease_deadline = now + self._worker_lease_seconds
                            rec.bytes_in += bytes_in
                            rec.active_rpc_count += 1
                            tracked_wid = wid_int

                if early_reply is None:
                    while self._phase == "warmup":
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._cond.wait(timeout=remaining)

                    if wid_int is not None:
                        rec = self._workers.get(wid_int)
                        if rec is not None and rec.active:
                            now = time.time()
                            rec.last_seen = now
                            rec.lease_deadline = now + self._worker_lease_seconds

                    if self._phase == "active":
                        poll_snap_cached, poll_snap_ref = self._capture_latest_snapshot_locked(
                            strip_opt=False,
                            allow_zstd=allow_zstd,
                        )
                    has_state = (poll_snap_cached is not None) or (poll_snap_ref is not None)
                    reply = {
                        "status": "ok",
                        "phase": self._phase,
                        "master_version": self._master_version,
                        "master_step": self._master_step,
                        "effective_steps": self._effective_steps,
                        "coordinator_epoch": self._coordinator_epoch,
                        "has_state": has_state,
                    }

            if promoted_event is not None:
                self._emit_swarm_event(promoted_event)
            if early_reply is not None:
                return self._send_reply(responder, early_reply, worker_id=early_wid)

            if poll_snap_cached is not None or poll_snap_ref is not None:
                try:
                    resolved_snap = self._resolve_snapshot(
                        poll_snap_cached,
                        poll_snap_ref,
                        allow_zstd=allow_zstd,
                    )
                except (TypeError, TransportError) as exc:
                    return self._send_reply(
                        responder,
                        {"status": "error", "error": f"Failed to pack warmup snapshot: {exc}"},
                        worker_id=wid_int,
                    )
                assert resolved_snap is not None
                sent_ok = self._send_heavy_reply(
                    responder,
                    _build_prepacked_reply_header(reply, resolved_snap),
                    resolved_snap.blob,
                    worker_id=wid_int,
                )
                if sent_ok and resolved_snap.bytes_saved_compression > 0:
                    with self._cond:
                        self._bytes_saved_compression += resolved_snap.bytes_saved_compression
                return sent_ok
            return self._send_reply(responder, reply, worker_id=wid_int)
        finally:
            if tracked_wid is not None:
                self._end_worker_rpc(tracked_wid)

    def _send_pending_sync_reply(
        self,
        responder: RpcResponder,
        worker_id: int,
        pending: PendingSync,
        *,
        want_state: bool,
        allow_zstd: bool = True,
    ) -> bool:
        reply_header = dict(pending.reply_header or {"status": "error", "error": "Missing reply header"})
        reply_blob: bytes | memoryview = b""
        if not want_state:
            reply_header["has_state"] = False
            reply_header.pop("payload", None)
            reply_header.pop("tensors", None)
            return self._send_reply(responder, reply_header, worker_id=worker_id)

        if reply_header.get("has_state"):
            full_snap: _PackedSnapshot | None = None
            snap_seq = 0
            target_version = int(reply_header.get("master_version", 0))
            need_zlib_fallback = (
                not allow_zstd
                and self._wire_compression in ("auto", "zstd")
                and is_zstd_available()
            )
            if pending._reply_snapshot is not None and not (
                need_zlib_fallback and pending._reply_snapshot.blob_compression == "zstd"
            ):
                with self._cond:
                    self._snapshot_cache_hits += 1
                    snap_seq = self._snapshot_seq
                full_snap = pending._reply_snapshot
            elif pending._reply_snapshot_ref is not None:
                ref_seq, ref_ver, ref_strip = pending._reply_snapshot_ref
                snap_seq = ref_seq
                target_version = ref_ver
                try:
                    full_snap = self._get_or_pack_snapshot(
                        seq=ref_seq,
                        version=ref_ver,
                        strip_opt=ref_strip,
                        fallback_payload=pending.reply_payload,
                        allow_zstd=allow_zstd,
                    )
                except (TypeError, TransportError) as exc:
                    return self._send_reply(
                        responder,
                        {"status": "error", "error": f"Failed to pack sync reply payload: {exc}"},
                        worker_id=worker_id,
                    )
            elif pending._reply_packed is not None and not need_zlib_fallback and pending._reply_delta_payload is None:
                packed_meta, reply_blob = pending._reply_packed
                reply_header["payload"] = packed_meta["payload"]
                reply_header["tensors"] = packed_meta["tensors"]
            else:
                source_payload = (
                    _strip_optimizers_payload(pending.reply_payload)
                    if pending._reply_strip_opt
                    else pending.reply_payload
                )
                try:
                    if self._wire_compression == "none":
                        full_snap = _pack_snapshot(source_payload)
                    else:
                        full_snap = _pack_snapshot(
                            source_payload,
                            wire_compression=self._wire_compression,
                            allow_zstd=allow_zstd,
                        )
                except (TypeError, TransportError) as exc:
                    return self._send_reply(
                        responder,
                        {"status": "error", "error": f"Failed to pack sync reply payload: {exc}"},
                        worker_id=worker_id,
                    )
                with self._cond:
                    snap_seq = self._snapshot_seq

            if full_snap is not None:
                chosen_snap = full_snap
                used_delta = False
                delta_saved = 0

                if (
                    pending._reply_delta_payload is not None
                    and pending._reply_delta_base_version is not None
                    and reply_header.get("merge_status") == "merged"
                ):
                    try:
                        delta_snap = self._get_or_pack_delta_reply(
                            seq=snap_seq,
                            base_version=pending._reply_delta_base_version,
                            target_version=target_version,
                            delta_payload=pending._reply_delta_payload,
                            allow_zstd=allow_zstd,
                        )
                    except (TypeError, TransportError):
                        delta_snap = None
                    if delta_snap is not None:
                        full_wire_size = len(full_snap.payload_tensors_json_suffix) + len(full_snap.blob)
                        delta_wire_size = len(delta_snap.payload_tensors_json_suffix) + len(delta_snap.blob)
                        if delta_wire_size < full_wire_size:
                            chosen_snap = delta_snap
                            used_delta = True
                            delta_saved = full_wire_size - delta_wire_size
                            reply_header["state_kind"] = "delta"
                            reply_header["delta_base_version"] = int(pending._reply_delta_base_version)
                        else:
                            reply_header["state_kind"] = "full"

                sent_ok = self._send_heavy_reply(
                    responder,
                    _build_prepacked_reply_header(reply_header, chosen_snap),
                    chosen_snap.blob,
                    worker_id=worker_id,
                )
                if sent_ok:
                    with self._cond:
                        if used_delta:
                            self._delta_replies_sent += 1
                            self._bytes_saved_delta += delta_saved
                        else:
                            self._full_replies_sent += 1
                        if chosen_snap.bytes_saved_compression > 0:
                            self._bytes_saved_compression += chosen_snap.bytes_saved_compression
                return sent_ok
        elif (
            not pending.want_state
            and reply_header.get("status") == "ok"
            and reply_header.get("merge_status") not in ("phase_ended", "restarting")
        ):
            with self._cond:
                latest_cached, latest_ref = self._capture_latest_snapshot_locked(
                    strip_opt=False,
                    allow_zstd=allow_zstd,
                )
                if latest_cached is not None or latest_ref is not None:
                    reply_header["master_version"] = self._master_version
                    reply_header["master_step"] = self._master_step
                    reply_header["effective_steps"] = self._effective_steps
            if latest_cached is not None or latest_ref is not None:
                try:
                    snap = self._resolve_snapshot(latest_cached, latest_ref, allow_zstd=allow_zstd)
                except (TypeError, TransportError) as exc:
                    return self._send_reply(
                        responder,
                        {"status": "error", "error": f"Failed to pack sync reply snapshot: {exc}"},
                        worker_id=worker_id,
                    )
                assert snap is not None
                reply_header["has_state"] = True
                sent_ok = self._send_heavy_reply(
                    responder,
                    _build_prepacked_reply_header(reply_header, snap),
                    snap.blob,
                    worker_id=worker_id,
                )
                if sent_ok:
                    with self._cond:
                        self._full_replies_sent += 1
                        if snap.bytes_saved_compression > 0:
                            self._bytes_saved_compression += snap.bytes_saved_compression
                return sent_ok

        if reply_header.get("has_state"):
            sent_ok = self._send_heavy_reply(
                responder,
                reply_header,
                reply_blob,
                worker_id=worker_id,
            )
            if sent_ok:
                with self._cond:
                    self._full_replies_sent += 1
            return sent_ok
        return self._send_reply(
            responder,
            reply_header,
            reply_blob,
            worker_id=worker_id,
        )

    def _handle_sync(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        blob_buf: bytearray,
        bytes_in: int,
    ) -> bool:
        allow_zstd = header.get("supports_zstd", True) is not False
        worker_id = header.get("worker_id")
        base_version = header.get("base_version", 0)
        local_steps = header.get("local_steps", 0)
        payload_kind = str(header.get("payload_kind", "delta"))
        req_epoch = header.get("coordinator_epoch")
        req_session = header.get("session_id")
        sync_id_raw = header.get("sync_id")
        sync_id: str | None = (
            str(sync_id_raw) if (sync_id_raw is not None and str(sync_id_raw) != "") else None
        )
        base_master_step = header.get("base_master_step", 0)
        final_flush = bool(header.get("final_flush", False))
        want_state = bool(header.get("want_state", True))
        disconnect_reason_raw = header.get("disconnect_reason")
        disconnect_reason = str(disconnect_reason_raw) if disconnect_reason_raw is not None else None
        round_metrics_raw = header.get("round_metrics")
        round_metrics = dict(round_metrics_raw) if isinstance(round_metrics_raw, dict) else {}

        if type(worker_id) is not int:
            return self._send_reply(
                responder,
                {"status": "error", "error": f"SYNC requires integer worker_id, got {worker_id!r}"},
            )
        if type(base_version) is not int or type(local_steps) is not int:
            return self._send_reply(
                responder,
                {"status": "error", "error": "SYNC requires integer base_version and local_steps"},
            )
        if type(base_master_step) is not int:
            return self._send_reply(
                responder,
                {"status": "error", "error": "SYNC requires integer base_master_step"},
            )

        existing_inflight: PendingSync | None = None
        dup_reply: dict[str, Any] | None = None
        dup_snap_cached: _PackedSnapshot | None = None
        dup_snap_ref: tuple[int, int, bool, Any] | None = None
        early_reply: dict[str, Any] | None = None
        early_wid: int | None = None
        promoted_event: dict[str, Any] | None = None
        tracked_wid: int | None = None

        try:
            with self._cond:
                if req_epoch is not None and not hmac.compare_digest(
                    str(req_epoch).encode("utf-8"),
                    self._coordinator_epoch.encode("utf-8"),
                ):
                    early_reply = {
                        "status": "re_register_required",
                        "reason": "coordinator_epoch_mismatch",
                        "coordinator_epoch": self._coordinator_epoch,
                        "error": "Coordinator epoch mismatch; worker must re-register",
                    }
                else:
                    rec = self._workers.get(worker_id)
                    if rec is not None and rec.state == "quarantined":
                        early_reply = {
                            "status": "quarantined",
                            "phase": "stopped",
                            "merge_status": "quarantined",
                            "master_version": self._master_version,
                            "master_step": self._master_step,
                            "effective_steps": self._effective_steps,
                            "coordinator_epoch": self._coordinator_epoch,
                            "has_state": False,
                            "error": rec.disconnect_reason or f"Worker {worker_id} is quarantined",
                        }
                        early_wid = worker_id

                    if (
                        early_reply is None
                        and rec is not None
                        and rec.state == "joining"
                        and req_session is not None
                        and rec.session_id
                        and hmac.compare_digest(str(req_session).encode("utf-8"), rec.session_id.encode("utf-8"))
                    ):
                        promoted_event = self._promote_joining_worker_locked(rec)

                    # Idempotent retry fast-path for already-applied sync_id (checked before active check
                    # so a retried final_flush whose first attempt succeeded still gets duplicate_applied).
                    if early_reply is None and sync_id is not None and sync_id in self._applied_syncs:
                        cached = self._applied_syncs[sync_id]
                        cached_session = cached.get("session_id")
                        session_ok = (
                            req_session is None
                            or cached_session is None
                            or hmac.compare_digest(str(req_session).encode("utf-8"), str(cached_session).encode("utf-8"))
                        )
                        if session_ok and cached.get("worker_id") == worker_id:
                            self._applied_syncs.move_to_end(sync_id)
                            if rec is not None and rec.active:
                                now = time.time()
                                rec.last_seen = now
                                rec.lease_deadline = now + self._worker_lease_seconds
                                rec.bytes_in += bytes_in
                            if want_state:
                                dup_snap_cached, dup_snap_ref = self._capture_latest_snapshot_locked(
                                    strip_opt=False,
                                    allow_zstd=allow_zstd,
                                )
                            dup_has_state = (dup_snap_cached is not None) or (dup_snap_ref is not None)
                            dup_reply = {
                                "status": "ok",
                                "phase": self._phase,
                                "merge_status": "duplicate_applied",
                                "master_version": self._master_version,
                                "master_step": self._master_step,
                                "effective_steps": self._effective_steps,
                                "coordinator_epoch": self._coordinator_epoch,
                                "has_state": dup_has_state,
                            }

                    if early_reply is None and dup_reply is None:
                        if req_session is not None and (
                            rec is None
                            or not rec.active
                            or rec.state in ("dropped", "deregistered", "disconnected")
                            or (
                                rec.session_id
                                and not hmac.compare_digest(
                                    str(req_session).encode("utf-8"),
                                    rec.session_id.encode("utf-8"),
                                )
                            )
                        ):
                            early_reply = {
                                "status": "re_register_required",
                                "reason": "invalid_session" if rec is None else rec.state,
                                "coordinator_epoch": self._coordinator_epoch,
                                "error": f"Worker {worker_id} session invalid or expired; re-registration required",
                            }
                        else:
                            if rec is not None:
                                now = time.time()
                                rec.last_seen = now
                                if rec.active:
                                    rec.lease_deadline = now + self._worker_lease_seconds
                                rec.bytes_in += bytes_in
                                rec.transport_proto = responder.transport_proto

                            if sync_id is not None and sync_id in self._inflight_sync_ids:
                                candidate = self._inflight_sync_ids[sync_id]
                                if candidate.worker_id == worker_id and not candidate.abandoned:
                                    existing_inflight = candidate

                            if existing_inflight is None and self._phase in ("cooldown", "restarting", "stopped"):
                                early_reply = {
                                    "status": "ok",
                                    "phase": self._phase,
                                    "merge_status": "restarting" if self._phase == "restarting" else "phase_ended",
                                    "master_version": self._master_version,
                                    "master_step": self._master_step,
                                    "effective_steps": self._effective_steps,
                                    "coordinator_epoch": self._coordinator_epoch,
                                    "has_state": False,
                                }
                                early_wid = worker_id

                    if early_reply is None and rec is not None and rec.active:
                        rec.active_rpc_count += 1
                        tracked_wid = worker_id

            if promoted_event is not None:
                self._emit_swarm_event(promoted_event)
            if early_reply is not None:
                return self._send_reply(responder, early_reply, worker_id=early_wid)

            if dup_reply is not None:
                if dup_snap_cached is not None or dup_snap_ref is not None:
                    try:
                        resolved_dup = self._resolve_snapshot(
                            dup_snap_cached,
                            dup_snap_ref,
                            allow_zstd=allow_zstd,
                        )
                    except (TypeError, TransportError) as exc:
                        return self._send_reply(
                            responder,
                            {"status": "error", "error": f"Failed to pack duplicate sync snapshot: {exc}"},
                            worker_id=worker_id,
                        )
                    assert resolved_dup is not None
                    sent_ok = self._send_heavy_reply(
                        responder,
                        _build_prepacked_reply_header(dup_reply, resolved_dup),
                        resolved_dup.blob,
                        worker_id=worker_id,
                    )
                    if sent_ok:
                        with self._cond:
                            self._full_replies_sent += 1
                            if resolved_dup.bytes_saved_compression > 0:
                                self._bytes_saved_compression += resolved_dup.bytes_saved_compression
                    return sent_ok
                return self._send_reply(responder, dup_reply, worker_id=worker_id)

            if existing_inflight is not None:
                signaled = existing_inflight.reply_event.wait(timeout=self._sync_timeout)
                if not signaled or existing_inflight.abandoned:
                    return self._send_reply(
                        responder,
                        {
                            "status": "timeout",
                            "error": f"SYNC timed out after {self._sync_timeout}s waiting for master",
                        },
                        worker_id=worker_id,
                    )
                return self._send_pending_sync_reply(
                    responder,
                    worker_id,
                    existing_inflight,
                    want_state=want_state,
                    allow_zstd=allow_zstd,
                )

            # Unpack tensors outside the coordinator condition lock so master never stalls.
            try:
                if "payload" in header:
                    payload = unpack_payload(header["payload"], header.get("tensors", []), blob_buf)
                else:
                    payload = None
            except TransportError as exc:
                return self._send_reply(responder, {"status": "error", "error": str(exc)}, worker_id=worker_id)

            pending: PendingSync | None = None
            early_reply = None
            with self._cond:
                rec = self._workers.get(worker_id)
                if rec is not None and rec.state == "quarantined":
                    early_reply = {
                        "status": "quarantined",
                        "phase": "stopped",
                        "merge_status": "quarantined",
                        "master_version": self._master_version,
                        "master_step": self._master_step,
                        "effective_steps": self._effective_steps,
                        "coordinator_epoch": self._coordinator_epoch,
                        "has_state": False,
                        "error": rec.disconnect_reason or f"Worker {worker_id} is quarantined",
                    }
                elif sync_id is not None and sync_id in self._applied_syncs:
                    self._applied_syncs.move_to_end(sync_id)
                    if want_state:
                        dup_snap_cached, dup_snap_ref = self._capture_latest_snapshot_locked(
                            strip_opt=False,
                            allow_zstd=allow_zstd,
                        )
                    dup_has_state = (dup_snap_cached is not None) or (dup_snap_ref is not None)
                    dup_reply = {
                        "status": "ok",
                        "phase": self._phase,
                        "merge_status": "duplicate_applied",
                        "master_version": self._master_version,
                        "master_step": self._master_step,
                        "effective_steps": self._effective_steps,
                        "coordinator_epoch": self._coordinator_epoch,
                        "has_state": dup_has_state,
                    }
                elif sync_id is not None and sync_id in self._inflight_sync_ids:
                    candidate = self._inflight_sync_ids[sync_id]
                    if candidate.worker_id == worker_id and not candidate.abandoned:
                        existing_inflight = candidate
                elif self._phase in ("cooldown", "restarting", "stopped"):
                    early_reply = {
                        "status": "ok",
                        "phase": self._phase,
                        "merge_status": "restarting" if self._phase == "restarting" else "phase_ended",
                        "master_version": self._master_version,
                        "master_step": self._master_step,
                        "effective_steps": self._effective_steps,
                        "coordinator_epoch": self._coordinator_epoch,
                        "has_state": False,
                    }
                else:
                    if rec is not None and rec.active:
                        now = time.time()
                        rec.last_seen = now
                        rec.lease_deadline = now + self._worker_lease_seconds
                        rec.state = "syncing"
                    pending = PendingSync(
                        worker_id=worker_id,
                        base_version=base_version,
                        local_steps=local_steps,
                        payload_kind=payload_kind,
                        payload=payload,
                        bytes_in=bytes_in,
                        enqueued_at=time.monotonic(),
                        session_id=str(req_session) if req_session is not None else None,
                        sync_id=sync_id,
                        base_master_step=base_master_step,
                        final_flush=final_flush,
                        want_state=want_state,
                        disconnect_reason=disconnect_reason,
                        round_metrics=round_metrics,
                    )
                    self._sync_queue.append(pending)
                    self._inflight_syncs[id(pending)] = pending
                    if sync_id is not None:
                        self._inflight_sync_ids[sync_id] = pending

            if early_reply is not None:
                return self._send_reply(responder, early_reply, worker_id=worker_id)

            if dup_reply is not None:
                if dup_snap_cached is not None or dup_snap_ref is not None:
                    try:
                        resolved_dup = self._resolve_snapshot(
                            dup_snap_cached,
                            dup_snap_ref,
                            allow_zstd=allow_zstd,
                        )
                    except (TypeError, TransportError) as exc:
                        return self._send_reply(
                            responder,
                            {"status": "error", "error": f"Failed to pack duplicate sync snapshot: {exc}"},
                            worker_id=worker_id,
                        )
                    assert resolved_dup is not None
                    sent_ok = self._send_heavy_reply(
                        responder,
                        _build_prepacked_reply_header(dup_reply, resolved_dup),
                        resolved_dup.blob,
                        worker_id=worker_id,
                    )
                    if sent_ok:
                        with self._cond:
                            self._full_replies_sent += 1
                            if resolved_dup.bytes_saved_compression > 0:
                                self._bytes_saved_compression += resolved_dup.bytes_saved_compression
                    return sent_ok
                return self._send_reply(responder, dup_reply, worker_id=worker_id)

            if existing_inflight is not None:
                signaled = existing_inflight.reply_event.wait(timeout=self._sync_timeout)
                if not signaled or existing_inflight.abandoned:
                    return self._send_reply(
                        responder,
                        {
                            "status": "timeout",
                            "error": f"SYNC timed out after {self._sync_timeout}s waiting for master",
                        },
                        worker_id=worker_id,
                    )
                return self._send_pending_sync_reply(
                    responder,
                    worker_id,
                    existing_inflight,
                    want_state=want_state,
                    allow_zstd=allow_zstd,
                )

            assert pending is not None
            signaled = pending.reply_event.wait(timeout=self._sync_timeout)
            if not signaled:
                with self._cond:
                    timed_out = not pending.reply_event.is_set()
                    if timed_out and not pending.claimed:
                        pending.abandoned = True
                        self._inflight_syncs.pop(id(pending), None)
                        if pending.sync_id is not None and self._inflight_sync_ids.get(pending.sync_id) is pending:
                            self._inflight_sync_ids.pop(pending.sync_id, None)
                        try:
                            self._sync_queue.remove(pending)
                        except ValueError:
                            pass
                        rec = self._workers.get(worker_id)
                        if rec is not None and rec.active and rec.state == "syncing":
                            rec.state = "training"
                if timed_out:
                    return self._send_reply(
                        responder,
                        {
                            "status": "timeout",
                            "error": f"SYNC timed out after {self._sync_timeout}s waiting for master",
                        },
                        worker_id=worker_id,
                    )

            return self._send_pending_sync_reply(
                responder,
                worker_id,
                pending,
                want_state=want_state,
                allow_zstd=allow_zstd,
            )
        finally:
            if tracked_wid is not None:
                self._end_worker_rpc(tracked_wid)

    def _handle_deregister(
        self,
        responder: RpcResponder,
        header: dict[str, Any],
        bytes_in: int = 0,
    ) -> bool:
        worker_id = header.get("worker_id")
        req_session = header.get("session_id")
        reason_raw = header.get("reason")
        reason = str(reason_raw) if reason_raw else "deregistered"
        found = False
        event: dict[str, Any] | None = None
        wid_int = worker_id if type(worker_id) is int else None

        with self._cond:
            if wid_int is not None and wid_int in self._workers:
                rec = self._workers[wid_int]
                session_matches = (
                    req_session is None
                    or not rec.session_id
                    or hmac.compare_digest(str(req_session).encode("utf-8"), rec.session_id.encode("utf-8"))
                )
                if session_matches and rec.state != "quarantined":
                    now = time.time()
                    rec.active = False
                    rec.state = "deregistered"
                    rec.disconnected_at = now
                    rec.last_seen = now
                    rec.disconnect_reason = reason
                    rec.bytes_in += bytes_in
                    found = True
                    event = {
                        "event": "worker_deregistered",
                        "timestamp": now,
                        "worker_id": wid_int,
                        "session_id": rec.session_id,
                        "label": rec.label,
                        "gpu_name": rec.gpu_name,
                        "gpu_count": rec.gpu_count,
                        "reason": reason,
                    }

        if event is not None:
            self._emit_swarm_event(event)
        return self._send_reply(
            responder,
            {"status": "ok", "worker_id": worker_id, "deregistered": found},
            worker_id=wid_int,
        )


# ==============================================================================
# Worker Client (Keep-Alive TCP/TLS Pool + QUIC Dispatch & Graceful Fallback)
# ==============================================================================

_CONTROL_RPC_OPS: frozenset[str] = frozenset({"HEARTBEAT", "STATUS", "FETCH_CONTRACT", "DEREGISTER"})


def _close_socket_quietly(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _is_stale_pooled_socket_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionClosedError, BrokenPipeError, ConnectionResetError, ssl.SSLEOFError)):
        return True
    cause = exc.__cause__
    if isinstance(cause, (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError)):
        return True
    if isinstance(exc, TransportError):
        msg = str(exc).lower()
        if (
            "peer closed" in msg
            or "truncated" in msg
            or "broken pipe" in msg
            or "connection reset" in msg
            or "socket error" in msg
            or "bad file descriptor" in msg
        ):
            return True
    return False


class TcpClientTransport:
    """Thread-safe keep-alive TCP/TLS socket pool with separate control and bulk slots."""

    def __init__(self, *, max_idle_per_slot: int = 2) -> None:
        self._max_idle_per_slot = max(1, int(max_idle_per_slot))
        self._lock = threading.Lock()
        self._pools: dict[str, list[socket.socket]] = {"control": [], "bulk": []}
        self._closed: bool = False
        self.reused_count: int = 0
        self.fresh_count: int = 0
        self.stale_retries: int = 0

    @staticmethod
    def _slot_for_op(op: Any) -> str:
        return "control" if op in _CONTROL_RPC_OPS else "bulk"

    @staticmethod
    def _is_socket_reusable(sock: socket.socket) -> bool:
        try:
            fd = sock.fileno()
            if fd < 0:
                return False
            if isinstance(sock, ssl.SSLSocket) and sock.pending() > 0:
                return False
            readable, _, errored = select.select([sock], [], [sock], 0.0)
            return not readable and not errored
        except (OSError, ValueError):
            return False

    def _checkout(self, slot: str) -> socket.socket | None:
        while True:
            with self._lock:
                if self._closed:
                    return None
                bucket = self._pools[slot]
                if not bucket:
                    return None
                sock = bucket.pop()
            if self._is_socket_reusable(sock):
                return sock
            _close_socket_quietly(sock)

    def _checkin(self, slot: str, sock: socket.socket) -> None:
        discard = False
        with self._lock:
            if self._closed or len(self._pools[slot]) >= self._max_idle_per_slot:
                discard = True
            else:
                self._pools[slot].append(sock)
        if discard:
            _close_socket_quietly(sock)

    def rpc(
        self,
        connect_fn: Callable[[], socket.socket],
        req_header: dict[str, Any],
        blob: bytes | bytearray | memoryview,
        *,
        io_timeout: float,
        max_payload_bytes: int,
        wire_compression: str = "none",
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        op = req_header.get("op")
        slot = self._slot_for_op(op)
        keep_socket_after = op != "DEREGISTER"

        sock = self._checkout(slot)
        reused = sock is not None
        if sock is None:
            sock = connect_fn()
            with self._lock:
                self.fresh_count += 1
        else:
            with self._lock:
                self.reused_count += 1

        for attempt in range(2):
            try:
                sock.settimeout(io_timeout)
                bytes_sent = send_frame(
                    sock,
                    req_header,
                    blob,
                    max_payload_bytes=max_payload_bytes,
                    wire_compression=wire_compression,
                )
                resp_header, resp_blob, bytes_received = _recv_frame_with_size(
                    sock,
                    max_payload_bytes=max_payload_bytes,
                    allow_clean_eof=reused,
                )
            except BaseException as exc:
                _close_socket_quietly(sock)
                if reused and attempt == 0 and _is_stale_pooled_socket_error(exc):
                    with self._lock:
                        self.stale_retries += 1
                    sock = connect_fn()
                    reused = False
                    with self._lock:
                        self.fresh_count += 1
                    continue
                raise

            if keep_socket_after and resp_header.get("status") == "ok":
                self._checkin(slot, sock)
            else:
                _close_socket_quietly(sock)
            return resp_header, resp_blob, bytes_sent, bytes_received

        raise TransportError("Unreachable TCP RPC retry state")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            socks: list[socket.socket] = []
            for bucket in self._pools.values():
                socks.extend(bucket)
                bucket.clear()
        for sock in socks:
            _close_socket_quietly(sock)


class FederatedClient:
    """Zero-pickle binary TCP/TLS and QUIC client used by federated worker processes."""

    def __init__(
        self,
        master_uri: str,
        *,
        token: str | None = None,
        tls_pin: str | None = None,
        connect_timeout: float = 30.0,
        sync_timeout: float = 120.0,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        reconnect_max_backoff: float = 30.0,
        quic_streams: int = 4,
        quic_fallback: bool = True,
        wire_compression: str = "none",
    ) -> None:
        scheme, host, port, uri_pin = parse_master_uri_full(master_uri)
        if connect_timeout <= 0:
            raise ValueError("connect_timeout must be positive")
        if sync_timeout <= 0:
            raise ValueError("sync_timeout must be positive")
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")
        if reconnect_max_backoff <= 0:
            raise ValueError("reconnect_max_backoff must be positive")
        if type(quic_streams) is not int or quic_streams < 1 or quic_streams > 16:
            raise ValueError(f"quic_streams must be an int in 1..16, got {quic_streams!r}")
        if type(quic_fallback) is not bool:
            raise ValueError("quic_fallback must be boolean")
        if wire_compression not in VALID_WIRE_COMPRESSIONS:
            raise ValueError(
                f"Invalid wire_compression {wire_compression!r}; expected one of {VALID_WIRE_COMPRESSIONS}"
            )

        norm_pin = _normalize_tls_pin(tls_pin) if tls_pin is not None else None
        if norm_pin is not None and scheme not in ("tls", "quic"):
            raise ValueError("tls_pin can only be used with a tls:// or quic:// master URI")
        if uri_pin is not None and norm_pin is not None and uri_pin != norm_pin:
            raise ValueError(
                f"Conflicting TLS pins between master_uri ({uri_pin}) and tls_pin argument ({norm_pin})"
            )

        self._scheme = scheme
        self._use_tls = scheme in ("tls", "quic")
        self._host = host
        self._port = port
        self._tls_pin: str | None = norm_pin or uri_pin
        self._master_uri = _format_master_uri(scheme, self._host, self._port)
        self._token = token if (token is not None and token != "") else None
        self._connect_timeout = float(connect_timeout)
        self._sync_timeout = float(sync_timeout)
        self._max_payload_bytes = int(max_payload_bytes)
        self._reconnect_max_backoff = float(reconnect_max_backoff)
        self._quic_streams = int(quic_streams)
        self._quic_fallback = bool(quic_fallback)
        self._wire_compression = resolve_compression_codec(wire_compression)
        self._last_rtt_ms: float | None = None

        self._transport_lock = threading.Lock()
        self._tcp_transport = TcpClientTransport()
        self._quic_transport: Any = None
        self._quic_fallen_back: bool = False
        self._active_transport_proto: str = "quic" if scheme == "quic" else ("tls" if scheme == "tls" else "tcp")
        self._closed: bool = False

    def close(self) -> None:
        """Close pooled TCP/TLS sockets and any persistent QUIC connection cleanly."""
        with self._transport_lock:
            self._closed = True
            quic_tr = self._quic_transport
            self._quic_transport = None
        self._tcp_transport.close()
        if quic_tr is not None:
            try:
                quic_tr.close()
            except Exception:
                pass

    def __enter__(self) -> FederatedClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def master_uri(self) -> str:
        return self._master_uri

    @property
    def scheme(self) -> str:
        return self._scheme

    @property
    def use_tls(self) -> bool:
        return self._use_tls

    @property
    def tls_pin(self) -> str | None:
        return self._tls_pin

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def active_transport_proto(self) -> str:
        return self._active_transport_proto

    @property
    def wire_compression(self) -> str:
        return self._wire_compression

    def set_wire_compression(self, mode: str) -> None:
        """Update effective outbound wire compression (auto-downgrading zstd -> zlib if unavailable)."""
        self._wire_compression = resolve_compression_codec(mode)

    def _switch_to_tls_fallback(self, reason: str) -> None:
        quic_tr: Any = None
        with self._transport_lock:
            if not self._quic_fallen_back:
                self._quic_fallen_back = True
                self._active_transport_proto = "tls"
                self._use_tls = True
                quic_tr = self._quic_transport
                self._quic_transport = None
                tls_target = _format_master_uri("tls", self._host, self._port)
                logger.warning(
                    "QUIC transport unavailable for %s (%s); falling back to %s",
                    self._master_uri,
                    reason,
                    tls_target,
                )
        if quic_tr is not None:
            try:
                quic_tr.close()
            except Exception:
                pass

    def _get_or_create_quic_transport(self) -> Any:
        with self._transport_lock:
            if self._quic_fallen_back:
                return None
            if self._quic_transport is not None:
                return self._quic_transport
            from . import quic_transport as _qt

            if not _qt.is_quic_available():
                raise ImportError("Optional dependency 'aioquic' is not installed")
            tr = _qt.QuicClientTransport(
                host=self._host,
                port=self._port,
                tls_pin=self._tls_pin,
                quic_streams=self._quic_streams,
                connect_timeout=min(5.0, self._connect_timeout),
                idle_timeout=max(60.0, self._sync_timeout),
            )
            self._quic_transport = tr
            self._active_transport_proto = "quic"
            return tr

    def _wrap_tls_and_verify_pin(self, sock: socket.socket) -> socket.socket:
        if not self._use_tls:
            return sock

        if self._tls_pin is not None:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        else:
            ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2

        try:
            tls_sock = ctx.wrap_socket(sock, server_hostname=self._host)
        except ssl.SSLCertVerificationError as exc:
            try:
                sock.close()
            except OSError:
                pass
            raise AuthenticationError(
                f"TLS certificate verification failed for {self._master_uri}: {exc}"
            ) from exc
        except (ssl.SSLError, TimeoutError, OSError) as exc:
            try:
                sock.close()
            except OSError:
                pass
            raise TransportError(f"TLS handshake failed for {self._master_uri}: {exc}") from exc

        if self._tls_pin is not None:
            peer_der = tls_sock.getpeercert(binary_form=True)
            if not peer_der:
                try:
                    tls_sock.close()
                except OSError:
                    pass
                raise AuthenticationError(
                    f"TLS peer {self._master_uri} did not present a certificate for pin verification"
                )
            actual_pin = "sha256:" + hashlib.sha256(peer_der).hexdigest()
            if not hmac.compare_digest(actual_pin.encode("ascii"), self._tls_pin.encode("ascii")):
                try:
                    tls_sock.close()
                except OSError:
                    pass
                raise AuthenticationError(
                    f"TLS certificate pin mismatch for {self._master_uri}: "
                    f"expected {self._tls_pin}, got {actual_pin}"
                )

        return tls_sock

    def _connect_once(self, timeout: float) -> socket.socket:
        sock = socket.create_connection((self._host, self._port), timeout=timeout)
        _configure_socket(sock)
        if self._use_tls:
            sock.settimeout(timeout)
            return self._wrap_tls_and_verify_pin(sock)
        return sock

    def _sleep_interruptible(
        self,
        seconds: float,
        stop_check: Callable[[], bool] | None,
    ) -> bool:
        """Sleep up to ``seconds`` in small increments; returns True if ``stop_check`` fired."""
        if seconds <= 0:
            return bool(stop_check is not None and stop_check())
        end = time.monotonic() + seconds
        while True:
            if stop_check is not None and stop_check():
                return True
            remaining = end - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(remaining, 0.1))

    def _connect(
        self,
        *,
        retry_transient: bool = False,
        base_backoff: float = 0.05,
        max_backoff: float | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> socket.socket:
        deadline = time.monotonic() + self._connect_timeout
        eff_max_backoff = (
            min(float(max_backoff), self._reconnect_max_backoff)
            if max_backoff is not None
            else min(0.5, self._reconnect_max_backoff)
        )
        attempt = 0
        last_exc: Exception | None = None

        while True:
            if stop_check is not None and stop_check():
                raise TransportError(f"Connection to {self._master_uri} cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TransportError(
                    f"Failed to connect to {self._master_uri} within {self._connect_timeout}s: {last_exc}"
                ) from last_exc
            attempt_timeout = min(remaining, 2.0) if retry_transient else remaining
            try:
                return self._connect_once(attempt_timeout)
            except AuthenticationError:
                raise
            except (ConnectionRefusedError, ConnectionResetError) as exc:
                last_exc = exc
                if not retry_transient:
                    raise TransportError(f"Failed to connect to {self._master_uri}: {exc}") from exc
                cap = min(eff_max_backoff, base_backoff * (2 ** min(attempt, 20)))
                attempt += 1
                remaining_after = max(0.0, deadline - time.monotonic())
                if remaining_after <= 0:
                    raise TransportError(
                        f"Failed to connect to {self._master_uri} within {self._connect_timeout}s: {exc}"
                    ) from exc
                sleep_for = min(remaining_after, max(min(0.01, cap), random.uniform(0.0, cap)))
                if self._sleep_interruptible(sleep_for, stop_check):
                    raise TransportError(f"Connection to {self._master_uri} cancelled") from exc
            except TimeoutError as exc:
                last_exc = exc
                remaining_after = deadline - time.monotonic()
                if not retry_transient or remaining_after <= 0:
                    raise TransportError(
                        f"Timed out connecting to {self._master_uri} after {self._connect_timeout}s"
                    ) from exc
                cap = min(eff_max_backoff, base_backoff * (2 ** min(attempt, 20)))
                attempt += 1
                sleep_for = min(remaining_after, max(min(0.01, cap), random.uniform(0.0, cap)))
                if self._sleep_interruptible(sleep_for, stop_check):
                    raise TransportError(f"Connection to {self._master_uri} cancelled") from exc
            except TransportError as exc:
                last_exc = exc
                if not retry_transient:
                    raise
                remaining_after = deadline - time.monotonic()
                if remaining_after <= 0:
                    raise
                cap = min(eff_max_backoff, base_backoff * (2 ** min(attempt, 20)))
                attempt += 1
                sleep_for = min(remaining_after, max(min(0.01, cap), random.uniform(0.0, cap)))
                if self._sleep_interruptible(sleep_for, stop_check):
                    raise TransportError(f"Connection to {self._master_uri} cancelled") from exc
            except OSError as exc:
                raise TransportError(f"Socket error connecting to {self._master_uri}: {exc}") from exc

    def connect_with_backoff(
        self,
        fn: Callable[[], _T] | None = None,
        *,
        max_seconds: float | None = None,
        base_backoff: float = 0.25,
        max_backoff: float | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> Any:
        """Connect (or invoke ``fn``) with full-jitter exponential backoff up to ``max_seconds``.

        When ``max_seconds == 0.0``, retries indefinitely until ``stop_check()`` returns True.
        Never retries ``AuthenticationError``, ``HandshakeMismatchError``,
        ``WorkerQuarantinedError``, or ``ReRegisterRequiredError``.
        """
        if base_backoff <= 0:
            raise ValueError("base_backoff must be positive")
        eff_max_backoff = (
            float(max_backoff) if max_backoff is not None else self._reconnect_max_backoff
        )
        if eff_max_backoff <= 0:
            raise ValueError("max_backoff must be positive")

        budget = self._connect_timeout if max_seconds is None else float(max_seconds)
        if budget < 0:
            raise ValueError("max_seconds must be >= 0")
        deadline: float | None = (time.monotonic() + budget) if budget > 0 else None

        attempt = 0
        last_exc: Exception | None = None
        while True:
            if stop_check is not None and stop_check():
                raise TransportError(f"Reconnect to {self._master_uri} cancelled") from last_exc
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportError(
                        f"Failed to connect to {self._master_uri} within {budget}s: {last_exc}"
                    ) from last_exc
                attempt_timeout = min(remaining, self._connect_timeout, 10.0)
            else:
                attempt_timeout = min(self._connect_timeout, 10.0)

            try:
                if fn is None:
                    return self._connect_once(max(0.05, attempt_timeout))
                return fn()
            except (
                AuthenticationError,
                HandshakeMismatchError,
                WorkerQuarantinedError,
                ReRegisterRequiredError,
            ):
                raise
            except (TransportError, OSError) as exc:
                last_exc = exc
                cap = min(eff_max_backoff, base_backoff * (2 ** min(attempt, 20)))
                attempt += 1
                delay = random.uniform(0.0, cap)
                if deadline is not None:
                    remaining_after = deadline - time.monotonic()
                    if remaining_after <= 0:
                        raise TransportError(
                            f"Failed to connect to {self._master_uri} within {budget}s: {exc}"
                        ) from exc
                    delay = min(delay, remaining_after)
                if self._sleep_interruptible(delay, stop_check):
                    raise TransportError(f"Reconnect to {self._master_uri} cancelled") from exc

    def _rpc(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        io_timeout: float,
        retry_connect: bool = False,
        base_backoff: float = 0.05,
        max_backoff: float | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        req_header = dict(header)
        if self._token is not None:
            req_header["auth_token"] = self._token
        if not is_zstd_available():
            req_header["supports_zstd"] = False

        resp_header: dict[str, Any] | None = None
        resp_blob: bytearray = bytearray()
        bytes_sent = 0
        bytes_received = 0

        use_quic = self._scheme == "quic" and not self._quic_fallen_back
        if use_quic:
            quic_tr: Any = None
            try:
                quic_tr = self._get_or_create_quic_transport()
            except ImportError as exc:
                if not self._quic_fallback:
                    raise TransportError(
                        f"QUIC transport requested for {self._master_uri} with quic_fallback=False, "
                        f"but aioquic is unavailable: {exc}"
                    ) from exc
                self._switch_to_tls_fallback(str(exc))
                quic_tr = None

            if quic_tr is not None:
                from .quic_transport import QuicConnectError

                try:
                    resp_header, resp_blob, bytes_sent, bytes_received = quic_tr.rpc(
                        req_header,
                        blob,
                        timeout=io_timeout,
                        max_payload_bytes=self._max_payload_bytes,
                        wire_compression=self._wire_compression,
                    )
                except AuthenticationError:
                    raise
                except QuicConnectError as exc:
                    if not self._quic_fallback:
                        raise TransportError(
                            f"QUIC connect to {self._master_uri} failed (quic_fallback=False): {exc}"
                        ) from exc
                    self._switch_to_tls_fallback(str(exc))

        if resp_header is None:
            def _dial() -> socket.socket:
                return self._connect(
                    retry_transient=retry_connect,
                    base_backoff=base_backoff,
                    max_backoff=max_backoff,
                    stop_check=stop_check,
                )

            resp_header, resp_blob, bytes_sent, bytes_received = self._tcp_transport.rpc(
                _dial,
                req_header,
                blob,
                io_timeout=io_timeout,
                max_payload_bytes=self._max_payload_bytes,
                wire_compression=self._wire_compression,
            )

        status = resp_header.get("status")
        if status == "ok":
            return resp_header, resp_blob, bytes_sent, bytes_received
        if status == "unauthorized":
            raise AuthenticationError(str(resp_header.get("error", "Unauthorized")))
        if status == "mismatch":
            raise HandshakeMismatchError(str(resp_header.get("error", "Handshake mismatch")))
        if status == "re_register_required":
            raise ReRegisterRequiredError(
                str(resp_header.get("error", "Coordinator requires worker re-registration"))
            )
        if status == "quarantined":
            raise WorkerQuarantinedError(
                str(resp_header.get("error", "Worker has been quarantined by coordinator"))
            )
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

    def fetch_contract(
        self,
        *,
        retry_connect: bool = True,
        stop_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Fetch the coordinator's contract payload, digests, and swarm policy."""
        resp_header, _, _, _ = self._rpc(
            {"op": "FETCH_CONTRACT"},
            io_timeout=min(self._connect_timeout, 30.0),
            retry_connect=retry_connect,
            stop_check=stop_check,
        )
        return resp_header

    def register(
        self,
        config_sha256: str = "",
        frozen_sha256: str = "",
        *,
        requested_worker_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        model_contract_sha256: str | None = None,
        data_contract_sha256: str | None = None,
        capabilities: dict[str, Any] | None = None,
        label: str | None = None,
        hostname: str | None = None,
        base_backoff: float = 0.05,
        max_backoff: float | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> RegisterResponse:
        """Register with master, retrying transient connection failures up to ``connect_timeout``."""
        req: dict[str, Any] = {
            "op": "REGISTER",
            "config_sha256": str(config_sha256),
            "frozen_sha256": str(frozen_sha256),
        }
        if requested_worker_id is not None:
            req["requested_worker_id"] = int(requested_worker_id)
        if metadata is not None:
            req["metadata"] = dict(metadata)
        if model_contract_sha256 is not None:
            req["model_contract_sha256"] = str(model_contract_sha256)
        if data_contract_sha256 is not None:
            req["data_contract_sha256"] = str(data_contract_sha256)
        if capabilities is not None:
            req["capabilities"] = dict(capabilities)
        if label is not None:
            req["label"] = str(label)
        if hostname is not None:
            req["hostname"] = str(hostname)

        resp_header, resp_blob, bytes_sent, bytes_received = self._rpc(
            req,
            io_timeout=max(self._connect_timeout, self._sync_timeout),
            retry_connect=True,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            stop_check=stop_check,
        )
        state_payload = self._unpack_response_state(resp_header, resp_blob)
        policy = resp_header.get("swarm_policy")
        return RegisterResponse(
            worker_id=int(resp_header["worker_id"]),
            phase=str(resp_header["phase"]),
            master_version=int(resp_header["master_version"]),
            master_step=int(resp_header["master_step"]),
            effective_steps=int(resp_header["effective_steps"]),
            state_payload=state_payload,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
            session_id=str(resp_header.get("session_id", "")),
            coordinator_epoch=str(resp_header.get("coordinator_epoch", "")),
            heartbeat_interval=float(resp_header.get("heartbeat_interval", 10.0)),
            worker_lease_seconds=float(resp_header.get("worker_lease_seconds", 45.0)),
            swarm_policy=dict(policy) if isinstance(policy, dict) else None,
            snapshot_step=int(resp_header.get("snapshot_step", resp_header["master_step"])),
            initial_stagger_steps=int(resp_header.get("initial_stagger_steps", 0)),
        )

    def heartbeat(
        self,
        worker_id: int,
        *,
        session_id: str | None = None,
        coordinator_epoch: str | None = None,
        round_progress_steps: int | None = None,
        round_target_steps: int | None = None,
        local_steps_per_second: float | None = None,
        state: str | None = None,
        rtt_ms: float | None = None,
        gpu_util_pct: float | None = None,
        sync_stall_ms_ema: float | None = None,
        async_overlap_enabled: bool | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Renew worker lease and exchange lightweight progress/RTT/efficiency telemetry."""
        sent_ts = time.monotonic()
        req: dict[str, Any] = {
            "op": "HEARTBEAT",
            "worker_id": int(worker_id),
            "client_ts": sent_ts,
        }
        if session_id is not None:
            req["session_id"] = str(session_id)
        if coordinator_epoch is not None:
            req["coordinator_epoch"] = str(coordinator_epoch)
        if round_progress_steps is not None:
            req["round_progress_steps"] = int(round_progress_steps)
        if round_target_steps is not None:
            req["round_target_steps"] = int(round_target_steps)
        if local_steps_per_second is not None:
            req["local_steps_per_second"] = float(local_steps_per_second)
        if state is not None:
            req["state"] = str(state)
        effective_rtt = rtt_ms if rtt_ms is not None else self._last_rtt_ms
        if effective_rtt is not None:
            req["rtt_ms"] = float(effective_rtt)
        if gpu_util_pct is not None and math.isfinite(float(gpu_util_pct)):
            req["gpu_util_pct"] = max(0.0, min(100.0, float(gpu_util_pct)))
        if sync_stall_ms_ema is not None and math.isfinite(float(sync_stall_ms_ema)) and float(sync_stall_ms_ema) >= 0.0:
            req["sync_stall_ms_ema"] = float(sync_stall_ms_ema)
        if async_overlap_enabled is not None:
            req["async_overlap_enabled"] = bool(async_overlap_enabled)

        io_timeout = float(timeout) if timeout is not None else min(self._connect_timeout, 10.0)
        resp_header, _, _, _ = self._rpc(
            req,
            io_timeout=io_timeout,
            retry_connect=False,
        )
        measured_rtt_ms = (time.monotonic() - sent_ts) * 1000.0
        self._last_rtt_ms = measured_rtt_ms
        result = dict(resp_header)
        result["rtt_ms"] = measured_rtt_ms
        return result

    def wait_for_active(
        self,
        worker_id: int,
        *,
        poll_interval: float = 2.0,
        stop_check: Callable[[], bool] | None = None,
        session_id: str | None = None,
        coordinator_epoch: str | None = None,
    ) -> ActiveResponse:
        """Long-poll ``POLL_WARMUP`` until master exits warmup or ``stop_check()`` fires."""
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")

        total_sent = 0
        total_received = 0
        last_version = 0
        last_step = 0
        last_effective = 0
        last_epoch = str(coordinator_epoch) if coordinator_epoch is not None else ""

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
                    coordinator_epoch=last_epoch,
                )

            req: dict[str, Any] = {
                "op": "POLL_WARMUP",
                "worker_id": int(worker_id),
                "timeout": float(poll_interval),
            }
            if session_id is not None:
                req["session_id"] = str(session_id)
            if coordinator_epoch is not None:
                req["coordinator_epoch"] = str(coordinator_epoch)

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
            if "coordinator_epoch" in resp_header:
                last_epoch = str(resp_header["coordinator_epoch"])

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
                    coordinator_epoch=last_epoch,
                )

    def sync(
        self,
        worker_id: int,
        *,
        base_version: int,
        local_steps: int,
        payload_kind: str,
        payload: Any,
        sync_id: str | None = None,
        session_id: str | None = None,
        coordinator_epoch: str | None = None,
        base_master_step: int | None = None,
        final_flush: bool = False,
        want_state: bool = True,
        disconnect_reason: str | None = None,
        round_metrics: dict[str, Any] | None = None,
        io_timeout: float | None = None,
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

        if sync_id is not None:
            req["sync_id"] = str(sync_id)
        if session_id is not None:
            req["session_id"] = str(session_id)
        if coordinator_epoch is not None:
            req["coordinator_epoch"] = str(coordinator_epoch)
        if base_master_step is not None:
            req["base_master_step"] = int(base_master_step)
        if final_flush:
            req["final_flush"] = True
        if not want_state:
            req["want_state"] = False
        if disconnect_reason is not None:
            req["disconnect_reason"] = str(disconnect_reason)
        if round_metrics is not None:
            req["round_metrics"] = dict(round_metrics)

        eff_timeout = float(io_timeout) if io_timeout is not None else self._sync_timeout
        resp_header, resp_blob, bytes_sent, bytes_received = self._rpc(
            req,
            blob_view,
            io_timeout=eff_timeout,
            retry_connect=False,
        )
        state_payload = self._unpack_response_state(resp_header, resp_blob)
        raw_dbv = resp_header.get("delta_base_version")
        delta_bv = int(raw_dbv) if type(raw_dbv) is int else None
        return SyncResponse(
            phase=str(resp_header["phase"]),
            merge_status=str(resp_header["merge_status"]),
            master_version=int(resp_header["master_version"]),
            master_step=int(resp_header["master_step"]),
            effective_steps=int(resp_header["effective_steps"]),
            state_payload=state_payload,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
            coordinator_epoch=str(resp_header.get("coordinator_epoch", "")),
            state_kind=str(resp_header.get("state_kind", "full")),
            delta_base_version=delta_bv,
        )

    def deregister(
        self,
        worker_id: int,
        *,
        session_id: str | None = None,
        coordinator_epoch: str | None = None,
        reason: str | None = None,
    ) -> bool:
        """Best-effort worker deregistration on shutdown; never raises on network failure."""
        req: dict[str, Any] = {"op": "DEREGISTER", "worker_id": int(worker_id)}
        if session_id is not None:
            req["session_id"] = str(session_id)
        if coordinator_epoch is not None:
            req["coordinator_epoch"] = str(coordinator_epoch)
        if reason is not None:
            req["reason"] = str(reason)
        try:
            resp_header, _, _, _ = self._rpc(
                req,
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
