"""QUIC multi-stream transport (``quic://``) for hierarchical asynchronous federated training.

Optional dependency: requires ``aioquic>=1.2,<2`` (``pip install 'hypergan[quic]'``).
All ``aioquic`` and ``cryptography`` imports are strictly lazy so importing this
module or checking ``is_quic_available()`` never fails when ``aioquic`` is absent.

Wire framing over QUIC:
- Control RPCs and blobs ``<= 2 MiB`` (or ``quic_streams <= 1``):
  Standard ``HGFD`` v1 frame on a single bidirectional QUIC stream.
- Bulk blobs ``> 2 MiB`` with ``quic_streams > 1`` (in BOTH directions:
  Client->Master ``SYNC`` uploads AND Master->Client ``REGISTER``/``SYNC`` replies):
  Primary bidirectional stream carries ``HGFD`` header with
  ``"stream_mux": {"transfer_id": int, "num_chunks": N, "blob_len": L, "blob_sha256": hex}``
  and ``blob_len = 0`` inline, while ``M = min(quic_streams, N)`` parallel
  unidirectional QUIC data streams carry chunks framed as:
      [4B b"HGCK"][8B transfer_id uint64 BE][4B chunk_idx uint32 BE]
      [8B offset uint64 BE][4B length uint32 BE][raw chunk bytes]

Security & DoS invariants:
- TLS 1.3 leaf certificate DER SHA-256 pin is verified in constant time
  immediately after handshake via ``hmac.compare_digest``.
- ``max_payload_bytes`` is enforced for BOTH wire ``blob_len`` and declared
  ``raw_blob_len`` BEFORE allocating reassembly buffers or decompressing.
- Out-of-order chunks are bounded, SHA-256 verified, and evicted cleanly on
  timeout or connection termination so aborted transfers never leak memory.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import Future as ConcurrentFuture
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import math
import socket
import ssl
import struct
import threading
import time
from typing import Any, Callable

from .transport import (
    _BLOB_LEN_STRUCT,
    _DIGEST_SIZE,
    _PREFIX_STRUCT,
    DEFAULT_MAX_PAYLOAD_BYTES,
    MAGIC,
    PROTOCOL_VERSION,
    AuthenticationError,
    ConnectionClosedError,
    PayloadTooLargeError,
    TransportError,
    _decompress_received_frame_blob,
    _PrepackedReplyHeader,
    _prepare_outbound_frame,
    _serialize_header_bytes,
)

logger = logging.getLogger(__name__)

QUIC_ALPN: str = "hgfd-1"
QUIC_MULTISTREAM_THRESHOLD_BYTES: int = 2 * 1024 * 1024  # 2 MiB
HGCK_MAGIC: bytes = b"HGCK"
_HGCK_HEADER_STRUCT = struct.Struct(">4sQIQI")  # magic(4), transfer_id(8), chunk_idx(4), offset(8), length(4)
_QUIC_WRITE_SLICE_BYTES: int = 256 * 1024  # 256 KiB slices for smooth pacing & zero HoL blocking
_QUIC_CHUNK_TARGET_BYTES: int = 1024 * 1024  # 1 MiB target chunk size
_QUIC_STREAM_HWM_BYTES: int = 2 * 1024 * 1024  # 2 MiB per-stream outbound buffer high-water mark
_UDP_SOCKET_BUF_BYTES: int = 8 * 1024 * 1024  # 8 MiB best-effort UDP socket buffer
_MAX_EARLY_CHUNK_BYTES_PER_CONN: int = 64 * 1024 * 1024  # 64 MiB cap on unsolicited early HGCK chunks
_EARLY_TRANSFER_TTL_SECONDS: float = 30.0
_MAX_MUX_CHUNKS: int = 65536


class QuicConnectError(TransportError):
    """Raised when QUIC UDP connection / handshake fails (eligible for TLS fallback)."""


def is_quic_available() -> bool:
    """Return True if optional ``aioquic`` runtime is importable."""
    try:
        import aioquic  # noqa: F401
        import aioquic.asyncio  # noqa: F401
        import aioquic.quic.configuration  # noqa: F401

        return True
    except Exception:
        return False


def _configure_udp_socket(sock: socket.socket | None) -> None:
    if sock is None:
        return
    for opt in (socket.SO_RCVBUF, socket.SO_SNDBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, _UDP_SOCKET_BUF_BYTES)
        except OSError:
            pass


def _format_peer_addr(addr: Any) -> str:
    if isinstance(addr, tuple) and len(addr) >= 2:
        host = str(addr[0])
        port = int(addr[1])
        if ":" in host and not host.startswith("["):
            return f"[{host}]:{port}"
        return f"{host}:{port}"
    return str(addr or "quic-peer")


def _make_quic_configuration(
    *,
    is_client: bool,
    idle_timeout: float,
    verify_mode: int | None = None,
    server_name: str | None = None,
) -> Any:
    from aioquic.quic.configuration import QuicConfiguration

    kwargs: dict[str, Any] = {
        "is_client": bool(is_client),
        "alpn_protocols": [QUIC_ALPN],
        "max_datagram_size": 1200,
        "max_data": 64 * 1024 * 1024,
        "max_stream_data": 32 * 1024 * 1024,
        "idle_timeout": max(60.0, float(idle_timeout)),
    }
    if verify_mode is not None:
        kwargs["verify_mode"] = verify_mode
    if server_name is not None:
        kwargs["server_name"] = server_name
    try:
        return QuicConfiguration(**kwargs, congestion_control_algorithm="cubic")
    except (TypeError, ValueError):
        return QuicConfiguration(**kwargs)


# ==============================================================================
# Out-of-Order Multi-Stream Chunk Reassembly (HGCK)
# ==============================================================================


@dataclass
class _InboundTransfer:
    transfer_id: int
    created_at: float
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    attached: bool = False
    blob_len: int = 0
    num_chunks: int = 0
    blob_sha256: str = ""
    buf: bytearray | None = None
    received_chunks: set[int] = field(default_factory=set)
    bytes_written: int = 0
    chunk_wire_bytes: int = 0
    early_chunks: list[tuple[int, int, bytes]] = field(default_factory=list)
    early_bytes: int = 0
    error: BaseException | None = None

    def fail(self, exc: BaseException) -> None:
        if self.error is None:
            self.error = exc
        self.early_chunks.clear()
        self.buf = None
        self.done_event.set()


def _install_chunk_into_attached(
    transfer: _InboundTransfer,
    chunk_idx: int,
    offset: int,
    data: bytes | bytearray | memoryview,
) -> None:
    if transfer.error is not None or transfer.buf is None:
        return
    length = len(data)
    if chunk_idx < 0 or chunk_idx >= transfer.num_chunks:
        transfer.fail(TransportError(f"Invalid HGCK chunk_idx {chunk_idx} (num_chunks={transfer.num_chunks})"))
        return
    if chunk_idx in transfer.received_chunks:
        transfer.fail(TransportError(f"Duplicate HGCK chunk_idx {chunk_idx} for transfer {transfer.transfer_id}"))
        return
    if offset < 0 or offset + length > transfer.blob_len:
        transfer.fail(
            TransportError(
                f"HGCK chunk {chunk_idx} range [{offset}:{offset + length}] exceeds blob_len={transfer.blob_len}"
            )
        )
        return
    if length > 0:
        transfer.buf[offset : offset + length] = data
    transfer.received_chunks.add(chunk_idx)
    transfer.bytes_written += length
    if len(transfer.received_chunks) == transfer.num_chunks:
        if transfer.bytes_written != transfer.blob_len:
            transfer.fail(
                TransportError(
                    f"HGCK transfer {transfer.transfer_id} total bytes {transfer.bytes_written} != blob_len {transfer.blob_len}"
                )
            )
            return
        actual_sha = hashlib.sha256(transfer.buf).hexdigest()
        if not hmac.compare_digest(actual_sha.encode("ascii"), transfer.blob_sha256.encode("ascii")):
            transfer.fail(
                TransportError(
                    f"HGCK transfer {transfer.transfer_id} SHA-256 mismatch: expected {transfer.blob_sha256}, got {actual_sha}"
                )
            )
            return
        transfer.done_event.set()


# ==============================================================================
# Async Stream Framing Helpers (Single-Stream HGFD & Multi-Stream HGCK)
# ==============================================================================


async def _read_exact_stream(
    reader: asyncio.StreamReader,
    n: int,
    *,
    allow_clean_eof: bool = False,
) -> bytes:
    if n == 0:
        return b""
    try:
        return await reader.readexactly(n)
    except asyncio.IncompleteReadError as exc:
        if allow_clean_eof and len(exc.partial) == 0:
            raise ConnectionClosedError("QUIC stream closed cleanly at frame boundary") from exc
        raise TransportError(
            f"Truncated QUIC stream read: expected {n} bytes, got {len(exc.partial)}"
        ) from exc
    except (ConnectionError, OSError) as exc:
        raise TransportError(f"QUIC stream read error: {exc}") from exc


async def _read_into_view(
    reader: asyncio.StreamReader,
    dst: memoryview,
    *,
    chunk_bytes: int = _QUIC_WRITE_SLICE_BYTES,
) -> None:
    total = len(dst)
    pos = 0
    while pos < total:
        want = min(chunk_bytes, total - pos)
        try:
            data = await reader.read(want)
        except (ConnectionError, OSError) as exc:
            raise TransportError(f"QUIC stream read error ({pos}/{total} bytes): {exc}") from exc
        if not data:
            raise TransportError(f"Truncated QUIC stream payload: expected {total} bytes, got {pos}")
        end = pos + len(data)
        dst[pos:end] = data
        pos = end


def _stream_send_buffer_bytes(protocol: Any, stream_id: int) -> int:
    streams = getattr(protocol._quic, "_streams", None)
    if not isinstance(streams, dict):
        return 0
    stream = streams.get(stream_id)
    if stream is None:
        return 0
    sender = getattr(stream, "sender", None)
    buf = getattr(sender, "_buffer", None) if sender is not None else None
    return len(buf) if buf is not None else 0


def _stream_send_is_finished(protocol: Any, stream_id: int) -> bool:
    streams = getattr(protocol._quic, "_streams", None)
    if not isinstance(streams, dict):
        return True
    stream = streams.get(stream_id)
    if stream is None:
        return True
    sender = getattr(stream, "sender", None)
    if sender is None:
        return True
    return bool(getattr(sender, "is_finished", True))


async def _write_paced(
    protocol: Any,
    writer: asyncio.StreamWriter,
    data: bytes | bytearray | memoryview,
    *,
    on_chunk_sent: Callable[[int], None] | None = None,
) -> None:
    view = memoryview(data).cast("B") if len(data) else memoryview(b"")
    total = len(view)
    pos = 0
    stream_id = writer.get_extra_info("stream_id")
    while pos < total:
        if protocol._quic.is_closing():
            raise ConnectionClosedError("QUIC connection closed while sending stream data")
        if isinstance(stream_id, int):
            while _stream_send_buffer_bytes(protocol, stream_id) > _QUIC_STREAM_HWM_BYTES:
                if protocol._quic.is_closing():
                    raise ConnectionClosedError("QUIC connection closed while pacing stream data")
                protocol.transmit()
                await asyncio.sleep(0.002)
        end = min(pos + _QUIC_WRITE_SLICE_BYTES, total)
        writer.write(bytes(view[pos:end]))
        protocol.transmit()
        chunk_len = end - pos
        pos = end
        if on_chunk_sent is not None:
            on_chunk_sent(chunk_len)
        await asyncio.sleep(0)


async def _wait_streams_acked(
    protocol: Any,
    stream_ids: list[int],
    *,
    timeout: float = 30.0,
) -> None:
    if not stream_ids:
        return
    deadline = time.monotonic() + max(0.5, float(timeout))
    while True:
        if protocol._quic.is_closing():
            raise ConnectionClosedError("QUIC connection closed before peer acknowledged transfer")
        if all(_stream_send_is_finished(protocol, sid) for sid in stream_ids):
            return
        if time.monotonic() >= deadline:
            return
        protocol.transmit()
        await asyncio.sleep(0.005)


def _attach_stream_mux_header(
    header: dict[str, Any],
    mux_meta: dict[str, Any],
    *,
    blob_compression: str | None = None,
    raw_blob_len: int | None = None,
) -> dict[str, Any]:
    if isinstance(header, _PrepackedReplyHeader):
        env = dict(header)
        env["stream_mux"] = mux_meta
        if blob_compression is not None and raw_blob_len is not None:
            env["blob_compression"] = blob_compression
            env["raw_blob_len"] = raw_blob_len
        return _PrepackedReplyHeader(env, header._prepacked_suffix)
    copied = dict(header)
    copied["stream_mux"] = mux_meta
    if blob_compression is not None and raw_blob_len is not None:
        copied["blob_compression"] = blob_compression
        copied["raw_blob_len"] = raw_blob_len
    return copied


async def _send_quic_frame(
    protocol: Any,
    bidi_writer: asyncio.StreamWriter,
    header: dict[str, Any],
    blob: bytes | bytearray | memoryview = b"",
    *,
    quic_streams: int = 4,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    wire_compression: str = "none",
    on_chunk_sent: Callable[[int], None] | None = None,
    wait_acked: bool = False,
    ack_timeout: float = 30.0,
) -> int:
    """Send an ``HGFD`` frame over QUIC, auto-switching to parallel ``HGCK`` streams above 2 MiB."""
    if protocol._quic.is_closing():
        raise ConnectionClosedError("QUIC connection is closing")

    # Apply compression & max_payload_bytes checks identically to TCP send_frame.
    header_bytes_single, blob_view = _prepare_outbound_frame(
        header,
        blob,
        max_payload_bytes=max_payload_bytes,
        wire_compression=wire_compression,
    )
    blob_len = len(blob_view)
    bidi_sid = bidi_writer.get_extra_info("stream_id")

    use_multistream = blob_len > QUIC_MULTISTREAM_THRESHOLD_BYTES and quic_streams > 1
    if not use_multistream:
        header_len = len(header_bytes_single)
        prefix = _PREFIX_STRUCT.pack(MAGIC, PROTOCOL_VERSION, header_len)
        blob_len_bytes = _BLOB_LEN_STRUCT.pack(blob_len)
        hasher = hashlib.sha256()
        hasher.update(prefix)
        hasher.update(header_bytes_single)
        hasher.update(blob_len_bytes)
        if blob_len:
            hasher.update(blob_view)
        digest = hasher.digest()

        bidi_writer.write(prefix)
        await _write_paced(protocol, bidi_writer, header_bytes_single, on_chunk_sent=on_chunk_sent)
        bidi_writer.write(blob_len_bytes)
        if blob_len:
            await _write_paced(protocol, bidi_writer, blob_view, on_chunk_sent=on_chunk_sent)
        bidi_writer.write(digest)
        bidi_writer.write_eof()
        protocol.transmit()

        if wait_acked and blob_len >= 64 * 1024 and isinstance(bidi_sid, int):
            await _wait_streams_acked(protocol, [bidi_sid], timeout=ack_timeout)
        return _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + blob_len + _DIGEST_SIZE

    # Multi-stream parallel chunked bulk framing (> 2 MiB with quic_streams > 1).
    blob_sha256 = hashlib.sha256(blob_view).hexdigest()
    transfer_id = protocol.next_transfer_id()
    num_chunks = max(
        int(quic_streams),
        min(_MAX_MUX_CHUNKS, int(math.ceil(blob_len / float(_QUIC_CHUNK_TARGET_BYTES)))),
    )
    num_streams = min(int(quic_streams), num_chunks)

    # Preserve compression metadata if _prepare_outbound_frame compressed an uncompressed header.
    applied_comp: str | None = None
    applied_raw_len: int | None = None
    if header.get("blob_compression") in (None, "none") and wire_compression != "none":
        parsed_meta = json.loads(header_bytes_single.decode("utf-8"))
        if parsed_meta.get("blob_compression") not in (None, "none"):
            applied_comp = str(parsed_meta["blob_compression"])
            applied_raw_len = int(parsed_meta["raw_blob_len"])

    mux_meta = {
        "transfer_id": transfer_id,
        "num_chunks": num_chunks,
        "blob_len": blob_len,
        "blob_sha256": blob_sha256,
    }
    mux_header = _attach_stream_mux_header(
        header,
        mux_meta,
        blob_compression=applied_comp,
        raw_blob_len=applied_raw_len,
    )
    primary_header_bytes = _serialize_header_bytes(mux_header)
    primary_header_len = len(primary_header_bytes)
    if primary_header_len == 0 or primary_header_len > 0xFFFFFFFF:
        raise PayloadTooLargeError(f"Header length out of uint32 range: {primary_header_len}")
    if primary_header_len > max_payload_bytes or (primary_header_len + blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"Multi-stream QUIC frame ({primary_header_len}B header + {blob_len}B blob) "
            f"exceeds max_payload_bytes={max_payload_bytes}"
        )

    prefix = _PREFIX_STRUCT.pack(MAGIC, PROTOCOL_VERSION, primary_header_len)
    zero_blob_len_bytes = _BLOB_LEN_STRUCT.pack(0)
    hasher = hashlib.sha256()
    hasher.update(prefix)
    hasher.update(primary_header_bytes)
    hasher.update(zero_blob_len_bytes)
    digest = hasher.digest()

    # Send primary bidirectional stream header first so receiver allocates reassembly buffer immediately.
    bidi_writer.write(prefix)
    await _write_paced(protocol, bidi_writer, primary_header_bytes, on_chunk_sent=on_chunk_sent)
    bidi_writer.write(zero_blob_len_bytes)
    bidi_writer.write(digest)
    bidi_writer.write_eof()
    protocol.transmit()
    await asyncio.sleep(0)

    # Partition blob evenly into num_chunks contiguous slices and distribute round-robin across M streams.
    base_sz, rem = divmod(blob_len, num_chunks)
    chunks: list[tuple[int, int, int]] = []
    cur_off = 0
    for c_idx in range(num_chunks):
        c_len = base_sz + (1 if c_idx < rem else 0)
        chunks.append((c_idx, cur_off, c_len))
        cur_off += c_len

    stream_buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(num_streams)]
    for c_idx, off, c_len in chunks:
        stream_buckets[c_idx % num_streams].append((c_idx, off, c_len))

    opened_stream_ids: list[int] = []

    async def _send_uni_bucket(bucket: list[tuple[int, int, int]]) -> int:
        _, uni_writer = await protocol.create_stream(is_unidirectional=True)
        uni_sid = uni_writer.get_extra_info("stream_id")
        if isinstance(uni_sid, int):
            opened_stream_ids.append(uni_sid)
        sent_here = 0
        try:
            for c_idx, off, c_len in bucket:
                ck_hdr = _HGCK_HEADER_STRUCT.pack(HGCK_MAGIC, transfer_id, c_idx, off, c_len)
                uni_writer.write(ck_hdr)
                sent_here += len(ck_hdr)
                if c_len > 0:
                    await _write_paced(
                        protocol,
                        uni_writer,
                        blob_view[off : off + c_len],
                        on_chunk_sent=on_chunk_sent,
                    )
                    sent_here += c_len
            uni_writer.write_eof()
            protocol.transmit()
            return sent_here
        except BaseException:
            try:
                uni_writer.transport.abort()
            except Exception:
                pass
            raise

    bucket_wire_sizes = await asyncio.gather(*(_send_uni_bucket(b) for b in stream_buckets))

    if wait_acked:
        all_sids = ([bidi_sid] if isinstance(bidi_sid, int) else []) + opened_stream_ids
        await _wait_streams_acked(protocol, all_sids, timeout=ack_timeout)

    primary_wire_bytes = _PREFIX_STRUCT.size + primary_header_len + _BLOB_LEN_STRUCT.size + _DIGEST_SIZE
    return primary_wire_bytes + sum(bucket_wire_sizes)


async def _recv_quic_frame(
    reader: asyncio.StreamReader,
    protocol: Any,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    timeout: float = 120.0,
    allow_clean_eof: bool = False,
) -> tuple[dict[str, Any], bytearray, int, int]:
    """Read and verify an ``HGFD`` frame (single-stream or ``stream_mux``) from a QUIC bidi stream."""
    if max_payload_bytes <= 0:
        raise ValueError("max_payload_bytes must be positive")

    prefix_bytes = await _read_exact_stream(reader, _PREFIX_STRUCT.size, allow_clean_eof=allow_clean_eof)
    magic, proto_ver, header_len = _PREFIX_STRUCT.unpack(prefix_bytes)

    if magic != MAGIC:
        raise TransportError(f"Invalid QUIC frame magic: expected {MAGIC!r}, got {bytes(magic)!r}")
    if proto_ver != PROTOCOL_VERSION:
        raise TransportError(
            f"Unsupported QUIC frame protocol version: expected {PROTOCOL_VERSION}, got {proto_ver}"
        )
    if header_len == 0:
        raise TransportError("Empty QUIC frame header")
    if header_len > max_payload_bytes:
        raise PayloadTooLargeError(
            f"QUIC frame header_len={header_len} exceeds max_payload_bytes={max_payload_bytes}"
        )

    header_bytes = await _read_exact_stream(reader, header_len)
    blob_len_bytes = await _read_exact_stream(reader, _BLOB_LEN_STRUCT.size)
    (inline_blob_len,) = _BLOB_LEN_STRUCT.unpack(blob_len_bytes)

    if inline_blob_len > max_payload_bytes or (header_len + inline_blob_len) > max_payload_bytes:
        raise PayloadTooLargeError(
            f"QUIC frame payload ({header_len}B header + {inline_blob_len}B blob) "
            f"exceeds max_payload_bytes={max_payload_bytes}"
        )

    inline_buf = bytearray(inline_blob_len)
    if inline_blob_len > 0:
        await _read_into_view(reader, memoryview(inline_buf))

    digest_bytes = await _read_exact_stream(reader, _DIGEST_SIZE)

    hasher = hashlib.sha256()
    hasher.update(prefix_bytes)
    hasher.update(header_bytes)
    hasher.update(blob_len_bytes)
    if inline_blob_len:
        hasher.update(inline_buf)
    if not hmac.compare_digest(hasher.digest(), digest_bytes):
        raise TransportError("QUIC frame SHA-256 integrity check failed")

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TransportError(f"Corrupted QUIC JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise TransportError(f"QUIC frame header JSON must decode to a dict, got {type(header).__name__}")

    primary_wire_bytes = (
        _PREFIX_STRUCT.size + header_len + _BLOB_LEN_STRUCT.size + inline_blob_len + _DIGEST_SIZE
    )

    mux = header.get("stream_mux")
    if mux is not None:
        if inline_blob_len != 0:
            raise TransportError(f"stream_mux frame must carry inline blob_len=0, got {inline_blob_len}")
        if not isinstance(mux, dict):
            raise TransportError("stream_mux metadata must be a dict")
        tid = mux.get("transfer_id")
        num_chunks = mux.get("num_chunks")
        mux_blob_len = mux.get("blob_len")
        blob_sha256 = mux.get("blob_sha256")
        if type(tid) is not int or tid < 0:
            raise TransportError(f"Invalid stream_mux transfer_id: {tid!r}")
        if type(num_chunks) is not int or num_chunks < 1 or num_chunks > _MAX_MUX_CHUNKS:
            raise TransportError(f"Invalid stream_mux num_chunks: {num_chunks!r}")
        if type(mux_blob_len) is not int or mux_blob_len < 0:
            raise TransportError(f"Invalid stream_mux blob_len: {mux_blob_len!r}")
        if not isinstance(blob_sha256, str) or len(blob_sha256) != 64:
            raise TransportError("Invalid stream_mux blob_sha256")

        # Pre-allocation DoS guards for BOTH wire blob_len AND declared raw_blob_len!
        if mux_blob_len > max_payload_bytes or (header_len + mux_blob_len) > max_payload_bytes:
            raise PayloadTooLargeError(
                f"QUIC stream_mux blob_len={mux_blob_len} (+ {header_len}B header) "
                f"exceeds max_payload_bytes={max_payload_bytes}"
            )
        comp_codec = header.get("blob_compression")
        if comp_codec not in (None, "none"):
            raw_len = header.get("raw_blob_len")
            if type(raw_len) is not int or raw_len < 0:
                raise TransportError(f"Compressed stream_mux frame requires non-negative int raw_blob_len, got {raw_len!r}")
            if raw_len > max_payload_bytes or (header_len + raw_len) > max_payload_bytes:
                raise PayloadTooLargeError(
                    f"Compressed QUIC stream_mux raw_blob_len={raw_len} (+ {header_len}B header) "
                    f"exceeds max_payload_bytes={max_payload_bytes}"
                )

        blob_buf, chunk_wire_bytes = await protocol.await_transfer(
            transfer_id=tid,
            blob_len=mux_blob_len,
            num_chunks=num_chunks,
            blob_sha256=blob_sha256.lower(),
            timeout=timeout,
        )
        total_wire_bytes = primary_wire_bytes + chunk_wire_bytes
    else:
        blob_buf = inline_buf
        total_wire_bytes = primary_wire_bytes

    blob_buf, bytes_saved = _decompress_received_frame_blob(
        header,
        header_len,
        blob_buf,
        max_payload_bytes=max_payload_bytes,
    )
    return header, blob_buf, total_wire_bytes, bytes_saved


# ==============================================================================
# Shared Base Protocol (Chunk Reassembly + TLS Error Classification)
# ==============================================================================


def _build_protocol_classes() -> tuple[type, type]:
    from aioquic.asyncio.protocol import QuicConnectionProtocol
    from aioquic.quic import events
    from aioquic.quic.connection import stream_is_unidirectional

    class _BaseFederatedQuicProtocol(QuicConnectionProtocol):
        def __init__(
            self,
            quic: Any,
            *,
            stream_handler: Any = None,
            max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        ) -> None:
            super().__init__(quic, stream_handler=self._on_incoming_stream)
            self._max_payload_bytes = int(max_payload_bytes)
            self._transfer_counter: int = 0
            self._inbound_transfers: dict[int, _InboundTransfer] = {}
            self._early_bytes_total: int = 0
            self._active_tasks: set[asyncio.Task[Any]] = set()
            self._termination_error_code: int | None = None
            self._termination_reason: str = ""

        def next_transfer_id(self) -> int:
            self._transfer_counter += 1
            return self._transfer_counter

        @property
        def remote_addr_str(self) -> str:
            return _format_peer_addr(self._quic.get_peer_address())

        def _spawn_task(self, coro: Any) -> asyncio.Task[Any]:
            task = self._loop.create_task(coro)
            self._active_tasks.add(task)
            task.add_done_callback(self._active_tasks.discard)
            return task

        def _sweep_stale_early_transfers(self) -> None:
            now = time.monotonic()
            for tid, tr in list(self._inbound_transfers.items()):
                if not tr.attached and (now - tr.created_at) >= _EARLY_TRANSFER_TTL_SECONDS:
                    self._inbound_transfers.pop(tid, None)
                    self._early_bytes_total = max(0, self._early_bytes_total - tr.early_bytes)
                    tr.early_chunks.clear()

        def quic_event_received(self, event: Any) -> None:
            if isinstance(event, events.ConnectionTerminated):
                self._termination_error_code = int(event.error_code)
                self._termination_reason = str(event.reason_phrase or "")
                conn_exc = ConnectionClosedError(
                    f"QUIC connection terminated (code={self._termination_error_code}, "
                    f"reason={self._termination_reason!r})"
                )
                for tr in list(self._inbound_transfers.values()):
                    tr.fail(conn_exc)
                self._inbound_transfers.clear()
                self._early_bytes_total = 0
            super().quic_event_received(event)

        def _on_incoming_stream(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            stream_id = writer.get_extra_info("stream_id")
            if isinstance(stream_id, int) and stream_is_unidirectional(stream_id):
                self._spawn_task(self._consume_hgck_uni_stream(reader, writer))
            else:
                self._on_incoming_bidi_stream(reader, writer)

        def _on_incoming_bidi_stream(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            # Clients do not expect server-initiated bidirectional RPC streams.
            try:
                writer.transport.abort()
            except Exception:
                pass

        async def _consume_hgck_uni_stream(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            try:
                while True:
                    try:
                        hdr_bytes = await _read_exact_stream(
                            reader,
                            _HGCK_HEADER_STRUCT.size,
                            allow_clean_eof=True,
                        )
                    except ConnectionClosedError:
                        return
                    magic, tid, chunk_idx, offset, length = _HGCK_HEADER_STRUCT.unpack(hdr_bytes)
                    if magic != HGCK_MAGIC:
                        raise TransportError(f"Invalid HGCK magic on QUIC uni stream: {bytes(magic)!r}")
                    if length > self._max_payload_bytes or (offset + length) > self._max_payload_bytes:
                        tr_existing = self._inbound_transfers.get(tid)
                        err = PayloadTooLargeError(
                            f"HGCK chunk [{offset}:{offset + length}] exceeds max_payload_bytes={self._max_payload_bytes}"
                        )
                        if tr_existing is not None:
                            tr_existing.fail(err)
                        raise err

                    self._sweep_stale_early_transfers()
                    tr = self._inbound_transfers.get(tid)
                    if tr is not None and tr.attached and tr.buf is not None:
                        if (
                            chunk_idx < 0
                            or chunk_idx >= tr.num_chunks
                            or chunk_idx in tr.received_chunks
                            or offset + length > tr.blob_len
                        ):
                            tr.fail(
                                TransportError(
                                    f"Invalid/out-of-bounds HGCK chunk idx={chunk_idx} "
                                    f"range=[{offset}:{offset + length}] for transfer {tid} (blob_len={tr.blob_len})"
                                )
                            )
                            return
                        # Zero-copy read directly into pre-allocated reassembly bytearray!
                        if length > 0:
                            await _read_into_view(reader, memoryview(tr.buf)[offset : offset + length])
                        tr.chunk_wire_bytes += _HGCK_HEADER_STRUCT.size + length
                        tr.received_chunks.add(chunk_idx)
                        tr.bytes_written += length
                        if len(tr.received_chunks) == tr.num_chunks:
                            if tr.bytes_written != tr.blob_len:
                                tr.fail(
                                    TransportError(
                                        f"HGCK transfer {tid} bytes_written={tr.bytes_written} != blob_len={tr.blob_len}"
                                    )
                                )
                            else:
                                actual_sha = hashlib.sha256(tr.buf).hexdigest()
                                if not hmac.compare_digest(
                                    actual_sha.encode("ascii"), tr.blob_sha256.encode("ascii")
                                ):
                                    tr.fail(
                                        TransportError(
                                            f"HGCK transfer {tid} SHA-256 mismatch: "
                                            f"expected {tr.blob_sha256}, got {actual_sha}"
                                        )
                                    )
                                else:
                                    tr.done_event.set()
                    else:
                        cap = min(self._max_payload_bytes, _MAX_EARLY_CHUNK_BYTES_PER_CONN)
                        if self._early_bytes_total + length > cap:
                            raise PayloadTooLargeError(
                                f"Early HGCK chunk buffer exceeded connection cap ({cap} bytes)"
                            )
                        chunk_buf = bytearray(length)
                        if length > 0:
                            await _read_into_view(reader, memoryview(chunk_buf))
                        # Re-check in case primary header attached while we awaited chunk bytes!
                        tr = self._inbound_transfers.get(tid)
                        if tr is not None and tr.attached and tr.buf is not None:
                            tr.chunk_wire_bytes += _HGCK_HEADER_STRUCT.size + length
                            _install_chunk_into_attached(tr, chunk_idx, offset, chunk_buf)
                        else:
                            if tr is None:
                                tr = _InboundTransfer(transfer_id=tid, created_at=time.monotonic())
                                self._inbound_transfers[tid] = tr
                            tr.early_chunks.append((chunk_idx, offset, bytes(chunk_buf)))
                            tr.early_bytes += length
                            tr.chunk_wire_bytes += _HGCK_HEADER_STRUCT.size + length
                            self._early_bytes_total += length
            except (TransportError, ConnectionError, OSError, asyncio.CancelledError):
                try:
                    writer.transport.abort()
                except Exception:
                    pass

        async def await_transfer(
            self,
            *,
            transfer_id: int,
            blob_len: int,
            num_chunks: int,
            blob_sha256: str,
            timeout: float,
        ) -> tuple[bytearray, int]:
            self._sweep_stale_early_transfers()
            tr = self._inbound_transfers.get(transfer_id)
            if tr is None:
                tr = _InboundTransfer(transfer_id=transfer_id, created_at=time.monotonic())
                self._inbound_transfers[transfer_id] = tr
            if tr.attached:
                raise TransportError(f"Duplicate stream_mux transfer_id {transfer_id}")

            tr.attached = True
            tr.blob_len = int(blob_len)
            tr.num_chunks = int(num_chunks)
            tr.blob_sha256 = str(blob_sha256)
            tr.buf = bytearray(blob_len)

            early = tr.early_chunks
            tr.early_chunks = []
            if tr.early_bytes > 0:
                self._early_bytes_total = max(0, self._early_bytes_total - tr.early_bytes)
                tr.early_bytes = 0
            for c_idx, off, data in early:
                _install_chunk_into_attached(tr, c_idx, off, data)

            try:
                await asyncio.wait_for(tr.done_event.wait(), timeout=max(0.1, float(timeout)))
            except asyncio.TimeoutError as exc:
                raise TransportError(
                    f"Timed out after {timeout:.1f}s waiting for QUIC stream_mux transfer {transfer_id} "
                    f"({len(tr.received_chunks)}/{num_chunks} chunks received)"
                ) from exc
            finally:
                self._inbound_transfers.pop(transfer_id, None)

            if tr.error is not None:
                raise tr.error
            assert tr.buf is not None
            return tr.buf, tr.chunk_wire_bytes

        async def cancel_tasks(self) -> None:
            tasks = list(self._active_tasks)
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._active_tasks.clear()

    class _ServerQuicProtocol(_BaseFederatedQuicProtocol):
        def __init__(
            self,
            quic: Any,
            *,
            stream_handler: Any = None,
            coordinator: Any = None,
            quic_streams: int = 4,
            max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        ) -> None:
            super().__init__(
                quic,
                stream_handler=stream_handler,
                max_payload_bytes=max_payload_bytes,
            )
            self._coordinator = coordinator
            self._quic_streams = int(quic_streams)

        def _on_incoming_bidi_stream(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            self._spawn_task(self._handle_rpc_stream(reader, writer))

        async def _handle_rpc_stream(
            self,
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter,
        ) -> None:
            coord = self._coordinator
            assert coord is not None
            try:
                header, blob_buf, bytes_in, bytes_saved_in = await _recv_quic_frame(
                    reader,
                    self,
                    max_payload_bytes=coord._max_payload_bytes,
                    timeout=coord._sync_timeout,
                    allow_clean_eof=True,
                )
            except ConnectionClosedError:
                return
            except TransportError as exc:
                try:
                    await _send_quic_frame(
                        self,
                        writer,
                        {"status": "error", "error": str(exc)},
                        quic_streams=1,
                        max_payload_bytes=coord._max_payload_bytes,
                    )
                except Exception:
                    pass
                return
            except asyncio.CancelledError:
                return

            responder = _QuicRpcResponder(
                protocol=self,
                writer=writer,
                loop=self._loop,
                remote_addr=self.remote_addr_str,
                quic_streams=self._quic_streams,
                ack_timeout=max(30.0, float(coord._sync_timeout)),
            )
            executor = coord._executor
            try:
                await self._loop.run_in_executor(
                    executor,
                    lambda: coord._dispatch_rpc(
                        responder,
                        header,
                        blob_buf,
                        bytes_in,
                        bytes_saved_in=bytes_saved_in,
                    ),
                )
            except asyncio.CancelledError:
                return
            except Exception:
                return

    return _BaseFederatedQuicProtocol, _ServerQuicProtocol


# ==============================================================================
# Server-Side RpcResponder & QuicCoordinatorServer
# ==============================================================================


class _QuicRpcResponder:
    """``RpcResponder`` implementation scheduling QUIC stream replies onto the QUIC event loop."""

    __slots__ = ("_protocol", "_writer", "_loop", "_remote_addr", "_quic_streams", "_ack_timeout")

    def __init__(
        self,
        *,
        protocol: Any,
        writer: asyncio.StreamWriter,
        loop: asyncio.AbstractEventLoop,
        remote_addr: str,
        quic_streams: int = 4,
        ack_timeout: float = 60.0,
    ) -> None:
        self._protocol = protocol
        self._writer = writer
        self._loop = loop
        self._remote_addr = str(remote_addr)
        self._quic_streams = int(quic_streams)
        self._ack_timeout = float(ack_timeout)

    @property
    def remote_addr(self) -> str:
        return self._remote_addr

    @property
    def transport_proto(self) -> str:
        return "quic"

    def send_frame(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        on_chunk_sent: Callable[[int], None] | None = None,
    ) -> int:
        if self._loop.is_closed():
            raise ConnectionClosedError("QUIC server event loop is closed")
        coro = _send_quic_frame(
            self._protocol,
            self._writer,
            header,
            blob,
            quic_streams=self._quic_streams,
            max_payload_bytes=max_payload_bytes,
            on_chunk_sent=on_chunk_sent,
            wait_acked=(len(blob) >= 64 * 1024),
            ack_timeout=self._ack_timeout,
        )
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return int(fut.result(timeout=self._ack_timeout + 10.0))


class QuicCoordinatorServer:
    """Dedicated asyncio-thread QUIC server hosting ``aioquic.asyncio.serve``."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        coordinator: Any,
        cert_path: str,
        key_path: str,
        quic_streams: int = 4,
        worker_lease_seconds: float = 45.0,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        max_connections: int = 256,
    ) -> None:
        if not is_quic_available():
            raise ImportError(
                "QUIC transport requires optional dependency 'aioquic' (install with: pip install 'hypergan[quic]')"
            )
        self._host = str(host)
        self._port = int(port)
        self._coordinator = coordinator
        self._cert_path = str(cert_path)
        self._key_path = str(key_path)
        self._quic_streams = int(quic_streams)
        self._worker_lease_seconds = float(worker_lease_seconds)
        self._max_payload_bytes = int(max_payload_bytes)
        self._max_connections = int(max_connections)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._quic_server: Any = None
        self._bound_address: tuple[str, int] | None = None
        self._stopped: bool = False

    @property
    def bound_address(self) -> tuple[str, int]:
        if self._bound_address is None:
            raise RuntimeError("QuicCoordinatorServer has not been started")
        return self._bound_address

    @property
    def active_connections(self) -> int:
        srv = self._quic_server
        if srv is None:
            return 0
        protos = getattr(srv, "_protocols", None)
        if not isinstance(protos, dict):
            return 0
        return len({id(p) for p in protos.values()})

    def start(self) -> QuicCoordinatorServer:
        from aioquic.asyncio import serve

        _, server_proto_cls = _build_protocol_classes()
        config = _make_quic_configuration(
            is_client=False,
            idle_timeout=max(60.0, self._worker_lease_seconds * 2.0),
        )
        config.load_cert_chain(self._cert_path, self._key_path)

        ready_evt = threading.Event()
        startup_err: list[BaseException] = []

        def _create_proto(quic: Any, stream_handler: Any = None) -> Any:
            return server_proto_cls(
                quic,
                stream_handler=stream_handler,
                coordinator=self._coordinator,
                quic_streams=self._quic_streams,
                max_payload_bytes=self._max_payload_bytes,
            )

        def _loop_runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                quic_srv = loop.run_until_complete(
                    serve(
                        self._host,
                        self._port,
                        configuration=config,
                        create_protocol=_create_proto,
                    )
                )
                self._quic_server = quic_srv
                transport = getattr(quic_srv, "_transport", None)
                sock = transport.get_extra_info("socket") if transport is not None else None
                _configure_udp_socket(sock)
                if sock is not None:
                    sname = sock.getsockname()
                    self._bound_address = (str(sname[0]), int(sname[1]))
                else:
                    self._bound_address = (self._host, self._port)
                ready_evt.set()
                loop.run_forever()
            except BaseException as exc:
                startup_err.append(exc)
                ready_evt.set()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
                try:
                    loop.close()
                except Exception:
                    pass

        thread = threading.Thread(
            target=_loop_runner,
            name=f"hypergan-fed-quic-srv-{self._port}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        ready_evt.wait(timeout=15.0)
        if startup_err:
            thread.join(timeout=2.0)
            raise startup_err[0]
        if self._bound_address is None:
            self.stop()
            raise TransportError(f"Timed out starting QUIC listener on {self._host}:{self._port}")
        return self

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        loop = self._loop
        thread = self._thread
        quic_srv = self._quic_server
        self._quic_server = None

        async def _shutdown() -> None:
            if quic_srv is not None:
                protos = list({id(p): p for p in getattr(quic_srv, "_protocols", {}).values()}.values())
                for proto in protos:
                    cancel_fn = getattr(proto, "cancel_tasks", None)
                    if callable(cancel_fn):
                        try:
                            await cancel_fn()
                        except Exception:
                            pass
                try:
                    quic_srv.close()
                except Exception:
                    pass
                await asyncio.sleep(0.01)

        if loop is not None and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(_shutdown(), loop)
                fut.result(timeout=2.0)
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)


# ==============================================================================
# Client-Side Persistent QUIC Transport
# ==============================================================================


class QuicClientTransport:
    """Thread-safe persistent single-connection QUIC client with concurrent multi-stream RPCs."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        tls_pin: str | None = None,
        quic_streams: int = 4,
        connect_timeout: float = 5.0,
        idle_timeout: float = 120.0,
    ) -> None:
        if not is_quic_available():
            raise ImportError(
                "QUIC client transport requires optional dependency 'aioquic' "
                "(install with: pip install 'hypergan[quic]')"
            )
        self._host = str(host)
        self._port = int(port)
        self._tls_pin = str(tls_pin).lower() if tls_pin is not None else None
        self._quic_streams = int(quic_streams)
        self._connect_timeout = min(5.0, max(0.05, float(connect_timeout)))
        self._idle_timeout = max(60.0, float(idle_timeout))

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._connect_lock: asyncio.Lock | None = None
        self._proto: Any = None
        self._transport: Any = None
        self._keepalive_task: asyncio.Task[Any] | None = None
        self._ever_connected: bool = False
        self._closed: bool = False
        self._state_lock = threading.Lock()
        self._base_proto_cls, _ = _build_protocol_classes()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._state_lock:
            if self._closed:
                raise TransportError("QuicClientTransport is closed")
            if self._loop is not None and not self._loop.is_closed():
                return self._loop

            ready = threading.Event()

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                self._connect_lock = asyncio.Lock()
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(loop)
                        for t in pending:
                            t.cancel()
                        if pending:
                            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    except Exception:
                        pass
                    try:
                        loop.close()
                    except Exception:
                        pass

            thread = threading.Thread(
                target=_runner,
                name=f"hypergan-fed-quic-cli-{self._port}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            ready.wait(timeout=5.0)
            assert self._loop is not None
            return self._loop

    def _verify_peer_pin(self, proto: Any) -> None:
        if self._tls_pin is None:
            return
        from cryptography.hazmat.primitives.serialization import Encoding

        tls_ctx = getattr(proto._quic, "tls", None)
        certs = getattr(tls_ctx, "peer_certificates", None) if tls_ctx is not None else None
        if not certs:
            raise AuthenticationError(
                f"QUIC TLS peer quic://{self._host}:{self._port} did not present a certificate for pin verification"
            )
        leaf_der = certs[0].public_bytes(Encoding.DER)
        actual_pin = "sha256:" + hashlib.sha256(leaf_der).hexdigest()
        if not hmac.compare_digest(actual_pin.encode("ascii"), self._tls_pin.encode("ascii")):
            raise AuthenticationError(
                f"QUIC TLS certificate pin mismatch for quic://{self._host}:{self._port}: "
                f"expected {self._tls_pin}, got {actual_pin}"
            )

    async def _close_active_connection(self) -> None:
        ka = self._keepalive_task
        self._keepalive_task = None
        if ka is not None and not ka.done():
            ka.cancel()
            try:
                await ka
            except (asyncio.CancelledError, Exception):
                pass
        proto = self._proto
        transport = self._transport
        self._proto = None
        self._transport = None
        if proto is not None:
            try:
                await proto.cancel_tasks()
            except Exception:
                pass
            try:
                proto.close()
            except Exception:
                pass
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass

    async def _keepalive_loop(self, proto: Any) -> None:
        interval = min(20.0, max(5.0, self._idle_timeout / 3.0))
        while not self._closed and self._proto is proto and not proto._quic.is_closing():
            await asyncio.sleep(interval)
            if self._closed or self._proto is not proto or proto._quic.is_closing():
                return
            try:
                await asyncio.wait_for(proto.ping(), timeout=10.0)
            except (asyncio.CancelledError, Exception):
                if self._proto is proto:
                    await self._close_active_connection()
                return

    async def _ensure_connected(self, *, max_payload_bytes: int) -> Any:
        assert self._connect_lock is not None
        async with self._connect_lock:
            if self._closed:
                raise TransportError("QuicClientTransport is closed")
            if self._proto is not None and not self._proto._quic.is_closing():
                return self._proto

            await self._close_active_connection()

            from aioquic.quic.connection import QuicConnection

            loop = asyncio.get_running_loop()
            verify_mode = ssl.CERT_NONE if self._tls_pin is not None else ssl.CERT_REQUIRED
            config = _make_quic_configuration(
                is_client=True,
                idle_timeout=self._idle_timeout,
                verify_mode=verify_mode,
                server_name=self._host,
            )

            try:
                infos = await loop.getaddrinfo(self._host, self._port, type=socket.SOCK_DGRAM)
            except OSError as exc:
                raise QuicConnectError(
                    f"Failed to resolve QUIC address {self._host}:{self._port}: {exc}"
                ) from exc

            sock: socket.socket | None = None
            target_addr: Any = None
            last_err: OSError | None = None
            for family, _, _, _, addr in infos:
                try:
                    cand = socket.socket(family, socket.SOCK_DGRAM)
                    _configure_udp_socket(cand)
                    cand.bind(("::" if family == socket.AF_INET6 else "0.0.0.0", 0))
                    sock = cand
                    target_addr = addr
                    break
                except OSError as exc:
                    last_err = exc
                    try:
                        cand.close()  # type: ignore[possibly-undefined]
                    except Exception:
                        pass
            if sock is None or target_addr is None:
                raise QuicConnectError(
                    f"Failed to create UDP socket for quic://{self._host}:{self._port}: {last_err}"
                ) from last_err

            quic_conn = QuicConnection(configuration=config)
            try:
                transport, proto = await loop.create_datagram_endpoint(
                    lambda: self._base_proto_cls(
                        quic_conn,
                        max_payload_bytes=max_payload_bytes,
                    ),
                    sock=sock,
                )
            except OSError as exc:
                try:
                    sock.close()
                except OSError:
                    pass
                raise QuicConnectError(
                    f"Failed to bind QUIC datagram endpoint for quic://{self._host}:{self._port}: {exc}"
                ) from exc

            try:
                proto.connect(target_addr, transmit=True)
                await asyncio.wait_for(proto.wait_connected(), timeout=self._connect_timeout)
                self._verify_peer_pin(proto)
            except AuthenticationError:
                try:
                    proto.close()
                except Exception:
                    pass
                try:
                    transport.close()
                except Exception:
                    pass
                raise
            except (asyncio.TimeoutError, TimeoutError) as exc:
                try:
                    proto.close()
                except Exception:
                    pass
                try:
                    transport.close()
                except Exception:
                    pass
                raise QuicConnectError(
                    f"Timed out connecting via QUIC to quic://{self._host}:{self._port} "
                    f"after {self._connect_timeout:.2f}s"
                ) from exc
            except BaseException as exc:
                err_code = getattr(proto, "_termination_error_code", None)
                err_reason = getattr(proto, "_termination_reason", "")
                try:
                    proto.close()
                except Exception:
                    pass
                try:
                    transport.close()
                except Exception:
                    pass
                # RFC 9000 section 20.1: 0x0100..0x01ff are CRYPTO_ERROR TLS alerts (e.g. bad cert).
                if isinstance(err_code, int) and 0x100 <= err_code < 0x200:
                    raise AuthenticationError(
                        f"QUIC TLS certificate verification failed for quic://{self._host}:{self._port}: "
                        f"{err_reason or f'TLS alert 0x{err_code:x}'}"
                    ) from exc
                raise QuicConnectError(
                    f"QUIC handshake failed for quic://{self._host}:{self._port}: "
                    f"{err_reason or exc}"
                ) from exc

            self._proto = proto
            self._transport = transport
            self._ever_connected = True
            self._keepalive_task = loop.create_task(self._keepalive_loop(proto))
            return proto

    async def _rpc_once_async(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview,
        *,
        timeout: float,
        max_payload_bytes: int,
        wire_compression: str,
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        proto = await self._ensure_connected(max_payload_bytes=max_payload_bytes)
        proto._max_payload_bytes = int(max_payload_bytes)
        try:
            reader, writer = await proto.create_stream(is_unidirectional=False)
        except ConnectionError as exc:
            await self._close_active_connection()
            raise ConnectionClosedError(f"QUIC connection closed before opening stream: {exc}") from exc

        try:
            bytes_sent = await asyncio.wait_for(
                _send_quic_frame(
                    proto,
                    writer,
                    header,
                    blob,
                    quic_streams=self._quic_streams,
                    max_payload_bytes=max_payload_bytes,
                    wire_compression=wire_compression,
                ),
                timeout=timeout,
            )
            resp_header, resp_blob, bytes_received, _ = await asyncio.wait_for(
                _recv_quic_frame(
                    reader,
                    proto,
                    max_payload_bytes=max_payload_bytes,
                    timeout=timeout,
                    allow_clean_eof=False,
                ),
                timeout=timeout,
            )
            return resp_header, resp_blob, bytes_sent, bytes_received
        except asyncio.TimeoutError as exc:
            try:
                writer.transport.abort()
            except Exception:
                pass
            raise TransportError(f"QUIC RPC timed out after {timeout:.1f}s") from exc
        except (ConnectionClosedError, ConnectionError) as exc:
            await self._close_active_connection()
            raise ConnectionClosedError(str(exc)) from exc

    async def _rpc_async(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview,
        *,
        timeout: float,
        max_payload_bytes: int,
        wire_compression: str,
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        was_connected = self._proto is not None and not self._proto._quic.is_closing()
        try:
            return await self._rpc_once_async(
                header,
                blob,
                timeout=timeout,
                max_payload_bytes=max_payload_bytes,
                wire_compression=wire_compression,
            )
        except ConnectionClosedError:
            if not was_connected:
                raise
            # Single transparent reconnect + retry when an idle persistent QUIC connection dropped.
            return await self._rpc_once_async(
                header,
                blob,
                timeout=timeout,
                max_payload_bytes=max_payload_bytes,
                wire_compression=wire_compression,
            )

    def rpc(
        self,
        header: dict[str, Any],
        blob: bytes | bytearray | memoryview = b"",
        *,
        timeout: float = 120.0,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        wire_compression: str = "none",
    ) -> tuple[dict[str, Any], bytearray, int, int]:
        """Execute a thread-safe RPC on a fresh QUIC stream over the persistent connection."""
        loop = self._ensure_loop()
        coro = self._rpc_async(
            header,
            blob,
            timeout=float(timeout),
            max_payload_bytes=int(max_payload_bytes),
            wire_compression=str(wire_compression),
        )
        fut: ConcurrentFuture[tuple[dict[str, Any], bytearray, int, int]] = asyncio.run_coroutine_threadsafe(
            coro, loop
        )
        return fut.result(timeout=float(timeout) + self._connect_timeout + 5.0)

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is not None and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._close_active_connection(), loop)
                fut.result(timeout=2.0)
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)


__all__ = [
    "HGCK_MAGIC",
    "QUIC_ALPN",
    "QUIC_MULTISTREAM_THRESHOLD_BYTES",
    "QuicClientTransport",
    "QuicConnectError",
    "QuicCoordinatorServer",
    "is_quic_available",
]
