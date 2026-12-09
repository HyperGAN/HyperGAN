#!/usr/bin/env python3
"""Crash-proof Google Colab GPU Federated Worker Bridge for HyperGAN.

Bridges 1..3 Google Colab GPU VMs into a local HyperGAN Federated Master over a
multiplexed OpenSSH ControlMaster reverse TCP tunnel (`-R`) riding `colab ssh
--proxy-mode`, with automatic reconnect supervision and battle-tested Colab
operational safety guarantees:

1. Isolated per-worker `--config <worker>.colab.json` files + staggered VM boots
   (`--stagger-seconds 20`) prevent session-store lock contention and Colab 503 bursts.
2. Two-layer teardown: local `try/finally` + `SIGINT`/`SIGTERM`/`atexit` + durable
   session tracking under `runs/colab/sessions/` (100% compatible with
   `scripts/colab_bench.py status` and `cleanup`) stops every VM on finish, error,
   or Ctrl-C; VM-side detached `/content/watchdog.py` calls
   `POST http://$TBE_RUNTIME_ADDR/unassign` on wall-clock cap, stall, or controller loss.
3. OS-level process-group hard timeouts (`SIGTERM -> SIGKILL`) wrap every `colab`,
   `ssh`, and `scp` subprocess so wedged websocket threads never leak idle GPU CUs.
4. Hard `--max-workers` cap of 3 (refuses `> 3` unless `--allow-over-cap` is passed).
5. Single multiplexed OpenSSH ControlMaster + `-R 127.0.0.1:<port>:<master>` tunnel per
   VM eliminates HTTP 429 concurrent-SSH collisions while a background supervisor
   automatically reconnects (using `--force` to evict stale remote `sshd` listeners) if
   Colab drops the ~45-55 min WebSocket — detached `hypergan join` stays alive and
   resumes seamlessly via `--reconnect-max`.
6. Secret-safe bearer token delivery: tokens come only from `--token-file` or
   `HYPERGAN_FED_TOKEN`, are streamed over SSH stdin into a `chmod 600` file created
   under `umask 077`, loaded into `HYPERGAN_FED_TOKEN` and unlinked immediately before
   `hypergan join`, and NEVER appear in argv, scripts, summaries, or logs.
7. Graceful Ctrl-C preemption flush: sends `SIGTERM` to remote `hypergan join` so
   partial rounds flush to Master before pulling `worker_receipt.json` & `worker.log`
   back into `<runs-dir>/<run_name>/` and releasing the Colab VM.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
import types
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Empirically measured Colab CU/hr rates & VRAM for cost planning & summary logging.
COLAB_GPU_SPECS: dict[str, dict[str, Any]] = {
    "cpu": {"cuda_model": None, "vram_gb": 0.0, "cu_per_hr": 0.07, "colab_flag": None},
    "T4": {"cuda_model": "Tesla T4", "vram_gb": 15.6, "cu_per_hr": 1.15, "colab_flag": "T4"},
    "L4": {"cuda_model": "NVIDIA L4", "vram_gb": 23.7, "cu_per_hr": 1.94, "colab_flag": "L4"},
    "G4": {"cuda_model": "NVIDIA G4", "vram_gb": 24.0, "cu_per_hr": 3.00, "colab_flag": "G4"},
    "A100": {"cuda_model": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "cu_per_hr": 6.80, "colab_flag": "A100"},
    "H100": {"cuda_model": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0, "cu_per_hr": 12.00, "colab_flag": "H100"},
}

HARD_MAX_WORKERS = 3
DEFAULT_WORKERS = 2
DEFAULT_STAGGER_SECONDS = 20.0
DEFAULT_FALLBACK_GPUS = "L4,G4,A100,T4"
DEFAULT_MASTER_HOST = "127.0.0.1"
DEFAULT_MASTER_PORT = 29600
DEFAULT_WHEELS_DIR = "/tmp/hypergan-v19-wheels"
DEFAULT_TOKEN_ENV = "HYPERGAN_FED_TOKEN"
DEFAULT_SSH_HOST = "root@colab-runtime"
DEFAULT_CIFAR10_FAST_MIRROR = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz"
)

DEFAULT_RUNTIME_DEPS: tuple[str, ...] = (
    "foldlitedb>=0.5.2,<0.6",
    "zstandard>=0.23,<1",
    "aioquic>=1.2,<2",
    "safetensors>=0.8,<1",
    "torch-fidelity==0.4.0",
)

REMOTE_WHEELS_DIR = "/content/wheels"
REMOTE_RUNS_ROOT = "/content/runs"
REMOTE_TOKEN_FILE = "/content/.hypergan_fed_token"
REMOTE_HEARTBEAT_FILE = "/content/fed_heartbeat"
REMOTE_DONE_FILE = "/content/fed_job.done"
REMOTE_JOB_LOG = "/content/fed_worker.log"

_TLS_PIN_FULL_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$", re.IGNORECASE)
_TLS_PIN_BARE_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_CTL_PID_RE = re.compile(r"pid=(\d+)")
_POSIX_ERE_SPECIAL = frozenset(r".^$*+?()[]{}\|")

_DISCONNECT_MARKERS: tuple[str, ...] = (
    "connection was lost",
    "websocket",
    "broken pipe",
    "closed by remote host",
    "connection reset",
    "already-active ssh session",
    "too many requests",
    "http 429",
    "unexpected eof",
    "kex_exchange_identification",
    "control socket",
    "mux_client_request_session",
    "remote port forwarding failed",
)

_SHUTDOWN_EVENT = threading.Event()
_SHUTDOWN_REQUESTED = False
_SHUTDOWN_SIGNAL: int | None = None


def _shutdown_requested() -> bool:
    """Return True if shutdown was requested either via lock-free signal flag or `_SHUTDOWN_EVENT`."""
    return _SHUTDOWN_REQUESTED or _SHUTDOWN_EVENT.is_set()


def _request_shutdown(signum: int | None = None) -> None:
    """Record shutdown from normal (non-signal-handler) execution and wake all sleeping threads."""
    global _SHUTDOWN_REQUESTED, _SHUTDOWN_SIGNAL
    if signum is not None and _SHUTDOWN_SIGNAL is None:
        _SHUTDOWN_SIGNAL = signum
    _SHUTDOWN_REQUESTED = True
    _SHUTDOWN_EVENT.set()


def _reset_shutdown_state() -> None:
    global _SHUTDOWN_REQUESTED, _SHUTDOWN_SIGNAL
    _SHUTDOWN_REQUESTED = False
    _SHUTDOWN_SIGNAL = None
    _SHUTDOWN_EVENT.clear()


def _interruptible_sleep(seconds: float) -> bool:
    """Sleep up to `seconds`, waking promptly if shutdown is requested."""
    if _shutdown_requested():
        return True
    if seconds <= 0:
        return False
    if not isinstance(time.sleep, types.BuiltinFunctionType):
        time.sleep(seconds)
        return _shutdown_requested()
    _SHUTDOWN_EVENT.wait(seconds)
    return _shutdown_requested()


# ---------------------------------------------------------------------------
# General helpers, validation & secret redaction
# ---------------------------------------------------------------------------


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def sanitize_name(raw: str, *, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw).strip()).strip("-._")
    if not cleaned:
        raise ValueError(f"Invalid empty/unsafe name: {raw!r}")
    return cleaned[:max_len]


def resolve_colab_bin(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    found = shutil.which("colab")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "colab"
    if local_bin.is_file():
        return str(local_bin)
    return "colab"


def resolve_ssh_key_pair(explicit: str | Path | None = None, *, require_exists: bool = True) -> tuple[Path, Path]:
    """Resolve `(private_key_path, public_key_path)` matching `colab_cli/commands/ssh.py`."""
    if explicit is not None:
        p = Path(os.path.expanduser(str(explicit)))
        if p.suffix == ".pub":
            pub_path = p
            priv_path = p.with_suffix("")
        else:
            priv_path = p
            pub_path = Path(f"{p}.pub")
        if require_exists:
            if not priv_path.is_file():
                raise FileNotFoundError(f"SSH private key not found: {priv_path}")
            if not pub_path.is_file():
                raise FileNotFoundError(f"SSH public key not found: {pub_path}")
        return priv_path, pub_path

    ssh_dir = Path.home() / ".ssh"
    for stem in ("id_ed25519", "id_ecdsa"):
        priv = ssh_dir / stem
        pub = ssh_dir / f"{stem}.pub"
        if priv.is_file() and pub.is_file():
            return priv, pub
    default_priv = ssh_dir / "id_ed25519"
    default_pub = ssh_dir / "id_ed25519.pub"
    if require_exists:
        raise FileNotFoundError(
            "No ed25519/ecdsa SSH key pair found in ~/.ssh/ (generate one with `ssh-keygen -t ed25519` "
            "or pass --ssh-key)."
        )
    return default_priv, default_pub


def normalize_gpu(gpu: str) -> str:
    raw = str(gpu).strip()
    if raw.lower() == "cpu":
        return "cpu"
    upper = raw.upper()
    if upper not in COLAB_GPU_SPECS:
        choices = ", ".join(COLAB_GPU_SPECS.keys())
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose from {choices}")
    return upper


def parse_gpu_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if raw is None:
        return []
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        for item in raw:
            tokens.extend(part.strip() for part in str(item).split(",") if part.strip())
    result: list[str] = []
    for tok in tokens:
        norm = normalize_gpu(tok)
        if norm not in result:
            result.append(norm)
    return result


def build_gpu_candidates(requested_gpu: str, fallback_gpus: str | list[str] | tuple[str, ...] | None) -> list[str]:
    primary = normalize_gpu(requested_gpu)
    candidates = [primary]
    for g in parse_gpu_list(fallback_gpus):
        if g not in candidates:
            candidates.append(g)
    return candidates


def validate_worker_count(
    workers: int,
    *,
    max_workers: int = HARD_MAX_WORKERS,
    allow_over_cap: bool = False,
) -> int:
    """Enforce the hard concurrent Colab GPU VM safety cap (default max 3)."""
    if type(workers) is not int or workers < 1:
        raise ValueError(f"--workers must be a positive integer, got {workers!r}")
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError(f"--max-workers must be a positive integer, got {max_workers!r}")
    if max_workers > HARD_MAX_WORKERS and not allow_over_cap:
        raise ValueError(
            f"--max-workers={max_workers} exceeds hard safety cap of {HARD_MAX_WORKERS} concurrent Colab VMs; "
            "pass --allow-over-cap to override explicitly."
        )
    if workers > max_workers:
        raise ValueError(
            f"--workers={workers} exceeds --max-workers={max_workers} "
            f"(hard cap {HARD_MAX_WORKERS} concurrent Colab VMs)."
        )
    if workers > HARD_MAX_WORKERS and not allow_over_cap:
        raise ValueError(
            f"--workers={workers} exceeds hard safety cap of {HARD_MAX_WORKERS} concurrent Colab VMs; "
            "pass --allow-over-cap to override explicitly."
        )
    return workers


def normalize_tls_pin(pin: str | None) -> str | None:
    """Validate and canonicalize a master TLS DER SHA-256 pin into `sha256:<64hex>`."""
    if pin is None:
        return None
    raw = str(pin).strip()
    if not raw:
        return None
    if _TLS_PIN_BARE_HEX_RE.fullmatch(raw):
        return f"sha256:{raw.lower()}"
    if _TLS_PIN_FULL_RE.fullmatch(raw):
        return raw.lower()
    raise ValueError(
        f"--pin must be formatted as 'sha256:<64 hex characters>' or 64 hex characters, got {pin!r}"
    )


def resolve_master_scheme(scheme: str, tls_pin: str | None) -> str:
    norm = str(scheme or "auto").strip().lower()
    if norm not in ("auto", "tls", "tcp"):
        raise ValueError(f"Unsupported --scheme {scheme!r}; choose auto, tls, or tcp")
    if norm == "auto":
        return "tls" if tls_pin is not None else "tcp"
    if norm == "tcp" and tls_pin is not None:
        raise ValueError("Cannot combine --scheme tcp with --pin; use --scheme tls or --scheme auto")
    return norm


def build_master_uri(remote_port: int, *, scheme: str) -> str:
    if not isinstance(remote_port, int) or isinstance(remote_port, bool) or not (1 <= remote_port <= 65535):
        raise ValueError(f"Invalid port: {remote_port!r}")
    if scheme not in ("tls", "tcp"):
        raise ValueError(f"Unsupported resolved master URI scheme: {scheme!r}")
    return f"{scheme}://127.0.0.1:{remote_port}"


def load_bearer_token(
    *,
    token_file: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str | None, str]:
    """Load federated bearer token from `--token-file` or `HYPERGAN_FED_TOKEN`.

    Returns `(token_or_none, source_label)` without ever printing or logging the secret.
    """
    if token_file is not None:
        p = Path(token_file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Token file not found: {p}")
        val = p.read_text(encoding="utf-8").strip()
        if not val:
            raise ValueError(f"Token file is empty: {p}")
        return val, f"file:{p}"
    env_map = os.environ if env is None else env
    raw_env = env_map.get(DEFAULT_TOKEN_ENV, "")
    val = raw_env.strip()
    if val:
        return val, f"env:{DEFAULT_TOKEN_ENV}"
    return None, "none"


def redact_secrets(text: str, secrets: tuple[str, ...] | list[str] = ()) -> str:
    """Replace any known secret values in `text` with `[REDACTED]`."""
    out = text
    for sec in secrets:
        if sec:
            out = out.replace(sec, "[REDACTED]")
    return out


def estimate_cost(gpu: str, wall_seconds: float, *, actual_cuda_model: str | None = None) -> dict[str, Any]:
    norm = normalize_gpu(gpu)
    spec = COLAB_GPU_SPECS[norm]
    secs = max(0.0, float(wall_seconds))
    gpu_hours = secs / 3600.0
    cu = gpu_hours * float(spec["cu_per_hr"])
    return {
        "gpu": norm,
        "cuda_model": actual_cuda_model or spec["cuda_model"] or "CPU",
        "vram_gb": spec["vram_gb"],
        "wall_seconds": round(secs, 2),
        "gpu_hours": round(gpu_hours, 4),
        "cu_per_hr": spec["cu_per_hr"],
        "estimated_cu": round(cu, 4),
    }


def make_control_socket_path(worker_name: str, *, salt: str = "") -> Path:
    """Return a short `/tmp/hgfed-<12hex>.ctl` path safely under Linux's 108-byte UNIX_PATH_MAX."""
    digest = hashlib.sha256(f"{os.getpid()}:{salt}:{worker_name}".encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"hgfed-{digest}.ctl"


def check_master_reachable(
    host: str,
    port: int,
    *,
    wait_seconds: float = 0.0,
    connect_timeout: float = 2.0,
) -> bool:
    """Verify the local HyperGAN Federated Master TCP port is accepting connections."""
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    while True:
        try:
            with socket.create_connection((host, int(port)), timeout=connect_timeout):
                return True
        except OSError:
            if _shutdown_requested() or time.monotonic() >= deadline:
                return False
            if _interruptible_sleep(0.5):
                return False


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _is_disconnect(rc: int, output: str = "") -> bool:
    if rc == 0:
        return False
    if rc in (124, 255):
        return True
    low = (output or "").lower()
    return any(marker in low for marker in _DISCONNECT_MARKERS)


def _pgrep_non_self_pattern(literal: str) -> str:
    """Build a POSIX ERE pattern matching `literal` that never matches its own command line."""
    if not literal:
        return literal

    def _esc(ch: str) -> str:
        return "\\" + ch if ch in _POSIX_ERE_SPECIAL else ch

    for idx, ch in enumerate(literal):
        if ch not in ("\\", "]", "-", "^"):
            prefix = "".join(_esc(c) for c in literal[:idx])
            suffix = "".join(_esc(c) for c in literal[idx + 1 :])
            return f"{prefix}[{ch}]{suffix}"
    return "".join(_esc(c) for c in literal)


def _build_detached_poll_script(
    *,
    remote_script: str,
    remote_pid: str,
    remote_rc: str,
    remote_worker_log: str,
    remote_receipt: str,
) -> str:
    """Build remote poll script that refreshes heartbeat and reports detached worker state."""
    pgrep_pat = _pgrep_non_self_pattern(remote_script)
    return textwrap.dedent(
        f"""
        touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
        if [ -f {shlex.quote(remote_rc)} ]; then
          echo "DETACHED_DONE:$(cat {shlex.quote(remote_rc)} | tr -d '[:space:]')"
        elif [ -f {shlex.quote(remote_pid)} ] && kill -0 "$(cat {shlex.quote(remote_pid)} 2>/dev/null)" 2>/dev/null; then
          echo "DETACHED_RUNNING"
        elif pgrep -f {shlex.quote(pgrep_pat)} >/dev/null 2>&1; then
          echo "DETACHED_RUNNING"
        else
          echo "DETACHED_EXITED_NO_RC"
        fi
        if [ -f {shlex.quote(remote_worker_log)} ]; then
          echo -n "DETACHED_TAIL:"
          tail -n 3 {shlex.quote(remote_worker_log)} | tr '\\r' '\\n' | grep -v '^[[:space:]]*$' | tail -n 1 || true
        fi
        if [ -f {shlex.quote(remote_receipt)} ]; then
          echo "RECEIPT_PRESENT:1"
        fi
        """
    ).strip()


def unpack_run_tarball(tar_path: Path, dest_run_dir: Path) -> dict[str, Any]:
    """Safely unpack a remote worker artifact tarball into `dest_run_dir` with traversal guards."""
    tar_path = Path(tar_path)
    dest_run_dir = Path(dest_run_dir).resolve()
    dest_run_dir.mkdir(parents=True, exist_ok=True)

    extracted_files: list[str] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            orig_name = member.name
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Refusing unsafe link/device member in archive: {orig_name!r}")
            if orig_name.startswith("/") or Path(orig_name).is_absolute() or ".." in Path(orig_name).parts:
                raise ValueError(f"Unsafe archive member path: {orig_name!r}")
            raw_name = orig_name
            while raw_name.startswith("./"):
                raw_name = raw_name[2:]
            if not raw_name or raw_name == ".":
                continue
            target = (dest_run_dir / raw_name).resolve()
            if not target.is_relative_to(dest_run_dir):
                raise ValueError(f"Archive member escapes destination: {orig_name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                tmp_target = target.with_name(
                    f".{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
                )
                try:
                    with src, tmp_target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(tmp_target, target)
                finally:
                    if tmp_target.exists():
                        tmp_target.unlink(missing_ok=True)
                extracted_files.append(raw_name)

    return {
        "dest_run_dir": str(dest_run_dir),
        "file_count": len(extracted_files),
        "has_worker_receipt": (dest_run_dir / "worker_receipt.json").is_file(),
        "has_worker_log": (dest_run_dir / "worker.log").is_file(),
        "has_watchdog_log": (dest_run_dir / "watchdog.log").is_file(),
    }


def normalize_cache_uploads(
    cache_uploads: Sequence[Path | str] | None,
    *,
    require_exists: bool = True,
) -> tuple[Path, ...]:
    """Validate `--cache-upload` paths while preserving symlink basenames for remote `~/.hypergan/cache/`."""
    if not cache_uploads:
        return ()
    normalized: list[Path] = []
    seen_names: set[str] = set()
    for raw_item in cache_uploads:
        raw = Path(raw_item).expanduser()
        name = raw.name
        if not name or name in (".", ".."):
            raise ValueError(f"Invalid --cache-upload path (empty basename): {raw_item!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate --cache-upload target basename {name!r}: {raw_item!r}")
        if require_exists:
            resolved = raw.resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"--cache-upload path does not exist: {raw}")
        seen_names.add(name)
        normalized.append(raw)
    return tuple(normalized)


def build_cache_bundle_tar(cache_paths: Sequence[Path | str], dest_tar: Path) -> dict[str, Any]:
    """Pack local files/directories (dereferencing symlinks) into an uncompressed `.tar` bundle."""
    entries = normalize_cache_uploads(cache_paths, require_exists=True)
    if not entries:
        raise ValueError("build_cache_bundle_tar requires at least one cache path")
    dest_tar = Path(dest_tar)
    dest_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = dest_tar.with_name(f".{dest_tar.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tarfile.open(tmp_tar, mode="w", dereference=True) as tf:
            for raw_entry in entries:
                resolved = raw_entry.resolve(strict=True)
                tf.add(resolved, arcname=raw_entry.name)
        os.replace(tmp_tar, dest_tar)
    finally:
        if tmp_tar.exists():
            tmp_tar.unlink(missing_ok=True)
    return {
        "tar_path": str(dest_tar),
        "entries": [p.name for p in entries],
        "bytes": dest_tar.stat().st_size,
    }


def _remote_shell_path_expr(remote_path: str) -> str:
    """Format a remote path for bash while expanding leading `~/` to `$HOME/` safely."""
    if remote_path == "~":
        return '"$HOME"'
    if remote_path.startswith("~/"):
        rest = remote_path[2:]
        return '"$HOME"/' + shlex.quote(rest) if rest else '"$HOME"'
    return shlex.quote(remote_path)


# ---------------------------------------------------------------------------
# OS-level hard-timeout subprocess runner (process-group SIGTERM -> SIGKILL)
# ---------------------------------------------------------------------------


def run_with_hard_timeout(
    cmd: list[str],
    *,
    timeout_seconds: float,
    kill_grace: float = 10.0,
    stdin_text: str | None = None,
    stdin_bytes: bytes | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_file: Path | None = None,
    capture: bool = False,
    cancel_event: threading.Event | None = None,
    redact_values: tuple[str, ...] = (),
) -> tuple[int, str]:
    """Run a subprocess in its own process group with guaranteed SIGTERM -> SIGKILL timeout."""
    if stdin_text is not None and stdin_bytes is not None:
        raise ValueError("Specify at most one of stdin_text or stdin_bytes")

    def _is_cancelled() -> bool:
        if cancel_event is None:
            return False
        return cancel_event.is_set() or (cancel_event is _SHUTDOWN_EVENT and _SHUTDOWN_REQUESTED)

    if _is_cancelled():
        return 130, ""

    binary_stdin = stdin_bytes is not None
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdin=subprocess.PIPE if (stdin_text is not None or binary_stdin) else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=not binary_stdin,
        start_new_session=True,
    )
    chunks: list[str] = []
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_file.open("a", encoding="utf-8") if log_file else None
    writer_lock = threading.Lock()

    def _kill_group(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass

    def _terminate_proc(grace: float) -> None:
        _kill_group(signal.SIGTERM)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _kill_group(signal.SIGKILL)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def _write_text(text: str) -> None:
        safe_text = redact_secrets(text, redact_values) if redact_values else text
        if capture:
            chunks.append(safe_text)
        if log_handle is not None:
            with writer_lock:
                if not log_handle.closed:
                    log_handle.write(safe_text)
                    log_handle.flush()

    def _reader() -> None:
        assert proc.stdout is not None
        if binary_stdin:
            while True:
                raw = proc.stdout.read(65536)
                if not raw:
                    break
                _write_text(raw.decode("utf-8", errors="replace"))
        else:
            for line in proc.stdout:
                _write_text(line)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        if proc.stdin is not None:
            try:
                if stdin_bytes is not None:
                    proc.stdin.write(stdin_bytes)
                elif stdin_text is not None:
                    proc.stdin.write(stdin_text)
                proc.stdin.close()
            except BrokenPipeError:
                pass

        if cancel_event is None:
            try:
                rc = proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                _write_text(
                    f"[{utc_stamp()}] [timeout] Hard-killing hung command after {timeout_seconds}s: "
                    f"{' '.join(cmd[:6])}\n"
                )
                _terminate_proc(kill_grace)
                rc = 124
        else:
            deadline = time.monotonic() + float(timeout_seconds)
            rc = 124
            while True:
                if _is_cancelled():
                    _write_text(
                        f"[{utc_stamp()}] [shutdown] Terminating command on shutdown signal: "
                        f"{' '.join(cmd[:6])}\n"
                    )
                    _terminate_proc(min(kill_grace, 3.0))
                    rc = 130
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _write_text(
                        f"[{utc_stamp()}] [timeout] Hard-killing hung command after {timeout_seconds}s: "
                        f"{' '.join(cmd[:6])}\n"
                    )
                    _terminate_proc(kill_grace)
                    rc = 124
                    break
                try:
                    rc = proc.wait(timeout=min(0.25, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
    except BaseException:
        if proc.poll() is None:
            _terminate_proc(min(kill_grace, 3.0))
        raise
    finally:
        reader_thread.join(timeout=2.0)
        if log_handle is not None:
            with writer_lock:
                log_handle.close()
    return rc, "".join(chunks)


# ---------------------------------------------------------------------------
# VM-side detached crash/stall/max-wall-clock watchdog
# ---------------------------------------------------------------------------


def build_watchdog_arm_script(
    *,
    max_seconds: int = 14400,
    idle_grace_seconds: int = 600,
    stall_seconds: int = 1800,
    heartbeat_file: str = REMOTE_HEARTBEAT_FILE,
    done_file: str = REMOTE_DONE_FILE,
    job_log: str = REMOTE_JOB_LOG,
    runs_root: str = REMOTE_RUNS_ROOT,
) -> str:
    """Build VM-side Python snippet that writes & launches detached `/content/watchdog.py`."""
    if max_seconds <= 0 or idle_grace_seconds <= 0 or stall_seconds <= 0:
        raise ValueError("Watchdog timeouts (max_seconds, idle_grace_seconds, stall_seconds) must be > 0")
    return textwrap.dedent(
        f"""
        import os, subprocess, sys, textwrap
        addr = os.environ.get("TBE_RUNTIME_ADDR")
        if not addr:
            raise RuntimeError("TBE_RUNTIME_ADDR missing in Colab kernel environment")
        max_s = int(os.environ.get("CB_MAX_SECONDS", "{max_seconds}"))
        grace_s = int(os.environ.get("CB_IDLE_GRACE_SECONDS", "{idle_grace_seconds}"))
        stall_s = int(os.environ.get("CB_STALL_SECONDS", "{stall_seconds}"))
        watchdog_code = textwrap.dedent('''
            import glob, os, sys, time, urllib.request
            addr, max_s, grace_s, stall_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
            t0 = time.monotonic()
            logf = "/content/watchdog.log"
            hb_file = {heartbeat_file!r}
            done_file = {done_file!r}
            job_log = {job_log!r}
            runs_root = {runs_root!r}
            def log(msg):
                with open(logf, "a") as f:
                    f.write(f"[{{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}] {{msg}}\\n")
            def unassign(reason):
                log(f"TRIGGERING UNASSIGN: {{reason}}")
                try:
                    req = urllib.request.Request(f"http://{{addr}}/unassign", method="POST")
                    with urllib.request.urlopen(req, timeout=15) as r:
                        log(f"unassign HTTP {{r.status}}")
                except Exception as e:
                    log(f"unassign error: {{e!r}}")
                sys.exit(0)
            def controller_heartbeat_mtime():
                if os.path.exists(hb_file):
                    try:
                        return os.path.getmtime(hb_file)
                    except OSError:
                        return None
                return None
            def freshest_activity_mtime():
                candidates = []
                if os.path.exists(job_log):
                    try:
                        candidates.append(os.path.getmtime(job_log))
                    except OSError:
                        pass
                for pattern in (
                    os.path.join(runs_root, "*", "worker.log"),
                    os.path.join(runs_root, "*", "worker_receipt.json"),
                    os.path.join(runs_root, "*", "events.jsonl"),
                    os.path.join(runs_root, "*", "summary.json"),
                ):
                    for p in glob.glob(pattern):
                        try:
                            candidates.append(os.path.getmtime(p))
                        except OSError:
                            pass
                return max(candidates) if candidates else None
            with open(hb_file, "w") as f:
                f.write(str(time.time()))
            log(f"Watchdog armed: addr={{addr}} max={{max_s}}s grace={{grace_s}}s stall={{stall_s}}s")
            while True:
                time.sleep(15)
                now_mono = time.monotonic()
                now_wall = time.time()
                if now_mono - t0 > max_s:
                    unassign(f"max wall-clock {{max_s}}s exceeded")
                hb_mtime = controller_heartbeat_mtime()
                if os.path.exists(done_file):
                    try:
                        age = now_wall - os.path.getmtime(done_file)
                    except OSError:
                        age = 0.0
                    hb_age = (now_wall - hb_mtime) if hb_mtime is not None else age
                    if age > grace_s and hb_age > grace_s:
                        unassign(f"post-job idle grace {{grace_s}}s exceeded (local controller disconnected)")
                latest = freshest_activity_mtime()
                if latest is not None:
                    if (now_wall - latest) > stall_s:
                        unassign(f"worker activity stall timeout {{stall_s}}s exceeded")
                elif hb_mtime is not None and (now_wall - hb_mtime) > stall_s:
                    unassign(f"controller heartbeat stall timeout {{stall_s}}s exceeded")
        ''').strip()
        with open("/content/watchdog.py", "w") as f:
            f.write(watchdog_code + "\\n")
        subprocess.Popen(
            [sys.executable, "/content/watchdog.py", addr, str(max_s), str(grace_s), str(stall_s)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        print(f"WATCHDOG_OK addr={{addr}} max={{max_s}}s grace={{grace_s}}s stall={{stall_s}}s")
        """
    ).strip()


# ---------------------------------------------------------------------------
# Thread-safe + disk-durable active session registry (colab_bench compatible)
# ---------------------------------------------------------------------------


@dataclass
class ActiveSessionRegistry:
    """Tracks every provisioned Colab session in memory and under `runs/colab/sessions/`."""

    colab_bin: str = "colab"
    state_dir: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _session_record_path(self, session: str) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / "sessions" / f"{sanitize_name(session)}.json"

    def register(
        self,
        session: str,
        cfg: Path,
        *,
        gpu: str,
        batch_dir: Path | None = None,
    ) -> None:
        record = {
            "schema_version": 1,
            "session": session,
            "config_path": str(Path(cfg).resolve()),
            "gpu": gpu,
            "pid": os.getpid(),
            "batch_dir": str(batch_dir.resolve()) if batch_dir else None,
            "started_at": utc_stamp(),
            "status": "active",
            "stopped_at": None,
        }
        with self.lock:
            self.sessions[session] = record
        rec_path = self._session_record_path(session)
        if rec_path is not None:
            _atomic_write_json(rec_path, record)

    def unregister(self, session: str) -> None:
        with self.lock:
            record = self.sessions.pop(session, None)
        rec_path = self._session_record_path(session)
        if rec_path is not None:
            if record is None and rec_path.is_file():
                try:
                    record = json.loads(rec_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    record = {"session": session}
            if record is not None:
                record = dict(record)
                record["status"] = "stopped"
                record["stopped_at"] = utc_stamp()
                _atomic_write_json(rec_path, record)

    def mark_stop_failed(
        self,
        session: str,
        *,
        rc: int | None = None,
        error: str | None = None,
    ) -> None:
        rec_path = self._session_record_path(session)
        with self.lock:
            record = self.sessions.get(session)
            if record is None and rec_path is not None and rec_path.is_file():
                try:
                    record = json.loads(rec_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    record = {"session": session}
            if record is None:
                record = {"session": session}
            record = dict(record)
            record["status"] = "stop_failed"
            record["last_stop_attempt_at"] = utc_stamp()
            if rc is not None:
                record["last_stop_rc"] = rc
            if error:
                record["last_stop_error"] = str(error)[-300:]
            self.sessions[session] = record
        if rec_path is not None:
            try:
                _atomic_write_json(rec_path, record)
            except OSError:
                pass

    def stop_all(self) -> list[dict[str, Any]]:
        with self.lock:
            items = [(sess, dict(rec)) for sess, rec in self.sessions.items()]
        outcomes: list[dict[str, Any]] = []
        for session, record in items:
            cfg = record.get("config_path")
            cmd = [self.colab_bin]
            if cfg:
                cmd += ["--config", str(cfg)]
            cmd += ["stop", "-s", session]
            rc = 1
            err_msg: str | None = None
            try:
                rc, out = run_with_hard_timeout(cmd, timeout_seconds=30, capture=True)
                if rc != 0:
                    err_msg = out.strip()[-300:] if out else f"colab stop exited with rc={rc}"
            except OSError as err:
                err_msg = str(err)
                print(f"[colab_fed_worker] stop_all failed for {session}: {err}", file=sys.stderr)
            if rc == 0:
                self.unregister(session)
            else:
                self.mark_stop_failed(session, rc=rc, error=err_msg)
            outcomes.append({"session": session, "config_path": cfg, "rc": rc, "error": err_msg})
        return outcomes


_GLOBAL_REGISTRY = ActiveSessionRegistry()
atexit.register(_GLOBAL_REGISTRY.stop_all)


# ---------------------------------------------------------------------------
# Multiplexed OpenSSH ControlMaster + Reverse Port-Forward Supervisor
# ---------------------------------------------------------------------------


class ReverseTunnelSupervisor:
    """Supervises one OpenSSH ControlMaster + `-R` reverse tunnel per Colab VM.

    All remote shell commands, token delivery, wheel uploads, and artifact downloads
    multiplex over the single ControlPath socket (zero HTTP 429 collisions). A daemon
    monitor thread checks ControlMaster health every `check_interval` seconds and
    transparently reconnects (passing `--force` to `colab ssh --proxy-mode` to evict
    stale remote `sshd` listeners) if Colab drops the ~45-55 min WebSocket.
    """

    def __init__(
        self,
        *,
        colab_bin: str,
        cfg_path: Path,
        session_name: str,
        ssh_priv_key: Path,
        ssh_pub_key: Path,
        ctl_path: Path,
        master_host: str,
        master_port: int,
        remote_port: int,
        log_fn: Any,
        log_file: Path | None = None,
        ssh_host: str = DEFAULT_SSH_HOST,
        check_interval: float = 5.0,
        connect_timeout: float = 60.0,
        max_consecutive_failures: int = 10,
        server_alive_interval: int = 15,
        server_alive_count_max: int = 3,
    ) -> None:
        self.colab_bin = colab_bin
        self.cfg_path = Path(cfg_path).resolve()
        self.session_name = session_name
        self.ssh_priv_key = Path(ssh_priv_key)
        self.ssh_pub_key = Path(ssh_pub_key)
        self.ctl_path = Path(ctl_path)
        self.master_host = master_host
        self.master_port = int(master_port)
        self.remote_port = int(remote_port)
        self._log = log_fn
        self.log_file = log_file
        self.ssh_host = ssh_host
        self.check_interval = max(1.0, float(check_interval))
        self.connect_timeout = max(10.0, float(connect_timeout))
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.server_alive_interval = max(5, int(server_alive_interval))
        self.server_alive_count_max = max(1, int(server_alive_count_max))

        self._err_path = self.ctl_path.with_suffix(".ssh.err")
        self._op_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None

        self.master_pid: int | None = None
        self.connected: bool = False
        self.permanently_failed: bool = False
        self.last_error: str | None = None
        self.connect_count: int = 0
        self.reconnect_count: int = 0
        self.consecutive_failures: int = 0

    def build_proxy_command(self, *, force: bool = False) -> str:
        argv = [
            self.colab_bin,
            "--config",
            str(self.cfg_path),
            "ssh",
            "--proxy-mode",
            "-s",
            self.session_name,
            "--identity",
            str(self.ssh_pub_key),
        ]
        if force:
            argv.append("--force")
        return shlex.join(argv)

    def build_master_ssh_cmd(self, *, force: bool = False) -> list[str]:
        proxy_cmd = self.build_proxy_command(force=force)
        return [
            "ssh",
            "-M",
            "-S",
            str(self.ctl_path),
            "-fN",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            f"ServerAliveInterval={self.server_alive_interval}",
            "-o",
            f"ServerAliveCountMax={self.server_alive_count_max}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            "-o",
            "BatchMode=yes",
            "-i",
            str(self.ssh_priv_key),
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-R",
            f"127.0.0.1:{self.remote_port}:{self.master_host}:{self.master_port}",
            self.ssh_host,
        ]

    def build_mux_ssh_cmd(self, remote_cmd: str) -> list[str]:
        return [
            "ssh",
            "-S",
            str(self.ctl_path),
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
            self.ssh_host,
            remote_cmd,
        ]

    def check_alive(self) -> bool:
        """Fast local Unix-socket ControlMaster liveness check (zero network traffic)."""
        if not self.ctl_path.exists():
            return False
        rc, out = run_with_hard_timeout(
            ["ssh", "-S", str(self.ctl_path), "-O", "check", self.ssh_host],
            timeout_seconds=10.0,
            capture=True,
        )
        if rc == 0:
            m = _CTL_PID_RE.search(out)
            if m:
                self.master_pid = int(m.group(1))
            return True
        return False

    def _cleanup_master_socket(self) -> None:
        if self.ctl_path.exists():
            run_with_hard_timeout(
                ["ssh", "-S", str(self.ctl_path), "-O", "exit", self.ssh_host],
                timeout_seconds=10.0,
                capture=True,
            )
        if self.master_pid is not None:
            try:
                os.kill(self.master_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                pass
            self.master_pid = None
        for p in (self.ctl_path, self._err_path):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self.connected = False

    def _open_once(self, *, force: bool = False) -> tuple[bool, str]:
        with self._op_lock:
            self._cleanup_master_socket()
            cmd = self.build_master_ssh_cmd(force=force)
            self._err_path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            with self._err_path.open("wb") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err_fh,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=self.connect_timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            proc.kill()
                        try:
                            proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass
                    rc = 124
            err_text = (
                self._err_path.read_text(encoding="utf-8", errors="replace").strip()
                if self._err_path.is_file()
                else ""
            )
            dt = round(time.monotonic() - t0, 2)
            if rc == 0 and self.check_alive():
                self.connected = True
                self.connect_count += 1
                self.consecutive_failures = 0
                self.last_error = None
                self._log(
                    f"Reverse tunnel ready in {dt}s "
                    f"(127.0.0.1:{self.remote_port} -> {self.master_host}:{self.master_port}, "
                    f"pid={self.master_pid}, force={force})."
                )
                return True, ""
            self.connected = False
            self._cleanup_master_socket()
            detail = err_text[-300:] if err_text else f"ssh ControlMaster exited rc={rc}"
            self.last_error = detail
            return False, detail

    def start(self) -> None:
        """Establish initial ControlMaster + reverse tunnel and launch reconnect supervisor."""
        ok, err = self._open_once(force=False)
        if not ok:
            self._log(f"Initial reverse tunnel attempt failed ({err}); retrying with --force...")
            if not _interruptible_sleep(2.0):
                ok, err = self._open_once(force=True)
        if not ok:
            raise RuntimeError(f"Failed to establish reverse SSH tunnel for {self.session_name}: {err}")
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            name=f"tunnel-sup-{self.session_name}",
            daemon=True,
        )
        self._monitor_thread.start()

    def reconnect_now(self) -> bool:
        """Attempt immediate ControlMaster + `-R` reconnection using `--force`."""
        with self._op_lock:
            if self._stop_event.is_set() or _shutdown_requested():
                return False
            if self.check_alive():
                self.connected = True
                return True
            self._log("Reverse SSH tunnel dropped; reconnecting with --force to evict stale sshd...")
            ok, err = self._open_once(force=True)
            if ok:
                self.reconnect_count += 1
                return True
            self.consecutive_failures += 1
            self._log(
                f"Reverse tunnel reconnect failed ({self.consecutive_failures}/"
                f"{self.max_consecutive_failures}): {err}"
            )
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.permanently_failed = True
            return False

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set() and not _shutdown_requested():
            if self._stop_event.wait(self.check_interval):
                break
            if self._stop_event.is_set() or _shutdown_requested():
                break
            alive = False
            with self._op_lock:
                alive = self.check_alive()
            if alive:
                continue
            backoff = min(30.0, 2.0 * (2 ** min(self.consecutive_failures, 4)))
            if not self.reconnect_now():
                if self.permanently_failed:
                    self._log("Reverse tunnel exhausted reconnect budget; marking tunnel permanently lost.")
                    break
                if self._stop_event.wait(backoff):
                    break

    def ensure_connected(self, *, wait_seconds: float = 30.0) -> bool:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while not self._stop_event.is_set() and not _shutdown_requested():
            with self._op_lock:
                if self.check_alive():
                    return True
            if self.permanently_failed:
                return False
            if self.reconnect_now():
                return True
            if self.permanently_failed or time.monotonic() >= deadline:
                return False
            if _interruptible_sleep(2.0):
                return False
        return False

    def run_ssh(
        self,
        remote_cmd: str,
        *,
        timeout: float = 120.0,
        stdin_text: str | None = None,
        stdin_bytes: bytes | None = None,
        capture: bool = False,
        allow_shutdown_cancel: bool = True,
        retry_on_disconnect: bool = True,
        redact_values: tuple[str, ...] = (),
        log_output: bool = True,
    ) -> tuple[int, str]:
        """Run a remote command multiplexed over the ControlMaster socket."""
        cancel_ev = _SHUTDOWN_EVENT if allow_shutdown_cancel else None
        log_target = self.log_file if log_output else None
        for attempt in range(2 if retry_on_disconnect else 1):
            cmd = self.build_mux_ssh_cmd(remote_cmd)
            rc, out = run_with_hard_timeout(
                cmd,
                timeout_seconds=timeout,
                stdin_text=stdin_text,
                stdin_bytes=stdin_bytes,
                log_file=log_target,
                capture=True,
                cancel_event=cancel_ev,
                redact_values=redact_values,
            )
            if rc == 0 or not retry_on_disconnect or attempt > 0 or _shutdown_requested():
                return rc, (out if capture else "")
            if not _is_disconnect(rc, out):
                return rc, (out if capture else "")
            if not self.ensure_connected(wait_seconds=30.0):
                return rc, (out if capture else "")
        return 1, ""

    def upload_files(
        self,
        local_paths: list[Path],
        remote_dir: str,
        *,
        timeout: float = 180.0,
    ) -> tuple[int, str, str]:
        """Upload files into `remote_dir` over ControlMaster (`scp -O` with `tar`-over-SSH fallback)."""
        rc_mk, out_mk = self.run_ssh(f"mkdir -p {shlex.quote(remote_dir)}", timeout=30.0, capture=True)
        if rc_mk != 0:
            return rc_mk, out_mk, "mkdir_failed"

        scp_cmd = [
            "scp",
            "-O",
            "-o",
            f"ControlPath={self.ctl_path}",
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
            *[str(p) for p in local_paths],
            f"{self.ssh_host}:{remote_dir.rstrip('/')}/",
        ]
        rc, out = run_with_hard_timeout(
            scp_cmd,
            timeout_seconds=timeout,
            log_file=self.log_file,
            capture=True,
            cancel_event=_SHUTDOWN_EVENT,
        )
        if rc == 0:
            return 0, out, "scp_controlmaster"

        if _shutdown_requested():
            return 130, out, "cancelled"

        # Fallback: stream uncompressed tar directly over ControlMaster stdin.
        self._log(f"scp over ControlMaster returned rc={rc}; falling back to tar-over-ssh...")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for p in local_paths:
                tf.add(p, arcname=p.name)
        rc_tar, out_tar = self.run_ssh(
            f"tar -xf - -C {shlex.quote(remote_dir)}",
            timeout=timeout,
            stdin_bytes=buf.getvalue(),
            capture=True,
        )
        return rc_tar, out_tar, "tar_over_ssh_controlmaster"

    def upload_and_extract_tar(
        self,
        local_tar: Path,
        remote_dir: str = "~/.hypergan/cache",
        *,
        timeout: float = 300.0,
    ) -> tuple[int, str, str]:
        """Upload a `.tar` archive over ControlMaster and extract it into `remote_dir` owned by the remote user."""
        local_tar = Path(local_tar)
        up_rc, up_out, up_method = self.upload_files([local_tar], "/tmp", timeout=timeout)
        if up_rc != 0:
            return up_rc, up_out, f"upload_{up_method}_failed"
        remote_tar = f"/tmp/{local_tar.name}"
        remote_dir_expr = _remote_shell_path_expr(remote_dir)
        extract_sh = (
            f"set -euo pipefail\n"
            f"cleanup_tar() {{ rm -f {shlex.quote(remote_tar)}; }}\n"
            f"trap cleanup_tar EXIT\n"
            f"mkdir -p {remote_dir_expr}\n"
            f"tar --no-same-owner -xf {shlex.quote(remote_tar)} -C {remote_dir_expr}\n"
        )
        rc_ex, out_ex = self.run_ssh(
            f"bash -lc {shlex.quote(extract_sh)}",
            timeout=timeout,
            capture=True,
        )
        return rc_ex, out_ex, up_method

    def download_dir_tarball(
        self,
        remote_dir: str,
        local_tar: Path,
        *,
        extra_files: tuple[str, ...] = ("/content/watchdog.log",),
        timeout: float = 180.0,
    ) -> tuple[int, str]:
        """Stream a `.tar.gz` of `remote_dir` + optional extra files over ControlMaster to `local_tar`."""
        local_tar = Path(local_tar)
        local_tar.parent.mkdir(parents=True, exist_ok=True)
        stage_copies = "; ".join(
            f"if [ -f {shlex.quote(ef)} ]; then cp -f {shlex.quote(ef)} {shlex.quote(remote_dir)}/{shlex.quote(Path(ef).name)} 2>/dev/null || true; fi"
            for ef in extra_files
        )
        remote_sh = (
            f"mkdir -p {shlex.quote(remote_dir)}; "
            f"{stage_copies}; "
            f"tar -czf - -C {shlex.quote(remote_dir)} ."
        )
        cmd = self.build_mux_ssh_cmd(f"bash -lc {shlex.quote(remote_sh)}")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            out_b, err_b = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            return 124, f"Download timed out after {timeout}s"

        if rc == 0 and out_b:
            local_tar.write_bytes(out_b)
            return 0, ""
        return (rc or 1), err_b.decode("utf-8", errors="replace").strip()[-300:]

    def stop(self) -> None:
        self._stop_event.set()
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=3.0)
        with self._op_lock:
            self._cleanup_master_socket()

    def stats(self) -> dict[str, Any]:
        return {
            "connect_count": self.connect_count,
            "reconnect_count": self.reconnect_count,
            "consecutive_failures": self.consecutive_failures,
            "permanently_failed": self.permanently_failed,
            "last_error": self.last_error,
        }


# ---------------------------------------------------------------------------
# Worker configuration & Colab Federated Worker lifecycle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JoinOptions:
    """Parameters forwarded to `hypergan join` on each Colab worker VM."""

    master_host: str = DEFAULT_MASTER_HOST
    master_port: int = DEFAULT_MASTER_PORT
    remote_port: int = DEFAULT_MASTER_PORT
    scheme: str = "tcp"
    tls_pin: str | None = None
    device: str | None = None
    batch_size: int | None = None
    precision: str | None = None
    data_root: str | None = None
    sync_every: int | None = None
    max_round_seconds: float | None = None
    heartbeat: float | None = None
    reconnect_max: float = 600.0
    async_sync: bool | None = None
    reverse_merge_alpha: float | None = None
    max_overlap_steps: int | None = None
    wire_compression: str | None = None
    max_seconds: float | None = None
    stop_after_steps: int | None = None
    trust_remote_config: bool = False
    dataset: str = "cifar10"
    dataset_prep_cmd: str | None = None
    cache_uploads: tuple[str, ...] = ()


def build_hypergan_join_argv(
    opts: JoinOptions,
    *,
    remote_run_dir: str,
    label: str,
    gpu: str,
) -> list[str]:
    """Build secret-free `hypergan join` argv (bearer token is ALWAYS passed via env)."""
    uri = build_master_uri(opts.remote_port, scheme=opts.scheme)
    eff_device = opts.device if opts.device else ("cpu" if normalize_gpu(gpu) == "cpu" else "cuda:0")
    argv = [
        "hypergan",
        "join",
        uri,
        "--run-dir",
        remote_run_dir,
        "--device",
        eff_device,
        "--label",
        label,
    ]
    if opts.tls_pin is not None:
        argv += ["--pin", opts.tls_pin]
    if opts.batch_size is not None:
        argv += ["--batch-size", str(int(opts.batch_size))]
    if opts.precision is not None:
        argv += ["--precision", str(opts.precision)]
    if opts.data_root is not None:
        argv += ["--data-root", str(opts.data_root)]
    if opts.sync_every is not None:
        argv += ["--sync-every", str(int(opts.sync_every))]
    if opts.max_round_seconds is not None:
        argv += ["--max-round-seconds", str(float(opts.max_round_seconds))]
    if opts.heartbeat is not None:
        argv += ["--heartbeat", str(float(opts.heartbeat))]
    if opts.reconnect_max is not None:
        argv += ["--reconnect-max", str(float(opts.reconnect_max))]
    if opts.async_sync is True:
        argv.append("--async-sync")
    elif opts.async_sync is False:
        argv.append("--no-async-sync")
    if opts.reverse_merge_alpha is not None:
        argv += ["--reverse-merge-alpha", str(float(opts.reverse_merge_alpha))]
    if opts.max_overlap_steps is not None:
        argv += ["--max-overlap-steps", str(int(opts.max_overlap_steps))]
    if opts.wire_compression is not None:
        argv += ["--wire-compression", str(opts.wire_compression)]
    if opts.max_seconds is not None:
        argv += ["--max-seconds", str(float(opts.max_seconds))]
    if opts.stop_after_steps is not None:
        argv += ["--stop-after-steps", str(int(opts.stop_after_steps))]
    if opts.trust_remote_config:
        argv.append("--trust-remote-config")
    return argv


class ColabFederatedWorker:
    """Manages one Google Colab GPU VM joined to a local HyperGAN Federated Master."""

    def __init__(
        self,
        *,
        worker_name: str,
        run_name: str,
        label: str,
        gpu: str,
        fallback_gpus: list[str] | str | None,
        batch_dir: Path,
        state_dir: Path,
        runs_dir: Path,
        wheels_dir: Path,
        ssh_priv_key: Path,
        ssh_pub_key: Path,
        join_opts: JoinOptions,
        bearer_token: str | None = None,
        colab_bin: str = "colab",
        boot_timeout: int = 260,
        boot_retries: int = 2,
        max_minutes: int = 240,
        idle_grace_minutes: int = 10,
        stall_minutes: int = 30,
        poll_seconds: float = 20.0,
        graceful_stop_seconds: float = 25.0,
        tunnel_check_seconds: float = 5.0,
        runtime_deps: tuple[str, ...] = DEFAULT_RUNTIME_DEPS,
        registry: ActiveSessionRegistry | None = None,
        cache_tar_path: Path | None = None,
    ) -> None:
        self.worker_name = sanitize_name(worker_name, max_len=48)
        self.run_name = sanitize_name(run_name, max_len=80)
        self.label = label
        self.requested_gpu = normalize_gpu(gpu)
        self.gpu = self.requested_gpu
        self.gpu_candidates = build_gpu_candidates(self.requested_gpu, fallback_gpus)
        self.batch_dir = Path(batch_dir).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.runs_dir = Path(runs_dir).resolve()
        self.local_run_dir = self.runs_dir / self.run_name
        self.wheels_dir = Path(wheels_dir).resolve()
        self.ssh_priv_key = Path(ssh_priv_key)
        self.ssh_pub_key = Path(ssh_pub_key)
        self.join_opts = join_opts
        self._bearer_token = bearer_token
        self._secrets: tuple[str, ...] = (bearer_token,) if bearer_token else ()
        self.colab_bin = colab_bin
        self.boot_timeout = int(boot_timeout)
        self.boot_retries = max(1, int(boot_retries))
        self.max_seconds = int(max_minutes) * 60
        self.idle_grace_seconds = int(idle_grace_minutes) * 60
        self.stall_seconds = int(stall_minutes) * 60
        self.poll_seconds = max(2.0, float(poll_seconds))
        self.graceful_stop_seconds = max(5.0, float(graceful_stop_seconds))
        self.tunnel_check_seconds = max(1.0, float(tunnel_check_seconds))
        self.runtime_deps = tuple(runtime_deps)
        self.registry = registry or _GLOBAL_REGISTRY
        self.cache_tar_path = Path(cache_tar_path) if cache_tar_path is not None else None

        self.cfg = self.batch_dir / f"{self.worker_name}.colab.json"
        self.log = self.batch_dir / f"{self.worker_name}.log"
        self.ctl_path = make_control_socket_path(self.worker_name, salt=str(self.batch_dir))

        self.remote_run_dir = f"{REMOTE_RUNS_ROOT}/{self.run_name}"
        self.remote_worker_log = f"{self.remote_run_dir}/worker.log"
        self.remote_receipt = f"{self.remote_run_dir}/worker_receipt.json"
        self.remote_launch_script = f"/content/fed_launch_{self.worker_name}.sh"
        self.remote_pid_file = f"/content/fed_{self.worker_name}.pid"
        self.remote_rc_file = f"/content/fed_{self.worker_name}.rc"

        self.alive = False
        self.started_mono: float | None = None
        self.stopped_mono: float | None = None
        self.actual_cuda_model: str | None = None
        self.vm_info: dict[str, Any] = {}
        self.bootstrap_timings: dict[str, float] = {}
        self.tunnel: ReverseTunnelSupervisor | None = None

    def _log(self, msg: str) -> None:
        safe = redact_secrets(msg, self._secrets)
        line = f"[{utc_stamp()}] [{self.worker_name}] {safe}\n"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(line, end="", flush=True)

    def _colab(
        self,
        args: list[str],
        *,
        timeout: float,
        stdin_text: str | None = None,
        capture: bool = False,
        allow_shutdown_cancel: bool = True,
    ) -> tuple[int, str]:
        cancel_ev = _SHUTDOWN_EVENT if (allow_shutdown_cancel and (not args or args[0] != "stop")) else None
        return run_with_hard_timeout(
            [self.colab_bin, "--config", str(self.cfg), *args],
            timeout_seconds=timeout,
            stdin_text=stdin_text,
            log_file=self.log,
            capture=capture,
            cancel_event=cancel_ev,
            redact_values=self._secrets,
        )

    def wall_seconds(self) -> float:
        if self.started_mono is None:
            return 0.0
        end = self.stopped_mono if self.stopped_mono is not None else time.monotonic()
        return max(0.0, end - self.started_mono)

    def cost_summary(self) -> dict[str, Any]:
        return {
            "worker": self.worker_name,
            "run_name": self.run_name,
            "requested_gpu": self.requested_gpu,
            **estimate_cost(self.gpu, self.wall_seconds(), actual_cuda_model=self.actual_cuda_model),
        }

    def start(self) -> None:
        """Provision VM, arm watchdog, open ControlMaster reverse tunnel, bootstrap wheels & dataset."""
        if _shutdown_requested():
            raise RuntimeError(f"Shutdown requested before provisioning {self.worker_name}; aborting.")

        t_prov0 = time.monotonic()
        last_rc = 1
        last_out = ""
        for idx_g, candidate_gpu in enumerate(self.gpu_candidates):
            if _shutdown_requested():
                raise RuntimeError(f"Shutdown requested during provisioning of {self.worker_name}; aborting.")
            spec = COLAB_GPU_SPECS[candidate_gpu]
            cmd = ["new", "-s", self.worker_name]
            if spec["colab_flag"]:
                cmd += ["--gpu", spec["colab_flag"]]
            for boot_attempt in range(1, self.boot_retries + 1):
                if _shutdown_requested():
                    raise RuntimeError(f"Shutdown requested during provisioning of {self.worker_name}; aborting.")
                self._log(
                    f"Provisioning Colab {candidate_gpu} VM (attempt {boot_attempt}/{self.boot_retries}, "
                    f"boot timeout {self.boot_timeout}s)..."
                )
                last_rc, last_out = self._colab(cmd, timeout=self.boot_timeout, capture=True)
                if last_rc == 0:
                    self.gpu = candidate_gpu
                    self.started_mono = time.monotonic()
                    break
                self._colab(["stop", "-s", self.worker_name], timeout=30, allow_shutdown_cancel=False)
                if _shutdown_requested():
                    raise RuntimeError(f"Shutdown requested during provisioning of {self.worker_name}; aborting.")
                if boot_attempt < self.boot_retries:
                    self._log(
                        f"colab new ({candidate_gpu}) attempt {boot_attempt}/{self.boot_retries} failed "
                        f"(rc={last_rc}); waiting 15s before retry..."
                    )
                    if _interruptible_sleep(15):
                        raise RuntimeError(f"Shutdown requested during boot backoff for {self.worker_name}; aborting.")
            if last_rc == 0:
                break
            if idx_g + 1 < len(self.gpu_candidates):
                self._log(f"Colab {candidate_gpu} allocation failed; falling back to {self.gpu_candidates[idx_g + 1]}...")
        if last_rc != 0:
            raise RuntimeError(
                f"colab new failed for {self.worker_name} (tried={self.gpu_candidates}, rc={last_rc}): "
                f"{last_out[-400:]}"
            )
        self.bootstrap_timings["provision_seconds"] = round(time.monotonic() - t_prov0, 2)

        self.alive = True
        self.registry.register(self.worker_name, self.cfg, gpu=self.gpu, batch_dir=self.batch_dir)
        try:
            if _shutdown_requested():
                raise RuntimeError(f"Shutdown requested right after provisioning {self.worker_name}; VM released.")
            if _interruptible_sleep(5):
                raise RuntimeError(f"Shutdown requested during warmup of {self.worker_name}; VM released.")

            # Layer 2 teardown: arm VM-side detached watchdog before opening tunnel.
            self._arm_watchdog()

            # Open single multiplexed OpenSSH ControlMaster + reverse TCP forward to local Master.
            t_tun0 = time.monotonic()
            self.tunnel = ReverseTunnelSupervisor(
                colab_bin=self.colab_bin,
                cfg_path=self.cfg,
                session_name=self.worker_name,
                ssh_priv_key=self.ssh_priv_key,
                ssh_pub_key=self.ssh_pub_key,
                ctl_path=self.ctl_path,
                master_host=self.join_opts.master_host,
                master_port=self.join_opts.master_port,
                remote_port=self.join_opts.remote_port,
                log_fn=self._log,
                log_file=self.log,
                check_interval=self.tunnel_check_seconds,
            )
            self.tunnel.start()
            self.bootstrap_timings["tunnel_connect_seconds"] = round(time.monotonic() - t_tun0, 2)

            # Upload local wheels, install runtime deps, verify CUDA, prepare dataset.
            self._bootstrap_vm()
            self._prepare_dataset()
        except BaseException:
            self.stop()
            raise

    def _arm_watchdog(self) -> None:
        watchdog_script = build_watchdog_arm_script(
            max_seconds=self.max_seconds,
            idle_grace_seconds=self.idle_grace_seconds,
            stall_seconds=self.stall_seconds,
        )
        armed = False
        for attempt in range(1, 6):
            if _shutdown_requested():
                self.stop()
                raise RuntimeError(f"Shutdown requested while arming watchdog on {self.worker_name}; VM released.")
            rc, _ = self._colab(
                [
                    "exec",
                    "-s",
                    self.worker_name,
                    "--timeout",
                    "30",
                    "--env",
                    f"CB_MAX_SECONDS={self.max_seconds}",
                    "--env",
                    f"CB_IDLE_GRACE_SECONDS={self.idle_grace_seconds}",
                    "--env",
                    f"CB_STALL_SECONDS={self.stall_seconds}",
                ],
                timeout=45,
                stdin_text=watchdog_script,
            )
            if rc == 0:
                armed = True
                break
            self._log(f"Watchdog arm attempt {attempt}/5 failed (rc={rc}); retrying in 5s...")
            if _interruptible_sleep(5):
                break
        if not armed:
            self.stop()
            raise RuntimeError(f"Failed to arm VM watchdog on {self.worker_name}; VM terminated for safety.")

    def _bootstrap_vm(self) -> None:
        assert self.tunnel is not None
        wheels = sorted(self.wheels_dir.glob("*.whl"))
        if not wheels:
            raise FileNotFoundError(f"No *.whl files found in --wheels-dir: {self.wheels_dir}")

        self._log(
            f"Uploading {len(wheels)} wheel(s) ({sum(w.stat().st_size for w in wheels) / (1024 * 1024):.2f} MiB) "
            f"to {REMOTE_WHEELS_DIR}..."
        )
        t_up0 = time.monotonic()
        up_rc, up_out, up_method = self.tunnel.upload_files(wheels, REMOTE_WHEELS_DIR, timeout=180.0)
        self.bootstrap_timings["wheel_upload_seconds"] = round(time.monotonic() - t_up0, 2)
        if up_rc != 0:
            raise RuntimeError(f"Wheel upload failed on {self.worker_name} ({up_method}, rc={up_rc}): {up_out[-300:]}")
        self._log(f"Wheel upload complete via {up_method} in {self.bootstrap_timings['wheel_upload_seconds']}s.")

        quoted_deps = " ".join(shlex.quote(dep) for dep in self.runtime_deps)
        want_cuda = self.gpu != "cpu"
        install_sh = textwrap.dedent(
            f"""
            set -euo pipefail
            mkdir -p {shlex.quote(REMOTE_RUNS_ROOT)} {shlex.quote(self.remote_run_dir)} ~/.hypergan/cache
            touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
            exec > >(tee -a {shlex.quote(REMOTE_JOB_LOG)}) 2>&1
            if command -v nvidia-smi >/dev/null 2>&1; then
              GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)
              echo "COLAB_GPU_INFO: $GPU_LINE"
            fi
            if command -v uv >/dev/null 2>&1; then
              echo "INSTALLER=uv"
              uv pip install --system --quiet {quoted_deps}
              uv pip install --system --quiet --no-deps --reinstall {shlex.quote(REMOTE_WHEELS_DIR)}/*.whl
            else
              echo "INSTALLER=pip"
              python3 -m pip install -q {quoted_deps}
              python3 -m pip install -q --no-deps --force-reinstall {shlex.quote(REMOTE_WHEELS_DIR)}/*.whl
            fi
            python3 - <<'PY'
            import importlib.metadata as md, json, platform, sys
            import torch, hypergan, particlegan, hndl, foldlitedb, zstandard, safetensors
            def _ver(pkg):
                try:
                    return md.version(pkg)
                except md.PackageNotFoundError:
                    return "installed"
            want_cuda = {want_cuda!r}
            cuda_ok = torch.cuda.is_available()
            info = {{
                "torch": torch.__version__,
                "cuda_available": cuda_ok,
                "cuda_version": torch.version.cuda,
                "cuda_device": torch.cuda.get_device_name(0) if cuda_ok else None,
                "python": platform.python_version(),
                "hypergan": _ver("hypergan"),
                "particlegan": _ver("particlegan"),
                "hndl": _ver("hndl"),
            }}
            print("VM_READY_JSON:" + json.dumps(info))
            if want_cuda and not cuda_ok:
                print("[vm] ERROR: GPU VM requested but torch.cuda.is_available() is False", file=sys.stderr)
                sys.exit(2)
            PY
            touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
            """
        ).strip()
        self._log("Installing runtime dependencies & HyperGAN wheels on Colab VM...")
        t_ins0 = time.monotonic()
        rc, out = self.tunnel.run_ssh(f"bash -lc {shlex.quote(install_sh)}", timeout=360.0, capture=True)
        self.bootstrap_timings["install_seconds"] = round(time.monotonic() - t_ins0, 2)
        for line in out.splitlines():
            if line.startswith("COLAB_GPU_INFO:"):
                self.actual_cuda_model = line.split(":", 1)[1].split(",", 1)[0].strip()
            elif line.startswith("VM_READY_JSON:"):
                try:
                    self.vm_info = json.loads(line.split("VM_READY_JSON:", 1)[1])
                    if not self.actual_cuda_model and self.vm_info.get("cuda_device"):
                        self.actual_cuda_model = str(self.vm_info["cuda_device"])
                except json.JSONDecodeError:
                    pass
        if rc != 0:
            raise RuntimeError(f"VM wheel/dependency bootstrap failed on {self.worker_name} (rc={rc}): {out[-400:]}")
        self._log(
            f"VM bootstrap ready in {self.bootstrap_timings['install_seconds']}s "
            f"(GPU={self.actual_cuda_model or self.gpu}, hypergan={self.vm_info.get('hypergan', '?')}, "
            f"particlegan={self.vm_info.get('particlegan', '?')})."
        )

    def _prepare_dataset(self) -> None:
        assert self.tunnel is not None
        ds = (self.join_opts.dataset or "cifar10").strip().lower()
        if ds == "cifar10":
            self._log("Preparing CIFAR-10 dataset on Colab VM...")
            t_ds0 = time.monotonic()
            prep_sh = textwrap.dedent(
                f"""
                set -euo pipefail
                touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
                if [ ! -f ~/.hypergan/cache/cifar10/dataset-manifest.json ]; then
                  hypergan download-data cifar10 --output ~/.hypergan/cache/cifar10 \
                    --url {shlex.quote(DEFAULT_CIFAR10_FAST_MIRROR)} --timeout 45 \
                  || hypergan download-data cifar10 --output ~/.hypergan/cache/cifar10 --timeout 60
                fi
                touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
                """
            ).strip()
            rc, out = self.tunnel.run_ssh(f"bash -lc {shlex.quote(prep_sh)}", timeout=240.0, capture=True)
            self.bootstrap_timings["dataset_seconds"] = round(time.monotonic() - t_ds0, 2)
            if rc != 0:
                raise RuntimeError(f"CIFAR-10 dataset prep failed on {self.worker_name} (rc={rc}): {out[-300:]}")
            self._log(f"CIFAR-10 ready in {self.bootstrap_timings['dataset_seconds']}s.")

        if self.cache_tar_path is not None:
            size_mib = self.cache_tar_path.stat().st_size / (1024 * 1024)
            names = ", ".join(Path(p).name for p in self.join_opts.cache_uploads) or self.cache_tar_path.name
            self._log(f"Uploading pretrained/cache bundle ({names}, {size_mib:.2f} MiB) into ~/.hypergan/cache...")
            t_cu0 = time.monotonic()
            self.tunnel.run_ssh(f"touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}", timeout=20.0, log_output=False)
            cu_rc, cu_out, cu_method = self.tunnel.upload_and_extract_tar(
                self.cache_tar_path,
                "~/.hypergan/cache",
                timeout=300.0,
            )
            self.tunnel.run_ssh(f"touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}", timeout=20.0, log_output=False)
            self.bootstrap_timings["cache_upload_seconds"] = round(time.monotonic() - t_cu0, 2)
            if cu_rc != 0:
                raise RuntimeError(
                    f"Cache bundle upload failed on {self.worker_name} ({cu_method}, rc={cu_rc}): {cu_out[-300:]}"
                )
            self._log(
                f"Cache bundle ready in {self.bootstrap_timings['cache_upload_seconds']}s via {cu_method}."
            )

        if self.join_opts.dataset_prep_cmd:
            self._log("Running custom --dataset-prep-cmd on Colab VM...")
            t_c0 = time.monotonic()
            custom_sh = (
                f"set -euo pipefail\ntouch {shlex.quote(REMOTE_HEARTBEAT_FILE)}\n"
                f"{self.join_opts.dataset_prep_cmd}\n"
                f"touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}\n"
            )
            rc, out = self.tunnel.run_ssh(f"bash -lc {shlex.quote(custom_sh)}", timeout=600.0, capture=True)
            self.bootstrap_timings["custom_dataset_seconds"] = round(time.monotonic() - t_c0, 2)
            if rc != 0:
                raise RuntimeError(f"Custom dataset prep failed on {self.worker_name} (rc={rc}): {out[-300:]}")

    def deliver_token_safely(self) -> None:
        """Stream bearer token over SSH stdin into a chmod-600 file; never touches argv or logs."""
        assert self.tunnel is not None
        if not self._bearer_token:
            # Ensure no stale token file exists.
            self.tunnel.run_ssh(f"rm -f {shlex.quote(REMOTE_TOKEN_FILE)}", timeout=20.0, log_output=False)
            return
        cmd = (
            f"umask 077 && cat > {shlex.quote(REMOTE_TOKEN_FILE)} "
            f"&& chmod 600 {shlex.quote(REMOTE_TOKEN_FILE)}"
        )
        rc, _ = self.tunnel.run_ssh(
            cmd,
            timeout=30.0,
            stdin_bytes=(self._bearer_token + "\n").encode("utf-8"),
            capture=True,
            redact_values=self._secrets,
            log_output=False,
        )
        if rc != 0:
            raise RuntimeError(f"Failed to deliver federated bearer token to {self.worker_name} (rc={rc})")

    def build_launch_script(self) -> str:
        """Build detached remote bash script that loads & unlinks token file then runs `hypergan join`."""
        join_argv = build_hypergan_join_argv(
            self.join_opts,
            remote_run_dir=self.remote_run_dir,
            label=self.label,
            gpu=self.gpu,
        )
        quoted_join = shlex.join(join_argv)
        return textwrap.dedent(
            f"""
            #!/usr/bin/env bash
            set -uo pipefail
            export PYTHONUNBUFFERED=1
            trap 'rm -f {shlex.quote(REMOTE_TOKEN_FILE)}' EXIT
            mkdir -p {shlex.quote(self.remote_run_dir)}
            rm -f {shlex.quote(self.remote_rc_file)} {shlex.quote(REMOTE_DONE_FILE)}
            touch {shlex.quote(REMOTE_HEARTBEAT_FILE)}
            if [ -f {shlex.quote(REMOTE_TOKEN_FILE)} ]; then
              HYPERGAN_FED_TOKEN="$(tr -d '\\r\\n' < {shlex.quote(REMOTE_TOKEN_FILE)})"
              export HYPERGAN_FED_TOKEN
              rm -f {shlex.quote(REMOTE_TOKEN_FILE)}
            fi
            {quoted_join} >> {shlex.quote(self.remote_worker_log)} 2>&1 &
            CHILD_PID=$!
            echo "$CHILD_PID" > {shlex.quote(self.remote_pid_file)}
            trap 'kill -TERM "$CHILD_PID" 2>/dev/null || true' TERM INT
            wait "$CHILD_PID"
            RC=$?
            unset HYPERGAN_FED_TOKEN || true
            echo "$RC" > {shlex.quote(self.remote_rc_file)}.tmp
            mv -f {shlex.quote(self.remote_rc_file)}.tmp {shlex.quote(self.remote_rc_file)}
            touch {shlex.quote(REMOTE_HEARTBEAT_FILE)} {shlex.quote(REMOTE_DONE_FILE)}
            exit "$RC"
            """
        ).strip() + "\n"

    def launch_and_monitor(self) -> dict[str, Any]:
        """Deliver token safely, launch detached `hypergan join`, poll until completion, pull artifacts."""
        assert self.tunnel is not None
        self.deliver_token_safely()

        script_text = self.build_launch_script()
        stage_cmd = (
            f"umask 077 && cat > {shlex.quote(self.remote_launch_script)} "
            f"&& chmod 700 {shlex.quote(self.remote_launch_script)}"
        )
        rc_stage, out_stage = self.tunnel.run_ssh(
            stage_cmd,
            timeout=30.0,
            stdin_text=script_text,
            capture=True,
        )
        if rc_stage != 0:
            raise RuntimeError(f"Failed to stage remote launch script on {self.worker_name} (rc={rc_stage}): {out_stage[-200:]}")

        launch_cmd = (
            f"nohup setsid bash {shlex.quote(self.remote_launch_script)} "
            f">/dev/null 2>&1 </dev/null &"
        )
        self._log(
            f"Launching detached `hypergan join` -> {build_master_uri(self.join_opts.remote_port, scheme=self.join_opts.scheme)} "
            f"(label={self.label}, run_dir={self.remote_run_dir})..."
        )
        rc_launch, out_launch = self.tunnel.run_ssh(launch_cmd, timeout=30.0, capture=True)
        if rc_launch != 0:
            raise RuntimeError(f"Failed to launch detached hypergan join on {self.worker_name} (rc={rc_launch}): {out_launch[-200:]}")

        poll_script = _build_detached_poll_script(
            remote_script=self.remote_launch_script,
            remote_pid=self.remote_pid_file,
            remote_rc=self.remote_rc_file,
            remote_worker_log=self.remote_worker_log,
            remote_receipt=self.remote_receipt,
        )

        t0 = time.monotonic()
        hard_deadline = t0 + max(60.0, float(self.max_seconds) + 120.0)
        worker_rc: int | None = None
        last_tail = ""
        exit_status = "running"
        consecutive_poll_misses = 0

        # Brief initial settle so child PID file is written before first poll.
        _interruptible_sleep(min(3.0, self.poll_seconds))

        while True:
            if _shutdown_requested():
                exit_status = "interrupted"
                self._graceful_stop_remote_worker()
                break

            if self.tunnel.permanently_failed:
                exit_status = "tunnel_lost"
                worker_rc = 255
                self._log("Reverse tunnel permanently lost; ending monitor loop.")
                break

            if time.monotonic() > hard_deadline:
                exit_status = "timeout"
                self._log(f"Hard wall-clock deadline ({self.max_seconds}s) reached; stopping remote worker.")
                self._graceful_stop_remote_worker()
                worker_rc = 124
                break

            rc_poll, out_poll = self.tunnel.run_ssh(
                f"bash -lc {shlex.quote(poll_script)}",
                timeout=45.0,
                capture=True,
                log_output=False,
            )
            if rc_poll != 0:
                consecutive_poll_misses += 1
                self._log(
                    f"Status poll failed (miss={consecutive_poll_misses}, rc={rc_poll}); "
                    "waiting for tunnel supervisor..."
                )
                if consecutive_poll_misses >= 8 and self.tunnel.permanently_failed:
                    exit_status = "tunnel_lost"
                    worker_rc = 255
                    break
                _interruptible_sleep(min(10.0, self.poll_seconds))
                continue

            consecutive_poll_misses = 0
            done_rc: int | None = None
            state_line = ""
            tail_line = ""
            for raw_line in out_poll.splitlines():
                line = raw_line.strip()
                if line.startswith("DETACHED_DONE:"):
                    state_line = line
                    try:
                        done_rc = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        done_rc = 1
                elif line in ("DETACHED_RUNNING", "DETACHED_EXITED_NO_RC"):
                    state_line = line
                elif line.startswith("DETACHED_TAIL:"):
                    tail_line = line[len("DETACHED_TAIL:") :].strip()

            if tail_line and tail_line != last_tail:
                last_tail = tail_line
                self._log(f"[remote] {tail_line}")

            if done_rc is not None:
                worker_rc = done_rc
                exit_status = "complete" if done_rc == 0 else "failed"
                self._log(f"Remote `hypergan join` exited with rc={done_rc}.")
                break

            if state_line == "DETACHED_EXITED_NO_RC":
                worker_rc = 1
                exit_status = "exited_no_rc"
                self._log("Remote `hypergan join` exited without writing exit code file.")
                break

            _interruptible_sleep(self.poll_seconds)

        elapsed = round(time.monotonic() - t0, 2)
        pull_info = self.pull_artifacts()
        receipt = self._load_local_receipt()
        if worker_rc is None:
            worker_rc = 0 if (receipt and receipt.get("exit_reason")) else 130

        summary = {
            "schema_version": 1,
            "worker": self.worker_name,
            "run_name": self.run_name,
            "label": self.label,
            "requested_gpu": self.requested_gpu,
            "gpu": self.gpu,
            "cuda_model": self.actual_cuda_model or COLAB_GPU_SPECS[self.gpu]["cuda_model"] or "CPU",
            "local_run_dir": str(self.local_run_dir),
            "status": exit_status,
            "worker_rc": int(worker_rc),
            "elapsed_seconds": elapsed,
            "bootstrap_timings": dict(self.bootstrap_timings),
            "tunnel_stats": self.tunnel.stats(),
            "vm_info": dict(self.vm_info),
            "pull_info": pull_info,
            "receipt": receipt,
            "auth_configured": bool(self._bearer_token),
        }
        _atomic_write_json(self.local_run_dir / "bridge_summary.json", summary)
        return summary

    def _graceful_stop_remote_worker(self) -> None:
        """Send SIGTERM to remote `hypergan join` so preemption flush uploads partial round to Master."""
        if self.tunnel is None or not self.tunnel.check_alive():
            return
        self._log(
            f"Sending graceful SIGTERM to remote worker (waiting up to {self.graceful_stop_seconds:.0f}s "
            "for preemption flush)..."
        )
        sig_sh = (
            f"if [ -f {shlex.quote(self.remote_pid_file)} ]; then "
            f"kill -TERM \"$(cat {shlex.quote(self.remote_pid_file)} 2>/dev/null)\" 2>/dev/null || true; "
            "fi"
        )
        self.tunnel.run_ssh(
            f"bash -lc {shlex.quote(sig_sh)}",
            timeout=15.0,
            allow_shutdown_cancel=False,
            retry_on_disconnect=False,
            log_output=False,
        )
        deadline = time.monotonic() + self.graceful_stop_seconds
        while time.monotonic() < deadline:
            rc, out = self.tunnel.run_ssh(
                f"bash -lc 'test -f {shlex.quote(self.remote_rc_file)} && echo DONE || echo WAIT'",
                timeout=10.0,
                capture=True,
                allow_shutdown_cancel=False,
                retry_on_disconnect=False,
                log_output=False,
            )
            if rc != 0 or "DONE" in out:
                break
            time.sleep(1.5)

    def pull_artifacts(self) -> dict[str, Any] | None:
        """Pull remote `worker_receipt.json`, `worker.log`, and `watchdog.log` into `local_run_dir`."""
        if self.tunnel is None or not self.tunnel.check_alive():
            return None
        tar_local = self.batch_dir / f"{self.run_name}-artifacts.tar.gz"
        rc, err = self.tunnel.download_dir_tarball(self.remote_run_dir, tar_local, timeout=120.0)
        if rc != 0 or not tar_local.is_file():
            self._log(f"Warning: artifact pull-back failed for {self.run_name} (rc={rc}: {err}).")
            return None
        try:
            info = unpack_run_tarball(tar_local, self.local_run_dir)
            self._log(
                f"Pulled artifacts into {self.local_run_dir} "
                f"(files={info['file_count']}, receipt={info['has_worker_receipt']}, log={info['has_worker_log']})."
            )
            return info
        except (tarfile.TarError, ValueError, OSError) as exc:
            self._log(f"Warning: failed to unpack {tar_local}: {exc}")
            return None

    def _load_local_receipt(self) -> dict[str, Any] | None:
        receipt_path = self.local_run_dir / "worker_receipt.json"
        if not receipt_path.is_file():
            return None
        try:
            doc = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                return doc
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def stop(self) -> bool:
        """Close reverse tunnel cleanly and stop the Colab VM (guaranteed idempotent)."""
        if self.tunnel is not None:
            try:
                self.tunnel.stop()
            except Exception as exc:
                self._log(f"Warning: error closing reverse tunnel: {exc}")
            self.tunnel = None

        if not self.alive:
            if self.started_mono is not None and self.stopped_mono is None:
                self.stopped_mono = time.monotonic()
            return True

        self._log(f"Stopping Colab VM {self.worker_name}...")
        rc = 1
        out = ""
        err_msg: str | None = None
        try:
            rc, out = self._colab(["stop", "-s", self.worker_name], timeout=30, capture=True, allow_shutdown_cancel=False)
            if rc != 0:
                err_msg = out.strip()[-300:] if out else f"colab stop exited with rc={rc}"
        except OSError as err:
            err_msg = str(err)

        if rc == 0:
            self.alive = False
            self.registry.unregister(self.worker_name)
            self.stopped_mono = time.monotonic()
            cost = self.cost_summary()
            self._log(
                f"Session released (wall={cost['wall_seconds']}s, "
                f"gpu_hours={cost['gpu_hours']}, est_cu={cost['estimated_cu']})."
            )
            return True

        self.registry.mark_stop_failed(self.worker_name, rc=rc, error=err_msg)
        self._log(
            f"WARNING: Failed to stop Colab VM {self.worker_name} (rc={rc}: {err_msg}); "
            f"session kept tracked as stop_failed (config={self.cfg})."
        )
        return False


# ---------------------------------------------------------------------------
# Multi-worker pool orchestrator
# ---------------------------------------------------------------------------


def execute_federated_workers(
    *,
    workers: int = DEFAULT_WORKERS,
    max_workers: int = HARD_MAX_WORKERS,
    allow_over_cap: bool = False,
    gpu: str = "L4",
    fallback_gpus: str | list[str] | tuple[str, ...] | None = DEFAULT_FALLBACK_GPUS,
    stagger_seconds: float = DEFAULT_STAGGER_SECONDS,
    boot_timeout: int = 260,
    boot_retries: int = 2,
    max_minutes: int = 240,
    idle_grace_minutes: int = 10,
    stall_minutes: int = 30,
    poll_seconds: float = 20.0,
    graceful_stop_seconds: float = 25.0,
    tunnel_check_seconds: float = 5.0,
    master_host: str = DEFAULT_MASTER_HOST,
    master_port: int = DEFAULT_MASTER_PORT,
    remote_port: int | None = None,
    scheme: str = "auto",
    tls_pin: str | None = None,
    token_file: str | Path | None = None,
    wheels_dir: str | Path = DEFAULT_WHEELS_DIR,
    run_prefix: str = "colab-fed",
    label_prefix: str | None = None,
    runs_dir: Path | None = None,
    state_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
    colab_bin: str | None = None,
    ssh_key: str | Path | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    precision: str | None = None,
    data_root: str | None = None,
    sync_every: int | None = None,
    max_round_seconds: float | None = None,
    heartbeat: float | None = None,
    reconnect_max: float = 600.0,
    async_sync: bool | None = None,
    reverse_merge_alpha: float | None = None,
    max_overlap_steps: int | None = None,
    wire_compression: str | None = None,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    trust_remote_config: bool = False,
    dataset: str = "cifar10",
    dataset_prep_cmd: str | None = None,
    cache_uploads: Sequence[Path | str] | None = None,
    wait_master_seconds: float = 15.0,
    skip_master_check: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Launch `workers` Google Colab GPUs and bridge each into the local Federated Master."""
    validate_worker_count(workers, max_workers=max_workers, allow_over_cap=allow_over_cap)
    norm_gpu = normalize_gpu(gpu)
    gpu_candidates = build_gpu_candidates(norm_gpu, fallback_gpus)
    norm_pin = normalize_tls_pin(tls_pin)
    resolved_scheme = resolve_master_scheme(scheme, norm_pin)
    eff_remote_port = int(master_port if remote_port is None else remote_port)
    master_uri = build_master_uri(eff_remote_port, scheme=resolved_scheme)

    bearer_token, token_source = load_bearer_token(token_file=token_file)

    repo_root = Path(repo_root).resolve()
    eff_runs_dir = (runs_dir if runs_dir is not None else repo_root / "runs").resolve()
    eff_state_dir = (state_dir if state_dir is not None else repo_root / "runs" / "colab").resolve()
    eff_colab_bin = resolve_colab_bin(colab_bin)
    eff_wheels_dir = Path(wheels_dir).expanduser().resolve()
    eff_cache_uploads = normalize_cache_uploads(cache_uploads, require_exists=not dry_run)
    priv_key, pub_key = resolve_ssh_key_pair(ssh_key, require_exists=not dry_run)

    clean_prefix = sanitize_name(run_prefix, max_len=48)
    clean_label_prefix = sanitize_name(label_prefix or run_prefix, max_len=36)
    stamp = run_id_stamp()
    batch_dir = eff_state_dir / f"fed-{stamp}"

    join_opts = JoinOptions(
        master_host=master_host,
        master_port=int(master_port),
        remote_port=eff_remote_port,
        scheme=resolved_scheme,
        tls_pin=norm_pin,
        device=device,
        batch_size=batch_size,
        precision=precision,
        data_root=data_root,
        sync_every=sync_every,
        max_round_seconds=max_round_seconds,
        heartbeat=heartbeat,
        reconnect_max=float(reconnect_max),
        async_sync=async_sync,
        reverse_merge_alpha=reverse_merge_alpha,
        max_overlap_steps=max_overlap_steps,
        wire_compression=wire_compression,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        trust_remote_config=bool(trust_remote_config),
        dataset=dataset,
        dataset_prep_cmd=dataset_prep_cmd,
        cache_uploads=tuple(str(p) for p in eff_cache_uploads),
    )

    worker_plan: list[dict[str, Any]] = []
    for idx in range(1, workers + 1):
        w_name = sanitize_name(f"hgfed-{norm_gpu.lower()}-w{idx}-{stamp[-6:]}", max_len=48)
        r_name = sanitize_name(f"{clean_prefix}-w{idx}", max_len=80)
        lbl = f"{clean_label_prefix}-w{idx}"
        worker_plan.append(
            {
                "slot": idx,
                "worker_name": w_name,
                "run_name": r_name,
                "label": lbl,
                "requested_gpu": norm_gpu,
                "gpu_candidates": gpu_candidates,
                "remote_run_dir": f"{REMOTE_RUNS_ROOT}/{r_name}",
                "local_run_dir": str(eff_runs_dir / r_name),
                "join_argv": build_hypergan_join_argv(
                    join_opts,
                    remote_run_dir=f"{REMOTE_RUNS_ROOT}/{r_name}",
                    label=lbl,
                    gpu=norm_gpu,
                ),
            }
        )

    wheel_files = sorted(p.name for p in eff_wheels_dir.glob("*.whl")) if eff_wheels_dir.is_dir() else []

    if dry_run:
        return {
            "schema_version": 1,
            "status": "dry_run",
            "batch_dir": str(batch_dir),
            "runs_dir": str(eff_runs_dir),
            "state_dir": str(eff_state_dir),
            "colab_bin": eff_colab_bin,
            "ssh_priv_key": str(priv_key),
            "ssh_pub_key": str(pub_key),
            "master_local": f"{master_host}:{master_port}",
            "master_uri_remote": master_uri,
            "tls_pin_configured": norm_pin is not None,
            "auth_configured": bearer_token is not None,
            "auth_source": token_source,
            "wheels_dir": str(eff_wheels_dir),
            "wheel_files": wheel_files,
            "cache_uploads": [str(p) for p in eff_cache_uploads],
            "max_minutes": int(max_minutes),
            "stagger_seconds": float(stagger_seconds),
            "workers": worker_plan,
        }

    if not eff_wheels_dir.is_dir() or not wheel_files:
        raise FileNotFoundError(
            f"No *.whl files found under --wheels-dir={eff_wheels_dir}; build or provide HyperGAN/ParticleGAN wheels first."
        )

    if not skip_master_check:
        if not check_master_reachable(master_host, int(master_port), wait_seconds=wait_master_seconds):
            raise RuntimeError(
                f"Local HyperGAN Federated Master is not reachable at {master_host}:{master_port} "
                f"(waited {wait_master_seconds:.1f}s). Start Master first or pass --skip-master-check."
            )

    eff_runs_dir.mkdir(parents=True, exist_ok=True)
    eff_state_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    _GLOBAL_REGISTRY.colab_bin = eff_colab_bin
    _GLOBAL_REGISTRY.state_dir = eff_state_dir

    cache_tar_path: Path | None = None
    cache_bundle_meta: dict[str, Any] | None = None
    if eff_cache_uploads:
        cache_tar_path = batch_dir / f"hgfed-cache-{stamp}.tar"
        cache_bundle_meta = build_cache_bundle_tar(eff_cache_uploads, cache_tar_path)

    _atomic_write_json(
        batch_dir / "plan.json",
        {
            "created_at": utc_stamp(),
            "master_local": f"{master_host}:{master_port}",
            "master_uri_remote": master_uri,
            "tls_pin_configured": norm_pin is not None,
            "auth_configured": bearer_token is not None,
            "wheels_dir": str(eff_wheels_dir),
            "wheel_files": wheel_files,
            "cache_uploads": [str(p) for p in eff_cache_uploads],
            "cache_bundle": cache_bundle_meta,
            "workers": worker_plan,
        },
    )

    results_lock = threading.Lock()
    results: list[dict[str, Any]] = []
    worker_costs: list[dict[str, Any]] = []
    worker_errors: list[dict[str, Any]] = []

    def _run_slot(slot_idx: int, spec: dict[str, Any]) -> None:
        if _shutdown_requested():
            return
        if slot_idx > 0 and stagger_seconds > 0:
            if _interruptible_sleep(slot_idx * stagger_seconds):
                return
        worker = ColabFederatedWorker(
            worker_name=spec["worker_name"],
            run_name=spec["run_name"],
            label=spec["label"],
            gpu=norm_gpu,
            fallback_gpus=fallback_gpus,
            batch_dir=batch_dir,
            state_dir=eff_state_dir,
            runs_dir=eff_runs_dir,
            wheels_dir=eff_wheels_dir,
            ssh_priv_key=priv_key,
            ssh_pub_key=pub_key,
            join_opts=join_opts,
            bearer_token=bearer_token,
            colab_bin=eff_colab_bin,
            boot_timeout=boot_timeout,
            boot_retries=boot_retries,
            max_minutes=max_minutes,
            idle_grace_minutes=idle_grace_minutes,
            stall_minutes=stall_minutes,
            poll_seconds=poll_seconds,
            graceful_stop_seconds=graceful_stop_seconds,
            tunnel_check_seconds=tunnel_check_seconds,
            cache_tar_path=cache_tar_path,
        )
        try:
            worker.start()
            res = worker.launch_and_monitor()
            with results_lock:
                results.append(res)
        except Exception as exc:
            safe_err = redact_secrets(str(exc), (bearer_token,) if bearer_token else ())
            if not _shutdown_requested():
                worker._log(f"Worker slot failed: {safe_err}")
                with results_lock:
                    worker_errors.append(
                        {
                            "worker": spec["worker_name"],
                            "run_name": spec["run_name"],
                            "gpu": worker.gpu,
                            "error": safe_err,
                        }
                    )
        finally:
            worker.stop()
            with results_lock:
                worker_costs.append(worker.cost_summary())

    pool = ThreadPoolExecutor(max_workers=len(worker_plan))
    futs: list[Any] = []
    try:
        futs = [pool.submit(_run_slot, i, spec) for i, spec in enumerate(worker_plan)]
        for fut in as_completed(futs):
            fut.result()
    except BaseException:
        _request_shutdown()
        for fut in futs:
            fut.cancel()
        raise
    finally:
        if _shutdown_requested():
            _request_shutdown()
        pool.shutdown(wait=True, cancel_futures=_shutdown_requested())
        if cache_tar_path is not None and cache_tar_path.exists():
            cache_tar_path.unlink(missing_ok=True)
        if _shutdown_requested():
            _GLOBAL_REGISTRY.stop_all()

    total_wall = round(sum(c["wall_seconds"] for c in worker_costs), 2)
    total_gpu_hours = round(sum(c["gpu_hours"] for c in worker_costs), 4)
    total_cu = round(sum(c["estimated_cu"] for c in worker_costs), 4)
    all_ok = (
        len(results) == len(worker_plan)
        and not worker_errors
        and all(r.get("worker_rc") == 0 for r in results)
    )
    if _shutdown_requested():
        status = "interrupted"
    elif all_ok:
        status = "complete"
    else:
        status = "partial_or_failed"

    summary = {
        "schema_version": 1,
        "completed_at": utc_stamp(),
        "status": status,
        "batch_dir": str(batch_dir),
        "runs_dir": str(eff_runs_dir),
        "master_local": f"{master_host}:{master_port}",
        "master_uri_remote": master_uri,
        "auth_configured": bearer_token is not None,
        "results": results,
        "worker_errors": worker_errors,
        "workers_cost": worker_costs,
        "total_wall_seconds": total_wall,
        "total_gpu_hours": total_gpu_hours,
        "total_estimated_cu": total_cu,
    }
    _atomic_write_json(batch_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI parser & entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Crash-proof Google Colab GPU Federated Worker Bridge for HyperGAN "
            "(OpenSSH ControlMaster -R tunnel + auto-reconnect + VM watchdog)."
        )
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of Colab GPU workers to launch (default {DEFAULT_WORKERS}, hard cap {HARD_MAX_WORKERS})",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=HARD_MAX_WORKERS,
        help=f"Hard concurrent VM ceiling (default {HARD_MAX_WORKERS}; refuses > {HARD_MAX_WORKERS} unless --allow-over-cap)",
    )
    parser.add_argument(
        "--allow-over-cap",
        action="store_true",
        help=f"Explicitly override the hard {HARD_MAX_WORKERS}-GPU safety cap",
    )
    parser.add_argument(
        "--gpu",
        default="L4",
        help="Requested Colab accelerator: cpu, T4, L4 (default), G4, A100, H100",
    )
    parser.add_argument(
        "--fallback-gpus",
        "--fallback-gpu",
        dest="fallback_gpus",
        default=DEFAULT_FALLBACK_GPUS,
        help=f"Ordered comma-separated fallback GPU list on HTTP 503 allocation failures (default: {DEFAULT_FALLBACK_GPUS})",
    )
    parser.add_argument(
        "--stagger-seconds",
        type=float,
        default=DEFAULT_STAGGER_SECONDS,
        help=f"Stagger delay between parallel VM boots (default: {DEFAULT_STAGGER_SECONDS}s)",
    )
    parser.add_argument("--boot-timeout", type=int, default=260, help="Hard timeout per `colab new` attempt (seconds)")
    parser.add_argument("--boot-retries", type=int, default=2, help="Retries per candidate GPU on transient errors")
    parser.add_argument("--max-minutes", type=int, default=240, help="Hard VM-side watchdog wall-clock cap (minutes)")
    parser.add_argument(
        "--idle-grace-minutes",
        type=int,
        default=10,
        help="VM watchdog self-unassign grace after worker exit if controller disconnects (minutes)",
    )
    parser.add_argument(
        "--stall-minutes",
        type=int,
        default=30,
        help="VM watchdog self-unassign timeout if worker logs/receipt stall (minutes)",
    )
    parser.add_argument("--poll-seconds", type=float, default=20.0, help="Remote heartbeat + telemetry poll interval (seconds)")
    parser.add_argument(
        "--graceful-stop-seconds",
        type=float,
        default=25.0,
        help="Graceful SIGTERM wait window for remote preemption flush on Ctrl-C (seconds)",
    )
    parser.add_argument(
        "--tunnel-check-seconds",
        type=float,
        default=5.0,
        help="ControlMaster local health-check interval for auto-reconnect supervisor (seconds)",
    )

    # Local Master & reverse tunnel options
    parser.add_argument("--master-host", default=DEFAULT_MASTER_HOST, help="Local Federated Master host (default: 127.0.0.1)")
    parser.add_argument("--master-port", type=int, default=DEFAULT_MASTER_PORT, help="Local Federated Master port (default: 29600)")
    parser.add_argument(
        "--remote-port",
        type=int,
        default=None,
        help="Loopback port bound inside Colab VM by `-R` (default: matches --master-port)",
    )
    parser.add_argument(
        "--scheme",
        choices=("auto", "tls", "tcp"),
        default="auto",
        help="Master URI scheme on Colab: auto (tls if --pin set else tcp), tls, or tcp",
    )
    parser.add_argument(
        "--pin",
        "--fed-tls-pin",
        dest="tls_pin",
        default=None,
        metavar="sha256:HEX",
        help="Expected Master TLS certificate DER SHA-256 pin ('sha256:<64hex>' or bare 64hex)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help=f"Local file containing federated bearer token (fallback: {DEFAULT_TOKEN_ENV} env var; never passed in argv)",
    )
    parser.add_argument(
        "--wait-master-seconds",
        type=float,
        default=15.0,
        help="Wait up to N seconds for local Master port to accept connections before booting VMs (default: 15s)",
    )
    parser.add_argument(
        "--skip-master-check",
        action="store_true",
        help="Skip preflight TCP reachability check on --master-host:--master-port",
    )

    # Bootstrap & paths
    parser.add_argument(
        "--wheels-dir",
        type=Path,
        default=Path(DEFAULT_WHEELS_DIR),
        help=f"Local directory containing HyperGAN/ParticleGAN/HNDL *.whl files (default: {DEFAULT_WHEELS_DIR})",
    )
    parser.add_argument("--dataset", default="cifar10", help="Dataset to pre-stage on Colab VM: cifar10 (default) or none")
    parser.add_argument(
        "--cache-upload",
        action="append",
        dest="cache_uploads",
        default=[],
        type=Path,
        help=(
            "Repeatable local file or directory path (symlinks dereferenced, basename preserved) "
            "to upload and extract into ~/.hypergan/cache/ on each Colab VM (e.g. pretrained weights/source)"
        ),
    )
    parser.add_argument("--dataset-prep-cmd", default=None, help="Optional extra shell command run once per VM to prepare data")
    parser.add_argument("--run-prefix", default="colab-fed", help="Local run directory prefix under --runs-dir (default: colab-fed)")
    parser.add_argument("--label-prefix", default=None, help="Worker label prefix shown on Master (default: --run-prefix)")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="HyperGAN repository root")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Local destination runs directory (default: <root>/runs)")
    parser.add_argument("--state-dir", type=Path, default=None, help="Colab session state directory (default: <root>/runs/colab)")
    parser.add_argument("--colab-bin", default=None, help="Path to google-colab-cli binary (default: auto-detect)")
    parser.add_argument("--ssh-key", type=Path, default=None, help="SSH key path for Colab ProxyCommand (default: ~/.ssh/id_ed25519)")

    # `hypergan join` forwarded flags
    parser.add_argument("--device", default=None, help="Remote worker --device override (default: cuda:0, or cpu if --gpu cpu)")
    parser.add_argument("--batch-size", type=int, default=None, help="Worker-local --batch-size override")
    parser.add_argument("--precision", default=None, help="Worker-local --precision override (float32 or bf16_channels_last)")
    parser.add_argument("--data-root", default=None, help="Remote dataset path override forwarded as --data-root")
    parser.add_argument("--sync-every", type=int, default=None, help="Override --sync-every steps per round")
    parser.add_argument("--max-round-seconds", type=float, default=None, help="Override --max-round-seconds wall cap per round")
    parser.add_argument("--heartbeat", type=float, default=None, help="Override --heartbeat interval (seconds)")
    parser.add_argument(
        "--reconnect-max",
        type=float,
        default=600.0,
        help="Forwarded --reconnect-max seconds for `hypergan join` (default: 600s for transparent tunnel reconnects)",
    )
    parser.add_argument(
        "--async-sync",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable zero-stall async sync overlap on Colab workers (default: inherit Master policy)",
    )
    parser.add_argument("--reverse-merge-alpha", type=float, default=None, help="Forwarded --reverse-merge-alpha")
    parser.add_argument("--max-overlap-steps", type=int, default=None, help="Forwarded --max-overlap-steps")
    parser.add_argument(
        "--wire-compression",
        choices=("none", "auto", "zstd", "zlib"),
        default=None,
        help="Forwarded --wire-compression codec (default: inherit Master policy)",
    )
    parser.add_argument("--max-seconds", type=float, default=None, help="Forwarded --max-seconds wall budget for `hypergan join`")
    parser.add_argument("--stop-after-steps", type=int, default=None, help="Forwarded --stop-after-steps local step ceiling")
    parser.add_argument("--trust-remote-config", action="store_true", help="Forward --trust-remote-config to `hypergan join`")
    parser.add_argument("--dry-run", "--plan-only", dest="dry_run", action="store_true", help="Print plan JSON without booting VMs")
    return parser


def main(argv: list[str] | None = None) -> int:
    _reset_shutdown_state()
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = signal.getsignal(signal.SIGINT) if is_main_thread else None
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main_thread else None

    def _handle_signal(signum: int, _frame: Any) -> None:
        global _SHUTDOWN_REQUESTED, _SHUTDOWN_SIGNAL
        first = not _SHUTDOWN_REQUESTED
        _SHUTDOWN_REQUESTED = True
        if _SHUTDOWN_SIGNAL is None:
            _SHUTDOWN_SIGNAL = signum
        if first:
            raise KeyboardInterrupt(f"Received signal {signum}")

    if is_main_thread:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        args = build_parser().parse_args(argv)
        summary = execute_federated_workers(
            workers=args.workers,
            max_workers=args.max_workers,
            allow_over_cap=args.allow_over_cap,
            gpu=args.gpu,
            fallback_gpus=args.fallback_gpus,
            stagger_seconds=args.stagger_seconds,
            boot_timeout=args.boot_timeout,
            boot_retries=args.boot_retries,
            max_minutes=args.max_minutes,
            idle_grace_minutes=args.idle_grace_minutes,
            stall_minutes=args.stall_minutes,
            poll_seconds=args.poll_seconds,
            graceful_stop_seconds=args.graceful_stop_seconds,
            tunnel_check_seconds=args.tunnel_check_seconds,
            master_host=args.master_host,
            master_port=args.master_port,
            remote_port=args.remote_port,
            scheme=args.scheme,
            tls_pin=args.tls_pin,
            token_file=args.token_file,
            wheels_dir=args.wheels_dir,
            run_prefix=args.run_prefix,
            label_prefix=args.label_prefix,
            runs_dir=args.runs_dir,
            state_dir=args.state_dir,
            repo_root=args.root,
            colab_bin=args.colab_bin,
            ssh_key=args.ssh_key,
            device=args.device,
            batch_size=args.batch_size,
            precision=args.precision,
            data_root=args.data_root,
            sync_every=args.sync_every,
            max_round_seconds=args.max_round_seconds,
            heartbeat=args.heartbeat,
            reconnect_max=args.reconnect_max,
            async_sync=args.async_sync,
            reverse_merge_alpha=args.reverse_merge_alpha,
            max_overlap_steps=args.max_overlap_steps,
            wire_compression=args.wire_compression,
            max_seconds=args.max_seconds,
            stop_after_steps=args.stop_after_steps,
            trust_remote_config=args.trust_remote_config,
            dataset=args.dataset,
            dataset_prep_cmd=args.dataset_prep_cmd,
            cache_uploads=args.cache_uploads,
            wait_master_seconds=args.wait_master_seconds,
            skip_master_check=args.skip_master_check,
            dry_run=args.dry_run,
        )
        print(json.dumps(summary, indent=2))
        if summary.get("status") in ("dry_run", "complete"):
            return 0
        if summary.get("status") == "interrupted":
            sig = _SHUTDOWN_SIGNAL if _SHUTDOWN_SIGNAL is not None else int(signal.SIGINT)
            return 128 + int(sig)
        return 1
    except KeyboardInterrupt:
        sig = _SHUTDOWN_SIGNAL if _SHUTDOWN_SIGNAL is not None else int(signal.SIGINT)
        _request_shutdown(sig)
        print(
            f"\n[colab_fed_worker] Received signal {sig}; releasing all active Colab VMs...",
            file=sys.stderr,
            flush=True,
        )
        return 128 + int(sig)
    finally:
        if _shutdown_requested():
            _request_shutdown()
            _GLOBAL_REGISTRY.stop_all()
        if is_main_thread:
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
