"""Torch-free configuration and schema validation for federated training.

Importing this module must never load PyTorch, NumPy, or ParticleGAN so
HyperGAN's lightweight CLI and schema introspection remain fast and dependency-free.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import os
import re
from typing import Any, Literal, Mapping

ROLES: tuple[str, ...] = ("master", "worker", "local")
MERGE_RULES: tuple[str, ...] = ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco")
STALENESS_MODES: tuple[str, ...] = ("constant", "polynomial", "hinge")
OPT_SYNC_MODES: tuple[str, ...] = ("merge", "moments_only", "master", "local")
EMA_MODES: tuple[str, ...] = ("master", "merge")
WIRE_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")
STOP_ON_MODES: tuple[str, ...] = ("effective_steps", "master_steps")
STEP_SCALE_MODES: tuple[str, ...] = ("auto", "linear", "sqrt", "none")
QUORUM_AGGREGATORS: tuple[str, ...] = ("mean", "trimmed_mean")
TLS_MODES: tuple[str, ...] = ("off", "auto", "cert")
WIRE_COMPRESSIONS: tuple[str, ...] = ("none", "auto", "zstd", "zlib")
TRANSPORTS: tuple[str, ...] = ("tcp", "quic", "dual")
FEDERATED_LAUNCH_KEYS: tuple[str, ...] = (
    "role",
    "bind",
    "master",
    "token",
    "islands",
    "node_id",
    "connect_timeout",
    "sync_timeout",
    "max_payload_bytes",
    "fail_on_worker_error",
    "heartbeat_interval",
    "worker_lease_seconds",
    "reconnect_max_seconds",
    "reconnect_max_backoff",
    "preemption_flush_timeout",
    "min_flush_steps",
    "max_snapshot_lag",
    "max_connections",
    "max_concurrent_transfers",
    "label",
    "tls",
    "tls_cert",
    "tls_key",
    "tls_pin",
    "delta_reply_ring_size",
    "wire_compression",
    "transport",
    "quic_streams",
    "quic_fallback",
)

DEFAULT_MASTER_BIND = "0.0.0.0:29600"
DEFAULT_LOCAL_BIND = "127.0.0.1:0"
DEFAULT_TOKEN_ENV = "HYPERGAN_FED_TOKEN"

_REGISTERED_MERGE_RULES: set[str] = set()
_PORT_RE = re.compile(r"^-?[0-9]+$")
_GPU_TOKEN_RE = re.compile(r"^(?:cuda:|gpu)?(0|[1-9][0-9]*)$")
_TLS_PIN_RE = re.compile(r"^sha256:[0-9a-fA-F]{64}$", re.IGNORECASE)


def register_federated_merge_rule_name(name: str) -> None:
    """Register a custom federated merge rule name for config validation."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Federated merge rule name must be a non-empty string without leading or trailing whitespace")
    _REGISTERED_MERGE_RULES.add(name)


def registered_federated_merge_rule_names() -> frozenset[str]:
    """Return the currently registered custom federated merge rule names."""
    return frozenset(_REGISTERED_MERGE_RULES)


def default_outer_momentum(merge_rule: str) -> float:
    """Return the default outer momentum for ``merge_rule``.

    ``quorum_diloco`` defaults to ``0.0`` (Quorum Delta-SGD) so adversarial GAN
    minimax saddle points do not overshoot when workers come and go; callers can
    still opt into Nesterov momentum explicitly via ``outer_momentum``.
    ``delayed_nesterov`` and other rules default to ``0.9``.
    """
    return 0.0 if merge_rule == "quorum_diloco" else 0.9


@dataclass(frozen=True, kw_only=True)
class AcceptedSyncGoal:
    """Optional stopping rule for a host running an EmbeddedMaster.

    Use absolute counters across resumes. Each accepted worker delta counts
    once, regardless of the number of local steps it represents.
    """

    min_master_steps: int
    min_accepted_syncs: int
    max_master_steps: int

    def __post_init__(self) -> None:
        _check_int(self.min_master_steps, "min_master_steps", minimum=0)
        _check_int(self.min_accepted_syncs, "min_accepted_syncs", minimum=0)
        _check_int(self.max_master_steps, "max_master_steps", minimum=1)
        if self.max_master_steps < self.min_master_steps:
            raise ValueError("max_master_steps must be at least min_master_steps")

    def stop_reason(self, status: Mapping[str, Any]) -> Literal["target_met", "max_master_steps"] | None:
        """Check master.status() after restore and after each committed step.

        None means continue. Only target_met satisfies both minima. Reaching
        max_master_steps with too few accepted syncs is a bounded fallback.
        """
        step = _check_int(status.get("master_step"), "master_step", minimum=0)
        accepted = _check_int(status.get("accepted_syncs"), "accepted_syncs", minimum=0)
        if step >= self.min_master_steps and accepted >= self.min_accepted_syncs:
            return "target_met"
        if step >= self.max_master_steps:
            return "max_master_steps"
        return None


@dataclass(frozen=True)
class FederatedConfig:
    """Resolved configuration for hierarchical asynchronous federated training."""

    role: str = "master"
    bind: str | None = None
    master: str | None = None
    token: str | None = None
    islands: tuple[str, ...] = ()
    node_id: int | None = None
    warmup_steps: int = 0
    sync_every_steps: int = 100
    stagger_offset: int = 0
    cooldown_steps: int = 0
    stop_on: str = "effective_steps"
    merge_rule: str = "delta_sgd"
    outer_lr: float = 0.5
    outer_momentum: float | None = None
    mix_alpha: float = 0.25
    staleness_decay: str = "polynomial"
    staleness_exponent: float = 0.5
    staleness_hinge: int = 2
    quorum: int = 1
    quorum_grace_seconds: float = 5.0
    sync_optimizer_state: str = "merge"
    ema_mode: str = "master"
    wire_dtype: str = "float32"
    max_delta_norm: float = 0.0
    step_scale_deltas: bool = True
    connect_timeout: float = 30.0
    sync_timeout: float = 120.0
    max_payload_bytes: int = 2 * 1024 * 1024 * 1024
    fail_on_worker_error: bool = False
    # Swarm resilience & connection management
    heartbeat_interval: float = 10.0
    worker_lease_seconds: float = 45.0
    reconnect_max_seconds: float = 600.0
    reconnect_max_backoff: float = 30.0
    preemption_flush_timeout: float = 20.0
    min_flush_steps: int = 5
    max_snapshot_lag: int = 25
    max_connections: int = 256
    max_concurrent_transfers: int = 4
    label: str | None = None
    # Heterogeneity & outlier guards
    max_round_seconds: float = 0.0
    min_round_steps: int = 5
    step_scale_mode: str = "auto"
    allow_heterogeneous_batch_size: bool = True
    allow_heterogeneous_precision: bool = True
    strict_config_parity: bool = False
    outlier_mad_sigma: float = 5.0
    outlier_soft_sigma: float = 3.5
    max_gp_spike_ratio: float = 20.0
    worker_strike_limit: int = 3
    quorum_aggregator: str = "mean"
    # TLS & wire transport
    tls: str | None = None
    tls_cert: str | None = None
    tls_key: str | None = None
    tls_pin: str | None = None
    # Async sync overlap, reverse-merge, directional quorum guards, and QUIC/compression
    async_sync: bool = False
    reverse_merge_alpha: float = 1.0
    max_overlap_steps: int = 0
    quorum_cosine_min: float = -0.25
    quorum_min_trimmed: int = 3
    quorum_grace_adaptive: bool = False
    delta_reply_ring_size: int = 16
    wire_compression: str = "none"
    transport: str = "tcp"
    quic_streams: int = 4
    quic_fallback: bool = True

    def __post_init__(self) -> None:
        if self.outer_momentum is None:
            object.__setattr__(self, "outer_momentum", default_outer_momentum(self.merge_rule))
        if self.tls is None:
            default_tls = "auto" if self.transport in ("quic", "dual") else "off"
            object.__setattr__(self, "tls", default_tls)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation of all fields."""
        return {
            "role": self.role,
            "bind": self.bind,
            "master": self.master,
            "token": self.token,
            "islands": list(self.islands),
            "node_id": self.node_id,
            "warmup_steps": self.warmup_steps,
            "sync_every_steps": self.sync_every_steps,
            "stagger_offset": self.stagger_offset,
            "cooldown_steps": self.cooldown_steps,
            "stop_on": self.stop_on,
            "merge_rule": self.merge_rule,
            "outer_lr": self.outer_lr,
            "outer_momentum": self.outer_momentum,
            "mix_alpha": self.mix_alpha,
            "staleness_decay": self.staleness_decay,
            "staleness_exponent": self.staleness_exponent,
            "staleness_hinge": self.staleness_hinge,
            "quorum": self.quorum,
            "quorum_grace_seconds": self.quorum_grace_seconds,
            "sync_optimizer_state": self.sync_optimizer_state,
            "ema_mode": self.ema_mode,
            "wire_dtype": self.wire_dtype,
            "max_delta_norm": self.max_delta_norm,
            "step_scale_deltas": self.step_scale_deltas,
            "connect_timeout": self.connect_timeout,
            "sync_timeout": self.sync_timeout,
            "max_payload_bytes": self.max_payload_bytes,
            "fail_on_worker_error": self.fail_on_worker_error,
            "heartbeat_interval": self.heartbeat_interval,
            "worker_lease_seconds": self.worker_lease_seconds,
            "reconnect_max_seconds": self.reconnect_max_seconds,
            "reconnect_max_backoff": self.reconnect_max_backoff,
            "preemption_flush_timeout": self.preemption_flush_timeout,
            "min_flush_steps": self.min_flush_steps,
            "max_snapshot_lag": self.max_snapshot_lag,
            "max_connections": self.max_connections,
            "max_concurrent_transfers": self.max_concurrent_transfers,
            "label": self.label,
            "max_round_seconds": self.max_round_seconds,
            "min_round_steps": self.min_round_steps,
            "step_scale_mode": self.step_scale_mode,
            "allow_heterogeneous_batch_size": self.allow_heterogeneous_batch_size,
            "allow_heterogeneous_precision": self.allow_heterogeneous_precision,
            "strict_config_parity": self.strict_config_parity,
            "outlier_mad_sigma": self.outlier_mad_sigma,
            "outlier_soft_sigma": self.outlier_soft_sigma,
            "max_gp_spike_ratio": self.max_gp_spike_ratio,
            "worker_strike_limit": self.worker_strike_limit,
            "quorum_aggregator": self.quorum_aggregator,
            "tls": self.tls,
            "tls_cert": self.tls_cert,
            "tls_key": self.tls_key,
            "tls_pin": self.tls_pin,
            "async_sync": self.async_sync,
            "reverse_merge_alpha": self.reverse_merge_alpha,
            "max_overlap_steps": self.max_overlap_steps,
            "quorum_cosine_min": self.quorum_cosine_min,
            "quorum_min_trimmed": self.quorum_min_trimmed,
            "quorum_grace_adaptive": self.quorum_grace_adaptive,
            "delta_reply_ring_size": self.delta_reply_ring_size,
            "wire_compression": self.wire_compression,
            "transport": self.transport,
            "quic_streams": self.quic_streams,
            "quic_fallback": self.quic_fallback,
        }

    def numerical_dict(self) -> dict[str, Any]:
        """Return only numerical/protocol fields, excluding FEDERATED_LAUNCH_KEYS."""
        launch = set(FEDERATED_LAUNCH_KEYS)
        return {key: value for key, value in self.to_dict().items() if key not in launch}

    def non_secret_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of all fields with secret bearer tokens omitted."""
        data = self.to_dict()
        data.pop("token", None)
        return data


FEDERATED_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(FederatedConfig))
_FEDERATED_FIELD_SET: frozenset[str] = frozenset(FEDERATED_FIELDS)
_DEFAULT = FederatedConfig()


def _check_int(value: Any, name: str, *, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        kind = "positive integer" if minimum == 1 else (
            "non-negative integer" if minimum == 0 else f"integer >= {minimum}"
        )
        raise ValueError(f"{name} must be a {kind}")
    return value


def _check_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        num = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number")
    if min_value is not None:
        if min_inclusive and num < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
        if not min_inclusive and num <= min_value:
            raise ValueError(f"{name} must be > {min_value}")
    if max_value is not None:
        if max_inclusive and num > max_value:
            raise ValueError(f"{name} must be <= {max_value}")
        if not max_inclusive and num >= max_value:
            raise ValueError(f"{name} must be < {max_value}")
    return num


def _check_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be boolean")
    return value


def _check_choice(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
    return value


def _validate_host_port(addr: str, name: str, *, min_port: int, expected_fmt: str) -> str:
    if not isinstance(addr, str) or not addr:
        raise ValueError(f"{name} must be a non-empty string formatted as {expected_fmt}")
    if any(ch.isspace() for ch in addr):
        raise ValueError(f"{name} must not contain whitespace: {addr!r}")
    if addr.startswith("["):
        closing = addr.find("]")
        if closing == -1 or closing + 1 >= len(addr) or addr[closing + 1] != ":":
            raise ValueError(f"{name} must be formatted as {expected_fmt}")
        host = addr[1:closing]
        port_str = addr[closing + 2 :]
    else:
        if ":" not in addr:
            raise ValueError(f"{name} must be formatted as {expected_fmt}")
        host, port_str = addr.rsplit(":", 1)
        if ":" in host:
            raise ValueError(f"{name} IPv6 host must be enclosed in brackets, e.g. [::1]:29600")
    if not host:
        raise ValueError(f"{name} must have a non-empty host")
    if "/" in host:
        raise ValueError(f"{name} host must not contain '/': {host!r}")
    if not _PORT_RE.fullmatch(port_str):
        raise ValueError(f"{name} port must be an integer: {port_str!r}")
    port = int(port_str)
    if port < min_port or port > 65535:
        raise ValueError(f"{name} port must be between {min_port} and 65535: {port}")
    return addr


def _validate_bind(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("federated.bind must be a non-empty string formatted as <host>:<port>")
    if "://" in value:
        raise ValueError("federated.bind must be formatted as <host>:<port> (without a URI scheme)")
    return _validate_host_port(value, "federated.bind", min_port=0, expected_fmt="<host>:<port>")


def _validate_tls_pin(value: Any, name: str = "federated.tls_pin") -> str:
    if not isinstance(value, str) or not _TLS_PIN_RE.fullmatch(value):
        raise ValueError(
            f"{name} must be formatted as 'sha256:<64 hex characters>', got {value!r}"
        )
    return value.lower()


def _validate_master_uri(value: Any) -> str:
    expected = (
        "tcp://<host>:<port>, tls://<host>:<port>[?pin=sha256:<64hex>], "
        "or quic://<host>:<port>[?pin=sha256:<64hex>]"
    )
    if not isinstance(value, str) or not value:
        raise ValueError(f"federated.master must be a non-empty string formatted as {expected}")
    if any(ch.isspace() for ch in value):
        raise ValueError(f"federated.master must not contain whitespace: {value!r}")
    if value.startswith("tcp://"):
        remainder = value[len("tcp://") :]
        if "?" in remainder:
            raise ValueError(
                "federated.master tcp:// URI must not include a query string (use tls:// or quic:// for ?pin=)"
            )
        _validate_host_port(remainder, "federated.master", min_port=1, expected_fmt="tcp://<host>:<port>")
        return value
    for scheme in ("tls", "quic"):
        prefix = f"{scheme}://"
        if value.startswith(prefix):
            remainder = value[len(prefix) :]
            if "#" in remainder:
                raise ValueError(f"federated.master must not contain fragment '#': {value!r}")
            fmt = f"{scheme}://<host>:<port>[?pin=sha256:<64hex>]"
            if "?" in remainder:
                addr_part, query = remainder.split("?", 1)
                _validate_host_port(
                    addr_part,
                    "federated.master",
                    min_port=1,
                    expected_fmt=fmt,
                )
                if not query or "&" in query or "?" in query or "/" in query or "=" not in query:
                    raise ValueError(
                        f"federated.master {scheme}:// query must be '?pin=sha256:<64hex>', got {query!r}"
                    )
                key, pin_val = query.split("=", 1)
                if key != "pin":
                    raise ValueError(
                        f"federated.master {scheme}:// only supports the 'pin' query parameter, got {key!r}"
                    )
                norm_pin = _validate_tls_pin(pin_val, "federated.master pin")
                return f"{scheme}://{addr_part}?pin={norm_pin}"
            _validate_host_port(
                remainder,
                "federated.master",
                min_port=1,
                expected_fmt=fmt,
            )
            return value
    raise ValueError(f"federated.master must be formatted as {expected}")


def _normalize_device_token(token: Any, location: str) -> str:
    if not isinstance(token, str):
        raise ValueError(f"{location}: device token must be a string, got {type(token).__name__}")
    cleaned = token.strip().lower()
    if not cleaned:
        raise ValueError(f"{location}: empty device token in island specification")
    if cleaned == "cpu":
        return "cpu"
    match = _GPU_TOKEN_RE.fullmatch(cleaned)
    if match:
        return match.group(1)
    raise ValueError(
        f"{location}: invalid device token {token!r}; expected 'cpu' or a non-negative GPU index (e.g. '0', 'cuda:0', 'gpu0')"
    )


def _normalize_island_entry(entry: Any, location: str) -> str:
    if not isinstance(entry, str):
        raise ValueError(f"{location}: island entry must be a string, got {type(entry).__name__}")
    stripped = entry.strip()
    if not stripped:
        raise ValueError(f"{location}: island specification cannot be empty")
    if ";" in stripped:
        raise ValueError(f"{location}: individual island entry {entry!r} must not contain ';'")
    tokens = [_normalize_device_token(part, location) for part in stripped.split(",")]
    has_cpu = any(token == "cpu" for token in tokens)
    has_gpu = any(token != "cpu" for token in tokens)
    if has_cpu and has_gpu:
        raise ValueError(f"{location}: cannot mix 'cpu' and GPU devices within the same island ({entry!r})")
    if has_gpu and len(set(tokens)) != len(tokens):
        raise ValueError(f"{location}: duplicate GPU device within the same island ({entry!r})")
    return ",".join(tokens)


def parse_island_spec(
    devices: str | list[str] | None,
    fed_islands: str | list[str] | tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Parse local federated island device topology from devices or explicit fed_islands.

    When ``fed_islands`` is provided and non-empty it takes precedence over ``devices``:
      - ``parse_island_spec("0,1", None) -> ("0", "1")``
      - ``parse_island_spec(None, "0,1;2,3") -> ("0,1", "2,3")``
      - ``parse_island_spec(None, "cpu;cpu") -> ("cpu", "cpu")``

    Rejects fewer than 2 islands when building a local federated topology.
    """
    use_fed_islands = False
    if fed_islands is not None:
        if isinstance(fed_islands, str):
            if fed_islands != "":
                use_fed_islands = True
        elif isinstance(fed_islands, (list, tuple)):
            if len(fed_islands) > 0:
                use_fed_islands = True
        else:
            raise ValueError(
                "federated.islands must be a semicolon-separated string or sequence of island device strings, "
                f"got {type(fed_islands).__name__}"
            )

    islands: list[str] = []
    if use_fed_islands:
        if isinstance(fed_islands, str):
            if not fed_islands.strip():
                raise ValueError("federated.islands cannot be whitespace-only")
            for idx, part in enumerate(fed_islands.split(";")):
                islands.append(_normalize_island_entry(part, f"federated.islands[{idx}]"))
        else:
            assert isinstance(fed_islands, (list, tuple))
            for idx, item in enumerate(fed_islands):
                islands.append(_normalize_island_entry(item, f"federated.islands[{idx}]"))
    elif devices is not None:
        if isinstance(devices, str):
            if devices.strip():
                if ";" in devices:
                    raise ValueError(
                        "devices uses comma-separated device IDs (e.g. '0,1'); "
                        "use federated.islands / --fed-islands for ';' island grouping (e.g. '0,1;2,3')"
                    )
                for idx, part in enumerate(devices.split(",")):
                    islands.append(_normalize_device_token(part, f"devices[{idx}]"))
            elif devices != "":
                raise ValueError("devices cannot be whitespace-only")
        elif isinstance(devices, (list, tuple)):
            for idx, item in enumerate(devices):
                if not isinstance(item, str):
                    raise ValueError(f"devices[{idx}] must be a string, got {type(item).__name__}")
                if not item.strip():
                    raise ValueError(f"devices[{idx}] cannot be empty")
                if ";" in item:
                    raise ValueError(
                        "devices entries must not contain ';'; use federated.islands / --fed-islands for island grouping"
                    )
                for part in item.split(","):
                    islands.append(_normalize_device_token(part, f"devices[{idx}]"))
        else:
            raise ValueError(f"devices must be a string or list of strings, got {type(devices).__name__}")

    if len(islands) < 2:
        raise ValueError(
            f"Local federated topology requires at least 2 islands (got {len(islands)}); "
            "specify at least 2 devices (e.g. '0,1') or ';'-separated islands (e.g. '0,1;2,3' or 'cpu;cpu')"
        )
    return tuple(islands)


def validate_federated_table(raw: dict) -> dict:
    """Validate and normalize a [federated] table without importing runtime dependencies."""
    if not isinstance(raw, dict) or any(not isinstance(k, str) for k in raw):
        raise ValueError("federated must be a table with string keys")
    unknown = sorted(set(raw) - _FEDERATED_FIELD_SET)
    if unknown:
        raise ValueError(f"Unknown federated field(s): {', '.join(unknown)}")

    role = _check_choice(raw.get("role", _DEFAULT.role), "federated.role", ROLES)

    bind_raw = raw.get("bind", None)
    bind = None if bind_raw is None else _validate_bind(bind_raw)

    master_raw = raw.get("master", None)
    master = None if master_raw is None else _validate_master_uri(master_raw)
    if role == "worker" and master is None:
        raise ValueError(
            "federated.master is required when federated.role == 'worker' "
            "(expected 'tcp://<host>:<port>', 'tls://<host>:<port>', or 'quic://<host>:<port>')"
        )

    token_raw = raw.get("token", None)
    if token_raw is None:
        token = None
    elif not isinstance(token_raw, str) or not token_raw.strip():
        raise ValueError("federated.token must be a non-empty string")
    else:
        token = token_raw

    islands_raw = raw.get("islands", None)
    if islands_raw is None:
        islands: list[str] = []
    elif isinstance(islands_raw, str):
        if not islands_raw.strip():
            raise ValueError("federated.islands must specify at least 2 islands (e.g. '0;1' or '0,1;2,3')")
        islands = list(parse_island_spec(None, islands_raw))
    elif isinstance(islands_raw, (list, tuple)):
        islands = [] if len(islands_raw) == 0 else list(parse_island_spec(None, islands_raw))
    else:
        raise ValueError(
            "federated.islands must be a list/tuple of island device strings or a semicolon-separated string"
        )

    node_id_raw = raw.get("node_id", None)
    node_id = None if node_id_raw is None else _check_int(node_id_raw, "federated.node_id", minimum=1)

    warmup_steps = _check_int(raw.get("warmup_steps", _DEFAULT.warmup_steps), "federated.warmup_steps", minimum=0)
    sync_every_steps = _check_int(
        raw.get("sync_every_steps", _DEFAULT.sync_every_steps), "federated.sync_every_steps", minimum=1
    )
    stagger_offset = _check_int(
        raw.get("stagger_offset", _DEFAULT.stagger_offset), "federated.stagger_offset", minimum=0
    )
    cooldown_steps = _check_int(
        raw.get("cooldown_steps", _DEFAULT.cooldown_steps), "federated.cooldown_steps", minimum=0
    )
    stop_on = _check_choice(raw.get("stop_on", _DEFAULT.stop_on), "federated.stop_on", STOP_ON_MODES)

    merge_rule = raw.get("merge_rule", _DEFAULT.merge_rule)
    if not isinstance(merge_rule, str) or not merge_rule:
        raise ValueError("federated.merge_rule must be a non-empty string")
    if merge_rule not in MERGE_RULES and merge_rule not in _REGISTERED_MERGE_RULES:
        available = sorted(set(MERGE_RULES) | _REGISTERED_MERGE_RULES)
        raise ValueError(f"Unknown federated.merge_rule: {merge_rule!r}; available: {', '.join(available)}")

    outer_lr = _check_float(
        raw.get("outer_lr", _DEFAULT.outer_lr), "federated.outer_lr", min_value=0.0, min_inclusive=False
    )
    default_mu = default_outer_momentum(merge_rule)
    raw_outer_momentum = raw.get("outer_momentum", default_mu)
    if raw_outer_momentum is None:
        raw_outer_momentum = default_mu
    outer_momentum = _check_float(
        raw_outer_momentum,
        "federated.outer_momentum",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=False,
    )
    mix_alpha = _check_float(
        raw.get("mix_alpha", _DEFAULT.mix_alpha),
        "federated.mix_alpha",
        min_value=0.0,
        min_inclusive=False,
        max_value=1.0,
        max_inclusive=True,
    )
    staleness_decay = _check_choice(
        raw.get("staleness_decay", _DEFAULT.staleness_decay), "federated.staleness_decay", STALENESS_MODES
    )
    staleness_exponent = _check_float(
        raw.get("staleness_exponent", _DEFAULT.staleness_exponent),
        "federated.staleness_exponent",
        min_value=0.0,
        min_inclusive=True,
    )
    staleness_hinge = _check_int(
        raw.get("staleness_hinge", _DEFAULT.staleness_hinge), "federated.staleness_hinge", minimum=0
    )
    quorum = _check_int(raw.get("quorum", _DEFAULT.quorum), "federated.quorum", minimum=1)
    quorum_grace_seconds = _check_float(
        raw.get("quorum_grace_seconds", _DEFAULT.quorum_grace_seconds),
        "federated.quorum_grace_seconds",
        min_value=0.0,
        min_inclusive=True,
    )
    sync_optimizer_state = _check_choice(
        raw.get("sync_optimizer_state", _DEFAULT.sync_optimizer_state),
        "federated.sync_optimizer_state",
        OPT_SYNC_MODES,
    )
    ema_mode = _check_choice(raw.get("ema_mode", _DEFAULT.ema_mode), "federated.ema_mode", EMA_MODES)
    wire_dtype = _check_choice(raw.get("wire_dtype", _DEFAULT.wire_dtype), "federated.wire_dtype", WIRE_DTYPES)
    max_delta_norm = _check_float(
        raw.get("max_delta_norm", _DEFAULT.max_delta_norm),
        "federated.max_delta_norm",
        min_value=0.0,
        min_inclusive=True,
    )
    step_scale_deltas = _check_bool(
        raw.get("step_scale_deltas", _DEFAULT.step_scale_deltas), "federated.step_scale_deltas"
    )
    connect_timeout = _check_float(
        raw.get("connect_timeout", _DEFAULT.connect_timeout),
        "federated.connect_timeout",
        min_value=0.0,
        min_inclusive=False,
    )
    sync_timeout = _check_float(
        raw.get("sync_timeout", _DEFAULT.sync_timeout),
        "federated.sync_timeout",
        min_value=0.0,
        min_inclusive=False,
    )
    max_payload_bytes = _check_int(
        raw.get("max_payload_bytes", _DEFAULT.max_payload_bytes), "federated.max_payload_bytes", minimum=1
    )
    fail_on_worker_error = _check_bool(
        raw.get("fail_on_worker_error", _DEFAULT.fail_on_worker_error), "federated.fail_on_worker_error"
    )

    heartbeat_interval = _check_float(
        raw.get("heartbeat_interval", _DEFAULT.heartbeat_interval),
        "federated.heartbeat_interval",
        min_value=0.0,
        min_inclusive=False,
    )
    worker_lease_seconds = _check_float(
        raw.get("worker_lease_seconds", _DEFAULT.worker_lease_seconds),
        "federated.worker_lease_seconds",
        min_value=0.0,
        min_inclusive=False,
    )
    if worker_lease_seconds <= heartbeat_interval:
        raise ValueError(
            f"federated.worker_lease_seconds ({worker_lease_seconds}) must be greater than "
            f"federated.heartbeat_interval ({heartbeat_interval})"
        )
    reconnect_max_seconds = _check_float(
        raw.get("reconnect_max_seconds", _DEFAULT.reconnect_max_seconds),
        "federated.reconnect_max_seconds",
        min_value=0.0,
        min_inclusive=True,
    )
    reconnect_max_backoff = _check_float(
        raw.get("reconnect_max_backoff", _DEFAULT.reconnect_max_backoff),
        "federated.reconnect_max_backoff",
        min_value=0.0,
        min_inclusive=False,
    )
    preemption_flush_timeout = _check_float(
        raw.get("preemption_flush_timeout", _DEFAULT.preemption_flush_timeout),
        "federated.preemption_flush_timeout",
        min_value=0.0,
        min_inclusive=False,
    )
    min_flush_steps = _check_int(
        raw.get("min_flush_steps", _DEFAULT.min_flush_steps), "federated.min_flush_steps", minimum=1
    )
    max_snapshot_lag = _check_int(
        raw.get("max_snapshot_lag", _DEFAULT.max_snapshot_lag), "federated.max_snapshot_lag", minimum=0
    )
    max_connections = _check_int(
        raw.get("max_connections", _DEFAULT.max_connections), "federated.max_connections", minimum=1
    )
    max_concurrent_transfers = _check_int(
        raw.get("max_concurrent_transfers", _DEFAULT.max_concurrent_transfers),
        "federated.max_concurrent_transfers",
        minimum=1,
    )

    label_raw = raw.get("label", None)
    if label_raw is None:
        label: str | None = None
    elif not isinstance(label_raw, str) or not label_raw.strip():
        raise ValueError("federated.label must be a non-empty string")
    else:
        label = label_raw.strip()

    max_round_seconds = _check_float(
        raw.get("max_round_seconds", _DEFAULT.max_round_seconds),
        "federated.max_round_seconds",
        min_value=0.0,
        min_inclusive=True,
    )
    min_round_steps = _check_int(
        raw.get("min_round_steps", _DEFAULT.min_round_steps), "federated.min_round_steps", minimum=1
    )
    step_scale_mode = _check_choice(
        raw.get("step_scale_mode", _DEFAULT.step_scale_mode), "federated.step_scale_mode", STEP_SCALE_MODES
    )
    allow_heterogeneous_batch_size = _check_bool(
        raw.get("allow_heterogeneous_batch_size", _DEFAULT.allow_heterogeneous_batch_size),
        "federated.allow_heterogeneous_batch_size",
    )
    allow_heterogeneous_precision = _check_bool(
        raw.get("allow_heterogeneous_precision", _DEFAULT.allow_heterogeneous_precision),
        "federated.allow_heterogeneous_precision",
    )
    strict_config_parity = _check_bool(
        raw.get("strict_config_parity", _DEFAULT.strict_config_parity),
        "federated.strict_config_parity",
    )
    outlier_mad_sigma = _check_float(
        raw.get("outlier_mad_sigma", _DEFAULT.outlier_mad_sigma),
        "federated.outlier_mad_sigma",
        min_value=0.0,
        min_inclusive=True,
    )
    outlier_soft_sigma = _check_float(
        raw.get("outlier_soft_sigma", _DEFAULT.outlier_soft_sigma),
        "federated.outlier_soft_sigma",
        min_value=0.0,
        min_inclusive=True,
    )
    max_gp_spike_ratio = _check_float(
        raw.get("max_gp_spike_ratio", _DEFAULT.max_gp_spike_ratio),
        "federated.max_gp_spike_ratio",
        min_value=0.0,
        min_inclusive=True,
    )
    worker_strike_limit = _check_int(
        raw.get("worker_strike_limit", _DEFAULT.worker_strike_limit),
        "federated.worker_strike_limit",
        minimum=0,
    )
    quorum_aggregator = _check_choice(
        raw.get("quorum_aggregator", _DEFAULT.quorum_aggregator),
        "federated.quorum_aggregator",
        QUORUM_AGGREGATORS,
    )

    async_sync = _check_bool(
        raw.get("async_sync", _DEFAULT.async_sync), "federated.async_sync"
    )
    reverse_merge_alpha = _check_float(
        raw.get("reverse_merge_alpha", _DEFAULT.reverse_merge_alpha),
        "federated.reverse_merge_alpha",
        min_value=0.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    max_overlap_steps = _check_int(
        raw.get("max_overlap_steps", _DEFAULT.max_overlap_steps),
        "federated.max_overlap_steps",
        minimum=0,
    )
    quorum_cosine_min = _check_float(
        raw.get("quorum_cosine_min", _DEFAULT.quorum_cosine_min),
        "federated.quorum_cosine_min",
        min_value=-1.0,
        min_inclusive=True,
        max_value=1.0,
        max_inclusive=True,
    )
    quorum_min_trimmed = _check_int(
        raw.get("quorum_min_trimmed", _DEFAULT.quorum_min_trimmed),
        "federated.quorum_min_trimmed",
        minimum=1,
    )
    quorum_grace_adaptive = _check_bool(
        raw.get("quorum_grace_adaptive", _DEFAULT.quorum_grace_adaptive),
        "federated.quorum_grace_adaptive",
    )
    delta_reply_ring_size = _check_int(
        raw.get("delta_reply_ring_size", _DEFAULT.delta_reply_ring_size),
        "federated.delta_reply_ring_size",
        minimum=0,
    )
    wire_compression = _check_choice(
        raw.get("wire_compression", _DEFAULT.wire_compression),
        "federated.wire_compression",
        WIRE_COMPRESSIONS,
    )
    transport = _check_choice(
        raw.get("transport", _DEFAULT.transport),
        "federated.transport",
        TRANSPORTS,
    )
    quic_streams = _check_int(
        raw.get("quic_streams", _DEFAULT.quic_streams),
        "federated.quic_streams",
        minimum=1,
    )
    if quic_streams > 16:
        raise ValueError(f"federated.quic_streams must be <= 16, got {quic_streams}")
    quic_fallback = _check_bool(
        raw.get("quic_fallback", _DEFAULT.quic_fallback),
        "federated.quic_fallback",
    )

    raw_tls = raw.get("tls", None)
    if raw_tls is None:
        tls = "auto" if transport in ("quic", "dual") else "off"
    else:
        tls = _check_choice(raw_tls, "federated.tls", TLS_MODES)
        if transport in ("quic", "dual") and tls == "off":
            raise ValueError(
                f"federated.tls cannot be 'off' when federated.transport == {transport!r} "
                "(QUIC mandates TLS 1.3; use tls='auto' or tls='cert')"
            )

    tls_cert_raw = raw.get("tls_cert", None)
    if tls_cert_raw is None:
        tls_cert: str | None = None
    elif not isinstance(tls_cert_raw, str) or not tls_cert_raw.strip():
        raise ValueError("federated.tls_cert must be a non-empty string")
    else:
        tls_cert = tls_cert_raw

    tls_key_raw = raw.get("tls_key", None)
    if tls_key_raw is None:
        tls_key: str | None = None
    elif not isinstance(tls_key_raw, str) or not tls_key_raw.strip():
        raise ValueError("federated.tls_key must be a non-empty string")
    else:
        tls_key = tls_key_raw

    if tls == "cert" and (tls_cert is None or tls_key is None):
        raise ValueError("federated.tls_cert and federated.tls_key are required when federated.tls == 'cert'")

    tls_pin_raw = raw.get("tls_pin", None)
    tls_pin = None if tls_pin_raw is None else _validate_tls_pin(tls_pin_raw, "federated.tls_pin")

    if master is not None and "?pin=" in master and tls_pin is not None:
        uri_pin = master.split("?pin=", 1)[1]
        if uri_pin != tls_pin:
            raise ValueError(
                f"Conflicting TLS pins between federated.master ({uri_pin}) and federated.tls_pin ({tls_pin})"
            )

    return {
        "role": role,
        "bind": bind,
        "master": master,
        "token": token,
        "islands": islands,
        "node_id": node_id,
        "warmup_steps": warmup_steps,
        "sync_every_steps": sync_every_steps,
        "stagger_offset": stagger_offset,
        "cooldown_steps": cooldown_steps,
        "stop_on": stop_on,
        "merge_rule": merge_rule,
        "outer_lr": outer_lr,
        "outer_momentum": outer_momentum,
        "mix_alpha": mix_alpha,
        "staleness_decay": staleness_decay,
        "staleness_exponent": staleness_exponent,
        "staleness_hinge": staleness_hinge,
        "quorum": quorum,
        "quorum_grace_seconds": quorum_grace_seconds,
        "sync_optimizer_state": sync_optimizer_state,
        "ema_mode": ema_mode,
        "wire_dtype": wire_dtype,
        "max_delta_norm": max_delta_norm,
        "step_scale_deltas": step_scale_deltas,
        "connect_timeout": connect_timeout,
        "sync_timeout": sync_timeout,
        "max_payload_bytes": max_payload_bytes,
        "fail_on_worker_error": fail_on_worker_error,
        "heartbeat_interval": heartbeat_interval,
        "worker_lease_seconds": worker_lease_seconds,
        "reconnect_max_seconds": reconnect_max_seconds,
        "reconnect_max_backoff": reconnect_max_backoff,
        "preemption_flush_timeout": preemption_flush_timeout,
        "min_flush_steps": min_flush_steps,
        "max_snapshot_lag": max_snapshot_lag,
        "max_connections": max_connections,
        "max_concurrent_transfers": max_concurrent_transfers,
        "label": label,
        "max_round_seconds": max_round_seconds,
        "min_round_steps": min_round_steps,
        "step_scale_mode": step_scale_mode,
        "allow_heterogeneous_batch_size": allow_heterogeneous_batch_size,
        "allow_heterogeneous_precision": allow_heterogeneous_precision,
        "strict_config_parity": strict_config_parity,
        "outlier_mad_sigma": outlier_mad_sigma,
        "outlier_soft_sigma": outlier_soft_sigma,
        "max_gp_spike_ratio": max_gp_spike_ratio,
        "worker_strike_limit": worker_strike_limit,
        "quorum_aggregator": quorum_aggregator,
        "tls": tls,
        "tls_cert": tls_cert,
        "tls_key": tls_key,
        "tls_pin": tls_pin,
        "async_sync": async_sync,
        "reverse_merge_alpha": reverse_merge_alpha,
        "max_overlap_steps": max_overlap_steps,
        "quorum_cosine_min": quorum_cosine_min,
        "quorum_min_trimmed": quorum_min_trimmed,
        "quorum_grace_adaptive": quorum_grace_adaptive,
        "delta_reply_ring_size": delta_reply_ring_size,
        "wire_compression": wire_compression,
        "transport": transport,
        "quic_streams": quic_streams,
        "quic_fallback": quic_fallback,
    }


def resolve_federated_config(
    raw: dict | FederatedConfig | None,
    *,
    cli_overrides: dict | None = None,
) -> FederatedConfig | None:
    """Resolve optional raw [federated] config and CLI overrides into a frozen FederatedConfig.

    Returns ``None`` when neither ``raw`` nor any non-None entry in ``cli_overrides``
    enables federated training. Applies role-specific default ``bind`` addresses
    (``0.0.0.0:29600`` for ``master``, ``127.0.0.1:0`` for ``local``) and reads
    ``HYPERGAN_FED_TOKEN`` from the environment when ``token`` is omitted.
    """
    if cli_overrides is not None:
        if not isinstance(cli_overrides, dict) or any(not isinstance(k, str) for k in cli_overrides):
            raise ValueError("cli_overrides must be a table with string keys")
        unknown_cli = sorted(set(cli_overrides) - _FEDERATED_FIELD_SET)
        if unknown_cli:
            raise ValueError(f"Unknown federated field(s) in cli_overrides: {', '.join(unknown_cli)}")
        effective_overrides = {k: v for k, v in cli_overrides.items() if v is not None}
    else:
        effective_overrides = {}

    if raw is None and not effective_overrides:
        return None

    if isinstance(raw, FederatedConfig):
        merged: dict[str, Any] = raw.to_dict()
    elif raw is None:
        merged = {}
    elif isinstance(raw, dict):
        merged = dict(raw)
    else:
        raise ValueError(
            f"federated configuration must be a dict, FederatedConfig, or None, got {type(raw).__name__}"
        )

    prev_merge_rule = merged.get("merge_rule")
    prev_transport = merged.get("transport", "tcp")
    merged.update(effective_overrides)
    if (
        "merge_rule" in effective_overrides
        and "outer_momentum" not in effective_overrides
        and prev_merge_rule is not None
        and effective_overrides["merge_rule"] != prev_merge_rule
        and merged.get("outer_momentum") == default_outer_momentum(str(prev_merge_rule))
    ):
        merged.pop("outer_momentum", None)
    if (
        "transport" in effective_overrides
        and "tls" not in effective_overrides
        and effective_overrides["transport"] in ("quic", "dual")
        and prev_transport != effective_overrides["transport"]
        and merged.get("tls") == "off"
    ):
        merged.pop("tls", None)
    validated = validate_federated_table(merged)

    role = validated["role"]
    bind = validated["bind"]
    if bind is None:
        if role == "master":
            bind = DEFAULT_MASTER_BIND
        elif role == "local":
            bind = DEFAULT_LOCAL_BIND

    token = validated["token"]
    if token is None:
        env_token = os.environ.get(DEFAULT_TOKEN_ENV)
        if env_token and env_token.strip():
            token = env_token

    return FederatedConfig(
        role=role,
        bind=bind,
        master=validated["master"],
        token=token,
        islands=tuple(validated["islands"]),
        node_id=validated["node_id"],
        warmup_steps=validated["warmup_steps"],
        sync_every_steps=validated["sync_every_steps"],
        stagger_offset=validated["stagger_offset"],
        cooldown_steps=validated["cooldown_steps"],
        stop_on=validated["stop_on"],
        merge_rule=validated["merge_rule"],
        outer_lr=validated["outer_lr"],
        outer_momentum=validated["outer_momentum"],
        mix_alpha=validated["mix_alpha"],
        staleness_decay=validated["staleness_decay"],
        staleness_exponent=validated["staleness_exponent"],
        staleness_hinge=validated["staleness_hinge"],
        quorum=validated["quorum"],
        quorum_grace_seconds=validated["quorum_grace_seconds"],
        sync_optimizer_state=validated["sync_optimizer_state"],
        ema_mode=validated["ema_mode"],
        wire_dtype=validated["wire_dtype"],
        max_delta_norm=validated["max_delta_norm"],
        step_scale_deltas=validated["step_scale_deltas"],
        connect_timeout=validated["connect_timeout"],
        sync_timeout=validated["sync_timeout"],
        max_payload_bytes=validated["max_payload_bytes"],
        fail_on_worker_error=validated["fail_on_worker_error"],
        heartbeat_interval=validated["heartbeat_interval"],
        worker_lease_seconds=validated["worker_lease_seconds"],
        reconnect_max_seconds=validated["reconnect_max_seconds"],
        reconnect_max_backoff=validated["reconnect_max_backoff"],
        preemption_flush_timeout=validated["preemption_flush_timeout"],
        min_flush_steps=validated["min_flush_steps"],
        max_snapshot_lag=validated["max_snapshot_lag"],
        max_connections=validated["max_connections"],
        max_concurrent_transfers=validated["max_concurrent_transfers"],
        label=validated["label"],
        max_round_seconds=validated["max_round_seconds"],
        min_round_steps=validated["min_round_steps"],
        step_scale_mode=validated["step_scale_mode"],
        allow_heterogeneous_batch_size=validated["allow_heterogeneous_batch_size"],
        allow_heterogeneous_precision=validated["allow_heterogeneous_precision"],
        strict_config_parity=validated["strict_config_parity"],
        outlier_mad_sigma=validated["outlier_mad_sigma"],
        outlier_soft_sigma=validated["outlier_soft_sigma"],
        max_gp_spike_ratio=validated["max_gp_spike_ratio"],
        worker_strike_limit=validated["worker_strike_limit"],
        quorum_aggregator=validated["quorum_aggregator"],
        tls=validated["tls"],
        tls_cert=validated["tls_cert"],
        tls_key=validated["tls_key"],
        tls_pin=validated["tls_pin"],
        async_sync=validated["async_sync"],
        reverse_merge_alpha=validated["reverse_merge_alpha"],
        max_overlap_steps=validated["max_overlap_steps"],
        quorum_cosine_min=validated["quorum_cosine_min"],
        quorum_min_trimmed=validated["quorum_min_trimmed"],
        quorum_grace_adaptive=validated["quorum_grace_adaptive"],
        delta_reply_ring_size=validated["delta_reply_ring_size"],
        wire_compression=validated["wire_compression"],
        transport=validated["transport"],
        quic_streams=validated["quic_streams"],
        quic_fallback=validated["quic_fallback"],
    )


def sanitize_saved_federated_config(raw: Any) -> dict[str, Any] | None:
    """Filter a persisted federated config mapping to known non-secret FederatedConfig fields."""
    if not isinstance(raw, dict):
        return None
    cleaned = {
        k: v
        for k, v in raw.items()
        if k in _FEDERATED_FIELD_SET and k != "token"
    }
    if not cleaned:
        return None
    cleaned.setdefault("role", "master")
    return cleaned


__all__ = [
    "ROLES",
    "MERGE_RULES",
    "STALENESS_MODES",
    "OPT_SYNC_MODES",
    "EMA_MODES",
    "WIRE_DTYPES",
    "STOP_ON_MODES",
    "STEP_SCALE_MODES",
    "QUORUM_AGGREGATORS",
    "TLS_MODES",
    "WIRE_COMPRESSIONS",
    "TRANSPORTS",
    "FEDERATED_LAUNCH_KEYS",
    "FEDERATED_FIELDS",
    "DEFAULT_MASTER_BIND",
    "DEFAULT_LOCAL_BIND",
    "DEFAULT_TOKEN_ENV",
    "FederatedConfig",
    "default_outer_momentum",
    "validate_federated_table",
    "resolve_federated_config",
    "sanitize_saved_federated_config",
    "parse_island_spec",
    "register_federated_merge_rule_name",
    "registered_federated_merge_rule_names",
]
