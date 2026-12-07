"""Torch-free configuration and schema validation for federated training.

Importing this module must never load PyTorch, NumPy, or ParticleGAN so
HyperGAN's lightweight CLI and schema introspection remain fast and dependency-free.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import os
import re
from typing import Any

ROLES: tuple[str, ...] = ("master", "worker", "local")
MERGE_RULES: tuple[str, ...] = ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco")
STALENESS_MODES: tuple[str, ...] = ("constant", "polynomial", "hinge")
OPT_SYNC_MODES: tuple[str, ...] = ("merge", "master", "local")
EMA_MODES: tuple[str, ...] = ("master", "merge")
WIRE_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")
STOP_ON_MODES: tuple[str, ...] = ("effective_steps", "master_steps")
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
)

DEFAULT_MASTER_BIND = "0.0.0.0:29600"
DEFAULT_LOCAL_BIND = "127.0.0.1:0"
DEFAULT_TOKEN_ENV = "HYPERGAN_FED_TOKEN"

_REGISTERED_MERGE_RULES: set[str] = set()
_PORT_RE = re.compile(r"^-?[0-9]+$")
_GPU_TOKEN_RE = re.compile(r"^(?:cuda:|gpu)?(0|[1-9][0-9]*)$")


def register_federated_merge_rule_name(name: str) -> None:
    """Register a custom federated merge rule name for config validation."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Federated merge rule name must be a non-empty string without leading or trailing whitespace")
    _REGISTERED_MERGE_RULES.add(name)


def registered_federated_merge_rule_names() -> frozenset[str]:
    """Return the currently registered custom federated merge rule names."""
    return frozenset(_REGISTERED_MERGE_RULES)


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
    outer_momentum: float = 0.9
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
        }

    def numerical_dict(self) -> dict[str, Any]:
        """Return only numerical/protocol fields, excluding FEDERATED_LAUNCH_KEYS."""
        launch = set(FEDERATED_LAUNCH_KEYS)
        return {key: value for key, value in self.to_dict().items() if key not in launch}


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


def _validate_master_uri(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("federated.master must be a non-empty string formatted as tcp://<host>:<port>")
    if not value.startswith("tcp://"):
        raise ValueError("federated.master must be formatted as tcp://<host>:<port>")
    remainder = value[len("tcp://") :]
    _validate_host_port(remainder, "federated.master", min_port=1, expected_fmt="tcp://<host>:<port>")
    return value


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
        raise ValueError("federated.master is required when federated.role == 'worker' (expected 'tcp://<host>:<port>')")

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
    outer_momentum = _check_float(
        raw.get("outer_momentum", _DEFAULT.outer_momentum),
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

    merged.update(effective_overrides)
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
    )


__all__ = [
    "ROLES",
    "MERGE_RULES",
    "STALENESS_MODES",
    "OPT_SYNC_MODES",
    "EMA_MODES",
    "WIRE_DTYPES",
    "STOP_ON_MODES",
    "FEDERATED_LAUNCH_KEYS",
    "FEDERATED_FIELDS",
    "DEFAULT_MASTER_BIND",
    "DEFAULT_LOCAL_BIND",
    "DEFAULT_TOKEN_ENV",
    "FederatedConfig",
    "validate_federated_table",
    "resolve_federated_config",
    "parse_island_spec",
    "register_federated_merge_rule_name",
    "registered_federated_merge_rule_names",
]
