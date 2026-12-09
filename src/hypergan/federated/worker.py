"""Federated Worker runner, daemon heartbeat, preemption flush, and swarm join API.

Drives either a ``SingleDeviceIsland`` (single GPU / CPU) or a ``ReplicatedIsland``
(multi-GPU NCCL or multi-node Gloo/NCCL megacluster island), registering with the
Master coordinator over zero-pickle binary TCP/TLS, running step- and time-bounded
local rounds with background lease heartbeats, uploading strictly trainable
deltas/weights (0 frozen bytes) with deterministic ``sync_id`` idempotency,
recovering transparently from transient network drops or Master restarts, and
flushing partial rounds on spot preemption (SIGTERM).
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
import copy
import dataclasses
import math
import os
from pathlib import Path
import random
import socket
import sys
import threading
import time
from typing import Any
import uuid

from ..config import load_config, resolve_config
from ..run_controller import AttemptContext
from ..run_signals import GracefulStop
from ..run_state import atomic_json
from .config import (
    DEFAULT_TOKEN_ENV,
    FederatedConfig,
    resolve_federated_config,
)
from .island import ReplicatedIsland, SingleDeviceIsland
from .merge import create_federated_merge_rule
from .state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    apply_delta_to_state,
    compute_delta,
    compute_touched_prior_rows,
)
from .transport import (
    AuthenticationError,
    FederatedClient,
    HandshakeMismatchError,
    RegisterResponse,
    ReRegisterRequiredError,
    SyncResponse,
    TransportError,
    WorkerQuarantinedError,
)

_DEFAULT_FEDERATED_CONFIG = FederatedConfig()

_BUILTIN_COMPONENT_FACTORIES: frozenset[str] = frozenset({"hndl", "mlp", "linear", "identity", "reuse"})
_BUILTIN_OBJECTIVE_FACTORIES: frozenset[str] = frozenset({"mse", "l1"})
_BUILTIN_DATA_FACTORIES: frozenset[str] = frozenset({"gaussian_grid", "paired_linear", "image_folder"})

# Explicit safe built-in HyperGAN (module, symbol) allowlists for trust_remote_config=False.
# Never allow wildcard module attributes, dotted attribute chains (e.g. `subprocess.run`),
# or wrapper factories that perform dynamic `import_object(...)` (`item_data`, `plugin_functions`).
_TRUSTED_DATA_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("hypergan.data", "GaussianGrid"),
        ("hypergan.data", "ImageFolder"),
        ("hypergan.recipes", "GaussianGrid"),
        ("hypergan.recipes", "PairedLinear"),
        ("hypergan.image_data", "CIFAR10Data"),
        ("hypergan.colorization_data", "ColorizationData"),
        ("hypergan.color_words", "ColorWords"),
    }
)
_TRUSTED_COMPONENT_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("hypergan.recipes", "MLP"),
        ("hypergan.recipes", "Identity"),
        ("hypergan.recipes", "linear"),
        ("hypergan.color_words", "ColorGenerator"),
        ("hypergan.color_words", "ImageCritic"),
        ("hypergan.color_words", "ImageEncoder"),
        ("hypergan.color_words", "JointCritic"),
        ("hypergan.color_words", "TextCritic"),
        ("hypergan.color_words", "TextEncoder"),
        ("hypergan.color_words", "ZEmbedding"),
        ("hypergan.image_components", "CIFARDiscriminator"),
        ("hypergan.image_components", "CIFARGenerator"),
        ("hypergan.image_components", "CIFARRoutingEncoder"),
        ("hypergan.image_components", "SAGANAttention"),
        ("hypergan.colorization_components", "ColorizationGenerator"),
        ("hypergan.colorization_components", "DCGANDiscriminator256"),
        ("hypergan.colorization_components", "GrayscaleImage"),
        ("hypergan.colorization_components", "GrayscaleRoutingEncoder"),
        ("hypergan.autoencoder_components", "ParticleAEEncoder256"),
    }
)
_TRUSTED_OBJECTIVE_SYMBOLS: frozenset[tuple[str, str]] = frozenset()
_TRUSTED_METRIC_SYMBOLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("hypergan.image_metrics", "InceptionFID"),
        ("hypergan.image_metrics", "InceptionSuite"),
        ("hypergan.image_metrics", "DINOv2FD"),
        ("hypergan.image_metrics", "DINOv2Suite"),
        ("hypergan.colorization_metrics", "ChromaDistributionDistance"),
        ("hypergan.colorization_metrics", "GrayscaleStructureDistance"),
        ("hypergan.colorization_metrics", "RepeatedConditionChromaDiversity"),
        ("hypergan.colorization_metrics", "SampleDiversityRatio"),
        ("hypergan.color_words", "color_word_metrics"),
    }
)
_TRUST_HINT = "pass trust_remote_config=True (--trust-remote-config) only if you trust the master operator"


def _is_trusted_factory(
    factory: Any,
    builtins: frozenset[str],
    allowed_symbols: frozenset[tuple[str, str]] = frozenset(),
) -> bool:
    if not isinstance(factory, str) or not factory:
        return False
    if factory in builtins:
        return True
    if ":" not in factory:
        return False
    mod_name, sep, attr_name = factory.partition(":")
    if not sep or ":" in attr_name or not mod_name or not attr_name:
        return False
    # Disallow dotted attribute chains (blocks `hypergan.<mod>:subprocess.run` gadgets).
    if "." in attr_name or not attr_name.isidentifier():
        return False
    if not all(part.isidentifier() for part in mod_name.split(".")):
        return False
    return (mod_name, attr_name) in allowed_symbols


def _validate_data_table(data_tbl: Any, location: str, *, trust_remote_config: bool) -> None:
    if not isinstance(data_tbl, Mapping):
        raise ValueError(f"Remote contract config is missing a valid {location!r} table")
    if trust_remote_config:
        return
    if "dataset" in data_tbl and data_tbl["dataset"] is not None:
        raise ValueError(
            f"Remote contract uses untrusted {location}.dataset {data_tbl['dataset']!r}; {_TRUST_HINT}"
        )
    data_factory = data_tbl.get("factory")
    if not _is_trusted_factory(data_factory, _BUILTIN_DATA_FACTORIES, _TRUSTED_DATA_SYMBOLS):
        raise ValueError(
            f"Remote contract uses untrusted {location}.factory {data_factory!r}; {_TRUST_HINT}"
        )
    args = data_tbl.get("args")
    if isinstance(args, Mapping):
        for dangerous_key in ("dataset", "fn", "factory"):
            if dangerous_key in args and args[dangerous_key] is not None:
                raise ValueError(
                    f"Remote contract uses untrusted {location}.args.{dangerous_key} {args[dangerous_key]!r}; "
                    f"{_TRUST_HINT}"
                )


def _validate_component_mapping(
    comp_map: Mapping[str, Any],
    section: str,
    *,
    trust_remote_config: bool,
) -> None:
    for comp_name, comp_spec in comp_map.items():
        if not isinstance(comp_spec, Mapping):
            raise ValueError(f"Remote contract {section}.{comp_name} must be a mapping")
        if trust_remote_config:
            continue
        if "file" in comp_spec and comp_spec["file"] is not None:
            raise ValueError(
                f"Remote contract uses local file reference {section}.{comp_name}.file {comp_spec['file']!r}; "
                f"{_TRUST_HINT}"
            )
        comp_factory = (
            "reuse"
            if "reuse" in comp_spec and "factory" not in comp_spec
            else comp_spec.get("factory")
        )
        if not _is_trusted_factory(
            comp_factory,
            _BUILTIN_COMPONENT_FACTORIES,
            _TRUSTED_COMPONENT_SYMBOLS,
        ):
            raise ValueError(
                f"Remote contract uses untrusted {section}.{comp_name}.factory {comp_factory!r}; {_TRUST_HINT}"
            )
        args = comp_spec.get("args")
        if isinstance(args, Mapping):
            if "file" in args and args["file"] is not None:
                raise ValueError(
                    f"Remote contract uses local file reference {section}.{comp_name}.args.file {args['file']!r}; "
                    f"{_TRUST_HINT}"
                )
            if "pretrained_providers" in args and args["pretrained_providers"]:
                raise ValueError(
                    f"Remote contract uses untrusted {section}.{comp_name}.args.pretrained_providers; {_TRUST_HINT}"
                )
            if "source_path" in args and args["source_path"] is not None:
                raise ValueError(
                    f"Remote contract uses untrusted local code path {section}.{comp_name}.args.source_path; "
                    f"{_TRUST_HINT}"
                )
            for dangerous_key in ("fn", "factory"):
                if dangerous_key in args and args[dangerous_key] is not None:
                    raise ValueError(
                        f"Remote contract uses untrusted {section}.{comp_name}.args.{dangerous_key}; {_TRUST_HINT}"
                    )


def _validate_custom_metric_spec(name: str, spec: Any, location: str, *, trust_remote_config: bool) -> None:
    if not isinstance(spec, Mapping):
        raise ValueError(f"Remote contract {location}.{name} must be a mapping")
    if trust_remote_config:
        return
    if "fn" in spec and spec["fn"] is not None:
        raise ValueError(
            f"Remote contract uses untrusted {location}.{name}.fn {spec['fn']!r}; {_TRUST_HINT}"
        )
    m_factory = spec.get("factory")
    if not _is_trusted_factory(m_factory, frozenset(), _TRUSTED_METRIC_SYMBOLS):
        raise ValueError(
            f"Remote contract uses untrusted {location}.{name}.factory {m_factory!r}; {_TRUST_HINT}"
        )
    args = spec.get("args")
    if isinstance(args, Mapping):
        for dangerous_key in ("fn", "factory", "dataset"):
            if dangerous_key in args and args[dangerous_key] is not None:
                raise ValueError(
                    f"Remote contract uses untrusted {location}.{name}.args.{dangerous_key}; {_TRUST_HINT}"
                )
    eval_tbl = spec.get("evaluation")
    if isinstance(eval_tbl, Mapping) and "data" in eval_tbl and eval_tbl["data"] is not None:
        _validate_data_table(eval_tbl["data"], f"{location}.{name}.evaluation.data", trust_remote_config=False)
    if "data" in spec and spec["data"] is not None:
        _validate_data_table(spec["data"], f"{location}.{name}.data", trust_remote_config=False)


def validate_remote_contract_config(
    config: Mapping[str, Any],
    *,
    trust_remote_config: bool = False,
) -> dict[str, Any]:
    """Validate a contract config fetched from a Master coordinator before running locally.

    Allows HyperGAN's builtin component/objective/data IDs and an explicit allowlist of
    safe built-in HyperGAN ``module:Symbol`` factories by default. Rejects arbitrary
    ``module:object`` paths, dotted attribute chains, dynamic wrapper factories
    (``ItemData``, ``FunctionLoss``, ``ScalarFunction``, ``SnapshotFunction``), and
    local file/code-load arguments (``args.file``, ``args.pretrained_providers``,
    ``args.source_path``) unless ``trust_remote_config=True`` is explicitly passed.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"Remote contract config must be a mapping, got {type(config).__name__}")
    copied = copy.deepcopy(dict(config))

    _validate_data_table(copied.get("data"), "data", trust_remote_config=trust_remote_config)

    components = copied.get("components")
    if not isinstance(components, Mapping) or not components:
        raise ValueError("Remote contract config is missing a valid 'components' table")
    _validate_component_mapping(components, "components", trust_remote_config=trust_remote_config)

    networks = copied.get("networks")
    if isinstance(networks, Mapping):
        _validate_component_mapping(networks, "networks", trust_remote_config=trust_remote_config)

    if not trust_remote_config:
        for top_file_key in ("network_files", "model_file"):
            if copied.get(top_file_key):
                raise ValueError(
                    f"Remote contract uses local file reference {top_file_key!r}; {_TRUST_HINT}"
                )

    objectives = copied.get("objectives", ())
    if objectives is not None:
        if not isinstance(objectives, (list, tuple)):
            raise ValueError("Remote contract config 'objectives' must be a list")
        for idx, obj_spec in enumerate(objectives):
            if not isinstance(obj_spec, Mapping):
                raise ValueError(f"Remote contract objectives[{idx}] must be a mapping")
            if trust_remote_config:
                continue
            if "fn" in obj_spec and obj_spec["fn"] is not None:
                raise ValueError(
                    f"Remote contract uses untrusted objectives[{idx}].fn {obj_spec['fn']!r}; {_TRUST_HINT}"
                )
            obj_factory = obj_spec.get("factory")
            if not _is_trusted_factory(
                obj_factory,
                _BUILTIN_OBJECTIVE_FACTORIES,
                _TRUSTED_OBJECTIVE_SYMBOLS,
            ):
                raise ValueError(
                    f"Remote contract uses untrusted objectives[{idx}].factory {obj_factory!r}; {_TRUST_HINT}"
                )
            obj_args = obj_spec.get("args")
            if isinstance(obj_args, Mapping):
                for dangerous_key in ("fn", "factory"):
                    if dangerous_key in obj_args and obj_args[dangerous_key] is not None:
                        raise ValueError(
                            f"Remote contract uses untrusted objectives[{idx}].args.{dangerous_key}; {_TRUST_HINT}"
                        )

    losses = copied.get("losses")
    if not trust_remote_config and isinstance(losses, (list, tuple)):
        for idx, loss_spec in enumerate(losses):
            if not isinstance(loss_spec, Mapping):
                continue
            loss_ref = loss_spec.get("fn") if loss_spec.get("fn") is not None else loss_spec.get("factory")
            if loss_ref is not None and not _is_trusted_factory(
                loss_ref,
                _BUILTIN_OBJECTIVE_FACTORIES,
                _TRUSTED_OBJECTIVE_SYMBOLS,
            ):
                raise ValueError(
                    f"Remote contract uses untrusted losses[{idx}] {loss_ref!r}; {_TRUST_HINT}"
                )

    metrics_tbl = copied.get("metrics")
    if isinstance(metrics_tbl, Mapping):
        custom_metrics = metrics_tbl.get("custom")
        if custom_metrics is not None:
            if not isinstance(custom_metrics, Mapping):
                raise ValueError("Remote contract metrics.custom must be a mapping")
            for m_name, m_spec in custom_metrics.items():
                _validate_custom_metric_spec(
                    str(m_name),
                    m_spec,
                    "metrics.custom",
                    trust_remote_config=trust_remote_config,
                )
        if not trust_remote_config:
            # Also catch authoring-format `[metrics.<id>]` entries with `fn` / `factory`.
            for m_key, m_val in metrics_tbl.items():
                if m_key != "custom" and isinstance(m_val, Mapping) and ("factory" in m_val or "fn" in m_val):
                    _validate_custom_metric_spec(
                        str(m_key),
                        m_val,
                        "metrics",
                        trust_remote_config=False,
                    )

    evaluations = copied.get("evaluations")
    if isinstance(evaluations, Mapping):
        for ev_name, ev_spec in evaluations.items():
            _validate_custom_metric_spec(
                str(ev_name),
                ev_spec,
                "evaluations",
                trust_remote_config=trust_remote_config,
            )

    samplers = copied.get("samplers")
    if isinstance(samplers, Mapping):
        for s_name, s_spec in samplers.items():
            if not isinstance(s_spec, Mapping):
                continue
            s_factory = s_spec.get("fn") or s_spec.get("factory")
            if s_factory is not None and not trust_remote_config:
                raise ValueError(
                    f"Remote contract uses untrusted samplers.{s_name} factory {s_factory!r}; {_TRUST_HINT}"
                )

    return copied


def _normalize_worker_federated_config(
    federated_config: FederatedConfig | Mapping[str, Any],
) -> tuple[FederatedConfig, frozenset[str]]:
    if isinstance(federated_config, Mapping):
        raw = dict(federated_config)
        explicit = frozenset(k for k, v in raw.items() if v is not None)
        raw.setdefault("role", "worker")
        resolved = resolve_federated_config(raw)
        if resolved is None:
            raise ValueError("federated_config must specify a valid worker federated configuration")
        cfg = resolved
    elif isinstance(federated_config, FederatedConfig):
        cfg = federated_config
        explicit = frozenset(
            f.name
            for f in dataclasses.fields(FederatedConfig)
            if getattr(cfg, f.name) != getattr(_DEFAULT_FEDERATED_CONFIG, f.name)
        )
    else:
        raise ValueError(
            f"federated_config must be a FederatedConfig or mapping, got {type(federated_config).__name__}"
        )

    if not cfg.master:
        raise ValueError(
            "federated_config.master is required for federated worker "
            "(expected 'tcp://<host>:<port>', 'tls://<host>:<port>', or 'quic://<host>:<port>')"
        )

    if cfg.token is None:
        env_token = os.environ.get(DEFAULT_TOKEN_ENV)
        if env_token and env_token.strip():
            cfg = dataclasses.replace(cfg, token=env_token)
    return cfg, explicit


def _resolve_inner_profile(inner_profile: Any, config: Mapping[str, Any]) -> dict[str, Any] | None:
    if inner_profile is None:
        return None
    if isinstance(inner_profile, str) and inner_profile == "cpu-single":
        return None
    if isinstance(inner_profile, Mapping):
        exec_tbl = inner_profile.get("execution")
        if isinstance(exec_tbl, Mapping) and exec_tbl.get("name") == "cpu-single":
            return None
    from ..replicated_execution import _profile as resolve_replicated_profile

    return resolve_replicated_profile(inner_profile, config)


def _sleep_interruptible(seconds: float, stop_check: Any) -> bool:
    if seconds <= 0.0:
        return bool(stop_check())
    end = time.monotonic() + seconds
    while True:
        if stop_check():
            return True
        remaining = end - time.monotonic()
        if remaining <= 0.0:
            return False
        time.sleep(min(remaining, 0.05))


def _van_der_corput_base2(n: int) -> float:
    frac = 0.0
    denom = 1.0
    val = int(n)
    while val > 0:
        denom *= 2.0
        if val & 1:
            frac += 1.0 / denom
        val >>= 1
    return frac


def _compute_round_max_seconds(
    eff_max_round_s: float,
    *,
    round_idx: int,
    initial_stagger: int,
    eff_sync_every: int,
    raw_stagger_steps: int = 0,
    stagger_offset: int = 0,
) -> float:
    """Return the wall-clock duration cap for a worker round, desynchronizing round 0.

    When ``eff_max_round_s > 0`` and ``eff_sync_every > 1``, round 0 shortens
    its wall-clock budget by a deterministic worker-dependent phase shift
    derived from ``initial_stagger / eff_sync_every`` (with low-discrepancy
    subdivision when worker slots wrap past ``lcm(stagger_offset, eff_sync_every)``)
    so co-launched time-capped workers permanently desynchronize their sync
    phases from round 0 onward. Rounds ``round_idx > 0`` run the full
    ``eff_max_round_s``.
    """
    max_s = float(eff_max_round_s)
    if max_s <= 0.0:
        return 0.0
    if round_idx != 0 or eff_sync_every <= 1:
        return max_s
    eff_raw = int(raw_stagger_steps) if int(raw_stagger_steps) > 0 else int(initial_stagger)
    base_mod = int(initial_stagger) % int(eff_sync_every)
    stagger_frac = float(base_mod) / float(eff_sync_every)
    if eff_raw > 0 and int(stagger_offset) > 0:
        period_steps = math.lcm(int(stagger_offset), int(eff_sync_every))
        cycle = eff_raw // period_steps
        if cycle > 0:
            slot_step = math.gcd(int(stagger_offset), int(eff_sync_every))
            stagger_frac = (
                float(base_mod) + _van_der_corput_base2(cycle) * float(slot_step)
            ) / float(eff_sync_every)
    if stagger_frac <= 0.0:
        return max_s
    min_floor = min(1.0, max_s * 0.1)
    return max(min_floor, max_s * (1.0 - stagger_frac))


def _decode_reply_state(
    state_payload: Any,
    base_state: TrainableState,
    spec: FederatedStateSpec,
    *,
    expected_base_version: int | None = None,
    reply_state_kind: str | None = None,
    reply_delta_base_version: int | None = None,
) -> TrainableState | None:
    """Decode Master reply payload, supporting both full states and compact delta replies."""
    if state_payload is None:
        return None
    is_delta = reply_state_kind == "delta" or (
        isinstance(state_payload, Mapping)
        and (
            state_payload.get("kind") == "trainable_delta"
            or state_payload.get("state_kind") == "delta"
        )
    )
    if is_delta:
        if expected_base_version is not None:
            if (
                reply_delta_base_version is None
                or int(reply_delta_base_version) != int(expected_base_version)
            ):
                raise TransportError(
                    f"Delta reply base version mismatch: expected {expected_base_version}, "
                    f"got {reply_delta_base_version!r}"
                )
        delta = TrainableDelta.from_wire_dict(state_payload)
        return apply_delta_to_state(base_state, delta, spec)
    return TrainableState.from_wire_dict(state_payload)


class _RoundMetricsAccumulator:
    """Per-round scalar metric accumulator shared by synchronous and async-overlap rounds."""

    def __init__(self, *, round_start: float | None = None) -> None:
        self.round_start: float = time.monotonic() if round_start is None else float(round_start)
        self.d_losses: list[float] = []
        self.g_losses: list[float] = []
        self.gp_values: list[float] = []
        self.gp_max: float = 0.0
        self.has_gp: bool = False
        self.grad_norm_d_max: float = 0.0
        self.grad_norm_g_max: float = 0.0
        self.nan_steps: int = 0

    def record_step(self, metrics: Any) -> None:
        row = metrics if isinstance(metrics, Mapping) else {}
        step_nonfinite = False
        d_loss = row.get("d_loss")
        if isinstance(d_loss, (int, float)) and not isinstance(d_loss, bool):
            if math.isfinite(float(d_loss)):
                self.d_losses.append(float(d_loss))
            else:
                step_nonfinite = True
        g_loss = row.get("g_loss")
        if isinstance(g_loss, (int, float)) and not isinstance(g_loss, bool):
            if math.isfinite(float(g_loss)):
                self.g_losses.append(float(g_loss))
            else:
                step_nonfinite = True
        gp_v = row.get("gradient_penalty")
        if isinstance(gp_v, (int, float)) and not isinstance(gp_v, bool):
            if math.isfinite(float(gp_v)):
                gp_f = float(gp_v)
                self.gp_values.append(gp_f)
                self.gp_max = max(self.gp_max, gp_f) if self.has_gp else gp_f
                self.has_gp = True
            else:
                step_nonfinite = True
        gn_d = row.get("grad_norm_critic", row.get("grad_norm/critic"))
        if isinstance(gn_d, (int, float)) and not isinstance(gn_d, bool) and math.isfinite(float(gn_d)):
            self.grad_norm_d_max = max(self.grad_norm_d_max, float(gn_d))
        gn_g = row.get("grad_norm_generator", row.get("grad_norm/generator"))
        if isinstance(gn_g, (int, float)) and not isinstance(gn_g, bool) and math.isfinite(float(gn_g)):
            self.grad_norm_g_max = max(self.grad_norm_g_max, float(gn_g))
        if step_nonfinite:
            self.nan_steps += 1

    def to_round_metrics(self, *, batch_size: int, precision: str) -> dict[str, Any]:
        round_seconds = max(1e-6, time.monotonic() - self.round_start)
        return {
            "d_loss_mean": (sum(self.d_losses) / len(self.d_losses)) if self.d_losses else 0.0,
            "g_loss_mean": (sum(self.g_losses) / len(self.g_losses)) if self.g_losses else 0.0,
            "gp_max": self.gp_max if self.has_gp else 0.0,
            "gp_mean": (sum(self.gp_values) / len(self.gp_values)) if self.gp_values else 0.0,
            "grad_norm_d_max": self.grad_norm_d_max,
            "grad_norm_g_max": self.grad_norm_g_max,
            "nan_steps": int(self.nan_steps),
            "round_seconds": round(round_seconds, 4),
            "local_batch_size": int(batch_size),
            "precision": str(precision),
        }


@dataclasses.dataclass
class _AsyncSyncResult:
    """Completed background sync RPC job returned by ``_AsyncSyncWorker``."""

    snap_state: TrainableState
    base_state: TrainableState
    base_version: int
    base_master_step: int
    local_steps: int
    sync_id: str
    round_seq: int
    reply: SyncResponse | None = None
    master_state: TrainableState | None = None
    delta_seconds: float = 0.0
    net_seconds: float = 0.0
    decode_seconds: float = 0.0
    need_reregister: bool = False
    exit_reason: str | None = None
    fatal_error: BaseException | None = None


class _AsyncSyncWorker:
    """Single-slot background thread executing delta compute, sync RPC, and reply decode off-GPU."""

    def __init__(
        self,
        *,
        client: FederatedClient,
        spec: FederatedStateSpec,
        reconnect_max_seconds: float,
        reconnect_max_backoff: float,
        log_fn: Any,
    ) -> None:
        self._client = client
        self._spec = spec
        self._reconnect_max_seconds = float(reconnect_max_seconds)
        self._reconnect_max_backoff = float(reconnect_max_backoff)
        self._log = log_fn

        self._lock = threading.Lock()
        self._job_ready = threading.Event()
        self._done_event = threading.Event()
        self._cancel_event = threading.Event()
        self._shutdown_event = threading.Event()

        self._in_flight: bool = False
        self._job: dict[str, Any] | None = None
        self._result: _AsyncSyncResult | None = None
        self._thread = threading.Thread(
            target=self._run_loop,
            name="hypergan-fed-async-sync",
            daemon=True,
        )
        self._thread.start()

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def submit(
        self,
        *,
        worker_id: int,
        session_id: str,
        coordinator_epoch: str,
        snap_state: TrainableState,
        base_state: TrainableState,
        base_version: int,
        base_master_step: int,
        local_steps: int,
        payload_kind: str,
        wire_dtype: str,
        sync_id: str,
        round_seq: int,
        round_metrics: dict[str, Any],
        stop_check: Any,
        stop_reason_fn: Any,
        deadline_exceeded_fn: Any,
        hb_thread: Any,
    ) -> None:
        with self._lock:
            if self._in_flight:
                raise RuntimeError("Cannot submit async sync while a previous sync is still in flight")
            self._cancel_event.clear()
            self._done_event.clear()
            self._result = None
            self._job = {
                "worker_id": int(worker_id),
                "session_id": str(session_id),
                "coordinator_epoch": str(coordinator_epoch),
                "snap_state": snap_state,
                "base_state": base_state,
                "base_version": int(base_version),
                "base_master_step": int(base_master_step),
                "local_steps": int(local_steps),
                "payload_kind": str(payload_kind),
                "wire_dtype": str(wire_dtype),
                "sync_id": str(sync_id),
                "round_seq": int(round_seq),
                "round_metrics": dict(round_metrics),
                "stop_check": stop_check,
                "stop_reason_fn": stop_reason_fn,
                "deadline_exceeded_fn": deadline_exceeded_fn,
                "hb_thread": hb_thread,
            }
            self._in_flight = True
            self._job_ready.set()

    def poll_completed(self) -> _AsyncSyncResult | None:
        if not self._done_event.is_set():
            return None
        with self._lock:
            if not self._done_event.is_set():
                return None
            res = self._result
            self._result = None
            self._in_flight = False
            self._done_event.clear()
            return res

    def wait_completed(self, timeout: float | None = None) -> _AsyncSyncResult | None:
        if not self._done_event.wait(timeout=timeout):
            return None
        return self.poll_completed()

    def cancel(self) -> None:
        self._cancel_event.set()

    def close(self, timeout: float = 2.0) -> None:
        self._cancel_event.set()
        self._shutdown_event.set()
        self._job_ready.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        while True:
            self._job_ready.wait()
            if self._shutdown_event.is_set():
                return
            with self._lock:
                job = self._job
                self._job = None
                self._job_ready.clear()
            if job is None:
                continue
            res = self._execute_job(job)
            with self._lock:
                self._result = res
                self._done_event.set()

    def _execute_job(self, job: dict[str, Any]) -> _AsyncSyncResult:
        snap_state: TrainableState = job["snap_state"]
        base_state: TrainableState = job["base_state"]
        base_version: int = job["base_version"]
        base_master_step: int = job["base_master_step"]
        local_steps: int = job["local_steps"]
        payload_kind: str = job["payload_kind"]
        wire_dtype: str = job["wire_dtype"]
        sync_id: str = job["sync_id"]
        round_seq: int = job["round_seq"]
        round_metrics: dict[str, Any] = job["round_metrics"]
        worker_id: int = job["worker_id"]
        session_id: str = job["session_id"]
        coordinator_epoch: str = job["coordinator_epoch"]
        stop_check = job["stop_check"]
        stop_reason_fn = job["stop_reason_fn"]
        deadline_exceeded_fn = job["deadline_exceeded_fn"]
        hb_thread = job["hb_thread"]

        res = _AsyncSyncResult(
            snap_state=snap_state,
            base_state=base_state,
            base_version=base_version,
            base_master_step=base_master_step,
            local_steps=local_steps,
            sync_id=sync_id,
            round_seq=round_seq,
        )

        try:
            t_delta0 = time.monotonic()
            if payload_kind == "delta":
                delta = compute_delta(
                    snap_state,
                    base_state,
                    self._spec,
                    wire_dtype=wire_dtype,
                )
                wire_payload = delta.to_wire_dict()
            else:
                snap_copy = snap_state.clone()
                snap_copy.prior_touched_rows = compute_touched_prior_rows(
                    snap_copy.params,
                    base_state.params,
                    self._spec,
                )
                wire_payload = snap_copy.to_wire_dict(wire_dtype=wire_dtype)
            res.delta_seconds = max(0.0, time.monotonic() - t_delta0)

            sync_reconnect_deadline = (
                time.monotonic() + self._reconnect_max_seconds
                if self._reconnect_max_seconds > 0.0
                else time.monotonic()
            )
            sync_attempt = 0
            reply: SyncResponse | None = None

            def _retry_aborted() -> bool:
                return bool(self._cancel_event.is_set() or self._shutdown_event.is_set() or stop_check())

            t_net0 = time.monotonic()
            while True:
                if self._cancel_event.is_set() or self._shutdown_event.is_set():
                    res.exit_reason = "cancelled"
                    break
                try:
                    reply = self._client.sync(
                        worker_id,
                        base_version=base_version,
                        local_steps=local_steps,
                        payload_kind=payload_kind,
                        payload=wire_payload,
                        sync_id=sync_id,
                        session_id=session_id,
                        coordinator_epoch=coordinator_epoch,
                        base_master_step=base_master_step,
                        round_metrics=round_metrics,
                    )
                    break
                except (AuthenticationError, HandshakeMismatchError) as exc:
                    res.fatal_error = exc
                    break
                except WorkerQuarantinedError:
                    res.exit_reason = "quarantined"
                    break
                except ReRegisterRequiredError:
                    res.need_reregister = True
                    break
                except TransportError as exc:
                    if hb_thread is not None and hb_thread.quarantined.is_set():
                        res.exit_reason = "quarantined"
                        break
                    if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                        res.exit_reason = f"master_{hb_thread.master_phase}"
                        break
                    if hb_thread is not None and hb_thread.re_register_needed.is_set():
                        if hb_thread.master_phase == "restarting" and self._reconnect_max_seconds <= 0.0:
                            res.exit_reason = "master_restarting"
                            break
                        res.need_reregister = True
                        break
                    if self._cancel_event.is_set() or self._shutdown_event.is_set():
                        res.exit_reason = "cancelled"
                        break
                    s_reason = stop_reason_fn()
                    if s_reason:
                        res.exit_reason = f"signal:{s_reason}"
                        break
                    if deadline_exceeded_fn():
                        res.exit_reason = "max_seconds"
                        break
                    if self._reconnect_max_seconds <= 0.0 or time.monotonic() >= sync_reconnect_deadline:
                        res.exit_reason = "master_disconnected"
                        break
                    cap = min(self._reconnect_max_backoff, 0.25 * (2 ** min(sync_attempt, 16)))
                    sync_attempt += 1
                    delay = min(
                        max(0.0, sync_reconnect_deadline - time.monotonic()),
                        max(min(0.05, cap), random.uniform(0.0, cap)),
                    )
                    self._log(
                        f"disconnected (async sync, attempt={sync_attempt}): {exc}; retrying in {delay:.2f}s"
                    )
                    if _sleep_interruptible(delay, _retry_aborted):
                        s_reason2 = stop_reason_fn()
                        if s_reason2:
                            res.exit_reason = f"signal:{s_reason2}"
                        elif deadline_exceeded_fn():
                            res.exit_reason = "max_seconds"
                        else:
                            res.exit_reason = "cancelled"
                        break
            res.net_seconds = max(0.0, time.monotonic() - t_net0)
            res.reply = reply

            if reply is not None and reply.state_payload is not None:
                t_dec0 = time.monotonic()
                res.master_state = _decode_reply_state(
                    reply.state_payload,
                    base_state,
                    self._spec,
                    expected_base_version=base_version,
                    reply_state_kind=reply.state_kind,
                    reply_delta_base_version=reply.delta_base_version,
                )
                res.decode_seconds = max(0.0, time.monotonic() - t_dec0)
        except BaseException as exc:
            res.fatal_error = exc
        return res


class _WorkerHeartbeatThread:
    """Background daemon thread keeping the worker's coordinator lease alive."""

    def __init__(
        self,
        client: FederatedClient,
        *,
        worker_id: int,
        session_id: str,
        coordinator_epoch: str,
        heartbeat_interval: float,
    ) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_id: int = int(worker_id)
        self._session_id: str = str(session_id)
        self._coordinator_epoch: str = str(coordinator_epoch)
        self._interval: float = max(0.05, float(heartbeat_interval))
        self._state: str = "training"
        self._local_step: int = 0
        self._round_steps_done: int = 0
        self._round_target: int = 0
        self._local_steps_per_second: float = 0.0
        self._gpu_util_pct: float | None = None
        self._sync_stall_ms_ema: float | None = None
        self._async_overlap_enabled: bool = False
        self._master_phase: str = "active"
        self.re_register_needed = threading.Event()
        self.quarantined = threading.Event()
        self.quarantine_reason: str | None = None
        self._thread: threading.Thread | None = None

    @property
    def master_phase(self) -> str:
        with self._lock:
            return self._master_phase

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"hypergan-fed-hb-{self._worker_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def update_session(
        self,
        worker_id: int,
        session_id: str,
        coordinator_epoch: str,
        *,
        heartbeat_interval: float | None = None,
        phase: str | None = None,
    ) -> None:
        with self._lock:
            self._worker_id = int(worker_id)
            self._session_id = str(session_id)
            self._coordinator_epoch = str(coordinator_epoch)
            if heartbeat_interval is not None and heartbeat_interval > 0:
                self._interval = max(0.05, float(heartbeat_interval))
            if phase is not None:
                self._master_phase = str(phase)
            self.re_register_needed.clear()

    def update_progress(
        self,
        *,
        state: str | None = None,
        local_step: int | None = None,
        round_steps_done: int | None = None,
        round_target: int | None = None,
        local_steps_per_second: float | None = None,
        gpu_util_pct: float | None = None,
        sync_stall_ms_ema: float | None = None,
        async_overlap_enabled: bool | None = None,
    ) -> None:
        with self._lock:
            if state is not None:
                self._state = str(state)
            if local_step is not None:
                self._local_step = int(local_step)
            if round_steps_done is not None:
                self._round_steps_done = int(round_steps_done)
            if round_target is not None:
                self._round_target = int(round_target)
            if local_steps_per_second is not None and math.isfinite(float(local_steps_per_second)):
                self._local_steps_per_second = max(0.0, float(local_steps_per_second))
            if gpu_util_pct is not None and math.isfinite(float(gpu_util_pct)):
                self._gpu_util_pct = max(0.0, min(100.0, float(gpu_util_pct)))
            if sync_stall_ms_ema is not None and math.isfinite(float(sync_stall_ms_ema)) and float(sync_stall_ms_ema) >= 0.0:
                self._sync_stall_ms_ema = float(sync_stall_ms_ema)
            if async_overlap_enabled is not None:
                self._async_overlap_enabled = bool(async_overlap_enabled)

    def _run(self) -> None:
        while True:
            with self._lock:
                interval = self._interval
            if self._stop_event.wait(timeout=interval):
                return
            if self.re_register_needed.is_set() or self.quarantined.is_set():
                continue
            with self._lock:
                wid = self._worker_id
                sid = self._session_id
                epoch = self._coordinator_epoch
                st = self._state
                prog = self._round_steps_done
                target = self._round_target
                sps = self._local_steps_per_second
                gu = self._gpu_util_pct
                stall_ms = self._sync_stall_ms_ema
                async_ov = self._async_overlap_enabled
            try:
                resp = self._client.heartbeat(
                    wid,
                    session_id=sid,
                    coordinator_epoch=epoch,
                    round_progress_steps=prog,
                    round_target_steps=target,
                    local_steps_per_second=sps,
                    state=st,
                    gpu_util_pct=gu,
                    sync_stall_ms_ema=stall_ms,
                    async_overlap_enabled=async_ov,
                    timeout=min(5.0, max(1.0, interval)),
                )
            except WorkerQuarantinedError as exc:
                with self._lock:
                    if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                        self.quarantine_reason = str(exc)
                        self.quarantined.set()
            except ReRegisterRequiredError:
                with self._lock:
                    if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                        self.re_register_needed.set()
            except (AuthenticationError, HandshakeMismatchError):
                return
            except (TransportError, OSError):
                # Transient failure; next heartbeat or SYNC reconnect loop will handle it.
                continue
            else:
                phase = resp.get("phase")
                if isinstance(phase, str):
                    with self._lock:
                        if (self._session_id, self._coordinator_epoch) == (sid, epoch):
                            self._master_phase = phase
                            if phase == "restarting":
                                self.re_register_needed.set()


class FederatedWorkerRunner:
    """Runs an asynchronous federated worker island against a Master coordinator."""

    def __init__(
        self,
        config: Mapping[str, Any],
        run_dir: str | Path,
        *,
        federated_config: FederatedConfig | Mapping[str, Any],
        inner_profile: Any = None,
        service_policy: dict[str, Any] | None = None,
        max_seconds: float | None = None,
        stop_after_steps: int | None = None,
        explicit_keys: Collection[str] | None = None,
        quiet: bool = False,
    ) -> None:
        self.config = config
        self.run_dir = Path(run_dir).resolve()
        self.quiet: bool = bool(quiet)
        self.federated_config, inferred_explicit = _normalize_worker_federated_config(federated_config)
        self._explicit_keys: frozenset[str] = (
            frozenset(str(k) for k in explicit_keys) if explicit_keys is not None else inferred_explicit
        )
        self._resolved_inner_profile = _resolve_inner_profile(inner_profile, config)
        self._service_policy = service_policy
        self.max_seconds = None if max_seconds is None else float(max_seconds)
        self.stop_after_steps = None if stop_after_steps is None else int(stop_after_steps)
        if self.max_seconds is not None and self.max_seconds <= 0:
            raise ValueError("max_seconds must be a finite positive number")
        if self.stop_after_steps is not None and self.stop_after_steps < 1:
            raise ValueError("stop_after_steps must be a positive integer")

        merge_rule = create_federated_merge_rule(self.federated_config)
        self._payload_kind: str = str(merge_rule.payload_kind)
        self._island: SingleDeviceIsland | ReplicatedIsland | None = None
        self._hostname: str = socket.gethostname()

    def _log(self, message: str) -> None:
        if self.quiet:
            return
        try:
            sys.stderr.write(f"[hypergan-worker] {message}\n")
            sys.stderr.flush()
        except OSError:
            pass

    def _build_island(self) -> SingleDeviceIsland | ReplicatedIsland:
        if self._resolved_inner_profile is None:
            from ..single_execution import SingleProcessExecution

            return SingleDeviceIsland(SingleProcessExecution(self.config))

        from ..replicated_execution import ReplicatedExecution

        exec_obj = ReplicatedExecution(
            self.config,
            self._resolved_inner_profile,
            service_policy=self._service_policy,
        )
        run_id = f"fed-worker-{uuid.uuid4().hex[:12]}"
        attempt_id = f"0001-{uuid.uuid4().hex[:12]}"
        attempt_dir = self.run_dir / "attempts" / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        context = AttemptContext(
            run_id=run_id,
            attempt_id=attempt_id,
            attempt_index=1,
            run_dir=self.run_dir,
            attempt_dir=attempt_dir,
        )
        exec_obj.configure_attempt(context, preview_every=0, on_event=None)
        return ReplicatedIsland(exec_obj)

    def _adopt_swarm_policy(self, reg: RegisterResponse) -> dict[str, Any]:
        cfg = self.federated_config
        policy = reg.swarm_policy if isinstance(reg.swarm_policy, Mapping) else {}
        explicit = self._explicit_keys

        merge_rule = (
            cfg.merge_rule
            if "merge_rule" in explicit
            else str(policy.get("merge_rule") or cfg.merge_rule)
        )
        if "merge_rule" in explicit:
            payload_kind = self._payload_kind
        else:
            payload_kind = str(policy.get("payload_kind") or self._payload_kind)

        wire_dtype = (
            cfg.wire_dtype
            if "wire_dtype" in explicit
            else str(policy.get("wire_dtype") or cfg.wire_dtype)
        )
        sync_optimizer_state = (
            cfg.sync_optimizer_state
            if "sync_optimizer_state" in explicit
            else str(policy.get("sync_optimizer_state") or cfg.sync_optimizer_state)
        )
        ema_mode = (
            cfg.ema_mode
            if "ema_mode" in explicit
            else str(policy.get("ema_mode") or cfg.ema_mode)
        )
        sync_every_steps = (
            int(cfg.sync_every_steps)
            if "sync_every_steps" in explicit
            else max(1, int(policy.get("sync_every_steps") or cfg.sync_every_steps))
        )
        max_round_seconds = (
            float(cfg.max_round_seconds)
            if "max_round_seconds" in explicit
            else max(0.0, float(policy.get("max_round_seconds", cfg.max_round_seconds)))
        )
        min_round_steps = (
            int(cfg.min_round_steps)
            if "min_round_steps" in explicit
            else max(1, int(policy.get("min_round_steps") or cfg.min_round_steps))
        )
        stagger_offset = (
            int(cfg.stagger_offset)
            if "stagger_offset" in explicit
            else max(0, int(policy.get("stagger_offset", cfg.stagger_offset)))
        )
        heartbeat_interval = (
            float(cfg.heartbeat_interval)
            if "heartbeat_interval" in explicit
            else max(0.05, float(reg.heartbeat_interval or cfg.heartbeat_interval))
        )
        async_sync = (
            bool(cfg.async_sync)
            if "async_sync" in explicit
            else bool(policy.get("async_sync", cfg.async_sync))
        )
        reverse_merge_alpha = (
            float(cfg.reverse_merge_alpha)
            if "reverse_merge_alpha" in explicit
            else max(0.0, min(1.0, float(policy.get("reverse_merge_alpha", cfg.reverse_merge_alpha))))
        )
        max_overlap_steps = (
            int(cfg.max_overlap_steps)
            if "max_overlap_steps" in explicit
            else max(0, int(policy.get("max_overlap_steps", cfg.max_overlap_steps)))
        )
        wire_compression = (
            str(cfg.wire_compression)
            if "wire_compression" in explicit
            else str(policy.get("wire_compression") or cfg.wire_compression)
        )
        return {
            "merge_rule": merge_rule,
            "payload_kind": payload_kind,
            "wire_dtype": wire_dtype,
            "sync_optimizer_state": sync_optimizer_state,
            "ema_mode": ema_mode,
            "sync_every_steps": sync_every_steps,
            "max_round_seconds": max_round_seconds,
            "min_round_steps": min_round_steps,
            "stagger_offset": stagger_offset,
            "heartbeat_interval": heartbeat_interval,
            "async_sync": async_sync,
            "reverse_merge_alpha": reverse_merge_alpha,
            "max_overlap_steps": max_overlap_steps,
            "wire_compression": wire_compression,
        }

    def run(self) -> dict[str, Any]:
        started = time.monotonic()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        cfg = self.federated_config
        assert cfg.master is not None

        def _deadline_exceeded() -> bool:
            return self.max_seconds is not None and (time.monotonic() - started) >= self.max_seconds

        island = self._build_island()
        self._island = island
        client = FederatedClient(
            cfg.master,
            token=cfg.token,
            tls_pin=cfg.tls_pin,
            connect_timeout=cfg.connect_timeout,
            sync_timeout=cfg.sync_timeout,
            max_payload_bytes=cfg.max_payload_bytes,
            reconnect_max_backoff=cfg.reconnect_max_backoff,
            quic_streams=cfg.quic_streams,
            quic_fallback=cfg.quic_fallback,
            wire_compression=cfg.wire_compression,
        )

        worker_id: int | None = None
        session_id: str = ""
        coordinator_epoch: str = ""
        total_local_steps = 0
        sync_count = 0
        rejected_count = 0
        re_register_count = 0
        stream_epoch = 0
        preemption_flushed = False
        flushed_deregistered = False
        bytes_sent = 0
        bytes_received = 0
        round_steps_history: list[int] = []
        exit_reason = "completed"
        eff_merge_rule = cfg.merge_rule
        eff_payload_kind = self._payload_kind
        eff_async_sync_used = bool(cfg.async_sync)
        # GPU utilization & sync-stall telemetry (tracked in BOTH sync and async modes).
        train_seconds: float = 0.0
        snapshot_seconds: float = 0.0
        sync_stall_seconds: float = 0.0
        apply_seconds: float = 0.0
        async_overlap_steps: int = 0
        async_overlap_rounds: int = 0
        sync_stall_ms_ema: float | None = None
        async_worker: _AsyncSyncWorker | None = None
        info: dict[str, Any] = {
            "config_sha256": "",
            "model_contract_sha256": "",
            "data_contract_sha256": "",
            "frozen_sha256": "",
            "gpu_name": "CPU",
            "gpu_count": 0,
            "island_world_size": 1,
            "batch_size": 0,
            "precision": "float32",
            "trainable_param_count": 0,
            "frozen_param_count": 0,
            "trainable_bytes": 0,
            "excluded_frozen_bytes": 0,
        }
        hb_thread: _WorkerHeartbeatThread | None = None

        with GracefulStop(timeout=float(cfg.preemption_flush_timeout) + 10.0) as stop:

            def _should_stop() -> bool:
                return bool(stop.reason) or _deadline_exceeded()

            def _register_once(timeout_budget: float, *, raise_on_timeout: bool) -> RegisterResponse | None:
                nonlocal exit_reason
                reg_deadline = time.monotonic() + max(0.05, float(timeout_budget))
                last_reg_err: TransportError | None = None
                attempt = 0
                capabilities = {
                    "gpu_name": info.get("gpu_name"),
                    "gpu_count": int(info.get("gpu_count", 0)),
                    "island_world_size": int(info.get("island_world_size", 1)),
                    "batch_size": int(info.get("batch_size", 0)) or None,
                    "precision": str(info.get("precision", "float32")),
                }
                metadata = {
                    "pid": os.getpid(),
                    "trainable_bytes": int(info["trainable_bytes"]),
                    "excluded_frozen_bytes": int(info["excluded_frozen_bytes"]),
                }
                while True:
                    if stop.reason:
                        exit_reason = f"signal:{stop.reason}"
                        return None
                    if _deadline_exceeded():
                        exit_reason = "max_seconds"
                        return None
                    remaining = reg_deadline - time.monotonic()
                    if remaining <= 0:
                        if raise_on_timeout:
                            if last_reg_err is not None:
                                raise last_reg_err
                            raise TransportError(
                                f"Failed to register with {cfg.master} within {timeout_budget}s"
                            )
                        exit_reason = "master_disconnected"
                        return None
                    probe_client = FederatedClient(
                        cfg.master,
                        token=cfg.token,
                        tls_pin=cfg.tls_pin,
                        connect_timeout=min(float(cfg.connect_timeout), max(0.05, remaining)),
                        sync_timeout=cfg.sync_timeout,
                        max_payload_bytes=cfg.max_payload_bytes,
                        reconnect_max_backoff=cfg.reconnect_max_backoff,
                        quic_streams=cfg.quic_streams,
                        quic_fallback=cfg.quic_fallback,
                        wire_compression=cfg.wire_compression,
                    )
                    try:
                        reg_resp = probe_client.register(
                            info["config_sha256"],
                            info["frozen_sha256"],
                            requested_worker_id=cfg.node_id,
                            metadata=metadata,
                            model_contract_sha256=info.get("model_contract_sha256") or None,
                            data_contract_sha256=info.get("data_contract_sha256") or None,
                            capabilities=capabilities,
                            label=cfg.label,
                            hostname=self._hostname,
                            stop_check=_should_stop,
                        )
                        if (
                            probe_client.active_transport_proto == "tls"
                            and client.scheme == "quic"
                            and client.active_transport_proto == "quic"
                        ):
                            client._switch_to_tls_fallback("inherited fallback from register")
                        return reg_resp
                    except (AuthenticationError, HandshakeMismatchError):
                        raise
                    except WorkerQuarantinedError:
                        exit_reason = "quarantined"
                        return None
                    except TransportError as exc:
                        last_reg_err = exc
                        rem_after = reg_deadline - time.monotonic()
                        if rem_after <= 0:
                            if raise_on_timeout:
                                raise
                            exit_reason = "master_disconnected"
                            return None
                        cap = min(float(cfg.reconnect_max_backoff), 0.1 * (2 ** min(attempt, 16)))
                        attempt += 1
                        delay = min(rem_after, max(min(0.02, cap), random.uniform(0.0, cap)))
                        self._log(
                            f"disconnected (register, attempt={attempt}): {exc}; retrying in {delay:.2f}s"
                        )
                        if _sleep_interruptible(delay, _should_stop):
                            exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                            return None
                    finally:
                        probe_client.close()

            def _reregister_budget() -> float:
                return (
                    float(cfg.reconnect_max_seconds)
                    if cfg.reconnect_max_seconds > 0.0
                    else float(cfg.connect_timeout)
                )

            def _bootstrap_session(
                *,
                is_reregister: bool,
                budget_seconds: float,
            ) -> tuple[TrainableState, int, int, int, int, dict[str, Any]] | None:
                nonlocal worker_id, session_id, coordinator_epoch, bytes_sent, bytes_received
                nonlocal exit_reason, eff_merge_rule, eff_payload_kind, hb_thread, stream_epoch

                if is_reregister:
                    stream_epoch += 1
                    self._log(
                        f"re-registering worker_id={worker_id} stream_epoch={stream_epoch} uri={cfg.master}"
                    )
                    if cfg.reconnect_max_seconds > 0.0:
                        hb_ref = (
                            hb_thread._interval
                            if hb_thread is not None
                            else float(cfg.heartbeat_interval)
                        )
                        jitter_cap = min(
                            2.0,
                            0.25 * max(0.0, float(hb_ref)),
                            max(0.0, float(budget_seconds) * 0.25),
                        )
                        if jitter_cap > 0.0:
                            jitter_s = random.uniform(0.0, jitter_cap)
                            if _sleep_interruptible(jitter_s, _should_stop):
                                exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                                return None

                reg_deadline = time.monotonic() + max(0.05, float(budget_seconds))
                saw_restarting = False
                restart_attempt = 0
                while True:
                    remaining_budget = max(0.05, reg_deadline - time.monotonic())
                    reg = _register_once(remaining_budget, raise_on_timeout=(not is_reregister))
                    if reg is None:
                        return None

                    bytes_sent += int(reg.bytes_sent)
                    bytes_received += int(reg.bytes_received)

                    if reg.phase == "restarting":
                        if cfg.reconnect_max_seconds <= 0.0:
                            exit_reason = "master_restarting"
                            return None
                        if not saw_restarting:
                            saw_restarting = True
                            reg_deadline = max(
                                reg_deadline,
                                time.monotonic() + float(cfg.reconnect_max_seconds),
                            )
                        is_reregister = True
                        rem_restart = reg_deadline - time.monotonic()
                        if rem_restart <= 0.0:
                            exit_reason = "master_restarting"
                            return None
                        cap = min(float(cfg.reconnect_max_backoff), 0.25 * (2 ** min(restart_attempt, 16)))
                        restart_attempt += 1
                        delay = min(rem_restart, max(min(0.05, cap), random.uniform(0.0, cap)))
                        self._log(
                            f"master restarting (register, attempt={restart_attempt}); retrying in {delay:.2f}s"
                        )
                        if _sleep_interruptible(delay, _should_stop):
                            exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                            return None
                        continue

                    worker_id = int(reg.worker_id)
                    session_id = str(reg.session_id)
                    coordinator_epoch = str(reg.coordinator_epoch)
                    adopted = self._adopt_swarm_policy(reg)
                    client.set_wire_compression(adopted["wire_compression"])
                    eff_merge_rule = adopted["merge_rule"]
                    eff_payload_kind = adopted["payload_kind"]
                    self._log(
                        f"registered worker_id={worker_id} master_version={reg.master_version} "
                        f"phase={reg.phase} uri={cfg.master} wire_dtype={adopted['wire_dtype']} "
                        f"opt_sync={adopted['sync_optimizer_state']} async_sync={adopted['async_sync']}"
                    )

                    if hb_thread is None:
                        hb_thread = _WorkerHeartbeatThread(
                            client,
                            worker_id=worker_id,
                            session_id=session_id,
                            coordinator_epoch=coordinator_epoch,
                            heartbeat_interval=adopted["heartbeat_interval"],
                        )
                        hb_thread.update_progress(state="warmup" if reg.phase == "warmup" else "training")
                        hb_thread.start()
                    else:
                        hb_thread.update_session(
                            worker_id,
                            session_id,
                            coordinator_epoch,
                            heartbeat_interval=adopted["heartbeat_interval"],
                            phase=reg.phase,
                        )

                    if reg.phase in ("cooldown", "stopped"):
                        exit_reason = f"master_{reg.phase}"
                        return None

                    init_payload: Any = None
                    base_ver = int(reg.master_version)
                    m_step = int(reg.master_step)

                    if reg.phase == "active":
                        init_payload = reg.state_payload
                    elif reg.phase == "warmup":
                        hb_thread.update_progress(state="warmup")
                        poll_reconnect_deadline = (
                            time.monotonic() + float(cfg.reconnect_max_seconds)
                            if cfg.reconnect_max_seconds > 0.0
                            else time.monotonic()
                        )
                        poll_attempt = 0
                        need_rereg = False
                        while True:
                            if _should_stop():
                                exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                                return None
                            try:
                                active = client.wait_for_active(
                                    worker_id,
                                    poll_interval=min(1.0, cfg.connect_timeout),
                                    stop_check=_should_stop,
                                    session_id=session_id,
                                    coordinator_epoch=coordinator_epoch,
                                )
                            except (AuthenticationError, HandshakeMismatchError):
                                raise
                            except WorkerQuarantinedError:
                                exit_reason = "quarantined"
                                return None
                            except ReRegisterRequiredError:
                                need_rereg = True
                                break
                            except TransportError as exc:
                                if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                                    exit_reason = f"master_{hb_thread.master_phase}"
                                    return None
                                if hb_thread is not None and hb_thread.re_register_needed.is_set():
                                    if hb_thread.master_phase == "restarting" and cfg.reconnect_max_seconds <= 0.0:
                                        exit_reason = "master_restarting"
                                        return None
                                    need_rereg = True
                                    break
                                if cfg.reconnect_max_seconds <= 0.0 or time.monotonic() >= poll_reconnect_deadline:
                                    exit_reason = "master_disconnected"
                                    return None
                                cap = min(float(cfg.reconnect_max_backoff), 0.25 * (2 ** min(poll_attempt, 16)))
                                poll_attempt += 1
                                delay = min(
                                    max(0.0, poll_reconnect_deadline - time.monotonic()),
                                    max(min(0.05, cap), random.uniform(0.0, cap)),
                                )
                                self._log(
                                    f"disconnected (poll_warmup, attempt={poll_attempt}): {exc}; retrying in {delay:.2f}s"
                                )
                                if _sleep_interruptible(delay, _should_stop):
                                    exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                                    return None
                                continue

                            bytes_sent += int(active.bytes_sent)
                            bytes_received += int(active.bytes_received)
                            if active.phase == "restarting":
                                if cfg.reconnect_max_seconds <= 0.0:
                                    exit_reason = "master_restarting"
                                    return None
                                self._log(
                                    f"master restarting (poll_warmup); re-registering worker_id={worker_id} uri={cfg.master}"
                                )
                                if hb_thread is not None:
                                    hb_thread.re_register_needed.set()
                                need_rereg = True
                                break
                            if active.phase != "active":
                                if stop.reason:
                                    exit_reason = f"signal:{stop.reason}"
                                elif _deadline_exceeded():
                                    exit_reason = "max_seconds"
                                else:
                                    exit_reason = f"master_{active.phase}"
                                return None
                            init_payload = active.state_payload
                            base_ver = int(active.master_version)
                            m_step = int(active.master_step)
                            if active.coordinator_epoch:
                                coordinator_epoch = active.coordinator_epoch
                            self._log(
                                f"warmup complete worker_id={worker_id} "
                                f"master_version={base_ver} master_step={m_step}"
                            )
                            break

                        if need_rereg:
                            if (
                                cfg.reconnect_max_seconds <= 0.0
                                and hb_thread is not None
                                and hb_thread.master_phase == "restarting"
                            ):
                                exit_reason = "master_restarting"
                                return None
                            is_reregister = True
                            reg_deadline = time.monotonic() + _reregister_budget()
                            stream_epoch += 1
                            self._log(
                                f"re-registering worker_id={worker_id} stream_epoch={stream_epoch} uri={cfg.master}"
                            )
                            if cfg.reconnect_max_seconds > 0.0:
                                hb_ref = (
                                    hb_thread._interval
                                    if hb_thread is not None
                                    else float(cfg.heartbeat_interval)
                                )
                                rem_budget = max(0.05, reg_deadline - time.monotonic())
                                jitter_cap = min(
                                    2.0,
                                    0.25 * max(0.0, float(hb_ref)),
                                    max(0.0, float(rem_budget) * 0.25),
                                )
                                if jitter_cap > 0.0:
                                    jitter_s = random.uniform(0.0, jitter_cap)
                                    if _sleep_interruptible(jitter_s, _should_stop):
                                        exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                                        return None
                            continue

                    if init_payload is None:
                        return None

                    v0 = TrainableState.from_wire_dict(init_payload)
                    island.seed_island(worker_id, stream_epoch=stream_epoch)
                    opt_mode = adopted["sync_optimizer_state"]
                    bootstrap_opt_mode = "master" if (opt_mode == "local" and v0.optimizers is not None) else opt_mode
                    island.apply_trainable_state(
                        v0,
                        sync_step=m_step,
                        sync_optimizer_mode=bootstrap_opt_mode,
                        apply_ema=(adopted["ema_mode"] == "merge"),
                    )
                    hb_thread.update_progress(state="training", local_step=total_local_steps)
                    eff_sync_every = adopted["sync_every_steps"]
                    raw_stagger = max(0, int(reg.initial_stagger_steps))
                    stagger_steps = raw_stagger % eff_sync_every if eff_sync_every > 1 else 0
                    return v0, base_ver, m_step, stagger_steps, raw_stagger, adopted

            try:
                island.start()
                info = island.federated_info()
                spec = island.state_spec

                boot = _bootstrap_session(
                    is_reregister=False,
                    budget_seconds=float(cfg.connect_timeout),
                )
                if boot is not None:
                    base_state, base_version, base_master_step, initial_stagger, raw_initial_stagger, adopted = boot
                    round_idx = 0
                    round_seq = 0
                    carried_steps = 0
                    carried_metrics: _RoundMetricsAccumulator | None = None

                    def _current_gpu_util_pct() -> float:
                        denom = train_seconds + snapshot_seconds + sync_stall_seconds + apply_seconds
                        if denom <= 1e-9:
                            return 100.0
                        return max(0.0, min(100.0, 100.0 * train_seconds / denom))

                    def _update_stall_ema(round_stall_s: float) -> None:
                        nonlocal sync_stall_ms_ema
                        ms = max(0.0, float(round_stall_s) * 1000.0)
                        sync_stall_ms_ema = ms if sync_stall_ms_ema is None else (0.7 * sync_stall_ms_ema + 0.3 * ms)

                    def _send_preemption_flush(
                        *,
                        flush_steps: int,
                        flush_base_state: TrainableState,
                        flush_base_version: int,
                        flush_base_master_step: int,
                        flush_metrics: dict[str, Any],
                        flush_payload_kind: str,
                        flush_wire_dtype: str,
                        flush_include_ema: bool,
                        flush_timeout: float,
                    ) -> None:
                        nonlocal round_seq, bytes_sent, bytes_received, sync_count, rejected_count
                        nonlocal preemption_flushed, flushed_deregistered, exit_reason, snapshot_seconds
                        if flush_steps < int(cfg.min_flush_steps) or worker_id is None:
                            self._log(
                                f"preemption ({stop.reason}): skipping flush "
                                f"({flush_steps} < min_flush_steps={cfg.min_flush_steps})"
                            )
                            exit_reason = f"signal:{stop.reason}"
                            return
                        round_steps_history.append(flush_steps)
                        round_seq += 1
                        flush_sync_id = f"{session_id}:{round_seq}"
                        self._log(
                            f"preemption ({stop.reason}): flushing {flush_steps} steps (weights-only)"
                        )
                        t_sn = time.monotonic()
                        cur_st = island.extract_trainable_state(
                            base_buffers=flush_base_state.buffers,
                            include_optimizer=False,
                            include_ema=flush_include_ema,
                        )
                        snapshot_seconds += max(0.0, time.monotonic() - t_sn)
                        if flush_payload_kind == "delta":
                            wire_pl = compute_delta(
                                cur_st,
                                flush_base_state,
                                spec,
                                wire_dtype=flush_wire_dtype,
                            ).to_wire_dict()
                        else:
                            cur_st.prior_touched_rows = compute_touched_prior_rows(
                                cur_st.params,
                                flush_base_state.params,
                                spec,
                            )
                            wire_pl = cur_st.to_wire_dict(wire_dtype=flush_wire_dtype)
                        if hb_thread is not None:
                            hb_thread.update_progress(state="syncing")
                        try:
                            flush_reply = client.sync(
                                worker_id,
                                base_version=flush_base_version,
                                local_steps=flush_steps,
                                payload_kind=flush_payload_kind,
                                payload=wire_pl,
                                sync_id=flush_sync_id,
                                session_id=session_id,
                                coordinator_epoch=coordinator_epoch,
                                base_master_step=flush_base_master_step,
                                final_flush=True,
                                want_state=False,
                                disconnect_reason=f"preempted:{stop.reason}",
                                round_metrics=flush_metrics,
                                io_timeout=max(0.5, float(flush_timeout)),
                            )
                        except (TransportError, OSError) as exc:
                            self._log(f"preemption flush failed: {exc}")
                            exit_reason = f"signal:{stop.reason}"
                        else:
                            bytes_sent += int(flush_reply.bytes_sent)
                            bytes_received += int(flush_reply.bytes_received)
                            self._log(
                                f"preemption flush complete status={flush_reply.merge_status} "
                                f"ver={flush_reply.master_version} "
                                f"mb_sent={flush_reply.bytes_sent / (1024.0 * 1024.0):.2f}"
                            )
                            if (
                                flush_reply.merge_status not in ("phase_ended", "restarting")
                                and flush_reply.phase != "restarting"
                            ):
                                sync_count += 1
                                if str(flush_reply.merge_status).startswith("rejected"):
                                    rejected_count += 1
                                preemption_flushed = True
                                flushed_deregistered = True
                                exit_reason = f"preempted_flushed:{stop.reason}"
                            else:
                                exit_reason = f"master_{flush_reply.phase}"

                    while True:
                        if hb_thread is not None and hb_thread.quarantined.is_set():
                            exit_reason = "quarantined"
                            break
                        if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                            exit_reason = f"master_{hb_thread.master_phase}"
                            break
                        if stop.reason:
                            exit_reason = f"signal:{stop.reason}"
                            break
                        if _deadline_exceeded():
                            exit_reason = "max_seconds"
                            break
                        if self.stop_after_steps is not None and total_local_steps >= self.stop_after_steps:
                            exit_reason = "stop_after_steps"
                            break

                        if hb_thread is not None and hb_thread.re_register_needed.is_set():
                            if hb_thread.master_phase == "restarting" and cfg.reconnect_max_seconds <= 0.0:
                                exit_reason = "master_restarting"
                                break
                            re_register_count += 1
                            reboot = _bootstrap_session(
                                is_reregister=True,
                                budget_seconds=_reregister_budget(),
                            )
                            if reboot is None:
                                break
                            (
                                base_state,
                                base_version,
                                base_master_step,
                                initial_stagger,
                                raw_initial_stagger,
                                adopted,
                            ) = reboot
                            round_idx = 0
                            round_seq = 0
                            carried_steps = 0
                            carried_metrics = None
                            continue

                        eff_sync_every = int(adopted["sync_every_steps"])
                        eff_max_round_s = float(adopted["max_round_seconds"])
                        eff_min_round_steps = int(adopted["min_round_steps"])
                        eff_stagger_offset = int(adopted["stagger_offset"])
                        eff_opt_sync = str(adopted["sync_optimizer_state"])
                        eff_ema_mode = str(adopted["ema_mode"])
                        eff_wire_dtype = str(adopted["wire_dtype"])
                        eff_async_sync = bool(adopted["async_sync"])
                        eff_async_sync_used = eff_async_sync
                        eff_reverse_merge_alpha = float(adopted["reverse_merge_alpha"])
                        eff_max_overlap_cfg = int(adopted["max_overlap_steps"])
                        include_opt = eff_opt_sync in ("merge", "moments_only")
                        include_ema = eff_ema_mode == "merge"

                        if round_idx == 0:
                            round_target = eff_sync_every + initial_stagger
                        else:
                            round_target = eff_sync_every
                        round_max_seconds = _compute_round_max_seconds(
                            eff_max_round_s,
                            round_idx=round_idx,
                            initial_stagger=initial_stagger,
                            eff_sync_every=eff_sync_every,
                            raw_stagger_steps=raw_initial_stagger,
                            stagger_offset=eff_stagger_offset,
                        )
                        if self.stop_after_steps is not None:
                            remaining_total = self.stop_after_steps - total_local_steps
                            round_target = min(round_target, carried_steps + remaining_total)
                        if round_target <= 0:
                            exit_reason = "stop_after_steps"
                            break

                        if carried_steps > 0 and carried_metrics is not None:
                            local_steps_done = carried_steps
                            active_metrics = carried_metrics
                            carried_steps = 0
                            carried_metrics = None
                        else:
                            local_steps_done = 0
                            active_metrics = _RoundMetricsAccumulator()

                        if hb_thread is not None:
                            hb_thread.update_progress(
                                state="training",
                                local_step=total_local_steps,
                                round_steps_done=local_steps_done,
                                round_target=round_target,
                                gpu_util_pct=_current_gpu_util_pct(),
                                sync_stall_ms_ema=sync_stall_ms_ema,
                                async_overlap_enabled=eff_async_sync,
                            )

                        while local_steps_done < round_target:
                            if stop.reason or _deadline_exceeded():
                                break
                            if self.stop_after_steps is not None and total_local_steps >= self.stop_after_steps:
                                break
                            if hb_thread is not None and (
                                hb_thread.quarantined.is_set()
                                or hb_thread.re_register_needed.is_set()
                                or hb_thread.master_phase in ("cooldown", "stopped")
                            ):
                                break

                            t_step0 = time.monotonic()
                            completed = island.update()
                            train_seconds += max(0.0, time.monotonic() - t_step0)
                            local_steps_done += 1
                            total_local_steps += 1
                            active_metrics.record_step(completed.metrics)

                            elapsed_round = max(1e-6, time.monotonic() - active_metrics.round_start)
                            if hb_thread is not None:
                                hb_thread.update_progress(
                                    local_step=total_local_steps,
                                    round_steps_done=local_steps_done,
                                    round_target=round_target,
                                    local_steps_per_second=float(local_steps_done) / elapsed_round,
                                    gpu_util_pct=_current_gpu_util_pct(),
                                    sync_stall_ms_ema=sync_stall_ms_ema,
                                    async_overlap_enabled=eff_async_sync,
                                )

                            if (
                                round_max_seconds > 0.0
                                and elapsed_round >= round_max_seconds
                                and local_steps_done >= eff_min_round_steps
                            ):
                                break

                        if hb_thread is not None and hb_thread.quarantined.is_set():
                            exit_reason = "quarantined"
                            break
                        if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                            exit_reason = f"master_{hb_thread.master_phase}"
                            break
                        if hb_thread is not None and hb_thread.re_register_needed.is_set():
                            if hb_thread.master_phase == "restarting" and cfg.reconnect_max_seconds <= 0.0:
                                exit_reason = "master_restarting"
                                break
                            re_register_count += 1
                            reboot = _bootstrap_session(
                                is_reregister=True,
                                budget_seconds=_reregister_budget(),
                            )
                            if reboot is None:
                                break
                            (
                                base_state,
                                base_version,
                                base_master_step,
                                initial_stagger,
                                raw_initial_stagger,
                                adopted,
                            ) = reboot
                            round_idx = 0
                            round_seq = 0
                            carried_steps = 0
                            carried_metrics = None
                            continue

                        if local_steps_done == 0:
                            if stop.reason:
                                exit_reason = f"signal:{stop.reason}"
                            elif _deadline_exceeded():
                                exit_reason = "max_seconds"
                            else:
                                exit_reason = "stop_after_steps"
                            break

                        round_metrics = active_metrics.to_round_metrics(
                            batch_size=int(info.get("batch_size", 0)),
                            precision=str(info.get("precision", "float32")),
                        )

                        # Spot preemption fast-flush path on SIGTERM/SIGINT mid-round.
                        if stop.reason:
                            _send_preemption_flush(
                                flush_steps=local_steps_done,
                                flush_base_state=base_state,
                                flush_base_version=base_version,
                                flush_base_master_step=base_master_step,
                                flush_metrics=round_metrics,
                                flush_payload_kind=eff_payload_kind,
                                flush_wire_dtype=eff_wire_dtype,
                                flush_include_ema=include_ema,
                                flush_timeout=float(cfg.preemption_flush_timeout),
                            )
                            break

                        round_steps_history.append(local_steps_done)
                        round_seq += 1
                        sync_id = f"{session_id}:{round_seq}"

                        # ==========================================================
                        # Path A: Zero-Stall Async Sync Overlap + Reverse-Merge
                        # ==========================================================
                        if eff_async_sync:
                            if async_worker is None:
                                async_worker = _AsyncSyncWorker(
                                    client=client,
                                    spec=spec,
                                    reconnect_max_seconds=float(cfg.reconnect_max_seconds),
                                    reconnect_max_backoff=float(cfg.reconnect_max_backoff),
                                    log_fn=self._log,
                                )

                            # Extract full mutable buffers (base_buffers=None) so async
                            # reverse-merge has exact pre-overlap BN statistics for
                            # master_buf + alpha * (cur_buf - snap_buf); compute_delta
                            # still strips unchanged buffers before wire transmission.
                            t_snap0 = time.monotonic()
                            snap_state = island.extract_trainable_state(
                                base_buffers=None,
                                include_optimizer=include_opt,
                                include_ema=include_ema,
                            )
                            dt_snap = max(0.0, time.monotonic() - t_snap0)
                            snapshot_seconds += dt_snap

                            assert worker_id is not None
                            async_worker.submit(
                                worker_id=worker_id,
                                session_id=session_id,
                                coordinator_epoch=coordinator_epoch,
                                snap_state=snap_state,
                                base_state=base_state,
                                base_version=base_version,
                                base_master_step=base_master_step,
                                local_steps=local_steps_done,
                                payload_kind=eff_payload_kind,
                                wire_dtype=eff_wire_dtype,
                                sync_id=sync_id,
                                round_seq=round_seq,
                                round_metrics=round_metrics,
                                stop_check=_should_stop,
                                stop_reason_fn=lambda: stop.reason,
                                deadline_exceeded_fn=_deadline_exceeded,
                                hb_thread=hb_thread,
                            )

                            overlap_steps = 0
                            overlap_metrics = _RoundMetricsAccumulator()
                            eff_max_overlap = (
                                eff_max_overlap_cfg if eff_max_overlap_cfg > 0 else max(1, eff_sync_every)
                            )
                            dt_wait_stall = 0.0
                            async_res: _AsyncSyncResult | None = None
                            preempted_in_flight = False

                            while True:
                                polled = async_worker.poll_completed()
                                if polled is not None:
                                    async_res = polled
                                    break

                                if stop.reason:
                                    preempted_in_flight = True
                                    break
                                if hb_thread is not None and hb_thread.quarantined.is_set():
                                    async_worker.cancel()
                                    exit_reason = "quarantined"
                                    break
                                if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                                    async_worker.cancel()
                                    exit_reason = f"master_{hb_thread.master_phase}"
                                    break
                                if hb_thread is not None and hb_thread.re_register_needed.is_set():
                                    async_worker.cancel()
                                    async_res = async_worker.wait_completed(timeout=2.0)
                                    break

                                hit_budget = _deadline_exceeded() or (
                                    self.stop_after_steps is not None and total_local_steps >= self.stop_after_steps
                                )
                                if hit_budget or overlap_steps >= eff_max_overlap:
                                    if hb_thread is not None:
                                        hb_thread.update_progress(state="syncing")
                                    t_w0 = time.monotonic()
                                    waited = async_worker.wait_completed(timeout=0.05)
                                    dt_w = max(0.0, time.monotonic() - t_w0)
                                    sync_stall_seconds += dt_w
                                    dt_wait_stall += dt_w
                                    if waited is not None:
                                        async_res = waited
                                        break
                                    continue

                                t_st0 = time.monotonic()
                                completed_ov = island.update()
                                train_seconds += max(0.0, time.monotonic() - t_st0)
                                overlap_steps += 1
                                total_local_steps += 1
                                overlap_metrics.record_step(completed_ov.metrics)

                                elapsed_ov = max(1e-6, time.monotonic() - overlap_metrics.round_start)
                                if hb_thread is not None:
                                    hb_thread.update_progress(
                                        state="training",
                                        local_step=total_local_steps,
                                        round_steps_done=overlap_steps,
                                        round_target=eff_sync_every,
                                        local_steps_per_second=float(overlap_steps) / elapsed_ov,
                                        gpu_util_pct=_current_gpu_util_pct(),
                                        sync_stall_ms_ema=sync_stall_ms_ema,
                                        async_overlap_enabled=True,
                                    )

                            # Handle SIGTERM preemption while an async sync was in flight.
                            if preempted_in_flight:
                                in_flight_wait_budget = min(float(cfg.preemption_flush_timeout) * 0.5, 10.0)
                                t_pw0 = time.monotonic()
                                async_res = async_worker.wait_completed(timeout=max(0.1, in_flight_wait_budget))
                                elapsed_pw = time.monotonic() - t_pw0
                                remaining_flush_budget = max(0.5, float(cfg.preemption_flush_timeout) - elapsed_pw)

                                in_flight_committed = False
                                if async_res is not None and async_res.reply is not None:
                                    bytes_sent += int(async_res.reply.bytes_sent)
                                    bytes_received += int(async_res.reply.bytes_received)
                                    if (
                                        async_res.reply.merge_status not in ("quarantined", "phase_ended", "restarting")
                                        and async_res.reply.phase not in ("cooldown", "stopped", "restarting")
                                    ):
                                        sync_count += 1
                                        is_rej_pf = str(async_res.reply.merge_status).startswith("rejected")
                                        if is_rej_pf:
                                            rejected_count += 1
                                        elif async_res.master_state is not None:
                                            t_ap0 = time.monotonic()
                                            if overlap_steps > 0:
                                                island.apply_reverse_merge(
                                                    async_res.master_state,
                                                    async_res.snap_state,
                                                    alpha=eff_reverse_merge_alpha,
                                                    sync_step=int(async_res.reply.master_step),
                                                    sync_optimizer_mode=eff_opt_sync,
                                                    apply_ema=include_ema,
                                                )
                                                async_overlap_rounds += 1
                                                async_overlap_steps += overlap_steps
                                            else:
                                                island.apply_trainable_state(
                                                    async_res.master_state,
                                                    sync_step=int(async_res.reply.master_step),
                                                    sync_optimizer_mode=eff_opt_sync,
                                                    apply_ema=include_ema,
                                                )
                                            apply_seconds += max(0.0, time.monotonic() - t_ap0)
                                            base_state = async_res.master_state
                                            base_version = int(async_res.reply.master_version)
                                            base_master_step = int(async_res.reply.master_step)
                                            in_flight_committed = True
                                else:
                                    async_worker.cancel()

                                if in_flight_committed:
                                    flush_steps_pf = (
                                        max(1, int(round(overlap_steps * eff_reverse_merge_alpha)))
                                        if (overlap_steps > 0 and eff_reverse_merge_alpha > 0.0)
                                        else 0
                                    )
                                    flush_rm_pf = overlap_metrics.to_round_metrics(
                                        batch_size=int(info.get("batch_size", 0)),
                                        precision=str(info.get("precision", "float32")),
                                    )
                                    if flush_steps_pf >= int(cfg.min_flush_steps):
                                        _send_preemption_flush(
                                            flush_steps=flush_steps_pf,
                                            flush_base_state=base_state,
                                            flush_base_version=base_version,
                                            flush_base_master_step=base_master_step,
                                            flush_metrics=flush_rm_pf,
                                            flush_payload_kind=eff_payload_kind,
                                            flush_wire_dtype=eff_wire_dtype,
                                            flush_include_ema=include_ema,
                                            flush_timeout=remaining_flush_budget,
                                        )
                                    else:
                                        preemption_flushed = True
                                        exit_reason = f"preempted_flushed:{stop.reason}"
                                else:
                                    total_unflushed = local_steps_done + overlap_steps
                                    flush_rm_pf = overlap_metrics.to_round_metrics(
                                        batch_size=int(info.get("batch_size", 0)),
                                        precision=str(info.get("precision", "float32")),
                                    ) if overlap_steps > 0 else round_metrics
                                    _send_preemption_flush(
                                        flush_steps=total_unflushed,
                                        flush_base_state=base_state,
                                        flush_base_version=base_version,
                                        flush_base_master_step=base_master_step,
                                        flush_metrics=flush_rm_pf,
                                        flush_payload_kind=eff_payload_kind,
                                        flush_wire_dtype=eff_wire_dtype,
                                        flush_include_ema=include_ema,
                                        flush_timeout=remaining_flush_budget,
                                    )
                                break

                            if hb_thread is not None and hb_thread.quarantined.is_set():
                                exit_reason = "quarantined"
                                break
                            if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                                exit_reason = f"master_{hb_thread.master_phase}"
                                break

                            need_rereg_async = (
                                (async_res is not None and async_res.need_reregister)
                                or (hb_thread is not None and hb_thread.re_register_needed.is_set())
                            )
                            if async_res is not None and async_res.fatal_error is not None:
                                raise async_res.fatal_error
                            if need_rereg_async:
                                if (
                                    hb_thread is not None
                                    and hb_thread.master_phase == "restarting"
                                    and cfg.reconnect_max_seconds <= 0.0
                                ):
                                    exit_reason = "master_restarting"
                                    break
                                if hb_thread is not None:
                                    hb_thread.re_register_needed.set()
                                re_register_count += 1
                                reboot = _bootstrap_session(
                                    is_reregister=True,
                                    budget_seconds=_reregister_budget(),
                                )
                                if reboot is None:
                                    break
                                (
                                    base_state,
                                    base_version,
                                    base_master_step,
                                    initial_stagger,
                                    raw_initial_stagger,
                                    adopted,
                                ) = reboot
                                round_idx = 0
                                round_seq = 0
                                carried_steps = 0
                                carried_metrics = None
                                continue

                            if async_res is None or async_res.reply is None:
                                if async_res is not None and async_res.exit_reason:
                                    exit_reason = async_res.exit_reason
                                break

                            reply = async_res.reply
                            bytes_sent += int(reply.bytes_sent)
                            bytes_received += int(reply.bytes_received)

                            if reply.merge_status == "quarantined":
                                exit_reason = "quarantined"
                                break
                            if reply.phase == "restarting" or reply.merge_status == "restarting":
                                if cfg.reconnect_max_seconds <= 0.0:
                                    exit_reason = "master_restarting"
                                    break
                                self._log(
                                    f"master restarting (async sync); re-registering worker_id={worker_id} uri={cfg.master}"
                                )
                                if hb_thread is not None:
                                    hb_thread.re_register_needed.set()
                                re_register_count += 1
                                reboot = _bootstrap_session(
                                    is_reregister=True,
                                    budget_seconds=_reregister_budget(),
                                )
                                if reboot is None:
                                    break
                                (
                                    base_state,
                                    base_version,
                                    base_master_step,
                                    initial_stagger,
                                    raw_initial_stagger,
                                    adopted,
                                ) = reboot
                                round_idx = 0
                                round_seq = 0
                                carried_steps = 0
                                carried_metrics = None
                                continue
                            if reply.phase in ("cooldown", "stopped") or reply.merge_status == "phase_ended":
                                exit_reason = f"master_{reply.phase}"
                                break

                            sync_count += 1
                            is_rejected_async = str(reply.merge_status).startswith("rejected")
                            if is_rejected_async:
                                rejected_count += 1

                            new_state = async_res.master_state
                            if new_state is None and reply.state_payload is not None:
                                new_state = _decode_reply_state(
                                    reply.state_payload,
                                    base_state,
                                    spec,
                                    expected_base_version=base_version,
                                    reply_state_kind=reply.state_kind,
                                    reply_delta_base_version=reply.delta_base_version,
                                )

                            dt_apply = 0.0
                            if new_state is not None:
                                t_ap0 = time.monotonic()
                                if is_rejected_async:
                                    # NEVER reverse-merge on rejected sync: hard-reset cleanly to Master.
                                    island.apply_trainable_state(
                                        new_state,
                                        sync_step=int(reply.master_step),
                                        sync_optimizer_mode=eff_opt_sync,
                                        apply_ema=include_ema,
                                    )
                                    carried_steps = 0
                                    carried_metrics = None
                                elif overlap_steps > 0:
                                    island.apply_reverse_merge(
                                        new_state,
                                        async_res.snap_state,
                                        alpha=eff_reverse_merge_alpha,
                                        sync_step=int(reply.master_step),
                                        sync_optimizer_mode=eff_opt_sync,
                                        apply_ema=include_ema,
                                    )
                                    async_overlap_rounds += 1
                                    async_overlap_steps += overlap_steps
                                    if eff_reverse_merge_alpha > 0.0:
                                        carried_steps = max(1, int(round(overlap_steps * eff_reverse_merge_alpha)))
                                        carried_metrics = overlap_metrics
                                    else:
                                        carried_steps = 0
                                        carried_metrics = None
                                else:
                                    island.apply_trainable_state(
                                        new_state,
                                        sync_step=int(reply.master_step),
                                        sync_optimizer_mode=eff_opt_sync,
                                        apply_ema=include_ema,
                                    )
                                    carried_steps = 0
                                    carried_metrics = None
                                dt_apply = max(0.0, time.monotonic() - t_ap0)
                                apply_seconds += dt_apply
                                base_state = new_state
                                base_version = int(reply.master_version)
                                base_master_step = int(reply.master_step)
                            else:
                                carried_steps = 0
                                carried_metrics = None

                            _update_stall_ema(dt_snap + dt_wait_stall + dt_apply)
                            self._log(
                                f"async sync round={round_idx + 1} steps={local_steps_done} "
                                f"overlap={overlap_steps} ver={reply.master_version} "
                                f"status={reply.merge_status} gpu_util={_current_gpu_util_pct():.1f}% "
                                f"stall_ms={(dt_snap + dt_wait_stall + dt_apply) * 1000.0:.1f}"
                            )
                            if hb_thread is not None:
                                hb_thread.update_progress(
                                    state="training",
                                    round_steps_done=carried_steps,
                                    gpu_util_pct=_current_gpu_util_pct(),
                                    sync_stall_ms_ema=sync_stall_ms_ema,
                                    async_overlap_enabled=True,
                                )
                            round_idx += 1
                            continue

                        # ==========================================================
                        # Path B: Synchronous (Blocking) Sync Path (default)
                        # ==========================================================
                        t_snap0 = time.monotonic()
                        cur_state = island.extract_trainable_state(
                            base_buffers=base_state.buffers,
                            include_optimizer=include_opt,
                            include_ema=include_ema,
                        )
                        dt_snap = max(0.0, time.monotonic() - t_snap0)
                        snapshot_seconds += dt_snap

                        t_stall0 = time.monotonic()
                        if eff_payload_kind == "delta":
                            wire_payload = compute_delta(
                                cur_state,
                                base_state,
                                spec,
                                wire_dtype=eff_wire_dtype,
                            ).to_wire_dict()
                        else:
                            cur_state.prior_touched_rows = compute_touched_prior_rows(
                                cur_state.params,
                                base_state.params,
                                spec,
                            )
                            wire_payload = cur_state.to_wire_dict(wire_dtype=eff_wire_dtype)

                        if hb_thread is not None:
                            hb_thread.update_progress(state="syncing")

                        # Resilient full-jitter backoff retry loop reusing the exact same sync_id.
                        sync_reconnect_deadline = (
                            time.monotonic() + float(cfg.reconnect_max_seconds)
                            if cfg.reconnect_max_seconds > 0.0
                            else time.monotonic()
                        )
                        sync_attempt = 0
                        reply = None
                        need_reregister = False

                        while True:
                            assert worker_id is not None
                            try:
                                reply = client.sync(
                                    worker_id,
                                    base_version=base_version,
                                    local_steps=local_steps_done,
                                    payload_kind=eff_payload_kind,
                                    payload=wire_payload,
                                    sync_id=sync_id,
                                    session_id=session_id,
                                    coordinator_epoch=coordinator_epoch,
                                    base_master_step=base_master_step,
                                    round_metrics=round_metrics,
                                )
                                break
                            except (AuthenticationError, HandshakeMismatchError):
                                raise
                            except WorkerQuarantinedError:
                                exit_reason = "quarantined"
                                break
                            except ReRegisterRequiredError:
                                need_reregister = True
                                break
                            except TransportError as exc:
                                if hb_thread is not None and hb_thread.quarantined.is_set():
                                    exit_reason = "quarantined"
                                    break
                                if hb_thread is not None and hb_thread.master_phase in ("cooldown", "stopped"):
                                    exit_reason = f"master_{hb_thread.master_phase}"
                                    break
                                if hb_thread is not None and hb_thread.re_register_needed.is_set():
                                    if hb_thread.master_phase == "restarting" and cfg.reconnect_max_seconds <= 0.0:
                                        exit_reason = "master_restarting"
                                        break
                                    need_reregister = True
                                    break
                                if stop.reason:
                                    exit_reason = f"signal:{stop.reason}"
                                    break
                                if _deadline_exceeded():
                                    exit_reason = "max_seconds"
                                    break
                                if cfg.reconnect_max_seconds <= 0.0 or time.monotonic() >= sync_reconnect_deadline:
                                    exit_reason = "master_disconnected"
                                    break
                                cap = min(float(cfg.reconnect_max_backoff), 0.25 * (2 ** min(sync_attempt, 16)))
                                sync_attempt += 1
                                delay = min(
                                    max(0.0, sync_reconnect_deadline - time.monotonic()),
                                    max(min(0.05, cap), random.uniform(0.0, cap)),
                                )
                                self._log(
                                    f"disconnected (sync, attempt={sync_attempt}): {exc}; retrying in {delay:.2f}s"
                                )
                                if _sleep_interruptible(delay, _should_stop):
                                    exit_reason = f"signal:{stop.reason}" if stop.reason else "max_seconds"
                                    break

                        dt_sync_stall = max(0.0, time.monotonic() - t_stall0)
                        sync_stall_seconds += dt_sync_stall

                        if need_reregister:
                            if hb_thread is not None:
                                hb_thread.re_register_needed.set()
                            re_register_count += 1
                            reboot = _bootstrap_session(
                                is_reregister=True,
                                budget_seconds=_reregister_budget(),
                            )
                            if reboot is None:
                                break
                            (
                                base_state,
                                base_version,
                                base_master_step,
                                initial_stagger,
                                raw_initial_stagger,
                                adopted,
                            ) = reboot
                            round_idx = 0
                            round_seq = 0
                            continue

                        if reply is None:
                            break

                        bytes_sent += int(reply.bytes_sent)
                        bytes_received += int(reply.bytes_received)

                        if reply.merge_status == "quarantined":
                            exit_reason = "quarantined"
                            break
                        if reply.phase == "restarting" or reply.merge_status == "restarting":
                            if cfg.reconnect_max_seconds <= 0.0:
                                exit_reason = "master_restarting"
                                break
                            self._log(
                                f"master restarting (sync); re-registering worker_id={worker_id} uri={cfg.master}"
                            )
                            if hb_thread is not None:
                                hb_thread.re_register_needed.set()
                            re_register_count += 1
                            reboot = _bootstrap_session(
                                is_reregister=True,
                                budget_seconds=_reregister_budget(),
                            )
                            if reboot is None:
                                break
                            (
                                base_state,
                                base_version,
                                base_master_step,
                                initial_stagger,
                                raw_initial_stagger,
                                adopted,
                            ) = reboot
                            round_idx = 0
                            round_seq = 0
                            continue
                        if reply.phase in ("cooldown", "stopped") or reply.merge_status == "phase_ended":
                            exit_reason = f"master_{reply.phase}"
                            break

                        sync_count += 1
                        if str(reply.merge_status).startswith("rejected"):
                            rejected_count += 1
                        self._log(
                            f"sync round={round_idx + 1} steps={local_steps_done} "
                            f"ver={reply.master_version} status={reply.merge_status} "
                            f"mb_sent={reply.bytes_sent / (1024.0 * 1024.0):.2f} "
                            f"mb_recv={reply.bytes_received / (1024.0 * 1024.0):.2f}"
                        )

                        dt_apply = 0.0
                        if reply.state_payload is not None:
                            t_dec_ap0 = time.monotonic()
                            new_state = _decode_reply_state(
                                reply.state_payload,
                                base_state,
                                spec,
                                expected_base_version=base_version,
                                reply_state_kind=reply.state_kind,
                                reply_delta_base_version=reply.delta_base_version,
                            )
                            assert new_state is not None
                            island.apply_trainable_state(
                                new_state,
                                sync_step=int(reply.master_step),
                                sync_optimizer_mode=eff_opt_sync,
                                apply_ema=include_ema,
                            )
                            dt_apply = max(0.0, time.monotonic() - t_dec_ap0)
                            apply_seconds += dt_apply
                            base_state = new_state
                            base_version = int(reply.master_version)
                            base_master_step = int(reply.master_step)

                        _update_stall_ema(dt_snap + dt_sync_stall + dt_apply)
                        if hb_thread is not None:
                            hb_thread.update_progress(
                                state="training",
                                round_steps_done=0,
                                gpu_util_pct=_current_gpu_util_pct(),
                                sync_stall_ms_ema=sync_stall_ms_ema,
                                async_overlap_enabled=False,
                            )
                        round_idx += 1
            finally:
                if async_worker is not None:
                    async_worker.close()
                if hb_thread is not None:
                    hb_thread.stop()
                if worker_id is not None and not flushed_deregistered:
                    client.deregister(
                        worker_id,
                        session_id=session_id or None,
                        coordinator_epoch=coordinator_epoch or None,
                        reason=exit_reason,
                    )
                client.close()
                island.shutdown()

        denom_util = train_seconds + snapshot_seconds + sync_stall_seconds + apply_seconds
        final_gpu_util_pct = (
            max(0.0, min(100.0, 100.0 * train_seconds / denom_util))
            if denom_util > 1e-9
            else 100.0
        )

        receipt = {
            "role": "worker",
            "worker_id": worker_id,
            "session_id": session_id,
            "coordinator_epoch": coordinator_epoch,
            "label": cfg.label,
            "pid": os.getpid(),
            "master": cfg.master,
            "transport_proto": client.active_transport_proto,
            "merge_rule": eff_merge_rule,
            "payload_kind": eff_payload_kind,
            "async_sync_enabled": bool(eff_async_sync_used),
            "total_local_steps": int(total_local_steps),
            "sync_count": int(sync_count),
            "rejected_count": int(rejected_count),
            "re_register_count": int(re_register_count),
            "stream_epoch": int(stream_epoch),
            "preemption_flushed": bool(preemption_flushed),
            "round_steps_history": round_steps_history,
            "bytes_sent": int(bytes_sent),
            "bytes_received": int(bytes_received),
            "trainable_bytes": int(info["trainable_bytes"]),
            "excluded_frozen_bytes": int(info["excluded_frozen_bytes"]),
            "train_seconds": round(train_seconds, 4),
            "snapshot_seconds": round(snapshot_seconds, 4),
            "sync_stall_seconds": round(sync_stall_seconds, 4),
            "apply_seconds": round(apply_seconds, 4),
            "async_overlap_steps": int(async_overlap_steps),
            "async_overlap_rounds": int(async_overlap_rounds),
            "gpu_util_pct": round(final_gpu_util_pct, 2),
            "sync_stall_ms_ema": None if sync_stall_ms_ema is None else round(sync_stall_ms_ema, 3),
            "config_sha256": info["config_sha256"],
            "model_contract_sha256": info.get("model_contract_sha256", ""),
            "data_contract_sha256": info.get("data_contract_sha256", ""),
            "frozen_sha256": info["frozen_sha256"],
            "exit_reason": exit_reason,
            "seconds": round(time.monotonic() - started, 4),
        }
        self._log(
            f"exiting worker_id={worker_id} reason={exit_reason} "
            f"local_steps={total_local_steps} syncs={sync_count} rejected={rejected_count} "
            f"mb_sent={bytes_sent / (1024.0 * 1024.0):.2f} "
            f"mb_recv={bytes_received / (1024.0 * 1024.0):.2f}"
        )
        atomic_json(self.run_dir / "worker_receipt.json", receipt)
        return receipt


_JOIN_AGGREGATION_STRATEGIES: tuple[str, ...] = (
    "gradient_allreduce",
    "parameter_average",
    "pseudo_gradient",
)
_DEFAULT_LOCAL_SGD_SYNC_EVERY: int = 8


def _validate_join_aggregation(
    strategy: str | None,
    island_sync_every: int | None,
) -> tuple[str | None, int | None]:
    if strategy is not None:
        if not isinstance(strategy, str) or strategy not in _JOIN_AGGREGATION_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {_JOIN_AGGREGATION_STRATEGIES}, got {strategy!r}"
            )
    if island_sync_every is not None:
        if type(island_sync_every) is not int or island_sync_every < 1:
            raise ValueError(
                f"island_sync_every must be a positive integer >= 1, got {island_sync_every!r}"
            )
        if (strategy is None or strategy == "gradient_allreduce") and island_sync_every != 1:
            raise ValueError(
                "gradient_allreduce requires island_sync_every = 1; "
                "use strategy='parameter_average' or 'pseudo_gradient' for intra-island local SGD"
            )
    return strategy, island_sync_every


def _parse_join_devices(
    devices: str | list[str] | None,
    device: str | None,
    contract_cfg: dict[str, Any],
    *,
    strategy: str | None = None,
    island_sync_every: int | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Resolve local worker device & optional replicated profile for ``join_federated_swarm``."""
    eff_strategy_arg, eff_sync_arg = _validate_join_aggregation(strategy, island_sync_every)
    tokens: list[str] = []
    if devices is not None:
        if isinstance(devices, str):
            tokens = [tok.strip().lower() for tok in devices.split(",") if tok.strip()]
        elif isinstance(devices, (list, tuple)):
            for item in devices:
                tokens.extend(tok.strip().lower() for tok in str(item).split(",") if tok.strip())
        else:
            raise ValueError(f"devices must be a string or list of strings, got {type(devices).__name__}")

    if len(tokens) > 1:
        all_cpu = all(t == "cpu" for t in tokens)
        any_cpu = any(t == "cpu" for t in tokens)
        if any_cpu and not all_cpu:
            raise ValueError(f"Cannot mix 'cpu' and GPU devices in join devices: {devices!r}")
        if all_cpu:
            dev_str = "cpu"
            profile_name = "cpu-replicated-gloo"
        else:
            norm_ids = [t.removeprefix("cuda:").removeprefix("gpu") for t in tokens]
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(norm_ids)
            dev_str = "cuda"
            profile_name = "cuda-replicated-nccl"
        inner_profile: dict[str, Any] = {
            "schema_version": 1,
            "execution": {
                "name": profile_name,
                "world_size": len(tokens),
                "nodes": 1,
                "node_rank": 0,
                "ranks_per_node": len(tokens),
                "accumulation_steps": 1,
            },
        }
        if eff_strategy_arg is not None or eff_sync_arg is not None:
            resolved_strategy = eff_strategy_arg or "gradient_allreduce"
            resolved_sync = (
                1
                if resolved_strategy == "gradient_allreduce"
                else (eff_sync_arg if eff_sync_arg is not None else _DEFAULT_LOCAL_SGD_SYNC_EVERY)
            )
            inner_profile["aggregation"] = {
                "strategy": resolved_strategy,
                "sync_every_steps": resolved_sync,
            }
        return dev_str, inner_profile

    if len(tokens) == 1:
        tok = tokens[0]
        if tok == "cpu":
            return "cpu", None
        gpu_id = tok.removeprefix("cuda:").removeprefix("gpu")
        if gpu_id.isdigit():
            return f"cuda:{gpu_id}", None
        return tok, None

    if device is not None:
        return str(device), None

    existing = str((contract_cfg.get("training") or {}).get("device") or "cpu")
    if existing.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            return "cpu", None
    return existing, None


def join_federated_swarm(
    master_uri: str,
    run_dir: str | Path,
    *,
    token: str | None = None,
    tls_pin: str | None = None,
    devices: str | list[str] | None = None,
    device: str | None = None,
    strategy: str | None = None,
    island_sync_every: int | None = None,
    batch_size: int | None = None,
    precision: str | None = None,
    data_root: str | Path | None = None,
    label: str | None = None,
    max_round_seconds: float | None = None,
    sync_every_steps: int | None = None,
    federated_overrides: Mapping[str, Any] | None = None,
    trust_remote_config: bool = False,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    connect_timeout: float = 30.0,
    sync_timeout: float = 120.0,
    quiet: bool = False,
) -> dict[str, Any]:
    """Fetch contract from Master, validate factory safety, apply local hardware overrides, and join."""
    _validate_join_aggregation(strategy, island_sync_every)
    eff_token = token
    if eff_token is None:
        env_tok = os.environ.get(DEFAULT_TOKEN_ENV)
        if env_tok and env_tok.strip():
            eff_token = env_tok

    ov_map = federated_overrides if isinstance(federated_overrides, Mapping) else {}
    client = FederatedClient(
        master_uri,
        token=eff_token,
        tls_pin=tls_pin,
        connect_timeout=connect_timeout,
        sync_timeout=sync_timeout,
        quic_streams=int(ov_map.get("quic_streams", _DEFAULT_FEDERATED_CONFIG.quic_streams)),
        quic_fallback=bool(ov_map.get("quic_fallback", _DEFAULT_FEDERATED_CONFIG.quic_fallback)),
        wire_compression=str(ov_map.get("wire_compression", _DEFAULT_FEDERATED_CONFIG.wire_compression)),
    )
    try:
        fetched = client.fetch_contract(retry_connect=True)
    finally:
        client.close()
    raw_contract = fetched.get("contract")
    if not isinstance(raw_contract, Mapping):
        raise TransportError(
            f"Master at {master_uri} did not publish a remote contract payload for FETCH_CONTRACT"
        )

    contract_cfg = validate_remote_contract_config(
        raw_contract,
        trust_remote_config=trust_remote_config,
    )
    contract_cfg.pop("federated", None)

    training_tbl = contract_cfg.setdefault("training", {})
    dev_str, inner_profile = _parse_join_devices(
        devices,
        device,
        contract_cfg,
        strategy=strategy,
        island_sync_every=island_sync_every,
    )
    training_tbl["device"] = dev_str
    prior_args = (contract_cfg.get("prior") or {}).get("args")
    if isinstance(prior_args, dict) and "device" in prior_args:
        prior_args["device"] = dev_str

    if batch_size is not None:
        training_tbl["batch_size"] = int(batch_size)
        recipe_tbl = contract_cfg.get("recipe")
        if isinstance(recipe_tbl, dict) and "batch_size" in recipe_tbl:
            recipe_tbl["batch_size"] = int(batch_size)
    if precision is not None:
        training_tbl["precision"] = str(precision)
        recipe_tbl = contract_cfg.get("recipe")
        if isinstance(recipe_tbl, dict) and "training_precision" in recipe_tbl:
            recipe_tbl["training_precision"] = str(precision)
    if data_root is not None:
        data_tbl = contract_cfg.setdefault("data", {})
        data_args = data_tbl.setdefault("args", {})
        if isinstance(data_args, dict):
            data_args["root"] = str(Path(data_root).resolve())

    resolved_cfg = resolve_config(contract_cfg)

    swarm_policy = fetched.get("swarm_policy") if isinstance(fetched.get("swarm_policy"), Mapping) else {}
    fed_dict: dict[str, Any] = {
        "role": "worker",
        "master": master_uri,
        "token": eff_token,
        "connect_timeout": float(connect_timeout),
        "sync_timeout": float(sync_timeout),
    }
    if tls_pin is not None and "?pin=" not in master_uri:
        fed_dict["tls_pin"] = tls_pin

    # Seed defaults from Master's swarm_policy (explicit user overrides take precedence).
    for policy_key in (
        "merge_rule",
        "wire_dtype",
        "sync_optimizer_state",
        "ema_mode",
        "sync_every_steps",
        "max_round_seconds",
        "min_round_steps",
        "stagger_offset",
        "step_scale_mode",
        "async_sync",
        "reverse_merge_alpha",
        "max_overlap_steps",
        "wire_compression",
    ):
        if policy_key in swarm_policy and swarm_policy[policy_key] is not None:
            fed_dict[policy_key] = swarm_policy[policy_key]

    explicit_keys: set[str] = set()
    if federated_overrides is not None:
        for k, v in federated_overrides.items():
            if v is not None:
                fed_dict[k] = v
                explicit_keys.add(str(k))
    if label is not None:
        fed_dict["label"] = str(label)
        explicit_keys.add("label")
    if max_round_seconds is not None:
        fed_dict["max_round_seconds"] = float(max_round_seconds)
        explicit_keys.add("max_round_seconds")
    if sync_every_steps is not None:
        fed_dict["sync_every_steps"] = int(sync_every_steps)
        explicit_keys.add("sync_every_steps")

    fed_cfg = resolve_federated_config(fed_dict)
    if fed_cfg is None:
        raise ValueError("Failed to resolve worker federated configuration for join_federated_swarm")

    runner = FederatedWorkerRunner(
        resolved_cfg,
        run_dir,
        federated_config=fed_cfg,
        inner_profile=inner_profile,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        explicit_keys=explicit_keys,
        quiet=quiet,
    )
    return runner.run()


def run_federated_worker(
    config_path: Any,
    run_dir: str | Path,
    steps: int | None = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any],
    inner_profile: Any = None,
    service_policy: dict[str, Any] | None = None,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run a federated Worker island until Master enters cooldown/stopped or a budget ends."""
    fed_cfg, explicit = _normalize_worker_federated_config(federated_config)
    config = load_config(config_path)
    if steps is not None:
        config = load_config({**config, "training": {**config["training"], "steps": steps}})
    resolved_profile = _resolve_inner_profile(inner_profile, config)
    if resolved_profile is not None and resolved_profile["execution"].get("node_rank", 0) > 0:
        from ..replicated_execution import run_follower

        return run_follower(
            config,
            run_dir,
            steps,
            profile=resolved_profile,
            service_policy=service_policy,
        )

    runner = FederatedWorkerRunner(
        config,
        run_dir,
        federated_config=fed_cfg,
        inner_profile=resolved_profile,
        service_policy=service_policy,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        explicit_keys=explicit,
        quiet=quiet,
    )
    return runner.run()


__all__ = [
    "FederatedWorkerRunner",
    "join_federated_swarm",
    "run_federated_worker",
    "validate_remote_contract_config",
]
