"""Hierarchical asynchronous federated training package.

Config symbols are exported directly and stay 100% torch-free.
Runtime submodules (state, merge, transport, island, master, worker, local) are
imported lazily via ``__getattr__`` so CLI startup and schema inspection never
pull in PyTorch, NumPy, or ParticleGAN.
"""
from __future__ import annotations

import importlib

from .config import (
    DEFAULT_LOCAL_BIND,
    DEFAULT_MASTER_BIND,
    DEFAULT_TOKEN_ENV,
    EMA_MODES,
    FEDERATED_FIELDS,
    FEDERATED_LAUNCH_KEYS,
    MERGE_RULES,
    OPT_SYNC_MODES,
    QUORUM_AGGREGATORS,
    ROLES,
    STALENESS_MODES,
    STEP_SCALE_MODES,
    STOP_ON_MODES,
    TLS_MODES,
    TRANSPORTS,
    WIRE_COMPRESSIONS,
    WIRE_DTYPES,
    AcceptedSyncGoal,
    FederatedConfig,
    parse_island_spec,
    register_federated_merge_rule_name,
    registered_federated_merge_rule_names,
    resolve_federated_config,
    validate_federated_table,
)

_RUNTIME_SUBMODULES: tuple[str, ...] = (
    "embedded",
    "guard",
    "state",
    "merge",
    "transport",
    "quic_transport",
    "island",
    "master",
    "worker",
    "local",
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EmbeddedMaster": ("embedded", "EmbeddedMaster"),
    "EmbeddedWorker": ("embedded", "EmbeddedWorker"),
    "GuardDecision": ("guard", "GuardDecision"),
    "StrikeResult": ("guard", "StrikeResult"),
    "SwarmSubmissionGuard": ("guard", "SwarmSubmissionGuard"),
    "ReRegisterRequiredError": ("transport", "ReRegisterRequiredError"),
    "WorkerQuarantinedError": ("transport", "WorkerQuarantinedError"),
    "parse_master_uri_full": ("transport", "parse_master_uri_full"),
    "join_federated_swarm": ("worker", "join_federated_swarm"),
    "validate_remote_contract_config": ("worker", "validate_remote_contract_config"),
}

__all__ = [
    "AcceptedSyncGoal",
    "EmbeddedMaster",
    "EmbeddedWorker",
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
    "validate_federated_table",
    "resolve_federated_config",
    "parse_island_spec",
    "register_federated_merge_rule_name",
    "registered_federated_merge_rule_names",
    "GuardDecision",
    "StrikeResult",
    "SwarmSubmissionGuard",
    "ReRegisterRequiredError",
    "WorkerQuarantinedError",
    "parse_master_uri_full",
    "join_federated_swarm",
    "validate_remote_contract_config",
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        submod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f".{submod_name}", __name__)
        return getattr(mod, attr_name)
    if name in _RUNTIME_SUBMODULES:
        try:
            return importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name == f"{__name__}.{name}":
                raise AttributeError(
                    f"module {__name__!r} runtime submodule {name!r} is not available"
                ) from exc
            raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_RUNTIME_SUBMODULES))
