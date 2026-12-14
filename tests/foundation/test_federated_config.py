"""Foundation tests for torch-free federated training config, schema, and integration."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import hypergan.federated as fed
import hypergan.federated.config as fed_config
from hypergan.config import fingerprint, load_config, resolve_config, resume_compatible
from hypergan.execution_profiles import (
    experimental_features,
    load_execution_profile,
    resolve_execution_profile,
)
from hypergan.federated import (
    DEFAULT_LOCAL_BIND,
    DEFAULT_MASTER_BIND,
    EMA_MODES,
    FEDERATED_FIELDS,
    FEDERATED_LAUNCH_KEYS,
    MERGE_RULES,
    OPT_SYNC_MODES,
    ROLES,
    STALENESS_MODES,
    STOP_ON_MODES,
    WIRE_DTYPES,
    AcceptedSyncGoal,
    FederatedConfig,
    parse_island_spec,
    register_federated_merge_rule_name,
    resolve_federated_config,
    validate_federated_table,
)
from hypergan.model_file import ModelFileError, lower
from hypergan.schema_info import get_schema


# ==============================================================================
# Embedded stopping rule
# ==============================================================================


def test_accepted_sync_goal_requires_both_minima_and_honors_the_cap():
    goal = AcceptedSyncGoal(min_master_steps=3, min_accepted_syncs=5, max_master_steps=6)
    assert goal.stop_reason({"master_step": 2, "accepted_syncs": 8}) is None
    assert goal.stop_reason({"master_step": 3, "accepted_syncs": 4, "worker_steps": 12}) is None
    assert goal.stop_reason({"master_step": 3, "accepted_syncs": 7}) == "target_met"
    assert goal.stop_reason({"master_step": 6, "accepted_syncs": 5}) == "target_met"
    assert goal.stop_reason({"master_step": 6, "accepted_syncs": 0}) == "max_master_steps"
    assert goal.stop_reason({"master_step": 7, "accepted_syncs": 4}) == "max_master_steps"


@pytest.mark.parametrize("change", [
    {"min_master_steps": -1}, {"min_accepted_syncs": True}, {"min_accepted_syncs": -1},
    {"max_master_steps": 0}, {"max_master_steps": 4.5}, {"max_master_steps": 2},
])
def test_accepted_sync_goal_rejects_bad_limits(change):
    limits = {"min_master_steps": 3, "min_accepted_syncs": 2, "max_master_steps": 4}
    with pytest.raises(ValueError, match=next(iter(change))):
        AcceptedSyncGoal(**{**limits, **change})


@pytest.mark.parametrize("status", [
    {"master_step": 1}, {"accepted_syncs": 0}, {"master_step": True, "accepted_syncs": 0},
    {"master_step": 1, "accepted_syncs": -1},
])
def test_accepted_sync_goal_requires_valid_counters(status):
    goal = AcceptedSyncGoal(min_master_steps=1, min_accepted_syncs=0, max_master_steps=1)
    with pytest.raises(ValueError):
        goal.stop_reason(status)


# ==============================================================================
# Constants & FederatedConfig dataclass contract
# ==============================================================================


def test_constants_match_contract():
    assert ROLES == ("master", "worker", "local")
    assert MERGE_RULES == ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco")
    assert STALENESS_MODES == ("constant", "polynomial", "hinge")
    assert OPT_SYNC_MODES == ("merge", "moments_only", "master", "local")
    assert EMA_MODES == ("master", "merge")
    assert WIRE_DTYPES == ("float32", "bfloat16", "float16")
    assert STOP_ON_MODES == ("effective_steps", "master_steps")
    assert fed_config.STEP_SCALE_MODES == ("auto", "linear", "sqrt", "none")
    assert fed_config.QUORUM_AGGREGATORS == ("mean", "trimmed_mean")
    assert fed_config.TLS_MODES == ("off", "auto", "cert")
    assert fed_config.WIRE_COMPRESSIONS == ("none", "auto", "zstd", "zlib")
    assert fed_config.TRANSPORTS == ("tcp", "quic", "dual")
    assert FEDERATED_LAUNCH_KEYS == (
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
    assert set(FEDERATED_LAUNCH_KEYS) < set(FEDERATED_FIELDS)


def test_federated_config_defaults_frozen_and_dict_views():
    cfg = FederatedConfig()
    assert cfg.role == "master"
    assert cfg.bind is None
    assert cfg.master is None
    assert cfg.token is None
    assert cfg.islands == ()
    assert cfg.node_id is None
    assert cfg.warmup_steps == 0
    assert cfg.sync_every_steps == 100
    assert cfg.stagger_offset == 0
    assert cfg.cooldown_steps == 0
    assert cfg.stop_on == "effective_steps"
    assert cfg.merge_rule == "delta_sgd"
    assert cfg.outer_lr == 0.5
    assert cfg.outer_momentum == 0.9
    assert cfg.mix_alpha == 0.25
    assert cfg.staleness_decay == "polynomial"
    assert cfg.staleness_exponent == 0.5
    assert cfg.staleness_hinge == 2
    assert cfg.quorum == 1
    assert cfg.quorum_grace_seconds == 5.0
    assert cfg.sync_optimizer_state == "merge"
    assert cfg.ema_mode == "master"
    assert cfg.wire_dtype == "float32"
    assert cfg.max_delta_norm == 0.0
    assert cfg.step_scale_deltas is True
    assert cfg.connect_timeout == 30.0
    assert cfg.sync_timeout == 120.0
    assert cfg.max_payload_bytes == 2 * 1024 * 1024 * 1024
    assert cfg.fail_on_worker_error is False

    # Frozen and hashable
    with pytest.raises(FrozenInstanceError):
        cfg.sync_every_steps = 50  # type: ignore[misc]
    assert hash(cfg) == hash(FederatedConfig())

    as_dict = cfg.to_dict()
    assert set(as_dict.keys()) == set(FEDERATED_FIELDS)
    assert as_dict["islands"] == []
    assert json.loads(json.dumps(as_dict)) == as_dict

    numerical = cfg.numerical_dict()
    assert set(numerical.keys()) == set(FEDERATED_FIELDS) - set(FEDERATED_LAUNCH_KEYS)
    for launch_key in FEDERATED_LAUNCH_KEYS:
        assert launch_key not in numerical
    assert numerical["merge_rule"] == "delta_sgd"
    assert numerical["sync_every_steps"] == 100


def test_quorum_diloco_outer_momentum_defaults_zero_and_respects_override():
    # Direct dataclass defaults
    assert FederatedConfig(merge_rule="quorum_diloco").outer_momentum == 0.0
    assert FederatedConfig(merge_rule="delayed_nesterov").outer_momentum == 0.9
    assert FederatedConfig(merge_rule="delta_sgd").outer_momentum == 0.9
    assert FederatedConfig(merge_rule="quorum_diloco", outer_momentum=0.9).outer_momentum == 0.9
    assert FederatedConfig(merge_rule="quorum_diloco", outer_momentum=0.3).outer_momentum == 0.3

    # validate_federated_table / resolve_federated_config defaults
    assert validate_federated_table({"merge_rule": "quorum_diloco"})["outer_momentum"] == 0.0
    assert validate_federated_table({"merge_rule": "delayed_nesterov"})["outer_momentum"] == 0.9
    assert validate_federated_table({"merge_rule": "quorum_diloco", "outer_momentum": 0.9})["outer_momentum"] == 0.9

    cfg_qd = resolve_federated_config({"role": "master", "merge_rule": "quorum_diloco"})
    assert cfg_qd is not None and cfg_qd.outer_momentum == 0.0

    cfg_qd_opt = resolve_federated_config({"role": "master", "merge_rule": "quorum_diloco", "outer_momentum": 0.9})
    assert cfg_qd_opt is not None and cfg_qd_opt.outer_momentum == 0.9

    cfg_dn = resolve_federated_config({"role": "master", "merge_rule": "delayed_nesterov"})
    assert cfg_dn is not None and cfg_dn.outer_momentum == 0.9

    # Switching from saved delta_sgd (default outer_momentum=0.9) to quorum_diloco on resume re-defaults to 0.0
    saved_delta_sgd = {"role": "master", "merge_rule": "delta_sgd", "outer_momentum": 0.9}
    switched = resolve_federated_config(saved_delta_sgd, cli_overrides={"merge_rule": "quorum_diloco"})
    assert switched is not None and switched.outer_momentum == 0.0

    # Explicit CLI override still wins when switching merge rules
    switched_explicit = resolve_federated_config(
        saved_delta_sgd, cli_overrides={"merge_rule": "quorum_diloco", "outer_momentum": 0.9}
    )
    assert switched_explicit is not None and switched_explicit.outer_momentum == 0.9


# ==============================================================================
# validate_federated_table
# ==============================================================================


def test_validate_federated_table_defaults_idempotence_and_non_mutation():
    raw = {"merge_rule": "delayed_nesterov", "outer_lr": 1, "islands": "0,1;2,3"}
    snapshot = deepcopy(raw)
    validated = validate_federated_table(raw)
    assert raw == snapshot
    assert validated["role"] == "master"
    assert validated["bind"] is None
    assert validated["master"] is None
    assert validated["token"] is None
    assert validated["islands"] == ["0,1", "2,3"]
    assert validated["merge_rule"] == "delayed_nesterov"
    assert validated["outer_lr"] == 1.0
    assert type(validated["outer_lr"]) is float
    assert validate_federated_table(validated) == validated
    assert json.loads(json.dumps(validated)) == validated


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"role": "master", "bind": "0.0.0.0:29600"},
        {"role": "master", "bind": "127.0.0.1:0"},
        {"role": "master", "bind": "[::]:29600"},
        {"role": "master", "bind": "[::1]:0"},
        {"role": "local", "bind": "127.0.0.1:0", "islands": ["0", "1"]},
        {"role": "local", "islands": ("cpu", "cpu")},
        {"role": "local", "islands": "0,1;2,3"},
        {"role": "worker", "master": "tcp://10.0.0.1:29600", "node_id": 1},
        {"role": "worker", "master": "tcp://master.internal:65535", "token": "s3cr3t"},
        {"role": "worker", "master": "tcp://[::1]:1"},
        {
            "role": "master",
            "warmup_steps": 0,
            "sync_every_steps": 1,
            "stagger_offset": 0,
            "cooldown_steps": 0,
            "stop_on": "master_steps",
            "merge_rule": "quorum_diloco",
            "outer_lr": 0.01,
            "outer_momentum": 0.0,
            "mix_alpha": 1.0,
            "staleness_decay": "hinge",
            "staleness_exponent": 0.0,
            "staleness_hinge": 0,
            "quorum": 4,
            "quorum_grace_seconds": 0.0,
            "sync_optimizer_state": "local",
            "ema_mode": "merge",
            "wire_dtype": "bfloat16",
            "max_delta_norm": 10.0,
            "step_scale_deltas": False,
            "connect_timeout": 0.5,
            "sync_timeout": 1.0,
            "max_payload_bytes": 1024,
            "fail_on_worker_error": True,
        },
    ],
)
def test_validate_federated_table_accepts_valid_inputs(raw):
    validated = validate_federated_table(raw)
    assert validate_federated_table(validated) == validated


@pytest.mark.parametrize(
    "raw,match",
    [
        ([], "federated must be a table"),
        ("master", "federated must be a table"),
        ({1: "a"}, "federated must be a table"),
        ({"unknown_field": 1}, "Unknown federated field"),
        ({"role": "coordinator"}, "federated.role"),
        ({"role": 123}, "federated.role"),
        ({"role": "worker"}, "federated.master is required"),
        ({"role": "worker", "master": None}, "federated.master is required"),
        ({"bind": ""}, "federated.bind"),
        ({"bind": 29600}, "federated.bind"),
        ({"bind": "tcp://0.0.0.0:29600"}, "without a URI scheme"),
        ({"bind": "0.0.0.0"}, "federated.bind"),
        ({"bind": ":29600"}, "non-empty host"),
        ({"bind": "0.0.0.0:"}, "port must be an integer"),
        ({"bind": "0.0.0.0:abc"}, "port must be an integer"),
        ({"bind": "0.0.0.0:+80"}, "port must be an integer"),
        ({"bind": "0.0.0.0:-1"}, "between 0 and 65535"),
        ({"bind": "0.0.0.0:65536"}, "between 0 and 65535"),
        ({"bind": "0.0.0.0: 29600"}, "whitespace"),
        ({"bind": "::1:29600"}, "brackets"),
        ({"bind": "[::1]"}, "federated.bind"),
        ({"bind": "[]:29600"}, "non-empty host"),
        ({"bind": "host/path:29600"}, "must not contain '/'"),
        ({"master": ""}, "federated.master"),
        ({"master": 12345}, "federated.master"),
        ({"master": "127.0.0.1:29600"}, "tcp://<host>:<port>"),
        ({"master": "http://127.0.0.1:29600"}, "tcp://<host>:<port>"),
        ({"master": "tcp://127.0.0.1"}, "tcp://<host>:<port>"),
        ({"master": "tcp://:29600"}, "non-empty host"),
        ({"master": "tcp://127.0.0.1:0"}, "between 1 and 65535"),
        ({"master": "tcp://127.0.0.1:65536"}, "between 1 and 65535"),
        ({"master": "tcp://127.0.0.1:-5"}, "between 1 and 65535"),
        ({"master": "tcp://127.0.0.1:abc"}, "port must be an integer"),
        ({"master": "tcp://127.0.0.1:29600/extra"}, "port must be an integer"),
        ({"master": "tcp://127.0.0.1: 29600"}, "whitespace"),
        ({"token": ""}, "federated.token"),
        ({"token": "   "}, "federated.token"),
        ({"token": 123}, "federated.token"),
        ({"islands": ""}, "at least 2 islands"),
        ({"islands": "0"}, "at least 2 islands"),
        ({"islands": ["0"]}, "at least 2 islands"),
        ({"islands": 123}, "federated.islands"),
        ({"node_id": 0}, "federated.node_id"),
        ({"node_id": -1}, "federated.node_id"),
        ({"node_id": True}, "federated.node_id"),
        ({"node_id": 1.0}, "federated.node_id"),
        ({"warmup_steps": -1}, "federated.warmup_steps"),
        ({"warmup_steps": False}, "federated.warmup_steps"),
        ({"sync_every_steps": 0}, "federated.sync_every_steps"),
        ({"sync_every_steps": True}, "federated.sync_every_steps"),
        ({"sync_every_steps": 1.5}, "federated.sync_every_steps"),
        ({"stagger_offset": -1}, "federated.stagger_offset"),
        ({"cooldown_steps": -2}, "federated.cooldown_steps"),
        ({"stop_on": "epochs"}, "federated.stop_on"),
        ({"merge_rule": "unknown_rule"}, "Unknown federated.merge_rule"),
        ({"merge_rule": ""}, "federated.merge_rule"),
        ({"outer_lr": 0.0}, "federated.outer_lr"),
        ({"outer_lr": -0.5}, "federated.outer_lr"),
        ({"outer_lr": float("nan")}, "federated.outer_lr"),
        ({"outer_lr": float("inf")}, "federated.outer_lr"),
        ({"outer_lr": True}, "federated.outer_lr"),
        ({"outer_lr": 10**1000}, "federated.outer_lr"),
        ({"outer_momentum": -0.01}, "federated.outer_momentum"),
        ({"outer_momentum": 1.0}, "federated.outer_momentum"),
        ({"outer_momentum": float("nan")}, "federated.outer_momentum"),
        ({"mix_alpha": 0.0}, "federated.mix_alpha"),
        ({"mix_alpha": -0.1}, "federated.mix_alpha"),
        ({"mix_alpha": 1.01}, "federated.mix_alpha"),
        ({"staleness_decay": "linear"}, "federated.staleness_decay"),
        ({"staleness_exponent": -0.5}, "federated.staleness_exponent"),
        ({"staleness_exponent": float("inf")}, "federated.staleness_exponent"),
        ({"staleness_hinge": -1}, "federated.staleness_hinge"),
        ({"staleness_hinge": True}, "federated.staleness_hinge"),
        ({"quorum": 0}, "federated.quorum"),
        ({"quorum": False}, "federated.quorum"),
        ({"quorum_grace_seconds": -0.1}, "federated.quorum_grace_seconds"),
        ({"sync_optimizer_state": "sync"}, "federated.sync_optimizer_state"),
        ({"ema_mode": "worker"}, "federated.ema_mode"),
        ({"wire_dtype": "int8"}, "federated.wire_dtype"),
        ({"max_delta_norm": -1.0}, "federated.max_delta_norm"),
        ({"step_scale_deltas": 1}, "federated.step_scale_deltas"),
        ({"step_scale_deltas": "true"}, "federated.step_scale_deltas"),
        ({"connect_timeout": 0.0}, "federated.connect_timeout"),
        ({"connect_timeout": -1.0}, "federated.connect_timeout"),
        ({"sync_timeout": 0.0}, "federated.sync_timeout"),
        ({"sync_timeout": float("inf")}, "federated.sync_timeout"),
        ({"max_payload_bytes": 0}, "federated.max_payload_bytes"),
        ({"max_payload_bytes": True}, "federated.max_payload_bytes"),
        ({"fail_on_worker_error": 0}, "federated.fail_on_worker_error"),
    ],
)
def test_validate_federated_table_rejections(raw, match):
    with pytest.raises(ValueError, match=match):
        validate_federated_table(raw)


def test_custom_merge_rule_registration(monkeypatch):
    monkeypatch.setattr(fed_config, "_REGISTERED_MERGE_RULES", set())

    with pytest.raises(ValueError, match="Unknown federated.merge_rule"):
        validate_federated_table({"merge_rule": "custom_adaptive_merge"})

    for bad_name in ("", "   ", " leading", "trailing ", 42, None):
        with pytest.raises(ValueError, match="non-empty string"):
            register_federated_merge_rule_name(bad_name)  # type: ignore[arg-type]

    register_federated_merge_rule_name("custom_adaptive_merge")
    assert "custom_adaptive_merge" in fed_config.registered_federated_merge_rule_names()
    validated = validate_federated_table({"merge_rule": "custom_adaptive_merge"})
    assert validated["merge_rule"] == "custom_adaptive_merge"

    resolved = resolve_federated_config({"merge_rule": "custom_adaptive_merge"})
    assert resolved is not None
    assert resolved.merge_rule == "custom_adaptive_merge"


# ==============================================================================
# resolve_federated_config
# ==============================================================================


def test_resolve_federated_config_none_and_role_bind_defaults(monkeypatch):
    monkeypatch.delenv("HYPERGAN_FED_TOKEN", raising=False)

    assert resolve_federated_config(None) is None
    assert resolve_federated_config(None, cli_overrides=None) is None
    assert resolve_federated_config(None, cli_overrides={"role": None, "bind": None}) is None

    master_cfg = resolve_federated_config({})
    assert isinstance(master_cfg, FederatedConfig)
    assert master_cfg.role == "master"
    assert master_cfg.bind == DEFAULT_MASTER_BIND
    assert master_cfg.token is None

    local_cfg = resolve_federated_config({"role": "local"})
    assert local_cfg is not None
    assert local_cfg.role == "local"
    assert local_cfg.bind == DEFAULT_LOCAL_BIND

    worker_cfg = resolve_federated_config({"role": "worker", "master": "tcp://10.0.0.1:29600"})
    assert worker_cfg is not None
    assert worker_cfg.role == "worker"
    assert worker_cfg.bind is None
    assert worker_cfg.master == "tcp://10.0.0.1:29600"

    explicit_bind = resolve_federated_config({"role": "local", "bind": "127.0.0.1:29700"})
    assert explicit_bind is not None
    assert explicit_bind.bind == "127.0.0.1:29700"


def test_resolve_federated_config_token_env_and_cli_overrides(monkeypatch):
    monkeypatch.setenv("HYPERGAN_FED_TOKEN", "env-secret-token")

    from_env = resolve_federated_config({"role": "master"})
    assert from_env is not None
    assert from_env.token == "env-secret-token"

    explicit = resolve_federated_config({"role": "master", "token": "config-token"})
    assert explicit is not None
    assert explicit.token == "config-token"

    overridden = resolve_federated_config(
        {"role": "master", "token": "config-token", "sync_every_steps": 50},
        cli_overrides={
            "role": "worker",
            "master": "tcp://10.0.0.2:29600",
            "token": "cli-token",
            "sync_every_steps": None,  # unset CLI flag does not clobber config
        },
    )
    assert overridden is not None
    assert overridden.role == "worker"
    assert overridden.master == "tcp://10.0.0.2:29600"
    assert overridden.token == "cli-token"
    assert overridden.sync_every_steps == 50

    # Empty and whitespace-only env vars are treated as absent (consistent with explicit token validation)
    for blank_env in ("", "   ", "\t\n"):
        monkeypatch.setenv("HYPERGAN_FED_TOKEN", blank_env)
        no_token = resolve_federated_config({"role": "master"})
        assert no_token is not None
        assert no_token.token is None
        assert validate_federated_table(no_token.to_dict())["token"] is None

    # CLI-only enablement from raw=None
    cli_only = resolve_federated_config(
        None, cli_overrides={"role": "local", "islands": "cpu;cpu", "merge_rule": "delayed_nesterov"}
    )
    assert cli_only is not None
    assert cli_only.role == "local"
    assert cli_only.bind == DEFAULT_LOCAL_BIND
    assert cli_only.islands == ("cpu", "cpu")
    assert cli_only.merge_rule == "delayed_nesterov"

    # Passing an existing FederatedConfig instance works and applies defaults/overrides
    existing = FederatedConfig(role="local", sync_every_steps=25)
    resolved_existing = resolve_federated_config(existing, cli_overrides={"quorum": 2})
    assert resolved_existing is not None
    assert resolved_existing.bind == DEFAULT_LOCAL_BIND
    assert resolved_existing.sync_every_steps == 25
    assert resolved_existing.quorum == 2

    # Unknown CLI overrides are rejected even when None
    with pytest.raises(ValueError, match="Unknown federated field"):
        resolve_federated_config({}, cli_overrides={"not_a_real_option": None})


# ==============================================================================
# parse_island_spec
# ==============================================================================


@pytest.mark.parametrize(
    "devices,fed_islands,expected",
    [
        ("0,1", None, ("0", "1")),
        ("0, 1, 2", None, ("0", "1", "2")),
        (["0", "1"], None, ("0", "1")),
        ("cuda:0,cuda:1", None, ("0", "1")),
        ("gpu0,gpu1", None, ("0", "1")),
        ("cpu,cpu", None, ("cpu", "cpu")),
        (None, "0,1;2,3", ("0,1", "2,3")),
        (None, "0, 1 ; 2, 3", ("0,1", "2,3")),
        (None, "cpu;cpu", ("cpu", "cpu")),
        (None, "CPU;cpu;cpu", ("cpu", "cpu", "cpu")),
        (None, "cuda:0,cuda:1;gpu2,gpu3", ("0,1", "2,3")),
        (None, ["0,1", "2,3"], ("0,1", "2,3")),
        (None, ("0", "1"), ("0", "1")),
        ("0,1", (), ("0", "1")),
        ("0,1", [], ("0", "1")),
        ("0,1", "", ("0", "1")),
        ("0,1,2,3", "0,1;2,3", ("0,1", "2,3")),
    ],
)
def test_parse_island_spec_valid(devices, fed_islands, expected):
    assert parse_island_spec(devices, fed_islands) == expected


@pytest.mark.parametrize(
    "devices,fed_islands,match",
    [
        (None, None, "at least 2 islands"),
        ("", "", "at least 2 islands"),
        ("0", None, "at least 2 islands"),
        ("cpu", None, "at least 2 islands"),
        (["0"], None, "at least 2 islands"),
        (None, "0,1", "at least 2 islands"),
        (None, ["0"], "at least 2 islands"),
        (None, "   ", "whitespace-only"),
        ("   ", None, "whitespace-only"),
        (None, "0;;1", "cannot be empty"),
        ("0,,1", None, "empty device token"),
        (None, "cpu,0;1", "cannot mix 'cpu' and GPU"),
        (None, "0,0;1", "duplicate GPU device"),
        ("mps,mps", None, "invalid device token"),
        ("cuda:-1,cuda:0", None, "invalid device token"),
        ("0,1;2,3", None, "federated.islands"),
        (None, ["0;1", "2"], "must not contain ';'"),
        (123, None, "devices must be"),
        (None, 123, "federated.islands must be"),
    ],
)
def test_parse_island_spec_invalid(devices, fed_islands, match):
    with pytest.raises(ValueError, match=match):
        parse_island_spec(devices, fed_islands)


# ==============================================================================
# Integration: hypergan.config & fingerprint invariance
# ==============================================================================


def test_config_federated_validation_and_fingerprint_invariance():
    baseline = resolve_config({})
    master_cfg = resolve_config(
        {
            "federated": {
                "role": "master",
                "bind": "0.0.0.0:29600",
                "token": "shared-secret",
                "merge_rule": "delayed_nesterov",
                "sync_every_steps": 50,
            }
        }
    )
    worker_cfg = resolve_config(
        {
            "federated": {
                "role": "worker",
                "master": "tcp://10.0.0.1:29600",
                "token": "shared-secret",
                "node_id": 3,
                "merge_rule": "delayed_nesterov",
                "sync_every_steps": 50,
            }
        }
    )
    local_cfg = resolve_config(
        {
            "federated": {
                "role": "local",
                "islands": "cpu;cpu",
                "merge_rule": "quorum_diloco",
                "quorum": 2,
            }
        }
    )

    assert master_cfg["federated"]["role"] == "master"
    assert worker_cfg["federated"]["role"] == "worker"
    assert worker_cfg["federated"]["node_id"] == 3
    assert local_cfg["federated"]["islands"] == ["cpu", "cpu"]

    # Master, worker, local, and non-federated configs share identical config_sha256!
    assert fingerprint(baseline) == fingerprint(master_cfg)
    assert fingerprint(master_cfg) == fingerprint(worker_cfg)
    assert fingerprint(master_cfg) == fingerprint(local_cfg)

    # Re-loading a resolved config preserves its [federated] section
    reloaded = load_config(worker_cfg)
    assert reloaded["federated"] == worker_cfg["federated"]
    assert fingerprint(reloaded) == fingerprint(worker_cfg)

    # Resume compatibility ignores federated launch fields
    assert resume_compatible(worker_cfg, master_cfg)

    # Invalid [federated] rejected during resolve_config
    with pytest.raises(ValueError, match="federated.master is required"):
        resolve_config({"federated": {"role": "worker"}})
    with pytest.raises(ValueError, match="Unknown federated field"):
        resolve_config({"federated": {"bad_key": 1}})


# ==============================================================================
# Integration: model_file TOML lowering & inheritance
# ==============================================================================


def _minimal_model_toml(fed_block: str = "") -> str:
    return (
        'format = "hypergan-model/1"\n'
        'name = "demo/federated-test"\n\n'
        '[data]\n'
        'builtin = "gaussian_grid"\n\n'
        '[prior]\n'
        'kind = "particles"\n'
        'z_dim = 4\n'
        'num_particles = 128\n\n'
        '[networks.generator]\n'
        'role = "generator"\n'
        'module = "my_pkg.nets:Gen"\n'
        'inputs = { x = "latent" }\n\n'
        '[networks.critic]\n'
        'role = "critic"\n'
        'module = "my_pkg.nets:Critic"\n'
        'inputs = { x = "candidate" }\n\n'
        '[[losses]]\n'
        'type = "adversarial"\n'
        'critic = "critic"\n\n'
        '[train]\n'
        'steps = 20\n'
        'batch_size = 16\n'
        + (f"\n{fed_block}\n" if fed_block else "")
    )


def test_model_file_toml_lowering_and_inheritance(tmp_path):
    plain_path = tmp_path / "plain.toml"
    plain_path.write_text(_minimal_model_toml(), encoding="utf-8")

    master_path = tmp_path / "master.toml"
    master_path.write_text(
        _minimal_model_toml(
            '[federated]\n'
            'role = "master"\n'
            'bind = "0.0.0.0:29600"\n'
            'sync_every_steps = 40\n'
            'merge_rule = "delayed_nesterov"\n'
            'outer_lr = 0.7\n'
            'outer_momentum = 0.85\n'
        ),
        encoding="utf-8",
    )

    worker_path = tmp_path / "worker.toml"
    worker_path.write_text(
        'extends = "master.toml"\n\n'
        '[federated]\n'
        'role = "worker"\n'
        'master = "tcp://10.0.0.1:29600"\n'
        'node_id = 2\n',
        encoding="utf-8",
    )

    plain_cfg = load_config(plain_path)
    master_cfg = load_config(master_path)
    worker_cfg = load_config(worker_path)

    assert "federated" not in plain_cfg
    assert master_cfg["federated"]["role"] == "master"
    assert master_cfg["federated"]["sync_every_steps"] == 40
    assert master_cfg["federated"]["merge_rule"] == "delayed_nesterov"
    assert master_cfg["federated"]["outer_lr"] == 0.7
    assert master_cfg["federated"]["outer_momentum"] == 0.85

    # Child inherited numerical federated knobs and overrode launch role/master/node_id
    assert worker_cfg["federated"]["role"] == "worker"
    assert worker_cfg["federated"]["master"] == "tcp://10.0.0.1:29600"
    assert worker_cfg["federated"]["node_id"] == 2
    assert worker_cfg["federated"]["sync_every_steps"] == 40
    assert worker_cfg["federated"]["merge_rule"] == "delayed_nesterov"

    assert fingerprint(plain_cfg) == fingerprint(master_cfg) == fingerprint(worker_cfg)

    # Typo / invalid federated field in model_file raises ModelFileError
    bad_raw = {
        "format": "hypergan-model/1",
        "data": {"builtin": "gaussian_grid"},
        "networks": {
            "g": {"role": "generator", "module": "mod:Gen", "inputs": {"z": "latent"}},
            "d": {"role": "critic", "module": "mod:Critic", "inputs": {"x": "candidate"}},
        },
        "losses": [{"type": "adversarial", "critic": "d"}],
        "federated": {"merge_rul": "delta_sgd"},
    }
    with pytest.raises(ModelFileError, match="did you mean 'merge_rule'"):
        lower(bad_raw)

    bad_worker = deepcopy(bad_raw)
    bad_worker["federated"] = {"role": "worker"}
    with pytest.raises(ModelFileError, match="federated.master is required"):
        lower(bad_worker)


# ==============================================================================
# Integration: execution_profiles
# ==============================================================================


def test_execution_profile_optional_federated_table(tmp_path):
    cfg = resolve_config({"training": {"batch_size": 16, "device": "cpu"}})

    # Without [federated], resolved profile does NOT grow a 'federated' key
    plain_profile = resolve_execution_profile(
        {"schema_version": 1, "execution": {"name": "cpu-single"}},
        cfg,
    )
    assert "federated" not in plain_profile

    # With [federated] in TOML alongside [execution], [aggregation], [preflight]
    profile_path = tmp_path / "fed_profile.toml"
    profile_path.write_text(
        "schema_version = 1\n\n"
        "[execution]\n"
        'name = "cpu-replicated-gloo"\n'
        "world_size = 2\n\n"
        "[aggregation]\n"
        'strategy = "gradient_allreduce"\n'
        "sync_every_steps = 1\n\n"
        "[preflight]\n"
        "timeout = 45\n"
        "collective_timeout = 10\n\n"
        "[federated]\n"
        'role = "local"\n'
        'islands = ["cpu", "cpu"]\n'
        "sync_every_steps = 25\n"
        'merge_rule = "quorum_diloco"\n'
        "quorum = 2\n",
        encoding="utf-8",
    )
    loaded = load_execution_profile(profile_path, cfg)
    assert loaded["federated"]["role"] == "local"
    assert loaded["federated"]["islands"] == ["cpu", "cpu"]
    assert loaded["federated"]["sync_every_steps"] == 25
    assert loaded["federated"]["merge_rule"] == "quorum_diloco"
    assert loaded["federated"]["quorum"] == 2
    assert json.loads(json.dumps(loaded)) == loaded
    assert any("federated training" in item for item in experimental_features(loaded))

    # Invalid [federated] in execution profile rejected
    with pytest.raises(ValueError, match="federated.quorum"):
        resolve_execution_profile(
            {
                "schema_version": 1,
                "execution": {"name": "cpu-single"},
                "federated": {"quorum": 0},
            },
            cfg,
        )


# ==============================================================================
# Integration: schema_info & CLI `hypergan schema --section federated --json`
# ==============================================================================


def test_schema_info_federated_section_and_cli(capsys):
    full = get_schema()
    assert "federated" in full["sections"]

    fed_schema = get_schema("federated")
    assert fed_schema["section"] == "federated"
    assert fed_schema["type"] == "object"
    fields_doc = fed_schema["fields"]
    assert set(fields_doc.keys()) == set(FEDERATED_FIELDS)

    defaults = FederatedConfig()
    assert fields_doc["role"]["choices"] == list(ROLES)
    assert fields_doc["merge_rule"]["choices"] == list(MERGE_RULES)
    assert fields_doc["staleness_decay"]["choices"] == list(STALENESS_MODES)
    assert fields_doc["sync_optimizer_state"]["choices"] == list(OPT_SYNC_MODES)
    assert fields_doc["ema_mode"]["choices"] == list(EMA_MODES)
    assert fields_doc["wire_dtype"]["choices"] == list(WIRE_DTYPES)
    assert fields_doc["stop_on"]["choices"] == list(STOP_ON_MODES)
    assert fields_doc["sync_every_steps"]["default"] == defaults.sync_every_steps
    assert fields_doc["outer_lr"]["default"] == defaults.outer_lr
    assert fields_doc["max_payload_bytes"]["default"] == defaults.max_payload_bytes

    # Every field has a clear description
    for field_name, meta in fields_doc.items():
        assert isinstance(meta.get("description"), str) and meta["description"].strip(), field_name
    assert "master-only" in fields_doc["warmup_steps"]["description"]
    assert "master-only" in fields_doc["cooldown_steps"]["description"]

    # CLI integration: `hypergan schema --section federated --json`
    from hypergan.cli import main

    rc = main(["schema", "--section", "federated", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == fed_schema


# ==============================================================================
# Torch-free invariant & lazy __getattr__
# ==============================================================================


def test_federated_lazy_getattr_unknown_attribute():
    with pytest.raises(AttributeError, match="no attribute"):
        getattr(fed, "nonexistent_symbol_xyz")
    assert "FederatedConfig" in dir(fed)
    assert "state" in dir(fed)


def test_federated_imports_are_torch_free_in_fresh_subprocess(tmp_path):
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    code = """
import importlib.abc
import sys

class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'particlegan'}:
            raise AssertionError('Unexpected heavy runtime import: ' + fullname)

sys.meta_path.insert(0, NoRuntime())

import hypergan.federated as fed
import hypergan.federated.config as fed_cfg
from hypergan.config import fingerprint, resolve_config
from hypergan.execution_profiles import resolve_execution_profile
from hypergan.model_file import lower
from hypergan.schema_info import get_schema

cfg = fed.resolve_federated_config({'role': 'local', 'islands': '0,1;2,3'})
assert cfg.bind == '127.0.0.1:0'
assert cfg.islands == ('0,1', '2,3')
assert fed.parse_island_spec('0,1', None) == ('0', '1')
assert fed_cfg.validate_federated_table({'role': 'master'})['role'] == 'master'
goal = fed.AcceptedSyncGoal(min_master_steps=1, min_accepted_syncs=0, max_master_steps=1)
assert goal.stop_reason({'master_step': 1, 'accepted_syncs': 0}) == 'target_met'

resolved = resolve_config({'federated': {'role': 'master', 'sync_every_steps': 50}})
assert fingerprint(resolved) == fingerprint(resolve_config({}))

profile = resolve_execution_profile(
    {'schema_version': 1, 'execution': {'name': 'cpu-single'}, 'federated': {'role': 'local'}},
    resolved,
)
assert profile['federated']['role'] == 'local'
assert 'federated' in get_schema()['sections']

# Accessing unknown attribute must fail cleanly without touching runtime deps
try:
    getattr(fed, 'definitely_not_an_attr')
except AttributeError:
    pass
else:
    raise AssertionError('Expected AttributeError for unknown attribute')

for mod in ('torch', 'numpy', 'particlegan'):
    assert mod not in sys.modules, f'{mod} was unexpectedly imported'
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_async_overlap_and_quic_config_validation_and_tls_promotion():
    cfg = FederatedConfig()
    assert cfg.async_sync is False
    assert cfg.reverse_merge_alpha == 1.0
    assert cfg.max_overlap_steps == 0
    assert cfg.quorum_cosine_min == -0.25
    assert cfg.quorum_min_trimmed == 3
    assert cfg.quorum_grace_adaptive is False
    assert cfg.delta_reply_ring_size == 16
    assert cfg.wire_compression == "none"
    assert cfg.transport == "tcp"
    assert cfg.quic_streams == 4
    assert cfg.quic_fallback is True
    assert cfg.tls == "off"

    # QUIC / dual auto-promotes TLS to "auto" when omitted.
    assert FederatedConfig(transport="quic").tls == "auto"
    assert FederatedConfig(transport="dual").tls == "auto"
    q_cfg = resolve_federated_config({"role": "master", "transport": "quic"})
    assert q_cfg is not None and q_cfg.tls == "auto" and q_cfg.transport == "quic"
    d_cfg = resolve_federated_config({"role": "master", "transport": "dual"})
    assert d_cfg is not None and d_cfg.tls == "auto" and d_cfg.transport == "dual"

    # Switching from TCP FederatedConfig to QUIC via cli_overrides auto-promotes TLS.
    promoted = resolve_federated_config(FederatedConfig(role="master"), cli_overrides={"transport": "quic"})
    assert promoted is not None and promoted.tls == "auto" and promoted.transport == "quic"

    # Explicitly forcing tls="off" with QUIC or dual must fail clearly.
    with pytest.raises(ValueError, match="QUIC mandates TLS 1.3"):
        validate_federated_table({"role": "master", "transport": "quic", "tls": "off"})
    with pytest.raises(ValueError, match="QUIC mandates TLS 1.3"):
        resolve_federated_config({"role": "master"}, cli_overrides={"transport": "dual", "tls": "off"})

    # quic:// URI parsing matches tls:// identically (with normalized lowercase pin).
    pin_upper = "SHA256:" + ("AB" * 32)
    w_cfg = resolve_federated_config(
        {"role": "worker", "master": f"quic://10.0.0.5:29600?pin={pin_upper}", "transport": "quic"}
    )
    assert w_cfg is not None
    assert w_cfg.master == f"quic://10.0.0.5:29600?pin={pin_upper.lower()}"
    assert w_cfg.tls == "auto"

    # Boundary validations for all new fields.
    valid_all = validate_federated_table(
        {
            "role": "master",
            "async_sync": True,
            "reverse_merge_alpha": 0.5,
            "max_overlap_steps": 12,
            "quorum_cosine_min": -1.0,
            "quorum_min_trimmed": 4,
            "quorum_grace_adaptive": True,
            "delta_reply_ring_size": 0,
            "wire_compression": "auto",
            "transport": "dual",
            "quic_streams": 16,
            "quic_fallback": False,
        }
    )
    assert valid_all["async_sync"] is True
    assert valid_all["reverse_merge_alpha"] == 0.5
    assert valid_all["max_overlap_steps"] == 12
    assert valid_all["quorum_cosine_min"] == -1.0
    assert valid_all["quorum_min_trimmed"] == 4
    assert valid_all["quorum_grace_adaptive"] is True
    assert valid_all["delta_reply_ring_size"] == 0
    assert valid_all["wire_compression"] == "auto"
    assert valid_all["transport"] == "dual"
    assert valid_all["quic_streams"] == 16
    assert valid_all["quic_fallback"] is False
    assert valid_all["tls"] == "auto"

    for bad_table, match in (
        ({"reverse_merge_alpha": -0.01}, "reverse_merge_alpha"),
        ({"reverse_merge_alpha": 1.01}, "reverse_merge_alpha"),
        ({"max_overlap_steps": -1}, "max_overlap_steps"),
        ({"quorum_cosine_min": -1.1}, "quorum_cosine_min"),
        ({"quorum_cosine_min": 1.1}, "quorum_cosine_min"),
        ({"quorum_min_trimmed": 0}, "quorum_min_trimmed"),
        ({"delta_reply_ring_size": -1}, "delta_reply_ring_size"),
        ({"wire_compression": "lz4"}, "wire_compression"),
        ({"transport": "udp"}, "transport"),
        ({"quic_streams": 0}, "quic_streams"),
        ({"quic_streams": 17}, "quic_streams"),
        ({"async_sync": "yes"}, "async_sync"),
        ({"quorum_grace_adaptive": 1}, "quorum_grace_adaptive"),
        ({"quic_fallback": "no"}, "quic_fallback"),
        ({"role": "worker", "master": "quic://10.0.0.5:29600?foo=bar"}, "only supports the 'pin'"),
    ):
        with pytest.raises(ValueError, match=match):
            validate_federated_table(bad_table)

    # Also verify transport.parse_master_uri_full & FederatedClient accept quic:// with pin.
    from hypergan.federated.transport import FederatedClient, parse_master_uri_full

    scheme, host, port, pin = parse_master_uri_full(f"quic://127.0.0.1:29600?pin={pin_upper}")
    assert (scheme, host, port, pin) == ("quic", "127.0.0.1", 29600, pin_upper.lower())
    cli_q = FederatedClient("quic://127.0.0.1:29600", tls_pin=pin_upper)
    assert cli_q.scheme == "quic"
    assert cli_q.use_tls is True
    assert cli_q.tls_pin == pin_upper.lower()
