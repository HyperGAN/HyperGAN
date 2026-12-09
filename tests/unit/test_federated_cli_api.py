"""Unit tests for federated CLI flags, AI-agent help, execution routing, and Python API."""
from __future__ import annotations

from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

import hypergan as hg
from hypergan import api, cli, execution
from hypergan.config import config_values, fingerprint, load_config
from hypergan.federated import FederatedConfig, resolve_federated_config
from hypergan.run_state import EventJournal
from tests.config_fixtures import write_default


SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")


def _make_project(tmp_path: Path, *, device: str = "cuda", name: str = "project") -> Path:
    return write_default(tmp_path / name, device=device, defaults="hypergan")


def _make_stopped_run(tmp_path: Path, *, device: str = "cpu") -> tuple[Path, Path, Path, dict]:
    cfg_path = _make_project(tmp_path, device=device)
    cfg = load_config(cfg_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "run_id": "fed-fixture",
        "config": config_values(cfg),
        "config_sha256": fingerprint(cfg),
        "next_sample_sequence": 2,
        "checkpoint_every": 10,
        "preview_every": 0,
        "preview_keep": 4,
    }
    ckpt_root = run_dir / "checkpoints"
    ckpt = ckpt_root / "snapshot"
    ckpt.mkdir(parents=True)
    journal = EventJournal(run_dir)
    journal.append({"run_id": "fed-fixture", "attempt_id": "a1", "step": 0, "sequence": 1, "event": "start"})
    info = {
        "schema_version": 1,
        "run_id": "fed-fixture",
        "attempt_id": "a1",
        "step": 0,
        "event_boundary": journal.commit_boundary(),
        "kind": "hypergan-training-checkpoint",
        "config_sha256": fingerprint(cfg),
        "hypergan_checkpoint_version": 2,
    }
    (ckpt / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
    (ckpt_root / "latest.json").write_text(
        json.dumps({"schema_version": 1, "checkpoint": "snapshot", "step": 0, "kind": info["kind"]}),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cfg_path, run_dir, ckpt, manifest


def _install_runtime_stubs(monkeypatch):
    """Install lazy-importable stubs matching the locked Wave 2 federated runtime signatures."""
    calls: list[tuple[str, tuple, dict]] = []

    def _make_recorder(label: str, return_value: dict):
        def _fn(*args, **kwargs):
            calls.append((label, args, kwargs))
            return dict(return_value)
        return _fn

    master_mod = types.ModuleType("hypergan.federated.master")
    master_mod.run_federated_master = _make_recorder(
        "run_federated_master", {"status": "complete", "steps": 10, "role": "master"}
    )
    master_mod.resume_federated_master = _make_recorder(
        "resume_federated_master", {"status": "complete", "steps": 20, "role": "master"}
    )

    worker_mod = types.ModuleType("hypergan.federated.worker")
    worker_mod.run_federated_worker = _make_recorder(
        "run_federated_worker", {"status": "complete", "role": "worker", "local_steps": 10, "syncs": 1}
    )

    local_mod = types.ModuleType("hypergan.federated.local")
    local_mod.run_federated_local = _make_recorder(
        "run_federated_local", {"status": "complete", "steps": 10, "role": "local"}
    )

    monkeypatch.setitem(sys.modules, "hypergan.federated.master", master_mod)
    monkeypatch.setitem(sys.modules, "hypergan.federated.worker", worker_mod)
    monkeypatch.setitem(sys.modules, "hypergan.federated.local", local_mod)
    return calls


# ==============================================================================
# AI-agent-friendly CLI help & torch-free startup contract
# ==============================================================================


def test_train_and_resume_help_expose_federated_group_modes_and_examples():
    parser = cli._parser()
    subparsers_action = next(a for a in parser._actions if a.dest == "command")
    for subcmd in ("train", "resume"):
        help_text = subparsers_action.choices[subcmd].format_help()
        assert "federated training:" in help_text
        # Three modes clearly explained
        assert "master" in help_text
        assert "worker" in help_text
        assert "local" in help_text
        # Key invariants & island model
        assert "frozen" in help_text.lower()
        assert "island" in help_text.lower()
        assert "hypergan schema --section federated --json" in help_text
        # Concrete 1-line examples
        assert "--devices 0,1 --federated local" in help_text
        assert "--federated master --fed-bind 0.0.0.0:29600" in help_text
        assert "--federated worker --fed-master tcp://HOST:29600" in help_text
        # All key flags visible
        for flag in (
            "--federated",
            "--fed-bind",
            "--fed-master",
            "--fed-token",
            "--fed-islands",
            "--fed-node-id",
            "--fed-warmup",
            "--fed-sync-every",
            "--fed-stagger",
            "--fed-cooldown",
            "--fed-stop-on",
            "--fed-merge",
            "--fed-outer-lr",
            "--fed-outer-momentum",
            "--fed-mix-alpha",
            "--fed-staleness",
            "--fed-quorum",
            "--fed-quorum-grace",
            "--fed-opt-sync",
            "--fed-ema-mode",
            "--fed-wire-dtype",
            "--fed-max-delta-norm",
            "--fed-fail-on-worker-error",
        ):
            assert flag in help_text, f"Missing {flag} in `hypergan {subcmd} --help`"


def test_cli_help_and_federated_schema_stay_torch_free_in_subprocess(tmp_path):
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR

    code = """
import contextlib
import importlib.abc
import io
import json
import sys

class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'particlegan'}:
            raise AssertionError('Unexpected heavy runtime import: ' + fullname)

sys.meta_path.insert(0, BlockHeavy())

from hypergan import cli

for argv in (['--help'], ['train', '--help'], ['resume', '--help']):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cli.main(argv)
        except SystemExit as exc:
            assert exc.code == 0, (argv, exc.code)
    out = buf.getvalue()
    if argv[0] in ('train', 'resume'):
        assert 'federated training:' in out
        assert '--devices 0,1 --federated local' in out

schema_buf = io.StringIO()
with contextlib.redirect_stdout(schema_buf):
    rc = cli.main(['schema', '--section', 'federated', '--json'])
assert rc == 0
payload = json.loads(schema_buf.getvalue())
assert payload['section'] == 'federated'
assert 'merge_rule' in payload['fields']

for mod in ('torch', 'numpy', 'particlegan'):
    assert mod not in sys.modules, f'{mod} was imported'
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ==============================================================================
# CLI argument parsing & _collect_federated_cli_overrides
# ==============================================================================


def test_cli_default_non_federated_produces_none_overrides():
    parser = cli._parser()
    for argv in (["train", "model.toml"], ["resume", "runs/demo"]):
        args = parser.parse_args(argv)
        assert args.federated is None
        assert args.fed_fail_on_worker_error is None
        assert cli._collect_federated_cli_overrides(args) is None


@pytest.mark.parametrize("subcmd,target", [("train", "model.toml"), ("resume", "runs/demo")])
def test_cli_parses_all_federated_flags_and_resolves_config(subcmd, target):
    parser = cli._parser()
    argv = [
        subcmd,
        target,
        "--federated", "worker",
        "--fed-bind", "127.0.0.1:29610",
        "--fed-master", "tcp://10.0.0.5:29600",
        "--fed-token", "secret-token",
        "--fed-islands", "0,1;2,3",
        "--fed-node-id", "3",
        "--fed-warmup", "250",
        "--fed-sync-every", "80",
        "--fed-stagger", "15",
        "--fed-cooldown", "60",
        "--fed-stop-on", "master_steps",
        "--fed-merge", "quorum_diloco",
        "--fed-outer-lr", "0.75",
        "--fed-outer-momentum", "0.85",
        "--fed-mix-alpha", "0.35",
        "--fed-staleness", "hinge",
        "--fed-quorum", "2",
        "--fed-quorum-grace", "3.5",
        "--fed-opt-sync", "master",
        "--fed-ema-mode", "merge",
        "--fed-wire-dtype", "bfloat16",
        "--fed-max-delta-norm", "12.5",
        "--fed-fail-on-worker-error",
    ]
    args = parser.parse_args(argv)
    overrides = cli._collect_federated_cli_overrides(args)
    assert overrides == {
        "role": "worker",
        "bind": "127.0.0.1:29610",
        "master": "tcp://10.0.0.5:29600",
        "token": "secret-token",
        "islands": "0,1;2,3",
        "node_id": 3,
        "warmup_steps": 250,
        "sync_every_steps": 80,
        "stagger_offset": 15,
        "cooldown_steps": 60,
        "stop_on": "master_steps",
        "merge_rule": "quorum_diloco",
        "outer_lr": 0.75,
        "outer_momentum": 0.85,
        "mix_alpha": 0.35,
        "staleness_decay": "hinge",
        "quorum": 2,
        "quorum_grace_seconds": 3.5,
        "sync_optimizer_state": "master",
        "ema_mode": "merge",
        "wire_dtype": "bfloat16",
        "max_delta_norm": 12.5,
        "fail_on_worker_error": True,
    }
    resolved = resolve_federated_config(None, cli_overrides=overrides)
    assert isinstance(resolved, FederatedConfig)
    assert resolved.role == "worker"
    assert resolved.master == "tcp://10.0.0.5:29600"
    assert resolved.islands == ("0,1", "2,3")
    assert resolved.node_id == 3
    assert resolved.warmup_steps == 250
    assert resolved.sync_every_steps == 80
    assert resolved.stagger_offset == 15
    assert resolved.cooldown_steps == 60
    assert resolved.stop_on == "master_steps"
    assert resolved.merge_rule == "quorum_diloco"
    assert resolved.outer_lr == 0.75
    assert resolved.outer_momentum == 0.85
    assert resolved.mix_alpha == 0.35
    assert resolved.staleness_decay == "hinge"
    assert resolved.quorum == 2
    assert resolved.quorum_grace_seconds == 3.5
    assert resolved.sync_optimizer_state == "master"
    assert resolved.ema_mode == "merge"
    assert resolved.wire_dtype == "bfloat16"
    assert resolved.max_delta_norm == 12.5
    assert resolved.fail_on_worker_error is True


def test_cli_omitted_fail_on_worker_error_preserves_toml_true():
    parser = cli._parser()
    args = parser.parse_args(["train", "model.toml", "--federated", "master", "--fed-sync-every", "40"])
    overrides = cli._collect_federated_cli_overrides(args)
    assert "fail_on_worker_error" not in overrides
    resolved = resolve_federated_config({"fail_on_worker_error": True}, cli_overrides=overrides)
    assert resolved.fail_on_worker_error is True
    assert resolved.sync_every_steps == 40


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--federated", "invalid"],
        ["--fed-node-id", "0"],
        ["--fed-node-id", "-1"],
        ["--fed-warmup", "-1"],
        ["--fed-sync-every", "0"],
        ["--fed-stagger", "-1"],
        ["--fed-cooldown", "-1"],
        ["--fed-stop-on", "epochs"],
        ["--fed-merge", "unknown_rule"],
        ["--fed-outer-lr", "0"],
        ["--fed-outer-lr", "-0.1"],
        ["--fed-outer-lr", "nan"],
        ["--fed-outer-lr", "inf"],
        ["--fed-outer-momentum", "-0.1"],
        ["--fed-outer-momentum", "1.0"],
        ["--fed-outer-momentum", "nan"],
        ["--fed-mix-alpha", "0.0"],
        ["--fed-mix-alpha", "1.1"],
        ["--fed-mix-alpha", "nan"],
        ["--fed-staleness", "linear"],
        ["--fed-quorum", "0"],
        ["--fed-quorum-grace", "0"],
        ["--fed-quorum-grace", "-2.0"],
        ["--fed-quorum-grace", "nan"],
        ["--fed-opt-sync", "none"],
        ["--fed-ema-mode", "worker"],
        ["--fed-wire-dtype", "int8"],
        ["--fed-max-delta-norm", "-0.5"],
        ["--fed-max-delta-norm", "inf"],
    ],
)
def test_cli_rejects_invalid_federated_flag_values(bad_flags):
    parser = cli._parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "model.toml", *bad_flags])


def test_cli_accepts_federated_boundary_values():
    parser = cli._parser()
    args = parser.parse_args([
        "train", "model.toml",
        "--federated", "master",
        "--fed-warmup", "0",
        "--fed-stagger", "0",
        "--fed-cooldown", "0",
        "--fed-outer-momentum", "0.0",
        "--fed-mix-alpha", "1.0",
        "--fed-max-delta-norm", "0.0",
    ])
    overrides = cli._collect_federated_cli_overrides(args)
    cfg = resolve_federated_config(None, cli_overrides=overrides)
    assert cfg.warmup_steps == 0
    assert cfg.stagger_offset == 0
    assert cfg.cooldown_steps == 0
    assert cfg.outer_momentum == 0.0
    assert cfg.mix_alpha == 1.0
    assert cfg.max_delta_norm == 0.0


# ==============================================================================
# Execution routing: prepare_train, prepare_resume, PreparedExecution.run
# ==============================================================================


def test_non_federated_execution_remains_completely_untouched(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cpu")
    run_dir = tmp_path / "plain_run"
    seen = []

    training_mod = types.ModuleType("hypergan.training")
    training_mod.train = lambda *a, **kw: (seen.append(("train", a, kw)) or {"status": "complete"})
    training_mod.resume = lambda *a, **kw: (seen.append(("resume", a, kw)) or {"status": "complete"})
    monkeypatch.setitem(sys.modules, "hypergan.training", training_mod)
    fed_calls = _install_runtime_stubs(monkeypatch)

    prepared = execution.prepare_train(cfg_path, run_dir, steps=10)
    assert prepared.federated is None
    assert prepared.local_launch_options is None
    result = prepared.run()
    assert result == {"status": "complete"}
    assert len(seen) == 1 and seen[0][0] == "train"
    assert fed_calls == []


def test_local_2gpu_skips_nccl_synthesis_and_dispatches_to_run_federated_local(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cuda")
    run_dir = tmp_path / "fed_local"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    calls = _install_runtime_stubs(monkeypatch)

    prepared = execution.prepare_train(
        cfg_path,
        run_dir,
        steps=100,
        devices="0,1",
        federated={"role": "local", "sync_every_steps": 50, "merge_rule": "delta_sgd"},
    )
    assert prepared.profile is None, "local federated mode must NOT synthesize cuda-replicated-nccl"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ, "local launcher must not mask GPUs in parent process"
    assert isinstance(prepared.federated, FederatedConfig)
    assert prepared.federated.role == "local"
    assert prepared.federated.bind == "127.0.0.1:0"
    assert prepared.federated.islands == ("0", "1")
    assert prepared.federated.sync_every_steps == 50

    res = prepared.run()
    assert res["role"] == "local"
    assert len(calls) == 1
    label, args, kwargs = calls[0]
    assert label == "run_federated_local"
    assert args == (cfg_path, run_dir.resolve(), 100)
    assert kwargs["federated_config"] == prepared.federated
    assert kwargs["devices"] == "0,1"
    assert kwargs["device"] is None
    assert kwargs["profile"] is None
    assert kwargs["service_policy"] is None
    assert kwargs["allow_dependency_change"] is False
    assert kwargs["checkpoint_every"] == prepared.controls["checkpoint_every"]


def test_local_eager_island_validation_fails_fast_at_prepare_time(tmp_path):
    cfg_path = _make_project(tmp_path, device="cuda")

    with pytest.raises(ValueError, match="at least 2 islands"):
        execution.prepare_train(cfg_path, tmp_path / "bad1", devices="0", federated={"role": "local"})

    with pytest.raises(ValueError, match="at least 2 islands"):
        execution.prepare_train(cfg_path, tmp_path / "bad2", federated={"role": "local"})

    with pytest.raises(ValueError, match="--fed-islands"):
        execution.prepare_train(cfg_path, tmp_path / "bad3", devices="0;1", federated={"role": "local"})

    # Explicit multi-GPU and CPU island specs succeed eagerly
    prep_mgpu = execution.prepare_train(
        cfg_path, tmp_path / "ok_mgpu", federated={"role": "local", "islands": "0,1;2,3"}
    )
    assert prep_mgpu.profile is None
    assert prep_mgpu.federated.islands == ("0,1", "2,3")

    prep_cpu = execution.prepare_train(
        cfg_path, tmp_path / "ok_cpu", federated={"role": "local", "islands": "cpu;cpu"}
    )
    assert prep_cpu.profile is None
    assert prep_cpu.federated.islands == ("cpu", "cpu")


def _allow_cuda_visible_devices_remap(monkeypatch):
    """Allow routing tests to exercise _set_visible_devices even if prior tests initialized CUDA."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "cuda"):
        monkeypatch.setattr(torch_mod.cuda, "is_initialized", lambda: False)


def test_master_single_gpu_and_megacluster_inner_profile_dispatch(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cuda")
    calls = _install_runtime_stubs(monkeypatch)
    _allow_cuda_visible_devices_remap(monkeypatch)

    # 1-GPU master -> SingleDeviceIsland (inner_profile=None)
    prep_single = execution.prepare_train(
        cfg_path,
        tmp_path / "master_single",
        steps=50,
        devices="0",
        federated={"role": "master", "warmup_steps": 10},
    )
    assert prep_single.profile is None
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert prep_single.federated.role == "master"
    assert prep_single.federated.bind == "0.0.0.0:29600"
    assert prep_single.federated.warmup_steps == 10

    on_event = lambda ev: None
    prep_single.run(on_event=on_event)
    assert len(calls) == 1
    label, args, kwargs = calls[0]
    assert label == "run_federated_master"
    assert args[1] == (tmp_path / "master_single").resolve()
    assert kwargs["federated_config"] == prep_single.federated
    assert kwargs["inner_profile"] is None
    assert kwargs["service_policy"] is None
    assert kwargs["on_event"] is on_event

    # 2-GPU master -> ReplicatedIsland megacluster master (inner_profile=cuda-replicated-nccl)
    calls.clear()
    prep_mega = execution.prepare_train(
        cfg_path,
        tmp_path / "master_mega",
        steps=50,
        devices="0,1",
        federated={"role": "master", "merge_rule": "delayed_nesterov"},
    )
    assert prep_mega.profile is not None
    assert prep_mega.profile["execution"]["name"] == "cuda-replicated-nccl"
    assert prep_mega.profile["execution"]["world_size"] == 2
    assert prep_mega.profile["execution"]["ranks_per_node"] == 2
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1"

    prep_mega.run()
    assert len(calls) == 1
    label, _, kwargs = calls[0]
    assert label == "run_federated_master"
    assert kwargs["inner_profile"] == prep_mega.profile
    assert kwargs["federated_config"].merge_rule == "delayed_nesterov"


def test_worker_single_gpu_megacluster_and_existing_dir_handling(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cuda")
    calls = _install_runtime_stubs(monkeypatch)
    _allow_cuda_visible_devices_remap(monkeypatch)

    # Worker skips _is_run check even when run_dir already exists with non-run files OR manifest.json
    worker_dir = tmp_path / "worker_existing"
    worker_dir.mkdir()
    (worker_dir / "worker_receipt.json").write_text("{}", encoding="utf-8")

    prep_worker = execution.prepare_train(
        cfg_path,
        worker_dir,
        devices="0",
        max_seconds=30.0,
        stop_after_steps=20,
        federated={"role": "worker", "master": "tcp://10.0.0.1:29600", "node_id": 2},
    )
    assert prep_worker.operation == "train"
    assert prep_worker.profile is None
    assert prep_worker.federated.role == "worker"
    assert prep_worker.federated.master == "tcp://10.0.0.1:29600"
    assert prep_worker.federated.node_id == 2

    res = prep_worker.run()
    assert res["role"] == "worker"
    assert len(calls) == 1
    label, args, kwargs = calls[0]
    assert label == "run_federated_worker"
    assert args[1] == worker_dir.resolve()
    assert kwargs["federated_config"] == prep_worker.federated
    assert kwargs["inner_profile"] is None
    assert kwargs["max_seconds"] == 30.0
    assert kwargs["stop_after_steps"] == 20

    # Multi-node megacluster worker keeps ReplicatedIsland inner_profile
    calls.clear()
    prep_mega_worker = execution.prepare_train(
        cfg_path,
        tmp_path / "mega_worker",
        devices="0,1",
        nodes=2,
        node_rank=0,
        rendezvous="tcp://10.0.0.2:29500",
        federated={"role": "worker", "master": "tcp://10.0.0.1:29600"},
    )
    assert prep_mega_worker.profile is not None
    assert prep_mega_worker.profile["execution"]["name"] == "cuda-replicated-nccl"
    assert prep_mega_worker.profile["execution"]["nodes"] == 2
    assert prep_mega_worker.profile["execution"]["world_size"] == 4
    prep_mega_worker.run()
    assert calls[0][0] == "run_federated_worker"
    assert calls[0][2]["inner_profile"] == prep_mega_worker.profile


def test_master_and_local_resume_dispatch(tmp_path, monkeypatch):
    cfg_path, run_dir, ckpt, _ = _make_stopped_run(tmp_path, device="cpu")
    calls = _install_runtime_stubs(monkeypatch)

    # Explicit prepare_resume for master
    prep_master = execution.prepare_resume(
        run_dir,
        federated={"role": "master", "bind": "127.0.0.1:29605"},
        allow_dependency_change=True,
    )
    assert prep_master.operation == "resume"
    assert prep_master.checkpoint == ckpt
    prep_master.run()
    assert len(calls) == 1
    label, args, kwargs = calls[0]
    assert label == "resume_federated_master"
    assert args[:2] == (run_dir.resolve(), ckpt)
    assert kwargs["federated_config"].bind == "127.0.0.1:29605"
    assert kwargs["inner_profile"] is None
    assert kwargs["allow_dependency_change"] is True
    assert kwargs["require_same_config"] is False

    # Repeat prepare_train on existing run_dir routes to resume_federated_master with require_same_config=True
    calls.clear()
    prep_repeat = execution.prepare_train(cfg_path, run_dir, federated={"role": "master"})
    assert prep_repeat.operation == "resume"
    prep_repeat.run()
    assert calls[0][0] == "resume_federated_master"
    assert calls[0][2]["require_same_config"] is True

    # Resume with role == "local" skips NCCL synthesis and routes to run_federated_local
    calls.clear()
    prep_local = execution.prepare_resume(
        run_dir,
        devices="0,1",
        federated={"role": "local"},
        allow_dependency_change=True,
    )
    assert prep_local.operation == "resume"
    assert prep_local.profile is None
    assert prep_local.federated.islands == ("0", "1")
    prep_local.run()
    assert calls[0][0] == "run_federated_local"
    assert calls[0][2]["allow_dependency_change"] is True


def test_federated_config_layering_profile_config_cli_and_env_token(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cpu")
    # Inject [federated] into the recipe TOML
    cfg_text = cfg_path.read_text(encoding="utf-8") + (
        '\n[federated]\nmerge_rule = "delayed_nesterov"\nsync_every_steps = 50\n'
    )
    cfg_path.write_text(cfg_text, encoding="utf-8")

    profile_path = tmp_path / "fed-worker-profile.toml"
    profile_path.write_text(
        'schema_version = 1\n'
        '[execution]\n'
        'name = "cpu-single"\n'
        '[federated]\n'
        'role = "worker"\n'
        'master = "tcp://10.0.0.9:29600"\n'
        'sync_every_steps = 100\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("HYPERGAN_FED_TOKEN", "env-secret-token")

    # Profile + config layering (no explicit CLI overrides)
    prep_layered = execution.prepare_train(cfg_path, tmp_path / "w1", profile=profile_path)
    assert prep_layered.federated.role == "worker"
    assert prep_layered.federated.master == "tcp://10.0.0.9:29600"
    assert prep_layered.federated.merge_rule == "delayed_nesterov"
    assert prep_layered.federated.sync_every_steps == 50
    assert prep_layered.federated.token == "env-secret-token"

    # CLI / explicit dict overrides both profile and config
    prep_override = execution.prepare_train(
        cfg_path,
        tmp_path / "w2",
        profile=profile_path,
        federated={"sync_every_steps": 25, "wire_dtype": "bfloat16"},
    )
    assert prep_override.federated.role == "worker"
    assert prep_override.federated.master == "tcp://10.0.0.9:29600"
    assert prep_override.federated.merge_rule == "delayed_nesterov"
    assert prep_override.federated.sync_every_steps == 25
    assert prep_override.federated.wire_dtype == "bfloat16"

    # Explicit FederatedConfig instance works directly too
    explicit_cfg = FederatedConfig(role="master", bind="127.0.0.1:29699", sync_every_steps=15)
    prep_direct = execution.prepare_train(cfg_path, tmp_path / "m1", federated=explicit_cfg)
    assert prep_direct.federated.role == "master"
    assert prep_direct.federated.bind == "127.0.0.1:29699"
    assert prep_direct.federated.sync_every_steps == 15
    assert prep_direct.federated.token == "env-secret-token"


# ==============================================================================
# CLI dispatch integration & viewer behavior
# ==============================================================================


def test_cli_worker_skips_viewer_and_dispatches_cleanly(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cpu")
    run_dir = tmp_path / "cli_worker"
    calls = _install_runtime_stubs(monkeypatch)
    monkeypatch.setattr(cli, "_training_viewer", lambda *a, **kw: pytest.fail("worker must never start viewer"))

    rc = cli.main([
        "train",
        str(cfg_path),
        "--run-dir", str(run_dir),
        "--devices", "cpu",
        "--federated", "worker",
        "--fed-master", "tcp://10.0.0.1:29600",
        "--fed-sync-every", "40",
        "--quiet",
    ])
    assert rc == 0
    assert len(calls) == 1
    assert calls[0][0] == "run_federated_worker"
    assert calls[0][2]["federated_config"].master == "tcp://10.0.0.1:29600"
    assert calls[0][2]["federated_config"].sync_every_steps == 40


def test_cli_local_forwards_viewer_and_progress_flags_to_run_federated_local(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cuda")
    run_dir = tmp_path / "cli_local"
    calls = _install_runtime_stubs(monkeypatch)
    monkeypatch.setattr(cli, "_training_viewer", lambda *a, **kw: pytest.fail("outer local launcher must not start viewer"))

    rc = cli.main([
        "train",
        str(cfg_path),
        "--run-dir", str(run_dir),
        "--devices", "0,1",
        "--federated", "local",
        "--server",
        "--port", "8790",
        "--host", "0.0.0.0",
        "--auth", "token",
        "--progress-every", "25",
        "--fed-warmup", "10",
        "--fed-merge", "weight_average",
        "--fed-mix-alpha", "0.4",
        "--quiet",
    ])
    assert rc == 0
    assert len(calls) == 1
    label, _, kwargs = calls[0]
    assert label == "run_federated_local"
    assert kwargs["devices"] == "0,1"
    assert kwargs["server"] is True
    assert kwargs["no_server"] is False
    assert kwargs["server_port"] == 8790
    assert kwargs["server_host"] == "0.0.0.0"
    assert kwargs["auth"] == "token"
    assert kwargs["progress_every"] == 25
    assert kwargs["federated_config"].role == "local"
    assert kwargs["federated_config"].islands == ("0", "1")
    assert kwargs["federated_config"].warmup_steps == 10
    assert kwargs["federated_config"].merge_rule == "weight_average"
    assert kwargs["federated_config"].mix_alpha == 0.4


def test_training_viewer_skips_for_worker_and_local_but_checks_no_server_conflicts(tmp_path):
    parser = cli._parser()
    for role in ("worker", "local"):
        args = parser.parse_args(["train", "model.toml", "--run-dir", str(tmp_path / "r"), "--federated", role, "--server"])
        assert isinstance(cli._training_viewer(args), nullcontext)

        bad_args = parser.parse_args([
            "train", "model.toml", "--run-dir", str(tmp_path / "r"),
            "--federated", role, "--no-server", "--port", "8765",
        ])
        with pytest.raises(ValueError, match="cannot be combined"):
            cli._training_viewer(bad_args)


def test_cli_header_prints_federated_summary_and_never_leaks_token(tmp_path, capsys):
    fed_cfg = FederatedConfig(
        role="worker",
        master="tcp://10.0.0.1:29600",
        token="SUPER_SECRET_BEARER_TOKEN",
        sync_every_steps=50,
    )
    cli._print_training_header(tmp_path / "run", "demo", "cpu", federated=fed_cfg)
    err = capsys.readouterr().err
    assert "Federated:      worker (master=tcp://10.0.0.1:29600, sync_every=50)" in err
    assert "SUPER_SECRET_BEARER_TOKEN" not in err

    local_cfg = FederatedConfig(role="local", islands=("0", "1"), merge_rule="delta_sgd", sync_every_steps=100)
    cli._print_training_header(tmp_path / "run", "demo", "cuda", federated=local_cfg)
    err_local = capsys.readouterr().err
    assert "0; 1 (federated local islands)" in err_local
    assert "Federated:      local (islands=0; 1, merge=delta_sgd, sync_every=100)" in err_local


# ==============================================================================
# Public Python API (hg.prepare, hg.prepare_resume, hg.train, hg.launch, hg.resume)
# ==============================================================================


def test_python_api_prepare_train_launch_and_resume_with_federated(tmp_path, monkeypatch):
    calls = _install_runtime_stubs(monkeypatch)
    model = hg.packaged("gaussian-grid")

    # hg.prepare with dict
    prep_local = hg.prepare(
        model,
        run_dir=tmp_path / "api_local",
        steps=20,
        devices="0,1",
        federated={"role": "local", "merge_rule": "delta_sgd"},
    )
    assert prep_local.profile is None
    assert prep_local.federated.role == "local"
    assert prep_local.federated.islands == ("0", "1")

    # hg.train with dict routes to run_federated_local and returns Run
    run_local = hg.train(
        model,
        run_dir=tmp_path / "api_local_train",
        steps=20,
        devices="0,1",
        federated={"role": "local"},
    )
    assert isinstance(run_local, hg.Run)
    assert run_local.manifest["role"] == "local"
    assert calls[-1][0] == "run_federated_local"

    # hg.train with FederatedConfig for worker returns Run without requiring manifest.json
    worker_cfg = FederatedConfig(role="worker", master="tcp://10.0.0.1:29600", sync_every_steps=10)
    run_worker = hg.train(
        model,
        run_dir=tmp_path / "api_worker_train",
        steps=20,
        device="cpu",
        federated=worker_cfg,
    )
    assert isinstance(run_worker, hg.Run)
    assert run_worker.manifest["role"] == "worker"
    assert calls[-1][0] == "run_federated_worker"

    # hg.launch with federated worker completes cleanly via wait()
    handle = hg.launch(
        model,
        run_dir=tmp_path / "api_worker_launch",
        steps=20,
        device="cpu",
        federated=worker_cfg,
    )
    launched_run = handle.wait(timeout=10.0)
    assert isinstance(launched_run, hg.Run)
    assert launched_run.manifest["role"] == "worker"

    # hg.prepare_resume and hg.resume with federated master
    _, stopped_dir, _, _ = _make_stopped_run(tmp_path, device="cpu")
    prep_res = hg.prepare_resume(stopped_dir, federated={"role": "master", "bind": "127.0.0.1:29620"})
    assert prep_res.federated.role == "master"
    assert prep_res.federated.bind == "127.0.0.1:29620"
    resumed = hg.resume(stopped_dir, federated={"role": "master", "bind": "127.0.0.1:29620"})
    assert isinstance(resumed, hg.Run)
    assert calls[-1][0] == "resume_federated_master"


def test_public_api_signatures_and_symbol_contract():
    for fn in (
        api.prepare,
        api.prepare_resume,
        api.train,
        api.launch,
        api.resume,
        execution.prepare_train,
        execution.prepare_resume,
        execution.train,
        execution.resume,
    ):
        assert "federated" in inspect.signature(fn).parameters, f"{fn.__qualname__} missing federated kwarg"

    assert hg.federated.FederatedConfig is FederatedConfig
    assert len(hg.__all__) == len(api.__all__)


# ==============================================================================
# Swarm Mode CLI Flags, `hypergan join`, Schema Parity, TLS & Torch-Free Check
# ==============================================================================


_VALID_PIN = "sha256:" + ("ab" * 32)
_OTHER_PIN = "sha256:" + ("cd" * 32)


@pytest.mark.parametrize("subcmd,target", [("train", "model.toml"), ("resume", "runs/demo")])
def test_cli_parses_all_new_swarm_flags_and_resolves_config(subcmd, target):
    parser = cli._parser()
    argv = [
        subcmd,
        target,
        "--federated", "master",
        "--fed-label", "spot-a6000-01",
        "--fed-heartbeat", "8.5",
        "--fed-lease", "35.0",
        "--fed-reconnect-max", "900.0",
        "--fed-max-round-seconds", "45.0",
        "--fed-min-round-steps", "8",
        "--fed-step-scale-mode", "sqrt",
        "--fed-quorum-agg", "trimmed_mean",
        "--fed-opt-sync", "moments_only",
        "--fed-outlier-mad", "4.5",
        "--fed-strike-limit", "4",
        "--fed-strict-config",
        "--fed-tls", "auto",
        "--fed-tls-pin", _VALID_PIN.upper(),
    ]
    args = parser.parse_args(argv)
    overrides = cli._collect_federated_cli_overrides(args)
    assert overrides == {
        "role": "master",
        "label": "spot-a6000-01",
        "heartbeat_interval": 8.5,
        "worker_lease_seconds": 35.0,
        "reconnect_max_seconds": 900.0,
        "max_round_seconds": 45.0,
        "min_round_steps": 8,
        "step_scale_mode": "sqrt",
        "quorum_aggregator": "trimmed_mean",
        "sync_optimizer_state": "moments_only",
        "outlier_mad_sigma": 4.5,
        "worker_strike_limit": 4,
        "strict_config_parity": True,
        "tls": "auto",
        "tls_pin": _VALID_PIN.upper(),
    }
    resolved = resolve_federated_config(None, cli_overrides=overrides)
    assert isinstance(resolved, FederatedConfig)
    assert resolved.label == "spot-a6000-01"
    assert resolved.heartbeat_interval == 8.5
    assert resolved.worker_lease_seconds == 35.0
    assert resolved.reconnect_max_seconds == 900.0
    assert resolved.max_round_seconds == 45.0
    assert resolved.min_round_steps == 8
    assert resolved.step_scale_mode == "sqrt"
    assert resolved.quorum_aggregator == "trimmed_mean"
    assert resolved.sync_optimizer_state == "moments_only"
    assert resolved.outlier_mad_sigma == 4.5
    assert resolved.worker_strike_limit == 4
    assert resolved.strict_config_parity is True
    assert resolved.tls == "auto"
    assert resolved.tls_pin == _VALID_PIN  # normalized lowercase!


def test_cli_tls_cert_mode_and_tls_uri_validation():
    parser = cli._parser()

    # --fed-tls cert with cert + key succeeds
    args_cert = parser.parse_args([
        "train", "model.toml",
        "--federated", "master",
        "--fed-tls", "cert",
        "--fed-tls-cert", "/tmp/server.crt",
        "--fed-tls-key", "/tmp/server.key",
    ])
    cfg_cert = resolve_federated_config(None, cli_overrides=cli._collect_federated_cli_overrides(args_cert))
    assert cfg_cert.tls == "cert"
    assert cfg_cert.tls_cert == "/tmp/server.crt"
    assert cfg_cert.tls_key == "/tmp/server.key"

    # --fed-tls cert without key raises ValueError during config validation
    args_missing_key = parser.parse_args([
        "train", "model.toml",
        "--federated", "master",
        "--fed-tls", "cert",
        "--fed-tls-cert", "/tmp/server.crt",
    ])
    with pytest.raises(ValueError, match="tls_cert and federated.tls_key"):
        resolve_federated_config(None, cli_overrides=cli._collect_federated_cli_overrides(args_missing_key))

    # Worker with tls:// URI + matching pin succeeds; conflicting pin fails
    args_tls_worker = parser.parse_args([
        "train", "model.toml",
        "--federated", "worker",
        "--fed-master", f"tls://gpu.example.com:29600?pin={_VALID_PIN}",
        "--fed-tls-pin", _VALID_PIN,
    ])
    cfg_tls_worker = resolve_federated_config(None, cli_overrides=cli._collect_federated_cli_overrides(args_tls_worker))
    assert cfg_tls_worker.master == f"tls://gpu.example.com:29600?pin={_VALID_PIN}"
    assert cfg_tls_worker.tls_pin == _VALID_PIN

    args_conflict = parser.parse_args([
        "train", "model.toml",
        "--federated", "worker",
        "--fed-master", f"tls://gpu.example.com:29600?pin={_VALID_PIN}",
        "--fed-tls-pin", _OTHER_PIN,
    ])
    with pytest.raises(ValueError, match="Conflicting TLS pins"):
        resolve_federated_config(None, cli_overrides=cli._collect_federated_cli_overrides(args_conflict))


def test_cli_omitted_strict_config_preserves_toml_true():
    parser = cli._parser()
    args = parser.parse_args(["train", "model.toml", "--federated", "master"])
    overrides = cli._collect_federated_cli_overrides(args)
    assert "strict_config_parity" not in overrides
    resolved = resolve_federated_config({"strict_config_parity": True}, cli_overrides=overrides)
    assert resolved.strict_config_parity is True


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--fed-heartbeat", "0"],
        ["--fed-heartbeat", "-5"],
        ["--fed-lease", "0"],
        ["--fed-reconnect-max", "-1"],
        ["--fed-max-round-seconds", "-2.5"],
        ["--fed-min-round-steps", "0"],
        ["--fed-step-scale-mode", "cubic"],
        ["--fed-quorum-agg", "median"],
        ["--fed-outlier-mad", "-1.0"],
        ["--fed-strike-limit", "-1"],
        ["--fed-tls", "strict"],
    ],
)
def test_cli_rejects_invalid_swarm_flag_values(bad_flags):
    parser = cli._parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "model.toml", *bad_flags])


def test_schema_federated_section_exact_parity_with_federated_fields(capsys):
    from hypergan.federated.config import (
        FEDERATED_FIELDS,
        OPT_SYNC_MODES,
        QUORUM_AGGREGATORS,
        STEP_SCALE_MODES,
        TLS_MODES,
    )
    from hypergan.schema_info import get_schema

    rc = cli.main(["schema", "--section", "federated", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == get_schema("federated")
    fields_doc = payload["fields"]
    assert set(fields_doc.keys()) == set(FEDERATED_FIELDS)
    assert fields_doc["sync_optimizer_state"]["choices"] == list(OPT_SYNC_MODES)
    assert "moments_only" in fields_doc["sync_optimizer_state"]["choices"]
    assert fields_doc["step_scale_mode"]["choices"] == list(STEP_SCALE_MODES)
    assert fields_doc["quorum_aggregator"]["choices"] == list(QUORUM_AGGREGATORS)
    assert fields_doc["tls"]["choices"] == list(TLS_MODES)
    for fname, meta in fields_doc.items():
        assert isinstance(meta.get("description"), str) and meta["description"].strip(), fname


def test_hypergan_join_cli_parsing_dispatch_and_validation(tmp_path, monkeypatch, capsys):
    calls: list[tuple[tuple, dict]] = []

    def _fake_join(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "worker_id": 4,
            "exit_reason": "master_stopped",
            "local_steps": 120,
            "syncs": 3,
        }

    worker_mod = types.ModuleType("hypergan.federated.worker")
    worker_mod.join_federated_swarm = _fake_join
    monkeypatch.setitem(sys.modules, "hypergan.federated.worker", worker_mod)
    monkeypatch.setenv("HYPERGAN_FED_TOKEN", "env-join-token")

    run_dir = tmp_path / "spot_worker_01"
    data_dir = tmp_path / "local_cifar10"

    # 1. Full flag set + --json output + env token fallback
    rc = cli.main([
        "join",
        f"tls://master.example.com:29600?pin={_VALID_PIN}",
        "--run-dir", str(run_dir),
        "--devices", "0,1",
        "--device", "cuda",
        "--batch-size", "16",
        "--precision", "float32",
        "--data-root", str(data_dir),
        "--label", "spot-t4-01",
        "--pin", _VALID_PIN,
        "--max-round-seconds", "45.0",
        "--sync-every", "80",
        "--heartbeat", "8.0",
        "--reconnect-max", "300.0",
        "--max-seconds", "600.0",
        "--stop-after-steps", "500",
        "--trust-remote-config",
        "--json",
    ])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["worker_id"] == 4
    assert len(calls) == 1
    pos, kw = calls[0]
    assert pos == (f"tls://master.example.com:29600?pin={_VALID_PIN}", run_dir)
    assert kw == {
        "token": "env-join-token",
        "tls_pin": _VALID_PIN,
        "devices": "0,1",
        "device": "cuda",
        "batch_size": 16,
        "precision": "float32",
        "data_root": data_dir,
        "label": "spot-t4-01",
        "max_round_seconds": 45.0,
        "sync_every_steps": 80,
        "federated_overrides": {"heartbeat_interval": 8.0, "reconnect_max_seconds": 300.0},
        "trust_remote_config": True,
        "max_seconds": 600.0,
        "stop_after_steps": 500,
    }

    # 2. Minimal invocation auto-generates runs/worker-<short>, uses --fed-token / --fed-tls-pin aliases, human output
    calls.clear()
    rc2 = cli.main([
        "join",
        "tcp://10.0.0.5:29600",
        "--fed-token", "cli-override-token",
        "--fed-tls-pin", _VALID_PIN,
    ])
    assert rc2 == 0
    stdout_txt = capsys.readouterr().out
    assert "Worker 4 finished (master_stopped): local_steps=120, syncs=3" in stdout_txt
    assert len(calls) == 1
    pos2, kw2 = calls[0]
    assert pos2[0] == "tcp://10.0.0.5:29600"
    assert pos2[1].parent == Path("runs")
    assert pos2[1].name.startswith("worker-")
    assert kw2["token"] == "cli-override-token"
    assert kw2["tls_pin"] == _VALID_PIN
    assert kw2["federated_overrides"] is None
    assert kw2["trust_remote_config"] is False

    # 3. Conflicting pins or invalid URI rejected cleanly without invoking join_federated_swarm
    calls.clear()
    rc_bad_pin = cli.main([
        "join",
        f"tls://master.example.com:29600?pin={_VALID_PIN}",
        "--pin", _OTHER_PIN,
    ])
    assert rc_bad_pin == 1
    assert "Conflicting TLS pins" in capsys.readouterr().err
    assert calls == []

    rc_bad_uri = cli.main(["join", "http://master.example.com:29600"])
    assert rc_bad_uri == 1
    assert "federated.master" in capsys.readouterr().err
    assert calls == []


def test_master_header_displays_swarm_summary_and_never_leaks_token(tmp_path, capsys):
    master_cfg = FederatedConfig(
        role="master",
        bind="0.0.0.0:29600",
        token="DO_NOT_LEAK_TOKEN",
        merge_rule="delayed_nesterov",
        sync_every_steps=100,
        sync_optimizer_state="moments_only",
        heartbeat_interval=10.0,
        worker_lease_seconds=45.0,
        tls="auto",
        tls_pin=_VALID_PIN,
    )
    cli._print_training_header(tmp_path / "run", "demo", "cpu", federated=master_cfg)
    err = capsys.readouterr().err
    assert "Federated:      master (" in err
    assert "merge=delayed_nesterov" in err
    assert "opt=moments_only" in err
    assert "heartbeat=10s/lease=45s" in err
    assert "tls=auto" in err
    assert f"pin={_VALID_PIN}" in err
    assert "DO_NOT_LEAK_TOKEN" not in err


def test_execution_prepare_train_preserves_all_new_swarm_fields(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path, device="cpu")
    calls = _install_runtime_stubs(monkeypatch)

    prep = execution.prepare_train(
        cfg_path,
        tmp_path / "swarm_master",
        steps=50,
        device="cpu",
        federated={
            "role": "master",
            "bind": "127.0.0.1:29655",
            "sync_optimizer_state": "moments_only",
            "heartbeat_interval": 8.0,
            "worker_lease_seconds": 32.0,
            "max_round_seconds": 60.0,
            "min_round_steps": 6,
            "step_scale_mode": "sqrt",
            "quorum_aggregator": "trimmed_mean",
            "outlier_mad_sigma": 4.5,
            "outlier_soft_sigma": 3.0,
            "max_gp_spike_ratio": 15.0,
            "worker_strike_limit": 2,
            "tls": "auto",
        },
    )
    fc = prep.federated
    assert isinstance(fc, FederatedConfig)
    assert fc.sync_optimizer_state == "moments_only"
    assert fc.heartbeat_interval == 8.0
    assert fc.worker_lease_seconds == 32.0
    assert fc.max_round_seconds == 60.0
    assert fc.min_round_steps == 6
    assert fc.step_scale_mode == "sqrt"
    assert fc.quorum_aggregator == "trimmed_mean"
    assert fc.outlier_mad_sigma == 4.5
    assert fc.outlier_soft_sigma == 3.0
    assert fc.max_gp_spike_ratio == 15.0
    assert fc.worker_strike_limit == 2
    assert fc.tls == "auto"

    prep.run()
    assert len(calls) == 1
    assert calls[0][0] == "run_federated_master"
    assert calls[0][2]["federated_config"] == fc


def test_hypergan_join_help_and_swarm_flags_stay_torch_free_in_subprocess(tmp_path):
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR

    code = """
import contextlib
import importlib.abc
import io
import json
import sys

class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy', 'particlegan'}:
            raise AssertionError('Unexpected heavy runtime import: ' + fullname)

sys.meta_path.insert(0, BlockHeavy())

from hypergan import cli

for argv in (['join', '--help'], ['train', '--help']):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cli.main(argv)
        except SystemExit as exc:
            assert exc.code == 0, (argv, exc.code)
    out = buf.getvalue()
    if argv[0] == 'join':
        assert 'MASTER_URI' in out
        assert '--trust-remote-config' in out
        assert '--data-root' in out
        assert '--pin' in out
    else:
        for flag in (
            '--fed-label', '--fed-heartbeat', '--fed-lease', '--fed-reconnect-max',
            '--fed-max-round-seconds', '--fed-min-round-steps', '--fed-step-scale-mode',
            '--fed-quorum-agg', '--fed-outlier-mad', '--fed-strike-limit',
            '--fed-strict-config', '--fed-tls', '--fed-tls-cert', '--fed-tls-key', '--fed-tls-pin',
        ):
            assert flag in out, f'Missing {flag}'

schema_buf = io.StringIO()
with contextlib.redirect_stdout(schema_buf):
    rc = cli.main(['schema', '--section', 'federated', '--json'])
assert rc == 0
payload = json.loads(schema_buf.getvalue())
for key in ('heartbeat_interval', 'worker_lease_seconds', 'step_scale_mode', 'outlier_mad_sigma', 'tls', 'tls_pin'):
    assert key in payload['fields'], f'Missing schema field {key}'

for mod in ('torch', 'numpy', 'particlegan'):
    assert mod not in sys.modules, f'{mod} was imported'
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_hypergan_join_quiet_flag_forwarded(tmp_path, monkeypatch, capsys):
    calls: list[tuple[tuple, dict]] = []

    def _fake_join(*args, **kwargs):
        calls.append((args, kwargs))
        return {"worker_id": 7, "exit_reason": "stop_after_steps", "local_steps": 10, "syncs": 1}

    worker_mod = types.ModuleType("hypergan.federated.worker")
    worker_mod.join_federated_swarm = _fake_join
    monkeypatch.setitem(sys.modules, "hypergan.federated.worker", worker_mod)

    rc = cli.main([
        "join",
        "tcp://10.0.0.5:29600",
        "--run-dir", str(tmp_path / "quiet_worker"),
        "--quiet",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["worker_id"] == 7
    assert len(calls) == 1
    assert calls[0][1]["quiet"] is True


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


def test_resume_restores_persisted_non_secret_federated_config_and_cli_overrides(
    tmp_path, monkeypatch
):
    from hypergan.config import resolve_config
    from hypergan.federated.master import resume_federated_master, run_federated_master

    raw_cfg = {
        "schema_version": 1,
        "defaults": _default_particlegan_preset(),
        "training": {"steps": 10, "batch_size": 8, "device": "cpu", "seed": 211},
        "prior": {"kind": "particles", "args": {"num_particles": 32, "z_dim": 4}},
        "components": {
            "generator": {
                "factory": "mlp",
                "inputs": {"x": "latent"},
                "args": {"input_dim": 4, "output_dim": 2, "hidden": [8]},
            },
            "discriminator": {
                "factory": "mlp",
                "inputs": {"x": "candidate"},
                "args": {"input_dim": 2, "output_dim": 1, "hidden": [8]},
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 4}},
    }
    cfg = resolve_config(raw_cfg)
    run_dir = tmp_path / "persisted_master_run"
    secret_token = "SUPER_SECRET_BEARER_TOKEN_NEVER_ON_DISK"

    initial_fed = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token=secret_token,
        merge_rule="delayed_nesterov",
        sync_optimizer_state="moments_only",
        wire_dtype="bfloat16",
        sync_every_steps=50,
        max_round_seconds=90.0,
        stagger_offset=25,
        warmup_steps=0,
        cooldown_steps=0,
        heartbeat_interval=8.0,
        worker_lease_seconds=35.0,
        max_concurrent_transfers=6,
        tls="auto",
    )

    manifest = run_federated_master(
        cfg,
        run_dir,
        federated_config=initial_fed,
        checkpoint_every=2,
        stop_after_steps=4,
        preview_every=0,
    )
    assert manifest["status"] == "stopped"
    assert manifest["steps"] == 4

    # 1. Verify bearer token is NEVER written to manifest.json, federated.json, or federated_state.json!
    manifest_text = (run_dir / "manifest.json").read_text(encoding="utf-8")
    assert secret_token not in manifest_text
    fed_json_text = (run_dir / "federated.json").read_text(encoding="utf-8")
    assert secret_token not in fed_json_text

    ckpt_fed_states = list((run_dir / "checkpoints").glob("*/federated_state.json"))
    assert ckpt_fed_states, "Expected checkpoint federated_state.json to be written"
    for p in ckpt_fed_states:
        txt = p.read_text(encoding="utf-8")
        assert secret_token not in txt
        doc = json.loads(txt)
        assert "federated_config" in doc
        assert "token" not in doc["federated_config"]
        assert doc["federated_config"]["sync_optimizer_state"] == "moments_only"
        assert doc["federated_config"]["wire_dtype"] == "bfloat16"
        assert doc["federated_config"]["max_round_seconds"] == 90.0
        assert doc["federated_config"]["stagger_offset"] == 25
        assert doc["federated_config"]["max_concurrent_transfers"] == 6

    manifest_doc = json.loads(manifest_text)
    assert "token" not in manifest_doc["federated"]["config"]
    assert manifest_doc["federated"]["config"]["merge_rule"] == "delayed_nesterov"

    # 2. Supply secret via HYPERGAN_FED_TOKEN env var and verify bare `prepare_resume(run_dir)`
    #    restores EVERY non-secret policy field automatically!
    monkeypatch.setenv("HYPERGAN_FED_TOKEN", "ENV_RESUMED_TOKEN")
    prep_bare = execution.prepare_resume(run_dir)
    fc_bare = prep_bare.federated
    assert isinstance(fc_bare, FederatedConfig)
    assert fc_bare.role == "master"
    assert fc_bare.bind == "127.0.0.1:0"
    assert fc_bare.token == "ENV_RESUMED_TOKEN"
    assert fc_bare.merge_rule == "delayed_nesterov"
    assert fc_bare.sync_optimizer_state == "moments_only"
    assert fc_bare.wire_dtype == "bfloat16"
    assert fc_bare.sync_every_steps == 50
    assert fc_bare.max_round_seconds == 90.0
    assert fc_bare.stagger_offset == 25
    assert fc_bare.heartbeat_interval == 8.0
    assert fc_bare.worker_lease_seconds == 35.0
    assert fc_bare.max_concurrent_transfers == 6
    assert fc_bare.tls == "auto"

    # 3. `hypergan resume <run_dir> --federated master` (only role passed) also preserves all saved fields!
    prep_role_only = execution.prepare_resume(run_dir, federated={"role": "master"})
    assert prep_role_only.federated == fc_bare

    # 4. Explicit CLI overrides win over saved values while keeping unspecified saved fields intact!
    prep_override = execution.prepare_resume(
        run_dir,
        federated={"role": "master", "max_round_seconds": 45.0, "wire_dtype": "float32"},
    )
    fc_ov = prep_override.federated
    assert isinstance(fc_ov, FederatedConfig)
    assert fc_ov.max_round_seconds == 45.0
    assert fc_ov.wire_dtype == "float32"
    assert fc_ov.merge_rule == "delayed_nesterov"
    assert fc_ov.sync_optimizer_state == "moments_only"
    assert fc_ov.stagger_offset == 25
    assert fc_ov.heartbeat_interval == 8.0
    assert fc_ov.worker_lease_seconds == 35.0
    assert fc_ov.tls == "auto"
    assert fc_ov.token == "ENV_RESUMED_TOKEN"

    # 5. Direct resume_federated_master(run_dir) with federated_config=None resumes seamlessly!
    resumed_manifest = resume_federated_master(
        run_dir,
        checkpoint_every=2,
        stop_after_steps=2,
        preview_every=0,
    )
    assert resumed_manifest["steps"] == 6
    assert resumed_manifest["federated"]["config"]["sync_optimizer_state"] == "moments_only"
    assert resumed_manifest["federated"]["config"]["wire_dtype"] == "bfloat16"
    assert "token" not in resumed_manifest["federated"]["config"]
    assert "ENV_RESUMED_TOKEN" not in (run_dir / "manifest.json").read_text(encoding="utf-8")

    # 6. CLI `hypergan resume <run_dir> --fed-max-round-seconds 60` merges CLI overrides cleanly!
    calls = _install_runtime_stubs(monkeypatch)
    rc = cli.main([
        "resume",
        str(run_dir),
        "--fed-max-round-seconds", "60",
        "--stop-after-steps", "2",
        "--no-server",
        "--no-previews",
    ])
    assert rc == 0
    assert len(calls) == 1
    assert calls[0][0] == "resume_federated_master"
    cli_fc = calls[0][2]["federated_config"]
    assert cli_fc.role == "master"
    assert cli_fc.max_round_seconds == 60.0
    assert cli_fc.sync_optimizer_state == "moments_only"
    assert cli_fc.wire_dtype == "bfloat16"
    assert cli_fc.stagger_offset == 25
    assert cli_fc.token == "ENV_RESUMED_TOKEN"


def test_hypergan_join_intra_island_strategy_cli_and_profile_parsing(tmp_path, monkeypatch, capsys):
    from hypergan.config import resolve_config
    from hypergan.execution_profiles import resolve_execution_profile
    from hypergan.federated.worker import _parse_join_devices

    calls: list[tuple[tuple, dict]] = []

    def _fake_join(*args, **kwargs):
        calls.append((args, kwargs))
        return {"worker_id": 2, "exit_reason": "stop_after_steps", "local_steps": 16, "syncs": 2}

    worker_mod = types.ModuleType("hypergan.federated.worker")
    worker_mod.join_federated_swarm = _fake_join
    monkeypatch.setitem(sys.modules, "hypergan.federated.worker", worker_mod)

    # 1. CLI parses -d 0,1,2,3 --strategy parameter_average --island-sync-every 8 cleanly!
    run_dir = tmp_path / "join-local-sgd"
    rc = cli.main([
        "join",
        "tcp://127.0.0.1:29600",
        "--run-dir", str(run_dir),
        "-d", "0,1,2,3",
        "--strategy", "parameter_average",
        "--island-sync-every", "8",
        "--json",
    ])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["worker_id"] == 2
    assert len(calls) == 1
    assert calls[0][1]["devices"] == "0,1,2,3"
    assert calls[0][1]["strategy"] == "parameter_average"
    assert calls[0][1]["island_sync_every"] == 8

    # 2. CLI parses --strategy pseudo_gradient without explicit --island-sync-every.
    calls.clear()
    rc2 = cli.main([
        "join",
        "tcp://127.0.0.1:29600",
        "-d", "0,1",
        "--strategy", "pseudo_gradient",
        "--quiet",
    ])
    assert rc2 == 0
    assert len(calls) == 1
    assert calls[0][1]["strategy"] == "pseudo_gradient"
    assert "island_sync_every" not in calls[0][1]

    # 3. CLI rejects invalid --strategy, --island-sync-every <= 0, and gradient_allreduce with K != 1.
    parser = cli._parser()
    for bad_args in (
        ["join", "tcp://127.0.0.1:29600", "--strategy", "unknown_strat"],
        ["join", "tcp://127.0.0.1:29600", "--island-sync-every", "0"],
        ["join", "tcp://127.0.0.1:29600", "--island-sync-every", "-4"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(bad_args)

    calls.clear()
    rc_bad_allreduce = cli.main([
        "join",
        "tcp://127.0.0.1:29600",
        "-d", "0,1",
        "--strategy", "gradient_allreduce",
        "--island-sync-every", "8",
    ])
    assert rc_bad_allreduce == 1
    assert "gradient_allreduce" in capsys.readouterr().err
    assert calls == []

    rc_bad_implicit = cli.main([
        "join",
        "tcp://127.0.0.1:29600",
        "-d", "0,1",
        "--island-sync-every", "8",
    ])
    assert rc_bad_implicit == 1
    assert "gradient_allreduce" in capsys.readouterr().err
    assert calls == []

    # 4. _parse_join_devices builds exact execution_profiles.py aggregation schema for multi-GPU & CPU Gloo.
    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        dev4, prof4 = _parse_join_devices(
            "0,1,2,3",
            None,
            {"training": {"device": "cuda"}},
            strategy="parameter_average",
            island_sync_every=8,
        )
        assert dev4 == "cuda"
        assert prof4 is not None
        assert prof4["execution"]["name"] == "cuda-replicated-nccl"
        assert prof4["execution"]["world_size"] == 4
        assert prof4["aggregation"] == {"strategy": "parameter_average", "sync_every_steps": 8}

        # Verify resolved profile matches execution_profiles.resolve_execution_profile strictly!
        cfg_cuda = resolve_config({"training": {"device": "cuda", "batch_size": 16}})
        resolved4 = resolve_execution_profile(prof4, cfg_cuda)
        assert resolved4["aggregation"]["strategy"] == "parameter_average"
        assert resolved4["aggregation"]["sync_every_steps"] == 8
        assert resolved4["execution"]["aggregation"]["strategy"] == "parameter_average"
        assert resolved4["execution"]["aggregation"]["sync_every_steps"] == 8

        # Default island_sync_every for pseudo_gradient / parameter_average is 8.
        dev_pg, prof_pg = _parse_join_devices(
            "cpu,cpu",
            None,
            {"training": {"device": "cpu"}},
            strategy="pseudo_gradient",
        )
        assert dev_pg == "cpu"
        assert prof_pg is not None
        assert prof_pg["execution"]["name"] == "cpu-replicated-gloo"
        assert prof_pg["aggregation"] == {"strategy": "pseudo_gradient", "sync_every_steps": 8}
        cfg_cpu = resolve_config({"training": {"device": "cpu", "batch_size": 8}})
        resolved_pg = resolve_execution_profile(prof_pg, cfg_cpu)
        assert resolved_pg["aggregation"]["strategy"] == "pseudo_gradient"
        assert resolved_pg["aggregation"]["sync_every_steps"] == 8

        # Single-device join ignores valid strategy cleanly, still validates island_sync_every <= 0.
        dev_single, prof_single = _parse_join_devices(
            "0",
            None,
            {"training": {"device": "cuda"}},
            strategy="parameter_average",
            island_sync_every=8,
        )
        assert dev_single == "cuda:0"
        assert prof_single is None

        with pytest.raises(ValueError, match="island_sync_every"):
            _parse_join_devices("0", None, {"training": {"device": "cpu"}}, strategy="parameter_average", island_sync_every=0)
        with pytest.raises(ValueError, match="strategy"):
            _parse_join_devices("cpu,cpu", None, {"training": {"device": "cpu"}}, strategy="bogus")
    finally:
        if prev_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd


def test_wave1_async_overlap_and_quic_cli_flags_train_and_join(tmp_path, monkeypatch):
    # 1. Verify train CLI maps all Wave 1 --fed-* flags into FederatedConfig cleanly.
    cfg_path = _make_project(tmp_path, device="cpu", name="wave1-cli-project")

    calls = _install_runtime_stubs(monkeypatch)
    rc = cli.main([
        "train",
        str(cfg_path),
        "--run-dir", str(tmp_path / "run-master"),
        "--no-server",
        "--no-previews",
        "--federated", "master",
        "--fed-bind", "127.0.0.1:0",
        "--fed-async-sync",
        "--fed-reverse-merge-alpha", "0.75",
        "--fed-max-overlap-steps", "20",
        "--fed-quorum-cosine-min", "-0.1",
        "--fed-quorum-min-trimmed", "4",
        "--fed-quorum-grace-adaptive",
        "--fed-delta-reply-ring-size", "8",
        "--fed-wire-compression", "zstd",
        "--fed-transport", "dual",
        "--fed-quic-streams", "8",
        "--no-fed-quic-fallback",
    ])
    assert rc == 0
    assert len(calls) == 1
    fed_cfg = calls[0][2]["federated_config"]
    assert fed_cfg.async_sync is True
    assert fed_cfg.reverse_merge_alpha == 0.75
    assert fed_cfg.max_overlap_steps == 20
    assert fed_cfg.quorum_cosine_min == -0.1
    assert fed_cfg.quorum_min_trimmed == 4
    assert fed_cfg.quorum_grace_adaptive is True
    assert fed_cfg.delta_reply_ring_size == 8
    assert fed_cfg.wire_compression == "zstd"
    assert fed_cfg.transport == "dual"
    assert fed_cfg.tls == "auto"
    assert fed_cfg.quic_streams == 8
    assert fed_cfg.quic_fallback is False

    # 2. Verify hypergan join parses quic:// URI + --no-async-sync / --async-sync + --no-quic-fallback.
    join_calls: list[tuple[tuple, dict]] = []

    def _fake_join(*args, **kwargs):
        join_calls.append((args, kwargs))
        return {"worker_id": 1, "exit_reason": "completed", "local_steps": 4, "syncs": 1}

    worker_mod = types.ModuleType("hypergan.federated.worker")
    worker_mod.join_federated_swarm = _fake_join
    monkeypatch.setitem(sys.modules, "hypergan.federated.worker", worker_mod)

    pin = "sha256:" + ("0a" * 32)
    rc_join = cli.main([
        "join",
        f"quic://127.0.0.1:29600?pin={pin}",
        "--run-dir", str(tmp_path / "join-quic"),
        "--no-async-sync",
        "--reverse-merge-alpha", "0.5",
        "--max-overlap-steps", "10",
        "--wire-compression", "zlib",
        "--quic-streams", "6",
        "--no-quic-fallback",
        "--quiet",
    ])
    assert rc_join == 0
    assert len(join_calls) == 1
    j_args, j_kwargs = join_calls[0]
    assert j_args[0] == f"quic://127.0.0.1:29600?pin={pin}"
    assert j_kwargs["federated_overrides"] == {
        "async_sync": False,
        "reverse_merge_alpha": 0.5,
        "max_overlap_steps": 10,
        "wire_compression": "zlib",
        "quic_streams": 6,
        "quic_fallback": False,
    }
