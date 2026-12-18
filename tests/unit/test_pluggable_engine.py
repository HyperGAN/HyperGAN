"""Unit tests for the pluggable trainer-level Engine seam."""
from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from hypergan.config import (
    config_values,
    fingerprint,
    load_config,
    numerical_values,
    resolve_config,
    resume_compatible,
)
from hypergan.engine import (
    DEFAULT_ENGINE_NAME,
    ENGINE_ENTRY_POINT_GROUP,
    Engine,
    ParticleGANEngine,
    get_engine,
    list_engines,
    load_engine_from_factory,
    normalize_engine_table,
    parse_defaults_spec,
    register_engine,
    resolve_engine,
    unregister_engine,
)
from hypergan.federated.island import (
    SingleDeviceIsland,
    federated_config_digest,
    federated_model_contract_digest,
)
from hypergan.federated.merge import validate_payload_finite
from hypergan.federated.state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    apply_delta_to_state,
    compute_delta,
    extract_trainable_state,
)
from hypergan.federated.transport import pack_payload, unpack_payload
from hypergan.federated.worker import validate_remote_contract_config
from hypergan.metrics import metric_catalog, select_metrics, validate_update_scalars
from hypergan.model_file import ModelFileError, lower
from hypergan.single_execution import SingleProcessExecution

from tests.unit._dummy_engine_plugin import DummyStatefulEngine

DUMMY_FACTORY = "tests.unit._dummy_engine_plugin:DummyStatefulEngine"
DUMMY_FACTORY_FN = "tests.unit._dummy_engine_plugin:make_dummy_engine"


def _minimal_model_toml(
    *,
    defaults: str | None = None,
    engine_block: str = "",
    steps: int = 5,
    batch_size: int = 8,
    seed: int = 42,
) -> str:
    defaults_line = f'defaults = "{defaults}"\n' if defaults is not None else ""
    return f"""\
format = "hypergan-model/1"
name = "test/pluggable-engine"
{defaults_line}
{engine_block}
[data]
builtin = "gaussian_grid"
side = 4
noise = 0.02

[prior]
kind = "particles"
z_dim = 4
num_particles = 64

[networks.gen]
role = "generator"
module = "hypergan.recipes:MLP"
args = {{ input_dim = 4, output_dim = 2, hidden = [16, 16] }}
inputs = {{ x = "latent" }}

[networks.disc]
role = "critic"
module = "hypergan.recipes:MLP"
args = {{ input_dim = 2, output_dim = 1, hidden = [16, 16] }}
inputs = {{ x = "candidate" }}

[[losses]]
type = "adversarial"
critic = "disc"

[[losses]]
type = "prior"

[train]
steps = {steps}
batch_size = {batch_size}
seed = {seed}
device = "cpu"
lr_floor = 1.0
every_steps = 1

[sampling]
count = 8
seed = 123
"""


def _small_raw_config(*, engine: dict | None = None, steps: int = 4, batch_size: int = 8, seed: int = 42) -> dict:
    raw = {
        "name": "test/dummy-engine",
        "data": {"factory": "gaussian_grid", "args": {"side": 4, "noise": 0.02}},
        "components": {
            "generator": {
                "factory": "mlp",
                "args": {"input_dim": 4, "output_dim": 2, "hidden": [16, 16]},
                "inputs": {"x": "latent"},
                "trainable": True,
            },
            "discriminator": {
                "factory": "mlp",
                "args": {"input_dim": 2, "output_dim": 1, "hidden": [16, 16]},
                "inputs": {"x": "candidate"},
                "trainable": True,
            },
        },
        "prior": {"kind": "particles", "args": {"num_particles": 64, "z_dim": 4}},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "lr_floor": 1.0,
        },
        "metrics": {"every_steps": 1},
        "sampling": {"count": 8, "seed": 123},
    }
    if engine is not None:
        raw["engine"] = deepcopy(engine)
    return raw


class _FakeEntryPoint:
    def __init__(self, name: str, group: str, target):
        self.name = name
        self.group = group
        self._target = target
        self.value = repr(target)

    def load(self):
        return self._target


class _FakeEntryPoints:
    def __init__(self, items):
        self._items = list(items)

    def select(self, *, group=None):
        if group is None:
            return list(self._items)
        return [ep for ep in self._items if ep.group == group]


# ---------------------------------------------------------------------------
# 1. Torch-Free Invariant, Discovery & Protocol Tests
# ---------------------------------------------------------------------------


def test_engine_module_and_cli_validate_are_strictly_torch_free(tmp_path):
    """Config loading, namespaced defaults, [engine] validation, and `hypergan validate` never import torch."""
    toml_path = tmp_path / "dummy_engine.toml"
    toml_path.write_text(
        _minimal_model_toml(
            defaults="particlegan:unified_v20",
            engine_block=f'[engine]\nfactory = "{DUMMY_FACTORY}"\n\n[engine.args]\ntag = "cli_check"\nsync_mode = "merge"\n',
        ),
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "src"), str(repo_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )

    check = f"""
import sys
from hypergan.config import load_config
from hypergan.engine import Engine, ParticleGANEngine, resolve_engine
from hypergan.metrics import metric_catalog

cfg = load_config({str(toml_path)!r})
assert cfg["engine"]["factory"] == {DUMMY_FACTORY!r}
assert cfg["engine"]["args"]["tag"] == "cli_check"
assert cfg["engine"]["args"]["emit_online"] is True
assert cfg["recipe"]["name"] == "unified_v20"
eng = resolve_engine(cfg)
assert isinstance(eng, Engine)
assert eng.name == "dummy_stateful"
cat = metric_catalog(cfg)
assert "online/dummy_err" in cat["metrics"]
assert "torch" not in sys.modules, f"torch imported: {{sys.modules.get('torch')}}"
assert "numpy" not in sys.modules, f"numpy imported: {{sys.modules.get('numpy')}}"

from hypergan.cli import main as cli_main
rc = cli_main(["validate", {str(toml_path)!r}])
assert rc == 0
assert "torch" not in sys.modules, f"torch imported during cli validate: {{sys.modules.get('torch')}}"
"""
    proc = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_builtin_particlegan_engine_protocol_and_zero_fingerprint_change():
    engine = get_engine()
    assert isinstance(engine, ParticleGANEngine)
    assert isinstance(engine, Engine)
    assert engine.name == DEFAULT_ENGINE_NAME
    assert DEFAULT_ENGINE_NAME in list_engines()

    base_cfg = resolve_config(_small_raw_config())
    explicit_default_cfg = resolve_config(_small_raw_config(engine={"name": "particlegan", "args": {}}))

    assert "engine" not in base_cfg
    assert explicit_default_cfg["engine"] == {"name": "particlegan", "args": {}}
    assert fingerprint(base_cfg) == fingerprint(explicit_default_cfg)
    assert federated_config_digest(base_cfg) == federated_config_digest(explicit_default_cfg)
    assert federated_model_contract_digest(base_cfg) == federated_model_contract_digest(explicit_default_cfg)
    assert resume_compatible(explicit_default_cfg, base_cfg)
    assert "engine" not in numerical_values(explicit_default_cfg)
    assert config_values(explicit_default_cfg)["engine"] == {"name": "particlegan", "args": {}}

    with pytest.raises(ValueError, match="Unknown particlegan engine args"):
        resolve_config(_small_raw_config(engine={"name": "particlegan", "args": {"bogus": 1}}))


def test_entry_point_and_factory_discovery(monkeypatch):
    # Entry-point discovery: class is automatically instantiated via cls()
    fake_eps = _FakeEntryPoints([
        _FakeEntryPoint("dummy_ep", ENGINE_ENTRY_POINT_GROUP, DummyStatefulEngine),
    ])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: fake_eps)

    assert "dummy_ep" in list_engines()
    ep_engine = get_engine("dummy_ep")
    assert isinstance(ep_engine, DummyStatefulEngine)
    assert isinstance(ep_engine, Engine)

    # Factory path discovery: class and 0-arg factory function
    fac_engine = load_engine_from_factory(DUMMY_FACTORY)
    assert isinstance(fac_engine, DummyStatefulEngine)
    fn_engine = load_engine_from_factory(DUMMY_FACTORY_FN)
    assert isinstance(fn_engine, DummyStatefulEngine)

    # Reject bad engine objects & duplicate entry points
    class _Incomplete:
        name = "broken"

    bad_eps = _FakeEntryPoints([_FakeEntryPoint("broken", ENGINE_ENTRY_POINT_GROUP, _Incomplete)])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: bad_eps)
    with pytest.raises(ValueError, match="does not satisfy hypergan.engine.Engine"):
        get_engine("broken")

    dup_eps = _FakeEntryPoints([
        _FakeEntryPoint("dup", ENGINE_ENTRY_POINT_GROUP, DummyStatefulEngine),
        _FakeEntryPoint("dup", ENGINE_ENTRY_POINT_GROUP, DummyStatefulEngine),
    ])
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: dup_eps)
    with pytest.raises(ValueError, match="Multiple entry points"):
        get_engine("dup")

    # Reject combining name and factory
    with pytest.raises(ValueError, match="not both"):
        get_engine("particlegan", factory=DUMMY_FACTORY)

    with pytest.raises(ValueError, match="expected 'module:object'"):
        load_engine_from_factory("not_a_factory_path")


def test_programmatic_register_and_namespaced_defaults_and_orthogonal_combinations(tmp_path):
    register_engine(DummyStatefulEngine())
    try:
        assert "dummy_stateful" in list_engines()
        assert parse_defaults_spec("hypergan") == (None, None)
        assert parse_defaults_spec("particlegan") == ("particlegan", None)
        assert parse_defaults_spec("dummy_stateful:basic") == ("dummy_stateful", "basic")

        # 1. Namespaced engine defaults without explicit [engine] adopts preset's default engine & args
        p1 = tmp_path / "preset_only.toml"
        p1.write_text(_minimal_model_toml(defaults="dummy_stateful:basic"), encoding="utf-8")
        c1 = load_config(p1)
        assert c1["optimizer"]["lr"] == 0.0005
        assert c1["training"]["ema"] == 0.99
        assert c1["engine"]["name"] == "dummy_stateful"
        assert c1["engine"]["args"]["tag"] == "basic_default"
        assert c1["engine"]["args"]["sync_mode"] == "merge"

        # 2. User [engine.args] merges on top of preset's default args for same engine
        p2 = tmp_path / "preset_override.toml"
        p2.write_text(
            _minimal_model_toml(
                defaults="dummy_stateful:basic",
                engine_block='[engine]\nname = "dummy_stateful"\nargs = { tag = "custom_tag", scale = 2.0 }\n',
            ),
            encoding="utf-8",
        )
        c2 = load_config(p2)
        assert c2["engine"]["args"]["tag"] == "custom_tag"
        assert c2["engine"]["args"]["sync_mode"] == "merge"
        assert c2["engine"]["args"]["scale"] == 2.0

        # 3. Orthogonal: defaults = "particlegan:unified_v20" + [engine] name = "dummy_stateful"
        p3 = tmp_path / "orthogonal_pg_to_dummy.toml"
        p3.write_text(
            _minimal_model_toml(
                defaults="particlegan:unified_v20",
                engine_block='[engine]\nname = "dummy_stateful"\nargs = { tag = "ortho", sync_mode = "master" }\n',
            ),
            encoding="utf-8",
        )
        c3 = load_config(p3)
        assert c3["recipe"]["name"] == "unified_v20"
        assert c3["optimizer"]["implementation"] == "recipe"
        assert c3["engine"] == {
            "name": "dummy_stateful",
            "args": {
                "tag": "ortho",
                "sync_mode": "master",
                "emit_online": True,
                "scale": 1.0,
                "custom_validator": False,
            },
        }
        # Idempotent re-resolution via load_config(resolved)
        c3_again = load_config(c3)
        assert fingerprint(c3_again) == fingerprint(c3)
        assert c3_again["engine"] == c3["engine"]

        # 4. Orthogonal: defaults = "dummy_stateful:basic" + explicit [engine] name = "particlegan"
        p4 = tmp_path / "orthogonal_dummy_to_pg.toml"
        p4.write_text(
            _minimal_model_toml(
                defaults="dummy_stateful:basic",
                engine_block='[engine]\nname = "particlegan"\n',
            ),
            encoding="utf-8",
        )
        c4 = load_config(p4)
        assert c4["optimizer"]["lr"] == 0.0005
        assert c4["engine"] == {"name": "particlegan", "args": {}}
    finally:
        unregister_engine("dummy_stateful")


def test_engine_toml_validation_and_digests_and_remote_trust():
    # Reject invalid [engine] tables
    with pytest.raises(ValueError, match="needs exactly one of name, factory"):
        normalize_engine_table({})
    with pytest.raises(ValueError, match="needs exactly one of name, factory"):
        normalize_engine_table({"name": "a", "factory": DUMMY_FACTORY})
    with pytest.raises(ValueError, match="Unknown engine field"):
        normalize_engine_table({"name": "particlegan", "episodes": True})
    with pytest.raises(ValueError, match="finite JSON-serializable"):
        normalize_engine_table({"name": "particlegan", "args": {"bad": float("nan")}})
    with pytest.raises(ModelFileError):
        lower({"networks": {"g": {"role": "generator", "module": "m:G", "inputs": {"x": "latent"}},
                            "d": {"role": "critic", "module": "m:D", "inputs": {"x": "candidate"}}},
               "losses": [{"type": "adversarial", "critic": "d"}],
               "data": {"builtin": "gaussian_grid"},
               "engine": {"name": "a", "factory": "b:C"}})

    # Fingerprints, resume_compatible, and federated digests all pin [engine]
    c_a = resolve_config(_small_raw_config(engine={"factory": DUMMY_FACTORY, "args": {"tag": "a", "scale": 1.0}}))
    c_b = resolve_config(_small_raw_config(engine={"factory": DUMMY_FACTORY, "args": {"tag": "b", "scale": 1.0}}))
    c_pg = resolve_config(_small_raw_config())

    assert fingerprint(c_a) != fingerprint(c_b)
    assert fingerprint(c_a) != fingerprint(c_pg)
    assert federated_config_digest(c_a) != federated_config_digest(c_b)
    assert federated_model_contract_digest(c_a) != federated_model_contract_digest(c_b)
    assert federated_model_contract_digest(c_a) != federated_model_contract_digest(c_pg)

    compat_diff = resume_compatible(c_b, c_a)
    assert not compat_diff
    assert any(d.startswith("engine.") for d in compat_diff.differences)
    assert not resume_compatible(c_a, c_pg)

    # Remote federated contract security gate
    with pytest.raises(ValueError, match="untrusted engine"):
        validate_remote_contract_config(c_a, trust_remote_config=False)
    assert validate_remote_contract_config(c_a, trust_remote_config=True)["engine"] == c_a["engine"]
    assert validate_remote_contract_config(c_pg, trust_remote_config=False)


# ---------------------------------------------------------------------------
# 2. Custom Stateful Engine Round-Trip: Train, Checkpoint, Resume, Preview, Inference
# ---------------------------------------------------------------------------


def test_stateful_engine_single_process_train_checkpoint_resume_preview_inference(tmp_path):
    from hypergan.artifacts import read_inference_bundle
    from hypergan.checkpoints import read_checkpoint, restore_trainer_cross_topology, trainer_state
    from hypergan.preview_snapshot import capture_snapshot_state

    cfg = resolve_config(
        _small_raw_config(
            engine={"factory": DUMMY_FACTORY, "args": {"tag": "roundtrip", "scale": 1.5, "emit_online": True}},
            steps=5,
            batch_size=8,
            seed=17,
        )
    )

    # Uninterrupted 5-step reference run
    full_exec = SingleProcessExecution(cfg)
    try:
        full_exec.start()
        full_rows = [full_exec.update().metrics for _ in range(5)]
        full_local_mem = full_exec._trainer.local_memory.clone()
        full_stat_count = full_exec._trainer.shared_stat_count
        full_stat_sum = full_exec._trainer.shared_stat_sum.clone()
        full_gen_sd = {k: v.clone() for k, v in full_exec._trainer.graph.state_dict().items()}
    finally:
        full_exec.shutdown()

    assert full_stat_count == 5
    assert all("online/dummy_err" in r and isinstance(r["online/dummy_err"], float) for r in full_rows)

    # Check metric catalog & select_metrics publish online/dummy_err
    catalog = metric_catalog(cfg)
    assert "online/dummy_err" in catalog["metrics"]
    published, statuses, status = select_metrics(cfg, catalog, full_rows[-1], step=5, step_seconds=0.01)
    assert status == "sampled"
    assert published["online/dummy_err"] == full_rows[-1]["online/dummy_err"]
    assert "online/dummy_err" not in statuses

    # Split run: train 3 steps -> checkpoint -> resume -> train 2 more steps
    run_dir = tmp_path / "run_split"
    run_dir.mkdir()
    exec1 = SingleProcessExecution(cfg)
    try:
        info = exec1.start()
        for _ in range(3):
            exec1.update()
        ckpt_meta = dict(
            info.checkpoint_metadata,
            run_id="run-1",
            attempt_id="attempt-1",
            next_sample_sequence=1,
        )
        (run_dir / "manifest.json").write_text(
            json.dumps({"config": config_values(cfg), "config_sha256": fingerprint(cfg)}),
            encoding="utf-8",
        )
        ckpt_dir = exec1.checkpoint(run_dir, ckpt_meta)

        # Verify engine_state is stored in checkpoint state.pt
        _, _, raw_ckpt_state = read_checkpoint(run_dir, ckpt_dir)
        assert "engine_state" in raw_ckpt_state
        assert raw_ckpt_state["engine_state"]["shared_stat_count"] == 3

        # Preview snapshot & inference EMA bundle
        preview_snap = capture_snapshot_state(
            exec1._trainer,
            exec1._last_batch,
            {"run_id": "run-1", "attempt_id": "attempt-1", "attempt_index": 1},
        )
        assert preview_snap["step"] == 3

        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        art = exec1.inference(bundle_dir, {"run_id": "run-1", "attempt_id": "attempt-1"})
        assert art.bundle_path.is_file()
        assert art.sample_path.is_file()
        bundle_data, _ = read_inference_bundle(art.bundle_path)
        assert bundle_data["config"]["engine"]["factory"] == DUMMY_FACTORY
    finally:
        exec1.shutdown()

    # Resume into fresh SingleProcessExecution and complete steps 4 and 5
    exec2 = SingleProcessExecution(cfg)
    try:
        restored = exec2.restore(run_dir, ckpt_dir, "run-1", fingerprint(cfg))
        assert restored.step == 3
        assert exec2._trainer.shared_stat_count == 3
        resumed_rows = [exec2.update().metrics for _ in range(2)]
        assert torch.equal(exec2._trainer.local_memory, full_local_mem)
        assert exec2._trainer.shared_stat_count == full_stat_count
        assert torch.equal(exec2._trainer.shared_stat_sum, full_stat_sum)
        assert resumed_rows[-1]["online/dummy_err"] == pytest.approx(full_rows[-1]["online/dummy_err"], rel=0.0, abs=0.0)
        for k, v in full_gen_sd.items():
            assert torch.equal(exec2._trainer.graph.state_dict()[k], v), f"mismatch on {k}"

        # Cross-topology restore also invokes load_extra_state_dict
        exec3 = SingleProcessExecution(cfg)
        try:
            exec3._open()
            restore_trainer_cross_topology(exec3._trainer, deepcopy(raw_ckpt_state), rank=0, world_size=1)
            assert exec3._trainer.shared_stat_count == 3
        finally:
            exec3.shutdown()
    finally:
        exec2.shutdown()

    # Verify ReferenceTrainer omits engine_state completely (no null object)
    pg_cfg = resolve_config(_small_raw_config(steps=2, batch_size=8))
    pg_exec = SingleProcessExecution(pg_cfg)
    try:
        pg_exec.start()
        pg_exec.update()
        pg_state = trainer_state(pg_exec._trainer, pg_exec._last_batch)
        assert "engine_state" not in pg_state
    finally:
        pg_exec.shutdown()


def test_update_scalar_validation_online_and_custom_override():
    valid_row = {
        "d_loss": 1.0,
        "g_loss": 1.0,
        "d_adversarial": 0.5,
        "g_adversarial": 0.5,
        "prior_loss": 0.1,
        "gradient_penalty": 0.2,
        "lr_scale": 1.0,
        "d_adversarial_weighted": 0.5,
        "g_adversarial_weighted": 0.5,
        "objectives": [],
        "online/mse": 0.25,
    }
    validate_update_scalars(valid_row, 0)

    bad_row = dict(valid_row, **{"online/mse": float("nan")})
    with pytest.raises(ValueError, match="Invalid finite global metric: online/mse"):
        validate_update_scalars(bad_row, 0)

    # Custom validator override on trainer is honored by SingleProcessExecution
    cfg = resolve_config(
        _small_raw_config(
            engine={"factory": DUMMY_FACTORY, "args": {"custom_validator": True}},
            steps=2,
            batch_size=8,
        )
    )
    exe = SingleProcessExecution(cfg)
    try:
        exe.start()
        completed = exe.update()
        assert completed.metrics["custom/only"] == 1.0
    finally:
        exe.shutdown()


# ---------------------------------------------------------------------------
# 3. Federated State Sync Hooks (SingleDeviceIsland + Master/Worker End-to-End)
# ---------------------------------------------------------------------------


def test_federated_engine_sync_state_codec_and_single_device_island():
    # ReferenceTrainer omits engine_state from TrainableState and wire dicts
    pg_cfg = resolve_config(_small_raw_config(steps=3, batch_size=8))
    pg_island = SingleDeviceIsland.from_config(pg_cfg)
    try:
        pg_island.start()
        pg_island.update()
        pg_ts = pg_island.extract_trainable_state()
        assert pg_ts.engine_state is None
        assert "engine_state" not in pg_ts.to_wire_dict()
        pg_delta = compute_delta(pg_ts, pg_ts, pg_island.state_spec)
        assert pg_delta.engine_state is None
        assert "engine_state" not in pg_delta.to_wire_dict()
    finally:
        pg_island.shutdown()

    # Stateful engine carries engine_state across wire pack/unpack, delta round-trip, and SingleDeviceIsland apply
    cfg = resolve_config(
        _small_raw_config(
            engine={"factory": DUMMY_FACTORY, "args": {"sync_mode": "merge"}},
            steps=6,
            batch_size=8,
        )
    )
    island_a = SingleDeviceIsland.from_config(cfg)
    island_b = SingleDeviceIsland.from_config(cfg)
    try:
        island_a.start()
        island_b.start()
        base_state = island_a.extract_trainable_state()
        for _ in range(3):
            island_a.update()
        island_b.update()
        b_local_mem_before = island_b.trainer.local_memory.clone()

        cur_a = island_a.extract_trainable_state()
        assert cur_a.engine_state is not None
        assert cur_a.engine_state["shared_stat_count"] == 3

        # Zero-pickle transport wire round-trip
        wire = cur_a.to_wire_dict()
        assert "engine_state" in wire
        packed_meta, blob = pack_payload(wire)
        unpacked = unpack_payload(packed_meta["payload"], packed_meta["tensors"], blob)
        restored_ts = TrainableState.from_wire_dict(unpacked)
        assert restored_ts.engine_state is not None
        assert restored_ts.engine_state["shared_stat_count"] == 3
        assert torch.equal(restored_ts.engine_state["shared_stat_sum"], cur_a.engine_state["shared_stat_sum"])

        # Delta round-trip preserves engine_state
        delta = compute_delta(cur_a, base_state, island_a.state_spec)
        assert delta.engine_state is not None
        delta_rt = TrainableDelta.from_wire_dict(delta.to_wire_dict())
        reconstructed = apply_delta_to_state(base_state, delta_rt, island_a.state_spec)
        assert reconstructed.engine_state is not None
        assert reconstructed.engine_state["shared_stat_count"] == 3

        # Finite guard rejects NaN in engine_state
        bad_ts = cur_a.clone()
        bad_ts.engine_state["shared_stat_sum"] = torch.tensor([float("nan"), 0.0])
        ok, msg = validate_payload_finite(bad_ts, island_a.state_spec)
        assert not ok and "engine_state" in msg

        # Apply onto island_b (worker role): updates shared stats, NEVER overwrites island-local memory!
        island_b.apply_trainable_state(reconstructed, sync_step=3)
        assert island_b.trainer.shared_stat_count == 3
        assert torch.equal(island_b.trainer.shared_stat_sum, cur_a.engine_state["shared_stat_sum"])
        assert torch.equal(island_b.trainer.local_memory, b_local_mem_before)
    finally:
        island_a.shutdown()
        island_b.shutdown()


@pytest.mark.parametrize("sync_mode", ["merge", "master", "local"])
def test_federated_master_worker_end_to_end_engine_sync_modes(tmp_path, sync_mode):
    """End-to-end Master + Worker federated sync exercising merge/master/local engine sync modes."""
    from hypergan.federated.config import FederatedConfig
    from hypergan.federated.master import FederatedMasterExecution
    from hypergan.federated.worker import FederatedWorkerRunner

    cfg = resolve_config(
        _small_raw_config(
            engine={"factory": DUMMY_FACTORY, "args": {"sync_mode": sync_mode}},
            steps=20,
            batch_size=8,
            seed=101,
        )
    )
    master_fed = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token="test-token-engine-sync",
        warmup_steps=1,
        sync_every_steps=2,
        merge_rule="delta_sgd",
        outer_lr=0.5,
        sync_optimizer_state="local",
        max_delta_norm=0.0,
        outlier_mad_sigma=0.0,
        outlier_soft_sigma=0.0,
    )
    master_exec = FederatedMasterExecution(cfg, federated_config=master_fed, run_dir=tmp_path / "master_run")
    worker_result: dict = {}
    worker_errors: list[BaseException] = []
    worker_runner_holder: list[FederatedWorkerRunner] = []

    try:
        master_exec.start()
        assert master_exec.coordinator is not None
        host, port = master_exec.coordinator.bound_address
        worker_fed = FederatedConfig(
            role="worker",
            master=f"tcp://{host}:{port}",
            token="test-token-engine-sync",
            sync_every_steps=2,
            connect_timeout=10.0,
            sync_timeout=10.0,
            reconnect_max_seconds=0.0,
        )
        worker_runner = FederatedWorkerRunner(
            cfg,
            tmp_path / "worker_run",
            federated_config=worker_fed,
            stop_after_steps=2,
            quiet=True,
        )
        worker_runner_holder.append(worker_runner)

        def _run_worker():
            try:
                worker_result["summary"] = worker_runner.run()
            except BaseException as exc:
                worker_errors.append(exc)

        wt = threading.Thread(target=_run_worker, daemon=True)
        wt.start()

        # Master steps until at least 1 worker sync has been committed
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and master_exec._syncs_applied < 1:
            master_exec.update()
            time.sleep(0.01)

        wt.join(timeout=15.0)
        assert not worker_errors, f"Worker failed: {worker_errors!r}"
        assert master_exec._syncs_applied >= 1
        assert worker_result["summary"]["sync_count"] >= 1

        master_trainer = master_exec.island.trainer
        master_steps = master_trainer.step
        if sync_mode == "merge":
            # Master merged worker's 2 steps + Master's own steps -> count > master_steps!
            assert master_trainer.shared_stat_count > master_steps
            assert any(role == "master" for role, _, _ in master_trainer.applied_sync_events)
        elif sync_mode == "master":
            # Master kept strictly its own step count (did not add worker count)
            assert master_trainer.shared_stat_count == master_steps
            assert any(role == "master" for role, _, _ in master_trainer.applied_sync_events)
        else:
            # Local mode: extract_engine_sync_state returned None, zero sync events applied
            assert master_trainer.shared_stat_count == master_steps
            assert master_trainer.applied_sync_events == []
    finally:
        master_exec.shutdown()


# ---------------------------------------------------------------------------
# 4. ReplicatedTrainer Hook & Distributed Checkpoint Local Split
# ---------------------------------------------------------------------------


def test_replicated_worker_dispatches_to_engine_and_distributed_split(monkeypatch):
    from hypergan import replicated_worker
    from hypergan.distributed_checkpoints import _combine_trainer_state, _shared_digest, _split_trainer_state

    calls = []

    class _SpyEngine(DummyStatefulEngine):
        name = "spy_replicated"

        def create_replicated_trainer(self, config, *, world_size, accumulation_steps, execution):
            calls.append((config["engine"]["name"], world_size, accumulation_steps, dict(execution)))
            return SimpleNamespace(
                strategy_info=dict(execution),
                config=config,
                graph=None,
            )

    register_engine(_SpyEngine())
    try:
        raw = _small_raw_config(engine={"name": "spy_replicated", "args": {"tag": "rep"}})
        execution = {"world_size": 2, "accumulation_steps": 1, "nodes": 1, "node_rank": 0}
        state = replicated_worker.create_worker(
            rank=0,
            world_size=2,
            config=raw,
            execution=execution,
            context={"run_id": "r1"},
        )
        assert len(calls) == 1
        assert calls[0][0] == "spy_replicated"
        assert calls[0][1] == 2
        assert calls[0][2] == 1
        assert state["rank"] == 0
    finally:
        unregister_engine("spy_replicated")

    # Distributed checkpoint split keeps rank-local engine_state out of _shared_digest
    base_state = {
        "graph": {"w": torch.ones(2)},
        "prior": {"z": torch.zeros(4, 2)},
        "ema_graph": {"w": torch.ones(2)},
        "ema_prior": {"z": torch.zeros(4, 2)},
        "optimizers": [],
        "base_lrs": [],
        "step": 3,
        "buffers": {"graph": {}, "prior": {}, "ema_graph": {}, "ema_prior": {}},
        "trainable": {"graph": {}, "prior": {}, "ema_graph": {}, "ema_prior": {}},
        "modes": {"graph": {}, "prior": {}, "ema_graph": {}, "ema_prior": {}},
        "streams": {},
        "rng": {},
        "data": None,
        "last_batch": None,
    }
    rank0_state = dict(base_state, engine_state={"mem": torch.tensor([1.0, 2.0])})
    rank1_state = dict(base_state, engine_state={"mem": torch.tensor([9.0, 8.0])})

    assert _shared_digest(rank0_state) == _shared_digest(rank1_state)

    shared0, local0 = _split_trainer_state(rank0_state)
    shared1, local1 = _split_trainer_state(rank1_state)
    assert "engine_state" not in shared0
    assert "engine_state" in local0 and "engine_state" in local1
    assert not torch.equal(local0["engine_state"]["mem"], local1["engine_state"]["mem"])

    recombined1 = _combine_trainer_state(shared0, local1)
    assert torch.equal(recombined1["engine_state"]["mem"], torch.tensor([9.0, 8.0]))


def test_extends_inheritance_merges_engine_args_and_full_train_resume(tmp_path):
    """TOML extends merges [engine.args] and full hypergan.training.train/resume round-trips stateful engines."""
    from hypergan.training import resume as run_resume, train as run_train

    register_engine(DummyStatefulEngine())
    try:
        parent = tmp_path / "parent.toml"
        parent.write_text(
            _minimal_model_toml(
                defaults="particlegan:unified_v20",
                engine_block='[engine]\nname = "dummy_stateful"\nargs = { tag = "parent", scale = 2.0, sync_mode = "merge" }\n',
                steps=4,
            ),
            encoding="utf-8",
        )
        child = tmp_path / "child.toml"
        child.write_text(
            'extends = "parent.toml"\nname = "test/child-engine"\n\n[engine.args]\ntag = "child"\n',
            encoding="utf-8",
        )
        cfg = load_config(child)
        assert cfg["engine"]["name"] == "dummy_stateful"
        assert cfg["engine"]["args"]["tag"] == "child"
        assert cfg["engine"]["args"]["scale"] == 2.0
        assert cfg["recipe"]["name"] == "unified_v20"

        # Full run_controller train -> checkpoint -> resume round-trip
        run_dir = tmp_path / "controller_run"
        r1 = run_train(
            child,
            run_dir,
            steps=4,
            stop_after_steps=2,
            checkpoint_every=2,
            preview_every=0,
        )
        assert r1["steps"] == 2
        r2 = run_resume(
            run_dir,
            checkpoint_every=2,
            preview_every=0,
        )
        assert r2["steps"] == 4
        import hypergan as hg

        series = hg.metrics(run_dir, names=["online/dummy_err"])
        assert len(series.get("online/dummy_err", [])) == 4
    finally:
        unregister_engine("dummy_stateful")


def test_lift_and_prepare_resume_preserve_engine_without_config(tmp_path):
    """Regression test: lift() preserves [engine] so prepare_resume/resume without --config succeeds."""
    import shutil
    import hypergan as hg
    from hypergan.api import _load_stored_run_model, dumps as api_dumps, lift as api_lift, prepare_resume as api_prepare_resume

    register_engine(DummyStatefulEngine())
    try:
        # 1. Direct lift() round-trip for both name-based and factory-based engines
        for engine_spec in (
            {"name": "dummy_stateful", "args": {"tag": "lifted", "sync_mode": "merge", "scale": 1.25}},
            {"factory": DUMMY_FACTORY, "args": {"tag": "lifted_fac", "sync_mode": "master", "scale": 0.75}},
        ):
            cfg = resolve_config(_small_raw_config(engine=engine_spec, steps=4))
            lifted = api_lift(config_values(cfg))
            assert lifted.spec.get("engine") == cfg["engine"]
            re_resolved = resolve_config(lower(lifted.spec))
            assert re_resolved["engine"] == cfg["engine"]
            assert fingerprint(re_resolved) == fingerprint(cfg)

            # TOML dumps -> reload preserves [engine]
            dumped_path = tmp_path / f"dumped_{engine_spec['args']['tag']}.toml"
            dumped_path.write_text(api_dumps(lifted), encoding="utf-8")
            reloaded = load_config(dumped_path)
            assert reloaded["engine"] == cfg["engine"]
            assert fingerprint(reloaded) == fingerprint(cfg)

        # 2. End-to-end prepare_resume(run_dir, steps=...) without --config when config-source
        #    disagrees with manifest.json (CLI --steps override) AND when config-source is absent.
        model_path = tmp_path / "engine_resume.toml"
        model_path.write_text(
            _minimal_model_toml(
                defaults="particlegan:unified_v20",
                engine_block='[engine]\nname = "dummy_stateful"\nargs = { tag = "resume_no_cfg", sync_mode = "merge" }\n',
                steps=2,
            ),
            encoding="utf-8",
        )
        run_dir = tmp_path / "resume_no_cfg_run"
        # Initial train overrides steps=3 so manifest.json differs from model_path (steps=2)
        hg.train(
            model_path,
            run_dir=run_dir,
            steps=3,
            stop_after_steps=2,
            checkpoint_every=2,
            preview_every=0,
        )

        # Case A: config-source disagrees with manifest.json -> falls back to _model_from_manifest -> lift()
        stored_a = _load_stored_run_model(run_dir)
        assert stored_a.spec.get("engine") is not None
        assert stored_a.spec["engine"]["name"] == "dummy_stateful"
        assert stored_a.spec["engine"]["args"]["tag"] == "resume_no_cfg"
        prep_a = api_prepare_resume(run_dir, steps=5, checkpoint_every=2, preview_every=0)
        assert prep_a.config["engine"]["name"] == "dummy_stateful"
        assert prep_a.config["training"]["steps"] == 5

        # Case B: config-source absent (e.g. --federated local dict launch)
        cs_dir = run_dir / "config-source"
        if cs_dir.exists():
            shutil.rmtree(cs_dir)
        stored_b = _load_stored_run_model(run_dir)
        assert stored_b.spec.get("engine") is not None
        assert stored_b.spec["engine"]["name"] == "dummy_stateful"
        prep_b = api_prepare_resume(run_dir, steps=5, checkpoint_every=2, preview_every=0)
        assert prep_b.config["engine"]["name"] == "dummy_stateful"
        assert prep_b.config["training"]["steps"] == 5

        # Actual execution resume without --config completes to step 5
        resumed = hg.resume(run_dir, steps=5, checkpoint_every=2, preview_every=0)
        assert resumed.manifest["steps"] == 5
        assert resumed.manifest["config"]["engine"]["name"] == "dummy_stateful"
    finally:
        unregister_engine("dummy_stateful")


