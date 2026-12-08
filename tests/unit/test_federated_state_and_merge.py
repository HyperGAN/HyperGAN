"""Unit tests for frozen-aware federated state codec and pluggable merge rules."""
from __future__ import annotations

import copy
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hndl.operators.pretrained import Pretrained
from particlegan import MoGParticlePrior, ParticlePrior

from hypergan import recipes as hg_recipes
from hypergan.config import resolve_config
from hypergan.federated.merge import (
    DelayedNesterovMergeRule,
    DeltaSGDMergeRule,
    FederatedMergeRule,
    MergeOutcome,
    QuorumDiLoCoMergeRule,
    WeightAverageMergeRule,
    WorkerSubmission,
    create_federated_merge_rule,
    get_federated_merge_rule,
    register_federated_merge_rule,
    staleness_weight,
    validate_payload_finite,
)
from hypergan.federated.state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    apply_trainable_state,
    compute_delta,
    compute_frozen_digest,
    compute_touched_prior_rows,
    extract_trainable_state,
    merge_nested_state,
)
from hypergan.training import ReferenceTrainer


# ==============================================================================
# Fixtures & Helpers
# ==============================================================================


class _ImageGenerator(nn.Module):
    """Tiny trainable conv generator emitting 3x8x8 images."""

    def __init__(self, z_dim: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(z_dim, 4 * 8 * 8)
        self.conv = nn.Conv2d(4, 3, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).view(x.shape[0], 4, 8, 8)
        return self.conv(torch.relu(h))


class _FrozenTrunkDiscriminator(nn.Module):
    """Discriminator with a frozen Conv2d+BatchNorm2d trunk, a frozen Pretrained block, and a trainable head."""

    def __init__(self) -> None:
        super().__init__()
        self.frozen_trunk = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, padding=1),
            nn.BatchNorm2d(6),
        )
        # Freeze entire conv+BN trunk (parameters + eval mode BN buffers).
        for p in self.frozen_trunk.parameters():
            p.requires_grad_(False)
        self.frozen_trunk.eval()

        # Also embed a real HNDL Pretrained node with frozen weights and buffers.
        pt = Pretrained.__new__(Pretrained)
        nn.Module.__init__(pt)
        pt.model = nn.Sequential(nn.Conv2d(6, 6, kernel_size=1), nn.BatchNorm2d(6))
        pt.register_buffer("const_pos_embed", torch.linspace(-1.0, 1.0, 6).view(1, 6, 1, 1))
        for p in pt.parameters():
            p.requires_grad_(False)
        pt.eval()
        self.pretrained_block = pt

        # Trainable projection head with its own mutable BatchNorm buffer.
        self.head_bn = nn.BatchNorm2d(6)
        self.head = nn.Linear(6, 1)

    def train(self, mode: bool = True) -> "_FrozenTrunkDiscriminator":
        super().train(mode)
        self.frozen_trunk.eval()
        self.pretrained_block.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.frozen_trunk(x)
        h = self.pretrained_block.model(h) + self.pretrained_block.const_pos_embed
        h = torch.relu(self.head_bn(h))
        pooled = h.mean(dim=(-2, -1))
        return self.head(pooled)


class _TinyImageData:
    def __init__(self, channels: int = 3, side: int = 8) -> None:
        self.channels = channels
        self.side = side

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        real = torch.randn(batch_size, self.channels, self.side, self.side, generator=generator)
        return {"real": real}


def _has_unified_v18() -> bool:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return True
    except Exception:
        return False


_requires_unified_v18 = pytest.mark.skipif(
    not _has_unified_v18(),
    reason="particlegan:unified_v18 preset is not available in installed particlegan",
)

_DEFAULT_PARTICLEGAN_PRESET = (
    "particlegan:unified_v18" if _has_unified_v18() else "particlegan:unified_v17"
)


def _make_2d_config(
    defaults: str | None = _DEFAULT_PARTICLEGAN_PRESET,
    *,
    num_particles: int = 64,
    z_dim: int = 4,
    batch_size: int = 8,
    seed: int = 7,
    steps: int = 20,
    prior_kind: str = "particles",
) -> dict:
    prior_args: dict = {"num_particles": num_particles, "z_dim": z_dim}
    if prior_kind == "mog":
        prior_args["sigma"] = 0.05
    raw: dict = {
        "schema_version": 1,
        "training": {"steps": steps, "batch_size": batch_size, "device": "cpu", "seed": seed},
        "prior": {"kind": prior_kind, "args": prior_args},
        "components": {
            "generator": {
                "factory": "mlp",
                "inputs": {"x": "latent"},
                "args": {"input_dim": z_dim, "output_dim": 2, "hidden": [16]},
            },
            "discriminator": {
                "factory": "mlp",
                "inputs": {"x": "candidate"},
                "args": {"input_dim": 2, "output_dim": 1, "hidden": [16]},
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 4}},
    }
    if defaults is not None:
        raw["defaults"] = defaults
    return resolve_config(raw)


def _make_frozen_trunk_trainer(monkeypatch: pytest.MonkeyPatch, defaults: str, seed: int = 11) -> ReferenceTrainer:
    mod = types.ModuleType("_test_fed_frozen_components")
    mod.ImageGenerator = _ImageGenerator
    mod.FrozenTrunkDiscriminator = _FrozenTrunkDiscriminator
    mod.TinyImageData = _TinyImageData
    monkeypatch.setitem(sys.modules, "_test_fed_frozen_components", mod)
    raw = {
        "schema_version": 1,
        "defaults": defaults,
        "training": {"steps": 20, "batch_size": 4, "device": "cpu", "seed": seed},
        "prior": {"kind": "particles", "args": {"num_particles": 64, "z_dim": 4}},
        "components": {
            "generator": {
                "factory": "_test_fed_frozen_components:ImageGenerator",
                "inputs": {"x": "latent"},
                "args": {"z_dim": 4},
            },
            "discriminator": {
                "factory": "_test_fed_frozen_components:FrozenTrunkDiscriminator",
                "inputs": {"x": "candidate"},
                "args": {},
            },
        },
        "data": {"factory": "_test_fed_frozen_components:TinyImageData", "args": {"channels": 3, "side": 8}},
    }
    return ReferenceTrainer(resolve_config(raw))


def _collect_all_tensor_keys_and_bytes(obj: object) -> tuple[list[str], int]:
    """Walk nested dicts/lists/tuples and return (paths, total_bytes) of all tensors."""
    paths: list[str] = []
    total_bytes = 0

    def _walk(val: object, prefix: str) -> None:
        nonlocal total_bytes
        if isinstance(val, torch.Tensor):
            paths.append(prefix)
            total_bytes += int(val.numel()) * int(val.element_size())
        elif isinstance(val, dict):
            for k, v in val.items():
                _walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(val, (list, tuple)):
            for i, v in enumerate(val):
                _walk(v, f"{prefix}[{i}]")

    _walk(obj, "")
    return paths, total_bytes


def _clone_dict_tensors(d: dict) -> dict:
    return copy.deepcopy(d)


# ==============================================================================
# 1. Zero Frozen Weights & Frozen Digest Tests
# ==============================================================================


@pytest.mark.parametrize(
    "defaults",
    [
        pytest.param("particlegan:unified_v18", marks=_requires_unified_v18),
        "particlegan",
        "particlegan:ka2",
    ],
)
def test_zero_frozen_weights_on_wire_and_digest_sensitivity(
    monkeypatch: pytest.MonkeyPatch,
    defaults: str,
) -> None:
    trainer = _make_frozen_trunk_trainer(monkeypatch, defaults=defaults, seed=13)
    spec = FederatedStateSpec.from_trainer(trainer)

    assert len(spec.frozen_param_keys) > 0
    assert len(spec.frozen_buffer_keys) > 0
    assert len(spec.trainable_param_keys) > 0
    assert len(spec.mutable_buffer_keys) > 0
    assert "prior.z" in spec.prior_particle_keys
    assert spec.prior_num_particles == 64

    frozen_param_canons = set(spec.canonical_frozen_param_keys)
    frozen_buf_canons = set(spec.canonical_frozen_buffer_keys)
    assert any("frozen_trunk" in k for k in frozen_param_canons)
    assert any("pretrained_block" in k for k in frozen_param_canons)
    assert any("frozen_trunk.1.running_mean" in k for k in frozen_buf_canons)
    assert any("pretrained_block.const_pos_embed" in k for k in frozen_buf_canons)
    assert any("head_bn.running_mean" in k for k in spec.canonical_mutable_buffer_keys)

    # Run 2 training steps so optimizer state, EMA critic, and head_bn buffers are active.
    trainer.update()
    base_state = extract_trainable_state(trainer, spec, include_optimizer=True, include_ema=True)
    trainer.update()
    cur_state = extract_trainable_state(trainer, spec, include_optimizer=True, include_ema=True)
    delta = compute_delta(cur_state, base_state, spec, wire_dtype="float32")

    # Verify ZERO frozen params or buffers in TrainableState and TrainableDelta.
    assert frozen_param_canons.isdisjoint(cur_state.params.keys())
    assert frozen_buf_canons.isdisjoint(cur_state.buffers.keys())
    assert cur_state.ema_params is not None
    assert frozen_param_canons.isdisjoint(cur_state.ema_params.keys())
    assert frozen_param_canons.isdisjoint(delta.delta_params.keys())
    assert frozen_param_canons.isdisjoint(delta.sparse_delta_params.keys())
    assert frozen_buf_canons.isdisjoint(delta.buffers.keys())
    assert cur_state.stats["excluded_frozen_bytes"] > 0
    assert delta.stats["excluded_frozen_bytes"] > 0
    assert cur_state.stats["frozen_param_count"] > 0

    # Verify frozen backbone keys are ALSO stripped from KA2 critic EMA inside optimizer.state_dict()['regularizer']['ema'].
    assert cur_state.optimizers is not None
    for opt_sd in cur_state.optimizers:
        reg = opt_sd.get("regularizer")
        if isinstance(reg, dict) and isinstance(reg.get("ema"), dict):
            ema_keys = set(reg["ema"].keys())
            assert not any("frozen_trunk" in k or "pretrained_block" in k for k in ema_keys)
            assert any("head" in k for k in ema_keys)

    # Verify apply_trainable_state restores cleanly (including re-attaching frozen EMA critic keys)
    # and trainer.update() continues without error.
    disc = trainer.graph.models["discriminator"]
    frozen_conv_before = disc.frozen_trunk[0].weight.detach().clone()
    frozen_bn_mean_before = disc.frozen_trunk[1].running_mean.detach().clone()
    apply_trainable_state(trainer, spec, cur_state, sync_step=99, sync_optimizer_mode="merge", apply_ema=True)
    assert trainer.step == 99
    assert torch.equal(disc.frozen_trunk[0].weight, frozen_conv_before)
    assert torch.equal(disc.frozen_trunk[1].running_mean, frozen_bn_mean_before)
    trainer.update()

    # Verify compute_frozen_digest is deterministic and detects a 1-element perturbation in frozen weights or buffers.
    digest_0 = compute_frozen_digest(trainer, spec)
    assert len(digest_0) == 64
    assert digest_0 == compute_frozen_digest(trainer, spec)

    with torch.no_grad():
        disc.frozen_trunk[0].weight.view(-1)[0] += 1e-4
    digest_1 = compute_frozen_digest(trainer, spec)
    assert digest_1 != digest_0

    with torch.no_grad():
        disc.frozen_trunk[0].weight.copy_(frozen_conv_before)
    assert compute_frozen_digest(trainer, spec) == digest_0

    with torch.no_grad():
        disc.pretrained_block.const_pos_embed.view(-1)[0] += 1e-4
    digest_2 = compute_frozen_digest(trainer, spec)
    assert digest_2 != digest_0


def test_frozen_particle_prior_excluded_from_wire_and_hashed() -> None:
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=64, z_dim=4)
    trainer = ReferenceTrainer(cfg)
    # Replace prior with a frozen ParticlePrior(learnable=False) where z is a buffer.
    trainer.prior = ParticlePrior(num_particles=64, z_dim=4, learnable=False)
    spec = FederatedStateSpec.from_trainer(trainer)

    assert spec.prior_particle_keys == set()
    assert spec.prior_num_particles is None
    assert ("prior", "z") in spec.frozen_buffer_keys
    assert ("prior", "z") not in spec.mutable_buffer_keys

    state = extract_trainable_state(trainer, spec, include_optimizer=False)
    assert "prior.z" not in state.params
    assert "prior.z" not in state.buffers
    assert state.stats["excluded_frozen_bytes"] >= 64 * 4 * 4

    d0 = compute_frozen_digest(trainer, spec)
    with torch.no_grad():
        trainer.prior.z[3, 1] += 0.25
    assert compute_frozen_digest(trainer, spec) != d0


def test_mog_particle_prior_detected() -> None:
    cfg = _make_2d_config("particlegan:ka2", num_particles=64, z_dim=4, prior_kind="mog")
    trainer = ReferenceTrainer(cfg)
    assert isinstance(trainer.prior, MoGParticlePrior)
    spec = FederatedStateSpec.from_trainer(trainer)
    assert "prior.z" in spec.prior_particle_keys
    assert spec.prior_num_particles == 64


# ==============================================================================
# 2. Multi-Preset Round-Trip (unified_v18, unified_v17, ka2) & Memory Format
# ==============================================================================


@pytest.mark.parametrize(
    "defaults",
    [
        pytest.param("particlegan:unified_v18", marks=_requires_unified_v18),
        "particlegan",  # unified_v17
        "particlegan:ka2",
        "particlegan:axiom",
        "particlegan:empf",
    ],
)
def test_presets_extract_delta_merge_apply_roundtrip(defaults: str) -> None:
    cfg = _make_2d_config(defaults=defaults, num_particles=64, z_dim=4, batch_size=8, seed=5)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)

    spec = FederatedStateSpec.from_trainer(master)
    assert "prior.z" in spec.prior_particle_keys
    assert spec.prior_num_particles == 64

    # Advance both trainers so optimizer / regularizer state is populated.
    master.update()
    base = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    apply_trainable_state(worker, spec, base, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)

    # Diverge worker for 2 steps.
    worker.update()
    worker.update()
    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    delta = compute_delta(worker_state, base, spec, wire_dtype="float32")

    # Wire-dict round-trip check.
    delta_rt = TrainableDelta.from_wire_dict(delta.to_wire_dict())
    state_rt = TrainableState.from_wire_dict(worker_state.to_wire_dict())
    assert set(delta_rt.delta_params.keys()) == set(delta.delta_params.keys())
    assert set(delta_rt.sparse_delta_params.keys()) == set(delta.sparse_delta_params.keys())
    assert set(state_rt.params.keys()) == set(worker_state.params.keys())

    # Merge into master using DelayedNesterovMergeRule and apply back to master.
    rule = create_federated_merge_rule("delayed_nesterov", outer_lr=0.5, outer_momentum=0.9, ema_mode="merge")
    sub = WorkerSubmission(
        worker_id=1, base_version=0, local_steps=2, payload_kind="delta", payload=delta_rt
    )
    outcome = rule.merge(base, sub, spec, master_version=0)
    assert outcome.accepted
    assert outcome.new_state is not None
    assert outcome.delta_norm > 0.0

    apply_trainable_state(master, spec, outcome.new_state, sync_step=3, sync_optimizer_mode="merge", apply_ema=True)
    assert master.step == 3
    # Verify master can execute further training steps cleanly with restored optimizer & prior_regularizer state.
    master.update()


def test_apply_preserves_requires_grad_and_channels_last() -> None:
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=32, z_dim=4)
    trainer = ReferenceTrainer(cfg)
    # Attach a 4D Conv2d in channels_last memory format onto generator.
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1).to(memory_format=torch.channels_last)
    assert conv.weight.is_contiguous(memory_format=torch.channels_last)
    trainer.graph.models["generator"].extra_conv = conv

    spec = FederatedStateSpec.from_trainer(trainer)
    state = extract_trainable_state(trainer, spec, include_optimizer=False)
    conv_key = "graph.models.generator.extra_conv.weight"
    state.params[conv_key] = state.params[conv_key] + 0.5

    apply_trainable_state(trainer, spec, state, sync_optimizer_mode="local")
    assert conv.weight.requires_grad is True
    assert conv.weight.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(conv.weight.contiguous(), state.params[conv_key])


# ==============================================================================
# 3. CRITICAL PRIOR PARTICIPATION RULE (ALL 4 MERGE RULES)
# ==============================================================================


def _build_prior_participation_fixture():
    """Create a 64-particle prior fixture where:
    - Master updated rows [0, 2, 3, ..., 63] (all rows outside [1, 5, 17]) since base,
      AND has non-zero per-row optimizer moments & prior_regularizer rows across ALL 64 rows.
    - Worker updated ONLY rows [1, 5, 17] from base, leaving all other rows at stale base values.
    """
    cfg = _make_2d_config("particlegan:ka2", num_particles=64, z_dim=4, batch_size=8, seed=101)
    trainer = ReferenceTrainer(cfg)
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    base = extract_trainable_state(trainer, spec, include_optimizer=True, include_ema=True)

    # Inject realistic populated UnifiedV18-style per-row prior_regularizer state into base/master/worker.
    n_rows, z_dim = 64, 4
    gen = torch.Generator().manual_seed(4242)
    base_pr = {
        "schema": 3,
        "quantizer_initialized": False,
        "proto_c": None,
        "proto_var": None,
        "proto_cov": None,
        "push_cov": None,
        "proto_w": None,
        "proto_hits": None,
        "v_push": None,
        "psi": None,
        "w_fake_ema": None,
        "phase": 0.25,
        "iso_initialized": True,
        "iso_ema": 1.0,
        "res_ema": 0.9,
        "iso_err_ema": 0.1,
        "rows_initialized": True,
        "row_m": torch.randn((n_rows, z_dim), generator=gen),
        "row_v": torch.rand((n_rows, 1), generator=gen) + 0.1,
        "row_n": torch.rand((n_rows, 1), generator=gen) + 1.0,
        "ledger_initialized": True,
        "row_pos": torch.randn((n_rows, 2), generator=gen),
        "row_tgt_pos": torch.randn((n_rows, 2), generator=gen),
        "row_valid": torch.ones((n_rows, 2), dtype=torch.bool),
    }
    base.prior_regularizer = copy.deepcopy(base_pr)

    touched_rows = [1, 5, 17]
    untouched_rows = [i for i in range(n_rows) if i not in touched_rows]
    touched_t = torch.tensor(touched_rows, dtype=torch.int64)
    untouched_t = torch.tensor(untouched_rows, dtype=torch.int64)

    # Master diverges from base on untouched rows [0, 2, 3, ...] (and generator/critic weights).
    master = base.clone()
    master.params["prior.z"][untouched_t] += 3.5
    for k in master.params:
        if k != "prior.z":
            master.params[k] += 0.2
    # Populate distinct master per-row optimizer tensors (exp_avg, exp_avg_sq, latent.history) & prior_regularizer.
    prior_pid = next(iter(spec.optimizer_prior_param_ids[0]))
    master_opt_prior = master.optimizers[0]["state"][prior_pid]
    master_opt_prior["exp_avg"] = torch.randn((n_rows, z_dim), generator=gen) + 2.0
    master_opt_prior["exp_avg_sq"] = torch.rand((n_rows, z_dim), generator=gen) + 1.0
    master_opt_prior["m_prior"] = torch.randn((n_rows, z_dim), generator=gen) - 1.5
    master.optimizers[0]["regularizer"]["latent"]["history"] = torch.randn((n_rows, z_dim), generator=gen) + 5.0
    master.prior_regularizer["row_m"][untouched_t] += 4.0
    master.prior_regularizer["row_v"][untouched_t] += 2.0
    master.prior_regularizer["row_n"][untouched_t] += 10.0
    master.prior_regularizer["row_pos"][untouched_t] += 1.25
    master.prior_regularizer["row_valid"][0, 0] = False

    # Worker starts from base and updates ONLY rows [1, 5, 17] (leaving untouched rows at stale base values!).
    worker = base.clone()
    worker.params["prior.z"][touched_t] += 1.75
    for k in worker.params:
        if k != "prior.z":
            worker.params[k] -= 0.15
    worker_opt_prior = worker.optimizers[0]["state"][prior_pid]
    worker_opt_prior["exp_avg"] = torch.full((n_rows, z_dim), -7.0)
    worker_opt_prior["exp_avg_sq"] = torch.full((n_rows, z_dim), 9.0)
    worker_opt_prior["m_prior"] = torch.full((n_rows, z_dim), 8.0)
    worker.optimizers[0]["regularizer"]["latent"]["history"] = torch.full((n_rows, z_dim), -4.0)
    worker.prior_regularizer["row_m"] = torch.full((n_rows, z_dim), -3.0)
    worker.prior_regularizer["row_v"] = torch.full((n_rows, 1), 6.0)
    worker.prior_regularizer["row_n"] = torch.full((n_rows, 1), 25.0)
    worker.prior_regularizer["row_pos"] = torch.full((n_rows, 2), -2.5)
    worker.prior_regularizer["row_valid"] = torch.zeros((n_rows, 2), dtype=torch.bool)

    return spec, base, master, worker, touched_t, untouched_t, prior_pid


@pytest.mark.parametrize("rule_name", ["delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"])
def test_prior_participation_rule_bit_exact_untouched_rows_all_four_rules(rule_name: str) -> None:
    spec, base, master, worker, touched_t, untouched_t, prior_pid = _build_prior_participation_fixture()

    rule = create_federated_merge_rule(
        rule_name,
        outer_lr=0.5,
        outer_momentum=0.9,
        mix_alpha=0.4,
        staleness_decay="constant",
        quorum=1,
        sync_optimizer_state="merge",
        ema_mode="merge",
    )

    # Pre-seed non-zero outer velocity on ALL rows (including untouched rows!) for momentum rules
    # to prove untouched velocity rows experience ZERO decay and ZERO drift.
    vel_before = None
    if hasattr(rule, "velocity"):
        rule.velocity["prior.z"] = torch.linspace(-2.0, 2.0, 64 * 4).reshape(64, 4).clone()
        vel_before = rule.velocity["prior.z"].clone()

    if rule.payload_kind == "delta":
        payload = compute_delta(worker, base, spec, wire_dtype="float32")
        # 3 / 64 < 50% => MUST use sparse representation!
        assert "prior.z" in payload.sparse_delta_params
        assert "prior.z" not in payload.delta_params
        assert torch.equal(payload.prior_touched_rows["prior.z"], touched_t)
    else:
        payload = worker.clone()
        payload.prior_touched_rows = compute_touched_prior_rows(worker.params, base.params, spec)
        assert torch.equal(payload.prior_touched_rows["prior.z"], touched_t)

    sub = WorkerSubmission(
        worker_id=7,
        base_version=0,
        local_steps=10,
        payload_kind=rule.payload_kind,
        payload=payload,
    )
    outcome = rule.merge(master, sub, spec, master_version=2)
    assert outcome.accepted
    assert outcome.new_state is not None
    new_state = outcome.new_state

    # 1. Particle weights: untouched rows MUST be BIT-FOR-BIT identical; touched rows MUST update!
    assert torch.equal(new_state.params["prior.z"][untouched_t], master.params["prior.z"][untouched_t])
    assert not torch.allclose(new_state.params["prior.z"][touched_t], master.params["prior.z"][touched_t])

    # 2. Outer velocity (for delayed_nesterov and quorum_diloco): untouched rows BIT-FOR-BIT unchanged!
    if vel_before is not None:
        assert torch.equal(rule.velocity["prior.z"][untouched_t], vel_before[untouched_t])
        assert not torch.allclose(rule.velocity["prior.z"][touched_t], vel_before[touched_t])

    # 3. Per-row optimizer state (exp_avg, exp_avg_sq, m_prior, latent.history): untouched rows BIT-FOR-BIT identical!
    m_opt_p = master.optimizers[0]["state"][prior_pid]
    n_opt_p = new_state.optimizers[0]["state"][prior_pid]
    for tkey in ("exp_avg", "exp_avg_sq", "m_prior"):
        assert torch.equal(n_opt_p[tkey][untouched_t], m_opt_p[tkey][untouched_t])
        assert not torch.allclose(n_opt_p[tkey][touched_t], m_opt_p[tkey][touched_t])

    m_hist = master.optimizers[0]["regularizer"]["latent"]["history"]
    n_hist = new_state.optimizers[0]["regularizer"]["latent"]["history"]
    assert torch.equal(n_hist[untouched_t], m_hist[untouched_t])
    assert not torch.allclose(n_hist[touched_t], m_hist[touched_t])

    # 4. Per-row prior_regularizer state (row_m, row_v, row_n, row_pos): untouched rows BIT-FOR-BIT identical!
    for pr_key in ("row_m", "row_v", "row_n", "row_pos"):
        assert torch.equal(
            new_state.prior_regularizer[pr_key][untouched_t],
            master.prior_regularizer[pr_key][untouched_t],
        )
        assert not torch.allclose(
            new_state.prior_regularizer[pr_key][touched_t],
            master.prior_regularizer[pr_key][touched_t],
        )

    # 5. Master-owned discrete row_valid ledger stays bit-for-bit identical everywhere!
    assert torch.equal(new_state.prior_regularizer["row_valid"], master.prior_regularizer["row_valid"])


def test_quorum_diloco_sparse_union_and_no_cross_worker_dilution() -> None:
    """Verify QuorumDiLoCo masks strictly to union of touched rows and never dilutes rows touched by 1 worker."""
    spec, base, master, worker1, _, _, prior_pid = _build_prior_participation_fixture()
    # Worker 1 touches [1, 5, 17] with +1.75; Worker 2 touches [5, 20] with +3.25.
    worker2 = base.clone()
    w2_touched = torch.tensor([5, 20], dtype=torch.int64)
    worker2.params["prior.z"][w2_touched] += 3.25
    worker2.optimizers[0]["state"][prior_pid]["exp_avg"] = torch.full((64, 4), 11.0)
    worker2.prior_regularizer["row_m"] = torch.full((64, 4), 13.0)

    d1 = compute_delta(worker1, base, spec, wire_dtype="float32")
    d2 = compute_delta(worker2, base, spec, wire_dtype="float32")

    rule = QuorumDiLoCoMergeRule(
        quorum=2,
        outer_lr=0.5,
        outer_momentum=0.0,  # Pure outer SGD for exact analytic check
        staleness_decay="constant",
        sync_optimizer_state="merge",
    )
    rule.velocity["prior.z"] = torch.ones((64, 4)) * 5.0
    vel_before = rule.velocity["prior.z"].clone()

    # First submission queues without mutating Master.
    out1 = rule.merge(
        master,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=10, payload_kind="delta", payload=d1, received_at=1.0),
        spec,
        master_version=0,
    )
    assert out1.accepted and out1.new_state is None and "queued" in out1.reason
    assert rule.pending_count == 1
    assert rule.oldest_pending_at == 1.0

    # Second submission triggers quorum merge.
    out2 = rule.merge(
        master,
        WorkerSubmission(worker_id=2, base_version=0, local_steps=10, payload_kind="delta", payload=d2, received_at=2.0),
        spec,
        master_version=0,
    )
    assert out2.accepted and out2.new_state is not None
    assert out2.merged_workers == (1, 2)
    assert out2.merged_steps == 20
    assert rule.pending_count == 0

    union_rows = {1, 5, 17, 20}
    untouched = torch.tensor([i for i in range(64) if i not in union_rows], dtype=torch.int64)
    ns = out2.new_state

    # Untouched rows: bit-for-bit identical in weights, velocity, optimizer, prior_regularizer!
    assert torch.equal(ns.params["prior.z"][untouched], master.params["prior.z"][untouched])
    assert torch.equal(rule.velocity["prior.z"][untouched], vel_before[untouched])
    assert torch.equal(
        ns.optimizers[0]["state"][prior_pid]["exp_avg"][untouched],
        master.optimizers[0]["state"][prior_pid]["exp_avg"][untouched],
    )
    assert torch.equal(
        ns.prior_regularizer["row_m"][untouched],
        master.prior_regularizer["row_m"][untouched],
    )

    # Row 1 touched ONLY by Worker 1 -> NO dilution from Worker 2: exact delta = +1.75 * 0.5 = +0.875!
    assert torch.allclose(ns.params["prior.z"][1], master.params["prior.z"][1] + 0.5 * 1.75, atol=1e-6)
    # Row 20 touched ONLY by Worker 2 -> NO dilution from Worker 1: exact delta = +3.25 * 0.5 = +1.625!
    assert torch.allclose(ns.params["prior.z"][20], master.params["prior.z"][20] + 0.5 * 3.25, atol=1e-6)
    # Row 5 touched by BOTH with equal weight -> mean delta = (1.75 + 3.25) / 2 = 2.5 -> +1.25!
    assert torch.allclose(ns.params["prior.z"][5], master.params["prior.z"][5] + 0.5 * 2.5, atol=1e-6)


def test_quorum_diloco_explicit_flush() -> None:
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    d = compute_delta(worker, base, spec)
    rule = QuorumDiLoCoMergeRule(quorum=3, outer_lr=0.5, outer_momentum=0.5, staleness_decay="constant")

    assert not rule.flush(master, spec, master_version=0).accepted
    out_q = rule.merge(
        master,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=5, payload_kind="delta", payload=d),
        spec,
        master_version=0,
    )
    assert out_q.accepted and out_q.new_state is None
    out_f = rule.flush(master, spec, master_version=0)
    assert out_f.accepted and out_f.new_state is not None
    assert out_f.merged_workers == (1,)
    assert rule.pending_count == 0


# ==============================================================================
# 4. Sparse vs Dense Threshold, Unchanged Buffers, Wire Dtypes (bf16 / fp16)
# ==============================================================================


@pytest.mark.parametrize("wire_dtype,torch_dt", [("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)])
def test_wire_dtypes_and_sparse_vs_dense_and_unchanged_buffers(wire_dtype: str, torch_dt: torch.dtype) -> None:
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=64, z_dim=4)
    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)

    base = extract_trainable_state(trainer, spec, include_optimizer=False)
    cur_sparse = base.clone()
    cur_sparse.params["prior.z"][:10] += 0.25  # 10 / 64 < 50% -> sparse
    for k in cur_sparse.params:
        if k != "prior.z":
            cur_sparse.params[k] += 0.1
    # Buffers unchanged -> delta.buffers must skip all constant buffers!
    delta_sparse = compute_delta(cur_sparse, base, spec, wire_dtype=wire_dtype)
    assert delta_sparse.wire_dtype == wire_dtype
    assert "prior.z" in delta_sparse.sparse_delta_params
    assert "prior.z" not in delta_sparse.delta_params
    sp_idx, sp_rows = delta_sparse.sparse_delta_params["prior.z"]
    assert sp_idx.dtype == torch.int64 and sp_idx.numel() == 10
    assert sp_rows.dtype == torch_dt
    assert all(t.dtype == torch_dt for t in delta_sparse.delta_params.values())
    assert delta_sparse.buffers == {}
    assert delta_sparse.stats["changed_buffer_count"] == 0

    # When >= 50% rows touched (32 / 64), switch to dense delta_params while still recording prior_touched_rows.
    cur_dense = base.clone()
    cur_dense.params["prior.z"][:32] += 0.25
    # Mutate one mutable buffer to confirm only changed buffers are sent.
    buf_key = next(iter(cur_dense.buffers))
    cur_dense.buffers[buf_key] = cur_dense.buffers[buf_key] + 1
    delta_dense = compute_delta(cur_dense, base, spec, wire_dtype=wire_dtype)
    assert "prior.z" in delta_dense.delta_params
    assert "prior.z" not in delta_dense.sparse_delta_params
    assert delta_dense.delta_params["prior.z"].dtype == torch_dt
    assert delta_dense.prior_touched_rows["prior.z"].numel() == 32
    assert set(delta_dense.buffers.keys()) == {buf_key}

    # Verify bf16/fp16 bytes are strictly smaller than fp32 bytes.
    if wire_dtype != "float32":
        delta_fp32 = compute_delta(cur_dense, base, spec, wire_dtype="float32")
        assert delta_dense.stats["trainable_bytes"] < delta_fp32.stats["trainable_bytes"]

    # Verify merge works cleanly with reduced-precision wire delta and preserves untouched rows.
    rule = DeltaSGDMergeRule(outer_lr=0.5, staleness_decay="constant")
    out = rule.merge(
        base,
        WorkerSubmission(worker_id=0, base_version=0, local_steps=5, payload_kind="delta", payload=delta_sparse),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    assert torch.equal(out.new_state.params["prior.z"][10:], base.params["prior.z"][10:])
    assert torch.allclose(out.new_state.params["prior.z"][:10], base.params["prior.z"][:10] + 0.125, atol=1e-2)


# ==============================================================================
# 5. sync_optimizer_state Modes ("merge", "master", "local")
# ==============================================================================


@pytest.mark.parametrize("opt_mode", ["merge", "master", "local"])
def test_sync_optimizer_state_modes(opt_mode: str) -> None:
    cfg = _make_2d_config("particlegan:ka2", num_particles=32, z_dim=4)
    master_tr = ReferenceTrainer(cfg)
    worker_tr = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master_tr)

    master_tr.update()
    worker_tr.update()
    master_state = extract_trainable_state(master_tr, spec, include_optimizer=True)
    worker_state = extract_trainable_state(worker_tr, spec, include_optimizer=True)

    # Make worker optimizer state clearly distinct from master.
    worker_state.optimizers[0]["state"][0]["exp_avg"] = master_state.optimizers[0]["state"][0]["exp_avg"] + 10.0
    worker_state.params["graph.models.generator.network.nodes.n_n0.weight"] += 0.5
    delta = compute_delta(worker_state, master_state, spec)

    rule = DeltaSGDMergeRule(outer_lr=0.5, staleness_decay="constant", sync_optimizer_state=opt_mode)
    out = rule.merge(
        master_state,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=5, payload_kind="delta", payload=delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    m_exp = master_state.optimizers[0]["state"][0]["exp_avg"]
    n_exp = out.new_state.optimizers[0]["state"][0]["exp_avg"]

    if opt_mode == "merge":
        # Blended (0.5 * m + 0.5 * (m + 10) = m + 5)
        assert torch.allclose(n_exp, m_exp + 5.0, atol=1e-5)
    else:
        # "master" and "local" leave Master's optimizer state unmodified!
        assert torch.equal(n_exp, m_exp)

    # Verify apply_trainable_state behavior on worker for sync_optimizer_mode="local" vs "master"/"merge".
    worker_local_before = worker_tr.opt_g.state[list(worker_tr.opt_g.param_groups[0]["params"])[0]]["exp_avg"].clone()
    target_state = master_state.clone()
    target_state.optimizers[0]["state"][0]["exp_avg"] = worker_local_before + 42.0
    apply_trainable_state(worker_tr, spec, target_state, sync_optimizer_mode=opt_mode)
    worker_after = worker_tr.opt_g.state[list(worker_tr.opt_g.param_groups[0]["params"])[0]]["exp_avg"]
    if opt_mode == "local":
        assert torch.equal(worker_after, worker_local_before)
    else:
        assert torch.allclose(worker_after, worker_local_before + 42.0)


# ==============================================================================
# 6. Finite Guard (NaN / Inf Rejection) & Norm Clipping
# ==============================================================================


@pytest.mark.parametrize("rule_name", ["delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("corrupt_target", ["param", "sparse_prior", "buffer", "optimizer", "prior_regularizer"])
def test_non_finite_submissions_rejected_without_mutating_master(
    rule_name: str,
    bad_value: float,
    corrupt_target: str,
) -> None:
    spec, base, master, worker, _, _, prior_pid = _build_prior_participation_fixture()
    master_snapshot = master.clone()
    rule = create_federated_merge_rule(rule_name, outer_lr=0.5, outer_momentum=0.9, quorum=2)

    if rule.payload_kind == "delta":
        payload = compute_delta(worker, base, spec)
        if corrupt_target == "param":
            k = next(iter(payload.delta_params))
            payload.delta_params[k].view(-1)[0] = bad_value
        elif corrupt_target == "sparse_prior":
            idx, rows = payload.sparse_delta_params["prior.z"]
            rows.view(-1)[0] = bad_value
            payload.sparse_delta_params["prior.z"] = (idx, rows)
        elif corrupt_target == "buffer":
            payload.buffers["graph.dummy_buf"] = torch.tensor([bad_value])
        elif corrupt_target == "optimizer":
            payload.optimizers[0]["state"][prior_pid]["exp_avg"][0, 0] = bad_value
        elif corrupt_target == "prior_regularizer":
            payload.prior_regularizer["row_m"][0, 0] = bad_value
    else:
        payload = worker.clone()
        payload.prior_touched_rows = compute_touched_prior_rows(worker.params, base.params, spec)
        if corrupt_target == "param":
            k = next(k for k in payload.params if k != "prior.z")
            payload.params[k].view(-1)[0] = bad_value
        elif corrupt_target == "sparse_prior":
            payload.params["prior.z"][1, 0] = bad_value
        elif corrupt_target == "buffer":
            payload.buffers["graph.dummy_buf"] = torch.tensor([bad_value])
        elif corrupt_target == "optimizer":
            payload.optimizers[0]["state"][prior_pid]["exp_avg"][0, 0] = bad_value
        elif corrupt_target == "prior_regularizer":
            payload.prior_regularizer["row_m"][0, 0] = bad_value

    ok, _ = validate_payload_finite(payload, spec=spec)
    assert not ok

    sub = WorkerSubmission(
        worker_id=9, base_version=0, local_steps=5, payload_kind=rule.payload_kind, payload=payload
    )
    outcome = rule.merge(master, sub, spec, master_version=1)
    assert not outcome.accepted
    assert outcome.new_state is None
    assert "non_finite" in outcome.reason
    assert rule.merges_rejected == 1
    assert rule.merges_applied == 0

    # Master state and rule internal state (velocity / quorum queue) must be untouched!
    for k in master.params:
        assert torch.equal(master.params[k], master_snapshot.params[k])
    if hasattr(rule, "velocity"):
        assert rule.velocity == {}
    if isinstance(rule, QuorumDiLoCoMergeRule):
        assert rule.pending_count == 0


def test_max_delta_norm_clipping() -> None:
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    delta = compute_delta(worker, base, spec)
    clip_bound = 0.25

    rule = DeltaSGDMergeRule(outer_lr=1.0, staleness_decay="constant", max_delta_norm=clip_bound)
    out = rule.merge(
        master,
        WorkerSubmission(worker_id=0, base_version=0, local_steps=5, payload_kind="delta", payload=delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    assert out.delta_norm == pytest.approx(clip_bound, rel=1e-5, abs=1e-5)

    # Actual global L2 parameter movement must equal clip_bound * outer_lr.
    sq_diff = 0.0
    for k in master.params:
        sq_diff += float((out.new_state.params[k] - master.params[k]).double().pow(2).sum().item())
    assert sq_diff ** 0.5 == pytest.approx(clip_bound, rel=1e-5, abs=1e-5)


# ==============================================================================
# 7. Merge Rule state_dict / load_state_dict Round-Trip, Staleness, Registry
# ==============================================================================


@pytest.mark.parametrize("rule_cls_name", ["delayed_nesterov", "quorum_diloco"])
def test_state_dict_roundtrip_nesterov_and_quorum_diloco(rule_cls_name: str) -> None:
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    d1 = compute_delta(worker, base, spec)

    rule_a = create_federated_merge_rule(
        rule_cls_name,
        outer_lr=0.4,
        outer_momentum=0.85,
        staleness_decay="polynomial",
        staleness_exponent=0.5,
        quorum=1,
    )
    sub1 = WorkerSubmission(worker_id=1, base_version=0, local_steps=10, payload_kind="delta", payload=d1)
    out1 = rule_a.merge(master, sub1, spec, master_version=1)
    assert out1.accepted and out1.new_state is not None

    sd = rule_a.state_dict()
    assert sd["rule"] == rule_cls_name
    assert sd["merges_applied"] == 1
    assert "velocity" in sd and "prior.z" in sd["velocity"]

    # Restore into a freshly instantiated rule and confirm identical next step bit-for-bit!
    rule_b = create_federated_merge_rule(rule_cls_name)
    rule_b.load_state_dict(copy.deepcopy(sd))

    assert rule_b.outer_lr == rule_a.outer_lr
    assert rule_b.outer_momentum == rule_a.outer_momentum
    assert rule_b.merges_applied == 1
    for k, v in rule_a.velocity.items():
        assert torch.equal(rule_b.velocity[k], v)

    sub2 = WorkerSubmission(worker_id=2, base_version=1, local_steps=10, payload_kind="delta", payload=d1)
    out_a = rule_a.merge(out1.new_state, sub2, spec, master_version=2)
    out_b = rule_b.merge(out1.new_state, sub2, spec, master_version=2)
    assert out_a.accepted and out_b.accepted
    for k in out_a.new_state.params:
        assert torch.equal(out_a.new_state.params[k], out_b.new_state.params[k])
    for k in rule_a.velocity:
        assert torch.equal(rule_a.velocity[k], rule_b.velocity[k])


def test_staleness_weight_modes_and_validation() -> None:
    assert staleness_weight(0, "constant") == 1.0
    assert staleness_weight(10, "constant") == 1.0

    assert staleness_weight(0, "polynomial", exponent=0.5) == pytest.approx(1.0)
    assert staleness_weight(3, "polynomial", exponent=0.5) == pytest.approx(0.5)
    assert staleness_weight(8, "polynomial", exponent=0.5) < staleness_weight(3, "polynomial", exponent=0.5)

    assert staleness_weight(0, "hinge", exponent=0.5, hinge=2) == 1.0
    assert staleness_weight(2, "hinge", exponent=0.5, hinge=2) == 1.0
    assert staleness_weight(5, "hinge", exponent=0.5, hinge=2) == pytest.approx(0.5)

    with pytest.raises(ValueError):
        staleness_weight(1, "unknown_mode")


def test_pluggable_merge_rule_registry_and_duck_typed_config() -> None:
    for builtin in ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"):
        cls = get_federated_merge_rule(builtin)
        assert issubclass(cls, FederatedMergeRule)

    # Create from duck-typed config object (no import of hypergan.federated.config required).
    duck_cfg = SimpleNamespace(
        merge_rule="delayed_nesterov",
        outer_lr=0.33,
        outer_momentum=0.75,
        staleness_decay="hinge",
        staleness_hinge=4,
    )
    rule = create_federated_merge_rule(duck_cfg)
    assert isinstance(rule, DelayedNesterovMergeRule)
    assert rule.outer_lr == pytest.approx(0.33)
    assert rule.outer_momentum == pytest.approx(0.75)
    assert rule.staleness_decay == "hinge"
    assert rule.staleness_hinge == 4

    class _CustomTestRule(DeltaSGDMergeRule):
        name = "_test_custom_rule"

    register_federated_merge_rule("_test_custom_rule", _CustomTestRule)
    assert get_federated_merge_rule("_test_custom_rule") is _CustomTestRule
    inst = create_federated_merge_rule("_test_custom_rule", outer_lr=0.2)
    assert isinstance(inst, _CustomTestRule)
    assert inst.outer_lr == pytest.approx(0.2)


# ==============================================================================
# 8. merge_nested_state Detailed Invariants (Sketches, Clamps, Master-Only Keys)
# ==============================================================================


def test_merge_nested_state_sketches_clamps_and_master_owned_fields() -> None:
    master_obj = {
        "schema": 2,
        "family": "unified_v18_equil",
        "step": 50,
        "calls": 50,
        "observed_steps": 50,
        "chord_phase": 0.123,
        "revival_phase": 0.456,
        "revivals": 2,
        "sampled_rows": [None, None],
        "param_groups": [{"lr": 1e-3, "params": [0]}],
        "cond_fiber_bank": {"schema": 1, "strata": ["master_stratum"]},
        "atomic_ledger": {"schema": 2, "row_comp": torch.tensor([0, 1, 2, 3])},
        "row_valid": torch.tensor([[True, False], [True, True]]),
        "thermal_scale": 0.8,
        "_thermal_scale": 0.5,
        "ema_func_gain": 0.9,
        "peak_rms_val": 0.4,
        "prev_flip_sketch": [1.0, 0.0, 0.0],
        "prev_tensor_sketch": torch.tensor([1.0, 0.0, 0.0]),
        "per_particle_buf": torch.arange(16, dtype=torch.float32).reshape(4, 4),
    }
    worker_obj = {
        "schema": 999,
        "family": "other",
        "step": 999,
        "calls": 999,
        "observed_steps": 999,
        "chord_phase": 0.999,
        "revival_phase": 0.888,
        "revivals": 99,
        "sampled_rows": [[1, 2], None],
        "param_groups": [{"lr": 9.0, "params": [0]}],
        "cond_fiber_bank": {"schema": 1, "strata": ["worker_stratum"]},
        "atomic_ledger": {"schema": 2, "row_comp": torch.tensor([9, 9, 9, 9])},
        "row_valid": torch.tensor([[False, False], [False, False]]),
        "thermal_scale": 5.0,  # out of range -> must clamp to <= 1.0
        "_thermal_scale": -2.0,  # out of range -> must clamp to >= 1e-6
        "ema_func_gain": -1.0,  # out of range -> must clamp to >= 1e-6
        "peak_rms_val": -10.0,  # non-negative -> must clamp to >= 0.0
        "prev_flip_sketch": [0.0, 1.0, 0.0],
        "prev_tensor_sketch": torch.tensor([0.0, 1.0, 0.0]),
        "per_particle_buf": torch.full((4, 4), 100.0),
    }

    merged = merge_nested_state(
        master_obj,
        worker_obj,
        alpha=0.5,
        prior_touched_idx=torch.tensor([1, 3], dtype=torch.int64),
        prior_num_particles=4,
    )

    # Master-owned counters, phases, schemas, discrete ledgers stay exact Master values.
    for key in (
        "schema",
        "family",
        "step",
        "calls",
        "observed_steps",
        "chord_phase",
        "revival_phase",
        "revivals",
        "sampled_rows",
        "param_groups",
        "cond_fiber_bank",
    ):
        assert merged[key] == master_obj[key]
    assert torch.equal(merged["atomic_ledger"]["row_comp"], master_obj["atomic_ledger"]["row_comp"])
    assert torch.equal(merged["row_valid"], master_obj["row_valid"])

    # Safe range clamps.
    assert 1e-6 <= merged["thermal_scale"] <= 1.0
    assert 1e-6 <= merged["_thermal_scale"] <= 1.0
    assert 1e-6 <= merged["ema_func_gain"] <= 1.0
    assert merged["peak_rms_val"] >= 0.0

    # Unit-vector re-normalization for both list and Tensor sketches.
    list_sk = torch.tensor(merged["prev_flip_sketch"], dtype=torch.float64)
    assert float(list_sk.norm().item()) == pytest.approx(1.0, abs=1e-6)
    assert float(merged["prev_tensor_sketch"].norm().item()) == pytest.approx(1.0, abs=1e-6)

    # Particle-shaped tensor: rows [0, 2] bit-for-bit identical, rows [1, 3] blended.
    assert torch.equal(merged["per_particle_buf"][0], master_obj["per_particle_buf"][0])
    assert torch.equal(merged["per_particle_buf"][2], master_obj["per_particle_buf"][2])
    assert torch.allclose(merged["per_particle_buf"][1], 0.5 * master_obj["per_particle_buf"][1] + 50.0)
    assert torch.allclose(merged["per_particle_buf"][3], 0.5 * master_obj["per_particle_buf"][3] + 50.0)


# ==============================================================================
# 9. Adversarial Edge Cases (Step-0 Master, Dim Collision, NaN Sparse Row,
#    Step Scaling, Base Buffers, weights_only=True Checkpoint Portability)
# ==============================================================================


@pytest.mark.parametrize(
    "defaults",
    [
        pytest.param("particlegan:unified_v18", marks=_requires_unified_v18),
        "particlegan",
        "particlegan:ka2",
        "particlegan:axiom",
        "particlegan:empf",
    ],
)
def test_step_zero_master_first_merge_single_and_quorum(defaults: str) -> None:
    """Step-0 Master (empty optimizer.state / uninitialized records) merges cleanly and trains."""
    cfg = _make_2d_config(defaults=defaults, num_particles=64, z_dim=4, batch_size=8, seed=19)
    master = ReferenceTrainer(cfg)
    worker1 = ReferenceTrainer(cfg)
    worker2 = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    # Master has NOT stepped yet (step == 0, empty opt.state).
    base_v0 = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    apply_trainable_state(worker1, spec, base_v0, sync_step=0, sync_optimizer_mode="master", apply_ema=True)
    apply_trainable_state(worker2, spec, base_v0, sync_step=0, sync_optimizer_mode="master", apply_ema=True)

    worker1.update()
    worker1.update()
    worker2.update()
    worker2.update()

    w1_state = extract_trainable_state(worker1, spec, include_optimizer=True, include_ema=True)
    w2_state = extract_trainable_state(worker2, spec, include_optimizer=True, include_ema=True)
    d1 = compute_delta(w1_state, base_v0, spec)
    d2 = compute_delta(w2_state, base_v0, spec)

    rule = QuorumDiLoCoMergeRule(quorum=2, outer_lr=0.5, outer_momentum=0.9, sync_optimizer_state="merge", ema_mode="merge")
    o1 = rule.merge(base_v0, WorkerSubmission(1, 0, 2, "delta", d1), spec, master_version=0)
    assert o1.accepted and o1.new_state is None
    o2 = rule.merge(base_v0, WorkerSubmission(2, 0, 2, "delta", d2), spec, master_version=0)
    assert o2.accepted and o2.new_state is not None

    apply_trainable_state(master, spec, o2.new_state, sync_step=4, sync_optimizer_mode="merge", apply_ema=True)
    assert master.step == 4
    master.update()


def test_hidden_dim_equals_num_particles_does_not_mask_generator_weights() -> None:
    """When generator hidden width == num_particles (16 == 16), generator exp_avg still blends densely."""
    cfg = _make_2d_config("particlegan:ka2", num_particles=16, z_dim=4, batch_size=4, seed=23)
    trainer = ReferenceTrainer(cfg)
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    base = extract_trainable_state(trainer, spec, include_optimizer=True)
    master = base.clone()
    worker = base.clone()

    # Param 0 in opt_g is generator first layer weight with shape (16, 4) — same row count as prior.z!
    assert master.optimizers[0]["state"][0]["exp_avg"].shape == (16, 4)
    prior_pid = next(iter(spec.optimizer_prior_param_ids[0]))
    assert prior_pid != 0

    master.optimizers[0]["state"][0]["exp_avg"].fill_(2.0)
    worker.optimizers[0]["state"][0]["exp_avg"].fill_(6.0)
    master.optimizers[0]["state"][prior_pid]["exp_avg"].fill_(2.0)
    worker.optimizers[0]["state"][prior_pid]["exp_avg"].fill_(6.0)
    worker.params["prior.z"][[1, 3]] += 0.5

    delta = compute_delta(worker, base, spec)
    rule = DeltaSGDMergeRule(outer_lr=0.5, staleness_decay="constant", sync_optimizer_state="merge")
    out = rule.merge(master, WorkerSubmission(0, 0, 5, "delta", delta), spec, master_version=0)
    assert out.accepted and out.new_state is not None

    # Generator weight exp_avg (16, 4) MUST blend across ALL 16 rows -> 0.5 * 2 + 0.5 * 6 = 4.0!
    assert torch.allclose(out.new_state.optimizers[0]["state"][0]["exp_avg"], torch.full((16, 4), 4.0))
    # Prior exp_avg (16, 4) MUST blend ONLY on touched rows [1, 3], leaving untouched rows bit-for-bit 2.0!
    untouched = torch.tensor([i for i in range(16) if i not in (1, 3)], dtype=torch.int64)
    assert torch.equal(out.new_state.optimizers[0]["state"][prior_pid]["exp_avg"][untouched], torch.full((14, 4), 2.0))
    assert torch.allclose(out.new_state.optimizers[0]["state"][prior_pid]["exp_avg"][[1, 3]], torch.full((2, 4), 4.0))


def test_nan_in_particle_row_captured_by_touched_rows_and_rejected() -> None:
    """NaN injected into a particle row must be marked touched so sparse delta cannot hide it."""
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=64, z_dim=4)
    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)

    base = extract_trainable_state(trainer, spec, include_optimizer=False)
    cur = base.clone()
    cur.params["prior.z"][7, 2] = float("nan")

    touched = compute_touched_prior_rows(cur.params, base.params, spec)
    assert 7 in touched["prior.z"].tolist()

    delta = compute_delta(cur, base, spec)
    assert "prior.z" in delta.sparse_delta_params
    rule = DeltaSGDMergeRule(outer_lr=0.5)
    out = rule.merge(base, WorkerSubmission(1, 0, 1, "delta", delta), spec, master_version=0)
    assert not out.accepted and out.new_state is None


def test_weight_average_none_touched_rows_leaves_prior_bit_identical() -> None:
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    worker_no_touched = worker.clone()
    worker_no_touched.prior_touched_rows = None
    rule = WeightAverageMergeRule(mix_alpha=0.5, staleness_decay="constant")
    out = rule.merge(
        master,
        WorkerSubmission(1, 0, 10, "weights", worker_no_touched),
        spec,
        master_version=1,
    )
    assert out.accepted and out.new_state is not None
    assert torch.equal(out.new_state.params["prior.z"], master.params["prior.z"])


def test_extract_trainable_state_base_buffers_skips_unchanged() -> None:
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=32, z_dim=4)
    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)

    full = extract_trainable_state(trainer, spec, include_optimizer=False)
    assert len(full.buffers) > 0
    filtered_same = extract_trainable_state(trainer, spec, base_buffers=full.buffers, include_optimizer=False)
    assert filtered_same.buffers == {}

    with torch.no_grad():
        trainer.prior.moment_tether_mean.add_(1.0)
    filtered_diff = extract_trainable_state(trainer, spec, base_buffers=full.buffers, include_optimizer=False)
    assert set(filtered_diff.buffers.keys()) == {"prior.moment_tether_mean"}


def test_step_scale_deltas_and_weights_only_checkpoint_portability(tmp_path) -> None:
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    delta = compute_delta(worker, base, spec)

    rule_scaled = DeltaSGDMergeRule(
        outer_lr=0.8, staleness_decay="constant", step_scale_deltas=True, sync_every_steps=100
    )
    rule_unscaled = DeltaSGDMergeRule(
        outer_lr=0.8, staleness_decay="constant", step_scale_deltas=False, sync_every_steps=100
    )
    sub = WorkerSubmission(1, 0, 25, "delta", delta)
    o_scaled = rule_scaled.merge(master, sub, spec, master_version=0)
    o_unscaled = rule_unscaled.merge(master, sub, spec, master_version=0)
    assert o_scaled.effective_scale == pytest.approx(0.2)
    assert o_unscaled.effective_scale == pytest.approx(0.8)

    # Verify torch.save / torch.load(weights_only=True) portability for merge rule state_dict.
    nesterov = DelayedNesterovMergeRule(outer_lr=0.5, outer_momentum=0.9)
    nesterov.merge(master, sub, spec, master_version=0)
    ckpt_path = tmp_path / "merge_rule_state.pt"
    torch.save(nesterov.state_dict(), ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    restored = DelayedNesterovMergeRule()
    restored.load_state_dict(loaded)
    assert torch.equal(restored.velocity["prior.z"], nesterov.velocity["prior.z"])


@pytest.mark.parametrize("rule_name", ["delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"])
def test_critic_ema_not_masked_when_hidden_dim_equals_num_particles(rule_name: str) -> None:
    """Critic EMA weights with shape[0] == prior_num_particles must blend densely, never row-masked."""
    raw = {
        "schema_version": 1,
        "defaults": "particlegan:ka2",
        "training": {"steps": 10, "batch_size": 8, "device": "cpu", "seed": 31},
        "prior": {"kind": "particles", "args": {"num_particles": 64, "z_dim": 4}},
        "components": {
            "generator": {
                "factory": "mlp",
                "inputs": {"x": "latent"},
                "args": {"input_dim": 4, "output_dim": 2, "hidden": [64, 64]},
            },
            "discriminator": {
                "factory": "mlp",
                "inputs": {"x": "candidate"},
                "args": {"input_dim": 2, "output_dim": 1, "hidden": [64, 64]},
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 4}},
    }
    trainer = ReferenceTrainer(resolve_config(raw))
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    base = extract_trainable_state(trainer, spec, include_optimizer=True)
    master = base.clone()
    worker1 = base.clone()
    worker2 = base.clone()

    # Verify critic EMA has tensors with shape[0] == 64 == prior_num_particles.
    m_ema = master.optimizers[1]["regularizer"]["ema"]
    w1_ema = worker1.optimizers[1]["regularizer"]["ema"]
    w2_ema = worker2.optimizers[1]["regularizer"]["ema"]
    ema_64_keys = [k for k, v in m_ema.items() if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == 64]
    assert len(ema_64_keys) >= 2

    for k in ema_64_keys:
        m_ema[k].fill_(2.0)
        w1_ema[k].fill_(6.0)
        w2_ema[k].fill_(6.0)

    touched = torch.tensor([1, 5, 17], dtype=torch.int64)
    untouched = torch.tensor([i for i in range(64) if i not in (1, 5, 17)], dtype=torch.int64)
    worker1.params["prior.z"][touched] += 0.5
    worker2.params["prior.z"][touched] += 0.5
    prior_pid = next(iter(spec.optimizer_prior_param_ids[0]))
    master.optimizers[0]["state"][prior_pid]["exp_avg"].fill_(2.0)
    worker1.optimizers[0]["state"][prior_pid]["exp_avg"].fill_(6.0)
    worker2.optimizers[0]["state"][prior_pid]["exp_avg"].fill_(6.0)

    # Direct merge_nested_state call on critic optimizer must ALSO blend all 64 rows of regularizer['ema'].
    direct_merged = merge_nested_state(
        master.optimizers[1],
        worker1.optimizers[1],
        alpha=0.5,
        prior_touched_idx=touched,
        prior_num_particles=64,
    )
    for k in ema_64_keys:
        assert torch.allclose(direct_merged["regularizer"]["ema"][k], torch.full_like(m_ema[k], 4.0))

    # Full merge rule check (including quorum=2 for quorum_diloco).
    quorum = 2 if rule_name == "quorum_diloco" else 1
    rule = create_federated_merge_rule(
        rule_name,
        outer_lr=0.5,
        outer_momentum=0.0,
        mix_alpha=0.5,
        staleness_decay="constant",
        quorum=quorum,
        sync_optimizer_state="merge",
    )
    workers = [worker1, worker2] if quorum == 2 else [worker1]
    outcome = None
    for idx_w, w_st in enumerate(workers, start=1):
        if rule.payload_kind == "delta":
            payload = compute_delta(w_st, base, spec)
        else:
            payload = w_st.clone()
            payload.prior_touched_rows = compute_touched_prior_rows(w_st.params, base.params, spec)
        outcome = rule.merge(
            master,
            WorkerSubmission(idx_w, 0, 5, rule.payload_kind, payload),
            spec,
            master_version=0,
        )
    assert outcome is not None and outcome.accepted and outcome.new_state is not None

    # Every row of every critic EMA weight (including untouched particle indices) MUST be blended to 4.0!
    merged_ema = outcome.new_state.optimizers[1]["regularizer"]["ema"]
    for k in ema_64_keys:
        assert torch.allclose(merged_ema[k], torch.full_like(m_ema[k], 4.0))

    # Meanwhile prior.z weights and opt[0] prior exp_avg STILL keep untouched rows bit-for-bit unchanged!
    assert torch.equal(outcome.new_state.params["prior.z"][untouched], master.params["prior.z"][untouched])
    assert torch.equal(
        outcome.new_state.optimizers[0]["state"][prior_pid]["exp_avg"][untouched],
        master.optimizers[0]["state"][prior_pid]["exp_avg"][untouched],
    )


def test_non_particle_coherent_groups_not_masked_when_num_prototypes_equals_num_particles() -> None:
    """When K prototypes == N particles (64 == 64), quantizer/chart/proto blend densely while row_m/row_v/row_n stay masked."""
    n = 64
    d = 4
    touched = torch.tensor([1, 5, 17], dtype=torch.int64)
    untouched = torch.tensor([i for i in range(n) if i not in (1, 5, 17)], dtype=torch.int64)

    def _make_pr(fill_val: float, proto_w_val: torch.Tensor) -> dict:
        eye = torch.eye(d).unsqueeze(0).expand(n, d, d).clone()
        return {
            "schema": 3,
            "quantizer_initialized": True,
            "proto_c": torch.full((n, d), fill_val),
            "proto_var": torch.full((n,), fill_val),
            "proto_cov": eye * fill_val,
            "push_cov": eye * fill_val,
            "proto_w": proto_w_val.clone(),
            "proto_hits": torch.full((n,), fill_val),
            "v_push": torch.full((n, d), fill_val),
            "psi": torch.full((n,), fill_val),
            "w_fake_ema": proto_w_val.clone(),
            "phase": 0.1,
            "iso_initialized": True,
            "iso_ema": 1.0,
            "res_ema": 1.0,
            "iso_err_ema": 0.0,
            "rows_initialized": True,
            "row_m": torch.full((n, d), fill_val),
            "row_v": torch.full((n, 1), fill_val),
            "row_n": torch.full((n, 1), fill_val),
            "ledger_initialized": False,
            "row_pos": None,
            "row_tgt_pos": None,
            "row_valid": None,
            # Also exercise chart & empf_proto groups with K == N == 64:
            "chart_initialized": True,
            "chart_sum": torch.full((n, 2), fill_val),
            "chart_count": torch.full((n,), fill_val),
            "chart_sq_dev": torch.full((n,), fill_val),
            "chart_fake_mass": torch.full((n,), fill_val),
            "proto_initialized": True,
            "proto_sum": torch.full((n, 2), fill_val),
            "proto_count": torch.full((n,), fill_val),
        }

    w_uniform = torch.full((n,), 1.0 / n)
    w_skewed = torch.linspace(1.0, 2.0, n)
    w_skewed = w_skewed / w_skewed.sum()

    master_pr = _make_pr(2.0, w_uniform)
    worker_pr = _make_pr(6.0, w_skewed)

    # 1. Direct merge_nested_state check.
    merged = merge_nested_state(master_pr, worker_pr, alpha=0.5, prior_touched_idx=touched, prior_num_particles=n)
    for dense_k in ("proto_c", "proto_var", "proto_hits", "v_push", "psi", "chart_sum", "chart_count", "proto_sum", "proto_count"):
        assert torch.allclose(merged[dense_k], torch.full_like(master_pr[dense_k], 4.0))
    assert float(merged["proto_w"].sum().item()) == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(merged["proto_w"], 0.5 * w_uniform + 0.5 * w_skewed, atol=1e-6)
    for row_k in ("row_m", "row_v", "row_n"):
        assert torch.equal(merged[row_k][untouched], master_pr[row_k][untouched])
        assert torch.allclose(merged[row_k][touched], torch.full_like(master_pr[row_k][touched], 4.0))

    # 2. QuorumDiLoCoMergeRule (quorum=2) batch check via _combine_worker_nested_batch + merge_nested_state.
    spec, base, master_st, worker1_st, _, _, _ = _build_prior_participation_fixture()
    master_st.prior_regularizer = copy.deepcopy(master_pr)
    worker1_st.prior_regularizer = copy.deepcopy(worker_pr)
    worker2_st = worker1_st.clone()
    worker2_st.prior_regularizer = copy.deepcopy(worker_pr)

    d1 = compute_delta(worker1_st, base, spec)
    d2 = compute_delta(worker2_st, base, spec)
    rule = QuorumDiLoCoMergeRule(quorum=2, outer_lr=0.5, outer_momentum=0.0, staleness_decay="constant", sync_optimizer_state="merge")
    rule.merge(master_st, WorkerSubmission(1, 0, 5, "delta", d1), spec, master_version=0)
    out = rule.merge(master_st, WorkerSubmission(2, 0, 5, "delta", d2), spec, master_version=0)
    assert out.accepted and out.new_state is not None
    q_pr = out.new_state.prior_regularizer
    for dense_k in ("proto_c", "proto_var", "proto_hits", "v_push", "psi", "chart_sum", "chart_count", "proto_sum", "proto_count"):
        assert torch.allclose(q_pr[dense_k], torch.full_like(master_pr[dense_k], 4.0))
    for row_k in ("row_m", "row_v", "row_n"):
        assert torch.equal(q_pr[row_k][untouched], master_pr[row_k][untouched])
        assert torch.allclose(q_pr[row_k][touched], torch.full_like(master_pr[row_k][touched], 4.0))


# ==============================================================================
# 10. moments_only Optimizer Mode & unified_v18 Controller Protection
# ==============================================================================


def test_moments_only_protects_unified_v18_controllers_and_merges_moments_and_rows() -> None:
    """moments_only keeps all unified_v18/v17 controllers strictly Master-owned while blending moments & masked rows."""
    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=64, z_dim=4, batch_size=8, seed=71)
    equil_key = "unified_v18_equil" if _DEFAULT_PARTICLEGAN_PRESET.endswith("unified_v18") else "unified_v17_equil"
    rec_key = "unified_v18" if _DEFAULT_PARTICLEGAN_PRESET.endswith("unified_v18") else "unified_v17"
    master_tr = ReferenceTrainer(cfg)
    worker_tr = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master_tr)

    master_tr.update()
    master_tr.update()
    worker_tr.update()
    worker_tr.update()

    master = extract_trainable_state(master_tr, spec, include_optimizer=True, include_ema=True)
    worker = extract_trainable_state(worker_tr, spec, include_optimizer=True, include_ema=True)

    # Inject distinct worker values into every unified_v18 controller scalar/subtree AND Adam/RMS moments.
    prior_pid = next(iter(spec.optimizer_prior_param_ids[0]))
    touched = torch.tensor([2, 7, 19], dtype=torch.int64)
    untouched = torch.tensor([i for i in range(64) if i not in (2, 7, 19)], dtype=torch.int64)

    # Populate synthetic Adam moments + unified_v18 controllers on master & worker.
    master.optimizers[0]["state"][0]["exp_avg"] = torch.full((16, 4), 2.0)
    worker.optimizers[0]["state"][0]["exp_avg"] = torch.full((16, 4), 12.0)
    master.optimizers[0]["state"][0]["exp_avg_sq"] = torch.full((16, 4), 4.0)
    worker.optimizers[0]["state"][0]["exp_avg_sq"] = torch.full((16, 4), 14.0)
    master.optimizers[0]["state"][prior_pid]["exp_avg"] = torch.full((64, 4), 1.0)
    worker.optimizers[0]["state"][prior_pid]["exp_avg"] = torch.full((64, 4), 11.0)

    # Mutate unified_v18/v17 equil & regularizer.record scalars on worker wildly.
    w_eq_g = worker.optimizers[0][equil_key]
    w_eq_g["ema_func_gain"] = 0.01
    w_eq_g["ds_drop"] = 0.02
    w_eq_g["g_peak_ref"] = 999.0
    w_eq_g["last_step_gain"] = 0.03
    w_eq_g["ema_ref_data_scale"] = 0.11
    w_eq_g["prev_data_scale"] = 0.12
    w_eq_g["peak_data_scale"] = 0.13
    w_eq_g["ema_flip_cos"] = -0.95

    w_u_d = worker.optimizers[1]["regularizer"]["record"][rec_key]
    w_u_d["ema_margin"] = 45.0
    if "p_mem" in w_u_d:
        w_u_d["p_mem"] = 0.99
    w_u_d["thermal_scale"] = 0.005
    w_u_d["g_func_gain"] = 0.05

    # Populate prior_regularizer with both quantizer (proto_w / w_fake_ema) and per-row (row_m / row_v / row_n).
    w_uni = torch.full((8,), 0.125)
    w_skew = torch.linspace(1.0, 8.0, 8)
    w_skew = w_skew / w_skew.sum()
    for st, fill, pw in ((master, 2.0, w_uni), (worker, 12.0, w_skew)):
        st.prior_regularizer["quantizer_initialized"] = True
        st.prior_regularizer["proto_c"] = torch.full((8, 4), fill)
        st.prior_regularizer["proto_var"] = torch.full((8,), fill)
        st.prior_regularizer["proto_cov"] = torch.eye(4).unsqueeze(0).expand(8, 4, 4).clone() * fill
        st.prior_regularizer["push_cov"] = torch.eye(4).unsqueeze(0).expand(8, 4, 4).clone() * fill
        st.prior_regularizer["proto_w"] = pw.clone()
        st.prior_regularizer["proto_hits"] = torch.full((8,), fill)
        st.prior_regularizer["v_push"] = torch.full((8, 4), fill)
        st.prior_regularizer["psi"] = torch.full((8,), fill)
        st.prior_regularizer["w_fake_ema"] = pw.clone()
        st.prior_regularizer["rows_initialized"] = True
        st.prior_regularizer["row_m"] = torch.full((64, 4), fill)
        st.prior_regularizer["row_v"] = torch.full((64, 1), fill)
        st.prior_regularizer["row_n"] = torch.full((64, 1), fill)

    # Worker moves only touched prior rows + generator weights.
    worker.params["prior.z"] = master.params["prior.z"].clone()
    worker.params["prior.z"][touched] += 0.5
    for k in worker.params:
        if k != "prior.z":
            worker.params[k] = master.params[k] + 0.1

    delta = compute_delta(worker, master, spec)

    # outer_lr = 0.8 -> state_alpha = 0.8, but moments_only caps opt alpha at opt_blend_cap = 0.15!
    rule = DeltaSGDMergeRule(
        outer_lr=0.8,
        staleness_decay="constant",
        sync_optimizer_state="moments_only",
        opt_blend_cap=0.15,
    )
    out = rule.merge(master, WorkerSubmission(1, 0, 10, "delta", delta), spec, master_version=0)
    assert out.accepted and out.new_state is not None
    ns = out.new_state

    # 1. ALL unified_v18/v17 controllers remain strictly bit-for-bit Master-owned!
    assert ns.optimizers[0][equil_key] == master.optimizers[0][equil_key]
    assert ns.optimizers[1][equil_key] == master.optimizers[1][equil_key]
    assert ns.optimizers[1]["regularizer"]["record"][rec_key] == master.optimizers[1]["regularizer"]["record"][rec_key]
    assert torch.equal(ns.prior_regularizer["proto_w"], master.prior_regularizer["proto_w"])
    assert torch.equal(ns.prior_regularizer["w_fake_ema"], master.prior_regularizer["w_fake_ema"])

    # 2. Adam moments STILL blend at capped opt_alpha = 0.15: (1 - 0.15) * 2 + 0.15 * 12 = 3.5!
    assert torch.allclose(ns.optimizers[0]["state"][0]["exp_avg"], torch.full((16, 4), 3.5), atol=1e-5)
    assert torch.allclose(ns.optimizers[0]["state"][0]["exp_avg_sq"], torch.full((16, 4), 5.5), atol=1e-5)

    # 3. Prior optimizer moments & prior_regularizer rows STILL blend strictly masked to touched rows at 0.15!
    assert torch.equal(ns.optimizers[0]["state"][prior_pid]["exp_avg"][untouched], torch.full((61, 4), 1.0))
    assert torch.allclose(ns.optimizers[0]["state"][prior_pid]["exp_avg"][touched], torch.full((3, 4), 2.5), atol=1e-5)
    for rkey in ("row_m", "row_v", "row_n"):
        assert torch.equal(ns.prior_regularizer[rkey][untouched], master.prior_regularizer[rkey][untouched])
        assert torch.allclose(ns.prior_regularizer[rkey][touched], torch.full_like(master.prior_regularizer[rkey][touched], 3.5), atol=1e-5)

    # 4. Direct merge_nested_state(..., controller_master_only=True) also protects standalone controller keys.
    m_ctrl = {
        "ema_func_gain": 0.9,
        "_ema_func_gain": 0.85,
        "g_func_gain": 0.8,
        "_g_func_gain": 0.75,
        "ema_margin": -0.1,
        "p_mem": 0.2,
        "ds_drop": 0.95,
        "_ds_drop": 0.94,
        "thermal_scale": 0.7,
        "_thermal_scale": 0.65,
        "prev_flip_sketch": [1.0, 0.0],
        "constraint_geometry": {"steps": 5, "ratio": 0.5},
        "chart_state": {"initialized": True, "proto_c": torch.ones((4, 2))},
        "atlas": {"initialized": True, "proto_c": torch.ones((4, 2))},
        "exp_avg": torch.ones((4, 2)),
    }
    w_ctrl = {
        "ema_func_gain": 0.1,
        "_ema_func_gain": 0.1,
        "g_func_gain": 0.1,
        "_g_func_gain": 0.1,
        "ema_margin": 50.0,
        "p_mem": 0.99,
        "ds_drop": 0.1,
        "_ds_drop": 0.1,
        "thermal_scale": 0.01,
        "_thermal_scale": 0.01,
        "prev_flip_sketch": [0.0, 1.0],
        "constraint_geometry": {"steps": 99, "ratio": 9.9},
        "chart_state": {"initialized": True, "proto_c": torch.full((4, 2), 9.0)},
        "atlas": {"initialized": True, "proto_c": torch.full((4, 2), 9.0)},
        "exp_avg": torch.full((4, 2), 5.0),
    }
    merged_ctrl = merge_nested_state(m_ctrl, w_ctrl, alpha=0.5, controller_master_only=True)
    for k in (
        "ema_func_gain", "_ema_func_gain", "g_func_gain", "_g_func_gain",
        "ema_margin", "p_mem", "ds_drop", "_ds_drop",
        "thermal_scale", "_thermal_scale", "prev_flip_sketch", "constraint_geometry",
    ):
        assert merged_ctrl[k] == m_ctrl[k]
    assert torch.equal(merged_ctrl["chart_state"]["proto_c"], m_ctrl["chart_state"]["proto_c"])
    assert torch.equal(merged_ctrl["atlas"]["proto_c"], m_ctrl["atlas"]["proto_c"])
    assert torch.allclose(merged_ctrl["exp_avg"], torch.full((4, 2), 3.0))

    # 5. force_moments_only=True on a "merge" rule downgrades cleanly to moments_only + opt_blend_cap!
    rule_merge = DeltaSGDMergeRule(
        outer_lr=0.8, staleness_decay="constant", sync_optimizer_state="merge", opt_blend_cap=0.15
    )
    out_forced = rule_merge.merge(
        master,
        WorkerSubmission(1, 0, 10, "delta", delta, force_moments_only=True),
        spec,
        master_version=0,
    )
    assert out_forced.accepted and out_forced.new_state is not None
    assert out_forced.new_state.optimizers[0][equil_key] == master.optimizers[0][equil_key]
    assert torch.allclose(out_forced.new_state.optimizers[0]["state"][0]["exp_avg"], torch.full((16, 4), 3.5), atol=1e-5)

    # 6. apply_trainable_state treats sync_optimizer_mode="moments_only" same as "merge" and trains cleanly.
    # Re-extract clean real unified_v18 state without synthetic extra keys before applying back to trainer.
    clean_master = extract_trainable_state(master_tr, spec, include_optimizer=True, include_ema=True)
    clean_worker = extract_trainable_state(worker_tr, spec, include_optimizer=True, include_ema=True)
    clean_delta = compute_delta(clean_worker, clean_master, spec)
    clean_out = rule.merge(clean_master, WorkerSubmission(1, 0, 10, "delta", clean_delta), spec, master_version=0)
    assert clean_out.accepted and clean_out.new_state is not None
    apply_trainable_state(master_tr, spec, clean_out.new_state, sync_step=5, sync_optimizer_mode="moments_only", apply_ema=True)
    assert master_tr.step == 5
    master_tr.update()


# ==============================================================================
# 11. Heterogeneous Work-Conserving Math, Fractional Nesterov, Trimmed Mean
# ==============================================================================


def test_heterogeneous_step_scale_modes_batch_ratio_and_linear_state_alpha() -> None:
    """Verify auto/linear/sqrt/none step scaling, batch-size work ratio, trust_weight, and linear state_alpha."""
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    # Set deterministic distinct generator optimizer exp_avg to verify state_alpha vs parameter eta.
    master.optimizers[0]["state"][0]["exp_avg"].fill_(0.0)
    worker.optimizers[0]["state"][0]["exp_avg"].fill_(10.0)
    delta = compute_delta(worker, base, spec)

    # L = 25, X = 100, B_w = 16, B_m = 16 => w_ratio = 0.25.
    sub_25 = WorkerSubmission(1, 0, 25, "delta", delta, batch_size=16, master_batch_size=16)

    # auto + max_round_seconds=0 => linear (0.25); auto + max_round_seconds=30 => sqrt (0.5)!
    r_auto_lin = DeltaSGDMergeRule(outer_lr=0.8, staleness_decay="constant", sync_every_steps=100, step_scale_mode="auto", max_round_seconds=0.0)
    r_auto_sqrt = DeltaSGDMergeRule(outer_lr=0.8, staleness_decay="constant", sync_every_steps=100, step_scale_mode="auto", max_round_seconds=30.0)
    r_none = DeltaSGDMergeRule(outer_lr=0.8, staleness_decay="constant", sync_every_steps=100, step_scale_mode="none")

    o_lin = r_auto_lin.merge(master, sub_25, spec, master_version=0)
    o_sqrt = r_auto_sqrt.merge(master, sub_25, spec, master_version=0)
    o_none = r_none.merge(master, sub_25, spec, master_version=0)

    assert o_lin.effective_scale == pytest.approx(0.8 * 0.25)
    assert o_sqrt.effective_scale == pytest.approx(0.8 * 0.5)
    assert o_none.effective_scale == pytest.approx(0.8 * 1.0)

    # Even in sqrt and none modes, optimizer/state blend alpha MUST stay linearly work-scaled:
    # state_alpha = 0.8 * 0.25 = 0.20 => blended exp_avg = 0.20 * 10.0 = 2.0!
    assert torch.allclose(o_sqrt.new_state.optimizers[0]["state"][0]["exp_avg"], torch.full_like(master.optimizers[0]["state"][0]["exp_avg"], 2.0), atol=1e-5)
    assert torch.allclose(o_none.new_state.optimizers[0]["state"][0]["exp_avg"], torch.full_like(master.optimizers[0]["state"][0]["exp_avg"], 2.0), atol=1e-5)

    # Heterogeneous batch sizes: L = 50, X = 100, B_w = 16, B_m = 32 => w_ratio = (50*16)/(100*32) = 0.25!
    # batch_normalized_steps = round(50 * 16 / 32) = 25!
    sub_het = WorkerSubmission(1, 0, 50, "delta", delta, batch_size=16, master_batch_size=32, trust_weight=0.5)
    o_het = r_auto_sqrt.merge(master, sub_het, spec, master_version=0)
    assert o_het.effective_scale == pytest.approx(0.8 * 0.5 * 0.5)  # outer_lr * sqrt(0.25) * trust_weight
    assert o_het.batch_normalized_steps == 25
    # state_alpha = 0.8 * 0.25 * 0.5 = 0.10 => exp_avg = 1.0!
    assert torch.allclose(o_het.new_state.optimizers[0]["state"][0]["exp_avg"], torch.full_like(master.optimizers[0]["state"][0]["exp_avg"], 1.0), atol=1e-5)

    # Step-aware staleness: base_version == master_version (tau_ver = 0), but master_step - base_master_step = 300, X = 100 => tau = 3!
    r_poly = DeltaSGDMergeRule(outer_lr=1.0, staleness_decay="polynomial", staleness_exponent=0.5, sync_every_steps=100, step_scale_mode="none")
    sub_step_stale = WorkerSubmission(1, 5, 100, "delta", delta, base_master_step=100)
    o_stale = r_poly.merge(master, sub_step_stale, spec, master_version=5, master_step=400)
    assert o_stale.staleness_values == (3,)
    # s_w = (1 + 3)^(-0.5) = 0.5
    assert o_stale.effective_scale == pytest.approx(0.5)


def test_delayed_nesterov_fractional_momentum_decay_for_short_rounds() -> None:
    """Short time-capped rounds decay outer velocity by mu^(L/X) instead of over-decaying by full mu."""
    spec, base, master, worker, _, _, _ = _build_prior_participation_fixture()
    # Zero delta for clean pure-decay check on pre-seeded velocity.
    zero_delta = compute_delta(base, base, spec)
    gen_key = next(k for k in master.params if "generator" in k)

    # 1. With max_round_seconds > 0 (or step_scale_mode="sqrt"): 4 rounds of L=25 (X=100)
    #    must decay velocity by (mu^0.25)^4 == mu (exact match to 1 full round of L=100)!
    rule_frac = DelayedNesterovMergeRule(
        outer_lr=0.5,
        outer_momentum=0.9,
        staleness_decay="constant",
        sync_every_steps=100,
        max_round_seconds=30.0,
    )
    rule_frac.velocity[gen_key] = torch.ones_like(master.params[gen_key])
    cur = master.clone()
    for i in range(4):
        out = rule_frac.merge(cur, WorkerSubmission(1, i, 25, "delta", zero_delta), spec, master_version=i)
        assert out.accepted and out.new_state is not None
        cur = out.new_state
    assert torch.allclose(rule_frac.velocity[gen_key], torch.full_like(master.params[gen_key], 0.9), atol=1e-6)

    # 2. Legacy mode (max_round_seconds=0, step_scale_mode="auto"): decays by full mu every round -> 0.9^4 = 0.6561!
    rule_legacy = DelayedNesterovMergeRule(
        outer_lr=0.5,
        outer_momentum=0.9,
        staleness_decay="constant",
        sync_every_steps=100,
        max_round_seconds=0.0,
        step_scale_mode="auto",
    )
    rule_legacy.velocity[gen_key] = torch.ones_like(master.params[gen_key])
    cur_l = master.clone()
    for i in range(4):
        out = rule_legacy.merge(cur_l, WorkerSubmission(1, i, 25, "delta", zero_delta), spec, master_version=i)
        cur_l = out.new_state
    assert torch.allclose(rule_legacy.velocity[gen_key], torch.full_like(master.params[gen_key], 0.9 ** 4), atol=1e-6)


def test_component_delta_norms_soft_clip_and_trimmed_mean_quorum() -> None:
    """Verify component_delta_norms, soft_clip_scale, and trimmed_mean dropping the single outlier."""
    from hypergan.federated.merge import compute_component_delta_norms

    spec, base, master, worker1, _, _, _ = _build_prior_participation_fixture()
    d1 = compute_delta(worker1, base, spec)

    comp_norms = compute_component_delta_norms(d1, spec)
    assert set(comp_norms.keys()) >= {"generator", "critic", "prior"}
    assert comp_norms["generator"] > 0.0
    assert comp_norms["critic"] > 0.0
    assert comp_norms["prior"] > 0.0
    global_from_comps = sum(v * v for v in comp_norms.values()) ** 0.5

    # Soft-clip submission at 0.5 via WorkerSubmission.soft_clip_scale
    rule_sgd = DeltaSGDMergeRule(outer_lr=1.0, staleness_decay="constant")
    out_sc = rule_sgd.merge(
        master,
        WorkerSubmission(1, 0, 10, "delta", d1, soft_clip_scale=0.5),
        spec,
        master_version=0,
    )
    assert out_sc.accepted and out_sc.soft_clipped is True
    assert out_sc.delta_norm == pytest.approx(0.5 * global_from_comps, rel=1e-5)
    assert out_sc.component_delta_norms["generator"] == pytest.approx(0.5 * comp_norms["generator"], rel=1e-5)

    # QuorumDiLoCo trimmed_mean with 3 workers: worker 3 is a 100x corrupted outlier and MUST be dropped!
    w2 = base.clone()
    w3_outlier = base.clone()
    for k in base.params:
        if k != "prior.z":
            w2.params[k] = base.params[k] - 0.25  # worker1 used -0.15; mean of w1 & w2 is -0.20
            w3_outlier.params[k] = base.params[k] + 500.0  # huge outlier!
    d2 = compute_delta(w2, base, spec)
    d3 = compute_delta(w3_outlier, base, spec)

    rule_trim = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        outer_momentum=0.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
    )
    assert rule_trim.merge(master, WorkerSubmission(1, 0, 10, "delta", d1), spec, master_version=0).new_state is None
    assert rule_trim.merge(master, WorkerSubmission(2, 0, 10, "delta", d2), spec, master_version=0).new_state is None
    out_trim = rule_trim.merge(master, WorkerSubmission(3, 0, 10, "delta", d3), spec, master_version=0)
    assert out_trim.accepted and out_trim.new_state is not None
    assert out_trim.merged_workers == (1, 2)
    assert out_trim.merged_steps == 20
    assert out_trim.batch_normalized_steps == 20
    assert set(out_trim.component_delta_norms.keys()) >= {"generator", "critic", "prior"}

    # Verify parameter update is the exact average of worker 1 (-0.15) and worker 2 (-0.25) = -0.20 (outlier 500 ignored!).
    gen_key = next(k for k in master.params if "generator" in k)
    assert torch.allclose(out_trim.new_state.params[gen_key], master.params[gen_key] - 0.20, atol=1e-5)

    # Round-trip new rule options via state_dict / load_state_dict.
    sd = rule_trim.state_dict()
    assert sd["quorum_aggregator"] == "trimmed_mean"
    assert sd["step_scale_mode"] == "auto"
    assert sd["opt_blend_cap"] == pytest.approx(0.15)
    rule_trim_2 = QuorumDiLoCoMergeRule()
    rule_trim_2.load_state_dict(sd)
    assert rule_trim_2.quorum_aggregator == "trimmed_mean"
    assert rule_trim_2.opt_blend_cap == pytest.approx(0.15)


# ==============================================================================
# 12. Heterogeneous Contracts (Tier-1 Model & Tier-2 Data) & stream_epoch Seeding
# ==============================================================================


def test_federated_model_contract_digest_heterogeneity_and_strict_invariants() -> None:
    from hypergan.federated.island import federated_config_digest, federated_model_contract_digest

    def _cfg(**overrides):
        raw = {
            "schema_version": 1,
            "defaults": _DEFAULT_PARTICLEGAN_PRESET,
            "training": {
                "steps": overrides.get("steps", 100),
                "batch_size": overrides.get("batch_size", 16),
                "device": overrides.get("device", "cpu"),
                "precision": overrides.get("precision", "float32"),
                "data_rng_device": overrides.get("data_rng_device", "cpu"),
                "backend": overrides.get("backend", {}),
                "lr_floor": overrides.get("lr_floor", 0.05),
                "seed": 7,
            },
            "sampling": {"count": overrides.get("sampling_count", 64), "seed": overrides.get("sampling_seed", 123)},
            "prior": {
                "kind": "particles",
                "args": {"num_particles": overrides.get("num_particles", 64), "z_dim": 4},
                "initialization_device": overrides.get("prior_init_dev", "execution"),
                "initialization_seed": overrides.get("prior_init_seed", None),
            },
            "optimizer": {"lr": overrides.get("lr", 0.0006)},
            "components": {
                "generator": {
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": 4, "output_dim": 2, "hidden": overrides.get("gen_hidden", [16])},
                },
                "discriminator": {
                    "factory": "mlp",
                    "inputs": {"x": "candidate"},
                    "args": {"input_dim": 2, "output_dim": 1, "hidden": [16]},
                },
            },
            "data": {"factory": "gaussian_grid", "args": {"side": overrides.get("data_side", 4)}},
        }
        return resolve_config(raw)

    base_cfg = _cfg()
    d_base = federated_model_contract_digest(base_cfg)
    assert len(d_base) == 64

    # Host/worker-variable keys MUST produce the EXACT same Tier-1 model contract digest:
    het_cfg = _cfg(
        batch_size=32,
        precision="bf16_channels_last",
        device="cuda:0",
        data_rng_device="execution",
        backend={"cudnn_benchmark": True, "matmul_allow_tf32": True},
        sampling_count=256,
        sampling_seed=999,
        prior_init_dev="cpu",
        prior_init_seed=42,
        data_side=8,
    )
    assert federated_model_contract_digest(het_cfg) == d_base
    # Legacy strict config digest STILL rejects batch_size / precision / data differences!
    assert federated_config_digest(het_cfg) != federated_config_digest(base_cfg)

    # Step budget: when LR anneals (lr_floor=0.05), steps MUST change digest;
    # when step-independent (lr_floor=1.0), steps MUST NOT change digest!
    assert federated_model_contract_digest(_cfg(steps=500, lr_floor=0.05)) != d_base
    const_100 = _cfg(steps=100, lr_floor=1.0)
    const_500 = _cfg(steps=500, lr_floor=1.0)
    assert federated_model_contract_digest(const_100) == federated_model_contract_digest(const_500)

    # Architecture, prior, and optimizer lr mismatches MUST be rejected!
    assert federated_model_contract_digest(_cfg(gen_hidden=[32])) != d_base
    assert federated_model_contract_digest(_cfg(num_particles=128)) != d_base
    assert federated_model_contract_digest(_cfg(lr=0.001)) != d_base


def test_federated_data_contract_digest_relocation_and_content_sensitivity(tmp_path) -> None:
    from PIL import Image

    from hypergan.federated.island import (
        federated_data_contract_digest,
        trainer_federated_info,
    )

    dir_a = tmp_path / "machine_a" / "dataset"
    dir_b = tmp_path / "machine_b" / "relocated_data"
    dir_c = tmp_path / "machine_c" / "modified_data"
    for d in (dir_a, dir_b, dir_c):
        d.mkdir(parents=True)

    # Write identical 8x8 RGB PNGs into dir_a and dir_b, and a modified pixel into dir_c.
    for idx, color in enumerate(((10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120))):
        img = Image.new("RGB", (8, 8), color=color)
        img.save(dir_a / f"img_{idx}.png")
        img.save(dir_b / f"img_{idx}.png")
        img_c = Image.new("RGB", (8, 8), color=(color[0] + (1 if idx == 0 else 0), color[1], color[2]))
        img_c.save(dir_c / f"img_{idx}.png")

    def _make_img_trainer(
        root_dir,
        *,
        resize: str = "none",
        batch_size: int = 2,
        workers: int = 0,
        precision: str = "float32",
    ) -> ReferenceTrainer:
        raw = {
            "schema_version": 1,
            "defaults": _DEFAULT_PARTICLEGAN_PRESET,
            "training": {
                "steps": 10,
                "batch_size": batch_size,
                "device": "cpu",
                "precision": precision,
                "seed": 5,
            },
            "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
            "components": {
                "generator": {
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": 4, "output_dim": 192, "hidden": [8]},
                },
                "discriminator": {
                    "factory": "mlp",
                    "inputs": {"x": "candidate"},
                    "args": {"input_dim": 192, "output_dim": 1, "hidden": [8]},
                },
            },
            "data": {
                "factory": "image_folder",
                "args": {
                    "root": str(root_dir),
                    "height": 8,
                    "width": 8,
                    "mode": "RGB",
                    "resize": resize,
                    "workers": workers,
                    "manifest_cache": False,
                },
            },
        }
        return ReferenceTrainer(resolve_config(raw))

    tr_a = _make_img_trainer(dir_a, batch_size=2, workers=0, precision="float32")
    tr_b = _make_img_trainer(dir_b, batch_size=4, workers=2, precision="bf16_channels_last")
    tr_c = _make_img_trainer(dir_c, batch_size=2, workers=0)
    tr_resize = _make_img_trainer(dir_a, resize="center_crop", batch_size=2, workers=0)

    digest_a = federated_data_contract_digest(tr_a)
    digest_b = federated_data_contract_digest(tr_b)
    digest_c = federated_data_contract_digest(tr_c)
    digest_resize = federated_data_contract_digest(tr_resize)

    assert len(digest_a) == 64
    assert digest_a == digest_b  # Relocated dataset dir & differing worker count match bit-for-bit!
    assert digest_a != digest_c  # 1-byte image change rejected!
    assert digest_a != digest_resize  # Preprocessing resize change rejected!

    # Check trainer_federated_info exposes full Tier-1/Tier-2/capability fields.
    spec_a = FederatedStateSpec.from_trainer(tr_a)
    spec_b = FederatedStateSpec.from_trainer(tr_b)
    info_a = trainer_federated_info(tr_a, spec_a)
    info_b = trainer_federated_info(tr_b, spec_b)
    assert info_a["model_contract_sha256"] == info_b["model_contract_sha256"]
    assert info_a["data_contract_sha256"] == digest_a
    assert info_a["gpu_name"] == "CPU"
    assert info_a["gpu_count"] == 0
    assert info_a["island_world_size"] == 1
    assert info_a["batch_size"] == 2
    assert info_a["precision"] == "float32"
    assert info_b["batch_size"] == 4
    assert info_b["precision"] == "bf16_channels_last"


def test_stream_epoch_seeding_prevents_step0_replay() -> None:
    from hypergan.federated.island import SingleDeviceIsland, seed_trainer_streams

    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=32, z_dim=4, batch_size=8, seed=17)
    tr0 = ReferenceTrainer(cfg)
    tr1 = ReferenceTrainer(cfg)
    tr0_repeat = ReferenceTrainer(cfg)

    island0 = SingleDeviceIsland(tr0)
    island1 = SingleDeviceIsland(tr1)
    island0_repeat = SingleDeviceIsland(tr0_repeat)

    island0.seed_island(worker_id=2, stream_epoch=0)
    island1.seed_island(worker_id=2, stream_epoch=1)
    island0_repeat.seed_island(worker_id=2)  # default stream_epoch=0

    b0 = tr0.data(8, generator=tr0.streams["data"])["real"]
    b1 = tr1.data(8, generator=tr1.streams["data"])["real"]
    b0_rep = tr0_repeat.data(8, generator=tr0_repeat.streams["data"])["real"]

    # Default stream_epoch=0 is deterministic and backwards compatible; stream_epoch=1 draws distinct batches!
    assert torch.equal(b0, b0_rep)
    assert not torch.allclose(b0, b1)

    # Prior streams also diverge across stream_epoch.
    z0 = torch.randn((8, 4), generator=tr0.streams["prior"])
    z1 = torch.randn((8, 4), generator=tr1.streams["prior"])
    assert not torch.allclose(z0, z1)

    # Negative stream_epoch rejected.
    with pytest.raises(ValueError):
        seed_trainer_streams(tr0, 1, stream_epoch=-1)


# ==============================================================================
# 13. End-to-End wire_dtype (State + Optimizer Moments) & Fast Preemption Flush
# ==============================================================================


def _make_medium_v18_config(*, seed: int = 83, defaults: str = _DEFAULT_PARTICLEGAN_PRESET) -> dict:
    raw = {
        "schema_version": 1,
        "defaults": defaults,
        "training": {"steps": 20, "batch_size": 16, "device": "cpu", "seed": seed},
        "optimizer": {"betas": [0.5, 0.999]},
        "prior": {"kind": "particles", "args": {"num_particles": 128, "z_dim": 16}},
        "components": {
            "generator": {
                "factory": "mlp",
                "inputs": {"x": "latent"},
                "args": {"input_dim": 16, "output_dim": 2, "hidden": [128, 128]},
            },
            "discriminator": {
                "factory": "mlp",
                "inputs": {"x": "candidate"},
                "args": {"input_dim": 2, "output_dim": 1, "hidden": [128, 128]},
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 4}},
    }
    return resolve_config(raw)


def _wire_packed_size(wire_obj: dict) -> int:
    import json as _json
    from hypergan.federated.transport import pack_payload

    meta, blob = pack_payload(wire_obj)
    return len(_json.dumps(meta, separators=(",", ":")).encode("utf-8")) + len(blob)


@pytest.mark.parametrize("defaults", [_DEFAULT_PARTICLEGAN_PRESET, "particlegan:ka2"])
def test_wire_dtype_bfloat16_and_float16_cuts_state_and_delta_bytes_and_roundtrips(defaults: str) -> None:
    from hypergan.federated.transport import pack_payload, unpack_payload

    cfg = _make_medium_v18_config(seed=83, defaults=defaults)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    # Populate all UnifiedV18Optimizer moments & prior_regularizer per-row state.
    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(3):
        worker.update()
    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)

    # 1. Measure packed wire size of TrainableState (snapshot) and TrainableDelta (upload)
    #    across float32 vs bfloat16 vs float16.
    state_fp32_wire = base_state.to_wire_dict(wire_dtype="float32")
    state_bf16_wire = base_state.to_wire_dict(wire_dtype="bfloat16")
    state_fp16_wire = base_state.to_wire_dict(wire_dtype="float16")

    delta_fp32_wire = compute_delta(worker_state, base_state, spec, wire_dtype="float32").to_wire_dict()
    delta_bf16_wire = compute_delta(worker_state, base_state, spec, wire_dtype="bfloat16").to_wire_dict()
    delta_fp16_wire = compute_delta(worker_state, base_state, spec, wire_dtype="float16").to_wire_dict()

    state_fp32_bytes = _wire_packed_size(state_fp32_wire)
    state_bf16_bytes = _wire_packed_size(state_bf16_wire)
    state_fp16_bytes = _wire_packed_size(state_fp16_wire)

    delta_fp32_bytes = _wire_packed_size(delta_fp32_wire)
    delta_bf16_bytes = _wire_packed_size(delta_bf16_wire)
    delta_fp16_bytes = _wire_packed_size(delta_fp16_wire)

    # Both snapshot and delta must achieve ~45-50% wire byte reduction under bfloat16/float16!
    assert state_bf16_bytes <= 0.56 * state_fp32_bytes, (state_bf16_bytes, state_fp32_bytes)
    assert state_fp16_bytes <= 0.56 * state_fp32_bytes, (state_fp16_bytes, state_fp32_bytes)
    assert delta_bf16_bytes <= 0.58 * delta_fp32_bytes, (delta_bf16_bytes, delta_fp32_bytes)
    assert delta_fp16_bytes <= 0.58 * delta_fp32_bytes, (delta_fp16_bytes, delta_fp32_bytes)

    # 2. Verify wire dtypes: large floating moments (>= 64 elems) are bfloat16, while scalars (< 64)
    #    and int/bool tensors stay in native dtype!
    assert state_bf16_wire["wire_dtype"] == "bfloat16"
    for p_tensor in state_bf16_wire["params"].values():
        if p_tensor.is_floating_point():
            assert p_tensor.dtype == torch.bfloat16

    saw_bf16_moment = False
    saw_preserved_small_float = False
    for opt_sd in state_bf16_wire["optimizers"]:
        for entry in opt_sd.get("state", {}).values():
            if not isinstance(entry, dict):
                continue
            for k, v in entry.items():
                if not isinstance(v, torch.Tensor):
                    continue
                if v.is_floating_point():
                    if v.numel() >= 64:
                        assert v.dtype == torch.bfloat16, f"Expected bfloat16 for {k} shape={v.shape}"
                        saw_bf16_moment = True
                    else:
                        assert v.dtype == torch.float32, f"Expected preserved float32 for small {k} shape={v.shape}"
                        saw_preserved_small_float = True
                else:
                    assert v.dtype not in (torch.bfloat16, torch.float16)
    assert saw_bf16_moment
    assert saw_preserved_small_float

    # 3. Pack -> unpack -> from_wire_dict upcasts cleanly back to float32 and passes
    #    UnifiedV18Optimizer.validate_state_dict() + real training steps!
    for dtype_name, raw_state_wire in (("bfloat16", state_bf16_wire), ("float16", state_fp16_wire)):
        meta, blob = pack_payload(raw_state_wire)
        unpacked = unpack_payload(meta["payload"], meta["tensors"], blob)
        restored_state = TrainableState.from_wire_dict(unpacked)
        for p_tensor in restored_state.params.values():
            if p_tensor.is_floating_point():
                assert p_tensor.dtype == torch.float32
                assert torch.isfinite(p_tensor).all()
        for opt_sd in restored_state.optimizers or []:
            for entry in opt_sd.get("state", {}).values():
                if isinstance(entry, dict):
                    for v in entry.values():
                        if isinstance(v, torch.Tensor) and v.is_floating_point():
                            assert v.dtype == torch.float32
                            assert torch.isfinite(v).all()

        fresh = ReferenceTrainer(cfg)
        apply_trainable_state(fresh, spec, restored_state, sync_step=3, sync_optimizer_mode="master", apply_ema=True)
        for opt in fresh.optimizers:
            if hasattr(opt, "validate_state_dict"):
                opt.validate_state_dict(opt.state_dict())
        fresh.update()

    # 4. Round-trip bfloat16 wire payloads through ALL 4 merge rules under BOTH moments_only and merge!
    meta_d, blob_d = pack_payload(delta_bf16_wire)
    unpacked_delta = TrainableDelta.from_wire_dict(unpack_payload(meta_d["payload"], meta_d["tensors"], blob_d))
    meta_s, blob_s = pack_payload(worker_state.to_wire_dict(wire_dtype="bfloat16"))
    unpacked_wstate = TrainableState.from_wire_dict(unpack_payload(meta_s["payload"], meta_s["tensors"], blob_s))
    unpacked_wstate.prior_touched_rows = compute_touched_prior_rows(worker_state.params, base_state.params, spec)

    touched_rows = set(unpacked_delta.prior_touched_rows["prior.z"].tolist())
    untouched = torch.tensor([i for i in range(128) if i not in touched_rows], dtype=torch.int64)
    assert len(untouched) > 0

    for opt_mode in ("moments_only", "merge"):
        for rule_name in ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"):
            quorum = 2 if rule_name == "quorum_diloco" else 1
            rule = create_federated_merge_rule(
                rule_name,
                outer_lr=0.5,
                outer_momentum=0.9,
                mix_alpha=0.25,
                staleness_decay="constant",
                quorum=quorum,
                sync_optimizer_state=opt_mode,
                ema_mode="merge",
            )
            payload = unpacked_delta if rule.payload_kind == "delta" else unpacked_wstate
            outcome = None
            for wid in range(1, quorum + 1):
                outcome = rule.merge(
                    base_state,
                    WorkerSubmission(wid, 0, 3, rule.payload_kind, payload),
                    spec,
                    master_version=0,
                )
            assert outcome is not None and outcome.accepted and outcome.new_state is not None
            # Untouched particle rows stay bit-for-bit identical!
            assert torch.equal(outcome.new_state.params["prior.z"][untouched], base_state.params["prior.z"][untouched])
            # Merged state applies cleanly to a real ReferenceTrainer and trains without error!
            probe = ReferenceTrainer(cfg)
            apply_trainable_state(
                probe,
                spec,
                outcome.new_state,
                sync_step=6,
                sync_optimizer_mode=opt_mode,
                apply_ema=True,
            )
            for opt in probe.optimizers:
                if hasattr(opt, "validate_state_dict"):
                    opt.validate_state_dict(opt.state_dict())
            probe.update()


def test_preemption_fast_flush_omits_optimizers_and_merges_cleanly() -> None:
    cfg = _make_medium_v18_config(seed=89)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(3):
        worker.update()

    full_worker = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    flush_worker = extract_trainable_state(worker, spec, include_optimizer=False, include_ema=True)
    assert flush_worker.optimizers is None
    assert flush_worker.prior_regularizer is None

    full_delta = compute_delta(full_worker, base_state, spec, wire_dtype="bfloat16")
    flush_delta = compute_delta(flush_worker, base_state, spec, wire_dtype="bfloat16")
    assert flush_delta.optimizers is None
    assert flush_delta.prior_regularizer is None

    full_bytes = _wire_packed_size(full_delta.to_wire_dict())
    flush_bytes = _wire_packed_size(flush_delta.to_wire_dict())
    # Dropping optimizer moments cuts preemption flush size roughly in half vs full bfloat16 sync!
    assert flush_bytes < 0.56 * full_bytes, (flush_bytes, full_bytes)

    flush_weights = flush_worker.clone()
    flush_weights.prior_touched_rows = compute_touched_prior_rows(flush_worker.params, base_state.params, spec)

    gen_key = next(k for k in base_state.params if "generator" in k)

    for opt_mode in ("merge", "moments_only"):
        for rule_name in ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"):
            quorum = 2 if rule_name == "quorum_diloco" else 1
            rule = create_federated_merge_rule(
                rule_name,
                outer_lr=0.5,
                outer_momentum=0.9,
                mix_alpha=0.25,
                staleness_decay="constant",
                quorum=quorum,
                sync_optimizer_state=opt_mode,
            )
            payload = flush_delta if rule.payload_kind == "delta" else flush_weights
            outcome = None
            for wid in range(1, quorum + 1):
                outcome = rule.merge(
                    base_state,
                    WorkerSubmission(wid, 0, 3, rule.payload_kind, payload),
                    spec,
                    master_version=0,
                )
            assert outcome is not None and outcome.accepted and outcome.new_state is not None
            # Parameter update was applied!
            assert not torch.equal(outcome.new_state.params[gen_key], base_state.params[gen_key])
            # Master's optimizer and prior_regularizer state were preserved untouched & valid!
            assert outcome.new_state.optimizers is not None
            assert len(outcome.new_state.optimizers) == len(base_state.optimizers)
            probe = ReferenceTrainer(cfg)
            apply_trainable_state(
                probe,
                spec,
                outcome.new_state,
                sync_step=6,
                sync_optimizer_mode=opt_mode,
                apply_ema=True,
            )
            probe.update()


def test_quorum_diloco_default_outer_momentum_and_trimmed_mean_raw_step_norm_ranking() -> None:
    """Verify quorum_diloco defaults to outer_momentum=0.0 and trimmed_mean ranks by raw pre-clip step-normalized norm."""
    # 1. Default outer_momentum: 0.0 for quorum_diloco (GAN minimax safety), 0.9 for delayed_nesterov.
    assert QuorumDiLoCoMergeRule().outer_momentum == 0.0
    assert create_federated_merge_rule("quorum_diloco").outer_momentum == 0.0
    assert QuorumDiLoCoMergeRule(outer_momentum=0.9).outer_momentum == 0.9
    assert DelayedNesterovMergeRule().outer_momentum == 0.9
    assert create_federated_merge_rule("delayed_nesterov").outer_momentum == 0.9

    # 2. Seam #6a (soft-clipped poisoner vs unclipped honest island, equal local_steps):
    # Poisoner has raw delta magnitude 0.72 and soft_clip_scale=0.5 (post-clip 0.36 < honest 0.61).
    # trimmed_mean MUST rank by raw pre-clip step-normalized norm and drop the poisoner (worker 3)!
    spec, base, master, _, _, _, _ = _build_prior_participation_fixture()

    def _scaled_delta(scale: float) -> TrainableDelta:
        w = base.clone()
        for k in base.params:
            if k != "prior.z":
                w.params[k] = base.params[k] + scale
        return compute_delta(w, base, spec)

    d_small = _scaled_delta(0.15)
    d_honest_big = _scaled_delta(0.61)
    d_poison = _scaled_delta(0.72)

    rule = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
    )
    assert rule.outer_momentum == 0.0
    assert rule.merge(master, WorkerSubmission(1, 0, 10, "delta", d_small, soft_clip_scale=1.0), spec, master_version=0).new_state is None
    assert rule.merge(master, WorkerSubmission(2, 0, 10, "delta", d_honest_big, soft_clip_scale=1.0), spec, master_version=0).new_state is None
    out = rule.merge(master, WorkerSubmission(3, 0, 10, "delta", d_poison, soft_clip_scale=0.5), spec, master_version=0)
    assert out.accepted and out.new_state is not None
    assert out.trimmed_indices == (2,)
    assert out.trimmed_workers == (3,)
    assert out.merged_workers == (1, 2)

    # 3. Seam #6a (heterogeneous local_steps):
    # Fast 4-GPU honest island ran 100 steps (raw=0.61 -> step_norm=0.061),
    # medium honest island ran 25 steps (raw=0.30 -> step_norm=0.060),
    # short-round soft-clipped poisoner ran 10 steps (raw=0.55, soft_clip=0.3 -> step_norm=0.174).
    # trimmed_mean MUST drop the short-round poisoner (worker 9), NOT the honest 100-step island!
    d_fast_honest = _scaled_delta(0.61)
    d_med_honest = _scaled_delta(0.30)
    d_short_poison = _scaled_delta(0.55)

    rule_het = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
    )
    assert rule_het.merge(master, WorkerSubmission(7, 0, 100, "delta", d_fast_honest, soft_clip_scale=1.0), spec, master_version=0).new_state is None
    assert rule_het.merge(master, WorkerSubmission(8, 0, 25, "delta", d_med_honest, soft_clip_scale=1.0), spec, master_version=0).new_state is None
    out_het = rule_het.merge(master, WorkerSubmission(9, 0, 10, "delta", d_short_poison, soft_clip_scale=0.3), spec, master_version=0)
    assert out_het.accepted and out_het.new_state is not None
    assert out_het.trimmed_indices == (2,)
    assert out_het.trimmed_workers == (9,)
    assert out_het.merged_workers == (7, 8)


def test_pinned_host_buffer_pool_extract_equivalence_and_immutability() -> None:
    """PinnedHostBufferPool produces exact snapshots that cannot be mutated by subsequent extractions."""
    from hypergan.federated.state import PinnedHostBufferPool

    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=32, z_dim=4, batch_size=4, seed=41)
    trainer = ReferenceTrainer(cfg)
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    pool = PinnedHostBufferPool()
    ref_state = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=True)
    pooled_state = extract_trainable_state(
        trainer, spec, include_optimizer=False, include_ema=True, pinned_pool=pool
    )
    for key in spec.canonical_trainable_param_keys:
        assert torch.equal(ref_state.params[key], pooled_state.params[key])
    for key in spec.canonical_mutable_buffer_keys:
        assert torch.equal(ref_state.buffers[key], pooled_state.buffers[key])
    assert ref_state.ema_params is not None and pooled_state.ema_params is not None
    for key in ref_state.ema_params:
        assert torch.equal(ref_state.ema_params[key], pooled_state.ema_params[key])

    # Snapshot immutability: stepping and extracting again MUST NOT overwrite pooled_state!
    saved_before = {k: v.clone() for k, v in pooled_state.params.items()}
    trainer.update()
    pooled_state_2 = extract_trainable_state(
        trainer, spec, include_optimizer=False, include_ema=True, pinned_pool=pool
    )
    for key in spec.canonical_trainable_param_keys:
        assert torch.equal(pooled_state.params[key], saved_before[key])
    assert any(
        not torch.equal(pooled_state_2.params[k], saved_before[k])
        for k in spec.canonical_trainable_param_keys
    )
    pool.clear()


def test_apply_delta_to_state_roundtrip_dense_and_sparse_prior_rows() -> None:
    """apply_delta_to_state is the exact inverse of compute_delta for dense, sparse, and bf16 wire deltas."""
    from hypergan.federated.state import apply_delta_to_state

    spec, base, _, _, _, _, _ = _build_prior_participation_fixture()
    target = base.clone()
    # Modify regular params and only 3 out of 64 prior particle rows (<50% => sparse encoding!).
    for k in target.params:
        if k == "prior.z":
            target.params[k][[2, 11, 29]] += 0.25
        else:
            target.params[k] = target.params[k] + 0.125
    for bk in target.buffers:
        if target.buffers[bk].is_floating_point():
            target.buffers[bk] = target.buffers[bk] + 0.5
    if target.ema_params is not None:
        for ek in target.ema_params:
            target.ema_params[ek] = target.ema_params[ek] + 0.05

    # 1. float32 sparse round-trip: exact reconstruction + untouched particle rows bit-for-bit equal!
    delta_fp32 = compute_delta(target, base, spec, wire_dtype="float32")
    assert "prior.z" in delta_fp32.sparse_delta_params
    reconstructed = apply_delta_to_state(base, delta_fp32, spec)
    for k in spec.canonical_trainable_param_keys:
        assert torch.allclose(reconstructed.params[k], target.params[k], atol=1e-6)
    untouched = torch.tensor([i for i in range(base.params["prior.z"].shape[0]) if i not in (2, 11, 29)], dtype=torch.int64)
    assert torch.equal(reconstructed.params["prior.z"][untouched], base.params["prior.z"][untouched])
    for bk in target.buffers:
        assert torch.equal(reconstructed.buffers[bk], target.buffers[bk])

    # 2. Dense (>50% particle rows modified) + bfloat16 wire upcast round-trip.
    target_dense = base.clone()
    target_dense.params["prior.z"][:40] += 0.125
    for k in target_dense.params:
        if k != "prior.z":
            target_dense.params[k] = target_dense.params[k] - 0.25
    delta_bf16 = compute_delta(target_dense, base, spec, wire_dtype="bfloat16")
    assert "prior.z" in delta_bf16.delta_params
    reconstructed_bf16 = apply_delta_to_state(base, delta_bf16, spec)
    for k in spec.canonical_trainable_param_keys:
        assert reconstructed_bf16.params[k].dtype == base.params[k].dtype
        assert torch.allclose(reconstructed_bf16.params[k], target_dense.params[k], atol=2e-2)
    untouched_dense = torch.arange(40, base.params["prior.z"].shape[0], dtype=torch.int64)
    assert torch.equal(reconstructed_bf16.params["prior.z"][untouched_dense], base.params["prior.z"][untouched_dense])


def test_reverse_merge_exact_math_prior_masking_and_nan_safety() -> None:
    """Verify reverse-merge alpha=1.0/0.5/0.0, untouched prior rows bit-exactness, NaN safety, and island apply."""
    from hypergan.federated.island import SingleDeviceIsland
    from hypergan.federated.state import compute_reverse_merge_tensors

    cfg = _make_2d_config(_DEFAULT_PARTICLEGAN_PRESET, num_particles=64, z_dim=4, batch_size=4, seed=53)
    trainer = ReferenceTrainer(cfg)
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    snap = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=True)
    master = snap.clone()
    cur = snap.clone()

    # Master moved everywhere by +1.0; overlap (cur - snap) moved regular params by +0.4
    # and ONLY particle rows [5, 17] by +0.6!
    for k in spec.canonical_trainable_param_keys:
        master.params[k] = snap.params[k] + 1.0
        if k == "prior.z":
            cur.params[k][[5, 17]] = snap.params[k][[5, 17]] + 0.6
        else:
            cur.params[k] = snap.params[k] + 0.4

    untouched = torch.tensor([i for i in range(64) if i not in (5, 17)], dtype=torch.int64)

    # alpha = 1.0: exact carry-over + bit-exact master on untouched particle rows
    merged_10 = compute_reverse_merge_tensors(cur.params, snap.params, master.params, spec, alpha=1.0)
    for k in spec.canonical_trainable_param_keys:
        if k == "prior.z":
            assert torch.equal(merged_10[k][untouched], master.params[k][untouched])
            assert torch.allclose(merged_10[k][[5, 17]], master.params[k][[5, 17]] + 0.6, atol=1e-6)
        else:
            assert torch.allclose(merged_10[k], master.params[k] + 0.4, atol=1e-6)

    # alpha = 0.5: half carry-over + bit-exact master on untouched particle rows
    merged_05 = compute_reverse_merge_tensors(cur.params, snap.params, master.params, spec, alpha=0.5)
    for k in spec.canonical_trainable_param_keys:
        if k == "prior.z":
            assert torch.equal(merged_05[k][untouched], master.params[k][untouched])
            assert torch.allclose(merged_05[k][[5, 17]], master.params[k][[5, 17]] + 0.3, atol=1e-6)
        else:
            assert torch.allclose(merged_05[k], master.params[k] + 0.2, atol=1e-6)

    # alpha = 0.0: exact copy of master everywhere
    merged_00 = compute_reverse_merge_tensors(cur.params, snap.params, master.params, spec, alpha=0.0)
    for k in spec.canonical_trainable_param_keys:
        assert torch.equal(merged_00[k], master.params[k])

    # NaN safety: corrupted overlap tensor falls back cleanly to master_p without poisoning other keys
    cur_nan = cur.clone()
    first_reg = next(k for k in spec.canonical_trainable_param_keys if k != "prior.z")
    cur_nan.params[first_reg].view(-1)[0] = float("nan")
    cur_nan.params["prior.z"][5, 0] = float("inf")
    merged_safe = compute_reverse_merge_tensors(cur_nan.params, snap.params, master.params, spec, alpha=1.0)
    assert torch.equal(merged_safe[first_reg], master.params[first_reg])
    assert torch.equal(merged_safe["prior.z"], master.params["prior.z"])
    assert all(bool(torch.isfinite(t).all()) for t in merged_safe.values())

    # SingleDeviceIsland.apply_reverse_merge computes directly on trainer device and preserves param identities!
    island = SingleDeviceIsland(trainer)
    apply_trainable_state(trainer, spec, cur, sync_optimizer_mode="local", apply_ema=False)
    param_ids_before = {k: id(p) for k, p in trainer.graph.named_parameters()}
    island.apply_reverse_merge(master, snap, alpha=0.5, sync_optimizer_mode="local", apply_ema=True)
    param_ids_after = {k: id(p) for k, p in trainer.graph.named_parameters()}
    assert param_ids_before == param_ids_after
    after = island.extract_trainable_state(include_optimizer=False, include_ema=False)
    for k in spec.canonical_trainable_param_keys:
        assert torch.allclose(after.params[k], merged_05[k], atol=1e-6)
    assert torch.equal(after.params["prior.z"][untouched], master.params["prior.z"][untouched])


def test_quorum_diloco_cosine_byzantine_guard_and_zero_norm_safety() -> None:
    """Cosine guard rejects anti-aligned sign-flip attackers (even scaled 10x) without harming honest workers."""
    spec, base, master, _, _, _, _ = _build_prior_participation_fixture()

    def _dir_delta(sign: float, scale: float) -> TrainableDelta:
        w = base.clone()
        for k in base.params:
            if k == "prior.z":
                w.params[k][[0, 1]] = base.params[k][[0, 1]] + sign * scale
            else:
                w.params[k] = base.params[k] + sign * scale
        return compute_delta(w, base, spec)

    # 1. K=3 with 2 honest (+0.2, +0.25) and 1 scaled sign-flip attacker (-2.0 = -10x):
    # Attacker has cos = -1.0 -> cosine_rejected AND cosine_strike (< -0.5); BOTH honest workers survive!
    rule = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
        quorum_cosine_min=-0.25,
    )
    assert rule.merge(master, WorkerSubmission(1, 0, 10, "delta", _dir_delta(+1.0, 0.20)), spec, master_version=0).new_state is None
    assert rule.merge(master, WorkerSubmission(2, 0, 10, "delta", _dir_delta(+1.0, 0.25)), spec, master_version=0).new_state is None
    out = rule.merge(master, WorkerSubmission(3, 0, 10, "delta", _dir_delta(-1.0, 2.00)), spec, master_version=0)
    assert out.accepted and out.new_state is not None
    assert out.cosine_rejected_indices == (2,)
    assert out.cosine_rejected_workers == (3,)
    assert out.cosine_strike_indices == (2,)
    assert out.cosine_strike_workers == (3,)
    assert out.trimmed_indices == ()
    assert out.merged_workers == (1, 2)
    # Merged parameter moved positively (average of +0.20 and +0.25 = +0.225)!
    first_reg = next(k for k in base.params if k != "prior.z")
    assert torch.allclose(out.new_state.params[first_reg], master.params[first_reg] + 0.225, atol=1e-5)

    # 2. Zero-norm delta (<1e-12) must never trigger cosine rejection!
    zero_delta = compute_delta(base.clone(), base, spec)
    rule_z = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
        quorum_cosine_min=-0.25,
    )
    assert rule_z.merge(master, WorkerSubmission(1, 0, 10, "delta", _dir_delta(+1.0, 0.2)), spec, master_version=0).new_state is None
    assert rule_z.merge(master, WorkerSubmission(2, 0, 10, "delta", _dir_delta(+1.0, 0.2)), spec, master_version=0).new_state is None
    out_z = rule_z.merge(master, WorkerSubmission(3, 0, 10, "delta", zero_delta), spec, master_version=0)
    assert out_z.accepted and out_z.cosine_rejected_indices == ()

    # 3. quorum_cosine_min <= -1.0 disables cosine guard cleanly.
    rule_off = QuorumDiLoCoMergeRule(
        quorum=3,
        outer_lr=1.0,
        staleness_decay="constant",
        quorum_aggregator="trimmed_mean",
        quorum_cosine_min=-1.0,
    )
    assert rule_off.merge(master, WorkerSubmission(1, 0, 10, "delta", _dir_delta(+1.0, 0.2)), spec, master_version=0).new_state is None
    assert rule_off.merge(master, WorkerSubmission(2, 0, 10, "delta", _dir_delta(+1.0, 0.25)), spec, master_version=0).new_state is None
    out_off = rule_off.merge(master, WorkerSubmission(3, 0, 10, "delta", _dir_delta(-1.0, 0.22)), spec, master_version=0)
    assert out_off.accepted and out_off.cosine_rejected_indices == ()


def test_outer_momentum_scale_down_velocity_damping_and_fractional_consistency() -> None:
    """Dropping effective workers >50% proportionally damps outer velocity u in DelayedNesterov & QuorumDiLoCo."""
    import math

    spec, base, master, _, _, _, _ = _build_prior_participation_fixture()
    w = base.clone()
    first_reg = next(k for k in base.params if k != "prior.z")
    w.params[first_reg] = base.params[first_reg] + 1.0
    delta = compute_delta(w, base, spec)

    # 1. DelayedNesterovMergeRule: active_workers 8 -> 2 (ratio=0.25 < 0.5) scales velocity u by 0.25 before update!
    dn = DelayedNesterovMergeRule(outer_lr=1.0, outer_momentum=0.8, staleness_decay="constant", step_scale_deltas=False)
    o1 = dn.merge(master, WorkerSubmission(1, 0, 10, "delta", delta, active_workers=8), spec, master_version=0)
    assert o1.accepted and o1.new_state is not None
    # After step 1: u1 = 1.0 everywhere on first_reg
    assert torch.allclose(dn.velocity[first_reg], torch.ones_like(master.params[first_reg]))

    # Step 2 with active_workers=2 (ratio = 2/8 = 0.25 < 0.5): u_damped = 0.25 * u1 = 0.25, then u2 = 0.8 * 0.25 + 1.0 = 1.2!
    o2 = dn.merge(o1.new_state, WorkerSubmission(1, 1, 10, "delta", delta, active_workers=2), spec, master_version=1)
    assert o2.accepted and o2.new_state is not None
    assert torch.allclose(dn.velocity[first_reg], torch.full_like(master.params[first_reg], 1.2), atol=1e-5)

    # state_dict / load_state_dict preserves prev_effective_workers.
    sd = dn.state_dict()
    assert sd["prev_effective_workers"] == 2.0
    dn_restored = DelayedNesterovMergeRule()
    dn_restored.load_state_dict(sd)
    assert dn_restored._prev_effective_workers == 2.0

    # 2. QuorumDiLoCoMergeRule: scale-down damping + _effective_momentum consistency when max_round_seconds > 0.
    qd = QuorumDiLoCoMergeRule(
        quorum=1,
        outer_lr=1.0,
        outer_momentum=0.81,
        staleness_decay="constant",
        sync_every_steps=10,
        max_round_seconds=5.0,
        step_scale_mode="sqrt",
    )
    q1 = qd.merge(master, WorkerSubmission(1, 0, 10, "delta", delta, active_workers=10), spec, master_version=0)
    assert q1.accepted and q1.new_state is not None
    assert torch.allclose(qd.velocity[first_reg], torch.ones_like(master.params[first_reg]))

    # Now active_workers drops 10 -> 2 (ratio = 0.2 < 0.5), AND local_steps=5 (half round -> mu_eff = 0.81**0.5 = 0.9, step_f = sqrt(0.5))!
    q2 = qd.merge(q1.new_state, WorkerSubmission(1, 1, 5, "delta", delta, active_workers=2), spec, master_version=1)
    assert q2.accepted and q2.new_state is not None
    expected_u2 = (0.81 ** 0.5) * (0.2 * 1.0) + math.sqrt(0.5) * 1.0
    assert torch.allclose(qd.velocity[first_reg], torch.full_like(master.params[first_reg], expected_u2), atol=1e-5)
