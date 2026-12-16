"""Regression tests for the unified_v20 continuous-conditioned margin/scale observation fallback."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from hypergan.config import resolve_config
from hypergan.cpu_workers import launch_cpu_workers
from hypergan.distributed_training import ReplicatedCPUTrainer
from hypergan.objective_program import (
    _critic_d_loss,
    _extract_primary_sample_tensor,
    _is_unified_v20_margin_fallback_candidate,
)
from hypergan.training import ReferenceTrainer


def _factory(cls) -> str:
    return f"{cls.__module__}:{cls.__name__}"


class _SparseCondActionData:
    """Mimics unjev's sparse D=143 action vector with continuous conditioning."""

    resume_stateless = True

    def __init__(self, action_dim: int = 143, cond_dim: int = 16, active_coords: int = 5):
        self.action_dim = int(action_dim)
        self.cond_dim = int(cond_dim)
        self.active_coords = int(active_coords)

    def __call__(self, batch_size: int, *, generator=None):
        cond = torch.randn(batch_size, self.cond_dim, generator=generator)
        real = torch.zeros(batch_size, self.action_dim, dtype=torch.float32)
        # Keep ~3.5% non-zero entries (5 / 143) so observe_scale's sparse branch activates
        # and inflates ema_data_scale well above 1.0 (just like unjev D=143).
        k = min(self.active_coords, self.action_dim, self.cond_dim)
        real[:, :k] = cond[:, :k] * 0.75 + 1.0
        return {"real": real, "condition": cond}


class _CondGenerator(nn.Module):
    def __init__(self, z_dim: int = 8, cond_dim: int = 16, out_dim: int = 143, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, condition], dim=-1))


class _CondCritic(nn.Module):
    def __init__(self, in_dim: int = 143, cond_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + cond_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([candidate, condition], dim=-1))


class _UncondGenerator(nn.Module):
    def __init__(self, z_dim: int = 8, out_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _UncondCritic(nn.Module):
    def __init__(self, in_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        return self.net(candidate)


def _cond_v20_config(
    *,
    recipe_overrides: dict | None = None,
    action_dim: int = 143,
    cond_dim: int = 16,
    steps: int = 12,
    batch_size: int = 16,
    lr: float = 0.15,
    seed: int = 17,
    penalty_coeff: float = 0.0,
) -> dict:
    cfg: dict = {
        "defaults": "particlegan:unified_v20",
        "data": {
            "factory": _factory(_SparseCondActionData),
            "args": {"action_dim": action_dim, "cond_dim": cond_dim},
        },
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_CondGenerator),
                "args": {"z_dim": 8, "cond_dim": cond_dim, "out_dim": action_dim, "hidden_dim": 32},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "discriminator": {
                "factory": _factory(_CondCritic),
                "args": {"in_dim": action_dim, "cond_dim": cond_dim, "hidden_dim": 32},
                "inputs": {"candidate": "candidate", "condition": "batch.condition"},
            },
        },
        "gradient_penalty": {"coeff": penalty_coeff},
        "optimizer": {"lr": lr, "d_lr_mult": 1.0},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "precision": "float32",
        },
    }
    if recipe_overrides:
        cfg["recipe"] = dict(recipe_overrides)
    return resolve_config(cfg)


def _uncond_v20_config(
    *,
    recipe_overrides: dict | None = None,
    action_dim: int = 16,
    steps: int = 6,
    batch_size: int = 16,
    seed: int = 23,
) -> dict:
    cfg: dict = {
        "defaults": "particlegan:unified_v20",
        "data": {
            "factory": _factory(_SparseCondActionData),
            "args": {"action_dim": action_dim, "cond_dim": 4, "active_coords": 4},
        },
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_UncondGenerator),
                "args": {"z_dim": 8, "out_dim": action_dim, "hidden_dim": 24},
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": _factory(_UncondCritic),
                "args": {"in_dim": action_dim, "hidden_dim": 24},
                "inputs": {"candidate": "candidate"},
            },
        },
        "gradient_penalty": {"coeff": 0.0},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "precision": "float32",
        },
    }
    if recipe_overrides:
        cfg["recipe"] = dict(recipe_overrides)
    return resolve_config(cfg)


def _spy_observe_margin_and_scale(rec) -> list[tuple]:
    calls: list[tuple] = []
    orig = rec.observe_margin_and_scale

    def wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return orig(*args, **kwargs)

    rec.observe_margin_and_scale = wrapped
    return calls


def test_cond_v20_cond_ot_zero_observes_sparse_scale_margin_and_d_couple_brake():
    """Continuous-conditioned unified_v20 with cond_ot_weight=0 activates margin/scale & d_couple_f."""
    steps = 12
    cfg = _cond_v20_config(
        recipe_overrides={"rhbi_cond_ot_weight": 0.0},
        action_dim=143,
        cond_dim=16,
        steps=steps,
        batch_size=16,
        lr=0.2,
        seed=17,
    )
    trainer = ReferenceTrainer(cfg)
    rec = trainer.opt_d.record
    assert rec.margin_initialized is False
    assert rec.ema_data_scale == pytest.approx(1.0)
    assert rec.ema_push_res == pytest.approx(1.0)

    calls = _spy_observe_margin_and_scale(rec)
    for step_idx in range(1, steps + 1):
        trainer.update()
        assert rec.observed_steps == step_idx
        assert len(calls) == step_idx

    assert rec.margin_initialized is True
    assert rec.t1c_cond_initialized is False
    # Sparse D=143 (5/143 active coords) inflates ema_data_scale well above 1.0 (~10+ on unjev-like data).
    assert rec.ema_data_scale > 5.0
    assert rec.ema_push_res < 1.0
    assert trainer.opt_g.probe_consumptions >= 1
    opt_g_meta = trainer.opt_g.state_dict()["unified_v20_equil"]
    assert opt_g_meta["ema_func_gain"] < 1.0

    # Verify d_couple_f actively brakes D when margin grows and rec._g_func_gain < 0.75:
    # Compare identical critic parameters + identical gradients on the exact same step
    # with margin_initialized=True (fallback active) vs margin_initialized=False (frozen pre-fix).
    def _critic_update_norm(*, margin_init: bool) -> float:
        opt_d_copy = copy.deepcopy(trainer.opt_d)
        rec_copy = opt_d_copy.record
        rec_copy.margin_initialized = margin_init
        rec_copy.ema_margin = 0.85 if margin_init else 0.0
        rec_copy._g_func_gain = 0.05
        params = [p for group in opt_d_copy.param_groups for p in group["params"]]
        before = [p.detach().clone() for p in params]
        for idx, p in enumerate(params):
            g_gen = torch.Generator().manual_seed(1000 + idx)
            p.grad = torch.randn(p.shape, generator=g_gen, dtype=p.dtype) * 0.1
        opt_d_copy.step()
        sq = sum(float((p.detach() - b).pow(2).sum().item()) for p, b in zip(params, before))
        return sq ** 0.5

    norm_with_margin = _critic_update_norm(margin_init=True)
    norm_without_margin = _critic_update_norm(margin_init=False)
    assert norm_with_margin > 0.0
    assert norm_without_margin > 0.0
    # At ema_margin=0.85 and _g_func_gain=0.05, d_couple_f drops to ~0.12 (~8x D slowdown).
    assert norm_with_margin < 0.35 * norm_without_margin


def test_cond_v20_calibrated_fibre_observes_sparse_scale_and_margin():
    """Continuous-conditioned unified_v20 with conditional_fibre='calibrated' activates margin/scale."""
    steps = 10
    cfg = _cond_v20_config(
        recipe_overrides={"rhbi_conditional_fibre": "calibrated"},
        action_dim=143,
        cond_dim=16,
        steps=steps,
        batch_size=16,
        lr=0.2,
        seed=31,
    )
    trainer = ReferenceTrainer(cfg)
    rec = trainer.opt_d.record
    calls = _spy_observe_margin_and_scale(rec)

    for step_idx in range(1, steps + 1):
        trainer.update()
        assert rec.observed_steps == step_idx
        assert len(calls) == step_idx

    assert rec.margin_initialized is True
    assert rec.t1c_cond_initialized is False
    assert rec.ema_data_scale > 5.0
    assert rec.ema_push_res < 1.0
    assert trainer.opt_g.probe_consumptions >= 1
    assert trainer.opt_g.state_dict()["unified_v20_equil"]["ema_func_gain"] < 1.0


def test_cond_v20_default_slack_cond_ot_positive_is_untouched():
    """Default continuous-conditioned unified_v20 (cond_ot_weight > 0, slack) stays 100% untouched."""
    steps = 4
    cfg = _cond_v20_config(
        recipe_overrides=None,
        action_dim=16,
        cond_dim=8,
        steps=steps,
        batch_size=16,
        lr=0.05,
        seed=41,
    )
    trainer = ReferenceTrainer(cfg)
    assert trainer.program.adversarial_terms[0].gan.cond_ot_weight > 0.0
    assert trainer.program.adversarial_terms[0].gan.conditional_fibre == "slack"
    rec = trainer.opt_d.record
    calls = _spy_observe_margin_and_scale(rec)

    for step_idx in range(1, steps + 1):
        trainer.update()
        assert rec.observed_steps == step_idx

    assert len(calls) == 0
    assert rec.margin_initialized is False
    assert rec.ema_data_scale == pytest.approx(1.0)
    assert rec.ema_push_res == pytest.approx(1.0)
    assert rec.t1c_cond_initialized is True


@pytest.mark.parametrize(
    "recipe_overrides",
    [
        None,
        {"rhbi_cond_ot_weight": 0.0},
        {"rhbi_conditional_fibre": "calibrated"},
    ],
)
def test_unconditional_v20_observes_strictly_once_per_step(recipe_overrides):
    """Standard unconditional unified_v20 calls observe_margin_and_scale strictly once per step."""
    steps = 5
    cfg = _uncond_v20_config(recipe_overrides=recipe_overrides, steps=steps)
    trainer = ReferenceTrainer(cfg)
    rec = trainer.opt_d.record
    calls = _spy_observe_margin_and_scale(rec)

    for step_idx in range(1, steps + 1):
        trainer.update()
        assert rec.observed_steps == step_idx
        assert len(calls) == step_idx

    assert rec.margin_initialized is True


def test_helper_idempotency_guards_and_structured_outputs():
    """Verify upstream-already-observed no-op, same-step idempotency, guards, and structured samples."""
    from particlegan._unified_v20.critic import UnifiedV20StepRecord
    from particlegan._unified_v20.loss import UnifiedV20GANLoss

    # 1. Future upstream ParticleGAN fix (d_loss sets _step_margin_observed=True): strictly 1 call.
    rec_up = UnifiedV20StepRecord()
    calls_up = _spy_observe_margin_and_scale(rec_up)

    class _UpstreamFixedLoss(UnifiedV20GANLoss):
        def d_loss(self, real_logits, fake_logits):
            rec_up.observe_margin_and_scale(real_logits, fake_logits)
            return (real_logits.mean() - fake_logits.mean()).square()

    gan_up = _UpstreamFixedLoss(cond_ot_weight=0.0, record=rec_up)
    term_up = SimpleNamespace(gan=gan_up, module=None)
    r_sc = torch.randn(8, 1, requires_grad=True)
    f_sc = torch.randn(8, 1, requires_grad=True)
    x_r = torch.randn(8, 16)
    x_f = torch.randn(8, 16)
    _critic_d_loss(term_up, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
    assert len(calls_up) == 1
    assert rec_up._step_margin_observed is True

    # 2. Same-step repeated call without record_step() reset: fallback stays strictly idempotent (1 call).
    rec_idem = UnifiedV20StepRecord()
    calls_idem = _spy_observe_margin_and_scale(rec_idem)

    class _SkippingCondLoss(UnifiedV20GANLoss):
        def d_loss(self, real_logits, fake_logits):
            return (real_logits.mean() - fake_logits.mean()).square()

    gan_idem = _SkippingCondLoss(cond_ot_weight=0.0, record=rec_idem)
    term_idem = SimpleNamespace(gan=gan_idem, module=None)
    _critic_d_loss(term_idem, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
    _critic_d_loss(term_idem, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
    assert len(calls_idem) == 1
    assert rec_idem.margin_initialized is True

    # 3. Active cond-fiber-bank mode (t1c_cond_initialized=True): skipped even if cond_ot_weight == 0.0.
    rec_bank = UnifiedV20StepRecord()
    rec_bank.t1c_cond_initialized = True
    calls_bank = _spy_observe_margin_and_scale(rec_bank)
    term_bank = SimpleNamespace(gan=_SkippingCondLoss(cond_ot_weight=0.0, record=rec_bank), module=None)
    _critic_d_loss(term_bank, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
    assert len(calls_bank) == 0

    # 4. no_grad / inference_mode / _in_penalty / _in_probe / _in_protected_probe: untouched.
    for flag in (None, "_in_penalty", "_in_probe", "_in_protected_probe"):
        rec_guard = UnifiedV20StepRecord()
        calls_guard = _spy_observe_margin_and_scale(rec_guard)
        term_guard = SimpleNamespace(gan=_SkippingCondLoss(cond_ot_weight=0.0, record=rec_guard), module=None)
        if flag is None:
            with torch.no_grad():
                _critic_d_loss(term_guard, r_sc.detach(), f_sc.detach(), real_sample=x_r, fake_sample=x_f)
        else:
            setattr(rec_guard, flag, True)
            _critic_d_loss(term_guard, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
        assert len(calls_guard) == 0

    # 5. Non-unified_v20 GANs (e.g. RHBIGANLoss with cond_ot_weight=0.0, plain GANLoss, v19 record) are untouched.
    from particlegan._rhbi.loss import RHBIGANLoss
    from particlegan._unified_v19.critic import UnifiedV19StepRecord
    from particlegan._unified_v19.loss import UnifiedV19GANLoss

    rhbi_gan = RHBIGANLoss(cond_ot_weight=0.0)
    assert _is_unified_v20_margin_fallback_candidate(rhbi_gan, rec_idem) is False
    v19_rec = UnifiedV19StepRecord()
    v19_gan = UnifiedV19GANLoss(cond_ot_weight=0.0, record=v19_rec)
    assert _is_unified_v20_margin_fallback_candidate(v19_gan, v19_rec) is False
    calls_v19 = _spy_observe_margin_and_scale(v19_rec)
    term_v19 = SimpleNamespace(gan=v19_gan, module=None)
    # Plain uncaptured scores trigger v19's own d_loss observation once (helper does not touch it).
    _critic_d_loss(term_v19, r_sc, f_sc, real_sample=x_r, fake_sample=x_f)
    assert len(calls_v19) == 1

    # 6. Structured outputs (dict with int metadata, tuple, multi-tensor dict) & non-tensor samples are safe.
    row_ids = torch.arange(8, dtype=torch.long)
    img_4d = torch.randn(8, 3, 4, 4)
    assert _extract_primary_sample_tensor({"row_id": row_ids, "image": img_4d}) is img_4d
    assert _extract_primary_sample_tensor((row_ids, img_4d)) is img_4d
    multi = _extract_primary_sample_tensor({"a": torch.randn(8, 4), "b": torch.randn(8, 6)})
    assert isinstance(multi, torch.Tensor) and tuple(multi.shape) == (8, 10)
    assert _extract_primary_sample_tensor({"meta": "text", "row_id": row_ids}) is None
    assert _extract_primary_sample_tensor("not-a-tensor") is None
    assert _extract_primary_sample_tensor(torch.randn(8)) is None

    rec_struct = UnifiedV20StepRecord()
    calls_struct = _spy_observe_margin_and_scale(rec_struct)
    term_struct = SimpleNamespace(gan=_SkippingCondLoss(cond_ot_weight=0.0, record=rec_struct), module=None)
    _critic_d_loss(
        term_struct,
        r_sc,
        f_sc,
        real_sample={"row_id": row_ids, "action": x_r},
        fake_sample={"row_id": row_ids, "action": x_f},
    )
    assert len(calls_struct) == 1
    assert calls_struct[0][0][2] is x_r and calls_struct[0][0][3] is x_f

    rec_nontensor = UnifiedV20StepRecord()
    calls_nontensor = _spy_observe_margin_and_scale(rec_nontensor)
    term_nontensor = SimpleNamespace(gan=_SkippingCondLoss(cond_ot_weight=0.0, record=rec_nontensor), module=None)
    _critic_d_loss(term_nontensor, r_sc, f_sc, real_sample={"meta": "only"}, fake_sample=None)
    assert len(calls_nontensor) == 1
    assert len(calls_nontensor[0][0]) == 2
    assert rec_nontensor.margin_initialized is True


def _distributed_cond_v20_worker(
    rank,
    world_size,
    config_dict,
    full_batch,
    shared_dir,
    accumulation_steps=1,
    aggregation=None,
):
    cfg = resolve_config(config_dict)
    kwargs = {"world_size": world_size, "accumulation_steps": accumulation_steps}
    if aggregation is not None:
        kwargs["aggregation"] = aggregation
    trainer = ReplicatedCPUTrainer(cfg, **kwargs)
    rec = trainer.opt_d.record
    calls = _spy_observe_margin_and_scale(rec)

    local_batch = {k: v.chunk(world_size)[rank] for k, v in full_batch.items() if not k.startswith("_")}
    local_z = full_batch["_z"].chunk(world_size)[rank]
    trainer.update(local_batch, (local_z, None))

    out = {
        "margin_initialized": bool(rec.margin_initialized),
        "t1c_cond_initialized": bool(rec.t1c_cond_initialized),
        "ema_margin": float(rec.ema_margin),
        "ema_data_scale": float(rec.ema_data_scale),
        "ema_push_res": float(rec.ema_push_res),
        "observed_steps": int(rec.observed_steps),
        "observe_calls": len(calls),
        "reduces_gradients": bool(getattr(trainer.aggregation_strategy, "reduces_gradients", False)),
    }
    torch.save(out, Path(shared_dir) / f"rank-{rank}.pt")


def _distributed_plain_acc_worker(rank, world_size, config_dict, full_batch, shared_dir, accumulation_steps=2):
    cfg = resolve_config(config_dict)
    trainer = ReplicatedCPUTrainer(cfg, world_size=world_size, accumulation_steps=accumulation_steps)
    local_batch = {k: v.chunk(world_size)[rank] for k, v in full_batch.items() if not k.startswith("_")}
    local_z = full_batch["_z"].chunk(world_size)[rank]
    metrics, _ = trainer.update(local_batch, (local_z, None))
    torch.save({"step": trainer.step, "d_loss": float(metrics["d_loss"])}, Path(shared_dir) / f"rank-{rank}.pt")


def test_distributed_coupled_noncoupled_and_accumulated_paths(tmp_path):
    """Verify 2-rank coupled DDP parity, non-coupled distributed forward, and untouched grad accumulation."""
    action_dim = 143
    cond_dim = 16
    batch_size = 16
    config_dict = {
        "defaults": "particlegan:unified_v20",
        "recipe": {"rhbi_cond_ot_weight": 0.0},
        "data": {
            "factory": _factory(_SparseCondActionData),
            "args": {"action_dim": action_dim, "cond_dim": cond_dim},
        },
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_CondGenerator),
                "args": {"z_dim": 8, "cond_dim": cond_dim, "out_dim": action_dim, "hidden_dim": 24},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "discriminator": {
                "factory": _factory(_CondCritic),
                "args": {"in_dim": action_dim, "cond_dim": cond_dim, "hidden_dim": 24},
                "inputs": {"candidate": "candidate", "condition": "batch.condition"},
            },
        },
        "gradient_penalty": {"coeff": 0.0},
        "training": {
            "steps": 2,
            "batch_size": batch_size,
            "seed": 53,
            "device": "cpu",
            "precision": "float32",
        },
    }

    gen = torch.Generator().manual_seed(99)
    full_batch = _SparseCondActionData(action_dim=action_dim, cond_dim=cond_dim)(batch_size, generator=gen)
    full_batch["_z"] = torch.randn(batch_size, 8, generator=gen)

    # 1. Single-process ReferenceTrainer baseline.
    ref = ReferenceTrainer(resolve_config(copy.deepcopy(config_dict)))
    ref_calls = _spy_observe_margin_and_scale(ref.opt_d.record)
    ref.update({"real": full_batch["real"], "condition": full_batch["condition"]}, (full_batch["_z"], None))
    ref_rec = ref.opt_d.record
    assert len(ref_calls) == 1
    assert ref_rec.margin_initialized is True
    assert ref_rec.ema_data_scale > 5.0
    assert ref_rec.ema_push_res < 1.0

    # 2. 2-rank coupled ReplicatedCPUTrainer (discriminator_coupled_loss + _gather_margin_fallback_samples).
    coupled_dir = tmp_path / "coupled"
    coupled_dir.mkdir()
    launch_cpu_workers(
        _distributed_cond_v20_worker,
        args=(config_dict, full_batch, str(coupled_dir), 1),
        world_size=2,
        timeout=45,
        collective_timeout=15,
    )
    r0 = torch.load(coupled_dir / "rank-0.pt", weights_only=False)
    r1 = torch.load(coupled_dir / "rank-1.pt", weights_only=False)

    # Ranks must agree bitwise and match single-process ReferenceTrainer.
    assert r0 == r1
    assert r0["observe_calls"] == 1
    assert r0["observed_steps"] == 1
    assert r0["margin_initialized"] is True
    assert r0["t1c_cond_initialized"] is False
    assert r0["ema_margin"] == pytest.approx(float(ref_rec.ema_margin), rel=1e-4, abs=1e-5)
    assert r0["ema_data_scale"] == pytest.approx(float(ref_rec.ema_data_scale), rel=1e-4, abs=1e-5)
    assert r0["ema_push_res"] == pytest.approx(float(ref_rec.ema_push_res), rel=1e-4, abs=1e-5)

    # 3. 2-rank non-coupled distributed forward (parameter_average sets reduces_gradients=False,
    # exercising ReplicatedCPUTrainer._update -> discriminator_forward directly).
    noncoupled_dir = tmp_path / "noncoupled"
    noncoupled_dir.mkdir()
    launch_cpu_workers(
        _distributed_cond_v20_worker,
        args=(
            config_dict,
            full_batch,
            str(noncoupled_dir),
            1,
            {"strategy": "parameter_average", "sync_every_steps": 1},
        ),
        world_size=2,
        timeout=45,
        collective_timeout=15,
    )
    nc0 = torch.load(noncoupled_dir / "rank-0.pt", weights_only=False)
    nc1 = torch.load(noncoupled_dir / "rank-1.pt", weights_only=False)
    assert nc0["reduces_gradients"] is False and nc1["reduces_gradients"] is False
    assert nc0["observe_calls"] == 1 and nc1["observe_calls"] == 1
    assert nc0["observed_steps"] == 1 and nc1["observed_steps"] == 1
    assert nc0["margin_initialized"] is True and nc1["margin_initialized"] is True
    assert nc0["ema_data_scale"] > 5.0 and nc1["ema_data_scale"] > 5.0
    assert nc0["ema_push_res"] < 1.0 and nc1["ema_push_res"] < 1.0

    # 4. 2-rank gradient accumulation (accumulation_steps=2 on plain non-unified_v20 GAN) remains untouched.
    plain_cfg = {
        "prior": {"kind": "gaussian", "args": {"z_dim": 4}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": "linear",
                "args": {"in_features": 4, "out_features": 2, "bias": False},
                "inputs": {"input": "latent"},
            },
            "discriminator": {
                "factory": "linear",
                "args": {"in_features": 2, "out_features": 1, "bias": False},
                "inputs": {"input": "candidate"},
            },
        },
        "gradient_penalty": {"coeff": 0.0},
        "training": {"steps": 1, "batch_size": 8, "seed": 7, "device": "cpu", "precision": "float32"},
    }
    plain_batch = {
        "real": torch.linspace(-1, 1, 16).reshape(8, 2),
        "_z": torch.linspace(-0.5, 0.5, 32).reshape(8, 4),
    }
    acc_dir = tmp_path / "accumulated"
    acc_dir.mkdir()
    launch_cpu_workers(
        _distributed_plain_acc_worker,
        args=(plain_cfg, plain_batch, str(acc_dir), 2),
        world_size=2,
        timeout=45,
        collective_timeout=15,
    )
    a0 = torch.load(acc_dir / "rank-0.pt", weights_only=False)
    a1 = torch.load(acc_dir / "rank-1.pt", weights_only=False)
    assert a0["step"] == 1 and a1["step"] == 1
    assert a0["d_loss"] == pytest.approx(a1["d_loss"], rel=1e-5, abs=1e-6)
