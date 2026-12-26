"""Unit tests for native ParticleGAN BiGAN runtime, optimizers, weight transfer, federated & distributed support."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hypergan import distributed_training
from hypergan.config import resolve_config
from hypergan.cpu_workers import launch_cpu_workers
from hypergan.distributed_training import ReplicatedCPUTrainer, ReplicatedTrainer
from hypergan.federated.merge import (
    classify_param_component,
    compute_component_delta_norms,
)
from hypergan.federated.state import FederatedStateSpec, TrainableDelta
from hypergan.metrics import validate_update_scalars
from hypergan.objective_program import (
    _pack_candidate_dict,
    compile_objective_program,
)
from hypergan.recipes import ComponentGraph, make_prior
from hypergan.training import ReferenceTrainer, schedule_learning_rates, with_noise
from hypergan.weight_transfer import _saved_optimizer_group_names, _transfer_optimizers


def _factory(cls) -> str:
    return f"{cls.__module__}:{cls.__name__}"


class _Hypercube4Data:
    """16-corner discrete hypercube {-1, +1}^4 fixture modeled on ByteGANBiGANFixture."""

    resume_stateless = True

    def __init__(self, bits: int = 4):
        self.bits = int(bits)
        grid = torch.cartesian_prod(*([torch.tensor([-1.0, 1.0])] * self.bits))
        self.corners = grid.float()

    def __call__(self, batch_size: int, *, generator=None):
        idx = torch.randint(len(self.corners), (batch_size,), generator=generator)
        return {"real": self.corners[idx].clone()}


class _ContinuousImageData:
    """Tiny 4D image (B, 2, 4, 4) + continuous condition (B, 3) fixture."""

    resume_stateless = True

    def __init__(self, channels: int = 2, size: int = 4, cond_dim: int = 3):
        self.channels = int(channels)
        self.size = int(size)
        self.cond_dim = int(cond_dim)

    def __call__(self, batch_size: int, *, generator=None):
        cond = torch.randn(batch_size, self.cond_dim, generator=generator)
        base = torch.randn(batch_size, self.channels, self.size, self.size, generator=generator) * 0.4
        base[:, 0, 0, 0] = base[:, 0, 0, 0] + cond[:, 0] * 0.5
        return {"real": base, "condition": cond}


class _MLPGenerator(nn.Module):
    def __init__(self, z_dim: int = 4, x_dim: int = 4, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, x_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _MLPEncoder(nn.Module):
    def __init__(self, x_dim: int = 4, z_dim: int = 4, hidden: int = 24, use_bn: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(x_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden) if use_bn else nn.Identity()
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.bn(self.fc1(x))))


class _ConcatPair(nn.Module):
    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.reshape(x.shape[0], -1), z.reshape(z.shape[0], -1)], dim=-1)


class _ConcatCritic(nn.Module):
    def __init__(self, in_dim: int = 8, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ImageGenerator(nn.Module):
    def __init__(self, z_dim: int = 4, channels: int = 2, size: int = 4, hidden: int = 24):
        super().__init__()
        self.channels = int(channels)
        self.size = int(size)
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.channels * self.size * self.size),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(z.shape[0], self.channels, self.size, self.size)


class _ImageEncoder(nn.Module):
    def __init__(self, channels: int = 2, size: int = 4, z_dim: int = 4, use_bn: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(channels, 6, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(6) if use_bn else nn.Identity()
        self.act = nn.GELU()
        self.head = nn.Linear(6 * size * size, z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn(self.conv(x)))
        return self.head(h.reshape(x.shape[0], -1))


class _TwoArgImageCritic(nn.Module):
    def __init__(self, channels: int = 2, size: int = 4, z_dim: int = 4, hidden: int = 24):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, kernel_size=3, padding=1)
        self.z_proj = nn.Linear(z_dim, hidden)
        self.head = nn.Sequential(
            nn.Linear(4 * size * size + hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        hx = torch.nn.functional.leaky_relu(self.conv(x), 0.2).reshape(x.shape[0], -1)
        hz = torch.nn.functional.leaky_relu(self.z_proj(z), 0.2)
        return self.head(torch.cat([hx, hz], dim=-1))


class _TwoArgConditionalImageCritic(nn.Module):
    def __init__(self, channels: int = 2, size: int = 4, z_dim: int = 4, cond_dim: int = 3, hidden: int = 24):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, kernel_size=3, padding=1)
        self.zy_proj = nn.Linear(z_dim + cond_dim, hidden)
        self.head = nn.Sequential(
            nn.Linear(4 * size * size + hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        hx = torch.nn.functional.leaky_relu(self.conv(x), 0.2).reshape(x.shape[0], -1)
        hzy = torch.nn.functional.leaky_relu(self.zy_proj(torch.cat([z, y], dim=-1)), 0.2)
        return self.head(torch.cat([hx, hzy], dim=-1))


def _make_concat_bigan_config(
    *,
    joint: bool = True,
    prior_kind: str = "particles",
    num_particles: int = 16,
    recipe: str | None = "unified_v21",
    use_bn: bool = False,
    batch_size: int = 16,
    seed: int = 17,
) -> dict:
    """Build a resolved 1-arg concat BiGAN config dict without depending on config.py changes."""
    if prior_kind == "particles":
        prior_spec = {"kind": "particles", "args": {"num_particles": num_particles, "z_dim": 4}}
    else:
        prior_spec = {"kind": "gaussian", "args": {"z_dim": 4}}
    base = {
        "training": {
            "device": "cpu",
            "seed": seed,
            "steps": 40,
            "batch_size": batch_size,
            "ema": 0.9,
        },
        "data": {"factory": _factory(_Hypercube4Data), "args": {"bits": 4}},
        "prior": prior_spec,
        "components": {
            "generator": {
                "factory": _factory(_MLPGenerator),
                "args": {"z_dim": 4, "x_dim": 4, "hidden": 24},
                "inputs": {"z": "latent"},
            },
            "encoder": {
                "factory": _factory(_MLPEncoder),
                "args": {"x_dim": 4, "z_dim": 4, "hidden": 24, "use_bn": use_bn},
                "inputs": {"x": "batch.real"},
            },
            "real_pair": {
                "factory": _factory(_ConcatPair),
                "args": {},
                "trainable": False,
                "inputs": {"x": "batch.real", "z": "components.encoder"},
            },
            "fake_pair": {
                "factory": _factory(_ConcatPair),
                "args": {},
                "trainable": False,
                "inputs": {"x": "generated", "z": "latent"},
            },
            "discriminator": {
                "factory": _factory(_ConcatCritic),
                "args": {"in_dim": 8, "hidden": 24},
                "inputs": {"x": "candidate"},
            },
        },
        "adversarial": {
            "real": "components.real_pair",
            "fake": "components.fake_pair",
            "weight": 1.0,
        },
        "objectives": [],
    }
    if recipe is not None:
        base["defaults"] = f"particlegan:{recipe}"
    if prior_kind == "gaussian":
        base["prior_regularizer"] = {"weight": 0.0}
    resolved = resolve_config(base)
    resolved["components"]["encoder"]["role"] = "encoder"
    if joint:
        resolved["adversarial"]["joint"] = True
    return resolved


def _make_two_arg_bigan_config(
    *,
    joint: bool = True,
    prior_kind: str = "gaussian",
    recipe: str | None = "unified_v21",
    use_bn: bool = False,
    conditional: bool = False,
    batch_size: int = 8,
    seed: int = 23,
) -> dict:
    """Build a resolved 2-arg dict D(x, z) (or conditional D(x, z, y)) BiGAN config dict."""
    if prior_kind == "particles":
        prior_spec = {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}}
    else:
        prior_spec = {"kind": "gaussian", "args": {"z_dim": 4}}
    critic_cls = _TwoArgConditionalImageCritic if conditional else _TwoArgImageCritic
    critic_args = {"channels": 2, "size": 4, "z_dim": 4, "hidden": 24}
    if conditional:
        critic_args["cond_dim"] = 3
    base = {
        "training": {
            "device": "cpu",
            "seed": seed,
            "steps": 20,
            "batch_size": batch_size,
            "ema": 0.9,
        },
        "data": {"factory": _factory(_ContinuousImageData), "args": {"channels": 2, "size": 4, "cond_dim": 3}},
        "prior": prior_spec,
        "components": {
            "generator": {
                "factory": _factory(_ImageGenerator),
                "args": {"z_dim": 4, "channels": 2, "size": 4, "hidden": 24},
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": _factory(critic_cls),
                "args": critic_args,
                "inputs": {"x": "candidate"},
            },
        },
        "objectives": [],
    }
    if recipe is not None:
        base["defaults"] = f"particlegan:{recipe}"
    if prior_kind == "gaussian":
        base["prior_regularizer"] = {"weight": 0.0}
    resolved = resolve_config(base)
    resolved["components"]["encoder"] = {
        "factory": _factory(_ImageEncoder),
        "args": {"channels": 2, "size": 4, "z_dim": 4, "use_bn": use_bn},
        "inputs": {"x": "batch.real"},
        "trainable": True,
        "role": "encoder",
    }
    disc_inputs = {"x": "candidate.x", "z": "candidate.z"}
    if conditional:
        disc_inputs["y"] = "batch.condition"
    resolved["components"]["discriminator"]["inputs"] = disc_inputs
    resolved["adversarial"] = {
        "real": {"x": "batch.real", "z": "components.encoder"},
        "fake": {"x": "generated", "z": "latent"},
        "weight": 1.0,
        "critic_weight": 1.0,
        "generator_weight": 1.0,
        "joint": bool(joint),
    }
    return resolved


def test_concat_bigan_compile_and_optimizer_groups():
    cfg = _make_concat_bigan_config(joint=True, prior_kind="particles", recipe="unified_v21")
    trainer = ReferenceTrainer(cfg)
    program = trainer.program

    assert len(program.adversarial_terms) == 1
    term = program.adversarial_terms[0]
    assert term.joint is True
    assert term.critic_phase.real.detach_sample is True
    assert term.critic_phase.real.detach_score is False
    assert term.critic_phase.fake.detach_sample is True
    assert term.critic_phase.fake.detach_score is False
    assert term.generator_phase.real.detach_sample is False
    assert term.generator_phase.real.detach_score is False
    assert term.generator_phase.fake.detach_sample is False
    assert term.generator_phase.fake.detach_score is False

    gen_ids = {id(p) for p in program.generator_parameters}
    enc_ids = {id(p) for p in program.encoder_parameters}
    critic_ids = {id(p) for p in program.critic_parameters}
    prior_ids = {id(p) for p in program.prior_parameters}
    expected_enc_ids = {id(p) for p in trainer.graph.models["encoder"].parameters() if p.requires_grad}
    expected_gen_ids = {id(p) for p in trainer.graph.models["generator"].parameters() if p.requires_grad}
    assert enc_ids == expected_enc_ids and len(enc_ids) > 0
    assert gen_ids == expected_gen_ids and len(gen_ids) > 0
    assert gen_ids.isdisjoint(enc_ids)
    assert gen_ids.isdisjoint(critic_ids)
    assert enc_ids.isdisjoint(critic_ids)
    assert enc_ids.isdisjoint(prior_ids)
    assert program.generator_and_encoder_parameters == (
        *program.generator_parameters,
        *program.encoder_parameters,
    )

    # UnifiedV21Optimizer gets 3 distinct groups: generator, encoder, prior.
    roles_algs = [(g.get("role"), g.get("algorithm")) for g in trainer.opt_g.param_groups]
    assert roles_algs == [
        ("generator", "unified_v21_equil"),
        ("encoder", "unified_v21_equil"),
        ("prior", "unified_prior"),
    ]
    assert trainer.lr_roles[0] == ["generator", "encoder", "prior"]

    # Generator secant probe targets 'generated' directly and excludes encoder params.
    assert trainer._generator_probe_path == "generated"
    assert getattr(trainer.opt_g, "_gen_param_ids", set()) == gen_ids
    assert getattr(trainer.opt_g, "_gen_param_ids", set()).isdisjoint(enc_ids)

    # LR scheduling scales both generator and encoder with the network scale.
    scale = schedule_learning_rates(trainer, 0)
    assert trainer.opt_g.param_groups[0]["lr"] == pytest.approx(trainer.base_lrs[0][0] * scale)
    assert trainer.opt_g.param_groups[1]["lr"] == pytest.approx(trainer.base_lrs[0][1] * scale)


def test_concat_bigan_step_grads_isolation_and_bn():
    cfg = _make_concat_bigan_config(joint=True, prior_kind="particles", recipe="unified_v21", use_bn=True)
    trainer = ReferenceTrainer(cfg)
    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]
    term = trainer.program.adversarial_terms[0]

    init_gen = [p.detach().clone() for p in gen.parameters()]
    init_enc = [p.detach().clone() for p in enc.parameters()]
    init_disc = [p.detach().clone() for p in disc.parameters()]
    init_prior = trainer.prior.z.detach().clone()

    # Spy on D-step end (opt_d.step) to verify ZERO grad leak and ZERO BN double-update in encoder.
    d_step_snapshot: dict = {}
    orig_opt_d_step = trainer.opt_d.step

    def spy_opt_d_step(*args, **kwargs):
        d_step_snapshot["enc_grads"] = [p.grad is not None for p in enc.parameters()]
        d_step_snapshot["enc_bn_tracked"] = int(enc.bn.num_batches_tracked.item())
        return orig_opt_d_step(*args, **kwargs)

    trainer.opt_d.step = spy_opt_d_step

    # Spy on joint_g_loss vs g_loss and verify D params are frozen during G/E forward.
    loss_calls: dict = {"joint": 0, "g": 0}
    orig_joint_g_loss = term.gan.joint_g_loss
    orig_g_loss = term.gan.g_loss

    def spy_joint_g_loss(fake_score, real_score):
        loss_calls["joint"] += 1
        loss_calls["fake_req_grad"] = bool(fake_score.requires_grad)
        loss_calls["real_req_grad"] = bool(real_score.requires_grad)
        loss_calls["disc_frozen"] = all(not p.requires_grad for p in disc.parameters())
        loss_calls["disc_after_d"] = [p.detach().clone() for p in disc.parameters()]
        return orig_joint_g_loss(fake_score, real_score)

    def spy_g_loss(fake_score, real_score):
        loss_calls["g"] += 1
        return orig_g_loss(fake_score, real_score)

    term.gan.joint_g_loss = spy_joint_g_loss
    term.gan.g_loss = spy_g_loss

    row, _ = trainer.update()

    # D-step isolation: zero grad leak into encoder, zero BN updates during D-step.
    assert d_step_snapshot["enc_grads"] == [False] * len(list(enc.parameters()))
    assert d_step_snapshot["enc_bn_tracked"] == 0

    # G/E-step dispatched joint_g_loss with live real_score and fake_score, D frozen.
    assert loss_calls["joint"] == 1
    assert loss_calls["g"] == 0
    assert loss_calls["fake_req_grad"] is True
    assert loss_calls["real_req_grad"] is True
    assert loss_calls["disc_frozen"] is True
    assert all(p.requires_grad for p in disc.parameters())

    # D was NOT mutated during G/E step, while D, G, E, and prior all updated cleanly.
    assert all(torch.equal(a, b) for a, b in zip(loss_calls["disc_after_d"], disc.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(init_disc, disc.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(init_gen, gen.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(init_enc, enc.parameters()))
    assert not torch.equal(init_prior, trainer.prior.z)

    # Encoder BN tracked exactly 1 batch (G/E step only, not D-step).
    assert int(enc.bn.num_batches_tracked.item()) == 1

    # Metrics validate cleanly and report live positive encoder grad norm.
    assert row["grad_norm/encoder"] > 0.0
    assert row["grad_norm_encoder"] == pytest.approx(row["grad_norm/encoder"])
    assert row["grad_norm/generator"] >= row["grad_norm/encoder"]
    validate_update_scalars(row, 0)

    # EMA graph tracks encoder weights too.
    ema_enc = trainer.ema_graph.models["encoder"]
    assert any(not torch.equal(a, b) for a, b in zip(init_enc, ema_enc.parameters()))


def test_concat_bigan_feydy_atomic_activation_and_finally_cleanup():
    cfg = _make_concat_bigan_config(
        joint=True, prior_kind="particles", num_particles=16, recipe="unified_v21", batch_size=16, seed=31
    )
    trainer = ReferenceTrainer(cfg)
    rec = trainer.opt_d.record

    for _ in range(18):
        row, _ = trainer.update()
        validate_update_scalars(row, 0)
        assert rec._active_prior_table is None
        assert rec._active_batch_rows is None

    # Early set_sampled_rows before joint_g_loss enables feydy_atomic_v21 ledger activation.
    assert getattr(rec, "atomic_ledger_initialized", False) is True

    # Nonfinite encoder gradient must refuse the step AND clear sampled rows in finally:.
    enc_param = next(trainer.graph.models["encoder"].parameters())
    before_enc = enc_param.detach().clone()
    before_gen = next(trainer.graph.models["generator"].parameters()).detach().clone()

    handle = enc_param.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        with pytest.raises(ValueError, match="Nonfinite encoder gradient"):
            trainer.update()
    finally:
        handle.remove()

    assert torch.equal(before_enc, enc_param)
    assert torch.equal(before_gen, next(trainer.graph.models["generator"].parameters()))
    assert rec._active_prior_table is None
    assert rec._active_batch_rows is None
    assert not getattr(trainer.opt_g, "_sampled_rows", {})


def test_two_arg_dict_bigan_mixed_rank_fwad_and_bigan_fiber_state():
    cfg = _make_two_arg_bigan_config(
        joint=True, prior_kind="gaussian", recipe="unified_v21", use_bn=True, batch_size=8, seed=41
    )
    trainer = ReferenceTrainer(cfg)
    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]

    assert [g.get("role") for g in trainer.opt_g.param_groups] == ["generator", "encoder"]
    assert trainer._generator_probe_path == "generated"

    init_gen = [p.detach().clone() for p in gen.parameters()]
    init_enc = [p.detach().clone() for p in enc.parameters()]
    init_disc = [p.detach().clone() for p in disc.parameters()]

    # Verify with_noise handles dict candidates deterministically and skips non-float entries.
    sample_dict = {"x": torch.zeros(4, 2, 4, 4), "z": torch.zeros(4, 4), "label": torch.tensor([0, 1, 2, 3])}
    noisy_a = with_noise(sample_dict, 0.1, torch.Generator().manual_seed(99))
    noisy_b = with_noise(sample_dict, 0.1, torch.Generator().manual_seed(99))
    assert torch.equal(noisy_a["x"], noisy_b["x"]) and noisy_a["x"].abs().sum() > 0
    assert torch.equal(noisy_a["z"], noisy_b["z"]) and noisy_a["z"].abs().sum() > 0
    assert torch.equal(noisy_a["label"], sample_dict["label"])

    for step_idx in range(1, 5):
        row, _ = trainer.update()
        validate_update_scalars(row, 0)
        assert row["gradient_penalty"] > 0.0
        assert row["grad_norm/encoder"] > 0.0
        assert int(enc.bn.num_batches_tracked.item()) == step_idx

    assert any(not torch.equal(a, b) for a, b in zip(init_gen, gen.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(init_enc, enc.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(init_disc, disc.parameters()))

    # continuous_bigan_fiber_loss populates bigan_state inside opt_d state_dict.
    opt_d_sd = trainer.opt_d.state_dict()
    bigan_state = opt_d_sd["regularizer"]["record"]["unified_v21"]["cond_fiber_bank"].get("bigan_state")
    assert isinstance(bigan_state, dict) and len(bigan_state) > 0

    # Round-trip opt_g and opt_d state_dicts cleanly.
    trainer.opt_g.load_state_dict(copy.deepcopy(trainer.opt_g.state_dict()))
    trainer.opt_d.load_state_dict(copy.deepcopy(opt_d_sd))


def test_two_arg_conditional_bigan_fwad_penalty():
    cfg = _make_two_arg_bigan_config(
        joint=True, prior_kind="gaussian", recipe="unified_v21", conditional=True, batch_size=8, seed=53
    )
    trainer = ReferenceTrainer(cfg)
    row, _ = trainer.update()
    validate_update_scalars(row, 0)
    assert row["gradient_penalty"] > 0.0
    assert row["grad_norm/encoder"] > 0.0


def test_non_joint_encoder_keeps_legacy_behavior():
    cfg = _make_concat_bigan_config(joint=False, prior_kind="particles", recipe="unified_v21")
    trainer = ReferenceTrainer(cfg)
    program = trainer.program

    assert program.adversarial_terms[0].joint is False
    assert program.encoder_parameters == ()
    assert program.adversarial_terms[0].generator_phase.real.detach_score is True
    assert [g.get("role") for g in trainer.opt_g.param_groups] == ["generator", "prior"]
    enc_ids = {id(p) for p in trainer.graph.models["encoder"].parameters() if p.requires_grad}
    gen_ids = {id(p) for p in program.generator_parameters}
    assert enc_ids.issubset(gen_ids)

    row, _ = trainer.update()
    assert "grad_norm/encoder" not in row
    assert "grad_norm_encoder" not in row


def test_bigan_compile_validation_errors():
    base_cfg = _make_two_arg_bigan_config(joint=True, prior_kind="gaussian", recipe="unified_v21")
    graph = ComponentGraph(base_cfg["components"])
    prior = make_prior(base_cfg["prior"])
    dummy_gan = SimpleNamespace(d_loss=lambda r, f: r.mean() - f.mean(), g_loss=lambda f, r: -f.mean())

    # 1. Mixed bare 'candidate' and 'candidate.<key>'
    cfg_mixed = copy.deepcopy(base_cfg)
    cfg_mixed["components"]["discriminator"]["inputs"] = {"x": "candidate", "z": "candidate.z"}
    g_mixed = ComponentGraph(cfg_mixed["components"])
    with pytest.raises(ValueError, match="mix bare 'candidate'"):
        compile_objective_program(g_mixed, prior, cfg_mixed, [], dummy_gan, None, None)

    # 2. Dict real/fake with bare 'candidate'
    cfg_bare_dict = copy.deepcopy(base_cfg)
    cfg_bare_dict["components"]["discriminator"]["inputs"] = {"x": "candidate"}
    g_bare = ComponentGraph(cfg_bare_dict["components"])
    with pytest.raises(ValueError, match="require 'candidate.<key>'"):
        compile_objective_program(g_bare, prior, cfg_bare_dict, [], dummy_gan, None, None)

    # 3. String real/fake with 'candidate.<key>'
    cfg_str_dotted = copy.deepcopy(base_cfg)
    cfg_str_dotted["adversarial"]["real"] = "batch.real"
    cfg_str_dotted["adversarial"]["fake"] = "generated"
    with pytest.raises(ValueError, match="require dict adversarial"):
        compile_objective_program(graph, prior, cfg_str_dotted, [], dummy_gan, None, None)

    # 4. Mismatched dict keys
    cfg_mismatch = copy.deepcopy(base_cfg)
    cfg_mismatch["adversarial"]["fake"] = {"x": "generated", "w": "latent"}
    with pytest.raises(ValueError, match="keys must match"):
        compile_objective_program(graph, prior, cfg_mismatch, [], dummy_gan, None, None)

    # 5. Critic component with role='encoder'
    cfg_critic_enc = copy.deepcopy(base_cfg)
    cfg_critic_enc["components"]["discriminator"]["role"] = "encoder"
    g_ce = ComponentGraph(cfg_critic_enc["components"])
    with pytest.raises(ValueError, match="cannot have role='encoder'"):
        compile_objective_program(g_ce, prior, cfg_critic_enc, [], dummy_gan, None, None)

    # 6. joint=True with a loss lacking joint_g_loss
    trainer = ReferenceTrainer(_make_concat_bigan_config(joint=True, prior_kind="gaussian", recipe="unified_v21"))
    bad_term = replace(trainer.program.adversarial_terms[0], gan=dummy_gan)
    trainer.program = replace(trainer.program, adversarial_terms=(bad_term,))
    with pytest.raises(ValueError, match="does not implement joint_g_loss"):
        trainer.update()


def test_weight_transfer_bigan_optimizer_groups():
    # 3-group [generator, encoder, prior] BiGAN
    cfg3 = _make_concat_bigan_config(joint=True, prior_kind="particles", recipe="unified_v21")
    src_trainer = ReferenceTrainer(cfg3)
    src_trainer.update()

    trainable_graph = {k: p.requires_grad for k, p in src_trainer.graph.named_parameters()}
    trainable_prior = {k: p.requires_grad for k, p in src_trainer.prior.named_parameters()}
    source = {
        "source_config": cfg3,
        "trainable_graph": trainable_graph,
        "trainable_prior": trainable_prior,
        "optimizers": [opt.state_dict() for opt in src_trainer.optimizers],
        "critic_names": list(src_trainer.critic_optimizers.keys()),
    }
    group_maps = _saved_optimizer_group_names("generator", source["optimizers"][0], source, ["discriminator"])
    assert group_maps is not None and len(group_maps) == 3
    assert all(k.startswith("graph.models.generator.") for k in group_maps[0])
    assert all(k.startswith("graph.models.encoder.") for k in group_maps[1])
    assert list(group_maps[2].keys()) == ["prior.z"]

    # Fallback without source_config still resolves encoder group by name.
    source_no_cfg = {**source, "source_config": None}
    group_maps_fallback = _saved_optimizer_group_names(
        "generator", source["optimizers"][0], source_no_cfg, ["discriminator"]
    )
    assert group_maps_fallback == group_maps

    # Full _transfer_optimizers round-trip into a fresh trainer restores all 3 groups.
    dst_trainer = ReferenceTrainer(_make_concat_bigan_config(joint=True, prior_kind="particles", recipe="unified_v21", seed=99))
    target_to_source = {
        **{f"graph.{k}": f"graph.{k}" for k in trainable_graph},
        **{f"prior.{k}": f"prior.{k}" for k in trainable_prior},
    }
    warnings_out: list[str] = []
    result = _transfer_optimizers(
        dst_trainer,
        source,
        optimizer_mode="matched",
        target_to_source=target_to_source,
        prior_fully_matched=True,
        warnings_out=warnings_out,
    )
    gen_details = result["details"]["generator"]
    assert gen_details["status"] == "restored"
    assert gen_details["matched_params"] == gen_details["total_params"]
    src_opt_sd = src_trainer.opt_g.state_dict()
    dst_opt_sd = dst_trainer.opt_g.state_dict()
    assert len(dst_opt_sd["state"]) == len(src_opt_sd["state"]) and len(dst_opt_sd["state"]) > 0
    for pid, src_pstate in src_opt_sd["state"].items():
        for field, val in src_pstate.items():
            if isinstance(val, torch.Tensor):
                torch.testing.assert_close(dst_opt_sd["state"][pid][field], val)

    # 2-group [generator, encoder] BiGAN (Gaussian prior without trainable prior params).
    cfg2 = _make_two_arg_bigan_config(joint=True, prior_kind="gaussian", recipe="unified_v21")
    src2 = ReferenceTrainer(cfg2)
    src2.update()
    source2 = {
        "source_config": cfg2,
        "trainable_graph": {k: p.requires_grad for k, p in src2.graph.named_parameters()},
        "trainable_prior": {},
        "optimizers": [opt.state_dict() for opt in src2.optimizers],
        "critic_names": ["discriminator"],
    }
    group_maps2 = _saved_optimizer_group_names("generator", source2["optimizers"][0], source2, ["discriminator"])
    assert group_maps2 is not None and len(group_maps2) == 2
    assert all(k.startswith("graph.models.generator.") for k in group_maps2[0])
    assert all(k.startswith("graph.models.encoder.") for k in group_maps2[1])


def test_federated_classify_encoder_component():
    from hypergan.federated.merge import (
        WorkerSubmission,
        create_federated_merge_rule,
        validate_payload_finite,
    )
    from hypergan.federated.state import compute_delta, extract_trainable_state

    spec = FederatedStateSpec(
        trainable_param_keys=(
            ("graph", "models.generator.weight"),
            ("graph", "models.encoder.weight"),
            ("graph", "models.encoder_img.bias"),
            ("graph", "models.image_encoder.weight"),
            ("graph", "models.enc.weight"),
            ("graph", "models.discriminator.weight"),
            ("graph", "models.encoder_critic.weight"),
            ("prior", "z"),
        ),
        frozen_param_keys=(),
        frozen_buffer_keys=(),
        mutable_buffer_keys=(),
        prior_particle_keys={"prior.z"},
        prior_num_particles=16,
        critic_trainable_keys={
            "discriminator": {"graph.models.discriminator.weight"},
            "encoder_critic": {"graph.models.encoder_critic.weight"},
        },
    )
    assert classify_param_component("graph.models.encoder.weight", spec) == "encoder"
    assert classify_param_component("graph.models.encoder_img.bias", spec) == "encoder"
    assert classify_param_component("graph.models.image_encoder.weight", spec) == "encoder"
    assert classify_param_component("graph.models.enc.weight", spec) == "encoder"
    assert classify_param_component("graph.models.encoder_critic.weight", spec) == "critic"
    assert classify_param_component("graph.models.encoder_critic.weight", None) == "critic"
    assert classify_param_component("graph.models.generator.weight", spec) == "generator"
    assert classify_param_component("prior.z", spec) == "prior"

    delta = TrainableDelta(
        delta_params={
            "graph.models.generator.weight": torch.ones(2, 2),
            "graph.models.encoder.weight": torch.full((2, 2), 2.0),
            "graph.models.discriminator.weight": torch.full((2, 2), 3.0),
        },
        sparse_delta_params={"prior.z": (torch.tensor([0]), torch.ones(1, 4))},
        prior_touched_rows={"prior.z": torch.tensor([0])},
    )
    norms = compute_component_delta_norms(delta, spec)
    assert norms["generator"] == pytest.approx(2.0)
    assert norms["encoder"] == pytest.approx(4.0)
    assert norms["critic"] == pytest.approx(6.0)
    assert norms["prior"] == pytest.approx(2.0)

    # End-to-end federated state extraction, delta, validation, and merge on discrete joint BiGAN.
    cfg = _make_concat_bigan_config(joint=True, prior_kind="particles", num_particles=16, recipe="unified_v21", batch_size=8, seed=89)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(copy.deepcopy(cfg))
    live_spec = FederatedStateSpec.from_trainer(master)
    base_state = extract_trainable_state(master, live_spec, include_optimizer=True, include_ema=True)
    for _ in range(3):
        worker.update()
    worker_state = extract_trainable_state(worker, live_spec, include_optimizer=True, include_ema=True)
    live_delta = compute_delta(worker_state, base_state, live_spec)
    ok, msg = validate_payload_finite(live_delta, live_spec)
    assert ok, msg
    rule = create_federated_merge_rule("delta_sgd", outer_lr=0.5, sync_optimizer_state="moments_only", ema_mode="merge")
    outcome = rule.merge(base_state, WorkerSubmission(1, 0, 3, "delta", live_delta), live_spec, master_version=0)
    assert outcome.accepted and outcome.new_state is not None
    assert outcome.component_delta_norms["encoder"] > 0.0
    assert outcome.component_delta_norms["generator"] > 0.0
    assert outcome.component_delta_norms["critic"] > 0.0


def _distributed_bigan_worker(rank, world_size, resolved_cfg, full_batch, out_dir, accumulation_steps):
    """Run a 2-rank Gloo BiGAN step with pass-through resolve_config (pre-schema-merge isolation)."""
    orig_resolve = distributed_training.resolve_config
    distributed_training.resolve_config = lambda _vals: copy.deepcopy(resolved_cfg)
    try:
        trainer = ReplicatedCPUTrainer(
            resolved_cfg, world_size=world_size, accumulation_steps=accumulation_steps
        )
        local_batch = {k: v.chunk(world_size)[rank] for k, v in full_batch.items() if not k.startswith("_")}
        ids = full_batch.get("_ids")
        if ids is not None and hasattr(trainer.prior, "z"):
            local_ids = ids.chunk(world_size)[rank]
            prior_arg = (trainer.prior.z[local_ids], local_ids)
        else:
            local_z = full_batch["_z"].chunk(world_size)[rank]
            prior_arg = (local_z, None)
        row, _ = trainer.update(local_batch, prior_arg)
        torch.save(
            {
                "row": row,
                "graph": copy.deepcopy(trainer.graph.state_dict()),
                "prior": copy.deepcopy(trainer.prior.state_dict()),
                "opt_g_roles": [g.get("role") for g in trainer.opt_g.param_groups],
            },
            Path(out_dir) / f"rank-{rank}.pt",
        )
    finally:
        distributed_training.resolve_config = orig_resolve


def test_distributed_bigan_helpers_and_two_rank_parity(tmp_path):
    # 1. Helper coverage for dict/tuple real paths and dict diversity stats.
    fake_phase = SimpleNamespace(real=SimpleNamespace(path=(("x", "batch.real"), ("z", "components.encoder"))))
    assert ReplicatedTrainer._term_real_sample(fake_phase, {}) is None

    dummy = SimpleNamespace(device=torch.device("cpu"))
    dict_fake = {"x": torch.randn(4, 2, 2), "z": torch.randn(4, 3)}
    dict_real = {"x": torch.randn(4, 2, 2), "z": torch.randn(4, 3)}
    packed_fake, _ = _pack_candidate_dict(dict_fake)
    packed_real, _ = _pack_candidate_dict(dict_real)
    stats_dict = ReplicatedTrainer._sample_diversity_stats(dummy, dict_fake, dict_real)
    stats_pack = ReplicatedTrainer._sample_diversity_stats(dummy, packed_fake, packed_real)
    torch.testing.assert_close(stats_dict[0][0], stats_pack[0][0])
    torch.testing.assert_close(stats_dict[0][1], stats_pack[0][1])
    torch.testing.assert_close(stats_dict[1][0], stats_pack[1][0])
    torch.testing.assert_close(stats_dict[1][1], stats_pack[1][1])

    # 2. Real 2-rank Gloo coupled joint_g_loss parity (unified_v21, accumulation_steps=1).
    cfg_coupled = _make_concat_bigan_config(
        joint=True, prior_kind="particles", num_particles=16, recipe="unified_v21", batch_size=8, seed=61
    )
    ref_coupled = ReferenceTrainer(copy.deepcopy(cfg_coupled))
    g_rng = torch.Generator().manual_seed(601)
    real_full = _Hypercube4Data()(8, generator=g_rng)["real"]
    ids_full = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
    init_enc_w = ref_coupled.graph.models["encoder"].fc1.weight.detach().clone()
    ref_row, _ = ref_coupled.update({"real": real_full}, (ref_coupled.prior.z[ids_full], ids_full))

    out_coupled = tmp_path / "coupled"
    out_coupled.mkdir()
    launch_cpu_workers(
        _distributed_bigan_worker,
        args=(cfg_coupled, {"real": real_full, "_ids": ids_full}, str(out_coupled), 1),
        world_size=2,
        timeout=30,
        collective_timeout=10,
    )
    r0 = torch.load(out_coupled / "rank-0.pt", weights_only=False)
    r1 = torch.load(out_coupled / "rank-1.pt", weights_only=False)
    assert r0["opt_g_roles"] == ["generator", "encoder", "prior"]
    assert r0["row"]["grad_norm/encoder"] > 0.0
    assert not torch.equal(r0["graph"]["models.encoder.fc1.weight"], init_enc_w)
    for k in r0["graph"]:
        torch.testing.assert_close(r0["graph"][k], r1["graph"][k], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(r0["graph"][k], ref_coupled.graph.state_dict()[k], rtol=2e-4, atol=5e-5)
    torch.testing.assert_close(r0["prior"]["z"], r1["prior"]["z"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r0["prior"]["z"], ref_coupled.prior.z, rtol=2e-4, atol=5e-5)
    assert r0["row"]["g_loss"] == pytest.approx(ref_row["g_loss"], rel=2e-4, abs=5e-5)

    # 3. Real 2-rank Gloo dual-VJP accumulation_steps=2 parity (noise-free legacy recipe).
    cfg_acc = _make_concat_bigan_config(
        joint=True, prior_kind="gaussian", recipe=None, batch_size=8, seed=71
    )
    ref_acc = ReferenceTrainer(copy.deepcopy(cfg_acc))
    z_full = torch.randn(8, 4, generator=torch.Generator().manual_seed(701))
    init_acc_enc_w = ref_acc.graph.models["encoder"].fc1.weight.detach().clone()
    ref_acc_row, _ = ref_acc.update({"real": real_full}, (z_full, None))

    out_acc = tmp_path / "accum"
    out_acc.mkdir()
    launch_cpu_workers(
        _distributed_bigan_worker,
        args=(cfg_acc, {"real": real_full, "_z": z_full}, str(out_acc), 2),
        world_size=2,
        timeout=30,
        collective_timeout=10,
    )
    a0 = torch.load(out_acc / "rank-0.pt", weights_only=False)
    a1 = torch.load(out_acc / "rank-1.pt", weights_only=False)
    assert a0["row"]["grad_norm/encoder"] > 0.0
    assert not torch.equal(a0["graph"]["models.encoder.fc1.weight"], init_acc_enc_w)
    for k in a0["graph"]:
        torch.testing.assert_close(a0["graph"][k], a1["graph"][k], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a0["graph"][k], ref_acc.graph.state_dict()[k], rtol=5e-5, atol=5e-6)
    assert a0["row"]["g_loss"] == pytest.approx(ref_acc_row["g_loss"], rel=5e-5, abs=5e-6)


def test_bigan_unified_v22_discrete_and_two_rank_parity(tmp_path):
    """Verify native BiGAN under ParticleGAN 0.20.1 unified_v22 (schema-6, schema-4 bank, 2-rank parity, federated merge)."""
    cfg = _make_concat_bigan_config(
        joint=True, prior_kind="particles", num_particles=16, recipe="unified_v22", batch_size=8, seed=91
    )
    trainer = ReferenceTrainer(copy.deepcopy(cfg))
    assert [(g.get("role"), g.get("algorithm")) for g in trainer.opt_g.param_groups] == [
        ("generator", "unified_v22_equil"),
        ("encoder", "unified_v22_equil"),
        ("prior", "unified_prior"),
    ]
    assert trainer.recipe.rhbi_self_coupling == "feydy_atomic_v22"

    g_rng = torch.Generator().manual_seed(901)
    real_full = _Hypercube4Data()(8, generator=g_rng)["real"]
    ids_full = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
    init_enc_w = trainer.graph.models["encoder"].fc1.weight.detach().clone()
    ref_row, _ = trainer.update({"real": real_full}, (trainer.prior.z[ids_full], ids_full))
    assert ref_row["grad_norm/encoder"] > 0.0
    assert not torch.equal(trainer.graph.models["encoder"].fc1.weight, init_enc_w)

    opt_d_sd = trainer.opt_d.state_dict()
    assert opt_d_sd["unified_v22_equil"]["schema"] == 6
    bank_pkt = opt_d_sd["regularizer"]["record"]["unified_v22"]["cond_fiber_bank"]
    assert bank_pkt["schema"] == 4
    assert isinstance(bank_pkt.get("bigan_state"), dict) and len(bank_pkt["bigan_state"]) > 0

    # 2-rank Gloo coupled joint_g_loss parity under unified_v22.
    out_dir = tmp_path / "bigan-v22"
    out_dir.mkdir()
    launch_cpu_workers(
        _distributed_bigan_worker,
        args=(cfg, {"real": real_full, "_ids": ids_full}, str(out_dir), 1),
        world_size=2,
        timeout=30,
        collective_timeout=10,
    )
    r0 = torch.load(out_dir / "rank-0.pt", weights_only=False)
    r1 = torch.load(out_dir / "rank-1.pt", weights_only=False)
    assert r0["opt_g_roles"] == ["generator", "encoder", "prior"]
    for k in r0["graph"]:
        torch.testing.assert_close(r0["graph"][k], r1["graph"][k], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(r0["graph"][k], trainer.graph.state_dict()[k], rtol=2e-4, atol=5e-5)
    torch.testing.assert_close(r0["prior"]["z"], r1["prior"]["z"], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(r0["prior"]["z"], trainer.prior.z, rtol=2e-4, atol=5e-5)
    assert r0["row"]["g_loss"] == pytest.approx(ref_row["g_loss"], rel=2e-4, abs=5e-5)

    # Federated extract -> delta -> merge -> validate_state_dict round-trip under unified_v22.
    from hypergan.federated.merge import (
        WorkerSubmission,
        create_federated_merge_rule,
        validate_payload_finite,
    )
    from hypergan.federated.state import (
        apply_trainable_state,
        compute_delta,
        extract_trainable_state,
    )
    master = ReferenceTrainer(copy.deepcopy(cfg))
    worker = ReferenceTrainer(copy.deepcopy(cfg))
    live_spec = FederatedStateSpec.from_trainer(master)
    base_state = extract_trainable_state(master, live_spec, include_optimizer=True, include_ema=True)
    for _ in range(2):
        worker.update()
    worker_state = extract_trainable_state(worker, live_spec, include_optimizer=True, include_ema=True)
    live_delta = compute_delta(worker_state, base_state, live_spec)
    ok, msg = validate_payload_finite(live_delta, live_spec)
    assert ok, msg
    rule = create_federated_merge_rule("delta_sgd", outer_lr=0.5, sync_optimizer_state="moments_only", ema_mode="merge")
    outcome = rule.merge(base_state, WorkerSubmission(1, 0, 2, "delta", live_delta), live_spec, master_version=0)
    assert outcome.accepted and outcome.new_state is not None
    assert outcome.component_delta_norms["encoder"] > 0.0
    probe = ReferenceTrainer(copy.deepcopy(cfg))
    apply_trainable_state(probe, live_spec, outcome.new_state, sync_step=2, sync_optimizer_mode="moments_only", apply_ema=True)
    for opt in probe.optimizers:
        if hasattr(opt, "validate_state_dict"):
            opt.validate_state_dict(opt.state_dict())
    probe.update()
