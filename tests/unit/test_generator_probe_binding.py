"""Regression tests for generator secant probe binding and silent-probe warnings (#522)."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn

from hypergan.config import load_config, resolve_config
from hypergan.recipes import generation_output
from hypergan.training import GENERATOR_PROBE_SILENT_WARN_STEPS, ReferenceTrainer


def _factory(cls) -> str:
    return f"{cls.__module__}:{cls.__name__}"


class _ActionData:
    resume_stateless = True

    def __init__(self, action_dim: int = 8, cond_dim: int = 4):
        self.action_dim = int(action_dim)
        self.cond_dim = int(cond_dim)

    def __call__(self, batch_size: int, *, generator=None):
        cond = torch.randn(batch_size, self.cond_dim, generator=generator)
        action = torch.randn(batch_size, self.action_dim, generator=generator) * 0.3 + 0.25
        n_copy = min(self.cond_dim, self.action_dim)
        action[:, :n_copy] = cond[:, :n_copy] * 0.75 + 0.5
        row_id = torch.arange(batch_size, dtype=torch.long)
        class_id = row_id % 4
        scalar_real = action[:, 0]
        return {
            "real": action,
            "action": action,
            "condition": cond,
            "row_id": row_id,
            "class_id": class_id,
            "scalar_real": scalar_real,
        }


class _UnconditionalActionGenerator(nn.Module):
    def __init__(self, z_dim: int = 8, action_dim: int = 8, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _ConditionalActionGenerator(nn.Module):
    def __init__(self, z_dim: int = 8, cond_dim: int = 4, action_dim: int = 8, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, condition], dim=-1))


class _ActionCritic(nn.Module):
    def __init__(self, action_dim: int = 8, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        return self.net(candidate)


class _ConditionalActionCritic(nn.Module):
    def __init__(self, action_dim: int = 8, cond_dim: int = 4, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim + cond_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([candidate, condition], dim=-1))


class _NonTrainableOverlayPreview(nn.Module):
    """Mimics unjev's SmActionOverlayPreview: returns detached zeros during training."""

    def __init__(self, height: int = 8, width: int = 8):
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.train_calls = 0
        self.eval_calls = 0

    def forward(self, action: torch.Tensor, row_id: torch.Tensor) -> torch.Tensor:
        del row_id
        if self.training or torch.is_grad_enabled():
            self.train_calls += 1
            return torch.zeros(
                (action.shape[0], 3, self.height, self.width),
                device=action.device,
                dtype=torch.float32,
            )
        self.eval_calls += 1
        val = action.detach().mean(dim=-1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
        return val.expand(action.shape[0], 3, self.height, self.width).contiguous()


class _DetachingAdversarialWrapper(nn.Module):
    """Pathological non-trainable wrapper that breaks autograd by returning detached zeros."""

    def __init__(self, action_dim: int = 8):
        super().__init__()
        self.action_dim = int(action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], self.action_dim), device=x.device, dtype=torch.float32)


class _DetachedDictWrapper(nn.Module):
    """Returns a dict containing only detached floating-point tensors."""

    def __init__(self, action_dim: int = 8):
        super().__init__()
        self.action_dim = int(action_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"preview": torch.zeros((x.shape[0], self.action_dim), device=x.device, dtype=torch.float32)}


class _Scalar1DAdapter(nn.Module):
    """Differentiable 1D [B] adapter (valid for critic, invalid ndim < 2 for secant probe)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=-1)


class _Scalar1DCritic(nn.Module):
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        x = candidate.unsqueeze(-1) if candidate.ndim == 1 else candidate.mean(dim=-1, keepdim=True)
        return self.net(x)


class _TwoHeadAdapter(nn.Module):
    """Produces a structured (dict/tuple/list) multi-tensor or metadata+tensor output."""

    def __init__(self, in_dim: int = 8, mode: str = "dict_meta"):
        super().__init__()
        self.mode = mode
        self.head_a = nn.Linear(in_dim, in_dim)
        self.head_b = nn.Linear(in_dim, 4)

    def forward(self, x: torch.Tensor, row_id: torch.Tensor):
        out_a = self.head_a(x)
        out_b = self.head_b(x)
        if self.mode == "dict_meta":
            return {"row_id": row_id, "pred": out_a}
        if self.mode == "tuple_meta":
            return (row_id, out_a)
        if self.mode == "list_multi":
            return [out_a, out_b]
        if self.mode == "dict_multi":
            return {"a": out_a, "b": out_b}
        raise ValueError(f"Unknown mode: {self.mode}")


class _StructuredCritic(nn.Module):
    """Critic accepting either a tensor or a tuple/list/dict of candidate outputs."""

    def __init__(self, dim: int = 8, hidden_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def _to_tensor(self, candidate):
        if isinstance(candidate, torch.Tensor):
            return candidate
        if isinstance(candidate, dict):
            return candidate.get("pred", candidate.get("a"))
        if isinstance(candidate, (tuple, list)):
            for item in candidate:
                if isinstance(item, torch.Tensor) and item.is_floating_point():
                    return item
        raise TypeError(f"Unsupported candidate type: {type(candidate)}")

    def forward(self, candidate) -> torch.Tensor:
        return self.net(self._to_tensor(candidate))


def _preview_model_file_config(
    *,
    explicit_fake: bool = True,
    conditional: bool = False,
    action_dim: int = 8,
    steps: int = 24,
    lr: float = 0.08,
) -> dict:
    adv_loss: dict = {
        "type": "adversarial",
        "critic": "discriminator",
        "weight": 1.0,
        "penalty": 1.0,
        "real": "batch.action",
    }
    if explicit_fake:
        adv_loss["fake"] = "generator"
    networks: dict = {
        "generator": (
            {
                "role": "generator",
                "inputs": {"z": "latent", "condition": "batch.condition"},
                "module": _factory(_ConditionalActionGenerator),
                "args": {"z_dim": 8, "cond_dim": 4, "action_dim": action_dim, "hidden_dim": 32},
            }
            if conditional
            else {
                "role": "generator",
                "inputs": {"z": "latent"},
                "module": _factory(_UnconditionalActionGenerator),
                "args": {"z_dim": 8, "action_dim": action_dim, "hidden_dim": 32},
            }
        ),
        "discriminator": (
            {
                "role": "critic",
                "inputs": {"candidate": "candidate", "condition": "batch.condition"},
                "module": _factory(_ConditionalActionCritic),
                "args": {"action_dim": action_dim, "cond_dim": 4, "hidden_dim": 32},
            }
            if conditional
            else {
                "role": "critic",
                "inputs": {"candidate": "candidate"},
                "module": _factory(_ActionCritic),
                "args": {"action_dim": action_dim, "hidden_dim": 32},
            }
        ),
        "preview_pred": {
            "role": "auxiliary",
            "trainable": False,
            "inputs": {"action": "generator", "row_id": "batch.row_id"},
            "module": _factory(_NonTrainableOverlayPreview),
            "args": {"height": 8, "width": 8},
        },
    }
    spec: dict = {
        "format": "hypergan-model/1",
        "name": "test/preview-probe-522",
        "defaults": "particlegan:unified_v20",
        "data": {
            "factory": _factory(_ActionData),
            "args": {"action_dim": action_dim, "cond_dim": 4},
        },
        "prior": {
            "kind": "particles",
            "z_dim": 8,
            "num_particles": 64,
            "initialization_seed": 2,
        },
        "networks": networks,
        "losses": [adv_loss, {"type": "prior"}],
        "sampling": {
            "count": 4,
            "seed": 11,
            "output": "preview_pred",
        },
        "train": {
            "steps": steps,
            "batch_size": 16,
            "seed": 7,
            "device": "cpu",
            "precision": "float32",
            "lr": lr,
            "lr_floor": 1.0,
            "phase_draws": "shared",
        },
    }
    return load_config(spec)


def test_unified_v20_probe_binds_adversarial_fake_not_nontrainable_sampling_preview():
    """#522: [sampling] output pointing to a detached preview must not disable G secant probing."""
    # action_dim=1088 (>1024) exercises non-simplicial unified_v20 with ParticlePrior,
    # matching real high-dim / non-image preview configs where G secant trust band is active.
    cfg = _preview_model_file_config(explicit_fake=True, conditional=False, action_dim=1088, steps=20, lr=0.2)
    assert cfg["sampling"]["generated"] == "components.preview_pred"
    assert cfg["adversarial"]["fake"] == "components.generator"

    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.generator"
    assert trainer._generator_probe._output_path == "components.generator"
    assert "preview_pred" not in trainer._generator_probe._components
    assert "generator" in trainer._generator_probe._components

    gen_param_ids = {id(p) for p in trainer.graph.models["generator"].parameters() if p.requires_grad}
    assert trainer.opt_g._gen_param_ids == gen_param_ids

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(20):
            row, _ = trainer.update()
            assert torch.isfinite(torch.tensor(row["d_loss"]))
            assert torch.isfinite(torch.tensor(row["g_loss"]))

    assert [w for w in caught if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_recorded == 20
    assert trainer._generator_probe_missed == 0
    assert trainer._generator_probe_warned is False
    assert trainer.graph.models["preview_pred"].train_calls == 0

    meta = trainer.opt_g.state_dict()["unified_v20_equil"]
    assert trainer.opt_g.probe_consumptions >= 1
    assert meta["ema_func_gain"] < 1.0
    assert meta["ema_flip_cos"] != 0.0
    assert meta["ema_pullback_L"] > 0.0

    # Sampling still resolves the configured visualization preview cleanly.
    batch = trainer.data(cfg["sampling"]["count"], generator=trainer.streams["data"])
    z, _ = trainer.ema_prior.sample(cfg["sampling"]["count"], generator=trainer.streams["prior"])
    with torch.no_grad():
        ctx = trainer.ema_graph.generate(z, batch, prior=trainer.ema_prior)
        rendered = generation_output(trainer.ema_graph, ctx, cfg["sampling"])
    assert rendered.shape == (cfg["sampling"]["count"], 3, 8, 8)
    assert trainer.ema_graph.models["preview_pred"].eval_calls >= 1


def test_conditional_preview_config_binds_and_records_adversarial_fake_probe():
    """Conditional graph with detached [sampling] preview binds and records components.generator."""
    cfg = _preview_model_file_config(
        explicit_fake=True,
        conditional=True,
        action_dim=8,
        steps=10,
        lr=0.08,
    )
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.generator"
    assert "preview_pred" not in trainer._generator_probe._components

    # Verify probe cache is directly populated during generate() with the trainable action tensor.
    batch = trainer.batch()
    z, _ = trainer.prior.sample(16, generator=trainer.streams["prior"])
    trainer.graph.train()
    trainer.graph.generate(z, batch, prior=trainer.prior)
    assert trainer._generator_probe_recorded == 1
    cache = trainer.opt_d.record._g_probe_cache
    assert cache is not None
    assert cache[3].shape[1] == 8

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(10):
            row, _ = trainer.update()
            assert torch.isfinite(torch.tensor(row["d_loss"]))
            assert torch.isfinite(torch.tensor(row["g_loss"]))

    assert [w for w in caught if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_recorded == 11
    assert trainer._generator_probe_missed == 0
    assert trainer.graph.models["preview_pred"].train_calls == 0

    # With rhbi_cond_ot_weight=0.0 (no low-D cond-fiber bypass), opt_g consumes the recorded probe
    # and updates both ema_func_gain and ema_flip_cos on the conditional preview graph as well.
    cfg_active = _preview_model_file_config(
        explicit_fake=True,
        conditional=True,
        action_dim=8,
        steps=20,
        lr=0.2,
    )
    cfg_active["recipe"]["rhbi_cond_ot_weight"] = 0.0
    trainer_active = ReferenceTrainer(cfg_active)
    assert trainer_active._generator_probe_path == "components.generator"
    with warnings.catch_warnings(record=True) as caught_active:
        warnings.simplefilter("always")
        for _ in range(20):
            trainer_active.update()
    assert [w for w in caught_active if "Generator secant probe" in str(w.message)] == []
    assert trainer_active._generator_probe_recorded == 20
    assert trainer_active.graph.models["preview_pred"].train_calls == 0
    meta_active = trainer_active.opt_g.state_dict()["unified_v20_equil"]
    assert trainer_active.opt_g.probe_consumptions >= 1
    assert meta_active["ema_func_gain"] < 1.0
    assert meta_active["ema_flip_cos"] != 0.0


def test_unified_v20_probe_binds_default_generated_when_sampling_points_to_preview():
    """Even when adversarial.fake is omitted (default 'generated'), preview sampling does not shadow it."""
    cfg = _preview_model_file_config(explicit_fake=False, conditional=False, action_dim=1088, steps=8, lr=0.2)
    assert cfg["sampling"]["generated"] == "components.preview_pred"
    assert "fake" not in cfg["adversarial"]

    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "generated"
    assert trainer._generator_probe._output_path == "generated"
    assert "preview_pred" not in trainer._generator_probe._components

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(8):
            trainer.update()

    assert [w for w in caught if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_recorded == 8
    assert trainer.opt_g.probe_consumptions >= 1
    assert trainer.opt_g.state_dict()["unified_v20_equil"]["ema_func_gain"] < 1.0
    assert trainer.graph.models["preview_pred"].train_calls == 0


def test_standard_gan_without_custom_sampling_keeps_generated_binding():
    """Standard GANs without sampling.generated keep probing 'generated' identically."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 4, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 4}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_UnconditionalActionGenerator),
                "args": {"z_dim": 4, "action_dim": 4, "hidden_dim": 16},
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": _factory(_ActionCritic),
                "args": {"action_dim": 4, "hidden_dim": 16},
                "inputs": {"candidate": "candidate"},
            },
        },
        "training": {"steps": 6, "batch_size": 8, "seed": 5, "device": "cpu", "precision": "float32"},
    })
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "generated"
    assert trainer._generator_probe._output_path == "generated"
    for _ in range(4):
        trainer.update()
    assert trainer._generator_probe_recorded == 4
    assert trainer.opt_g.probe_consumptions >= 1
    assert trainer._generator_probe_warned is False


def test_multi_critic_skips_zero_generator_weight_term_for_probe_binding():
    """When primary adversarial term has generator_weight=0, bind probe to active generator term."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 4, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 4}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_UnconditionalActionGenerator),
                "args": {"z_dim": 4, "action_dim": 4, "hidden_dim": 12},
                "inputs": {"z": "latent"},
            },
            "branch_b": {
                "factory": _factory(_UnconditionalActionGenerator),
                "args": {"z_dim": 4, "action_dim": 4, "hidden_dim": 12},
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": _factory(_ActionCritic),
                "args": {"action_dim": 4, "hidden_dim": 12},
                "inputs": {"candidate": "candidate"},
            },
            "aux_critic": {
                "factory": _factory(_ActionCritic),
                "args": {"action_dim": 4, "hidden_dim": 12},
                "inputs": {"candidate": "candidate"},
            },
        },
        "adversarial": {
            "id": "primary_frozen_g",
            "weight": 1.0,
            "critic_weight": 1.0,
            "generator_weight": 0.0,
            "fake": "generated",
        },
        "adversarial_terms": [{
            "id": "active_b",
            "component": "aux_critic",
            "weight": 1.0,
            "critic_weight": 1.0,
            "generator_weight": 1.0,
            "real": "batch.real",
            "fake": "components.branch_b",
            "inputs": {"candidate": "candidate"},
            "penalty": False,
        }],
        "training": {"steps": 3, "batch_size": 8, "seed": 9, "device": "cpu", "precision": "float32"},
    })
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.branch_b"
    assert trainer._generator_probe._output_path == "components.branch_b"
    branch_b_ids = {id(p) for p in trainer.graph.models["branch_b"].parameters() if p.requires_grad}
    assert trainer.opt_g._gen_param_ids == branch_b_ids
    trainer.update()
    assert trainer._generator_probe_recorded == 1
    assert trainer.opt_g.probe_consumptions >= 1


@pytest.mark.parametrize("mode", ["dict_meta", "tuple_meta", "list_multi", "dict_multi"])
def test_structured_adversarial_fake_outputs_tuple_list_dict_and_multi_tensor(mode: str):
    """Probe captures and replays dict/tuple/list/multi-tensor adversarial fake outputs cleanly."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 8, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_ConditionalActionGenerator),
                "args": {"z_dim": 8, "cond_dim": 4, "action_dim": 8, "hidden_dim": 16},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "adapter": {
                "factory": _factory(_TwoHeadAdapter),
                "args": {"in_dim": 8, "mode": mode},
                "inputs": {"x": "generated", "row_id": "batch.row_id"},
            },
            "discriminator": {
                "factory": _factory(_StructuredCritic),
                "args": {"dim": 8, "hidden_dim": 16},
                "inputs": {"candidate": "candidate"},
            },
        },
        "adversarial": {"fake": "components.adapter"},
        "gradient_penalty": {"coeff": 0.0},
        "training": {"steps": 3, "batch_size": 8, "seed": 13, "device": "cpu", "precision": "float32"},
    })
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.adapter"

    batch = trainer.batch()
    z, _ = trainer.prior.sample(8, generator=trainer.streams["prior"])
    trainer.graph.train()
    trainer.graph.generate(z, batch, prior=trainer.prior)
    assert trainer._generator_probe_recorded == 1
    cache = trainer.opt_d.record._g_probe_cache
    assert cache is not None
    probe_mod, p_args, p_kwargs, y_pre = cache
    expected_dim = 12 if mode in ("list_multi", "dict_multi") else 8
    assert y_pre.shape[1] == expected_dim

    with torch.no_grad():
        y_replay = probe_mod(*p_args, **p_kwargs)
    torch.testing.assert_close(y_replay.float(), y_pre, atol=1e-5, rtol=1e-5)

    # For multi-output containers, perturbing the secondary head must also change the replayed probe.
    if mode in ("list_multi", "dict_multi"):
        with torch.no_grad():
            trainer.graph.models["adapter"].head_b.weight.add_(0.5)
            y_pert = probe_mod(*p_args, **p_kwargs)
            trainer.graph.models["adapter"].head_b.weight.sub_(0.5)
        assert not torch.allclose(y_pert.float(), y_pre, atol=1e-4)

    # Also verify full trainer.update() consumes the probe cleanly without warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            trainer.update()
    assert [w for w in caught if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_recorded == 4
    assert trainer.opt_g.probe_consumptions >= 1


def test_dotted_subpath_into_dict_adversarial_fake():
    """Dotted sub-paths like components.adapter.pred bind and probe cleanly."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 8, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_ConditionalActionGenerator),
                "args": {"z_dim": 8, "cond_dim": 4, "action_dim": 8, "hidden_dim": 16},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "adapter": {
                "factory": _factory(_TwoHeadAdapter),
                "args": {"in_dim": 8, "mode": "dict_meta"},
                "inputs": {"x": "generated", "row_id": "batch.row_id"},
            },
            "discriminator": {
                "factory": _factory(_ActionCritic),
                "args": {"action_dim": 8, "hidden_dim": 16},
                "inputs": {"candidate": "candidate"},
            },
        },
        "adversarial": {"fake": "components.adapter.pred"},
        "training": {"steps": 3, "batch_size": 8, "seed": 15, "device": "cpu", "precision": "float32"},
    })
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.adapter.pred"
    for _ in range(3):
        trainer.update()
    assert trainer._generator_probe_recorded == 3
    assert trainer.opt_g.probe_consumptions >= 1


def test_silent_probe_warning_emitted_once_when_output_detached():
    """Detached probe outputs warn once after GENERATOR_PROBE_SILENT_WARN_STEPS training captures."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 8, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_ConditionalActionGenerator),
                "args": {"z_dim": 8, "cond_dim": 4, "action_dim": 8, "hidden_dim": 16},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "detached_fake": {
                "factory": _factory(_DetachingAdversarialWrapper),
                "args": {"action_dim": 8},
                "inputs": {"x": "generated"},
                "trainable": False,
            },
            "discriminator": {
                "factory": _factory(_ConditionalActionCritic),
                "args": {"action_dim": 8, "cond_dim": 4, "hidden_dim": 16},
                "inputs": {"candidate": "candidate", "condition": "batch.condition"},
            },
        },
        "adversarial": {"fake": "components.detached_fake"},
        "objectives": [{
            "id": "recon",
            "factory": "mse",
            "weight": 1.0,
            "inputs": {"input": "generated", "target": "batch.real"},
            "detach": ["target"],
        }],
        "training": {
            "steps": GENERATOR_PROBE_SILENT_WARN_STEPS + 4,
            "batch_size": 8,
            "seed": 19,
            "device": "cpu",
            "precision": "float32",
        },
    })
    # Disable direction_blend so trainer.update() runs full training steps even when adversarial fake is detached.
    cfg["recipe"]["constraint_geometry_mode"] = "none"
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.detached_fake"

    # no_grad and eval() draws must NOT count as missed training captures or warn.
    batch = trainer.batch()
    z, _ = trainer.prior.sample(8, generator=trainer.streams["prior"])
    with warnings.catch_warnings(record=True) as caught_quiet:
        warnings.simplefilter("always")
        with torch.no_grad():
            for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
                trainer.graph.generate(z, batch, prior=trainer.prior)
        trainer.graph.eval()
        for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
            trainer.graph.generate(z, batch, prior=trainer.prior)
        trainer.graph.train()
    assert [w for w in caught_quiet if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_missed == 0

    # First N-1 training steps do not warn yet.
    with warnings.catch_warnings(record=True) as caught_before:
        warnings.simplefilter("always")
        for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS - 1):
            trainer.update()
    assert [w for w in caught_before if "Generator secant probe" in str(w.message)] == []
    assert trainer._generator_probe_warned is False
    assert trainer._generator_probe_recorded == 0
    assert trainer._generator_probe_missed == GENERATOR_PROBE_SILENT_WARN_STEPS - 1

    # Step N emits exactly one clear RuntimeWarning; subsequent steps stay rate-limited (no repeats).
    with warnings.catch_warnings(record=True) as caught_after:
        warnings.simplefilter("always")
        for _ in range(4):
            trainer.update()
    probe_warnings = [
        w for w in caught_after
        if issubclass(w.category, RuntimeWarning) and "Generator secant probe" in str(w.message)
    ]
    assert len(probe_warnings) == 1
    msg = str(probe_warnings[0].message)
    assert "unified_v20" in msg
    assert "components.detached_fake" in msg
    assert "requires_grad=False" in msg
    assert trainer._generator_probe_recorded == 0
    assert trainer._generator_probe_warned is True
    assert trainer._generator_probe_missed == GENERATOR_PROBE_SILENT_WARN_STEPS + 3


def test_silent_probe_warning_during_full_unified_v20_steps_with_invalid_1d_output():
    """Full default unified_v20 trainer.update() warns once when adversarial fake has ndim < 2."""
    cfg = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 8, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_UnconditionalActionGenerator),
                "args": {"z_dim": 8, "action_dim": 8, "hidden_dim": 16},
                "inputs": {"z": "latent"},
            },
            "scalar_1d": {
                "factory": _factory(_Scalar1DAdapter),
                "inputs": {"x": "generated"},
                "trainable": False,
            },
            "discriminator": {
                "factory": _factory(_Scalar1DCritic),
                "args": {"hidden_dim": 16},
                "inputs": {"candidate": "candidate"},
            },
        },
        "adversarial": {"real": "batch.scalar_real", "fake": "components.scalar_1d"},
        "gradient_penalty": {"coeff": 0.0},
        "training": {
            "steps": GENERATOR_PROBE_SILENT_WARN_STEPS + 2,
            "batch_size": 8,
            "seed": 23,
            "device": "cpu",
            "precision": "float32",
        },
    })
    trainer = ReferenceTrainer(cfg)
    assert trainer._generator_probe_path == "components.scalar_1d"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
            trainer.update()
    probe_warnings = [
        w for w in caught
        if issubclass(w.category, RuntimeWarning) and "Generator secant probe" in str(w.message)
    ]
    assert len(probe_warnings) == 1
    assert "ndim >= 2" in str(probe_warnings[0].message)
    assert trainer._generator_probe_recorded == 0
    assert trainer._generator_probe_warned is True


def test_silent_probe_warning_for_detached_dict_frozen_params_and_fwad_skip():
    """Verify silent-probe warning on detached dict and frozen params, and zero false warning on fwAD."""
    # 1. Detached dict output warns once with a clear container message.
    cfg_dict = resolve_config({
        "defaults": "particlegan:unified_v20",
        "data": {"factory": _factory(_ActionData), "args": {"action_dim": 8, "cond_dim": 4}},
        "prior": {"kind": "gaussian", "args": {"z_dim": 8}},
        "prior_regularizer": {"weight": 0.0},
        "components": {
            "generator": {
                "factory": _factory(_ConditionalActionGenerator),
                "args": {"z_dim": 8, "cond_dim": 4, "action_dim": 8, "hidden_dim": 16},
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "detached_dict": {
                "factory": _factory(_DetachedDictWrapper),
                "args": {"action_dim": 8},
                "inputs": {"x": "generated"},
                "trainable": False,
            },
            "discriminator": {
                "factory": _factory(_StructuredCritic),
                "args": {"dim": 8, "hidden_dim": 16},
                "inputs": {"candidate": "candidate"},
            },
        },
        "adversarial": {"fake": "components.detached_dict"},
        "training": {"steps": 2, "batch_size": 8, "seed": 21, "device": "cpu", "precision": "float32"},
    })
    trainer_dict = ReferenceTrainer(cfg_dict)
    batch = trainer_dict.batch()
    z, _ = trainer_dict.prior.sample(8, generator=trainer_dict.streams["prior"])
    trainer_dict.graph.train()
    with warnings.catch_warnings(record=True) as caught_dict:
        warnings.simplefilter("always")
        for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
            trainer_dict.graph.generate(z, batch, prior=trainer_dict.prior)
    dict_warns = [w for w in caught_dict if "Generator secant probe" in str(w.message)]
    assert len(dict_warns) == 1
    assert "requires_grad=False" in str(dict_warns[0].message)

    # 2. fwAD dual forward passes must NOT increment missed counter or warn.
    cfg_std = _preview_model_file_config(explicit_fake=True, conditional=True, steps=2)
    trainer_fwad = ReferenceTrainer(cfg_std)
    batch_f = trainer_fwad.batch()
    z_f, _ = trainer_fwad.prior.sample(16, generator=trainer_fwad.streams["prior"])
    trainer_fwad.graph.train()
    with warnings.catch_warnings(record=True) as caught_fwad:
        warnings.simplefilter("always")
        with fwAD.dual_level():
            z_dual = fwAD.make_dual(z_f, torch.ones_like(z_f))
            for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
                trainer_fwad.graph.generate(z_dual, batch_f, prior=trainer_fwad.prior)
    assert [w for w in caught_fwad if "Generator secant probe" in str(w.message)] == []
    assert trainer_fwad._generator_probe_missed == 0

    # 3. Temporarily frozen generator parameters emit a once-per-run warning if never recorded.
    for p in trainer_fwad._generator_probe_params:
        p.requires_grad_(False)
    with warnings.catch_warnings(record=True) as caught_frozen:
        warnings.simplefilter("always")
        for _ in range(GENERATOR_PROBE_SILENT_WARN_STEPS + 2):
            trainer_fwad.graph.generate(z_f, batch_f, prior=trainer_fwad.prior)
    frozen_warns = [w for w in caught_frozen if "Generator secant probe" in str(w.message)]
    assert len(frozen_warns) == 1
    assert "no trainable generator parameters" in str(frozen_warns[0].message)
