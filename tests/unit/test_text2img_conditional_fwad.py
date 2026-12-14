"""Unit tests for conditional critic penalty forwarding (unified_v20),
sampling-only preview components, and text2img helpers.
"""
from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from hypergan.config import resolve_config
from hypergan.model_file import lower
from hypergan.text2img import RepeatRowLatent, TextImagePairData, _slerp, diff_patchify_qwen35
from hypergan.training import ReferenceTrainer


class _TinyCondData:
    resume_stateless = True

    def __call__(self, batch_size, *, generator, rank=0, world_size=1):
        x = torch.randn(batch_size, 3, 16, 16, generator=generator)
        cond = torch.randn(batch_size, 8, generator=generator)
        return {"real": x, "cond": cond}


class _TinyCondGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(16 + 8, 3 * 16 * 16)

    def forward(self, z, cond):
        return torch.tanh(self.net(torch.cat([z, cond], dim=-1))).reshape(-1, 3, 16, 16)


class _TinyCondCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.img = nn.Linear(3 * 16 * 16, 16)
        self.txt = nn.Linear(8, 16)
        self.out = nn.Linear(32, 1)

    def forward(self, candidate, cond):
        assert candidate.shape[0] == cond.shape[0], f"Batch mismatch {candidate.shape[0]} vs {cond.shape[0]}"
        h = torch.cat([torch.nn.functional.gelu(self.img(candidate.flatten(1))), self.txt(cond)], dim=-1)
        return self.out(h)


class _ZeroParamCond(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("v", torch.ones(1, 8))

    def forward(self, latent):
        return self.v.to(latent.device, latent.dtype).expand(latent.shape[0], -1)


def test_diff_patchify_shape_and_grad():
    x = torch.randn(2, 3, 64, 64, requires_grad=True)
    pv, thw = diff_patchify_qwen35(x)
    assert pv.shape == (2 * 16, 3 * 2 * 16 * 16)
    assert thw.tolist() == [[1, 4, 4], [1, 4, 4]]
    pv.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_color_derangement_bijection():
    colors = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3])
    classes = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    perm = TextImagePairData._color_derangement(colors, classes)
    assert sorted(perm.tolist()) == list(range(len(colors)))
    assert (colors[perm] != colors).all()


def test_slerp_and_repeat_row_latent():
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = torch.tensor([[0.0, 1.0, 0.0]])
    mid = _slerp(a, b, 0.5)
    assert torch.allclose(mid, torch.tensor([[0.70710677, 0.70710677, 0.0]]), atol=1e-5)
    rep = RepeatRowLatent(cols=4)
    z = torch.arange(16, dtype=torch.float32).unsqueeze(-1)
    out = rep(z)
    assert out.squeeze(-1).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]


def test_conditional_critic_penalty_and_sampling_only_preview_components():
    spec = {
        "format": "hypergan-model/1",
        "name": "tiny-cond-v20",
        "defaults": "particlegan",
        "data": {"factory": f"{__name__}:_TinyCondData"},
        "prior": {"kind": "particles", "z_dim": 16, "num_particles": 32, "initialization_seed": 1},
        "networks": {
            "generator": {
                "role": "generator",
                "inputs": {"z": "latent", "cond": "batch.cond"},
                "module": f"{__name__}:_TinyCondGen",
            },
            "probe_cond": {
                "role": "auxiliary",
                "trainable": False,
                "inputs": {"latent": "latent"},
                "module": f"{__name__}:_ZeroParamCond",
            },
            "gen_probe": {
                "role": "auxiliary",
                "inputs": {"z": "latent", "cond": "probe_cond"},
                "reuse": "generator",
            },
            "discriminator": {
                "role": "critic",
                "inputs": {"candidate": "candidate", "cond": "batch.cond"},
                "module": f"{__name__}:_TinyCondCritic",
            },
        },
        "losses": [
            {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
            {"type": "prior"},
        ],
        "sampling": {
            "count": 4,
            "seed": 1,
            "views": {"probe": "gen_probe"},
        },
        "train": {
            "steps": 4,
            "batch_size": 8,
            "seed": 0,
            "device": "cpu",
            "precision": "float32",
            "initialization": "constructor",
            "data_rng_device": "cpu",
        },
    }
    cfg = resolve_config(lower(spec))
    trainer = ReferenceTrainer(cfg)
    metrics, _ = trainer.update()
    assert torch.isfinite(torch.tensor(metrics["d_loss"]))
    assert torch.isfinite(torch.tensor(metrics["g_loss"]))
    assert torch.isfinite(torch.tensor(metrics["gradient_penalty"]))

    # Trainable sampling-only component must still be rejected.
    bad = copy.deepcopy(spec)
    bad["networks"]["probe_cond"]["trainable"] = True
    with pytest.raises(ValueError, match="only used for sampling previews"):
        resolve_config(lower(bad))
