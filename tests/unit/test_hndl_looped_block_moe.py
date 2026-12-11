"""Integration tests for HNDL 0.17.0 higher-order block-level MoE + loop() in HyperGAN."""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch

from hypergan.config import resolve_config
from hypergan.federated.state import (
    FederatedStateSpec,
    apply_delta_to_state,
    apply_trainable_state,
    compute_delta,
    extract_trainable_state,
)
from hypergan.hndl_networks import build_network
from hypergan.training import ReferenceTrainer


class _TinyImageData:
    resume_stateless = True

    def __init__(self, channels: int = 3, side: int = 8) -> None:
        self.channels = channels
        self.side = side

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        real = torch.randn(batch_size, self.channels, self.side, self.side, generator=generator)
        return {"real": real}


def _register_data_fixture() -> str:
    mod_name = "_hypergan_test_hndl_looped_block_moe_data"
    if mod_name not in sys.modules:
        mod = types.ModuleType(mod_name)
        mod.TinyImageData = _TinyImageData  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod
    return mod_name


_G_LOOPED_MOE_ATTN = """
def attn_expert(h):
    return attention(h, 2, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(4, 4), name="attn")

def step_block(h):
    b = moe(attn_expert, h, experts=4, top_k=2, granularity="sample", scoring="sigmoid", name="moe_attn")
    return add(h, b)

h = linear(x, 16 * 16, name="g_stem")
h = reshape(h, 16, 16)
h = loop(step_block, h, steps=3, name="g_loop")
h = linear(h, 12, name="g_rgb")
h = permute(h, 2, 1)
h = reshape(h, 12, 4, 4)
h = pixel_shuffle(h, 2, name="g_up8")
out = tanh(h)
"""

_D_LOOPED_DENSE_MOE_ATTN = """
def d_attn_expert(h):
    return attention(h, 2, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(4, 4), name="attn")

def d_step_block(h):
    b = moe(d_attn_expert, h, experts=3, top_k=3, granularity="sample", scoring="softmax", name="moe_attn")
    return add(h, b)

p = patch_embed(x, 16, 2, name="d_patch")
p = pos_embed(p, 16, name="d_pos")
p = loop(d_step_block, p, steps=2, name="d_loop")
p = pool_tokens(p, mode="mean", name="d_pool")
out = linear(p, 1, name="d_score")
"""

_G_LOOP_IN_MOE = """
def inner_step(h):
    b = attention(h, 2, dropout=0.0, rope=True, spatial_shape=(4, 4), name="attn")
    return add(h, b)

def looped_expert(h):
    return loop(inner_step, h, steps=2, name="exp_loop")

h = linear(x, 16 * 16, name="g_stem")
h = reshape(h, 16, 16)
h = moe(looped_expert, h, experts=3, top_k=2, granularity="sample", scoring="sigmoid", name="g_moe")
h = linear(h, 12, name="g_rgb")
h = permute(h, 2, 1)
h = reshape(h, 12, 4, 4)
h = pixel_shuffle(h, 2, name="g_up8")
out = tanh(h)
"""


def _make_looped_moe_config(*, batch_size: int = 4, seed: int = 17) -> dict[str, Any]:
    mod_name = _register_data_fixture()
    raw = {
        "schema_version": 1,
        "defaults": "particlegan",
        "training": {
            "steps": 10,
            "batch_size": batch_size,
            "device": "cpu",
            "seed": seed,
            "ema": 0.99,
        },
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 8}},
        "components": {
            "generator": {
                "factory": "hndl",
                "inputs": {"x": "latent"},
                "args": {
                    "source": _G_LOOPED_MOE_ATTN,
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 3, 8, 8],
                },
            },
            "discriminator": {
                "factory": "hndl",
                "inputs": {"x": "candidate"},
                "args": {
                    "source": _D_LOOPED_DENSE_MOE_ATTN,
                    "input_shape": ["B", 3, 8, 8],
                    "output_shape": ["B", 1],
                },
            },
        },
        "data": {"factory": f"{mod_name}:TinyImageData", "args": {"channels": 3, "side": 8}},
    }
    return resolve_config(raw)


def test_hndl_looped_block_moe_build_and_composition() -> None:
    """Verify both moe-in-loop and loop-in-moe compile and execute cleanly via HyperGAN."""
    g_moe_in_loop = build_network(
        source=_G_LOOPED_MOE_ATTN,
        input_shape=("B", 8),
        output_shape=("B", 3, 8, 8),
    )
    g_loop_in_moe = build_network(
        source=_G_LOOP_IN_MOE,
        input_shape=("B", 8),
        output_shape=("B", 3, 8, 8),
    )
    d_net = build_network(
        source=_D_LOOPED_DENSE_MOE_ATTN,
        input_shape=("B", 3, 8, 8),
        output_shape=("B", 1),
    )

    z = torch.randn(4, 8)
    fake1 = g_moe_in_loop(z)
    fake2 = g_loop_in_moe(z)
    score = d_net(fake1)

    assert tuple(fake1.shape) == (4, 3, 8, 8)
    assert tuple(fake2.shape) == (4, 3, 8, 8)
    assert tuple(score.shape) == (4, 1)
    assert torch.isfinite(fake1).all()
    assert torch.isfinite(fake2).all()
    assert torch.isfinite(score).all()


def test_hndl_looped_block_moe_particlegan_step_with_fwad_r1() -> None:
    """Verify looped sparse-MoE G + looped dense-MoE D train cleanly with ParticleGAN exact fwAD R1."""
    cfg = _make_looped_moe_config(batch_size=4, seed=23)
    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)

    before = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=False).params

    for _ in range(2):
        metrics, _ = trainer.update()
        assert torch.isfinite(torch.tensor(float(metrics["d_loss"])))
        assert torch.isfinite(torch.tensor(float(metrics["g_loss"])))
        assert torch.isfinite(torch.tensor(float(metrics["gradient_penalty"])))

    after = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=False).params

    g_keys = [k for k in before if "generator" in k]
    d_keys = [k for k in before if "discriminator" in k]
    assert g_keys and d_keys
    assert any(not torch.equal(after[k], before[k]) for k in g_keys), (
        "Expected looped block-MoE generator weights to update"
    )
    assert any(not torch.equal(after[k], before[k]) for k in d_keys), (
        "Expected looped dense block-MoE critic weights to update"
    )


@pytest.mark.parametrize("wire_dtype", ["bfloat16", "float32"])
def test_hndl_looped_block_moe_federated_state_roundtrip(wire_dtype: str) -> None:
    """Verify federated state extraction, delta round-trip, and resume on looped block-MoE networks."""
    cfg = _make_looped_moe_config(batch_size=4, seed=31)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    master.update()
    base = extract_trainable_state(master, spec, include_optimizer=False, include_ema=True)
    apply_trainable_state(worker, spec, base, sync_step=1, sync_optimizer_mode="local", apply_ema=True)
    worker.update()
    after = extract_trainable_state(worker, spec, include_optimizer=False, include_ema=True)

    delta = compute_delta(after, base, spec, wire_dtype=wire_dtype)
    reconstructed = apply_delta_to_state(base, delta, spec)

    probe = ReferenceTrainer(cfg)
    apply_trainable_state(probe, spec, reconstructed, sync_step=2, sync_optimizer_mode="local", apply_ema=True)
    metrics, _ = probe.update()
    assert torch.isfinite(torch.tensor(float(metrics["d_loss"])))
    assert torch.isfinite(torch.tensor(float(metrics["g_loss"])))
