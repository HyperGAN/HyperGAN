"""CUDA tests (cuda:0) for objective-program cache reuse, zero-weight G-term skipping,
fused primal SDPA inside critic_penalty_context, and Transformer BF16 fallback.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

import particlegan.training as pg_training
from hypergan.config import resolve_config
from hypergan.model_file import lower
from hypergan.particlegan_runtime import critic_penalty_context
from hypergan.training import (
    ReferenceTrainer,
    _pg_uses_bf16_autocast,
    _pg_uses_channels_last,
)


@pytest.fixture(autouse=True)
def _require_bf16_cuda():
    assert torch.cuda.is_available(), "CUDA tests require a CUDA GPU"
    assert torch.cuda.is_bf16_supported(including_emulation=False), "BF16 tests require native BF16 GPU"


class _CudaCondData:
    resume_stateless = True

    def __call__(self, batch_size, *, generator):
        real = torch.randn(batch_size, 16, generator=generator)
        tokens = torch.randn(batch_size, 64, 192, generator=generator)
        wrong = torch.randn(batch_size, 16, generator=generator)
        return {"real": real, "tokens": tokens, "wrong": wrong}


class _CudaTokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(192, 192)
        self.calls = 0

    def forward(self, tokens):
        self.calls += 1
        return self.proj(tokens)


class _CudaCondTransformerGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.z_proj = nn.Linear(16, 192)
        self.fc1 = nn.Linear(192, 384)
        self.fc2 = nn.Linear(384, 16)
        self.calls = 0

    def forward(self, z, ctx):
        self.calls += 1
        h = self.z_proj(z) + ctx.mean(dim=1)
        return self.fc2(F.gelu(self.fc1(h)))


class _CudaCondAttentionCritic(nn.Module):
    """Conditional critic with primal-only conditioning self-attention + dual candidate head."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(192, 192 * 3, bias=False)
        self.out_proj = nn.Linear(192, 192)
        self.cand_proj = nn.Linear(16, 192)
        self.head = nn.Sequential(nn.Linear(192, 384), nn.GELU(), nn.Linear(384, 1))
        self.calls = 0

    def forward(self, candidate, ctx):
        self.calls += 1
        b, n, d = ctx.shape
        q, k, v = self.qkv(ctx).reshape(b, n, 3, 6, d // 6).permute(2, 0, 3, 1, 4).unbind(0)
        # Primal-only conditioning attention (must use Flash/MemEfficient, NOT SDPBackend.MATH!)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        pooled = self.out_proj(attn).mean(dim=1)
        # Candidate-dependent dual cross-attention over 4 tokens
        cq = self.cand_proj(candidate).reshape(b, 6, 1, d // 6)
        ck = attn[:, :4, :].reshape(b, 4, 6, d // 6).transpose(1, 2)
        cv = ck
        cross = F.scaled_dot_product_attention(cq, ck, cv).reshape(b, d)
        return self.head(pooled + cross)


class _SimpleAttnCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(16, 64)
        self.qkv = nn.Linear(64, 192, bias=False)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        # Expand to (B, 8, 64) token sequence for SDPA
        h = self.in_proj(x).unsqueeze(1).expand(-1, 8, -1)
        q, k, v = self.qkv(h).reshape(x.size(0), 8, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.size(0), 8, 64)
        return self.head(out.mean(dim=1))


class _SimpleVecData:
    resume_stateless = True

    def __call__(self, batch_size, *, generator):
        return {"real": torch.randn(batch_size, 16, generator=generator)}


class _SimpleVecGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 16)

    def forward(self, x):
        return self.net(x)


def test_critic_penalty_context_keeps_fused_sdpa_for_primal_and_handles_dual_cuda():
    """Inside `critic_penalty_context()` on cuda:0:
    1. Primal-only BF16 SDPA uses Flash/MemEfficient attention (not Math fallback).
    2. Dual-tensor SDPA and MHA run cleanly with finite reverse-mode gradients in FP32 and BF16."""
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. Verify primal-only SDPA inside critic_penalty_context() hits Flash/MemEfficient on CUDA
    q = torch.randn(2, 6, 256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 6, 256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 6, 256, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    # Warmup once
    with critic_penalty_context():
        F.scaled_dot_product_attention(q, k, v).float().sum().backward()
    q.grad = k.grad = v.grad = None

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        with critic_penalty_context():
            out = F.scaled_dot_product_attention(q, k, v)
            out.float().sum().backward()
    keys = {e.key for e in prof.key_averages()}
    used_fused = any(
        "flash_attention" in name.lower() or "efficient_attention" in name.lower()
        for name in keys
    )
    assert used_fused, f"Expected fused Flash/MemEfficient SDPA inside critic_penalty_context(), saw: {sorted(keys)}"

    # 2. Verify dual-tensor SDPA + MHA work under critic_penalty_context() in FP32 and BF16 autocast
    for use_autocast in (False, True):
        mha = nn.MultiheadAttention(64, 4, batch_first=True).to(dev)
        x = torch.randn(2, 16, 64, device=dev)
        u = torch.randn_like(x)
        ctx_ac = torch.autocast("cuda", dtype=torch.bfloat16) if use_autocast else torch.autocast("cuda", enabled=False)
        with ctx_ac, critic_penalty_context(), fwAD.dual_level():
            xd = fwAD.make_dual(x, u)
            yd, _ = mha(xd, xd, xd, need_weights=False)
            _, jvp = fwAD.unpack_dual(yd)
        jvp.float().square().mean().backward()
        assert mha.in_proj_weight.grad is not None and torch.isfinite(mha.in_proj_weight.grad).all()
        assert mha.in_proj_weight.grad.abs().max().item() > 0.0


def test_conditional_attention_critic_unified_v20_cuda_cache_reuse_and_mismatch_skip():
    """End-to-end CUDA test matching `unjev/sm` structure (`unified_v20`, `bf16_channels_last`,
    `fake='generator'`, `mismatch` term with `generator_weight=0.0`, conditional attention critic)."""
    spec = {
        "format": "hypergan-model/1",
        "name": "test/cuda-cond-attn-v20",
        "defaults": "particlegan:unified_v20",
        "data": {"factory": f"{__name__}:_CudaCondData"},
        "prior": {"kind": "particles", "z_dim": 16, "num_particles": 32, "initialization_seed": 2},
        "networks": {
            "encoder": {
                "role": "auxiliary",
                "trainable": False,
                "inputs": {"tokens": "batch.tokens"},
                "module": f"{__name__}:_CudaTokenEncoder",
            },
            "generator": {
                "role": "generator",
                "inputs": {"z": "latent", "ctx": "encoder"},
                "module": f"{__name__}:_CudaCondTransformerGenerator",
            },
            "discriminator": {
                "role": "critic",
                "inputs": {"candidate": "candidate", "ctx": "encoder"},
                "module": f"{__name__}:_CudaCondAttentionCritic",
            },
        },
        "losses": [
            {
                "type": "adversarial",
                "critic": "discriminator",
                "weight": 1.0,
                "penalty": 1.0,
                "real": "batch.real",
                "fake": "generator",
            },
            {
                "type": "adversarial",
                "id": "mismatch",
                "critic": "discriminator",
                "critic_weight": 0.5,
                "generator_weight": 0.0,
                "penalty": 0.0,
                "real": "batch.real",
                "fake": "batch.wrong",
            },
            {"type": "prior"},
        ],
        "train": {
            "steps": 3,
            "batch_size": 8,
            "seed": 7,
            "device": "cuda:0",
            "precision": "bf16_channels_last",
            "initialization": "constructor",
        },
    }
    trainer = ReferenceTrainer(resolve_config(lower(spec)))
    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]

    for step_idx in range(3):
        enc_start = enc.calls
        gen_start = gen.calls
        d_calls = {}
        orig_draw = trainer._draw
        orig_d_step = trainer.opt_d.step
        orig_g_step = trainer.opt_g.step

        def _mark_draw(*args, _orig=orig_draw, **kwargs):
            res = _orig(*args, **kwargs)
            d_calls["enc_after_draw"] = enc.calls
            d_calls["gen_after_draw"] = gen.calls
            return res

        def _mark_d(*args, _orig=orig_d_step, **kwargs):
            res = _orig(*args, **kwargs)
            d_calls["disc_after_d"] = disc.calls
            return res

        def _mark_g(*args, _orig=orig_g_step, **kwargs):
            d_calls["enc_before_g_step"] = enc.calls
            d_calls["gen_before_g_step"] = gen.calls
            d_calls["disc_before_g_step"] = disc.calls
            return _orig(*args, **kwargs)

        trainer._draw = _mark_draw
        trainer.opt_d.step = _mark_d
        trainer.opt_g.step = _mark_g
        try:
            row, _ = trainer.update()
        finally:
            trainer._draw = orig_draw
            trainer.opt_d.step = orig_d_step
            trainer.opt_g.step = orig_g_step

        # Zero re-execution of encoder/generator between _draw() and opt_g.step() on every step
        assert d_calls["enc_before_g_step"] == d_calls["enc_after_draw"]
        assert d_calls["gen_before_g_step"] == d_calls["gen_after_draw"]
        # After step-1 one-time probe baseline check, draw executes encoder & generator 1x
        if step_idx >= 1:
            assert d_calls["enc_before_g_step"] - enc_start == 1
            assert d_calls["gen_before_g_step"] - gen_start == 1
        # Only the active adversarial term scores fake+real in G phase (2 calls, not 4!)
        assert d_calls["disc_before_g_step"] - d_calls["disc_after_d"] == 2
        assert all(math.isfinite(row[k]) for k in ("d_loss", "g_loss", "gradient_penalty"))


def test_legacy_create_graph_penalty_attention_critic_succeeds_on_cuda():
    """Legacy `create_graph=True` penalties (defaults='hypergan' / ka2) still receive
    scoped `SDPBackend.MATH` via `invoke_critic_penalty` so attention critics work on CUDA."""
    cfg = resolve_config(
        {
            "data": {"factory": f"{__name__}:_SimpleVecData", "args": {}},
            "components": {
                "generator": {"factory": f"{__name__}:_SimpleVecGen", "inputs": {"x": "latent"}},
                "discriminator": {"factory": f"{__name__}:_SimpleAttnCritic", "inputs": {"x": "candidate"}},
            },
            "gradient_penalty": {"kappa": 0.01, "lazy_k": 1},
            "training": {"steps": 2, "batch_size": 8, "seed": 11, "device": "cuda:0"},
            "prior": {"args": {"num_particles": 16, "z_dim": 8}},
        }
    )
    trainer = ReferenceTrainer(cfg)
    row, _ = trainer.update()
    assert math.isfinite(row["d_loss"])
    assert math.isfinite(row["g_loss"])
    assert math.isfinite(row["gradient_penalty"])
    assert row["gradient_penalty"] > 0.0


def test_pg_uses_bf16_autocast_fallback_real_cuda_modules(monkeypatch):
    """Fallback `_pg_uses_bf16_autocast` on real `cuda:0` modules enables BF16 on
    wide Transformer/Linear and Conv2d while keeping channels_last Conv2d-only."""
    dev = torch.device("cuda:0")
    monkeypatch.setattr(pg_training, "uses_bf16_autocast", None, raising=False)
    monkeypatch.setattr(pg_training, "uses_channels_last", None, raising=False)

    conv_mod = nn.Conv2d(3, 64, 3, padding=1).to(dev)
    transformer_mod = _CudaCondTransformerGenerator().to(dev)
    tiny_mlp = nn.Sequential(nn.Linear(16, 64), nn.Linear(64, 16)).to(dev)

    assert _pg_uses_channels_last(conv_mod, "bf16_channels_last") is True
    assert _pg_uses_bf16_autocast(conv_mod, "bf16_channels_last") is True

    assert _pg_uses_channels_last(transformer_mod, "bf16_channels_last") is False
    assert _pg_uses_bf16_autocast(transformer_mod, "bf16_channels_last") is True

    assert _pg_uses_channels_last(tiny_mlp, "bf16_channels_last") is False
    assert _pg_uses_bf16_autocast(tiny_mlp, "bf16_channels_last") is False
