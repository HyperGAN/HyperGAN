"""Unit tests for objective-program cache reuse, zero-weight G-term skipping,
penalty SDPA scoping, and BF16 autocast fallback alignment.
"""
from __future__ import annotations

from dataclasses import replace
import functools
import math
from types import SimpleNamespace

import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

import particlegan.training as pg_training
from hypergan.config import resolve_config
from hypergan.model_file import lower
from hypergan.particlegan_runtime import (
    _penalty_needs_math_sdpa,
    critic_penalty_context,
)
from hypergan.training import (
    ReferenceTrainer,
    _pg_uses_bf16_autocast,
    _pg_uses_channels_last,
)


class _CondData:
    resume_stateless = True

    def __call__(self, batch_size, *, generator):
        real = torch.randn(batch_size, 4, generator=generator)
        cond = torch.randn(batch_size, 4, generator=generator)
        wrong = torch.randn(batch_size, 4, generator=generator)
        return {"real": real, "cond": cond, "wrong": wrong}


class _CountingFrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.calls = 0

    def forward(self, cond):
        self.calls += 1
        return self.proj(cond)


class _CountingCondGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 4)
        self.calls = 0

    def forward(self, z, feat):
        self.calls += 1
        return self.net(torch.cat([z, feat], dim=-1))


class _StochasticCondGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 4)
        self.calls = 0
        self.outputs = []

    def forward(self, z, feat):
        self.calls += 1
        out = self.net(torch.cat([z, feat], dim=-1)) + 0.1 * torch.randn_like(feat)
        self.outputs.append(out.detach().clone())
        return out


class _CountingCondCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(8, 1)
        self.calls = 0
        self.seen_candidates = []

    def forward(self, candidate, feat):
        self.calls += 1
        self.seen_candidates.append(candidate.detach().clone())
        return self.net(torch.cat([candidate, feat], dim=-1))


class _TrainableRealEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 4)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.net(x)


class _SimpleGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 4)

    def forward(self, x):
        return self.net(x)


class _SimpleCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 1)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.net(x)


@pytest.fixture(autouse=True)
def _one_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def _cond_model_cfg(
    *,
    phase_draws: str = "shared",
    gen_cls: str = "_CountingCondGenerator",
    include_mismatch: bool = False,
    separate_mismatch_critic: bool = False,
    defaults: str = "hypergan",
):
    networks = {
        "encoder": {
            "role": "auxiliary",
            "trainable": False,
            "inputs": {"cond": "batch.cond"},
            "module": f"{__name__}:_CountingFrozenEncoder",
        },
        "generator": {
            "role": "generator",
            "inputs": {"z": "latent", "feat": "encoder"},
            "module": f"{__name__}:{gen_cls}",
        },
        "discriminator": {
            "role": "critic",
            "inputs": {"candidate": "candidate", "feat": "encoder"},
            "module": f"{__name__}:_CountingCondCritic",
        },
    }
    losses = [
        {
            "type": "adversarial",
            "critic": "discriminator",
            "weight": 1.0,
            "penalty": 1.0,
            "real": "batch.real",
            "fake": "generator",
        },
    ]
    if include_mismatch:
        critic_name = "mismatch_critic" if separate_mismatch_critic else "discriminator"
        if separate_mismatch_critic:
            networks["mismatch_critic"] = {
                "role": "critic",
                "inputs": {"candidate": "candidate", "feat": "encoder"},
                "module": f"{__name__}:_CountingCondCritic",
            }
        losses.append(
            {
                "type": "adversarial",
                "id": "mismatch",
                "critic": critic_name,
                "critic_weight": 0.5,
                "generator_weight": 0.0,
                "penalty": 0.0,
                "real": "batch.real",
                "fake": "batch.wrong",
            }
        )
    losses.append({"type": "prior"})
    spec = {
        "format": "hypergan-model/1",
        "name": "test/cond-perf",
        "defaults": defaults,
        "data": {"factory": f"{__name__}:_CondData"},
        "prior": {"kind": "particles", "z_dim": 4, "num_particles": 16, "initialization_seed": 2},
        "networks": networks,
        "losses": losses,
        "train": {
            "steps": 2,
            "batch_size": 8,
            "seed": 5,
            "device": "cpu",
            "precision": "float32",
            "phase_draws": phase_draws,
            "initialization": "constructor",
        },
    }
    return resolve_config(lower(spec))


# ---------------------------------------------------------------------------
# Fix 1: Critic-phase detached component sample cache reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase_draws,expected_calls", [("shared", 1), ("independent", 2)])
def test_critic_detached_component_fake_reuses_draw_cache(phase_draws, expected_calls):
    """Explicit `fake = "generator"` compiles to `components.generator` and must
    reuse the draw cache in critic phase instead of re-executing encoder + generator."""
    cfg = _cond_model_cfg(phase_draws=phase_draws, include_mismatch=False)
    trainer = ReferenceTrainer(cfg)
    term = trainer.program.adversarial_terms[0]
    assert term.critic_phase.fake.path == "components.generator"
    assert term.critic_phase.fake.detach_sample is True
    assert term.critic_phase.fake.use_draw_cache is False

    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]
    gen_before = [p.detach().clone() for p in gen.parameters()]
    disc_before = [p.detach().clone() for p in disc.parameters()]

    row, _ = trainer.update()
    assert enc.calls == expected_calls
    assert gen.calls == expected_calls
    assert math.isfinite(row["d_loss"]) and math.isfinite(row["g_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(gen_before, gen.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(disc_before, disc.parameters()))


def test_critic_detached_stochastic_generator_matches_draw_output():
    """With shared draws, critic must score the exact same stochastic generator output
    produced by `_draw()`, without triggering a second stochastic forward."""
    cfg = _cond_model_cfg(phase_draws="shared", gen_cls="_StochasticCondGenerator")
    trainer = ReferenceTrainer(cfg)
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]
    enc = trainer.graph.models["encoder"]

    trainer.update()
    assert enc.calls == 1
    assert gen.calls == 1
    assert len(gen.outputs) == 1
    # disc.seen_candidates[0] is critic real, [1] is critic fake
    assert torch.equal(disc.seen_candidates[1], gen.outputs[0])


def test_critic_attached_real_component_sample_keeps_private_cache():
    """Attached critic-phase real component samples (`detach_sample=False`) must still
    use a private cache so critic backward never frees activations needed in G-step."""
    cfg = resolve_config(
        {
            "data": {"factory": f"{__name__}:_CondData", "args": {}},
            "components": {
                "generator": {"factory": f"{__name__}:_SimpleGenerator", "inputs": {"x": "latent"}},
                "discriminator": {"factory": f"{__name__}:_SimpleCritic", "inputs": {"x": "candidate"}},
                "real_enc": {"factory": f"{__name__}:_TrainableRealEncoder", "inputs": {"x": "batch.real"}},
            },
            "objectives": [
                {
                    "factory": "mse",
                    "weight": 0.25,
                    "inputs": {"input": "components.real_enc", "target": "batch.real"},
                    "detach": ["target"],
                }
            ],
            "training": {"steps": 2, "batch_size": 8, "seed": 3, "device": "cpu"},
            "prior": {"args": {"num_particles": 16, "z_dim": 4}},
        }
    )
    trainer = ReferenceTrainer(cfg)
    term = trainer.program.adversarial_terms[0]
    attached_real = replace(term.critic_phase.real, path="components.real_enc", detach_sample=False)
    gen_real = replace(term.generator_phase.real, path="components.real_enc", detach_sample=False, detach_score=False)
    trainer.program = replace(
        trainer.program,
        adversarial_terms=(
            replace(
                term,
                critic_phase=replace(term.critic_phase, real=attached_real),
                generator_phase=replace(term.generator_phase, real=gen_real),
            ),
        ),
    )
    real_enc = trainer.graph.models["real_enc"]
    before = [p.detach().clone() for p in real_enc.parameters()]
    row, _ = trainer.update()
    assert math.isfinite(row["d_loss"]) and math.isfinite(row["g_loss"])
    # Private critic cache + live generator cache -> 2 distinct forwards, zero double-free crash
    assert real_enc.calls == 2
    assert any(not torch.equal(a, b) for a, b in zip(before, real_enc.parameters()))


def test_critic_detached_uncomputed_auxiliary_fake_does_not_pollute_draw_cache():
    """An auxiliary fake component not yet computed by `_draw()` must evaluate in
    detached scratch during critic phase so it receives zero D-step grad and does
    not leak a detached tensor into `context['components']` before the G-step."""
    cfg = resolve_config(
        {
            "data": {"factory": f"{__name__}:_CondData", "args": {}},
            "components": {
                "generator": {"factory": f"{__name__}:_SimpleGenerator", "inputs": {"x": "latent"}},
                "discriminator": {"factory": f"{__name__}:_SimpleCritic", "inputs": {"x": "candidate"}},
                "source": {"factory": f"{__name__}:_TrainableRealEncoder", "inputs": {"x": "batch.real"}},
            },
            "adversarial_terms": [
                {"id": "aux", "component": "discriminator", "real": "batch.real", "fake": "components.source"},
            ],
            "training": {"steps": 1, "batch_size": 8, "seed": 9, "device": "cpu"},
            "prior": {"args": {"num_particles": 16, "z_dim": 4}},
        }
    )
    trainer = ReferenceTrainer(cfg)
    source = trainer.graph.models["source"]
    grads_at_d = []
    grads_at_g = []
    orig_d = trainer.opt_d.step
    orig_g = trainer.opt_g.step

    def _d_step(*args, **kwargs):
        grads_at_d.extend(p.grad for p in source.parameters())
        return orig_d(*args, **kwargs)

    def _g_step(*args, **kwargs):
        grads_at_g.extend(None if p.grad is None else p.grad.detach().clone() for p in source.parameters())
        return orig_g(*args, **kwargs)

    trainer.opt_d.step = _d_step
    trainer.opt_g.step = _g_step
    trainer.update()
    assert all(g is None for g in grads_at_d)
    assert any(g is not None and g.abs().sum().item() > 0.0 for g in grads_at_g)


# ---------------------------------------------------------------------------
# Fix 2: Skipping generator_weight == 0.0 adversarial terms in generator phase
# ---------------------------------------------------------------------------


def test_generator_phase_skips_zero_generator_weight_separate_critic():
    """A term with `generator_weight == 0.0` must execute in critic phase only
    and be completely skipped during the generator phase."""
    cfg = _cond_model_cfg(include_mismatch=True, separate_mismatch_critic=True)
    trainer = ReferenceTrainer(cfg)
    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]
    mismatch_critic = trainer.graph.models["mismatch_critic"]

    # Track calls during G-phase specifically by inspecting opt_d.step boundary
    calls_after_d = {}
    orig_d_step = trainer.critic_optimizers["discriminator"].step

    def _mark_d(*args, **kwargs):
        res = orig_d_step(*args, **kwargs)
        calls_after_d["disc"] = disc.calls
        calls_after_d["mismatch"] = mismatch_critic.calls
        return res

    trainer.critic_optimizers["discriminator"].step = _mark_d
    row, _ = trainer.update()

    assert enc.calls == 1
    assert gen.calls == 1
    # Mismatch critic ran exactly real + fake (2 calls) in D phase and 0 calls in G phase!
    assert calls_after_d["mismatch"] == 2
    assert mismatch_critic.calls == 2
    # Primary critic ran in both D phase and G phase (2 calls in G phase: fake + real)
    assert disc.calls == calls_after_d["disc"] + 2
    assert math.isfinite(row["g_adversarial"])
    assert row["g_adversarial_weighted"] == pytest.approx(row["g_adversarial"])


def test_generator_phase_skips_zero_generator_weight_shared_critic_unified_v20():
    """Shared-critic `unjev/sm` topology (`adversarial` wt=1.0 + `mismatch` g_wt=0.0)
    under `particlegan:unified_v20` performs zero critic-phase re-execution of
    encoder/generator and skips `mismatch` in G-step."""
    cfg = _cond_model_cfg(
        include_mismatch=True,
        separate_mismatch_critic=False,
        defaults="particlegan:unified_v20",
    )
    trainer = ReferenceTrainer(cfg)
    enc = trainer.graph.models["encoder"]
    gen = trainer.graph.models["generator"]
    disc = trainer.graph.models["discriminator"]

    for step_idx in range(2):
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
        # After step-1 one-time probe baseline check, draw itself executes encoder & generator 1x
        if step_idx >= 1:
            assert d_calls["enc_before_g_step"] - enc_start == 1
            assert d_calls["gen_before_g_step"] - gen_start == 1
        # In G phase, only the active `adversarial` term scores fake + real (2 calls; NOT 4!)
        assert d_calls["disc_before_g_step"] - d_calls["disc_after_d"] == 2
        assert math.isfinite(row["d_loss"])
        assert math.isfinite(row["g_loss"])
        assert math.isfinite(row["gradient_penalty"])
        assert row["g_adversarial_weighted"] == pytest.approx(row["g_adversarial"])


@pytest.mark.parametrize("defaults", ["hypergan", "particlegan:unified_v20"])
def test_generator_phase_all_zero_generator_weight_multi_term_stays_safe(defaults):
    """When every term in a multi-term program has `generator_weight == 0.0`,
    G-phase still stays valid (including under ConstraintGeometryOptimizer) and skips terms[1:]."""
    cfg = _cond_model_cfg(include_mismatch=True, separate_mismatch_critic=True, defaults=defaults)
    cfg["adversarial"]["generator_weight"] = 0.0
    trainer = ReferenceTrainer(cfg)
    mismatch_critic = trainer.graph.models["mismatch_critic"]

    d_calls = {}
    orig_d_step = trainer.critic_optimizers["discriminator"].step

    def _mark_d(*args, **kwargs):
        res = orig_d_step(*args, **kwargs)
        d_calls["mismatch"] = mismatch_critic.calls
        return res

    trainer.critic_optimizers["discriminator"].step = _mark_d
    row, _ = trainer.update()
    assert mismatch_critic.calls == d_calls["mismatch"] == 2
    assert row["g_adversarial_weighted"] == 0.0
    assert math.isfinite(row["g_loss"])


def test_skipping_zero_weight_g_term_is_mathematically_identical_to_single_term():
    """Adding a zero-weight mismatch term (`critic_weight=0.0, generator_weight=0.0, penalty=0.0`)
    produces bit-identical generator loss and updated generator parameters."""
    cfg_base = _cond_model_cfg(include_mismatch=False, defaults="hypergan")
    cfg_zero = _cond_model_cfg(include_mismatch=True, separate_mismatch_critic=False, defaults="hypergan")
    cfg_zero["adversarial_terms"][0]["critic_weight"] = 0.0

    t_base = ReferenceTrainer(cfg_base)
    t_zero = ReferenceTrainer(cfg_zero)
    row_base, _ = t_base.update()
    row_zero, _ = t_zero.update()

    assert row_zero["g_adversarial"] == row_base["g_adversarial"]
    assert row_zero["g_adversarial_weighted"] == row_base["g_adversarial_weighted"]
    assert row_zero["g_loss"] == row_base["g_loss"]
    for p_b, p_z in zip(
        t_base.graph.models["generator"].parameters(),
        t_zero.graph.models["generator"].parameters(),
    ):
        assert torch.equal(p_b, p_z)


# ---------------------------------------------------------------------------
# Fix 3: Remove blanket SDPBackend.MATH in critic_penalty_context
# ---------------------------------------------------------------------------


def test_critic_penalty_context_does_not_force_math_sdpa_by_default():
    """`critic_penalty_context()` must not force `SDPBackend.MATH` globally unless opted in."""
    if not hasattr(torch.backends, "cuda") or not hasattr(torch.backends.cuda, "flash_sdp_enabled"):
        pytest.skip("SDPA backend flags unavailable on this PyTorch build")

    before = (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
    )
    with critic_penalty_context():
        inside_default = (
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        )
    assert inside_default == before

    with critic_penalty_context(math_sdpa=True):
        assert torch.backends.cuda.math_sdp_enabled() is True
        assert torch.backends.cuda.flash_sdp_enabled() is False
        assert torch.backends.cuda.mem_efficient_sdp_enabled() is False


def test_penalty_needs_math_sdpa_classification():
    """Only legacy double-backprop (`create_graph=True`) penalties opt into `SDPBackend.MATH`."""
    import copy
    from particlegan import get_recipe

    disc = nn.Linear(4, 1)
    for preset, expect_math in (
        ("unified_v20", False),
        ("unified_v11", False),
        ("axiom", False),
        ("ka2", True),
    ):
        recipe = get_recipe(preset)
        ema_disc = copy.deepcopy(disc).eval() if recipe._penalty_options().get("anchor_weight", 0) else None
        opt_d = recipe.make_critic_optimizer(disc, ema_critic=ema_disc)
        pen = recipe.make_critic_penalty(opt_d)
        assert _penalty_needs_math_sdpa(pen) is expect_math, preset

        # Wrapping via `.inner` or `functools.wraps` preserves classification
        class _Wrapper:
            def __init__(self, inner):
                self.inner = inner

        assert _penalty_needs_math_sdpa(_Wrapper(pen)) is expect_math

        @functools.wraps(pen)
        def _wrapped(*args, **kwargs):
            return pen(*args, **kwargs)

        assert _penalty_needs_math_sdpa(_wrapped) is expect_math

    assert _penalty_needs_math_sdpa(lambda c, r, f: r.new_zeros(())) is False


def test_dual_safe_sdpa_exact_jvp_for_dual_q_k_v_and_mask_without_math_kernel():
    """`DualSafeSoftmaxMode` inside `critic_penalty_context()` computes exact JVPs
    and reverse-mode gradients for dual q/k/v/attn_mask without forcing SDPBackend.MATH."""
    torch.manual_seed(17)
    q = torch.randn(2, 2, 6, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 2, 6, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 2, 6, 8, dtype=torch.float64, requires_grad=True)
    m = torch.randn(2, 2, 6, 6, dtype=torch.float64, requires_grad=True)
    uq, uk, uv, um = (torch.randn_like(t) for t in (q, k, v, m))

    # Double-backprop oracle
    def _oracle(q_, k_, v_, m_):
        scale = 1.0 / math.sqrt(q_.size(-1))
        w = torch.softmax(torch.matmul(q_, k_.transpose(-2, -1)) * scale + m_, dim=-1)
        return torch.matmul(w, v_)

    y_ref = _oracle(q, k, v, m)
    # Use a scalar projection to compare full JVP + backward
    w_proj = torch.randn_like(y_ref)
    g_q, g_k, g_v, g_m = torch.autograd.grad((y_ref * w_proj).sum(), (q, k, v, m), create_graph=True)
    jvp_scalar_ref = (g_q * uq).sum() + (g_k * uk).sum() + (g_v * uv).sum() + (g_m * um).sum()
    grads_ref = torch.autograd.grad(jvp_scalar_ref.square(), (q, k, v, m))

    # DualSafeSoftmaxMode under default critic_penalty_context()
    with critic_penalty_context():
        with fwAD.dual_level():
            yd = F.scaled_dot_product_attention(
                fwAD.make_dual(q, uq),
                fwAD.make_dual(k, uk),
                fwAD.make_dual(v, uv),
                attn_mask=fwAD.make_dual(m, um),
            )
            y_fw, jvp_fw = fwAD.unpack_dual(yd)
    jvp_scalar_fw = (jvp_fw * w_proj).sum()
    grads_fw = torch.autograd.grad(jvp_scalar_fw.square(), (q, k, v, m))

    torch.testing.assert_close(y_fw, y_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(jvp_scalar_fw, jvp_scalar_ref, rtol=1e-12, atol=1e-12)
    for gf, gr in zip(grads_fw, grads_ref):
        torch.testing.assert_close(gf, gr, rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# Fix 4: _pg_uses_bf16_autocast / _pg_uses_channels_last fallback alignment
# ---------------------------------------------------------------------------


def test_pg_uses_bf16_autocast_delegates_and_fallback_matches_policy(monkeypatch):
    """`_pg_uses_bf16_autocast` delegates to ParticleGAN when present, and its
    fallback matches ParticleGAN's Conv2d + wide Linear/MHA BF16 policy."""
    import hypergan.training as hg_training

    # 1. Delegation when particlegan.training.uses_bf16_autocast is available
    calls = []
    monkeypatch.setattr(
        pg_training,
        "uses_bf16_autocast",
        lambda mod, prec="bf16_channels_last": calls.append((mod, prec)) or True,
    )
    dummy = nn.Linear(4, 4)
    assert _pg_uses_bf16_autocast(dummy, "bf16_channels_last") is True
    assert calls == [(dummy, "bf16_channels_last")]

    # 2. Fallback when ParticleGAN helpers are absent
    monkeypatch.setattr(pg_training, "uses_bf16_autocast", None, raising=False)
    monkeypatch.setattr(pg_training, "uses_channels_last", None, raising=False)
    monkeypatch.setattr(hg_training, "_cuda_bf16_supported_for_module", lambda mod: mod is not None)

    conv_wide = nn.Conv2d(3, 64, 3, padding=1)
    conv_narrow = nn.Conv2d(3, 32, 3, padding=1)
    mlp_tiny = nn.Sequential(nn.Linear(4, 16), nn.Linear(16, 2))
    mlp_borderline_64_128 = nn.Linear(64, 128)
    mlp_borderline_128_128 = nn.Linear(128, 128)
    readout_wide_to_1 = nn.Linear(1024, 1)
    transformer_ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
    mha_wide = nn.MultiheadAttention(128, 4, batch_first=True)
    mha_narrow = nn.MultiheadAttention(64, 4, batch_first=True)

    # Conv > 32 -> both NHWC and BF16
    assert _pg_uses_channels_last(conv_wide, "bf16_channels_last") is True
    assert _pg_uses_bf16_autocast(conv_wide, "bf16_channels_last") is True
    assert _pg_uses_channels_last(conv_narrow, "bf16_channels_last") is False
    assert _pg_uses_bf16_autocast(conv_narrow, "bf16_channels_last") is False

    # Tiny / borderline MLPs and readouts stay FP32
    for mod in (mlp_tiny, mlp_borderline_64_128, mlp_borderline_128_128, readout_wide_to_1, mha_narrow):
        assert _pg_uses_channels_last(mod, "bf16_channels_last") is False
        assert _pg_uses_bf16_autocast(mod, "bf16_channels_last") is False

    # Pure Transformer / wide Linear / MHA >= 128 -> BF16 True, NHWC False!
    for mod in (transformer_ffn, mha_wide):
        assert _pg_uses_channels_last(mod, "bf16_channels_last") is False
        assert _pg_uses_bf16_autocast(mod, "bf16_channels_last") is True

    # Explicit float32 disables both; Recipe object and bool also supported
    assert _pg_uses_bf16_autocast(transformer_ffn, "float32") is False
    assert _pg_uses_bf16_autocast(conv_wide, "float32") is False
    assert _pg_uses_bf16_autocast(transformer_ffn, SimpleNamespace(training_precision="bf16_channels_last")) is True
    assert _pg_uses_bf16_autocast(transformer_ffn, SimpleNamespace(training_precision="float32")) is False
    assert _pg_uses_bf16_autocast(transformer_ffn, False) is False
    assert _pg_uses_bf16_autocast(transformer_ffn, True) is True
