"""Integration tests for HNDL 0.18.0 ICNR, pixel_shuffle(blur=True), and 2D windowed attention in HyperGAN."""
from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch

from hypergan.config import resolve_config
from hypergan.federated.state import FederatedStateSpec, extract_trainable_state
from hypergan.hndl_networks import build_network
from hypergan.training import ReferenceTrainer


def _has_unified_v20() -> bool:
    try:
        import particlegan

        if not (
            hasattr(particlegan, "UnifiedV20Optimizer")
            and hasattr(particlegan, "UnifiedV20PriorRegularizer")
        ):
            return False
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v20")
        return True
    except Exception:
        return False


_requires_unified_v20 = pytest.mark.skipif(
    not _has_unified_v20(),
    reason="particlegan:unified_v20 is not available in installed particlegan",
)


class _TinyImageData:
    resume_stateless = True

    def __init__(self, channels: int = 3, side: int = 16) -> None:
        self.channels = channels
        self.side = side

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        real = torch.randn(batch_size, self.channels, self.side, self.side, generator=generator)
        return {"real": real}


def _register_data_fixture() -> str:
    mod_name = "_hypergan_test_hndl_icnr_2d_window_data"
    if mod_name not in sys.modules:
        mod = types.ModuleType(mod_name)
        mod.TinyImageData = _TinyImageData  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod
    return mod_name


_G_PURE_TRANSFORMER_ZERO_CONV = """
h = linear(x, 16 * 16, name="g_stem")
h = reshape(h, 16, 16)
h = linear(h, 16 * 4, init={"weight": icnr(scale=2), "bias": 0}, name="g_proj8")
h = permute(h, 2, 1)
h = reshape(h, 64, 4, 4)
h = pixel_shuffle(h, 2, blur=True, name="g_up8")
h = reshape(h, 16, 64)
h = permute(h, 2, 1)
a = attention(h, 2, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(8, 8), window_size=4, window_mode="2d", name="g_attn8")
h = add(h, a)
h = linear(h, 12, init={"weight": icnr(scale=2), "bias": 0}, name="g_rgb_proj")
h = permute(h, 2, 1)
h = reshape(h, 12, 8, 8)
h = pixel_shuffle(h, 2, blur=True, name="g_up16")
out = tanh(h)
"""

_G_ICNR_PIXEL_SHUFFLE_PROBE = """
h = linear(x, 16 * 16, name="stem")
h = reshape(h, 16, 16)
h = linear(h, 3 * 4, init={"weight": icnr(scale=2), "bias": 0}, name="proj")
h = permute(h, 2, 1)
h = reshape(h, 12, 4, 4)
out = pixel_shuffle(h, 2, name="up")
"""

_D_2D_WINDOW_AND_BLUR_SHUFFLE = """
p = patch_embed(x, 16, 2, name="d_patch")
p = pos_embed(p, 64, name="d_pos")
a = attention(p, 2, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(8, 8), window_size=4, window_mode="2d", name="d_attn8")
p = add(p, a)
q = linear(p, 16, init={"weight": icnr(scale=2), "bias": 0}, name="d_up_proj")
q = permute(q, 2, 1)
q = reshape(q, 16, 8, 8)
q = pixel_shuffle(q, 2, blur=True, name="d_up16")
q = global_avg_pool(q, name="d_pool")
out = linear(q, 1, name="d_score")
"""


def _make_config(*, defaults: str, batch_size: int = 4, seed: int = 19) -> dict[str, Any]:
    mod_name = _register_data_fixture()
    raw = {
        "schema_version": 1,
        "defaults": defaults,
        "training": {
            "steps": 6,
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
                    "source": _G_PURE_TRANSFORMER_ZERO_CONV,
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 3, 16, 16],
                },
            },
            "discriminator": {
                "factory": "hndl",
                "inputs": {"x": "candidate"},
                "args": {
                    "source": _D_2D_WINDOW_AND_BLUR_SHUFFLE,
                    "input_shape": ["B", 3, 16, 16],
                    "output_shape": ["B", 1],
                },
            },
        },
        "data": {"factory": f"{mod_name}:TinyImageData", "args": {"channels": 3, "side": 16}},
    }
    return resolve_config(raw)


def _assert_trainer_steps_finite_and_update_weights(
    *, defaults: str, seed: int, expected_recipe: str | None = None
) -> None:
    cfg = _make_config(defaults=defaults, batch_size=4, seed=seed)
    if expected_recipe is not None:
        assert cfg["recipe"]["name"] == expected_recipe
    assert cfg["recipe"]["critic_r1_real"] is True

    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)
    before = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=False).params

    for _ in range(2):
        metrics, _ = trainer.update()
        d_loss = float(metrics["d_loss"])
        g_loss = float(metrics["g_loss"])
        gp = float(metrics["gradient_penalty"])
        assert torch.isfinite(torch.tensor(d_loss))
        assert torch.isfinite(torch.tensor(g_loss))
        assert torch.isfinite(torch.tensor(gp))
        assert gp >= 0.0

    after = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=False).params

    g_keys = [k for k in before if "generator" in k]
    d_keys = [k for k in before if "discriminator" in k]
    assert g_keys and d_keys
    assert any(not torch.equal(after[k], before[k]) for k in g_keys), (
        f"Expected pure-Transformer generator weights to update under {defaults}"
    )
    assert any(not torch.equal(after[k], before[k]) for k in d_keys), (
        f"Expected 2D-window / blur-pixel_shuffle critic weights to update under {defaults}"
    )


def test_hndl_pure_transformer_icnr_blur_pixel_shuffle_and_2d_window_zero_checkerboard() -> None:
    """Verify pure-Transformer zero-conv G compiles and icnr -> pixel_shuffle has zero step-0 checkerboard."""
    torch.manual_seed(11)
    g = build_network(
        source=_G_PURE_TRANSFORMER_ZERO_CONV,
        input_shape=("B", 8),
        output_shape=("B", 3, 16, 16),
    )
    convs = [
        name
        for name, mod in g.named_modules()
        if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose2d))
    ]
    assert convs == [], f"Expected zero-conv pure-Transformer generator, found {convs}"

    # Verify ICNR weight repetition (scale=2 -> blocks of 4 identical rows) and zero bias on both upsample projections.
    params = dict(g.named_parameters())
    for node_name in ("g_proj8", "g_rgb_proj"):
        w = params[f"nodes.n_{node_name}.weight"]
        b = params[f"nodes.n_{node_name}.bias"]
        assert torch.count_nonzero(b).item() == 0
        blocks = w.view(-1, 4, w.shape[1])
        assert torch.equal(blocks[:, 0], blocks[:, 1])
        assert torch.equal(blocks[:, 0], blocks[:, 2])
        assert torch.equal(blocks[:, 0], blocks[:, 3])

    z = torch.randn(4, 8)
    fake = g(z)
    assert tuple(fake.shape) == (4, 3, 16, 16)
    assert torch.isfinite(fake).all()

    # Verify exact step-0 zero checkerboard (every 2x2 sub-block is constant) on icnr -> pixel_shuffle.
    probe = build_network(
        source=_G_ICNR_PIXEL_SHUFFLE_PROBE,
        input_shape=("B", 8),
        output_shape=("B", 3, 8, 8),
    )
    up = probe(z)
    assert tuple(up.shape) == (4, 3, 8, 8)
    assert torch.isfinite(up).all()
    assert (up[:, :, 0::2, :] - up[:, :, 1::2, :]).abs().max().item() == 0.0
    assert (up[:, :, :, 0::2] - up[:, :, :, 1::2]).abs().max().item() == 0.0


def test_hndl_icnr_blur_pixel_shuffle_and_2d_window_particlegan_fwad_r1_step() -> None:
    """Verify ReferenceTrainer with default ParticleGAN (exact fwAD R1) runs cleanly on CPU."""
    _assert_trainer_steps_finite_and_update_weights(defaults="particlegan", seed=23)


@_requires_unified_v20
def test_hndl_icnr_blur_pixel_shuffle_and_2d_window_unified_v20_fwad_r1_step() -> None:
    """Verify ReferenceTrainer with particlegan:unified_v20 and exact fwAD R1 runs cleanly on CPU."""
    _assert_trainer_steps_finite_and_update_weights(
        defaults="particlegan:unified_v20",
        seed=29,
        expected_recipe="unified_v20",
    )
