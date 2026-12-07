"""Offline unit tests for the native self-contained MAE ViT-B/16 HNDL provider."""
from __future__ import annotations

import hashlib

import pytest
import torch
from torch.autograd import forward_ad as fwAD
from hndl import HNDLError, Registry

from hypergan.cache import MAE_VITB16_SHA256, MAE_VITB16_URL
from hypergan.hndl_networks import HNDLNetwork, build_network
from hypergan.pretrained_providers import (
    _mae_vitb16,
    _mae_vitb16_multidepth,
    _mae_vitb16_patch_tokens,
    _mae_vitb16_shape_fn,
    register_providers,
)


def _deterministic_mae_state_dict(seed: int = 2026) -> dict[str, torch.Tensor]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _mae_vitb16()
        with torch.no_grad():
            model.cls_token.normal_(0.0, 0.02)
            model.pos_embed.normal_(0.0, 0.02)
        return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.fixture(scope="module")
def mae_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("mae_vitb16")
    raw_sd = _deterministic_mae_state_dict(seed=2026)

    raw_path = root / "mae_raw.pth"
    torch.save(raw_sd, raw_path)
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    wrapped_sd = dict(raw_sd)
    wrapped_sd["head.weight"] = torch.zeros(1000, 768)
    wrapped_sd["head.bias"] = torch.zeros(1000)
    wrapped_path = root / "mae_meta_wrapped.pth"
    torch.save({"model": wrapped_sd}, wrapped_path)
    wrapped_sha = hashlib.sha256(wrapped_path.read_bytes()).hexdigest()

    return {
        "raw": (raw_path, raw_sha),
        "wrapped": (wrapped_path, wrapped_sha),
        "state_dict": raw_sd,
    }


def test_mae_vitb16_shape_fn_symbolic_resolutions_and_readouts():
    # 128x128 -> 8x8 = 64 patches
    assert _mae_vitb16_shape_fn(("B", 3, 128, 128), readout="patch_tokens") == ("B", 64, 768)
    assert _mae_vitb16_shape_fn(("B", 3, 128, 128), readout="multidepth") == ("B", 3072, 8, 8)
    assert _mae_vitb16_shape_fn(("B", 3, 128, 128)) == ("B", 768)

    # 224x224 -> 14x14 = 196 patches
    assert _mae_vitb16_shape_fn((4, 3, 224, 224), readout="patch_tokens") == (4, 196, 768)
    assert _mae_vitb16_shape_fn((4, 3, 224, 224), readout="multidepth") == (4, 3072, 14, 14)
    assert _mae_vitb16_shape_fn((4, 3, 224, 224)) == (4, 768)

    # Non-square divisible-by-16 resolution
    assert _mae_vitb16_shape_fn(("B", 3, 128, 256), readout="patch_tokens") == ("B", 128, 768)
    assert _mae_vitb16_shape_fn(("B", 3, 128, 256), readout="multidepth") == ("B", 3072, 8, 16)

    # Submodule layer / layers symbolic shapes
    assert _mae_vitb16_shape_fn(("B", 3, 128, 128), layer="blocks.11") == ("B", 65, 768)
    assert _mae_vitb16_shape_fn(("B", 3, 128, 128), layers=("blocks.2", "blocks.11")) == (
        ("B", 65, 768),
        ("B", 65, 768),
    )

    # Invalid contracts raise ValueError
    with pytest.raises(ValueError, match="4D"):
        _mae_vitb16_shape_fn(("B", 768))
    with pytest.raises(ValueError, match="3 RGB"):
        _mae_vitb16_shape_fn(("B", 1, 128, 128))
    with pytest.raises(ValueError, match="divisible by 16"):
        _mae_vitb16_shape_fn(("B", 3, 100, 128))
    with pytest.raises(ValueError, match="divisible by 16"):
        _mae_vitb16_shape_fn(("B", 3, 8, 8))


def test_mae_provider_registration_is_local_and_preserves_override():
    first, second = Registry.builtins(), Registry.builtins()
    register_providers(first)
    assert "mae_vitb16" in first.pretrained_providers
    assert "mae_vitb16" not in second.pretrained_providers
    assert set(first.pretrained_readouts("mae_vitb16")) == {"patch_tokens", "multidepth"}

    custom_builder = lambda: None
    second.pretrained_provider("mae_vitb16", custom_builder)
    assert register_providers(second).pretrained_builder("mae_vitb16") is custom_builder
    assert MAE_VITB16_URL.endswith("/mae_finetuned_vit_base.pth")
    assert len(MAE_VITB16_SHA256) == 64


def test_mae_load_state_dict_strictness_and_checkpoint_formats(mae_artifacts):
    base_sd = mae_artifacts["state_dict"]
    model = _mae_vitb16()

    # 1. Meta {"model": ...} wrapper with classifier head.* loads strictly
    wrapped = {"model": {**base_sd, "head.weight": torch.ones(1000, 768), "head.bias": torch.ones(1000)}}
    model.load_state_dict(wrapped, strict=True)

    # 2. Pretrain-only MAE format using norm.* instead of fc_norm.* loads strictly
    pretrain_sd = {k: v for k, v in base_sd.items() if not k.startswith("fc_norm.")}
    pretrain_sd["norm.weight"] = base_sd["fc_norm.weight"]
    pretrain_sd["norm.bias"] = base_sd["fc_norm.bias"]
    model.load_state_dict({"model": pretrain_sd}, strict=True)
    torch.testing.assert_close(model.fc_norm.weight, base_sd["fc_norm.weight"])

    # 3. Missing any backbone weight fails loudly under strict=True
    missing_block = {k: v for k, v in base_sd.items() if k != "blocks.5.attn.qkv.weight"}
    with pytest.raises(RuntimeError, match="blocks.5.attn.qkv.weight"):
        model.load_state_dict({"model": missing_block}, strict=True)

    # 4. Unexpected non-head key fails loudly under strict=True
    unexpected = {**base_sd, "blocks.12.norm1.weight": torch.ones(768)}
    with pytest.raises(RuntimeError, match="blocks.12.norm1.weight"):
        model.load_state_dict({"model": unexpected}, strict=True)


@pytest.mark.parametrize("artifact_key", ["raw", "wrapped"])
def test_mae_hndl_network_raw_and_meta_wrapped_readouts(mae_artifacts, artifact_key):
    path, digest = mae_artifacts[artifact_key]
    params = {"weights_path": str(path), "weights_sha256": digest}

    # multidepth on 128x128 -> (B, 3072, 8, 8)
    multidepth_net = HNDLNetwork(
        'pretrained(x, ${weights_path}, provider="mae_vitb16", sha256=${weights_sha256}, '
        'readout="multidepth", trainable=False, name="backbone")',
        input_shape=("B", 3, 128, 128),
        output_shape=("B", 3072, 8, 8),
        parameters=params,
    )
    # patch_tokens on 128x128 -> (B, 64, 768)
    patch_net = HNDLNetwork(
        'pretrained(x, ${weights_path}, provider="mae_vitb16", sha256=${weights_sha256}, '
        'readout="patch_tokens", trainable=False, name="backbone")',
        input_shape=("B", 3, 128, 128),
        output_shape=("B", 64, 768),
        parameters=params,
    )
    # default pooled readout on 224x224 -> (B, 768)
    pooled_net = HNDLNetwork(
        'pretrained(x, ${weights_path}, provider="mae_vitb16", sha256=${weights_sha256}, '
        'trainable=False, name="backbone")',
        input_shape=("B", 3, 224, 224),
        output_shape=("B", 768),
        parameters=params,
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        x128 = torch.randn(1, 3, 128, 128)
        x224 = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        md = multidepth_net(x128)
        pt = patch_net(x128)
        pooled = pooled_net(x224)

    assert md.shape == (1, 3072, 8, 8) and torch.isfinite(md).all()
    assert pt.shape == (1, 64, 768) and torch.isfinite(pt).all()
    assert pooled.shape == (1, 768) and torch.isfinite(pooled).all()

    # Every depth slice in multidepth is unit-variance LayerNorm conditioned (~1.0 std)
    for depth_idx in range(4):
        sl = md[:, depth_idx * 768 : (depth_idx + 1) * 768]
        assert 0.8 <= sl.std().item() <= 1.2

    # Block 11 slice of multidepth matches patch_tokens reshaped to NCHW
    torch.testing.assert_close(
        md[:, 3 * 768 :],
        pt.reshape(1, 8, 8, 768).permute(0, 3, 1, 2),
        rtol=1e-6,
        atol=1e-6,
    )


def test_mae_hndl_fwad_jvp_and_frozen_trainable_false_on_cpu(mae_artifacts):
    path, digest = mae_artifacts["wrapped"]
    source = (
        'f = pretrained(x, ${weights_path}, provider="mae_vitb16", sha256=${weights_sha256}, '
        'readout="multidepth", trainable=False, name="backbone")\n'
        'global_avg_pool(f)\n'
        'linear(1, name="head")'
    )
    model = HNDLNetwork(
        source,
        input_shape=("B", 3, 32, 32),
        output_shape=("B", 1),
        parameters={"weights_path": str(path), "weights_sha256": digest},
    )
    model.train()
    backbone = model.network["backbone"].model

    # Parameter freezing & eval preservation
    assert sum(p.numel() for p in backbone.parameters() if p.requires_grad) == 0
    assert sum(p.numel() for p in backbone.parameters()) == 85_798_656
    assert all(not module.training for module in backbone.modules())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 3073
    frozen_before = {k: v.detach().clone() for k, v in backbone.state_dict().items()}

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        x = torch.randn(2, 3, 32, 32)
        v = torch.randn_like(x)

    # Exact fwAD JVP matches central finite difference and supports R1 backward
    with fwAD.dual_level():
        dual_s = model(fwAD.make_dual(x, v))
        primal, tangent = fwAD.unpack_dual(dual_s)

    assert primal.shape == (2, 1) and torch.isfinite(primal).all()
    assert tangent.shape == (2, 1) and torch.isfinite(tangent).all()
    assert tangent.abs().sum() > 0

    eps = 1e-3
    with torch.no_grad():
        fd = (model(x + eps * v) - model(x - eps * v)) / (2.0 * eps)
    torch.testing.assert_close(tangent, fd, rtol=1e-2, atol=1e-3)

    # Backward through primal + fwAD tangent updates only the trainable head
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    head_before = model.network["head"].weight.detach().clone()
    (primal.square().mean() + 0.5 * tangent.square().mean()).backward()
    assert model.network["head"].weight.grad is not None
    assert torch.isfinite(model.network["head"].weight.grad).all()
    assert all(p.grad is None for p in backbone.parameters())
    optimizer.step()
    assert not torch.equal(model.network["head"].weight, head_before)
    for k, val in backbone.state_dict().items():
        torch.testing.assert_close(val, frozen_before[k], rtol=0, atol=0)

    # Forward-AD backward when input itself requires_grad (out-of-place attention path)
    model.zero_grad(set_to_none=True)
    x_req = x.detach().clone().requires_grad_(True)
    with fwAD.dual_level():
        dual_s2 = model(fwAD.make_dual(x_req, v))
        p2, t2 = fwAD.unpack_dual(dual_s2)
    (p2.square().mean() + 0.5 * t2.square().mean()).backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all() and x_req.grad.abs().sum() > 0
    assert all(p.grad is None for p in backbone.parameters())

    # Strict state_dict round-trip
    saved = model.state_dict()
    reloaded = HNDLNetwork(
        source,
        input_shape=("B", 3, 32, 32),
        output_shape=("B", 1),
        parameters={"weights_path": str(path), "weights_sha256": digest},
    )
    reloaded.load_state_dict(saved, strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reloaded(x), rtol=0, atol=0)


def test_mae_bad_checksum_rejected_before_construction(tmp_path, monkeypatch):
    import hypergan.pretrained_providers as providers

    bad_path = tmp_path / "corrupt_mae.pth"
    bad_path.write_bytes(b"corrupt")

    def forbidden(*args, **kwargs):
        pytest.fail("SHA-256 verification must reject before provider instantiation")

    monkeypatch.setattr(providers, "_mae_vitb16", forbidden)
    source = (
        f'pretrained({str(bad_path)!r}, provider="mae_vitb16", '
        f'sha256="{"0" * 64}", readout="multidepth")'
    )
    with pytest.raises(HNDLError, match="(?i)sha256|checksum"):
        build_network(source, input_shape=("B", 3, 128, 128), output_shape=("B", 3072, 8, 8))
