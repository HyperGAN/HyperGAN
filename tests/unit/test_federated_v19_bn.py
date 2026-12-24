"""Unit tests for federated unified_v19 + BatchNorm compatibility fixes.

Covers:
1. UnifiedV19Optimizer + UnifiedV19PriorRegularizer state round-trip under
   sync_optimizer_state in ("local", "moments_only", "merge") with
   wire_dtype in ("bfloat16", "float16"):
   - proto_cov / push_cov preserved in FP32 on wire & SPD diagonal >= 1e-8 (P0-4)
   - critic_flip_gain & ds_drop clamped strictly > 0.0 for validate_state_dict (P0-3)
   - unified_v19_equil, unified_v19, critic_flip_gain, and all 9 prototype atlas
     keys remain strictly Master-owned in moments_only mode (P1-7)
   - _flush_optimizer_caches flushes record._flush_ema_scalars() (P2-1)
2. DCGAN-BN FederatedStateSpec, FP32 norm affine wire preservation (P2-5),
   compute_delta, apply_delta_to_state, negative running_var rejection (P2-2),
   running_var >= 0 clamping, int64 num_batches_tracked safety, and QuorumDiLoCo
   heterogeneous floating buffer dtype blending (P2-6).
3. Async reverse-merge BN buffer smoothing (P1-5) on both SingleDeviceIsland
   and 2-rank Gloo ReplicatedIsland (fed-reverse-apply with snap_buffers).
4. Master EMA + BN alignment (P1-6) under both ema_mode="master" (effective
   multi-step decay + BN buffer alignment) and ema_mode="merge", on both
   SingleDeviceIsland and 2-rank Gloo ReplicatedIsland.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from hypergan.config import resolve_config
from hypergan.federated.config import resolve_federated_config
from hypergan.federated.island import (
    ReplicatedIsland,
    SingleDeviceIsland,
    deserialize_state_spec,
    serialize_state_spec,
)
from hypergan.federated.master import FederatedMasterExecution
from hypergan.federated.merge import (
    DelayedNesterovMergeRule,
    DeltaSGDMergeRule,
    QuorumDiLoCoMergeRule,
    WeightAverageMergeRule,
    WorkerSubmission,
    _merge_buffers,
    create_federated_merge_rule,
    validate_payload_finite,
)
from hypergan.federated.state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    _flush_optimizer_caches,
    _postprocess_blended_tensor,
    apply_delta_to_state,
    apply_reverse_merge_state,
    apply_trainable_state,
    compute_delta,
    compute_reverse_merge_buffers,
    compute_reverse_merge_tensors,
    compute_touched_prior_rows,
    extract_trainable_state,
    merge_nested_state,
)
from hypergan.federated.transport import pack_payload, unpack_payload
from hypergan.run_controller import AttemptContext
from hypergan.training import ReferenceTrainer


# ==============================================================================
# Availability Guards & DCGAN-BN Test Fixtures
# ==============================================================================


def _has_unified_v22() -> bool:
    try:
        import particlegan

        if not (
            hasattr(particlegan, "UnifiedV22Optimizer")
            and hasattr(particlegan, "UnifiedV22PriorRegularizer")
        ):
            return False
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v22")
        return True
    except Exception:
        return False


def _has_unified_v21() -> bool:
    try:
        import particlegan

        if not (
            hasattr(particlegan, "UnifiedV21Optimizer")
            and hasattr(particlegan, "UnifiedV21PriorRegularizer")
        ):
            return False
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v21")
        return True
    except Exception:
        return False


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


def _has_unified_v19() -> bool:
    try:
        import particlegan

        if not (
            hasattr(particlegan, "UnifiedV19Optimizer")
            and hasattr(particlegan, "UnifiedV19PriorRegularizer")
        ):
            return False
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v19")
        return True
    except Exception:
        return False


def _has_unified_v18() -> bool:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return True
    except Exception:
        return False


_requires_unified_v22 = pytest.mark.skipif(
    not _has_unified_v22(),
    reason="particlegan:unified_v22 is not available in installed particlegan",
)

_requires_unified_v21 = pytest.mark.skipif(
    not _has_unified_v21(),
    reason="particlegan:unified_v21 is not available in installed particlegan",
)

_requires_unified_v20 = pytest.mark.skipif(
    not _has_unified_v20(),
    reason="particlegan:unified_v20 is not available in installed particlegan",
)

_requires_unified_v19 = pytest.mark.skipif(
    not _has_unified_v19(),
    reason="particlegan:unified_v19 is not available in installed particlegan",
)

_DEFAULT_PRESET = (
    "particlegan:unified_v19"
    if _has_unified_v19()
    else ("particlegan:unified_v18" if _has_unified_v18() else "particlegan:unified_v17")
)


class _DCGANBNGenerator(nn.Module):
    """Compact DCGAN-style generator with unnamed Sequential BatchNorm2d + named norm layers."""

    def __init__(self, z_dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(z_dim, 8 * 4 * 4)
        # Unnamed Sequential BatchNorm2d (key "...net.1.weight" / "...net.1.bias")
        self.net = nn.Sequential(
            nn.ConvTranspose2d(8, 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
        )
        self.bn_out = nn.BatchNorm2d(8)
        self.head = nn.Conv2d(8, 3, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).view(x.shape[0], 8, 4, 4)
        h = self.net(h)
        h = torch.relu(self.bn_out(h))
        return torch.tanh(self.head(h))


class _DCGANBNDiscriminator(nn.Module):
    """Compact DCGAN-style discriminator with frozen BN trunk + trainable BN head."""

    def __init__(self) -> None:
        super().__init__()
        self.frozen_trunk = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(6),
        )
        for p in self.frozen_trunk.parameters():
            p.requires_grad_(False)
        self.frozen_trunk.eval()

        self.conv = nn.Sequential(
            nn.Conv2d(6, 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.ln_head = nn.LayerNorm(8)
        self.out = nn.Linear(8, 1)

    def train(self, mode: bool = True) -> "_DCGANBNDiscriminator":
        super().train(mode)
        self.frozen_trunk.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.frozen_trunk(x)
        h = self.conv(h)
        pooled = self.ln_head(h.mean(dim=(-2, -1)))
        return self.out(pooled)


class _TinyBNImageData:
    resume_stateless = True

    def __init__(self, channels: int = 3, side: int = 8) -> None:
        self.channels = channels
        self.side = side

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        real = torch.randn(batch_size, self.channels, self.side, self.side, generator=generator)
        return {"real": real}


def _register_bn_fixture_module() -> str:
    mod_name = "_hypergan_test_fed_v19_bn_fixtures"
    if mod_name not in sys.modules:
        mod = types.ModuleType(mod_name)
        mod.DCGANBNGenerator = _DCGANBNGenerator  # type: ignore[attr-defined]
        mod.DCGANBNDiscriminator = _DCGANBNDiscriminator  # type: ignore[attr-defined]
        mod.TinyBNImageData = _TinyBNImageData  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod
    return mod_name


def _make_dcgan_bn_config(
    defaults: str = _DEFAULT_PRESET,
    *,
    num_particles: int = 32,
    z_dim: int = 8,
    batch_size: int = 8,
    seed: int = 41,
    ema: float = 0.99,
    steps: int = 20,
) -> dict[str, Any]:
    mod_name = _register_bn_fixture_module()
    raw = {
        "schema_version": 1,
        "defaults": defaults,
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "device": "cpu",
            "seed": seed,
            "ema": ema,
        },
        "optimizer": {"betas": [0.5, 0.999]},
        "prior": {"kind": "particles", "args": {"num_particles": num_particles, "z_dim": z_dim}},
        "components": {
            "generator": {
                "factory": f"{mod_name}:DCGANBNGenerator",
                "inputs": {"x": "latent"},
                "args": {"z_dim": z_dim},
            },
            "discriminator": {
                "factory": f"{mod_name}:DCGANBNDiscriminator",
                "inputs": {"x": "candidate"},
            },
        },
        "data": {"factory": f"{mod_name}:TinyBNImageData", "args": {"channels": 3, "side": 8}},
    }
    return resolve_config(raw)


def _assert_nested_equal(a: Any, b: Any, path: str = "root") -> None:
    """Tensor-aware recursive bit-exact equality helper for nested optimizer/record state dicts."""
    assert type(a) is type(b), f"Type mismatch at {path}: {type(a)} vs {type(b)}"
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), f"Tensor mismatch at {path}"
    elif isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}: {set(a)} vs {set(b)}"
        for k in a:
            _assert_nested_equal(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"Length mismatch at {path}: {len(a)} vs {len(b)}"
        for idx, (va, vb) in enumerate(zip(a, b)):
            _assert_nested_equal(va, vb, f"{path}[{idx}]")
    else:
        assert a == b, f"Value mismatch at {path}: {a!r} vs {b!r}"


def _populate_v19_quantizer(
    pr: dict[str, Any],
    *,
    k: int = 8,
    dim: int = 8,
    num_particles: int = 32,
    fill: float = 2.0,
    cov_diag: float = 1e-5,
    weights: torch.Tensor | None = None,
) -> None:
    """Populate a valid UnifiedV19PriorRegularizer schema-3 state with SPD covariances."""
    pw = torch.full((k,), 1.0 / k, dtype=torch.float32) if weights is None else weights.clone().to(torch.float32)
    eye = torch.eye(dim, dtype=torch.float32).unsqueeze(0).expand(k, dim, dim).clone()
    cov = eye * cov_diag
    pr["quantizer_initialized"] = True
    pr["proto_c"] = torch.full((k, dim), fill, dtype=torch.float32)
    pr["proto_var"] = torch.full((k,), fill, dtype=torch.float32)
    pr["proto_cov"] = cov.clone()
    pr["push_cov"] = cov.clone() * 2.0
    pr["proto_w"] = pw.clone()
    pr["proto_hits"] = torch.full((k,), fill, dtype=torch.float32)
    pr["v_push"] = torch.full((k, dim), fill, dtype=torch.float32)
    pr["psi"] = torch.full((k,), fill, dtype=torch.float32)
    pr["w_fake_ema"] = pw.clone()
    pr["rows_initialized"] = True
    pr["row_m"] = torch.full((num_particles, dim), fill, dtype=torch.float32)
    pr["row_v"] = torch.full((num_particles, 1), fill, dtype=torch.float32)
    pr["row_n"] = torch.full((num_particles, 1), fill, dtype=torch.float32)


# ==============================================================================
# 1. Unified-v19 State Codec, Wire Dtypes, Clamps & Prototype Atlas Ownership
# ==============================================================================


@_requires_unified_v19
@pytest.mark.parametrize("wire_dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("opt_mode", ["local", "moments_only", "merge"])
def test_unified_v19_state_roundtrip_all_modes_and_wire_dtypes(
    wire_dtype: str,
    opt_mode: str,
) -> None:
    """Verify UnifiedV19Optimizer + UnifiedV19PriorRegularizer round-trip across modes & wire dtypes."""
    cfg = _make_dcgan_bn_config("particlegan:unified_v19", num_particles=32, z_dim=8, batch_size=8, seed=101)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    assert base_state.optimizers is not None
    assert base_state.prior_regularizer is not None
    assert "unified_v19_equil" in base_state.optimizers[0]
    assert "unified_v19" in base_state.optimizers[1]["regularizer"]["record"]

    # Populate initialized quantizer with tiny SPD covariance diagonals (1e-5 would underflow in float16!).
    w_uni = torch.full((8,), 1.0 / 8.0)
    w_skew = torch.linspace(1.0, 8.0, 8)
    w_skew = w_skew / w_skew.sum()
    _populate_v19_quantizer(base_state.prior_regularizer, k=8, dim=8, num_particles=32, fill=2.0, cov_diag=1e-5, weights=w_uni)

    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(2):
        worker.update()

    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    assert worker_state.optimizers is not None
    assert worker_state.prior_regularizer is not None
    _populate_v19_quantizer(worker_state.prior_regularizer, k=8, dim=8, num_particles=32, fill=9.0, cov_diag=3e-5, weights=w_skew)

    # Inject boundary values for critic_flip_gain & ds_drop (0.0 would crash strict > 0.0 checks without clamp!).
    worker_state.optimizers[0]["unified_v19_equil"]["critic_flip_gain"] = 0.0
    worker_state.optimizers[0]["unified_v19_equil"]["ds_drop"] = 0.0
    worker_state.optimizers[1]["unified_v19_equil"]["critic_flip_gain"] = 0.0
    worker_state.optimizers[1]["unified_v19_equil"]["ds_drop"] = 0.0
    worker_state.optimizers[1]["regularizer"]["record"]["unified_v19"]["ema_margin"] = 42.0

    # Restrict prior particle changes to known touched rows so we can verify untouched rows stay bit-exact.
    touched = torch.tensor([1, 5, 19], dtype=torch.int64)
    untouched = torch.tensor([i for i in range(32) if i not in (1, 5, 19)], dtype=torch.int64)
    worker_state.params["prior.z"] = base_state.params["prior.z"].clone()
    worker_state.params["prior.z"][touched] += 0.25

    # P0-4: proto_cov & push_cov MUST stay FP32 on the wire even under float16 / bfloat16!
    delta = compute_delta(worker_state, base_state, spec, wire_dtype=wire_dtype)
    delta_wire = delta.to_wire_dict()
    assert delta_wire["prior_regularizer"]["proto_cov"].dtype == torch.float32
    assert delta_wire["prior_regularizer"]["push_cov"].dtype == torch.float32
    assert float(torch.diagonal(delta_wire["prior_regularizer"]["proto_cov"], dim1=-2, dim2=-1).min().item()) >= 1e-5

    state_wire = worker_state.to_wire_dict(wire_dtype=wire_dtype)
    assert state_wire["prior_regularizer"]["proto_cov"].dtype == torch.float32
    assert state_wire["prior_regularizer"]["push_cov"].dtype == torch.float32

    # Pack -> unpack -> from_wire_dict round-trip through binary codec.
    meta_d, blob_d = pack_payload(delta_wire)
    unpacked_delta = TrainableDelta.from_wire_dict(unpack_payload(meta_d["payload"], meta_d["tensors"], blob_d))
    assert unpacked_delta.prior_regularizer is not None
    assert unpacked_delta.prior_regularizer["proto_cov"].dtype == torch.float32
    assert unpacked_delta.prior_regularizer["push_cov"].dtype == torch.float32

    rule = DeltaSGDMergeRule(
        outer_lr=0.6,
        staleness_decay="constant",
        sync_optimizer_state=opt_mode,
        ema_mode="merge",
        opt_blend_cap=0.15,
    )
    out = rule.merge(
        base_state,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=2, payload_kind="delta", payload=unpacked_delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    ns = out.new_state
    assert ns.optimizers is not None
    assert ns.prior_regularizer is not None

    # Untouched prior particle rows stay bit-exact!
    assert torch.equal(ns.params["prior.z"][untouched], base_state.params["prior.z"][untouched])

    if opt_mode == "moments_only":
        # P1-7: unified_v19_equil, unified_v19, and ALL 9 prototype quantizer atlas keys stay Master-owned!
        _assert_nested_equal(ns.optimizers[0]["unified_v19_equil"], base_state.optimizers[0]["unified_v19_equil"], "opt0.v19_equil")
        _assert_nested_equal(ns.optimizers[1]["unified_v19_equil"], base_state.optimizers[1]["unified_v19_equil"], "opt1.v19_equil")
        _assert_nested_equal(
            ns.optimizers[1]["regularizer"]["record"]["unified_v19"],
            base_state.optimizers[1]["regularizer"]["record"]["unified_v19"],
            "opt1.record.v19",
        )
        for qkey in ("proto_c", "proto_var", "proto_cov", "push_cov", "proto_w", "proto_hits", "v_push", "psi", "w_fake_ema"):
            assert torch.equal(ns.prior_regularizer[qkey], base_state.prior_regularizer[qkey]), f"{qkey} mutated in moments_only"
        # Masked per-row prior_regularizer tensors STILL blend on touched rows only!
        for rkey in ("row_m", "row_v", "row_n"):
            assert torch.equal(ns.prior_regularizer[rkey][untouched], base_state.prior_regularizer[rkey][untouched])
            expected_row = 0.85 * base_state.prior_regularizer[rkey][touched] + 0.15 * 9.0
            assert torch.allclose(ns.prior_regularizer[rkey][touched], expected_row, atol=1e-4)
    elif opt_mode == "merge":
        # P0-3: critic_flip_gain & ds_drop strictly > 0.0 after blending with 0.0 worker values!
        for opt_sd in ns.optimizers:
            eq = opt_sd["unified_v19_equil"]
            assert 0.0 < float(eq["critic_flip_gain"]) <= 1.0
            assert 0.0 < float(eq["ds_drop"]) <= 1.0
        # P0-4: proto_cov / push_cov remain FP32 SPD with positive diagonals!
        for cov_k in ("proto_cov", "push_cov"):
            cov_t = ns.prior_regularizer[cov_k]
            assert cov_t.dtype == torch.float32
            assert bool((torch.diagonal(cov_t, dim1=-2, dim2=-1) >= 1e-8).all())
    elif opt_mode == "local":
        assert ns.optimizers[0]["unified_v19_equil"] == base_state.optimizers[0]["unified_v19_equil"]

    # Apply merged state to a fresh ReferenceTrainer, validate strict state_dict schemas, and run update()!
    probe = ReferenceTrainer(cfg)
    apply_trainable_state(probe, spec, ns, sync_step=5, sync_optimizer_mode=opt_mode, apply_ema=True)
    for opt in probe.optimizers:
        if hasattr(opt, "validate_state_dict"):
            opt.validate_state_dict(opt.state_dict())
    probe.update()


@_requires_unified_v20
@pytest.mark.parametrize("wire_dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("opt_mode", ["local", "moments_only", "merge"])
def test_unified_v20_state_roundtrip_all_modes_and_wire_dtypes(
    wire_dtype: str,
    opt_mode: str,
) -> None:
    """Verify UnifiedV20Optimizer (incl. BF16 h1_m_buf, h6_adabb_boost, d_action_acc) round-trip."""
    cfg = _make_dcgan_bn_config("particlegan:unified_v20", num_particles=32, z_dim=8, batch_size=8, seed=202)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    assert base_state.optimizers is not None
    assert base_state.prior_regularizer is not None
    assert "unified_v20_equil" in base_state.optimizers[0]
    assert "unified_v20" in base_state.optimizers[1]["regularizer"]["record"]

    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(2):
        worker.update()

    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    assert worker_state.optimizers is not None
    # Inject boundary controller values that would fail strict validate_state_dict without clamps.
    for opt_sd in worker_state.optimizers:
        opt_sd["unified_v20_equil"]["critic_flip_gain"] = 0.0
        opt_sd["unified_v20_equil"]["ds_drop"] = 0.0
        opt_sd["unified_v20_equil"]["h6_adabb_boost"] = 0.25
        opt_sd["unified_v20_equil"]["h1_ema_c1"] = 5.0
    worker_state.optimizers[1]["regularizer"]["record"]["unified_v20"]["ema_margin"] = 42.0

    delta = compute_delta(worker_state, base_state, spec, wire_dtype=wire_dtype)
    meta_d, blob_d = pack_payload(delta.to_wire_dict())
    unpacked_delta = TrainableDelta.from_wire_dict(unpack_payload(meta_d["payload"], meta_d["tensors"], blob_d))

    # Verify any h1_m_buf tensor stayed torch.bfloat16 after wire pack/unpack (never upcast to fp32!).
    for opt_sd in unpacked_delta.optimizers or []:
        for p_st in (opt_sd.get("state") or {}).values():
            if isinstance(p_st, dict) and "h1_m_buf" in p_st:
                assert p_st["h1_m_buf"].dtype == torch.bfloat16

    rule = DeltaSGDMergeRule(
        outer_lr=0.6,
        staleness_decay="constant",
        sync_optimizer_state=opt_mode,
        ema_mode="merge",
        opt_blend_cap=0.15,
    )
    out = rule.merge(
        base_state,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=2, payload_kind="delta", payload=unpacked_delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    ns = out.new_state
    assert ns.optimizers is not None

    if opt_mode == "moments_only":
        _assert_nested_equal(ns.optimizers[0]["unified_v20_equil"], base_state.optimizers[0]["unified_v20_equil"], "opt0.v20_equil")
        _assert_nested_equal(ns.optimizers[1]["unified_v20_equil"], base_state.optimizers[1]["unified_v20_equil"], "opt1.v20_equil")
        _assert_nested_equal(
            ns.optimizers[1]["regularizer"]["record"]["unified_v20"],
            base_state.optimizers[1]["regularizer"]["record"]["unified_v20"],
            "opt1.record.v20",
        )
    elif opt_mode == "merge":
        for opt_sd in ns.optimizers:
            eq = opt_sd["unified_v20_equil"]
            assert 0.0 < float(eq["critic_flip_gain"]) <= 1.0
            assert 0.0 < float(eq["ds_drop"]) <= 1.0
            assert 1.0 <= float(eq["h6_adabb_boost"]) <= 16.0
            assert -1.0 <= float(eq["h1_ema_c1"]) <= 1.0

    probe = ReferenceTrainer(cfg)
    apply_trainable_state(probe, spec, ns, sync_step=5, sync_optimizer_mode=opt_mode, apply_ema=True)
    for opt in probe.optimizers:
        if hasattr(opt, "validate_state_dict"):
            opt.validate_state_dict(opt.state_dict())
    probe.update()


@_requires_unified_v22
@pytest.mark.parametrize("wire_dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("opt_mode", ["local", "moments_only", "merge"])
def test_unified_v22_state_roundtrip_all_modes_and_wire_dtypes(
    wire_dtype: str,
    opt_mode: str,
) -> None:
    """Verify UnifiedV22Optimizer (schema-6, schema-4 bank, BF16 h1_m_buf, rings, and 3D MoE envelopes) round-trip."""
    cfg = _make_dcgan_bn_config("particlegan:unified_v22", num_particles=32, z_dim=8, batch_size=4, seed=204)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    assert base_state.optimizers is not None
    assert base_state.prior_regularizer is not None
    assert "unified_v22_equil" in base_state.optimizers[0]
    assert base_state.optimizers[0]["unified_v22_equil"]["schema"] == 6
    assert base_state.prior_regularizer["schema"] == 6
    assert "unified_v22" in base_state.optimizers[1]["regularizer"]["record"]
    assert base_state.optimizers[1]["regularizer"]["record"]["unified_v22"]["cond_fiber_bank"]["schema"] == 4

    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(2):
        worker.update()

    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    assert worker_state.optimizers is not None
    # Inject boundary controller values that would fail strict validate_state_dict without clamps.
    for opt_sd in worker_state.optimizers:
        opt_sd["unified_v22_equil"]["critic_flip_gain"] = 0.0
        opt_sd["unified_v22_equil"]["ds_drop"] = 0.0
        opt_sd["unified_v22_equil"]["h6_adabb_boost"] = 0.25
        opt_sd["unified_v22_equil"]["h1_ema_c1"] = 5.0
    v22_rec = worker_state.optimizers[1]["regularizer"]["record"]["unified_v22"]
    v22_rec["ema_margin"] = 42.0
    v22_rec["ema_push_sq"] = -10.0
    v22_rec["ema_var_gap"] = -2.5
    v22_rec["cond_seed_gate"] = 5.0
    v22_rec["d_amort_count"] = 12.0

    delta = compute_delta(worker_state, base_state, spec, wire_dtype=wire_dtype)
    meta_d, blob_d = pack_payload(delta.to_wire_dict())
    unpacked_delta = TrainableDelta.from_wire_dict(unpack_payload(meta_d["payload"], meta_d["tensors"], blob_d))

    # Verify h1_m_buf stayed torch.bfloat16 and ring/bank subtrees kept exact dtypes across wire pack/unpack.
    for opt_sd in unpacked_delta.optimizers or []:
        for p_st in (opt_sd.get("state") or {}).values():
            if isinstance(p_st, dict) and "h1_m_buf" in p_st:
                assert p_st["h1_m_buf"].dtype == torch.bfloat16
    unpacked_v22 = unpacked_delta.optimizers[1]["regularizer"]["record"]["unified_v22"]
    if unpacked_v22.get("etc_ring") is not None:
        assert unpacked_v22["etc_ring"]["data"].dtype in (torch.float16, torch.float32)
    if unpacked_v22.get("contrast_ring") is not None:
        assert unpacked_v22["contrast_ring"]["data"].dtype == torch.float32

    rule = DeltaSGDMergeRule(
        outer_lr=0.6,
        staleness_decay="constant",
        sync_optimizer_state=opt_mode,
        ema_mode="merge",
        opt_blend_cap=0.15,
    )
    out = rule.merge(
        base_state,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=2, payload_kind="delta", payload=unpacked_delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    ns = out.new_state
    assert ns.optimizers is not None

    if opt_mode == "moments_only":
        _assert_nested_equal(ns.optimizers[0]["unified_v22_equil"], base_state.optimizers[0]["unified_v22_equil"], "opt0.v22_equil")
        _assert_nested_equal(ns.optimizers[1]["unified_v22_equil"], base_state.optimizers[1]["unified_v22_equil"], "opt1.v22_equil")
        _assert_nested_equal(
            ns.optimizers[1]["regularizer"]["record"]["unified_v22"],
            base_state.optimizers[1]["regularizer"]["record"]["unified_v22"],
            "opt1.record.v22",
        )
    elif opt_mode == "merge":
        for opt_sd in ns.optimizers:
            eq = opt_sd["unified_v22_equil"]
            assert 0.0 < float(eq["critic_flip_gain"]) <= 1.0
            assert 0.0 < float(eq["ds_drop"]) <= 1.0
            assert 1.0 <= float(eq["h6_adabb_boost"]) <= 16.0
            assert -1.0 <= float(eq["h1_ema_c1"]) <= 1.0
        merged_v22 = ns.optimizers[1]["regularizer"]["record"]["unified_v22"]
        assert -4.0 <= float(merged_v22["ema_push_sq"]) <= 100.0
        assert -4.0 <= float(merged_v22["ema_var_gap"]) <= 100.0
        assert 0.0 <= float(merged_v22["cond_seed_gate"]) <= 1.0
        assert 0.0 <= float(merged_v22["d_amort_count"]) <= 4.0

    # Verify v22 3D MoE per-expert envelopes (peak_rms_e / fast_rms_e) clamp non-negative on merge.
    moe_merged = merge_nested_state(
        {"peak_rms_e": torch.full((4, 1, 1), 0.1), "fast_rms_e": torch.full((4, 1, 1), 0.2)},
        {"peak_rms_e": torch.full((4, 1, 1), -5.0), "fast_rms_e": torch.full((4, 1, 1), -3.0)},
        alpha=0.5,
        controller_master_only=False,
    )
    assert bool((moe_merged["peak_rms_e"] >= 0.0).all())
    assert bool((moe_merged["fast_rms_e"] >= 0.0).all())

    probe = ReferenceTrainer(cfg)
    apply_trainable_state(probe, spec, ns, sync_step=5, sync_optimizer_mode=opt_mode, apply_ema=True)
    for opt in probe.optimizers:
        if hasattr(opt, "validate_state_dict"):
            opt.validate_state_dict(opt.state_dict())
    probe.update()


@_requires_unified_v21
@pytest.mark.parametrize("wire_dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("opt_mode", ["local", "moments_only", "merge"])
def test_unified_v21_state_roundtrip_all_modes_and_wire_dtypes(
    wire_dtype: str,
    opt_mode: str,
) -> None:
    """Verify UnifiedV21Optimizer (incl. BF16 h1_m_buf, v21 scalars, rings, and float64 bank) round-trip."""
    cfg = _make_dcgan_bn_config("particlegan:unified_v21", num_particles=32, z_dim=8, batch_size=4, seed=203)
    master = ReferenceTrainer(cfg)
    worker = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)

    for _ in range(3):
        master.update()
    base_state = extract_trainable_state(master, spec, include_optimizer=True, include_ema=True)
    assert base_state.optimizers is not None
    assert base_state.prior_regularizer is not None
    assert "unified_v21_equil" in base_state.optimizers[0]
    assert "unified_v21" in base_state.optimizers[1]["regularizer"]["record"]

    apply_trainable_state(worker, spec, base_state, sync_step=master.step, sync_optimizer_mode="master", apply_ema=True)
    for _ in range(2):
        worker.update()

    worker_state = extract_trainable_state(worker, spec, include_optimizer=True, include_ema=True)
    assert worker_state.optimizers is not None
    # Inject boundary controller values that would fail strict validate_state_dict without clamps.
    for opt_sd in worker_state.optimizers:
        opt_sd["unified_v21_equil"]["critic_flip_gain"] = 0.0
        opt_sd["unified_v21_equil"]["ds_drop"] = 0.0
        opt_sd["unified_v21_equil"]["h6_adabb_boost"] = 0.25
        opt_sd["unified_v21_equil"]["h1_ema_c1"] = 5.0
    v21_rec = worker_state.optimizers[1]["regularizer"]["record"]["unified_v21"]
    v21_rec["ema_margin"] = 42.0
    v21_rec["ema_push_sq"] = -10.0
    v21_rec["ema_var_gap"] = -2.5
    v21_rec["cond_seed_gate"] = 5.0
    v21_rec["d_amort_count"] = 12.0

    delta = compute_delta(worker_state, base_state, spec, wire_dtype=wire_dtype)
    meta_d, blob_d = pack_payload(delta.to_wire_dict())
    unpacked_delta = TrainableDelta.from_wire_dict(unpack_payload(meta_d["payload"], meta_d["tensors"], blob_d))

    # Verify h1_m_buf stayed torch.bfloat16 and ring/bank subtrees kept exact dtypes across wire pack/unpack.
    for opt_sd in unpacked_delta.optimizers or []:
        for p_st in (opt_sd.get("state") or {}).values():
            if isinstance(p_st, dict) and "h1_m_buf" in p_st:
                assert p_st["h1_m_buf"].dtype == torch.bfloat16
    unpacked_v21 = unpacked_delta.optimizers[1]["regularizer"]["record"]["unified_v21"]
    if unpacked_v21.get("etc_ring") is not None:
        assert unpacked_v21["etc_ring"]["data"].dtype in (torch.float16, torch.float32)
    if unpacked_v21.get("contrast_ring") is not None:
        assert unpacked_v21["contrast_ring"]["data"].dtype == torch.float32

    rule = DeltaSGDMergeRule(
        outer_lr=0.6,
        staleness_decay="constant",
        sync_optimizer_state=opt_mode,
        ema_mode="merge",
        opt_blend_cap=0.15,
    )
    out = rule.merge(
        base_state,
        WorkerSubmission(worker_id=1, base_version=0, local_steps=2, payload_kind="delta", payload=unpacked_delta),
        spec,
        master_version=0,
    )
    assert out.accepted and out.new_state is not None
    ns = out.new_state
    assert ns.optimizers is not None

    if opt_mode == "moments_only":
        _assert_nested_equal(ns.optimizers[0]["unified_v21_equil"], base_state.optimizers[0]["unified_v21_equil"], "opt0.v21_equil")
        _assert_nested_equal(ns.optimizers[1]["unified_v21_equil"], base_state.optimizers[1]["unified_v21_equil"], "opt1.v21_equil")
        _assert_nested_equal(
            ns.optimizers[1]["regularizer"]["record"]["unified_v21"],
            base_state.optimizers[1]["regularizer"]["record"]["unified_v21"],
            "opt1.record.v21",
        )
    elif opt_mode == "merge":
        for opt_sd in ns.optimizers:
            eq = opt_sd["unified_v21_equil"]
            assert 0.0 < float(eq["critic_flip_gain"]) <= 1.0
            assert 0.0 < float(eq["ds_drop"]) <= 1.0
            assert 1.0 <= float(eq["h6_adabb_boost"]) <= 16.0
            assert -1.0 <= float(eq["h1_ema_c1"]) <= 1.0
        merged_v21 = ns.optimizers[1]["regularizer"]["record"]["unified_v21"]
        assert -4.0 <= float(merged_v21["ema_push_sq"]) <= 100.0
        assert -4.0 <= float(merged_v21["ema_var_gap"]) <= 100.0
        assert 0.0 <= float(merged_v21["cond_seed_gate"]) <= 1.0
        assert 0.0 <= float(merged_v21["d_amort_count"]) <= 4.0

    probe = ReferenceTrainer(cfg)
    apply_trainable_state(probe, spec, ns, sync_step=5, sync_optimizer_mode=opt_mode, apply_ema=True)
    for opt in probe.optimizers:
        if hasattr(opt, "validate_state_dict"):
            opt.validate_state_dict(opt.state_dict())
    probe.update()


def test_v19_clamps_spd_postprocess_and_flush_ema_scalars() -> None:
    """Direct unit tests for P0-3 clamps, P0-4 SPD diagonal floor, P1-7 keys, and P2-1 cache flush."""
    # P0-3: blending down to 0.0 clamps critic_flip_gain and ds_drop strictly to >= 1e-6!
    merged_scalars = merge_nested_state(
        {"critic_flip_gain": 0.0, "_critic_flip_gain": 0.0, "ds_drop": 0.0, "_ds_drop": 0.0},
        {"critic_flip_gain": -5.0, "_critic_flip_gain": 0.0, "ds_drop": -1.0, "_ds_drop": 0.0},
        alpha=0.5,
        controller_master_only=False,
    )
    for k in ("critic_flip_gain", "_critic_flip_gain", "ds_drop", "_ds_drop"):
        assert merged_scalars[k] == pytest.approx(1e-6)

    # P0-4: _postprocess_blended_tensor enforces diagonal >= 1e-8 on proto_cov & push_cov without mutating input.
    for cov_key in ("proto_cov", "push_cov"):
        bad_cov = torch.zeros((4, 3, 3), dtype=torch.float32)
        bad_cov[:, 0, 0] = -0.5
        bad_cov[:, 1, 1] = 0.0
        bad_cov[:, 2, 2] = 0.25
        bad_cov[:, 0, 1] = 0.05
        fixed = _postprocess_blended_tensor(cov_key, bad_cov)
        assert float(bad_cov[0, 0, 0].item()) == pytest.approx(-0.5)  # original untouched
        diag = torch.diagonal(fixed, dim1=-2, dim2=-1)
        assert bool((diag[:, 0] == 1e-8).all())
        assert bool((diag[:, 1] == 1e-8).all())
        assert bool(torch.allclose(diag[:, 2], torch.full((4,), 0.25)))
        assert bool(torch.allclose(fixed[:, 0, 1], torch.full((4,), 0.05)))

    # P1-7: standalone unified_v19 / critic_flip_gain / quantizer keys stay Master-owned in moments_only.
    m_obj = {
        "unified_v19_equil": {"critic_flip_gain": 0.9, "ds_drop": 0.95},
        "unified_v19": {"ema_margin": 0.1},
        "critic_flip_gain": 0.9,
        "quantizer_initialized": True,
        "proto_c": torch.ones((4, 3)),
        "proto_var": torch.ones((4,)),
        "proto_cov": torch.eye(3).unsqueeze(0).expand(4, 3, 3).clone(),
        "push_cov": torch.eye(3).unsqueeze(0).expand(4, 3, 3).clone() * 2.0,
        "proto_w": torch.full((4,), 0.25),
        "proto_hits": torch.ones((4,)),
        "v_push": torch.ones((4, 3)),
        "psi": torch.ones((4,)),
        "w_fake_ema": torch.full((4,), 0.25),
    }
    w_obj = {
        "unified_v19_equil": {"critic_flip_gain": 0.1, "ds_drop": 0.1},
        "unified_v19": {"ema_margin": 50.0},
        "critic_flip_gain": 0.1,
        "quantizer_initialized": True,
        "proto_c": torch.full((4, 3), 9.0),
        "proto_var": torch.full((4,), 9.0),
        "proto_cov": torch.eye(3).unsqueeze(0).expand(4, 3, 3).clone() * 9.0,
        "push_cov": torch.eye(3).unsqueeze(0).expand(4, 3, 3).clone() * 9.0,
        "proto_w": torch.tensor([0.7, 0.1, 0.1, 0.1]),
        "proto_hits": torch.full((4,), 9.0),
        "v_push": torch.full((4, 3), 9.0),
        "psi": torch.full((4,), 9.0),
        "w_fake_ema": torch.tensor([0.7, 0.1, 0.1, 0.1]),
    }
    mo = merge_nested_state(m_obj, w_obj, alpha=0.5, controller_master_only=True)
    assert mo["unified_v19_equil"] == m_obj["unified_v19_equil"]
    assert mo["unified_v19"] == m_obj["unified_v19"]
    assert mo["critic_flip_gain"] == m_obj["critic_flip_gain"]
    for qk in ("proto_c", "proto_var", "proto_cov", "push_cov", "proto_w", "proto_hits", "v_push", "psi", "w_fake_ema"):
        assert torch.equal(mo[qk], m_obj[qk])

    # P2-1: _flush_optimizer_caches calls record._flush_ema_scalars() when present.
    calls: list[str] = []
    fake_rec = SimpleNamespace(
        _flush_ema=lambda: calls.append("flush_ema"),
        _flush_ema_scalars=lambda: calls.append("flush_ema_scalars"),
    )
    fake_opt = SimpleNamespace(
        _flush_fast_cache=lambda: calls.append("flush_fast"),
        _flush_scalars=lambda: calls.append("flush_scalars"),
        record=fake_rec,
    )
    _flush_optimizer_caches(fake_opt)
    assert calls == ["flush_fast", "flush_scalars", "flush_ema", "flush_ema_scalars"]


# ==============================================================================
# 2. DCGAN-BN Spec, FP32 Norm Affine Wire Casting (P2-5), Delta & Merge (P2-2/6)
# ==============================================================================


@pytest.mark.parametrize("wire_dtype,torch_dt", [("bfloat16", torch.bfloat16), ("float16", torch.float16)])
def test_dcgan_bn_spec_fp32_norm_wire_preservation_and_delta_roundtrip(
    wire_dtype: str,
    torch_dt: torch.dtype,
) -> None:
    """BN/LN affine 1D params (including unnamed Sequential BN) stay FP32 on wire while Conv/Linear cast."""
    cfg = _make_dcgan_bn_config(_DEFAULT_PRESET, num_particles=32, z_dim=8, batch_size=8, seed=107)
    trainer = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(trainer)

    # Spec classifies frozen trunk BN as frozen, trainable Sequential/named BN + LN as norm_param_keys.
    assert any("frozen_trunk.1.running_mean" in k for k in spec.canonical_frozen_buffer_keys)
    assert any("frozen_trunk.1.weight" in k for k in spec.canonical_frozen_param_keys)
    assert any("generator.net.1.weight" in k for k in spec.norm_param_keys)
    assert any("generator.net.1.bias" in k for k in spec.norm_param_keys)
    assert any("generator.bn_out.weight" in k for k in spec.norm_param_keys)
    assert any("discriminator.conv.1.weight" in k for k in spec.norm_param_keys)
    assert any("discriminator.ln_head.weight" in k for k in spec.norm_param_keys)
    assert not any("frozen_trunk" in k for k in spec.norm_param_keys)

    # Spec serialization round-trips norm_param_keys cleanly.
    spec_rt = deserialize_state_spec(serialize_state_spec(spec))
    assert spec_rt.norm_param_keys == spec.norm_param_keys

    trainer.update()
    base = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=True)
    trainer.update()
    cur = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=True)

    # 1. TrainableState.to_wire_dict preserves BN/LN affine params in FP32 while casting Conv/Linear weights.
    state_wire = cur.to_wire_dict(wire_dtype=wire_dtype)
    saw_fp32_norm = 0
    saw_lowprec_weight = 0
    for k, t in state_wire["params"].items():
        if k in spec.norm_param_keys:
            assert t.dtype == torch.float32, f"Expected FP32 for norm param {k}, got {t.dtype}"
            saw_fp32_norm += 1
        elif t.is_floating_point() and t.ndim >= 2:
            assert t.dtype == torch_dt, f"Expected {torch_dt} for {k}, got {t.dtype}"
            saw_lowprec_weight += 1
    assert saw_fp32_norm >= 8
    assert saw_lowprec_weight >= 4

    # 2. compute_delta preserves BN/LN affine deltas & EMA norm params in FP32 while casting large weights.
    delta = compute_delta(cur, base, spec, wire_dtype=wire_dtype)
    for k, t in delta.delta_params.items():
        if k in spec.norm_param_keys:
            assert t.dtype == torch.float32, f"Expected FP32 delta for norm param {k}, got {t.dtype}"
        elif t.is_floating_point() and t.ndim >= 2:
            assert t.dtype == torch_dt, f"Expected {torch_dt} delta for {k}, got {t.dtype}"
    assert delta.ema_params is not None
    for k, t in delta.ema_params.items():
        if k in spec.norm_param_keys:
            assert t.dtype == torch.float32

    # 3. apply_delta_to_state reconstructs params and BN buffers cleanly with non-negative running_var & int64 counter.
    reconstructed = apply_delta_to_state(base, delta, spec)
    for k in spec.norm_param_keys:
        assert torch.allclose(reconstructed.params[k], cur.params[k], atol=1e-6)
    for k, buf in reconstructed.buffers.items():
        if k.endswith(".running_var"):
            assert bool((buf >= 0.0).all())
        if k.endswith(".num_batches_tracked"):
            assert buf.dtype == torch.int64


def test_bn_negative_running_var_rejection_clamping_and_quorum_mixed_dtype() -> None:
    """Verify P2-2 negative running_var rejection/clamping & P2-6 QuorumDiLoCo mixed-dtype buffer blending."""
    cfg = _make_dcgan_bn_config(_DEFAULT_PRESET, num_particles=32, z_dim=8, batch_size=8, seed=109)
    master = ReferenceTrainer(cfg)
    spec = FederatedStateSpec.from_trainer(master)
    master.update()
    base = extract_trainable_state(master, spec, include_optimizer=False, include_ema=False)

    rv_key = next(k for k in base.buffers if k.endswith(".running_var"))
    rm_key = next(k for k in base.buffers if k.endswith(".running_mean"))
    nbt_key = next(k for k in base.buffers if k.endswith(".num_batches_tracked"))
    assert base.buffers[nbt_key].dtype == torch.int64

    # 1. validate_payload_finite rejects negative running_var on both TrainableDelta and TrainableState!
    bad_state = base.clone()
    bad_state.buffers[rv_key] = bad_state.buffers[rv_key].clone()
    bad_state.buffers[rv_key][0] = -1e-4
    ok_s, msg_s = validate_payload_finite(bad_state, spec)
    assert not ok_s and "running_var" in msg_s

    bad_delta = compute_delta(bad_state, base, spec)
    ok_d, msg_d = validate_payload_finite(bad_delta, spec)
    assert not ok_d and "running_var" in msg_d

    # Zero running_var is allowed (non-negative).
    zero_state = base.clone()
    zero_state.buffers[rv_key] = torch.zeros_like(base.buffers[rv_key])
    ok_z, _ = validate_payload_finite(zero_state, spec)
    assert ok_z

    # All 4 merge rules reject negative running_var submissions!
    for rule_name in ("delta_sgd", "delayed_nesterov", "weight_average", "quorum_diloco"):
        rule = create_federated_merge_rule(rule_name, quorum=1, outer_lr=0.5, staleness_decay="constant")
        pl = bad_delta if rule.payload_kind == "delta" else bad_state
        res = rule.merge(base, WorkerSubmission(1, 0, 2, rule.payload_kind, pl), spec, master_version=0)
        assert not res.accepted
        assert "running_var" in res.reason

    # 2. Direct _merge_buffers clamps *.running_var >= 0.0 and preserves int64 num_batches_tracked.
    m_bufs = {
        rv_key: torch.tensor([-0.01, 0.5], dtype=torch.float32),
        rm_key: torch.tensor([1.0, -1.0], dtype=torch.float32),
        nbt_key: torch.tensor(5, dtype=torch.int64),
    }
    w_bufs = {
        rv_key: torch.tensor([-0.02, 1.5], dtype=torch.bfloat16),
        rm_key: torch.tensor([3.0, 1.0], dtype=torch.bfloat16),
        nbt_key: torch.tensor(99, dtype=torch.int64),
    }
    merged_b = _merge_buffers(m_bufs, w_bufs, alpha=0.5)
    assert merged_b[rv_key].dtype == torch.float32
    assert float(merged_b[rv_key][0].item()) == 0.0
    assert float(merged_b[rv_key][1].item()) == pytest.approx(1.0, abs=1e-2)
    assert merged_b[rm_key].dtype == torch.float32
    assert torch.allclose(merged_b[rm_key], torch.tensor([2.0, 0.0]), atol=1e-2)
    assert merged_b[nbt_key].dtype == torch.int64
    assert int(merged_b[nbt_key].item()) == 5

    # 3. P2-6: QuorumDiLoCoMergeRule._apply_batch blends heterogeneous BF16 + FP32 worker buffers cleanly!
    w1 = base.clone()
    w2 = base.clone()
    for k in base.params:
        if k != "prior.z":
            w1.params[k] = base.params[k] + 0.02
            w2.params[k] = base.params[k] + 0.04
    w1.buffers[rm_key] = torch.full_like(base.buffers[rm_key], 4.0)
    w2.buffers[rm_key] = torch.full_like(base.buffers[rm_key], 6.0)
    w1.buffers[rv_key] = torch.full_like(base.buffers[rv_key], 2.0)
    w2.buffers[rv_key] = torch.full_like(base.buffers[rv_key], 4.0)
    w1.buffers[nbt_key] = base.buffers[nbt_key] + 10
    w2.buffers[nbt_key] = base.buffers[nbt_key] + 20

    d1 = compute_delta(w1, base, spec)
    d2 = compute_delta(w2, base, spec)
    # Simulate a heterogeneous BF16 worker sending BF16 buffers to an FP32 Master!
    d1.buffers[rm_key] = d1.buffers[rm_key].to(dtype=torch.bfloat16)
    d1.buffers[rv_key] = d1.buffers[rv_key].to(dtype=torch.bfloat16)

    q_rule = QuorumDiLoCoMergeRule(quorum=2, outer_lr=0.5, outer_momentum=0.0, staleness_decay="constant")
    o1 = q_rule.merge(base, WorkerSubmission(1, 0, 4, "delta", d1), spec, master_version=0)
    assert o1.accepted and o1.new_state is None
    o2 = q_rule.merge(base, WorkerSubmission(2, 0, 4, "delta", d2), spec, master_version=0)
    assert o2.accepted and o2.new_state is not None

    # Mean of worker1 (4.0, bf16) and worker2 (6.0, fp32) is 5.0; blended 0.5 with master!
    expected_rm = 0.5 * base.buffers[rm_key] + 0.5 * torch.full_like(base.buffers[rm_key], 5.0)
    expected_rv = (0.5 * base.buffers[rv_key] + 0.5 * torch.full_like(base.buffers[rv_key], 3.0)).clamp_min(0.0)
    assert o2.new_state.buffers[rm_key].dtype == torch.float32
    assert o2.new_state.buffers[rv_key].dtype == torch.float32
    assert torch.allclose(o2.new_state.buffers[rm_key], expected_rm, atol=2e-2)
    assert torch.allclose(o2.new_state.buffers[rv_key], expected_rv, atol=2e-2)
    assert o2.new_state.buffers[nbt_key].dtype == torch.int64
    assert torch.equal(o2.new_state.buffers[nbt_key], base.buffers[nbt_key])


# ==============================================================================
# 3. Async Reverse-Merge BN Buffer Smoothing (P1-5)
# ==============================================================================


def test_reverse_merge_bn_buffer_smoothing_single_device() -> None:
    """Verify compute_reverse_merge_buffers & apply_reverse_merge_state smooth BN stats safely."""
    cfg = _make_dcgan_bn_config(_DEFAULT_PRESET, num_particles=32, z_dim=8, batch_size=8, seed=113)
    trainer = ReferenceTrainer(cfg)
    trainer.update()
    spec = FederatedStateSpec.from_trainer(trainer)

    snap = extract_trainable_state(trainer, spec, include_optimizer=False, include_ema=True)
    master = snap.clone()
    cur = snap.clone()

    rm_key = next(k for k in snap.buffers if k.endswith(".running_mean"))
    rv_key = next(k for k in snap.buffers if k.endswith(".running_var"))
    nbt_key = next(k for k in snap.buffers if k.endswith(".num_batches_tracked"))

    # Setup distinct snap, master, cur buffers:
    # - running_mean: snap=1.0, master=2.0, cur=1.6 => delta = +0.6
    # - running_var:  snap=2.0, master=0.5, cur=1.0 => delta = -1.0 (master + 1.0*(-1.0) = -0.5 -> clamp 0.0!)
    # - num_batches_tracked: snap=3, master=5, cur=9 => max(5, 9) = 9 (int64!)
    snap.buffers[rm_key] = torch.full_like(snap.buffers[rm_key], 1.0)
    master.buffers[rm_key] = torch.full_like(snap.buffers[rm_key], 2.0)
    cur.buffers[rm_key] = torch.full_like(snap.buffers[rm_key], 1.6)

    snap.buffers[rv_key] = torch.full_like(snap.buffers[rv_key], 2.0)
    master.buffers[rv_key] = torch.full_like(snap.buffers[rv_key], 0.5)
    cur.buffers[rv_key] = torch.full_like(snap.buffers[rv_key], 1.0)

    snap.buffers[nbt_key] = torch.tensor(3, dtype=torch.int64)
    master.buffers[nbt_key] = torch.tensor(5, dtype=torch.int64)
    cur.buffers[nbt_key] = torch.tensor(9, dtype=torch.int64)

    # 1. With snap_buffers, alpha = 1.0:
    b_10 = compute_reverse_merge_buffers(cur.buffers, snap.buffers, master.buffers, spec, alpha=1.0)
    assert torch.allclose(b_10[rm_key], torch.full_like(snap.buffers[rm_key], 2.6), atol=1e-6)
    assert torch.equal(b_10[rv_key], torch.zeros_like(snap.buffers[rv_key]))  # clamped >= 0.0!
    assert b_10[nbt_key].dtype == torch.int64 and int(b_10[nbt_key].item()) == 9

    # 2. With snap_buffers, alpha = 0.5:
    b_05 = compute_reverse_merge_buffers(cur.buffers, snap.buffers, master.buffers, spec, alpha=0.5)
    assert torch.allclose(b_05[rm_key], torch.full_like(snap.buffers[rm_key], 2.3), atol=1e-6)
    assert torch.equal(b_05[rv_key], torch.zeros_like(snap.buffers[rv_key]))  # 0.5 + 0.5 * (-1.0) = 0.0
    assert b_05[nbt_key].dtype == torch.int64 and int(b_05[nbt_key].item()) == 9

    # 3. With snap_buffers, alpha = 0.25 -> positive running_var = 0.5 - 0.25 = 0.25:
    b_025 = compute_reverse_merge_buffers(cur.buffers, snap.buffers, master.buffers, spec, alpha=0.25)
    assert torch.allclose(b_025[rv_key], torch.full_like(snap.buffers[rv_key], 0.25), atol=1e-6)

    # 4. alpha = 0.0: exact copy of master everywhere (including int64 num_batches_tracked).
    b_00 = compute_reverse_merge_buffers(cur.buffers, snap.buffers, master.buffers, spec, alpha=0.0)
    assert torch.equal(b_00[rm_key], master.buffers[rm_key])
    assert torch.equal(b_00[rv_key], master.buffers[rv_key])
    assert torch.equal(b_00[nbt_key], master.buffers[nbt_key])

    # 5. Without snap_buffers (None): smooth interpolation (1 - alpha) * master + alpha * cur!
    b_nosnap = compute_reverse_merge_buffers(cur.buffers, None, master.buffers, spec, alpha=0.5)
    assert torch.allclose(b_nosnap[rm_key], torch.full_like(snap.buffers[rm_key], 1.8), atol=1e-6)
    assert torch.allclose(b_nosnap[rv_key], torch.full_like(snap.buffers[rv_key], 0.75), atol=1e-6)
    assert int(b_nosnap[nbt_key].item()) == 9

    # 6. NaN safety: corrupted overlap buffer falls back cleanly to master without poisoning other buffers.
    cur_nan = cur.clone()
    cur_nan.buffers[rm_key][0] = float("nan")
    b_safe = compute_reverse_merge_buffers(cur_nan.buffers, snap.buffers, master.buffers, spec, alpha=1.0)
    assert torch.equal(b_safe[rm_key], master.buffers[rm_key])
    assert bool(torch.isfinite(b_safe[rv_key]).all())

    # 7. SingleDeviceIsland.apply_reverse_merge updates BOTH live graph and ema_graph BN buffers!
    island = SingleDeviceIsland(trainer)
    apply_trainable_state(trainer, spec, cur, sync_optimizer_mode="local", apply_ema=False)
    island.apply_reverse_merge(master, snap, alpha=0.25, sync_optimizer_mode="local", apply_ema=True)
    after = island.extract_trainable_state(include_optimizer=False, include_ema=False)
    assert torch.allclose(after.buffers[rm_key], b_025[rm_key], atol=1e-6)
    assert torch.allclose(after.buffers[rv_key], b_025[rv_key], atol=1e-6)
    assert int(after.buffers[nbt_key].item()) == 9

    # Verify ema_graph also received the smoothed BN buffers when apply_ema=True.
    ema_bufs = {f"graph.{k}": v for k, v in trainer.ema_graph.named_buffers()}
    assert torch.allclose(ema_bufs[rm_key], b_025[rm_key], atol=1e-6)
    assert torch.allclose(ema_bufs[rv_key], b_025[rv_key], atol=1e-6)


# ==============================================================================
# 4. Master EMA + BN Alignment (P1-6)
# ==============================================================================


@pytest.mark.parametrize("ema_mode", ["master", "merge"])
def test_master_ema_and_bn_alignment_on_merge_commit(tmp_path: Path, ema_mode: str) -> None:
    """Both ema_mode='master' and ema_mode='merge' keep ema_graph weights & BN buffers aligned after merge."""
    cfg = _make_dcgan_bn_config(
        _DEFAULT_PRESET,
        num_particles=32,
        z_dim=8,
        batch_size=8,
        seed=121,
        ema=0.95,
        steps=40,
    )
    fed_cfg = resolve_federated_config(
        {
            "role": "master",
            "bind": "127.0.0.1:0",
            "merge_rule": "delta_sgd",
            "outer_lr": 0.5,
            "staleness_decay": "constant",
            "warmup_steps": 1,
            "sync_every_steps": 10,
            "ema_mode": ema_mode,
            "sync_optimizer_state": "local",
        }
    )
    assert fed_cfg is not None
    master_dir = tmp_path / f"master-ema-{ema_mode}"
    master = FederatedMasterExecution(cfg, federated_config=fed_cfg, run_dir=master_dir)
    try:
        master.start()
        master.update()  # step 1 -> active
        trainer = master.island.trainer
        spec = master.island.state_spec

        # Record frozen trunk buffers before merge to verify zero frozen mutation.
        frozen_bn_mean_before = trainer.ema_graph.models["discriminator"].frozen_trunk[1].running_mean.detach().clone()
        ema_params_before = {
            f"graph.{k}": v.detach().clone()
            for k, v in trainer.ema_graph.named_parameters()
        }

        base_state = master.island.extract_trainable_state(include_optimizer=False, include_ema=(ema_mode == "merge"))
        worker_state = base_state.clone()
        for k in spec.canonical_trainable_param_keys:
            if k != "prior.z":
                worker_state.params[k] = base_state.params[k] + 0.5
        if ema_mode == "merge" and worker_state.ema_params is not None:
            for k in worker_state.ema_params:
                if k != "prior.z":
                    worker_state.ema_params[k] = base_state.ema_params[k] + 0.4

        rm_key = next(k for k in base_state.buffers if k.endswith(".running_mean"))
        rv_key = next(k for k in base_state.buffers if k.endswith(".running_var"))
        worker_state.buffers[rm_key] = base_state.buffers[rm_key] + 1.2
        worker_state.buffers[rv_key] = base_state.buffers[rv_key] + 0.8

        delta = compute_delta(worker_state, base_state, spec)
        outcome = master.merge_rule.merge(
            base_state,
            WorkerSubmission(worker_id=1, base_version=0, local_steps=10, payload_kind="delta", payload=delta),
            spec,
            master_version=0,
        )
        assert outcome.accepted and outcome.new_state is not None

        # Commit directly through Master's _commit_merge_outcome.
        master._commit_merge_outcome(outcome, [], master_step=1)

        ema_params_after = {f"graph.{k}": v.detach().clone() for k, v in trainer.ema_graph.named_parameters()}
        live_params_after = {f"graph.{k}": v.detach().clone() for k, v in trainer.graph.named_parameters()}
        ema_bufs_after = {f"graph.{k}": v.detach().clone() for k, v in trainer.ema_graph.named_buffers()}
        live_bufs_after = {f"graph.{k}": v.detach().clone() for k, v in trainer.graph.named_buffers()}

        # 1. BN buffers on ema_graph MUST exactly match live trainer.graph's newly merged BN buffers!
        assert torch.equal(ema_bufs_after[rm_key], live_bufs_after[rm_key])
        assert torch.equal(ema_bufs_after[rv_key], live_bufs_after[rv_key])
        assert bool((ema_bufs_after[rv_key] >= 0.0).all())
        assert not torch.equal(ema_bufs_after[rm_key], base_state.buffers[rm_key])

        # 2. Check EMA trainable weights advanced properly!
        gen_w_key = next(k for k in spec.canonical_trainable_param_keys if k.startswith("graph.models.generator."))
        if ema_mode == "master":
            # Exact effective multi-step EMA decay: 0.95 ** 10!
            eff_decay = 0.95 ** 10
            expected_ema = ema_params_before[gen_w_key].lerp(live_params_after[gen_w_key], 1.0 - eff_decay)
            assert torch.allclose(ema_params_after[gen_w_key], expected_ema, atol=1e-6)
        else:
            assert outcome.new_state.ema_params is not None
            assert torch.allclose(ema_params_after[gen_w_key], outcome.new_state.ema_params[gen_w_key], atol=1e-6)

        # 3. Frozen subtree in ema_graph stayed bit-for-bit untouched!
        assert torch.equal(
            trainer.ema_graph.models["discriminator"].frozen_trunk[1].running_mean,
            frozen_bn_mean_before,
        )

        # 4. Eval forward pass on ema_graph produces finite outputs!
        with torch.no_grad():
            z = torch.randn(4, 8)
            out_img = trainer.ema_graph.models["generator"](z)
            assert out_img.shape == (4, 3, 8, 8)
            assert bool(torch.isfinite(out_img).all())
    finally:
        master.shutdown()


# ==============================================================================
# 5. ReplicatedIsland (2-rank Gloo) BN Reverse-Merge & Master EMA Broadcast Parity
# ==============================================================================


def test_replicated_gloo_reverse_merge_buffers_and_ema_decay_parity(tmp_path: Path) -> None:
    """Verify 2-rank Gloo ReplicatedIsland preserves exact reverse-apply & EMA decay broadcast parity."""
    from hypergan.federated.island import read_payload_file, write_payload_file

    # 1. Verify zero-pickle binary bundle codec round-trips snap_buffers (including int64 counters) identically.
    bundle_path = tmp_path / "reverse_bundle.hgfd"
    snap_bufs_sample = {
        "graph.models.generator.net.1.running_mean": torch.linspace(-1.0, 1.0, 8, dtype=torch.float32),
        "graph.models.generator.net.1.running_var": torch.linspace(0.1, 2.0, 8, dtype=torch.float32),
        "graph.models.generator.net.1.num_batches_tracked": torch.tensor(17, dtype=torch.int64),
    }
    write_payload_file(bundle_path, {"snap_buffers": snap_bufs_sample})
    loaded_bundle = read_payload_file(bundle_path)
    for k, expected_t in snap_bufs_sample.items():
        assert torch.equal(loaded_bundle["snap_buffers"][k], expected_t)

    # 2. Live 2-rank Gloo ReplicatedIsland with LayerNorm (compatible with replicated global-batch checks).
    raw = {
        "schema_version": 1,
        "defaults": _DEFAULT_PRESET,
        "training": {"steps": 10, "batch_size": 8, "device": "cpu", "seed": 131, "ema": 0.95},
        "optimizer": {"betas": [0.5, 0.999]},
        "prior": {"kind": "particles", "args": {"num_particles": 32, "z_dim": 4}},
        "components": {
            "generator": {
                "factory": "hndl",
                "inputs": {"x": "latent"},
                "args": {
                    "source": "linear(16)\nlayer_norm()\nrelu()\nlinear()",
                    "input_shape": ["B", 4],
                    "output_shape": ["B", 2],
                },
            },
            "discriminator": {
                "factory": "hndl",
                "inputs": {"x": "candidate"},
                "args": {
                    "source": "linear(16)\nlayer_norm()\nleaky_relu(0.2)\nlinear()",
                    "input_shape": ["B", 2],
                    "output_shape": ["B", 1],
                },
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 4}},
    }
    cfg = resolve_config(raw)

    profile = {
        "schema_version": 1,
        "execution": {
            "name": "cpu-replicated-gloo",
            "world_size": 2,
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": 2,
            "accumulation_steps": 1,
        },
        "aggregation": {
            "strategy": "parameter_average",
            "sync_every_steps": 4,
        },
    }
    run_dir = tmp_path / "gloo-norm-rev"
    attempt_dir = run_dir / "attempts" / "0001-norm"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    island = ReplicatedIsland.from_config(cfg, profile)
    ctx = AttemptContext(
        run_id="run-gloo-norm",
        attempt_id="0001-norm",
        attempt_index=1,
        run_dir=run_dir,
        attempt_dir=attempt_dir,
    )
    island.execution.configure_attempt(ctx, preview_every=0, on_event=None)
    try:
        island.start()
        spec = island.state_spec
        # HNDL LayerNorm affine params (e.g. "...nodes.n_n1.weight") must survive fed-info spec serialization!
        assert any(k.endswith(".weight") for k in spec.norm_param_keys)
        assert any(k.endswith(".bias") for k in spec.norm_param_keys)

        island.update()
        snap = island.extract_trainable_state(include_optimizer=False, include_ema=True)
        island.update()
        cur = island.extract_trainable_state(include_optimizer=False, include_ema=True)

        master = snap.clone()
        for k in spec.canonical_trainable_param_keys:
            master.params[k] = snap.params[k] + 0.05

        expected_params = compute_reverse_merge_tensors(cur.params, snap.params, master.params, spec, alpha=0.5)

        # fed-reverse-apply (with snap_buffers wired through IPC) across 2 Gloo ranks!
        island.apply_reverse_merge(
            master,
            snap,
            alpha=0.5,
            sync_step=2,
            sync_optimizer_mode="local",
            apply_ema=True,
        )
        applied = island.extract_trainable_state(include_optimizer=False, include_ema=True)
        for k in spec.canonical_trainable_param_keys:
            assert torch.allclose(applied.params[k], expected_params[k], atol=1e-5)

        # fed-apply with ema_update_decay (ema_mode="master" multi-step catch-up) across 2 Gloo ranks!
        ema_before = copy.deepcopy(applied.ema_params)
        assert ema_before is not None
        shifted = applied.clone()
        shifted.ema_params = None
        for k in spec.canonical_trainable_param_keys:
            if k != "prior.z":
                shifted.params[k] = applied.params[k] + 0.2

        island.apply_trainable_state(
            shifted,
            sync_step=2,
            sync_optimizer_mode="local",
            apply_ema=False,
            ema_update_decay=0.6,
        )
        after_ema = island.extract_trainable_state(include_optimizer=False, include_ema=True)
        assert after_ema.ema_params is not None
        gen_k = next(k for k in spec.canonical_trainable_param_keys if k.startswith("graph.models.generator."))
        expected_ema_g = ema_before[gen_k].lerp(shifted.params[gen_k], 0.4)
        assert torch.allclose(after_ema.ema_params[gen_k], expected_ema_g, atol=1e-5)

        # Training continues cleanly with zero replica divergence!
        cu = island.update()
        assert cu.step == 3
    finally:
        island.shutdown()


def test_end_to_end_dcgan_bn_async_overlap_master_and_worker(tmp_path: Path) -> None:
    """Live TCP loopback Master + async_sync Worker with DCGAN-BN & unified_v19/v18 completes cleanly."""
    import threading
    from hypergan.federated.worker import FederatedWorkerRunner

    cfg = _make_dcgan_bn_config(
        _DEFAULT_PRESET,
        num_particles=32,
        z_dim=8,
        batch_size=8,
        seed=137,
        ema=0.95,
        steps=16,
    )
    master_fed = resolve_federated_config(
        {
            "role": "master",
            "bind": "127.0.0.1:0",
            "merge_rule": "delta_sgd",
            "outer_lr": 0.5,
            "staleness_decay": "constant",
            "warmup_steps": 1,
            "cooldown_steps": 0,
            "sync_every_steps": 2,
            "wire_dtype": "bfloat16",
            "sync_optimizer_state": "moments_only",
            "ema_mode": "master",
            "async_sync": True,
            "reverse_merge_alpha": 0.5,
            "max_overlap_steps": 2,
            "stop_on": "effective_steps",
        }
    )
    assert master_fed is not None
    master = FederatedMasterExecution(cfg, federated_config=master_fed, run_dir=tmp_path / "master")
    worker_receipt: dict[str, Any] = {}
    worker_err: list[BaseException] = []

    try:
        master.start()
        assert master.coordinator is not None
        uri = master.coordinator.uri

        worker_fed = resolve_federated_config(
            {
                "role": "worker",
                "master": uri,
                "merge_rule": "delta_sgd",
                "sync_every_steps": 2,
                "wire_dtype": "bfloat16",
                "sync_optimizer_state": "moments_only",
                "ema_mode": "master",
                "async_sync": True,
                "reverse_merge_alpha": 0.5,
                "max_overlap_steps": 2,
                "connect_timeout": 10.0,
                "sync_timeout": 10.0,
                "heartbeat_interval": 0.2,
            }
        )
        assert worker_fed is not None

        def _run_worker() -> None:
            try:
                runner = FederatedWorkerRunner(
                    cfg,
                    tmp_path / "worker",
                    federated_config=worker_fed,
                    stop_after_steps=8,
                    quiet=True,
                )
                worker_receipt.update(runner.run())
            except BaseException as exc:
                worker_err.append(exc)

        wt = threading.Thread(target=_run_worker, daemon=True)
        wt.start()

        for _ in range(40):
            if master.training_complete:
                break
            master.update()
            if not wt.is_alive() and master._syncs_applied >= 1:
                break
        wt.join(timeout=15.0)
        assert not wt.is_alive(), "Worker thread did not exit cleanly"
        assert not worker_err, f"Worker failed: {worker_err!r}"
        assert worker_receipt.get("sync_count", 0) >= 1
        assert worker_receipt.get("rejected_count", 0) == 0
        assert master._syncs_applied >= 1

        # Verify Master's live graph AND ema_graph BN running_var are finite and >= 0, and eval forward works!
        trainer = master.island.trainer
        for mod in (trainer.graph, trainer.ema_graph):
            for k, b in mod.named_buffers():
                assert bool(torch.isfinite(b).all()), f"Non-finite buffer {k}"
                if k.endswith(".running_var"):
                    assert bool((b >= 0.0).all()), f"Negative running_var in {k}"
        with torch.no_grad():
            sample = trainer.ema_graph.models["generator"](torch.randn(4, 8))
            assert bool(torch.isfinite(sample).all())
    finally:
        master.shutdown()


def test_concurrent_inprocess_trainers_do_not_collide_on_fwad_dual_level() -> None:
    """Two ReferenceTrainers stepping concurrently on separate threads never raise Nested forward mode AD."""
    import threading

    cfg_a = _make_dcgan_bn_config(_DEFAULT_PRESET, num_particles=32, z_dim=8, batch_size=8, seed=201, steps=8)
    cfg_b = _make_dcgan_bn_config(_DEFAULT_PRESET, num_particles=32, z_dim=8, batch_size=8, seed=202, steps=8)
    trainer_a = ReferenceTrainer(cfg_a)
    trainer_b = ReferenceTrainer(cfg_b)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _run(tr: ReferenceTrainer) -> None:
        try:
            barrier.wait(timeout=5.0)
            for _ in range(4):
                row, _ = tr.update()
                assert torch.isfinite(torch.tensor(row["d_loss"]))
                assert torch.isfinite(torch.tensor(row["g_loss"]))
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_run, args=(trainer_a,), daemon=True)
    tb = threading.Thread(target=_run, args=(trainer_b,), daemon=True)
    ta.start()
    tb.start()
    ta.join(timeout=30.0)
    tb.join(timeout=30.0)
    assert not ta.is_alive() and not tb.is_alive()
    assert not errors, f"Concurrent in-process trainers failed: {errors!r}"
