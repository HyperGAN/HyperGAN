"""End-to-end integration and convergence tests for native ParticleGAN BiGAN.

Driven by real ``hypergan-model/1`` TOML configurations with zero extra
dependencies (pure PyTorch + HNDL/MLP), covering:
- Compact 16-symbol discrete hypercube ``{-1, +1}^4`` BiGAN convergence with
  zero-sigma ``ParticlePrior``, **only** ``joint = true`` adversarial +
  ``prior`` losses (zero MSE, zero KL), live ``real_score`` / encoder
  gradients, separate ``role = "encoder"`` optimizer group, active
  ``feydy_atomic_v21`` ledger, and active ``fwAD`` R1/R2 critic penalty.
- Both 1-arg concat ``D([x, z])`` and 2-arg mixed-rank dict ``D(x, z)`` TOML
  configs through ``hypergan validate`` (static + ``--runtime``),
  ``hypergan model --write``, and ``hg.train``.
- EMA tracking of ``encoder`` weights, checkpoint save/resume (including
  config-free ``hypergan resume`` via ``hg.lift``), bitwise restoration of
  ``encoder``, ``ema_graph`` encoder, 3-group ``opt_g``, and ``bigan_state``,
  plus continuous vs save-resume parity.
- Federated BiGAN training via loopback TCP master/worker sync and full
  multi-process ``hypergan train --federated local``.
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import hypergan as hg
from hypergan.checkpoint_compatibility import CURRENT_VERSION
from hypergan.checkpoints import read_checkpoint, restore_trainer, write_checkpoint
from hypergan.cli import main as cli_main
from hypergan.config import fingerprint
from hypergan.federated.config import FederatedConfig
from hypergan.federated.master import FederatedMasterExecution
from hypergan.federated.worker import join_federated_swarm
from hypergan.metrics import validate_update_scalars
from hypergan.training import ReferenceTrainer

_THIS_MOD = "tests.reference.test_bigan_e2e"

NUM_SYMBOLS = 16
SYMBOL_DIM = 4
DEFAULT_BIT_TOL = 0.25

_BIT_WEIGHTS = torch.tensor([1 << k for k in range(SYMBOL_DIM)], dtype=torch.long)
HYPERCUBE4_CORNERS = torch.tensor(
    [[1.0 if ((s >> k) & 1) else -1.0 for k in range(SYMBOL_DIM)] for s in range(NUM_SYMBOLS)],
    dtype=torch.float32,
)


# ==============================================================================
# Pure-PyTorch Synthetic Fixtures (Zero Extra Dependencies)
# ==============================================================================


class Hypercube4Data:
    """Uniform i.i.d. 16-symbol discrete binary hypercube {-1, +1}^4 fixture."""

    resume_stateless = True

    def __init__(self, bits: int = SYMBOL_DIM) -> None:
        self.bits = int(bits)
        self.corners = torch.tensor(
            [[1.0 if ((s >> k) & 1) else -1.0 for k in range(self.bits)] for s in range(1 << self.bits)],
            dtype=torch.float32,
        )

    def __call__(self, batch_size: int, *, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, len(self.corners), (int(batch_size),), generator=generator)
        return {"real": self.corners[idx].clone()}


class ContinuousImageData:
    """Compact 4D image (B, 2, 4, 4) continuous fixture for 2-arg dict D(x, z)."""

    resume_stateless = True

    def __init__(self, channels: int = 2, size: int = 4) -> None:
        self.channels = int(channels)
        self.size = int(size)

    def __call__(self, batch_size: int, *, generator: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        real = torch.randn(int(batch_size), self.channels, self.size, self.size, generator=generator) * 0.5
        return {"real": real}


class ImageGenerator(nn.Module):
    """Tiny 2D latent -> 4D image generator for 2-arg dict BiGAN TOML tests."""

    def __init__(self, z_dim: int = 4, channels: int = 2, size: int = 4, hidden: int = 24) -> None:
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


class ImageEncoder(nn.Module):
    """Tiny 4D image -> 2D latent encoder for 2-arg dict BiGAN TOML tests."""

    def __init__(self, channels: int = 2, size: int = 4, z_dim: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, 6, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.head = nn.Linear(6 * size * size, z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv(x))
        return self.head(h.reshape(x.shape[0], -1))


class TwoArgImageCritic(nn.Module):
    """Two-port joint critic D(x, z) consuming mixed-rank (4D image, 2D latent)."""

    def __init__(self, channels: int = 2, size: int = 4, z_dim: int = 4, hidden: int = 24) -> None:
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


# ==============================================================================
# Discrete Hypercube BiGAN Scoring & TOML Builders
# ==============================================================================


def _decode_hypercube4(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    snapped = torch.where(values >= 0.0, 1.0, -1.0)
    bits = (values >= 0.0).to(torch.long)
    symbol_ids = (bits * _BIT_WEIGHTS.to(bits.device)).sum(dim=-1)
    return snapped, symbol_ids


def score_hypercube4_bigan(
    z_particles: torch.Tensor,
    endpoints: torch.Tensor,
    encoded_canonical: torch.Tensor,
    recon_canonical: torch.Tensor,
    *,
    bit_tol: float = DEFAULT_BIT_TOL,
) -> dict[str, float | int]:
    """Score forward generation, round-trip G(E(x)) accuracy, and 1-to-1 particle bijection."""
    z_cpu = z_particles.detach().cpu().float()
    end_cpu = endpoints.detach().cpu().float()
    enc_cpu = encoded_canonical.detach().cpu().float()
    rec_cpu = recon_canonical.detach().cpu().float()

    finite_mask = (
        torch.isfinite(z_cpu).all(dim=-1)
        & torch.isfinite(end_cpu).all(dim=-1)
        & torch.isfinite(enc_cpu).all(dim=-1)
        & torch.isfinite(rec_cpu).all(dim=-1)
    )
    finite_fraction = float(finite_mask.float().mean().item())

    snapped_fwd, ids_fwd = _decode_hypercube4(end_cpu)
    err_fwd = (end_cpu - snapped_fwd).abs()
    valid_fwd = (err_fwd <= bit_tol).all(dim=-1)
    valid_particle_fraction = float(valid_fwd.float().mean().item())
    valid_unique_symbols = int(ids_fwd[valid_fwd].unique().numel())
    rms_bit_error = float(err_fwd.pow(2).mean().sqrt().item())

    canonical_ids = torch.arange(NUM_SYMBOLS, dtype=torch.long)
    _, ids_rec = _decode_hypercube4(rec_cpu)
    err_rec = (rec_cpu - HYPERCUBE4_CORNERS).abs()
    recon_sign_exact_symbols = int((ids_rec == canonical_ids).sum().item())
    recon_valid_exact_symbols = int(((ids_rec == canonical_ids) & (err_rec <= bit_tol).all(dim=-1)).sum().item())
    recon_rms_bit_error = float(err_rec.pow(2).mean().sqrt().item())

    dists = torch.cdist(enc_cpu, z_cpu)
    nearest_pid = dists.argmin(dim=-1)
    encoder_particle_bijection_symbols = int(nearest_pid.unique().numel())
    encoder_cycle_match_symbols = int((ids_fwd[nearest_pid] == canonical_ids).sum().item())

    return {
        "finite_fraction": finite_fraction,
        "valid_particle_fraction": valid_particle_fraction,
        "valid_unique_symbols": valid_unique_symbols,
        "rms_bit_error": rms_bit_error,
        "recon_sign_exact_symbols": recon_sign_exact_symbols,
        "recon_valid_exact_symbols": recon_valid_exact_symbols,
        "recon_rms_bit_error": recon_rms_bit_error,
        "encoder_particle_bijection_symbols": encoder_particle_bijection_symbols,
        "encoder_cycle_match_symbols": encoder_cycle_match_symbols,
    }


def _hypercube4_bigan_toml(
    *,
    steps: int = 300,
    batch_size: int = 32,
    hidden: int = 64,
    seed: int = 42,
    ema: float = 0.0,
    lr_floor: float | None = None,
) -> str:
    extra_train = f"lr_floor = {lr_floor}\n" if lr_floor is not None else ""
    return f"""format = "hypergan-model/1"
name = "test/hypercube4-bigan"
defaults = "particlegan:unified_v21"

[data]
factory = "{_THIS_MOD}:Hypercube4Data"
args = {{ bits = {SYMBOL_DIM} }}

[prior]
kind = "particles"
z_dim = {SYMBOL_DIM}
num_particles = {NUM_SYMBOLS}

[networks.generator]
role = "generator"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", {SYMBOL_DIM}]
output_shape = ["B", {SYMBOL_DIM}]
inputs = {{ z = "latent" }}

[networks.encoder]
role = "encoder"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", {SYMBOL_DIM}]
output_shape = ["B", {SYMBOL_DIM}]
inputs = {{ x = "batch.real" }}

[networks.real_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = {{ x = ["B", {SYMBOL_DIM}], z = ["B", {SYMBOL_DIM}] }}
output_shape = ["B", {SYMBOL_DIM * 2}]
inputs = {{ x = "batch.real", z = "encoder" }}
trainable = false

[networks.fake_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = {{ x = ["B", {SYMBOL_DIM}], z = ["B", {SYMBOL_DIM}] }}
output_shape = ["B", {SYMBOL_DIM * 2}]
inputs = {{ x = "generated", z = "latent" }}
trainable = false

[networks.discriminator]
role = "critic"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", {SYMBOL_DIM * 2}]
output_shape = ["B", 1]
inputs = {{ x = "candidate" }}

[[losses]]
type = "adversarial"
critic = "discriminator"
real = "real_pair"
fake = "fake_pair"
joint = true
penalty = 1.0

[[losses]]
type = "prior"
weight = 0.02

[train]
steps = {steps}
batch_size = {batch_size}
device = "cpu"
seed = {seed}
initialization = "deterministic_orthogonal"
ema = {ema}
{extra_train}"""


def _two_arg_bigan_toml(
    *,
    steps: int = 6,
    batch_size: int = 8,
    seed: int = 41,
    ema: float = 0.9,
    lr_floor: float = 1.0,
) -> str:
    return f"""format = "hypergan-model/1"
name = "test/bigan-2arg-image"
defaults = "particlegan:unified_v21"

[data]
factory = "{_THIS_MOD}:ContinuousImageData"
args = {{ channels = 2, size = 4 }}

[prior]
kind = "particles"
z_dim = 4
num_particles = 16

[networks.generator]
role = "generator"
module = "{_THIS_MOD}:ImageGenerator"
args = {{ z_dim = 4, channels = 2, size = 4, hidden = 24 }}
inputs = {{ z = "latent" }}

[networks.encoder]
role = "encoder"
module = "{_THIS_MOD}:ImageEncoder"
args = {{ channels = 2, size = 4, z_dim = 4 }}
inputs = {{ x = "batch.real" }}

[networks.discriminator]
role = "critic"
module = "{_THIS_MOD}:TwoArgImageCritic"
args = {{ channels = 2, size = 4, z_dim = 4, hidden = 24 }}
inputs = {{ x = "candidate.x", z = "candidate.z" }}

[[losses]]
type = "adversarial"
critic = "discriminator"
real = {{ x = "batch.real", z = "encoder" }}
fake = {{ x = "generated", z = "latent" }}
joint = true
penalty = 1.0

[[losses]]
type = "prior"
weight = 0.02

[train]
steps = {steps}
batch_size = {batch_size}
device = "cpu"
seed = {seed}
ema = {ema}
lr_floor = {lr_floor}
"""


def _hndl_federated_bigan_toml(
    *,
    steps: int = 480,
    batch_size: int = 32,
    hidden: int = 64,
    seed: int = 53,
    ema: float = 0.9,
) -> str:
    """Self-contained pure-HNDL + builtin gaussian_grid BiGAN TOML for multi-process federated tests."""
    return f"""format = "hypergan-model/1"
name = "test/bigan-federated-local"
defaults = "particlegan:unified_v21"

[data]
builtin = "gaussian_grid"

[prior]
kind = "particles"
z_dim = 4
num_particles = 16

[networks.generator]
role = "generator"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = {{ z = "latent" }}

[networks.encoder]
role = "encoder"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 2]
output_shape = ["B", 4]
inputs = {{ x = "batch.real" }}

[networks.real_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = {{ x = ["B", 2], z = ["B", 4] }}
output_shape = ["B", 6]
inputs = {{ x = "batch.real", z = "encoder" }}
trainable = false

[networks.fake_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = {{ x = ["B", 2], z = ["B", 4] }}
output_shape = ["B", 6]
inputs = {{ x = "generated", z = "latent" }}
trainable = false

[networks.discriminator]
role = "critic"
source = "linear({hidden})\\nleaky_relu(0.2)\\nlinear({hidden})\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 6]
output_shape = ["B", 1]
inputs = {{ x = "candidate" }}

[[losses]]
type = "adversarial"
critic = "discriminator"
real = "real_pair"
fake = "fake_pair"
joint = true
penalty = 1.0

[[losses]]
type = "prior"
weight = 0.02

[train]
steps = {steps}
batch_size = {batch_size}
device = "cpu"
seed = {seed}
ema = {ema}
lr_floor = 1.0
"""


def _assert_nested_equal(left: Any, right: Any, path: str = "root") -> None:
    assert type(left) is type(right), f"Type mismatch at {path}: {type(left)} != {type(right)}"
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), f"Tensor mismatch at {path}"
    elif isinstance(left, dict):
        assert set(left) == set(right), f"Dict keys mismatch at {path}: {set(left) ^ set(right)}"
        for key in left:
            _assert_nested_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f"Length mismatch at {path}"
        for idx, (a, b) in enumerate(zip(left, right)):
            _assert_nested_equal(a, b, f"{path}[{idx}]")
    else:
        assert left == right, f"Value mismatch at {path}: {left!r} != {right!r}"


def _assert_nested_finite(value: Any, path: str = "root") -> None:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            if path.endswith("atomic_ledger.row_dist"):
                assert not torch.isnan(value).any(), f"NaN in {path}"
                assert not torch.isneginf(value).any(), f"-inf in {path}"
            else:
                assert torch.isfinite(value).all(), f"Nonfinite tensor at {path}"
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_nested_finite(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_nested_finite(item, f"{path}[{idx}]")


# ==============================================================================
# 1. Discrete Hypercube BiGAN Convergence (Pure 2-Loss: Adversarial + Prior)
# ==============================================================================


def test_discrete_hypercube_bigan_convergence_from_toml(tmp_path: Path) -> None:
    """Pure 2-loss (adversarial joint=true + prior; zero MSE, zero KL) 16-symbol BiGAN converges 16/16."""
    toml_path = tmp_path / "hypercube4_bigan.toml"
    toml_path.write_text(_hypercube4_bigan_toml(steps=500, batch_size=32, hidden=64, seed=42), encoding="utf-8")

    model = hg.load(toml_path)
    cfg = hg.resolve(model)
    assert cfg["objectives"] == [], "Must train with zero MSE and zero KL auxiliary objectives"
    assert cfg["adversarial"]["joint"] is True
    assert cfg["prior"]["kind"] == "particles"
    assert cfg["components"]["encoder"]["role"] == "encoder"

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer = ReferenceTrainer(cfg)
        assert type(trainer.prior).__name__ == "ParticlePrior"
        assert getattr(trainer.prior, "sigma", None) is None

        # Separate role="encoder" group in UnifiedV21Optimizer.
        roles_algs = [(g.get("role"), g.get("algorithm")) for g in trainer.opt_g.param_groups]
        assert roles_algs == [
            ("generator", "unified_v21_equil"),
            ("encoder", "unified_v21_equil"),
            ("prior", "unified_prior"),
        ]

        term = trainer.program.adversarial_terms[0]
        assert term.joint is True
        assert term.penalty is True
        assert type(term.penalty_fn).__name__ == "UnifiedV21CriticPenalty"

        enc = trainer.graph.models["encoder"]
        gen = trainer.graph.models["generator"]

        # Instrument step 1 to prove live real_score.requires_grad, joint_g_loss dispatch,
        # non-zero encoder gradients from joint_g_loss, and zero D-step grad leak.
        probe: dict[str, Any] = {"joint_calls": 0, "g_calls": 0}
        orig_opt_d_step = trainer.opt_d.step
        orig_joint_g_loss = term.gan.joint_g_loss
        orig_g_loss = term.gan.g_loss
        orig_opt_g_step = trainer.opt_g.step

        def spy_opt_d_step(*args: Any, **kwargs: Any) -> Any:
            probe["d_step_enc_has_grad"] = any(p.grad is not None for p in enc.parameters())
            return orig_opt_d_step(*args, **kwargs)

        def spy_joint_g_loss(fake_score: torch.Tensor, real_score: torch.Tensor) -> torch.Tensor:
            probe["joint_calls"] += 1
            probe["fake_requires_grad"] = bool(fake_score.requires_grad)
            probe["real_requires_grad"] = bool(real_score.requires_grad)
            return orig_joint_g_loss(fake_score, real_score)

        def spy_g_loss(fake_score: torch.Tensor, real_score: torch.Tensor) -> torch.Tensor:
            probe["g_calls"] += 1
            return orig_g_loss(fake_score, real_score)

        def spy_opt_g_step(*args: Any, **kwargs: Any) -> Any:
            enc_grad_sq = sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in enc.parameters()
                if p.grad is not None
            )
            probe["enc_grad_norm"] = enc_grad_sq**0.5
            return orig_opt_g_step(*args, **kwargs)

        trainer.opt_d.step = spy_opt_d_step
        term.gan.joint_g_loss = spy_joint_g_loss
        term.gan.g_loss = spy_g_loss
        trainer.opt_g.step = spy_opt_g_step
        try:
            row1, _ = trainer.update()
        finally:
            trainer.opt_d.step = orig_opt_d_step
            term.gan.joint_g_loss = orig_joint_g_loss
            term.gan.g_loss = orig_g_loss
            trainer.opt_g.step = orig_opt_g_step

        validate_update_scalars(row1, 0)
        assert probe["d_step_enc_has_grad"] is False
        assert probe["joint_calls"] == 1
        assert probe["g_calls"] == 0
        assert probe["fake_requires_grad"] is True
        assert probe["real_requires_grad"] is True
        assert probe["enc_grad_norm"] > 0.0
        assert row1["grad_norm/encoder"] > 0.0
        assert row1["gradient_penalty"] > 0.0

        max_gp = float(row1["gradient_penalty"])
        for _ in range(2, 501):
            row, _ = trainer.update()
            max_gp = max(max_gp, float(row["gradient_penalty"]))

        validate_update_scalars(row, 0)
        assert max_gp > 0.0
        assert getattr(trainer.opt_d.record, "atomic_ledger_initialized", False) is True

        gen.eval()
        enc.eval()
        with torch.no_grad():
            z_table = trainer.prior.z.detach()
            endpoints = gen(z_table)
            encoded_canonical = enc(HYPERCUBE4_CORNERS)
            recon_canonical = gen(encoded_canonical)

        metrics = score_hypercube4_bigan(z_table, endpoints, encoded_canonical, recon_canonical)
        assert metrics["finite_fraction"] == 1.0, metrics
        assert metrics["valid_particle_fraction"] == 1.0, metrics
        assert metrics["valid_unique_symbols"] == NUM_SYMBOLS, metrics
        assert metrics["recon_sign_exact_symbols"] == NUM_SYMBOLS, metrics
        assert metrics["recon_valid_exact_symbols"] == NUM_SYMBOLS, metrics
        assert metrics["encoder_particle_bijection_symbols"] == NUM_SYMBOLS, metrics
        assert metrics["encoder_cycle_match_symbols"] == NUM_SYMBOLS, metrics
        assert metrics["rms_bit_error"] <= 0.12, metrics
        assert metrics["recon_rms_bit_error"] <= 0.12, metrics
    finally:
        torch.set_num_threads(prev_threads)

    # Also verify full hg.train orchestration from the same TOML file.
    smoke_model = hg.override(model, {"train.steps": 12})
    run = hg.train(smoke_model, tmp_path / "hg-train-run", checkpoint_every=12, preview_every=0)
    assert run.step == 12
    assert run.manifest["status"] == "complete"
    assert (run.path / "model.json").is_file()


# ==============================================================================
# 2. Full System Integration: 1-Arg Concat & 2-Arg Dict TOML, Validate, Model
# ==============================================================================


@pytest.mark.parametrize("pattern", ["concat_1arg", "dict_2arg"])
def test_bigan_toml_validate_runtime_train_and_model_write(tmp_path: Path, pattern: str) -> None:
    """Both 1-arg concat D([x, z]) and 2-arg dict D(x, z) work across validate, train, and model --write."""
    toml_path = tmp_path / f"bigan_{pattern}.toml"
    if pattern == "concat_1arg":
        toml_path.write_text(_hypercube4_bigan_toml(steps=6, batch_size=16, hidden=24, seed=19), encoding="utf-8")
    else:
        toml_path.write_text(_two_arg_bigan_toml(steps=6, batch_size=8, seed=23, ema=0.9), encoding="utf-8")

    # Static Torch-free validation and worker-spawned --runtime validation.
    assert cli_main(["validate", str(toml_path)]) == 0
    assert cli_main(["validate", "--runtime", str(toml_path)]) == 0

    # End-to-end hg.train execution with live encoder gradients & fwAD penalty.
    run_dir = tmp_path / f"run_{pattern}"
    run = hg.train(hg.load(toml_path), run_dir, checkpoint_every=6, preview_every=0)
    assert run.step == 6
    assert run.manifest["status"] == "complete"

    # Verify step metrics logged live positive encoder gradients and fwAD penalty.
    events_path = run_dir / "events.jsonl"
    train_events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("event") == "train"
    ]
    assert train_events
    assert any(ev["metrics"].get("grad_norm/encoder", 0.0) > 0.0 for ev in train_events)
    assert any(ev["metrics"].get("loss/gradient_penalty", 0.0) > 0.0 for ev in train_events)

    # Verify hypergan model --write records role="encoder", optimizer_group="encoder", joint=true, live real/encoder grads.
    assert cli_main(["model", str(run_dir), "--write"]) == 0
    model_json = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
    assert "encoder" in model_json["components"]
    assert model_json["components"]["encoder"]["parameters"]["trainable"] > 0

    desc = hg.describe(run_dir)
    nets = {entry["name"]: entry for entry in desc["networks"]}
    assert nets["encoder"]["role"] == "encoder"
    assert nets["encoder"]["optimizer_group"] == "encoder"
    assert desc["optimizers"]["encoder"]["components"] == ["encoder"]
    assert "encoder" not in desc["optimizers"]["generator"]["components"]

    d_adv = [t for t in desc["losses"]["discriminator"] if t["kind"] == "adversarial_d"]
    g_adv = [t for t in desc["losses"]["generator"] if t["kind"] == "adversarial_g"]
    assert len(d_adv) == 1 and d_adv[0]["joint"] is True
    assert d_adv[0]["detach"] == ["real sample", "fake sample"]
    assert len(g_adv) == 1 and g_adv[0]["joint"] is True
    assert g_adv[0]["detach"] == []


# ==============================================================================
# 3. EMA Tracking + Checkpoint Save/Resume (Encoder, EMA, 3-Group opt_g, bigan_state)
# ==============================================================================


def test_bigan_ema_checkpoint_save_and_resume_restores_all_state(tmp_path: Path) -> None:
    """EMA tracks encoder; save+resume restores encoder, ema_graph encoder, 3-group opt_g, and bigan_state."""
    toml_path = tmp_path / "bigan_ckpt.toml"
    toml_path.write_text(_two_arg_bigan_toml(steps=6, batch_size=8, seed=41, ema=0.9, lr_floor=1.0), encoding="utf-8")

    # Capture step-0 baseline encoder parameters from the same deterministic TOML config.
    cfg6 = hg.resolve(hg.load(toml_path))
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        init_trainer = ReferenceTrainer(copy.deepcopy(cfg6))
        init_enc_sd = {k: v.detach().clone() for k, v in init_trainer.graph.models["encoder"].state_dict().items()}
    finally:
        torch.set_num_threads(prev_threads)

    run_dir = tmp_path / "ckpt-run"
    run = hg.train(hg.load(toml_path), run_dir, checkpoint_every=3, preview_every=0)
    assert run.step == 6

    # Inspect step-6 checkpoint directly.
    _, ckpt_info, ckpt_state = read_checkpoint(run_dir)
    assert ckpt_info["step"] == 6

    enc_keys = [k for k in ckpt_state["graph"] if k.startswith("models.encoder.")]
    assert enc_keys
    assert any(not torch.equal(ckpt_state["graph"][k], init_enc_sd[k.removeprefix("models.encoder.")]) for k in enc_keys)
    assert any(not torch.equal(ckpt_state["ema_graph"][k], init_enc_sd[k.removeprefix("models.encoder.")]) for k in enc_keys)
    # With ema=0.9, EMA encoder weights lag live encoder weights rather than staying equal or frozen.
    assert any(not torch.equal(ckpt_state["ema_graph"][k], ckpt_state["graph"][k]) for k in enc_keys)

    # 3-group opt_g state (generator, encoder, prior) and non-empty bigan_state in opt_d.
    opt_g_sd = ckpt_state["optimizers"][0]
    assert [g.get("role") for g in opt_g_sd["param_groups"]] == ["generator", "encoder", "prior"]
    enc_param_ids = set(opt_g_sd["param_groups"][1]["params"])
    assert enc_param_ids and all(pid in opt_g_sd["state"] for pid in enc_param_ids)

    opt_d_sd = ckpt_state["optimizers"][1]
    bigan_state = opt_d_sd["regularizer"]["record"]["unified_v21"]["cond_fiber_bank"].get("bigan_state")
    assert isinstance(bigan_state, dict) and len(bigan_state) > 0
    _assert_nested_finite(bigan_state, "bigan_state")

    # Restore into a fresh ReferenceTrainer and assert exact state parity + exact continuation vs unbroken run.
    cfg10 = hg.resolve(hg.override(hg.load(toml_path), {"train.steps": 10}))
    torch.set_num_threads(1)
    try:
        restored = ReferenceTrainer(copy.deepcopy(cfg10))
        restore_trainer(restored, ckpt_state)
        assert restored.step == 6

        for k in enc_keys:
            assert torch.equal(restored.graph.state_dict()[k], ckpt_state["graph"][k])
            assert torch.equal(restored.ema_graph.state_dict()[k], ckpt_state["ema_graph"][k])
        _assert_nested_equal(restored.opt_g.state_dict(), opt_g_sd, "opt_g")
        restored_bigan_state = (
            restored.opt_d.state_dict()["regularizer"]["record"]["unified_v21"]["cond_fiber_bank"].get("bigan_state")
        )
        _assert_nested_equal(restored_bigan_state, bigan_state, "bigan_state")

        # Continuous 10-step oracle vs checkpointed 6 -> save -> restore -> 10 parity.
        continuous = ReferenceTrainer(copy.deepcopy(cfg10))
        ckpt_dir = tmp_path / "parity-run"
        ckpt_dir.mkdir()
        last_batch = None
        for _ in range(6):
            _, last_batch = continuous.update()
        snap_meta = {
            "run_id": "parity",
            "attempt_id": "0001",
            "config_sha256": fingerprint(cfg10),
            "config": cfg10,
            "runtime": {},
            "data_contract": {},
            "implementation": {},
            "hypergan_checkpoint_version": CURRENT_VERSION,
            "next_sample_sequence": 1,
        }
        ckpt_path = write_checkpoint(ckpt_dir, continuous, last_batch, snap_meta)
        _, _, snap_state = read_checkpoint(ckpt_dir, ckpt_path)
        replayed = ReferenceTrainer(copy.deepcopy(cfg10))
        restore_trainer(replayed, snap_state)

        for _ in range(4):
            row_c, _ = continuous.update()
            row_r, _ = replayed.update()
            validate_update_scalars(row_r, 0)
            assert row_r["g_loss"] == pytest.approx(row_c["g_loss"], rel=1e-6, abs=1e-6)
            assert row_r["grad_norm/encoder"] == pytest.approx(row_c["grad_norm/encoder"], rel=1e-6, abs=1e-6)

        for name in ("graph", "ema_graph", "prior", "ema_prior"):
            _assert_nested_equal(
                getattr(replayed, name).state_dict(),
                getattr(continuous, name).state_dict(),
                name,
            )
    finally:
        torch.set_num_threads(prev_threads)

    # Full config-free CLI resume (exercises hg.lift() on 2-arg dict joint BiGAN).
    rc = cli_main(["resume", str(run_dir), "--steps", "10", "--checkpoint-every", "4", "--no-previews"])
    assert rc == 0
    resumed_run = hg.open_run(run_dir)
    assert resumed_run.step == 10
    assert resumed_run.manifest["status"] == "complete"

    _, ckpt10_info, ckpt10_state = read_checkpoint(run_dir)
    assert ckpt10_info["step"] == 10
    assert [g.get("role") for g in ckpt10_state["optimizers"][0]["param_groups"]] == ["generator", "encoder", "prior"]
    assert any(not torch.equal(ckpt10_state["graph"][k], ckpt_state["graph"][k]) for k in enc_keys)
    assert any(not torch.equal(ckpt10_state["ema_graph"][k], ckpt_state["ema_graph"][k]) for k in enc_keys)
    bigan10 = ckpt10_state["optimizers"][1]["regularizer"]["record"]["unified_v21"]["cond_fiber_bank"].get("bigan_state")
    assert isinstance(bigan10, dict) and len(bigan10) > 0
    _assert_nested_finite(ckpt10_state["graph"], "ckpt10.graph")
    _assert_nested_finite(ckpt10_state["ema_graph"], "ckpt10.ema_graph")
    _assert_nested_finite(bigan10, "ckpt10.bigan_state")


# ==============================================================================
# 4. Federated BiGAN (--federated local + Deterministic Loopback TCP Sync)
# ==============================================================================


def test_bigan_federated_local_end_to_end(tmp_path: Path) -> None:
    """Federated joint BiGAN with role='encoder' syncs encoder deltas, EMA/opt state, and finite outputs."""
    # Part A: Deterministic in-process loopback TCP Master + Worker join (zero subprocess startup race).
    tcp_toml = tmp_path / "bigan_fed_tcp.toml"
    tcp_toml.write_text(_hndl_federated_bigan_toml(steps=40, batch_size=16, hidden=24, seed=61, ema=0.9), encoding="utf-8")
    tcp_cfg = hg.resolve(hg.load(tcp_toml))
    master_dir = tmp_path / "fed-tcp-master"
    master_dir.mkdir()
    secret = "bigan-fed-test-token"
    master = FederatedMasterExecution(
        tcp_cfg,
        federated_config=FederatedConfig(
            role="master",
            bind="127.0.0.1:0",
            token=secret,
            warmup_steps=0,
            sync_every_steps=2,
            cooldown_steps=0,
            merge_rule="delta_sgd",
            outer_lr=0.5,
            sync_optimizer_state="moments_only",
            ema_mode="merge",
        ),
        run_dir=master_dir,
    )
    try:
        master.start()
        assert master.coordinator is not None
        trainer = master._island.trainer
        init_enc = [p.detach().clone() for p in trainer.graph.models["encoder"].parameters()]
        init_ema_enc = [p.detach().clone() for p in trainer.ema_graph.models["encoder"].parameters()]
        assert [g.get("role") for g in trainer.opt_g.param_groups] == ["generator", "encoder", "prior"]

        join_done = threading.Event()
        join_receipts: list[dict[str, Any]] = []
        join_errors: list[Exception] = []

        def _worker_thread() -> None:
            try:
                join_receipts.append(
                    join_federated_swarm(
                        master.coordinator.uri,
                        tmp_path / "fed-tcp-worker",
                        token=secret,
                        device="cpu",
                        label="bigan-tcp-worker",
                        stop_after_steps=6,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                join_errors.append(exc)
            finally:
                join_done.set()

        wt = threading.Thread(target=_worker_thread, daemon=True)
        wt.start()
        deadline = time.monotonic() + 20.0
        while not join_done.is_set() and time.monotonic() < deadline:
            master.update()
            time.sleep(0.01)
        wt.join(timeout=5.0)

        assert join_done.is_set()
        assert not join_errors, f"join_federated_swarm failed: {join_errors[0]!r}"
        assert len(join_receipts) == 1
        assert join_receipts[0]["sync_count"] >= 2

        summary = master.federated_manifest_summary()
        assert summary["syncs"] >= 2
        assert summary["master_version"] >= 2

        # Verify encoder weights, EMA encoder weights, 3-group opt_g, opt_d, and G(E(x)) integrity.
        assert [g.get("role") for g in trainer.opt_g.param_groups] == ["generator", "encoder", "prior"]
        assert any(not torch.equal(a, b) for a, b in zip(init_enc, trainer.graph.models["encoder"].parameters()))
        assert any(not torch.equal(a, b) for a, b in zip(init_ema_enc, trainer.ema_graph.models["encoder"].parameters()))
        _assert_nested_finite(trainer.graph.state_dict(), "master.graph")
        _assert_nested_finite(trainer.ema_graph.state_dict(), "master.ema_graph")
        _assert_nested_finite(trainer.opt_g.state_dict(), "master.opt_g")
        _assert_nested_finite(trainer.opt_d.state_dict(), "master.opt_d")
        with torch.no_grad():
            probe_x = torch.randn(4, 2)
            probe_z = trainer.graph.models["encoder"](probe_x)
            probe_rec = trainer.graph.models["generator"](probe_z)
            assert torch.isfinite(probe_z).all() and torch.isfinite(probe_rec).all()
    finally:
        master.shutdown()

    # Part B: Real multi-process CLI `hypergan train --federated local` over loopback TCP.
    local_toml = tmp_path / "bigan_fed_local.toml"
    local_toml.write_text(
        _hndl_federated_bigan_toml(steps=480, batch_size=32, hidden=64, seed=53, ema=0.9),
        encoding="utf-8",
    )
    run_dir = tmp_path / "fed-local-run"
    rc = cli_main(
        [
            "train",
            str(local_toml),
            "--run-dir",
            str(run_dir),
            "--federated",
            "local",
            "--fed-islands",
            "cpu;cpu",
            "--fed-warmup",
            "160",
            "--fed-sync-every",
            "4",
            "--fed-cooldown",
            "2",
            "--fed-merge",
            "delta_sgd",
            "--fed-outer-lr",
            "0.5",
            "--fed-opt-sync",
            "moments_only",
            "--fed-ema-mode",
            "merge",
            "--fed-fail-on-worker-error",
            "--checkpoint-every",
            "1000",
            "--no-previews",
            "--no-server",
        ]
    )
    assert rc == 0

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["federated"]["syncs"] >= 1
    assert manifest["federated"]["master_version"] >= 1

    fed_doc = json.loads((run_dir / "federated.json").read_text(encoding="utf-8"))
    worker_receipt = json.loads(
        (run_dir / "federated-workers" / "worker-1" / "worker_receipt.json").read_text(encoding="utf-8")
    )
    assert worker_receipt["sync_count"] >= 1
    assert worker_receipt["exit_reason"] in ("master_stopped", "master_cooldown")

    # Distinct real OS subprocess PIDs and zero orphan OS processes after --federated local returns.
    master_pid = int(fed_doc["pid"])
    worker_pid = int(worker_receipt["pid"])
    assert len({os.getpid(), master_pid, worker_pid}) == 3
    if os.name != "nt":
        for pid in (master_pid, worker_pid):
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)

    # Final checkpoint restores cleanly into ReferenceTrainer with 3-group opt_g and finite encoder/EMA/outputs.
    _, _, final_state = read_checkpoint(run_dir)
    restored = ReferenceTrainer(hg.resolve(hg.load(local_toml)))
    restore_trainer(restored, final_state)
    assert [g.get("role") for g in restored.opt_g.param_groups] == ["generator", "encoder", "prior"]
    _assert_nested_finite(restored.graph.state_dict(), "local_fed.graph")
    _assert_nested_finite(restored.ema_graph.state_dict(), "local_fed.ema_graph")
    _assert_nested_finite(restored.opt_g.state_dict(), "local_fed.opt_g")
    _assert_nested_finite(restored.opt_d.state_dict(), "local_fed.opt_d")
    with torch.no_grad():
        x = torch.randn(4, 2)
        z_enc = restored.ema_graph.models["encoder"](x)
        x_rec = restored.ema_graph.models["generator"](z_enc)
        assert torch.isfinite(z_enc).all() and torch.isfinite(x_rec).all()
