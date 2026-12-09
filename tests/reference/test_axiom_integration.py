"""Integration tests for ParticleGAN Axiom default preset in HyperGAN."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from hypergan.config import load_config
from hypergan.training import ReferenceTrainer, resume, train


def _axiom_2d_model(*, multi_critic: bool = False, defaults: str = "particlegan:axiom"):
    networks = {
        "generator": {
            "role": "generator",
            "inputs": {"x": "latent"},
            "input_shape": ["B", 4],
            "output_shape": ["B", 2],
            "source": "linear(16)\nleaky_relu(0.2)\nlinear(2)",
        },
        "discriminator": {
            "role": "critic",
            "inputs": {"x": "candidate"},
            "input_shape": ["B", 2],
            "output_shape": ["B", 1],
            "source": "linear(16)\nleaky_relu(0.2)\nlinear(1)",
        },
    }
    losses = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
        {"type": "prior"},
    ]
    if multi_critic:
        networks["discriminator_aux"] = {
            "role": "critic",
            "inputs": {"x": "candidate"},
            "input_shape": ["B", 2],
            "output_shape": ["B", 1],
            "source": "linear(16)\nleaky_relu(0.2)\nlinear(1)",
        }
        losses.insert(
            1,
            {
                "id": "aux",
                "type": "adversarial",
                "critic": "discriminator_aux",
                "weight": 0.5,
                "penalty": 1.0,
            },
        )
    return {
        "format": "hypergan-model/1",
        "name": "test/axiom-2d",
        "defaults": defaults,
        "data": {"builtin": "gaussian_grid"},
        "prior": {"kind": "particles", "z_dim": 4, "num_particles": 64, "initialization_seed": 2},
        "networks": networks,
        "losses": losses,
        "train": {
            "steps": 4,
            "batch_size": 16,
            "seed": 7,
            "device": "cpu",
            "initialization": "deterministic_orthogonal",
            "precision": "float32",
        },
    }


def test_axiom_record_binding_and_low_dim_generator_probe():
    cfg = load_config(_axiom_2d_model())
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "axiom"
    assert trainer.recipe.optimizer_family == "axiom"
    assert trainer.recipe.effective_critic_formulation == "axiom"

    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.record is rec
    assert trainer.spread.axiom_record is rec
    assert trainer.opt_g._axiom_record is rec
    assert trainer.opt_g.record is None
    from particlegan._axiom.state import get_axiom_record
    assert get_axiom_record(trainer.prior) is rec

    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))
    # Non-simplicial low-D (gaussian prior, dim <= 32) activates Axiom's generator verified-trust probe
    raw_ns = _axiom_2d_model()
    raw_ns["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw_ns["losses"] = [{"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0}]
    trainer_ns = ReferenceTrainer(load_config(raw_ns))
    row_ns, _ = trainer_ns.update()
    assert torch.isfinite(torch.tensor(row_ns["d_loss"]))
    assert torch.isfinite(torch.tensor(row_ns["g_loss"]))
    assert trainer_ns.opt_g.probe_consumptions >= 1


def test_detach_score_preserves_axiom_v6_capture_entry():
    """_detach_score must preserve CaptureEntry type and detach nested tensors."""
    from hypergan.objective_program import _detach_score
    from particlegan._axiom.state import CaptureEntry, lookup_axiom_capture

    logits = torch.randn(4, 1, requires_grad=True)
    x_in = torch.randn(4, 3, 8, 8, requires_grad=True)
    cond = torch.tensor([0, 1, 2, 3])
    parts = (torch.randn(4, 2, requires_grad=True), torch.randn(4, 2, requires_grad=True))
    entry = CaptureEntry(x_in=x_in, cond=cond, record=None, has_cont_cond=True, parts=parts, thermally_scaled=True)
    logits._axiom_capture = entry

    detached = _detach_score(logits)
    assert not detached.requires_grad
    recovered = lookup_axiom_capture(detached, fallback_record=None)
    assert isinstance(recovered, CaptureEntry)
    assert not recovered.x_in.requires_grad
    assert all(not p.requires_grad for p in recovered.parts)
    assert recovered.has_cont_cond is True
    assert recovered.thermally_scaled is True


def test_axiom_multi_critic_thermal_coordinator():
    cfg = load_config(_axiom_2d_model(multi_critic=True))
    trainer = ReferenceTrainer(cfg)
    assert trainer.thermal_coordinator.active is True
    assert trainer.thermal_coordinator.policy == "coupled_max"
    assert set(trainer.thermal_coordinator.critic_records) == {"discriminator", "discriminator_aux"}

    rec_primary = trainer.critic_optimizers["discriminator"].record
    rec_aux = trainer.critic_optimizers["discriminator_aux"].record
    rec_primary.thermal_scale = 0.25
    rec_aux.thermal_scale = 0.80
    synced = trainer.thermal_coordinator.synchronize()
    assert synced == 0.80
    assert rec_primary.thermal_scale == 0.80
    assert rec_aux.thermal_scale == 0.80

    row, _ = trainer.update()
    assert 0.0 < row["critic/thermal_scale"] <= 1.0
    assert "critic/aux/thermal_scale" in row
    assert "critic/aux/raw_thermal_scale" in row
    assert rec_primary.thermal_scale == rec_aux.thermal_scale


def test_axiom_checkpoint_resume_exact_continuation(tmp_path: Path):
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cfg = load_config(_axiom_2d_model())

        full_dir = tmp_path / "full"
        res_full = train(cfg, full_dir, steps=4, checkpoint_every=4)
        assert res_full["status"] == "complete"

        split_dir = tmp_path / "split"
        res_part = train(cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)
        assert res_part["steps"] == 2
        res_resumed = resume(split_dir)
        assert res_resumed["status"] == "complete"
        assert res_resumed["steps"] == 4

        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(full_state["prior"]["z"], split_state["prior"]["z"], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)


def test_unified_v17_record_binding_probe_and_resume(tmp_path: Path):
    """Explicit unified_v17 preset binds record, probe, thermal coordinator, and resumes bit-exact."""
    cfg = load_config(_axiom_2d_model(defaults="particlegan:unified_v17"))
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v17"
    assert trainer.recipe.optimizer_family == "unified_v17_equil"
    assert trainer.recipe.effective_critic_formulation == "unified_v17"
    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.unified_v17_record is rec
    assert trainer.opt_g._unified_v17_record is rec
    assert trainer.prior._unified_v17_record is rec
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))

    raw_ns = _axiom_2d_model(defaults="particlegan:unified_v17")
    raw_ns["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw_ns["losses"] = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
    ]
    trainer_ns = ReferenceTrainer(load_config(raw_ns))
    row_ns, _ = trainer_ns.update()
    assert torch.isfinite(torch.tensor(row_ns["d_loss"]))
    assert torch.isfinite(torch.tensor(row_ns["g_loss"]))
    assert trainer_ns.opt_g.probe_consumptions >= 1
    assert trainer_ns.opt_g.last_probe_consumed is True
    assert trainer_ns.opt_d.record._g_probe_cache is None

    # Multi-critic coupled_max thermal coordination uses _thermal_scale on UnifiedV17StepRecord.
    mc_trainer = ReferenceTrainer(load_config(_axiom_2d_model(multi_critic=True, defaults="particlegan:unified_v17")))
    assert mc_trainer.thermal_coordinator.active is True
    rec_primary = mc_trainer.critic_optimizers["discriminator"].record
    rec_aux = mc_trainer.critic_optimizers["discriminator_aux"].record
    rec_primary._thermal_scale = 0.25
    rec_aux._thermal_scale = 0.80
    assert mc_trainer.thermal_coordinator.synchronize() == 0.80
    assert rec_primary._thermal_scale == 0.80
    assert rec_aux._thermal_scale == 0.80

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bn_cfg = load_config(_axiom_conv_model(gen_bn=True, disc_bn=True, defaults="particlegan:unified_v17"))
        full_dir = tmp_path / "v17_full"
        assert train(bn_cfg, full_dir, steps=4, checkpoint_every=4)["status"] == "complete"
        split_dir = tmp_path / "v17_split"
        assert train(bn_cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)["steps"] == 2
        assert resume(split_dir)["status"] == "complete"
        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)


def test_unified_v16_default_record_binding_probe_and_resume(tmp_path: Path):
    """Explicit unified_v16 preset binds record, probe, thermal coordinator, and resumes."""
    cfg = load_config(_axiom_2d_model(defaults="particlegan:unified_v16"))
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v16"
    assert trainer.recipe.optimizer_family == "unified_v16_equil"
    assert trainer.recipe.effective_critic_formulation == "unified_v16"
    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.unified_v16_record is rec
    assert trainer.opt_g._unified_v16_record is rec
    assert trainer.prior._unified_v16_record is rec
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))

    # Non-simplicial gaussian prior consumes the unified_v16 generator secant probe.
    raw_ns = _axiom_2d_model(defaults="particlegan:unified_v16")
    raw_ns["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw_ns["losses"] = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
    ]
    trainer_ns = ReferenceTrainer(load_config(raw_ns))
    row_ns, _ = trainer_ns.update()
    assert torch.isfinite(torch.tensor(row_ns["d_loss"]))
    assert torch.isfinite(torch.tensor(row_ns["g_loss"]))
    assert trainer_ns.opt_g.probe_consumptions >= 1
    assert trainer_ns.opt_g.last_probe_consumed is True
    assert trainer_ns.opt_d.record._g_probe_cache is None

    # Multi-critic coupled_max thermal coordination uses _thermal_scale on UnifiedV16StepRecord.
    mc_trainer = ReferenceTrainer(load_config(_axiom_2d_model(multi_critic=True, defaults="particlegan:unified_v16")))
    assert mc_trainer.thermal_coordinator.active is True
    rec_primary = mc_trainer.critic_optimizers["discriminator"].record
    rec_aux = mc_trainer.critic_optimizers["discriminator_aux"].record
    rec_primary._thermal_scale = 0.25
    rec_aux._thermal_scale = 0.80
    assert mc_trainer.thermal_coordinator.synchronize() == 0.80
    assert rec_primary._thermal_scale == 0.80
    assert rec_aux._thermal_scale == 0.80

    # Bit-exact checkpoint/resume continuation on unified_v16 BN-DCGAN conv model.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bn_cfg = load_config(_axiom_conv_model(gen_bn=True, disc_bn=True, defaults="particlegan:unified_v16"))
        full_dir = tmp_path / "v16_full"
        assert train(bn_cfg, full_dir, steps=4, checkpoint_every=4)["status"] == "complete"
        split_dir = tmp_path / "v16_split"
        assert train(bn_cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)["steps"] == 2
        assert resume(split_dir)["status"] == "complete"
        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)


def test_unified_v15_record_binding_and_step():
    raw = _axiom_2d_model()
    raw["defaults"] = "particlegan:unified_v15"
    cfg = load_config(raw)
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v15"
    assert trainer.recipe.effective_critic_formulation == "unified_v15"
    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.unified_v15_record is rec
    assert trainer.opt_g._unified_v15_record is rec
    assert trainer.prior._unified_v15_record is rec
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))


def test_unified_v15_non_simplicial_generator_probe_consumed():
    """Non-simplicial unified_v15 step must capture and consume the generator secant probe."""
    raw = _axiom_2d_model()
    raw["defaults"] = "particlegan:unified_v15"
    raw["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw["losses"] = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
    ]
    cfg = load_config(raw)
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v15"
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))
    assert trainer.opt_g.probe_consumptions >= 1
    assert trainer.opt_g.last_probe_consumed is True
    assert trainer.opt_d.record._g_probe_cache is None


class _SyntheticConvData:
    resume_stateless = True

    def __init__(self, channels: int = 3, height: int = 16, width: int = 16):
        self.channels = channels
        self.height = height
        self.width = width

    def __call__(self, batch_size: int, *, generator):
        return {
            "real": torch.randn(
                batch_size, self.channels, self.height, self.width, generator=generator
            )
        }


def _axiom_conv_model(*, gen_bn: bool = True, disc_bn: bool = True, defaults: str = "particlegan:axiom"):
    g_bn = "batch_norm()\n" if gen_bn else ""
    d_bn = "batch_norm()\n" if disc_bn else ""
    return {
        "format": "hypergan-model/1",
        "name": "test/axiom-conv-bn",
        "defaults": defaults,
        "data": {
            "factory": f"{__name__}:_SyntheticConvData",
            "args": {"channels": 3, "height": 16, "width": 16},
        },
        "prior": {"kind": "particles", "z_dim": 16, "num_particles": 64, "initialization_seed": 2},
        "networks": {
            "generator": {
                "role": "generator",
                "inputs": {"z": "latent"},
                "input_shape": ["B", 16],
                "output_shape": ["B", 3, 16, 16],
                "source": (
                    "linear(256, bias=False)\nreshape(16, 4, 4)\n"
                    f"{g_bn}relu()\n"
                    "deconv(8, kernel_size=4, stride=2, padding=1, bias=False)\n"
                    f"{g_bn}relu()\n"
                    "deconv(3, kernel_size=4, stride=2, padding=1)\ntanh()"
                ),
            },
            "discriminator": {
                "role": "critic",
                "inputs": {"x": "candidate"},
                "input_shape": ["B", 3, 16, 16],
                "output_shape": ["B", 1],
                "source": (
                    "conv(8, kernel_size=4, stride=2, padding=1)\nleaky_relu(0.2)\n"
                    "conv(16, kernel_size=4, stride=2, padding=1, bias=False)\n"
                    f"{d_bn}leaky_relu(0.2)\nflatten()\nlinear(1)"
                ),
            },
        },
        "losses": [
            {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
            {"type": "prior"},
        ],
        "train": {
            "steps": 4,
            "batch_size": 8,
            "seed": 11,
            "device": "cpu",
            "initialization": "deterministic_orthogonal",
            "precision": "float32",
        },
    }


def test_axiom_bn_layout_scoping_and_g_step_bn_tracking(tmp_path: Path):
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Active BN only in critic must not leak critic conv layout ids into generator optimizer.
        mixed_cfg = load_config(_axiom_conv_model(gen_bn=False, disc_bn=True))
        mixed_trainer = ReferenceTrainer(mixed_cfg)
        disc_param_ids = {id(p) for p in mixed_trainer.graph.models["discriminator"].parameters()}
        assert mixed_trainer.opt_g._conv_layouts
        assert mixed_trainer.opt_d._conv_layouts
        assert not (set(mixed_trainer.opt_g._conv_layouts) & disc_param_ids)

        # Active BN in both G and D: both bind layouts, and G-step forwards do not mutate critic BN tracking.
        bn_cfg = load_config(_axiom_conv_model(gen_bn=True, disc_bn=True))
        bn_trainer = ReferenceTrainer(bn_cfg)
        assert bn_trainer.opt_g._conv_layouts
        assert bn_trainer.opt_d._conv_layouts

        disc_bns = [
            m for m in bn_trainer.graph.models["discriminator"].modules()
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        ]
        assert disc_bns
        row, _ = bn_trainer.update()
        assert torch.isfinite(torch.tensor(row["d_loss"]))
        assert torch.isfinite(torch.tensor(row["g_loss"]))
        # D step runs real + fake forwards (=2 tracked batches); G step keeps track_running_stats=False.
        for m in disc_bns:
            assert int(m.num_batches_tracked.item()) == 2
            assert m.track_running_stats is True

        # Exact checkpoint/resume continuation with Axiom BN momentum buffers (m_u).
        full_dir = tmp_path / "bn_full"
        assert train(bn_cfg, full_dir, steps=4, checkpoint_every=4)["status"] == "complete"
        split_dir = tmp_path / "bn_split"
        assert train(bn_cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)["steps"] == 2
        assert resume(split_dir)["status"] == "complete"
        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)


def test_unified_v18_record_binding_etc_probe_and_resume(tmp_path: Path):
    """Opt-in preset ('particlegan:unified_v18') wires ETC hooks, record, probe, and bit-exact resume."""
    import particlegan

    if not hasattr(particlegan, "_unified_v18"):
        pytest.skip("Installed particlegan does not expose unified_v18")

    cfg = load_config(_axiom_2d_model(defaults="particlegan:unified_v18"))
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v18"
    assert trainer.recipe.optimizer_family == "unified_v18_equil"
    assert trainer.recipe.effective_critic_formulation == "unified_v18"
    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.unified_v18_record is rec
    assert trainer.opt_g._unified_v18_record is rec
    assert trainer.prior._unified_v18_record is rec
    phase_before = float(rec.etc_phase)
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))
    # Law 2.4 ETC must advance etc_phase during D-step and clean up transient state before returning.
    assert float(rec.etc_phase) != phase_before
    assert rec._etc_active is False
    assert rec._etc_v_a is None and rec._etc_v_b is None

    raw_ns = _axiom_2d_model(defaults="particlegan:unified_v18")
    raw_ns["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw_ns["losses"] = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
    ]
    trainer_ns = ReferenceTrainer(load_config(raw_ns))
    row_ns, _ = trainer_ns.update()
    assert torch.isfinite(torch.tensor(row_ns["d_loss"]))
    assert torch.isfinite(torch.tensor(row_ns["g_loss"]))
    assert trainer_ns.opt_g.probe_consumptions >= 1
    assert trainer_ns.opt_g.last_probe_consumed is True
    assert trainer_ns.opt_d.record._g_probe_cache is None
    assert trainer_ns.opt_d.record._etc_active is False

    # Multi-critic coupled_max thermal coordination uses _thermal_scale on UnifiedV19StepRecord.
    mc_trainer = ReferenceTrainer(load_config(_axiom_2d_model(multi_critic=True, defaults="particlegan:unified_v19")))
    assert mc_trainer.thermal_coordinator.active is True
    rec_primary = mc_trainer.critic_optimizers["discriminator"].record
    rec_aux = mc_trainer.critic_optimizers["discriminator_aux"].record
    rec_primary._thermal_scale = 0.25
    rec_aux._thermal_scale = 0.80
    assert mc_trainer.thermal_coordinator.synchronize() == 0.80
    assert rec_primary._thermal_scale == 0.80
    assert rec_aux._thermal_scale == 0.80

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bn_cfg = load_config(_axiom_conv_model(gen_bn=True, disc_bn=True, defaults="particlegan:unified_v18"))
        full_dir = tmp_path / "v18_full"
        assert train(bn_cfg, full_dir, steps=4, checkpoint_every=4)["status"] == "complete"
        split_dir = tmp_path / "v18_split"
        assert train(bn_cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)["steps"] == 2
        assert resume(split_dir)["status"] == "complete"
        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)


def test_unified_v19_record_binding_etc_single_bw_probe_and_resume(tmp_path: Path):
    """Opt-in preset ('particlegan:unified_v19') wires ETC, Law 5 single-backward, BN probe, and bit-exact resume."""
    import particlegan

    if not hasattr(particlegan, "_unified_v19"):
        pytest.skip("Installed particlegan does not expose unified_v19")

    cfg = load_config(_axiom_2d_model(defaults="particlegan:unified_v19"))
    trainer = ReferenceTrainer(cfg)
    assert trainer.recipe.name == "unified_v19"
    assert trainer.recipe.optimizer_family == "unified_v19_equil"
    assert trainer.recipe.effective_critic_formulation == "unified_v19"
    assert trainer.recipe.prior_regularizer == "unified_v19"
    assert trainer.recipe.constraint_geometry_mode == "direction_blend"
    rec = trainer.opt_d.record
    assert rec is not None
    assert trainer.gan.record is rec
    assert trainer.spread.unified_v19_record is rec
    assert trainer.opt_g._unified_v19_record is rec
    assert trainer.prior._unified_v19_record is rec
    assert trainer.graph.models["discriminator"]._unified_v19_record is rec
    phase_before = float(rec.etc_phase)
    row, _ = trainer.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))
    # Law 2.4 ETC must advance etc_phase during D-step and clean up transient state before returning.
    assert float(rec.etc_phase) != phase_before
    assert rec._etc_active is False
    assert rec._etc_v_a is None and rec._etc_v_b is None

    # Non-pullback path must invoke Law 5 opt_g.backward_with_protected and consume secant probe.
    raw_ns = _axiom_2d_model(defaults="particlegan:unified_v19")
    raw_ns["prior"] = {"kind": "gaussian", "z_dim": 4}
    raw_ns["losses"] = [
        {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
    ]
    trainer_ns = ReferenceTrainer(load_config(raw_ns))
    bw_calls_ns = 0
    orig_bw_ns = trainer_ns.opt_g.backward_with_protected

    def _spy_bw_ns(loss_gan, aux_loss=None):
        nonlocal bw_calls_ns
        bw_calls_ns += 1
        return orig_bw_ns(loss_gan, aux_loss)

    trainer_ns.opt_g.backward_with_protected = _spy_bw_ns
    row_ns, _ = trainer_ns.update()
    assert torch.isfinite(torch.tensor(row_ns["d_loss"]))
    assert torch.isfinite(torch.tensor(row_ns["g_loss"]))
    assert bw_calls_ns == 1
    assert trainer_ns.opt_g.probe_consumptions >= 1
    assert trainer_ns.opt_g.last_probe_consumed is True
    assert trainer_ns.opt_d.record._g_probe_cache is None
    assert trainer_ns.opt_d.record._etc_active is False

    # Multi-critic coupled_max thermal coordination uses _thermal_scale on UnifiedV19StepRecord.
    mc_trainer = ReferenceTrainer(load_config(_axiom_2d_model(multi_critic=True, defaults="particlegan:unified_v19")))
    assert mc_trainer.thermal_coordinator.active is True
    rec_primary = mc_trainer.critic_optimizers["discriminator"].record
    rec_aux = mc_trainer.critic_optimizers["discriminator_aux"].record
    rec_primary._thermal_scale = 0.25
    rec_aux._thermal_scale = 0.80
    assert mc_trainer.thermal_coordinator.synchronize() == 0.80
    assert rec_primary._thermal_scale == 0.80
    assert rec_aux._thermal_scale == 0.80

    # BN-DCGAN 4D conv smoke + Law 5 single-backward + bit-exact checkpoint/resume continuation.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        bn_cfg = load_config(_axiom_conv_model(gen_bn=True, disc_bn=True, defaults="particlegan:unified_v19"))
        bn_trainer = ReferenceTrainer(bn_cfg)
        assert bn_trainer.graph.models["discriminator"]._unified_v19_has_bn is True
        assert bn_trainer._generator_probe._unified_v19_gen_has_bn is True
        bw_calls_bn = 0
        orig_bw_bn = bn_trainer.opt_g.backward_with_protected

        def _spy_bw_bn(loss_gan, aux_loss=None):
            nonlocal bw_calls_bn
            bw_calls_bn += 1
            return orig_bw_bn(loss_gan, aux_loss)

        bn_trainer.opt_g.backward_with_protected = _spy_bw_bn
        row_bn, _ = bn_trainer.update()
        assert torch.isfinite(torch.tensor(row_bn["d_loss"]))
        assert torch.isfinite(torch.tensor(row_bn["g_loss"]))
        assert bw_calls_bn == 1
        bn_trainer.opt_g.validate_state_dict(bn_trainer.opt_g.state_dict())
        bn_trainer.opt_d.validate_state_dict(bn_trainer.opt_d.state_dict())

        full_dir = tmp_path / "v19_full"
        assert train(bn_cfg, full_dir, steps=4, checkpoint_every=4)["status"] == "complete"
        split_dir = tmp_path / "v19_split"
        assert train(bn_cfg, split_dir, steps=4, checkpoint_every=2, stop_after_steps=2)["steps"] == 2
        assert resume(split_dir)["status"] == "complete"
        from hypergan.checkpoints import read_checkpoint
        _, _, full_state = read_checkpoint(full_dir)
        _, _, split_state = read_checkpoint(split_dir)
        for k, v in full_state["graph"].items():
            if isinstance(v, torch.Tensor):
                torch.testing.assert_close(v, split_state["graph"][k], rtol=1e-6, atol=1e-6)
    finally:
        torch.set_num_threads(prev_threads)
