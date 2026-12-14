"""Unit and integration tests for idempotence-safe ``--init-from`` weight transfer."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import hypergan.api as hg
from hypergan.cli import _parser
from hypergan.config import load_config
from hypergan.model_file import ConfigError
from hypergan.training import ReferenceTrainer
from hypergan.weight_transfer import (
    INIT_TRANSFER_FILENAME,
    apply_init_transfer,
    format_init_transfer_summary,
    parse_init_target,
    resolve_init_source,
    resolve_source_plan,
)


def _has_hndl_matcher() -> bool:
    try:
        from hndl.torch import load_matched_state_dict  # noqa: F401
        return True
    except ImportError:
        return False


def _has_unified_v18() -> bool:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields
        particlegan_recipe_fields("unified_v18")
        return True
    except Exception:
        return False


requires_hndl_matcher = pytest.mark.skipif(
    not _has_hndl_matcher(),
    reason="hndl.torch.load_matched_state_dict is not available in this hndl installation",
)

requires_unified_v18 = pytest.mark.skipif(
    not _has_unified_v18(),
    reason="particlegan:unified_v18 preset is not available in installed particlegan",
)


# --------------------------------------------------------------------------- HNDL test architectures

_GEN_HNDL = """
h = linear(32, name="g_in")
h = leaky_relu(h, 0.2)
h = linear(h, 32, name="g_mid")
h = leaky_relu(h, 0.2)
out = linear(h, 2, name="g_out")
"""

_DISC_BASE_HNDL = """
h = linear(32, name="d_in")
h = leaky_relu(h, 0.2)
h = linear(h, 32, name="d_mid")
h = leaky_relu(h, 0.2)
out = linear(h, 1, name="d_head")
"""

_DISC_PARALLEL_BRANCH_HNDL = """
h = linear(32, name="d_in")
h = leaky_relu(h, 0.2)
h = linear(h, 32, name="d_mid")
h = leaky_relu(h, 0.2)
base_score = linear(h, 1, name="d_head")

p = linear(x, 16, name="d_pix_in")
p = leaky_relu(p, 0.2)
pix_score = linear(p, 1, name="d_pix_head")

out = add(base_score, pix_score)
"""

_DISC_LOOP_BASE_HNDL = """
h = linear(32, name="stem")
h = leaky_relu(h, 0.2)
for _ in range(2):
    r = linear(h, 32)
    r = leaky_relu(r, 0.2)
    r = linear(r, 32)
    h = add(h, r)
out = linear(h, 1, name="head")
"""

_DISC_LOOP_GROWN_AND_INSERTED_HNDL = """
h = linear(32, name="stem")
h = leaky_relu(h, 0.2)
for _ in range(4):
    r = linear(h, 32)
    r = leaky_relu(r, 0.2)
    r = linear(r, 32)
    h = add(h, r)
h = linear(h, 32, name="inserted_mid")
h = leaky_relu(h, 0.2)
out = linear(h, 1, name="head")
"""

_GEN_INCOMPATIBLE_HNDL = """
h = linear(97, name="weird_a")
h = relu(h)
out = linear(h, 2, name="weird_b")
"""

_DISC_INCOMPATIBLE_HNDL = """
h = linear(113, name="weird_c")
h = relu(h)
out = linear(h, 1, name="weird_d")
"""


def _make_recipe(
    *,
    gen_source: str = _GEN_HNDL,
    disc_source: str = _DISC_BASE_HNDL,
    steps: int = 2,
    seed: int = 42,
    defaults: str = "hypergan",
    batch_size: int = 16,
    lr_floor: float = 1.0,
) -> dict:
    recipe = {
        "schema_version": 1,
        "name": "test/init-from",
        "defaults": defaults,
        "data": {"factory": "gaussian_grid", "args": {"side": 4, "noise": 0.02}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {"source": gen_source, "input_shape": ["B", 4], "output_shape": ["B", 2]},
                "inputs": {"x": "latent"},
                "trainable": True,
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": disc_source, "input_shape": ["B", 2], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
                "trainable": True,
            },
        },
        "prior": {"kind": "particles", "args": {"num_particles": 128, "z_dim": 4}},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": seed,
            "device": "cpu",
            "ema": 0.9,
            "lr_floor": lr_floor,
        },
        "sampling": {"count": 16, "seed": 7},
    }
    return recipe


# --------------------------------------------------------------------------- Torch-free / Parser tests

def test_parse_init_target_splits_suffix_safely(tmp_path):
    assert parse_init_target("keen-crane:best") == ("keen-crane", "best")
    assert parse_init_target("keen-crane:LATEST") == ("keen-crane", "latest")
    assert parse_init_target("runs/exp1:25000") == ("runs/exp1", 25000)
    # Windows drive prefixes must never be split as TARGET:STEP
    assert parse_init_target(r"C:\runs\exp1") == (r"C:\runs\exp1", None)
    assert parse_init_target(r"C:\runs\exp1:500") == (r"C:\runs\exp1", 500)
    # Existing literal path containing a colon is preserved verbatim
    colon_dir = tmp_path / "run:123"
    colon_dir.mkdir()
    assert parse_init_target(str(colon_dir)) == (str(colon_dir), None)
    # Specifying both TARGET:STEP and init_checkpoint raises ValueError
    with pytest.raises(ValueError, match="not both"):
        parse_init_target("keen-crane:1000", "best")
    with pytest.raises(ValueError):
        parse_init_target("   ")


def test_cli_parser_init_from_flags_on_train_only():
    parser = _parser()
    ns = parser.parse_args([
        "train",
        "model.toml",
        "--init-from", "keen-crane:best",
        "--init-optimizers", "unchanged",
        "--init-ema", "live",
        "--init-strict-ambiguous",
    ])
    assert ns.init_from == "keen-crane:best"
    assert ns.init_checkpoint is None
    assert ns.init_optimizers == "unchanged"
    assert ns.init_ema == "live"
    assert ns.init_strict_ambiguous is True

    ns2 = parser.parse_args(["train", "model.toml", "--init-from", "runs/a", "--init-checkpoint", "500"])
    assert ns2.init_from == "runs/a"
    assert ns2.init_checkpoint == "500"
    assert ns2.init_optimizers == "auto"
    assert ns2.init_ema == "checkpoint"
    assert ns2.init_strict_ambiguous is False

    # `hypergan resume` must NOT accept --init-from
    with pytest.raises(SystemExit):
        parser.parse_args(["resume", "runs/a", "--init-from", "runs/b"])


def test_resolve_source_plan_handles_hndl_and_missing_provider_checkout(tmp_path):
    import hashlib

    plan = resolve_source_plan({
        "factory": "hndl",
        "args": {
            "source": _DISC_BASE_HNDL,
            "input_shape": ["B", 2],
            "output_shape": ["B", 1],
        },
    })
    assert plan is not None

    # Symbolic dinov3 shape_fn resolves without torch/weights loading even if source_path
    # checkout does not exist on this host (as long as weights file + sha256 exist locally).
    dummy_weights = tmp_path / "dummy_dinov3.pth"
    dummy_bytes = b"not-loaded-during-symbolic-resolve"
    dummy_weights.write_bytes(dummy_bytes)
    dummy_sha = hashlib.sha256(dummy_bytes).hexdigest()

    dino_source = f"""
    feats = pretrained(x, {str(dummy_weights)!r}, provider="dinov3_vits16", sha256={dummy_sha!r}, readout="multidepth", trainable=False)
    h = conv(feats, 32, kernel_size=1)
    h = reshape(h, 32, 4)
    h = permute(h, 2, 1)
    h = pool_tokens(h, mode="mean")
    out = linear(h, 1)
    """
    dino_plan = resolve_source_plan({
        "factory": "hndl",
        "args": {
            "source": dino_source,
            "input_shape": ["B", 3, 32, 32],
            "output_shape": ["B", 1],
            "pretrained_providers": {
                "dinov3_vits16": {
                    "source_path": "/nonexistent/dinov3-checkout-from-another-host",
                    "source_commit": "0" * 40,
                }
            },
        },
    })
    assert dino_plan is not None
    # Missing weights file or unknown spec degrades gracefully to None (Tier-4 fallback)
    assert resolve_source_plan({
        "factory": "hndl",
        "args": {
            "source": dino_source.replace(str(dummy_weights), "/nonexistent/missing.pth"),
            "input_shape": ["B", 3, 32, 32],
            "output_shape": ["B", 1],
            "pretrained_providers": {
                "dinov3_vits16": {
                    "source_path": "/nonexistent/dinov3-checkout-from-another-host",
                    "source_commit": "0" * 40,
                }
            },
        },
    }) is None
    assert resolve_source_plan({"factory": "custom:Module", "args": {}}) is None
    assert resolve_source_plan(None) is None


def test_format_init_transfer_summary_is_concise():
    summary = {
        "source_slug": "keen-crane",
        "source_step": 10000,
        "source_kind": "training-checkpoint",
        "components": {
            "generator": {
                "matched_param_count": 1000,
                "total_target_param_count": 1000,
                "new_param_count": 0,
                "dropped_source_param_count": 0,
            },
            "discriminator": {
                "matched_param_count": 800,
                "total_target_param_count": 1000,
                "new_param_count": 200,
                "dropped_source_param_count": 0,
            },
        },
        "optimizer_mode": "matched",
        "optimizers": {
            "generator": {"status": "restored", "matched_params": 6, "total_params": 6},
            "discriminator": {"status": "remapped", "matched_params": 6, "total_params": 10},
        },
        "ema_applied_from": "checkpoint",
    }
    text = format_init_transfer_summary(summary)
    lines = text.splitlines()
    assert 3 <= len(lines) <= 5
    assert "keen-crane" in lines[0]
    assert "10,000" in lines[0]
    assert "generator:" in text
    assert "+200 new" in text
    assert "remapped 6/10" in text


# --------------------------------------------------------------------------- End-to-end weight transfer tests

@requires_hndl_matcher
def test_init_from_parallel_discriminator_branch_transfer_and_ema_sync(tmp_path):
    src_dir = tmp_path / "src_run"
    src_run = hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)
    src_data = resolve_init_source(src_dir)

    # First verify step-0 exact weight transfer on a trainer before any updates
    tgt_cfg = load_config(_make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99))
    trainer = ReferenceTrainer(tgt_cfg)
    pre_pix_weights = {
        k: v.detach().clone()
        for k, v in trainer.graph.models["discriminator"].named_parameters()
        if "d_pix" in k
    }
    assert pre_pix_weights, "Expected parallel branch parameters in target discriminator"

    receipt = apply_init_transfer(trainer, src_data, optimizer_mode="auto", ema_mode="checkpoint")
    assert receipt["components"]["generator"]["new_param_count"] == 0
    assert receipt["components"]["generator"]["matched_param_count"] == receipt["components"]["generator"]["total_target_param_count"]

    d_rec = receipt["components"]["discriminator"]
    src_d_params = sum(
        int(v.numel()) for k, v in src_data["state_dict_graph"].items() if k.startswith("models.discriminator.")
    )
    assert d_rec["matched_param_count"] == src_d_params
    assert d_rec["new_param_count"] > 0

    # Verify generator weights match source live weights bit-for-bit, and EMA matches source EMA weights
    for k, p in trainer.graph.models["generator"].named_parameters():
        assert torch.equal(p.cpu(), src_data["state_dict_graph"][f"models.generator.{k}"].cpu())
    for k, p in trainer.ema_graph.models["generator"].named_parameters():
        assert torch.equal(p.cpu(), src_data["state_dict_ema_graph"][f"models.generator.{k}"].cpu())

    # Verify new parallel branch kept its fresh initialization AND ema == live for new branch!
    for k, orig_val in pre_pix_weights.items():
        live_val = dict(trainer.graph.models["discriminator"].named_parameters())[k]
        ema_val = dict(trainer.ema_graph.models["discriminator"].named_parameters())[k]
        assert torch.equal(live_val, orig_val)
        assert torch.equal(ema_val, live_val)

    # Now verify end-to-end hg.train writes init_transfer.json and manifest['init_from']
    tgt_dir = tmp_path / "tgt_run"
    tgt_run = hg.train(
        _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99),
        tgt_dir,
        init_from=src_run.path,
        checkpoint_every=1,
        preview_every=0,
    )
    assert tgt_run.step == 2
    assert tgt_run.status == "complete"
    receipt_path = tgt_dir / INIT_TRANSFER_FILENAME
    assert receipt_path.is_file()
    disk_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert disk_receipt["components"]["generator"]["new_param_count"] == 0
    assert disk_receipt["components"]["discriminator"]["matched_param_count"] == src_d_params
    assert disk_receipt["components"]["discriminator"]["new_param_count"] > 0

    manifest = json.loads((tgt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["init_from"]["source_run_id"] == src_run.run_id
    assert manifest["init_from"]["source_step"] == 2
    assert manifest["init_from"]["receipt_path"] == INIT_TRANSFER_FILENAME
    assert manifest["init_from"]["summary"]["components"]["generator"]["new_param_count"] == 0

    # Also verify init_ema="live" copies live transferred weights into ema_graph
    trainer_live_ema = ReferenceTrainer(tgt_cfg)
    receipt_live = apply_init_transfer(trainer_live_ema, src_data, optimizer_mode="none", ema_mode="live")
    assert receipt_live["ema"]["applied_from"] == "live"
    for k, p in trainer_live_ema.ema_graph.models["generator"].named_parameters():
        live_p = dict(trainer_live_ema.graph.models["generator"].named_parameters())[k]
        assert torch.equal(p, live_p)


@requires_hndl_matcher
def test_init_from_grown_loop_and_inserted_layer(tmp_path):
    src_dir = tmp_path / "loop_src"
    hg.train(_make_recipe(disc_source=_DISC_LOOP_BASE_HNDL, steps=2, seed=11), src_dir, checkpoint_every=1, preview_every=0)
    src_data = resolve_init_source(src_dir)
    src_d_params = sum(
        int(v.numel()) for k, v in src_data["state_dict_graph"].items() if k.startswith("models.discriminator.")
    )

    tgt_dir = tmp_path / "loop_tgt"
    tgt_run = hg.train(
        _make_recipe(disc_source=_DISC_LOOP_GROWN_AND_INSERTED_HNDL, steps=2, seed=22),
        tgt_dir,
        init_from=f"{src_dir}:2",
        checkpoint_every=1,
        preview_every=0,
    )
    assert tgt_run.step == 2
    disk_receipt = json.loads((tgt_dir / INIT_TRANSFER_FILENAME).read_text(encoding="utf-8"))
    d_rec = disk_receipt["components"]["discriminator"]
    assert d_rec["source_plan_used"] is True
    assert d_rec["matched_param_count"] == src_d_params
    assert d_rec["new_param_count"] > 0
    assert d_rec["dropped_source_param_count"] == 0


@requires_hndl_matcher
def test_init_from_exported_ema_bundle_and_zero_match_fails_fast(tmp_path):
    src_dir = tmp_path / "bundle_src"
    hg.train(_make_recipe(steps=2, seed=5), src_dir, checkpoint_every=1, preview_every=0)
    bundle_dir = tmp_path / "exported"
    hg.build(src_dir, targets=("pt",), output=bundle_dir)
    bundle_pt = bundle_dir / "model.pt"
    assert bundle_pt.is_file()

    # Exported bundle contains generator (not discriminator); warm-starting works cleanly
    tgt_dir = tmp_path / "from_bundle"
    tgt_run = hg.train(
        _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=9),
        tgt_dir,
        init_from=bundle_pt,
        checkpoint_every=1,
        preview_every=0,
    )
    assert tgt_run.step == 2
    disk_receipt = json.loads((tgt_dir / INIT_TRANSFER_FILENAME).read_text(encoding="utf-8"))
    assert disk_receipt["source"]["source_kind"] == "ema-bundle"
    assert disk_receipt["components"]["generator"]["matched_param_count"] > 0
    assert disk_receipt["optimizers"]["resolved_mode"] == "none"

    # Zero parameters matched across entire graph must fail fast with ValueError
    incompat_cfg = load_config(
        _make_recipe(gen_source=_GEN_INCOMPATIBLE_HNDL, disc_source=_DISC_INCOMPATIBLE_HNDL, steps=1)
    )
    trainer = ReferenceTrainer(incompat_cfg)
    src_data = resolve_init_source(src_dir)
    with pytest.raises(ValueError, match="matched 0 parameters"):
        apply_init_transfer(trainer, src_data)


@requires_hndl_matcher
def test_repeat_train_idempotence_and_mismatch_rejected(tmp_path):
    src_dir_a = tmp_path / "src_a"
    src_dir_b = tmp_path / "src_b"
    hg.train(_make_recipe(steps=2, seed=10), src_dir_a, checkpoint_every=1, preview_every=0)
    hg.train(_make_recipe(steps=2, seed=20), src_dir_b, checkpoint_every=1, preview_every=0)

    tgt_dir = tmp_path / "idempotent_run"
    new_recipe = _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=3, seed=30)

    # First launch stops after 1 step
    run1 = hg.train(
        new_recipe,
        tgt_dir,
        stop_after_steps=1,
        init_from=src_dir_a,
        checkpoint_every=1,
        preview_every=0,
    )
    assert run1.step == 1
    assert run1.status == "stopped"
    receipt_before = (tgt_dir / INIT_TRANSFER_FILENAME).read_text(encoding="utf-8")

    # Repeat EXACT same command with same --init-from -> resumes cleanly from step 1 to step 3!
    run2 = hg.train(
        new_recipe,
        tgt_dir,
        init_from=src_dir_a,
        checkpoint_every=1,
        preview_every=0,
    )
    assert run2.step == 3
    assert run2.status == "complete"
    assert (tgt_dir / INIT_TRANSFER_FILENAME).read_text(encoding="utf-8") == receipt_before
    manifest2 = json.loads((tgt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["init_from"]["source_run_id"] == hg.open_run(src_dir_a).run_id

    # Mismatched --init-from source must raise ConfigError
    with pytest.raises(ConfigError, match="Init-from specification differs"):
        hg.prepare(new_recipe, tgt_dir, init_from=src_dir_b, preview_every=0)

    # Mismatched --init-checkpoint step must raise ConfigError
    with pytest.raises(ConfigError, match="Init-from specification differs"):
        hg.prepare(new_recipe, tgt_dir, init_from=src_dir_a, init_checkpoint=1, preview_every=0)

    # Mismatched --init-optimizers policy must raise ConfigError
    with pytest.raises(ConfigError, match="Init-from specification differs"):
        hg.prepare(new_recipe, tgt_dir, init_from=src_dir_a, init_optimizers="none", preview_every=0)

    # Existing run created WITHOUT --init-from rejects adding --init-from on repeat train
    with pytest.raises(ConfigError, match="not initialized with --init-from"):
        hg.prepare(_make_recipe(steps=2, seed=10), src_dir_a, init_from=src_dir_b, preview_every=0)


def test_resume_with_modified_components_fails_with_init_from_hint(tmp_path):
    src_dir = tmp_path / "strict_resume_src"
    src_run = hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)
    modified = _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=4, seed=42)

    with pytest.raises(ConfigError) as exc_info:
        hg.prepare_resume(src_run.path, model=modified)
    msg = str(exc_info.value)
    assert "--init-from" in msg
    assert "hypergan train" in msg


@requires_hndl_matcher
@requires_unified_v18
def test_unified_v18_sparse_opt_d_remapping_and_unchanged_record_seeding(tmp_path):
    src_dir = tmp_path / "v18_src"
    src_recipe = _make_recipe(steps=3, seed=77, defaults="particlegan:unified_v18")
    hg.train(src_recipe, src_dir, checkpoint_every=1, preview_every=0)
    src_data = resolve_init_source(src_dir)

    tgt_recipe = _make_recipe(
        disc_source=_DISC_PARALLEL_BRANCH_HNDL,
        steps=5,
        seed=88,
        defaults="particlegan:unified_v18",
    )
    tgt_cfg = load_config(tgt_recipe)

    # 1. optimizer_mode="matched": opt_g restored verbatim, opt_d sparsely remapped
    trainer = ReferenceTrainer(tgt_cfg)
    receipt = apply_init_transfer(trainer, src_data, optimizer_mode="matched", ema_mode="checkpoint")
    opt_details = receipt["optimizers"]["details"]
    assert receipt["optimizers"]["resolved_mode"] == "matched"
    assert opt_details["generator"]["status"] == "restored"
    assert opt_details["discriminator"]["status"] == "remapped"
    assert opt_details["discriminator"]["matched_params"] > 0
    assert opt_details["discriminator"]["new_params"] > 0

    # Verify matched critic params have step==3 momentum, new branch params have empty state
    matched_d_names = {
        k for k in dict(trainer.graph.models["discriminator"].named_parameters()) if "d_pix" not in k
    }
    for name, param in trainer.graph.models["discriminator"].named_parameters():
        st = trainer.opt_d.state.get(param, {})
        if name in matched_d_names:
            assert st.get("step") == 3
        else:
            assert st == {}

    # Verify architecture-sensitive critic fields reset while shared record stats preserved
    saved_v18_rec = src_data["optimizers"][1]["regularizer"]["record"]["unified_v18"]
    assert trainer.opt_d._prev_flip_sketch is None
    assert trainer.opt_d._ema_flip_cos == 0.0
    if hasattr(trainer.opt_d, "_critic_flip_gain"):
        assert trainer.opt_d._critic_flip_gain == 1.0
    assert trainer.opt_d.record.margin_initialized is False
    assert trainer.opt_d.record.grad_sq_initialized is False
    assert trainer.opt_d.record.ema_data_scale == pytest.approx(saved_v18_rec["ema_data_scale"])
    assert trainer.opt_d.record.ema_push_res == pytest.approx(saved_v18_rec["ema_push_res"])
    assert trainer.opt_d.record._g_func_gain == pytest.approx(saved_v18_rec["g_func_gain"])
    assert trainer.opt_d.record._thermal_scale == pytest.approx(saved_v18_rec["thermal_scale"])

    # Execute 2 live training updates: newly added params initialize cleanly, losses stay finite
    for _ in range(2):
        row, _ = trainer.update()
        assert torch.isfinite(torch.tensor(row["d_loss"]))
        assert torch.isfinite(torch.tensor(row["g_loss"]))
    for name, param in trainer.graph.models["discriminator"].named_parameters():
        st = trainer.opt_d.state.get(param, {})
        if name in matched_d_names:
            assert st.get("step") == 5
        else:
            assert st.get("step") == 2

    # 2. optimizer_mode="unchanged": opt_g restored, opt_d reset with shared record seeded
    trainer_unch = ReferenceTrainer(tgt_cfg)
    rec_unch = apply_init_transfer(trainer_unch, src_data, optimizer_mode="unchanged", ema_mode="checkpoint")
    unch_details = rec_unch["optimizers"]["details"]
    assert unch_details["generator"]["status"] == "restored"
    assert unch_details["discriminator"]["status"] == "reset"
    assert unch_details["discriminator"]["shared_record_seeded"] is True
    assert trainer_unch.opt_d.record.margin_initialized is False
    assert trainer_unch.opt_d.record.grad_sq_initialized is False
    assert trainer_unch.opt_d.record.ema_data_scale == pytest.approx(saved_v18_rec["ema_data_scale"])
    assert trainer_unch.opt_d.record.ema_push_res == pytest.approx(saved_v18_rec["ema_push_res"])
    assert trainer_unch.opt_d.record._g_func_gain == pytest.approx(saved_v18_rec["g_func_gain"])
    assert trainer_unch.opt_d.record._thermal_scale == pytest.approx(saved_v18_rec["thermal_scale"])
    row, _ = trainer_unch.update()
    assert torch.isfinite(torch.tensor(row["d_loss"]))
    assert torch.isfinite(torch.tensor(row["g_loss"]))


@requires_hndl_matcher
def test_cli_train_init_from_prints_concise_transfer_summary(tmp_path):
    from hypergan.bounded_cli_output import CLIProgress, TrainingOutput
    from hypergan.toml_writer import dumps as toml_dumps
    import io

    src_dir = tmp_path / "cli_src"
    hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)

    tgt_dir = tmp_path / "cli_tgt"
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    out = TrainingOutput(stdout_buf, stderr_buf, progress_json=False, progress_every=1, quiet=False)
    prep = hg.prepare(
        _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99),
        tgt_dir,
        init_from=src_dir,
        checkpoint_every=1,
        preview_every=0,
    )
    prep.run(on_event=CLIProgress(out))
    err_text = stderr_buf.getvalue()
    assert "Init transfer:" in err_text
    assert "generator:" in err_text
    assert "discriminator:" in err_text
    assert "optimizers:" in err_text
    # Transfer summary must appear before step 1 progress output
    assert err_text.index("Init transfer:") < err_text.index("step 1")


@requires_hndl_matcher
def test_launch_and_cli_main_init_from_idempotence(tmp_path):
    from hypergan.cli import main as cli_main
    from hypergan.toml_writer import dumps as toml_dumps

    src_dir = tmp_path / "launch_src"
    hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)

    # hg.launch threads init_from cleanly
    launch_dir = tmp_path / "launch_tgt"
    handle = hg.launch(
        _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99),
        launch_dir,
        init_from=src_dir,
        init_optimizers="matched",
        init_ema="checkpoint",
        checkpoint_every=1,
        preview_every=0,
    )
    launched_run = handle.wait(timeout=60)
    assert launched_run.step == 2
    assert (launch_dir / INIT_TRANSFER_FILENAME).is_file()

    # Real CLI main() with --init-from and repeat-train idempotence
    cfg_path = tmp_path / "new_model.toml"
    cfg_path.write_text(
        toml_dumps(_make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=77)),
        encoding="utf-8",
    )
    cli_dir = tmp_path / "cli_main_run"
    rc1 = cli_main([
        "train", str(cfg_path),
        "--run-dir", str(cli_dir),
        "--init-from", f"{src_dir}:2",
        "--stop-after-steps", "1",
        "--checkpoint-every", "1",
        "--no-previews",
        "--no-server",
    ])
    assert rc1 == 0
    assert hg.open_run(cli_dir).step == 1
    assert (cli_dir / INIT_TRANSFER_FILENAME).is_file()

    # Repeat CLI command resumes cleanly to step 2
    rc2 = cli_main([
        "train", str(cfg_path),
        "--run-dir", str(cli_dir),
        "--init-from", f"{src_dir}:2",
        "--checkpoint-every", "1",
        "--no-previews",
        "--no-server",
    ])
    assert rc2 == 0
    assert hg.open_run(cli_dir).step == 2

    # Mismatched CLI --init-from fails cleanly with exit code 1
    rc_bad = cli_main([
        "train", str(cfg_path),
        "--run-dir", str(cli_dir),
        "--init-from", f"{src_dir}:1",
        "--no-previews",
        "--no-server",
    ])
    assert rc_bad == 1


@requires_hndl_matcher
def test_custom_optimizer_sparse_rejection_falls_back_cleanly(tmp_path, monkeypatch):
    src_dir = tmp_path / "opt_fb_src"
    hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)
    src_data = resolve_init_source(src_dir)

    tgt_cfg = load_config(_make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99))
    trainer = ReferenceTrainer(tgt_cfg)

    def _reject_load(_sd):
        raise RuntimeError("simulated custom optimizer rejecting sparse state")

    monkeypatch.setattr(trainer.opt_d, "load_state_dict", _reject_load)
    receipt = apply_init_transfer(trainer, src_data, optimizer_mode="matched", ema_mode="checkpoint")
    assert receipt["optimizers"]["details"]["generator"]["status"] == "restored"
    assert receipt["optimizers"]["details"]["discriminator"]["status"] == "reset"
    assert receipt["optimizers"]["details"]["discriminator"]["warning"] is not None
    assert any("rejected remapped state" in w for w in receipt["warnings"])


@requires_hndl_matcher
@pytest.mark.heavy
def test_init_from_replicated_cpu_gloo(tmp_path):
    src_dir = tmp_path / "dist_src"
    hg.train(_make_recipe(steps=2, seed=42), src_dir, checkpoint_every=1, preview_every=0)

    tgt_dir = tmp_path / "dist_tgt"
    tgt_run = hg.train(
        _make_recipe(disc_source=_DISC_PARALLEL_BRANCH_HNDL, steps=2, seed=99),
        tgt_dir,
        profile="cpu-replicated-gloo",
        init_from=src_dir,
        checkpoint_every=1,
        preview_every=0,
    )
    assert tgt_run.step == 2
    assert tgt_run.status == "complete"
    assert (tgt_dir / INIT_TRANSFER_FILENAME).is_file()
    manifest = json.loads((tgt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["init_from"]["receipt_path"] == INIT_TRANSFER_FILENAME
    assert manifest["init_from"]["summary"]["components"]["generator"]["new_param_count"] == 0
    assert manifest["init_from"]["summary"]["components"]["discriminator"]["new_param_count"] > 0
