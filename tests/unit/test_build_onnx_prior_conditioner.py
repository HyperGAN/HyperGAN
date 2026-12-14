"""Tests for Opset-20 dynamo ONNX, dynamic/static batch, external data, prior baking, conditioners, and HNDL MoE/2D-window."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import hypergan as hg
from hypergan.build.spec import BuildTargetResult, TargetPlugin, _TARGET_REGISTRY, register_target
from hypergan.checkpoints import file_sha256
from hypergan.colorspace import LUMA_FORMULA
from hypergan.config import resolve_config

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
ort = pytest.importorskip("onnxruntime")


def _train_small_unconditional(tmp_path: Path, *, prior_kind: str = "particles", code_law: str | None = None) -> Path:
    cfg_raw = {
        "name": f"uncond-{prior_kind}-{code_law or 'default'}",
        "training": {"steps": 1, "batch_size": 4, "device": "cpu", "seed": 3},
        "prior": (
            {"kind": "gaussian", "args": {"z_dim": 8}}
            if prior_kind == "gaussian"
            else {"kind": "mog", "args": {"num_particles": 32, "z_dim": 8, "sigma": 0.05, "standardize": True}}
            if prior_kind == "mog"
            else {"kind": "particles", "args": {"num_particles": 32, "z_dim": 8}}
        ),
        "prior_regularizer": {"weight": 0.0 if prior_kind == "gaussian" else 1.0},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": "linear(64)\nrelu()\nlinear(192)\nreshape(3, 8, 8)\ntanh()",
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 3, 8, 8],
                },
                "inputs": {"x": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {
                    "source": "flatten()\nlinear(16)\nleaky_relu(0.2)\nlinear(1)",
                    "input_shape": ["B", 3, 8, 8],
                    "output_shape": ["B", 1],
                },
                "inputs": {"x": "candidate"},
            },
        },
        "data": {"factory": "gaussian_grid", "args": {"side": 2}},
    }
    if code_law is not None:
        cfg_raw["defaults"] = "particlegan:unified_v20"
        recipe_cfg: dict[str, object] = {"prior_code_law": code_law}
        if code_law == "fresh_gaussian":
            recipe_cfg["prior_update"] = "frozen"
        cfg_raw["recipe"] = recipe_cfg
    # Use a 2D image-compatible synthetic dataset via custom factory or train with 2D output if gaussian_grid.
    cfg_raw["components"]["generator"]["args"] = {
        "source": "linear(32)\nrelu()\nlinear(2)\ntanh()",
        "input_shape": ["B", 8],
        "output_shape": ["B", 2],
    }
    cfg_raw["components"]["discriminator"]["args"] = {
        "source": "linear(16)\nleaky_relu(0.2)\nlinear(1)",
        "input_shape": ["B", 2],
        "output_shape": ["B", 1],
    }
    run_dir = tmp_path / f"run_{prior_kind}_{code_law or 'default'}"
    hg.train(resolve_config(cfg_raw), run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    return run_dir


def test_onnx_opset20_dynamic_and_static_batch_plus_prior_modes_and_auto_skip(tmp_path):
    run_mog = _train_small_unconditional(tmp_path, prior_kind="mog")

    # 1. Dynamic batch + sidecar prior
    dist_sidecar = tmp_path / "dist_sidecar"
    res = hg.build(
        run_mog,
        output=dist_sidecar,
        targets=("bundle",),
        precision="fp32",
        opset=20,
        batch="dynamic",
        bake_prior="sidecar",
    )
    assert res.verification is not None and res.verification.passed
    assert res.verification.max_abs_err is not None and res.verification.max_abs_err <= 1e-4
    assert (dist_sidecar / "prior" / "prior.bin").is_file()
    assert (dist_sidecar / "prior" / "prior.safetensors").is_file()
    assert (dist_sidecar / "conditioner" / "spec.json").is_file()
    assert (dist_sidecar / "verification" / "report.json").is_file()
    assert (dist_sidecar / "README.md").is_file()

    # Check FP16 little-endian prior.bin matches LoadedGenerator.means().half()
    lg = hg.load_bundle(run_mog, device="cpu")
    expected_fp16 = lg.means().detach().cpu().to(torch.float16).numpy()
    raw_fp16 = np.frombuffer((dist_sidecar / "prior" / "prior.bin").read_bytes(), dtype="<f2").reshape(32, 8)
    np.testing.assert_array_equal(raw_fp16, expected_fp16)

    # Dynamic B=1 and B=4 work in ORT
    sess = ort.InferenceSession(str(dist_sidecar / "models" / "generator.onnx"), providers=["CPUExecutionProvider"])
    for bs in (1, 4):
        z = np.random.default_rng(bs).standard_normal((bs, 8)).astype(np.float32)
        out = sess.run(["output"], {"latent": z})[0]
        assert out.shape == (bs, 2)

    # 2. Inline prior (Gather + Mul + Add, zero Random* ops) + static:1 batch
    dist_inline = tmp_path / "dist_inline"
    res_inline = hg.build(
        run_mog,
        output=dist_inline,
        targets=("bundle",),
        precision="fp32",
        opset=20,
        batch="static:1",
        bake_prior="inline",
    )
    assert res_inline.verification is not None and res_inline.verification.passed
    assert not (dist_inline / "prior" / "prior.bin").exists()
    model_proto = onnx.load(str(dist_inline / "models" / "generator.onnx"))
    op_types = {node.op_type for node in model_proto.graph.node}
    assert "Gather" in op_types
    assert not any(op.startswith("Random") for op in op_types)
    in_sess = ort.InferenceSession(str(dist_inline / "models" / "generator.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in in_sess.get_inputs()] == ["particle_idx", "eps"]

    # 3. bake_prior="both" emits sidecar AND secondary inline ONNX
    dist_both = tmp_path / "dist_both"
    res_both = hg.build(
        run_mog,
        output=dist_both,
        targets=("bundle",),
        precision="fp32",
        bake_prior="both",
    )
    assert res_both.verification is not None and res_both.verification.passed
    assert (dist_both / "prior" / "prior.bin").is_file()
    assert (dist_both / "models" / "generator.onnx").is_file()
    assert (dist_both / "models" / "generator_inline_prior.onnx").is_file()

    # 4. Gaussian prior auto-skips prior.bin emission
    run_gauss = _train_small_unconditional(tmp_path, prior_kind="gaussian")
    dist_gauss = tmp_path / "dist_gauss"
    hg.build(run_gauss, output=dist_gauss, targets=("bundle",), precision="fp32", bake_prior="sidecar")
    assert not (dist_gauss / "prior" / "prior.bin").exists()
    gauss_manifest = json.loads((dist_gauss / "manifest.json").read_text(encoding="utf-8"))
    assert gauss_manifest["prior"]["mode"] == "none"
    assert gauss_manifest["prior"]["kind"] == "gaussian"

    # 5. fresh_gaussian code_law auto-skips prior.bin emission
    run_fresh = _train_small_unconditional(tmp_path, prior_kind="particles", code_law="fresh_gaussian")
    dist_fresh = tmp_path / "dist_fresh"
    hg.build(run_fresh, output=dist_fresh, targets=("bundle",), precision="fp32", bake_prior="sidecar")
    assert not (dist_fresh / "prior" / "prior.bin").exists()
    fresh_manifest = json.loads((dist_fresh / "manifest.json").read_text(encoding="utf-8"))
    assert fresh_manifest["prior"]["mode"] == "none"
    assert fresh_manifest["prior"]["code_law"] == "fresh_gaussian"


def test_colorization_luma_preprocessor_stripping_and_include_preprocessor(tmp_path):
    from PIL import Image

    data_dir = tmp_path / "color_imgs"
    data_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (40 + i * 50, 90 + i * 30, 160 - i * 25)).save(data_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "mini-colorizer-16",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 0},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 16}},
        "data": {"factory": "image_folder", "args": {"root": str(data_dir), "height": 16, "width": 16}},
        "components": {
            "luma": {
                "factory": "hndl",
                "args": {
                    "source": "r, gb = split(x, 1)\ng, b = split(gb, 1)\nout = add(add(scale(r, 0.299), scale(g, 0.587)), scale(b, 0.114))",
                    "input_shape": ["B", 3, 16, 16],
                    "output_shape": ["B", 1, 16, 16],
                },
                "inputs": {"x": "batch.real"},
            },
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        "e = conv(gray, 8, kernel_size=3, padding=1)\n"
                        "e = group_norm(e, 4)\n"
                        "e = leaky_relu(e, 0.2)\n"
                        "p = linear(z, 24, bias=False, name='palette_head')\n"
                        "p = reshape(p, 3, 8)\n"
                        "b = reshape(e, 8, 256)\n"
                        "raw = reshape(matmul(p, b), 3, 16, 16)\n"
                        "x = tanh(raw)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 1.0)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 1.128668171557562)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 1.4265335235378031)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 1.7035775127768313)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 2.4213075060532687)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 3.3444816053511705)\n"
                        "x = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                        "r, gb = split(x, 1)\ng, bl = split(gb, 1)\n"
                        "y = add(add(scale(r, 0.299), scale(g, 0.587)), scale(bl, 0.114))\n"
                        "d = scale(sub(gray, y), 8.771929824561404)\n"
                        "out = clamp(add(x, concat(d, d, d)), min=-1.0, max=1.0)\n"
                    ),
                    "input_shape": {"z": ["B", 16], "gray": ["B", 1, 16, 16]},
                    "output_shape": ["B", 3, 16, 16],
                },
                "inputs": {"z": "latent", "gray": "components.luma"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {
                    "source": "flatten()\nlinear(1)",
                    "input_shape": ["B", 3, 16, 16],
                    "output_shape": ["B", 1],
                },
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_color"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    # Default: luma stripped -> direct gray [B, 1, 16, 16] input + BT.601 conditioner spec
    dist_default = tmp_path / "dist_color_default"
    res_def = hg.build(run_dir, output=dist_default, targets=("bundle",), precision="fp32")
    assert res_def.verification is not None and res_def.verification.passed
    spec = json.loads((dist_default / "conditioner" / "spec.json").read_text(encoding="utf-8"))
    assert spec["kind"] == "colorization_luma"
    assert spec["formula"] == LUMA_FORMULA
    assert spec["input_name"] == "gray"
    assert spec["include_preprocessor"] is False
    sess = ort.InferenceSession(str(dist_default / "models" / "generator.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["latent", "gray"]
    assert sess.get_inputs()[1].shape[1:] == [1, 16, 16]
    assert (dist_default / "verification" / "smoke_grid.png").is_file()

    # --include-preprocessor: keeps luma in-graph -> real [B, 3, 16, 16] input
    dist_prep = tmp_path / "dist_color_prep"
    res_prep = hg.build(
        run_dir,
        output=dist_prep,
        targets=("bundle",),
        precision="fp32",
        include_preprocessor=True,
    )
    assert res_prep.verification is not None and res_prep.verification.passed
    sess_p = ort.InferenceSession(str(dist_prep / "models" / "generator.onnx"), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess_p.get_inputs()] == ["latent", "real"]
    assert sess_p.get_inputs()[1].shape[1:] == [3, 16, 16]


def test_siglip2_conditioner_train_mean_prompt_bank_and_remote_endpoint(tmp_path):
    # Create a tiny synthetic SigLIP2 dataset cache with split='train' rows
    ds_root = tmp_path / "siglip_secret_dataset"
    cache_dir = ds_root / "cache"
    cache_dir.mkdir(parents=True)
    pairs = ds_root / "pairs.csv"
    pairs.write_text("row_id,caption\n0,red flower\n1,blue flower\n", encoding="utf-8")
    pairs_sha = hashlib.sha256(pairs.read_bytes()).hexdigest()

    torch.save(
        {
            "pairs_sha256": pairs_sha,
            "row_splits": ["train", "train"],
            "images_u8": torch.zeros(2, 3, 16, 16, dtype=torch.uint8),
            "unique_class_ids": torch.tensor([0, 1]),
            "unique_color_ids": torch.tensor([0, 1]),
            "flat_rows_by_image": torch.tensor([0, 1]),
            "image_row_starts": torch.tensor([0, 1]),
            "image_row_counts": torch.tensor([1, 1]),
        },
        cache_dir / "images_16.pt",
    )
    pooled_raw = torch.randn(2, 768, dtype=torch.float32)
    torch.save({"pairs_sha256": pairs_sha, "pooled_fp16": pooled_raw.to(torch.float16)}, cache_dir / "siglip2_base_p16_224.pt")

    # Build a synthetic checkpoint for a SigLIP2-conditioned generator (no network download needed)
    cfg = resolve_config({
        "name": "mini-siglip2-t2i",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu"},
        "prior": {"kind": "particles", "args": {"num_particles": 8, "z_dim": 16}},
        "data": {
            "factory": "hypergan.text2img:TextImagePairData",
            "args": {"root": str(ds_root), "image_size": 16, "center_text": True},
        },
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        "text_scaled = scale(text, 4.0, name='g_text_scale')\n"
                        "cond = concat(z, text_scaled)\n"
                        "h = linear(cond, 192, name='g_rgb')\n"
                        "h = reshape(h, 3, 8, 8)\n"
                        "out = tanh(h)\n"
                    ),
                    "input_shape": {"z": ["B", 16], "text": ["B", 768]},
                    "output_shape": ["B", 3, 8, 8],
                },
                "inputs": {"z": "latent", "text": "batch.text_pooled"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "flatten()\nlinear(1)", "input_shape": ["B", 3, 8, 8], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    from hypergan.recipes import ComponentGraph, make_prior
    cg = ComponentGraph(cfg["components"]).eval()
    prior = make_prior(cfg["prior"], device="cpu").eval()
    run_dir = tmp_path / "run_t2i"
    ckpt = run_dir / "checkpoints" / "att-1-step-00000001-u1"
    ckpt.mkdir(parents=True)
    state_pt = ckpt / "state.pt"
    torch.save(
        {
            "step": 1,
            "ema_graph": {f"models.generator.{k}": v for k, v in cg.models["generator"].state_dict().items()},
            "ema_prior": prior.state_dict(),
            "buffers": {"ema_graph": {}, "ema_prior": {}},
            "last_batch": {"text_pooled": torch.randn(2, 768)},
        },
        state_pt,
    )
    (ckpt / "manifest.json").write_text(
        json.dumps({"step": 1, "run_id": "t2i-test", "config": cfg, "state_sha256": file_sha256(state_pt)}),
        encoding="utf-8",
    )

    pb_path = tmp_path / "prompts.json"
    pb_path.write_text(
        json.dumps({
            "centered": False,
            "prompts": ["crimson rose", "golden sunflower"],
            "embeddings": [torch.randn(768).tolist(), torch.randn(768).tolist()],
        }),
        encoding="utf-8",
    )

    dist_t2i = tmp_path / "dist_t2i"
    res = hg.build(
        run_dir,
        output=dist_t2i,
        targets=("bundle",),
        precision="fp32",
        prompt_bank=pb_path,
        remote_endpoint="https://encoder.example.com/siglip2",
    )
    assert res.verification is not None and res.verification.passed
    spec = json.loads((dist_t2i / "conditioner" / "spec.json").read_text(encoding="utf-8"))
    assert spec["kind"] == "siglip2_text"
    assert spec["center_text"] is True
    assert spec["in_graph_scale"] == pytest.approx(4.0)
    assert spec["remote_endpoint"] == "https://encoder.example.com/siglip2"
    assert (dist_t2i / "conditioner" / "train_mean.bin").is_file()
    assert (dist_t2i / "conditioner" / "train_mean.safetensors").is_file()
    assert (dist_t2i / "conditioner" / "prompt_bank.json").is_file()
    assert (dist_t2i / "conditioner" / "prompt_bank.bin").is_file()
    # Local dataset path must NEVER leak into spec.json or manifest.json!
    assert "siglip_secret_dataset" not in (dist_t2i / "manifest.json").read_text(encoding="utf-8")
    assert "siglip_secret_dataset" not in (dist_t2i / "conditioner" / "spec.json").read_text(encoding="utf-8")


def test_hndl_019_moe_and_2d_window_generator_builds_and_verifies(tmp_path):
    from PIL import Image

    data_dir = tmp_path / "moe_imgs"
    data_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (i * 50, 120, 200 - i * 40)).save(data_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "mini-moe-2dwin-16",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 0},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 16}},
        "data": {"factory": "image_folder", "args": {"root": str(data_dir), "height": 16, "width": 16}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        "h = linear(z, 16 * 32, name='g_stem')\n"
                        "h = reshape(h, 16, 32)\n"
                        "b = attention(h, 4, dropout=0.0, rope=True, spatial_shape=(4, 4), name='s4_attn')\n"
                        "h = add(h, b)\n"
                        "routed = moe(h, experts=4, hidden=32, top_k=2, expert_kind='mlp', activation='gelu', scoring='sigmoid', name='s4_moe')\n"
                        "h = add(h, routed)\n"
                        "h = linear(h, 4 * 16, init={'weight': icnr(scale=2), 'bias': 0}, name='up8_proj')\n"
                        "h = permute(h, 2, 1)\n"
                        "h = reshape(h, 4 * 16, 4, 4)\n"
                        "h = pixel_shuffle(h, 2, blur=True, name='up8')\n"
                        "h = reshape(h, 16, 64)\n"
                        "h = permute(h, 2, 1)\n"
                        "b2 = attention(h, 2, dropout=0.0, rope=True, spatial_shape=(8, 8), window_size=3, window_mode='2d', name='s8_win2d')\n"
                        "h = add(h, b2)\n"
                        "h = linear(h, 4 * 3, init={'weight': icnr(scale=2), 'bias': 0}, name='g_rgb')\n"
                        "h = permute(h, 2, 1)\n"
                        "h = reshape(h, 12, 8, 8)\n"
                        "h = pixel_shuffle(h, 2, blur=True)\n"
                        "out = tanh(h)\n"
                    ),
                    "input_shape": {"z": ["B", 16]},
                    "output_shape": ["B", 3, 16, 16],
                },
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "flatten()\nlinear(1)", "input_shape": ["B", 3, 16, 16], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_moe"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    # Test with window_2d_mode="unfold" alias -> canonicalized to "local" + dense MoE lowering!
    dist_moe = tmp_path / "dist_moe"
    res = hg.build(
        run_dir,
        output=dist_moe,
        targets=("bundle",),
        precision="fp32",
        moe_lowering="dense",
        window_2d_mode="unfold",
    )
    assert res.verification is not None and res.verification.passed
    assert res.verification.max_abs_err is not None and res.verification.max_abs_err <= 1e-4

    # Also build in FP16 with keep_sensitive_fp32=True and verify PSNR/SSIM parity!
    dist_moe_fp16 = tmp_path / "dist_moe_fp16"
    res_fp16 = hg.build(
        run_dir,
        output=dist_moe_fp16,
        targets=("bundle",),
        precision="fp16",
        keep_sensitive_fp32=True,
    )
    assert res_fp16.verification is not None and res_fp16.verification.passed
    assert res_fp16.verification.psnr_db is not None and res_fp16.verification.psnr_db >= 35.0
    assert res_fp16.verification.ssim is not None and res_fp16.verification.ssim >= 0.98


def test_pluggable_layer_target_plugin_integration(tmp_path):
    run_dir = _train_small_unconditional(tmp_path, prior_kind="particles")

    def _build_dummy_kit(ctx):
        target_dir = ctx["staging_dir"] / "targets" / "mockkit"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / "runner.txt"
        out_file.write_text(f"model={ctx['name']} batch={ctx['batch']}\n", encoding="utf-8")
        return BuildTargetResult(
            target="mockkit",
            path=ctx["dest_dir"] / "targets" / "mockkit",
            files=["targets/mockkit/runner.txt"],
            size_bytes=out_file.stat().st_size,
            sha256=file_sha256(out_file),
        )

    plugin = TargetPlugin(
        name="mockkit",
        description="Synthetic PR-B style layer plugin",
        kind="layer",
        default_precision="fp16",
        default_batch="static:1",
        requires_onnx=True,
        builder=_build_dummy_kit,
    )
    try:
        register_target(plugin)
        dist_dir = tmp_path / "dist_plugin"
        res = hg.build(run_dir, output=dist_dir, targets=("bundle", "mockkit"), precision="fp32")
        assert "mockkit" in res.targets
        assert (dist_dir / "targets" / "mockkit" / "runner.txt").is_file()
        assert "batch=static:1" in (dist_dir / "targets" / "mockkit" / "runner.txt").read_text(encoding="utf-8")
        assert "targets/mockkit/runner.txt" in res.files
        assert "targets/mockkit/runner.txt" in (dist_dir / "SHA256SUMS").read_text(encoding="utf-8")
    finally:
        _TARGET_REGISTRY.pop("mockkit", None)


def test_onnx_external_data_split_and_sha256_sidecars(tmp_path):
    """Models exceeding external_data_threshold_mb emit normalized *.onnx_data + *.onnx_data.sha256 sidecars."""
    cfg = resolve_config({
        "name": "ext-data-test",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 5},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 8}},
        "data": {"factory": "gaussian_grid", "args": {"side": 2}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    # ~1.1 MiB FP32 weights -> triggers external_data split at threshold=1 MB
                    "source": "linear(512)\nrelu()\nlinear(512)\nrelu()\nlinear(2)\ntanh()",
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 2],
                },
                "inputs": {"x": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "linear(8)\nlinear(1)", "input_shape": ["B", 2], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_ext"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    # 1. Single-file onnx target with threshold=1 MB emits model.onnx, model.onnx.sha256, model.onnx_data, model.onnx_data.sha256
    onnx_file = tmp_path / "ext_single.onnx"
    res_single = hg.build(
        run_dir,
        output=onnx_file,
        targets=("onnx",),
        precision="fp32",
        external_data_threshold_mb=1,
    )
    data_file = tmp_path / "ext_single.onnx_data"
    assert res_single.verification is not None and res_single.verification.passed
    assert onnx_file.is_file()
    assert data_file.is_file()
    assert (tmp_path / "ext_single.onnx.sha256").read_text(encoding="utf-8").strip().startswith(file_sha256(onnx_file))
    assert (tmp_path / "ext_single.onnx_data.sha256").read_text(encoding="utf-8").strip().startswith(file_sha256(data_file))
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    out = sess.run(["output"], {"latent": np.zeros((2, 8), dtype=np.float32)})[0]
    assert out.shape == (2, 2)

    # 2. Bundle target records both models/generator.onnx and models/generator.onnx_data in manifest & SHA256SUMS
    dist_dir = tmp_path / "dist_ext"
    res_bundle = hg.build(
        run_dir,
        output=dist_dir,
        targets=("bundle",),
        precision="fp32",
        external_data_threshold_mb=1,
    )
    assert res_bundle.verification is not None and res_bundle.verification.passed
    assert (dist_dir / "models" / "generator.onnx_data").is_file()
    assert "models/generator.onnx_data" in res_bundle.files
    sums = (dist_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "models/generator.onnx_data" in sums
    manifest = json.loads((dist_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "models/generator.onnx_data" in manifest["files"]
    assert manifest["files"]["models/generator.onnx_data"]["sha256"] == file_sha256(
        dist_dir / "models" / "generator.onnx_data"
    )
