"""Tests for FP16 selective lowering, overflow protection, output adapters/layouts, colorization luma-lock, and budgets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import hypergan as hg
from hypergan.cli import main as cli_main
from hypergan.config import resolve_config

pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
ort = pytest.importorskip("onnxruntime")


def _make_high_activation_nonorm_run(tmp_path: Path) -> Path:
    """Create a zero-norm generator whose intermediate activations exceed FP16's 65504 limit (20000 -> 100000 -> scaled down)."""
    cfg = resolve_config({
        "name": "nonorm-overflow-probe",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 1},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 8}},
        "data": {"factory": "gaussian_grid", "args": {"side": 2}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        "h = linear(x, 16, name='g_big')\n"
                        "h = scale(h, 100000.0, name='g_spike')\n"
                        "h = scale(h, 0.00001, name='g_unspike')\n"
                        "out = tanh(linear(h, 2, name='g_rgb'))\n"
                    ),
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 2],
                },
                "inputs": {"x": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "linear(1)", "input_shape": ["B", 2], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_nonorm_spike"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    return run_dir


def test_fp16_activation_probe_protects_nonorm_overflow_and_fails_when_disabled(tmp_path):
    run_dir = _make_high_activation_nonorm_run(tmp_path)

    # With keep_sensitive_fp32=True (default): activation probe detects |act| > 16384 and protects g_spike in FP32!
    dist_safe = tmp_path / "dist_safe_fp16"
    res = hg.build(run_dir, output=dist_safe, targets=("bundle",), precision="fp16", keep_sensitive_fp32=True)
    assert res.verification is not None and res.verification.passed
    assert res.verification.max_activation_abs is not None and res.verification.max_activation_abs > 16384.0
    assert res.verification.fp16_overflow_detected is False
    manifest = json.loads((dist_safe / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_summary"]["overflow_protected"], "Expected overflow-flagged node to be protected in FP32"

    # With keep_sensitive_fp32=False: FP16 overflows to Inf -> NaN and verification fails cleanly without leaving dest!
    dist_unsafe = tmp_path / "dist_unsafe_fp16"
    with pytest.raises(RuntimeError, match="verification failed|non-finite|NaN|Inf|parity"):
        hg.build(run_dir, output=dist_unsafe, targets=("bundle",), precision="fp16", keep_sensitive_fp32=False)
    assert not dist_unsafe.exists()


def test_colorization_fp16_preserves_bt601_luminance_lock_and_halves_size(tmp_path):
    from PIL import Image

    data_dir = tmp_path / "col_fp16_imgs"
    data_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (30 + i * 50, 80 + i * 35, 200 - i * 40)).save(data_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "colorization-fp16-luma-lock",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 2},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 32}},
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
                        "e = resblock(gray, 32, norm='group_norm', groups=8, name='enc')\n"
                        "e = resblock(e, 64, norm='group_norm', groups=8, name='mid')\n"
                        "e = resblock(e, 16, norm='group_norm', groups=8, name='dec')\n"
                        "e = group_norm(e, 8, affine=False)\n"
                        "basis = reshape(e, 16, 256)\n"
                        "palette = linear(z, 48, bias=False, name='palette_head')\n"
                        "palette = reshape(palette, 3, 16)\n"
                        "raw = reshape(matmul(palette, basis), 3, 16, 16)\n"
                        "x = tanh(scale(raw, 0.25))\n"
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
                    "input_shape": {"z": ["B", 32], "gray": ["B", 1, 16, 16]},
                    "output_shape": ["B", 3, 16, 16],
                },
                "inputs": {"z": "latent", "gray": "components.luma"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "flatten()\nlinear(1)", "input_shape": ["B", 3, 16, 16], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_col_fp16"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    dist_fp32 = tmp_path / "dist_col_fp32"
    dist_fp16 = tmp_path / "dist_col_fp16"
    res32 = hg.build(run_dir, output=dist_fp32, targets=("bundle",), precision="fp32")
    res16 = hg.build(run_dir, output=dist_fp16, targets=("bundle",), precision="fp16", keep_sensitive_fp32=True)

    assert res32.verification is not None and res32.verification.passed
    assert res16.verification is not None and res16.verification.passed
    assert res16.verification.psnr_db is not None and res16.verification.psnr_db >= 35.0
    assert res16.verification.ssim is not None and res16.verification.ssim >= 0.98
    luma_inv = res16.verification.domain_invariants["bt601_luminance_lock"]
    assert luma_inv["passed"] is True
    assert luma_inv["max_abs_err"] <= 1e-4

    # FP16 ONNX weights must be significantly smaller than FP32 ONNX weights
    size32 = (dist_fp32 / "models" / "generator.onnx").stat().st_size
    size16 = (dist_fp16 / "models" / "generator.onnx").stat().st_size
    assert size16 < size32 * 0.70, f"Expected FP16 ONNX ({size16}) to be much smaller than FP32 ({size32})"

    # --include-preprocessor --precision fp16 keeps parameter-free luma in FP32 so BT.601 lock holds
    dist_fp16_prep = tmp_path / "dist_col_fp16_prep"
    res16_prep = hg.build(
        run_dir,
        output=dist_fp16_prep,
        targets=("bundle",),
        precision="fp16",
        keep_sensitive_fp32=True,
        include_preprocessor=True,
    )
    assert res16_prep.verification is not None and res16_prep.verification.passed
    prep_luma_inv = res16_prep.verification.domain_invariants["bt601_luminance_lock"]
    assert prep_luma_inv["passed"] is True
    assert prep_luma_inv["max_abs_err"] <= 1e-4

    # --precision fp32 --output-adapter rgba_u8 --layout nhwc tolerates 1-LSB uint8 tie rounding
    dist_u8 = tmp_path / "dist_col_fp32_rgba_u8"
    res_u8 = hg.build(
        run_dir,
        output=dist_u8,
        targets=("bundle",),
        precision="fp32",
        output_adapter="rgba_u8",
        layout="nhwc",
    )
    assert res_u8.verification is not None and res_u8.verification.passed
    assert res_u8.verification.max_abs_err is not None and res_u8.verification.max_abs_err <= 1.0
    assert res_u8.verification.psnr_db is not None and res_u8.verification.psnr_db >= 55.0
    assert res_u8.verification.ssim is not None and res_u8.verification.ssim >= 0.999


def test_output_adapters_layouts_budgets_direct_pt_and_cli_json(tmp_path, capsys):
    from PIL import Image

    data_dir = tmp_path / "adapt_imgs"
    data_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (8, 8), (i * 60, 128, 255 - i * 60)).save(data_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "img-adapter-test",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 4},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 8}},
        "data": {"factory": "image_folder", "args": {"root": str(data_dir), "height": 8, "width": 8}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": "h = linear(x, 192, name='g_rgb')\nh = reshape(h, 3, 8, 8)\nout = tanh(h)",
                    "input_shape": ["B", 8],
                    "output_shape": ["B", 3, 8, 8],
                },
                "inputs": {"x": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "flatten()\nlinear(1)", "input_shape": ["B", 3, 8, 8], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_adapt"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    # Test rgb01, rgba01, and rgba_u8 + nhwc
    for adapter, layout, exp_shape, exp_dtype in (
        ("rgb01", "nchw", (2, 3, 8, 8), np.float32),
        ("rgba01", "nchw", (2, 4, 8, 8), np.float32),
        ("rgba_u8", "nhwc", (2, 8, 8, 4), np.uint8),
    ):
        out_dir = tmp_path / f"dist_{adapter}_{layout}"
        res = hg.build(
            run_dir,
            output=out_dir,
            targets=("bundle",),
            precision="fp32",
            output_adapter=adapter,
            layout=layout,
        )
        assert res.verification is not None and res.verification.passed
        sess = ort.InferenceSession(str(out_dir / "models" / "generator.onnx"), providers=["CPUExecutionProvider"])
        out = sess.run(["output"], {"latent": np.zeros((2, 8), dtype=np.float32)})[0]
        assert out.shape == exp_shape
        assert out.dtype == exp_dtype
        if adapter == "rgba_u8":
            assert int(out[..., 3].min()) == 255 and int(out[..., 3].max()) == 255
        elif adapter == "rgba01":
            assert float(out[:, 3].min()) == pytest.approx(1.0)
        else:
            assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    # Budget enforcement fails cleanly without writing destination
    bad_budget_dir = tmp_path / "dist_budget_fail"
    with pytest.raises(RuntimeError, match="Size budget exceeded"):
        hg.build(
            run_dir,
            output=bad_budget_dir,
            targets=("bundle",),
            precision="fp32",
            budgets={"max_size_mb": 0.0001},
        )
    assert not bad_budget_dir.exists()

    # Build from a direct standalone .pt bundle via CLI --json
    pt_file = tmp_path / "standalone.pt"
    hg.build(run_dir, output=pt_file, targets=("pt",))
    cli_dist = tmp_path / "dist_from_pt"
    rc = cli_main([
        "build",
        str(pt_file),
        "-t", "bundle,pt,safetensors,pt2",
        "-o", str(cli_dist),
        "--precision", "fp32",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output_dir"] == str(cli_dist)
    assert payload["verification"]["passed"] is True
    assert {"bundle", "pt", "safetensors", "pt2"} <= set(payload["targets"])
    assert (cli_dist / "models" / "generator.onnx").is_file()
    assert (cli_dist / "models" / "model.pt").is_file()
    assert (cli_dist / "models" / "model.safetensors").is_file()
    assert (cli_dist / "models" / "generator.pt2").is_file()
