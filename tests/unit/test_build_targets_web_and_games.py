"""Comprehensive tests for ``--target web`` (WebGPU/WASM + hypergan-web.mjs) and game-engine kits (unity, unreal, godot)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import hypergan as hg
from hypergan.checkpoints import file_sha256
from hypergan.config import resolve_config

pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")

_FORBIDDEN_CDN_FRAGMENTS = (
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "esm.sh",
    "fonts.googleapis.com",
    "fonts.gstatic.com",
    "cdn.skypack.dev",
)

_OFFLINE_255LABS_FILES = (
    "255labs-tokens.css",
    "brand.css",
    "theme.js",
    "logo.png",
    "255labs-lockup.svg",
    "manrope-latin-variable.woff2",
    "ibm-plex-mono-latin-400.woff2",
    "Manrope-OFL.txt",
    "IBM-Plex-Mono-OFL.txt",
    "THIRD_PARTY_LICENSES.txt",
)


def _verify_sha256sums_tree(root: Path) -> None:
    sums_path = root / "SHA256SUMS"
    assert sums_path.is_file()
    lines = [line for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines, "SHA256SUMS must be non-empty"

    recorded: dict[str, str] = {}
    for line in lines:
        digest, rel = line.split("  ", 1)
        recorded[rel] = digest
        file_path = root / rel
        assert file_path.is_file(), f"Missing file from SHA256SUMS: {rel}"
        assert file_sha256(file_path) == digest, f"SHA-256 mismatch for {rel}"

    # Every file in the artifact directory except SHA256SUMS itself must be listed.
    actual_files = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    assert set(recorded.keys()) == actual_files

    # Also validate with GNU sha256sum when available.
    if shutil.which("sha256sum"):
        proc = subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"sha256sum -c failed:\n{proc.stdout}\n{proc.stderr}"


def _assert_no_host_path_or_cdn_leaks(root: Path, forbidden_tokens: tuple[str, ...]) -> None:
    text_exts = {
        ".json", ".md", ".txt", ".html", ".css", ".js", ".mjs", ".wgsl",
        ".glsl", ".compute", ".cs", ".gd", ".h", ".cpp", ".cfg", ".snippet", "",
    }
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in text_exts and path.name not in ("_headers", "SHA256SUMS"):
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        assert ".staging-" not in content, f".staging- leaked in {rel}"
        for tok in forbidden_tokens:
            assert tok not in content, f"Host path token {tok!r} leaked in {rel}"
        if rel.startswith("targets/web/"):
            lower = content.lower()
            for cdn in _FORBIDDEN_CDN_FRAGMENTS:
                assert cdn not in lower, f"External CDN URL {cdn!r} found in offline web asset {rel}"


def _train_unconditional_gaussian_grid(tmp_path: Path, *, prior_kind: str = "particles", code_law: str | None = None) -> Path:
    model = hg.packaged("gaussian-grid")
    if prior_kind == "gaussian":
        model = hg.override(model, {"prior": {"kind": "gaussian", "args": {"z_dim": 4}}, "prior_regularizer": {"weight": 0.0}})
    elif code_law == "fresh_gaussian":
        model = hg.override(model, {
            "defaults": "particlegan:unified_v20",
            "recipe": {"prior_code_law": "fresh_gaussian", "prior_update": "frozen"},
        })
    run_dir = tmp_path / f"run_gg_{prior_kind}_{code_law or 'default'}"
    hg.train(model, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    return run_dir


def _train_mini_colorizer(tmp_path: Path) -> Path:
    from PIL import Image

    data_dir = tmp_path / "secret_color_ds"
    data_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (30 + i * 50, 90 + i * 30, 180 - i * 35)).save(data_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "colorization-128-mini",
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
                "args": {"source": "flatten()\nlinear(1)", "input_shape": ["B", 3, 16, 16], "output_shape": ["B", 1]},
                "inputs": {"x": "candidate"},
            },
        },
    })
    run_dir = tmp_path / "run_colorizer"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    return run_dir


def _build_synthetic_text2img_moe_run(tmp_path: Path) -> tuple[Path, Path]:
    ds_root = tmp_path / "secret_t2i_dataset"
    cache_dir = ds_root / "cache"
    cache_dir.mkdir(parents=True)
    pairs = ds_root / "pairs.csv"
    pairs.write_text("row_id,caption\n0,red lotus\n1,blue iris\n", encoding="utf-8")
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
    gen_rng = torch.Generator().manual_seed(7)
    pooled_raw = torch.randn(2, 768, generator=gen_rng, dtype=torch.float32)
    torch.save({"pairs_sha256": pairs_sha, "pooled_fp16": pooled_raw.to(torch.float16)}, cache_dir / "siglip2_base_p16_224.pt")

    cfg = resolve_config({
        "name": "t2i-moe-2dwin-mini",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu"},
        "prior": {"kind": "particles", "args": {"num_particles": 12, "z_dim": 16}},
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
                        "h = linear(cond, 16 * 16, name='g_stem')\n"
                        "h = reshape(h, 16, 16)\n"
                        "b = attention(h, 2, dropout=0.0, rope=True, spatial_shape=(4, 4), window_size=3, window_mode='2d', name='s4_win2d')\n"
                        "h = add(h, b)\n"
                        "routed = moe(h, experts=4, hidden=16, top_k=2, expert_kind='mlp', activation='gelu', scoring='sigmoid', name='s4_moe')\n"
                        "h = add(h, routed)\n"
                        "h = linear(h, 4 * 3, init={'weight': icnr(scale=2), 'bias': 0}, name='g_rgb')\n"
                        "h = permute(h, 2, 1)\n"
                        "h = reshape(h, 12, 4, 4)\n"
                        "h = pixel_shuffle(h, 2, blur=True)\n"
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
    run_dir = tmp_path / "run_t2i_moe"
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
        json.dumps({"step": 1, "run_id": "t2i-moe-run", "config": cfg, "state_sha256": file_sha256(state_pt)}),
        encoding="utf-8",
    )

    pb_path = tmp_path / "prompt_bank_in.json"
    pb_path.write_text(
        json.dumps({
            "centered": False,
            "prompts": ["red lotus", "blue iris"],
            "embeddings": [
                torch.randn(768, generator=gen_rng).tolist(),
                torch.randn(768, generator=gen_rng).tolist(),
            ],
        }),
        encoding="utf-8",
    )
    return run_dir, pb_path


def test_unconditional_all_targets_web_and_game_kits_plus_ort_vendoring(tmp_path):
    run_dir = _train_unconditional_gaussian_grid(tmp_path)

    # Create a fake local onnxruntime-web dist dir to exercise --ort-web-dir offline vendoring.
    ort_dir = tmp_path / "secret_local_ort_web_dist"
    ort_dir.mkdir()
    (ort_dir / "ort.webgpu.min.mjs").write_text("export const env = { wasm: {}, webgpu: {} };\n", encoding="utf-8")
    (ort_dir / "ort-wasm-simd-threaded.jsep.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (ort_dir / "LICENSE").write_text("MIT License\n", encoding="utf-8")

    dist_dir = tmp_path / "dist_all_uncond"
    res = hg.build(
        run_dir,
        output=dist_dir,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        ort_web_dir=ort_dir,
    )
    assert res.verification is not None and res.verification.passed
    assert res.precision == "fp16"
    assert set(res.targets) >= {"bundle", "web", "unity", "unreal", "godot"}

    # Auto batch must resolve to static:1 for web/unity/unreal/godot.
    manifest = json.loads((dist_dir / "manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((dist_dir / "schema.json").read_text(encoding="utf-8"))
    assert manifest["batch"] == "static:1"
    assert schema["batch"] == "static:1"

    # Full SHA256SUMS + manifest.files coverage + zero host/CDN leaks.
    _verify_sha256sums_tree(dist_dir)
    _assert_no_host_path_or_cdn_leaks(
        dist_dir,
        (str(tmp_path), "secret_local_ort_web_dist", "/nvme/", "/home/"),
    )

    # Check offline 255labs v2 web assets copied byte-for-byte.
    web_root = dist_dir / "targets" / "web"
    from importlib.resources import files as resource_files
    for name in _OFFLINE_255LABS_FILES:
        dst_asset = web_root / "assets" / name
        assert dst_asset.is_file(), f"Missing 255labs asset: {name}"
        assert dst_asset.read_bytes() == resource_files("hypergan.web_assets").joinpath(name).read_bytes()

    # Check vendored ORT Web files & config.json.
    web_cfg = json.loads((web_root / "config.json").read_text(encoding="utf-8"))
    assert web_cfg["ortVendored"] is True
    assert "ort.webgpu.min.mjs" in web_cfg["ortFiles"]
    assert (web_root / "vendor" / "ort" / "ort.webgpu.min.mjs").is_file()
    assert (web_root / "vendor" / "ort" / "ort-wasm-simd-threaded.jsep.wasm").is_file()

    # Check _headers COOP/COEP/CORP + CSP matching web_server.py:1795.
    headers_text = (web_root / "_headers").read_text(encoding="utf-8")
    assert "Cross-Origin-Opener-Policy: same-origin" in headers_text
    assert "Cross-Origin-Embedder-Policy: require-corp" in headers_text
    assert "Cross-Origin-Resource-Policy: same-origin" in headers_text
    assert "script-src 'self' 'wasm-unsafe-eval'" in headers_text
    assert "worker-src 'self'" in headers_text
    assert "object-src 'none'" in headers_text
    assert "frame-ancestors 'none'" in headers_text

    # Check SDK capabilities in hypergan-web.mjs.
    sdk_src = (web_root / "hypergan-web.mjs").read_text(encoding="utf-8")
    for required_sym in (
        "window.crossOriginIsolated",
        "ort.Tensor.fromGpuBuffer",
        "enableGraphCapture",
        "maxBufferSize",
        "shader-f16",
        "OPFSCache",
        "externalData",
        "PCG32",
        "float16ToFloat32",
        "slerp",
    ):
        assert required_sym in sdk_src, f"Missing {required_sym} in hypergan-web.mjs"

    # Check Unity kit.
    unity_root = dist_dir / "targets" / "unity"
    unity_pkg = json.loads((unity_root / "package.json").read_text(encoding="utf-8"))
    assert unity_pkg["dependencies"]["com.unity.ai.inference"] == "2.6.0"
    unity_cs = (unity_root / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert "BackendType.GPUCompute" in unity_cs
    assert "ScheduleIterable()" in unity_cs
    assert "TextureConverter.RenderToTexture" in unity_cs
    assert "Mathf.HalfToFloat" in unity_cs
    assert (unity_root / "HyperGANBlit.compute").is_file()
    assert (unity_root / "README.md").is_file()

    # Check Unreal kit.
    unreal_root = dist_dir / "targets" / "unreal"
    unreal_h = (unreal_root / "HyperGANGenerator.h").read_text(encoding="utf-8")
    unreal_cpp = (unreal_root / "HyperGANGenerator.cpp").read_text(encoding="utf-8")
    unreal_md = (unreal_root / "README.md").read_text(encoding="utf-8")
    assert "UNNEModelData" in unreal_h
    assert "NNERuntimeTRT" in unreal_cpp
    assert "NNERuntimeORT" in unreal_cpp
    assert "NNERuntimeRDG" in unreal_h and "NNERuntimeRDG" in unreal_md
    assert "FFloat16" in unreal_cpp
    assert "UE 5.5" in unreal_md and "Opset 20" in unreal_md

    # Check Godot kit.
    godot_root = dist_dir / "targets" / "godot"
    plugin_cfg = (godot_root / "plugin.cfg").read_text(encoding="utf-8")
    assert 'script="plugin.gd"' in plugin_cfg
    plugin_gd = (godot_root / "plugin.gd").read_text(encoding="utf-8")
    assert "@tool" in plugin_gd and "extends EditorPlugin" in plugin_gd
    godot_gd = (godot_root / "hypergan_generator.gd").read_text(encoding="utf-8")
    godot_cs = (godot_root / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    godot_glsl = (godot_root / "shaders" / "nchw_to_rgba.glsl").read_text(encoding="utf-8")
    assert "WorkerThreadPool" in godot_gd
    assert "Texture2DRD" in godot_gd and "RenderingDevice" in godot_gd
    assert "RenderingServer.call_on_render_thread" in godot_gd
    assert "PRIOR_SIGMA: float" in godot_gd and "PRIOR_INIT_STD: float" in godot_gd
    assert "_texture_rd.texture_rd_rid = RID()" in godot_gd
    assert "Microsoft.ML.OnnxRuntime" in godot_cs
    assert "#[compute]" in godot_glsl

    # Check WGSL u32/bitcast byte unpacking, Nginx root redirect, app.mjs bitmap/worker hardening, and zero {{...}} leftovers.
    wgsl_src = (web_root / "blit_nchw_to_rgba.wgsl").read_text(encoding="utf-8")
    assert "array<u32>" in wgsl_src and "bitcast<f32>" in wgsl_src and "array<f32>" not in wgsl_src
    nginx_src = (web_root / "nginx.conf.snippet").read_text(encoding="utf-8")
    assert "location = /" in nginx_src and "return 302 /targets/web/;" in nginx_src
    assert "try_files $uri $uri/ =404;" in nginx_src
    app_src = (web_root / "app.mjs").read_text(encoding="utf-8")
    assert 'addEventListener("error"' in app_src and 'addEventListener("messageerror"' in app_src
    assert app_src.index("const srcW = bitmap.width;") < app_src.index("bitmap.close?.();")
    for p in (dist_dir / "targets").rglob("*"):
        if p.is_file() and p.suffix.lower() not in (".png", ".woff2", ".wasm"):
            assert "{{" not in p.read_text(encoding="utf-8", errors="ignore"), f"Unrendered placeholder in {p}"

    # Check invalid/empty --ort-web-dir rejection.
    empty_ort = tmp_path / "empty_ort"
    empty_ort.mkdir()
    with pytest.raises(ValueError, match="onnxruntime-web"):
        hg.build(run_dir, output=tmp_path / "dist_bad_ort", targets=("web",), ort_web_dir=empty_ort)


def test_colorization_and_text2img_moe_web_and_game_targets_and_inline_prior(tmp_path):
    # 1. Colorization build with all edge targets
    run_color = _train_mini_colorizer(tmp_path)
    dist_color = tmp_path / "dist_color_edge"
    res_color = hg.build(
        run_color,
        output=dist_color,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        precision="fp16",
    )
    assert res_color.verification is not None and res_color.verification.passed
    assert res_color.verification.domain_invariants["bt601_luminance_lock"]["passed"] is True
    _verify_sha256sums_tree(dist_color)
    _assert_no_host_path_or_cdn_leaks(dist_color, (str(tmp_path), "secret_color_ds", "/nvme/", "/home/"))

    color_cfg = json.loads((dist_color / "targets" / "web" / "config.json").read_text(encoding="utf-8"))
    assert color_cfg["conditionerKind"] == "colorization_luma"
    unity_color_cs = (dist_color / "targets" / "unity" / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert 'ConditionerKind = "colorization_luma"' in unity_color_cs
    assert 'ConditionerInputName = "gray"' in unity_color_cs
    assert "OutputHeight = 16" in unity_color_cs and "OutputWidth = 16" in unity_color_cs

    # 2. Text2Img + MoE + 2D-windowed HNDL 0.19.0 + prompt-bank + remote-endpoint + inline prior
    run_t2i, pb_path = _build_synthetic_text2img_moe_run(tmp_path)
    dist_t2i = tmp_path / "dist_t2i_moe_edge"
    res_t2i = hg.build(
        run_t2i,
        output=dist_t2i,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        precision="fp16",
        bake_prior="inline",
        prompt_bank=pb_path,
        remote_endpoint="https://siglip.example.invalid/encode",
    )
    assert res_t2i.verification is not None and res_t2i.verification.passed
    _verify_sha256sums_tree(dist_t2i)
    _assert_no_host_path_or_cdn_leaks(dist_t2i, (str(tmp_path), "secret_t2i_dataset", "/nvme/", "/home/"))

    # Remote endpoint origin is reflected cleanly in CSP connect-src.
    headers_t2i = (dist_t2i / "targets" / "web" / "_headers").read_text(encoding="utf-8")
    assert "connect-src 'self' https://siglip.example.invalid;" in headers_t2i

    # Inline prior bindings parameterized across all 3 game engines.
    assert "UsesInlinePrior = true;" in (dist_t2i / "targets" / "unity" / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert "bUsesInlinePrior = true;" in (dist_t2i / "targets" / "unreal" / "HyperGANGenerator.h").read_text(encoding="utf-8")
    assert "USES_INLINE_PRIOR := true" in (dist_t2i / "targets" / "godot" / "hypergan_generator.gd").read_text(encoding="utf-8")

    # 3. fresh_gaussian prior auto-skips prior.bin cleanly on web/game targets (no broken "res://").
    run_fresh = _train_unconditional_gaussian_grid(tmp_path, code_law="fresh_gaussian")
    dist_fresh = tmp_path / "dist_fresh_edge"
    res_fresh = hg.build(run_fresh, output=dist_fresh, targets=("web", "unity", "unreal", "godot"), precision="fp32")
    assert res_fresh.verification is not None and res_fresh.verification.passed
    assert not (dist_fresh / "prior" / "prior.bin").exists()
    assert 'PriorCodeLaw = "fresh_gaussian"' in (dist_fresh / "targets" / "unity" / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert 'prior_bin_path: String = ""' in (dist_fresh / "targets" / "godot" / "hypergan_generator.gd").read_text(encoding="utf-8")
    assert 'PriorBinResourcePath { get; set; } = "";' in (dist_fresh / "targets" / "godot" / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert "PriorSigma = 0.0f;" in (dist_fresh / "targets" / "unreal" / "HyperGANGenerator.h").read_text(encoding="utf-8")
    assert "return TArray<uint32>();" in (dist_fresh / "targets" / "unreal" / "HyperGANGenerator.cpp").read_text(encoding="utf-8")
    _verify_sha256sums_tree(dist_fresh)

    # 4. Colorization with --include-preprocessor + --output-adapter rgba_u8 --layout nhwc
    dist_color_u8 = tmp_path / "dist_color_preproc_u8_nhwc"
    res_u8 = hg.build(
        run_color,
        output=dist_color_u8,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        precision="fp32",
        include_preprocessor=True,
        output_adapter="rgba_u8",
        layout="nhwc",
    )
    assert res_u8.verification is not None and res_u8.verification.passed
    _verify_sha256sums_tree(dist_color_u8)
    unreal_u8_cpp = (dist_color_u8 / "targets" / "unreal" / "HyperGANGenerator.cpp").read_text(encoding="utf-8")
    assert "TArray<uint32>({ 1u, 3u, 16u, 16u })" in unreal_u8_cpp
    assert "TArray<uint8> OutU8Buf;" in unreal_u8_cpp
    unity_u8_cs = (dist_color_u8 / "targets" / "unity" / "HyperGANGenerator.cs").read_text(encoding="utf-8")
    assert "rawOutput is Tensor<int> intTensor" in unity_u8_cs
    assert "SetTensorLayout" in unity_u8_cs and "TensorLayout.NHWC" in unity_u8_cs
    # Also verify non-preprocessor colorization Unreal shape is 4D {1u, 1u, 16u, 16u}.
    unreal_col_cpp = (dist_color / "targets" / "unreal" / "HyperGANGenerator.cpp").read_text(encoding="utf-8")
    assert "TArray<uint32>({ 1u, 1u, 16u, 16u })" in unreal_col_cpp


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for .mjs syntax and runtime SDK verification")
def test_node_syntax_and_hypergan_web_sdk_math_prior_and_manifest(tmp_path):
    run_dir = _train_unconditional_gaussian_grid(tmp_path)
    dist_dir = tmp_path / "dist_node_sdk"
    res = hg.build(
        run_dir,
        output=dist_dir,
        targets=("bundle", "web"),
        precision="fp32",
        bake_prior="sidecar",
    )
    assert res.verification is not None and res.verification.passed
    web_dir = dist_dir / "targets" / "web"

    # 1. `node --check` on ALL emitted .mjs files.
    for mjs_name in ("hypergan-web.mjs", "app.mjs", "worker.mjs"):
        mjs_path = web_dir / mjs_name
        assert mjs_path.is_file()
        proc = subprocess.run(["node", "--check", str(mjs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed on {mjs_name}:\n{proc.stderr}"

    # Compute exact reference FP16 decoded centers from Python NumPy for cross-language equality check.
    prior_bin_path = dist_dir / "prior" / "prior.bin"
    assert prior_bin_path.is_file()
    expected_centers = np.frombuffer(prior_bin_path.read_bytes(), dtype="<f2").astype(np.float32).tolist()

    # 2. Run a real Node.js ESM unit test against the emitted `hypergan-web.mjs`.
    node_test_script = r"""
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [sdkPath, distDir, expectedCentersJson] = process.argv.slice(2);
const sdk = await import(pathToFileURL(sdkPath).href);
const expectedCenters = JSON.parse(fs.readFileSync(expectedCentersJson, "utf-8"));

// 1. IEEE-754 FP16 decoding edge cases + exact parity with Python NumPy prior.bin
assert.equal(sdk.float16ToFloat32(0x0000), 0.0);
assert.ok(Object.is(sdk.float16ToFloat32(0x8000), -0.0));
assert.equal(sdk.float16ToFloat32(0x3c00), 1.0);
assert.equal(sdk.float16ToFloat32(0xbc00), -1.0);
assert.equal(sdk.float16ToFloat32(0x7bff), 65504.0);
assert.equal(sdk.float16ToFloat32(0x7c00), Infinity);
assert.equal(sdk.float16ToFloat32(0xfc00), -Infinity);
assert.ok(Number.isNaN(sdk.float16ToFloat32(0x7e00)));
assert.ok(Math.abs(sdk.float16ToFloat32(0x0001) - Math.pow(2, -24)) < 1e-12);

const rawPriorBytes = fs.readFileSync(path.join(distDir, "prior", "prior.bin"));
const decodedCenters = sdk.decodeFloat16Buffer(rawPriorBytes);
assert.equal(decodedCenters.length, expectedCenters.length);
for (let i = 0; i < expectedCenters.length; i += 1) {
  assert.equal(decodedCenters[i], expectedCenters[i], `FP16 center mismatch at index ${i}`);
}

// 2. PCG32 + Box-Muller determinism & distribution sanity
const rngA = new sdk.PCG32(12345);
const rngB = new sdk.PCG32(12345);
const rngC = new sdk.PCG32(99999);
const seqA = Array.from({ length: 16 }, () => rngA.nextGaussian());
const seqB = Array.from({ length: 16 }, () => rngB.nextGaussian());
const seqC = Array.from({ length: 16 }, () => rngC.nextGaussian());
assert.deepEqual(seqA, seqB);
assert.notDeepEqual(seqA, seqC);
for (const v of seqA) assert.ok(Number.isFinite(v));

const boundRng = new sdk.PCG32(7);
for (let i = 0; i < 200; i += 1) {
  const n = boundRng.nextInt(13);
  assert.ok(Number.isInteger(n) && n >= 0 && n < 13);
}

// 3. SLERP & LERP math
const v1 = new Float32Array([2.0, 0.0, 0.0, 0.0]);
const v2 = new Float32Array([0.0, 2.0, 0.0, 0.0]);
const mid = sdk.slerp(v1, v2, 0.5);
assert.ok(Math.abs(mid[0] - Math.SQRT2) < 1e-5);
assert.ok(Math.abs(mid[1] - Math.SQRT2) < 1e-5);
const midNorm = Math.hypot(mid[0], mid[1], mid[2], mid[3]);
assert.ok(Math.abs(midNorm - 2.0) < 1e-5);
assert.deepEqual(Array.from(sdk.slerp(v1, v2, 0.0)), Array.from(v1));
assert.deepEqual(Array.from(sdk.slerp(v1, v2, 1.0)), Array.from(v2));
const lin = sdk.lerp(v1, v2, 0.25);
assert.ok(Math.abs(lin[0] - 1.5) < 1e-6 && Math.abs(lin[1] - 0.5) < 1e-6);

// 4. Parse real emitted manifest.json + schema.json + PriorSampler across all 3 modes
const manifest = JSON.parse(fs.readFileSync(path.join(distDir, "manifest.json"), "utf-8"));
const schema = JSON.parse(fs.readFileSync(path.join(distDir, "schema.json"), "utf-8"));
const parsed = sdk.parseManifestAndSchema(manifest, schema, "https://example.invalid/dist/manifest.json");
assert.equal(parsed.isStaticBatch1, true);
assert.equal(parsed.assets.onnx.path, "models/generator.onnx");
assert.equal(parsed.assets.priorBin.path, "prior/prior.bin");
assert.equal(parsed.assets.priorBin.sha256, manifest.files["prior/prior.bin"].sha256);

const samplerSidecar = sdk.PriorSampler.fromBinary(parsed.prior, rawPriorBytes);
assert.equal(samplerSidecar.hasParticleTable, true);
const s1 = samplerSidecar.sampleLatent(42);
const s2 = samplerSidecar.sampleLatent(42);
assert.deepEqual(Array.from(s1.latent), Array.from(s2.latent));
assert.equal(s1.particleIndex, s2.particleIndex);

const samplerInline = new sdk.PriorSampler({ ...parsed.prior, mode: "inline" }, null);
const inl1 = samplerInline.sampleInline(42);
const inl2 = samplerInline.sampleInline(42);
assert.deepEqual(Array.from(inl1.particleIdx), Array.from(inl2.particleIdx));
assert.deepEqual(Array.from(inl1.eps), Array.from(inl2.eps));

const samplerFresh = new sdk.PriorSampler({ kind: "particles", code_law: "fresh_gaussian", mode: "none", z_dim: 4, init_std: 1.0 }, null);
assert.equal(samplerFresh.hasParticleTable, false);
assert.equal(samplerFresh.sampleLatent(42).particleIndex, null);

// 5. Colorization BT.601 luma + white alpha composite + SigLIP2 centering
const rgba = new Uint8ClampedArray([
  255, 0, 0, 255,    // pure red -> 0.299 -> 2*0.299 - 1 = -0.402
  0, 255, 0, 0,      // transparent -> white composite (1.0) -> +1.0
]);
const luma = sdk.rgbToBt601Luma(rgba, 2, 1, 2, 1, { alphaComposite: "white" });
assert.ok(Math.abs(luma[0] - (0.299 * 2 - 1)) < 1e-4, `got ${luma[0]}`);
assert.ok(Math.abs(luma[1] - 1.0) < 1e-4, `got ${luma[1]}`);

const centered = sdk.centerAndNormalizeEmbedding(new Float32Array([4, 2, 0]), new Float32Array([1, 2, 0]));
assert.ok(Math.abs(centered[0] - 1.0) < 1e-6 && Math.abs(centered[1]) < 1e-6);

// 6. Runtime window.crossOriginIsolated guard
globalThis.window = { crossOriginIsolated: false };
assert.equal(sdk.isCrossOriginIsolated(), false);
assert.equal(sdk.resolveWasmNumThreads(4), 1);

globalThis.window = { crossOriginIsolated: true };
assert.equal(sdk.isCrossOriginIsolated(), true);
assert.equal(sdk.resolveWasmNumThreads(4), 4);
delete globalThis.window;

// 7. resolveOrtBaseUrl (artifact root vs module default), sanitizeManifestParam (protocol-relative & cross-origin),
//    rgbToLetterboxNchw (3-channel --include-preprocessor), and int64/int32 _buildFeeds coercion
const defaultOrt = sdk.resolveOrtBaseUrl(null);
assert.ok(defaultOrt.endsWith("/targets/web/vendor/ort/"), `unexpected default ortBaseUrl: ${defaultOrt}`);
globalThis.location = { href: "https://artifact.local/" };
assert.equal(
  sdk.resolveOrtBaseUrl("./targets/web/vendor/ort/"),
  "https://artifact.local/targets/web/vendor/ort/"
);
delete globalThis.location;

const pageHref = "https://site.local/targets/web/index.html";
assert.equal(sdk.sanitizeManifestParam("//evil.com/manifest.json", pageHref), "https://site.local/manifest.json");
assert.equal(sdk.sanitizeManifestParam("https://evil.com/manifest.json", pageHref), "https://site.local/manifest.json");
assert.equal(sdk.sanitizeManifestParam("javascript:alert(1)", pageHref), "https://site.local/manifest.json");
assert.equal(
  sdk.sanitizeManifestParam("./custom/manifest.json", pageHref),
  "https://site.local/targets/web/custom/manifest.json"
);

const rgbNchw = sdk.rgbToLetterboxNchw(rgba, 2, 1, 2, 1, { alphaComposite: "white" });
assert.equal(rgbNchw.length, 3 * 2 * 1);
assert.ok(Math.abs(rgbNchw[0] - 1.0) < 1e-5 && Math.abs(rgbNchw[2] - (-1.0)) < 1e-5 && Math.abs(rgbNchw[4] - (-1.0)) < 1e-5);
assert.ok(Math.abs(rgbNchw[1] - 1.0) < 1e-5 && Math.abs(rgbNchw[3] - 1.0) < 1e-5 && Math.abs(rgbNchw[5] - 1.0) < 1e-5);

// Verify _buildFeeds emits BigInt64Array for int64 and Int32Array for int32 conditioning tensors
const dummyModel = new sdk.HyperGANModel({
  manifest: {},
  schema: {},
  parsed: {
    inputs: [
      { name: "latent", shape: [1, 4], dtype: "float32", role: "latent" },
      { name: "label_i64", shape: [1, 2], dtype: "int64", role: "conditioning" },
      { name: "label_i32", shape: [1, 2], dtype: "int32", role: "conditioning" },
    ],
    primaryOutput: { name: "output", shape: [1, 2], dtype: "float32", layout: "flat", adapter: "none" },
    conditioner: { kind: "colorization_luma", include_preprocessor: true, shape: [1, 3, 2, 2], alpha_composite: "white" },
  },
  ort: { Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } } },
  prior: new sdk.PriorSampler({ kind: "gaussian", z_dim: 4, init_std: 1.0 }, null),
});
const feedsDefault = dummyModel._buildFeeds({});
assert.ok(feedsDefault.label_i64.data instanceof BigInt64Array);
assert.ok(feedsDefault.label_i32.data instanceof Int32Array);
const feedsArray = dummyModel._buildFeeds({ conditioning: { label_i64: [3, 7], label_i32: [1, 2] } });
assert.deepEqual(Array.from(feedsArray.label_i64.data), [3n, 7n]);
assert.deepEqual(Array.from(feedsArray.label_i32.data), [1, 2]);
const preprocRgb = dummyModel.preprocessColorizationImage({ data: new Uint8ClampedArray(16), width: 2, height: 2 });
assert.equal(preprocRgb.channels, 3);
assert.deepEqual(preprocRgb.shape, [1, 3, 2, 2]);
assert.equal(preprocRgb.data.length, 12);

console.log("NODE_SDK_TESTS_OK");
"""
    expected_json = tmp_path / "expected_centers.json"
    expected_json.write_text(json.dumps(expected_centers), encoding="utf-8")
    runner = tmp_path / "test_sdk.mjs"
    runner.write_text(node_test_script, encoding="utf-8")

    proc = subprocess.run(
        ["node", str(runner), str(web_dir / "hypergan-web.mjs"), str(dist_dir), str(expected_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node SDK unit test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NODE_SDK_TESTS_OK" in proc.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for HyperGANModel.load runtime test")
def test_node_hypergan_model_load_webgpu_io_binding_external_data_and_fallbacks(tmp_path):
    """Exercise HyperGANModel.load() in Node.js with real built artifacts (external .onnx_data + prompt_bank + train_mean)."""
    run_t2i, pb_path = _build_synthetic_text2img_moe_run(tmp_path)
    dist_dir = tmp_path / "dist_node_load"
    res = hg.build(
        run_t2i,
        output=dist_dir,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        precision="fp16",
        bake_prior="sidecar",
        prompt_bank=pb_path,
        external_data_threshold_mb=1,
    )
    assert res.verification is not None and res.verification.passed
    _verify_sha256sums_tree(dist_dir)

    node_load_script = r"""
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [sdkPath, distDir] = process.argv.slice(2);
const sdk = await import(pathToFileURL(sdkPath).href);

// Serve local artifact directory through mocked fetch().
globalThis.fetch = async (urlStr) => {
  const u = new URL(urlStr);
  const rel = u.pathname.replace(/^\/+/, "");
  const full = path.join(distDir, rel);
  if (!fs.existsSync(full)) {
    return { ok: false, status: 404, statusText: "Not Found" };
  }
  const buf = fs.readFileSync(full);
  return {
    ok: true,
    status: 200,
    async json() { return JSON.parse(buf.toString("utf-8")); },
    async text() { return buf.toString("utf-8"); },
    async arrayBuffer() { return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength); },
  };
};

// Mock onnxruntime-web capturing session options, externalData, graphCapture, and fromGpuBuffer IO binding.
const createdSessions = [];
let gpuBufferBindings = 0;

class MockTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
  async getData() { return this.data; }
  dispose() {}
  static fromGpuBuffer(buf, opts) {
    gpuBufferBindings += 1;
    return new MockTensor(opts.dataType, new Float32Array(opts.dims.reduce((a, b) => a * b, 1)), opts.dims);
  }
}

const mockOrt = {
  env: { wasm: { wasmPaths: "", numThreads: 4, proxy: true }, webgpu: { device: null } },
  Tensor: MockTensor,
  InferenceSession: {
    async create(bytes, opts) {
      createdSessions.push({ byteLength: bytes.byteLength, opts });
      return {
        async run(feeds, fetches) {
          const outTensor = fetches?.output || new MockTensor("float32", new Float32Array(3 * 8 * 8), [1, 3, 8, 8]);
          return { output: outTensor };
        },
        async release() {},
      };
    },
  },
};

const mockGpuDevice = {
  features: new Set(["shader-f16"]),
  limits: { maxBufferSize: 1 << 30, maxStorageBufferBindingSize: 1 << 28 },
  createBuffer(desc) {
    return { ...desc, destroy() {} };
  },
};

// 1. WebGPU static:1 with shader-f16 + shared GPUDevice + non-isolated window guard
globalThis.window = { crossOriginIsolated: false };
const model = await sdk.HyperGANModel.load("https://artifact.local/manifest.json", {
  gpuDevice: mockGpuDevice,
  cache: "none",
  ort: mockOrt,
});
assert.equal(model.executionProvider, "webgpu");
assert.equal(model.graphCaptureEnabled, true);
assert.equal(model.wasmNumThreads, 1);
assert.equal(mockOrt.env.wasm.numThreads, 1);
assert.equal(mockOrt.env.webgpu.device, mockGpuDevice);
assert.equal(gpuBufferBindings, 1);
assert.equal(createdSessions[0].opts.enableGraphCapture, true);
assert.ok(model.trainMean instanceof Float32Array && model.trainMean.length === 768);
assert.ok(model.promptBank && model.promptBank.count === 2);

const promptHit = await model.encodePrompt("red lotus");
assert.equal(promptHit.source, "prompt-bank");
assert.equal(promptHit.embedding.length, 768);

const sampleRes = await model.sample({ seed: 42, conditioning: { text: promptHit.embedding } });
assert.deepEqual(sampleRes.dims, [1, 3, 8, 8]);
assert.ok(sampleRes.gpuBuffer !== null);

const interpRes = await model.interpolate({ seedA: 42, seedB: 99, t: 0.5, mode: "slerp", conditioning: { text: promptHit.embedding } });
assert.equal(interpRes.mode, "slerp");
await model.dispose();

// 2. WebGPU without shader-f16 on FP16 model falls back cleanly to WASM + isolated multi-threading
globalThis.window = { crossOriginIsolated: true };
const noF16Device = { features: new Set(), limits: { maxBufferSize: 1 << 28 }, createBuffer(d) { return d; } };
const modelFallback = await sdk.HyperGANModel.load("https://artifact.local/manifest.json", {
  gpuDevice: noF16Device,
  cache: "none",
  ort: mockOrt,
  numThreads: 4,
});
assert.equal(modelFallback.executionProvider, "wasm");
assert.equal(modelFallback.wasmNumThreads, 4);
assert.ok(modelFallback.warnings.some((w) => w.includes("shader-f16")));
await modelFallback.dispose();
delete globalThis.window;

console.log("NODE_MODEL_LOAD_OK");
"""
    runner = tmp_path / "test_load.mjs"
    runner.write_text(node_load_script, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(runner), str(dist_dir / "targets" / "web" / "hypergan-web.mjs"), str(dist_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node HyperGANModel.load test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "NODE_MODEL_LOAD_OK" in proc.stdout

    # 3. Also verify real split .onnx_data externalData fetch in HyperGANModel.load()
    ext_cfg = resolve_config({
        "name": "web-ext-data",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 11},
        "prior": {"kind": "particles", "args": {"num_particles": 8, "z_dim": 8}},
        "data": {"factory": "gaussian_grid", "args": {"side": 2}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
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
    run_ext = tmp_path / "run_web_ext"
    hg.train(ext_cfg, run_ext, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    dist_ext = tmp_path / "dist_web_ext"
    res_ext = hg.build(
        run_ext,
        output=dist_ext,
        targets=("bundle", "web", "unity", "unreal", "godot"),
        precision="fp32",
        external_data_threshold_mb=1,
    )
    assert res_ext.verification is not None and res_ext.verification.passed
    assert (dist_ext / "models" / "generator.onnx_data").is_file()
    _verify_sha256sums_tree(dist_ext)
    for kit_readme in (
        dist_ext / "targets" / "web" / "README.md",
        dist_ext / "targets" / "unity" / "README.md",
        dist_ext / "targets" / "unreal" / "README.md",
        dist_ext / "targets" / "godot" / "README.md",
    ):
        assert "generator.onnx_data" in kit_readme.read_text(encoding="utf-8")

    ext_node = tmp_path / "test_ext_data.mjs"
    ext_node.write_text(
        r"""
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [sdkPath, distDir] = process.argv.slice(2);
const sdk = await import(pathToFileURL(sdkPath).href);
globalThis.fetch = async (urlStr) => {
  const rel = new URL(urlStr).pathname.replace(/^\/+/, "");
  const full = path.join(distDir, rel);
  const buf = fs.readFileSync(full);
  return {
    ok: true,
    status: 200,
    async json() { return JSON.parse(buf.toString("utf-8")); },
    async arrayBuffer() { return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength); },
  };
};
let seenExternal = null;
const mockOrt = {
  env: { wasm: {} },
  Tensor: class { constructor(t, d, dims) { this.type = t; this.data = d; this.dims = dims; } },
  InferenceSession: {
    async create(_bytes, opts) {
      seenExternal = opts.externalData;
      return { async run() { return { output: { data: new Float32Array([0, 0]), dims: [1, 2] } }; }, async release() {} };
    },
  },
};
const m = await sdk.HyperGANModel.load("https://artifact.local/manifest.json", { cache: "none", ort: mockOrt, preferWebGPU: false });
assert.ok(Array.isArray(seenExternal) && seenExternal.length === 1);
assert.equal(seenExternal[0].path, "generator.onnx_data");
assert.equal(seenExternal[0].data.byteLength, fs.statSync(path.join(distDir, "models", "generator.onnx_data")).size);
await m.dispose();
console.log("EXT_DATA_OK");
""",
        encoding="utf-8",
    )
    proc_ext = subprocess.run(
        ["node", str(ext_node), str(dist_ext / "targets" / "web" / "hypergan-web.mjs"), str(dist_ext)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ext.returncode == 0, f"Node externalData test failed:\n{proc_ext.stdout}\n{proc_ext.stderr}"
    assert "EXT_DATA_OK" in proc_ext.stdout


def test_cli_build_all_edge_targets_json_output(tmp_path):
    run_dir = _train_unconditional_gaussian_grid(tmp_path)
    dist_dir = tmp_path / "cli_dist_edge"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "hypergan",
            "build",
            str(run_dir),
            "-t",
            "bundle,web,unity,unreal,godot",
            "-o",
            str(dist_dir),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert ".staging-" not in proc.stdout
    assert set(payload["targets"]) >= {"bundle", "web", "unity", "unreal", "godot"}
    assert payload["verification"]["passed"] is True
    _verify_sha256sums_tree(dist_dir)
