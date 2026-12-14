"""Torch-free foundation tests for ``[build]`` schema, ``hypergan build`` CLI, hard-removed ``export``, and BuildResult."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

import hypergan as hg
from hypergan.build.spec import (
    ARTIFACT_FORMAT,
    CORE_TARGETS,
    LAYER_TARGETS,
    BuildResult,
    BuildTargetResult,
    TargetPlugin,
    VerificationReport,
    _TARGET_REGISTRY,
    list_targets,
    normalize_build_config,
    normalize_targets,
    prune_export_config,
    register_target,
    resolve_batch_for_targets,
    resolve_precision_for_targets,
)
from hypergan.checkpoints import export_directory_destination
from hypergan.cli import _parser
from hypergan.config import config_values, numerical_values, resolve_config, resume_compatible


def test_build_package_imports_are_strictly_torch_and_onnx_free():
    cmd = [
        sys.executable,
        "-I",
        "-c",
        "\n".join([
            "import sys",
            "import hypergan as hg",
            "import hypergan.build",
            "import hypergan.build.spec",
            "for mod in ('torch', 'onnx', 'onnxscript', 'onnxruntime', 'particlegan'):",
            "    assert mod not in sys.modules, f'{mod} was imported eagerly'",
        ]),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0, res.stderr


def test_export_hard_removed_from_api_and_cli():
    # Python API: zero export / export_generator symbols or aliases
    assert "export" not in hg.__all__
    assert "export_generator" not in hg.__all__
    assert "export" not in hg.api.ALIASES
    assert "export_generator" not in hg.api.ALIASES
    assert not hasattr(hg, "export")
    assert not hasattr(hg, "export_generator")
    assert "build" in hg.__all__
    assert {"BuildResult", "BuildTargetResult", "VerificationReport"} <= set(hg.__all__)

    # CLI parser: `build` parses cleanly; `export` is rejected with no hidden alias
    parser = _parser()
    ns = parser.parse_args([
        "build",
        "my-run",
        "-t", "bundle,onnx",
        "-t", "pt",
        "--precision", "fp16",
        "--no-keep-sensitive-fp32",
        "--opset", "20",
        "--batch", "static:1",
        "--bake-prior", "inline",
        "--output-adapter", "rgba_u8",
        "--layout", "nhwc",
        "--conditioner", "remote-endpoint",
        "--remote-endpoint", "https://example.invalid/encode",
        "--include-preprocessor",
        "--verify", "smoke",
        "--max-size-mb", "64",
        "--max-latency-ms", "25",
        "--min-psnr", "36",
        "--min-ssim", "0.985",
        "--max-abs-err", "0.01",
        "--max-luma-err", "0.0001",
        "--no-unroll-loops",
        "--moe-lowering", "dense",
        "--window-2d-mode", "unfold",
        "--external-data-threshold-mb", "256",
        "--ort-web-dir", "vendor/ort",
        "--force",
        "--json",
    ])
    assert ns.command == "build"
    assert ns.targets == ["bundle,onnx", "pt"]
    assert ns.keep_sensitive_fp32 is False
    assert ns.unroll_loops is False
    assert ns.window_2d_mode == "unfold"
    assert ns.ort_web_dir == Path("vendor/ort")
    assert ns.force is True
    assert ns.json is True

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["export", "my-run"])
    assert exc.value.code != 0


def test_build_toml_section_is_observation_only_and_fingerprint_invariant():
    base_model = hg.packaged("gaussian-grid")
    fp_base = hg.fingerprint(base_model)
    resolved_base = resolve_config(hg.lower(base_model))

    with_build = hg.override(base_model, {
        "build": {
            "default_targets": ["bundle", "onnx"],
            "precision": "fp16",
            "keep_sensitive_fp32": True,
            "opset": 20,
            "batch": "dynamic",
            "bake_prior": "sidecar",
            "output_adapter": "none",
            "layout": "nchw",
            "conditioner": "manifest",
            "include_preprocessor": False,
            "external_data_threshold_mb": 256,
            "hndl": {
                "unroll_loops": True,
                "moe_lowering": "dense",
                "window_2d_mode": "unfold",
                "strip_autocast_checks": True,
            },
            "verify": {
                "mode": "full",
                "min_psnr": 38.0,
                "min_ssim": 0.99,
                "max_luma_err": 1e-4,
                "max_size_mb": 128.0,
            },
        }
    })
    fp_with_build = hg.fingerprint(with_build)
    assert fp_with_build == fp_base

    lowered = hg.lower(with_build)
    # "unfold" alias canonicalizes to "local"
    assert lowered["build"]["hndl"]["window_2d_mode"] == "local"
    resolved_with_build = resolve_config(lowered)
    assert "build" in config_values(resolved_with_build)
    assert "build" not in numerical_values(resolved_with_build)
    assert numerical_values(resolved_with_build) == numerical_values(resolved_base)
    assert bool(resume_compatible(resolved_with_build, resolved_base)) is True

    # Schema exposes [build] section cleanly
    build_schema = hg.schema("build")
    assert "fields" in build_schema
    assert "precision" in build_schema["fields"]
    assert "opset" in build_schema["fields"]
    assert "hndl" in build_schema["fields"]
    assert "verify" in build_schema["fields"]


def test_build_config_validation_rejects_bad_values():
    with pytest.raises(ValueError, match="Unknown field"):
        normalize_build_config({"nonexistent": 1})
    with pytest.raises(ValueError, match="opset"):
        normalize_build_config({"opset": 11})
    with pytest.raises(ValueError, match="window_2d_mode"):
        normalize_build_config({"hndl": {"window_2d_mode": "invalid"}})
    with pytest.raises(ValueError, match="min_ssim"):
        normalize_build_config({"verify": {"min_ssim": 1.5}})


def test_target_registry_normalization_and_extensibility():
    assert set(CORE_TARGETS) <= set(list_targets())
    assert set(LAYER_TARGETS) <= set(list_targets())
    assert normalize_targets(None) == ("bundle",)
    assert normalize_targets("bundle,onnx,pt,onnx") == ("bundle", "onnx", "pt")
    assert normalize_targets(["bundle,pt2", "safetensors"]) == ("bundle", "pt2", "safetensors")
    assert normalize_targets("bundle,web,unity,unreal,godot") == ("bundle", "web", "unity", "unreal", "godot")
    assert resolve_precision_for_targets("auto", ("bundle",)) == "fp16"
    assert resolve_precision_for_targets("auto", ("pt", "safetensors")) == "fp32"
    assert resolve_batch_for_targets("auto", ("onnx",)) == "dynamic"
    for edge_target in ("web", "unity", "unreal", "godot"):
        assert resolve_batch_for_targets("auto", (edge_target,)) == "static:1"
        assert resolve_batch_for_targets("auto", ("bundle", edge_target)) == "static:1"
        assert resolve_precision_for_targets("auto", (edge_target,)) == "fp16"

    for p2 in ("ios", "coreml", "android", "litert", "executorch", "pt2-aot"):
        with pytest.raises(ValueError, match="Phase 1"):
            normalize_targets(p2)

    # Pluggable target registration for PR B (web/unity/unreal/godot)
    plugin = TargetPlugin(
        name="test-edge-kit",
        description="Test custom layer plugin",
        kind="layer",
        default_precision="fp16",
        default_batch="static:1",
        requires_onnx=True,
    )
    try:
        register_target(plugin)
        assert "test-edge-kit" in list_targets()
        assert resolve_batch_for_targets("auto", ("bundle", "test-edge-kit")) == "static:1"
        assert resolve_precision_for_targets("auto", ("test-edge-kit",)) == "fp16"
    finally:
        _TARGET_REGISTRY.pop("test-edge-kit", None)


def test_build_result_dataclasses_mapping_and_fspath(tmp_path):
    tr = BuildTargetResult(
        target="onnx",
        path=tmp_path / "models" / "generator.onnx",
        files=["models/generator.onnx"],
        size_bytes=1024,
        sha256="a" * 64,
    )
    vr = VerificationReport(
        mode="full",
        passed=True,
        psnr_db=42.5,
        ssim=0.995,
        max_abs_err=1e-3,
        total_size_bytes=1024,
    )
    br = BuildResult(
        output_dir=tmp_path,
        primary_artifact=tmp_path / "models" / "generator.onnx",
        manifest_path=tmp_path / "manifest.json",
        sha256sums_path=tmp_path / "SHA256SUMS",
        targets={"onnx": tr},
        step=50,
        run_id="run-123",
        precision="fp16",
        opset=20,
        verification=vr,
        files={"models/generator.onnx": {"sha256": "a" * 64, "bytes": 1024, "content_type": "application/octet-stream"}},
    )
    assert isinstance(br, dict)
    assert isinstance(tr, dict)
    assert isinstance(vr, dict)
    assert os.fspath(br) == str(tmp_path / "models" / "generator.onnx")
    assert Path(br) == tmp_path / "models" / "generator.onnx"
    assert br["step"] == 50 and br.step == 50
    assert br["targets"]["onnx"]["size_bytes"] == 1024
    assert br.verification.psnr_db == 42.5
    d = br.to_dict()
    assert d["primary_artifact"] == str(tmp_path / "models" / "generator.onnx")
    assert d["verification"]["passed"] is True
    assert ARTIFACT_FORMAT == "hypergan-artifact/1"


def test_prune_export_config_strips_training_and_redacts_paths():
    raw_cfg = {
        "schema_version": 1,
        "format": "hypergan-model/1",
        "name": "flowers-text2img",
        "data": {
            "factory": "hypergan.text2img:TextImagePairData",
            "args": {"root": "/nvme/data/text-to-image/xs", "center_text": True},
        },
        "prior": {"kind": "particles", "args": {"z_dim": 128, "num_particles": 1024}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": 'linear(128)\n# weights at "/nvme/secret/weights.pt"',
                    "parameters": {"weights_path": "/home/alice/.cache/dinov3.pth"},
                },
                "inputs": {"z": "latent"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {"source": "linear(1)"},
                "inputs": {"x": "candidate"},
            },
            "prompt_red": {
                "factory": "hypergan.text2img:FixedPromptConditioner",
                "args": {"root": "/nvme/data/text-to-image/xs"},
                "inputs": {"latent": "latent"},
            },
            "gen_red": {"reuse": "generator", "inputs": {"z": "latent", "text": "components.prompt_red"}},
        },
        "sampling": {
            "count": 16,
            "seed": 42,
            "generated": "components.generator",
            "views": {"red": "components.gen_red"},
            "comparison": [{"label": "X", "binding": "batch.real"}, {"label": "G", "binding": "components.gen_red"}],
        },
        "objectives": [{"factory": "mse", "inputs": {"input": "generated", "target": "batch.real"}}],
        "adversarial": {"weight": 1.0},
        "optimizer": {"lr": 1e-4},
        "training": {"steps": 50000, "device": "cuda:0"},
        "metrics": {"custom": {"fid": {"mode": "snapshot", "evaluation": {"data": {"args": {"root": "/nvme/val"}}}}}},
        "checkpoints": {"keep_last": 3},
        "run": {"devices": "0,1"},
        "name_map": {"generator": "generator", "discriminator": "discriminator", "prompt_red": "prompt_red"},
    }
    pruned = prune_export_config(raw_cfg)
    assert set(pruned["components"]) == {"generator"}
    assert "discriminator" not in pruned["components"]
    assert "prompt_red" not in pruned["components"]
    assert "gen_red" not in pruned["components"]
    for forbidden in ("data", "objectives", "adversarial", "optimizer", "training", "metrics", "checkpoints", "run"):
        assert forbidden not in pruned
    assert "comparison" not in pruned["sampling"]
    assert "views" not in pruned["sampling"]
    assert pruned["sampling"]["generated"] == "components.generator"
    assert set(pruned["name_map"]) == {"generator"}
    serialized = str(pruned)
    assert "/nvme/" not in serialized
    assert "/home/alice/" not in serialized


def test_export_directory_destination_protections(tmp_path):
    ckpt_dir = tmp_path / "run" / "checkpoints" / "step-00000001"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "state.pt").write_bytes(b"ckpt")

    # Reject checkpoint dirs and paths inside them
    with pytest.raises(ValueError, match="training checkpoint"):
        export_directory_destination(ckpt_dir, checkpoint=ckpt_dir)
    with pytest.raises(ValueError, match="training checkpoint"):
        export_directory_destination(ckpt_dir / "sub", checkpoint=ckpt_dir)
    with pytest.raises(ValueError, match="training checkpoint"):
        export_directory_destination(tmp_path / "run" / "checkpoints")

    # Reject training run dir containing checkpoints/
    with pytest.raises(ValueError, match="training run"):
        export_directory_destination(tmp_path / "run", force=True)

    # Reject symlink destinations
    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    sym = tmp_path / "sym_out"
    sym.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        export_directory_destination(sym)

    # Reject non-empty directory unless force=True
    nonempty = tmp_path / "existing"
    nonempty.mkdir()
    (nonempty / "hello.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(FileExistsError, match="force"):
        export_directory_destination(nonempty, force=False)
    assert export_directory_destination(nonempty, force=True) == nonempty

    # Reject hardlinked files inside target dir
    linked_dir = tmp_path / "linked_dir"
    linked_dir.mkdir()
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"important")
    os.link(victim, linked_dir / "victim.bin")
    with pytest.raises(ValueError, match="hardlinked"):
        export_directory_destination(linked_dir, force=True)


def test_prune_export_config_follows_transitive_reuse_chains():
    from hypergan.build.spec import prune_export_config

    cfg = {
        "name": "reuse-chain",
        "components": {
            "base": {"factory": "linear", "args": {"in_features": 4, "out_features": 4}, "inputs": {"x": "latent"}},
            "mid": {"reuse": "base", "inputs": {"x": "latent"}},
            "generator": {"reuse": "mid", "inputs": {"x": "latent"}},
            "discriminator": {"factory": "linear", "args": {"in_features": 4, "out_features": 1}, "inputs": {"x": "candidate"}},
        },
        "sampling": {"generated": "components.generator"},
    }
    pruned = prune_export_config(cfg)
    assert set(pruned["components"]) == {"base", "mid", "generator"}
    assert "discriminator" not in pruned["components"]


def test_web_csp_origin_validation_blocks_injection():
    from hypergan.build.targets.web import _build_csp

    ok = _build_csp("https://encoder.example.com:8443/v1/siglip2")
    assert "connect-src 'self' https://encoder.example.com:8443;" in ok
    assert "connect-src 'self';" in _build_csp(None)

    for malicious in (
        "https://evil.com;script-src 'unsafe-inline'/api",
        'https://evil.com"inject/api',
        "https://evil.com\r\nX-Injected: 1",
        "https://user:pass@evil.com/api",
        "javascript:alert(1)",
    ):
        with pytest.raises(ValueError):
            _build_csp(malicious)
