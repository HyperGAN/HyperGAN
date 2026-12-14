"""Privacy, redaction, evaluation-component stripping, and atomic SHA-256 integrity tests for ``hypergan build``."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

import hypergan as hg
from hypergan.artifacts import bundle_state, sample
from hypergan.checkpoints import extract_ema_bundle, file_sha256
from hypergan.config import resolve_config
from hypergan.training import ReferenceTrainer


class _EvalOnlyScale(torch.nn.Module):
    def forward(self, x):
        return x * 0.5


class _DummySnapshotMetric:
    def describe(self):
        return {"kind": "scalar", "direction": "minimize"}

    def evaluate(self, *, batches=None, context=None, **_kwargs):
        return 0.0


class _PathBackedLookup(torch.nn.Module):
    """Custom auxiliary component that reads a required local file from an absolute cache_dir."""

    def __init__(self, cache_dir: str, filename: str = "table.pt"):
        super().__init__()
        self.cache_dir = cache_dir
        self.filename = filename
        table_path = Path(cache_dir) / filename
        if not table_path.is_file():
            raise FileNotFoundError(f"Missing required cache table at {table_path}")
        self.register_buffer("table", torch.load(table_path, map_location="cpu", weights_only=True))

    def forward(self, x):
        return self.table.to(device=x.device, dtype=x.dtype).expand(x.shape[0], -1)


class _CondVectorGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(6, 2)

    def forward(self, z, ctx):
        return self.fc(torch.cat([z, ctx], dim=-1))


class _CondVectorCritic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.fc(x)


def _train_run_with_eval_and_preview_components(tmp_path: Path) -> Path:
    secret_dir = tmp_path / "secret_host_dir" / "my_private_dataset"
    secret_dir.mkdir(parents=True)
    cfg = resolve_config({
        "name": "privacy-test-model",
        "training": {"steps": 1, "batch_size": 4, "device": "cpu", "seed": 7},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
        "data": {"factory": "paired_linear", "args": {"dimensions": 2}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        f"h = concat(z, condition)\n"
                        f"h = linear(h, 8)\n"
                        f"h = leaky_relu(h, 0.2)\n"
                        f"out = linear(h, 2)\n"
                        f'# comment path "{secret_dir.as_posix()}"'
                    ),
                    "input_shape": {"z": ["B", 4], "condition": ["B", 2]},
                    "output_shape": ["B", 2],
                },
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
            "discriminator": {
                "factory": "hndl",
                "args": {
                    "source": "linear(8)\nleaky_relu(0.2)\nlinear(1)",
                    "input_shape": ["B", 2],
                    "output_shape": ["B", 1],
                },
                "inputs": {"x": "candidate"},
            },
            "eval_helper": {
                "factory": f"{__name__}:_EvalOnlyScale",
                "inputs": {"x": "batch.real"},
                "trainable": False,
            },
            "preview_alias": {
                "reuse": "generator",
                "inputs": {"z": "latent", "condition": "batch.condition"},
            },
        },
        "objectives": [
            {"factory": "mse", "inputs": {"input": "generated", "target": "components.eval_helper"}},
        ],
        "sampling": {
            "count": 4,
            "seed": 42,
            "generated": "components.generator",
            "views": {"alt": "components.preview_alias"},
            "comparison": [
                {"label": "Real", "binding": "batch.real"},
                {"label": "Gen", "binding": "components.preview_alias"},
            ],
        },
        "metrics": {
            "custom": {
                "snap_eval": {
                    "factory": f"{__name__}:_DummySnapshotMetric",
                    "args": {},
                    "mode": "snapshot",
                    "trigger": "manual",
                    "inputs": {"generated": "evaluation.generated", "reference": "evaluation.reference"},
                    "evaluation": {
                        "device": "cpu",
                        "sample_count": 4,
                        "batch_size": 4,
                        "seed": 11,
                        "generated": "components.eval_helper",
                        "data": {"factory": "paired_linear", "args": {"dimensions": 2}},
                    },
                }
            }
        },
    })
    run_dir = tmp_path / "run"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    return run_dir


def test_default_bundle_and_extract_strip_eval_components_and_redact_non_tensors(tmp_path):
    cfg = resolve_config({
        "training": {"device": "cpu", "steps": 1, "batch_size": 4},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
        "components": {
            "generator": {
                "factory": "linear",
                "args": {"in_features": 4, "out_features": 2},
                "inputs": {"x": "latent", "tag": "batch.tag"},
            },
            "discriminator": {
                "factory": "linear",
                "args": {"in_features": 2, "out_features": 1},
                "inputs": {"x": "candidate"},
            },
            "eval_only": {
                "factory": "identity",
                "inputs": {"input": "batch.real"},
                "trainable": False,
            },
        },
        "objectives": [
            {"factory": "mse", "inputs": {"input": "generated", "target": "components.eval_only"}},
        ],
        "metrics": {
            "custom": {
                "snap": {
                    "factory": f"{__name__}:_DummySnapshotMetric",
                    "args": {},
                    "mode": "snapshot",
                    "trigger": "manual",
                    "inputs": {"generated": "evaluation.generated", "reference": "evaluation.reference"},
                    "evaluation": {
                        "device": "cpu",
                        "sample_count": 4,
                        "batch_size": 4,
                        "seed": 1,
                        "generated": "components.eval_only",
                        "data": {"factory": "gaussian_grid", "args": {"side": 2}},
                    },
                }
            }
        },
    })
    trainer = ReferenceTrainer(cfg)
    batch = {"real": torch.zeros(2, 2), "tag": "patient-secret-xyz"}

    # Default bundle_state omits eval_only and prunes config
    default_b = bundle_state(trainer, batch)
    assert set(default_b["components"]) == {"generator"}
    assert "eval_only" not in default_b["components"]
    assert "discriminator" not in default_b["config"]["components"]
    assert "data" not in default_b["config"]
    assert default_b["example_inputs"]["tag"] == {"type": "str", "redacted": True}

    # Opt-in include_evaluation_components=True keeps eval_only (internal snapshot path)
    eval_b = bundle_state(trainer, batch, include_evaluation_components=True)
    assert {"generator", "eval_only"} <= set(eval_b["components"])

    # Verify extract_ema_bundle has identical redaction parity on non-tensor last_batch values
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    gen_sd = {f"models.generator.{k}": v for k, v in trainer.ema_graph.models["generator"].state_dict().items()}
    eval_sd = {f"models.eval_only.{k}": v for k, v in trainer.ema_graph.models["eval_only"].state_dict().items()}
    state_pt = ckpt / "state.pt"
    torch.save(
        {
            "step": 1,
            "ema_graph": {**gen_sd, **eval_sd},
            "ema_prior": trainer.ema_prior.state_dict(),
            "buffers": {"ema_graph": {}, "ema_prior": {}},
            "last_batch": {"real": torch.zeros(2, 2), "tag": "patient-secret-xyz"},
        },
        state_pt,
    )
    (ckpt / "manifest.json").write_text(
        json.dumps({"step": 1, "config": cfg, "state_sha256": file_sha256(state_pt)}),
        encoding="utf-8",
    )

    extracted = extract_ema_bundle(ckpt)
    assert set(extracted["components"]) == {"generator"}
    assert extracted["example_inputs"]["tag"] == {"type": "str", "redacted": True}
    assert "discriminator" not in extracted["config"]["components"]
    assert "metrics" not in extracted["config"]

    extracted_eval = extract_ema_bundle(ckpt, include_evaluation_components=True)
    assert {"generator", "eval_only"} <= set(extracted_eval["components"])


def test_pruned_config_and_atomic_sha256_sidecars_across_all_formats(tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")

    run_dir = _train_run_with_eval_and_preview_components(tmp_path)
    secret_marker = "secret_host_dir"

    # 1. Standalone .pt
    pt_out = tmp_path / "out" / "gen.pt"
    res_pt = hg.build(run_dir, output=pt_out, targets=("pt",))
    assert pt_out.is_file()
    assert (pt_out.parent / "gen.sha256").read_text(encoding="utf-8").strip() == file_sha256(pt_out)
    pt_state = torch.load(pt_out, map_location="cpu", weights_only=True)
    assert set(pt_state["components"]) == {"generator"}
    assert "eval_helper" not in pt_state["components"]
    assert "preview_alias" not in pt_state["components"]
    assert "discriminator" not in pt_state["config"]["components"]
    assert "comparison" not in pt_state["config"].get("sampling", {})
    assert "views" not in pt_state["config"].get("sampling", {})
    assert "metrics" not in pt_state["config"]
    assert "data" not in pt_state["config"]
    assert secret_marker not in json.dumps(pt_state["config"])
    assert secret_marker not in json.dumps(pt_state["components"])
    # Reload via load_bundle, load_inference, and sample cleanly on pruned config!
    loaded = hg.load_bundle(res_pt, device="cpu")
    assert loaded.sample(count=2, seed=1, conditioning={"condition": torch.zeros(2, 2)}).shape == (2, 2)
    inf_state, _, _, _, _ = hg.load_inference(pt_out)
    assert inf_state["step"] == 1
    sampled = sample(pt_out, count=2, seed=1, output=tmp_path / "s.json", inputs={"condition": torch.zeros(2, 2)})
    assert sampled.is_file()

    # 2. SafeTensors
    import safetensors
    st_out = tmp_path / "out" / "gen.safetensors"
    hg.build(run_dir, output=st_out, targets=("safetensors",))
    assert (st_out.parent / "gen.safetensors.sha256").read_text(encoding="utf-8").strip() == file_sha256(st_out)
    with safetensors.safe_open(str(st_out), framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert secret_marker not in meta["config"]
        st_cfg = json.loads(meta["config"])
        assert set(st_cfg["components"]) == {"generator"}
        assert "comparison" not in st_cfg.get("sampling", {})

    # 3. PT2
    pt2_out = tmp_path / "out" / "gen.pt2"
    hg.build(run_dir, output=pt2_out, targets=("pt2",))
    assert pt2_out.is_file()
    assert (pt2_out.parent / "gen.pt2.sha256").read_text(encoding="utf-8").strip() == file_sha256(pt2_out)

    # 4. ONNX
    onnx_out = tmp_path / "out" / "gen.onnx"
    hg.build(run_dir, output=onnx_out, targets=("onnx",), precision="fp32")
    assert onnx_out.is_file()
    assert (onnx_out.parent / "gen.onnx.sha256").read_text(encoding="utf-8").strip() == file_sha256(onnx_out)
    onnx_bytes = onnx_out.read_bytes()
    assert b"pkg.torch.onnx.stack_trace" not in onnx_bytes
    assert secret_marker.encode("utf-8") not in onnx_bytes
    assert str(Path(__file__).resolve().parent).encode("utf-8") not in onnx_bytes

    # 5. Canonical hypergan-artifact/1 bundle
    bundle_dir = tmp_path / "dist" / "privacy-bundle"
    res_bundle = hg.build(run_dir, output=bundle_dir, targets=("bundle",), precision="fp32")
    assert res_bundle.manifest_path == bundle_dir / "manifest.json"
    assert res_bundle.sha256sums_path == bundle_dir / "SHA256SUMS"
    manifest = json.loads(res_bundle.manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "hypergan-artifact/1"
    assert secret_marker not in json.dumps(manifest)
    assert set(manifest["config"]["components"]) == {"generator"}
    assert "comparison" not in manifest["config"].get("sampling", {})
    assert "metrics" not in manifest["config"]

    # Every SHA256SUMS entry matches actual file bytes on disk
    lines = [line for line in res_bundle.sha256sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((bundle_dir / rel).read_bytes()).hexdigest() == digest

    # Refuses overwriting non-empty dir without force=True, succeeds with force=True
    with pytest.raises(FileExistsError):
        hg.build(run_dir, output=bundle_dir, targets=("bundle",), precision="fp32", force=False)
    hg.build(run_dir, output=bundle_dir, targets=("bundle",), precision="fp32", force=True)

    # Refuses symlink output path for single-file and directory targets
    sym_pt = tmp_path / "sym_gen.pt"
    sym_pt.symlink_to(pt_out)
    with pytest.raises(ValueError, match="symlink"):
        hg.build(run_dir, output=sym_pt, targets=("pt",))

    sym_dir = tmp_path / "sym_bundle"
    sym_dir.symlink_to(bundle_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        hg.build(run_dir, output=sym_dir, targets=("bundle",), force=True)

    # Refuses overwriting hardlinked file
    hard_pt = tmp_path / "hard_gen.pt"
    os.link(pt_out, hard_pt)
    with pytest.raises(ValueError, match="training checkpoint"):
        hg.build(run_dir, output=hard_pt, targets=("pt",))


def test_4d_image_bundle_privacy_relative_smoke_grid_and_consistent_total_size(tmp_path):
    """4D image builds emit relative smoke_grid_path, consistent total_size_bytes, and zero host paths."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from PIL import Image

    secret_dir = tmp_path / "secret_img_host" / "dataset"
    secret_dir.mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (8, 8), (30 + i * 50, 90, 200 - i * 40)).save(secret_dir / f"im_{i}.png")

    cfg = resolve_config({
        "name": "img-privacy-4d",
        "training": {"steps": 1, "batch_size": 2, "device": "cpu", "seed": 9},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 8}},
        "data": {"factory": "image_folder", "args": {"root": str(secret_dir), "height": 8, "width": 8}},
        "components": {
            "generator": {
                "factory": "hndl",
                "args": {
                    "source": (
                        f"h = linear(x, 192, name='g_rgb')\n"
                        f"h = reshape(h, 3, 8, 8)\n"
                        f"out = tanh(h)\n"
                        f'# trained on "{secret_dir.as_posix()}"'
                    ),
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
    run_dir = tmp_path / "run_4d_priv"
    hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)

    bundle_dir = tmp_path / "dist_4d_priv"
    res = hg.build(run_dir, output=bundle_dir, targets=("bundle", "pt"), precision="fp32")
    assert res.verification is not None and res.verification.passed

    report_path = bundle_dir / "verification" / "report.json"
    manifest_path = bundle_dir / "manifest.json"
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Relative POSIX smoke_grid_path everywhere (zero absolute host or .staging- paths)
    assert (bundle_dir / "verification" / "smoke_grid.png").is_file()
    assert report_data["smoke_grid_path"] == "verification/smoke_grid.png"
    assert manifest_data["verification"]["smoke_grid_path"] == "verification/smoke_grid.png"
    assert res.verification.smoke_grid_path == Path("verification/smoke_grid.png")

    # total_size_bytes matches identically across report.json, manifest.json, and BuildResult
    assert report_data["total_size_bytes"] > 0
    assert report_data["total_size_bytes"] == manifest_data["verification"]["total_size_bytes"]
    assert report_data["total_size_bytes"] == res.verification.total_size_bytes

    # Zero host/tmp/staging paths anywhere across all text/JSON artifacts and model.pt
    forbidden = (str(tmp_path), "secret_img_host", ".staging-")
    for rel in (
        "manifest.json",
        "schema.json",
        "README.md",
        "verification/report.json",
        "conditioner/spec.json",
    ):
        text = (bundle_dir / rel).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Leaked {token!r} in {rel}"

    pt_state = torch.load(bundle_dir / "models" / "model.pt", map_location="cpu", weights_only=True)
    assert "secret_img_host" not in json.dumps(pt_state["config"])
    assert "secret_img_host" not in json.dumps(pt_state["components"])

    # SHA256SUMS matches finalized verification/report.json and every other file
    for line in (bundle_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((bundle_dir / rel).read_bytes()).hexdigest() == digest


def test_custom_component_path_args_survive_bundle_save_sample_and_extract(tmp_path):
    """Custom Python components taking absolute filesystem path args (e.g. cache_dir/root)
    must remain runnable across train->save_bundle->sample, extract_ema_bundle, and hg.build(pt),
    while bundle['config'] remains redacted and public hg.extract_ema_bundle forwards kwargs."""
    cache_dir = tmp_path / "private_cache_root" / "cache"
    cache_dir.mkdir(parents=True)
    torch.save(torch.tensor([[0.25, -0.5]], dtype=torch.float32), cache_dir / "table.pt")

    cfg = resolve_config({
        "name": "path-backed-aux-model",
        "training": {"steps": 1, "batch_size": 4, "device": "cpu", "seed": 5},
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
        "data": {"factory": "paired_linear", "args": {"dimensions": 2}},
        "components": {
            "lookup": {
                "factory": f"{__name__}:_PathBackedLookup",
                "args": {"cache_dir": str(cache_dir), "filename": "table.pt"},
                "inputs": {"x": "batch.condition"},
                "trainable": False,
            },
            "generator": {
                "factory": f"{__name__}:_CondVectorGenerator",
                "inputs": {"z": "latent", "ctx": "components.lookup"},
            },
            "discriminator": {
                "factory": f"{__name__}:_CondVectorCritic",
                "inputs": {"x": "candidate"},
            },
        },
        "sampling": {"count": 4, "seed": 7},
        "checkpoints": {"export_bundle": "on_checkpoint"},
    })
    run_dir = tmp_path / "run_path_backed"
    # Post-training save_bundle -> sample(bundle_dir) must succeed without FileNotFoundError!
    run = hg.train(cfg, run_dir, steps=1, devices="cpu", checkpoint_every=1, previews=0)
    assert run.path == run_dir

    # Published model.pt keeps runnable args in components while redacting display config
    bundle_rel = run.manifest.get("bundle_path") or "model.pt"
    model_pt = run_dir / bundle_rel
    assert model_pt.is_file()
    saved = torch.load(model_pt, map_location="cpu", weights_only=True)
    assert saved["components"]["lookup"]["args"]["cache_dir"] == str(cache_dir)
    assert "private_cache_root" not in json.dumps(saved["config"])

    # Direct sample() and hg.load_bundle() from run_dir both execute cleanly
    out_json = sample(run_dir, count=2, seed=3, output=tmp_path / "sampled.json", inputs={"condition": torch.zeros(2, 2)})
    assert out_json.is_file()
    loaded = hg.load_bundle(run_dir, device="cpu")
    assert loaded.sample(count=2, seed=3, conditioning={"condition": torch.zeros(2, 2)}).shape == (2, 2)

    # Public hg.extract_ema_bundle forwards include_evaluation_components cleanly
    ckpt_dir = hg.resolve_checkpoint(run_dir, "latest")
    extracted_default = hg.extract_ema_bundle(ckpt_dir)
    assert "discriminator" not in extracted_default["config"]["components"]
    assert extracted_default["components"]["lookup"]["args"]["cache_dir"] == str(cache_dir)

    extracted_eval = hg.extract_ema_bundle(ckpt_dir, include_evaluation_components=True)
    assert "discriminator" in extracted_eval["config"]["components"]
    assert extracted_eval["components"]["lookup"]["args"]["cache_dir"] == str(cache_dir)

    # hg.build(..., targets=("pt",)) also keeps custom component runnable while redacting config
    pt_out = tmp_path / "dist" / "path_backed.pt"
    built = hg.build(run_dir, output=pt_out, targets=("pt",))
    pt_state = torch.load(pt_out, map_location="cpu", weights_only=True)
    assert pt_state["components"]["lookup"]["args"]["cache_dir"] == str(cache_dir)
    assert "private_cache_root" not in json.dumps(pt_state["config"])
    built_loaded = hg.load_bundle(built, device="cpu")
    assert built_loaded.sample(count=2, seed=3, conditioning={"condition": torch.zeros(2, 2)}).shape == (2, 2)


def test_sanitize_export_components_redacts_hndl_source_and_preserves_custom_args():
    from hypergan.build.spec import sanitize_export_components

    raw = {
        "generator": {
            "factory": "hndl",
            "file": "/home/secret_user/project/gen.hndl",
            "args": {
                "source": 'out = linear(x, 2)\n# trained on "/home/secret_user/private_data/train"',
                "input_shape": ["B", 4],
                "output_shape": ["B", 2],
            },
            "inputs": {"x": "latent"},
        },
        "lookup": {
            "factory": f"{__name__}:_PathBackedLookup",
            "description": "Loaded from /home/secret_user/notes",
            "args": {"cache_dir": "/nvme/data/unjev/sm/cache", "filename": "table.pt"},
            "inputs": {"x": "batch.condition"},
        },
    }
    clean = sanitize_export_components(raw)
    assert "secret_user" not in json.dumps(clean["generator"])
    assert "private_data" not in clean["generator"]["args"]["source"]
    assert clean["generator"]["file"] == "…/gen.hndl"
    # Custom Python component keeps its executable args verbatim while redacting non-runtime metadata
    assert clean["lookup"]["args"]["cache_dir"] == "/nvme/data/unjev/sm/cache"
    assert clean["lookup"]["args"]["filename"] == "table.pt"
    assert "secret_user" not in clean["lookup"]["description"]
    # Input mapping is not mutated in place
    assert "secret_user" in raw["generator"]["args"]["source"]
