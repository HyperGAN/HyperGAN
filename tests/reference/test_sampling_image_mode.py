"""First-class image preview mode for non-image batch['real'] domains (RL/text)."""
import asyncio
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn

from hypergan.config import DEFAULT, load_config, resolve_config
from hypergan.preview_snapshot import capture_snapshot, renderer_command
from hypergan.previews import (
    MAX_IMAGE_ELEMENTS,
    preview_budget,
    publish_preview_payload,
    render_preview,
)
from hypergan.run_state import atomic_json
from hypergan.snapshot_renderer import _read_output
from hypergan.training import ReferenceTrainer, train
from hypergan.web_service import ObservationService


def _pil_strip(batch_size: int, height: int, width: int, color: tuple[int, int, int]) -> torch.Tensor:
    """Render deterministic RGB PIL strips into floating NCHW [-1, 1] tensors."""
    frames = []
    for idx in range(batch_size):
        img = Image.new("RGB", (width, height), color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([2, 2, min(width - 3, 20 + idx), min(height - 3, 20)], fill=(255, 255, 255))
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(frames, dim=0)


class VectorGenerator(nn.Module):
    def __init__(self, z_dim=4, out_dim=16):
        super().__init__()
        self.net = nn.Linear(z_dim, out_dim)

    def forward(self, x):
        return self.net(x)


class VectorDiscriminator(nn.Module):
    def __init__(self, in_dim=16):
        super().__init__()
        self.net = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.net(x)


class VectorData:
    resume_stateless = True

    def __init__(self, dim=16):
        self.dim = dim

    def __call__(self, count, generator=None):
        return {"real": torch.randn(count, self.dim, generator=generator)}


class PILStripRenderer(nn.Module):
    """Non-trainable preview renderer turning any non-image batch field into PIL RGB strips."""

    named_inputs = True

    def __init__(self, height=260, width=260, rgb=(220, 40, 40)):
        super().__init__()
        self.height = height
        self.width = width
        self.rgb = tuple(rgb)

    def forward(self, source):
        if isinstance(source, torch.Tensor):
            batch_size = len(source)
        elif isinstance(source, dict):
            batch_size = len(next(iter(source.values())))
        else:
            batch_size = len(source)
        return _pil_strip(batch_size, self.height, self.width, self.rgb)


class SmallImageGenerator(nn.Module):
    def __init__(self, size=8):
        super().__init__()
        self.size = size
        self.net = nn.Linear(4, 3 * size * size)

    def forward(self, x):
        return torch.tanh(self.net(x)).view(len(x), 3, self.size, self.size)


class SmallImageDiscriminator(nn.Module):
    def __init__(self, size=8):
        super().__init__()
        self.net = nn.Linear(3 * size * size, 1)

    def forward(self, x):
        return self.net(x.flatten(1))


def _non_image_recipe(*, sampling_extra=None, metrics_preset="none", strip_size=260, include_real_renderer=True):
    cfg = copy.deepcopy(DEFAULT)
    cfg["data"] = {"factory": f"{__name__}:VectorData", "args": {"dim": 16}}
    cfg["components"]["generator"] = {
        "factory": f"{__name__}:VectorGenerator",
        "args": {"z_dim": 4, "out_dim": 16},
        "inputs": {"x": "latent"},
        "trainable": True,
    }
    cfg["components"]["discriminator"] = {
        "factory": f"{__name__}:VectorDiscriminator",
        "args": {"in_dim": 16},
        "inputs": {"x": "candidate"},
        "trainable": True,
    }
    cfg["components"]["render_gen"] = {
        "factory": f"{__name__}:PILStripRenderer",
        "args": {"height": strip_size, "width": strip_size, "rgb": [40, 200, 60]},
        "inputs": {"source": "generated"},
        "trainable": False,
    }
    if include_real_renderer:
        cfg["components"]["render_real"] = {
            "factory": f"{__name__}:PILStripRenderer",
            "args": {"height": strip_size, "width": strip_size, "rgb": [220, 40, 40]},
            "inputs": {"source": "batch.real"},
            "trainable": False,
        }
    cfg["prior"]["args"].update(num_particles=16, z_dim=4)
    cfg["training"].update(steps=2, batch_size=4, device="cpu")
    cfg["metrics"] = {"preset": metrics_preset}
    cfg["sampling"].update(count=4, seed=19)
    if sampling_extra:
        cfg["sampling"].update(sampling_extra)
    return resolve_config(cfg)


def test_image_mode_with_token_ids_renders_comparison_and_generated_pngs_without_real_png(tmp_path):
    """Non-image int64 token IDs with mode='image' enter PNG preview mode cleanly without real.png."""
    cfg = _non_image_recipe(
        sampling_extra={
            "mode": "image",
            "generated": "components.render_gen",
            "comparison": [
                {"label": "Ref", "binding": "components.render_real"},
                {"label": "Gen", "binding": "components.render_gen"},
            ],
        },
        metrics_preset="standard",
        strip_size=260,
    )
    trainer = ReferenceTrainer(cfg)
    # Token IDs: integer 2D tensor (non-image, non-float, no dummy float16[B,1,260,260]).
    batch = {"real": torch.randint(0, 500, (4, 32), dtype=torch.int64)}
    identity = {"run_id": "run", "attempt_id": "0001-" + "a" * 32, "sample_sequence": 1}

    count, _, budget, image_only = preview_budget(trainer, batch, {"real": batch["real"]})
    assert count == 4 and budget == MAX_IMAGE_ELEMENTS and image_only is True

    payload = render_preview(trainer, batch, identity)
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert payload["count"] == 4
    assert payload["shape"] == [4, 3, 260, 260]
    assert "image_grid" in payload
    assert "comparison_image_grid" in payload
    assert "real_image_grid" not in payload
    # Diversity diagnostics remain non-fatal when batch["real"] is int64 token IDs.
    assert "generated_rms" in payload["diversity"]["metrics"]
    assert "reference_rms" in payload["diversity"]["unavailable"]

    record, _, errors = publish_preview_payload(tmp_path, payload, identity, trainer.step)
    assert not errors
    assert record["representation"] == "png"
    assert record["bytes"] < 8192
    assert "real_image_grid" not in record
    gen_dir = Path(record["path"]).parent
    assert (gen_dir / "grid.png").is_file()
    assert (gen_dir / "comparison.png").is_file()
    assert not (gen_dir / "real.png").exists()

    with Image.open(gen_dir / "grid.png") as grid_img:
        assert grid_img.size == (520, 520) and grid_img.mode == "RGB"
        assert grid_img.getpixel((50, 50)) == (40, 200, 60)
    with Image.open(gen_dir / "comparison.png") as comp_img:
        assert comp_img.size == (520, 4 * 260 + 24) and comp_img.mode == "RGB"
        assert json.loads(comp_img.info["hypergan"])["grid"]["column_labels"] == ["Ref", "Gen"]
        assert comp_img.getpixel((50, 24 + 50)) == (220, 40, 40)
        assert comp_img.getpixel((260 + 50, 24 + 50)) == (40, 200, 60)

    # Snapshot capture + isolated CPU renderer round-trip matches direct rendering exactly.
    snapshot, out = tmp_path / "snapshot.pt", tmp_path / "render.json"
    descriptor = capture_snapshot(trainer, batch, identity, snapshot)
    receipt = renderer_command((str(snapshot), descriptor, identity, trainer.step, str(out)), "render", None)
    rendered = _read_output(out, receipt, identity, trainer.step)
    assert rendered == payload


def test_image_mode_comparison_only_keeps_non_image_generator_output_and_fits_tall_strips(tmp_path):
    """RL/text domains can render PIL comparison strips via mode='image' without hijacking sampling.output."""
    cfg = _non_image_recipe(
        sampling_extra={
            "mode": "image",
            "count": 16,
            "comparison": [
                {"label": "Ref", "binding": "components.render_real"},
                {"label": "Gen", "binding": "components.render_gen"},
            ],
        },
        strip_size=260,
    )
    trainer = ReferenceTrainer(cfg)
    # 1D/2D RL state batch (non-image float vector); sampling.output stays the default RL generator.
    batch = {"real": torch.randn(4, 16)}
    identity = {"run_id": "run", "attempt_id": "0001-" + "b" * 32, "sample_sequence": 1}

    payload = render_preview(trainer, batch, identity)
    # 16 * 260 + 24 = 4184 > MAX_SIDE (4096), so layout fitting caps count cleanly to 15.
    assert payload["count"] == 15
    assert payload["shape"] == [15, 16]
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert "comparison-layout" in payload["count_limited_by"]
    assert "comparison_image_grid" in payload
    assert "image_grid" not in payload
    assert "real_image_grid" not in payload

    record, _, errors = publish_preview_payload(tmp_path, payload, identity, trainer.step)
    assert not errors
    gen_dir = Path(record["path"]).parent
    assert (gen_dir / "comparison.png").is_file()
    assert not (gen_dir / "grid.png").exists()
    assert not (gen_dir / "real.png").exists()
    with Image.open(gen_dir / "comparison.png") as comp_img:
        assert comp_img.size == (520, 15 * 260 + 24)

    # Web ObservationService serves comparison.png cleanly without requiring image_grid.
    atomic_json(tmp_path / "manifest.json", {"schema_version": 1, "run_id": "run", "status": "running", "config": cfg})

    async def check_service():
        svc = await ObservationService(tmp_path, poll_seconds=0.01).start()
        try:
            artifacts = svc.artifact_index()["artifacts"]
            assert len(artifacts) == 1
            entry = next(iter(artifacts.values()))
            assert entry["name"] == "comparison"
            assert entry["modality"] == "image"
            assert entry["media_type"] == "image/png"
            assert entry["width"] == 520 and entry["height"] == 15 * 260 + 24
        finally:
            await svc.close()

    asyncio.run(check_service())


def test_auto_mode_honors_image_shaped_sampling_output_directly_for_non_image_real(tmp_path):
    """Without setting mode='image', large image-shaped [sampling] outputs still enter PNG mode cleanly."""
    cfg = _non_image_recipe(
        sampling_extra={
            "count": 4,
            "generated": "components.render_gen",
            "comparison": [
                {"label": "Ref", "binding": "components.render_real"},
                {"label": "Gen", "binding": "components.render_gen"},
            ],
        },
        strip_size=260,
    )
    assert "mode" not in cfg["sampling"]
    trainer = ReferenceTrainer(cfg)
    batch = {"real": torch.randn(4, 16)}
    identity = {"run_id": "run", "attempt_id": "0001-" + "c" * 32, "sample_sequence": 1}

    payload = render_preview(trainer, batch, identity)
    # 4 * 3 * 260 * 260 = 811,200 > MAX_ELEMENTS (65,536), automatically honored as PNG-only.
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert "image_grid" in payload
    assert "comparison_image_grid" in payload
    assert "real_image_grid" not in payload

    record, _, errors = publish_preview_payload(tmp_path, payload, identity, trainer.step)
    assert not errors
    gen_dir = Path(record["path"]).parent
    assert (gen_dir / "grid.png").is_file()
    assert (gen_dir / "comparison.png").is_file()
    assert not (gen_dir / "real.png").exists()


def test_auto_mode_caps_large_image_shaped_output_to_image_element_budget():
    """High-res rendered outputs on non-image batch['real'] fit cleanly within MAX_IMAGE_ELEMENTS."""
    cfg = _non_image_recipe(
        sampling_extra={"count": 16, "generated": "components.render_gen"},
        strip_size=512,
        include_real_renderer=False,
    )
    trainer = ReferenceTrainer(cfg)
    batch = {"real": torch.randn(4, 16)}
    payload = render_preview(trainer, batch, {"run_id": "run", "attempt_id": "a", "sample_sequence": 1})
    # 3 * 512 * 512 = 786,432 per image -> MAX_IMAGE_ELEMENTS // 786,432 = 5 images.
    assert payload["count"] == 5
    assert payload["shape"] == [5, 3, 512, 512]
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert "element-budget" in payload["count_limited_by"]
    assert "real_image_grid" not in payload


@pytest.mark.parametrize(
    "batch_kind,batch,bind_real",
    [
        ("strings", {"real": ["prompt alpha", "prompt beta"]}, True),
        ("nested_dict", {"real": {"obs": torch.randn(2, 8), "act": torch.randint(0, 4, (2,))}}, True),
        ("absent_real", {}, False),
        ("scalar_string_real", {"real": "metadata-only"}, False),
    ],
)
def test_image_mode_handles_non_tensor_and_absent_batch_real(tmp_path, batch_kind, batch, bind_real):
    """Dicts, string lists, and absent batch['real'] work in both direct and snapshot preview paths."""
    sampling_extra = {"mode": "image", "count": 2, "generated": "components.render_gen"}
    if bind_real:
        sampling_extra["comparison"] = [
            {"label": "Ref", "binding": "components.render_real"},
            {"label": "Gen", "binding": "components.render_gen"},
        ]
    cfg = _non_image_recipe(
        sampling_extra=sampling_extra,
        metrics_preset="standard",
        strip_size=32,
        include_real_renderer=bind_real,
    )
    trainer = ReferenceTrainer(cfg)
    identity = {"run_id": "run", "attempt_id": "0001-" + "d" * 32, "sample_sequence": 1}

    payload = render_preview(trainer, batch, identity)
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert "image_grid" in payload
    assert "real_image_grid" not in payload
    if bind_real:
        assert "comparison_image_grid" in payload
        assert payload["inputs"]["real"]["representation"] == "non-tensor"

    snapshot, out = tmp_path / f"{batch_kind}.pt", tmp_path / f"{batch_kind}.json"
    descriptor = capture_snapshot(trainer, batch, identity, snapshot)
    receipt = renderer_command((str(snapshot), descriptor, identity, trainer.step, str(out)), "render", None)
    assert _read_output(out, receipt, identity, trainer.step) == payload


def test_image_mode_omits_oversized_nonimage_inputs_instead_of_failing():
    """Large non-image conditioning tensors (e.g. RL states) do not blow up JSON in mode='image'."""
    cfg = _non_image_recipe(
        sampling_extra={
            "mode": "image",
            "count": 4,
            "generated": "components.render_gen",
            "comparison": [
                {"label": "Ref", "binding": "components.render_real"},
                {"label": "Gen", "binding": "components.render_gen"},
            ],
        },
        strip_size=32,
    )
    trainer = ReferenceTrainer(cfg)
    # 4 * 20,000 = 80,000 > MAX_ELEMENTS (65,536), safely summarized in mode='image'.
    batch = {"real": torch.randn(4, 20000)}
    payload = render_preview(trainer, batch, {"run_id": "run", "attempt_id": "a", "sample_sequence": 1})
    assert payload["representation"] == "png"
    assert payload["inputs"]["real"] == {"shape": [4, 20000], "representation": "omitted"}
    assert "real_image_grid" not in payload
    assert "comparison_image_grid" in payload


def test_standard_image_runs_regression_and_mode_semantics(tmp_path):
    """Standard image runs keep writing real.png; mode='image' drops raw JSON; mode='tensor' skips PNGs."""
    def make_trainer(mode=None):
        cfg = copy.deepcopy(DEFAULT)
        cfg["components"]["generator"] = {
            "factory": f"{__name__}:SmallImageGenerator",
            "args": {"size": 8},
            "inputs": {"x": "latent"},
            "trainable": True,
        }
        cfg["components"]["discriminator"] = {
            "factory": f"{__name__}:SmallImageDiscriminator",
            "args": {"size": 8},
            "inputs": {"x": "candidate"},
            "trainable": True,
        }
        cfg["prior"]["args"].update(num_particles=16, z_dim=4)
        cfg["sampling"].update(count=4, seed=11)
        if mode is not None:
            cfg["sampling"]["mode"] = mode
        cfg["metrics"] = {"preset": "none"}
        return ReferenceTrainer(resolve_config(cfg))

    batch = {"real": torch.rand(4, 3, 8, 8).mul(2).sub(1)}
    identity = {"run_id": "run", "attempt_id": "0001-" + "e" * 32, "sample_sequence": 1}

    auto_dir, img_dir = tmp_path / "auto", tmp_path / "img"
    auto_dir.mkdir()
    img_dir.mkdir()

    # Default ('auto') on small images: keeps tensor samples AND writes both grid.png and real.png.
    auto_payload = render_preview(make_trainer(), batch, identity)
    assert auto_payload["representation"] == "tensor"
    assert auto_payload["samples"] is not None
    assert "image_grid" in auto_payload and "real_image_grid" in auto_payload
    auto_rec, _, _ = publish_preview_payload(auto_dir, auto_payload, identity, 0)
    assert Path(auto_rec["image_grid"]["path"]).name == "grid.png"
    assert Path(auto_rec["real_image_grid"]["path"]).name == "real.png"

    # Explicit mode='image' on small images: PNG-only (no raw samples JSON) AND keeps real.png for image batch['real'].
    img_payload = render_preview(make_trainer("image"), batch, identity)
    assert img_payload["representation"] == "png"
    assert img_payload["samples"] is None
    assert "image_grid" in img_payload and "real_image_grid" in img_payload
    img_rec, _, _ = publish_preview_payload(img_dir, img_payload, identity, 0)
    assert Path(img_rec["image_grid"]["path"]).is_file()
    assert Path(img_rec["real_image_grid"]["path"]).is_file()

    # Explicit mode='tensor' on small images: JSON tensor only, no PNG grids.
    tensor_payload = render_preview(make_trainer("tensor"), batch, identity)
    assert tensor_payload["representation"] == "tensor"
    assert tensor_payload["samples"] is not None
    assert "image_grid" not in tensor_payload and "real_image_grid" not in tensor_payload

    # Explicit mode='tensor' refuses large images that exceed MAX_ELEMENTS instead of switching to PNG-only.
    with pytest.raises(ValueError, match="element"):
        preview_budget(make_trainer("tensor"), {"real": torch.zeros(4, 3, 256, 256)}, {})


def test_image_mode_views_only_renders_extra_grid_without_real_or_primary_grid(tmp_path):
    """Non-image generator with mode='image' and only [sampling.views] publishes extra-0.png cleanly."""
    cfg = _non_image_recipe(
        sampling_extra={
            "mode": "image",
            "count": 4,
            "views": {"strip": "components.render_gen"},
        },
        strip_size=64,
        include_real_renderer=False,
    )
    trainer = ReferenceTrainer(cfg)
    batch = {"real": torch.randint(0, 100, (4, 16), dtype=torch.int64)}
    identity = {"run_id": "run", "attempt_id": "0001-" + "f" * 32, "sample_sequence": 1}

    payload = render_preview(trainer, batch, identity)
    assert payload["representation"] == "png"
    assert payload["samples"] is None
    assert "extra_image_grid_0" in payload
    assert payload["extra_image_grid_0"]["name"] == "strip"
    assert "image_grid" not in payload
    assert "real_image_grid" not in payload

    record, _, errors = publish_preview_payload(tmp_path, payload, identity, trainer.step)
    assert not errors
    gen_dir = Path(record["path"]).parent
    assert (gen_dir / "extra-0.png").is_file()
    assert not (gen_dir / "grid.png").exists()
    assert not (gen_dir / "real.png").exists()


def test_image_mode_errors_when_no_image_outputs_or_oversized_single_image():
    # Plain non-image model with mode='image' and no image output/views/comparison fails clearly.
    cfg = copy.deepcopy(DEFAULT)
    cfg["sampling"].update(count=4, mode="image")
    cfg["metrics"] = {"preset": "none"}
    trainer = ReferenceTrainer(resolve_config(cfg))
    with pytest.raises(ValueError, match="Image preview mode requires"):
        render_preview(trainer, {"real": torch.randn(4, 2)}, {"run_id": "run", "attempt_id": "a", "sample_sequence": 1})

    # Empty tensor batch['real'] is still rejected.
    with pytest.raises(ValueError, match="nonempty batched tensor"):
        preview_budget(trainer, {"real": torch.empty(0, 2)}, {})

    # Single rendered image exceeding MAX_IMAGE_ELEMENTS fails cleanly.
    huge_cfg = _non_image_recipe(
        sampling_extra={"mode": "image", "count": 2, "generated": "components.render_gen"},
        strip_size=2048,
        include_real_renderer=False,
    )
    huge_trainer = ReferenceTrainer(huge_cfg)
    with pytest.raises(ValueError, match="budget"):
        render_preview(huge_trainer, {"real": torch.randn(2, 16)}, {"run_id": "run", "attempt_id": "a", "sample_sequence": 1})


def test_train_end_to_end_non_image_domain_with_image_mode_comparison_strips(tmp_path, monkeypatch):
    """Full live training loop on non-image vector data publishes PIL comparison strips via mode='image'."""
    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", f"{repo_root / 'src'}:{repo_root}")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config_path = tmp_path / "rl_image_mode.toml"
        config_path.write_text(
            f"""format = "hypergan-model/1"
name = "test/rl-pil-comparison"

[data]
factory = "{__name__}:VectorData"
args = {{ dim = 16 }}

[prior]
kind = "particles"
z_dim = 4
num_particles = 16

[networks.generator]
role = "generator"
module = "{__name__}:VectorGenerator"
args = {{ z_dim = 4, out_dim = 16 }}
inputs = {{ x = "latent" }}

[networks.discriminator]
role = "critic"
module = "{__name__}:VectorDiscriminator"
args = {{ in_dim = 16 }}
inputs = {{ x = "candidate" }}

[networks.render_real]
role = "auxiliary"
module = "{__name__}:PILStripRenderer"
args = {{ height = 64, width = 64, rgb = [220, 40, 40] }}
inputs = {{ source = "batch.real" }}
trainable = false

[networks.render_gen]
role = "auxiliary"
module = "{__name__}:PILStripRenderer"
args = {{ height = 64, width = 64, rgb = [40, 200, 60] }}
inputs = {{ source = "generated" }}
trainable = false

[[losses]]
type = "adversarial"
critic = "discriminator"
weight = 1.0
penalty = 1.0

[[losses]]
type = "prior"
weight = 1.0

[sampling]
count = 4
seed = 19
mode = "image"
comparison = [
  {{ label = "Ref", binding = "render_real" }},
  {{ label = "Gen", binding = "render_gen" }},
]

[train]
device = "cpu"
steps = 2
batch_size = 4

[metrics]
preset = "none"
""",
            encoding="utf-8",
        )
        loaded = load_config(config_path)
        assert loaded["sampling"]["mode"] == "image"

        result = train(config_path, tmp_path / "run", preview_every=1, checkpoint_every=1)
        assert result["status"] == "complete"
        assert not result["observation_errors"]
        assert result["previews"]
        for preview in result["previews"]:
            assert preview["representation"] == "png"
            assert "comparison_image_grid" in preview
            assert "real_image_grid" not in preview
            assert "image_grid" not in preview
            comp_path = Path(preview["comparison_image_grid"]["path"])
            assert comp_path.name == "comparison.png" and comp_path.is_file()
            assert not (comp_path.parent / "real.png").exists()
            with Image.open(comp_path) as image:
                assert image.size == (128, 4 * 64 + 24)
    finally:
        torch.set_num_threads(old_threads)
