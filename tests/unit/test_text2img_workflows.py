"""Small offline checks of the Flowers examples, sampler and global image assignments."""
from hashlib import sha256
from pathlib import Path

import pytest
import torch

import hypergan as hg
from hypergan.text2img import TextImagePairData


@pytest.mark.parametrize("name", ["jev-siglip2", "jev3way-centered"])
def test_flowers_examples_pin_the_training_formulation(name):
    examples = Path(__file__).resolve().parents[2] / "examples"
    model = hg.load(examples / f"text2img-flowers102-{name}-128.toml")
    assert model.spec["defaults"] == "particlegan:unified_v20"
    assert hg.resolve(model)["recipe"]["name"] == "unified_v20"


def test_sampler_recovers_metadata_and_prefers_newer_checkpoint(tmp_path):
    from scripts.sample_text2img import find_latest_bundle_or_checkpoint, load_ema_generator

    run = tmp_path / "run"
    hg.train(hg.packaged("gaussian-grid"), run, steps=2, devices="cpu", checkpoint_every=1, previews=0)
    old_export = hg.build(run, targets=("pt",), checkpoint=1, output=run / "bundles" / "step1" / "model.pt").primary_artifact
    hg.build(run, targets=("pt",), checkpoint=1)
    selected = find_latest_bundle_or_checkpoint(run)
    assert selected == hg.resolve_checkpoint(run, 2)
    for path, step in [(selected, 2), (selected / "state.pt", 2), (old_export, 1)]:
        gen, prior, loaded, centered, _ = load_ema_generator(path, torch.device("cpu"))
        assert loaded == step and not centered
        assert not gen.training and not prior.training
    old_export.with_suffix(".sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_ema_generator(old_export, torch.device("cpu"))


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    pairs = tmp_path / "pairs.csv"
    pairs.write_bytes(b"row_id,caption\n0,red\n1,blue\n")
    digest = sha256(pairs.read_bytes()).hexdigest()
    pixels = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
    pixels[0, 0, :, :16] = 255
    pixels[1, 2, :, 16:] = 255
    torch.save({
        "pairs_sha256": digest, "images_u8": pixels, "unique_class_ids": torch.arange(2),
        "unique_color_ids": torch.arange(2), "unique_splits": ["train", "train"],
        "flat_rows_by_image": torch.arange(2), "image_row_starts": torch.arange(2),
        "image_row_counts": torch.ones(2, dtype=torch.long),
    }, root / "images_32.pt")
    torch.save({"pairs_sha256": digest, "pooled_fp16": torch.eye(2).half()}, root / "siglip2_base_p16_224.pt")
    return tmp_path


@pytest.mark.parametrize("sampling,flip", [("sequential", False), ("random", True)])
def test_global_negatives_survive_single_row_shards(cache, sampling, flip):
    def draw(rank=0, world_size=1):
        dataset = TextImagePairData(cache, image_size=32, sampling=sampling, horizontal_flip=flip, include_jev=False)
        rng = torch.Generator()
        batch = dataset(2, generator=rng, rank=rank, world_size=world_size)
        return batch, rng.get_state(), dataset.state_dict()

    full, rng, state = draw()
    assert full["row_id"].unique().numel() == 2
    assert torch.equal(full["wrong_real"], full["real"].flip(0))
    shards = []
    for rank in (0, 1):
        batch, local_rng, local_state = draw(rank, 2)
        assert torch.equal(local_rng, rng) and local_state == state
        assert not torch.equal(batch["real"], batch["wrong_real"])
        shards.append(batch)
    for key in full:
        assert torch.equal(torch.cat([batch[key] for batch in shards]), full[key])


def test_negative_sampling_requires_distinct_images_before_advancing(cache):
    dataset = TextImagePairData(cache, image_size=32, include_jev=False)
    for size in (1, 3):
        with pytest.raises(ValueError, match="distinct images"):
            dataset(size, generator=torch.Generator())
        assert dataset.state_dict() == {"cursor": 0}
    plain = TextImagePairData(cache, image_size=32, include_jev=False, include_wrong_real=False)
    assert "wrong_real" not in plain(1, generator=torch.Generator())
