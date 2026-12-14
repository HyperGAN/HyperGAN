"""Exercise one real optimizer step for each image starter in the catalog."""
import math
import pytest

import hypergan as hg
from hypergan.checkpoints import read_checkpoint
from hypergan.recipe_generator import STARTER_TEMPLATES


@pytest.mark.parametrize("template", [t for t, spec in STARTER_TEMPLATES.items() if spec["resolutions"]])
def test_image_starter_first_cpu_update(tmp_path, template):
    image = pytest.importorskip("PIL.Image")
    folder = tmp_path / "rgb"
    folder.mkdir()
    for i in range(2):
        pixels = image.new("RGB", (32, 32), (20, 100, 50 * i))
        pixels.paste((180, 240, 120), (1, 1, 17, 17))
        pixels.save(folder / f"{i}.png")
    project = hg.new(project=tmp_path / "project", template=template, dataset=folder, device="cpu", resolution=32)
    model = hg.load(project["recipe_path"])
    if template in ("conditional", "paired-image"):
        networks = model.spec["networks"]
        for name in ("generator", "discriminator"):
            assert networks[name]["inputs"]["condition"] == "low_resolution"
        assert networks["low_resolution"]["inputs"]["x"] == "batch.real"
    events = []
    run = tmp_path / "run"
    hg.train(hg.override(model, {"train.batch_size": 2}), run, steps=1, checkpoint_every=1, previews=0,
             on_event=events.append)
    event = next(e for e in events if e.get("event") == "train" and e["step"] == 1)
    for key in ("loss/d_total", "loss/g_total"):
        assert math.isfinite(event["metrics"][key])
    _, metadata, state = read_checkpoint(run)
    assert metadata["step"] == state["step"] == 1
