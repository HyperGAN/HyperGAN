"""Torch-free configuration, model-file, schema, and export checks for [sampling] mode."""
from copy import deepcopy

import pytest

import hypergan as hg
from hypergan.build.spec import prune_export_config
from hypergan.config import (
    DEFAULT,
    VALID_SAMPLING_MODES,
    config_values,
    fingerprint,
    load_config,
    numerical_values,
    resolve_config,
    resume_compatible,
)
from hypergan.schema_info import get_schema

LEGACY_FINGERPRINT = "8edda59414e07e02d1c02529c85fed3831f4029e5c4d8269dcceeede8604849c"


def test_sampling_mode_defaults_preserve_legacy_config_and_fingerprint():
    resolved = resolve_config({})
    assert "mode" not in resolved["sampling"]
    assert config_values(resolved) == DEFAULT
    assert fingerprint(resolved) == LEGACY_FINGERPRINT

    explicit_auto = resolve_config({"sampling": {"mode": "auto"}})
    assert explicit_auto["sampling"]["mode"] == "auto"
    assert config_values(explicit_auto)["sampling"]["mode"] == "auto"
    assert resolve_config(config_values(explicit_auto)) == explicit_auto
    assert "mode" not in numerical_values(explicit_auto)["sampling"]
    assert fingerprint(explicit_auto) == LEGACY_FINGERPRINT
    assert resume_compatible(explicit_auto, config_values(resolved))
    assert resume_compatible(resolved, config_values(explicit_auto))


@pytest.mark.parametrize("mode", VALID_SAMPLING_MODES)
def test_sampling_mode_accepts_valid_values_across_recipe_model_file_and_api(tmp_path, mode):
    resolved = resolve_config({"sampling": {"mode": mode}})
    assert resolved["sampling"]["mode"] == mode
    assert resolve_config(config_values(resolved)) == resolved

    toml_path = tmp_path / f"model-{mode}.toml"
    toml_path.write_text(
        f"""format = "hypergan-model/1"
name = "test/sampling-mode"

[data]
builtin = "gaussian_grid"

[prior]
kind = "particles"
z_dim = 4
num_particles = 32

[networks.generator]
role = "generator"
source = "linear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = {{ x = "latent" }}

[networks.discriminator]
role = "critic"
source = "linear()"
input_shape = ["B", 2]
output_shape = ["B", 1]
inputs = {{ x = "candidate" }}

[[losses]]
type = "adversarial"
critic = "discriminator"
weight = 1.0
penalty = 1.0

[[losses]]
type = "prior"
weight = 1.0

[sampling]
count = 8
seed = 7
mode = "{mode}"
""",
        encoding="utf-8",
    )
    loaded = load_config(toml_path)
    assert loaded["sampling"]["mode"] == mode

    model = hg.model(
        "test/api-mode",
        data={"builtin": "gaussian_grid"},
        prior={"kind": "particles", "z_dim": 4, "num_particles": 32},
        networks={
            "generator": {
                "role": "generator",
                "source": "linear()",
                "input_shape": ["B", 4],
                "output_shape": ["B", 2],
                "inputs": {"x": "latent"},
            },
            "discriminator": {
                "role": "critic",
                "source": "linear()",
                "input_shape": ["B", 2],
                "output_shape": ["B", 1],
                "inputs": {"x": "candidate"},
            },
        },
        losses=[
            {"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0},
            {"type": "prior", "weight": 1.0},
        ],
        sampling={"count": 8, "seed": 7, "mode": mode},
    )
    assert hg.resolve(model)["sampling"]["mode"] == mode

    # Lifting a resolved recipe back into a Model preserves sampling.mode.
    lifted = hg.from_dict(config_values(loaded))
    assert lifted.spec["sampling"]["mode"] == mode
    assert hg.resolve(lifted)["sampling"]["mode"] == mode


@pytest.mark.parametrize("bad_mode", [None, True, 1, "", "png", "images", "IMAGE", "raw", ["image"]])
def test_invalid_sampling_mode_is_rejected(bad_mode):
    with pytest.raises(ValueError, match="sampling.mode"):
        resolve_config({"sampling": {"mode": bad_mode}})


def test_tensor_mode_rejects_image_views_and_comparison():
    raw = deepcopy(DEFAULT)
    raw["components"]["renderer"] = {
        "factory": "example:Renderer",
        "inputs": {"x": "generated"},
        "trainable": False,
    }
    raw["sampling"]["mode"] = "tensor"
    raw["sampling"]["views"] = {"strip": "components.renderer"}
    with pytest.raises(ValueError, match="sampling.mode = 'tensor'"):
        resolve_config(raw)

    raw["sampling"].pop("views")
    raw["sampling"]["comparison"] = [
        {"label": "Ref", "binding": "components.renderer"},
        {"label": "Gen", "binding": "components.renderer"},
    ]
    with pytest.raises(ValueError, match="sampling.mode = 'tensor'"):
        resolve_config(raw)


def test_image_mode_allows_nontrainable_comparison_renderers_and_prunes_for_export():
    raw = deepcopy(DEFAULT)
    raw["components"]["render_real"] = {
        "factory": "example:PILStripRenderer",
        "inputs": {"state": "batch.real"},
        "trainable": False,
    }
    raw["components"]["render_gen"] = {
        "factory": "example:PILStripRenderer",
        "inputs": {"state": "generated"},
        "trainable": False,
    }
    raw["sampling"] = {
        "count": 8,
        "seed": 42,
        "mode": "image",
        "comparison": [
            {"label": "Real", "binding": "components.render_real"},
            {"label": "Gen", "binding": "components.render_gen"},
        ],
    }
    resolved = resolve_config(raw)
    assert resolved["sampling"]["mode"] == "image"

    pruned = prune_export_config(resolved)
    assert set(pruned["components"]) == {"generator"}
    assert "mode" not in pruned["sampling"]
    assert "comparison" not in pruned["sampling"]


def test_schema_documents_sampling_mode():
    schema = get_schema()
    sampling_fields = schema["sections"]["sampling"]["fields"]
    assert "mode" in sampling_fields
    assert sampling_fields["mode"]["choices"] == ["auto", "image", "tensor"]
    assert sampling_fields["mode"]["default"] == "auto"
