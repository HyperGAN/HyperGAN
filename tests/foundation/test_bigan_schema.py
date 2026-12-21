"""Torch-free schema, lowering, config, API, and model-description tests for native BiGAN."""
import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

import hypergan as hg
from hypergan.config import (
    DEFAULT,
    config_values,
    fingerprint,
    load_config,
    numerical_values,
    resolve_config,
    resume_compatible,
)
from hypergan.model_description import describe_config, describe_run, roles
from hypergan.model_file import ModelFileError, lower
from hypergan.particlegan_integration import is_particlegan_defaults
from hypergan.schema_info import get_schema

ROOT = Path(__file__).resolve().parents[2]
LEGACY_FINGERPRINT = "8edda59414e07e02d1c02529c85fed3831f4029e5c4d8269dcceeede8604849c"

# Baseline fingerprints captured before native BiGAN schema changes; non-joint
# models with role="encoder" must remain bit-for-bit invariant.
BASELINE_FINGERPRINTS = {
    "src/hypergan/models/gaussian-grid.toml": LEGACY_FINGERPRINT,
    "src/hypergan/models/cifar10-transgan.toml": "eb102ee9017c7b6739f665f3e1b05277ed896a73ffd0e4658b9e272c917e0185",
    "examples/archive/logos-ae-gan-256.toml": "7d9348c9f07d7866ee56df867fba67ae57d066a3c9270c5fda20fbbec91b8321",
    "examples/color-words.toml": "9104e1cafd847989bf49f2433c2f05ab07deffe34700ba4c8d3c08548489f6c3",
    "examples/api/config_first/two_critics.toml": "f6af15bc8829424cb36905f5c0426e7b2de78172d1f9b57287c02ba27b232a00",
}


def _bigan_concat_spec(*, encoder_name="enc", joint=True):
    """Pattern 1: 1-arg concatenated joint critic D([x, z]) via parameter-free HNDL helpers."""
    loss = {
        "type": "adversarial",
        "critic": "critic",
        "real": "real_pair",
        "fake": "fake_pair",
        "penalty": 1.0,
    }
    if joint is not None:
        loss["joint"] = joint
    return {
        "format": "hypergan-model/1",
        "name": "test/bigan-concat",
        "data": {"builtin": "gaussian_grid"},
        "prior": {"kind": "particles", "z_dim": 4, "num_particles": 64},
        "networks": {
            "gen": {
                "role": "generator",
                "source": "linear(16)\nleaky_relu(0.2)\nlinear()",
                "input_shape": ["B", 4],
                "output_shape": ["B", 2],
                "inputs": {"z": "latent"},
            },
            encoder_name: {
                "role": "encoder",
                "source": "linear(16)\nleaky_relu(0.2)\nlinear()",
                "input_shape": ["B", 2],
                "output_shape": ["B", 4],
                "inputs": {"x": "batch.real"},
            },
            "real_pair": {
                "role": "auxiliary",
                "source": "concat(x, z, axis=1)",
                "input_shape": {"x": ["B", 2], "z": ["B", 4]},
                "output_shape": ["B", 6],
                "inputs": {"x": "batch.real", "z": encoder_name},
                "trainable": False,
            },
            "fake_pair": {
                "role": "auxiliary",
                "source": "concat(x, z, axis=1)",
                "input_shape": {"x": ["B", 2], "z": ["B", 4]},
                "output_shape": ["B", 6],
                "inputs": {"x": "generated", "z": "latent"},
                "trainable": False,
            },
            "critic": {
                "role": "critic",
                "source": "linear(16)\nleaky_relu(0.2)\nlinear()",
                "input_shape": ["B", 6],
                "output_shape": ["B", 1],
                "inputs": {"x": "candidate"},
            },
        },
        "losses": [
            loss,
            {"type": "prior", "weight": 0.02},
        ],
        "train": {"steps": 10, "batch_size": 16, "device": "cpu"},
    }


def _bigan_dict_spec(*, encoder_name="enc", joint=True, with_cond=False):
    """Pattern 2: 2-arg multi-port joint critic D(x, z) with dict real/fake bindings."""
    critic_inputs = {"x": "candidate.x", "z": "candidate.z"}
    critic_in_shape = {"x": ["B", 3, 16, 16], "z": ["B", 8]}
    if with_cond:
        critic_inputs["c"] = "batch.condition"
        critic_in_shape["c"] = ["B", 4]
    loss = {
        "type": "adversarial",
        "critic": "critic",
        "real": {"x": "batch.real", "z": encoder_name},
        "fake": {"x": "generated", "z": "latent"},
        "penalty": 1.0,
    }
    if joint is not None:
        loss["joint"] = joint
    return {
        "format": "hypergan-model/1",
        "name": "test/bigan-2arg",
        "data": {"builtin": "gaussian_grid"},
        "prior": {"kind": "particles", "z_dim": 8, "num_particles": 64},
        "networks": {
            "gen": {
                "role": "generator",
                "module": "my_bigan:ImageGen",
                "inputs": {"z": "latent"},
            },
            encoder_name: {
                "role": "encoder",
                "module": "my_bigan:ImageEnc",
                "inputs": {"x": "batch.real"},
            },
            "critic": {
                "role": "critic",
                "module": "my_bigan:JointImageCritic",
                "inputs": critic_inputs,
            },
        },
        "losses": [
            loss,
            {"type": "prior", "weight": 0.02},
        ],
        "train": {"steps": 10, "batch_size": 16, "device": "cpu"},
    }


def test_bigan_concat_pattern_lowers_resolves_and_preserves_role():
    spec = _bigan_concat_spec(encoder_name="byte_encoder", joint=True)
    lowered = lower(spec)
    assert lowered["adversarial"]["joint"] is True
    assert lowered["adversarial"]["real"] == "components.real_pair"
    assert lowered["adversarial"]["fake"] == "components.fake_pair"
    assert lowered["components"]["byte_encoder"]["role"] == "encoder"
    assert "role" not in lowered["components"]["generator"]
    assert "role" not in lowered["components"]["discriminator"]
    assert "role" not in lowered["components"]["real_pair"]
    assert "role" not in lowered["components"]["fake_pair"]

    resolved = resolve_config(lowered)
    assert resolved["adversarial"]["joint"] is True
    assert resolved["components"]["byte_encoder"]["role"] == "encoder"
    assert resolve_config(config_values(resolved)) == resolved

    num = numerical_values(resolved)
    assert num["adversarial"]["joint"] is True
    assert num["components"]["byte_encoder"]["role"] == "encoder"

    # Removing encoder role on a joint BiGAN changes the numerical fingerprint.
    without_role = deepcopy(lowered)
    without_role["components"]["byte_encoder"].pop("role")
    assert fingerprint(resolve_config(without_role)) != fingerprint(resolved)


def test_bigan_dict_2arg_pattern_primary_and_secondary_terms():
    spec = _bigan_dict_spec(encoder_name="img_enc", joint=True, with_cond=True)
    lowered = lower(spec)
    assert lowered["adversarial"]["joint"] is True
    assert lowered["adversarial"]["real"] == {"x": "batch.real", "z": "components.img_enc"}
    assert lowered["adversarial"]["fake"] == {"x": "generated", "z": "latent"}
    assert lowered["components"]["discriminator"]["inputs"] == {
        "x": "candidate.x",
        "z": "candidate.z",
        "c": "batch.condition",
    }
    assert lowered["components"]["img_enc"]["role"] == "encoder"

    resolved = resolve_config(lowered)
    assert resolved["adversarial"]["joint"] is True
    assert resolve_config(config_values(resolved)) == resolved

    # Also test a secondary joint adversarial term using dict real/fake.
    multi = deepcopy(spec)
    multi["networks"]["aux_critic"] = {
        "role": "critic",
        "module": "my_bigan:JointImageCritic",
        "inputs": {"x": "candidate.x", "z": "candidate.z"},
    }
    multi["losses"].append(
        {
            "type": "adversarial",
            "id": "secondary_joint",
            "critic": "aux_critic",
            "real": {"x": "batch.real", "z": "img_enc"},
            "fake": {"x": "generated", "z": "latent"},
            "joint": True,
            "penalty": 0.5,
        }
    )
    resolved_multi = resolve_config(lower(multi))
    sec = resolved_multi["adversarial_terms"][0]
    assert sec["id"] == "secondary_joint"
    assert sec["joint"] is True
    assert sec["real"] == {"x": "batch.real", "z": "components.img_enc"}
    assert sec["fake"] == {"x": "generated", "z": "latent"}
    assert resolve_config(config_values(resolved_multi)) == resolved_multi


def test_joint_false_omitted_and_preserves_legacy_fingerprint():
    resolved_default = resolve_config({})
    assert "joint" not in resolved_default["adversarial"]
    assert fingerprint(resolved_default) == LEGACY_FINGERPRINT

    explicit_false = resolve_config({"adversarial": {"joint": False}})
    assert "joint" not in explicit_false["adversarial"]
    assert config_values(explicit_false) == DEFAULT
    assert fingerprint(explicit_false) == LEGACY_FINGERPRINT
    assert resume_compatible(explicit_false, resolved_default)

    # Raw un-resolved dict carrying joint=False still hashes identically.
    raw_num = deepcopy(numerical_values(resolved_default))
    raw_num["adversarial"]["joint"] = False
    assert fingerprint(raw_num) == LEGACY_FINGERPRINT

    # Model file with explicit joint = false omits 'joint' after lowering.
    m = hg.model(
        name="test/non-joint",
        data={"builtin": "gaussian_grid"},
        networks={
            "g": {"role": "generator", "module": "mod:G", "inputs": {"z": "latent"}},
            "d": {"role": "critic", "module": "mod:D", "inputs": {"x": "candidate"}},
        },
        losses=[{"type": "adversarial", "critic": "d", "joint": False}],
    )
    assert "joint" not in hg.lower(m)["adversarial"]


@pytest.mark.parametrize("rel_path,expected_fp", sorted(BASELINE_FINGERPRINTS.items()))
def test_existing_configs_preserve_exact_fingerprint_and_validate(rel_path, expected_fp):
    path = ROOT / rel_path
    model = hg.load(path)
    if (
        is_particlegan_defaults(model.spec.get("defaults"))
        and importlib.util.find_spec("particlegan") is None
    ):
        pytest.skip(f"{rel_path} requires particlegan preset metadata")
    warnings = hg.validate(model)
    assert isinstance(warnings, list)
    resolved = load_config(path)
    assert fingerprint(resolved) == expected_fp

    # Pre-PR saved config without 'role' on encoder must remain resume-compatible
    # both numerically and with include_observation=True.
    legacy_saved = deepcopy(config_values(resolved))
    for spec in legacy_saved["components"].values():
        spec.pop("role", None)
    assert resume_compatible(resolved, legacy_saved, include_observation=False)
    assert resume_compatible(resolved, legacy_saved, include_observation=True)


def test_color_words_non_joint_encoder_real_remains_valid_and_detached():
    resolved = load_config(ROOT / "examples" / "color-words.toml")
    assert fingerprint(resolved) == BASELINE_FINGERPRINTS["examples/color-words.toml"]
    assert "joint" not in resolved["adversarial"]
    assert all("joint" not in term for term in resolved["adversarial_terms"])
    desc = describe_config(resolved)
    assert "encoder" not in desc["optimizers"]
    net_by_name = {n["name"]: n for n in desc["networks"]}
    assert net_by_name["text_encoder"]["role"] == "encoder"
    assert net_by_name["text_encoder"]["optimizer_group"] == "generator"
    for term in desc["losses"]["generator"]:
        if term["kind"] == "adversarial_g":
            assert term["detach"] == ["real score"]
            assert "joint" not in term


def test_invalid_joint_bigan_configs_rejected_torch_free():
    # 1. joint = true with real = "batch.real" (no trainable non-critic component)
    bad_real = _bigan_concat_spec(joint=True)
    bad_real["losses"][0]["real"] = "batch.real"
    with pytest.raises(ModelFileError, match="joint = true.*real"):
        lower(bad_real)

    # Also rejected via direct resolve_config
    with pytest.raises(ValueError, match="joint = true.*real"):
        resolve_config({"adversarial": {"joint": True}})

    # 2. joint = true with frozen encoder on real
    bad_frozen = _bigan_concat_spec(joint=True)
    bad_frozen["networks"]["enc"]["trainable"] = False
    with pytest.raises(ModelFileError, match="joint = true.*real"):
        lower(bad_frozen)

    # 3. joint = true with non-trainable fake
    bad_fake = _bigan_dict_spec(joint=True)
    bad_fake["losses"][0]["fake"] = {"x": "batch.real", "z": "latent"}
    with pytest.raises(ModelFileError, match="joint = true.*fake"):
        lower(bad_fake)

    # 4. Non-boolean joint
    bad_bool = _bigan_concat_spec(joint=True)
    bad_bool["losses"][0]["joint"] = "yes"
    with pytest.raises(ModelFileError, match="joint must be boolean"):
        lower(bad_bool)
    with pytest.raises(ValueError, match="adversarial.joint must be boolean"):
        resolve_config({"adversarial": {"joint": 1}})

    # 5. Mismatched dict keys between real and fake
    bad_keys = _bigan_dict_spec(joint=True)
    bad_keys["losses"][0]["fake"] = {"x": "generated", "w": "latent"}
    with pytest.raises(ModelFileError, match="identical keys"):
        lower(bad_keys)

    # 6. Mixing string real and dict fake
    bad_mix_rf = _bigan_dict_spec(joint=True)
    bad_mix_rf["losses"][0]["real"] = "batch.real"
    with pytest.raises(ModelFileError, match="both be binding strings or both be tables"):
        lower(bad_mix_rf)

    # 7. Mixing bare 'candidate' and 'candidate.<key>' in critic inputs
    bad_cand_mix = _bigan_dict_spec(joint=True)
    bad_cand_mix["networks"]["critic"]["inputs"] = {"x": "candidate", "z": "candidate.z"}
    with pytest.raises(ValueError, match="cannot mix bare 'candidate' and 'candidate.<key>'"):
        resolve_config(lower(bad_cand_mix))

    # 8. Dict real/fake paired with bare 'candidate' critic input
    bad_dict_bare = _bigan_dict_spec(joint=True)
    bad_dict_bare["networks"]["critic"]["inputs"] = {"x": "candidate"}
    with pytest.raises(ValueError, match="dict real/fake bindings require 'candidate.<key>'"):
        resolve_config(lower(bad_dict_bare))

    # 9. Critic 'candidate.<key>' paired with string real/fake
    bad_cand_str = _bigan_concat_spec(joint=True)
    bad_cand_str["networks"]["critic"]["inputs"] = {"x": "candidate.x", "z": "candidate.z"}
    with pytest.raises(ValueError, match="candidate.<key>.*matching binding tables"):
        resolve_config(lower(bad_cand_str))

    # 10. Dict keys do not match critic candidate.<key> routes
    bad_key_mismatch = _bigan_dict_spec(joint=True)
    bad_key_mismatch["networks"]["critic"]["inputs"] = {"x": "candidate.x", "w": "candidate.w"}
    with pytest.raises(ValueError, match="must match critic candidate.<key> routes"):
        resolve_config(lower(bad_key_mismatch))

    # 11. Empty dict real/fake & dotted keys
    bad_empty = _bigan_dict_spec(joint=True)
    bad_empty["losses"][0]["real"] = {}
    bad_empty["losses"][0]["fake"] = {}
    with pytest.raises(ModelFileError, match="must not be empty"):
        lower(bad_empty)

    bad_dot = _bigan_dict_spec(joint=True)
    bad_dot["losses"][0]["real"] = {"a.b": "batch.real"}
    bad_dot["losses"][0]["fake"] = {"a.b": "generated"}
    with pytest.raises(ModelFileError, match="without dots"):
        lower(bad_dot)

    # 12. Trainable encoder ONLY feeding real of a non-joint adversarial loss (forgot joint = true)
    forgot_joint_concat = _bigan_concat_spec(joint=False)
    with pytest.raises(ModelFileError, match="joint = true"):
        lower(forgot_joint_concat)

    forgot_joint_dict = _bigan_dict_spec(joint=None)
    with pytest.raises(ModelFileError, match="joint = true"):
        lower(forgot_joint_dict)

    # Also caught directly in resolve_config when component carries role="encoder"
    raw_forgot = deepcopy(DEFAULT)
    raw_forgot["components"]["enc"] = {
        "factory": "linear",
        "args": {"in_features": 2, "out_features": 2},
        "inputs": {"x": "batch.real"},
        "role": "encoder",
    }
    raw_forgot["adversarial"] = {"weight": 1.0, "real": "components.enc"}
    with pytest.raises(ValueError, match="joint = true"):
        resolve_config(raw_forgot)

    # 13. Invalid component role values
    bad_role = deepcopy(DEFAULT)
    bad_role["components"]["generator"]["role"] = "encoder"
    with pytest.raises(ValueError, match="cannot be set on generator"):
        resolve_config(bad_role)

    bad_role_val = deepcopy(DEFAULT)
    bad_role_val["components"]["aux"] = {
        "factory": "linear",
        "args": {"in_features": 2, "out_features": 2},
        "inputs": {"x": "batch.real"},
        "role": "critic",
    }
    with pytest.raises(ValueError, match="must be 'encoder'"):
        resolve_config(bad_role_val)


def test_api_adversarial_lift_lower_explain_roundtrip():
    adv_false = hg.adversarial("d")
    assert "joint" not in adv_false
    adv_true = hg.adversarial(
        "d",
        real={"x": "batch.real", "z": "enc"},
        fake={"x": "generated", "z": "latent"},
        joint=True,
    )
    assert adv_true["joint"] is True
    assert adv_true["real"] == {"x": "batch.real", "z": "enc"}
    with pytest.raises(ValueError, match="adversarial.joint must be boolean"):
        hg.adversarial("d", joint=1)

    for spec in (_bigan_concat_spec(encoder_name="byte_enc"), _bigan_dict_spec(encoder_name="img_enc")):
        model = hg.from_dict(spec)
        lowered = hg.lower(model)
        resolved = hg.resolve(model)
        lifted = hg.lift(lowered)

        assert lifted.spec["format"] == "hypergan-model/1"
        enc_name = "byte_enc" if "byte_enc" in spec["networks"] else "img_enc"
        assert lifted.spec["networks"][enc_name]["role"] == "encoder"
        adv_losses = [loss for loss in lifted.spec["losses"] if loss["type"] == "adversarial"]
        assert len(adv_losses) == 1
        assert adv_losses[0]["joint"] is True
        assert adv_losses[0]["real"] == spec["losses"][0]["real"]
        assert adv_losses[0]["fake"] == spec["losses"][0]["fake"]

        re_resolved = hg.resolve(lifted)
        assert fingerprint(re_resolved) == fingerprint(resolved)
        assert json.dumps(numerical_values(re_resolved), sort_keys=True) == json.dumps(
            numerical_values(resolved), sort_keys=True
        )

        explained_model = hg.explain(model)
        assert f"{enc_name} [encoder]" in explained_model
        assert "encoder optimizer group" in explained_model
        assert "fooling discriminator" in explained_model and "(joint)" in explained_model

        # Explain on raw lowered engine recipe matches too.
        explained_recipe = hg.explain(hg.from_dict({k: v for k, v in lowered.items() if k != "format"}))
        assert f"{enc_name} [encoder]" in explained_recipe
        assert "encoder optimizer group" in explained_recipe


def test_model_description_and_schema_info_for_joint_bigan():
    # Schema introspection documents real, fake, and joint on [[losses]].
    losses_schema = get_schema("losses")["items"]["fields"]
    assert "joint" in losses_schema
    assert losses_schema["joint"]["type"] == "boolean"
    assert losses_schema["joint"]["default"] is False
    assert "real" in losses_schema and losses_schema["real"]["default"] == "batch.real"
    assert "fake" in losses_schema and losses_schema["fake"]["default"] == "generated"

    # Model description honors explicit role="encoder" without prior.means/prior.sigma,
    # reports joint=True / detach=[] on adversarial_g, and separate encoder optimizer group.
    for spec, enc_name in ((_bigan_concat_spec(encoder_name="e_vec"), "e_vec"), (_bigan_dict_spec(encoder_name="e_img"), "e_img")):
        resolved = resolve_config(lower(spec))
        inferred = roles(resolved)
        assert inferred[enc_name] == "encoder"

        desc = describe_config(resolved)
        text = json.dumps(desc, allow_nan=False)
        assert text
        assert "encoder" in desc["optimizers"]
        assert desc["optimizers"]["encoder"]["components"] == [enc_name]
        assert enc_name not in desc["optimizers"]["generator"]["components"]

        nets = {n["name"]: n for n in desc["networks"]}
        assert nets[enc_name]["role"] == "encoder"
        assert nets[enc_name]["optimizer_group"] == "encoder"
        assert nets["generator"]["optimizer_group"] == "generator"
        assert nets["discriminator"]["optimizer_group"] == "critic"

        d_adv = [t for t in desc["losses"]["discriminator"] if t["kind"] == "adversarial_d"]
        g_adv = [t for t in desc["losses"]["generator"] if t["kind"] == "adversarial_g"]
        assert len(d_adv) == 1 and d_adv[0]["joint"] is True
        assert d_adv[0]["detach"] == ["real sample", "fake sample"]
        assert len(g_adv) == 1 and g_adv[0]["joint"] is True
        assert g_adv[0]["detach"] == []

        # describe_run with a synthetic manifest succeeds cleanly.
        run_desc = describe_run({"config": resolved, "config_sha256": fingerprint(resolved), "run_id": "bigan-run"})
        assert run_desc["optimizers"]["encoder"]["components"] == [enc_name]


def test_cli_validate_and_model_write_on_bigan_toml(tmp_path):
    toml_path = tmp_path / "bigan.toml"
    toml_path.write_text(
        """format = "hypergan-model/1"
name = "test/cli-bigan"

[data]
builtin = "gaussian_grid"

[prior]
kind = "particles"
z_dim = 4
num_particles = 64

[networks.generator]
role = "generator"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 4]
output_shape = ["B", 2]
inputs = { z = "latent" }

[networks.encoder]
role = "encoder"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 2]
output_shape = ["B", 4]
inputs = { x = "batch.real" }

[networks.real_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = { x = ["B", 2], z = ["B", 4] }
output_shape = ["B", 6]
inputs = { x = "batch.real", z = "encoder" }
trainable = false

[networks.fake_pair]
role = "auxiliary"
source = "concat(x, z, axis=1)"
input_shape = { x = ["B", 2], z = ["B", 4] }
output_shape = ["B", 6]
inputs = { x = "generated", z = "latent" }
trainable = false

[networks.discriminator]
role = "critic"
source = "linear(16)\\nleaky_relu(0.2)\\nlinear()"
input_shape = ["B", 6]
output_shape = ["B", 1]
inputs = { x = "candidate" }

[[losses]]
type = "adversarial"
critic = "discriminator"
real = "real_pair"
fake = "fake_pair"
joint = true
penalty = 1.0

[[losses]]
type = "prior"
weight = 0.02

[train]
steps = 10
batch_size = 16
device = "cpu"
""",
        encoding="utf-8",
    )

    # Validate via CLI (torch-free).
    from hypergan.cli import main as cli_main

    assert cli_main(["validate", str(toml_path)]) == 0

    # Invalid TOML (missing joint = true) fails validate cleanly.
    bad_toml = tmp_path / "bad_bigan.toml"
    bad_toml.write_text(toml_path.read_text(encoding="utf-8").replace("joint = true\n", ""), encoding="utf-8")
    assert cli_main(["validate", str(bad_toml)]) != 0

    # `hypergan model RUN` (torch-free) succeeds cleanly in lightweight environments;
    # `hypergan model RUN --write` backfills model.json when torch + hndl are installed.
    resolved = load_config(toml_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "cli-bigan-run", "config_sha256": fingerprint(resolved), "config": resolved}),
        encoding="utf-8",
    )
    assert cli_main(["model", str(run_dir)]) == 0
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("hndl") is not None:
        assert cli_main(["model", str(run_dir), "--write"]) == 0
        model_json = json.loads((run_dir / "model.json").read_text(encoding="utf-8"))
        assert "encoder" in model_json["components"]
        assert model_json["components"]["encoder"]["status"] == "built"


def test_bigan_schema_and_description_are_torch_free():
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import hypergan as hg
from hypergan.config import resolve_config, fingerprint
from hypergan.model_description import describe_config

spec = {
    "format": "hypergan-model/1",
    "name": "test/torch-free-bigan",
    "data": {"builtin": "gaussian_grid"},
    "prior": {"kind": "particles", "z_dim": 4, "num_particles": 32},
    "networks": {
        "g": {"role": "generator", "module": "mod:G", "inputs": {"z": "latent"}},
        "e": {"role": "encoder", "module": "mod:E", "inputs": {"x": "batch.real"}},
        "d": {"role": "critic", "module": "mod:D", "inputs": {"x": "candidate.x", "z": "candidate.z"}},
    },
    "losses": [
        hg.adversarial("d", real={"x": "batch.real", "z": "e"}, fake={"x": "generated", "z": "latent"}, joint=True),
        {"type": "prior", "weight": 0.02},
    ],
}
m = hg.from_dict(spec)
hg.validate(m)
lowered = hg.lower(m)
resolved = resolve_config(lowered)
desc = describe_config(resolved)
lifted = hg.lift(lowered)
hg.explain(m)
assert fingerprint(hg.resolve(lifted)) == fingerprint(resolved)
assert desc["optimizers"]["encoder"]["components"] == ["e"]
assert "torch" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT / "src")],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
