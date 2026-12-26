"""Host-owned models use the same initializers and numerical recipe as native runs."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import tomllib

import pytest
import torch
from torch import nn

import particlegan
from hypergan import backend


def test_components_and_joint2_extras_do_not_replace_the_train_backend():
    from packaging.requirements import Requirement

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]

    def requirements(name):
        return {r.name: r.specifier for r in map(Requirement, extras[name])}

    joint = requirements("joint2")
    assert "0.17.0" in joint["particlegan"] and "0.18.0" not in joint["particlegan"]
    assert "0.16.0" in joint["hndl"]
    assert "cryptography" in joint  # Embedded TLS must work without a system openssl binary.
    components = requirements("components")
    assert "hndl" not in components
    assert (
        "0.17.0" in components["particlegan"]
        and "0.18.0" in components["particlegan"]
        and "0.19.0" in components["particlegan"]
        and "0.20.0" in components["particlegan"]
        and "0.20.1" in components["particlegan"]
    )
    for group in ("train", "all"):
        spec = requirements(group)["particlegan"]
        assert "0.17.0" not in spec
        assert "0.20.0" not in spec
        assert "0.20.1" in spec


def test_historical_kernel_is_only_used_if_provided(monkeypatch):
    from particlegan import grad_regularizers

    monkeypatch.delattr(grad_regularizers, "finite_difference_norm", raising=False)
    args = (object(), object(), 0.05)
    with pytest.raises(NotImplementedError, match="finite_difference_norm"):
        backend.finite_difference_norm(*args)
    monkeypatch.setattr(grad_regularizers, "finite_difference_norm", lambda *values: values, raising=False)
    assert backend.finite_difference_norm(*args) == args


def test_verify_source_binds_version_import_and_data(monkeypatch, tmp_path):
    # Use a miniature installed tree so the test also works in editable environments.
    package = tmp_path / "particlegan"
    package.mkdir()
    path = package / "__init__.py"
    path.write_text("schema = 1\n")
    data = package / "recipe.json"
    data.write_text("{}")
    files = {p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (path, data)}
    expected = dict(version="0.17.0", sha256=hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    dist = tmp_path / "particlegan-0.17.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: particlegan\nVersion: 0.17.0\n")
    installed = metadata.Distribution.at(dist)
    monkeypatch.setattr(backend.metadata, "distribution", lambda name: installed)
    with pytest.raises(ValueError, match="shadowed"):
        backend.verify_source(**expected)
    monkeypatch.setattr(particlegan, "__file__", str(path))
    assert backend.verify_source(**expected) == expected
    with pytest.raises(ValueError, match="Expected ParticleGAN"):
        backend.verify_source(version="0.18.0", sha256=expected["sha256"])
    data.write_text("changed")
    with pytest.raises(ValueError, match="closure"):
        backend.verify_source(**expected)


def test_legacy_python_digest_and_initializer_receipt():
    root = Path(particlegan.__file__).resolve().parent
    files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in root.rglob("*.py")}
    assert backend.sources_sha256() == hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    path = Path(particlegan.init.__file__)
    assert backend.initializer_source() == dict(file=path.name, bytes=path.stat().st_size,
                                                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert backend.version() == metadata.version("particlegan")


def test_scoped_initialization_matches_native_keeps_aliases_and_rng():
    from particlegan import init

    class Native(nn.Module):
        pass

    init.register(Native, {"down": init.Uniform(-0.5, 0.5), "bank": init.R2Normal(), "up": init.KEEP})
    host = Native()
    host.down = nn.Parameter(torch.arange(8.0).reshape(2, 4))
    host.bank = nn.Parameter(torch.zeros(8, 4))
    host.up = nn.Parameter(torch.zeros(4, 2))
    params = {"adapter." + k: nn.Parameter(v.detach().clone()) for k, v in host.named_parameters()}
    seeds = {"down": 11, "bank": 12, "up": 13}
    expected = {k: repr(v) for k, v in init.declarations(host).items()}
    init.deterministic_orthogonal_(host, strict=True, parameter_seeds=seeds)
    rng = torch.get_rng_state()
    original = params.copy()
    receipt = backend.initialize(
        params,
        {"adapter.down": ("uniform", -0.5, 0.5), "adapter.bank": ("r2_normal", 0.0, 1.0), "adapter.up": "keep"},
        {"adapter." + k: v for k, v in seeds.items()},
    )
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in host.named_parameters():
        name = "adapter." + key
        assert params[name] is original[name]
        assert torch.equal(params[name], value)
        assert receipt[name] == expected[key]


def test_invalid_declarations_or_shared_storage_do_not_mutate_parameters():
    a = nn.Parameter(torch.arange(12.0).reshape(3, 4))
    b = nn.Parameter(torch.zeros_like(a))
    before = a.detach().clone()
    parameters = {"a": a, "b": b}
    seeds = {"a": 1, "b": 2}
    specs = {"a": ("normal", 0.0, 1.0), "b": "keep"}
    with pytest.raises(ValueError, match="storage"):
        backend.initialize({"a": a, "b": nn.Parameter(a.detach())}, specs, seeds)
    with pytest.raises(ValueError, match="bounds"):
        backend.initialize(parameters, {**specs, "b": ("uniform", 2.0, 1.0)}, seeds)
    with pytest.raises(ValueError, match="seed"):
        backend.initialize(parameters, specs, {"a": 1})
    assert torch.equal(a, before)
    assert not torch.count_nonzero(b)


def test_sampled_and_linear_policies_preserve_protected_parameters():
    layer = nn.Linear(4, 4)
    assert backend.declarations(layer)["weight"] == ("uniform", -0.5, 0.5)
    backend.initialize_linear(layer, method="identity_linear_v1", generators={})
    stream = torch.Generator().manual_seed(15)
    backend.initialize(dict(layer.named_parameters()), {"weight": "keep", "bias": ("uniform", 0.0, 1.0)},
                       method="sample_distributions_v1", generators={"bias": stream})
    assert torch.equal(layer.weight, torch.eye(4))
    assert torch.count_nonzero(layer.bias) == 4


def test_one_adversarial_update_uses_the_shared_bank_once():
    recipe = backend.recipe("unified_v17", batch_size=2, num_particles=8, z_dim=2, total_steps=2, ema_decay=0.0)
    assert recipe.optimizer_family == "unified_v17_equil"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        network, critic = nn.Linear(2, 2), nn.Linear(2, 1)
        prior = nn.Module()
        prior.z = nn.Parameter(torch.randn(8, 2))
        network.register_parameter("bank", prior.z)
        g, d, loss, penalty, spread = backend.training_components(
            recipe, network, critic, prior, penalty_input_domain="continuous")
        assert sum(p is prior.z for group in g.param_groups for p in group["params"]) == 1
        base = [[group["lr"] for group in opt.param_groups] for opt in (g, d)]
        backend.schedule(0, recipe, (g, d), base, prior)
        before = network.weight.detach().clone()
        real, fake = torch.randn(2, 2), network(prior.z[:2])
        d_loss = loss.d_loss(critic(real), critic(fake.detach())) + penalty(critic, real, fake.detach())
        d_loss.backward()
        d.step()
        critic.requires_grad_(False)
        adversarial = loss.g_loss(critic(fake), critic(real))
        total = adversarial + spread(prior.z)
        g.set_sampled_rows(prior.z, torch.arange(len(prior.z)))
        backend.generator_backward(total, g, adversarial)
        g.step()
        assert d.record.calls == 1
        assert torch.isfinite(network.weight).all() and not torch.equal(before, network.weight)
