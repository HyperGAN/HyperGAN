"""Numerical operations for applications that own their data and training loop.

Install the joint2 extra for the reproducible Unified v17 control, or the
train extra for current training. Importing this module needs neither.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import Generator, nn

Declaration = Literal["keep"] | tuple[Literal["uniform", "normal", "r2_normal"], float, float]


def version() -> str:
    """Installed numerical backend version, for recording a training run."""
    return metadata.version("particlegan")


def sources_sha256() -> str:
    """Preserve the Python-only source digest used in existing game checkpoints."""
    import particlegan

    root = Path(particlegan.__file__).resolve().parent
    files = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in root.rglob("*.py")}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_source(*, version: str, sha256: str) -> dict[str, str]:
    """Verify the installed backend, including data files, against a release receipt.

    The digest uses package-prefixed POSIX paths. Check the loaded module's
    origin too, so a checkout on PYTHONPATH cannot stand in for the wheel.
    """
    import particlegan

    dist = metadata.distribution("particlegan")
    if dist.version != version:
        raise ValueError(f"Expected ParticleGAN {version}, found {dist.version}")
    root = Path(dist.locate_file("")).resolve()
    package = root / "particlegan"
    if package.is_symlink() or Path(particlegan.__file__).resolve() != package / "__init__.py":
        raise ValueError("Training module is shadowed: particlegan")
    files = {}
    for path in package.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        if path.is_symlink():
            raise ValueError("Backend source verification rejects symlinks")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    actual = hashlib.sha256(encoded).hexdigest()
    if actual != sha256:
        raise ValueError("Training source closure differs for particlegan")
    return {"version": dist.version, "sha256": actual}


def initializer_source() -> dict[str, str | int]:
    """Identify the actual initializer used to construct fresh parameters."""
    from particlegan import init

    path = Path(init.__file__)
    data = path.read_bytes()
    return {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def declaration(spec) -> Declaration | None:
    """Normalize an existing layer declaration to data an application can save."""
    from particlegan import init

    if spec is None:
        return None
    if spec is init.KEEP or (isinstance(spec, str) and spec == "keep"):
        return "keep"
    if isinstance(spec, init.Uniform):
        return ("uniform", spec.low, spec.high)
    if isinstance(spec, init.R2Normal):
        return ("r2_normal", spec.mean, spec.std)
    if isinstance(spec, init.Normal):
        return ("normal", spec.mean, spec.std)
    if isinstance(spec, tuple) and len(spec) == 3 and spec[0] in ("uniform", "normal", "r2_normal"):
        return spec
    raise ValueError("Expected a Uniform, Normal, R2Normal or KEEP declaration")


def declarations(module: nn.Module) -> dict[str, Declaration | None]:
    """Return declarations for trainable parameter names, including missing entries."""
    from particlegan import init

    return {name: declaration(spec) for name, spec in init.declarations(module).items()}


def _distribution(spec, parameter):
    from particlegan import init

    parsed = declaration(spec)
    if parsed == "keep":
        return init.KEEP
    if parsed is None:
        raise ValueError("Missing parameter declaration")
    kind, a, b = parsed
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in (a, b))
            or (b <= a if kind == "uniform" else b <= 0)):
        raise ValueError("Distribution bounds must be finite with positive width/std")
    if kind == "r2_normal" and parameter.ndim != 2:
        raise ValueError("R2Normal requires a 2D particle table")
    return {"uniform": init.Uniform, "normal": init.Normal, "r2_normal": init.R2Normal}[kind](a, b)


@cache
def _holder_type():
    # Register just this private class. Never modify host module policies.
    from particlegan import init
    from torch import nn

    class DeclaredParameters(nn.Module):
        pass

    init.register(DeclaredParameters, lambda module: module.specs)
    return DeclaredParameters


def initialize(
    parameters: Mapping[str, nn.Parameter],
    distributions: Mapping[str, Declaration],
    seeds: Mapping[str, int] | None = None,
    *,
    method: str = "deterministic_orthogonal",
    generators: Mapping[str, Generator] | None = None,
    gain: float = 1.0,
) -> dict[str, str]:
    """Initialize fresh, independently owned parameters in place before building optimizers.

    A declaration is 'keep', ('uniform', low, high), ('normal', mean, std)
    or ('r2_normal', mean, std). Deterministic draws require one seed per
    trainable entry, including explicit keeps. Return declaration strings
    for compatibility with existing initialization receipts.
    """
    from particlegan import init
    from torch import nn

    if not parameters or parameters.keys() != distributions.keys():
        raise ValueError("Provide one distribution per parameter")
    holder = _holder_type()()
    holder.specs = {}
    storage = set()
    names = {}
    for index, (name, parameter) in enumerate(parameters.items()):
        if (not isinstance(name, str) or not name or not isinstance(parameter, nn.Parameter)
                or isinstance(parameter, nn.parameter.UninitializedParameter) or parameter.is_meta
                or not parameter.is_contiguous() or not parameter.is_floating_point()
                or parameter.grad is not None or not parameter.numel()):
            raise ValueError(f"Expected a fresh materialized floating parameter: {name}")
        key = (parameter.device, parameter.untyped_storage().data_ptr())
        if key in storage:
            raise ValueError(f"Duplicate or shared parameter storage: {name}")
        storage.add(key)
        # Internal aliases also support fully qualified caller names containing '.'.
        alias = names[name] = f"p{index}"
        holder.register_parameter(alias, parameter)
        holder.specs[alias] = _distribution(distributions[name], parameter)

    def remap(values):
        if values is None or not values.keys() <= names.keys():
            raise ValueError("Initialization streams must name declared parameters")
        return {names[name]: value for name, value in values.items()}

    if method == "deterministic_orthogonal":
        if generators or gain != 1:
            raise ValueError("Deterministic initialization requires only per-parameter seeds")
        init.deterministic_orthogonal_(holder, strict=True, parameter_seeds=remap(seeds))
    elif method == "sample_distributions_v1":
        if seeds:
            raise ValueError("Sampled initialization requires generators instead of seeds")
        init.initialize_(holder, method=method, parameter_generators=remap(generators or {}),
                         gain=gain, strict=True)
    else:
        raise ValueError(f"Unsupported named-parameter initialization method: {method}")
    return {name: repr(holder.specs[alias]) for name, alias in names.items()}


def initialize_linear(module: nn.Linear, *, method: str, generators: Mapping[str, Generator],
                      gain: float = 1.0) -> None:
    """Apply the named identity or Xavier policy to an owned Linear layer."""
    from particlegan import init

    if method not in ("identity_linear_v1", "xavier_uniform_zero_bias_v1"):
        raise ValueError(f"Unsupported Linear initialization method: {method}")
    init.initialize_(module, method=method, parameter_generators=generators, gain=gain, strict=True)


def recipe(preset: str, **options):
    """Resolve a named recipe and its overrides. Persist its fields in the host checkpoint."""
    from particlegan import get_recipe

    return get_recipe(preset, **options)


def training_components(recipe, network, critic, prior, *, penalty_input_domain="auto", bind_records=True):
    """Construct optimizers, objective, penalty and optional prior regularizer in native order."""
    from particlegan.training import bind_formulation_records

    if penalty_input_domain not in ("auto", "continuous"):
        raise ValueError("Unknown critic penalty input domain")
    opt_g, opt_d = recipe.make_optimizers(network, critic, prior)
    loss = recipe.make_loss()
    options = {} if penalty_input_domain == "auto" else {"input_domain": "continuous"}
    penalty = recipe.make_critic_penalty(opt_d, collect_stats=True, **options)
    spread = recipe.make_prior_regularizer(prior=prior) if prior is not None else None
    if bind_records:
        bind_formulation_records(recipe, opt_d, loss, spread, generator=network)
    return opt_g, opt_d, loss, penalty, spread


def schedule(completed_steps, recipe, optimizers, base_lrs, prior):
    """Apply the resolved schedule once per update at the island's own cursor."""
    from particlegan import scale_learning_rates

    return scale_learning_rates(completed_steps, recipe, optimizers, base_lrs, prior)


def generator_backward(total, optimizer, adversarial):
    """Backpropagate total loss using the adversarial term for constrained optimizers."""
    from particlegan.optim.constraint_geometry import constraint_geometry_backward

    return constraint_geometry_backward(total, optimizer, (adversarial,))


def thermal_restorer(device) -> Callable[[], None]:
    """Return a rollback for the BISPF device channel touched by shadow optimizer loads."""
    from particlegan.bispf import _LAST_THERMAL_SCALE

    missing = object()
    previous = _LAST_THERMAL_SCALE.get(device, missing)

    def restore():
        if previous is missing:
            _LAST_THERMAL_SCALE.pop(device, None)
        else:
            _LAST_THERMAL_SCALE[device] = previous

    return restore


def relativistic_loss():
    """Construct the historical relativistic pair objective."""
    from particlegan import GANLoss

    return GANLoss("relativistic")


def particle_regularizer(*, weight, target_std, eps):
    """Construct the explicit particle spread regularizer."""
    from particlegan import ParticleRegularizer

    return ParticleRegularizer(weight=weight, target_std=target_std, eps=eps)


def gradient_penalty_base():
    """Base type for historical GradientPenalty subclasses preserving constructor compatibility."""
    from particlegan.grad_regularizers import GradientPenalty

    return GradientPenalty


def finite_difference_norm(critic, x, eps):
    """Run a historical finite-difference kernel only when the installed release provides it."""
    from particlegan import grad_regularizers

    kernel = getattr(grad_regularizers, "finite_difference_norm", None)
    if not callable(kernel):
        raise NotImplementedError("This backend has no finite_difference_norm kernel")
    return kernel(critic, x, eps)
