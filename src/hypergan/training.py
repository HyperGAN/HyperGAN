"""HyperGAN-owned single-process CPU/CUDA reference loop.

Fixed-runtime recovery is supported; image quality and DDP require separate qualification.
"""
import contextlib
import copy
import hashlib
import importlib
import importlib.metadata
from pathlib import Path
import platform
import random
import inspect
import os
import warnings

import numpy as np

import torch
from particlegan import ParticlePrior, learning_rate_scales
import particlegan.training as _pg_training
from particlegan.training import input_noise_std, output_noise_std


def _resolve_fallback_precision(training_precision):
    if hasattr(training_precision, "training_precision") and not isinstance(training_precision, (str, bool)):
        training_precision = training_precision.training_precision
    if isinstance(training_precision, bool):
        return "bf16_channels_last" if training_precision else "float32"
    return training_precision


def _has_bf16_convolution(module):
    if module is None:
        return False
    return any(
        isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d))
        and max(m.in_channels, m.out_channels) // m.groups > 32
        for m in module.modules()
    )


def _has_bf16_linear(module):
    if module is None:
        return False
    return any(
        (
            isinstance(m, torch.nn.Linear)
            and min(m.in_features, m.out_features) >= 128
            and max(m.in_features, m.out_features) > 128
        )
        or (isinstance(m, torch.nn.MultiheadAttention) and m.embed_dim >= 128)
        for m in module.modules()
    )


def _cuda_bf16_supported_for_module(module):
    if module is None:
        return False
    first_p = next(module.parameters(), None)
    if first_p is None or first_p.device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    with torch.cuda.device(first_p.device):
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))


def _pg_uses_channels_last(module, training_precision="bf16_channels_last"):
    helper = getattr(_pg_training, "uses_channels_last", None)
    if callable(helper):
        return bool(helper(module, training_precision))
    precision = _resolve_fallback_precision(training_precision)
    if precision != "bf16_channels_last" or not _has_bf16_convolution(module):
        return False
    return _cuda_bf16_supported_for_module(module)


def _pg_uses_bf16_autocast(module, training_precision="bf16_channels_last"):
    helper = getattr(_pg_training, "uses_bf16_autocast", None)
    if callable(helper):
        return bool(helper(module, training_precision))
    precision = _resolve_fallback_precision(training_precision)
    if precision != "bf16_channels_last":
        return False
    if not (_has_bf16_convolution(module) or _has_bf16_linear(module)):
        return False
    return _cuda_bf16_supported_for_module(module)


def _pg_configure_bf16_autocast(recipe, module, enabled):
    helper = getattr(_pg_training, "configure_bf16_autocast", None)
    if callable(helper):
        return bool(helper(recipe, module, enabled))
    flag = bool(enabled)
    if module is not None:
        module._particlegan_bf16_autocast = flag
    return flag

from .particlegan_integration import particlegan_recipe, implementation_files
from .recipes import (
    ComponentGraph,
    clear_channels_last_hooks,
    construct,
    execution_device,
    install_channels_last_hooks,
    make_prior,
    move_tensors,
)
from .checkpoints import data_contract
from .numerical_policy import apply_backend_policy, rocm_determinism_guard
from .objective_program import compile_objective_program, run_native_program


class _MetricScalarTransfer:
    """Stage scalar observations with one CUDA stream fence and no GPU kernels.

    Reusable pinned buffers are local to this trainer and grouped by source dtype
    so mixed objectives retain their exact Python-float conversion. Each scalar
    is copied separately, and the host waits once for all of them. CPU fixtures use
    the direct conversion without initializing CUDA or allocating pinned memory.
    """
    def __init__(self, device):
        self.device = device
        self._signature = None
        self._groups = []

    def __call__(self, values):
        if self.device.type != 'cuda':
            return [float(value.detach()) for value in values]
        signature = tuple(value.dtype for value in values)
        if signature != self._signature:
            positions = {}
            for index, dtype in enumerate(signature):
                positions.setdefault(dtype, []).append(index)
            self._groups = []
            for dtype, indexes in positions.items():
                buffer = torch.empty(len(indexes), dtype=dtype, device='cpu', pin_memory=True)
                self._groups.append((indexes, buffer, buffer.unbind()))
            self._signature = signature
        for indexes, buffer, destinations in self._groups:
            for index, destination in zip(indexes, destinations):
                value = values[index].detach()
                if value.device.type == 'cuda' and value.device != self.device:
                    raise ValueError('Metric scalar is on a different CUDA device from its trainer')
                if value.ndim:
                    value = value.reshape(())
                destination.copy_(value, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        result = [None] * len(values)
        for indexes, buffer, _ in self._groups:
            for index, value in zip(indexes, buffer.tolist()):
                result[index] = float(value)
        return result


def _paired_groups(targets, sources):
    """Pair tensors positionally, grouped so one foreach call sees one kind.

    ``zip`` pairs the i-th target with the i-th source; the grouping key is every
    property a foreach fast route requires to be uniform, so mixed device or
    dtype inventories simply produce more groups instead of a silent fallback.
    """
    groups = {}
    for target, source in zip(targets, sources):
        key = (target.device, target.dtype, source.device, source.dtype)
        group = groups.setdefault(key, ([], []))
        group[0].append(target)
        group[1].append(source)
    return list(groups.values())


@torch.no_grad()
def update_ema(average, current, decay):
    """Fused EMA update: ``average`` moves toward ``current`` by ``1 - decay``.

    ``torch._foreach_lerp_``/``torch._foreach_copy_`` evaluate the same element
    math as ``Tensor.lerp_``/``Tensor.copy_`` per tensor, bit for bit, with one
    launch per group of like tensors. Integer buffers such as BatchNorm
    ``num_batches_tracked`` copy unchanged; empty inventories are skipped
    because the foreach operators reject empty tensor lists.
    """
    weight = 1.0 - decay
    for targets, sources in _paired_groups(average.parameters(), current.parameters()):
        torch._foreach_lerp_(targets, sources, weight)
    for targets, sources in _paired_groups(average.buffers(), current.buffers()):
        torch._foreach_copy_(targets, sources)


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown (source import without distribution metadata)"


def _world_size():
    distributed = torch.distributed
    return distributed.get_world_size() if distributed.is_available() and distributed.is_initialized() else 1


def runtime_info(device='cpu'):
    """The numerical runtime of this process, read when called.

    ``threads`` is the current intra-op thread count, so callers read it after
    pinning threads for training. Models and the prior are built in the default
    dtype, which ``dtype`` names without the ``torch.`` prefix.
    """
    device = execution_device(device)
    default_dtype = torch.get_default_dtype()
    result = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "platform": platform.system(), "machine": platform.machine(), "threads": torch.get_num_threads(), "particlegan": _version("particlegan"), "hypergan": _version("hypergan"), "hndl": _version("hndl"), "device": str(device), "dtype": str(default_dtype).removeprefix("torch."), "world_size": _world_size(), "default_dtype": str(default_dtype), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        is_rocm = getattr(torch.version, 'hip', None) is not None
        cuda_info = {'version': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'name': properties.name, 'capability': list(torch.cuda.get_device_capability(device)),
            'uuid': str(getattr(properties, 'uuid', 'unavailable')),
            'visible_devices': [str(getattr(torch.cuda.get_device_properties(index), 'uuid', 'unavailable')) for index in range(torch.cuda.device_count())],
            'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'matmul_precision': torch.get_float32_matmul_precision(),
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32}
        if is_rocm:
            if cuda_info['uuid'] in ('None', ''):
                cuda_info['uuid'] = 'unavailable'
            cuda_info['visible_devices'] = [
                'unavailable' if d in ('None', '') else d
                for d in cuda_info['visible_devices']
            ]
            cuda_info['hip'] = str(torch.version.hip)
            gcn_arch = getattr(properties, 'gcnArchName', None)
            cuda_info['gcnArchName'] = str(gcn_arch) if gcn_arch not in (None, '', 'None') else 'unavailable'
        result['cuda'] = cuda_info
    return result


def _distribution_commit(name):
    """The VCS commit an installer recorded for a distribution (PEP 610), else None."""
    import json
    try:
        record = json.loads(importlib.metadata.distribution(name).read_text("direct_url.json") or "null")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None
    vcs = record.get("vcs_info") if isinstance(record, dict) else None
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    return commit if isinstance(commit, str) else None


def source_info(config=None):
    """Installed sources: the ParticleGAN release and recipe preset, and HyperGAN's revision."""
    from .provenance import hypergan_source
    recipe = (config or {}).get('recipe') or {}
    result = {"integration_reference": {"repository": "https://github.com/HyperGAN/ParticleGAN", "version": _version("particlegan"), "preset": recipe.get('name')},
              "particlegan_distribution_version": _version("particlegan"), "particlegan_distribution_commit": _distribution_commit("particlegan"), **hypergan_source()}
    result["distribution_records"] = {}
    for name in ("hypergan", "particlegan", "hndl"):
        try:
            distribution = importlib.metadata.distribution(name)
            record = distribution.read_text("RECORD")
            result["distribution_records"][name] = {"record_sha256": hashlib.sha256(record.encode()).hexdigest() if record else None}
        except importlib.metadata.PackageNotFoundError:
            result["distribution_records"][name] = None
    return result


_CAPTURE_GUARDS = ('_accelerator_graph_capture_health_check', '_cuda_graph_capture_health_check')


def _skip_cpu_capture_guard(optimizer):
    """Skip the graph-capture guard of an Adam optimizer whose parameters are all on the CPU.

    CPU parameters cannot be CUDA-graph captured, yet torch 2.14's generic guard
    queries the accelerator even for an entirely CPU optimizer, which initializes
    a GPU. The guard is replaced on the instance only: the optimizer keeps its
    class, because ParticleGAN validates exact optimizer types. Optimizers with
    any accelerator parameter keep torch's guard.
    """
    if not isinstance(optimizer, torch.optim.Adam):
        return optimizer
    if all(parameter.device.type == 'cpu' for group in optimizer.param_groups for parameter in group['params']):
        for guard in _CAPTURE_GUARDS:
            if hasattr(optimizer, guard) and guard not in optimizer.__dict__:
                setattr(optimizer, guard, lambda: None)
    return optimizer


# Fresh orthogonal initialization seeds. The prior uses `seed + 2`; component
# `index` (in graph order) uses `seed + index` for the first two components and
# skips the prior's offset after that, so no two networks share a seed.
PRIOR_INIT_SEED_OFFSET = 2


def component_init_seed(seed, index):
    """Initialization seed of the component at position `index` in the graph."""
    return seed + index if index < PRIOR_INIT_SEED_OFFSET else seed + index + 1


def initialize_fresh_parameters(graph, seed):
    """Public deterministic initialization, preserving loaded HNDL checkpoints.

    Each component gets its own seed (`component_init_seed`). A trainable
    pretrained trunk is still loaded state. Temporarily excluding its
    parameters from initialization preserves values without changing its
    permanent fine-tuning policy or detaching future forwards.
    """
    from hndl.operators.pretrained import Pretrained
    from particlegan.init import deterministic_orthogonal_
    loaded = {id(parameter): parameter for module in graph.modules()
              if isinstance(module, Pretrained) for parameter in module.parameters()}
    flags = {key: parameter.requires_grad for key, parameter in loaded.items()}
    try:
        for parameter in loaded.values():
            parameter.requires_grad_(False)
        for index, model in enumerate(graph.models.values()):
            deterministic_orthogonal_(model, seed=component_init_seed(seed, index))
    finally:
        for key, parameter in loaded.items():
            parameter.requires_grad_(flags[key])


class ScoredCritic(torch.nn.Module):
    """``score(critic, x)`` as a module whose only child is ``critic``.

    The ParticleGAN critic penalty evaluates the EMA critic by swapping this
    child, so candidate routing, conditioning and input noise are the same for
    the live critic and its EMA. ``bf16`` mirrors ``particlegan.training.InputNoise.bf16``
    so critic penalties know BF16 autocast is active and can toggle it cleanly.
    """
    def __init__(self, critic, score, *, bf16=False):
        super().__init__()
        self.critic = critic
        self.score = score
        self.bf16 = bool(bf16)

    def forward(self, candidate, *condition, **condition_kwargs):
        if condition or condition_kwargs:
            return self.score(self.critic, candidate, *condition, **condition_kwargs)
        return self.score(self.critic, candidate)


def with_noise(value, std, generator):
    """``value + std * eps`` from ``generator``; no draw when ``std`` is zero."""
    if std == 0:
        return value
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            return value
        return value + std * torch.randn(value.shape, generator=generator, device=value.device, dtype=value.dtype)
    if isinstance(value, dict):
        return {key: with_noise(value[key], std, generator) for key in sorted(value)}
    if isinstance(value, tuple):
        items = tuple(with_noise(item, std, generator) for item in value)
        return type(value)(*items) if hasattr(value, '_fields') else items
    if isinstance(value, list):
        return [with_noise(item, std, generator) for item in value]
    return value


def schedule_learning_rates(trainer, completed_steps):
    """Set every group's LR for the next update; return the network multiplier.

    Generator and critic groups follow the network schedule and the prior
    group the prior schedule of ``particlegan.learning_rate_scales``. The
    critic penalty's handover reads the critic LR this sets.
    """
    network, prior = learning_rate_scales(completed_steps, trainer.recipe)
    for optimizer, rates, roles in zip(trainer.optimizers, trainer.base_lrs, trainer.lr_roles):
        for group, rate, role in zip(optimizer.param_groups, rates, roles):
            group['lr'] = rate * (prior if role == 'prior' else network)
    return network


def noise_levels(trainer, completed_steps):
    """(critic input, generator output) noise std for the next update."""
    return input_noise_std(trainer.recipe, completed_steps), output_noise_std(trainer.recipe, completed_steps)


# The penalty stream is reserved for dependency use; input
# and output noise draw from their own stream.
NOISE_SEED_OFFSET = 5

# Emit a once-per-run warning if a secant-probed formulation completes this many
# consecutive initial training captures with zero successful generator probe recordings.
GENERATOR_PROBE_SILENT_WARN_STEPS = 10


def _has_fwad_tangent(value):
    import torch.autograd.forward_ad as fwAD

    if isinstance(value, torch.Tensor):
        return fwAD.unpack_dual(value).tangent is not None
    if isinstance(value, (tuple, list)):
        return any(_has_fwad_tangent(item) for item in value)
    if isinstance(value, dict):
        return any(_has_fwad_tangent(item) for item in value.values())
    return False


def _describe_probe_failure(raw_output, probe_output):
    from .recipes import _find_probe_leaf_paths

    if isinstance(raw_output, (tuple, list, dict)) and probe_output is None:
        if _find_probe_leaf_paths(raw_output, require_grad=False):
            return (
                f"output {type(raw_output).__name__} contains only detached or "
                "non-trainable tensors (requires_grad=False)"
            )
        return (
            f"output {type(raw_output).__name__} contains no trainable "
            "floating-point tensor with ndim >= 2"
        )
    if isinstance(probe_output, torch.Tensor):
        if not probe_output.is_floating_point():
            return f"output dtype {probe_output.dtype} is not floating-point"
        if not probe_output.requires_grad:
            return "output tensor has requires_grad=False (detached or non-trainable path)"
        if probe_output.ndim < 2 or probe_output.shape[0] < 1:
            return f"output shape {tuple(probe_output.shape)} does not have ndim >= 2 and batch >= 1"
        return "record_probe rejected the captured output"
    return f"output has unsupported type {type(raw_output).__name__}"


class ReferenceTrainer:
    """Small inspectable state machine; future distributed strategies wrap this contract."""
    def __init__(self, config):
        apply_backend_policy(config)
        self.device = execution_device(config['training']['device'])
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                self._initialize(config)
        else:
            self._initialize(config)

    def _initialize(self, config):
        self.config = config
        settings = config["training"]
        torch.manual_seed(settings["seed"])
        random.seed(settings["seed"])
        np.random.seed(settings["seed"] % (2 ** 32))
        self.graph = ComponentGraph(config["components"]).float().to(self.device)
        self.prior = make_prior(config["prior"], device=self.device).float()
        if settings['initialization'] == 'deterministic_orthogonal':
            initialize_fresh_parameters(self.graph, settings['seed'])
            from particlegan.init import deterministic_orthogonal_
            deterministic_orthogonal_(self.prior, seed=settings['seed'] + PRIOR_INIT_SEED_OFFSET)
        self.data = construct(config["data"])
        self.recipe = particlegan_recipe(config)
        # Apply training-precision memory format (channels_last) and BF16 flags
        # before creating EMA copies and optimizers so master weights remain FP32,
        # ema_graph matches layout for fused _foreach_lerp_, and optimizer state
        # inherits the active memory format.
        self._configure_training_precision()
        # Recipe-owned freezing/reference moments happen before optimizers and
        # EMA copies; persistent reference buffers then travel with prior state.
        if config.get('recipe'):
            self.recipe.apply_prior_policy(self.prior)
        self.gan = self.recipe.make_loss()
        self.spread = self.recipe.make_prior_regularizer(prior=self.prior)
        if self.spread is not None and getattr(self.spread, '_bound_device', None) is None:
            self.spread._bound_device = self.device
        self.objectives = [construct(term) for term in config["objectives"]]
        for objective in self.objectives:
            if isinstance(objective, torch.nn.Module):
                objective.to(self.device)
        if any(isinstance(term, torch.nn.Module) and any(p.requires_grad for p in term.parameters()) for term in self.objectives):
            raise ValueError("Objective constructors must not own trainable parameters; declare trainable transforms as components and bind their outputs into an objective")
        if any(isinstance(term, torch.nn.Module) and list(term.buffers()) for term in self.objectives):
            raise ValueError("Stateful objective buffers are not supported by this reference loop; declare stateful transforms as components")
        opt = config["optimizer"]
        optimizer_options = ({'fused': True} if opt['implementation'] == 'torch_fused_adam'
                             and self.recipe.optimizer_family in ('formulation', 'adam') else {})
        names = ["discriminator", *(term["component"] for term in config.get("adversarial_terms", ()))]
        names = list(dict.fromkeys(names))
        if config.get('recipe'):
            # Recipe hooks attach to the network that actually scores the pair.
            critics = {name: self.graph.models[name] for name in names}
        else:
            # Preserve the shared optimizer, anchor and parameter order of legacy recipes.
            critics = {"discriminator": torch.nn.ModuleDict({name: self.graph.models[name] for name in names})}
        self.critic = critics["discriminator"]
        self.critic_optimizers = {}
        losses = {}
        owned_parameters = set()
        for name, module in critics.items():
            parameters = {id(p) for p in module.parameters() if p.requires_grad}
            if owned_parameters.intersection(parameters):
                raise ValueError("Independent critic networks cannot share trainable parameters")
            owned_parameters.update(parameters)
            ema_critic = copy.deepcopy(module).eval() if config["gradient_penalty"]["anchor_weight"] else None
            optimizer = self.recipe.make_critic_optimizer(module, ema_critic=ema_critic, **optimizer_options)
            self.critic_optimizers[name] = _skip_cpu_capture_guard(optimizer)
            losses[name] = self.gan if name == "discriminator" else self.recipe.make_loss()
        self.opt_d = self.critic_optimizers["discriminator"]
        if not config.get('recipe') and getattr(self.opt_d, 'anchor', None) is not None:
            self.opt_d.anchor.decay = config['gradient_penalty']['anchor_decay']
        self.penalty = self.recipe.make_critic_penalty(self.opt_d)

        def extra_term(spec):
            name = spec["component"] if config.get("recipe") else "discriminator"
            penalty = None
            if spec["penalty"]:
                penalty = self.recipe.make_critic_penalty(self.critic_optimizers[name], coeff=spec["penalty_coeff"])
            return losses[name], penalty

        self.program = compile_objective_program(
            self.graph, self.prior, config, self.objectives, self.gan, self.penalty, self.spread, extra_term)
        groups = [{"params": list(self.program.generator_parameters), "lr": opt["lr"]}]
        if config.get('recipe') or self.program.encoder_parameters:
            groups[0]['role'] = 'generator'
        if self.program.encoder_parameters:
            groups.append({"params": list(self.program.encoder_parameters), "lr": opt["lr"], "role": "encoder"})
        if self.program.prior_parameters:
            groups.append({"params": list(self.program.prior_parameters), "lr": opt["lr"] * opt["prior_lr_mult"], "betas": tuple(opt["prior_betas"])})
            if config.get('recipe') or self.program.encoder_parameters:
                groups[-1]['role'] = 'prior'
            if self.recipe.prior_eps is not None:
                groups[-1]['eps'] = self.recipe.prior_eps
        # Latent damping acts on a plain particle table alone in its group.
        table = getattr(self.prior, "z", None)
        latent_table = table if (type(self.prior) is ParticlePrior and table.requires_grad
                                 and self.program.prior_parameters == (table,)) else None
        critic_names = set(names)
        self._generator_layout_modules = tuple(
            model for name, model in self.graph.models.items() if name not in critic_names
        )
        self.opt_g = _skip_cpu_capture_guard(self.recipe.make_generator_optimizer(
            groups, modules=self._generator_layout_modules, latent_table=latent_table, **optimizer_options))
        for name, optimizer in self.critic_optimizers.items():
            self._bind_critic_record(optimizer, losses[name], primary=name == "discriminator")
        from .particlegan_runtime import MultiCriticThermalCoordinator
        self.thermal_coordinator = MultiCriticThermalCoordinator(self.critic_optimizers)
        prior_ids = {id(parameter) for parameter in self.program.prior_parameters}
        self.lr_roles = [[group.get('role', 'prior' if all(id(parameter) in prior_ids for parameter in group['params']) else 'generator')
                          for group in self.opt_g.param_groups]]
        self.lr_roles.extend(['critic'] * len(optimizer.param_groups) for optimizer in self.critic_optimizers.values())
        self.base_lrs = [[g["lr"] for g in optimizer.param_groups] for optimizer in self.optimizers]
        self.ema_graph = copy.deepcopy(self.graph).eval().requires_grad_(False)
        self.ema_graph._probe_hook = None
        self.ema_graph._bf16_components = frozenset()
        self.ema_graph._channels_last_components = frozenset()
        self.ema_graph._training_bf16_active = False
        for model in self.ema_graph.models.values():
            model._hypergan_bf16_autocast = False
            model._hypergan_channels_last = False
            clear_channels_last_hooks(model)
            _pg_configure_bf16_autocast(self.recipe, model, False)
        self.ema_prior = copy.deepcopy(self.prior).eval().requires_grad_(False)
        data_device = self.device if settings['data_rng_device'] == 'execution' else 'cpu'
        self.streams = {"data": torch.Generator(device=data_device).manual_seed(settings["seed"] + settings['data_seed_offset']), "prior": torch.Generator(device=self.device).manual_seed(settings["seed"] + settings['prior_seed_offset']), "penalty": torch.Generator(device=self.device).manual_seed(settings["seed"] + 3),
                        "noise": torch.Generator(device=self.device).manual_seed(settings["seed"] + NOISE_SEED_OFFSET)}
        self.step = 0
        self._metric_transfer = _MetricScalarTransfer(self.device)
        self._unscale_scalars = {}

    def _configure_training_precision(self):
        precision = getattr(
            self.recipe,
            'training_precision',
            self.config['training'].get('precision', 'float32'),
        )
        bf16_names = set()
        nhwc_names = set()
        for name, module in self.graph.models.items():
            use_nhwc = bool(self.device.type == 'cuda' and _pg_uses_channels_last(module, precision))
            use_bf16 = bool(self.device.type == 'cuda' and _pg_uses_bf16_autocast(module, precision))
            if use_nhwc:
                module.to(memory_format=torch.channels_last)
                nhwc_names.add(name)
            if use_bf16:
                bf16_names.add(name)
            module._hypergan_bf16_autocast = use_bf16
            module._hypergan_channels_last = use_nhwc
            if use_nhwc:
                install_channels_last_hooks(module)
            _pg_configure_bf16_autocast(self.recipe, module, use_bf16)
        self.graph._bf16_components = frozenset(bf16_names)
        self.graph._channels_last_components = frozenset(nhwc_names)
        self.graph._training_bf16_active = False
        self._in_training_step = False
        critic_names = {'discriminator', *(term['component'] for term in self.config.get('adversarial_terms', ()))}
        self._bf16_generator = any(name in bf16_names for name in self.graph.models if name not in critic_names)
        self._bf16_critics = frozenset(name for name in critic_names if name in bf16_names)

    @contextlib.contextmanager
    def _training_step_precision(self):
        prev_step = self._in_training_step
        prev_graph = self.graph._training_bf16_active
        self._in_training_step = True
        self.graph._training_bf16_active = bool(self.graph._bf16_components)
        try:
            yield
        finally:
            self._in_training_step = prev_step
            self.graph._training_bf16_active = prev_graph

    @property
    def optimizers(self):
        """Checkpoint and schedule order: generator/prior, then critics in declaration order."""
        return (self.opt_g, *self.critic_optimizers.values())

    def _bind_critic_record(self, optimizer, loss, *, primary):
        record = getattr(optimizer, 'record', None)
        if record is None:
            return
        # ParticleGAN's shared generator optimizer and prior read one record.
        # Bind those once to the first critic, and every loss to its own critic.
        # When multiple critics own thermal step records, self.thermal_coordinator
        # enforces the coupled_max policy (shared s_shared = max_i s_i) so relative
        # generator/prior weights cannot silently drift between critics.
        shared = (self.spread, self.opt_g, self.prior) if primary else ()
        formulation = getattr(self.recipe, 'effective_critic_formulation', None)
        if formulation == 'bispf':
            from particlegan.bispf import bind_thermal_source
            bind_thermal_source(record, loss, self.spread if primary else None)
        elif formulation in ('unified_v22', 'unified_v21', 'unified_v20', 'unified_v19', 'unified_v18', 'unified_v17', 'unified_v16', 'unified_v15', 'unified_v11', 'unified_v4', 'r4_autograd_critic', 'unified', 'empf'):
            record_probe = None
            collect_scalar_geometries = None
            if formulation == 'unified_v22':
                import particlegan._unified_v22 as v22
                bind = v22.bind_unified_v22_record
                collect_conv_layouts = v22.collect_conv_layouts
                collect_scalar_geometries = getattr(v22, 'collect_scalar_geometries', None)
                record_probe = getattr(v22, 'record_unified_v22_generator_probe', None)
                attrs = ('_unified_v22_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v22._attach_unified_v22_critic_hook(critic_mod, record)
                if critic_mod is not None and hasattr(optimizer, '_conv_layouts'):
                    optimizer._conv_layouts.update(collect_conv_layouts((critic_mod,)))
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v21':
                import particlegan._unified_v21 as v21
                bind = v21.bind_unified_v21_record
                collect_conv_layouts = v21.collect_conv_layouts
                collect_scalar_geometries = getattr(v21, 'collect_scalar_geometries', None)
                record_probe = getattr(v21, 'record_unified_v21_generator_probe', None)
                attrs = ('_unified_v21_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v21._attach_unified_v21_critic_hook(critic_mod, record)
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v20':
                import particlegan._unified_v20 as v20
                bind = v20.bind_unified_v20_record
                collect_conv_layouts = v20.collect_conv_layouts
                collect_scalar_geometries = getattr(v20, 'collect_scalar_geometries', None)
                record_probe = getattr(v20, 'record_unified_v20_generator_probe', None)
                attrs = ('_unified_v20_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v20._attach_unified_v20_critic_hook(critic_mod, record)
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v19':
                import particlegan._unified_v19 as v19
                bind = v19.bind_unified_v19_record
                collect_conv_layouts = v19.collect_conv_layouts
                collect_scalar_geometries = getattr(v19, 'collect_scalar_geometries', None)
                record_probe = getattr(v19, 'record_unified_v19_generator_probe', None)
                attrs = ('_unified_v19_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v19._attach_unified_v19_critic_hook(critic_mod, record)
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v18':
                import particlegan._unified_v18 as v18
                bind = v18.bind_unified_v18_record
                collect_conv_layouts = v18.collect_conv_layouts
                collect_scalar_geometries = getattr(v18, 'collect_scalar_geometries', None)
                record_probe = getattr(v18, 'record_unified_v18_generator_probe', None)
                attrs = ('_unified_v18_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v18._attach_unified_v18_critic_hook(critic_mod, record)
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v17':
                import particlegan._unified_v17 as v17
                bind = v17.bind_unified_v17_record
                collect_conv_layouts = v17.collect_conv_layouts
                collect_scalar_geometries = getattr(v17, 'collect_scalar_geometries', None)
                record_probe = getattr(v17, 'record_unified_v17_generator_probe', None)
                attrs = ('_unified_v17_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                critic_mod = getattr(optimizer, 'critic', None)
                v17._attach_unified_v17_critic_hook(critic_mod, record)
                if collect_scalar_geometries is not None and critic_mod is not None and hasattr(optimizer, '_scalar_geometries'):
                    optimizer._scalar_geometries.update(collect_scalar_geometries((critic_mod,)))
            elif formulation == 'unified_v16':
                import particlegan._unified_v16 as v16
                bind = v16.bind_unified_v16_record
                collect_conv_layouts = v16.collect_conv_layouts
                record_probe = getattr(v16, 'record_unified_v16_generator_probe', None)
                attrs = ('_unified_v16_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                v16._attach_unified_v16_critic_hook(getattr(optimizer, 'critic', None), record)
            elif formulation == 'unified_v15':
                import particlegan._unified_v15 as v15
                bind = v15.bind_unified_v15_record
                collect_conv_layouts = v15.collect_conv_layouts
                record_probe = getattr(v15, 'record_unified_v15_generator_probe', None)
                attrs = ('_unified_v15_record', '_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
                v15._attach_unified_v15_critic_hook(getattr(optimizer, 'critic', None), record)
            elif formulation == 'unified_v11':
                import particlegan.unified_v11 as v11
                bind = v11.bind_unified_v11_record
                collect_conv_layouts = v11.collect_conv_layouts
                record_probe = getattr(v11, 'record_unified_v11_generator_probe', None)
                attrs = ('_unified_v11_record', '_unified_record', '_t1c_record', '_t2_record')
            elif formulation in ('unified_v4', 'r4_autograd_critic'):
                from particlegan.unified_v4 import (
                    bind_unified_v4_record as bind,
                    collect_conv_layouts,
                )
                attrs = ('_unified_v4_record', '_unified_record', '_t1c_record', '_t2_record')
            elif formulation == 'unified':
                from particlegan.unified import bind_unified_record as bind
                attrs = ('_unified_record', '_t1c_record', '_t2_record')
            else:
                from particlegan.empf import bind_empf_record as bind
                attrs = ('_empf_record',)
            bind(record, loss, optimizer, *shared)
            for attr in attrs:
                setattr(optimizer, attr, record)
                if primary:
                    setattr(self.opt_g, attr, record)
                    if attr != '_t2_record':
                        setattr(self.prior, attr, record)
            if primary and formulation in ('unified_v22', 'unified_v21', 'unified_v20', 'unified_v19', 'unified_v18', 'unified_v17', 'unified_v16', 'unified_v15', 'unified_v11', 'unified_v4', 'r4_autograd_critic'):
                if hasattr(self.opt_g, '_conv_layouts'):
                    self.opt_g._conv_layouts.update(collect_conv_layouts(self._generator_layout_modules))
                if collect_scalar_geometries is not None and hasattr(self.opt_g, '_scalar_geometries'):
                    self.opt_g._scalar_geometries.update(collect_scalar_geometries(self._generator_layout_modules))
                self._bind_generator_probe(record, record_probe=record_probe)
        elif formulation == 'axiom':
            from particlegan.axiom import (
                _attach_axiom_critic_hook,
                bind_axiom_record,
                collect_conv_layouts,
            )
            from particlegan._axiom.state import _axiom_generator_hook

            bind_axiom_record(record, loss, optimizer, *shared)
            _attach_axiom_critic_hook(getattr(optimizer, 'critic', None), record)
            if primary:
                if self.spread is not None and hasattr(self.spread, 'axiom_record'):
                    self.spread.axiom_record = record
                if hasattr(self.opt_g, 'bind_module_layouts'):
                    self.opt_g.bind_module_layouts(self._generator_layout_modules)
                elif hasattr(self.opt_g, '_conv_layouts'):
                    self.opt_g._conv_layouts.update(collect_conv_layouts(self._generator_layout_modules))

                def _record_axiom_probe(probe_module, p_args, p_kwargs, output, _rec, **_kw):
                    if (
                        isinstance(output, torch.Tensor)
                        and output.is_floating_point()
                        and output.requires_grad
                        and output.ndim >= 2
                        and output.shape[0] >= 1
                        and (1024 // max(1, int(output[0].numel()))) < 4
                    ):
                        # Axiom intentionally skips generator secant probing above 256 elements/sample.
                        return None
                    prev = getattr(_rec, '_g_probe_cache', None)
                    _axiom_generator_hook(probe_module, p_args, p_kwargs, output)
                    curr = getattr(_rec, '_g_probe_cache', None)
                    return curr is not None and curr is not prev

                self._bind_generator_probe(record, record_probe=_record_axiom_probe)
        elif (formulation == 'rhbi' or getattr(self.recipe, 'rhbi_weight', 0) > 0
              or getattr(self.recipe, 'rhbi_critic_weight', 0) > 0):
            from particlegan.rhbi import bind_rhbi_record
            bind_rhbi_record(record, loss, optimizer, *shared[:2])

    def _is_valid_probe_path(self, output_path):
        if not isinstance(output_path, str) or not output_path:
            return False
        if output_path == 'generated' or output_path.startswith('generated.'):
            return 'generator' in self.graph.specs
        if output_path.startswith('components.'):
            parts = output_path.split('.')
            return len(parts) >= 2 and parts[1] in self.graph.specs
        return False

    def _is_trainable_root_path(self, output_path):
        if not self._is_valid_probe_path(output_path):
            return False
        root = (
            'generator'
            if (output_path == 'generated' or output_path.startswith('generated.'))
            else output_path.split('.', 2)[1]
        )
        spec = self.graph.specs[root]
        if spec.get('freeze_parameters', False) or not spec.get('trainable', True):
            return False
        target = spec.get('reuse')
        if target is not None:
            target_spec = self.graph.specs.get(target, {})
            if target_spec.get('freeze_parameters', False) or not target_spec.get('trainable', True):
                return False
        return True

    def _select_generator_probe_target(self, allowed_gen_ids):
        """Select the trainable generator output path and probe module for secant probing.

        Prioritizes the compiled adversarial ``fake`` binding (active generator terms
        first, then remaining adversarial terms) so non-trainable preview components on
        ``sampling.generated`` never shadow the trainable generator output. Falls back
        to ``sampling.generated`` (preferring directly trainable roots) and
        ``'generated'`` only when no adversarial ``fake`` path yields trainable
        generator parameters.
        """
        terms = getattr(self.program, 'adversarial_terms', ()) or ()
        has_joint = any(getattr(term, 'joint', False) for term in terms)

        def _iter_probe_paths(path):
            if isinstance(path, str):
                yield path
            elif isinstance(path, tuple):
                for _, target in path:
                    if isinstance(target, str):
                        yield target

        active_fake_paths = [
            target
            for term in terms
            if getattr(term, 'generator_weight', 0.0) != 0.0
            for target in _iter_probe_paths(term.generator_phase.fake.path)
        ]
        inactive_fake_paths = [
            target
            for term in terms
            if getattr(term, 'generator_weight', 0.0) == 0.0
            for target in _iter_probe_paths(term.generator_phase.fake.path)
        ]
        sampling_path = self.config.get('sampling', {}).get('generated')

        candidates = []
        seen = set()

        def add_candidate(path):
            if path and path not in seen and self._is_valid_probe_path(path):
                seen.add(path)
                candidates.append(path)

        if has_joint:
            # Joint BiGAN fake paths may wrap [G(z), z] or dict ports; probe the
            # direct generator output first so constant z does not dilute secant norms.
            add_candidate('generated')
            if sampling_path and self._is_trainable_root_path(sampling_path):
                add_candidate(sampling_path)
            for path in active_fake_paths:
                add_candidate(path)
            for path in inactive_fake_paths:
                add_candidate(path)
            if sampling_path:
                add_candidate(sampling_path)
        else:
            for path in active_fake_paths:
                add_candidate(path)
            for path in inactive_fake_paths:
                add_candidate(path)
            if sampling_path and self._is_trainable_root_path(sampling_path):
                add_candidate(sampling_path)
            add_candidate('generated')
            if sampling_path:
                add_candidate(sampling_path)

        fallback = None
        for path in candidates:
            probe_module = self.graph.build_generator_probe(path, prior=self.prior)
            probe_params = probe_module.trainable_parameters(allowed_param_ids=allowed_gen_ids)
            if fallback is None:
                fallback = (path, probe_module, probe_params)
            if probe_params and any(p.requires_grad for p in probe_params):
                return path, probe_module, probe_params

        if fallback is not None:
            return fallback
        output_path = sampling_path or 'generated'
        probe_module = self.graph.build_generator_probe(output_path, prior=self.prior)
        probe_params = probe_module.trainable_parameters(allowed_param_ids=allowed_gen_ids)
        return output_path, probe_module, probe_params

    def _bind_generator_probe(self, record, *, record_probe=None):
        """Attach a full-graph generator secant probe for the trainable adversarial fake output."""
        from .recipes import _eval_probe_with_preserved_state, _select_probe_leaf_paths

        allowed_gen_ids = {id(p) for p in self.program.generator_parameters}
        output_path, probe_module, probe_params = self._select_generator_probe_target(allowed_gen_ids)
        formulation = getattr(self.recipe, 'effective_critic_formulation', None)
        if hasattr(self.opt_g, 'set_generator_probe_parameters'):
            self.opt_g.set_generator_probe_parameters(probe_params)
        elif hasattr(self.opt_g, '_gen_param_ids'):
            self.opt_g._gen_param_ids = {id(p) for p in probe_params}
        has_bn = any(
            isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd))
            for m in probe_module.modules()
        )
        probe_module._unified_v22_record = record
        probe_module._unified_v22_gen_has_bn = has_bn
        probe_module._unified_v21_record = record
        probe_module._unified_v21_gen_has_bn = has_bn
        probe_module._unified_v20_record = record
        probe_module._unified_v20_gen_has_bn = has_bn
        probe_module._unified_v19_record = record
        probe_module._unified_v19_gen_has_bn = has_bn
        probe_module._unified_v18_record = record
        probe_module._unified_v18_gen_has_bn = has_bn
        probe_module._unified_v17_record = record
        probe_module._unified_v17_gen_has_bn = has_bn
        probe_module._unified_v16_record = record
        probe_module._unified_v16_gen_has_bn = has_bn
        probe_module._unified_v15_record = record
        probe_module._unified_v15_gen_has_bn = has_bn
        probe_module._unified_v11_record = record
        probe_module._unified_v11_gen_has_bn = has_bn
        if formulation == 'axiom':
            from particlegan._axiom.state import _MOD_BN, set_module_record
            set_module_record(probe_module, record)
            _MOD_BN[probe_module] = has_bn
        probe_bf16 = any(name in self.graph._bf16_components for name in probe_module._components)
        probe_module._hypergan_bf16_autocast = probe_bf16
        _pg_configure_bf16_autocast(self.recipe, probe_module, probe_bf16)
        self._generator_probe = probe_module
        self._generator_probe_params = probe_params
        self._generator_probe_path = output_path
        self._generator_probe_recorded = 0
        self._generator_probe_missed = 0
        self._generator_probe_warned = False
        warn_after = max(1, int(GENERATOR_PROBE_SILENT_WARN_STEPS))

        def _record_probe_miss(reason):
            self._generator_probe_missed += 1
            if (
                self._generator_probe_recorded == 0
                and not self._generator_probe_warned
                and self._generator_probe_missed >= warn_after
            ):
                self._generator_probe_warned = True
                warnings.warn(
                    f"Generator secant probe for formulation {formulation!r} bound to {output_path!r} "
                    f"failed to record across {self._generator_probe_missed} consecutive training step(s) "
                    f"({reason}); generator function-space trust-band damping will remain inactive. "
                    "Ensure the adversarial fake output resolves to a differentiable floating-point tensor "
                    "with shape [B, ...] and requires_grad=True.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        def _slice_fallback(val, b_full, b_probe):
            if isinstance(val, torch.Tensor):
                if val.ndim >= 1 and val.shape[0] == b_full:
                    return val.detach()[:b_probe]
                return val.detach()
            if isinstance(val, dict):
                return {k: _slice_fallback(v, b_full, b_probe) for k, v in val.items()}
            if isinstance(val, tuple):
                return tuple(_slice_fallback(v, b_full, b_probe) for v in val)
            if isinstance(val, list):
                return [_slice_fallback(v, b_full, b_probe) for v in val]
            return val

        def _capture(latent, batch, context, prior):
            del prior
            if (
                not torch.is_grad_enabled()
                or getattr(record, '_in_probe', False)
                or getattr(record, '_in_penalty', False)
                or getattr(record, '_in_protected_probe', False)
                or not getattr(record, '_enable_secant_probe', True)
            ):
                return
            in_training = (
                probe_module.has_training_component()
                if probe_params
                else any(m.training for m in self.graph.models.values())
            )
            if not in_training:
                return
            if not probe_params or not any(p.requires_grad for p in probe_params):
                _record_probe_miss("no trainable generator parameters feed this output path")
                return
            output = self.graph.resolve(output_path, context)
            if _has_fwad_tangent(output):
                return
            if isinstance(output, torch.Tensor):
                probe_out = output
            elif isinstance(output, (tuple, list, dict)):
                leaf_paths = _select_probe_leaf_paths(output)
                if not leaf_paths:
                    _record_probe_miss(_describe_probe_failure(output, None))
                    return
                probe_module.set_output_leaf_paths(leaf_paths)
                probe_out = probe_module.extract_output(output)
            else:
                probe_out = output
            p_args, p_kwargs = probe_module.capture_inputs(latent, batch, context)
            if record_probe is not None:
                recorded = record_probe(
                    probe_module, p_args, p_kwargs, probe_out, record, require_module_training=False
                )
                if recorded is None:
                    return
                if recorded:
                    self._generator_probe_recorded += 1
                    self._generator_probe_missed = 0
                else:
                    _record_probe_miss(_describe_probe_failure(output, probe_out))
                return
            raw_out = probe_out[0] if isinstance(probe_out, (tuple, list)) and probe_out else probe_out
            if (
                not isinstance(raw_out, torch.Tensor)
                or not raw_out.is_floating_point()
                or not raw_out.requires_grad
                or raw_out.ndim < 2
                or raw_out.shape[0] < 1
            ):
                _record_probe_miss(_describe_probe_failure(output, raw_out))
                return
            b_full = int(raw_out.shape[0])
            out_dim = max(1, int(raw_out[0].numel()))
            b_p = min(b_full, max(2, min(16, 8192 // out_dim)))
            s_args = tuple(_slice_fallback(a, b_full, b_p) for a in p_args)
            s_kwargs = {k: _slice_fallback(v, b_full, b_p) for k, v in p_kwargs.items()}
            if probe_module._unified_v11_gen_has_bn:
                y_pre = _eval_probe_with_preserved_state(probe_module, s_args, s_kwargs, record)
                if y_pre is None:
                    _record_probe_miss("eval probe replay returned no tensor")
                    return
            else:
                y_pre = raw_out.detach()[:b_p].to(dtype=torch.float32)
            record._g_probe_cache = (probe_module, s_args, s_kwargs, y_pre)
            self._generator_probe_recorded += 1
            self._generator_probe_missed = 0

        self.graph._probe_hook = _capture

    def batch(self):
        batch = self.data(self.config["training"]["batch_size"], generator=self.streams["data"])
        if not isinstance(batch, dict) or not isinstance(batch.get("real"), torch.Tensor):
            raise ValueError("Data constructor must return a callable producing a dict containing tensor 'real'")
        if not batch["real"].is_floating_point():
            raise ValueError("Reference real data must be floating-point tensors")
        return move_tensors(batch, self.device)

    def update(self, batch=None, latent_draw=None, *, generator_batch=None, generator_latent_draw=None):
        # Match ParticleGAN's execution contract across forward graph creation
        # and higher-order backward accumulation, restoring the caller on exit.
        with torch.autograd.set_multithreading_enabled(False):
            with rocm_determinism_guard():
                return self._serial_update(batch, latent_draw, generator_batch=generator_batch,
                                           generator_latent_draw=generator_latent_draw)

    def _serial_update(self, batch=None, latent_draw=None, *, generator_batch=None, generator_latent_draw=None):
        with self._training_step_precision():
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    # _MetricScalarTransfer already synchronizes the active CUDA stream at step end.
                    return self._update(batch, latent_draw, generator_batch=generator_batch, generator_latent_draw=generator_latent_draw)
            return self._update(batch, latent_draw, generator_batch=generator_batch, generator_latent_draw=generator_latent_draw)

    def _valid_generated_shape(self, fake, real):
        if not isinstance(fake, torch.Tensor):
            return False
        primary = self.program.adversarial_terms[0].critic_phase
        if primary.real.path == 'batch.real' and primary.fake.path == 'generated':
            return fake.shape == real.shape
        return fake.ndim > 0 and len(fake) == len(real)

    def _draw(self, batch, latent_draw):
        batch = self.batch() if batch is None else move_tensors(batch, self.device)
        if len(batch['real']) != self.config['training']['batch_size']:
            raise ValueError('Data batch length must match training.batch_size')
        z, ids = self.prior.sample(len(batch['real']), generator=self.streams['prior']) if latent_draw is None else move_tensors(latent_draw, self.device)
        context = self.graph.generate(z, batch, prior=self.prior)
        if not self._valid_generated_shape(context['generated'], batch['real']):
            raise ValueError(f"Generator output must match real data shape {tuple(batch['real'].shape)}")
        return batch, ids, context

    def _update(self, batch=None, latent_draw=None, *, generator_batch=None, generator_latent_draw=None):
        """Execute one D update followed by G/prior/aux update and matched EMA.

        Explicit batch and (latent, indices) enable controlled numerical comparisons.
        Sample bindings, gradient policy, and parameter membership come from the compiled program.
        """
        return run_native_program(self, batch, latent_draw, generator_batch, generator_latent_draw)

    def _unscale(self, device):
        """A reusable ``inv_scale`` of exactly one per gradient device."""
        if device not in self._unscale_scalars:
            self._unscale_scalars[device] = torch.ones((), dtype=torch.float32, device=device)
        return self._unscale_scalars[device]

    def _gradient_flags(self, parameters):
        """Device-side nonfinite flags for one parameter group; no host read.

        ``torch._amp_foreach_non_finite_check_and_unscale_`` is the AMP
        GradScaler kernel: it records any nonfinite element in ``found_inf`` and
        multiplies each gradient by ``inv_scale``. With ``inv_scale`` exactly one
        that multiplication is exact for normals, subnormals and signed zero and
        preserves inf/nan, so gradients stay bitwise unchanged while a whole
        group is screened in one launch per device and dtype instead of one
        blocking host read per tensor. Gradients the kernel does not accept
        (integer, complex or non-strided) use an elementwise ``isfinite``
        reduction, which is also computed without a host read.
        """
        fused, flags = {}, []
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.is_floating_point() and gradient.layout == torch.strided:
                fused.setdefault((gradient.device, gradient.dtype), []).append(gradient)
            else:
                flags.append(torch.isfinite(gradient).all().logical_not().to(device=self.device))
        for (device, _), gradients in fused.items():
            found = torch.zeros((), dtype=torch.float32, device=device)
            torch._amp_foreach_non_finite_check_and_unscale_(gradients, found, self._unscale(device))
            flags.append(found.to(device=self.device, dtype=torch.bool))
        return flags

    def _refuse_nonfinite(self, loss, loss_message, groups):
        """Screen one phase's loss and gradients with exactly one host read.

        ``groups`` pairs a message with the parameters it describes. Every flag
        is computed on the device, stacked into one small tensor and read once,
        so there is no per-tensor synchronization, and the optimizer step is
        reached only when nothing was flagged: a refused step leaves
        parameters and optimizer state untouched. The loss flag is stacked first
        so a nonfinite loss keeps reporting the loss message.
        """
        messages = [loss_message]
        flags = [torch.isfinite(loss).all().logical_not().to(device=self.device)]
        for message, parameters in groups:
            for flag in self._gradient_flags(parameters):
                messages.append(message)
                flags.append(flag)
        for message, nonfinite in zip(messages, torch.stack(flags).tolist()):
            if nonfinite:
                raise ValueError(message)


def _implementation(trainer):
    """Hash imported implementation bytes without depending on checkout location."""
    import hypergan.checkpoints
    import hypergan.config
    import hypergan.metrics
    import hypergan.recipes
    import hypergan.run_controller
    import hypergan.single_execution
    import hypergan.numerical_policy
    objects = [hypergan.checkpoints, hypergan.config, hypergan.metrics, hypergan.recipes,
               hypergan.run_controller, hypergan.single_execution, hypergan.numerical_policy, ReferenceTrainer,
               type(trainer), learning_rate_scales, input_noise_std,
               *[type(getattr(trainer, attr)) for attr in ('recipe', 'penalty', 'gan', 'spread') if hasattr(trainer, attr)],
               *[type(optimizer) for optimizer in trainer.optimizers],
               type(trainer.data), type(trainer.prior), *[type(x) for x in trainer.graph.modules()],
               *[x if inspect.isfunction(x) else type(x) for x in trainer.objectives]]
    for optimizer in trainer.optimizers:
        objects.extend(type(optimizer).__mro__)
    # Dependency internals are opaque; include all its implementation bytes.
    specifications = [trainer.config['data'], *trainer.config['components'].values(), *trainer.config['objectives']]
    for specification in specifications:
        factory = specification['factory']
        if ':' in factory:
            objects.append(importlib.import_module(factory.split(':', 1)[0]))
    engine_cfg = trainer.config.get('engine')
    if isinstance(engine_cfg, dict):
        from .engine import is_default_engine_spec, resolve_engine
        if not is_default_engine_spec(engine_cfg):
            objects.append(type(resolve_engine(trainer.config)))
            engine_factory = engine_cfg.get('factory')
            if isinstance(engine_factory, str) and ':' in engine_factory:
                objects.append(importlib.import_module(engine_factory.split(':', 1)[0]))
    result = implementation_files()
    for obj in objects:
        module = inspect.getmodule(obj)
        path = getattr(module, '__file__', None)
        if path and Path(path).is_file():
            result[module.__name__] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result


def _recovery_contract(trainer):
    contract = data_contract(trainer.data, trainer.config['data'])
    reasons = []
    if not contract['supported']:
        reasons.append('Custom data must declare resume_stateless=True or paired state_dict/load_state_dict methods for recovery')
    for spec, objective in zip(trainer.config['objectives'], trainer.objectives):
        if spec['factory'] not in ('mse', 'l1') and getattr(objective, 'resume_stateless', False) is not True:
            reasons.append('Custom objectives must declare resume_stateless=True for recovery; move mutable state into registered component buffers')
    return contract, reasons


def train(config_path, run_dir, steps=None, *, checkpoint_every=1000, max_seconds=None,
          stop_after_steps=None, on_event=None, preview_every='auto', preview_keep=None,
          preview_keep_source=None, preview_name=None, init_spec=None, mirror=None):
    """Create a run; budgets stop only at complete D/G/EMA update boundaries."""
    from .run_controller import run_train
    from .single_execution import SingleProcessExecution
    from .previews import sample_name
    factory = SingleProcessExecution if init_spec is None else (lambda cfg: SingleProcessExecution(cfg, init_spec=init_spec))
    mirror_kw = {'mirror': mirror} if mirror is not None else {}
    return run_train(config_path, run_dir, steps, checkpoint_every=checkpoint_every,
                     max_seconds=max_seconds, stop_after_steps=stop_after_steps, on_event=on_event,
                     preview_every=preview_every, preview_keep=preview_keep,
                     preview_keep_source=preview_keep_source,
                     preview_name=sample_name(preview_name),
                     init_spec=init_spec,
                     execution_factory=factory,
                     **mirror_kw)


def resume(run_dir, checkpoint=None, config_path=None, *, checkpoint_every=None,
           max_seconds=None, stop_after_steps=None, on_event=None, preview_every=None, preview_keep=None,
           preview_keep_source=None, preview_name=None, steps=None, require_same_config=False,
           allow_device_change=False, allow_batch_size_change=False,
           allow_dependency_change=False, mirror=None):
    """Resume full state, allowing a longer target for constant-rate training."""
    from .run_controller import run_resume
    from .single_execution import SingleProcessExecution
    mirror_kw = {'mirror': mirror} if mirror is not None else {}
    return run_resume(run_dir, checkpoint, config_path, checkpoint_every=checkpoint_every,
                      max_seconds=max_seconds, stop_after_steps=stop_after_steps, on_event=on_event,
                      preview_every=preview_every, preview_keep=preview_keep,
                      preview_keep_source=preview_keep_source, preview_name=preview_name,
                      steps=steps, require_same_config=require_same_config,
                      allow_device_change=allow_device_change, allow_batch_size_change=allow_batch_size_change,
                      allow_dependency_change=allow_dependency_change,
                      execution_factory=SingleProcessExecution,
                      **mirror_kw)
