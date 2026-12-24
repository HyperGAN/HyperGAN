"""Compiled native objective program.

Every configuration compiles into one critic step and one generator step. The
executor reads sample bindings, detach policies, terms, and parameter
sequences from that program.
"""
from dataclasses import dataclass
import math
import threading

import torch

from .recipes import detach

# PyTorch forward-mode AD (`torch.autograd.forward_ad.dual_level`) maintains
# process-global dual-level state rather than thread-local state. Serialize
# native training steps within a single Python process so concurrent
# multi-threaded trainers (e.g. in-process federated tests) never collide with
# "Nested forward mode AD is not supported at the moment". Single-threaded and
# multi-process (DDP/federated) training sees zero contention.
_FWAD_STEP_LOCK = threading.RLock()


@dataclass(frozen=True)
class SampleBinding:
    """Where one scored sample is read, and the two different cuts around it.

    ``detach_sample`` drops the graph before the critic forward.
    ``detach_score`` drops it after the forward. A policy that only detaches
    inputs cannot express both cuts. ``path`` is either a dotted path string
    or a sorted tuple of ``(key, dotted_path)`` pairs for multi-port dict
    candidates (e.g. joint BiGAN ``D(x, z)``).
    """
    path: object
    detach_sample: bool
    detach_score: bool
    use_draw_cache: bool = False


@dataclass(frozen=True)
class PhaseSamples:
    real: SampleBinding
    fake: SampleBinding


@dataclass(frozen=True)
class InputRoute:
    """One critic input. Each phase records whether the resolved value is detached."""
    argument: str
    path: str
    detach_critic: bool
    detach_generator: bool


@dataclass(frozen=True)
class AdversarialTerm:
    module: object
    routes: tuple
    weight: float
    critic_weight: float
    generator_weight: float
    penalty: bool
    penalty_fn: object
    gan: object
    critic_phase: PhaseSamples
    generator_phase: PhaseSamples
    id: str
    joint: bool = False


@dataclass(frozen=True)
class ObjectiveTerm:
    function: object
    bindings: tuple
    detach: tuple
    weight: float


@dataclass(frozen=True)
class ObjectiveProgram:
    schedule: str
    critic_parameters: tuple
    generator_parameters: tuple
    prior_parameters: tuple
    prior_checked: tuple
    adversarial_terms: tuple
    objectives: tuple
    prior_rows: str
    gan: object
    penalty: object
    spread: object
    encoder_parameters: tuple = ()

    @property
    def generator_and_encoder_parameters(self):
        if not self.encoder_parameters:
            return self.generator_parameters
        return (*self.generator_parameters, *self.encoder_parameters)


def _is_candidate_route(path):
    return isinstance(path, str) and (path == "candidate" or path.startswith("candidate."))


def _normalize_sample_path(path):
    if isinstance(path, str):
        if not path:
            raise ValueError("Adversarial sample path must be a non-empty string")
        return path
    if isinstance(path, dict):
        if not path:
            raise ValueError("Adversarial dict sample binding must be non-empty")
        normalized = []
        for key in sorted(path):
            value = path[key]
            if not isinstance(key, str) or not key or not isinstance(value, str) or not value:
                raise ValueError("Adversarial dict sample binding keys and paths must be non-empty strings")
            normalized.append((key, value))
        return tuple(normalized)
    raise ValueError(f"Unsupported adversarial sample binding: {path!r}")


def _path_may_call_component(path):
    if isinstance(path, str):
        return path.startswith("components.")
    if isinstance(path, tuple):
        return any(isinstance(target, str) and target.startswith("components.") for _, target in path)
    return False


def _resolve_sample_path(graph, context, path):
    if isinstance(path, tuple):
        return {key: graph.resolve(target, context) for key, target in path}
    return graph.resolve(path, context)


def _pack_candidate_dict(sample):
    if not isinstance(sample, dict) or not sample:
        raise ValueError("Candidate dict sample must be a non-empty mapping")
    keys = sorted(sample)
    tensors = []
    for key in keys:
        value = sample[key]
        if not isinstance(value, torch.Tensor) or value.ndim < 1:
            raise ValueError(f"Dict candidate entry {key!r} must be a tensor with a batch dimension")
        tensors.append(value)
    batch_n = int(tensors[0].shape[0])
    for key, tensor in zip(keys, tensors):
        if int(tensor.shape[0]) != batch_n:
            raise ValueError(
                f"Dict candidate entry {key!r} batch size {int(tensor.shape[0])} does not match {batch_n}"
            )
    float_dtypes = [tensor.dtype for tensor in tensors if tensor.is_floating_point()]
    if float_dtypes:
        common_dtype = float_dtypes[0]
        for dt in float_dtypes[1:]:
            common_dtype = torch.promote_types(common_dtype, dt)
    else:
        common_dtype = torch.float32
    layout = []
    flat_parts = []
    offset = 0
    for key, tensor in zip(keys, tensors):
        tail_shape = tuple(int(dim) for dim in tensor.shape[1:])
        flat = tensor.reshape(batch_n, -1)
        width = int(flat.shape[1])
        flat_parts.append(flat if flat.dtype == common_dtype else flat.to(dtype=common_dtype))
        layout.append((key, tail_shape, tensor.dtype, offset, width))
        offset += width
    return torch.cat(flat_parts, dim=1), tuple(layout)


def _unpack_candidate_dict(packed, layout):
    batch_n = int(packed.shape[0])
    unpacked = {}
    for key, tail_shape, orig_dtype, offset, width in layout:
        part = packed[:, offset:offset + width].reshape((batch_n, *tail_shape))
        if part.dtype != orig_dtype:
            part = part.to(dtype=orig_dtype)
        unpacked[key] = part
    return unpacked


def _candidate_route_keys(routes):
    bare = [route for route in routes if route.path == "candidate"]
    dotted = [route for route in routes if route.path.startswith("candidate.")]
    if bare and dotted:
        raise ValueError("The adversarial term cannot mix bare 'candidate' and 'candidate.<key>' inputs")
    if bare:
        if len(bare) != 1:
            raise ValueError("The adversarial term requires exactly one candidate input")
        return None
    if not dotted:
        raise ValueError("The adversarial term requires exactly one candidate input")
    keys = []
    for route in dotted:
        subpath = route.path.split(".", 1)[1]
        if not subpath or "." in subpath:
            raise ValueError(f"Unsupported candidate input route {route.path!r}; expected 'candidate.<key>'")
        keys.append(subpath)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate 'candidate.<key>' critic input routes are not allowed")
    return tuple(sorted(keys))


def _eval_generator_adversarial_loss(term, fake_score, real_score):
    if term.joint:
        joint_fn = getattr(term.gan, "joint_g_loss", None)
        if not callable(joint_fn):
            raise ValueError(
                f"Adversarial term {term.id!r} sets joint=True, but loss "
                f"{type(term.gan).__name__} does not implement joint_g_loss()"
            )
        return joint_fn(fake_score, real_score)
    return term.gan.g_loss(fake_score, real_score)


def _ordered_unique(parameters):
    """First-seen order. Ownership checks use the set of identities."""
    seen = set()
    ordered = []
    for parameter in parameters:
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        ordered.append(parameter)
    return tuple(ordered)


def _phases(real, fake, *, shared_fake=False, joint=False):
    real_path = _normalize_sample_path(real)
    fake_path = _normalize_sample_path(fake)
    if joint:
        # Joint BiGAN: critic step detaches both fake (G(z), z) and real (x, E(x))
        # samples before the critic forward; generator step keeps both live so
        # joint_g_loss flows gradients into G, E, and prior.
        critic = PhaseSamples(
            SampleBinding(real_path, detach_sample=True, detach_score=False),
            SampleBinding(fake_path, detach_sample=True, detach_score=False, use_draw_cache=shared_fake))
        generator = PhaseSamples(
            SampleBinding(real_path, detach_sample=False, detach_score=False),
            SampleBinding(fake_path, detach_sample=False, detach_score=False))
        return critic, generator
    # Critic step detaches the fake sample before the forward. Generator step
    # detaches the real score after the forward. Those cuts are not the same.
    critic = PhaseSamples(
        SampleBinding(real_path, detach_sample=False, detach_score=False),
        SampleBinding(fake_path, detach_sample=True, detach_score=False, use_draw_cache=shared_fake))
    generator = PhaseSamples(
        SampleBinding(real_path, detach_sample=False, detach_score=True),
        SampleBinding(fake_path, detach_sample=False, detach_score=False))
    return critic, generator


def _routes(inputs):
    routes = tuple(
        InputRoute(
            argument,
            path,
            not _is_candidate_route(path),
            not _is_candidate_route(path),
        )
        for argument, path in inputs.items())
    _candidate_route_keys(routes)
    return routes


def compile_objective_program(graph, prior, config, objectives, gan, penalty, spread, extra_term=None):
    """Compile the configured objectives into the ``d-then-g-v1`` program the trainer runs.

    The implicit first term reads the discriminator and its inputs. Optional
    ``adversarial_terms`` append further terms with that same detach policy.
    These records are not another training method.
    """
    discriminator = graph.models["discriminator"]
    primary = config["adversarial"]
    extra_specs = config.get("adversarial_terms") or ()
    shared_fake = bool(config.get("recipe")) and any(spec["component"] != "discriminator" for spec in extra_specs)

    def compile_term(spec, module, routes, loss, penalty_fn):
        term_routes = _routes(routes)
        route_keys = _candidate_route_keys(term_routes)
        real_spec = spec.get("real", "batch.real")
        fake_spec = spec.get("fake", "generated")
        if route_keys is None:
            if isinstance(real_spec, dict) or isinstance(fake_spec, dict):
                raise ValueError(
                    "Dict adversarial 'real'/'fake' bindings require 'candidate.<key>' critic inputs"
                )
        else:
            if not isinstance(real_spec, dict) or not isinstance(fake_spec, dict):
                raise ValueError(
                    "'candidate.<key>' critic inputs require dict adversarial 'real' and 'fake' bindings"
                )
            real_keys = tuple(sorted(real_spec))
            fake_keys = tuple(sorted(fake_spec))
            if real_keys != route_keys or fake_keys != route_keys:
                raise ValueError(
                    f"Dict adversarial 'real' ({real_keys}) and 'fake' ({fake_keys}) keys must match "
                    f"critic candidate routes ({route_keys})"
                )
        joint = bool(spec.get("joint", False))
        critic_phase, generator_phase = _phases(
            real_spec, fake_spec, shared_fake=shared_fake, joint=joint)
        return AdversarialTerm(
            module=module, routes=term_routes, weight=spec["weight"],
            critic_weight=spec.get("critic_weight", spec["weight"]),
            generator_weight=spec.get("generator_weight", spec["weight"]),
            penalty=penalty_fn is not None, penalty_fn=penalty_fn, gan=loss,
            critic_phase=critic_phase, generator_phase=generator_phase,
            id=spec.get("id", "adversarial"), joint=joint)

    terms = [compile_term(primary, discriminator, graph.specs["discriminator"]["inputs"], gan, penalty)]
    for spec in extra_specs:
        loss, term_penalty = extra_term(spec)
        terms.append(compile_term(spec, graph.models[spec["component"]], spec["inputs"], loss, term_penalty))
    terms = tuple(terms)
    if len(terms) == 1:
        # The discriminator's own parameter objects, in module order. Do not filter
        # here: a discriminator parameter that appears in the generator sequence is
        # an overlap, which the ownership check below rejects.
        critic_parameters = _ordered_unique(parameter for parameter in discriminator.parameters() if parameter.requires_grad)
        non_critic_parameters = _ordered_unique(graph.generator_parameters())
    else:
        critic_parameters = _ordered_unique(
            parameter
            for term in terms
            for parameter in term.module.parameters()
            if parameter.requires_grad)
        # generator_parameters() already excludes the discriminator by name.
        # Extra critic modules still appear there; drop them so they belong only to the critic group.
        owned = set()
        for term in terms[1:]:
            if term.module is discriminator:
                continue
            for parameter in term.module.parameters():
                owned.add(id(parameter))
        non_critic_parameters = _ordered_unique(
            parameter for parameter in graph.generator_parameters() if id(parameter) not in owned)
    is_joint = any(term.joint for term in terms)
    if is_joint:
        critic_comp_names = {"discriminator", *(spec["component"] for spec in extra_specs)}
        for name in critic_comp_names:
            if graph.specs.get(name, {}).get("role") == "encoder":
                raise ValueError(f"Critic component {name!r} cannot have role='encoder'")
        encoder_parameters = _ordered_unique(
            parameter
            for name, model in graph.models.items()
            if name not in critic_comp_names and graph.specs.get(name, {}).get("role") == "encoder"
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        encoder_ids = {id(parameter) for parameter in encoder_parameters}
        generator_parameters = _ordered_unique(
            parameter for parameter in non_critic_parameters if id(parameter) not in encoder_ids
        )
    else:
        encoder_parameters = ()
        generator_parameters = non_critic_parameters
    prior_checked = tuple(prior.parameters())
    prior_parameters = _ordered_unique(parameter for parameter in prior_checked if parameter.requires_grad)
    seen = {}
    for name, parameters in (
        ("critic", critic_parameters),
        ("generator", generator_parameters),
        ("encoder", encoder_parameters),
        ("prior", prior_parameters),
    ):
        for parameter in parameters:
            previous = seen.get(id(parameter))
            if previous is not None:
                raise ValueError(f"Parameter belongs to both the {previous} and {name} update groups")
            seen[id(parameter)] = name
    if not generator_parameters or not critic_parameters:
        raise ValueError("The reference adversarial loop requires trainable generator and discriminator parameters")
    compiled = tuple(
        ObjectiveTerm(function, tuple(term["inputs"].items()), tuple(term["detach"]), term["weight"])
        for term, function in zip(config["objectives"], objectives))
    return ObjectiveProgram(
        "d-then-g-v1", critic_parameters, generator_parameters, prior_parameters, prior_checked,
        terms, compiled, config["prior_regularizer"]["rows"], gan, penalty, spread,
        encoder_parameters=encoder_parameters)


def _phase_detaches(route, phase):
    try:
        return {"critic": route.detach_critic, "generator": route.detach_generator}[phase]
    except KeyError:
        raise ValueError(f"Unsupported adversarial phase {phase}") from None


def score_candidate(term, candidate, context, graph, phase, *, module=None, noise=(0, None), bf16=None, condition_overrides=None):
    """Score one sample using that phase's route detach records.

    ``module`` replaces the term's critic (the penalty passes its EMA critic).
    ``noise`` is the critic input noise ``(std, generator)`` added to the
    candidate inside the critic, so penalties differentiate the clean input.

    Detached routes resolve against a detached context, so a component-produced
    condition sees detached inputs, and the resolved value is detached again.
    Attached routes resolve against a live per-score view so gradients can flow
    through a fresh component forward. Detached routes keep the generation cache.
    """
    from .training import with_noise
    source_candidate = candidate if isinstance(candidate, torch.Tensor) else None
    candidate = with_noise(candidate, *noise)
    detached = detach(context)
    detached["candidate"] = candidate
    live = None
    kwargs = {}
    for route in term.routes:
        if condition_overrides is not None and not _is_candidate_route(route.path) and route.argument in condition_overrides:
            kwargs[route.argument] = detach(condition_overrides[route.argument])
            continue
        if _phase_detaches(route, phase):
            kwargs[route.argument] = detach(graph.resolve(route.path, detached))
            continue
        if live is None:
            # Recompute attached components. Reusing the generation cache would let
            # the critic backward free tensors the generator step still needs.
            live = dict(context)
            live["components"] = {}
            live["prior"] = dict(context["prior"])
            live["candidate"] = candidate
        kwargs[route.argument] = graph.resolve(route.path, live)
    active_module = term.module if module is None else module
    return graph.call_critic(active_module, kwargs, source_candidate=source_candidate, bf16=bf16)


def critic_conditioning_kwargs(term, context, graph):
    """Resolve detached non-candidate conditioning tensors for a conditional critic penalty."""
    non_candidate = [route for route in term.routes if not _is_candidate_route(route.path)]
    if not non_candidate:
        return {}
    detached = detach(context)
    return {route.argument: detach(graph.resolve(route.path, detached)) for route in non_candidate}


def make_scored_critic(term, context, graph, *, noise=(0, None), pack_layout=None):
    """Wrap ``term.module`` in ``ScoredCritic`` with dynamic ``.bf16`` parity."""
    from .training import ScoredCritic
    use_bf16 = bool(graph._training_bf16_active and graph.uses_bf16(term.module))
    critic = ScoredCritic(term.module, None, bf16=use_bf16)
    if pack_layout is None:
        critic.score = lambda module, value, _critic=critic, **condition_overrides: score_candidate(
            term, value, context, graph, "critic",
            module=module, noise=noise, bf16=_critic.bf16,
            condition_overrides=condition_overrides or None,
        )
    else:
        def _packed_score(module, value, _critic=critic, _layout=pack_layout, **condition_overrides):
            unpacked = _unpack_candidate_dict(value, _layout)
            return score_candidate(
                term, unpacked, context, graph, "critic",
                module=module, noise=noise, bf16=_critic.bf16,
                condition_overrides=condition_overrides or None,
            )
        critic.score = _packed_score
    return critic


def invoke_term_critic_penalty(term, context, graph, real, fake, *, noise=(0, None)):
    """Evaluate a term's critic penalty, packing dict-port candidates for joint fwAD R1/R2."""
    from .particlegan_runtime import invoke_critic_penalty
    pack_layout = None
    penalty_real, penalty_fake = real, fake
    uses_dict_ports = isinstance(term.critic_phase.real.path, tuple) or isinstance(term.critic_phase.fake.path, tuple)
    if uses_dict_ports:
        if not (isinstance(real, dict) and isinstance(fake, dict)):
            raise ValueError("Adversarial real and fake samples must both be dicts when using 'candidate.<key>' routes")
        penalty_real, real_layout = _pack_candidate_dict(real)
        penalty_fake, fake_layout = _pack_candidate_dict(fake)
        real_sig = tuple((key, shape, width) for key, shape, _, _, width in real_layout)
        fake_sig = tuple((key, shape, width) for key, shape, _, _, width in fake_layout)
        if real_sig != fake_sig:
            raise ValueError(
                f"Dict real and fake candidate shapes must match for critic penalty: {real_sig} vs {fake_sig}"
            )
        pack_layout = real_layout
    critic = make_scored_critic(term, context, graph, noise=noise, pack_layout=pack_layout)
    cond_kwargs = critic_conditioning_kwargs(term, context, graph)
    return invoke_critic_penalty(term.penalty_fn, critic, penalty_real, penalty_fake, **cond_kwargs)


def _sample_tensor(graph, context, binding):
    if binding.detach_sample and not binding.use_draw_cache:
        saved_bn = []
        if _path_may_call_component(binding.path):
            for sub in graph.modules():
                if (
                    isinstance(sub, torch.nn.modules.batchnorm._BatchNorm)
                    and sub.training
                    and sub.track_running_stats
                ):
                    sub.track_running_stats = False
                    saved_bn.append(sub)
        try:
            with torch.no_grad():
                value = _resolve_sample_path(graph, context, binding.path)
        finally:
            for sub in saved_bn:
                sub.track_running_stats = True
        return detach(value)
    value = _resolve_sample_path(graph, context, binding.path)
    return detach(value) if binding.detach_sample else value


def _sample_context(context, phase_name, binding=None):
    """Select the resolution context for one phase sample binding.

    In the critic phase:
    - Attached samples (``detach_sample=False``) can resolve a component output
      whose forward activations are freed by critic backward. The generator step
      resolves the same component again, so attached critic reads use a private
      empty ``components`` and ``prior`` cache.
    - ``use_draw_cache`` samples share ``context`` directly so independent
      multi-critic models (e.g. MisGAN) evaluate stochastic auxiliary components
      once across critic and generator phases.
    - Other detached samples (``detach_sample=True``) cannot flow critic
      backward through their producer graph, so they resolve against
      ``detach(context)`` — reusing already-computed ``context["components"]``
      (such as ``components.generator`` and its upstream conditioning
      components) without re-executing them or mutating the live draw cache.
    """
    if phase_name != "critic":
        return context
    if binding is not None:
        if binding.use_draw_cache:
            return context
        if binding.detach_sample:
            return detach(context)
    scratch = dict(context)
    scratch["components"] = {}
    scratch["prior"] = {}
    return scratch


_COUPLED_SCORE_ATTR_PREFIXES = ("_axiom_", "_t1c_", "_rhbi_", "_rgdt_", "_empf_")


def _detach_attr_value(attr_val):
    if isinstance(attr_val, torch.Tensor):
        return attr_val.detach()
    detached_fn = getattr(attr_val, "detached", None)
    if callable(detached_fn):
        return detached_fn()
    if isinstance(attr_val, tuple):
        items = tuple(_detach_attr_value(item) for item in attr_val)
        if hasattr(attr_val, "_fields"):
            return type(attr_val)(*items)
        return items
    return attr_val


def _detach_score(value):
    """Detach critic scores while preserving ParticleGAN coupled capture attributes.

    Under CUDA BF16 autocast, ``float_output`` allocates a new FP32 tensor whose
    storage pointer is absent from the critic hook's BF16 ``_capture_ring``.
    Plain ``value.detach()`` strips the copied ``_axiom_*`` / ``_t1c_*`` /
    ``_rhbi_*`` / ``_rgdt_*`` attributes (including Axiom v6's ``CaptureEntry``
    ``_axiom_capture`` namedtuple), causing coupled losses to miss the detached
    real capture and silently fall back.
    """
    if isinstance(value, torch.Tensor):
        out = value.detach()
        attrs = getattr(value, "__dict__", None)
        if attrs:
            for key, attr_val in attrs.items():
                if key.startswith(_COUPLED_SCORE_ATTR_PREFIXES):
                    setattr(out, key, _detach_attr_value(attr_val))
        return out
    if isinstance(value, dict):
        return {k: _detach_score(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detach_score(v) for v in value)
    return value


def _bound_scores(term, context, graph, phase_name, phase, *, first, noise, prepare_etc_real=None):
    """Resolve both samples, then score them in the phase's historical order.

    ``noise`` holds the ``(std, generator)`` pairs of the generator output
    noise, added to the fake sample, and the critic input noise.
    """
    from .training import with_noise
    output_noise, input_noise = noise
    real_context = _sample_context(context, phase_name, phase.real)
    real = _sample_tensor(graph, real_context, phase.real)
    # Independent critics reading a generated mask must see the same mask,
    # including stochastic component outputs. Other detached critic samples
    # reuse detached draw-cache components without mutating the live cache.
    fake_context = _sample_context(context, phase_name, phase.fake)
    fake = with_noise(_sample_tensor(graph, fake_context, phase.fake), *output_noise)

    def score(sample, binding):
        value = score_candidate(term, sample, context, graph, phase_name, noise=input_noise)
        return _detach_score(value) if binding.detach_score else value

    rec_etc = None
    if phase_name == "critic":
        candidate_rec = getattr(term.gan, "record", None)
        if candidate_rec is None:
            candidate_rec = (
                getattr(term.module, "_unified_v22_record", None)
                or getattr(term.module, "_unified_v21_record", None)
                or getattr(term.module, "_unified_v20_record", None)
                or getattr(term.module, "_unified_v19_record", None)
                or getattr(term.module, "_unified_v18_record", None)
            )
        if candidate_rec is not None and hasattr(candidate_rec, "prepare_step_etc") and isinstance(real, torch.Tensor):
            rec_etc = candidate_rec
            etc_real = prepare_etc_real(real) if prepare_etc_real is not None else real
            rec_etc.prepare_step_etc(etc_real)
    try:
        if first == "real":
            real_score = score(real, phase.real)
            fake_score = score(fake, phase.fake)
        elif first == "fake":
            fake_score = score(fake, phase.fake)
            real_score = score(real, phase.real)
        else:
            raise ValueError(f"Unsupported score order {first}")
    finally:
        if rec_etc is not None and hasattr(rec_etc, "clear_step_etc"):
            rec_etc.clear_step_etc()
    return real, fake, real_score, fake_score


def _sum_tensors(values):
    """Add tensors without starting from integer 0. A single value is returned as-is."""
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total


def _grad_l2_norm(grads, zero_scalar):
    """Compute scalar L2 norm across parameter gradients (fused ``_foreach_norm`` on CUDA)."""
    if not grads:
        return zero_scalar
    if len(grads) == 1:
        return grads[0].norm(2).reshape(())
    if zero_scalar.device.type == "cuda":
        grouped = {}
        fallback = []
        for g in grads:
            if g.is_floating_point() and g.layout == torch.strided and g.device.type == "cuda":
                grouped.setdefault((g.device, g.dtype), []).append(g)
            else:
                fallback.append(g.norm(2).reshape(1))
        parts = []
        for group in grouped.values():
            parts.extend(n.reshape(1) for n in torch._foreach_norm(group, 2.0))
        parts.extend(fallback)
        if len(parts) == 1:
            return parts[0].reshape(())
        return torch.cat(parts).square().sum().sqrt().reshape(())
    return torch.sqrt(sum(g.norm(2) ** 2 for g in grads)).reshape(())


def _graph_generator_uses_batch(graph):
    """Return True if resolving ``generator`` transitively reads ``batch.*``."""
    visited = set()

    def walk(name):
        if name in visited or name not in graph.specs:
            return False
        visited.add(name)
        for path in graph.specs[name].get("inputs", {}).values():
            if path == "batch" or path.startswith("batch."):
                return True
            if path.startswith("components."):
                sub = path.split(".", 2)[1]
                if walk(sub):
                    return True
        return False

    return walk("generator")


def _uses_simplicial_manifold_loss(recipe, real, *, prior, is_discrete_prior, conditioned):
    """Delegate simplicial-manifold-loss gating to ParticleGAN's public helper when available."""
    import particlegan.training as pg_training

    helper = getattr(pg_training, "uses_simplicial_manifold_loss", None)
    if callable(helper):
        return bool(
            helper(
                recipe,
                real,
                prior=prior,
                is_discrete_prior=is_discrete_prior,
                conditioned=conditioned,
            )
        )
    # Graceful fallback for older ParticleGAN releases predating uses_simplicial_manifold_loss.
    if conditioned or not is_discrete_prior:
        return False
    if float(getattr(recipe, "rhbi_simplex_weight", 0.0) or 0.0) <= 0.0:
        return False
    table = getattr(prior, "z", None)
    if not isinstance(table, torch.Tensor) or not table.requires_grad or len(table) < 2:
        return False
    if isinstance(real, torch.Tensor) and real.ndim >= 2 and real.shape[0] > 0:
        per_sample = int(real[0].numel())
        explicit_cap = getattr(recipe, "simplicial_max_dim", None)
        if explicit_cap is not None and per_sample > int(explicit_cap):
            return False
        formulation = getattr(recipe, "effective_critic_formulation", None)
        if formulation in ("unified_v11", "unified_v15", "unified_v16", "unified_v17", "unified_v18", "unified_v19", "unified_v20", "unified_v21", "unified_v22", "axiom") and per_sample > 1024:
            return False
        if (
            formulation in ("unified", "unified_v4", "r4_autograd_critic", "cond_fiber")
            and real.ndim >= 4
            and per_sample > 1024
        ):
            return False
    return True


def _rhbi_generator_context(trainer, terms, real=None):
    """Return ``(rhbi_module, is_discrete, use_simplex)`` for the current generator step."""
    from particlegan import ParticlePrior

    if len(terms) != 1 or getattr(terms[0], "joint", False):
        return None, False, False
    rhbi = getattr(terms[0].gan, "t1c", None) or getattr(terms[0].gan, "rhbi", None)
    if rhbi is None or not hasattr(rhbi, "bind_discrete_prior_step"):
        return None, False, False
    is_discrete = type(trainer.prior) is ParticlePrior
    conditioned = len(terms[0].routes) != 1 or _graph_generator_uses_batch(trainer.graph)
    use_simplex = _uses_simplicial_manifold_loss(
        trainer.recipe,
        real,
        prior=trainer.prior,
        is_discrete_prior=is_discrete,
        conditioned=conditioned,
    )
    return rhbi, is_discrete, use_simplex


def _prepare_discrete_prior_step(trainer, rhbi_mod, is_discrete_prior, use_rhbi_simplex, ids, real_batch):
    """Bind discrete-prior & simplicial-manifold state for the generator step (RHBI/t1c/Axiom)."""
    if rhbi_mod is None:
        return False
    formulation = getattr(trainer.recipe, "effective_critic_formulation", None)
    is_axiom_atomic = False
    rec_ax = getattr(trainer.opt_d, "record", None) if formulation == "axiom" else None
    if formulation == "axiom":
        if rec_ax is not None and is_discrete_prior and hasattr(trainer.prior, "z"):
            rec_ax._active_prior_table = trainer.prior.z
            rec_ax._active_batch_rows = ids.detach() if ids is not None else None
        if use_rhbi_simplex and isinstance(real_batch, torch.Tensor) and len(real_batch) >= 8:
            from particlegan._axiom.transport import compute_discrete_atomic_gate, project_transport_features

            y_proj = project_transport_features(real_batch.detach(), max_spatial=getattr(rhbi_mod, "max_spatial", 8))
            cs = getattr(rec_ax, "chart_state", None) if rec_ax is not None else None
            ch = None
            rd = None
            if (
                isinstance(cs, dict)
                and isinstance(cs.get("sum"), torch.Tensor)
                and isinstance(cs.get("count"), torch.Tensor)
                and cs["sum"].shape[1] == y_proj.shape[1]
            ):
                cc = cs["count"].to(device=real_batch.device, dtype=torch.float32).clamp_min(1e-8)
                ch = cs["sum"].to(device=real_batch.device, dtype=torch.float32) / cc.unsqueeze(1)
                if isinstance(cs.get("sq_dev"), torch.Tensor):
                    rd = (cs["sq_dev"].to(device=real_batch.device, dtype=torch.float32) / cc).clamp_min(1e-12).sqrt()
            is_axiom_atomic = compute_discrete_atomic_gate(y_proj, charts=ch, radii=rd) > 0.5
    effective_simplex = bool(use_rhbi_simplex and not is_axiom_atomic)
    simplicial_active = bool(
        effective_simplex
        and getattr(trainer.recipe, "rhbi_simplex_chart_weight", 0.0) > 0.0
        and (formulation == "axiom" or getattr(trainer.recipe, "rhbi_simplex_macro_settle", False))
    )
    rhbi_mod.bind_discrete_prior_step(is_discrete_prior, simplicial_active=simplicial_active)
    if rec_ax is not None and hasattr(rec_ax, "_simplicial_step"):
        rec_ax._simplicial_step = bool(simplicial_active)
    return effective_simplex


def _clear_discrete_prior_step(trainer, rhbi_mod):
    if rhbi_mod is not None:
        rhbi_mod.bind_discrete_prior_step(False)
    if getattr(trainer.recipe, "effective_critic_formulation", None) == "axiom":
        rec_ax = getattr(trainer.opt_d, "record", None)
        if rec_ax is not None:
            if hasattr(rec_ax, "_simplicial_step"):
                rec_ax._simplicial_step = False
            if hasattr(rec_ax, "_active_prior_table"):
                rec_ax._active_prior_table = None
            if hasattr(rec_ax, "_active_batch_rows"):
                rec_ax._active_batch_rows = None


def _rhbi_simplex_loss(trainer, rhbi, selected_ids, real_batch):
    """Evaluate the RHBI/Axiom simplicial manifold regularizer on an unconditional discrete ParticlePrior."""
    raw_base = trainer.prior.z
    base_table = raw_base if len(raw_base) <= 1024 or selected_ids is None else raw_base[selected_ids]
    gen_fn = lambda z_q: trainer.graph.generate(z_q, {}, prior=trainer.prior)["generated"]
    if getattr(trainer.recipe, "effective_critic_formulation", None) == "axiom":
        return trainer.recipe.rhbi_simplex_weight * rhbi.simplicial_manifold_loss(
            base_table,
            gen_fn,
            real_batch,
            record=getattr(trainer.opt_d, "record", None),
            chart_weight=trainer.recipe.rhbi_simplex_chart_weight,
        )
    return trainer.recipe.rhbi_simplex_weight * rhbi.simplicial_manifold_loss(
        base_table,
        gen_fn,
        real_batch,
        record=getattr(trainer.opt_d, "record", None),
        chart_weight=trainer.recipe.rhbi_simplex_chart_weight,
        macro_settle=trainer.recipe.rhbi_simplex_macro_settle,
        curve_settle=trainer.recipe.rhbi_simplex_curve_settle,
    )


def batch_diversity_ratio(fake_samples, real_samples):
    """Inter-sample diversity ratio across the batch dimension (dim=0).

    Computes ``fake_spread / (real_spread + 1e-8)`` where
    ``spread = sqrt(mean_d Var_batch(x[:, d]))`` with ``unbiased=True``.
    Returns 1.0 when batch size < 2 or real sample spread is zero, so a
    collapsed generator emitting one identical non-flat image reports 0.0.
    """
    if isinstance(fake_samples, dict) and isinstance(real_samples, dict):
        try:
            fake_samples, _ = _pack_candidate_dict(fake_samples)
            real_samples, _ = _pack_candidate_dict(real_samples)
        except ValueError:
            return torch.ones((), dtype=torch.float32)
    if (
        not isinstance(fake_samples, torch.Tensor)
        or not isinstance(real_samples, torch.Tensor)
        or fake_samples.ndim < 1
        or real_samples.ndim < 1
        or fake_samples.shape[0] < 2
        or real_samples.shape[0] < 2
        or fake_samples.numel() == 0
        or real_samples.numel() == 0
    ):
        dev = (
            fake_samples.device
            if isinstance(fake_samples, torch.Tensor)
            else (real_samples.device if isinstance(real_samples, torch.Tensor) else "cpu")
        )
        return torch.ones((), dtype=torch.float32, device=dev)
    fake_flat = fake_samples.detach().float().reshape(fake_samples.shape[0], -1)
    real_flat = real_samples.detach().float().reshape(real_samples.shape[0], -1)
    fake_spread = fake_flat.var(dim=0, unbiased=True).mean().clamp_min(0.0).sqrt()
    real_spread = real_flat.var(dim=0, unbiased=True).mean().clamp_min(0.0).sqrt()
    one = torch.ones((), dtype=torch.float32, device=fake_spread.device)
    return torch.where(real_spread > 0, fake_spread / (real_spread + 1e-8), one).reshape(())


class _PullbackGeneratorView:
    """Persistent adapter exposing compiled generator parameters and modules to ParticleGAN pullback steps."""

    def __init__(self, parameters, modules=(), *, probe_module=None):
        self._parameters = tuple(parameters)
        self._modules = tuple(modules)
        self._probe_module = probe_module
        if probe_module is not None:
            self._unified_v22_gen_has_bn = getattr(probe_module, "_unified_v22_gen_has_bn", None)
            self._unified_v21_gen_has_bn = getattr(probe_module, "_unified_v21_gen_has_bn", None)
            self._unified_v20_gen_has_bn = getattr(probe_module, "_unified_v20_gen_has_bn", None)
            self._particlegan_bf16_autocast = getattr(probe_module, "_particlegan_bf16_autocast", False)
            self._unified_v22_gen_hook_registered = True
            self._unified_v21_gen_hook_registered = True
            self._unified_v20_gen_hook_registered = True

    @property
    def training(self):
        if self._probe_module is not None:
            return self._probe_module.has_training_component()
        return any(getattr(m, "training", False) for m in self._modules)

    def eval(self):
        if self._probe_module is not None:
            self._probe_module.eval()
        for root in self._modules:
            root.eval()
        return self

    def train(self, mode=True):
        if self._probe_module is not None:
            self._probe_module.train(mode)
        for root in self._modules:
            root.train(mode)
        return self

    def __call__(self, *args, **kwargs):
        if self._probe_module is None:
            raise TypeError("Pullback generator view has no callable probe module")
        return self._probe_module(*args, **kwargs)

    def parameters(self):
        return iter(self._parameters)

    def modules(self):
        seen = set()
        roots = (self._probe_module, *self._modules) if self._probe_module is not None else self._modules
        for root in roots:
            for mod in root.modules():
                mid = id(mod)
                if mid not in seen:
                    seen.add(mid)
                    yield mod


class _PullbackPolicyShim:
    """Minimal policy callback adapter forwarding after_generator_backward and generate to HyperGAN."""

    def __init__(self, after_backward=None, *, adapter=None):
        self._after_backward = after_backward
        self._adapter = adapter

    def generate(self, latent, *, sigma=0.0, stream=None, model=None, rows=None):
        if self._adapter is None:
            raise TypeError("Pullback policy shim has no trainer adapter for generate()")
        dev_type = latent.device.type if isinstance(latent, torch.Tensor) else None
        suppress_bf16 = (
            rows is None
            and dev_type in ("cpu", "cuda")
            and not torch.is_autocast_enabled(dev_type)
        )
        graph = getattr(self._adapter._trainer, "graph", None)
        if suppress_bf16 and graph is not None and getattr(graph, "_training_bf16_active", False):
            prev_bf16 = graph._training_bf16_active
            graph._training_bf16_active = False
            try:
                return self._adapter._generate(model, latent, sigma, stream, rows=rows)
            finally:
                graph._training_bf16_active = prev_bf16
        return self._adapter._generate(model, latent, sigma, stream, rows=rows)

    def after_generator_backward(self, *, loss_gan=None, loss_critic=None):
        del loss_gan, loss_critic
        if self._after_backward is not None:
            self._after_backward()

    def after_generator_step(self):
        return None


class _PullbackTrainerAdapter:
    """Expose HyperGAN's trainer state under the contract expected by ParticleGAN pullback steps."""

    def __init__(self, trainer, term, *, after_backward=None):
        self._trainer = trainer
        self.recipe = trainer.recipe
        self.prior = trainer.prior
        self.prior_regularizer = trainer.spread
        self.loss = term.gan
        self.opt_d = trainer.opt_d
        self.opt_g = trainer.opt_g
        g_view = getattr(trainer, "_pullback_generator_view", None)
        expected_params = tuple(trainer.program.generator_parameters)
        probe_module = getattr(trainer, "_generator_probe", None)
        if (
            g_view is None
            or g_view._parameters != expected_params
            or g_view._probe_module is not probe_module
        ):
            gen_modules = getattr(trainer, "_generator_layout_modules", ())
            if not gen_modules and hasattr(trainer, "graph"):
                critic_mods = {id(t.module) for t in trainer.program.adversarial_terms}
                gen_modules = tuple(m for m in trainer.graph.models.values() if id(m) not in critic_mods)
            g_view = _PullbackGeneratorView(expected_params, gen_modules, probe_module=probe_module)
            trainer._pullback_generator_view = g_view
        self.G = g_view
        self.policy = _PullbackPolicyShim(after_backward=after_backward, adapter=self)
        self._bf16_generator = bool(
            probe_module is not None and getattr(probe_module, "_hypergan_bf16_autocast", False)
        )
        self._prior_penalty = bool(getattr(trainer.prior, "has_regularization", False))
        self._gradient_response = None
        self._postprocesses = bool(getattr(trainer.prior, "postprocesses_generated", False))

    def _batch(self, batch, name):
        if not isinstance(batch, torch.Tensor) or batch.ndim < 2 or not len(batch):
            raise ValueError(f"{name} must be a nonempty batch tensor")
        return batch.detach().to(device=self._trainer.device)

    def _postprocess(self, prior, generated):
        return prior.postprocess_generated(generated) if self._postprocesses else generated

    def _generate(self, model, latent, sigma, stream, indices=None, *, rows=None):
        del model
        from .training import with_noise
        if indices is not None and rows is not None:
            raise ValueError("pass sampled row IDs as indices or rows, not both")
        actual_rows = indices if rows is None else rows
        graph = self._trainer.graph
        if actual_rows is not None:
            set_rows = getattr(self.opt_g, "set_sampled_rows", None)
            base_prior = getattr(self.prior, "base", self.prior)
            table = getattr(base_prior, "z", None)
            if table is None:
                table = getattr(self.prior, "z", None)
            if set_rows is not None and table is not None and self._trainer.program.prior_parameters:
                set_rows(table, actual_rows)
            out = graph.generate(latent, {}, prior=self.prior)["generated"]
        else:
            prev_hook = graph._probe_hook
            graph._probe_hook = None
            try:
                out = graph.generate(latent, {}, prior=self.prior)["generated"]
            finally:
                graph._probe_hook = prev_hook
        return with_noise(out, sigma, stream)


def _select_pullback_kind(trainer, program, real, latent, ids):
    """Return the active ParticleGAN pullback kind ('axiom', 'unified_v22', 'unified_v21', 'unified_v20', 'unified_v19', 'unified_v18', 'unified_v17', 'unified_v16', 'unified_v15', 'unified_v11') or None."""
    if len(program.adversarial_terms) != 1 or program.objectives:
        return None
    term = program.adversarial_terms[0]
    if (
        term.joint
        or len(term.routes) != 1
        or term.generator_weight != 1.0
        or term.generator_phase.real.path != "batch.real"
        or term.generator_phase.fake.path != "generated"
        or _graph_generator_uses_batch(trainer.graph)
    ):
        return None
    if (
        not isinstance(real, torch.Tensor)
        or latent is None
        or ids is None
        or trainer.spread is None
    ):
        return None
    recipe = trainer.recipe
    if float(getattr(recipe, "t1_pullback_weight", 0.0) or 0.0) <= 0.0:
        return None
    reg_kind = getattr(recipe, "prior_regularizer", None)
    if reg_kind not in ("axiom", "unified_v22", "unified_v21", "unified_v20", "unified_v19", "unified_v18", "unified_v17", "unified_v16", "unified_v15", "unified_v11"):
        return None
    adapter = _PullbackTrainerAdapter(trainer, term)
    if reg_kind == "axiom":
        from particlegan._axiom.prior import should_use_axiom_pullback
        return "axiom" if should_use_axiom_pullback(adapter, real) else None
    if reg_kind == "unified_v22":
        from particlegan._unified_v22 import should_use_unified_v22_pullback
        from particlegan._unified_v22.obs_metric import extract_masked_observation
        return (
            "unified_v22"
            if should_use_unified_v22_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v21":
        from particlegan._unified_v21 import should_use_unified_v21_pullback
        from particlegan._unified_v21.obs_metric import extract_masked_observation
        return (
            "unified_v21"
            if should_use_unified_v21_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v20":
        from particlegan._unified_v20 import should_use_unified_v20_pullback
        from particlegan._unified_v20.obs_metric import extract_masked_observation
        return (
            "unified_v20"
            if should_use_unified_v20_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v19":
        from particlegan._unified_v19 import should_use_unified_v19_pullback
        from particlegan._unified_v19.obs_metric import extract_masked_observation
        return (
            "unified_v19"
            if should_use_unified_v19_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v18":
        from particlegan._unified_v18 import should_use_unified_v18_pullback
        from particlegan._unified_v18.obs_metric import extract_masked_observation
        return (
            "unified_v18"
            if should_use_unified_v18_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v17":
        from particlegan._unified_v17 import should_use_unified_v17_pullback
        from particlegan._unified_v17.obs_metric import extract_masked_observation
        return (
            "unified_v17"
            if should_use_unified_v17_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v16":
        from particlegan._unified_v16 import should_use_unified_v16_pullback
        from particlegan._unified_v16.obs_metric import extract_masked_observation
        return (
            "unified_v16"
            if should_use_unified_v16_pullback(adapter, real, latent, ids)
            and extract_masked_observation(real)[0] is None
            else None
        )
    if reg_kind == "unified_v15":
        from particlegan._unified_v15 import should_use_unified_v15_pullback
        return "unified_v15" if should_use_unified_v15_pullback(adapter, real, latent, ids) else None
    from particlegan._unified_v11 import should_use_unified_v11_pullback
    return "unified_v11" if should_use_unified_v11_pullback(adapter, real, latent, ids) else None


def _run_pullback_generator_step(
    kind,
    trainer,
    term,
    context,
    real,
    generator_real,
    latent,
    ids,
    *,
    output_std,
    input_std,
    stream,
    d_loss,
    d_penalty,
    after_backward=None,
):
    """Execute ParticleGAN's native pullback generator step through HyperGAN's graph/critic."""
    adapter = _PullbackTrainerAdapter(trainer, term, after_backward=after_backward)

    def critic(candidate):
        return score_candidate(term, candidate, context, trainer.graph, "generator", noise=(input_std, stream))

    rec_d = getattr(trainer.opt_d, "record", None)
    if kind == "axiom":
        from particlegan._axiom.prior import axiom_pullback_step
        if rec_d is not None and hasattr(rec_d, "_simplicial_step"):
            rec_d._simplicial_step = False
        step_fn = axiom_pullback_step
    elif kind == "unified_v22":
        from particlegan._unified_v22 import unified_v22_pullback_step
        step_fn = unified_v22_pullback_step
    elif kind == "unified_v21":
        from particlegan._unified_v21 import unified_v21_pullback_step
        step_fn = unified_v21_pullback_step
    elif kind == "unified_v20":
        from particlegan._unified_v20 import unified_v20_pullback_step
        step_fn = unified_v20_pullback_step
    elif kind == "unified_v19":
        from particlegan._unified_v19 import unified_v19_pullback_step
        step_fn = unified_v19_pullback_step
    elif kind == "unified_v18":
        from particlegan._unified_v18 import unified_v18_pullback_step
        step_fn = unified_v18_pullback_step
    elif kind == "unified_v17":
        from particlegan._unified_v17 import unified_v17_pullback_step
        step_fn = unified_v17_pullback_step
    elif kind == "unified_v16":
        from particlegan._unified_v16 import unified_v16_pullback_step
        step_fn = unified_v16_pullback_step
    elif kind == "unified_v15":
        from particlegan._unified_v15 import unified_v15_pullback_step
        step_fn = unified_v15_pullback_step
    elif kind == "unified_v11":
        from particlegan._unified_v11 import unified_v11_pullback_step
        step_fn = unified_v11_pullback_step
    else:
        raise ValueError(f"Unsupported ParticleGAN pullback kind: {kind!r}")

    try:
        g_loss, g_adversarial, prior_loss, _pm, _tr, _tr_loc = step_fn(
            adapter,
            real,
            generator_real,
            latent,
            ids,
            sigma_out=output_std,
            noise=stream,
            critic=critic,
            loss_d=d_loss,
            penalty=d_penalty,
        )
    finally:
        clear_rows = getattr(trainer.opt_g, "clear_sampled_rows", None)
        if clear_rows is not None:
            clear_rows()
        if rec_d is not None and hasattr(rec_d, "_g_probe_cache"):
            rec_d._g_probe_cache = None
    return g_loss, g_adversarial, prior_loss


def _generator_tail(trainer, program, context, ids, fake):
    if ids is None or not trainer.prior.z.requires_grad:
        prior_loss = fake.new_zeros(()) if isinstance(fake, torch.Tensor) else torch.zeros((), device=trainer.device)
    else:
        rows = trainer.prior.z if program.prior_rows == "full" else trainer.prior.z[ids.unique()]
        prior_loss = trainer.recipe.prior_regularization(rows, regularizer=program.spread, prior=trainer.prior)
    objective_losses = []
    for objective in program.objectives:
        inputs = {arg: trainer.graph.resolve(path, context) for arg, path in objective.bindings}
        for arg in objective.detach:
            inputs[arg] = detach(inputs[arg])
        value = objective.function(**inputs)
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError("Each objective must return one scalar tensor")
        objective_losses.append(objective.weight * value)
    return prior_loss, objective_losses


def _generator_backward(trainer, g_loss, g_adversarial_weighted, prior_loss, simplex_loss, objective_losses):
    """Run Law 5 single-backward ``backward_with_protected`` when eligible, else ``constraint_geometry_backward``."""
    from particlegan.optim.constraint_geometry import constraint_geometry_backward

    recipe = getattr(trainer, "recipe", None)
    use_single_bw = (
        getattr(recipe, "optimizer_family", None) in ("axiom", "axiom_v7", "wfr_core", "unified_v19_equil", "unified_v20_equil", "unified_v21_equil", "unified_v22_equil")
        and getattr(recipe, "constraint_geometry_mode", None) == "direction_blend"
        and callable(getattr(trainer.opt_g, "backward_with_protected", None))
        and not objective_losses
        and not bool(getattr(trainer.prior, "has_regularization", False))
        and not float(getattr(recipe, "kinetic_transport_weight", 0.0) or 0.0)
        and not float(getattr(recipe, "kinetic_transport_local_weight", 0.0) or 0.0)
        and isinstance(g_adversarial_weighted, torch.Tensor)
        and g_adversarial_weighted.ndim == 0
        and g_adversarial_weighted.requires_grad
    )
    if use_single_bw:
        aux_terms = [
            term_loss
            for term_loss in (prior_loss, simplex_loss)
            if isinstance(term_loss, torch.Tensor) and term_loss.ndim == 0 and term_loss.requires_grad
        ]
        aux_loss = _sum_tensors(aux_terms) if aux_terms else None
        trainer.opt_g.backward_with_protected(g_adversarial_weighted, aux_loss)
        return
    constraint_geometry_backward(g_loss, trainer.opt_g, (g_adversarial_weighted,))


def run_native_program(trainer, batch, latent_draw, generator_batch, generator_latent_draw):
    """Execute ``d-then-g-v1`` from the compiled program."""
    with _FWAD_STEP_LOCK:
        return _run_native_program_unlocked(
            trainer, batch, latent_draw, generator_batch, generator_latent_draw
        )


def _run_native_program_unlocked(trainer, batch, latent_draw, generator_batch, generator_latent_draw):
    """Execute ``d-then-g-v1`` from the compiled program (caller holds ``_FWAD_STEP_LOCK``)."""
    from .training import noise_levels, schedule_learning_rates, update_ema
    program = trainer.program
    if program.schedule != "d-then-g-v1":
        raise ValueError(f"Unsupported native schedule {program.schedule}")
    settings = trainer.config["training"]
    independent = settings["phase_draws"] == "independent"
    if not independent and (generator_batch is not None or generator_latent_draw is not None):
        raise ValueError("Explicit generator phase draws require training.phase_draws=independent")
    step = trainer.step + 1
    scale = schedule_learning_rates(trainer, step - 1)
    input_std, output_std = noise_levels(trainer, step - 1)
    stream = trainer.streams["noise"]
    noise = ((output_std, stream), (input_std, stream))

    def penalty(term, real, fake):
        return invoke_term_critic_penalty(term, context, trainer.graph, real, fake, noise=(input_std, stream))
    thermal_coordinator = getattr(trainer, "thermal_coordinator", None)
    if thermal_coordinator is not None:
        thermal_coordinator.synchronize()
    if independent:
        with torch.no_grad():
            batch, ids, context = trainer._draw(batch, latent_draw)
    else:
        batch, ids, context = trainer._draw(batch, latent_draw)
    terms = program.adversarial_terms
    for optimizer in trainer.critic_optimizers.values():
        optimizer.zero_grad(set_to_none=True)
    per_term_records = []
    if len(terms) == 1:
        term = terms[0]
        real, fake, real_score, fake_score = _bound_scores(
            term, context, trainer.graph, "critic", term.critic_phase, first="real", noise=noise)
        d_adversarial = term.gan.d_loss(real_score, fake_score)
        if term.penalty:
            d_penalty = penalty(term, real, fake)
        else:
            d_penalty = fake.new_zeros(()) if isinstance(fake, torch.Tensor) else torch.zeros((), device=trainer.device)
        d_adversarial_weighted = term.critic_weight * d_adversarial
        d_loss = d_adversarial_weighted + d_penalty
        per_term_records.append((term.id, d_adversarial_weighted, d_penalty, d_loss, real_score, fake_score))
        d_real_score, d_fake_score, d_real_samples, d_fake_samples = real_score, fake_score, real, fake
    else:
        unweighted = []
        weighted = []
        penalties = []
        d_real_score = d_fake_score = d_real_samples = d_fake_samples = None
        for index, term in enumerate(terms):
            real, fake, real_score, fake_score = _bound_scores(
                term, context, trainer.graph, "critic", term.critic_phase, first="real", noise=noise)
            loss = term.gan.d_loss(real_score, fake_score)
            weighted_t = term.critic_weight * loss
            unweighted.append(loss)
            weighted.append(weighted_t)
            if term.penalty_fn is not None:
                pen_t = penalty(term, real, fake)
                penalties.append(pen_t)
            else:
                pen_t = fake.new_zeros(()) if isinstance(fake, torch.Tensor) else torch.zeros((), device=trainer.device)
            tot_t = weighted_t + pen_t
            per_term_records.append((term.id, weighted_t, pen_t, tot_t, real_score, fake_score))
            if index == 0:
                d_real_score, d_fake_score, d_real_samples, d_fake_samples = real_score, fake_score, real, fake
        d_adversarial = _sum_tensors(unweighted)
        d_adversarial_weighted = _sum_tensors(weighted)
        d_penalty = (
            _sum_tensors(penalties)
            if penalties
            else (
                d_fake_samples.new_zeros(())
                if isinstance(d_fake_samples, torch.Tensor)
                else torch.zeros((), device=trainer.device)
            )
        )
        d_loss = d_adversarial_weighted + d_penalty
    d_loss.backward()
    if len(terms) == 1:
        critic_checked = list(terms[0].module.parameters())
    else:
        critic_checked = []
        seen_parameters = set()
        for term in terms:
            for parameter in term.module.parameters():
                if id(parameter) in seen_parameters:
                    continue
                seen_parameters.add(id(parameter))
                critic_checked.append(parameter)
    trainer._refuse_nonfinite(d_loss, "Nonfinite discriminator loss; run stopped",
                              [("Nonfinite discriminator gradient; run stopped", critic_checked)])
    with torch.no_grad():
        zero_scalar = torch.zeros((), dtype=torch.float32, device=trainer.device)
        one_scalar = torch.ones((), dtype=torch.float32, device=trainer.device)
        half_scalar = torch.full((), 0.5, dtype=torch.float32, device=trainer.device)
        try:
            c_grads = [p.grad.detach() for p in critic_checked if p.grad is not None]
            critic_grad_norm_t = _grad_l2_norm(c_grads, zero_scalar)
        except Exception:
            critic_grad_norm_t = zero_scalar
        try:
            rs = d_real_score.detach()
            fs = d_fake_score.detach()
            critic_real_mean_t = rs.double().mean().reshape(())
            critic_fake_mean_t = fs.double().mean().reshape(())
            critic_accuracy_t = (rs > fs).float().mean().reshape(())
        except Exception:
            critic_real_mean_t = zero_scalar
            critic_fake_mean_t = zero_scalar
            critic_accuracy_t = half_scalar
        per_term_tensors = []
        for idx, (_, w_t, p_t, tot_t, r_sc_t, f_sc_t) in enumerate(per_term_records):
            if idx == 0 and r_sc_t is d_real_score and f_sc_t is d_fake_score:
                r_mean_t, f_mean_t = critic_real_mean_t, critic_fake_mean_t
            else:
                r_mean_t = r_sc_t.detach().double().mean().reshape(())
                f_mean_t = f_sc_t.detach().double().mean().reshape(())
            per_term_tensors.extend((
                w_t.detach().reshape(()),
                p_t.detach().reshape(()),
                tot_t.detach().reshape(()),
                r_mean_t,
                f_mean_t,
            ))
    explicit_guard = getattr(trainer.opt_d, 'd_guard_ratio', None)
    for optimizer in trainer.critic_optimizers.values():
        optimizer.step()
    with torch.no_grad():
        if explicit_guard is None and getattr(trainer.opt_d, 'guard', None) is not None:
            try:
                post_c_grads = [p.grad.detach() for p in critic_checked if p.grad is not None]
                post_critic_grad_norm_t = _grad_l2_norm(post_c_grads, zero_scalar)
            except Exception:
                post_critic_grad_norm_t = zero_scalar
        else:
            post_critic_grad_norm_t = zero_scalar
    saved_flags = []
    saved_bn_tracking = []
    seen_modules = set()
    for term in terms:
        if id(term.module) in seen_modules:
            continue
        seen_modules.add(id(term.module))
        flags = [parameter.requires_grad for parameter in term.module.parameters()]
        term.module.requires_grad_(False)
        saved_flags.append((term.module, flags))
        for sub in term.module.modules():
            if (
                isinstance(sub, torch.nn.modules.batchnorm._BatchNorm)
                and sub.training
                and sub.track_running_stats
            ):
                sub.track_running_stats = False
                saved_bn_tracking.append(sub)
    rhbi_mod, is_discrete_prior, use_rhbi_simplex = _rhbi_generator_context(trainer, terms, d_real_samples)
    import contextlib
    thermal_scope = thermal_coordinator.step_scope() if thermal_coordinator is not None else contextlib.nullcontext()
    try:
        with thermal_scope:
            if independent:
                batch, ids, context = trainer._draw(generator_batch, generator_latent_draw)
            gen_real_batch = batch.get("real") if isinstance(batch, dict) else d_real_samples
            pullback_kind = _select_pullback_kind(
                trainer, program, d_real_samples, context.get("latent"), ids
            )
            gen_checked = list(program.generator_parameters)
            enc_checked = list(program.encoder_parameters)
            all_gen_checked = list(program.generator_and_encoder_parameters)
            prior_checked = list(program.prior_checked) if program.prior_checked else []
            enc_grad_norm_t = zero_scalar
            if pullback_kind is not None:
                objective_losses = []
                grad_norms = {"gen": zero_scalar, "prior": zero_scalar}

                def _after_pullback_backward():
                    trainer._refuse_nonfinite(
                        zero_scalar,
                        "Nonfinite generator loss; run stopped",
                        [
                            ("Nonfinite generator/auxiliary gradient; run stopped", gen_checked),
                            ("Nonfinite prior gradient; run stopped", prior_checked),
                        ],
                    )
                    with torch.no_grad():
                        try:
                            g_grads = [p.grad.detach() for p in gen_checked if p.grad is not None]
                            grad_norms["gen"] = _grad_l2_norm(g_grads, zero_scalar)
                        except Exception:
                            grad_norms["gen"] = zero_scalar
                        try:
                            p_grads = [p.grad.detach() for p in prior_checked if p.grad is not None]
                            grad_norms["prior"] = _grad_l2_norm(p_grads, zero_scalar)
                        except Exception:
                            grad_norms["prior"] = zero_scalar

                g_loss, g_adversarial, prior_loss = _run_pullback_generator_step(
                    pullback_kind,
                    trainer,
                    terms[0],
                    context,
                    d_real_samples,
                    gen_real_batch if independent else None,
                    context["latent"],
                    ids,
                    output_std=output_std,
                    input_std=input_std,
                    stream=stream,
                    d_loss=d_loss,
                    d_penalty=d_penalty,
                    after_backward=_after_pullback_backward,
                )
                g_adversarial_weighted = terms[0].generator_weight * g_adversarial
                trainer._refuse_nonfinite(g_loss, "Nonfinite generator loss; run stopped", [])
                gen_grad_norm_t = grad_norms["gen"]
                prior_grad_norm_t = grad_norms["prior"]
            else:
                trainer.opt_g.zero_grad(set_to_none=True)
                has_joint_term = any(term.joint for term in terms)
                set_rows = getattr(trainer.opt_g, 'set_sampled_rows', None)
                rows_set = False
                if has_joint_term and set_rows is not None and ids is not None and program.prior_parameters:
                    set_rows(trainer.prior.z, ids)
                    rows_set = True
                effective_simplex = _prepare_discrete_prior_step(
                    trainer, rhbi_mod, is_discrete_prior, use_rhbi_simplex, ids, gen_real_batch
                )
                simplex_loss = None
                if len(terms) == 1:
                    term = terms[0]
                    real, fake, real_score, fake_score = _bound_scores(
                        term, context, trainer.graph, "generator", term.generator_phase, first="fake", noise=noise)
                    g_adversarial = _eval_generator_adversarial_loss(term, fake_score, real_score)
                    prior_loss, objective_losses = _generator_tail(trainer, program, context, ids, fake)
                    if effective_simplex and rhbi_mod is not None:
                        unique_ids = ids.unique() if ids is not None else None
                        simplex_loss = _rhbi_simplex_loss(trainer, rhbi_mod, unique_ids, real)
                    g_adversarial_weighted = term.generator_weight * g_adversarial
                else:
                    active_g_terms = [term for term in terms if term.generator_weight != 0.0]
                    eval_terms = active_g_terms if active_g_terms else (terms[0],)
                    unweighted = []
                    weighted = []
                    fake = None
                    for term in eval_terms:
                        real, fake, real_score, fake_score = _bound_scores(
                            term, context, trainer.graph, "generator", term.generator_phase, first="fake", noise=noise)
                        loss = _eval_generator_adversarial_loss(term, fake_score, real_score)
                        unweighted.append(loss)
                        weighted.append(term.generator_weight * loss)
                    g_adversarial = _sum_tensors(unweighted)
                    prior_loss, objective_losses = _generator_tail(trainer, program, context, ids, fake)
                    g_adversarial_weighted = _sum_tensors(weighted)
                g_loss = g_adversarial_weighted + prior_loss + sum(objective_losses)
                if simplex_loss is not None:
                    g_loss = g_loss + simplex_loss
                if not rows_set and set_rows is not None and ids is not None and program.prior_parameters:
                    set_rows(trainer.prior.z, ids)
                _generator_backward(trainer, g_loss, g_adversarial_weighted, prior_loss, simplex_loss, objective_losses)
                nonfinite_groups = [("Nonfinite generator/auxiliary gradient; run stopped", gen_checked)]
                if enc_checked:
                    nonfinite_groups.append(("Nonfinite encoder gradient; run stopped", enc_checked))
                nonfinite_groups.append(("Nonfinite prior gradient; run stopped", prior_checked))
                trainer._refuse_nonfinite(g_loss, "Nonfinite generator loss; run stopped", nonfinite_groups)
                with torch.no_grad():
                    try:
                        g_grads = [p.grad.detach() for p in all_gen_checked if p.grad is not None]
                        gen_grad_norm_t = _grad_l2_norm(g_grads, zero_scalar)
                    except Exception:
                        gen_grad_norm_t = zero_scalar
                    if enc_checked:
                        try:
                            e_grads = [p.grad.detach() for p in enc_checked if p.grad is not None]
                            enc_grad_norm_t = _grad_l2_norm(e_grads, zero_scalar)
                        except Exception:
                            enc_grad_norm_t = zero_scalar
                    try:
                        p_grads = [p.grad.detach() for p in prior_checked if p.grad is not None]
                        prior_grad_norm_t = _grad_l2_norm(p_grads, zero_scalar)
                    except Exception:
                        prior_grad_norm_t = zero_scalar
                trainer.opt_g.step()
    finally:
        clear_rows = getattr(trainer.opt_g, 'clear_sampled_rows', None)
        if clear_rows is not None:
            clear_rows()
        _clear_discrete_prior_step(trainer, rhbi_mod)
        for sub in saved_bn_tracking:
            sub.track_running_stats = True
        for module, flags in saved_flags:
            for parameter, flag in zip(module.parameters(), flags):
                parameter.requires_grad_(flag)
    update_ema(trainer.ema_graph, trainer.graph, settings["ema"])
    update_ema(trainer.ema_prior, trainer.prior, settings["ema"])
    trainer.step = step
    with torch.no_grad():
        try:
            if hasattr(trainer, 'prior') and hasattr(trainer.prior, 'z') and isinstance(trainer.prior.z, torch.Tensor):
                particle_rms_t = torch.sqrt(torch.mean(trainer.prior.z.detach() ** 2)).reshape(())
            else:
                particle_rms_t = zero_scalar
        except Exception:
            particle_rms_t = zero_scalar
        try:
            if d_fake_samples is not None and d_real_samples is not None:
                diversity_ratio_t = batch_diversity_ratio(d_fake_samples, d_real_samples)
            else:
                diversity_ratio_t = one_scalar
        except Exception:
            diversity_ratio_t = one_scalar

    n_objectives = len(objective_losses)
    has_encoder_norm = bool(enc_checked)
    transfer_list = [d_loss, d_adversarial, d_adversarial_weighted,
        g_adversarial_weighted, g_loss, g_adversarial, prior_loss, d_penalty,
        critic_real_mean_t, critic_fake_mean_t, critic_accuracy_t,
        critic_grad_norm_t, post_critic_grad_norm_t, gen_grad_norm_t, prior_grad_norm_t,
        particle_rms_t, diversity_ratio_t,
        *objective_losses,
        *per_term_tensors]
    if has_encoder_norm:
        transfer_list.append(enc_grad_norm_t)
    values = trainer._metric_transfer(transfer_list)
    row = dict(zip(("d_loss", "d_adversarial", "d_adversarial_weighted",
                    "g_adversarial_weighted", "g_loss", "g_adversarial",
                    "prior_loss", "gradient_penalty"), values[:8]))
    (raw_real_mean, raw_fake_mean, raw_acc,
     raw_gn_critic, raw_post_gn_critic, raw_gn_gen, raw_gn_prior,
     raw_particle_rms, raw_diversity_ratio) = values[8:17]
    critic_real_mean = float(raw_real_mean) if math.isfinite(raw_real_mean) else 0.0
    critic_fake_mean = float(raw_fake_mean) if math.isfinite(raw_fake_mean) else 0.0
    critic_margin = critic_real_mean - critic_fake_mean
    if not math.isfinite(critic_margin):
        critic_margin = 0.0
    critic_accuracy = float(raw_acc) if math.isfinite(raw_acc) else 0.5
    critic_grad_norm = float(raw_gn_critic) if math.isfinite(raw_gn_critic) else 0.0
    gen_grad_norm = float(raw_gn_gen) if math.isfinite(raw_gn_gen) else 0.0
    prior_grad_norm = float(raw_gn_prior) if math.isfinite(raw_gn_prior) else 0.0
    particle_rms = float(raw_particle_rms) if math.isfinite(raw_particle_rms) else 0.0
    diversity_ratio = float(raw_diversity_ratio) if math.isfinite(raw_diversity_ratio) else 1.0
    if explicit_guard is not None:
        d_guard_ratio = float(explicit_guard or 1.0)
    elif getattr(trainer.opt_d, 'guard', None) is not None and critic_grad_norm > 0.0:
        d_guard_ratio = float(raw_post_gn_critic) / critic_grad_norm if math.isfinite(raw_post_gn_critic) else 1.0
    else:
        d_guard_ratio = 1.0

    row.update(
        event="train", step=step, objectives=values[17:17 + n_objectives], lr_scale=scale,
        critic_real_mean=critic_real_mean,
        critic_fake_mean=critic_fake_mean,
        critic_margin=critic_margin,
        critic_accuracy=critic_accuracy,
        grad_norm_critic=critic_grad_norm,
        grad_norm_generator=gen_grad_norm,
        grad_norm_prior=prior_grad_norm,
        d_guard_ratio=d_guard_ratio,
        particle_rms=particle_rms,
        diversity_ratio=diversity_ratio,
    )
    row["critic/real_mean"] = critic_real_mean
    row["critic/fake_mean"] = critic_fake_mean
    row["critic/margin"] = critic_margin
    row["critic/accuracy"] = critic_accuracy
    row["critic/thermal_scale"] = (
        thermal_coordinator.effective_scale() if thermal_coordinator is not None else 1.0
    )
    row["grad_norm/critic"] = critic_grad_norm
    row["grad_norm/generator"] = gen_grad_norm
    row["grad_norm/prior"] = prior_grad_norm
    if has_encoder_norm:
        raw_gn_enc = values[-1]
        enc_grad_norm = float(raw_gn_enc) if math.isfinite(raw_gn_enc) else 0.0
        row["grad_norm_encoder"] = enc_grad_norm
        row["grad_norm/encoder"] = enc_grad_norm
    row["optimizer/d_guard_ratio"] = d_guard_ratio
    row["prior/particle_rms"] = particle_rms
    row["diversity/ratio"] = diversity_ratio
    per_term_end = len(values) - (1 if has_encoder_norm else 0)
    per_term_values = values[17 + n_objectives:per_term_end]
    for idx, (tid, _, _, _, _, _) in enumerate(per_term_records):
        offset = idx * 5
        d_adv_w_v, d_pen_v, d_tot_v, r_mean_v, f_mean_v = per_term_values[offset:offset + 5]
        r_m = float(r_mean_v) if math.isfinite(r_mean_v) else 0.0
        f_m = float(f_mean_v) if math.isfinite(f_mean_v) else 0.0
        margin_v = r_m - f_m
        if not math.isfinite(margin_v):
            margin_v = 0.0
        eff_th, raw_th = (
            thermal_coordinator.term_scales(terms[idx]) if thermal_coordinator is not None else (1.0, 1.0)
        )
        row[f"loss/critics/{tid}/d_adversarial"] = float(d_adv_w_v)
        row[f"loss/critics/{tid}/gradient_penalty"] = float(d_pen_v)
        row[f"loss/critics/{tid}/d_total"] = float(d_tot_v)
        row[f"critic/{tid}/real_mean"] = r_m
        row[f"critic/{tid}/fake_mean"] = f_m
        row[f"critic/{tid}/margin"] = margin_v
        row[f"critic/{tid}/thermal_scale"] = eff_th
        row[f"critic/{tid}/raw_thermal_scale"] = raw_th
    return row, detach(batch)
