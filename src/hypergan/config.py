"""Torch-free, explicit configuration for the first reference runtime.

Constructor paths are trusted Python code, imported only by train/sample.
"""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path

from .engine import (
    ALLOWED_ENGINE_DEFAULT_SECTIONS,
    get_engine,
    is_default_engine_spec,
    normalize_engine_table,
    parse_defaults_spec,
    resolve_engine,
)
from .particlegan_integration import (PARTICLEGAN_DEFAULT_FIELDS, parse_particlegan_defaults,
                                     particlegan_defaults, particlegan_recipe_fields)

from .network_config import packaged_source, read_source, validate_network_args, materialize_networks

from .metrics import DEFAULT_METRICS, evaluation_warnings, objective_id, validate_metrics
from .model_file import ModelFileError, normalize_build_config, normalize_checkpoint_policy

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


VALID_TRAINING_PRECISIONS = ("float32", "bf16_channels_last")
VALID_SAMPLING_MODES = ("auto", "image", "tensor")

DEFAULT = {
    "schema_version": 1,
    "recipe": {},
    "metrics": deepcopy(DEFAULT_METRICS),
    "name": "reference/100gaussians",
    "data": {"factory": "gaussian_grid", "args": {"side": 10, "noise": 0.015}},
    "components": {
        "generator": {"factory": "hndl", "args": {"source": packaged_source("reference.hndl"), "input_shape": ["B", 4], "output_shape": ["B", 2]}, "inputs": {"x": "latent"}, "trainable": True},
        "discriminator": {"factory": "hndl", "args": {"source": packaged_source("reference.hndl"), "input_shape": ["B", 2], "output_shape": ["B", 1]}, "inputs": {"x": "candidate"}, "trainable": True},
    },
    "prior": {"kind": "particles", "args": {"num_particles": 20000, "z_dim": 4}, "initialization_device": "execution", "initialization_seed": None, "fixed_sigma": None},
    "adversarial": {"weight": 1.0},
    "gradient_penalty": {"coeff": 1.0, "kappa": 1.0, "lazy_k": 1, "anchor_weight": 1.0, "anchor_decay": 0.999},
    "prior_regularizer": {"weight": 1.0, "target_std": 1.0, "eps": 0.0001, "rows": "sampled_unique"},
    "objectives": [],
    "optimizer": {"lr": 0.0006, "d_lr_mult": 1.5, "prior_lr_mult": 10.0, "betas": [0.0, 0.999], "prior_betas": [0.0, 0.999], "implementation": "device_adam",
                  "d_guard_ratio": 5.0, "d_guard_min_steps": 200, "latent_damping_max_rate": 0.5},
    "training": {"steps": 5, "batch_size": 16, "seed": 42, "device": "cpu", "initialization": "constructor", "precision": "float32", "ema": 0.995, "lr_anneal_start": 0.6, "lr_floor": 0.05,
                 "network_lr_floor": None, "network_lr_horizon_cap": None,
                 "input_noise_std": 0.0, "input_noise_anneal_end": 0.1, "output_noise_std": 0.0, "output_noise_warmup": 0.2,
                 "phase_draws": "shared", "data_rng_device": "cpu", "data_seed_offset": 1, "prior_seed_offset": 2, "backend": {}},
    "sampling": {"count": 256, "seed": 123},
}


# Compatibility with obsolete configuration syntax. Formulation selection now
# belongs to the dependency; keep accepting only the old redundant defaults.
_REMOVED_ADVERSARIAL = {"loss_type": "logistic", "mode": "rp"}
_REMOVED_PENALTY = ("arm", "norm", "target_anneal", "total_steps", "method", "fd_eps")


def _drop_removed_fields(table, location):
    """Accept redundant historical selectors; refuse formulation selection."""
    if not isinstance(table, dict):
        return table
    table = dict(table)
    for key, only in _REMOVED_ADVERSARIAL.items():
        if key in table:
            if table[key] != only:
                raise ValueError(f"{location}.{key} = {table[key]!r} is no longer supported: ParticleGAN "
                                 f"owns the loss formulation; remove {location}.{key}")
            del table[key]
    return table

def _keys(value, allowed, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a table")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {location} fields: {', '.join(sorted(unknown))}")


def _positive(value, location, integer=False, zero=False):
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{location} must be a {'nonnegative' if zero else 'positive'} {'integer' if integer else 'number'}")


def _factory(value, builtins, location):
    if not isinstance(value, str) or (value not in builtins and (value.count(":") != 1 or not all(value.split(":")))):
        raise ValueError(f"{location}: use a builtin ID or module:object constructor")


def _spec(value, location, objectives=False):
    allowed = {"id", "factory", "args", "inputs", "weight", "detach"} if objectives else {"factory", "args", "inputs", "trainable", "reuse", "freeze_parameters", "role"}
    _keys(value, allowed, location)
    if not objectives and 'reuse' in value:
        value.setdefault('factory', 'reuse')
        if value['factory'] != 'reuse' or value.get('args') or not isinstance(value['reuse'], str):
            raise ValueError(f'{location}: reuse requires a component name and no factory/args')
    else:
        _factory(value.get("factory"), {"mse", "l1"} if objectives else {"hndl", "mlp", "linear", "identity"}, location)
    value.setdefault("args", {})
    if not isinstance(value["args"], dict):
        raise ValueError(f"{location}.args must be a table")
    if not objectives and value.get("factory") == "hndl":
        validate_network_args(value["args"], f"{location}.args")
        if "file" in value["args"]:
            value["args"]["source"] = _read_hndl_file(value["args"].pop("file"), Path(), f"{location}.args.file")
    if not isinstance(value.get("inputs"), dict) or not value["inputs"] or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in value["inputs"].items()):
        raise ValueError(f"{location}.inputs must bind argument names to context paths")
    if objectives:
        value.setdefault("weight", 1.0)
        value.setdefault("detach", ["target"] if "target" in value["inputs"] else [])
        _positive(value["weight"], f"{location}.weight", zero=True)
        if not isinstance(value["detach"], list) or any(k not in value["inputs"] for k in value["detach"]):
            raise ValueError(f"{location}.detach must list bound argument names")
    else:
        value.setdefault("trainable", True)
        if type(value["trainable"]) is not bool:
            raise ValueError(f"{location}.trainable must be boolean")
        if 'freeze_parameters' in value and (type(value['freeze_parameters']) is not bool or 'reuse' not in value):
            raise ValueError(f'{location}.freeze_parameters requires a boolean on a reused component')
        if 'reuse' in value and not value['trainable']:
            raise ValueError(f'{location}: reuse inherits trainability; use freeze_parameters for a frozen forward')
        if 'role' in value:
            if value['role'] != 'encoder':
                raise ValueError(f"{location}.role must be 'encoder' when set on a component")
            if 'reuse' in value:
                raise ValueError(f"{location}.role cannot be set on a reused component")


_TERM_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_ADVERSARIAL_TERM_FIELDS = {"id", "component", "weight", "critic_weight", "generator_weight", "penalty", "penalty_coeff", "real", "fake", "inputs", "joint"}


def _is_candidate_path(path):
    return isinstance(path, str) and (path == "candidate" or path.startswith("candidate."))


def _candidate_keys(inputs, location):
    """Validate critic candidate routes: 1 bare 'candidate' (returns None) or >=1 'candidate.<key>' (returns frozenset)."""
    bare = []
    sub = []
    for path in inputs.values():
        if path == "candidate":
            bare.append(path)
        elif isinstance(path, str) and path.startswith("candidate."):
            sub.append(path)
    if bare and sub:
        raise ValueError(f"{location}: cannot mix bare 'candidate' and 'candidate.<key>' inputs")
    if bare:
        if len(bare) != 1:
            raise ValueError(f"{location} must bind exactly one input to 'candidate'")
        return None
    if sub:
        keys = set()
        for path in sub:
            parts = path.split(".")
            if len(parts) != 2 or not parts[1]:
                raise ValueError(f"{location}: invalid candidate binding {path!r}; expected 'candidate.<key>'")
            keys.add(parts[1])
        return frozenset(keys)
    raise ValueError(f"{location} must bind exactly one input to 'candidate' (or one or more 'candidate.<key>' inputs)")


def _validate_sample_pair(real_val, fake_val, cand_keys, location):
    """Validate adversarial real/fake bindings against critic candidate keys."""
    for label, val in (("real", real_val), ("fake", fake_val)):
        if isinstance(val, str):
            if not val:
                raise ValueError(f"{location}.{label} must be a non-empty binding path")
        elif isinstance(val, dict):
            if not val:
                raise ValueError(f"{location}.{label} binding table must not be empty")
            for k, v in val.items():
                if not isinstance(k, str) or not k or "." in k:
                    raise ValueError(f"{location}.{label}: key {k!r} must be a non-empty string without dots")
                if not isinstance(v, str) or not v:
                    raise ValueError(f"{location}.{label}.{k} must be a non-empty binding path")
        else:
            raise ValueError(f"{location}.{label} must be a binding path or a table of named binding paths")
    if isinstance(real_val, dict) != isinstance(fake_val, dict):
        raise ValueError(f"{location}: real and fake must both be binding strings or both be tables with matching keys")
    if isinstance(real_val, dict):
        if set(real_val) != set(fake_val):
            raise ValueError(
                f"{location}: real and fake binding tables must have identical keys "
                f"(got {sorted(real_val)} vs {sorted(fake_val)})"
            )
        if cand_keys is None:
            raise ValueError(f"{location}: dict real/fake bindings require 'candidate.<key>' critic inputs")
        if set(real_val) != set(cand_keys):
            raise ValueError(
                f"{location}: real/fake keys {sorted(real_val)} must match critic candidate.<key> routes {sorted(cand_keys)}"
            )
    elif cand_keys is not None:
        raise ValueError(
            f"{location}: critic inputs bind 'candidate.<key>' ({sorted(cand_keys)}); "
            f"real and fake must be matching binding tables"
        )


def _iter_binding_paths(binding):
    if isinstance(binding, str):
        yield binding
    elif isinstance(binding, dict):
        yield from binding.values()


def _has_joint_adversarial(config):
    adv = config.get("adversarial")
    if isinstance(adv, dict) and adv.get("joint") is True:
        return True
    return any(
        isinstance(term, dict) and term.get("joint") is True
        for term in (config.get("adversarial_terms") or ())
    )


def _upstream_components(binding, components, *, seen=None):
    seen = set() if seen is None else seen
    for path in _iter_binding_paths(binding):
        if path == "generated" or path.startswith("generated."):
            source = "generator"
        elif path.startswith("components.") and len(path.split(".")) >= 2:
            source = path.split(".")[1]
        else:
            source = None
        if source is None or source in seen or source not in components:
            continue
        seen.add(source)
        spec = components[source]
        if "reuse" in spec:
            seen.add(spec["reuse"])
        for sub_path in spec.get("inputs", {}).values():
            _upstream_components(sub_path, components, seen=seen)
    return seen


def _trainable_upstream_components(binding, components, critics, *, _seen=None, _trainable=None):
    _seen = set() if _seen is None else _seen
    _trainable = set() if _trainable is None else _trainable
    for path in _iter_binding_paths(binding):
        if path == "generated" or path.startswith("generated."):
            source = "generator"
        elif path.startswith("components.") and len(path.split(".")) >= 2:
            source = path.split(".")[1]
        else:
            source = None
        if source is None or source in _seen or source not in components:
            continue
        _seen.add(source)
        spec = components[source]
        if "reuse" in spec:
            target = spec["reuse"]
            if (not spec.get("freeze_parameters", False)
                    and target in components
                    and components[target].get("trainable", True)
                    and target not in critics):
                _trainable.add(target)
        elif spec.get("trainable", True) and source not in critics:
            _trainable.add(source)
        for sub_path in spec.get("inputs", {}).values():
            _trainable_upstream_components(sub_path, components, critics, _seen=_seen, _trainable=_trainable)
    return _trainable


def _validate_adversarial_weights(term, location):
    for key in ("weight", "critic_weight", "generator_weight"):
        if key in term:
            _positive(term[key], f"{location}.{key}", zero=True)


def _resolve_adversarial_terms(result):
    """Normalize optional extra terms. Absent means the key is not stored.

    ``[adversarial]`` stays the implicit legacy term. These tables are further
    terms only, so they are not part of ``DEFAULT`` and do not change a legacy fingerprint.
    """
    primary = result["adversarial"]
    primary_id = primary.get("id", "adversarial")
    if "id" in primary:
        if not isinstance(primary_id, str) or _TERM_ID.fullmatch(primary_id) is None:
            raise ValueError("adversarial.id must be 1–128 letters, digits, dots, underscores or hyphens")
    if "joint" in primary:
        if type(primary["joint"]) is not bool:
            raise ValueError("adversarial.joint must be boolean")
        if not primary["joint"]:
            del primary["joint"]
    disc_cand_keys = _candidate_keys(result["components"]["discriminator"]["inputs"], "components.discriminator.inputs")
    _validate_sample_pair(
        primary.get("real", "batch.real"),
        primary.get("fake", "generated"),
        disc_cand_keys,
        "adversarial",
    )
    if "adversarial_terms" not in result:
        return
    terms = result["adversarial_terms"]
    if not isinstance(terms, list) or not terms or any(not isinstance(term, dict) for term in terms):
        raise ValueError("adversarial_terms must be a non-empty list of tables")
    components = result["components"]
    seen = {primary_id}
    for index, term in enumerate(terms):
        location = f"adversarial_terms[{index}]"
        _keys(term, _ADVERSARIAL_TERM_FIELDS, location)
        ident = term.get("id")
        if not isinstance(ident, str) or _TERM_ID.fullmatch(ident) is None:
            raise ValueError(f"{location}.id must be 1–128 letters, digits, dots, underscores or hyphens")
        if ident in seen:
            raise ValueError(f"Adversarial term ids must be unique; {ident} is repeated")
        seen.add(ident)
        component = term.get("component")
        if not isinstance(component, str) or component not in components or "reuse" in components[component]:
            raise ValueError(f"{location}.component must name an existing non-reuse component")
        term.setdefault("weight", 1.0)
        _validate_adversarial_weights(term, location)
        if "joint" in term:
            if type(term["joint"]) is not bool:
                raise ValueError(f"{location}.joint must be boolean")
            if not term["joint"]:
                del term["joint"]
        term.setdefault("penalty", False)
        if type(term["penalty"]) is not bool:
            raise ValueError(f"{location}.penalty must be boolean")
        term.setdefault("penalty_coeff", result["gradient_penalty"]["coeff"])
        _positive(term["penalty_coeff"], f"{location}.penalty_coeff", zero=True)
        if "inputs" not in term:
            term["inputs"] = deepcopy(components[component]["inputs"])
        inputs = term["inputs"]
        if not isinstance(inputs, dict) or not inputs or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in inputs.items()):
            raise ValueError(f"{location}.inputs must bind argument names to context paths")
        term_cand_keys = _candidate_keys(inputs, location)
        _validate_sample_pair(term.get("real"), term.get("fake"), term_cand_keys, location)
    result["adversarial_terms"] = terms


_SAMPLER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")


def _resolve_samplers(result):
    """Optional read-side samplers: observation settings, absent means not stored.

    A sampler maps a recorded sample (preview or fresh inference output) to
    something viewable. It never runs in the training loop, so it is recorded
    with the run (``config_values``) but is not part of the numerical fingerprint.
    """
    if "samplers" not in result:
        return
    samplers = result["samplers"]
    if not isinstance(samplers, dict) or not samplers or len(samplers) > 16:
        raise ValueError("samplers must be a table of 1-16 named samplers")
    for name, spec in samplers.items():
        location = f"samplers.{name}"
        if not isinstance(name, str) or _SAMPLER_NAME.fullmatch(name) is None:
            raise ValueError(f"{location}: sampler names are 1-32 letters, digits, dots, underscores or hyphens")
        _keys(spec, {"fn", "factory", "args", "inputs", "count", "seed"}, location)
        factory = spec.get("fn") or spec.get("factory")
        if factory is not None:
            _factory(factory, (), f"{location}.fn")
            spec["fn"] = factory
        spec.setdefault("args", {})
        if not isinstance(spec["args"], dict):
            raise ValueError(f"{location}.args must be a table")
        json.dumps(spec["args"], allow_nan=False)
        if "inputs" in spec:
            inputs = spec["inputs"]
            if not isinstance(inputs, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in inputs.items()):
                raise ValueError(f"{location}.inputs must bind argument names to output paths")
        if "count" in spec:
            _positive(spec["count"], f"{location}.count", integer=True)
            if spec["count"] > 1024:
                raise ValueError(f"{location}.count must be at most 1024")
        if "seed" in spec:
            _positive(spec["seed"], f"{location}.seed", integer=True, zero=True)


def sampler_bindings(config):
    """Output paths read by the optional named samplers."""
    return [path for spec in (config.get("samplers") or {}).values()
            for path in (spec.get("inputs") or {}).values()]


def _validate_config_aggregation(agg):
    """Validate an optional top-level [aggregation] table without importing Torch."""
    from .execution_profiles import _BUILTIN_STRATEGIES, _REGISTERED_STRATEGIES
    _keys(agg, {"strategy", "sync_every_steps", "sync_every", "outer_lr", "outer_momentum"}, "aggregation")
    if "sync_every" in agg:
        sync_alias = agg.pop("sync_every")
        if "sync_every_steps" in agg and agg["sync_every_steps"] != sync_alias:
            raise ValueError("aggregation.sync_every and aggregation.sync_every_steps must match if both are set")
        agg["sync_every_steps"] = sync_alias
    strategy = agg.get("strategy", "gradient_allreduce")
    if not isinstance(strategy, str) or not strategy:
        raise ValueError("aggregation.strategy must be a non-empty string")
    if strategy not in _BUILTIN_STRATEGIES and strategy not in _REGISTERED_STRATEGIES:
        raise ValueError(f"Unknown aggregation.strategy: {strategy}")
    sync_every_steps = agg.get("sync_every_steps", 1)
    _positive(sync_every_steps, "aggregation.sync_every_steps", integer=True)
    if strategy == "gradient_allreduce" and sync_every_steps != 1:
        raise ValueError("gradient_allreduce requires sync_every_steps = 1")
    if "outer_lr" in agg:
        _positive(agg["outer_lr"], "aggregation.outer_lr")
    if "outer_momentum" in agg:
        m = agg["outer_momentum"]
        if type(m) not in (int, float) or not math.isfinite(m) or not (0.0 <= m < 1.0):
            raise ValueError("aggregation.outer_momentum must be a finite float in [0.0, 1.0)")


def _checkpoint_cadence_warnings(result):
    checkpoints_cfg = result.get("checkpoints")
    if not isinstance(checkpoints_cfg, dict):
        return []
    keep_best = checkpoints_cfg.get("keep_best")
    if not isinstance(keep_best, dict) or not (type(keep_best.get("count")) is int and keep_best["count"] > 0):
        return []
    run_cfg = result.get("run")
    ckpt_every = run_cfg.get("checkpoint_every") if isinstance(run_cfg, dict) else None
    if type(ckpt_every) is not int or ckpt_every <= 0:
        return []
    from .metric_plugins import enabled_custom
    custom = enabled_custom(result)
    interval_specs = {
        name: spec
        for name, spec in custom.items()
        if isinstance(spec, dict) and spec.get("mode") == "snapshot" and spec.get("trigger") == "interval"
    }
    target_metric = keep_best.get("metric")
    if target_metric in interval_specs:
        targets = [target_metric]
    elif target_metric not in custom and len(interval_specs) == 1:
        targets = list(interval_specs)
    else:
        targets = []
    out = []
    for metric_name in targets:
        every_steps = interval_specs[metric_name].get("every_steps")
        if type(every_steps) is int and every_steps > 0 and every_steps % ckpt_every != 0:
            out.append(
                f"checkpoints.keep_best tracks '{metric_name}' evaluated every {every_steps} steps, "
                f"which is not divisible by checkpoint_every ({ckpt_every}); evaluation steps not "
                f"divisible by checkpoint_every will not have resumable checkpoints to retain under keep_best."
            )
    return out


def _recipe_part(config):
    """The formulation compared against the reference recipe.

    Observation, retention and launch metadata never change the formulation, and
    neither do run length (training.steps) or placement (training.device): a
    longer run or a different device is still the reference recipe. The
    fingerprint and execution identity keep recording both.
    """
    ignored = {"metrics", "format", "name_map", "samplers", "checkpoints", "run", "_source_path"}
    part = {k: v for k, v in config.items() if k not in ignored}
    if is_default_engine_spec(part.get("engine")):
        part.pop("engine", None)
    part["training"] = {k: v for k, v in part["training"].items() if k not in ("steps", "device")}
    return part


def _apply_engine_defaults(result, payload, engine_name):
    """Apply Torch-free section defaults returned by ``Engine.resolve_defaults``."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Engine {engine_name!r} resolve_defaults() must return a mapping")
    unknown = sorted(set(payload) - ALLOWED_ENGINE_DEFAULT_SECTIONS)
    if unknown:
        raise ValueError(
            f"Engine {engine_name!r} resolve_defaults() returned unsupported section(s): {', '.join(unknown)}"
        )
    if "recipe" in payload and payload["recipe"] is not None:
        if not isinstance(payload["recipe"], Mapping):
            raise ValueError(f"Engine {engine_name!r} resolve_defaults()['recipe'] must be a mapping")
        result["recipe"] = deepcopy(dict(payload["recipe"]))
        if result["recipe"]:
            result["optimizer"]["implementation"] = "recipe"
    for section in ("optimizer", "training", "gradient_penalty", "prior_regularizer", "adversarial"):
        if section not in payload or payload[section] is None:
            continue
        section_val = payload[section]
        if not isinstance(section_val, Mapping):
            raise ValueError(f"Engine {engine_name!r} resolve_defaults()[{section!r}] must be a mapping")
        extra = (
            {"id", "real", "fake", "inputs", "critic_weight", "generator_weight", "joint"}
            if section == "adversarial"
            else set()
        )
        _keys(dict(section_val), set(result[section]) | extra, f"defaults.{section}")
        result[section].update(deepcopy(dict(section_val)))
    if "prior" in payload and payload["prior"] is not None:
        prior_val = payload["prior"]
        if not isinstance(prior_val, Mapping):
            raise ValueError(f"Engine {engine_name!r} resolve_defaults()['prior'] must be a mapping")
        prior_copy = deepcopy(dict(prior_val))
        prior_args = prior_copy.pop("args", None)
        if prior_args is not None:
            if not isinstance(prior_args, Mapping):
                raise ValueError(f"Engine {engine_name!r} resolve_defaults()['prior']['args'] must be a mapping")
            result["prior"]["args"].update(dict(prior_args))
        for k, v in prior_copy.items():
            if k in ("kind", "initialization_device", "initialization_seed", "fixed_sigma"):
                result["prior"][k] = v
            else:
                result["prior"]["args"][k] = v
    default_engine_spec = None
    if "engine" in payload and payload["engine"] is not None:
        default_engine_spec = normalize_engine_table(payload["engine"], f"defaults.{engine_name}.engine")
    return default_engine_spec


def resolve_config(raw):
    """Resolve omitted defaults without importing or executing custom constructors."""
    _keys(raw, set(DEFAULT) | {"adversarial_terms", "defaults", "engine", "samplers", "format", "name_map", "checkpoints", "build", "run", "aggregation", "federated", "_source_path"}, "configuration")
    raw = dict(raw)
    if "adversarial" in raw:
        raw["adversarial"] = _drop_removed_fields(raw["adversarial"], "adversarial")
    if isinstance(raw.get("adversarial_terms"), list):
        raw["adversarial_terms"] = [_drop_removed_fields(term, f"adversarial_terms[{index}]")
                                    for index, term in enumerate(raw["adversarial_terms"])]
    removed = sorted(set(raw.get("gradient_penalty") or ()) & set(_REMOVED_PENALTY))
    if removed:
        raise ValueError(f"gradient_penalty.{removed[0]} is no longer supported: ParticleGAN owns critic "
                         "regularization; remove " + ", ".join(f"gradient_penalty.{key}" for key in removed))
    source = raw.pop("defaults", "hypergan")
    result = deepcopy(DEFAULT)
    default_engine_spec = None
    defaults_engine_name, defaults_preset = parse_defaults_spec(source)
    if defaults_engine_name is not None:
        try:
            defaults_engine = get_engine(defaults_engine_name)
        except ValueError as exc:
            raise ValueError(
                f'defaults must be "hypergan", "<engine>", or "<engine>:<preset>"; {exc}'
            ) from None
        defaults_payload = defaults_engine.resolve_defaults(defaults_preset)
        default_engine_spec = _apply_engine_defaults(result, defaults_payload, defaults_engine_name)
    for key, value in raw.items():
        if key == "recipe":
            if not isinstance(value, dict):
                raise ValueError("recipe must be a table of resolved ParticleGAN fields")
            result[key].update(deepcopy(value))
        elif key == "engine":
            user_engine = normalize_engine_table(value, "engine")
            if default_engine_spec is not None:
                same_engine = (
                    ("name" in user_engine and user_engine.get("name") == default_engine_spec.get("name"))
                    or ("factory" in user_engine and user_engine.get("factory") == default_engine_spec.get("factory"))
                )
                if same_engine:
                    merged_args = deepcopy(default_engine_spec["args"])
                    merged_args.update(user_engine["args"])
                    user_engine["args"] = merged_args
            result["engine"] = user_engine
        elif key == "components":
            # Explicit components replace the graph; no hidden old bindings survive.
            result[key] = deepcopy(value)
        elif key == "checkpoints":
            # Retention is recorded with the run, so store the normalized form.
            result[key] = normalize_checkpoint_policy(value)
        elif key == "build":
            # Build defaults are observation-only and never enter numerical fingerprints.
            result[key] = normalize_build_config(value)
        elif key in ("adversarial_terms", "samplers", "format", "name_map", "run", "aggregation", "federated", "_source_path"):
            result[key] = deepcopy(value)
        elif isinstance(result[key], dict):
            extra = (
                {'mode', 'particle_ids', 'generated', 'views', 'comparison'}
                if key == 'sampling'
                else (
                    {'id', 'real', 'fake', 'inputs', 'critic_weight', 'generator_weight', 'joint'}
                    if key == 'adversarial'
                    else ({'cadence', 'target_fps', 'max_points'} if key == 'metrics' else set())
                )
            )
            allowed = set(result[key]) | extra
            _keys(value, allowed, key)
            result[key].update(deepcopy(value))
        else:
            result[key] = deepcopy(value)
    if "engine" not in result and default_engine_spec is not None:
        result["engine"] = deepcopy(default_engine_spec)
    if result["schema_version"] != 1 or type(result["schema_version"]) is not int:
        raise ValueError("Only schema_version=1 is supported")
    if not isinstance(result["name"], str) or not result["name"]:
        raise ValueError("name must be a nonempty string")
    components = result["components"]
    if not isinstance(components, dict) or not {"generator", "discriminator"} <= set(components):
        raise ValueError("components must include generator and discriminator")
    for name, spec in components.items():
        if not name.isidentifier():
            raise ValueError("Component names must be Python identifiers")
        _spec(spec, f"components.{name}")
        materialize_networks(spec)
    for name, spec in components.items():
        if 'reuse' in spec and (name in ('generator', 'discriminator') or spec['reuse'] not in components
                               or spec['reuse'] == 'discriminator' or 'reuse' in components[spec['reuse']]):
            raise ValueError('reuse must name a non-discriminator factory component; generator/discriminator cannot be aliases')
    for name in ("generator", "discriminator"):
        if not components[name]["trainable"]:
            raise ValueError(f"The adversarial loop requires trainable {name}; frozen auxiliary modules are supported")
        if "role" in components[name]:
            raise ValueError(f"components.{name}.role cannot be set on {name}")
    _candidate_keys(components["discriminator"]["inputs"], "components.discriminator.inputs")
    _factory(result["data"]["factory"], {"gaussian_grid", "paired_linear", "image_folder"}, "data.factory")
    if not isinstance(result["data"]["args"], dict):
        raise ValueError("data.args must be a table")
    if result["prior"]["kind"] not in {"particles", "mog", "gaussian"}:
        raise ValueError("prior.kind must be particles, mog, or gaussian")
    if not isinstance(result["prior"]["args"], dict):
        raise ValueError("prior.args must be a table")
    prior = result['prior']
    if prior['initialization_device'] not in ('execution', 'cpu'):
        raise ValueError('prior.initialization_device must be execution or cpu')
    if prior['initialization_seed'] is not None:
        _positive(prior['initialization_seed'], 'prior.initialization_seed', integer=True, zero=True)
        if prior['kind'] == 'gaussian':
            raise ValueError('GaussianPrior has no initialization RNG; omit prior.initialization_seed')
    if prior['fixed_sigma'] is not None:
        _positive(prior['fixed_sigma'], 'prior.fixed_sigma', zero=True)
        if prior['kind'] != 'mog':
            raise ValueError('prior.fixed_sigma requires a MoG prior')
    if prior['kind'] == 'mog':
        if 'sigma' in prior['args']:
            _positive(prior['args']['sigma'], 'prior.args.sigma', zero=True)
            if prior['fixed_sigma'] is not None:
                raise ValueError('Choose prior.fixed_sigma or prior.args.sigma, not both')
        if 'sigma_rel' in prior['args']:
            _positive(prior['args']['sigma_rel'], 'prior.args.sigma_rel', zero=True)
    if "dtype" in result["prior"]["args"] or ("device" in result["prior"]["args"] and result["prior"]["args"]["device"] != result["training"]["device"]):
        raise ValueError("Training owns prior device and float32 dtype; omit prior.args.device/dtype or match training.device")

    gen_spec = components.get("generator", {})
    gen_inputs = gen_spec.get("inputs", {})
    latent_ports = [port for port, path in gen_inputs.items() if path == "latent"]
    latent_dim = None
    if latent_ports:
        gen_in_shape = gen_spec.get("args", {}).get("input_shape")
        if isinstance(gen_in_shape, dict):
            port_shape = gen_in_shape.get(latent_ports[0])
            if isinstance(port_shape, (list, tuple)) and len(port_shape) >= 2:
                latent_dim = port_shape[1]
        elif isinstance(gen_in_shape, (list, tuple)) and len(gen_in_shape) >= 2:
            latent_dim = gen_in_shape[1]
        user_specified_z_dim = (
            "prior" in raw
            and isinstance(raw["prior"], dict)
            and (
                "z_dim" in raw["prior"]
                or ("args" in raw["prior"] and isinstance(raw["prior"]["args"], dict) and "z_dim" in raw["prior"]["args"])
            )
        )
        if not user_specified_z_dim and latent_dim is not None and isinstance(latent_dim, int):
            prior["args"]["z_dim"] = latent_dim

    _positive(result["prior"]["args"].get("z_dim"), "prior.args.z_dim", integer=True)
    prior_z_dim = prior["args"].get("z_dim")
    if latent_dim is not None and isinstance(latent_dim, int) and prior_z_dim != latent_dim:
        raise ModelFileError(f"Latent dimension mismatch: prior.z_dim ({prior_z_dim}) does not match generator latent input dimension ({latent_dim})")

    prior_kind = prior["kind"]
    allowed_prior_args = {
        "particles": {"num_particles", "z_dim", "init_std", "device", "dtype", "learnable"},
        "gaussian": {"z_dim", "init_std", "device", "dtype"},
        "mog": {"num_particles", "z_dim", "init_std", "sigma", "sigma_rel", "device", "dtype", "learnable", "standardize"},
    }.get(prior_kind, {"z_dim", "device", "dtype"})
    unknown_prior_args = set(prior["args"]) - allowed_prior_args
    if unknown_prior_args:
        raise ValueError(f"Unknown prior field(s): {', '.join(sorted(unknown_prior_args))}")

    allowed_prior_fields = {"kind", "args", "initialization_device", "initialization_seed", "fixed_sigma"}
    unknown_prior_fields = set(prior) - allowed_prior_fields
    if unknown_prior_fields:
        raise ValueError(f"Unknown prior field(s): {', '.join(sorted(unknown_prior_fields))}")

    _validate_adversarial_weights(result["adversarial"], "adversarial")
    penalty = result["gradient_penalty"]
    for key in ("coeff", "kappa", "anchor_weight"):
        _positive(penalty[key], f"gradient_penalty.{key}", zero=True)
    _positive(penalty["lazy_k"], "gradient_penalty.lazy_k", integer=True)
    if type(penalty["anchor_decay"]) not in (int, float) or not 0 <= penalty["anchor_decay"] < 1:
        raise ValueError("gradient_penalty.anchor_decay must be in [0, 1)")
    if result["prior_regularizer"]["rows"] not in {"sampled_unique", "full"}:
        raise ValueError("prior_regularizer.rows must be sampled_unique or full")
    for key in ("weight", "target_std"):
        _positive(result["prior_regularizer"][key], f"prior_regularizer.{key}", zero=True)
    _positive(result["prior_regularizer"]["eps"], "prior_regularizer.eps")
    if not isinstance(result["objectives"], list):
        raise ValueError("objectives must be an array of tables")
    for i, term in enumerate(result["objectives"]):
        _spec(term, f"objectives[{i}]", objectives=True)
    objective_ids = []
    for term in result["objectives"]:
        if 'id' in term and (not isinstance(term['id'], str) or _TERM_ID.fullmatch(term['id']) is None):
            raise ValueError('Objective id must be 1–128 letters, digits, dots, underscores or hyphens')
        objective_ids.append(objective_id(term))
    if len(set(objective_ids)) != len(objective_ids):
        raise ValueError('Objective IDs must be unique; give repeated objectives explicit IDs')
    _resolve_adversarial_terms(result)
    if result['recipe']:
        # Persist effective values: explicit [recipe] overrides apply when the
        # corresponding scalar section field was not explicitly set, while
        # explicit scalar-section overrides continue to win.
        raw_recipe = raw.get('recipe') if isinstance(raw.get('recipe'), dict) else {}
        for (section, key), field in PARTICLEGAN_DEFAULT_FIELDS.items():
            scalar_explicit = isinstance(raw.get(section), dict) and key in raw[section]
            if field in raw_recipe and not scalar_explicit:
                val = deepcopy(raw_recipe[field])
                if key in ('betas', 'prior_betas'):
                    if val is None and key == 'prior_betas':
                        val = deepcopy(result['optimizer']['betas'])
                    elif isinstance(val, tuple):
                        val = list(val)
                result[section][key] = val
            result['recipe'][field] = deepcopy(result[section][key])
        result['recipe'].update(total_steps=result['training']['steps'],
                                batch_size=result['training']['batch_size'],
                                z_dim=result['prior']['args']['z_dim'])
        if result['prior']['kind'] in ('particles', 'mog'):
            result['recipe']['prior_kind'] = result['prior']['kind']
        else:
            # GaussianPrior is owned by HyperGAN; ParticleGAN's constructor
            # selector only describes learned particle/mixture families.
            result['recipe'].pop('prior_kind', None)
        if 'standardize' in result['prior']['args']:
            result['recipe']['standardize'] = result['prior']['args']['standardize']
        if 'num_particles' in result['prior']['args']:
            result['recipe']['num_particles'] = result['prior']['args']['num_particles']
    if 'aggregation' in result:
        _validate_config_aggregation(result['aggregation'])
    if 'federated' in result:
        from .federated.config import validate_federated_table
        result['federated'] = validate_federated_table(result['federated'])
    for key in ("lr", "d_lr_mult", "prior_lr_mult"):
        _positive(result["optimizer"][key], f"optimizer.{key}")
    if result['optimizer']['implementation'] not in ('recipe', 'device_adam', 'torch_fused_adam'):
        raise ValueError('optimizer.implementation must be recipe, device_adam or torch_fused_adam')
    for key in ("betas", "prior_betas"):
        values = result["optimizer"][key]
        if not isinstance(values, list) or len(values) != 2 or any(type(x) not in (int, float) or not 0 <= x < 1 for x in values):
            raise ValueError(f"optimizer.{key} must contain two numbers in [0,1)")
    _positive(result["optimizer"]["d_guard_ratio"], "optimizer.d_guard_ratio", zero=True)
    _positive(result["optimizer"]["d_guard_min_steps"], "optimizer.d_guard_min_steps", integer=True, zero=True)
    damping = result["optimizer"]["latent_damping_max_rate"]
    if type(damping) not in (int, float) or not 0 <= damping <= 1:
        raise ValueError("optimizer.latent_damping_max_rate must be in [0, 1]")
    if (damping > 0 and result["prior"]["kind"] == "particles" and result["prior"]["args"].get("learnable", True)
            and result["optimizer"]["prior_betas"][0] != 0):
        raise ValueError("Latent damping needs optimizer.prior_betas[0] = 0 for a particle table; "
                         "set optimizer.latent_damping_max_rate = 0 to train without it")
    for key in ("steps", "batch_size"):
        _positive(result["training"][key], f"training.{key}", integer=True)
    for key in ("ema", "lr_anneal_start", "lr_floor"):
        v = result["training"][key]
        if type(v) not in (int, float) or not 0 <= v <= 1 or (key == "ema" and v == 1):
            raise ValueError(f"Invalid training.{key}")
    training = result["training"]
    if training['initialization'] not in ('constructor', 'deterministic_orthogonal'):
        raise ValueError('training.initialization must be constructor or deterministic_orthogonal')
    if training['precision'] not in VALID_TRAINING_PRECISIONS:
        raise ValueError(
            'training.precision must be one of ' + ', '.join(VALID_TRAINING_PRECISIONS)
        )
    if training["network_lr_floor"] is not None and (type(training["network_lr_floor"]) not in (int, float)
                                                     or not 0 <= training["network_lr_floor"] <= 1):
        raise ValueError("training.network_lr_floor must be in [0, 1]; omit it to follow training.lr_floor")
    if training["network_lr_horizon_cap"] is not None:
        _positive(training["network_lr_horizon_cap"], "training.network_lr_horizon_cap", integer=True)
    for key in ("input_noise_std", "output_noise_std"):
        _positive(training[key], f"training.{key}", zero=True)
    for key, zero in (("input_noise_anneal_end", False), ("output_noise_warmup", True)):
        v = training[key]
        if type(v) not in (int, float) or not (0 <= v <= 1 if zero else 0 < v <= 1):
            raise ValueError(f"Invalid training.{key}")
    validate_device(result["training"]["device"])
    if result['training']['phase_draws'] not in ('shared', 'independent'):
        raise ValueError('training.phase_draws must be shared or independent')
    if result['training']['data_rng_device'] not in ('cpu', 'execution'):
        raise ValueError('training.data_rng_device must be cpu or execution')
    for key in ('data_seed_offset', 'prior_seed_offset'):
        _positive(result['training'][key], 'training.' + key, integer=True, zero=True)
    backend = result['training']['backend']
    _keys(backend, ('deterministic_algorithms', 'cudnn_deterministic', 'cudnn_benchmark',
                    'matmul_allow_tf32', 'cudnn_allow_tf32', 'cublas_workspace_config'), 'training.backend')
    for key, value in backend.items():
        if key == 'cublas_workspace_config':
            if value not in (':4096:8', ':16:8'):
                raise ValueError('training.backend.cublas_workspace_config must be :4096:8 or :16:8')
        elif type(value) is not bool:
            raise ValueError(f'training.backend.{key} must be boolean')
    for section in ("training", "sampling"):
        _positive(result[section]["seed"], f"{section}.seed", integer=True, zero=True)
    _positive(result["sampling"]["count"], "sampling.count", integer=True)
    sampling = result['sampling']
    if 'mode' in sampling:
        mode = sampling['mode']
        if not isinstance(mode, str) or mode not in VALID_SAMPLING_MODES:
            raise ValueError(
                'sampling.mode must be one of ' + ', '.join(VALID_SAMPLING_MODES)
            )
    if 'generated' in sampling and (not isinstance(sampling['generated'], str)
            or not sampling['generated'].startswith('components.')
            or len(sampling['generated'].split('.')) < 2):
        raise ValueError('sampling.generated must bind a component output')
    views = sampling.get('views', {})
    from .previews import NAME, MAX_EXTRA_GRIDS
    if (not isinstance(views, dict) or len(views) > MAX_EXTRA_GRIDS
            or any(not isinstance(k, str) or NAME.fullmatch(k) is None
                   or k in {'g', 'x', 'comparison'} or not isinstance(v, str) or not v
                   for k, v in views.items())):
        raise ValueError('sampling.views requires at most four uniquely named output bindings')
    comparison = sampling.get('comparison', [])
    if (not isinstance(comparison, list) or (comparison and not 2 <= len(comparison) <= 4)
            or any(not isinstance(column, dict) or set(column) != {'label', 'binding'}
                   or not isinstance(column['label'], str) or not 1 <= len(column['label']) <= 32
                   or not column['label'].isascii() or not column['label'].isprintable()
                   or not isinstance(column['binding'], str) or not column['binding']
                   for column in comparison)):
        raise ValueError('sampling.comparison requires two to four labelled image bindings')
    if sampling.get('mode') == 'tensor' and (views or comparison):
        raise ValueError("sampling.mode = 'tensor' cannot be combined with sampling.views or sampling.comparison")
    _resolve_samplers(result)
    if "engine" in result:
        result["engine"] = normalize_engine_table(result["engine"], "engine")
        active_engine = resolve_engine(result)
        validated_args = active_engine.validate_engine_args(
            deepcopy(result["engine"]["args"]),
            deepcopy(result),
        )
        if not isinstance(validated_args, Mapping):
            raise ValueError(f"Engine {active_engine.name!r} validate_engine_args() must return a mapping")
        validated_args = deepcopy(dict(validated_args))
        try:
            json.dumps(validated_args, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Engine {active_engine.name!r} validate_engine_args() returned non-JSON-serializable args: {exc}"
            ) from exc
        result["engine"]["args"] = validated_args
    validate_metrics(result)
    paths = [p for c in components.values() for p in c["inputs"].values()] + [p for t in result["objectives"] for p in t["inputs"].values()]
    adv_cfg = result.get("adversarial", {})
    for k in ("real", "fake"):
        if k in adv_cfg:
            paths.extend(_iter_binding_paths(adv_cfg[k]))
    if isinstance(adv_cfg.get("inputs"), dict):
        paths.extend(adv_cfg["inputs"].values())
    for term in result.get("adversarial_terms", ()):
        paths.extend(_iter_binding_paths(term["real"]))
        paths.extend(_iter_binding_paths(term["fake"]))
        paths.extend(term["inputs"].values())
    # Particle IDs have their own validation below, including their field name
    # in errors and requiring an output of the selected inference graph.
    inference_paths = sampling_bindings({k: v for k, v in sampling.items() if k != 'particle_ids'}, preview=True)
    paths += inference_paths + evaluation_bindings(result)
    for path in paths:
        if not isinstance(path, str) or not path or not all(path.split('.')):
            raise ValueError('I/O bindings must be nonempty dotted paths')
        parts = path.split(".")
        if parts[0] not in {"batch", "latent", "generated", "candidate", "components", "prior"}:
            raise ValueError(f"Unknown binding root: {path}")
        if parts[0] == 'prior' and (path not in ('prior.means', 'prior.sigma') or prior['kind'] != 'mog'):
            raise ValueError('prior bindings require MoG prior.means or prior.sigma')
        if parts[0] == "components" and (len(parts) < 2 or parts[1] not in components or parts[1] == "discriminator"):
            raise ValueError(f"Unknown or unavailable component binding: {path}")
    # Every declared component must participate; accidental dormant modules are not
    # an experiment. Trace the actual graph, including objective-only encoders.
    reachable = set()
    def visit(name, active):
        if name in active:
            raise ValueError(f"Cyclic component binding at {name}")
        if name in reachable:
            return
        for path in components[name]["inputs"].values():
            if path.startswith("components."):
                visit(path.split(".")[1], active | {name})
            elif path == "generated" or path.startswith("generated."):
                visit("generator", active | {name})
        reachable.add(name)
        if 'reuse' in components[name]:
            reachable.add(components[name]['reuse'])
    visit("generator", set())
    training_reachable = set(reachable)
    for binding in inference_paths:
        if binding.startswith('components.'):
            visit(binding.split('.')[1], set())
    inference_reachable = set(reachable)
    if 'particle_ids' in result['sampling']:
        binding = result['sampling']['particle_ids']
        if (not isinstance(binding, str) or len(binding.split('.')) < 3
                or binding.split('.')[0] != 'components'
                or binding.split('.')[1] not in reachable
                or not all(binding.split('.'))):
            raise ValueError('sampling.particle_ids must bind an output of the sampling dependency graph')
    reachable = training_reachable
    g_reachable = set(reachable)
    for term in result["objectives"]:
        for path in term["inputs"].values():
            if path.startswith("components."):
                visit(path.split(".")[1], set())
    for k in ("real", "fake"):
        if k in adv_cfg:
            for path in _iter_binding_paths(adv_cfg[k]):
                if isinstance(path, str) and path.startswith("components."):
                    visit(path.split(".")[1], set())
    for term in result.get("adversarial_terms", ()):
        for k in ("real", "fake"):
            for path in _iter_binding_paths(term[k]):
                if path.startswith("components."):
                    visit(path.split(".")[1], set())
    g_reachable.update(reachable)
    visit("discriminator", set())
    critic_components = {"discriminator"}
    for term in result.get("adversarial_terms", ()):
        # The scoring module is reachable, like the discriminator. Its non-candidate
        # inputs are detached conditioning and do not make that producer generator-reachable.
        critic_components.add(term["component"])
        reachable.add(term["component"])
        for path in term["inputs"].values():
            if not _is_candidate_path(path) and path.startswith("components."):
                visit(path.split(".")[1], set())
    sampling_only = inference_reachable - reachable
    if set(components) - (reachable | sampling_only):
        raise ValueError(f"Disconnected components have no effect: {sorted(set(components) - (reachable | sampling_only))}")
    for name in sorted(sampling_only):
        if "reuse" not in components[name] and components[name]["trainable"]:
            raise ValueError(
                f"Disconnected trainable component {name} is only used for sampling previews. Set trainable=false or reuse a trained network"
            )
    for name in reachable - g_reachable - critic_components:
        if components[name]["trainable"]:
            raise ValueError(f"Component {name} is only discriminator conditioning, which is detached; mark it trainable=false or bind it into a generator objective")
    trained_by_loss = set()
    for term in result["objectives"]:
        detached = set(term.get("detach", []))
        for arg, path in term["inputs"].items():
            if arg not in detached:
                trained_by_loss.update(_upstream_components(path, components))
    non_joint_real = set()
    adv_entries = [
        ("adversarial", adv_cfg.get("real", "batch.real"), adv_cfg.get("fake", "generated"), bool(adv_cfg.get("joint"))),
        *[
            (f"adversarial_terms[{i}]", term["real"], term["fake"], bool(term.get("joint")))
            for i, term in enumerate(result.get("adversarial_terms", ()))
        ],
    ]
    for loc, real_val, fake_val, is_joint in adv_entries:
        trained_by_loss.update(_upstream_components(fake_val, components))
        if is_joint:
            if not _trainable_upstream_components(real_val, components, critic_components):
                raise ValueError(
                    f"{loc}: joint = true requires 'real' to depend on at least one trainable non-critic component (e.g. an encoder)"
                )
            if not _trainable_upstream_components(fake_val, components, critic_components):
                raise ValueError(
                    f"{loc}: joint = true requires 'fake' to depend on at least one trainable non-critic component (e.g. the generator)"
                )
            trained_by_loss.update(_upstream_components(real_val, components))
        else:
            non_joint_real.update(_upstream_components(real_val, components))
    for name, spec in components.items():
        if (spec.get("role") == "encoder"
                and "reuse" not in spec
                and spec.get("trainable", True)
                and name in non_joint_real
                and name not in trained_by_loss):
            raise ValueError(
                f"Component {name!r} has role = 'encoder' and only feeds the 'real' side of a non-joint "
                f"adversarial loss, which is detached during generator updates; set joint = true on that "
                f"adversarial loss for BiGAN training (or add an objective loss)"
            )
    warnings = []
    if result["prior"]["kind"] == "gaussian":
        if result["prior_regularizer"]["weight"] != 0:
            raise ValueError("GaussianPrior has no learned table; set prior_regularizer.weight=0 explicitly")
        warnings.append("GaussianPrior has no trainable table: optimizer.prior_lr_mult and prior_betas, and prior_regularizer row settings, are not applicable.")
    elif result["prior"]["args"].get("learnable") is False:
        warnings.append("The prior table is frozen: prior optimizer settings do not apply and its regularizer contributes no trainable gradient.")
    if result['metrics']['custom']:
        warnings.append("Custom metrics execute trusted Python in bounded workers; input/output and deadlines are bounded, arbitrary allocations or descendants are not sandboxed.")
    warnings.extend(evaluation_warnings(result))
    warnings.extend(_checkpoint_cadence_warnings(result))
    match = _recipe_part(result) == _recipe_part(DEFAULT)
    if not match:
        warnings.append("Custom resolved recipe: runnable combinations are unqualified until separately evaluated.")
    has_custom_engine_factory = (
        isinstance(result.get("engine"), dict) and ":" in str(result["engine"].get("factory", ""))
    )
    if (
        any(":" in s["factory"] for s in components.values())
        or ":" in result["data"]["factory"]
        or any(":" in t["factory"] for t in result["objectives"])
        or has_custom_engine_factory
    ):
        warnings.append("Custom constructors execute trusted Python code when training or sampling; configuration is not a sandbox.")
    result["qualification"] = {"status": "pending-runtime" if match else "unqualified", "recipe_match": match, "scope": "numerical-reference", "image_quality": False, "distributed": False, "resume": False}
    result["warnings"] = warnings
    return result


def _listed_values(config, keys, *, observation=False):
    """Copy listed keys. Include extra adversarial terms only when that list is non-empty.

    A legacy resolved config and an old checkpoint both lack the key. Looking it
    up with ``get`` keeps those hashes identical and does not KeyError. Samplers
    and the ``[checkpoints]`` retention policy are observation settings: recorded
    with the run, never fingerprinted.
    """
    values = {key: deepcopy(config[key]) for key in keys if key in config}
    terms = config.get("adversarial_terms")
    if terms:
        values["adversarial_terms"] = deepcopy(terms)
    engine = config.get("engine")
    if engine is not None and (observation or not is_default_engine_spec(engine)):
        values["engine"] = deepcopy(engine)
    if observation:
        for key in ("samplers", "format", "name_map", "checkpoints", "build"):
            if config.get(key) is not None:
                values[key] = deepcopy(config[key])
    return values


def resolve_inference_config(raw):
    """Resolve an inference bundle's configuration (pruned or legacy full)."""
    if not isinstance(raw, Mapping):
        raise ValueError("Inference configuration must be a mapping")
    raw_dict = dict(raw)
    components = raw_dict.get("components")
    if isinstance(components, Mapping) and "discriminator" in components:
        return resolve_config(raw_dict)

    result = {
        "schema_version": int(raw_dict.get("schema_version", 1)),
        "name": str(raw_dict.get("name", "custom/model") or "custom/model"),
        "recipe": deepcopy(raw_dict["recipe"]) if isinstance(raw_dict.get("recipe"), Mapping) else {},
        "prior": deepcopy(DEFAULT["prior"]),
        "sampling": deepcopy(DEFAULT["sampling"]),
        "training": deepcopy(DEFAULT["training"]),
        "components": deepcopy(dict(components)) if isinstance(components, Mapping) else {},
    }
    if result["schema_version"] != 1:
        raise ValueError("Only schema_version=1 is supported")
    if isinstance(raw_dict.get("prior"), Mapping):
        prior_in = dict(raw_dict["prior"])
        if "args" in prior_in and isinstance(prior_in["args"], Mapping):
            result["prior"]["args"] = deepcopy(dict(prior_in["args"]))
            for k, v in prior_in.items():
                if k != "args":
                    result["prior"][k] = deepcopy(v)
        else:
            for k, v in prior_in.items():
                if k in ("kind", "initialization_device", "initialization_seed", "fixed_sigma"):
                    result["prior"][k] = deepcopy(v)
                else:
                    result["prior"]["args"][k] = deepcopy(v)
    if result["prior"]["kind"] not in {"particles", "mog", "gaussian"}:
        raise ValueError("prior.kind must be particles, mog, or gaussian")
    if isinstance(raw_dict.get("sampling"), Mapping):
        result["sampling"].update(deepcopy(dict(raw_dict["sampling"])))
    if isinstance(raw_dict.get("training"), Mapping):
        result["training"].update(deepcopy(dict(raw_dict["training"])))
    for opt_key in ("format", "description", "name_map", "engine"):
        if opt_key in raw_dict and raw_dict[opt_key] is not None:
            result[opt_key] = deepcopy(raw_dict[opt_key])
    if raw_dict.get("build") is not None:
        result["build"] = normalize_build_config(raw_dict["build"])
    return result


def config_values(config):
    return _listed_values(config, DEFAULT, observation=True)


def numerical_values(config):
    values = _listed_values(config, (key for key in DEFAULT if key not in ("metrics", "name")))
    # Optional declarations preserve the identity of historical resolved runs.
    if not values.get('recipe'):
        values.pop('recipe', None)
    if values.get('training', {}).get('initialization') == 'constructor':
        values['training'].pop('initialization', None)
    if values.get('training', {}).get('precision') == 'float32':
        values['training'].pop('precision', None)
    if values.get('sampling', {}).get('mode') == 'auto':
        values['sampling'].pop('mode', None)
    if isinstance(values.get('adversarial'), dict):
        values['adversarial'].pop('id', None)
        if values['adversarial'].get('joint') is False:
            values['adversarial'].pop('joint', None)
    for term in values.get('adversarial_terms') or ():
        if isinstance(term, dict) and term.get('joint') is False:
            term.pop('joint', None)
    if not _has_joint_adversarial(values) and isinstance(values.get('components'), dict):
        for spec in values['components'].values():
            if isinstance(spec, dict):
                spec.pop('role', None)
    return values



class ResumeCompatibility(int):
    """Boolean-compatible result that carries differing keys when incompatible."""
    def __new__(cls, compatible, differences=None):
        val = 1 if compatible else 0
        obj = super().__new__(cls, val)
        obj.compatible = bool(compatible)
        obj.differences = list(differences or [])
        return obj

    def __bool__(self):
        return self.compatible

    def __repr__(self):
        if not self.compatible and self.differences:
            return f"False (diff: {', '.join(self.differences)})"
        return str(self.compatible)

    def __str__(self):
        if self.compatible:
            return "compatible"
        return f"Resume configuration differs in {', '.join(self.differences)}"


def _json_same(a, b):
    try:
        return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)
    except Exception:
        return a == b


def _diff_keys(current, saved, prefix=""):
    diffs = []
    if isinstance(current, dict) and isinstance(saved, dict):
        all_keys = sorted(set(current) | set(saved))
        for k in all_keys:
            p = f"{prefix}.{k}" if prefix else k
            norm_p = "prior." + p[len("prior.args."):] if p.startswith("prior.args.") else p
            if k not in current or k not in saved:
                diffs.append(norm_p)
            elif not _json_same(current[k], saved[k]):
                if isinstance(current[k], dict) and isinstance(saved[k], dict):
                    diffs.extend(_diff_keys(current[k], saved[k], p))
                else:
                    diffs.append(norm_p)
    elif not _json_same(current, saved):
        norm_p = "prior." + prefix[len("prior.args."):] if prefix.startswith("prior.args.") else (prefix or "config")
        diffs.append(norm_p)
    return diffs


def resume_differences(config, original, *, include_observation=False,
                       allow_device_change=False, allow_batch_size_change=False) -> list[str]:
    """Return the list of specific differing section/keys between two configs for resume."""
    result = resume_compatible(
        config,
        original,
        include_observation=include_observation,
        allow_device_change=allow_device_change,
        allow_batch_size_change=allow_batch_size_change,
    )
    return getattr(result, "differences", [])


def resume_compatible(config, original, *, include_observation=False, details=False, return_differences=False,
                      allow_device_change=False, allow_batch_size_change=False):
    """Allow constant-LR extension, pinned-image skip opt-in and pixel caching.

    Keep fingerprints unchanged: existing checkpoints retain their original
    identities, and each new checkpoint records the extended configuration.
    JSON comparison preserves distinctions such as boolean vs integer arguments.
    Numerical-only distributed checkpoint configurations are accepted too.
    With ``include_observation``, the ``[checkpoints]`` retention policy is
    compared as well, like metrics and samplers.
    """
    try:
        values = config_values if include_observation else numerical_values
        current, saved = values(config), values(original)
        if include_observation:
            current.pop('name', None)
            saved.pop('name', None)
            if not _has_joint_adversarial(current) and not _has_joint_adversarial(saved):
                for side in (current, saved):
                    if isinstance(side.get('components'), dict):
                        for spec in side['components'].values():
                            if isinstance(spec, dict):
                                spec.pop('role', None)
            if 'checkpoints' in saved:
                # Retention never changes training; omitting the table means the defaults.
                for side in (current, saved):
                    side['checkpoints'] = normalize_checkpoint_policy(side.get('checkpoints'))
            else:
                # A run that recorded no policy (none set, or recorded before
                # policies were) adopts the configured one.
                current.pop('checkpoints', None)
        if allow_device_change:
            cur_dev = current['training']['device']
            sav_dev = saved['training']['device']
            validate_device(cur_dev)
            validate_device(sav_dev)
            if cur_dev != sav_dev:
                cur_p_args = current.get('prior', {}).get('args', {})
                sav_p_args = saved.get('prior', {}).get('args', {})
                if isinstance(cur_p_args, dict) and isinstance(sav_p_args, dict):
                    if cur_p_args.get('device') == cur_dev:
                        if 'device' in sav_p_args:
                            cur_p_args['device'] = sav_p_args['device']
                        else:
                            cur_p_args.pop('device', None)
                current['training']['device'] = sav_dev
        if allow_batch_size_change:
            cur_bs = current['training']['batch_size']
            sav_bs = saved['training']['batch_size']
            _positive(cur_bs, 'training.batch_size', integer=True)
            _positive(sav_bs, 'training.batch_size', integer=True)
            if cur_bs != sav_bs:
                if (isinstance(current.get('recipe'), dict) and isinstance(saved.get('recipe'), dict)
                        and current['recipe'].get('batch_size') == cur_bs
                        and saved['recipe'].get('batch_size') == sav_bs):
                    current['recipe']['batch_size'] = sav_bs
                current['training']['batch_size'] = sav_bs
        factory = 'hypergan.colorization_data:ColorizationData'
        if current.get('data', {}).get('factory') == saved.get('data', {}).get('factory') == factory:
            left, right = current['data']['args'], saved['data']['args']
            # Derived pixels are checked and source hashes still verified on
            # every access. Cache placement/presence cannot change training.
            caches = [args.get('cache_dir') for args in (left, right)]
            if all(c is None or (isinstance(c, str) and c.strip()) for c in caches):
                for args in (left, right):
                    args.pop('cache_dir', None)
            keys = {'bad_image_policy': 'error', 'max_bad_images': 100,
                    'max_consecutive_bad_images': 8}
            policies = [{k: args.get(k, default) for k, default in keys.items()}
                        for args in (left, right)]
            valid = all(p['bad_image_policy'] in ('error', 'skip')
                        and all(type(p[k]) is int and p[k] > 0
                                for k in ('max_bad_images', 'max_consecutive_bad_images'))
                        for p in policies)
            enabling = (policies[0]['bad_image_policy'] == 'skip'
                        and policies[1]['bad_image_policy'] == 'error'
                        and left.get('split', 'train') == 'train'
                        and left.get('shuffle', True) is True)
            if valid and (policies[0] == policies[1] or enabling):
                # Keep the pinned inventory and every other recipe field exact.
                # New checkpoints record the explicit policy in their config.
                for args in (left, right):
                    for key in keys:
                        args.pop(key, None)
        new_steps, old_steps = current['training']['steps'], saved['training']['steps']
        step_diff = False
        if new_steps != old_steps:
            if (type(new_steps) is not int or type(old_steps) is not int
                    or new_steps < old_steps
                    or not all(_step_independent(values['training']) for values in (current, saved))):
                step_diff = True
            else:
                current['training']['steps'] = old_steps
                if (isinstance(current.get('recipe'), dict) and isinstance(saved.get('recipe'), dict)
                        and current['recipe'].get('total_steps') == new_steps
                        and saved['recipe'].get('total_steps') == old_steps):
                    current['recipe']['total_steps'] = old_steps

        diffs = _diff_keys(current, saved)
        if step_diff and "training.steps" not in diffs:
            diffs.insert(0, "training.steps")

        return ResumeCompatibility(not diffs, diffs)
    except (KeyError, TypeError, ValueError) as exc:
        return ResumeCompatibility(False, [str(exc)])


def _step_independent(training):
    """Whether no schedule depends on the step budget: constant LRs and no noise schedule.

    Older resolved configurations lack the noise and network-LR fields; they
    had none of those schedules.
    """
    return (training['lr_floor'] == 1.0 and training.get('network_lr_floor') in (None, 1.0)
            and not training.get('input_noise_std', 0)
            and (not training.get('output_noise_std', 0) or training.get('output_noise_warmup') == 0))


def observation_fingerprint(config):
    return hashlib.sha256(json.dumps(config['metrics'], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fingerprint(config):
    """Numerical recipe identity; observation publication can change on resume."""
    return hashlib.sha256(json.dumps(numerical_values(config), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _read_hndl_file(file, base, location):
    """Read an HNDL file relative to base; a missing file is an error, never a substitute."""
    target = Path(file) if Path(file).is_absolute() else Path(base) / file
    try:
        return read_source(target)
    except OSError as exc:
        raise ValueError(f'{location}: cannot read {file}: {exc}') from exc


PACKAGED_MODELS_DIR = Path(__file__).with_name("models")


def resolve_packaged_model_path(value):
    """Resolve a bare packaged model name (with or without .toml) if no local path exists."""
    if not isinstance(value, (str, Path)):
        return None
    raw = str(value)
    if not raw or "/" in raw or "\\" in raw:
        return None
    candidate_local = Path(value)
    if candidate_local.is_absolute() or candidate_local.exists():
        return None
    stem = raw[:-5] if raw.lower().endswith(".toml") else raw
    if re.fullmatch(r"[a-z0-9][a-z0-9-]*", stem) is None:
        return None
    packaged_file = PACKAGED_MODELS_DIR / f"{stem}.toml"
    return packaged_file.resolve() if packaged_file.is_file() else None


def load_config(path):
    """Resolve a recipe or model file path, or an in-memory recipe/model mapping.

    Model files (``[networks]`` with roles and a ``[[losses]]`` list, see
    ``hypergan.model_file``) are lowered to a recipe first, so every consumer of
    a resolved configuration (fingerprints, resume, the viewer, replicated
    workers) sees the same recipe whichever form was written.
    """
    from .model_file import FORMAT, is_model_file, lower, require_networks, resolve_inheritance
    from .workspace import find_workspace, load_workspace, interpolate_model_paths
    if isinstance(path, Mapping):
        raw = deepcopy(dict(path))
        if {"warnings", "qualification"} & raw.keys():
            # A resolved configuration: re-resolve its values, keeping the
            # retention, launch and provenance tables that config_values omits.
            kept = {key: raw[key] for key in ("checkpoints", "run", "aggregation", "federated", "_source_path") if key in raw}
            raw = config_values(raw)
            raw.update(kept)
        if "extends" in raw:
            raw = resolve_inheritance(raw)
        if raw.get("format") == FORMAT:
            require_networks(raw)
        if is_model_file(raw):
            return resolve_config(lower(raw))
        return resolve_config(raw)
    raw_path = str(path)
    path = Path(path)
    if not path.exists() and path.parent.name == "examples" and (path.parent / "archive" / path.name).is_file():
        path = path.parent / "archive" / path.name
    if not path.exists():
        packaged_file = resolve_packaged_model_path(raw_path)
        if packaged_file is not None:
            path = packaged_file
    if path.is_dir():
        path = path / "model.toml" if (path / "model.toml").is_file() else path / "config.toml"
    with path.open("rb") as stream:
        raw = tomllib.load(stream)

    ws_path = find_workspace(path)
    ws_dict = load_workspace(ws_path) if ws_path else None
    ws_root = ws_path.parent if ws_path else None

    if isinstance(raw, dict) and "extends" in raw:
        raw = resolve_inheritance(raw, config_path=path, workspace_root=ws_root)
    elif isinstance(raw, dict) and is_model_file(raw) and "name" not in raw:
        raw["name"] = path.stem
    if isinstance(raw, dict) and raw.get("format") == FORMAT:
        require_networks(raw)  # A format-less engine recipe may set only [data], e.g. for data-check.

    if ws_dict is not None and isinstance(raw, dict):
        raw = interpolate_model_paths(raw, ws_dict)

    if is_model_file(raw):
        return resolve_config(lower(raw, base=path.parent))
    return resolve_config_at(raw, path.parent)



def resolve_config_at(raw, base):
    """Inline ``file``/``network_files`` references relative to ``base``, then resolve.

    ``load_config`` uses this for a TOML file; a programmatic caller holding the
    same raw tables resolves them to the identical configuration.
    """
    return resolve_config(inline_network_sources(raw, base))


def inline_network_sources(raw, base):
    """Snapshot architecture file references without applying trainer defaults."""
    base = Path(base)
    raw = deepcopy(raw)
    for component, spec in raw.get("components", {}).items():
        args = spec.get("args", {})
        network_files = args.pop('network_files', {})
        if not isinstance(network_files, dict):
            raise ValueError('args.network_files must map template names to .hndl file paths')
        if network_files:
            sources = args.setdefault('networks', {})
            if not isinstance(sources, dict) or set(sources) & set(network_files):
                raise ValueError('Specify each network template once, as source or file')
            for name, file in network_files.items():
                if not isinstance(file, str):
                    raise ValueError('args.network_files paths must be strings')
                sources[name] = _read_hndl_file(file, base, f'components.{component}.args.network_files.{name}')
        if spec.get("factory") == "hndl" and "file" in args:
            if "source" in args:
                raise ValueError("HNDL component must specify exactly one of source or file")
            args["source"] = _read_hndl_file(args.pop("file"), base, f'components.{component}.args.file')
    return raw


def validate_device(device):
    """Check a device request without importing Torch or probing hardware."""
    if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device) is None:
        raise ValueError("training.device must be cpu, cuda, or cuda:N (a nonnegative visible GPU index)")
    return device


def sampling_bindings(sampling, *, preview=False):
    """Declared inference dependencies, including optional preview-only views."""
    paths = [sampling[key] for key in ('generated', 'particle_ids') if key in sampling]
    if preview:
        paths += list(sampling.get('views', {}).values())
        paths += [column['binding'] for column in sampling.get('comparison', [])]
    return paths


def evaluation_bindings(config):
    """Explicit snapshot output and batch bindings; omitted generated uses sampling output."""
    paths = []
    for spec in config['metrics']['custom'].values():
        if spec['mode'] == 'snapshot':
            if 'generated' in spec['evaluation']:
                paths.append(spec['evaluation']['generated'])
            paths.extend(
                path for path in spec['inputs'].values()
                if path.startswith(('components.', 'batch.'))
            )
    return paths
