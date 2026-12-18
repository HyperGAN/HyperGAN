"""Pluggable trainer-level engine protocol and discovery.

Importing this module MUST remain strictly Torch-free so CLI inspection,
``hypergan validate``, and configuration resolution stay fast and lightweight.
Concrete trainers are constructed lazily inside ``create_trainer`` and
``create_replicated_trainer``.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import importlib
import importlib.metadata
import json
import re
import sys
from typing import Any, Protocol, runtime_checkable

ENGINE_ENTRY_POINT_GROUP = "hypergan.engines"
DEFAULT_ENGINE_NAME = "particlegan"
ENGINE_FIELDS = frozenset({"name", "factory", "args"})
ALLOWED_ENGINE_DEFAULT_SECTIONS = frozenset({
    "recipe",
    "optimizer",
    "training",
    "gradient_penalty",
    "prior_regularizer",
    "prior",
    "adversarial",
    "engine",
})

_ENGINE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_REGISTERED_ENGINES: dict[str, Any] = {}


@runtime_checkable
class Engine(Protocol):
    """Protocol for pluggable HyperGAN training engines.

    ``resolve_defaults`` and ``validate_engine_args`` MUST be strictly
    Torch-free (must not import ``torch``, ``numpy``, or training runtimes).
    """

    name: str

    def resolve_defaults(self, preset: str | None) -> dict[str, Any]:
        """Return default configuration sections for ``defaults = '<engine>'`` or ``'<engine>:<preset>'``."""
        ...

    def validate_engine_args(self, args: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize opaque ``[engine].args`` without importing Torch."""
        ...

    def create_trainer(self, config: dict[str, Any]) -> Any:
        """Construct a single-process trainer compatible with ``SingleProcessExecution`` and ``SingleDeviceIsland``."""
        ...

    def create_replicated_trainer(
        self,
        config: dict[str, Any],
        *,
        world_size: int,
        accumulation_steps: int,
        execution: dict[str, Any],
    ) -> Any:
        """Construct a replicated trainer compatible with ``replicated_worker`` and ``ReplicatedIsland``."""
        ...


def _particlegan_defaults_helpers():
    """Lookup ParticleGAN default helpers, honoring test monkeypatches on ``hypergan.config``."""
    cfg_mod = sys.modules.get("hypergan.config")
    if cfg_mod is not None and hasattr(cfg_mod, "particlegan_recipe_fields") and hasattr(cfg_mod, "particlegan_defaults"):
        return cfg_mod.particlegan_recipe_fields, cfg_mod.particlegan_defaults
    from .particlegan_integration import particlegan_defaults, particlegan_recipe_fields
    return particlegan_recipe_fields, particlegan_defaults


class ParticleGANEngine:
    """Built-in default HyperGAN engine wrapping ``ReferenceTrainer`` and ``ReplicatedTrainer``."""

    name: str = DEFAULT_ENGINE_NAME

    def resolve_defaults(self, preset: str | None) -> dict[str, Any]:
        recipe_fields_fn, defaults_fn = _particlegan_defaults_helpers()
        fields = recipe_fields_fn() if preset is None else recipe_fields_fn(preset)
        defaults = defaults_fn() if preset is None else defaults_fn(preset)
        resolved: dict[str, Any] = {}
        if fields:
            resolved["recipe"] = deepcopy(fields)
        for (section, key), value in defaults.items():
            resolved.setdefault(section, {})[key] = deepcopy(value)
        return resolved

    def validate_engine_args(self, args: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        del config
        if args:
            unknown = ", ".join(sorted(str(k) for k in args))
            raise ValueError(f"Unknown {self.name} engine args: {unknown}")
        return {}

    def create_trainer(self, config: dict[str, Any]) -> Any:
        from .training import ReferenceTrainer

        return ReferenceTrainer(config)

    def create_replicated_trainer(
        self,
        config: dict[str, Any],
        *,
        world_size: int,
        accumulation_steps: int,
        execution: dict[str, Any],
    ) -> Any:
        from .distributed_training import ReplicatedTrainer

        return ReplicatedTrainer(
            config,
            world_size=world_size,
            accumulation_steps=accumulation_steps,
            execution=execution,
        )


_BUILTIN_PARTICLEGAN_ENGINE = ParticleGANEngine()


def _validate_engine_instance(obj: Any, source: str) -> Engine:
    """Instantiate a class or 0-arg factory if needed and verify the ``Engine`` protocol."""
    instance = obj
    if isinstance(obj, type):
        instance = obj()
    elif not isinstance(obj, Engine) and callable(obj):
        instance = obj()

    required_methods = ("resolve_defaults", "validate_engine_args", "create_trainer", "create_replicated_trainer")
    missing = [m for m in required_methods if not callable(getattr(instance, m, None))]
    name = getattr(instance, "name", None)
    if not isinstance(name, str) or not name.strip() or _ENGINE_NAME_RE.fullmatch(name) is None:
        missing.insert(0, "name (non-empty identifier string)")
    if missing or not isinstance(instance, Engine):
        raise ValueError(
            f"Engine loaded from {source!r} does not satisfy hypergan.engine.Engine protocol; "
            f"missing/invalid: {', '.join(missing) or 'protocol attributes'}"
        )
    return instance


def _validate_factory_path(factory: Any, location: str = "engine.factory") -> str:
    if not isinstance(factory, str) or factory.count(":") != 1:
        raise ValueError(f"{location}: expected 'module:object' import path")
    mod_name, attr_path = factory.split(":", 1)
    if not mod_name or not attr_path or not all(part.isidentifier() for part in mod_name.split(".")) or not all(
        part.isidentifier() for part in attr_path.split(".")
    ):
        raise ValueError(f"{location}: invalid 'module:object' import path {factory!r}")
    return factory


def _validate_engine_name(name: Any, location: str = "engine.name") -> str:
    if not isinstance(name, str) or not name or _ENGINE_NAME_RE.fullmatch(name) is None:
        raise ValueError(
            f"{location} must be 1-128 letters, digits, dots, underscores or hyphens, got {name!r}"
        )
    return name


def _iter_entry_points() -> list[Any]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=ENGINE_ENTRY_POINT_GROUP))
    if isinstance(eps, Mapping):
        return list(eps.get(ENGINE_ENTRY_POINT_GROUP, ()))
    return [ep for ep in eps if getattr(ep, "group", None) == ENGINE_ENTRY_POINT_GROUP]


def register_engine(engine: Engine) -> None:
    """Register an in-process ``Engine`` implementation by its ``name``."""
    instance = _validate_engine_instance(engine, repr(engine))
    if instance.name == DEFAULT_ENGINE_NAME:
        raise ValueError(f"Cannot override built-in engine {DEFAULT_ENGINE_NAME!r}")
    _REGISTERED_ENGINES[instance.name] = instance


def unregister_engine(name: str) -> None:
    """Remove a previously registered in-process engine."""
    if name == DEFAULT_ENGINE_NAME:
        raise ValueError(f"Cannot unregister built-in engine {DEFAULT_ENGINE_NAME!r}")
    _REGISTERED_ENGINES.pop(name, None)


def list_engines() -> list[str]:
    """Return sorted names of discoverable engines without importing entry-point modules."""
    names = {DEFAULT_ENGINE_NAME, *_REGISTERED_ENGINES.keys()}
    for ep in _iter_entry_points():
        ep_name = getattr(ep, "name", None)
        if isinstance(ep_name, str) and ep_name:
            names.add(ep_name)
    return sorted(names)


def load_engine_from_factory(factory: str) -> Engine:
    """Import and instantiate an ``Engine`` from a ``module:object`` path."""
    factory = _validate_factory_path(factory, "engine.factory")
    mod_name, attr_path = factory.split(":", 1)
    try:
        target: Any = importlib.import_module(mod_name)
        for attr in attr_path.split("."):
            target = getattr(target, attr)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot load engine factory {factory!r}: {exc}") from exc
    return _validate_engine_instance(target, factory)


def get_engine(name: str | None = None, *, factory: str | None = None) -> Engine:
    """Resolve an ``Engine`` by registered/entry-point ``name`` or ``module:object`` ``factory``."""
    if name is not None and factory is not None:
        raise ValueError("Specify either engine name or engine factory, not both")
    if factory is not None:
        return load_engine_from_factory(factory)
    if name is None or name == DEFAULT_ENGINE_NAME:
        return _BUILTIN_PARTICLEGAN_ENGINE
    _validate_engine_name(name, "engine.name")
    if name in _REGISTERED_ENGINES:
        return _REGISTERED_ENGINES[name]
    matches = [ep for ep in _iter_entry_points() if getattr(ep, "name", None) == name]
    if matches:
        if len(matches) > 1:
            providers = ", ".join(str(getattr(ep, "value", ep)) for ep in matches)
            raise ValueError(f"Multiple entry points registered for HyperGAN engine {name!r}: {providers}")
        loaded = matches[0].load()
        return _validate_engine_instance(loaded, f"entry_point:{ENGINE_ENTRY_POINT_GROUP}:{name}")
    available = ", ".join(list_engines())
    raise ValueError(f"Unknown HyperGAN engine {name!r}; available engines: {available}")


def normalize_engine_table(spec: Any, location: str = "engine") -> dict[str, Any]:
    """Validate raw ``[engine]`` table structure and finite JSON-serializable ``args`` (Torch-free)."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"{location} must be a table")
    unknown = sorted(set(spec) - ENGINE_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown {location} field(s): {', '.join(unknown)}; expected one of {', '.join(sorted(ENGINE_FIELDS))}"
        )
    has_name = "name" in spec and spec["name"] is not None
    has_factory = "factory" in spec and spec["factory"] is not None
    if has_name and has_factory:
        raise ValueError(f"{location} needs exactly one of name, factory (found name, factory)")
    if not has_name and not has_factory:
        raise ValueError(f"{location} needs exactly one of name, factory")

    raw_args = spec.get("args", {})
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, Mapping):
        raise ValueError(f"{location}.args must be a table")
    args = deepcopy(dict(raw_args))
    try:
        json.dumps(args, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location}.args must be finite JSON-serializable: {exc}") from exc

    if has_name:
        return {"name": _validate_engine_name(spec["name"], f"{location}.name"), "args": args}
    return {"factory": _validate_factory_path(spec["factory"], f"{location}.factory"), "args": args}


def is_default_engine_spec(engine_cfg: Mapping[str, Any] | None) -> bool:
    """Return True when ``engine_cfg`` represents the implicit built-in default with no args."""
    if not engine_cfg:
        return True
    if not isinstance(engine_cfg, Mapping):
        return False
    return (
        "factory" not in engine_cfg
        and engine_cfg.get("name", DEFAULT_ENGINE_NAME) == DEFAULT_ENGINE_NAME
        and not (engine_cfg.get("args") or {})
    )


def resolve_engine(config: Mapping[str, Any] | None) -> Engine:
    """Resolve the active ``Engine`` for a resolved HyperGAN configuration."""
    if not isinstance(config, Mapping):
        return _BUILTIN_PARTICLEGAN_ENGINE
    engine_cfg = config.get("engine")
    if not engine_cfg:
        return _BUILTIN_PARTICLEGAN_ENGINE
    if not isinstance(engine_cfg, Mapping):
        raise ValueError("config['engine'] must be a table")
    if engine_cfg.get("factory"):
        return get_engine(factory=str(engine_cfg["factory"]))
    return get_engine(str(engine_cfg.get("name") or DEFAULT_ENGINE_NAME))


def parse_defaults_spec(value: Any) -> tuple[str | None, str | None]:
    """Parse ``defaults`` selector into ``(engine_name, preset)``.

    Returns ``(None, None)`` for ``"hypergan"``.
    Returns ``(engine_name, None)`` for ``"<engine>"`` (e.g. ``"particlegan"``).
    Returns ``(engine_name, preset)`` for ``"<engine>:<preset>"`` (e.g. ``"particlegan:unified_v20"``).
    """
    if value == "hypergan":
        return None, None
    if not isinstance(value, str) or not value.strip():
        raise ValueError('defaults must be "hypergan", "<engine>", or "<engine>:<preset>"')
    if ":" in value:
        raw_engine, raw_preset = value.split(":", 1)
        engine_name = raw_engine.strip()
        preset = raw_preset.strip()
        if not engine_name or not preset:
            if engine_name == DEFAULT_ENGINE_NAME:
                raise ValueError('defaults = "particlegan:<preset>" requires a nonempty ParticleGAN preset name')
            raise ValueError('defaults must be "hypergan", "<engine>", or "<engine>:<preset>" with nonempty names')
        if _ENGINE_NAME_RE.fullmatch(engine_name) is None:
            raise ValueError(f'defaults must be "hypergan", "<engine>", or "<engine>:<preset>"; invalid engine {engine_name!r}')
        return engine_name, preset
    engine_name = value.strip()
    if _ENGINE_NAME_RE.fullmatch(engine_name) is None:
        raise ValueError(f'defaults must be "hypergan", "<engine>", or "<engine>:<preset>"; invalid engine {engine_name!r}')
    return engine_name, None


def has_engine_defaults(value: Any) -> bool:
    """Return True when ``defaults`` selects any engine default or namespaced preset."""
    if value is None or value == "hypergan":
        return False
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    if ":" in stripped:
        head, tail = stripped.split(":", 1)
        return bool(head.strip()) and bool(tail.strip())
    return True


def engine_metric_definitions(config: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Collect optional Torch-free scalar metric definitions declared by the active engine.

    An engine may optionally implement ``metric_definitions(config) -> Mapping[str, Mapping[str, Any]]``
    returning ``{metric_id: {"label": ..., "unit": ..., "panel": ..., "direction": ..., "owner": ..., "description": ...}}``.
    """
    if not isinstance(config, Mapping) or is_default_engine_spec(config.get("engine")):
        return {}
    engine = resolve_engine(config)
    hook = getattr(engine, "metric_definitions", None)
    if not callable(hook):
        return {}
    raw = hook(config)
    if not raw:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Engine {engine.name!r} metric_definitions() must return a mapping")
    definitions: dict[str, dict[str, Any]] = {}
    for metric_id, spec in raw.items():
        if not isinstance(metric_id, str) or not metric_id.strip():
            raise ValueError(f"Engine {engine.name!r} metric_definitions() metric ID must be a nonempty string")
        if not isinstance(spec, Mapping):
            raise ValueError(f"Engine {engine.name!r} metric_definitions()[{metric_id!r}] must be a mapping")
        label = spec.get("label", metric_id)
        unit = spec.get("unit", "")
        source = spec.get("source", metric_id)
        panel = spec.get("panel", "Engine")
        direction = spec.get("direction", "none")
        owner = spec.get("owner", "run")
        description = spec.get("description", "")
        if not all(isinstance(v, str) for v in (label, unit, source, panel, direction, owner, description)):
            raise ValueError(f"Engine {engine.name!r} metric_definitions()[{metric_id!r}] metadata fields must be strings")
        definitions[metric_id] = {
            "source": source,
            "label": label,
            "unit": unit,
            "panel": panel,
            "direction": direction,
            "owner": owner,
            "description": description,
        }
    return definitions


__all__ = [
    "ALLOWED_ENGINE_DEFAULT_SECTIONS",
    "DEFAULT_ENGINE_NAME",
    "ENGINE_ENTRY_POINT_GROUP",
    "ENGINE_FIELDS",
    "Engine",
    "ParticleGANEngine",
    "engine_metric_definitions",
    "get_engine",
    "has_engine_defaults",
    "is_default_engine_spec",
    "list_engines",
    "load_engine_from_factory",
    "normalize_engine_table",
    "parse_defaults_spec",
    "register_engine",
    "resolve_engine",
    "unregister_engine",
]
