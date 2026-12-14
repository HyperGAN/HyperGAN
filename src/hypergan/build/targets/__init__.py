"""Pluggable build target registry package.

PR B registers layered edge targets (``web``, ``unity``, ``unreal``, ``godot``)
here via :func:`hypergan.build.spec.register_target`.
"""
from __future__ import annotations

import importlib

_BUILTIN_TARGET_MODULES: tuple[str, ...] = (
    "web",
    "unity",
    "unreal",
    "godot",
)
_LOADED = False


def load_builtin_targets() -> None:
    """Discover and register any optional built-in target modules present in this package."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    for mod_name in _BUILTIN_TARGET_MODULES:
        try:
            mod = importlib.import_module(f".{mod_name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name in (f"{__name__}.{mod_name}", mod_name):
                continue
            raise
        register_fn = getattr(mod, "register", None)
        if callable(register_fn):
            register_fn()


__all__ = ["load_builtin_targets"]
