"""HyperGAN edge-compatible build engine (``hypergan build`` / ``hg.build``).

Importing this package is strictly Torch-free; PyTorch, HNDL, and ONNX are
imported lazily only when :func:`build` executes.
"""
from __future__ import annotations

import sys
import types

from .spec import (
    ARTIFACT_FORMAT,
    ARTIFACT_SCHEMA_VERSION,
    BATCH_MODES,
    BUILD_FIELDS,
    BUILD_HNDL_FIELDS,
    BUILD_VERIFY_FIELDS,
    CONDITIONER_MODES,
    CORE_TARGETS,
    DEFAULT_OPSET,
    LAYOUTS,
    MOE_LOWERING_MODES,
    OUTPUT_ADAPTERS,
    PHASE2_UNSUPPORTED_TARGETS,
    PRECISION_MODES,
    PRIOR_MODES,
    SINGLE_FILE_TARGETS,
    VERIFY_MODES,
    WINDOW_2D_MODES,
    BuildResult,
    BuildTargetResult,
    TargetPlugin,
    VerificationReport,
    get_target,
    list_targets,
    normalize_build_config,
    normalize_targets,
    prune_export_config,
    register_target,
    resolve_batch_for_targets,
    resolve_precision_for_targets,
)


def build(*args, **kwargs) -> BuildResult:
    """Build portable, verified edge-compute artifacts from a trained run or bundle."""
    from .pipeline import build as _build
    return _build(*args, **kwargs)


class _BuildModule(types.ModuleType):
    """Callable subpackage wrapper allowing both ``hg.build(...)`` and ``hypergan.build.*`` imports."""

    def __call__(self, *args, **kwargs) -> BuildResult:
        from ..api import build as api_build
        return api_build(*args, **kwargs)

    def __repr__(self) -> str:
        return f"<module '{self.__name__}' (callable build)>"


_self = sys.modules[__name__]
_self.__class__ = _BuildModule
sys.modules[__name__] = _self


__all__ = [
    "ARTIFACT_FORMAT",
    "ARTIFACT_SCHEMA_VERSION",
    "BATCH_MODES",
    "BUILD_FIELDS",
    "BUILD_HNDL_FIELDS",
    "BUILD_VERIFY_FIELDS",
    "CONDITIONER_MODES",
    "CORE_TARGETS",
    "DEFAULT_OPSET",
    "LAYOUTS",
    "MOE_LOWERING_MODES",
    "OUTPUT_ADAPTERS",
    "PHASE2_UNSUPPORTED_TARGETS",
    "PRECISION_MODES",
    "PRIOR_MODES",
    "SINGLE_FILE_TARGETS",
    "VERIFY_MODES",
    "WINDOW_2D_MODES",
    "BuildResult",
    "BuildTargetResult",
    "TargetPlugin",
    "VerificationReport",
    "build",
    "get_target",
    "list_targets",
    "normalize_build_config",
    "normalize_targets",
    "prune_export_config",
    "register_target",
    "resolve_batch_for_targets",
    "resolve_precision_for_targets",
]
