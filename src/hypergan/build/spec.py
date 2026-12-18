"""Torch-free specification, typed results, target registry, and config redaction for ``hypergan build``."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

from ..model_description import redact

ARTIFACT_FORMAT = "hypergan-artifact/1"
ARTIFACT_SCHEMA_VERSION = 1

CORE_TARGETS = ("bundle", "onnx", "safetensors", "pt", "pt2")
LAYER_TARGETS = ("web", "unity", "unreal", "godot")
SINGLE_FILE_TARGETS = ("onnx", "safetensors", "pt", "pt2")
PHASE2_UNSUPPORTED_TARGETS = (
    "ios",
    "coreml",
    "coreai",
    "android",
    "litert",
    "executorch",
    "pt2-aot",
)

PRECISION_MODES = ("auto", "fp16", "fp32")
BATCH_MODES = ("auto", "dynamic", "static:1")
PRIOR_MODES = ("sidecar", "inline", "both", "none")
OUTPUT_ADAPTERS = ("none", "rgb01", "rgba01", "rgba_u8")
LAYOUTS = ("nchw", "nhwc")
CONDITIONER_MODES = ("manifest", "prompt-bank", "remote-endpoint")
VERIFY_MODES = ("full", "smoke", "none")
MOE_LOWERING_MODES = ("auto", "dense", "padded")
WINDOW_2D_MODES = ("local", "unfold", "dense")

DEFAULT_OPSET = 20
MIN_OPSET = 18
MAX_OPSET = 25
DEFAULT_EXTERNAL_DATA_THRESHOLD_MB = 512

FP16_ACTIVATION_OVERFLOW_THRESHOLD = 16384.0
DEFAULT_FP32_MAX_ABS_ERR = 1e-4
DEFAULT_FP16_MIN_PSNR = 35.0
DEFAULT_FP16_MIN_SSIM = 0.98
DEFAULT_MAX_LUMA_ERR = 1e-4

BUILD_FIELDS = frozenset({
    "default_targets",
    "precision",
    "keep_sensitive_fp32",
    "opset",
    "batch",
    "bake_prior",
    "output_adapter",
    "layout",
    "conditioner",
    "include_preprocessor",
    "external_data_threshold_mb",
    "hndl",
    "verify",
})
BUILD_HNDL_FIELDS = frozenset({
    "unroll_loops",
    "moe_lowering",
    "window_2d_mode",
    "strip_autocast_checks",
})
BUILD_VERIFY_FIELDS = frozenset({
    "mode",
    "min_psnr",
    "min_ssim",
    "max_abs_err",
    "max_luma_err",
    "max_size_mb",
    "max_latency_ms",
})

_INFERENCE_TOP_LEVEL_KEYS = (
    "schema_version",
    "format",
    "name",
    "description",
    "prior",
    "components",
    "sampling",
    "recipe",
    "engine",
    "name_map",
    "build",
)
_INFERENCE_SAMPLING_KEYS = ("count", "seed", "generated", "particle_ids")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@dataclass
class BuildTargetResult(dict):
    """Per-target output metadata returned inside :class:`BuildResult`."""

    target: str
    path: Path
    files: list[str] = field(default_factory=list)
    size_bytes: int = 0
    sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "files", list(self.files))
        object.__setattr__(self, "size_bytes", int(self.size_bytes))
        dict.__init__(
            self,
            target=self.target,
            path=self.path,
            files=self.files,
            size_bytes=self.size_bytes,
            sha256=self.sha256,
        )

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(f"'BuildTargetResult' object has no attribute {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(dict(self))


@dataclass
class VerificationReport(dict):
    """Build-time ORT parity, domain-invariant, and budget verification summary."""

    mode: str
    passed: bool
    smoke_ok: bool = True
    psnr_db: float | None = None
    ssim: float | None = None
    max_abs_err: float | None = None
    mean_abs_err: float | None = None
    max_activation_abs: float | None = None
    fp16_overflow_detected: bool = False
    domain_invariants: dict[str, Any] = field(default_factory=dict)
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    total_size_bytes: int = 0
    budgets_passed: bool = True
    warnings: list[str] = field(default_factory=list)
    smoke_grid_path: Path | None = None

    def __post_init__(self) -> None:
        if self.smoke_grid_path is not None:
            object.__setattr__(self, "smoke_grid_path", Path(self.smoke_grid_path))
        object.__setattr__(self, "domain_invariants", dict(self.domain_invariants))
        object.__setattr__(self, "warnings", list(self.warnings))
        object.__setattr__(self, "total_size_bytes", int(self.total_size_bytes))
        dict.__init__(
            self,
            mode=self.mode,
            passed=bool(self.passed),
            smoke_ok=bool(self.smoke_ok),
            psnr_db=self.psnr_db,
            ssim=self.ssim,
            max_abs_err=self.max_abs_err,
            mean_abs_err=self.mean_abs_err,
            max_activation_abs=self.max_activation_abs,
            fp16_overflow_detected=bool(self.fp16_overflow_detected),
            domain_invariants=self.domain_invariants,
            latency_ms_p50=self.latency_ms_p50,
            latency_ms_p95=self.latency_ms_p95,
            total_size_bytes=self.total_size_bytes,
            budgets_passed=bool(self.budgets_passed),
            warnings=self.warnings,
            smoke_grid_path=self.smoke_grid_path,
        )

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(f"'VerificationReport' object has no attribute {name!r}")

    def to_dict(self) -> dict[str, Any]:
        out = _json_safe(dict(self))
        if isinstance(self.smoke_grid_path, Path):
            out["smoke_grid_path"] = self.smoke_grid_path.as_posix()
        return out


@dataclass
class BuildResult(dict):
    """Structured result returned by :func:`hypergan.build`."""

    output_dir: Path
    primary_artifact: Path
    manifest_path: Path | None = None
    sha256sums_path: Path | None = None
    targets: dict[str, BuildTargetResult] = field(default_factory=dict)
    step: int = 0
    run_id: str = ""
    precision: str = "fp32"
    opset: int = DEFAULT_OPSET
    verification: VerificationReport | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(self, "primary_artifact", Path(self.primary_artifact))
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path))
        if self.sha256sums_path is not None:
            object.__setattr__(self, "sha256sums_path", Path(self.sha256sums_path))
        normalized_targets: dict[str, BuildTargetResult] = {}
        for name, item in (self.targets or {}).items():
            if isinstance(item, BuildTargetResult):
                normalized_targets[str(name)] = item
            elif isinstance(item, Mapping):
                normalized_targets[str(name)] = BuildTargetResult(
                    target=str(item.get("target", name)),
                    path=Path(item["path"]),
                    files=list(item.get("files", ())),
                    size_bytes=int(item.get("size_bytes", 0)),
                    sha256=item.get("sha256"),
                )
        object.__setattr__(self, "targets", normalized_targets)
        object.__setattr__(self, "step", int(self.step))
        object.__setattr__(self, "run_id", str(self.run_id or ""))
        object.__setattr__(self, "opset", int(self.opset))
        object.__setattr__(self, "files", dict(self.files or {}))
        dict.__init__(
            self,
            output_dir=self.output_dir,
            primary_artifact=self.primary_artifact,
            manifest_path=self.manifest_path,
            sha256sums_path=self.sha256sums_path,
            targets=self.targets,
            step=self.step,
            run_id=self.run_id,
            precision=self.precision,
            opset=self.opset,
            verification=self.verification,
            files=self.files,
        )

    def __fspath__(self) -> str:
        return os.fspath(self.primary_artifact)

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(f"'BuildResult' object has no attribute {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return _json_safe({
            "output_dir": self.output_dir,
            "primary_artifact": self.primary_artifact,
            "manifest_path": self.manifest_path,
            "sha256sums_path": self.sha256sums_path,
            "targets": {name: tr.to_dict() for name, tr in self.targets.items()},
            "step": self.step,
            "run_id": self.run_id,
            "precision": self.precision,
            "opset": self.opset,
            "verification": self.verification.to_dict() if self.verification is not None else None,
            "files": self.files,
        })


@dataclass(frozen=True)
class TargetPlugin:
    """Descriptor for a build target (core format or layered kit plugin)."""

    name: str
    description: str
    kind: str = "core"  # "core" | "layer"
    default_precision: str = "fp16"
    default_batch: str = "dynamic"
    requires_onnx: bool = True
    single_file_ext: str | None = None
    builder: Callable[..., BuildTargetResult] | None = None


_TARGET_REGISTRY: dict[str, TargetPlugin] = {}


def register_target(plugin: TargetPlugin, *, replace: bool = False) -> TargetPlugin:
    """Register a core or layered build target plugin."""
    if not isinstance(plugin, TargetPlugin):
        raise TypeError("plugin must be a TargetPlugin instance")
    if plugin.kind not in ("core", "layer"):
        raise ValueError(f"Invalid target plugin kind {plugin.kind!r}; expected 'core' or 'layer'")
    name = plugin.name.strip().lower()
    if not name:
        raise ValueError("Target plugin name must be nonempty")
    if name in _TARGET_REGISTRY and not replace:
        raise ValueError(f"Build target {name!r} is already registered")
    _TARGET_REGISTRY[name] = plugin
    return plugin


def _ensure_builtin_targets() -> None:
    if not _TARGET_REGISTRY:
        for plugin in (
            TargetPlugin(
                name="bundle",
                description="Canonical hypergan-artifact/1 edge-compute directory bundle",
                kind="core",
                default_precision="fp16",
                default_batch="dynamic",
                requires_onnx=True,
                single_file_ext=None,
            ),
            TargetPlugin(
                name="onnx",
                description="Opset-20 dynamo ONNX graph + weights (+ .onnx_data if large)",
                kind="core",
                default_precision="fp16",
                default_batch="dynamic",
                requires_onnx=True,
                single_file_ext=".onnx",
            ),
            TargetPlugin(
                name="safetensors",
                description="Weights-only zero-copy SafeTensors archive with redacted metadata",
                kind="core",
                default_precision="fp32",
                default_batch="dynamic",
                requires_onnx=False,
                single_file_ext=".safetensors",
            ),
            TargetPlugin(
                name="pt",
                description="Standalone PyTorch EMA inference bundle (.pt + .sha256)",
                kind="core",
                default_precision="fp32",
                default_batch="dynamic",
                requires_onnx=False,
                single_file_ext=".pt",
            ),
            TargetPlugin(
                name="pt2",
                description="PyTorch 2 ExportedProgram archive (.pt2 + .pt2.sha256)",
                kind="core",
                default_precision="fp32",
                default_batch="dynamic",
                requires_onnx=False,
                single_file_ext=".pt2",
            ),
        ):
            _TARGET_REGISTRY[plugin.name] = plugin
    # Allow optional built-in layer targets (e.g. web/unity/unreal/godot) to self-register.
    from . import targets as _targets_pkg
    _targets_pkg.load_builtin_targets()


def list_targets() -> tuple[str, ...]:
    """Return all currently registered build target names."""
    _ensure_builtin_targets()
    return tuple(_TARGET_REGISTRY.keys())


def get_target(name: str) -> TargetPlugin:
    """Look up a registered build target plugin by name."""
    _ensure_builtin_targets()
    key = str(name).strip().lower()
    if key in _TARGET_REGISTRY:
        return _TARGET_REGISTRY[key]
    if key in PHASE2_UNSUPPORTED_TARGETS:
        raise ValueError(
            f"Build target {key!r} is not yet supported in Phase 1; "
            "build portable '-t onnx' or '-t pt2' artifacts for downstream mobile/AOT compilers."
        )
    raise ValueError(f"Unknown build target {name!r}; expected one of {', '.join(list_targets())}")


def normalize_targets(targets: str | Iterable[str] | None) -> tuple[str, ...]:
    """Parse repeatable or comma-separated target names into a deduplicated validated tuple."""
    _ensure_builtin_targets()
    if targets is None:
        return ("bundle",)
    raw_items: list[str] = []
    if isinstance(targets, str):
        raw_items.extend(part.strip() for part in targets.split(","))
    else:
        for item in targets:
            if not isinstance(item, str):
                raise ValueError(f"Build target must be a string, got {type(item).__name__}")
            raw_items.extend(part.strip() for part in item.split(","))
    seen: list[str] = []
    for raw in raw_items:
        if not raw:
            continue
        plugin = get_target(raw)
        if plugin.name not in seen:
            seen.append(plugin.name)
    if not seen:
        raise ValueError("At least one build target must be specified")
    return tuple(seen)


def resolve_precision_for_targets(precision: str, targets: tuple[str, ...]) -> str:
    """Resolve 'auto' precision based on selected build targets."""
    if precision not in PRECISION_MODES:
        raise ValueError(f"precision must be one of {', '.join(PRECISION_MODES)}, got {precision!r}")
    if precision != "auto":
        return precision
    plugins = [get_target(t) for t in targets]
    if any(p.default_precision == "fp16" for p in plugins):
        return "fp16"
    return "fp32"


def resolve_batch_for_targets(batch: str, targets: tuple[str, ...]) -> str:
    """Resolve 'auto' batch mode based on selected build targets."""
    if batch not in BATCH_MODES:
        raise ValueError(f"batch must be one of {', '.join(BATCH_MODES)}, got {batch!r}")
    if batch != "auto":
        return batch
    plugins = [get_target(t) for t in targets]
    if any(p.default_batch == "static:1" for p in plugins):
        return "static:1"
    return "dynamic"


def _check_positive_number(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    val = float(value)
    if (allow_zero and val < 0.0) or (not allow_zero and val <= 0.0):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return val


def normalize_build_config(table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and normalize an observation-only ``[build]`` model-file table."""
    if table is None:
        return {}
    if not isinstance(table, Mapping):
        raise ValueError(f"build must be a table, got {type(table).__name__}")
    unknown = sorted(set(table) - BUILD_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown field(s) in [build]: {', '.join(unknown)}; "
            f"expected one of {', '.join(sorted(BUILD_FIELDS))}"
        )
    out: dict[str, Any] = {}
    if "default_targets" in table:
        raw_targets = table["default_targets"]
        if isinstance(raw_targets, str):
            out["default_targets"] = list(normalize_targets(raw_targets))
        elif isinstance(raw_targets, (list, tuple)) and all(isinstance(x, str) for x in raw_targets):
            out["default_targets"] = list(normalize_targets(raw_targets))
        else:
            raise ValueError("build.default_targets must be a string or list of target names")
    if "precision" in table:
        prec = table["precision"]
        if prec not in PRECISION_MODES:
            raise ValueError(f"build.precision must be one of {', '.join(PRECISION_MODES)}")
        out["precision"] = prec
    if "keep_sensitive_fp32" in table:
        if type(table["keep_sensitive_fp32"]) is not bool:
            raise ValueError("build.keep_sensitive_fp32 must be boolean")
        out["keep_sensitive_fp32"] = table["keep_sensitive_fp32"]
    if "opset" in table:
        opset = table["opset"]
        if type(opset) is not int or not (MIN_OPSET <= opset <= MAX_OPSET):
            raise ValueError(f"build.opset must be an integer between {MIN_OPSET} and {MAX_OPSET}")
        out["opset"] = opset
    if "batch" in table:
        batch = table["batch"]
        if batch not in BATCH_MODES:
            raise ValueError(f"build.batch must be one of {', '.join(BATCH_MODES)}")
        out["batch"] = batch
    if "bake_prior" in table:
        bp = table["bake_prior"]
        if bp not in PRIOR_MODES:
            raise ValueError(f"build.bake_prior must be one of {', '.join(PRIOR_MODES)}")
        out["bake_prior"] = bp
    if "output_adapter" in table:
        oa = table["output_adapter"]
        if oa not in OUTPUT_ADAPTERS:
            raise ValueError(f"build.output_adapter must be one of {', '.join(OUTPUT_ADAPTERS)}")
        out["output_adapter"] = oa
    if "layout" in table:
        lay = table["layout"]
        if lay not in LAYOUTS:
            raise ValueError(f"build.layout must be one of {', '.join(LAYOUTS)}")
        out["layout"] = lay
    if "conditioner" in table:
        cond = table["conditioner"]
        if cond not in CONDITIONER_MODES:
            raise ValueError(f"build.conditioner must be one of {', '.join(CONDITIONER_MODES)}")
        out["conditioner"] = cond
    if "include_preprocessor" in table:
        if type(table["include_preprocessor"]) is not bool:
            raise ValueError("build.include_preprocessor must be boolean")
        out["include_preprocessor"] = table["include_preprocessor"]
    if "external_data_threshold_mb" in table:
        thr = table["external_data_threshold_mb"]
        if type(thr) is not int or thr < 1:
            raise ValueError("build.external_data_threshold_mb must be a positive integer")
        out["external_data_threshold_mb"] = thr
    if "hndl" in table:
        hndl_tbl = table["hndl"]
        if not isinstance(hndl_tbl, Mapping):
            raise ValueError("build.hndl must be a table")
        unk_h = sorted(set(hndl_tbl) - BUILD_HNDL_FIELDS)
        if unk_h:
            raise ValueError(
                f"Unknown field(s) in [build.hndl]: {', '.join(unk_h)}; "
                f"expected one of {', '.join(sorted(BUILD_HNDL_FIELDS))}"
            )
        hndl_out: dict[str, Any] = {}
        if "unroll_loops" in hndl_tbl:
            if type(hndl_tbl["unroll_loops"]) is not bool:
                raise ValueError("build.hndl.unroll_loops must be boolean")
            hndl_out["unroll_loops"] = hndl_tbl["unroll_loops"]
        if "moe_lowering" in hndl_tbl:
            ml = hndl_tbl["moe_lowering"]
            if ml not in MOE_LOWERING_MODES:
                raise ValueError(f"build.hndl.moe_lowering must be one of {', '.join(MOE_LOWERING_MODES)}")
            hndl_out["moe_lowering"] = ml
        if "window_2d_mode" in hndl_tbl:
            wm = hndl_tbl["window_2d_mode"]
            if wm not in WINDOW_2D_MODES:
                raise ValueError(f"build.hndl.window_2d_mode must be one of {', '.join(WINDOW_2D_MODES)}")
            hndl_out["window_2d_mode"] = "local" if wm == "unfold" else wm
        if "strip_autocast_checks" in hndl_tbl:
            if type(hndl_tbl["strip_autocast_checks"]) is not bool:
                raise ValueError("build.hndl.strip_autocast_checks must be boolean")
            hndl_out["strip_autocast_checks"] = hndl_tbl["strip_autocast_checks"]
        out["hndl"] = hndl_out
    if "verify" in table:
        ver_tbl = table["verify"]
        if not isinstance(ver_tbl, Mapping):
            raise ValueError("build.verify must be a table")
        unk_v = sorted(set(ver_tbl) - BUILD_VERIFY_FIELDS)
        if unk_v:
            raise ValueError(
                f"Unknown field(s) in [build.verify]: {', '.join(unk_v)}; "
                f"expected one of {', '.join(sorted(BUILD_VERIFY_FIELDS))}"
            )
        ver_out: dict[str, Any] = {}
        if "mode" in ver_tbl:
            mode = ver_tbl["mode"]
            if mode not in VERIFY_MODES:
                raise ValueError(f"build.verify.mode must be one of {', '.join(VERIFY_MODES)}")
            ver_out["mode"] = mode
        for num_field, allow_zero in (
            ("min_psnr", False),
            ("min_ssim", False),
            ("max_abs_err", False),
            ("max_luma_err", False),
            ("max_size_mb", False),
            ("max_latency_ms", False),
        ):
            if num_field in ver_tbl and ver_tbl[num_field] is not None:
                val = _check_positive_number(ver_tbl[num_field], f"build.verify.{num_field}", allow_zero=allow_zero)
                if num_field == "min_ssim" and val > 1.0:
                    raise ValueError("build.verify.min_ssim must be <= 1.0")
                ver_out[num_field] = val
        out["verify"] = ver_out
    return out


def prune_export_config(
    config: Mapping[str, Any] | None,
    *,
    keep_components: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return a privacy-clean, redacted inference configuration safe for exported artifacts.

    Strips training-only sections (``data``, ``losses``, ``objectives``, ``adversarial``,
    ``optimizer``, ``training``, ``metrics``, ``evaluations``, ``checkpoints``, ``run``,
    ``federated``, ``samplers``), strips ``[sampling].comparison`` and ``[sampling].views``,
    keeps only inference-required components, and redacts all local host paths via
    :func:`hypergan.model_description.redact`.
    """
    if not isinstance(config, Mapping):
        return {}

    raw_components = config.get("components")
    components = dict(raw_components) if isinstance(raw_components, Mapping) else {}
    raw_sampling = config.get("sampling")
    sampling_in = dict(raw_sampling) if isinstance(raw_sampling, Mapping) else {}

    if keep_components is None:
        needed: set[str] = set()
        visited: set[str] = set()

        def _include(comp_name: str) -> None:
            if comp_name in visited or comp_name not in components:
                return
            visited.add(comp_name)
            needed.add(comp_name)
            spec = components[comp_name]
            if not isinstance(spec, Mapping):
                return
            if isinstance(spec.get("reuse"), str):
                _include(spec["reuse"])
            inputs = spec.get("inputs")
            if isinstance(inputs, Mapping):
                for path in inputs.values():
                    if isinstance(path, str) and path.startswith("components."):
                        _include(path.split(".")[1])

        if "generator" in components:
            _include("generator")
        for key in ("generated", "particle_ids"):
            binding = sampling_in.get(key)
            if isinstance(binding, str) and binding.startswith("components."):
                _include(binding.split(".")[1])
        kept_names = needed
    else:
        kept_names = {str(name) for name in keep_components}

    pruned: dict[str, Any] = {}
    for key in _INFERENCE_TOP_LEVEL_KEYS:
        if key not in config or config[key] is None:
            continue
        if key == "components":
            pruned["components"] = {
                name: deepcopy(spec)
                for name, spec in components.items()
                if name in kept_names
            }
        elif key == "sampling":
            clean_sampling = {
                s_key: deepcopy(sampling_in[s_key])
                for s_key in _INFERENCE_SAMPLING_KEYS
                if s_key in sampling_in and sampling_in[s_key] is not None
            }
            if clean_sampling:
                pruned["sampling"] = clean_sampling
        elif key == "name_map":
            nm = config.get("name_map")
            if isinstance(nm, Mapping):
                pruned["name_map"] = {
                    str(orig): str(lowered)
                    for orig, lowered in nm.items()
                    if str(lowered) in kept_names
                }
        else:
            pruned[key] = deepcopy(config[key])

    return redact(pruned)


def sanitize_export_components(specs: Mapping[str, Any]) -> dict[str, Any]:
    """Sanitize non-executable metadata in component specs while keeping runnable args intact.

    ``bundle["components"]`` is passed directly to ``ComponentGraph(...)`` during
    ``sample()`` and ``LoadedGenerator`` loading. Blindly redacting ``args`` on
    custom Python components (e.g. ``cache_dir`` or ``root`` filesystem paths)
    corrupts constructor arguments and breaks bundle sampling with
    ``FileNotFoundError``.

    Instead:
    - For HNDL components (``factory == "hndl"``), redact local host paths inside
      ``args["source"]`` (such as comments referencing host directories) via
      :func:`hypergan.model_description.redact_text`, and redact non-runtime
      provenance keys like ``file``.
    - For all other components, preserve executable ``args`` verbatim while
      redacting non-runtime provenance metadata (``file``, ``description``).
    - Human-readable / manifest metadata in ``bundle["config"]`` continues to be
      fully pruned and redacted by :func:`prune_export_config`.
    """
    from ..model_description import redact, redact_text

    sanitized: dict[str, Any] = {}
    for name, raw_spec in specs.items():
        if not isinstance(raw_spec, Mapping):
            sanitized[str(name)] = deepcopy(raw_spec)
            continue
        spec = deepcopy(dict(raw_spec))
        for meta_key in ("file", "description"):
            if meta_key in spec:
                spec[meta_key] = redact(spec[meta_key])
        if spec.get("factory") == "hndl" and isinstance(spec.get("args"), dict):
            args = spec["args"]
            if isinstance(args.get("source"), str):
                args["source"] = redact_text(args["source"])
            if "file" in args:
                args["file"] = redact(args["file"])
        sanitized[str(name)] = spec
    return sanitized


def redact_example_input(value: Any) -> Any:
    """Strip raw training payload from conditioning values, keeping only safe shape/type specs."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": [int(d) for d in value.shape], "dtype": str(value.dtype)}
    if isinstance(value, dict):
        if (
            set(value.keys()) == {"shape", "dtype"}
            and isinstance(value.get("shape"), list)
            and isinstance(value.get("dtype"), str)
        ):
            return {"shape": list(value["shape"]), "dtype": value["dtype"]}
        if value.get("redacted") is True and "type" in value:
            return dict(value)
        return {str(k): redact_example_input(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value), "redacted": True}
    return {"type": type(value).__name__, "redacted": True}


__all__ = [
    "ARTIFACT_FORMAT",
    "ARTIFACT_SCHEMA_VERSION",
    "BATCH_MODES",
    "BUILD_FIELDS",
    "BUILD_HNDL_FIELDS",
    "BUILD_VERIFY_FIELDS",
    "CONDITIONER_MODES",
    "CORE_TARGETS",
    "DEFAULT_EXTERNAL_DATA_THRESHOLD_MB",
    "DEFAULT_FP16_MIN_PSNR",
    "DEFAULT_FP16_MIN_SSIM",
    "DEFAULT_FP32_MAX_ABS_ERR",
    "DEFAULT_MAX_LUMA_ERR",
    "DEFAULT_OPSET",
    "FP16_ACTIVATION_OVERFLOW_THRESHOLD",
    "LAYER_TARGETS",
    "LAYOUTS",
    "MAX_OPSET",
    "MIN_OPSET",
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
    "get_target",
    "list_targets",
    "normalize_build_config",
    "normalize_targets",
    "prune_export_config",
    "redact_example_input",
    "register_target",
    "resolve_batch_for_targets",
    "resolve_precision_for_targets",
]
