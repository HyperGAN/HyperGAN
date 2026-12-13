"""FP32 activation range probe and PyTorch-level selective FP16 mixed-precision lowering."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import re
from typing import Any

import torch
from torch import nn

from .spec import FP16_ACTIVATION_OVERFLOW_THRESHOLD

_SENSITIVE_OPS = frozenset({
    "layer_norm",
    "rms_norm",
    "group_norm",
    "batch_norm",
    "instance_norm",
    "adaptive_norm",
    "softmax",
    "log_softmax",
})
_SENSITIVE_HEAD_RE = re.compile(
    r"(?:^|[._])(g_rgb|palette_head|to_rgb|out_rgb|rgb_head|output_head)(?:$|[._\d])",
    re.IGNORECASE,
)
_FP32_NORM_TYPES = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.Softmax,
    nn.LogSoftmax,
)
if hasattr(nn, "RMSNorm"):
    _FP32_NORM_TYPES = (*_FP32_NORM_TYPES, nn.RMSNorm)


def _cast_floating(obj: Any, dtype: torch.dtype) -> Any:
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.dtype != dtype:
            return obj.to(dtype=dtype)
        return obj
    if isinstance(obj, tuple):
        return tuple(_cast_floating(item, dtype) for item in obj)
    if isinstance(obj, list):
        return [_cast_floating(item, dtype) for item in obj]
    if isinstance(obj, dict):
        return {k: _cast_floating(v, dtype) for k, v in obj.items()}
    return obj


def _iter_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, Mapping):
        for item in obj.values():
            yield from _iter_tensors(item)


class _DtypeBridge(nn.Module):
    """Wrap a node/module so its floating-point inputs are cast to ``compute_dtype``."""

    def __init__(
        self,
        inner: nn.Module,
        compute_dtype: torch.dtype,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.inner = inner.to(dtype=compute_dtype)
        self.compute_dtype = compute_dtype
        self.out_dtype = out_dtype

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        c_args = _cast_floating(args, self.compute_dtype)
        c_kwargs = _cast_floating(kwargs, self.compute_dtype)
        result = self.inner(*c_args, **c_kwargs)
        if self.out_dtype is not None:
            return _cast_floating(result, self.out_dtype)
        return result


class _FP32SubmoduleIsland(nn.Module):
    """Execute an internal norm/softmax submodule in FP32 and cast output back to caller dtype."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner.to(dtype=torch.float32)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        in_dtype = None
        for t in _iter_tensors(args):
            if t.is_floating_point():
                in_dtype = t.dtype
                break
        if in_dtype is None:
            for t in _iter_tensors(kwargs):
                if t.is_floating_point():
                    in_dtype = t.dtype
                    break
        out = self.inner(*_cast_floating(args, torch.float32), **_cast_floating(kwargs, torch.float32))
        if in_dtype is not None and in_dtype != torch.float32:
            return _cast_floating(out, in_dtype)
        return out


@dataclass
class ActivationProbeReport:
    """Per-module peak absolute activation summary measured on FP32 eager forward."""

    global_max_abs: float
    per_module_max_abs: dict[str, float] = field(default_factory=dict)
    overflow_risk_modules: tuple[str, ...] = ()
    fp16_overflow_risk: bool = False
    nonfinite_modules: tuple[str, ...] = ()


@dataclass
class PrecisionLoweringReport:
    """Summary of precision lowering decisions applied prior to graph export."""

    precision: str
    keep_sensitive_fp32: bool
    fp32_islands: tuple[str, ...] = ()
    overflow_protected: tuple[str, ...] = ()
    warnings: list[str] = field(default_factory=list)


def probe_activation_ranges(
    module: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    *,
    overflow_threshold: float = FP16_ACTIVATION_OVERFLOW_THRESHOLD,
) -> ActivationProbeReport:
    """Run FP32 eager forward pass recording peak ``max(|act|)`` per named submodule."""
    peaks: dict[str, float] = {}
    nonfinite: set[str] = set()
    handles = []

    def _make_hook(mod_name: str):
        def _hook(_mod, _args, output):
            for t in _iter_tensors(output):
                if not t.is_floating_point() or t.numel() == 0:
                    continue
                detached = t.detach()
                if not torch.isfinite(detached).all():
                    nonfinite.add(mod_name)
                    peaks[mod_name] = float("inf")
                    continue
                val = float(detached.abs().max().item())
                prev = peaks.get(mod_name, 0.0)
                if val > prev:
                    peaks[mod_name] = val
        return _hook

    for name, sub in module.named_modules():
        if not name:
            continue
        handles.append(sub.register_forward_hook(_make_hook(name)))

    try:
        with torch.inference_mode():
            out = module(*sample_inputs)
            for t in _iter_tensors(out):
                if t.is_floating_point() and t.numel() > 0:
                    if not torch.isfinite(t).all():
                        nonfinite.add("<output>")
                        peaks["<output>"] = float("inf")
                    else:
                        peaks["<output>"] = max(peaks.get("<output>", 0.0), float(t.detach().abs().max().item()))
    finally:
        for handle in handles:
            handle.remove()

    finite_vals = [v for v in peaks.values() if v == v and v != float("inf")]
    global_max = float("inf") if nonfinite else (max(finite_vals) if finite_vals else 0.0)
    overflow_mods = tuple(sorted(name for name, peak in peaks.items() if peak > overflow_threshold))
    return ActivationProbeReport(
        global_max_abs=global_max,
        per_module_max_abs=peaks,
        overflow_risk_modules=overflow_mods,
        fp16_overflow_risk=bool(overflow_mods or nonfinite or global_max > overflow_threshold),
        nonfinite_modules=tuple(sorted(nonfinite)),
    )


def _select_hndl_fp32_node_paths(
    export_metadata: Mapping[str, Mapping[str, Any]],
    *,
    prefix: str,
    overflow_modules: set[str],
) -> tuple[set[str], set[str]]:
    """Determine which HNDL node paths stay in FP32 and which were protected for overflow."""
    fp32_paths: set[str] = set()
    overflow_protected: set[str] = set()

    # Preserve topological order from export_metadata for top-level nodes of this ExportModule.
    top_entries: list[tuple[str, Mapping[str, Any]]] = []
    for rel_path, meta in export_metadata.items():
        full_path = f"{prefix}.{rel_path}" if prefix else rel_path
        op = str(meta.get("op") or "").lower()
        binding = str(meta.get("binding") or "")
        node_id = str(meta.get("node_id") or "")

        is_overflow = any(
            ov == full_path or ov.startswith(full_path + ".") or full_path.startswith(ov + ".")
            for ov in overflow_modules
        )
        if is_overflow:
            fp32_paths.add(rel_path)
            overflow_protected.add(full_path)

        if op in _SENSITIVE_OPS:
            fp32_paths.add(rel_path)

        if _SENSITIVE_HEAD_RE.search(binding) or _SENSITIVE_HEAD_RE.search(node_id):
            fp32_paths.add(rel_path)

        if rel_path.count(".nodes.") == 0 and rel_path.startswith("nodes."):
            top_entries.append((rel_path, meta))

    # Detect readout/palette/luminance-lock tail on top-level nodes:
    # Once we hit palette_head, g_rgb, to_rgb, or a multi-clamp luminance-lock chain
    # (colorization 7-face polytope), keep the entire tail to the final output in FP32.
    clamp_indices = [
        idx for idx, (_, meta) in enumerate(top_entries)
        if str(meta.get("op") or "").lower() == "clamp"
    ]
    tail_start: int | None = None
    for idx, (_, meta) in enumerate(top_entries):
        binding = str(meta.get("binding") or "")
        node_id = str(meta.get("node_id") or "")
        if _SENSITIVE_HEAD_RE.search(binding) or _SENSITIVE_HEAD_RE.search(node_id):
            tail_start = idx if tail_start is None else min(tail_start, idx)
            break

    # Colorization 7-face polytope has 7 consecutive clamp nodes; start tail right before the first clamp chain
    # (typically at tanh right before the luminance lock).
    if len(clamp_indices) >= 2:
        first_clamp = clamp_indices[0]
        # Walk back up to 12 nodes to catch the tanh / luma split feeding the first clamp.
        candidate = max(0, first_clamp - 12)
        for back_idx in range(first_clamp, candidate - 1, -1):
            if str(top_entries[back_idx][1].get("op") or "").lower() == "tanh":
                candidate = back_idx
                break
        tail_start = candidate if tail_start is None else min(tail_start, candidate)

    if tail_start is not None:
        for rel_path, _ in top_entries[tail_start:]:
            fp32_paths.add(rel_path)
    elif top_entries:
        # Even without a named g_rgb head, keep a terminal tanh readout in FP32.
        last_rel, last_meta = top_entries[-1]
        if str(last_meta.get("op") or "").lower() == "tanh":
            fp32_paths.add(last_rel)

    return fp32_paths, overflow_protected


def _wrap_internal_norms_fp32(module: nn.Module) -> None:
    """Keep internal PyTorch norm/softmax submodules inside FP16 composite blocks in FP32."""
    for child_name, child in list(module.named_children()):
        if isinstance(child, (_DtypeBridge, _FP32SubmoduleIsland)):
            continue
        if isinstance(child, _FP32_NORM_TYPES):
            setattr(module, child_name, _FP32SubmoduleIsland(child))
        else:
            _wrap_internal_norms_fp32(child)


def _lower_hndl_container_nodes(
    container: nn.Module,
    *,
    rel_prefix: str,
    full_prefix: str,
    fp32_rel_paths: set[str],
    keep_sensitive_fp32: bool,
    recorded_islands: list[str],
) -> None:
    """Lower every node in an HNDL ``ExportModule`` or ``_ExportSubgraph`` ModuleDict."""
    nodes = getattr(container, "nodes", None)
    if not isinstance(nodes, nn.ModuleDict):
        return

    for key in list(nodes.keys()):
        layer = nodes[key]
        rel_path = f"{rel_prefix}nodes.{key}"
        full_path = f"{full_prefix}.{rel_path}" if full_prefix else rel_path

        # Recurse into unrolled loops and block-MoE expert subgraphs so nested nodes get exact FP16/FP32 lowering.
        body = getattr(layer, "body", None)
        if body is not None and isinstance(getattr(body, "nodes", None), nn.ModuleDict):
            _lower_hndl_container_nodes(
                body,
                rel_prefix=f"{rel_path}.body.",
                full_prefix=full_prefix,
                fp32_rel_paths=fp32_rel_paths,
                keep_sensitive_fp32=keep_sensitive_fp32,
                recorded_islands=recorded_islands,
            )
            continue

        experts = getattr(layer, "experts", None)
        if isinstance(experts, nn.ModuleList) and any(isinstance(getattr(e, "nodes", None), nn.ModuleDict) for e in experts):
            for idx, exp in enumerate(experts):
                if isinstance(getattr(exp, "nodes", None), nn.ModuleDict):
                    _lower_hndl_container_nodes(
                        exp,
                        rel_prefix=f"{rel_path}.experts.{idx}.",
                        full_prefix=full_prefix,
                        fp32_rel_paths=fp32_rel_paths,
                        keep_sensitive_fp32=keep_sensitive_fp32,
                        recorded_islands=recorded_islands,
                    )
            # Router inside MoEBlockModule stays FP32 when keep_sensitive_fp32=True, else FP16.
            router = getattr(layer, "router", None)
            if isinstance(router, nn.Module):
                if keep_sensitive_fp32:
                    layer.router = _DtypeBridge(router, torch.float32)
                    recorded_islands.append(f"{full_path}.router")
                else:
                    layer.router = _DtypeBridge(router, torch.float16)
            continue

        use_fp32 = keep_sensitive_fp32 and (rel_path in fp32_rel_paths)
        if use_fp32:
            nodes[key] = _DtypeBridge(layer, torch.float32)
            recorded_islands.append(full_path)
        else:
            bridged = _DtypeBridge(layer, torch.float16)
            if keep_sensitive_fp32:
                _wrap_internal_norms_fp32(bridged.inner)
            nodes[key] = bridged


def _lower_generic_module(
    comp: nn.Module,
    *,
    full_prefix: str,
    keep_sensitive_fp32: bool,
    overflow_modules: set[str],
    recorded_islands: list[str],
    overflow_protected: set[str],
) -> nn.Module:
    """Lower a non-HNDL PyTorch component to FP16 with selective FP32 islands."""
    if keep_sensitive_fp32 and any(
        ov == full_prefix or ov.startswith(full_prefix + ".") for ov in overflow_modules
    ):
        overflow_protected.add(full_prefix)
        recorded_islands.append(full_prefix)
        return _DtypeBridge(comp, torch.float32)

    bridged = _DtypeBridge(comp, torch.float16, out_dtype=torch.float32)
    if keep_sensitive_fp32:
        _wrap_internal_norms_fp32(bridged.inner)
    return bridged


def apply_precision_lowering(
    wrapper: nn.Module,
    *,
    precision: str,
    keep_sensitive_fp32: bool = True,
    overflow_modules: tuple[str, ...] = (),
) -> tuple[nn.Module, PrecisionLoweringReport]:
    """Lower ``wrapper`` (in place on an export clone) to ``fp32`` or selective mixed ``fp16``."""
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"Resolved precision must be 'fp32' or 'fp16', got {precision!r}")
    if precision == "fp32":
        return wrapper, PrecisionLoweringReport(
            precision="fp32",
            keep_sensitive_fp32=keep_sensitive_fp32,
        )

    overflow_set = set(overflow_modules)
    recorded_islands: list[str] = []
    overflow_protected: set[str] = set()
    warnings: list[str] = []

    components = getattr(wrapper, "components", None)
    if isinstance(components, nn.ModuleDict):
        for comp_name in list(components.keys()):
            comp = components[comp_name]
            comp_prefix = f"components.{comp_name}"
            if keep_sensitive_fp32 and comp_name != "generator" and sum(p.numel() for p in comp.parameters()) == 0:
                components[comp_name] = _DtypeBridge(comp, torch.float32)
                recorded_islands.append(comp_prefix)
                continue
            meta = getattr(comp, "export_metadata", None)
            if isinstance(meta, Mapping) and isinstance(getattr(comp, "nodes", None), nn.ModuleDict):
                fp32_rel_paths, ov_prot = (
                    _select_hndl_fp32_node_paths(meta, prefix=comp_prefix, overflow_modules=overflow_set)
                    if keep_sensitive_fp32
                    else (set(), set())
                )
                overflow_protected.update(ov_prot)
                _lower_hndl_container_nodes(
                    comp,
                    rel_prefix="",
                    full_prefix=comp_prefix,
                    fp32_rel_paths=fp32_rel_paths,
                    keep_sensitive_fp32=keep_sensitive_fp32,
                    recorded_islands=recorded_islands,
                )
            else:
                components[comp_name] = _lower_generic_module(
                    comp,
                    full_prefix=comp_prefix,
                    keep_sensitive_fp32=keep_sensitive_fp32,
                    overflow_modules=overflow_set,
                    recorded_islands=recorded_islands,
                    overflow_protected=overflow_protected,
                )
        # Ensure the outer wrapper always returns FP32 at the graph output boundary.
        if hasattr(wrapper, "_cast_output_fp32"):
            wrapper._cast_output_fp32 = True
    else:
        meta = getattr(wrapper, "export_metadata", None)
        if isinstance(meta, Mapping) and isinstance(getattr(wrapper, "nodes", None), nn.ModuleDict):
            fp32_rel_paths, ov_prot = (
                _select_hndl_fp32_node_paths(meta, prefix="", overflow_modules=overflow_set)
                if keep_sensitive_fp32
                else (set(), set())
            )
            overflow_protected.update(ov_prot)
            _lower_hndl_container_nodes(
                wrapper,
                rel_prefix="",
                full_prefix="",
                fp32_rel_paths=fp32_rel_paths,
                keep_sensitive_fp32=keep_sensitive_fp32,
                recorded_islands=recorded_islands,
            )
        else:
            wrapper = _lower_generic_module(
                wrapper,
                full_prefix="",
                keep_sensitive_fp32=keep_sensitive_fp32,
                overflow_modules=overflow_set,
                recorded_islands=recorded_islands,
                overflow_protected=overflow_protected,
            )

    if overflow_modules and not keep_sensitive_fp32:
        warnings.append(
            f"FP32 calibration probe detected activations > {FP16_ACTIVATION_OVERFLOW_THRESHOLD:g} in "
            f"{len(overflow_modules)} module(s), but keep_sensitive_fp32=False disabled automatic FP32 protection."
        )
    elif overflow_protected:
        warnings.append(
            f"Protected {len(overflow_protected)} high-activation module(s) (> {FP16_ACTIVATION_OVERFLOW_THRESHOLD:g}) "
            "in FP32 to prevent FP16 overflow."
        )

    return wrapper, PrecisionLoweringReport(
        precision="fp16",
        keep_sensitive_fp32=keep_sensitive_fp32,
        fp32_islands=tuple(dict.fromkeys(recorded_islands)),
        overflow_protected=tuple(sorted(overflow_protected)),
        warnings=warnings,
    )


__all__ = [
    "ActivationProbeReport",
    "PrecisionLoweringReport",
    "_DtypeBridge",
    "_FP32SubmoduleIsland",
    "apply_precision_lowering",
    "probe_activation_ranges",
]
