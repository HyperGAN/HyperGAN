"""Canonical IR preparation: HNDL static-export lowering, ``torch.export`` (.pt2), and Opset-20 dynamo ONNX."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import contextlib
import copy
from dataclasses import dataclass, field
import io
import keyword
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import nn

from ..artifacts import LoadedGenerator, _coerce_conditioning_input, _resolve_z_dim
from ..hndl_networks import HNDLNetwork, strip_autocast_checks
from ..recipes import MLP, clear_channels_last_hooks
from ..run_state import sync_directory
from ..training_flops import _sample_update
from .adapters import OutputAdapterModule
from .package import sha256_file, write_sha256_sidecar
from .spec import DEFAULT_EXTERNAL_DATA_THRESHOLD_MB, DEFAULT_OPSET, MAX_OPSET, MIN_OPSET

_EXTERNAL_DATA_HARD_LIMIT_BYTES = 1500 * 1024 * 1024


@dataclass
class PreparedBuildGraph:
    """Prepared export clone, explicit named input signature, and FP32 eager reference."""

    export_module: nn.Module
    reference_fn: Callable[[tuple[torch.Tensor, ...]], torch.Tensor]
    input_names: tuple[str, ...]
    input_specs: list[dict[str, Any]]
    output_name: str
    sample_inputs_b1: tuple[torch.Tensor, ...]
    sample_inputs_b2: tuple[torch.Tensor, ...]
    sample_output_b1: torch.Tensor
    export_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    stripped_preprocessors: list[dict[str, Any]] = field(default_factory=list)
    is_tanh_bounded: bool = False
    param_count: int = 0
    flops: int | None = None
    hndl_version: str | None = None


@dataclass
class OnnxExportResult:
    """Paths and SHA-256 digests of an emitted ONNX model (+ optional external data)."""

    onnx_path: Path
    onnx_sha256: str
    onnx_sidecar: Path | None = None
    data_path: Path | None = None
    data_sha256: str | None = None
    data_sidecar: Path | None = None
    opset: int = DEFAULT_OPSET


def _safe_arg_names(names: tuple[str, ...]) -> tuple[str, ...]:
    used = {"self"}
    out: list[str] = []
    for idx, name in enumerate(names):
        if name.isidentifier() and not keyword.iskeyword(name) and name not in used:
            cand = name
        else:
            cand = f"arg_{idx}"
            while cand in used:
                cand += "_"
        used.add(cand)
        out.append(cand)
    return tuple(out)


def _extract_hndl_graph_module(module: nn.Module) -> nn.Module | None:
    """Return the underlying HNDL GraphModule if ``module`` wraps one, else None."""
    inner = module.network if isinstance(module, (HNDLNetwork, MLP)) else module
    if hasattr(inner, "plan") and hasattr(inner, "nodes") and type(inner).__module__.startswith("hndl"):
        return inner
    return None


def _detect_unsupported_hndl_ops_018(module: nn.Module) -> list[str]:
    """Identify operators that require HNDL >= 0.19.0 ``prepare_for_export``."""
    found: list[str] = []
    for sub in module.modules():
        cls_name = type(sub).__name__
        if cls_name == "MixtureOfExperts":
            found.append("token moe")
        elif cls_name == "MoEBlockModule":
            found.append("block moe")
        elif cls_name == "LoopModule":
            found.append("structured loop")
        elif cls_name == "Attention" and getattr(sub, "window_mode", None) == "2d":
            found.append("window_mode='2d' attention")
    return sorted(set(found))


def _prepare_component_module(
    comp_name: str,
    comp_module: nn.Module,
    comp_example_inputs: dict[str, torch.Tensor],
    *,
    moe_lowering: str,
    window_2d_mode: str,
    unroll_loops: bool,
    strip_checks: bool,
    opset: int,
) -> tuple[nn.Module, dict[str, dict[str, Any]], str | None]:
    """Deep-copy a component into eval mode and run ``hndl.prepare_for_export`` when applicable."""
    cloned = copy.deepcopy(comp_module)
    clear_channels_last_hooks(cloned)
    if strip_checks:
        strip_autocast_checks(cloned)
    cloned.eval()
    for p in cloned.parameters():
        p.requires_grad_(False)

    hndl_gm = _extract_hndl_graph_module(cloned)
    if hndl_gm is None:
        return cloned, {}, None

    import hndl
    hndl_ver = getattr(hndl, "__version__", None)
    prepare_fn = getattr(hndl, "prepare_for_export", None)
    if callable(prepare_fn):
        moe_dispatch = "dense" if moe_lowering == "auto" else moe_lowering
        win_mode = "local" if window_2d_mode == "unfold" else window_2d_mode
        plan_inputs = tuple(hndl_gm.plan.inputs)
        if len(plan_inputs) == 1:
            ex_arg = (
                comp_example_inputs[plan_inputs[0]]
                if plan_inputs[0] in comp_example_inputs
                else next(iter(comp_example_inputs.values()))
            )
            ex_inputs: Any = (ex_arg,)
        else:
            ex_inputs = {name: comp_example_inputs[name] for name in plan_inputs if name in comp_example_inputs}
            if len(ex_inputs) != len(plan_inputs):
                ex_inputs = tuple(comp_example_inputs.values())
        export_mod = prepare_fn(
            hndl_gm,
            ex_inputs,
            moe_dispatch=moe_dispatch,
            window_2d_mode=win_mode,
            unroll_loops=unroll_loops,
            fold_weights=True,
            strip_training_ops=True,
            strip_checks=strip_checks,
            freeze_caches=True,
            opset=opset,
        )
        export_mod.eval()
        meta = {str(k): dict(v) for k, v in export_mod.export_metadata.items()}
        return export_mod, meta, hndl_ver

    unsupported = _detect_unsupported_hndl_ops_018(hndl_gm)
    if unsupported:
        raise RuntimeError(
            f"Component {comp_name!r} uses {', '.join(unsupported)}, which requires hndl>=0.19.0 "
            f"(found hndl=={hndl_ver or 'unknown'}). Upgrade with: pip install 'hypergan[build]'"
        )
    return cloned, {}, hndl_ver


def _resolve_batch_example_tensors(
    lg: LoadedGenerator,
    bundle: Mapping[str, Any],
    needed_batch_keys: list[str],
) -> dict[str, torch.Tensor]:
    """Construct concrete batch-1 conditioning tensors on ``lg.device`` for tracing and calibration."""
    example_inputs = bundle.get("example_inputs") if isinstance(bundle.get("example_inputs"), Mapping) else {}
    components = getattr(lg, "components", None) or bundle.get("components") or {}

    resolved: dict[str, torch.Tensor] = {}
    for key in needed_batch_keys:
        if key in example_inputs:
            spec = example_inputs[key]
            if isinstance(spec, dict) and spec.get("redacted") is True and "shape" not in spec:
                raise ValueError(
                    f"Cannot trace redacted non-tensor conditioning input {key!r}; "
                    "use tensor conditioning inputs or pass --include-example-inputs"
                )
            t = _coerce_conditioning_input(spec, spec if isinstance(spec, torch.Tensor) else None)
            if t.ndim >= 1 and t.shape[0] >= 1:
                t = t[:1].contiguous().to(lg.device)
            elif t.ndim >= 1 and t.shape[0] == 0:
                t = torch.zeros((1, *t.shape[1:]), dtype=t.dtype, device=lg.device)
            else:
                t = t.to(lg.device)
            resolved[key] = t
            continue

        # Fallback: infer shape from component input_shape declarations.
        inferred = None
        for comp_spec in components.values():
            if not isinstance(comp_spec, Mapping):
                continue
            comp_inputs = comp_spec.get("inputs") or {}
            comp_in_shape = (comp_spec.get("args") or {}).get("input_shape")
            for port_name, binding in comp_inputs.items():
                if binding == f"batch.{key}":
                    port_shape = None
                    if isinstance(comp_in_shape, Mapping):
                        port_shape = comp_in_shape.get(port_name)
                    elif isinstance(comp_in_shape, (list, tuple)) and len(comp_inputs) == 1:
                        port_shape = comp_in_shape
                    if isinstance(port_shape, (list, tuple)) and len(port_shape) >= 2:
                        concrete = (1, *(int(d) if isinstance(d, int) else 1 for d in port_shape[1:]))
                        inferred = torch.zeros(concrete, dtype=torch.float32, device=lg.device)
                        break
            if inferred is not None:
                break
        resolved[key] = inferred if inferred is not None else torch.zeros((1, 1), dtype=torch.float32, device=lg.device)
    return resolved


def _topological_component_order(components: Mapping[str, Mapping[str, Any]], output_path: str) -> list[str]:
    """Return topological order of components required to compute ``output_path``."""
    order: list[str] = []
    visited: set[str] = set()

    def _visit(comp_name: str) -> None:
        if comp_name in visited or comp_name not in components:
            return
        visited.add(comp_name)
        spec = components[comp_name]
        for binding in (spec.get("inputs") or {}).values():
            if isinstance(binding, str):
                if binding == "generated" or binding.startswith("generated."):
                    _visit("generator")
                elif binding.startswith("components."):
                    _visit(binding.split(".")[1])
        order.append(comp_name)

    if output_path == "generated" or output_path.startswith("generated."):
        _visit("generator")
    elif output_path.startswith("components."):
        _visit(output_path.split(".")[1])
    else:
        _visit("generator")
    return order


def _detect_strippable_preprocessors(
    lg: LoadedGenerator,
    components: Mapping[str, Mapping[str, Any]],
    topo_order: list[str],
    output_path: str,
) -> dict[str, dict[str, Any]]:
    """Find parameter-free auxiliary preprocessors (e.g. ``luma``) that feed ``generator`` directly."""
    output_comp = "generator"
    if output_path.startswith("components."):
        output_comp = output_path.split(".")[1]

    gen_spec = components.get("generator") or {}
    gen_inputs = gen_spec.get("inputs") or {}

    # Count consumers of every component across topo_order.
    consumers: dict[str, list[tuple[str, str]]] = {}
    for cname in topo_order:
        for port, binding in (components[cname].get("inputs") or {}).items():
            if isinstance(binding, str) and binding.startswith("components."):
                src_comp = binding.split(".")[1]
                consumers.setdefault(src_comp, []).append((cname, port))

    strippable: dict[str, dict[str, Any]] = {}
    for cname in topo_order:
        if cname == "generator" or cname == output_comp:
            continue
        spec = components[cname]
        if "reuse" in spec:
            continue
        mod = lg.graph.models[cname] if cname in lg.graph.models else None
        if mod is None:
            continue
        num_params = sum(p.numel() for p in mod.parameters())
        if num_params > 0:
            continue
        in_bindings = list((spec.get("inputs") or {}).values())
        if not in_bindings or not all(isinstance(b, str) and b.startswith("batch.") for b in in_bindings):
            continue
        comp_consumers = consumers.get(cname, [])
        if len(comp_consumers) != 1 or comp_consumers[0][0] != "generator":
            continue
        gen_port = comp_consumers[0][1]
        if gen_inputs.get(gen_port) != f"components.{cname}":
            continue
        strippable[cname] = {
            "component": cname,
            "exposed_input": gen_port,
            "original_batch_keys": [b.split(".", 1)[1] for b in in_bindings],
            "original_binding": f"components.{cname}",
        }
    return strippable


def _resolve_context_path(path: str, context: Mapping[str, Any]) -> Any:
    if path == "latent":
        return context["latent"]
    if path == "generated":
        return context["components"]["generator"]
    if path.startswith("generated."):
        val = context["components"]["generator"]
        for attr in path.split(".")[1:]:
            val = val[attr]
        return val
    if path.startswith("batch."):
        return context["batch"][path.split(".", 1)[1]]
    if path.startswith("components."):
        parts = path.split(".")
        val = context["components"][parts[1]]
        for attr in parts[2:]:
            val = val[attr]
        return val
    raise ValueError(f"Unsupported export binding path: {path!r}")


class _GraphExportWrapperBase(nn.Module):
    """Executes prepared export components in topological order with optional output adapter."""

    def __init__(
        self,
        *,
        components: nn.ModuleDict,
        exec_plan: list[tuple[str, str, tuple[tuple[str, str], ...], tuple[str, ...]]],
        input_names: tuple[str, ...],
        output_path: str,
        output_adapter: OutputAdapterModule | None = None,
    ) -> None:
        super().__init__()
        self.components = components
        self._exec_plan = exec_plan
        self.input_names = input_names
        self._output_path = output_path
        self.output_adapter = output_adapter
        self._cast_output_fp32 = False

    def _run_graph(self, inputs_by_name: dict[str, torch.Tensor]) -> torch.Tensor:
        context: dict[str, Any] = {
            "latent": inputs_by_name["latent"],
            "batch": {k: v for k, v in inputs_by_name.items() if k != "latent"},
            "components": {},
        }
        for comp_name, model_key, port_bindings, call_order in self._exec_plan:
            mod = self.components[model_key]
            port_vals = {port: _resolve_context_path(binding, context) for port, binding in port_bindings}
            if call_order:
                args = tuple(port_vals[p] for p in call_order)
                out = mod(*args)
            elif len(port_vals) == 1 and not getattr(mod, "named_inputs", False):
                out = mod(next(iter(port_vals.values())))
            else:
                out = mod(**port_vals)
            context["components"][comp_name] = out
        result = _resolve_context_path(self._output_path, context)
        if self._cast_output_fp32 and isinstance(result, torch.Tensor) and result.is_floating_point() and result.dtype != torch.float32:
            result = result.to(torch.float32)
        if self.output_adapter is not None:
            result = self.output_adapter(result)
        return result


def _build_graph_wrapper(
    *,
    components: nn.ModuleDict,
    exec_plan: list[tuple[str, str, tuple[tuple[str, str], ...], tuple[str, ...]]],
    input_names: tuple[str, ...],
    output_path: str,
    output_adapter: OutputAdapterModule | None = None,
) -> nn.Module:
    """Compile a wrapper class with explicit positional parameter names (no ``*args``)."""
    arg_names = _safe_arg_names(input_names)
    mapping_expr = ", ".join(f"{name!r}: {arg}" for name, arg in zip(input_names, arg_names))
    src = (
        f"def forward(self, {', '.join(arg_names)}):\n"
        f"    return self._run_graph({{{mapping_expr}}})\n"
    )
    ns: dict[str, Any] = {}
    exec(compile(src, "<hypergan_graph_export>", "exec"), ns)
    cls = type("_GraphExportWrapper", (_GraphExportWrapperBase,), {"forward": ns["forward"]})
    return cls(
        components=components,
        exec_plan=exec_plan,
        input_names=input_names,
        output_path=output_path,
        output_adapter=output_adapter,
    )


def _expand_batch(tensors: tuple[torch.Tensor, ...], batch_size: int) -> tuple[torch.Tensor, ...]:
    out: list[torch.Tensor] = []
    for t in tensors:
        if t.ndim >= 1 and t.shape[0] == batch_size:
            out.append(t.clone())
        elif t.ndim >= 1 and t.shape[0] == 1:
            out.append(t.repeat(batch_size, *([1] * (t.ndim - 1))).contiguous())
        elif t.ndim >= 1 and t.shape[0] > batch_size:
            out.append(t[:batch_size].contiguous().clone())
        else:
            out.append(t.clone())
    return tuple(out)


def prepare_build_graph(
    lg: LoadedGenerator,
    bundle: Mapping[str, Any],
    *,
    include_preprocessor: bool = False,
    moe_lowering: str = "auto",
    window_2d_mode: str = "local",
    unroll_loops: bool = True,
    strip_autocast_checks_flag: bool = True,
    opset: int = DEFAULT_OPSET,
    output_adapter: str = "none",
    layout: str = "nchw",
    dynamic_batch: bool = True,
) -> PreparedBuildGraph:
    """Prepare the standalone EMA generator graph for ``torch.export`` and ONNX lowering."""
    components = bundle.get("components") or lg.components
    sampling = (lg.config.get("sampling") if isinstance(lg.config, Mapping) else None) or {}
    output_path = str(sampling.get("generated") or "generated")
    topo_order = _topological_component_order(components, output_path)

    strippable = (
        {}
        if include_preprocessor
        else _detect_strippable_preprocessors(lg, components, topo_order, output_path)
    )
    active_comps = [c for c in topo_order if c not in strippable]

    # Collect raw batch keys needed to run the full original graph once for exact shapes & values.
    all_batch_keys: list[str] = []
    for cname in topo_order:
        for binding in (components[cname].get("inputs") or {}).values():
            if isinstance(binding, str) and binding.startswith("batch."):
                bkey = binding.split(".", 1)[1]
                if bkey not in all_batch_keys:
                    all_batch_keys.append(bkey)

    raw_batch_b1 = _resolve_batch_example_tensors(lg, bundle, all_batch_keys)
    z_dim = _resolve_z_dim(lg, lg.config if isinstance(lg.config, dict) else {})
    rng = torch.Generator(device=lg.device).manual_seed(42)
    z_b1 = lg.sample_latents(1, generator=rng).to(device=lg.device, dtype=torch.float32)
    if z_b1.shape != (1, z_dim):
        z_b1 = torch.randn(1, z_dim, generator=rng, device=lg.device, dtype=torch.float32)

    # Run FP32 eager graph once to capture exact intermediate shapes for every active component.
    with torch.inference_mode():
        eager_ctx = lg.graph.generate(z_b1, raw_batch_b1, prior=lg)
        sample_output_b1 = _resolve_context_path(output_path, eager_ctx).detach().clone()

    # Determine exposed graph inputs and rewritten bindings when preprocessors are stripped.
    exposed_cond_names: list[str] = []
    exposed_cond_b1: dict[str, torch.Tensor] = {}
    rewritten_bindings: dict[str, dict[str, str]] = {}
    for cname in active_comps:
        rewritten: dict[str, str] = {}
        for port, binding in (components[cname].get("inputs") or {}).items():
            if isinstance(binding, str) and binding.startswith("components."):
                src_comp = binding.split(".")[1]
                if src_comp in strippable:
                    exposed_name = strippable[src_comp]["exposed_input"]
                    rewritten[port] = f"batch.{exposed_name}"
                    if exposed_name not in exposed_cond_b1:
                        exposed_cond_names.append(exposed_name)
                        exposed_cond_b1[exposed_name] = eager_ctx["components"][src_comp].detach().to(
                            device=lg.device, dtype=torch.float32
                        ).clone()
                    continue
            elif isinstance(binding, str) and binding.startswith("batch."):
                bkey = binding.split(".", 1)[1]
                if bkey not in exposed_cond_b1:
                    exposed_cond_names.append(bkey)
                    exposed_cond_b1[bkey] = raw_batch_b1[bkey].detach().to(device=lg.device).clone()
            rewritten[port] = binding
        rewritten_bindings[cname] = rewritten

    # Prepare each unique underlying component model (supporting reuse aliases).
    prepared_models: dict[str, nn.Module] = {}
    combined_metadata: dict[str, dict[str, Any]] = {}
    hndl_version: str | None = None
    exec_plan: list[tuple[str, str, tuple[tuple[str, str], ...], tuple[str, ...]]] = []

    eval_ctx = {
        "latent": z_b1,
        "batch": exposed_cond_b1,
        "components": dict(eager_ctx["components"]),
    }

    for cname in active_comps:
        spec = components[cname]
        model_key = str(spec["reuse"]) if "reuse" in spec else cname
        port_bindings = tuple(rewritten_bindings[cname].items())
        comp_ex = {port: _resolve_context_path(binding, eval_ctx) for port, binding in port_bindings}

        if model_key not in prepared_models:
            orig_mod = lg.graph.models[model_key]
            prep_mod, meta, ver = _prepare_component_module(
                model_key,
                orig_mod,
                comp_ex,
                moe_lowering=moe_lowering,
                window_2d_mode=window_2d_mode,
                unroll_loops=unroll_loops,
                strip_checks=strip_autocast_checks_flag,
                opset=opset,
            )
            prepared_models[model_key] = prep_mod
            if ver is not None:
                hndl_version = ver
            for rel_path, entry in meta.items():
                combined_metadata[f"components.{model_key}.{rel_path}"] = entry

        prep_mod = prepared_models[model_key]
        plan_inputs = getattr(prep_mod, "input_names", None)
        if plan_inputs:
            if len(plan_inputs) == 1 and plan_inputs[0] not in rewritten_bindings[cname]:
                call_order = (next(iter(rewritten_bindings[cname].keys())),)
            else:
                call_order = tuple(plan_inputs)
        else:
            call_order = ()
        exec_plan.append((cname, model_key, port_bindings, call_order))

    input_names = ("latent", *exposed_cond_names)
    sample_inputs_b1 = (z_b1, *(exposed_cond_b1[name] for name in exposed_cond_names))
    # Build diverse B=2 trace inputs so dynamic batch tracing never sees duplicate-row coincidences.
    rng_b2 = torch.Generator(device=lg.device).manual_seed(142)
    z_b2_extra = lg.sample_latents(1, generator=rng_b2).to(device=lg.device, dtype=torch.float32)
    if z_b2_extra.shape != (1, z_dim):
        z_b2_extra = torch.randn(1, z_dim, generator=rng_b2, device=lg.device, dtype=torch.float32)
    z_b2 = torch.cat((z_b1, z_b2_extra), dim=0)
    cond_b2 = _expand_batch(sample_inputs_b1[1:], 2)
    sample_inputs_b2 = (z_b2, *cond_b2)

    adapter_mod = (
        OutputAdapterModule(adapter=output_adapter, layout=layout)
        if (output_adapter != "none" or layout != "nchw")
        else None
    )
    wrapper = _build_graph_wrapper(
        components=nn.ModuleDict(prepared_models),
        exec_plan=exec_plan,
        input_names=input_names,
        output_path=output_path,
        output_adapter=adapter_mod,
    ).to(device=lg.device)
    wrapper.eval()

    # Build FP32 eager reference function taking the exact same positional inputs as wrapper.
    stripped_by_exposed = {info["exposed_input"]: info["component"] for info in strippable.values()}

    def _reference_fn(args: tuple[torch.Tensor, ...]) -> torch.Tensor:
        with torch.inference_mode():
            z_in = args[0].to(device=lg.device, dtype=torch.float32)
            cond_map = {name: val.to(device=lg.device) for name, val in zip(exposed_cond_names, args[1:])}
            if not stripped_by_exposed:
                out = lg.forward(z=z_in, inputs=cond_map)
            else:
                ctx: dict[str, Any] = {"latent": z_in, "batch": dict(cond_map), "components": {}}
                for exp_name, comp_name in stripped_by_exposed.items():
                    ctx["components"][comp_name] = cond_map[exp_name]
                for cname in active_comps:
                    spec = components[cname]
                    model_key = str(spec["reuse"]) if "reuse" in spec else cname
                    mod = lg.graph.models[model_key]
                    kwargs = {
                        port: _resolve_context_path(binding, ctx)
                        for port, binding in (spec.get("inputs") or {}).items()
                    }
                    if len(kwargs) == 1 and not getattr(mod, "named_inputs", False) and isinstance(mod, (HNDLNetwork, MLP)):
                        ctx["components"][cname] = mod(next(iter(kwargs.values())))
                    else:
                        ctx["components"][cname] = mod(**kwargs)
                out = _resolve_context_path(output_path, ctx)
            if adapter_mod is not None:
                out = adapter_mod(out)
            return out

    # Detect whether generator output is bounded by tanh or clamp(-1, 1).
    is_tanh_bounded = False
    if combined_metadata:
        top_ops = [
            str(meta.get("op") or "").lower()
            for path, meta in combined_metadata.items()
            if path.startswith("components.generator.nodes.") and ".body." not in path and ".experts." not in path
        ]
        if top_ops and top_ops[-1] in ("tanh", "clamp"):
            is_tanh_bounded = True
    else:
        gen_src = ((components.get("generator") or {}).get("args") or {}).get("source") or ""
        if isinstance(gen_src, str) and ("tanh(" in gen_src or "clamp(" in gen_src):
            is_tanh_bounded = True

    # Measure parameter count and B=1 forward FLOPs on the prepared FP32 graph.
    param_count = sum(p.numel() for p in wrapper.parameters())
    flops: int | None = None
    try:
        with torch.inference_mode():
            _, flops = _sample_update(lambda: wrapper(*sample_inputs_b1))
    except Exception:
        flops = None

    input_specs: list[dict[str, Any]] = []
    for idx, (name, tensor) in enumerate(zip(input_names, sample_inputs_b1)):
        shape: list[int | str] = ["B" if dynamic_batch else 1, *(int(d) for d in tensor.shape[1:])]
        input_specs.append({
            "name": name,
            "shape": shape,
            "dtype": str(tensor.dtype).replace("torch.", ""),
            "role": "latent" if idx == 0 else "conditioning",
            "layout": "nchw" if tensor.ndim == 4 else "flat",
        })

    return PreparedBuildGraph(
        export_module=wrapper,
        reference_fn=_reference_fn,
        input_names=input_names,
        input_specs=input_specs,
        output_name="output",
        sample_inputs_b1=sample_inputs_b1,
        sample_inputs_b2=sample_inputs_b2,
        sample_output_b1=sample_output_b1,
        export_metadata=combined_metadata,
        stripped_preprocessors=list(strippable.values()),
        is_tanh_bounded=is_tanh_bounded,
        param_count=param_count,
        flops=flops,
        hndl_version=hndl_version,
    )


def _trace_inputs_and_dynamic_shapes(
    sample_inputs_b1: tuple[torch.Tensor, ...],
    sample_inputs_b2: tuple[torch.Tensor, ...],
    *,
    batch_mode: str,
) -> tuple[tuple[torch.Tensor, ...], tuple[dict[int, Any], ...] | None]:
    if batch_mode == "dynamic":
        batch_dim = torch.export.Dim("batch", min=1)
        return sample_inputs_b2, tuple({0: batch_dim} for _ in sample_inputs_b2)
    if batch_mode == "static:1":
        return sample_inputs_b1, None
    raise ValueError(f"Unsupported resolved batch_mode {batch_mode!r}; expected 'dynamic' or 'static:1'")


def export_pt2_artifact(
    module: nn.Module,
    sample_inputs_b1: tuple[torch.Tensor, ...],
    sample_inputs_b2: tuple[torch.Tensor, ...],
    dest: Path,
    *,
    batch_mode: str = "dynamic",
    write_sidecar: bool = True,
) -> tuple[Path, str, Path | None]:
    """Export a PyTorch 2 ``ExportedProgram`` (.pt2) atomically with SHA-256 sidecar."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    trace_args, dynamic_shapes = _trace_inputs_and_dynamic_shapes(
        sample_inputs_b1, sample_inputs_b2, batch_mode=batch_mode
    )
    tmp_pt2 = dest.with_name(f".{dest.stem}.{os.getpid()}.tmp.pt2")
    try:
        with torch.no_grad():
            ep = torch.export.export(module, trace_args, dynamic_shapes=dynamic_shapes, strict=False)
            torch.export.save(ep, str(tmp_pt2))
        with tmp_pt2.open("rb") as handle:
            os.fsync(handle.fileno())
        tmp_pt2.replace(dest)
        sync_directory(dest.parent)
    except Exception as exc:
        tmp_pt2.unlink(missing_ok=True)
        raise RuntimeError(f"PT2 export failed via torch.export.export: {exc}") from exc

    digest = sha256_file(dest)
    sidecar = write_sha256_sidecar(dest, digest)[0] if write_sidecar else None
    return dest, digest, sidecar


def _strip_onnx_graph_metadata(graph: Any, old_data_name: str | None = None, new_data_name: str | None = None) -> None:
    """Recursively strip local stack-trace/path metadata and optionally rename external data location."""
    graph.doc_string = ""
    if old_data_name and new_data_name and old_data_name != new_data_name:
        for tensor in graph.initializer:
            for entry in tensor.external_data:
                if entry.key == "location" and entry.value == old_data_name:
                    entry.value = new_data_name
    for node in graph.node:
        node.doc_string = ""
        del node.metadata_props[:]
        for attr in node.attribute:
            if old_data_name and new_data_name and old_data_name != new_data_name and attr.HasField("t"):
                for entry in attr.t.external_data:
                    if entry.key == "location" and entry.value == old_data_name:
                        entry.value = new_data_name
            if attr.HasField("g"):
                _strip_onnx_graph_metadata(attr.g, old_data_name, new_data_name)
            for subgraph in attr.graphs:
                _strip_onnx_graph_metadata(subgraph, old_data_name, new_data_name)


def _sanitize_and_normalize_onnx(
    staged_onnx: Path,
    staged_data: Path | None,
    desired_data_name: str,
) -> Path | None:
    """Strip host-path stack-trace metadata and normalize external data filename without loading weights."""
    import onnx

    old_name = staged_data.name if staged_data is not None else None
    model = onnx.load(str(staged_onnx), load_external_data=False)
    model.doc_string = ""
    del model.metadata_props[:]
    target_data_name = desired_data_name if staged_data is not None else None
    _strip_onnx_graph_metadata(model.graph, old_name, target_data_name)
    for fn in getattr(model, "functions", ()):
        fn.doc_string = ""
        if hasattr(fn, "metadata_props"):
            del fn.metadata_props[:]
        for node in getattr(fn, "node", ()):
            node.doc_string = ""
            del node.metadata_props[:]
            for attr in node.attribute:
                if attr.HasField("g"):
                    _strip_onnx_graph_metadata(attr.g, old_name, target_data_name)
                for subgraph in attr.graphs:
                    _strip_onnx_graph_metadata(subgraph, old_name, target_data_name)

    out_data = staged_data
    if staged_data is not None and staged_data.name != desired_data_name:
        new_data = staged_onnx.parent / desired_data_name
        staged_data.replace(new_data)
        out_data = new_data

    onnx.save(model, str(staged_onnx))
    return out_data


def export_onnx_artifact(
    module: nn.Module,
    sample_inputs_b1: tuple[torch.Tensor, ...],
    sample_inputs_b2: tuple[torch.Tensor, ...],
    dest: Path,
    *,
    input_names: tuple[str, ...],
    output_name: str = "output",
    opset: int = DEFAULT_OPSET,
    batch_mode: str = "dynamic",
    external_data_threshold_mb: int = DEFAULT_EXTERNAL_DATA_THRESHOLD_MB,
    write_sidecars: bool = True,
) -> OnnxExportResult:
    """Export an Opset-20 ``dynamo=True`` ONNX model atomically with ``onnx.checker`` & SHA-256."""
    if not (MIN_OPSET <= opset <= MAX_OPSET):
        raise ValueError(f"opset must be between {MIN_OPSET} and {MAX_OPSET}, got {opset!r}")
    try:
        import onnx
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Building ONNX artifacts requires onnx and onnxscript: pip install 'hypergan[build]'"
        ) from exc

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    trace_args, dynamic_shapes = _trace_inputs_and_dynamic_shapes(
        sample_inputs_b1, sample_inputs_b2, batch_mode=batch_mode
    )

    state_bytes = sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))
    threshold_bytes = min(int(external_data_threshold_mb) * 1024 * 1024, _EXTERNAL_DATA_HARD_LIMIT_BYTES)
    use_external_data = state_bytes >= threshold_bytes

    export_kwargs: dict[str, Any] = {
        "input_names": list(input_names),
        "output_names": [output_name],
        "opset_version": int(opset),
        "dynamo": True,
        "external_data": use_external_data,
        "optimize": True,
    }
    if dynamic_shapes is not None:
        export_kwargs["dynamic_shapes"] = dynamic_shapes

    desired_data_name = f"{dest.stem}.onnx_data"

    with tempfile.TemporaryDirectory(prefix=".hg-onnx-", dir=dest.parent) as stage_str:
        staging = Path(stage_str)
        staged_onnx = staging / dest.name
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            torch.onnx.export(module, trace_args, str(staged_onnx), **export_kwargs)

        extra_files = sorted(p for p in staging.iterdir() if p != staged_onnx and p.is_file())
        staged_data = extra_files[0] if extra_files else None
        staged_data = _sanitize_and_normalize_onnx(staged_onnx, staged_data, desired_data_name)

        # Validate structure & external data references via file path (supports >2 GiB models).
        onnx.checker.check_model(str(staged_onnx))

        onnx_sha = sha256_file(staged_onnx)
        data_sha = sha256_file(staged_data) if staged_data is not None else None

        final_data: Path | None = None
        if staged_data is not None:
            final_data = dest.parent / staged_data.name
            with staged_data.open("rb") as h:
                os.fsync(h.fileno())
            staged_data.replace(final_data)

        with staged_onnx.open("rb") as h:
            os.fsync(h.fileno())
        staged_onnx.replace(dest)
        sync_directory(dest.parent)

    onnx_sidecar = write_sha256_sidecar(dest, onnx_sha)[0] if write_sidecars else None
    data_sidecar = (
        write_sha256_sidecar(final_data, data_sha)[0]
        if (write_sidecars and final_data is not None and data_sha is not None)
        else None
    )
    return OnnxExportResult(
        onnx_path=dest,
        onnx_sha256=onnx_sha,
        onnx_sidecar=onnx_sidecar,
        data_path=final_data,
        data_sha256=data_sha,
        data_sidecar=data_sidecar,
        opset=opset,
    )


__all__ = [
    "OnnxExportResult",
    "PreparedBuildGraph",
    "export_onnx_artifact",
    "export_pt2_artifact",
    "prepare_build_graph",
]
