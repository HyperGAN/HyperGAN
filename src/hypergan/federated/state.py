"""Frozen-aware trainable state codec for hierarchical asynchronous federated training.

Guarantees:
- ZERO frozen weights or frozen-subtree buffers are ever extracted, serialized,
  or sent on the wire (including frozen backbones inside critic EMA copies).
- Frozen parity between Master and Workers is verified at handshake via a
  deterministic SHA-256 digest (``compute_frozen_digest``).
- Learned particle priors (e.g. ``ParticlePrior`` / ``MoGParticlePrior``) track
  exact participating row indices (``prior_touched_rows``) and encode sparse
  deltas when fewer than 50% of particle rows changed.
- Nested optimizer and ``prior_regularizer`` state merging masks per-particle
  tensors strictly to participating rows so untouched particles experience zero
  drift across all federated merge rules.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import logging
import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn

logger = logging.getLogger(__name__)

WIRE_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_VALID_OPT_SYNC_MODES = ("merge", "moments_only", "master", "local")

# Monotonic counters, phases, schemas, structural metadata, and discrete ledgers
# owned exclusively by Master during nested optimizer / regularizer merging.
_MASTER_ONLY_KEYS: frozenset[str] = frozenset({
    "step",
    "calls",
    "observed_steps",
    "steps",
    "projected_steps",
    "conflict_steps",
    "blended_steps",
    "pareto_stalls",
    "clipped_tensors",
    "observed",
    "total",
    "ema_updates",
    "ema_skips",
    "ema_reseeds",
    "low_streak",
    "chord_phase",
    "t1c_chord_phase",
    "rhbi_chord_phase",
    "revival_phase",
    "etc_phase",
    "phase",
    "revivals",
    "schema",
    "family",
    "optimizer_family",
    "formulation",
    "mode",
    "generator_free",
    "direction_blend",
    "convolution",
    "convolution_rule",
    "svd_backend",
    "solver_version",
    "dense_profile",
    "momentum",
    "smoothing",
    "max_prototypes",
    "beta_n",
    "dim",
    "num_particles",
    "cond_fiber_bank",
    "etc_ring",
    "contrast_ring",
    "atomic_ledger",
    "ledger",
    "sampled_rows",
    "param_groups",
    "row_valid",
    "row_comp",
    "row_init",
    "pending",
    "sur_hist",
    "sur_base",
    "w",
    "last_ratio",
    "anchor_min_decay",
    "lr_max",
    "lr_last",
    "anchor_started",
    "started",
    "log2_init",
})

# ParticleGAN unified_v19 / unified_v18 scalar feedback controllers, prototype
# quantizer atlases, step-record subtrees, and distributional weights kept
# strictly Master-owned in ``moments_only`` mode while Adam/preconditioner
# moment tensors and masked prior rows still blend.
_CONTROLLER_MASTER_ONLY_KEYS: frozenset[str] = frozenset({
    "unified_v22_equil",
    "unified_v22",
    "unified_v21_equil",
    "unified_v21",
    "unified_v20_equil",
    "unified_v20",
    "unified_v19_equil",
    "unified_v19",
    "unified_v18_equil",
    "unified_v18",
    "unified_v17_equil",
    "unified_v17",
    "regularizer",
    "ema_func_gain",
    "_ema_func_gain",
    "g_func_gain",
    "_g_func_gain",
    "critic_flip_gain",
    "_critic_flip_gain",
    "last_step_gain",
    "ema_margin",
    "p_mem",
    "ds_drop",
    "_ds_drop",
    "thermal_scale",
    "_thermal_scale",
    "thermal_locked",
    "step_scale",
    "_step_scale",
    "g_peak_ref",
    "ema_ref_data_scale",
    "prev_data_scale",
    "peak_data_scale",
    "ema_data_scale",
    "last_data_scale",
    "ema_flip_cos",
    "_ema_flip_cos",
    "prev_flip_sketch",
    "h1_prev_sketch",
    "h1_ema_sketch",
    "h1_ema_c1",
    "h1_ema_cema",
    "ema_pullback_L",
    "g_probe_arc",
    "h6_adabb_boost",
    "d_action_acc",
    "d_amort_count",
    "ema_push_sq",
    "ema_var_gap",
    "ema_batch_size",
    "cond_seed_gate",
    "etc_ring",
    "contrast_ring",
    "constraint_geometry",
    "proto_c",
    "proto_var",
    "proto_cov",
    "push_cov",
    "proto_w",
    "proto_hits",
    "v_push",
    "psi",
    "w_fake_ema",
    "chart_state",
    "atlas",
    "record",
    "cond_fiber_bank",
})

# Safe scalar clamp bounds by key name.
_FLOAT_RANGE_CLAMPS: dict[str, tuple[float, float]] = {
    "thermal_scale": (1e-6, 1.0),
    "_thermal_scale": (1e-6, 1.0),
    "ema_func_gain": (1e-6, 1.0),
    "_ema_func_gain": (1e-6, 1.0),
    "g_func_gain": (1e-6, 1.0),
    "_g_func_gain": (1e-6, 1.0),
    "critic_flip_gain": (1e-6, 1.0),
    "_critic_flip_gain": (1e-6, 1.0),
    "step_scale": (1e-6, 1.0),
    "_step_scale": (1e-6, 1.0),
    "ds_drop": (1e-6, 1.0),
    "_ds_drop": (1e-6, 1.0),
    "p_mem": (0.0, 1.0),
    "ema_flip_cos": (-1.0, 1.0),
    "_ema_flip_cos": (-1.0, 1.0),
    "h1_ema_c1": (-1.0, 1.0),
    "h1_ema_cema": (-1.0, 1.0),
    "h6_adabb_boost": (1.0, 16.0),
    "ema_step_cos": (-1.0, 1.0),
    "ema_rt": (-1.0, 1.0),
    "log2_damp": (-10.0, 0.0),
    "ema_margin": (-60.0, 60.0),
    "ema_push_sq": (-4.0, 100.0),
    "ema_var_gap": (-4.0, 100.0),
    "d_amort_count": (0.0, 4.0),
    "cond_seed_gate": (0.0, 1.0),
    "cond_ema": (-0.5, 2.0),
    "t1c_cond_ema": (-0.5, 2.0),
}

_STRICTLY_POSITIVE_FLOAT_KEYS: frozenset[str] = frozenset({
    "last_step_gain",
    "ema_data_scale",
    "last_data_scale",
    "iso_ema",
})

_NONNEGATIVE_FLOAT_SUBSTRINGS: tuple[str, ...] = (
    "rms",
    "scale",
    "var",
    "hits",
    "count",
    "sq_dev",
    "fake_mass",
    "residual",
    "push_res",
    "ell_ema",
    "het_ema",
    "res_ema",
    "iso_err_ema",
    "crit_skew",
    "peak",
    "gain",
    "norm",
    "alpha",
    "v_w",
    "ema_grad_sq",
    "max_derivative",
    "retained_norm",
    "d_action",
    "pullback",
    "probe_arc",
    "s6_sig_ub",
    "ema_batch_size",
)

_POSITIVE_TENSOR_KEYS: frozenset[str] = frozenset({
    "proto_var",
    "proto_hits",
    "chart_count",
    "chart_sq_dev",
    "proto_count",
    "proto_n",
})

_NONNEGATIVE_TENSOR_KEYS: frozenset[str] = frozenset({
    "chart_fake_mass",
    "v_push",
    "row_v",
    "row_n",
    "peak_rms",
    "fast_rms",
    "peak_rms_e",
    "fast_rms_e",
    "v_rms",
    "v_scale",
    "m_scale",
    "h1_m_sc",
    "h1_v_rms",
    "exp_avg_sq",
})

_SIMPLEX_TENSOR_KEYS: frozenset[str] = frozenset({
    "proto_w",
    "w_fake_ema",
})

_SPD_COV_TENSOR_KEYS: frozenset[str] = frozenset({
    "proto_cov",
    "push_cov",
})

_NORM_MODULE_TYPES: tuple[type[nn.Module], ...] = tuple(
    cls
    for cls in (
        nn.modules.batchnorm._BatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.instancenorm._InstanceNorm,
        getattr(nn, "RMSNorm", None),
    )
    if isinstance(cls, type)
)

_QUANTIZER_KEYS: tuple[str, ...] = (
    "proto_c",
    "proto_var",
    "proto_cov",
    "push_cov",
    "proto_w",
    "proto_hits",
    "v_push",
    "psi",
    "w_fake_ema",
)

_ROW_STATE_KEYS: tuple[str, ...] = ("row_m", "row_v", "row_n", "row_init")
_LEDGER_STATE_KEYS: tuple[str, ...] = ("row_pos", "row_tgt_pos", "row_valid")
_CHART_KEYS: tuple[str, ...] = ("chart_sum", "chart_count", "chart_sq_dev", "chart_fake_mass")
_EMPF_PROTO_KEYS: tuple[str, ...] = ("proto_sum", "proto_count")
_NON_PARTICLE_SUBTREE_KEYS: frozenset[str] = frozenset({"ema", "chart_state", "atlas", "record"})
_NON_PARTICLE_TENSOR_KEYS: frozenset[str] = frozenset((*_QUANTIZER_KEYS, *_CHART_KEYS, *_EMPF_PROTO_KEYS))


def _get_pretrained_cls() -> type | None:
    try:
        from hndl.operators.pretrained import Pretrained
        return Pretrained
    except Exception:
        return None


def _get_particle_prior_cls() -> type | None:
    try:
        from particlegan import ParticlePrior
        return ParticlePrior
    except Exception:
        return None


def _unwrap_prior_module(prior: nn.Module | None) -> nn.Module | None:
    if prior is None:
        return None
    try:
        from particlegan import unwrap_prior
        return unwrap_prior(prior)
    except Exception:
        return prior


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _tensor_raw_bytes(tensor: torch.Tensor) -> bytes:
    cpu_t = tensor.detach().to(device="cpu").contiguous()
    if cpu_t.numel() == 0:
        return b""
    return bytes(cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes())


def _tensors_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a_cpu = a.detach().to(device="cpu")
    b_cpu = b.detach().to(device="cpu")
    return bool(torch.equal(a_cpu, b_cpu))


def _to_cpu_clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu").contiguous().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_clone(v) for v in obj)
    return copy.deepcopy(obj)


class PinnedHostBufferPool:
    """Reusable pinned-CPU staging buffer pool with dedicated per-GPU copy streams.

    Allows ``extract_trainable_state`` to issue non-blocking D2H copies for all
    trainable parameters and mutable buffers on a non-default CUDA stream, wait
    with a single ``copy_stream.synchronize()``, and clone into independent CPU
    tensors so in-flight snapshots are never overwritten by subsequent extractions.
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple[str, tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._streams: dict[int, Any] = {}

    def get_stream(self, device: torch.device) -> Any:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        dev_idx = device.index if device.index is not None else int(torch.cuda.current_device())
        stream = self._streams.get(dev_idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._streams[dev_idx] = stream
        return stream

    def get_buffer(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        pin: bool = True,
    ) -> torch.Tensor:
        key = (name, shape, dtype)
        buf = self._buffers.get(key)
        if buf is not None:
            return buf
        if pin and torch.cuda.is_available():
            try:
                buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                buf = torch.empty(shape, dtype=dtype, device="cpu")
        else:
            buf = torch.empty(shape, dtype=dtype, device="cpu")
        self._buffers[key] = buf
        return buf

    def copy_tensors(self, items: Sequence[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Copy a batch of tensors onto independent contiguous CPU tensors."""
        out: dict[str, torch.Tensor] = {}
        cuda_groups: dict[int, list[tuple[str, torch.Tensor]]] = {}
        for name, src in items:
            if src.device.type == "cuda" and torch.cuda.is_available():
                dev_idx = src.device.index if src.device.index is not None else int(torch.cuda.current_device())
                cuda_groups.setdefault(dev_idx, []).append((name, src))
            else:
                out[name] = src.detach().to(device="cpu").contiguous().clone()

        if not cuda_groups:
            return out

        staged: list[tuple[str, torch.Tensor]] = []
        keepalive_sources: list[torch.Tensor] = []
        used_streams: list[Any] = []

        for dev_idx, group in cuda_groups.items():
            device = torch.device("cuda", dev_idx)
            copy_stream = self.get_stream(device)
            if copy_stream is None:
                for name, src in group:
                    out[name] = src.detach().to(device="cpu").contiguous().clone()
                continue
            copy_stream.wait_stream(torch.cuda.current_stream(device))
            used_streams.append(copy_stream)
            with torch.cuda.stream(copy_stream):
                for name, src in group:
                    src_contig = src.detach().contiguous()
                    keepalive_sources.append(src_contig)
                    dst = self.get_buffer(name, tuple(src_contig.shape), src_contig.dtype, pin=True)
                    dst.copy_(src_contig, non_blocking=True)
                    staged.append((name, dst))

        for copy_stream in used_streams:
            copy_stream.synchronize()

        # Clone out of reusable pinned buffers so callers own immutable snapshots.
        for name, dst in staged:
            out[name] = dst.clone()
        keepalive_sources.clear()
        return out

    def clear(self) -> None:
        self._buffers.clear()
        self._streams.clear()


def _move_tensors_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device).clone()
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(v, device) for v in obj)
    return copy.deepcopy(obj)


def _frozen_subtree_prefixes(module: nn.Module, pretrained_cls: type | None) -> set[str]:
    """Return module prefixes whose buffers belong to a frozen subtree.

    A submodule is treated as a frozen subtree if:
    1. It is a ``Pretrained`` instance whose own+descendant parameters are empty
       or all have ``requires_grad is False``; OR
    2. It has at least one own or descendant parameter and ALL of them have
       ``requires_grad is False``.
    """
    frozen_prefixes: set[str] = set()
    for prefix, sub in module.named_modules():
        params = list(sub.parameters())
        if pretrained_cls is not None and isinstance(sub, pretrained_cls):
            if not params or all(not p.requires_grad for p in params):
                frozen_prefixes.add(prefix)
            continue
        if params and all(not p.requires_grad for p in params):
            frozen_prefixes.add(prefix)
    return frozen_prefixes


def _buffer_in_frozen_subtree(buf_key: str, frozen_prefixes: set[str]) -> bool:
    if "" in frozen_prefixes:
        return True
    parts = buf_key.split(".")
    # Ancestor module prefixes for "a.b.c.running_mean" are "a", "a.b", "a.b.c"
    for depth in range(1, len(parts)):
        if ".".join(parts[:depth]) in frozen_prefixes:
            return True
    return False


def _is_frozen_particle_prior(prior: nn.Module | None) -> bool:
    if prior is None:
        return False
    params = list(prior.parameters())
    if any(p.requires_grad for p in params):
        return False
    particle_prior_cls = _get_particle_prior_cls()
    base = _unwrap_prior_module(prior)
    if base is not None and particle_prior_cls is not None and isinstance(base, particle_prior_cls):
        return "z" in dict(base.named_buffers())
    # Also detect any duck-typed frozen particle prior holding a 2D 'z' buffer
    bufs = dict(prior.named_buffers())
    for k, b in bufs.items():
        if (k == "z" or k.endswith(".z")) and b.ndim == 2 and b.shape[0] > 0:
            return True
    return False


_WIRE_OPT_CAST_MIN_NUMEL: int = 64
_PRESERVE_FP32_WIRE_KEYS: frozenset[str] = (
    _POSITIVE_TENSOR_KEYS | _SIMPLEX_TENSOR_KEYS | _SPD_COV_TENSOR_KEYS
)
_PRESERVE_BF16_WIRE_KEYS: frozenset[str] = frozenset({
    "h1_m_buf",
})
_PRESERVE_EXACT_WIRE_SUBTREES: frozenset[str] = frozenset({
    "cond_fiber_bank",
    "etc_ring",
    "contrast_ring",
})
_FP32_WIRE_NORM_NAME_TOKENS: frozenset[str] = frozenset({
    "bn",
    "ln",
    "gn",
    "norm",
    "batchnorm",
    "layernorm",
    "groupnorm",
    "instancenorm",
    "rmsnorm",
})
_FP32_WIRE_NORM_PREFIXES: tuple[str, ...] = ("bn", "ln", "gn", "norm")


def _is_norm_param_key_name(key: str) -> bool:
    parts = key.split(".")
    if len(parts) < 2 or parts[-1] not in ("weight", "bias"):
        return False
    parent = parts[-2].lower()
    if parent in _FP32_WIRE_NORM_NAME_TOKENS or parent == "in":
        return True
    for tok in parent.split("_"):
        if not tok:
            continue
        if tok in _FP32_WIRE_NORM_NAME_TOKENS:
            return True
        for prefix in _FP32_WIRE_NORM_PREFIXES:
            if tok.startswith(prefix) and tok[len(prefix) :].isdigit():
                return True
    return False


def _collect_fp32_wire_param_keys(
    params: Mapping[str, Any] | None,
    buffers: Mapping[str, Any] | None,
    *,
    stats: Mapping[str, Any] | None = None,
    spec: "FederatedStateSpec | None" = None,
) -> set[str]:
    """Identify normalization affine parameters (BN/LN/GN/IN/RMSNorm) to preserve in FP32 on the wire."""
    keys: set[str] = set()
    if spec is not None and spec.norm_param_keys:
        keys.update(spec.norm_param_keys)
    if isinstance(stats, Mapping):
        raw_norm_keys = stats.get("norm_param_keys")
        if isinstance(raw_norm_keys, (list, tuple, set, frozenset)):
            keys.update(str(k) for k in raw_norm_keys)
    if isinstance(buffers, Mapping):
        for buf_k in buffers.keys():
            if not isinstance(buf_k, str):
                continue
            if buf_k.endswith(".running_mean") or buf_k.endswith(".running_var"):
                prefix = buf_k.rsplit(".", 1)[0]
                keys.add(f"{prefix}.weight")
                keys.add(f"{prefix}.bias")
    if isinstance(params, Mapping):
        for k, v in params.items():
            if (
                isinstance(k, str)
                and isinstance(v, torch.Tensor)
                and v.is_floating_point()
                and v.ndim == 1
                and int(v.numel()) <= 1024
                and _is_norm_param_key_name(k)
            ):
                keys.add(k)
    return keys


def _should_preserve_param_fp32(key: str, tensor: torch.Tensor, fp32_keys: set[str]) -> bool:
    if not tensor.is_floating_point() or tensor.ndim != 1:
        return False
    return key in fp32_keys or (int(tensor.numel()) <= 1024 and _is_norm_param_key_name(key))


def _cast_param_for_wire(
    key: str,
    tensor: torch.Tensor,
    target_dtype: torch.dtype,
    fp32_keys: set[str],
) -> torch.Tensor:
    if target_dtype == torch.float32 or _should_preserve_param_fp32(key, tensor, fp32_keys):
        return tensor.detach().to(device="cpu").contiguous()
    return _cast_tensor_for_wire(tensor, target_dtype)


def _cast_tensor_for_wire(tensor: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    cpu_t = tensor.detach().to(device="cpu")
    if not cpu_t.is_floating_point() or cpu_t.dtype == target_dtype:
        return cpu_t.contiguous()
    if target_dtype == torch.float16 and cpu_t.numel() > 0:
        max_abs = float(cpu_t.abs().max().item())
        if math.isfinite(max_abs) and max_abs > float(torch.finfo(torch.float16).max):
            return cpu_t.contiguous()
    return cpu_t.to(dtype=target_dtype).contiguous()


def _cast_nested_moments_for_wire(
    obj: Any,
    target_dtype: torch.dtype,
    *,
    min_numel: int = _WIRE_OPT_CAST_MIN_NUMEL,
    key: str | None = None,
    preserve_exact: bool = False,
) -> Any:
    if target_dtype == torch.float32:
        return obj
    if isinstance(obj, torch.Tensor):
        if (
            not preserve_exact
            and obj.is_floating_point()
            and obj.dtype != torch.float64
            and int(obj.numel()) >= min_numel
            and (key is None or (key not in _PRESERVE_FP32_WIRE_KEYS and key not in _PRESERVE_BF16_WIRE_KEYS))
        ):
            return _cast_tensor_for_wire(obj, target_dtype)
        return obj.detach().to(device="cpu").contiguous()
    if isinstance(obj, dict):
        return {
            k: _cast_nested_moments_for_wire(
                v,
                target_dtype,
                min_numel=min_numel,
                key=k if isinstance(k, str) else None,
                preserve_exact=preserve_exact or (isinstance(k, str) and k in _PRESERVE_EXACT_WIRE_SUBTREES),
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _cast_nested_moments_for_wire(v, target_dtype, min_numel=min_numel, key=key, preserve_exact=preserve_exact)
            for v in obj
        ]
    if isinstance(obj, tuple):
        return tuple(
            _cast_nested_moments_for_wire(v, target_dtype, min_numel=min_numel, key=key, preserve_exact=preserve_exact)
            for v in obj
        )
    return obj


def _upcast_nested_from_wire(obj: Any, wire_dtype_name: str) -> Any:
    if wire_dtype_name not in ("bfloat16", "float16"):
        return obj
    wire_torch_dt = WIRE_DTYPE_MAP[wire_dtype_name]

    def _walk(val: Any, *, key: str | None = None, preserve_exact: bool = False) -> Any:
        if isinstance(val, torch.Tensor):
            if preserve_exact:
                return val
            if key is not None and key in _PRESERVE_BF16_WIRE_KEYS:
                return val.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            if val.dtype == wire_torch_dt:
                return val.detach().to(device="cpu", dtype=torch.float32).contiguous()
            return val
        if isinstance(val, dict):
            return {
                k: _walk(
                    v,
                    key=k if isinstance(k, str) else None,
                    preserve_exact=preserve_exact or (isinstance(k, str) and k in _PRESERVE_EXACT_WIRE_SUBTREES),
                )
                for k, v in val.items()
            }
        if isinstance(val, list):
            return [_walk(v, key=key, preserve_exact=preserve_exact) for v in val]
        if isinstance(val, tuple):
            return tuple(_walk(v, key=key, preserve_exact=preserve_exact) for v in val)
        return val

    return _walk(obj)


def _resolve_wire_dtype(wire_dtype: str | torch.dtype) -> tuple[str, torch.dtype]:
    if isinstance(wire_dtype, torch.dtype):
        for name, dt in WIRE_DTYPE_MAP.items():
            if dt == wire_dtype:
                return name, dt
        raise ValueError(f"Unsupported wire_dtype: {wire_dtype!r}. Expected one of {tuple(WIRE_DTYPE_MAP)}")
    if not isinstance(wire_dtype, str) or wire_dtype not in WIRE_DTYPE_MAP:
        raise ValueError(f"Unsupported wire_dtype: {wire_dtype!r}. Expected one of {tuple(WIRE_DTYPE_MAP)}")
    return wire_dtype, WIRE_DTYPE_MAP[wire_dtype]


def _normalize_row_indices(
    indices: torch.Tensor | Sequence[int],
    num_rows: int,
) -> torch.Tensor:
    if isinstance(indices, torch.Tensor):
        idx = indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    else:
        idx = torch.tensor(list(indices), dtype=torch.int64, device="cpu").reshape(-1)
    if idx.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device="cpu")
    if bool((idx < 0).any()) or bool((idx >= num_rows).any()):
        raise ValueError(f"Particle row indices out of range [0, {num_rows})")
    return torch.unique(idx, sorted=True)


def _optimizer_param_id_map(optimizer: Any) -> dict[int, int]:
    """Replicate PyTorch Optimizer.state_dict() integer parameter ID mapping."""
    mapping: dict[int, int] = {}
    start_index = 0
    for group in getattr(optimizer, "param_groups", ()):
        for offset, p in enumerate(group.get("params", ())):
            pid = id(p)
            if pid not in mapping:
                mapping[pid] = start_index + offset
        start_index += len(group.get("params", ()))
    return mapping


def _critic_allowed_ema_keys(module: nn.Module, pretrained_cls: type | None) -> set[str]:
    """Return state_dict keys of a critic module that are trainable params or mutable buffers."""
    allowed: set[str] = set()
    for key, param in module.named_parameters():
        if param.requires_grad is True:
            allowed.add(key)
    frozen_prefixes = _frozen_subtree_prefixes(module, pretrained_cls)
    for key, _buf in module.named_buffers():
        if not _buffer_in_frozen_subtree(key, frozen_prefixes):
            allowed.add(key)
    return allowed


def _flush_optimizer_caches(optimizer: Any) -> None:
    flush_fast = getattr(optimizer, "_flush_fast_cache", None)
    if callable(flush_fast):
        flush_fast()
    flush_scalars = getattr(optimizer, "_flush_scalars", None)
    if callable(flush_scalars):
        flush_scalars()
    record = getattr(optimizer, "record", None)
    if record is not None:
        flush_ema = getattr(record, "_flush_ema", None)
        if callable(flush_ema):
            flush_ema()
        flush_ema_scalars = getattr(record, "_flush_ema_scalars", None)
        if callable(flush_ema_scalars):
            flush_ema_scalars()


def _extract_prior_regularizer(trainer: Any) -> dict[str, Any] | None:
    recipe = getattr(trainer, "recipe", None)
    spread = getattr(trainer, "spread", None)
    if recipe is None or not callable(getattr(recipe, "prior_regularizer_checkpoint", None)):
        return None
    flush_spread = getattr(spread, "_flush_ema_scalars", None) if spread is not None else None
    if callable(flush_spread):
        flush_spread()
    ckpt = recipe.prior_regularizer_checkpoint(spread)
    if not ckpt:
        return None
    if isinstance(ckpt, dict) and "prior_regularizer" in ckpt:
        return _to_cpu_clone(ckpt["prior_regularizer"])
    return _to_cpu_clone(ckpt)


@dataclass
class FederatedStateSpec:
    """Partition of trainer state into trainable/mutable wire keys vs frozen keys."""

    trainable_param_keys: tuple[tuple[str, str], ...]
    frozen_param_keys: tuple[tuple[str, str], ...]
    frozen_buffer_keys: tuple[tuple[str, str], ...]
    mutable_buffer_keys: tuple[tuple[str, str], ...]
    prior_particle_keys: set[str]
    prior_num_particles: int | None
    critic_trainable_keys: dict[str, set[str]]
    optimizer_critic_names: tuple[str | None, ...] = ()
    optimizer_prior_param_ids: dict[int, set[int]] = field(default_factory=dict)
    param_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    param_dtypes: dict[str, torch.dtype] = field(default_factory=dict)
    norm_param_keys: set[str] = field(default_factory=set)

    @property
    def canonical_trainable_param_keys(self) -> tuple[str, ...]:
        return tuple(f"{root}.{key}" for root, key in self.trainable_param_keys)

    @property
    def canonical_frozen_param_keys(self) -> tuple[str, ...]:
        return tuple(f"{root}.{key}" for root, key in self.frozen_param_keys)

    @property
    def canonical_mutable_buffer_keys(self) -> tuple[str, ...]:
        return tuple(f"{root}.{key}" for root, key in self.mutable_buffer_keys)

    @property
    def canonical_frozen_buffer_keys(self) -> tuple[str, ...]:
        return tuple(f"{root}.{key}" for root, key in self.frozen_buffer_keys)

    @classmethod
    def from_trainer(cls, trainer: Any) -> "FederatedStateSpec":
        pretrained_cls = _get_pretrained_cls()
        particle_prior_cls = _get_particle_prior_cls()

        trainable_params: list[tuple[str, str]] = []
        frozen_params: list[tuple[str, str]] = []
        frozen_buffers: list[tuple[str, str]] = []
        mutable_buffers: list[tuple[str, str]] = []
        prior_particle_keys: set[str] = set()
        prior_particle_param_obj_ids: set[int] = set()
        prior_num_particles: int | None = None
        param_shapes: dict[str, tuple[int, ...]] = {}
        param_dtypes: dict[str, torch.dtype] = {}
        norm_param_keys: set[str] = set()

        prior_mod = getattr(trainer, "prior", None)
        prior_is_frozen_cloud = _is_frozen_particle_prior(prior_mod) if isinstance(prior_mod, nn.Module) else False
        prior_base = _unwrap_prior_module(prior_mod) if isinstance(prior_mod, nn.Module) else None

        for root in ("graph", "prior"):
            mod = getattr(trainer, root, None)
            if not isinstance(mod, nn.Module):
                continue

            norm_prefixes: set[str] = {
                prefix
                for prefix, sub in mod.named_modules()
                if isinstance(sub, _NORM_MODULE_TYPES)
            }

            for key, param in mod.named_parameters():
                canon = f"{root}.{key}"
                param_shapes[canon] = tuple(param.shape)
                param_dtypes[canon] = param.dtype
                if param.requires_grad is True:
                    trainable_params.append((root, key))
                    parent_prefix = key.rsplit(".", 1)[0] if "." in key else ""
                    if parent_prefix in norm_prefixes and param.is_floating_point() and param.ndim == 1:
                        norm_param_keys.add(canon)
                    if root == "prior" and param.ndim == 2 and param.shape[0] > 0:
                        is_z_name = key == "z" or key.endswith(".z")
                        is_particle_z = (
                            prior_base is not None
                            and particle_prior_cls is not None
                            and isinstance(prior_base, particle_prior_cls)
                            and param is getattr(prior_base, "z", None)
                        )
                        if is_z_name or is_particle_z:
                            prior_particle_keys.add(canon)
                            prior_particle_param_obj_ids.add(id(param))
                            if prior_num_particles is None:
                                prior_num_particles = int(param.shape[0])
                else:
                    frozen_params.append((root, key))

            frozen_prefixes = _frozen_subtree_prefixes(mod, pretrained_cls)
            for key, _buf in mod.named_buffers():
                if (root == "prior" and prior_is_frozen_cloud) or _buffer_in_frozen_subtree(key, frozen_prefixes):
                    frozen_buffers.append((root, key))
                else:
                    mutable_buffers.append((root, key))

        # Per-critic trainable + mutable-buffer keys for stripping frozen weights from EMA critics.
        critic_trainable_keys: dict[str, set[str]] = {}
        critic_opts = getattr(trainer, "critic_optimizers", None)
        opt_obj_to_critic: dict[int, str] = {}
        graph_models = getattr(getattr(trainer, "graph", None), "models", None)

        if isinstance(critic_opts, Mapping):
            for critic_name, opt in critic_opts.items():
                opt_obj_to_critic[id(opt)] = critic_name
                live_critic = getattr(opt, "critic", None)
                if not isinstance(live_critic, nn.Module) and isinstance(graph_models, Mapping):
                    live_critic = graph_models.get(critic_name)
                if isinstance(live_critic, nn.Module):
                    critic_trainable_keys[critic_name] = _critic_allowed_ema_keys(live_critic, pretrained_cls)
                else:
                    ema_critic = getattr(opt, "ema_critic", None)
                    if isinstance(ema_critic, nn.Module):
                        critic_trainable_keys[critic_name] = _critic_allowed_ema_keys(ema_critic, pretrained_cls)

        optimizers = list(getattr(trainer, "optimizers", ()) or ())
        optimizer_critic_names: list[str | None] = []
        optimizer_prior_param_ids: dict[int, set[int]] = {}
        for opt_idx, opt in enumerate(optimizers):
            critic_name = opt_obj_to_critic.get(id(opt))
            if critic_name is None and getattr(opt, "ema_critic", None) is not None:
                critic_name = f"critic_{opt_idx}"
                live_critic = getattr(opt, "critic", None)
                if isinstance(live_critic, nn.Module):
                    critic_trainable_keys[critic_name] = _critic_allowed_ema_keys(live_critic, pretrained_cls)
                else:
                    critic_trainable_keys[critic_name] = _critic_allowed_ema_keys(opt.ema_critic, pretrained_cls)
            optimizer_critic_names.append(critic_name)

            if prior_particle_param_obj_ids:
                id_map = _optimizer_param_id_map(opt)
                matched = {
                    state_pid
                    for obj_id, state_pid in id_map.items()
                    if obj_id in prior_particle_param_obj_ids
                }
                if matched:
                    optimizer_prior_param_ids[opt_idx] = matched

        return cls(
            trainable_param_keys=tuple(trainable_params),
            frozen_param_keys=tuple(frozen_params),
            frozen_buffer_keys=tuple(frozen_buffers),
            mutable_buffer_keys=tuple(mutable_buffers),
            prior_particle_keys=prior_particle_keys,
            prior_num_particles=prior_num_particles,
            critic_trainable_keys=critic_trainable_keys,
            optimizer_critic_names=tuple(optimizer_critic_names),
            optimizer_prior_param_ids=optimizer_prior_param_ids,
            param_shapes=param_shapes,
            param_dtypes=param_dtypes,
            norm_param_keys=norm_param_keys,
        )


def compute_frozen_digest(trainer: Any, spec: FederatedStateSpec) -> str:
    """Deterministic SHA-256 hex digest over all frozen params and frozen buffers."""
    hasher = hashlib.sha256()
    hasher.update(b"hypergan.federated.frozen.v1\0")

    root_params: dict[str, dict[str, torch.Tensor]] = {}
    root_buffers: dict[str, dict[str, torch.Tensor]] = {}
    for root in ("graph", "prior"):
        mod = getattr(trainer, root, None)
        if isinstance(mod, nn.Module):
            root_params[root] = dict(mod.named_parameters())
            root_buffers[root] = dict(mod.named_buffers())
        else:
            root_params[root] = {}
            root_buffers[root] = {}

    for root, key in sorted(spec.frozen_param_keys):
        tensor = root_params[root][key]
        hasher.update(b"param\0")
        hasher.update(f"{root}.{key}".encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(repr(tuple(tensor.shape)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(str(tensor.dtype).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(_tensor_raw_bytes(tensor))
        hasher.update(b"\0")

    for root, key in sorted(spec.frozen_buffer_keys):
        tensor = root_buffers[root][key]
        hasher.update(b"buffer\0")
        hasher.update(f"{root}.{key}".encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(repr(tuple(tensor.shape)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(str(tensor.dtype).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(_tensor_raw_bytes(tensor))
        hasher.update(b"\0")

    return hasher.hexdigest()


@dataclass
class TrainableState:
    """CPU-contiguous snapshot of strictly trainable parameters and mutable state."""

    params: dict[str, torch.Tensor]
    buffers: dict[str, torch.Tensor]
    ema_params: dict[str, torch.Tensor] | None = None
    optimizers: list[dict[str, Any]] | None = None
    prior_regularizer: dict[str, Any] | None = None
    prior_touched_rows: dict[str, torch.Tensor] | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    engine_state: dict[str, Any] | None = None

    def clone(self) -> "TrainableState":
        return TrainableState(
            params={k: v.detach().to(device="cpu").contiguous().clone() for k, v in self.params.items()},
            buffers={k: v.detach().to(device="cpu").contiguous().clone() for k, v in self.buffers.items()},
            ema_params=(
                None
                if self.ema_params is None
                else {k: v.detach().to(device="cpu").contiguous().clone() for k, v in self.ema_params.items()}
            ),
            optimizers=None if self.optimizers is None else _to_cpu_clone(self.optimizers),
            prior_regularizer=None if self.prior_regularizer is None else _to_cpu_clone(self.prior_regularizer),
            prior_touched_rows=(
                None
                if self.prior_touched_rows is None
                else {
                    k: v.detach().to(device="cpu", dtype=torch.int64).contiguous().clone()
                    for k, v in self.prior_touched_rows.items()
                }
            ),
            stats=copy.deepcopy(self.stats),
            engine_state=None if self.engine_state is None else _to_cpu_clone(self.engine_state),
        )

    def to_wire_dict(self, wire_dtype: str = "float32") -> dict[str, Any]:
        wire_dtype_name, target_dtype = _resolve_wire_dtype(wire_dtype)
        if target_dtype == torch.float32:
            params_wire = self.params
            ema_wire = self.ema_params
            opts_wire = self.optimizers
            pr_wire = self.prior_regularizer
        else:
            fp32_keys = _collect_fp32_wire_param_keys(self.params, self.buffers, stats=self.stats)
            params_wire = {
                k: _cast_param_for_wire(k, v, target_dtype, fp32_keys) if isinstance(v, torch.Tensor) else v
                for k, v in self.params.items()
            }
            ema_wire = (
                None
                if self.ema_params is None
                else {
                    k: _cast_param_for_wire(k, v, target_dtype, fp32_keys) if isinstance(v, torch.Tensor) else v
                    for k, v in self.ema_params.items()
                }
            )
            opts_wire = (
                None
                if self.optimizers is None
                else _cast_nested_moments_for_wire(self.optimizers, target_dtype)
            )
            pr_wire = (
                None
                if self.prior_regularizer is None
                else _cast_nested_moments_for_wire(self.prior_regularizer, target_dtype)
            )
        wire = {
            "kind": "trainable_state",
            "wire_dtype": wire_dtype_name,
            "params": params_wire,
            "buffers": self.buffers,
            "ema_params": ema_wire,
            "optimizers": opts_wire,
            "prior_regularizer": pr_wire,
            "prior_touched_rows": self.prior_touched_rows,
            "stats": self.stats,
        }
        if self.engine_state is not None:
            wire["engine_state"] = self.engine_state
        return wire

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> "TrainableState":
        wire_dtype_name = str(data.get("wire_dtype", "float32"))
        raw_params = dict(data["params"])
        raw_ema = None if data.get("ema_params") is None else dict(data["ema_params"])
        raw_opts = None if data.get("optimizers") is None else list(data["optimizers"])
        raw_pr = data.get("prior_regularizer")
        if wire_dtype_name in ("bfloat16", "float16"):
            raw_params = _upcast_nested_from_wire(raw_params, wire_dtype_name)
            if raw_ema is not None:
                raw_ema = _upcast_nested_from_wire(raw_ema, wire_dtype_name)
            if raw_opts is not None:
                raw_opts = _upcast_nested_from_wire(raw_opts, wire_dtype_name)
            if raw_pr is not None:
                raw_pr = _upcast_nested_from_wire(raw_pr, wire_dtype_name)
        return cls(
            params=raw_params,
            buffers=dict(data.get("buffers") or {}),
            ema_params=raw_ema,
            optimizers=raw_opts,
            prior_regularizer=raw_pr,
            prior_touched_rows=(
                None if data.get("prior_touched_rows") is None else dict(data["prior_touched_rows"])
            ),
            stats=dict(data.get("stats") or {}),
            engine_state=(
                None if data.get("engine_state") is None else dict(data["engine_state"])
            ),
        )


@dataclass
class TrainableDelta:
    """Wire delta from worker base state to current trainable state."""

    delta_params: dict[str, torch.Tensor]
    sparse_delta_params: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    buffers: dict[str, torch.Tensor] = field(default_factory=dict)
    ema_params: dict[str, torch.Tensor] | None = None
    optimizers: list[dict[str, Any]] | None = None
    prior_regularizer: dict[str, Any] | None = None
    prior_touched_rows: dict[str, torch.Tensor] = field(default_factory=dict)
    wire_dtype: str = "float32"
    stats: dict[str, Any] = field(default_factory=dict)
    engine_state: dict[str, Any] | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        wire_dtype_name, target_dtype = _resolve_wire_dtype(self.wire_dtype)
        if target_dtype == torch.float32:
            ema_wire = self.ema_params
            opts_wire = self.optimizers
            pr_wire = self.prior_regularizer
        else:
            fp32_keys = _collect_fp32_wire_param_keys(self.ema_params, self.buffers, stats=self.stats)
            ema_wire = (
                None
                if self.ema_params is None
                else {
                    k: _cast_param_for_wire(k, v, target_dtype, fp32_keys) if isinstance(v, torch.Tensor) else v
                    for k, v in self.ema_params.items()
                }
            )
            opts_wire = (
                None
                if self.optimizers is None
                else _cast_nested_moments_for_wire(self.optimizers, target_dtype)
            )
            pr_wire = (
                None
                if self.prior_regularizer is None
                else _cast_nested_moments_for_wire(self.prior_regularizer, target_dtype)
            )
        wire = {
            "kind": "trainable_delta",
            "delta_params": self.delta_params,
            "sparse_delta_params": {k: [idx, rows] for k, (idx, rows) in self.sparse_delta_params.items()},
            "buffers": self.buffers,
            "ema_params": ema_wire,
            "optimizers": opts_wire,
            "prior_regularizer": pr_wire,
            "prior_touched_rows": self.prior_touched_rows,
            "wire_dtype": wire_dtype_name,
            "stats": self.stats,
        }
        if self.engine_state is not None:
            wire["engine_state"] = self.engine_state
        return wire

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> "TrainableDelta":
        wire_dtype_name = str(data.get("wire_dtype", "float32"))
        raw_sparse = data.get("sparse_delta_params") or {}
        sparse = {k: (pair[0], pair[1]) for k, pair in raw_sparse.items()}
        raw_ema = None if data.get("ema_params") is None else dict(data["ema_params"])
        raw_opts = None if data.get("optimizers") is None else list(data["optimizers"])
        raw_pr = data.get("prior_regularizer")
        if wire_dtype_name in ("bfloat16", "float16"):
            if raw_ema is not None:
                raw_ema = _upcast_nested_from_wire(raw_ema, wire_dtype_name)
            if raw_opts is not None:
                raw_opts = _upcast_nested_from_wire(raw_opts, wire_dtype_name)
            if raw_pr is not None:
                raw_pr = _upcast_nested_from_wire(raw_pr, wire_dtype_name)
        return cls(
            delta_params=dict(data.get("delta_params") or {}),
            sparse_delta_params=sparse,
            buffers=dict(data.get("buffers") or {}),
            ema_params=raw_ema,
            optimizers=raw_opts,
            prior_regularizer=raw_pr,
            prior_touched_rows=dict(data.get("prior_touched_rows") or {}),
            wire_dtype=wire_dtype_name,
            stats=dict(data.get("stats") or {}),
            engine_state=(
                None if data.get("engine_state") is None else dict(data["engine_state"])
            ),
        )


def compute_touched_prior_rows(
    current_params: Mapping[str, torch.Tensor],
    base_params: Mapping[str, torch.Tensor],
    spec: FederatedStateSpec,
) -> dict[str, torch.Tensor]:
    """Compute sorted 1D int64 CPU row indices that changed in each particle table.

    Any row containing a non-finite value in ``current_params`` is also marked
    touched so downstream finite guards always inspect corrupted particle rows.
    """
    touched: dict[str, torch.Tensor] = {}
    for key in sorted(spec.prior_particle_keys):
        if key not in current_params or key not in base_params:
            continue
        cur = current_params[key].detach().to(device="cpu")
        base = base_params[key].detach().to(device="cpu")
        if cur.shape != base.shape or cur.ndim != 2:
            raise ValueError(
                f"Particle prior tensor {key!r} shape mismatch: {tuple(cur.shape)} vs {tuple(base.shape)}"
            )
        diff = cur - base
        changed = (diff != 0).any(dim=-1)
        if cur.is_floating_point():
            changed = changed | (~torch.isfinite(cur)).any(dim=-1)
        idx = torch.nonzero(changed, as_tuple=False).reshape(-1).to(dtype=torch.int64).contiguous()
        touched[key] = idx
    return touched


def extract_trainable_state(
    trainer: Any,
    spec: FederatedStateSpec,
    *,
    base_buffers: Mapping[str, torch.Tensor] | None = None,
    include_optimizer: bool = True,
    include_ema: bool = False,
    pinned_pool: PinnedHostBufferPool | None = None,
) -> TrainableState:
    """Extract strictly trainable parameters and mutable state from ``trainer`` onto CPU."""
    root_params: dict[str, dict[str, torch.Tensor]] = {}
    root_buffers: dict[str, dict[str, torch.Tensor]] = {}
    for root in ("graph", "prior"):
        mod = getattr(trainer, root, None)
        if isinstance(mod, nn.Module):
            root_params[root] = dict(mod.named_parameters())
            root_buffers[root] = dict(mod.named_buffers())
        else:
            root_params[root] = {}
            root_buffers[root] = {}

    ema_named: dict[str, dict[str, torch.Tensor]] = {}
    if include_ema:
        ema_roots = {
            "graph": getattr(trainer, "ema_graph", None),
            "prior": getattr(trainer, "ema_prior", None),
        }
        ema_named = {
            root: dict(mod.named_parameters()) if isinstance(mod, nn.Module) else {}
            for root, mod in ema_roots.items()
        }

    copied_batch: dict[str, torch.Tensor] | None = None
    if pinned_pool is not None:
        batch_items: list[tuple[str, torch.Tensor]] = []
        for root, key in spec.trainable_param_keys:
            batch_items.append((f"p:{root}.{key}", root_params[root][key]))
        for root, key in spec.mutable_buffer_keys:
            batch_items.append((f"b:{root}.{key}", root_buffers[root][key]))
        if include_ema:
            for root, key in spec.trainable_param_keys:
                if key in ema_named[root]:
                    batch_items.append((f"e:{root}.{key}", ema_named[root][key]))
        copied_batch = pinned_pool.copy_tensors(batch_items)

    params: dict[str, torch.Tensor] = {}
    trainable_param_count = 0
    trainable_bytes = 0
    for root, key in spec.trainable_param_keys:
        canon = f"{root}.{key}"
        if copied_batch is not None:
            tensor = copied_batch[f"p:{canon}"]
        else:
            tensor = root_params[root][key].detach().to(device="cpu").contiguous().clone()
        params[canon] = tensor
        trainable_param_count += int(tensor.numel())
        trainable_bytes += _tensor_nbytes(tensor)

    frozen_param_count = 0
    excluded_frozen_bytes = 0
    for root, key in spec.frozen_param_keys:
        tensor = root_params[root][key]
        frozen_param_count += int(tensor.numel())
        excluded_frozen_bytes += _tensor_nbytes(tensor)
    for root, key in spec.frozen_buffer_keys:
        tensor = root_buffers[root][key]
        excluded_frozen_bytes += _tensor_nbytes(tensor)

    buffers: dict[str, torch.Tensor] = {}
    for root, key in spec.mutable_buffer_keys:
        canon = f"{root}.{key}"
        if copied_batch is not None:
            tensor = copied_batch[f"b:{canon}"]
        else:
            tensor = root_buffers[root][key].detach().to(device="cpu").contiguous().clone()
        if base_buffers is not None and canon in base_buffers:
            if _tensors_bitwise_equal(tensor, base_buffers[canon]):
                continue
        buffers[canon] = tensor
        trainable_bytes += _tensor_nbytes(tensor)

    ema_params: dict[str, torch.Tensor] | None = None
    if include_ema:
        ema_params = {}
        for root, key in spec.trainable_param_keys:
            if key in ema_named[root]:
                canon = f"{root}.{key}"
                if copied_batch is not None:
                    ema_t = copied_batch[f"e:{canon}"]
                else:
                    ema_t = ema_named[root][key].detach().to(device="cpu").contiguous().clone()
                ema_params[canon] = ema_t
                trainable_bytes += _tensor_nbytes(ema_t)

    optimizers_out: list[dict[str, Any]] | None = None
    prior_regularizer: dict[str, Any] | None = None
    if include_optimizer:
        optimizers_out = []
        raw_opts = list(getattr(trainer, "optimizers", ()) or ())
        for opt_idx, opt in enumerate(raw_opts):
            _flush_optimizer_caches(opt)
            sd = _to_cpu_clone(opt.state_dict())
            # Strip frozen backbone weights/buffers from any critic EMA inside regularizer['ema'].
            reg = sd.get("regularizer")
            if isinstance(reg, dict) and isinstance(reg.get("ema"), dict):
                critic_name = (
                    spec.optimizer_critic_names[opt_idx]
                    if opt_idx < len(spec.optimizer_critic_names)
                    else None
                )
                allowed = spec.critic_trainable_keys.get(critic_name) if critic_name is not None else None
                if allowed is not None:
                    filtered_ema: dict[str, Any] = {}
                    for ema_k, ema_v in reg["ema"].items():
                        if ema_k in allowed:
                            filtered_ema[ema_k] = ema_v
                        elif isinstance(ema_v, torch.Tensor):
                            excluded_frozen_bytes += _tensor_nbytes(ema_v)
                    reg["ema"] = filtered_ema
            optimizers_out.append(sd)

        prior_regularizer = _extract_prior_regularizer(trainer)

    engine_state_out: dict[str, Any] | None = None
    extract_engine_fn = getattr(trainer, "extract_engine_sync_state", None)
    if callable(extract_engine_fn):
        raw_engine_state = extract_engine_fn()
        if raw_engine_state is not None:
            if not isinstance(raw_engine_state, dict):
                raise ValueError("trainer.extract_engine_sync_state() must return a dict or None")
            engine_state_out = _to_cpu_clone(raw_engine_state)

    stats: dict[str, Any] = {
        "trainable_param_count": trainable_param_count,
        "frozen_param_count": frozen_param_count,
        "trainable_bytes": trainable_bytes,
        "excluded_frozen_bytes": excluded_frozen_bytes,
    }
    if spec.norm_param_keys:
        stats["norm_param_keys"] = sorted(spec.norm_param_keys)
    return TrainableState(
        params=params,
        buffers=buffers,
        ema_params=ema_params,
        optimizers=optimizers_out,
        prior_regularizer=prior_regularizer,
        prior_touched_rows=None,
        stats=stats,
        engine_state=engine_state_out,
    )


def compute_delta(
    current: TrainableState,
    base: TrainableState,
    spec: FederatedStateSpec,
    *,
    wire_dtype: str = "float32",
) -> TrainableDelta:
    """Compute wire delta from ``base`` to ``current`` with sparse particle deltas and changed buffers."""
    wire_dtype_name, target_dtype = _resolve_wire_dtype(wire_dtype)
    prior_touched_rows = compute_touched_prior_rows(current.params, base.params, spec)
    fp32_keys = (
        _collect_fp32_wire_param_keys(
            current.params,
            base.buffers or current.buffers,
            stats=current.stats or base.stats,
            spec=spec,
        )
        if target_dtype != torch.float32
        else set()
    )

    delta_params: dict[str, torch.Tensor] = {}
    sparse_delta_params: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    wire_bytes = 0

    for root, key in spec.trainable_param_keys:
        canon = f"{root}.{key}"
        if canon not in current.params or canon not in base.params:
            raise ValueError(f"Missing trainable parameter {canon!r} while computing delta")
        cur_t = current.params[canon].detach().to(device="cpu")
        base_t = base.params[canon].detach().to(device="cpu")
        if cur_t.shape != base_t.shape:
            raise ValueError(f"Shape mismatch for {canon!r}: {tuple(cur_t.shape)} vs {tuple(base_t.shape)}")

        if canon in spec.prior_particle_keys:
            touched = prior_touched_rows.get(canon, torch.empty((0,), dtype=torch.int64))
            num_rows = int(cur_t.shape[0])
            if num_rows > 0 and int(touched.numel()) * 2 < num_rows:
                # Sparse representation when strictly fewer than 50% of particle rows participated.
                if touched.numel() > 0:
                    diff_rows = cur_t[touched] - base_t[touched]
                    if diff_rows.is_floating_point():
                        diff_rows = diff_rows.to(dtype=target_dtype)
                    diff_rows = diff_rows.contiguous()
                else:
                    out_dt = target_dtype if cur_t.is_floating_point() else cur_t.dtype
                    diff_rows = torch.empty((0, *cur_t.shape[1:]), dtype=out_dt, device="cpu")
                idx_clone = touched.clone()
                sparse_delta_params[canon] = (idx_clone, diff_rows)
                wire_bytes += _tensor_nbytes(idx_clone) + _tensor_nbytes(diff_rows)
            else:
                diff = cur_t - base_t
                if diff.is_floating_point():
                    diff = diff.to(dtype=target_dtype)
                diff = diff.contiguous()
                delta_params[canon] = diff
                wire_bytes += _tensor_nbytes(diff)
        else:
            diff = cur_t - base_t
            if diff.is_floating_point():
                diff = _cast_param_for_wire(canon, diff, target_dtype, fp32_keys)
            else:
                diff = diff.contiguous()
            delta_params[canon] = diff
            wire_bytes += _tensor_nbytes(diff)

    changed_buffers: dict[str, torch.Tensor] = {}
    for canon, cur_buf in current.buffers.items():
        cur_cpu = cur_buf.detach().to(device="cpu").contiguous()
        base_buf = base.buffers.get(canon)
        if base_buf is not None and _tensors_bitwise_equal(cur_cpu, base_buf):
            continue
        changed_buffers[canon] = cur_cpu.clone()
        wire_bytes += _tensor_nbytes(cur_cpu)

    ema_out: dict[str, torch.Tensor] | None = None
    if current.ema_params is not None:
        if target_dtype == torch.float32:
            ema_out = {
                k: v.detach().to(device="cpu").contiguous().clone()
                for k, v in current.ema_params.items()
            }
        else:
            ema_out = {
                k: _cast_param_for_wire(k, v, target_dtype, fp32_keys).clone()
                for k, v in current.ema_params.items()
            }
        for t in ema_out.values():
            wire_bytes += _tensor_nbytes(t)

    opts_out: list[dict[str, Any]] | None = None
    if current.optimizers is not None:
        opts_cloned = _to_cpu_clone(current.optimizers)
        opts_out = (
            _cast_nested_moments_for_wire(opts_cloned, target_dtype)
            if target_dtype != torch.float32
            else opts_cloned
        )

    pr_out: dict[str, Any] | None = None
    if current.prior_regularizer is not None:
        pr_cloned = _to_cpu_clone(current.prior_regularizer)
        pr_out = (
            _cast_nested_moments_for_wire(pr_cloned, target_dtype)
            if target_dtype != torch.float32
            else pr_cloned
        )

    stats: dict[str, Any] = {
        "trainable_param_count": int(current.stats.get("trainable_param_count", 0)),
        "frozen_param_count": int(current.stats.get("frozen_param_count", 0)),
        "trainable_bytes": wire_bytes,
        "excluded_frozen_bytes": int(current.stats.get("excluded_frozen_bytes", 0)),
        "wire_dtype": wire_dtype_name,
        "sparse_keys": sorted(sparse_delta_params.keys()),
        "changed_buffer_count": len(changed_buffers),
    }
    if spec.norm_param_keys:
        stats["norm_param_keys"] = sorted(spec.norm_param_keys)
    return TrainableDelta(
        delta_params=delta_params,
        sparse_delta_params=sparse_delta_params,
        buffers=changed_buffers,
        ema_params=ema_out,
        optimizers=opts_out,
        prior_regularizer=pr_out,
        prior_touched_rows=prior_touched_rows,
        wire_dtype=wire_dtype_name,
        stats=stats,
        engine_state=None if current.engine_state is None else _to_cpu_clone(current.engine_state),
    )


def apply_delta_to_state(
    base_state: TrainableState,
    delta: TrainableDelta,
    spec: FederatedStateSpec,
) -> TrainableState:
    """Reconstruct a full ``TrainableState`` from ``base_state`` + ``delta``.

    Exact inverse of ``compute_delta``: upcasts wire-quantized delta tensors to
    the base parameter dtype, applies sparse/masked updates strictly to
    ``prior_touched_rows`` while keeping untouched particle rows bit-for-bit
    identical to ``base_state``, and overlays changed buffers/EMA/optimizer
    state when present in ``delta``.
    """
    params_out: dict[str, torch.Tensor] = {}
    for root, key in spec.trainable_param_keys:
        canon = f"{root}.{key}"
        if canon not in base_state.params:
            raise ValueError(f"base_state is missing trainable parameter {canon!r}")
        base_t = base_state.params[canon].detach().to(device="cpu").contiguous().clone()

        if canon in delta.sparse_delta_params:
            raw_idx, raw_rows = delta.sparse_delta_params[canon]
            idx_cpu = raw_idx.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
            rows_cpu = raw_rows.detach().to(device="cpu")
            num_rows = int(base_t.shape[0])
            if idx_cpu.numel() != int(rows_cpu.shape[0]):
                raise ValueError(
                    f"Sparse delta row count mismatch for {canon!r}: "
                    f"{int(idx_cpu.numel())} indices vs {int(rows_cpu.shape[0])} rows"
                )
            if idx_cpu.numel() > 0:
                if bool((idx_cpu < 0).any()) or bool((idx_cpu >= num_rows).any()):
                    raise ValueError(f"Sparse delta row indices out of range [0, {num_rows}) for {canon!r}")
                if tuple(rows_cpu.shape[1:]) != tuple(base_t.shape[1:]):
                    raise ValueError(
                        f"Sparse delta row shape mismatch for {canon!r}: "
                        f"{tuple(rows_cpu.shape[1:])} vs {tuple(base_t.shape[1:])}"
                    )
                if base_t.is_floating_point():
                    work_dtype = torch.float64 if base_t.dtype == torch.float64 else torch.float32
                    updated = base_t[idx_cpu].to(dtype=work_dtype) + rows_cpu.to(dtype=work_dtype)
                    base_t[idx_cpu] = updated.to(dtype=base_t.dtype)
                else:
                    base_t[idx_cpu] = base_t[idx_cpu] + rows_cpu.to(dtype=base_t.dtype)
            params_out[canon] = base_t.contiguous()
        elif canon in delta.delta_params:
            diff = delta.delta_params[canon].detach().to(device="cpu")
            if diff.shape != base_t.shape:
                raise ValueError(
                    f"Delta shape mismatch for {canon!r}: {tuple(diff.shape)} vs {tuple(base_t.shape)}"
                )
            if canon in spec.prior_particle_keys and canon in delta.prior_touched_rows:
                touched = _normalize_row_indices(delta.prior_touched_rows[canon], int(base_t.shape[0]))
                if touched.numel() > 0:
                    if base_t.is_floating_point():
                        work_dtype = torch.float64 if base_t.dtype == torch.float64 else torch.float32
                        updated = base_t[touched].to(dtype=work_dtype) + diff[touched].to(dtype=work_dtype)
                        base_t[touched] = updated.to(dtype=base_t.dtype)
                    else:
                        base_t[touched] = base_t[touched] + diff[touched].to(dtype=base_t.dtype)
                params_out[canon] = base_t.contiguous()
            else:
                if base_t.is_floating_point():
                    work_dtype = torch.float64 if base_t.dtype == torch.float64 else torch.float32
                    updated = base_t.to(dtype=work_dtype) + diff.to(dtype=work_dtype)
                    params_out[canon] = updated.to(dtype=base_t.dtype).contiguous()
                else:
                    params_out[canon] = (base_t + diff.to(dtype=base_t.dtype)).contiguous()
        else:
            params_out[canon] = base_t

    buffers_out: dict[str, torch.Tensor] = {
        k: v.detach().to(device="cpu").contiguous().clone()
        for k, v in base_state.buffers.items()
    }
    for k, v in delta.buffers.items():
        buffers_out[k] = v.detach().to(device="cpu").contiguous().clone()

    wire_dtype_name = str(delta.wire_dtype or "float32")
    if delta.ema_params is not None:
        raw_ema = (
            _upcast_nested_from_wire(delta.ema_params, wire_dtype_name)
            if wire_dtype_name in ("bfloat16", "float16")
            else delta.ema_params
        )
        ema_out: dict[str, torch.Tensor] | None = {}
        for k, v in raw_ema.items():
            t = v.detach().to(device="cpu").contiguous().clone()
            if base_state.ema_params is not None and k in base_state.ema_params:
                target_dt = base_state.ema_params[k].dtype
                if t.is_floating_point() and target_dt.is_floating_point and t.dtype != target_dt:
                    t = t.to(dtype=target_dt)
            elif k in base_state.params:
                target_dt = base_state.params[k].dtype
                if t.is_floating_point() and target_dt.is_floating_point and t.dtype != target_dt:
                    t = t.to(dtype=target_dt)
            ema_out[k] = t
    elif base_state.ema_params is not None:
        ema_out = {
            k: v.detach().to(device="cpu").contiguous().clone()
            for k, v in base_state.ema_params.items()
        }
    else:
        ema_out = None

    if delta.optimizers is not None:
        raw_opts = (
            _upcast_nested_from_wire(delta.optimizers, wire_dtype_name)
            if wire_dtype_name in ("bfloat16", "float16")
            else delta.optimizers
        )
        opts_out: list[dict[str, Any]] | None = _to_cpu_clone(raw_opts)
    elif base_state.optimizers is not None:
        opts_out = _to_cpu_clone(base_state.optimizers)
    else:
        opts_out = None

    if delta.prior_regularizer is not None:
        raw_pr = (
            _upcast_nested_from_wire(delta.prior_regularizer, wire_dtype_name)
            if wire_dtype_name in ("bfloat16", "float16")
            else delta.prior_regularizer
        )
        pr_out: dict[str, Any] | None = _to_cpu_clone(raw_pr)
    elif base_state.prior_regularizer is not None:
        pr_out = _to_cpu_clone(base_state.prior_regularizer)
    else:
        pr_out = None

    prior_touched_out = (
        {
            k: v.detach().to(device="cpu", dtype=torch.int64).contiguous().clone()
            for k, v in delta.prior_touched_rows.items()
        }
        if delta.prior_touched_rows
        else None
    )
    stats_out = copy.deepcopy(base_state.stats)
    stats_out.update(copy.deepcopy(delta.stats))
    engine_state_out = (
        _to_cpu_clone(delta.engine_state)
        if delta.engine_state is not None
        else (_to_cpu_clone(base_state.engine_state) if base_state.engine_state is not None else None)
    )
    return TrainableState(
        params=params_out,
        buffers=buffers_out,
        ema_params=ema_out,
        optimizers=opts_out,
        prior_regularizer=pr_out,
        prior_touched_rows=prior_touched_out,
        stats=stats_out,
        engine_state=engine_state_out,
    )


def compute_reverse_merge_tensors(
    cur_params: Mapping[str, torch.Tensor],
    snap_params: Mapping[str, torch.Tensor],
    master_params: Mapping[str, torch.Tensor],
    spec: FederatedStateSpec,
    *,
    alpha: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute reverse-merged parameter tensors on CPU or directly on GPU.

    - Regular trainable params: ``master_p + alpha * (cur_p - snap_p)``
      (exact copy of ``master_p`` when ``alpha == 0.0``).
    - Learned particle tables in ``spec.prior_particle_keys``: updates ONLY rows
      that changed between ``cur_p`` and ``snap_p``; all untouched rows are kept
      bit-for-bit identical to ``master_p``.
    - Non-finite safety: if ``cur_p - snap_p`` or the merged result contains any
      non-finite values for a tensor, falls back cleanly to ``master_p``.
    """
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 1.0):
        raise ValueError(f"reverse_merge alpha must be a finite number in [0.0, 1.0], got {alpha!r}")

    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for root, key in spec.trainable_param_keys:
            canon = f"{root}.{key}"
            if canon not in cur_params or canon not in snap_params or canon not in master_params:
                raise ValueError(f"Missing parameter {canon!r} for reverse-merge")
            cur_p = cur_params[canon].detach()
            target_device = cur_p.device
            target_dtype = cur_p.dtype
            snap_p = snap_params[canon].detach()
            master_p = master_params[canon].detach()
            if cur_p.shape != snap_p.shape or cur_p.shape != master_p.shape:
                raise ValueError(
                    f"Shape mismatch in reverse-merge for {canon!r}: "
                    f"cur={tuple(cur_p.shape)}, snap={tuple(snap_p.shape)}, master={tuple(master_p.shape)}"
                )

            m_target = master_p.to(device=target_device, dtype=target_dtype)
            if alpha_f == 0.0 or not target_dtype.is_floating_point:
                out[canon] = m_target.clone()
                continue

            work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
            if canon in spec.prior_particle_keys:
                s_target = snap_p.to(device=target_device, dtype=target_dtype)
                changed = (cur_p != s_target).any(dim=-1)
                changed = changed | (~torch.isfinite(cur_p)).any(dim=-1)
                carry_rows = torch.nonzero(changed, as_tuple=False).reshape(-1)
                merged = m_target.clone()
                if carry_rows.numel() > 0:
                    c_rows = cur_p[carry_rows].to(dtype=work_dtype)
                    s_rows = snap_p.to(device=target_device, dtype=work_dtype)[carry_rows]
                    carry_diff = c_rows - s_rows
                    if not bool(torch.isfinite(carry_diff).all().item()):
                        logger.warning(
                            "reverse-merge detected non-finite overlap diff in %s; falling back to master weights",
                            canon,
                        )
                        out[canon] = m_target.clone()
                        continue
                    m_rows = master_p.to(device=target_device, dtype=work_dtype)[carry_rows]
                    updated_rows = m_rows + alpha_f * carry_diff
                    if not bool(torch.isfinite(updated_rows).all().item()):
                        logger.warning(
                            "reverse-merge produced non-finite values in %s; falling back to master weights",
                            canon,
                        )
                        out[canon] = m_target.clone()
                        continue
                    merged[carry_rows] = updated_rows.to(dtype=target_dtype)
                out[canon] = merged
            else:
                c_work = cur_p.to(dtype=work_dtype)
                s_work = snap_p.to(device=target_device, dtype=work_dtype)
                carry_diff = c_work - s_work
                if not bool(torch.isfinite(carry_diff).all().item()):
                    logger.warning(
                        "reverse-merge detected non-finite overlap diff in %s; falling back to master weights",
                        canon,
                    )
                    out[canon] = m_target.clone()
                    continue
                m_work = master_p.to(device=target_device, dtype=work_dtype)
                merged_work = m_work + alpha_f * carry_diff
                if not bool(torch.isfinite(merged_work).all().item()):
                    logger.warning(
                        "reverse-merge produced non-finite values in %s; falling back to master weights",
                        canon,
                    )
                    out[canon] = m_target.clone()
                    continue
                out[canon] = merged_work.to(dtype=target_dtype)
    return out


def _is_running_var_buffer_key(key: str) -> bool:
    return key == "running_var" or key.endswith(".running_var")


def compute_reverse_merge_buffers(
    cur_buffers: Mapping[str, torch.Tensor],
    snap_buffers: Mapping[str, torch.Tensor] | None,
    master_buffers: Mapping[str, torch.Tensor],
    spec: FederatedStateSpec,
    *,
    alpha: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute smoothly reverse-merged mutable buffers (e.g. BatchNorm stats) on CPU or GPU.

    - Floating buffers (e.g. ``running_mean``, ``running_var``):
      * ``alpha == 0.0``: exact copy of ``master_b``.
      * When ``snap_buffers`` contains the buffer with matching shape & floating dtype:
        ``master_b + alpha * (cur_b - snap_b)``.
      * Otherwise: smooth interpolation ``(1 - alpha) * master_b + alpha * cur_b``.
      * Any ``*.running_var`` buffer is clamped ``>= 0.0`` so negative overlap deltas
        never produce negative running variances.
      * Non-finite safety: falls back cleanly to ``master_b`` if overlap values or
        merged results are non-finite.
    - Non-floating integer buffers (e.g. ``int64`` ``num_batches_tracked``):
      * ``alpha == 0.0``: exact copy of ``master_b``.
      * Otherwise: monotonic ``torch.maximum(master_b, cur_b)`` with zero float math.
    - Boolean / other non-numeric buffers: exact copy of ``master_b``.
    """
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 1.0):
        raise ValueError(f"reverse_merge alpha must be a finite number in [0.0, 1.0], got {alpha!r}")

    int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for root, key in spec.mutable_buffer_keys:
            canon = f"{root}.{key}"
            if canon not in master_buffers:
                continue
            if canon not in cur_buffers:
                out[canon] = master_buffers[canon].detach().clone()
                continue
            cur_b = cur_buffers[canon].detach()
            target_device = cur_b.device
            target_dtype = cur_b.dtype
            master_b = master_buffers[canon].detach()
            if cur_b.shape != master_b.shape:
                raise ValueError(
                    f"Shape mismatch in reverse-merge buffer {canon!r}: "
                    f"cur={tuple(cur_b.shape)}, master={tuple(master_b.shape)}"
                )

            m_target = master_b.to(device=target_device, dtype=target_dtype)
            if alpha_f == 0.0:
                out[canon] = m_target.clone()
                continue

            if not target_dtype.is_floating_point:
                if target_dtype in int_dtypes:
                    out[canon] = torch.maximum(m_target, cur_b)
                else:
                    out[canon] = m_target.clone()
                continue

            work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
            m_work = master_b.to(device=target_device, dtype=work_dtype)
            c_work = cur_b.to(dtype=work_dtype)
            snap_b = snap_buffers.get(canon) if isinstance(snap_buffers, Mapping) else None
            if (
                isinstance(snap_b, torch.Tensor)
                and snap_b.shape == cur_b.shape
                and snap_b.is_floating_point()
            ):
                s_work = snap_b.detach().to(device=target_device, dtype=work_dtype)
                carry_diff = c_work - s_work
                if not bool(torch.isfinite(carry_diff).all().item()):
                    logger.warning(
                        "reverse-merge detected non-finite overlap diff in buffer %s; falling back to master buffer",
                        canon,
                    )
                    out[canon] = m_target.clone()
                    continue
                merged_work = m_work + alpha_f * carry_diff
            else:
                if not bool(torch.isfinite(c_work).all().item()):
                    logger.warning(
                        "reverse-merge detected non-finite current buffer %s; falling back to master buffer",
                        canon,
                    )
                    out[canon] = m_target.clone()
                    continue
                merged_work = (1.0 - alpha_f) * m_work + alpha_f * c_work

            if not bool(torch.isfinite(merged_work).all().item()):
                logger.warning(
                    "reverse-merge produced non-finite values in buffer %s; falling back to master buffer",
                    canon,
                )
                out[canon] = m_target.clone()
                continue

            if _is_running_var_buffer_key(canon):
                merged_work = merged_work.clamp_min(0.0)
            out[canon] = merged_work.to(dtype=target_dtype)
    return out


def _clamp_scalar_float(key: str | None, value: float) -> float:
    if not math.isfinite(value):
        return value
    if key is None:
        return value
    bounds = _FLOAT_RANGE_CLAMPS.get(key)
    if bounds is not None:
        return max(bounds[0], min(bounds[1], value))
    if key in _STRICTLY_POSITIVE_FLOAT_KEYS:
        return max(1e-6, value)
    lower = key.lower()
    if any(sub in lower for sub in _NONNEGATIVE_FLOAT_SUBSTRINGS):
        return max(0.0, value)
    return value


def _postprocess_blended_tensor(key: str | None, tensor: torch.Tensor) -> torch.Tensor:
    if key is None or not tensor.is_floating_point():
        return tensor
    if key in _SIMPLEX_TENSOR_KEYS:
        clamped = tensor.clamp_min(0.0)
        total = float(clamped.sum().item())
        if math.isfinite(total) and total > 1e-30:
            return clamped / total
        return clamped
    if key in _SPD_COV_TENSOR_KEYS:
        if tensor.ndim >= 2 and tensor.shape[-1] == tensor.shape[-2]:
            out = tensor.clone()
            torch.diagonal(out, dim1=-2, dim2=-1).clamp_min_(1e-8)
            return out
        return tensor
    if key in _POSITIVE_TENSOR_KEYS:
        return tensor.clamp_min(1e-8)
    if key in _NONNEGATIVE_TENSOR_KEYS:
        return tensor.clamp_min(0.0)
    return tensor


def _blend_tensor(
    master_t: torch.Tensor,
    worker_t: torch.Tensor,
    alpha: float,
    *,
    key: str | None = None,
    prior_touched_idx: torch.Tensor | None = None,
    prior_num_particles: int | None = None,
    allow_row_mask: bool = True,
) -> torch.Tensor:
    m_cpu = master_t.detach().to(device="cpu").contiguous()
    w_cpu = worker_t.detach().to(device="cpu").contiguous()
    if m_cpu.shape != w_cpu.shape:
        return m_cpu.clone()
    if not m_cpu.is_floating_point() or not w_cpu.is_floating_point() or key == "step":
        return m_cpu.clone()

    is_particle_tensor = (
        allow_row_mask
        and prior_num_particles is not None
        and m_cpu.ndim >= 1
        and int(m_cpu.shape[0]) == int(prior_num_particles)
        and prior_touched_idx is not None
    )
    if is_particle_tensor:
        out = m_cpu.clone()
        idx = _normalize_row_indices(prior_touched_idx, int(prior_num_particles))
        if idx.numel() == 0:
            return out
        work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
        m_rows = m_cpu[idx].to(dtype=work_dtype)
        w_rows = w_cpu[idx].to(dtype=work_dtype)
        blended_rows = (1.0 - alpha) * m_rows + alpha * w_rows
        blended_rows = _postprocess_blended_tensor(key, blended_rows)
        out[idx] = blended_rows.to(dtype=m_cpu.dtype)
        return out

    work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
    blended = (1.0 - alpha) * m_cpu.to(dtype=work_dtype) + alpha * w_cpu.to(dtype=work_dtype)
    if key is not None and "sketch" in key.lower():
        norm = blended.norm()
        if bool(torch.isfinite(norm)) and float(norm.item()) > 1e-30:
            blended = blended / norm
        else:
            return m_cpu.clone()
    blended = _postprocess_blended_tensor(key, blended)
    return blended.to(dtype=m_cpu.dtype).contiguous()


def _adopt_worker_leaf(
    worker_val: Any,
    alpha: float,
    *,
    key: str | None = None,
    prior_touched_idx: torch.Tensor | None = None,
    prior_num_particles: int | None = None,
    allow_row_mask: bool = True,
) -> Any:
    """Adopt an entry that exists in worker state but was not yet initialized on master."""
    if isinstance(worker_val, torch.Tensor):
        w_cpu = worker_val.detach().to(device="cpu").contiguous()
        if key in _PRESERVE_BF16_WIRE_KEYS:
            w_cpu = w_cpu.to(dtype=torch.bfloat16)
        elif w_cpu.dtype in (torch.bfloat16, torch.float16):
            w_cpu = w_cpu.to(dtype=torch.float32)
        if (
            allow_row_mask
            and prior_num_particles is not None
            and w_cpu.ndim >= 1
            and int(w_cpu.shape[0]) == int(prior_num_particles)
            and prior_touched_idx is not None
        ):
            out = torch.zeros_like(w_cpu)
            idx = _normalize_row_indices(prior_touched_idx, int(prior_num_particles))
            if idx.numel() > 0:
                if w_cpu.is_floating_point():
                    work_dtype = torch.float64 if w_cpu.dtype == torch.float64 else torch.float32
                    scaled = alpha * w_cpu[idx].to(dtype=work_dtype)
                    scaled = _postprocess_blended_tensor(key, scaled)
                    out[idx] = scaled.to(dtype=w_cpu.dtype)
                else:
                    out[idx] = w_cpu[idx]
            return out
        if w_cpu.is_floating_point() and key in _SPD_COV_TENSOR_KEYS:
            return _postprocess_blended_tensor(key, w_cpu)
        return w_cpu.clone()
    if isinstance(worker_val, dict):
        return {
            k: _adopt_worker_leaf(
                v,
                alpha,
                key=str(k),
                prior_touched_idx=prior_touched_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=allow_row_mask,
            )
            for k, v in worker_val.items()
        }
    if isinstance(worker_val, list):
        return [
            _adopt_worker_leaf(
                v,
                alpha,
                key=key,
                prior_touched_idx=prior_touched_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=allow_row_mask,
            )
            for v in worker_val
        ]
    if isinstance(worker_val, tuple):
        return tuple(
            _adopt_worker_leaf(
                v,
                alpha,
                key=key,
                prior_touched_idx=prior_touched_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=allow_row_mask,
            )
            for v in worker_val
        )
    return copy.deepcopy(worker_val)


def _merge_coherent_group(
    out: dict[str, Any],
    master_dict: Mapping[str, Any],
    worker_dict: Mapping[str, Any],
    alpha: float,
    *,
    flag_key: str,
    tensor_keys: tuple[str, ...],
    shape_anchor_key: str,
    prior_touched_idx: torch.Tensor | None,
    prior_num_particles: int | None,
    particle_group: bool = False,
    adopt_if_master_uninit: bool = True,
    master_only_keys: frozenset[str] = _MASTER_ONLY_KEYS,
) -> set[str]:
    """Merge a coupled (initialized_flag, tensors...) group without violating schema invariants."""
    handled: set[str] = set()
    if flag_key not in master_dict or flag_key not in worker_dict:
        return handled
    present_keys = tuple(k for k in tensor_keys if k in master_dict and k in worker_dict)
    if not present_keys:
        return handled

    handled.add(flag_key)
    handled.update(present_keys)

    m_init = bool(master_dict[flag_key])
    w_init = bool(worker_dict[flag_key])

    if not m_init and not w_init:
        out[flag_key] = False
        for k in present_keys:
            out[k] = _to_cpu_clone(master_dict[k])
        return handled

    if m_init and not w_init:
        out[flag_key] = True
        for k in present_keys:
            out[k] = _to_cpu_clone(master_dict[k])
        return handled

    if not m_init and w_init:
        if not adopt_if_master_uninit:
            out[flag_key] = False
            for k in present_keys:
                out[k] = _to_cpu_clone(master_dict[k])
            return handled
        if particle_group and prior_touched_idx is not None and prior_num_particles is not None:
            idx = _normalize_row_indices(prior_touched_idx, int(prior_num_particles))
            if idx.numel() == 0:
                out[flag_key] = False
                for k in present_keys:
                    out[k] = _to_cpu_clone(master_dict[k])
                return handled
        out[flag_key] = True
        for k in present_keys:
            out[k] = _adopt_worker_leaf(
                worker_dict[k],
                alpha,
                key=k,
                prior_touched_idx=prior_touched_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=particle_group,
            )
        return handled

    # Both initialized: require matching anchor shape before blending non-particle groups.
    m_anchor = master_dict.get(shape_anchor_key)
    w_anchor = worker_dict.get(shape_anchor_key)
    shapes_ok = (
        isinstance(m_anchor, torch.Tensor)
        and isinstance(w_anchor, torch.Tensor)
        and m_anchor.shape == w_anchor.shape
        and (
            m_anchor.dtype == w_anchor.dtype
            or (m_anchor.is_floating_point() and w_anchor.is_floating_point())
        )
    )
    out[flag_key] = True
    if not shapes_ok:
        for k in present_keys:
            out[k] = _to_cpu_clone(master_dict[k])
        return handled

    for k in present_keys:
        mv, wv = master_dict[k], worker_dict[k]
        if k in master_only_keys:
            out[k] = _to_cpu_clone(mv)
        elif isinstance(mv, torch.Tensor) and isinstance(wv, torch.Tensor):
            out[k] = _blend_tensor(
                mv,
                wv,
                alpha,
                key=k,
                prior_touched_idx=prior_touched_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=particle_group,
            )
        else:
            out[k] = _to_cpu_clone(mv)
    return handled


def merge_nested_state(
    master_obj: Any,
    worker_obj: Any,
    alpha: float,
    *,
    prior_touched_idx: torch.Tensor | Sequence[int] | None = None,
    prior_num_particles: int | None = None,
    prior_state_param_ids: set[int] | frozenset[int] | None = None,
    controller_master_only: bool = False,
) -> Any:
    """Recursively blend optimizer or ``prior_regularizer`` state dicts.

    - Matching floating-point tensors blend via ``(1 - alpha) * m + alpha * w``.
    - Any tensor with ``ndim >= 1`` and ``shape[0] == prior_num_particles`` (in a
      particle-eligible context) blends ONLY on ``prior_touched_idx``, leaving
      untouched particle rows bit-for-bit identical to Master.
    - ``*sketch*`` unit vectors (``torch.Tensor`` or ``list[float]``) are
      re-normalized to unit L2 norm after blending.
    - Continuous EMA/scale floats are blended with safe range clamps.
    - Monotonic counters, phases, schemas, discrete ledgers, ``param_groups``,
      ``sampled_rows``, and ``row_valid`` remain Master's values.
    - When ``controller_master_only=True`` (used in ``moments_only`` mode), all
      ParticleGAN ``unified_v19`` / ``unified_v18`` scalar feedback controllers,
      prototype quantizer atlases, and step-record subtrees remain strictly
      Master-owned while Adam/preconditioner moment tensors and masked
      ``prior_regularizer`` per-row tensors still blend.
    """
    alpha_f = max(0.0, min(1.0, float(alpha)))
    if master_obj is None:
        return None
    if worker_obj is None or alpha_f <= 0.0:
        return _to_cpu_clone(master_obj)

    norm_idx: torch.Tensor | None = None
    if prior_touched_idx is not None and prior_num_particles is not None:
        norm_idx = _normalize_row_indices(prior_touched_idx, int(prior_num_particles))

    master_only_keys = (
        _MASTER_ONLY_KEYS | _CONTROLLER_MASTER_ONLY_KEYS
        if controller_master_only
        else _MASTER_ONLY_KEYS
    )

    def _walk(
        m_val: Any,
        w_val: Any,
        *,
        key: str | None = None,
        in_opt_state: bool = False,
        allow_row_mask: bool = True,
    ) -> Any:
        if key is not None and key in master_only_keys:
            return _to_cpu_clone(m_val)
        if m_val is None or w_val is None:
            return _to_cpu_clone(m_val)

        if isinstance(m_val, torch.Tensor) and isinstance(w_val, torch.Tensor):
            return _blend_tensor(
                m_val,
                w_val,
                alpha_f,
                key=key,
                prior_touched_idx=norm_idx,
                prior_num_particles=prior_num_particles,
                allow_row_mask=allow_row_mask,
            )

        if type(m_val) is bool or type(w_val) is bool:
            return bool(m_val)

        if isinstance(m_val, int) and isinstance(w_val, int):
            # Integer counters/schemas stay Master's.
            return int(m_val)

        if isinstance(m_val, (int, float)) and isinstance(w_val, (int, float)):
            blended = (1.0 - alpha_f) * float(m_val) + alpha_f * float(w_val)
            return float(_clamp_scalar_float(key, blended))

        if isinstance(m_val, list) and isinstance(w_val, list):
            if (
                key is not None
                and "sketch" in key.lower()
                and len(m_val) == len(w_val)
                and len(m_val) > 0
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in m_val)
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in w_val)
            ):
                vec = torch.tensor(
                    [(1.0 - alpha_f) * float(a) + alpha_f * float(b) for a, b in zip(m_val, w_val)],
                    dtype=torch.float64,
                )
                nrm = vec.norm()
                if bool(torch.isfinite(nrm)) and float(nrm.item()) > 1e-30:
                    return [float(x) for x in (vec / nrm).tolist()]
                return list(m_val)
            if len(m_val) != len(w_val):
                return _to_cpu_clone(m_val)
            return [
                _walk(mv, wv, key=key, in_opt_state=False, allow_row_mask=allow_row_mask)
                for mv, wv in zip(m_val, w_val)
            ]

        if isinstance(m_val, tuple) and isinstance(w_val, tuple):
            if len(m_val) != len(w_val):
                return _to_cpu_clone(m_val)
            return tuple(
                _walk(mv, wv, key=key, in_opt_state=False, allow_row_mask=allow_row_mask)
                for mv, wv in zip(m_val, w_val)
            )

        if isinstance(m_val, dict) and isinstance(w_val, dict):
            # Axiom chart_state / atlas subdicts carry coupled prototype arrays + ledger:
            # only blend if both initialized with matching proto_c shape.
            if key in ("chart_state", "atlas") and "initialized" in m_val and "initialized" in w_val:
                if not (m_val.get("initialized") and w_val.get("initialized")):
                    return _to_cpu_clone(m_val)
                mc, wc = m_val.get("proto_c"), w_val.get("proto_c")
                if not (
                    isinstance(mc, torch.Tensor)
                    and isinstance(wc, torch.Tensor)
                    and mc.shape == wc.shape
                    and (mc.dtype == wc.dtype or (mc.is_floating_point() and wc.is_floating_point()))
                ):
                    return _to_cpu_clone(m_val)

            out: dict[Any, Any] = {}
            handled: set[str] = set()

            # Coherent schema-validated initialization groups.
            handled.update(
                _merge_coherent_group(
                    out, m_val, w_val, alpha_f,
                    flag_key="quantizer_initialized",
                    tensor_keys=_QUANTIZER_KEYS,
                    shape_anchor_key="proto_c",
                    prior_touched_idx=norm_idx,
                    prior_num_particles=prior_num_particles,
                    particle_group=False,
                    adopt_if_master_uninit=not controller_master_only,
                    master_only_keys=master_only_keys,
                )
            )
            handled.update(
                _merge_coherent_group(
                    out, m_val, w_val, alpha_f,
                    flag_key="rows_initialized",
                    tensor_keys=_ROW_STATE_KEYS,
                    shape_anchor_key="row_m",
                    prior_touched_idx=norm_idx,
                    prior_num_particles=prior_num_particles,
                    particle_group=True,
                    adopt_if_master_uninit=True,
                    master_only_keys=master_only_keys,
                )
            )
            handled.update(
                _merge_coherent_group(
                    out, m_val, w_val, alpha_f,
                    flag_key="ledger_initialized",
                    tensor_keys=_LEDGER_STATE_KEYS,
                    shape_anchor_key="row_pos",
                    prior_touched_idx=norm_idx,
                    prior_num_particles=prior_num_particles,
                    particle_group=True,
                    adopt_if_master_uninit=False,
                    master_only_keys=master_only_keys,
                )
            )
            handled.update(
                _merge_coherent_group(
                    out, m_val, w_val, alpha_f,
                    flag_key="chart_initialized",
                    tensor_keys=_CHART_KEYS,
                    shape_anchor_key="chart_sum",
                    prior_touched_idx=norm_idx,
                    prior_num_particles=prior_num_particles,
                    particle_group=False,
                    adopt_if_master_uninit=not controller_master_only,
                    master_only_keys=master_only_keys,
                )
            )
            handled.update(
                _merge_coherent_group(
                    out, m_val, w_val, alpha_f,
                    flag_key="proto_initialized",
                    tensor_keys=_EMPF_PROTO_KEYS,
                    shape_anchor_key="proto_sum",
                    prior_touched_idx=norm_idx,
                    prior_num_particles=prior_num_particles,
                    particle_group=False,
                    adopt_if_master_uninit=not controller_master_only,
                    master_only_keys=master_only_keys,
                )
            )

            is_opt_state_map = key == "state" and not in_opt_state

            for k, mv in m_val.items():
                if k in handled:
                    continue
                if k not in w_val:
                    out[k] = _to_cpu_clone(mv)
                    continue
                k_str = k if isinstance(k, str) else None
                child_allow_mask = allow_row_mask
                if k_str in _NON_PARTICLE_SUBTREE_KEYS or k_str in _NON_PARTICLE_TENSOR_KEYS:
                    child_allow_mask = False
                elif is_opt_state_map and prior_state_param_ids is not None and isinstance(k, int):
                    child_allow_mask = k in prior_state_param_ids
                out[k] = _walk(
                    mv,
                    w_val[k],
                    key=k_str,
                    in_opt_state=is_opt_state_map,
                    allow_row_mask=child_allow_mask,
                )

            # Inside PyTorch optimizer["state"] (or a per-parameter state entry),
            # adopt lazily initialized keys (e.g. step-0 Master or lazy m_prior/m_unit).
            if is_opt_state_map or in_opt_state:
                for k, wv in w_val.items():
                    if k in out:
                        continue
                    k_str = k if isinstance(k, str) else None
                    if k_str is not None and k_str in master_only_keys:
                        continue
                    child_allow_mask = allow_row_mask
                    if k_str in _NON_PARTICLE_SUBTREE_KEYS or k_str in _NON_PARTICLE_TENSOR_KEYS:
                        child_allow_mask = False
                    elif is_opt_state_map and prior_state_param_ids is not None and isinstance(k, int):
                        child_allow_mask = k in prior_state_param_ids
                    out[k] = _adopt_worker_leaf(
                        wv,
                        alpha_f,
                        key=k_str,
                        prior_touched_idx=norm_idx,
                        prior_num_particles=prior_num_particles,
                        allow_row_mask=child_allow_mask,
                    )

            # Keep coupled Axiom thermal_locked flag synchronized with thermal_scale.
            if not controller_master_only and "thermal_locked" in out and "thermal_scale" in out:
                ts = out["thermal_scale"]
                if isinstance(ts, (int, float)) and not isinstance(ts, bool):
                    out["thermal_locked"] = bool(float(ts) <= 1e-4)

            return out

        return _to_cpu_clone(m_val)

    return _walk(master_obj, worker_obj, key=None, in_opt_state=False, allow_row_mask=True)


def _skip_cpu_capture_guard_if_needed(optimizer: Any) -> None:
    if not isinstance(optimizer, torch.optim.Adam):
        return
    if all(p.device.type == "cpu" for group in optimizer.param_groups for p in group.get("params", ())):
        for guard in ("_accelerator_graph_capture_health_check", "_cuda_graph_capture_health_check"):
            if hasattr(optimizer, guard) and guard not in optimizer.__dict__:
                setattr(optimizer, guard, lambda: None)


def _apply_non_param_state(
    trainer: Any,
    spec: FederatedStateSpec,
    state: TrainableState,
    *,
    root_buffers: Mapping[str, Mapping[str, torch.Tensor]],
    root_params: Mapping[str, Mapping[str, nn.Parameter]] | None = None,
    buffers_override: Mapping[str, torch.Tensor] | None = None,
    sync_step: int | None = None,
    sync_optimizer_mode: str = "merge",
    apply_ema: bool = False,
    ema_update_decay: float | None = None,
    engine_sync_role: str | None = "worker",
) -> None:
    """Apply mutable buffers, optional EMA, optimizers, prior_regularizer, and thermal sync."""
    effective_buffers = state.buffers if buffers_override is None else buffers_override
    if ema_update_decay is not None:
        ema_decay_f = float(ema_update_decay)
        if not math.isfinite(ema_decay_f) or not (0.0 <= ema_decay_f <= 1.0):
            raise ValueError(f"ema_update_decay must be a finite float in [0.0, 1.0], got {ema_update_decay!r}")
    else:
        ema_decay_f = None

    with torch.no_grad():
        for root, key in spec.mutable_buffer_keys:
            canon = f"{root}.{key}"
            if canon not in effective_buffers:
                continue
            buf = root_buffers[root][key]
            src = effective_buffers[canon]
            if src.shape != buf.shape:
                raise ValueError(
                    f"Shape mismatch applying buffer {canon!r}: expected {tuple(buf.shape)}, got {tuple(src.shape)}"
                )
            buf.copy_(src.to(device=buf.device, dtype=buf.dtype))

        if apply_ema and state.ema_params is not None:
            ema_roots = {
                "graph": getattr(trainer, "ema_graph", None),
                "prior": getattr(trainer, "ema_prior", None),
            }
            for root, ema_mod in ema_roots.items():
                if not isinstance(ema_mod, nn.Module):
                    continue
                ema_named_params = dict(ema_mod.named_parameters())
                ema_named_buffers = dict(ema_mod.named_buffers())
                for r, key in spec.trainable_param_keys:
                    if r != root:
                        continue
                    canon = f"{root}.{key}"
                    if canon in state.ema_params and key in ema_named_params:
                        ep = ema_named_params[key]
                        ep.data.copy_(state.ema_params[canon].to(device=ep.device, dtype=ep.dtype))
                for r, key in spec.mutable_buffer_keys:
                    if r != root:
                        continue
                    canon = f"{root}.{key}"
                    if canon in effective_buffers and key in ema_named_buffers:
                        eb = ema_named_buffers[key]
                        eb.copy_(effective_buffers[canon].to(device=eb.device, dtype=eb.dtype))
        elif ema_decay_f is not None:
            ema_weight = 1.0 - ema_decay_f
            ema_roots = {
                "graph": getattr(trainer, "ema_graph", None),
                "prior": getattr(trainer, "ema_prior", None),
            }
            for root, ema_mod in ema_roots.items():
                if not isinstance(ema_mod, nn.Module):
                    continue
                ema_named_params = dict(ema_mod.named_parameters())
                ema_named_buffers = dict(ema_mod.named_buffers())
                if root_params is not None and root in root_params:
                    src_named_params: Mapping[str, nn.Parameter] = root_params[root]
                else:
                    src_mod = getattr(trainer, root, None)
                    src_named_params = dict(src_mod.named_parameters()) if isinstance(src_mod, nn.Module) else {}
                src_named_buffers = root_buffers.get(root, {})
                for r, key in spec.trainable_param_keys:
                    if r != root or key not in ema_named_params or key not in src_named_params:
                        continue
                    ep = ema_named_params[key]
                    sp = src_named_params[key]
                    if not ep.is_floating_point() or not sp.is_floating_point():
                        continue
                    if ema_weight >= 1.0:
                        ep.data.copy_(sp.data.to(device=ep.device, dtype=ep.dtype))
                    elif ema_weight > 0.0:
                        ep.data.lerp_(sp.data.to(device=ep.device, dtype=ep.dtype), ema_weight)
                for r, key in spec.mutable_buffer_keys:
                    if r != root or key not in ema_named_buffers or key not in src_named_buffers:
                        continue
                    eb = ema_named_buffers[key]
                    sb = src_named_buffers[key]
                    eb.copy_(sb.to(device=eb.device, dtype=eb.dtype))

    target_device = torch.device(getattr(trainer, "device", "cpu"))

    if sync_optimizer_mode in ("merge", "moments_only", "master"):
        if state.optimizers is not None:
            live_opts = list(getattr(trainer, "optimizers", ()) or ())
            if len(state.optimizers) != len(live_opts):
                raise ValueError(
                    f"Optimizer count mismatch: state has {len(state.optimizers)}, trainer has {len(live_opts)}"
                )
            for opt, saved_opt in zip(live_opts, state.optimizers):
                saved_copy = copy.deepcopy(saved_opt)
                # Preserve live device-specific flags (fused / capturable) and param group inventory.
                for actual_grp, saved_grp in zip(opt.param_groups, saved_copy.get("param_groups", ())):
                    for dev_flag in ("fused", "capturable"):
                        if dev_flag in actual_grp:
                            saved_grp[dev_flag] = actual_grp[dev_flag]
                        elif target_device.type == "cpu" and saved_grp.get(dev_flag):
                            saved_grp[dev_flag] = False

                reg = saved_copy.get("regularizer")
                if isinstance(reg, dict):
                    # Restore stripped frozen EMA critic keys from live trainer's ema_critic before loading.
                    if isinstance(reg.get("ema"), dict):
                        ema_critic = getattr(opt, "ema_critic", None)
                        if isinstance(ema_critic, nn.Module):
                            full_ema = {
                                k: v.detach().clone()
                                for k, v in ema_critic.state_dict().items()
                            }
                            for k, v in reg["ema"].items():
                                if k in full_ema:
                                    full_ema[k] = v.to(
                                        device=full_ema[k].device,
                                        dtype=full_ema[k].dtype,
                                    ).clone()
                            reg["ema"] = full_ema
                    saved_copy["regularizer"] = _move_tensors_to_device(reg, target_device)

                opt.load_state_dict(saved_copy)

                # Ensure Adam fused/capturable step tensors reside on the expected device.
                for group in opt.param_groups:
                    use_device_step = bool(group.get("fused") or group.get("capturable")) and target_device.type != "cpu"
                    step_device = target_device if use_device_step else torch.device("cpu")
                    for p in group.get("params", ()):
                        p_state = opt.state.get(p)
                        if isinstance(p_state, dict) and isinstance(p_state.get("step"), torch.Tensor):
                            p_state["step"] = p_state["step"].to(step_device)
                if target_device.type == "cpu":
                    _skip_cpu_capture_guard_if_needed(opt)
                if hasattr(opt, "_fast_cache") and getattr(opt, "_fast_cache", None) is not None:
                    opt._fast_cache = None

        if state.prior_regularizer is not None:
            recipe = getattr(trainer, "recipe", None)
            if recipe is not None and callable(getattr(recipe, "restore_prior_regularizer", None)):
                pr_payload = _move_tensors_to_device(copy.deepcopy(state.prior_regularizer), target_device)
                recipe.restore_prior_regularizer(getattr(trainer, "spread", None), pr_payload)

    thermal_coordinator = getattr(trainer, "thermal_coordinator", None)
    if thermal_coordinator is not None and callable(getattr(thermal_coordinator, "synchronize", None)):
        thermal_coordinator.synchronize()

    if engine_sync_role is not None and state.engine_state is not None:
        apply_engine_fn = getattr(trainer, "apply_engine_sync_state", None)
        if callable(apply_engine_fn):
            apply_engine_fn(copy.deepcopy(state.engine_state), role=str(engine_sync_role), weight=1.0)

    if sync_step is not None:
        trainer.step = int(sync_step)


def apply_trainable_state(
    trainer: Any,
    spec: FederatedStateSpec,
    state: TrainableState,
    *,
    sync_step: int | None = None,
    sync_optimizer_mode: str = "merge",
    apply_ema: bool = False,
    ema_update_decay: float | None = None,
    engine_sync_role: str | None = "worker",
) -> None:
    """Apply a ``TrainableState`` onto ``trainer`` without ever mutating frozen state.

    - Copies trainable parameters and mutable buffers in-place (preserving
      ``requires_grad``, parameter identity, and ``channels_last`` memory format).
    - When ``apply_ema=True`` and ``state.ema_params`` is present, copies EMA
      trainable parameters and mutable buffers into ``ema_graph`` / ``ema_prior``.
    - Otherwise, when ``ema_update_decay`` is provided (e.g. ``ema_mode="master"``
      after committing merged worker steps), advances ``ema_graph`` / ``ema_prior``
      trainable parameters toward the newly applied parameters with decay
      ``ema_update_decay`` and aligns their mutable buffers without touching any
      frozen parameters or frozen buffers.
    - Restores optimizer state when ``sync_optimizer_mode`` is ``"merge"``,
      ``"moments_only"``, or ``"master"`` (re-attaching stripped frozen EMA critic
      keys from the live critic, fixing ``fused``/``capturable`` step tensor devices,
      invalidating ``_fast_cache``), restores ``prior_regularizer``, and synchronizes
      ``trainer.thermal_coordinator``.
    - Leaves local optimizers untouched when ``sync_optimizer_mode == "local"``.
    - Updates ``trainer.step`` when ``sync_step is not None``.
    """
    if sync_optimizer_mode not in _VALID_OPT_SYNC_MODES:
        raise ValueError(
            f"sync_optimizer_mode must be one of {_VALID_OPT_SYNC_MODES}, got {sync_optimizer_mode!r}"
        )

    root_params: dict[str, dict[str, nn.Parameter]] = {}
    root_buffers: dict[str, dict[str, torch.Tensor]] = {}
    for root in ("graph", "prior"):
        mod = getattr(trainer, root, None)
        if isinstance(mod, nn.Module):
            root_params[root] = dict(mod.named_parameters())
            root_buffers[root] = dict(mod.named_buffers())
        else:
            root_params[root] = {}
            root_buffers[root] = {}

    with torch.no_grad():
        for root, key in spec.trainable_param_keys:
            canon = f"{root}.{key}"
            if canon not in state.params:
                raise ValueError(f"TrainableState is missing trainable parameter {canon!r}")
            param = root_params[root][key]
            src = state.params[canon]
            if src.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch applying {canon!r}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
                )
            was_requires_grad = param.requires_grad
            # In-place copy_ preserves tensor identity and memory format (e.g. channels_last).
            param.data.copy_(src.to(device=param.device, dtype=param.dtype))
            if param.requires_grad != was_requires_grad:
                param.requires_grad_(was_requires_grad)

    _apply_non_param_state(
        trainer,
        spec,
        state,
        root_buffers=root_buffers,
        root_params=root_params,
        sync_step=sync_step,
        sync_optimizer_mode=sync_optimizer_mode,
        apply_ema=apply_ema,
        ema_update_decay=ema_update_decay,
        engine_sync_role=engine_sync_role,
    )


def apply_reverse_merge_state(
    trainer: Any,
    spec: FederatedStateSpec,
    master_state: TrainableState,
    snap_state: TrainableState,
    *,
    alpha: float = 1.0,
    sync_step: int | None = None,
    sync_optimizer_mode: str = "local",
    apply_ema: bool = True,
    engine_sync_role: str | None = "worker",
) -> None:
    """Apply reverse-merge directly on the trainer's device without extra GPU->CPU extraction.

    Computes ``param.data = master + alpha * (param.data - snap)`` in-place on
    the trainer's device with exact ``prior_touched_rows`` masking for particle
    tables, smoothly reverse-merges mutable floating buffers (e.g. BatchNorm
    ``running_mean`` / ``running_var`` clamped ``>= 0.0``) while keeping integer
    buffers monotonic, then applies optional EMA, optimizer state (if not
    ``"local"``), and ``thermal_coordinator.synchronize()``.
    """
    if sync_optimizer_mode not in _VALID_OPT_SYNC_MODES:
        raise ValueError(
            f"sync_optimizer_mode must be one of {_VALID_OPT_SYNC_MODES}, got {sync_optimizer_mode!r}"
        )

    root_params: dict[str, dict[str, nn.Parameter]] = {}
    root_buffers: dict[str, dict[str, torch.Tensor]] = {}
    for root in ("graph", "prior"):
        mod = getattr(trainer, root, None)
        if isinstance(mod, nn.Module):
            root_params[root] = dict(mod.named_parameters())
            root_buffers[root] = dict(mod.named_buffers())
        else:
            root_params[root] = {}
            root_buffers[root] = {}

    cur_params: dict[str, torch.Tensor] = {}
    for root, key in spec.trainable_param_keys:
        canon = f"{root}.{key}"
        cur_params[canon] = root_params[root][key].data

    cur_buffers: dict[str, torch.Tensor] = {}
    for root, key in spec.mutable_buffer_keys:
        canon = f"{root}.{key}"
        cur_buffers[canon] = root_buffers[root][key]

    merged_params = compute_reverse_merge_tensors(
        cur_params,
        snap_state.params,
        master_state.params,
        spec,
        alpha=alpha,
    )
    merged_buffers = compute_reverse_merge_buffers(
        cur_buffers,
        snap_state.buffers if snap_state.buffers else None,
        master_state.buffers,
        spec,
        alpha=alpha,
    )

    with torch.no_grad():
        for root, key in spec.trainable_param_keys:
            canon = f"{root}.{key}"
            param = root_params[root][key]
            was_requires_grad = param.requires_grad
            param.data.copy_(merged_params[canon].to(device=param.device, dtype=param.dtype))
            if param.requires_grad != was_requires_grad:
                param.requires_grad_(was_requires_grad)

    _apply_non_param_state(
        trainer,
        spec,
        master_state,
        root_buffers=root_buffers,
        root_params=root_params,
        buffers_override=merged_buffers,
        sync_step=sync_step,
        sync_optimizer_mode=sync_optimizer_mode,
        apply_ema=apply_ema,
        engine_sync_role=engine_sync_role,
    )


__all__ = [
    "FederatedStateSpec",
    "PinnedHostBufferPool",
    "TrainableDelta",
    "TrainableState",
    "WIRE_DTYPE_MAP",
    "apply_delta_to_state",
    "apply_reverse_merge_state",
    "apply_trainable_state",
    "compute_delta",
    "compute_frozen_digest",
    "compute_reverse_merge_buffers",
    "compute_reverse_merge_tensors",
    "compute_touched_prior_rows",
    "extract_trainable_state",
    "merge_nested_state",
]
