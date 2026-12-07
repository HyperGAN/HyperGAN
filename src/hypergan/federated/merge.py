"""Pluggable federated merge rules with strict prior-particle participation masking.

Provides:
- ``WorkerSubmission`` and ``MergeOutcome`` dataclasses
- Public registry: ``register_federated_merge_rule``, ``get_federated_merge_rule``,
  ``create_federated_merge_rule``
- Shared staleness weighting (``staleness_weight``) and recursive finite + L2 norm guard
- Four canonical merge rules (all supporting portable ``state_dict`` / ``load_state_dict``):
  1. ``DeltaSGDMergeRule`` (``"delta_sgd"``, ``payload_kind="delta"``)
  2. ``DelayedNesterovMergeRule`` (``"delayed_nesterov"``, ``payload_kind="delta"``)
  3. ``WeightAverageMergeRule`` (``"weight_average"``, ``payload_kind="weights"``)
  4. ``QuorumDiLoCoMergeRule`` (``"quorum_diloco"``, ``payload_kind="delta"``)

Prior participation invariant:
For every learned particle table key in ``spec.prior_particle_keys`` (e.g. ``"prior.z"``),
ONLY rows listed in ``prior_touched_rows`` are updated on Master. Untouched rows in
weights, outer Nesterov velocity buffers, optimizer moment tensors, and
``prior_regularizer`` per-row tensors remain bit-for-bit unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch

from .state import (
    FederatedStateSpec,
    TrainableDelta,
    TrainableState,
    _NON_PARTICLE_SUBTREE_KEYS,
    _NON_PARTICLE_TENSOR_KEYS,
    _normalize_row_indices,
    _to_cpu_clone,
    merge_nested_state,
)

STALENESS_MODES: tuple[str, ...] = ("constant", "polynomial", "hinge")
OPT_SYNC_MODES: tuple[str, ...] = ("merge", "master", "local")
EMA_MODES: tuple[str, ...] = ("master", "merge")


@dataclass
class WorkerSubmission:
    """One asynchronous worker synchronization submission to Master."""

    worker_id: int
    base_version: int
    local_steps: int
    payload_kind: str  # "delta" or "weights"
    payload: TrainableDelta | TrainableState
    received_at: float = 0.0


@dataclass
class MergeOutcome:
    """Result of applying (or buffering/rejecting) a worker submission."""

    accepted: bool
    reason: str
    merged_workers: tuple[int, ...]
    merged_steps: int
    staleness_values: tuple[int, ...]
    effective_scale: float
    delta_norm: float
    new_state: TrainableState | None


def staleness_weight(
    staleness: int,
    mode: str,
    exponent: float = 0.5,
    hinge: int = 2,
) -> float:
    """Compute asynchronous staleness attenuation factor in ``(0, 1]``."""
    if mode not in STALENESS_MODES:
        raise ValueError(f"Unknown staleness mode {mode!r}. Expected one of {STALENESS_MODES}")
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float)) or not math.isfinite(exponent) or exponent < 0.0:
        raise ValueError("staleness exponent must be a finite float >= 0.0")
    if isinstance(hinge, bool) or not isinstance(hinge, int) or hinge < 0:
        raise ValueError("staleness hinge must be a non-negative integer")

    tau = max(0, int(staleness))
    if mode == "constant":
        return 1.0
    if mode == "polynomial":
        return float((1.0 + tau) ** (-float(exponent)))
    # "hinge": full weight up to hinge, then smooth polynomial decay beyond hinge
    if tau <= hinge:
        return 1.0
    return float((1.0 + (tau - hinge)) ** (-float(exponent)))


def _check_nested_finite(obj: Any, path: str) -> tuple[bool, str]:
    """Recursively verify every tensor and float scalar in ``obj`` is finite."""
    if obj is None:
        return True, ""
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() or obj.is_complex():
            if not bool(torch.isfinite(obj).all()):
                return False, f"non-finite tensor at {path}"
        return True, ""
    if isinstance(obj, bool):
        return True, ""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return False, f"non-finite float at {path}"
        return True, ""
    if isinstance(obj, dict):
        for k, v in obj.items():
            ok, msg = _check_nested_finite(v, f"{path}.{k}")
            if not ok:
                return False, msg
        return True, ""
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            ok, msg = _check_nested_finite(v, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, ""
    return True, ""


def validate_payload_finite(
    payload: TrainableDelta | TrainableState,
    spec: FederatedStateSpec | None = None,
) -> tuple[bool, str]:
    """Verify every tensor and float scalar in ``payload`` is finite and structurally valid."""
    if isinstance(payload, TrainableDelta):
        ok, msg = _check_nested_finite(payload.delta_params, "delta_params")
        if not ok:
            return False, msg
        for k, pair in payload.sparse_delta_params.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                return False, f"invalid sparse_delta_params entry at {k}"
            idx, rows = pair
            if not isinstance(idx, torch.Tensor) or not isinstance(rows, torch.Tensor):
                return False, f"sparse_delta_params.{k} must contain tensors"
            if idx.ndim != 1 or int(idx.shape[0]) != int(rows.shape[0]):
                return False, f"sparse_delta_params.{k} index/row length mismatch"
            if idx.numel() > 0:
                if bool((idx < 0).any()):
                    return False, f"sparse_delta_params.{k} contains negative row index"
                if spec is not None and k in spec.param_shapes:
                    num_rows = spec.param_shapes[k][0]
                    if bool((idx >= num_rows).any()):
                        return False, f"sparse_delta_params.{k} row index out of bounds [0, {num_rows})"
            ok, msg = _check_nested_finite(rows, f"sparse_delta_params.{k}.rows")
            if not ok:
                return False, msg
    elif isinstance(payload, TrainableState):
        ok, msg = _check_nested_finite(payload.params, "params")
        if not ok:
            return False, msg
    else:
        return False, f"unsupported payload type {type(payload).__name__}"

    for attr in ("buffers", "ema_params", "optimizers", "prior_regularizer"):
        ok, msg = _check_nested_finite(getattr(payload, attr, None), attr)
        if not ok:
            return False, msg
    return True, ""


def _step_factor(local_steps: int, sync_every_steps: int | None, step_scale_deltas: bool) -> float:
    if not step_scale_deltas or sync_every_steps is None or sync_every_steps <= 0:
        return 1.0
    if local_steps <= 0:
        return 0.0
    return min(1.0, float(local_steps) / float(sync_every_steps))


def _resolve_delta_for_key(
    key: str,
    master_tensor: torch.Tensor,
    delta: TrainableDelta,
    spec: FederatedStateSpec,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(touched_idx, delta_rows)`` for particle keys, or ``(None, full_delta)``."""
    if key in spec.prior_particle_keys:
        num_rows = int(master_tensor.shape[0])
        if key in delta.prior_touched_rows:
            touched = _normalize_row_indices(delta.prior_touched_rows[key], num_rows)
        elif key in delta.sparse_delta_params:
            touched = _normalize_row_indices(delta.sparse_delta_params[key][0], num_rows)
        elif key in delta.delta_params:
            d_full = delta.delta_params[key].detach().to(device="cpu")
            touched = torch.nonzero((d_full != 0).any(dim=-1), as_tuple=False).reshape(-1).to(dtype=torch.int64)
        else:
            touched = torch.empty((0,), dtype=torch.int64)

        if touched.numel() == 0:
            return touched, torch.empty((0, *master_tensor.shape[1:]), dtype=torch.float32)

        if key in delta.sparse_delta_params:
            sp_idx, sp_vals = delta.sparse_delta_params[key]
            sp_idx_cpu = sp_idx.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
            sp_vals_cpu = sp_vals.detach().to(device="cpu")
            if sp_idx_cpu.shape == touched.shape and bool(torch.equal(sp_idx_cpu, touched)):
                return touched, sp_vals_cpu
            # Map sparse index positions to requested touched rows.
            pos_map = {int(r): i for i, r in enumerate(sp_idx_cpu.tolist())}
            rows = torch.zeros((int(touched.numel()), *master_tensor.shape[1:]), dtype=sp_vals_cpu.dtype)
            for out_i, r in enumerate(touched.tolist()):
                src_i = pos_map.get(int(r))
                if src_i is not None:
                    rows[out_i] = sp_vals_cpu[src_i]
            return touched, rows

        if key in delta.delta_params:
            return touched, delta.delta_params[key].detach().to(device="cpu")[touched]
        return torch.empty((0,), dtype=torch.int64), torch.empty((0, *master_tensor.shape[1:]), dtype=torch.float32)

    if key not in delta.delta_params:
        raise ValueError(f"TrainableDelta is missing parameter delta {key!r}")
    return None, delta.delta_params[key].detach().to(device="cpu")


def _union_touched_indices(
    touched_map: Mapping[str, torch.Tensor] | None,
    spec: FederatedStateSpec,
) -> torch.Tensor | None:
    """Return sorted unique union of touched particle indices across all particle keys."""
    if spec.prior_num_particles is None:
        return None
    if not touched_map:
        return torch.empty((0,), dtype=torch.int64)
    parts: list[torch.Tensor] = []
    for k in sorted(spec.prior_particle_keys):
        if k in touched_map and touched_map[k] is not None:
            parts.append(_normalize_row_indices(touched_map[k], spec.prior_num_particles))
    if not parts:
        return torch.empty((0,), dtype=torch.int64)
    cat = torch.cat(parts, dim=0)
    return torch.unique(cat, sorted=True) if cat.numel() > 0 else torch.empty((0,), dtype=torch.int64)


def _merge_buffers(
    master_buffers: Mapping[str, torch.Tensor],
    worker_buffers: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    alpha_f = max(0.0, min(1.0, float(alpha)))
    out: dict[str, torch.Tensor] = {}
    for k, m_buf in master_buffers.items():
        m_cpu = m_buf.detach().to(device="cpu").contiguous()
        if k not in worker_buffers or alpha_f <= 0.0:
            out[k] = m_cpu.clone()
            continue
        w_cpu = worker_buffers[k].detach().to(device="cpu").contiguous()
        if m_cpu.shape != w_cpu.shape or m_cpu.dtype != w_cpu.dtype or not m_cpu.is_floating_point():
            out[k] = m_cpu.clone()
            continue
        work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
        blended = (1.0 - alpha_f) * m_cpu.to(dtype=work_dtype) + alpha_f * w_cpu.to(dtype=work_dtype)
        out[k] = blended.to(dtype=m_cpu.dtype).contiguous()
    return out


def _merge_ema_params(
    master_ema: Mapping[str, torch.Tensor] | None,
    worker_ema: Mapping[str, torch.Tensor] | None,
    alpha: float,
    spec: FederatedStateSpec,
    ema_mode: str,
    touched_map: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    if master_ema is None:
        return None
    if ema_mode != "merge" or worker_ema is None or alpha <= 0.0:
        return {k: v.detach().to(device="cpu").contiguous().clone() for k, v in master_ema.items()}
    alpha_f = max(0.0, min(1.0, float(alpha)))
    out: dict[str, torch.Tensor] = {}
    for k, m_t in master_ema.items():
        m_cpu = m_t.detach().to(device="cpu").contiguous()
        if k not in worker_ema:
            out[k] = m_cpu.clone()
            continue
        w_cpu = worker_ema[k].detach().to(device="cpu").contiguous()
        if m_cpu.shape != w_cpu.shape or m_cpu.dtype != w_cpu.dtype or not m_cpu.is_floating_point():
            out[k] = m_cpu.clone()
            continue
        work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
        if k in spec.prior_particle_keys:
            res = m_cpu.clone()
            touched = touched_map.get(k)
            if touched is not None and touched.numel() > 0:
                idx = _normalize_row_indices(touched, int(m_cpu.shape[0]))
                blended = (1.0 - alpha_f) * m_cpu[idx].to(dtype=work_dtype) + alpha_f * w_cpu[idx].to(dtype=work_dtype)
                res[idx] = blended.to(dtype=m_cpu.dtype)
            out[k] = res
        else:
            blended = (1.0 - alpha_f) * m_cpu.to(dtype=work_dtype) + alpha_f * w_cpu.to(dtype=work_dtype)
            out[k] = blended.to(dtype=m_cpu.dtype).contiguous()
    return out


def _merge_optimizers_and_prior_reg(
    master_state: TrainableState,
    worker_optimizers: list[dict[str, Any]] | None,
    worker_prior_reg: dict[str, Any] | None,
    alpha: float,
    spec: FederatedStateSpec,
    sync_optimizer_state: str,
    union_touched: torch.Tensor | None,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    if sync_optimizer_state != "merge":
        return (
            None if master_state.optimizers is None else _to_cpu_clone(master_state.optimizers),
            None if master_state.prior_regularizer is None else _to_cpu_clone(master_state.prior_regularizer),
        )

    merged_opts: list[dict[str, Any]] | None = None
    if master_state.optimizers is not None:
        if worker_optimizers is not None and len(worker_optimizers) == len(master_state.optimizers):
            merged_opts = []
            for opt_idx, (m_opt, w_opt) in enumerate(zip(master_state.optimizers, worker_optimizers)):
                prior_pids = spec.optimizer_prior_param_ids.get(opt_idx)
                is_non_prior_opt = bool(spec.optimizer_prior_param_ids) and not prior_pids
                if spec.prior_num_particles is None or is_non_prior_opt:
                    opt_touched = None
                    opt_num_particles = None
                    opt_prior_pids = None
                else:
                    opt_touched = union_touched
                    opt_num_particles = spec.prior_num_particles
                    opt_prior_pids = prior_pids if spec.optimizer_prior_param_ids else None
                merged_opts.append(
                    merge_nested_state(
                        m_opt,
                        w_opt,
                        alpha,
                        prior_touched_idx=opt_touched,
                        prior_num_particles=opt_num_particles,
                        prior_state_param_ids=opt_prior_pids,
                    )
                )
        else:
            merged_opts = _to_cpu_clone(master_state.optimizers)

    merged_pr: dict[str, Any] | None = None
    if master_state.prior_regularizer is not None:
        if worker_prior_reg is not None:
            merged_pr = merge_nested_state(
                master_state.prior_regularizer,
                worker_prior_reg,
                alpha,
                prior_touched_idx=union_touched,
                prior_num_particles=spec.prior_num_particles,
            )
        else:
            merged_pr = _to_cpu_clone(master_state.prior_regularizer)

    return merged_opts, merged_pr


def _combine_worker_nested_batch(
    master_ref: Any,
    worker_objs: list[Any],
    weights: list[float],
    worker_touched_list: list[torch.Tensor | None],
    *,
    prior_num_particles: int | None,
    prior_state_param_ids: set[int] | frozenset[int] | None = None,
) -> Any:
    """Order-invariant weighted mean of worker nested states with per-row participation normalization."""
    valid_pairs = [(obj, w, t_idx) for obj, w, t_idx in zip(worker_objs, weights, worker_touched_list) if obj is not None]
    if not valid_pairs:
        return None
    if len(valid_pairs) == 1:
        return _to_cpu_clone(valid_pairs[0][0])

    def _agg(
        m_val: Any,
        items: list[tuple[Any, float, torch.Tensor | None]],
        *,
        key: str | None = None,
        in_opt_state: bool = False,
        allow_row_mask: bool = True,
    ) -> Any:
        non_none = [(v, w, tidx) for v, w, tidx in items if v is not None]
        if not non_none:
            return None

        tensor_ref = m_val if isinstance(m_val, torch.Tensor) else non_none[0][0]
        ref = non_none[0][0]

        if isinstance(tensor_ref, torch.Tensor):
            ref_cpu = tensor_ref.detach().to(device="cpu").contiguous()
            matching = [
                (v.detach().to(device="cpu").contiguous(), w, tidx)
                for v, w, tidx in non_none
                if isinstance(v, torch.Tensor) and v.shape == ref_cpu.shape and v.dtype == ref_cpu.dtype
            ]
            if not matching:
                return ref_cpu.clone()
            if not ref_cpu.is_floating_point() or key == "step":
                return ref_cpu.clone()

            work_dtype = torch.float64 if ref_cpu.dtype == torch.float64 else torch.float32
            is_particle = (
                allow_row_mask
                and prior_num_particles is not None
                and ref_cpu.ndim >= 1
                and int(ref_cpu.shape[0]) == int(prior_num_particles)
                and any(tidx is not None for _, _, tidx in matching)
            )
            if is_particle:
                out = ref_cpu.clone() if isinstance(m_val, torch.Tensor) else torch.zeros_like(ref_cpu)
                n_rows = int(ref_cpu.shape[0])
                val_acc = torch.zeros(ref_cpu.shape, dtype=work_dtype)
                w_acc = torch.zeros((n_rows,), dtype=work_dtype)
                for v_t, w_f, tidx in matching:
                    if tidx is None or tidx.numel() == 0:
                        continue
                    idx = _normalize_row_indices(tidx, n_rows)
                    if idx.numel() == 0:
                        continue
                    val_acc[idx] += float(w_f) * v_t[idx].to(dtype=work_dtype)
                    w_acc[idx] += float(w_f)
                participated = torch.nonzero(w_acc > 0, as_tuple=False).reshape(-1)
                if participated.numel() > 0:
                    denom = w_acc[participated].reshape((-1,) + (1,) * (ref_cpu.ndim - 1))
                    out[participated] = (val_acc[participated] / denom).to(dtype=ref_cpu.dtype)
                return out

            w_sum = sum(w for _, w, _ in matching)
            if w_sum <= 0.0:
                return matching[0][0].clone()
            acc = torch.zeros(ref_cpu.shape, dtype=work_dtype)
            for v_t, w_f, _ in matching:
                acc.add_(v_t.to(dtype=work_dtype), alpha=float(w_f) / w_sum)
            return acc.to(dtype=ref_cpu.dtype).contiguous()

        if type(ref) is bool:
            if key is not None and (key == "initialized" or key.endswith("_initialized")):
                return any(bool(v) for v, _, _ in non_none)
            return bool(ref)

        if isinstance(ref, int):
            return int(ref)

        if isinstance(ref, float):
            nums = [(float(v), w) for v, w, _ in non_none if isinstance(v, (int, float)) and not isinstance(v, bool)]
            w_sum = sum(w for _, w in nums)
            if w_sum <= 0.0:
                return float(ref)
            return float(sum(v * w for v, w in nums) / w_sum)

        if isinstance(ref, list):
            if (
                key is not None
                and "sketch" in key.lower()
                and len(ref) > 0
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ref)
            ):
                matching_lists = [
                    (v, w)
                    for v, w, _ in non_none
                    if isinstance(v, list)
                    and len(v) == len(ref)
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
                ]
                w_sum = sum(w for _, w in matching_lists)
                if w_sum > 0.0:
                    vec = torch.zeros((len(ref),), dtype=torch.float64)
                    for v_l, w_f in matching_lists:
                        vec.add_(torch.tensor(v_l, dtype=torch.float64), alpha=float(w_f) / w_sum)
                    nrm = vec.norm()
                    if bool(torch.isfinite(nrm)) and float(nrm.item()) > 1e-30:
                        return [float(x) for x in (vec / nrm).tolist()]
                return list(ref)
            return _to_cpu_clone(non_none[0][0])

        if isinstance(ref, dict):
            is_opt_state_map = key == "state" and not in_opt_state
            all_keys = list(ref.keys())
            if is_opt_state_map or in_opt_state:
                seen = set(all_keys)
                for v_d, _, _ in non_none:
                    if isinstance(v_d, dict):
                        for kk in v_d.keys():
                            if kk not in seen:
                                all_keys.append(kk)
                                seen.add(kk)
            out_dict: dict[Any, Any] = {}
            for kk in all_keys:
                child_items = [
                    (v_d[kk], w_f, tidx)
                    for v_d, w_f, tidx in non_none
                    if isinstance(v_d, dict) and kk in v_d
                ]
                if not child_items:
                    if isinstance(m_val, dict) and kk in m_val:
                        out_dict[kk] = _to_cpu_clone(m_val[kk])
                    continue
                child_m = m_val.get(kk) if isinstance(m_val, dict) else None
                kk_str = kk if isinstance(kk, str) else None
                child_allow_mask = allow_row_mask
                if kk_str in _NON_PARTICLE_SUBTREE_KEYS or kk_str in _NON_PARTICLE_TENSOR_KEYS:
                    child_allow_mask = False
                elif is_opt_state_map and prior_state_param_ids is not None and isinstance(kk, int):
                    child_allow_mask = kk in prior_state_param_ids
                out_dict[kk] = _agg(
                    child_m,
                    child_items,
                    key=kk_str,
                    in_opt_state=is_opt_state_map,
                    allow_row_mask=child_allow_mask,
                )
            return out_dict

        return _to_cpu_clone(ref)

    return _agg(master_ref, valid_pairs, key=None, in_opt_state=False, allow_row_mask=True)


def _extract_rule_option(config: Any, kwargs: Mapping[str, Any], name: str, default: Any) -> Any:
    if name in kwargs:
        return kwargs[name]
    if config is not None:
        if isinstance(config, Mapping) and name in config:
            return config[name]
        if hasattr(config, name):
            return getattr(config, name)
    return default


class FederatedMergeRule:
    """Base class for pluggable asynchronous federated merge rules."""

    name: str = ""
    payload_kind: str = "delta"

    def __init__(self, *, config: Any = None, **kwargs: Any) -> None:
        self.outer_lr = float(_extract_rule_option(config, kwargs, "outer_lr", 0.5))
        self.outer_momentum = float(_extract_rule_option(config, kwargs, "outer_momentum", 0.9))
        self.mix_alpha = float(_extract_rule_option(config, kwargs, "mix_alpha", 0.25))
        self.staleness_decay = str(_extract_rule_option(config, kwargs, "staleness_decay", "polynomial"))
        self.staleness_exponent = float(_extract_rule_option(config, kwargs, "staleness_exponent", 0.5))
        self.staleness_hinge = int(_extract_rule_option(config, kwargs, "staleness_hinge", 2))
        self.quorum = int(_extract_rule_option(config, kwargs, "quorum", 1))
        self.quorum_grace_seconds = float(_extract_rule_option(config, kwargs, "quorum_grace_seconds", 5.0))
        self.sync_optimizer_state = str(_extract_rule_option(config, kwargs, "sync_optimizer_state", "merge"))
        self.ema_mode = str(_extract_rule_option(config, kwargs, "ema_mode", "master"))
        self.max_delta_norm = float(_extract_rule_option(config, kwargs, "max_delta_norm", 0.0))
        self.step_scale_deltas = bool(_extract_rule_option(config, kwargs, "step_scale_deltas", True))
        raw_sync_every = _extract_rule_option(config, kwargs, "sync_every_steps", None)
        self.sync_every_steps: int | None = None if raw_sync_every is None else int(raw_sync_every)

        if self.staleness_decay not in STALENESS_MODES:
            raise ValueError(f"Invalid staleness_decay {self.staleness_decay!r}")
        if self.sync_optimizer_state not in OPT_SYNC_MODES:
            raise ValueError(f"Invalid sync_optimizer_state {self.sync_optimizer_state!r}")
        if self.ema_mode not in EMA_MODES:
            raise ValueError(f"Invalid ema_mode {self.ema_mode!r}")
        if not math.isfinite(self.outer_lr) or self.outer_lr <= 0.0:
            raise ValueError("outer_lr must be a finite positive float")
        if not math.isfinite(self.outer_momentum) or not (0.0 <= self.outer_momentum < 1.0):
            raise ValueError("outer_momentum must be a finite float in [0.0, 1.0)")
        if not math.isfinite(self.mix_alpha) or not (0.0 < self.mix_alpha <= 1.0):
            raise ValueError("mix_alpha must be a finite float in (0.0, 1.0]")
        if not math.isfinite(self.max_delta_norm) or self.max_delta_norm < 0.0:
            raise ValueError("max_delta_norm must be a finite float >= 0.0")
        if self.quorum < 1:
            raise ValueError("quorum must be >= 1")

        self.merges_applied: int = 0
        self.merges_rejected: int = 0

    def _validate_submission(
        self,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
    ) -> MergeOutcome | None:
        if submission.payload_kind != self.payload_kind:
            self.merges_rejected += 1
            return MergeOutcome(
                accepted=False,
                reason=f"payload_kind_mismatch: rule {self.name!r} requires {self.payload_kind!r}, got {submission.payload_kind!r}",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=0.0,
                new_state=None,
            )
        if submission.local_steps < 0:
            self.merges_rejected += 1
            return MergeOutcome(
                accepted=False,
                reason="invalid_local_steps: local_steps must be >= 0",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=0.0,
                new_state=None,
            )
        expected_cls = TrainableDelta if self.payload_kind == "delta" else TrainableState
        if not isinstance(submission.payload, expected_cls):
            self.merges_rejected += 1
            return MergeOutcome(
                accepted=False,
                reason=f"payload_type_mismatch: expected {expected_cls.__name__}, got {type(submission.payload).__name__}",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=0.0,
                new_state=None,
            )
        ok, err = validate_payload_finite(submission.payload, spec=spec)
        if not ok:
            self.merges_rejected += 1
            return MergeOutcome(
                accepted=False,
                reason=f"non_finite_payload: {err}",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=float("nan"),
                new_state=None,
            )
        return None

    def merge(
        self,
        master_state: TrainableState,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        return {
            "rule": self.name,
            "outer_lr": self.outer_lr,
            "outer_momentum": self.outer_momentum,
            "mix_alpha": self.mix_alpha,
            "staleness_decay": self.staleness_decay,
            "staleness_exponent": self.staleness_exponent,
            "staleness_hinge": self.staleness_hinge,
            "quorum": self.quorum,
            "quorum_grace_seconds": self.quorum_grace_seconds,
            "sync_optimizer_state": self.sync_optimizer_state,
            "ema_mode": self.ema_mode,
            "max_delta_norm": self.max_delta_norm,
            "step_scale_deltas": self.step_scale_deltas,
            "sync_every_steps": self.sync_every_steps,
            "merges_applied": self.merges_applied,
            "merges_rejected": self.merges_rejected,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("rule") not in (None, self.name):
            raise ValueError(f"Merge rule mismatch: expected {self.name!r}, got {state.get('rule')!r}")
        if "outer_lr" in state:
            self.outer_lr = float(state["outer_lr"])
        if "outer_momentum" in state:
            self.outer_momentum = float(state["outer_momentum"])
        if "mix_alpha" in state:
            self.mix_alpha = float(state["mix_alpha"])
        if "staleness_decay" in state:
            self.staleness_decay = str(state["staleness_decay"])
        if "staleness_exponent" in state:
            self.staleness_exponent = float(state["staleness_exponent"])
        if "staleness_hinge" in state:
            self.staleness_hinge = int(state["staleness_hinge"])
        if "quorum" in state:
            self.quorum = int(state["quorum"])
        if "quorum_grace_seconds" in state:
            self.quorum_grace_seconds = float(state["quorum_grace_seconds"])
        if "sync_optimizer_state" in state:
            self.sync_optimizer_state = str(state["sync_optimizer_state"])
        if "ema_mode" in state:
            self.ema_mode = str(state["ema_mode"])
        if "max_delta_norm" in state:
            self.max_delta_norm = float(state["max_delta_norm"])
        if "step_scale_deltas" in state:
            self.step_scale_deltas = bool(state["step_scale_deltas"])
        if "sync_every_steps" in state:
            self.sync_every_steps = None if state["sync_every_steps"] is None else int(state["sync_every_steps"])
        self.merges_applied = int(state.get("merges_applied", 0))
        self.merges_rejected = int(state.get("merges_rejected", 0))


# ==============================================================================
# Rule 1: DeltaSGDMergeRule ("delta_sgd")
# ==============================================================================


class DeltaSGDMergeRule(FederatedMergeRule):
    """Asynchronous outer SGD over worker deltas with staleness decay and prior-row masking."""

    name: str = "delta_sgd"
    payload_kind: str = "delta"

    def merge(
        self,
        master_state: TrainableState,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        rejected = self._validate_submission(submission, spec)
        if rejected is not None:
            return rejected

        assert isinstance(submission.payload, TrainableDelta)
        delta = submission.payload
        eff_master_ver = submission.base_version if master_version is None else int(master_version)
        tau = max(0, eff_master_ver - int(submission.base_version))
        s_w = staleness_weight(tau, self.staleness_decay, self.staleness_exponent, self.staleness_hinge)
        step_f = _step_factor(submission.local_steps, self.sync_every_steps, self.step_scale_deltas)
        eta = self.outer_lr * s_w * step_f

        resolved: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        sq_norm_sum = 0.0
        touched_map: dict[str, torch.Tensor] = {}

        for key, m_p in master_state.params.items():
            touched, d_val = _resolve_delta_for_key(key, m_p, delta, spec)
            resolved[key] = (touched, d_val)
            if touched is not None:
                touched_map[key] = touched
            if d_val is not None and d_val.numel() > 0 and d_val.is_floating_point():
                sq_norm_sum += float(d_val.to(dtype=torch.float64).pow(2).sum().item())

        raw_norm = math.sqrt(max(0.0, sq_norm_sum))
        clip_scale = 1.0
        if self.max_delta_norm > 0.0 and raw_norm > self.max_delta_norm:
            clip_scale = self.max_delta_norm / raw_norm
        delta_norm = raw_norm * clip_scale
        step_scale = eta * clip_scale

        new_params: dict[str, torch.Tensor] = {}
        for key, m_p in master_state.params.items():
            m_cpu = m_p.detach().to(device="cpu").contiguous()
            touched, d_val = resolved[key]
            work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
            if key in spec.prior_particle_keys:
                updated = m_cpu.clone()
                if touched is not None and touched.numel() > 0 and d_val is not None:
                    updated[touched] = (
                        m_cpu[touched].to(dtype=work_dtype) + step_scale * d_val.to(dtype=work_dtype)
                    ).to(dtype=m_cpu.dtype)
                new_params[key] = updated
            else:
                assert d_val is not None
                new_params[key] = (
                    m_cpu.to(dtype=work_dtype) + step_scale * d_val.to(dtype=work_dtype)
                ).to(dtype=m_cpu.dtype).contiguous()

        blend_alpha = min(1.0, max(0.0, eta))
        union_touched = _union_touched_indices(touched_map, spec)
        new_buffers = _merge_buffers(master_state.buffers, delta.buffers, blend_alpha)
        new_ema = _merge_ema_params(
            master_state.ema_params, delta.ema_params, blend_alpha, spec, self.ema_mode, touched_map
        )
        new_opts, new_pr = _merge_optimizers_and_prior_reg(
            master_state,
            delta.optimizers,
            delta.prior_regularizer,
            blend_alpha,
            spec,
            self.sync_optimizer_state,
            union_touched,
        )

        self.merges_applied += 1
        new_state = TrainableState(
            params=new_params,
            buffers=new_buffers,
            ema_params=new_ema,
            optimizers=new_opts,
            prior_regularizer=new_pr,
            prior_touched_rows=touched_map if touched_map else None,
            stats=copy.deepcopy(master_state.stats),
        )
        return MergeOutcome(
            accepted=True,
            reason="merged",
            merged_workers=(int(submission.worker_id),),
            merged_steps=int(submission.local_steps),
            staleness_values=(tau,),
            effective_scale=float(eta),
            delta_norm=float(delta_norm),
            new_state=new_state,
        )


# ==============================================================================
# Rule 2: DelayedNesterovMergeRule ("delayed_nesterov")
# ==============================================================================


class DelayedNesterovMergeRule(FederatedMergeRule):
    """Asynchronous outer Nesterov momentum over worker deltas with strict particle velocity masking."""

    name: str = "delayed_nesterov"
    payload_kind: str = "delta"

    def __init__(self, *, config: Any = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        self.velocity: dict[str, torch.Tensor] = {}

    def _ensure_velocity(self, key: str, ref: torch.Tensor) -> torch.Tensor:
        work_dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        buf = self.velocity.get(key)
        if buf is None or buf.shape != ref.shape or buf.dtype != work_dtype:
            buf = torch.zeros(ref.shape, dtype=work_dtype, device="cpu")
            self.velocity[key] = buf
        return buf

    def merge(
        self,
        master_state: TrainableState,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        rejected = self._validate_submission(submission, spec)
        if rejected is not None:
            return rejected

        assert isinstance(submission.payload, TrainableDelta)
        delta = submission.payload
        eff_master_ver = submission.base_version if master_version is None else int(master_version)
        tau = max(0, eff_master_ver - int(submission.base_version))
        s_w = staleness_weight(tau, self.staleness_decay, self.staleness_exponent, self.staleness_hinge)
        step_f = _step_factor(submission.local_steps, self.sync_every_steps, self.step_scale_deltas)
        eff_scale = self.outer_lr * s_w * step_f

        resolved: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        sq_norm_sum = 0.0
        touched_map: dict[str, torch.Tensor] = {}

        for key, m_p in master_state.params.items():
            touched, d_val = _resolve_delta_for_key(key, m_p, delta, spec)
            resolved[key] = (touched, d_val)
            if touched is not None:
                touched_map[key] = touched
            if d_val is not None and d_val.numel() > 0 and d_val.is_floating_point():
                sq_norm_sum += float(d_val.to(dtype=torch.float64).pow(2).sum().item())

        raw_norm = math.sqrt(max(0.0, sq_norm_sum))
        clip_scale = 1.0
        if self.max_delta_norm > 0.0 and raw_norm > self.max_delta_norm:
            clip_scale = self.max_delta_norm / raw_norm
        delta_norm = raw_norm * clip_scale

        g_scale = s_w * step_f * clip_scale
        mu = self.outer_momentum
        eta = self.outer_lr

        new_params: dict[str, torch.Tensor] = {}
        for key, m_p in master_state.params.items():
            m_cpu = m_p.detach().to(device="cpu").contiguous()
            touched, d_val = resolved[key]
            u_buf = self._ensure_velocity(key, m_cpu)
            if key in spec.prior_particle_keys:
                updated = m_cpu.clone()
                if touched is not None and touched.numel() > 0 and d_val is not None:
                    # Strictly mask BOTH outer velocity decay/update AND parameter update
                    # to participating particle rows; untouched rows stay bit-for-bit identical.
                    g_rows = g_scale * d_val.to(dtype=u_buf.dtype)
                    u_rows = mu * u_buf[touched] + g_rows
                    u_buf[touched] = u_rows
                    step_rows = eta * (mu * u_rows + g_rows)
                    updated[touched] = (m_cpu[touched].to(dtype=u_buf.dtype) + step_rows).to(dtype=m_cpu.dtype)
                new_params[key] = updated
            else:
                assert d_val is not None
                g = g_scale * d_val.to(dtype=u_buf.dtype)
                u_new = mu * u_buf + g
                self.velocity[key] = u_new
                step_val = eta * (mu * u_new + g)
                new_params[key] = (m_cpu.to(dtype=u_buf.dtype) + step_val).to(dtype=m_cpu.dtype).contiguous()

        blend_alpha = min(1.0, max(0.0, eff_scale))
        union_touched = _union_touched_indices(touched_map, spec)
        new_buffers = _merge_buffers(master_state.buffers, delta.buffers, blend_alpha)
        new_ema = _merge_ema_params(
            master_state.ema_params, delta.ema_params, blend_alpha, spec, self.ema_mode, touched_map
        )
        new_opts, new_pr = _merge_optimizers_and_prior_reg(
            master_state,
            delta.optimizers,
            delta.prior_regularizer,
            blend_alpha,
            spec,
            self.sync_optimizer_state,
            union_touched,
        )

        self.merges_applied += 1
        new_state = TrainableState(
            params=new_params,
            buffers=new_buffers,
            ema_params=new_ema,
            optimizers=new_opts,
            prior_regularizer=new_pr,
            prior_touched_rows=touched_map if touched_map else None,
            stats=copy.deepcopy(master_state.stats),
        )
        return MergeOutcome(
            accepted=True,
            reason="merged",
            merged_workers=(int(submission.worker_id),),
            merged_steps=int(submission.local_steps),
            staleness_values=(tau,),
            effective_scale=float(eff_scale),
            delta_norm=float(delta_norm),
            new_state=new_state,
        )

    def state_dict(self) -> dict[str, Any]:
        out = super().state_dict()
        out["velocity"] = {
            k: v.detach().to(device="cpu").contiguous().clone()
            for k, v in self.velocity.items()
        }
        return out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        raw_vel = state.get("velocity") or {}
        self.velocity = {
            str(k): v.detach().to(device="cpu").contiguous().clone()
            for k, v in raw_vel.items()
            if isinstance(v, torch.Tensor)
        }


# ==============================================================================
# Rule 3: WeightAverageMergeRule ("weight_average")
# ==============================================================================


class WeightAverageMergeRule(FederatedMergeRule):
    """FedAsync-style EMA weight averaging strictly masked to touched particle prior rows."""

    name: str = "weight_average"
    payload_kind: str = "weights"

    def merge(
        self,
        master_state: TrainableState,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        rejected = self._validate_submission(submission, spec)
        if rejected is not None:
            return rejected

        assert isinstance(submission.payload, TrainableState)
        worker_state = submission.payload
        eff_master_ver = submission.base_version if master_version is None else int(master_version)
        tau = max(0, eff_master_ver - int(submission.base_version))
        s_w = staleness_weight(tau, self.staleness_decay, self.staleness_exponent, self.staleness_hinge)
        step_f = _step_factor(submission.local_steps, self.sync_every_steps, self.step_scale_deltas)
        alpha = min(1.0, max(0.0, self.mix_alpha * s_w * step_f))

        touched_map: dict[str, torch.Tensor] = {}
        sq_norm_sum = 0.0
        for key, m_p in master_state.params.items():
            if key not in worker_state.params:
                raise ValueError(f"Worker TrainableState is missing trainable parameter {key!r}")
            m_cpu = m_p.detach().to(device="cpu")
            w_cpu = worker_state.params[key].detach().to(device="cpu")
            if m_cpu.shape != w_cpu.shape:
                raise ValueError(f"Shape mismatch for {key!r}: {tuple(m_cpu.shape)} vs {tuple(w_cpu.shape)}")
            if key in spec.prior_particle_keys:
                # CRITICAL: only rows explicitly marked touched by the worker may be averaged!
                raw_t = (
                    worker_state.prior_touched_rows.get(key)
                    if worker_state.prior_touched_rows is not None
                    else None
                )
                touched = (
                    _normalize_row_indices(raw_t, int(m_cpu.shape[0]))
                    if raw_t is not None
                    else torch.empty((0,), dtype=torch.int64)
                )
                touched_map[key] = touched
                if touched.numel() > 0 and m_cpu.is_floating_point():
                    diff = w_cpu[touched].to(dtype=torch.float64) - m_cpu[touched].to(dtype=torch.float64)
                    sq_norm_sum += float(diff.pow(2).sum().item())
            elif m_cpu.is_floating_point():
                diff = w_cpu.to(dtype=torch.float64) - m_cpu.to(dtype=torch.float64)
                sq_norm_sum += float(diff.pow(2).sum().item())

        raw_norm = math.sqrt(max(0.0, sq_norm_sum))
        clip_scale = 1.0
        if self.max_delta_norm > 0.0 and raw_norm > self.max_delta_norm:
            clip_scale = self.max_delta_norm / raw_norm
        delta_norm = raw_norm * clip_scale
        eff_alpha = alpha * clip_scale

        new_params: dict[str, torch.Tensor] = {}
        for key, m_p in master_state.params.items():
            m_cpu = m_p.detach().to(device="cpu").contiguous()
            w_cpu = worker_state.params[key].detach().to(device="cpu").contiguous()
            work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
            if key in spec.prior_particle_keys:
                updated = m_cpu.clone()
                touched = touched_map[key]
                if touched.numel() > 0:
                    blended = (
                        (1.0 - eff_alpha) * m_cpu[touched].to(dtype=work_dtype)
                        + eff_alpha * w_cpu[touched].to(dtype=work_dtype)
                    )
                    updated[touched] = blended.to(dtype=m_cpu.dtype)
                new_params[key] = updated
            else:
                blended = (1.0 - eff_alpha) * m_cpu.to(dtype=work_dtype) + eff_alpha * w_cpu.to(dtype=work_dtype)
                new_params[key] = blended.to(dtype=m_cpu.dtype).contiguous()

        union_touched = _union_touched_indices(touched_map, spec)
        new_buffers = _merge_buffers(master_state.buffers, worker_state.buffers, alpha)
        new_ema = _merge_ema_params(
            master_state.ema_params, worker_state.ema_params, alpha, spec, self.ema_mode, touched_map
        )
        new_opts, new_pr = _merge_optimizers_and_prior_reg(
            master_state,
            worker_state.optimizers,
            worker_state.prior_regularizer,
            alpha,
            spec,
            self.sync_optimizer_state,
            union_touched,
        )

        self.merges_applied += 1
        new_state = TrainableState(
            params=new_params,
            buffers=new_buffers,
            ema_params=new_ema,
            optimizers=new_opts,
            prior_regularizer=new_pr,
            prior_touched_rows=touched_map if touched_map else None,
            stats=copy.deepcopy(master_state.stats),
        )
        return MergeOutcome(
            accepted=True,
            reason="merged",
            merged_workers=(int(submission.worker_id),),
            merged_steps=int(submission.local_steps),
            staleness_values=(tau,),
            effective_scale=float(alpha),
            delta_norm=float(delta_norm),
            new_state=new_state,
        )


# ==============================================================================
# Rule 4: QuorumDiLoCoMergeRule ("quorum_diloco")
# ==============================================================================


class QuorumDiLoCoMergeRule(FederatedMergeRule):
    """Quorum-batched DiLoCo outer Nesterov/SGD over weighted worker deltas.

    Buffers valid submissions until ``quorum`` arrivals (or explicit ``flush()``),
    computes the step- & staleness-weighted batch mean delta (with per-row
    participating-worker normalization for learned particle tables so non-participating
    workers never dilute touched rows), and applies outer Nesterov (or SGD when
    ``outer_momentum == 0``) strictly masked to the union of touched rows.
    """

    name: str = "quorum_diloco"
    payload_kind: str = "delta"

    def __init__(self, *, config: Any = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        self.velocity: dict[str, torch.Tensor] = {}
        self._pending: list[WorkerSubmission] = []

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def oldest_pending_at(self) -> float | None:
        if not self._pending:
            return None
        return float(self._pending[0].received_at)

    def _ensure_velocity(self, key: str, ref: torch.Tensor) -> torch.Tensor:
        work_dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        buf = self.velocity.get(key)
        if buf is None or buf.shape != ref.shape or buf.dtype != work_dtype:
            buf = torch.zeros(ref.shape, dtype=work_dtype, device="cpu")
            self.velocity[key] = buf
        return buf

    def merge(
        self,
        master_state: TrainableState,
        submission: WorkerSubmission,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        rejected = self._validate_submission(submission, spec)
        if rejected is not None:
            return rejected

        self._pending.append(submission)
        if len(self._pending) < self.quorum:
            return MergeOutcome(
                accepted=True,
                reason=f"queued ({len(self._pending)}/{self.quorum})",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=0.0,
                new_state=None,
            )
        return self._apply_batch(master_state, spec, master_version)

    def flush(
        self,
        master_state: TrainableState,
        spec: FederatedStateSpec,
        master_version: int | None = None,
    ) -> MergeOutcome:
        """Apply all currently queued submissions (e.g., on quorum grace timeout or shutdown)."""
        if not self._pending:
            return MergeOutcome(
                accepted=False,
                reason="empty_quorum",
                merged_workers=(),
                merged_steps=0,
                staleness_values=(),
                effective_scale=0.0,
                delta_norm=0.0,
                new_state=None,
            )
        return self._apply_batch(master_state, spec, master_version)

    def _apply_batch(
        self,
        master_state: TrainableState,
        spec: FederatedStateSpec,
        master_version: int | None,
    ) -> MergeOutcome:
        batch = list(self._pending)
        eff_master_ver = (
            max(int(s.base_version) for s in batch)
            if master_version is None
            else int(master_version)
        )

        taus: list[int] = []
        s_weights: list[float] = []
        step_weights: list[float] = []
        raw_weights: list[float] = []
        for sub in batch:
            tau = max(0, eff_master_ver - int(sub.base_version))
            s_w = staleness_weight(tau, self.staleness_decay, self.staleness_exponent, self.staleness_hinge)
            step_w = float(max(1, int(sub.local_steps))) if self.step_scale_deltas else 1.0
            taus.append(tau)
            s_weights.append(s_w)
            step_weights.append(step_w)
            raw_weights.append(step_w * s_w)

        total_w = sum(raw_weights)
        if total_w <= 0.0:
            norm_weights = [1.0 / len(batch)] * len(batch)
        else:
            norm_weights = [w / total_w for w in raw_weights]

        total_step_w = sum(step_weights)
        batch_staleness = (
            sum(sw * stw for sw, stw in zip(s_weights, step_weights)) / total_step_w
            if total_step_w > 0.0
            else 1.0
        )
        eff_scale = self.outer_lr * batch_staleness

        # Aggregate deltas across quorum batch.
        mean_dense: dict[str, torch.Tensor] = {}
        mean_sparse: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        union_touched_map: dict[str, torch.Tensor] = {}
        per_worker_union_touched: list[torch.Tensor | None] = []
        per_worker_touched_maps: list[dict[str, torch.Tensor]] = [{} for _ in batch]

        sq_norm_sum = 0.0
        for key, m_p in master_state.params.items():
            m_cpu = m_p.detach().to(device="cpu")
            work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
            if key in spec.prior_particle_keys:
                n_rows = int(m_cpu.shape[0])
                val_acc = torch.zeros(m_cpu.shape, dtype=work_dtype)
                w_acc = torch.zeros((n_rows,), dtype=work_dtype)
                for idx_in_batch, (sub, w_norm) in enumerate(zip(batch, norm_weights)):
                    assert isinstance(sub.payload, TrainableDelta)
                    touched, d_rows = _resolve_delta_for_key(key, m_cpu, sub.payload, spec)
                    assert touched is not None
                    per_worker_touched_maps[idx_in_batch][key] = touched
                    if touched.numel() > 0 and d_rows is not None:
                        val_acc[touched] += float(w_norm) * d_rows.to(dtype=work_dtype)
                        w_acc[touched] += float(w_norm)
                union_idx = torch.nonzero(w_acc > 0, as_tuple=False).reshape(-1).to(dtype=torch.int64)
                union_touched_map[key] = union_idx
                if union_idx.numel() > 0:
                    denom = w_acc[union_idx].reshape((-1,) + (1,) * (m_cpu.ndim - 1))
                    mean_rows = val_acc[union_idx] / denom
                    sq_norm_sum += float(mean_rows.to(dtype=torch.float64).pow(2).sum().item())
                else:
                    mean_rows = torch.empty((0, *m_cpu.shape[1:]), dtype=work_dtype)
                mean_sparse[key] = (union_idx, mean_rows)
            else:
                acc = torch.zeros(m_cpu.shape, dtype=work_dtype)
                for sub, w_norm in zip(batch, norm_weights):
                    assert isinstance(sub.payload, TrainableDelta)
                    _, d_val = _resolve_delta_for_key(key, m_cpu, sub.payload, spec)
                    assert d_val is not None
                    acc.add_(d_val.to(dtype=work_dtype), alpha=float(w_norm))
                mean_dense[key] = acc
                sq_norm_sum += float(acc.to(dtype=torch.float64).pow(2).sum().item())

        for tmap in per_worker_touched_maps:
            per_worker_union_touched.append(_union_touched_indices(tmap, spec))
        union_touched = _union_touched_indices(union_touched_map, spec)

        raw_norm = math.sqrt(max(0.0, sq_norm_sum))
        clip_scale = 1.0
        if self.max_delta_norm > 0.0 and raw_norm > self.max_delta_norm:
            clip_scale = self.max_delta_norm / raw_norm
        delta_norm = raw_norm * clip_scale

        g_scale = batch_staleness * clip_scale
        mu = self.outer_momentum
        eta = self.outer_lr

        new_params: dict[str, torch.Tensor] = {}
        for key, m_p in master_state.params.items():
            m_cpu = m_p.detach().to(device="cpu").contiguous()
            if key in spec.prior_particle_keys:
                updated = m_cpu.clone()
                union_idx, mean_rows = mean_sparse[key]
                u_buf = self._ensure_velocity(key, m_cpu)
                if union_idx.numel() > 0:
                    g_rows = g_scale * mean_rows.to(dtype=u_buf.dtype)
                    if mu > 0.0:
                        u_rows = mu * u_buf[union_idx] + g_rows
                        u_buf[union_idx] = u_rows
                        step_rows = eta * (mu * u_rows + g_rows)
                    else:
                        step_rows = eta * g_rows
                    updated[union_idx] = (m_cpu[union_idx].to(dtype=u_buf.dtype) + step_rows).to(dtype=m_cpu.dtype)
                new_params[key] = updated
            else:
                u_buf = self._ensure_velocity(key, m_cpu)
                g = g_scale * mean_dense[key].to(dtype=u_buf.dtype)
                if mu > 0.0:
                    u_new = mu * u_buf + g
                    self.velocity[key] = u_new
                    step_val = eta * (mu * u_new + g)
                else:
                    step_val = eta * g
                new_params[key] = (m_cpu.to(dtype=u_buf.dtype) + step_val).to(dtype=m_cpu.dtype).contiguous()

        blend_alpha = min(1.0, max(0.0, eff_scale))

        # Weighted mean buffers across quorum batch, then blend into Master.
        batch_buffers: dict[str, torch.Tensor] = {}
        for k, m_buf in master_state.buffers.items():
            m_cpu = m_buf.detach().to(device="cpu")
            if not m_cpu.is_floating_point():
                continue
            work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
            b_acc = torch.zeros(m_cpu.shape, dtype=work_dtype)
            b_w = 0.0
            for sub, w_norm in zip(batch, norm_weights):
                assert isinstance(sub.payload, TrainableDelta)
                if k in sub.payload.buffers:
                    wb = sub.payload.buffers[k].detach().to(device="cpu")
                    if wb.shape == m_cpu.shape and wb.dtype == m_cpu.dtype:
                        b_acc.add_(wb.to(dtype=work_dtype), alpha=float(w_norm))
                        b_w += float(w_norm)
            if b_w > 0.0:
                batch_buffers[k] = (b_acc / b_w).to(dtype=m_cpu.dtype)
        new_buffers = _merge_buffers(master_state.buffers, batch_buffers, blend_alpha)

        # Weighted mean EMA params across quorum batch (if ema_mode == "merge").
        batch_ema: dict[str, torch.Tensor] | None = None
        if self.ema_mode == "merge" and master_state.ema_params is not None:
            ema_candidates = [
                (sub.payload.ema_params, w_norm, tmap)
                for sub, w_norm, tmap in zip(batch, norm_weights, per_worker_touched_maps)
                if isinstance(sub.payload, TrainableDelta) and sub.payload.ema_params is not None
            ]
            if ema_candidates:
                batch_ema = {}
                for k, m_t in master_state.ema_params.items():
                    m_cpu = m_t.detach().to(device="cpu")
                    work_dtype = torch.float64 if m_cpu.dtype == torch.float64 else torch.float32
                    if k in spec.prior_particle_keys:
                        n_rows = int(m_cpu.shape[0])
                        v_acc = torch.zeros(m_cpu.shape, dtype=work_dtype)
                        w_acc = torch.zeros((n_rows,), dtype=work_dtype)
                        for ema_d, w_norm, tmap in ema_candidates:
                            if k in ema_d and k in tmap and tmap[k].numel() > 0:
                                tidx = tmap[k]
                                v_acc[tidx] += float(w_norm) * ema_d[k].detach().to(device="cpu")[tidx].to(dtype=work_dtype)
                                w_acc[tidx] += float(w_norm)
                        out_t = m_cpu.clone()
                        part = torch.nonzero(w_acc > 0, as_tuple=False).reshape(-1)
                        if part.numel() > 0:
                            denom = w_acc[part].reshape((-1,) + (1,) * (m_cpu.ndim - 1))
                            out_t[part] = (v_acc[part] / denom).to(dtype=m_cpu.dtype)
                        batch_ema[k] = out_t
                    else:
                        acc = torch.zeros(m_cpu.shape, dtype=work_dtype)
                        w_tot = 0.0
                        for ema_d, w_norm, _ in ema_candidates:
                            if k in ema_d:
                                acc.add_(ema_d[k].detach().to(device="cpu").to(dtype=work_dtype), alpha=float(w_norm))
                                w_tot += float(w_norm)
                        batch_ema[k] = (acc / w_tot).to(dtype=m_cpu.dtype) if w_tot > 0.0 else m_cpu.clone()
        new_ema = _merge_ema_params(
            master_state.ema_params, batch_ema, blend_alpha, spec, self.ema_mode, union_touched_map
        )

        # Merge optimizers and prior_regularizer across quorum batch with per-row participation.
        if self.sync_optimizer_state == "merge":
            combined_opts: list[dict[str, Any]] | None = None
            if master_state.optimizers is not None:
                opt_batches = [
                    sub.payload.optimizers
                    for sub in batch
                    if isinstance(sub.payload, TrainableDelta)
                    and sub.payload.optimizers is not None
                    and len(sub.payload.optimizers) == len(master_state.optimizers)
                ]
                if opt_batches:
                    combined_opts = []
                    for opt_idx, m_opt in enumerate(master_state.optimizers):
                        prior_pids = spec.optimizer_prior_param_ids.get(opt_idx)
                        is_non_prior_opt = bool(spec.optimizer_prior_param_ids) and not prior_pids
                        if spec.prior_num_particles is None or is_non_prior_opt:
                            opt_batch_touched: list[torch.Tensor | None] = [None] * len(batch)
                            opt_union_touched = None
                            opt_num_particles = None
                            opt_prior_pids = None
                        else:
                            opt_batch_touched = per_worker_union_touched
                            opt_union_touched = union_touched
                            opt_num_particles = spec.prior_num_particles
                            opt_prior_pids = prior_pids if spec.optimizer_prior_param_ids else None
                        worker_opt_i = [
                            sub.payload.optimizers[opt_idx]
                            if (
                                isinstance(sub.payload, TrainableDelta)
                                and sub.payload.optimizers is not None
                                and len(sub.payload.optimizers) == len(master_state.optimizers)
                            )
                            else None
                            for sub in batch
                        ]
                        batch_mean_opt = _combine_worker_nested_batch(
                            m_opt,
                            worker_opt_i,
                            norm_weights,
                            opt_batch_touched,
                            prior_num_particles=opt_num_particles,
                            prior_state_param_ids=opt_prior_pids,
                        )
                        combined_opts.append(
                            merge_nested_state(
                                m_opt,
                                batch_mean_opt,
                                blend_alpha,
                                prior_touched_idx=opt_union_touched,
                                prior_num_particles=opt_num_particles,
                                prior_state_param_ids=opt_prior_pids,
                            )
                        )
                else:
                    combined_opts = _to_cpu_clone(master_state.optimizers)

            combined_pr: dict[str, Any] | None = None
            if master_state.prior_regularizer is not None:
                worker_prs = [
                    sub.payload.prior_regularizer if isinstance(sub.payload, TrainableDelta) else None
                    for sub in batch
                ]
                batch_mean_pr = _combine_worker_nested_batch(
                    master_state.prior_regularizer,
                    worker_prs,
                    norm_weights,
                    per_worker_union_touched,
                    prior_num_particles=spec.prior_num_particles,
                )
                combined_pr = merge_nested_state(
                    master_state.prior_regularizer,
                    batch_mean_pr,
                    blend_alpha,
                    prior_touched_idx=union_touched,
                    prior_num_particles=spec.prior_num_particles,
                )
            new_opts, new_pr = combined_opts, combined_pr
        else:
            new_opts = None if master_state.optimizers is None else _to_cpu_clone(master_state.optimizers)
            new_pr = None if master_state.prior_regularizer is None else _to_cpu_clone(master_state.prior_regularizer)

        self._pending.clear()
        self.merges_applied += 1
        new_state = TrainableState(
            params=new_params,
            buffers=new_buffers,
            ema_params=new_ema,
            optimizers=new_opts,
            prior_regularizer=new_pr,
            prior_touched_rows=union_touched_map if union_touched_map else None,
            stats=copy.deepcopy(master_state.stats),
        )
        return MergeOutcome(
            accepted=True,
            reason="merged",
            merged_workers=tuple(int(s.worker_id) for s in batch),
            merged_steps=sum(int(s.local_steps) for s in batch),
            staleness_values=tuple(taus),
            effective_scale=float(eff_scale),
            delta_norm=float(delta_norm),
            new_state=new_state,
        )

    def state_dict(self) -> dict[str, Any]:
        out = super().state_dict()
        out["velocity"] = {
            k: v.detach().to(device="cpu").contiguous().clone()
            for k, v in self.velocity.items()
        }
        return out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        raw_vel = state.get("velocity") or {}
        self.velocity = {
            str(k): v.detach().to(device="cpu").contiguous().clone()
            for k, v in raw_vel.items()
            if isinstance(v, torch.Tensor)
        }
        self._pending.clear()


# ==============================================================================
# Pluggable Registry
# ==============================================================================

_REGISTRY: dict[str, type[FederatedMergeRule]] = {
    "delta_sgd": DeltaSGDMergeRule,
    "delayed_nesterov": DelayedNesterovMergeRule,
    "weight_average": WeightAverageMergeRule,
    "quorum_diloco": QuorumDiLoCoMergeRule,
}


def register_federated_merge_rule(name: str, cls: type[FederatedMergeRule]) -> None:
    """Register a custom federated merge rule class in the public registry."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Federated merge rule name must be a non-empty string")
    if not isinstance(cls, type):
        raise ValueError("Federated merge rule must be a class")
    _REGISTRY[name] = cls
    # Lazily register with config validator if config.py is present (never imported at module import time).
    try:
        from . import config as _fed_config
        register_name = getattr(_fed_config, "register_federated_merge_rule_name", None)
        if callable(register_name):
            register_name(name)
    except Exception:
        pass


def get_federated_merge_rule(name: str) -> type[FederatedMergeRule]:
    """Retrieve a federated merge rule class by registered name."""
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown federated merge rule: {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]


def create_federated_merge_rule(name: str | Any, **kwargs: Any) -> FederatedMergeRule:
    """Instantiate a federated merge rule by name or duck-typed config object."""
    config = kwargs.pop("config", None)
    if not isinstance(name, str):
        if isinstance(name, Mapping) and "merge_rule" in name:
            if config is None:
                config = name
            name = str(name["merge_rule"])
        elif hasattr(name, "merge_rule"):
            if config is None:
                config = name
            name = str(getattr(name, "merge_rule"))
        else:
            raise ValueError(
                f"Expected merge rule name (str) or config object with 'merge_rule', got {type(name).__name__}"
            )
    rule_cls = get_federated_merge_rule(name)
    return rule_cls(config=config, **kwargs)


__all__ = [
    "DelayedNesterovMergeRule",
    "DeltaSGDMergeRule",
    "EMA_MODES",
    "FederatedMergeRule",
    "MergeOutcome",
    "OPT_SYNC_MODES",
    "QuorumDiLoCoMergeRule",
    "STALENESS_MODES",
    "WeightAverageMergeRule",
    "WorkerSubmission",
    "create_federated_merge_rule",
    "get_federated_merge_rule",
    "register_federated_merge_rule",
    "staleness_weight",
    "validate_payload_finite",
]
