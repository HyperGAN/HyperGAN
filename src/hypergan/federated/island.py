"""Hierarchical island backends for asynchronous federated training.

Provides:
- ``IslandBackend`` protocol
- ``SingleDeviceIsland`` wrapping ``SingleProcessExecution`` or ``ReferenceTrainer``
- ``ReplicatedIsland`` wrapping ``ReplicatedExecution`` or ``ReplicatedTrainer``
  (supporting multi-GPU NCCL and multi-node megacluster islands)
- Zero-pickle binary file payload helpers (``write_payload_file`` / ``read_payload_file``)
- Deterministic per-island RNG & stateful data-sampler seeding (``seed_trainer_streams``)
- Intra-island fast NCCL/Gloo broadcast apply helper (``apply_replicated_broadcast_state``)
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import struct
from typing import Any, Mapping, Protocol, runtime_checkable
import uuid

import numpy as np
import torch
from torch import nn

from ..config import _step_independent, numerical_values
from ..run_controller import CompletedUpdate
from ..training import NOISE_SEED_OFFSET
from .state import (
    FederatedStateSpec,
    PinnedHostBufferPool,
    TrainableState,
    _move_tensors_to_device,
    _skip_cpu_capture_guard_if_needed,
    _tensor_nbytes,
    _to_cpu_clone,
    apply_reverse_merge_state as _apply_reverse_merge_state,
    apply_trainable_state as _apply_trainable_state,
    compute_frozen_digest,
    extract_trainable_state as _extract_trainable_state,
)
from .transport import (
    MAGIC,
    PROTOCOL_VERSION,
    TransportError,
    pack_payload,
    unpack_payload,
)

_FILE_PREFIX_STRUCT = struct.Struct(">4sHI")
_FILE_BLOB_LEN_STRUCT = struct.Struct(">Q")
_FILE_DIGEST_SIZE = 32
_ISLAND_SEED_PRIME = 104729
_RANK_SEED_PRIME = 1000003
_STREAM_EPOCH_PRIME = 7919

_DATA_LOCAL_ARG_KEYS: tuple[str, ...] = (
    "root",
    "path",
    "data_dir",
    "cache_dir",
    "manifest_cache",
    "workers",
    "num_workers",
    "prefetch",
    "prefetch_batches",
)


# ==============================================================================
# Federated Identity & State Spec Serialization
# ==============================================================================


def federated_config_digest(config: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 of numerical recipe config, normalized across device strings.

    Stripping ``training.device`` and ``prior.args.device`` lets heterogeneous
    islands (e.g. ``cuda:0`` Master + ``cuda:1`` Worker, or 4-GPU ``cuda`` Master
    + 1-GPU ``cuda:0`` Worker) federate while still rejecting any architecture,
    prior, optimizer, objective, seed, batch-size, or schedule mismatch.
    """
    values = copy.deepcopy(numerical_values(config))
    training = values.get("training")
    if isinstance(training, dict):
        training.pop("device", None)
    prior = values.get("prior")
    if isinstance(prior, dict) and isinstance(prior.get("args"), dict):
        prior["args"].pop("device", None)
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def federated_model_contract_digest(config: Mapping[str, Any]) -> str:
    """Tier-1 deterministic SHA-256 of model & formulation invariants for heterogeneous swarms.

    Strips host- and hardware-variable placement/tuning fields (``data``,
    ``sampling``, ``training.device``, ``training.data_rng_device``,
    ``training.backend``, ``training.batch_size``, ``training.precision``,
    ``prior.args.device``, ``prior.initialization_device``,
    ``prior.initialization_seed``, ``recipe.batch_size``,
    ``recipe.training_precision``, plus ``training.steps`` / ``recipe.total_steps``
    whenever ``_step_independent(config["training"])`` is True) while strictly
    pinning architecture, prior formulation, optimizer hyperparameters, loss
    objectives, and step-dependent schedules.
    """
    values = copy.deepcopy(numerical_values(config))
    values.pop("data", None)
    values.pop("sampling", None)

    raw_training = config.get("training") if isinstance(config, Mapping) else None
    step_indep = (
        isinstance(raw_training, Mapping)
        and "lr_floor" in raw_training
        and bool(_step_independent(raw_training))
    )

    training = values.get("training")
    if isinstance(training, dict):
        for key in ("device", "data_rng_device", "backend", "batch_size", "precision"):
            training.pop(key, None)
        if step_indep:
            training.pop("steps", None)

    prior = values.get("prior")
    if isinstance(prior, dict):
        prior.pop("initialization_device", None)
        prior.pop("initialization_seed", None)
        if isinstance(prior.get("args"), dict):
            prior["args"].pop("device", None)

    recipe = values.get("recipe")
    if isinstance(recipe, dict):
        recipe.pop("batch_size", None)
        recipe.pop("training_precision", None)
        if step_indep:
            recipe.pop("total_steps", None)

    encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def federated_data_contract_digest(trainer: Any) -> str:
    """Tier-2 deterministic SHA-256 of dataset content & preprocessing (relocation-safe).

    Hashes ``hypergan.checkpoints.data_contract(trainer.data, trainer.config["data"])["identity"]``,
    stripping host-local placement/loader paths (``root``, ``cache_dir``, ``workers``, etc.)
    when falling back to raw config specifications while strictly pinning dataset file
    SHA-256 digests, split, resolution, flips, and normalization.
    """
    from ..checkpoints import data_contract

    contract = data_contract(getattr(trainer, "data", None), trainer.config["data"])
    identity = copy.deepcopy(contract["identity"])
    if isinstance(identity, dict):
        spec = identity.get("specification")
        if isinstance(spec, dict) and isinstance(spec.get("args"), dict):
            for local_key in _DATA_LOCAL_ARG_KEYS:
                spec["args"].pop(local_key, None)
        if isinstance(identity.get("args"), dict):
            for local_key in _DATA_LOCAL_ARG_KEYS:
                identity["args"].pop(local_key, None)
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def serialize_state_spec(spec: FederatedStateSpec) -> dict[str, Any]:
    """Convert a ``FederatedStateSpec`` into a strictly JSON-serializable dict."""
    return {
        "trainable_param_keys": [[r, k] for r, k in spec.trainable_param_keys],
        "frozen_param_keys": [[r, k] for r, k in spec.frozen_param_keys],
        "frozen_buffer_keys": [[r, k] for r, k in spec.frozen_buffer_keys],
        "mutable_buffer_keys": [[r, k] for r, k in spec.mutable_buffer_keys],
        "prior_particle_keys": sorted(spec.prior_particle_keys),
        "prior_num_particles": spec.prior_num_particles,
        "critic_trainable_keys": {k: sorted(v) for k, v in spec.critic_trainable_keys.items()},
        "optimizer_critic_names": list(spec.optimizer_critic_names),
        "optimizer_prior_param_ids": {str(k): sorted(v) for k, v in spec.optimizer_prior_param_ids.items()},
        "param_shapes": {k: list(v) for k, v in spec.param_shapes.items()},
        "param_dtypes": {k: str(v).removeprefix("torch.") for k, v in spec.param_dtypes.items()},
        "norm_param_keys": sorted(spec.norm_param_keys),
    }


def deserialize_state_spec(data: Mapping[str, Any]) -> FederatedStateSpec:
    """Reconstruct a ``FederatedStateSpec`` from JSON metadata produced by ``serialize_state_spec``."""
    param_dtypes: dict[str, torch.dtype] = {}
    for key, dt_name in (data.get("param_dtypes") or {}).items():
        dtype = getattr(torch, str(dt_name), None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unsupported torch dtype in FederatedStateSpec: {dt_name!r}")
        param_dtypes[str(key)] = dtype

    return FederatedStateSpec(
        trainable_param_keys=tuple((str(r), str(k)) for r, k in data["trainable_param_keys"]),
        frozen_param_keys=tuple((str(r), str(k)) for r, k in data["frozen_param_keys"]),
        frozen_buffer_keys=tuple((str(r), str(k)) for r, k in data["frozen_buffer_keys"]),
        mutable_buffer_keys=tuple((str(r), str(k)) for r, k in data["mutable_buffer_keys"]),
        prior_particle_keys={str(k) for k in data.get("prior_particle_keys") or ()},
        prior_num_particles=(
            None if data.get("prior_num_particles") is None else int(data["prior_num_particles"])
        ),
        critic_trainable_keys={
            str(k): {str(item) for item in vals}
            for k, vals in (data.get("critic_trainable_keys") or {}).items()
        },
        optimizer_critic_names=tuple(
            None if item is None else str(item) for item in (data.get("optimizer_critic_names") or ())
        ),
        optimizer_prior_param_ids={
            int(k): {int(pid) for pid in vals}
            for k, vals in (data.get("optimizer_prior_param_ids") or {}).items()
        },
        param_shapes={
            str(k): tuple(int(dim) for dim in shape)
            for k, shape in (data.get("param_shapes") or {}).items()
        },
        param_dtypes=param_dtypes,
        norm_param_keys={str(k) for k in data.get("norm_param_keys") or ()},
    )


def compute_state_accounting(trainer: Any, spec: FederatedStateSpec) -> dict[str, int]:
    """Count trainable/frozen parameters and byte footprints without copying tensors to CPU."""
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

    trainable_param_count = 0
    trainable_bytes = 0
    for root, key in spec.trainable_param_keys:
        t = root_params[root][key]
        trainable_param_count += int(t.numel())
        trainable_bytes += _tensor_nbytes(t)
    for root, key in spec.mutable_buffer_keys:
        t = root_buffers[root][key]
        trainable_bytes += _tensor_nbytes(t)

    frozen_param_count = 0
    excluded_frozen_bytes = 0
    for root, key in spec.frozen_param_keys:
        t = root_params[root][key]
        frozen_param_count += int(t.numel())
        excluded_frozen_bytes += _tensor_nbytes(t)
    for root, key in spec.frozen_buffer_keys:
        t = root_buffers[root][key]
        excluded_frozen_bytes += _tensor_nbytes(t)

    raw_opts = list(getattr(trainer, "optimizers", ()) or ())
    for opt_idx, opt in enumerate(raw_opts):
        ema_critic = getattr(opt, "ema_critic", None)
        if not isinstance(ema_critic, nn.Module):
            continue
        critic_name = (
            spec.optimizer_critic_names[opt_idx]
            if opt_idx < len(spec.optimizer_critic_names)
            else None
        )
        allowed = spec.critic_trainable_keys.get(critic_name) if critic_name is not None else None
        if allowed is None:
            continue
        for ema_k, ema_v in ema_critic.state_dict().items():
            if ema_k not in allowed and isinstance(ema_v, torch.Tensor):
                excluded_frozen_bytes += _tensor_nbytes(ema_v)

    return {
        "trainable_param_count": trainable_param_count,
        "frozen_param_count": frozen_param_count,
        "trainable_bytes": trainable_bytes,
        "excluded_frozen_bytes": excluded_frozen_bytes,
    }


def _detect_device_capabilities(trainer: Any) -> tuple[str, int, int]:
    """Return ``(gpu_name, gpu_count, island_world_size)`` for ``trainer``."""
    raw_ws = getattr(trainer, "world_size", 1)
    world_size = max(1, int(raw_ws)) if isinstance(raw_ws, int) and not isinstance(raw_ws, bool) else 1

    raw_dev = getattr(trainer, "device", None)
    if raw_dev is None:
        cfg = getattr(trainer, "config", None)
        if isinstance(cfg, Mapping):
            raw_dev = (cfg.get("training") or {}).get("device", "cpu")
        else:
            raw_dev = "cpu"
    dev = torch.device(raw_dev)
    dev_type = dev.type

    if dev_type in ("cuda", "rocm", "hip"):
        gpu_name = "CUDA"
        if torch.cuda.is_available():
            try:
                idx = dev.index if dev.index is not None else torch.cuda.current_device()
                raw_name = str(torch.cuda.get_device_name(idx))
                cleaned = " ".join(raw_name.replace("\x00", "").split()).strip()
                if cleaned:
                    gpu_name = cleaned
            except Exception:
                pass
        return gpu_name, world_size, world_size
    if dev_type == "mps":
        return "Apple MPS", world_size, world_size
    if dev_type == "xpu":
        return "Intel XPU", world_size, world_size
    return "CPU", 0, world_size


def trainer_federated_info(trainer: Any, spec: FederatedStateSpec) -> dict[str, Any]:
    """Compute the full federated handshake + accounting metadata for ``trainer``."""
    accounting = compute_state_accounting(trainer, spec)
    gpu_name, gpu_count, island_world_size = _detect_device_capabilities(trainer)
    training_cfg = (
        trainer.config.get("training", {})
        if isinstance(getattr(trainer, "config", None), Mapping)
        else {}
    )
    return {
        "config_sha256": federated_config_digest(trainer.config),
        "model_contract_sha256": federated_model_contract_digest(trainer.config),
        "data_contract_sha256": federated_data_contract_digest(trainer),
        "frozen_sha256": compute_frozen_digest(trainer, spec),
        "gpu_name": gpu_name,
        "gpu_count": int(gpu_count),
        "island_world_size": int(island_world_size),
        "batch_size": int(training_cfg.get("batch_size", 0)),
        "precision": str(training_cfg.get("precision", "float32")),
        **accounting,
    }


# ==============================================================================
# Zero-Pickle Binary File Codec (Shared by ReplicatedIsland IPC)
# ==============================================================================


def write_payload_file(path: str | Path, obj: Any) -> int:
    """Atomically write a zero-pickle, SHA-256-authenticated binary payload file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    packed_meta, blob_view = pack_payload(obj)
    header_bytes = json.dumps(
        packed_meta,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    header_len = len(header_bytes)
    if header_len == 0 or header_len > 0xFFFFFFFF:
        raise TransportError(f"Payload file header length out of uint32 range: {header_len}")
    blob_len = len(blob_view)
    prefix = _FILE_PREFIX_STRUCT.pack(MAGIC, PROTOCOL_VERSION, header_len)
    blob_len_bytes = _FILE_BLOB_LEN_STRUCT.pack(blob_len)

    hasher = hashlib.sha256()
    hasher.update(prefix)
    hasher.update(header_bytes)
    hasher.update(blob_len_bytes)
    if blob_len:
        hasher.update(blob_view)
    digest = hasher.digest()

    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("wb") as stream:
            stream.write(prefix)
            stream.write(header_bytes)
            stream.write(blob_len_bytes)
            if blob_len:
                stream.write(blob_view)
            stream.write(digest)
            stream.flush()
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return _FILE_PREFIX_STRUCT.size + header_len + _FILE_BLOB_LEN_STRUCT.size + blob_len + _FILE_DIGEST_SIZE


def read_payload_file(path: str | Path) -> Any:
    """Read and SHA-256-verify a zero-pickle binary payload file written by ``write_payload_file``."""
    target = Path(path)
    if target.is_symlink():
        raise TransportError(f"Federated payload file must not be a symlink: {target}")
    raw = target.read_bytes()
    min_size = _FILE_PREFIX_STRUCT.size + _FILE_BLOB_LEN_STRUCT.size + _FILE_DIGEST_SIZE
    if len(raw) < min_size:
        raise TransportError(f"Truncated federated payload file: {target}")

    prefix = raw[: _FILE_PREFIX_STRUCT.size]
    magic, proto_ver, header_len = _FILE_PREFIX_STRUCT.unpack(prefix)
    if magic != MAGIC:
        raise TransportError(f"Invalid payload file magic: expected {MAGIC!r}, got {magic!r}")
    if proto_ver != PROTOCOL_VERSION:
        raise TransportError(f"Unsupported payload file protocol version: {proto_ver}")

    header_end = _FILE_PREFIX_STRUCT.size + header_len
    blob_len_end = header_end + _FILE_BLOB_LEN_STRUCT.size
    if blob_len_end + _FILE_DIGEST_SIZE > len(raw):
        raise TransportError(f"Corrupted payload file header length: {header_len}")

    header_bytes = raw[_FILE_PREFIX_STRUCT.size : header_end]
    (blob_len,) = _FILE_BLOB_LEN_STRUCT.unpack(raw[header_end:blob_len_end])
    blob_end = blob_len_end + blob_len
    if blob_end + _FILE_DIGEST_SIZE != len(raw):
        raise TransportError(f"Corrupted payload file blob length: {blob_len}")

    expected_digest = raw[blob_end:]
    actual_digest = hashlib.sha256(memoryview(raw)[:blob_end]).digest()
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise TransportError(f"Federated payload file SHA-256 mismatch: {target}")

    packed_meta = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(packed_meta, dict) or "payload" not in packed_meta or "tensors" not in packed_meta:
        raise TransportError("Invalid federated payload file metadata")
    return unpack_payload(packed_meta["payload"], packed_meta["tensors"], memoryview(raw)[blob_len_end:blob_end])


# ==============================================================================
# Per-Island Seeding & Replicated Broadcast Apply
# ==============================================================================


def reset_data_sampler(data: Any) -> None:
    """Reset stateful data sampler permutations so a re-seeded island draws fresh batches."""
    if data is None:
        return
    discard = getattr(data, "_discard_prefetch", None)
    if callable(discard):
        discard()
    if hasattr(data, "_permutation") and hasattr(data, "_cursor") and hasattr(data, "_epoch"):
        data._permutation = []
        data._cursor = 0
        data._epoch = 0
    elif hasattr(data, "_epoch_seed") and hasattr(data, "_cursor") and hasattr(data, "length"):
        data._epoch = 0
        data._cursor = int(data.length)
        data._epoch_seed = 0
        if hasattr(data, "_order_cache"):
            data._order_cache = None
    reset_hook = getattr(data, "reset_sampler", None)
    if callable(reset_hook):
        reset_hook()


def seed_trainer_streams(
    trainer: Any,
    worker_id: int,
    *,
    rank: int = 0,
    stream_epoch: int = 0,
) -> None:
    """Deterministically offset RNG streams and reset stateful data samplers for an island.

    - Shared intra-island data stream is offset by
      ``worker_id * 104729 + stream_epoch * 7919`` so all ranks within a
      replicated island agree on the global batch before rank-slicing while
      distinct federated islands and late-joining/re-registered workers
      (``stream_epoch > 0``) never replay step-0 data batches.
    - Prior, penalty, noise, and global RNG streams are offset by
      ``worker_id * 104729 + stream_epoch * 7919 + rank * 1000003``.
    """
    if type(worker_id) is not int or worker_id < 0:
        raise ValueError(f"worker_id must be a non-negative integer, got {worker_id!r}")
    if type(rank) is not int or rank < 0:
        raise ValueError(f"rank must be a non-negative integer, got {rank!r}")
    if type(stream_epoch) is not int or stream_epoch < 0:
        raise ValueError(f"stream_epoch must be a non-negative integer, got {stream_epoch!r}")

    settings = trainer.config["training"]
    base_seed = int(settings["seed"])
    data_offset = int(settings.get("data_seed_offset", 1))
    prior_offset = int(settings.get("prior_seed_offset", 2))
    island_offset = worker_id * _ISLAND_SEED_PRIME + stream_epoch * _STREAM_EPOCH_PRIME

    data_seed = (base_seed + island_offset + data_offset) % (2 ** 63)
    rank_seed = (base_seed + island_offset + rank * _RANK_SEED_PRIME) % (2 ** 63)

    torch.manual_seed(rank_seed)
    dev = getattr(trainer, "device", None)
    if dev is not None and torch.device(dev).type == "cuda" and torch.cuda.is_initialized():
        torch.cuda.manual_seed(rank_seed)
    random.seed(rank_seed)
    np.random.seed(rank_seed % (2 ** 32))

    streams = getattr(trainer, "streams", None)
    if isinstance(streams, dict):
        if "data" in streams:
            streams["data"].manual_seed(data_seed)
        if "prior" in streams:
            streams["prior"].manual_seed((rank_seed + prior_offset) % (2 ** 63))
        if "penalty" in streams:
            streams["penalty"].manual_seed((rank_seed + 3) % (2 ** 63))
        if "noise" in streams:
            streams["noise"].manual_seed((rank_seed + NOISE_SEED_OFFSET) % (2 ** 63))

    reset_data_sampler(getattr(trainer, "data", None))


def _broadcast_tensor_inplace(tensor: torch.Tensor, *, rank: int, src: int = 0) -> None:
    import torch.distributed as dist

    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        dist.broadcast(tensor, src=src)
    else:
        buf = tensor.contiguous()
        dist.broadcast(buf, src=src)
        if rank != src:
            tensor.copy_(buf)


def _apply_optimizers_and_regularizers_only(
    trainer: Any,
    optimizers: list[dict[str, Any]] | None,
    prior_regularizer: dict[str, Any] | None,
) -> None:
    """Apply broadcast optimizer and prior_regularizer payloads on non-zero island ranks."""
    target_device = torch.device(getattr(trainer, "device", "cpu"))
    if optimizers is not None:
        live_opts = list(getattr(trainer, "optimizers", ()) or ())
        if len(optimizers) != len(live_opts):
            raise ValueError(
                f"Optimizer count mismatch: payload has {len(optimizers)}, trainer has {len(live_opts)}"
            )
        for opt, saved_opt in zip(live_opts, optimizers):
            saved_copy = copy.deepcopy(saved_opt)
            for actual_grp, saved_grp in zip(opt.param_groups, saved_copy.get("param_groups", ())):
                for dev_flag in ("fused", "capturable"):
                    if dev_flag in actual_grp:
                        saved_grp[dev_flag] = actual_grp[dev_flag]
                    elif target_device.type == "cpu" and saved_grp.get(dev_flag):
                        saved_grp[dev_flag] = False

            reg = saved_copy.get("regularizer")
            if isinstance(reg, dict):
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

    if prior_regularizer is not None:
        recipe = getattr(trainer, "recipe", None)
        if recipe is not None and callable(getattr(recipe, "restore_prior_regularizer", None)):
            pr_payload = _move_tensors_to_device(copy.deepcopy(prior_regularizer), target_device)
            recipe.restore_prior_regularizer(getattr(trainer, "spread", None), pr_payload)


def apply_replicated_broadcast_state(
    trainer: Any,
    spec: FederatedStateSpec,
    loaded_state: TrainableState | None,
    *,
    snap_state: TrainableState | None = None,
    reverse_merge_alpha: float = 1.0,
    sync_step: int | None = None,
    sync_optimizer_mode: str = "merge",
    apply_ema: bool = False,
    ema_update_decay: float | None = None,
    engine_sync_role: str | None = "worker",
) -> None:
    """Apply ``loaded_state`` (optionally reverse-merged against ``snap_state``) on rank 0 and broadcast bit-identically across all island ranks."""
    import torch.distributed as dist

    rank = int(getattr(trainer, "rank", dist.get_rank()))
    if getattr(trainer, "device", None) is not None and torch.device(trainer.device).type == "cuda":
        torch.cuda.set_device(trainer.device)

    def _apply_rank0() -> None:
        if rank == 0:
            if loaded_state is None:
                raise ValueError("Rank 0 requires a loaded TrainableState for federated apply")
            if snap_state is not None:
                _apply_reverse_merge_state(
                    trainer,
                    spec,
                    loaded_state,
                    snap_state,
                    alpha=reverse_merge_alpha,
                    sync_step=sync_step,
                    sync_optimizer_mode=sync_optimizer_mode,
                    apply_ema=apply_ema,
                    engine_sync_role=engine_sync_role,
                )
            else:
                _apply_trainable_state(
                    trainer,
                    spec,
                    loaded_state,
                    sync_step=sync_step,
                    sync_optimizer_mode=sync_optimizer_mode,
                    apply_ema=apply_ema,
                    ema_update_decay=ema_update_decay,
                    engine_sync_role=engine_sync_role,
                )

    # Validate & apply on rank 0 inside a fenced phase BEFORE entering collectives so
    # any shape/key mismatch aborts cleanly on every rank without a broadcast hang.
    trainer._phase("federated apply rank0", _apply_rank0, force=True)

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
            param = root_params[root][key]
            _broadcast_tensor_inplace(param.data, rank=rank, src=0)
        for root, key in spec.mutable_buffer_keys:
            buf = root_buffers[root][key]
            _broadcast_tensor_inplace(buf, rank=rank, src=0)

        if apply_ema or ema_update_decay is not None:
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
                    if r == root and key in ema_named_params:
                        _broadcast_tensor_inplace(ema_named_params[key].data, rank=rank, src=0)
                for r, key in spec.mutable_buffer_keys:
                    if r == root and key in ema_named_buffers:
                        _broadcast_tensor_inplace(ema_named_buffers[key], rank=rank, src=0)

    if sync_optimizer_mode in ("merge", "moments_only", "master"):
        if rank == 0:
            assert loaded_state is not None
            packet: list[Any] = [
                {
                    "optimizers": loaded_state.optimizers,
                    "prior_regularizer": loaded_state.prior_regularizer,
                }
            ]
        else:
            packet = [None]
        dist.broadcast_object_list(packet, src=0)
        if rank != 0 and isinstance(packet[0], dict):
            _apply_optimizers_and_regularizers_only(
                trainer,
                packet[0].get("optimizers"),
                packet[0].get("prior_regularizer"),
            )

    if engine_sync_role is not None and callable(getattr(trainer, "apply_engine_sync_state", None)):
        engine_box: list[Any] = [
            loaded_state.engine_state if (rank == 0 and loaded_state is not None) else None
        ]
        dist.broadcast_object_list(engine_box, src=0)
        if rank != 0 and engine_box[0] is not None:
            trainer.apply_engine_sync_state(copy.deepcopy(engine_box[0]), role=str(engine_sync_role), weight=1.0)

    if rank != 0:
        thermal_coordinator = getattr(trainer, "thermal_coordinator", None)
        if thermal_coordinator is not None and callable(getattr(thermal_coordinator, "synchronize", None)):
            thermal_coordinator.synchronize()
        if sync_step is not None:
            trainer.step = int(sync_step)

    # Re-sync local-SGD / pseudo-gradient intra-island anchors so the next intra-island
    # synchronization measures local drift from the newly applied federated state.
    strategy = getattr(trainer, "aggregation_strategy", None)
    if strategy is not None:
        if hasattr(strategy, "anchor") and isinstance(strategy.anchor, dict) and callable(
            getattr(strategy, "_get_named_parameters", None)
        ):
            with torch.no_grad():
                for k, p in strategy._get_named_parameters().items():
                    strategy.anchor[k] = p.detach().clone()
        if hasattr(strategy, "synced_step"):
            strategy.synced_step = int(trainer.step)
        if hasattr(strategy, "step_count"):
            strategy.step_count = int(trainer.step)

    trainer._synchronize(force=True)
    trainer._assert_replicas("federated apply")


# ==============================================================================
# IslandBackend Protocol & Concrete Implementations
# ==============================================================================


@runtime_checkable
class IslandBackend(Protocol):
    """Common interface for single-device and multi-GPU/multi-node federated islands."""

    @property
    def state_spec(self) -> FederatedStateSpec: ...

    @property
    def step(self) -> int: ...

    def federated_info(self) -> dict[str, Any]: ...

    def extract_trainable_state(
        self,
        *,
        base_buffers: Mapping[str, torch.Tensor] | None = None,
        include_optimizer: bool = True,
        include_ema: bool = False,
    ) -> TrainableState: ...

    def apply_trainable_state(
        self,
        state: TrainableState,
        *,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "merge",
        apply_ema: bool = False,
        ema_update_decay: float | None = None,
    ) -> None: ...

    def apply_reverse_merge(
        self,
        master_state: TrainableState,
        snap_state: TrainableState,
        *,
        alpha: float = 1.0,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "local",
        apply_ema: bool = True,
    ) -> None: ...

    def seed_island(self, worker_id: int, *, stream_epoch: int = 0) -> None: ...

    def start(self) -> Any: ...

    def update(self) -> CompletedUpdate: ...

    def shutdown(self) -> None: ...


class SingleDeviceIsland:
    """Federated island backed by a single ``SingleProcessExecution`` or ``ReferenceTrainer``."""

    def __init__(self, backend: Any) -> None:
        from ..single_execution import SingleProcessExecution

        if isinstance(backend, SingleProcessExecution):
            self._execution: Any = backend
            self._direct_trainer: Any = None
        else:
            self._execution = None
            self._direct_trainer = backend
        self._state_spec: FederatedStateSpec | None = None
        self._info_cache: dict[str, Any] | None = None
        self._pinned_pool: PinnedHostBufferPool = PinnedHostBufferPool()

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "SingleDeviceIsland":
        from ..single_execution import SingleProcessExecution

        return cls(SingleProcessExecution(config))

    @property
    def execution(self) -> Any:
        return self._execution

    @property
    def trainer(self) -> Any:
        if self._direct_trainer is not None:
            return self._direct_trainer
        assert self._execution is not None
        if self._execution._trainer is None:
            self._execution._open()
        return self._execution._trainer

    @property
    def step(self) -> int:
        if self._direct_trainer is not None:
            return int(self._direct_trainer.step)
        assert self._execution is not None
        if self._execution._trainer is None:
            return 0
        return int(self._execution._trainer.step)

    @property
    def state_spec(self) -> FederatedStateSpec:
        if self._state_spec is None:
            self._state_spec = FederatedStateSpec.from_trainer(self.trainer)
        return self._state_spec

    def start(self) -> Any:
        if self._execution is not None:
            return self._execution.start()
        return None

    def update(self) -> CompletedUpdate:
        if self._execution is not None:
            return self._execution.update()
        metrics, _batch = self._direct_trainer.update()
        return CompletedUpdate(step=int(self._direct_trainer.step), metrics=metrics, estimated_flops=None)

    def shutdown(self) -> None:
        self._pinned_pool.clear()
        if self._execution is not None:
            self._execution.shutdown()
        elif self._direct_trainer is not None:
            close = getattr(getattr(self._direct_trainer, "data", None), "close", None)
            if callable(close):
                close()

    def federated_info(self) -> dict[str, Any]:
        if self._info_cache is None:
            self._info_cache = trainer_federated_info(self.trainer, self.state_spec)
        return dict(self._info_cache)

    def extract_trainable_state(
        self,
        *,
        base_buffers: Mapping[str, torch.Tensor] | None = None,
        include_optimizer: bool = True,
        include_ema: bool = False,
    ) -> TrainableState:
        return _extract_trainable_state(
            self.trainer,
            self.state_spec,
            base_buffers=base_buffers,
            include_optimizer=include_optimizer,
            include_ema=include_ema,
            pinned_pool=self._pinned_pool,
        )

    def apply_trainable_state(
        self,
        state: TrainableState,
        *,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "merge",
        apply_ema: bool = False,
        ema_update_decay: float | None = None,
        engine_sync_role: str | None = "worker",
    ) -> None:
        _apply_trainable_state(
            self.trainer,
            self.state_spec,
            state,
            sync_step=sync_step,
            sync_optimizer_mode=sync_optimizer_mode,
            apply_ema=apply_ema,
            ema_update_decay=ema_update_decay,
            engine_sync_role=engine_sync_role,
        )

    def apply_reverse_merge(
        self,
        master_state: TrainableState,
        snap_state: TrainableState,
        *,
        alpha: float = 1.0,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "local",
        apply_ema: bool = True,
        engine_sync_role: str | None = "worker",
    ) -> None:
        _apply_reverse_merge_state(
            self.trainer,
            self.state_spec,
            master_state,
            snap_state,
            alpha=alpha,
            sync_step=sync_step,
            sync_optimizer_mode=sync_optimizer_mode,
            apply_ema=apply_ema,
            engine_sync_role=engine_sync_role,
        )

    def extract_engine_sync_state(self) -> dict[str, Any] | None:
        hook = getattr(self.trainer, "extract_engine_sync_state", None)
        if not callable(hook):
            return None
        state = hook()
        if state is None:
            return None
        if not isinstance(state, dict):
            raise ValueError("trainer.extract_engine_sync_state() must return a dict or None")
        return _to_cpu_clone(state)

    def apply_engine_sync_state(
        self,
        state: dict[str, Any],
        *,
        role: str = "master",
        weight: float = 1.0,
    ) -> None:
        hook = getattr(self.trainer, "apply_engine_sync_state", None)
        if callable(hook):
            hook(copy.deepcopy(state), role=str(role), weight=float(weight))

    def seed_island(self, worker_id: int, *, stream_epoch: int = 0) -> None:
        seed_trainer_streams(self.trainer, worker_id, rank=0, stream_epoch=stream_epoch)


class ReplicatedIsland:
    """Federated island backed by a multi-GPU NCCL or multi-node Gloo/NCCL replicated group."""

    def __init__(self, backend: Any) -> None:
        from ..replicated_execution import ReplicatedExecution

        if isinstance(backend, ReplicatedExecution):
            self._execution: Any = backend
            self._direct_trainer: Any = None
        else:
            self._execution = None
            self._direct_trainer = backend
        self._state_spec: FederatedStateSpec | None = None
        self._info_cache: dict[str, Any] | None = None
        self._pinned_pool: PinnedHostBufferPool = PinnedHostBufferPool()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        profile: Any,
        *,
        service_policy: dict[str, Any] | None = None,
    ) -> "ReplicatedIsland":
        from ..replicated_execution import ReplicatedExecution

        return cls(ReplicatedExecution(config, profile, service_policy=service_policy))

    @property
    def execution(self) -> Any:
        return self._execution

    @property
    def trainer(self) -> Any:
        return self._direct_trainer

    @property
    def step(self) -> int:
        if self._direct_trainer is not None:
            return int(self._direct_trainer.step)
        assert self._execution is not None
        return int(self._execution.step)

    @property
    def state_spec(self) -> FederatedStateSpec:
        if self._state_spec is None:
            if self._direct_trainer is not None:
                self._state_spec = FederatedStateSpec.from_trainer(self._direct_trainer)
            else:
                self._fetch_parent_info()
        assert self._state_spec is not None
        return self._state_spec

    def _fetch_parent_info(self) -> dict[str, Any]:
        assert self._execution is not None
        info, spec_dict = self._execution.fed_info()
        self._info_cache = dict(info)
        if spec_dict is not None:
            self._state_spec = deserialize_state_spec(spec_dict)
        return dict(self._info_cache)

    def start(self) -> Any:
        if self._execution is not None:
            return self._execution.start()
        return None

    def update(self) -> CompletedUpdate:
        if self._execution is not None:
            return self._execution.update()
        metrics, _batch = self._direct_trainer.update()
        return CompletedUpdate(step=int(self._direct_trainer.step), metrics=metrics, estimated_flops=None)

    def shutdown(self) -> None:
        self._pinned_pool.clear()
        if self._execution is not None:
            self._execution.shutdown()
        elif self._direct_trainer is not None:
            close = getattr(getattr(self._direct_trainer, "data", None), "close", None)
            if callable(close):
                close()

    def federated_info(self) -> dict[str, Any]:
        if self._info_cache is not None:
            return dict(self._info_cache)
        if self._direct_trainer is not None:
            self._info_cache = trainer_federated_info(self._direct_trainer, self.state_spec)
            return dict(self._info_cache)
        return self._fetch_parent_info()

    def extract_trainable_state(
        self,
        *,
        base_buffers: Mapping[str, torch.Tensor] | None = None,
        include_optimizer: bool = True,
        include_ema: bool = False,
    ) -> TrainableState:
        if self._direct_trainer is not None:
            sync_fn = getattr(self._direct_trainer, "synchronize_replicas", None)
            if callable(sync_fn):
                sync_fn()
            return _extract_trainable_state(
                self._direct_trainer,
                self.state_spec,
                base_buffers=base_buffers,
                include_optimizer=include_optimizer,
                include_ema=include_ema,
                pinned_pool=self._pinned_pool,
            )
        assert self._execution is not None
        wire_dict = self._execution.fed_extract(
            base_buffers=dict(base_buffers) if base_buffers is not None else None,
            include_optimizer=include_optimizer,
            include_ema=include_ema,
        )
        return TrainableState.from_wire_dict(wire_dict)

    def apply_trainable_state(
        self,
        state: TrainableState,
        *,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "merge",
        apply_ema: bool = False,
        ema_update_decay: float | None = None,
        engine_sync_role: str | None = "worker",
    ) -> None:
        if self._direct_trainer is not None:
            if sync_optimizer_mode == "local" or not apply_ema:
                sync_fn = getattr(self._direct_trainer, "synchronize_replicas", None)
                if callable(sync_fn):
                    sync_fn()
            rank = int(getattr(self._direct_trainer, "rank", 0))
            apply_replicated_broadcast_state(
                self._direct_trainer,
                self.state_spec,
                state if rank == 0 else None,
                sync_step=sync_step,
                sync_optimizer_mode=sync_optimizer_mode,
                apply_ema=apply_ema,
                ema_update_decay=ema_update_decay,
                engine_sync_role=engine_sync_role,
            )
            return
        assert self._execution is not None
        self._execution.fed_apply(
            state.to_wire_dict(),
            sync_step=sync_step,
            sync_optimizer_mode=sync_optimizer_mode,
            apply_ema=apply_ema,
            ema_update_decay=ema_update_decay,
            engine_sync_role=engine_sync_role,
        )

    def apply_reverse_merge(
        self,
        master_state: TrainableState,
        snap_state: TrainableState,
        *,
        alpha: float = 1.0,
        sync_step: int | None = None,
        sync_optimizer_mode: str = "local",
        apply_ema: bool = True,
        engine_sync_role: str | None = "worker",
    ) -> None:
        if self._direct_trainer is not None:
            if sync_optimizer_mode == "local" or not apply_ema or float(alpha) > 0.0:
                sync_fn = getattr(self._direct_trainer, "synchronize_replicas", None)
                if callable(sync_fn):
                    sync_fn()
            rank = int(getattr(self._direct_trainer, "rank", 0))
            apply_replicated_broadcast_state(
                self._direct_trainer,
                self.state_spec,
                master_state if rank == 0 else None,
                snap_state=snap_state if rank == 0 else None,
                reverse_merge_alpha=float(alpha),
                sync_step=sync_step,
                sync_optimizer_mode=sync_optimizer_mode,
                apply_ema=apply_ema,
                engine_sync_role=engine_sync_role,
            )
            return
        assert self._execution is not None
        self._execution.fed_reverse_apply(
            master_state.to_wire_dict(),
            snap_state.params,
            snap_buffers=snap_state.buffers,
            alpha=float(alpha),
            sync_step=sync_step,
            sync_optimizer_mode=sync_optimizer_mode,
            apply_ema=apply_ema,
        )

    def extract_engine_sync_state(self) -> dict[str, Any] | None:
        if self._direct_trainer is not None:
            sync_fn = getattr(self._direct_trainer, "synchronize_replicas", None)
            if callable(sync_fn):
                sync_fn()
            hook = getattr(self._direct_trainer, "extract_engine_sync_state", None)
            if not callable(hook):
                return None
            state = hook()
            if state is None:
                return None
            if not isinstance(state, dict):
                raise ValueError("trainer.extract_engine_sync_state() must return a dict or None")
            return _to_cpu_clone(state)
        assert self._execution is not None
        return self._execution.fed_extract_engine_state()

    def apply_engine_sync_state(
        self,
        state: dict[str, Any],
        *,
        role: str = "master",
        weight: float = 1.0,
    ) -> None:
        if self._direct_trainer is not None:
            import torch.distributed as dist

            hook = getattr(self._direct_trainer, "apply_engine_sync_state", None)
            if callable(hook):
                if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                    rank = int(getattr(self._direct_trainer, "rank", dist.get_rank()))
                    box: list[Any] = [state if rank == 0 else None]
                    dist.broadcast_object_list(box, src=0)
                    if box[0] is not None:
                        hook(copy.deepcopy(box[0]), role=str(role), weight=float(weight))
                else:
                    hook(copy.deepcopy(state), role=str(role), weight=float(weight))
            return
        assert self._execution is not None
        self._execution.fed_apply_engine_state(state, role=str(role), weight=float(weight))

    def seed_island(self, worker_id: int, *, stream_epoch: int = 0) -> None:
        if self._direct_trainer is not None:
            rank = int(getattr(self._direct_trainer, "rank", 0))
            seed_trainer_streams(self._direct_trainer, worker_id, rank=rank, stream_epoch=stream_epoch)
            return
        assert self._execution is not None
        if stream_epoch:
            try:
                self._execution.fed_seed(worker_id, stream_epoch=stream_epoch)
                return
            except TypeError:
                pass
        self._execution.fed_seed(worker_id)


__all__ = [
    "IslandBackend",
    "ReplicatedIsland",
    "SingleDeviceIsland",
    "apply_replicated_broadcast_state",
    "compute_state_accounting",
    "deserialize_state_spec",
    "federated_config_digest",
    "federated_data_contract_digest",
    "federated_model_contract_digest",
    "read_payload_file",
    "reset_data_sampler",
    "seed_trainer_streams",
    "serialize_state_spec",
    "trainer_federated_info",
    "write_payload_file",
]
