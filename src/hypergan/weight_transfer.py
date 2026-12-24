"""Idempotence-safe weight transfer (``--init-from``) for warm-starting modified architectures.

Resolves prior runs, checkpoints, and exported EMA bundles; optionally re-resolves
source HNDL plans torch-free for structural IR matching via
``hndl.torch.load_matched_state_dict``; syncs EMA graphs, priors, and optimizers
(including sparse ``UnifiedV19``/``UnifiedV18``/``UnifiedV17`` critic remapping); and emits a
JSON-serializable audit receipt.

Keep top-level imports torch-free so CLI/API preparation, controller validation,
and replicated parent coordinators never import PyTorch.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import stat
from typing import Any

from .checkpoints import (
    _read_bounded_json,
    file_sha256,
    resolve_checkpoint,
)
from .model_file import ConfigError

INIT_TRANSFER_SCHEMA = 1
INIT_TRANSFER_FILENAME = "init_transfer.json"
VALID_OPTIMIZER_MODES = ("auto", "matched", "unchanged", "none")
VALID_EMA_MODES = ("checkpoint", "live")
DEFAULT_MIN_SIMILARITY = 0.45

_UNIFIED_RECORD_PACKET_KEYS = (
    "unified_v22",
    "unified_v21",
    "unified_v20",
    "unified_v19",
    "unified_v18",
    "unified_v17",
    "unified_v16",
    "unified_v15",
    "unified_v11",
    "unified_v4",
    "unified",
)
_SHARED_RECORD_STATS = ("ema_data_scale", "ema_push_res", "g_func_gain", "thermal_scale")


def validate_init_options(
    *,
    optimizer_mode: str = "auto",
    ema_mode: str = "checkpoint",
    strict_ambiguous: bool = False,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> tuple[str, str, bool, float]:
    """Validate weight-transfer options without importing Torch."""
    if not isinstance(optimizer_mode, str) or optimizer_mode not in VALID_OPTIMIZER_MODES:
        raise ValueError(
            f"init_optimizers must be one of {', '.join(VALID_OPTIMIZER_MODES)}; got {optimizer_mode!r}"
        )
    if not isinstance(ema_mode, str) or ema_mode not in VALID_EMA_MODES:
        raise ValueError(
            f"init_ema must be one of {', '.join(VALID_EMA_MODES)}; got {ema_mode!r}"
        )
    if type(strict_ambiguous) is not bool:
        raise ValueError("init_strict_ambiguous must be a boolean")
    if (
        isinstance(min_similarity, bool)
        or not isinstance(min_similarity, (int, float))
        or not math.isfinite(min_similarity)
        or not (0.0 <= float(min_similarity) <= 1.0)
    ):
        raise ValueError(f"min_similarity must be a finite number in [0.0, 1.0]; got {min_similarity!r}")
    return optimizer_mode, ema_mode, bool(strict_ambiguous), float(min_similarity)


def parse_init_target(
    init_from: str | Path,
    init_checkpoint: str | int | None = None,
) -> tuple[str, str | int | None]:
    """Split ``TARGET:STEP`` / ``TARGET:best`` / ``TARGET:latest`` without breaking paths.

    Paths that already exist on disk verbatim and Windows drive prefixes (``C:\\...``)
    are never split.
    """
    if isinstance(init_from, Path):
        raw = str(init_from)
    elif isinstance(init_from, str):
        raw = init_from.strip()
    else:
        raise ValueError(f"init_from must be a path, run identifier, or TARGET:STEP string; got {type(init_from).__name__}")
    if not raw:
        raise ValueError("init_from must be a non-empty run target, checkpoint directory, or model bundle path")

    ckpt = init_checkpoint
    if isinstance(ckpt, str):
        ckpt = ckpt.strip()
        if not ckpt:
            ckpt = None

    raw_path = Path(raw)
    if not raw_path.exists() and ":" in raw:
        head, _, tail = raw.rpartition(":")
        tail_clean = tail.strip()
        tail_lower = tail_clean.lower()
        is_drive_prefix = len(head) == 1 and head.isalpha()
        if (
            head
            and not is_drive_prefix
            and (tail_lower in ("best", "latest") or tail_clean.isdigit())
        ):
            if ckpt is not None:
                raise ValueError(
                    "Specify checkpoint target either via --init-from TARGET:CHECKPOINT or --init-checkpoint, not both"
                )
            return head, (int(tail_clean) if tail_clean.isdigit() else tail_lower)
    return raw, ckpt


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    if path.is_symlink():
        raise ValueError(f"Checkpoint metadata must not be a symlink: {path}")
    data = _read_bounded_json(path)
    return data if isinstance(data, dict) else None


def _read_sha256_sidecar(pt_path: Path) -> str | None:
    candidates = [
        pt_path.with_name("model.sha256") if pt_path.name == "model.pt" else pt_path.with_suffix(".sha256"),
    ]
    for sidecar in candidates:
        if sidecar.is_symlink():
            raise ValueError(f"Checksum file must not be a symlink: {sidecar}")
        if sidecar.is_file():
            raw = sidecar.read_text(encoding="utf-8").strip().split()
            if not raw or len(raw[0]) != 64 or any(c not in "0123456789abcdefABCDEF" for c in raw[0]):
                raise ValueError(f"Invalid SHA-256 sidecar file: {sidecar}")
            return raw[0].lower()
    return None


def _is_checkpoint_dir(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    if (path / "state.pt").is_file() or (path / "rank-00000.pt").is_file():
        return True
    info = _read_optional_json(path / "manifest.json")
    if isinstance(info, dict) and info.get("kind") in (
        "hypergan-training-checkpoint",
        "hypergan-distributed-training-checkpoint",
    ):
        return True
    return False


def _inspect_checkpoint_dir_metadata(ckpt_dir: Path) -> dict[str, Any]:
    """Read torch-free provenance and payload metadata from a checkpoint directory."""
    if ckpt_dir.is_symlink():
        raise ValueError(f"Checkpoint directory must not be a symlink: {ckpt_dir}")
    ckpt_dir = ckpt_dir.resolve()
    manifest_file = ckpt_dir / "manifest.json"
    info = _read_optional_json(manifest_file)

    state_file = ckpt_dir / "state.pt"
    if state_file.is_symlink():
        raise ValueError(f"Checkpoint state file must not be a symlink: {state_file}")
    if not state_file.is_file():
        for cand in (ckpt_dir / "rank-00000.pt", ckpt_dir / "ranks" / "rank-00000.pt"):
            if cand.is_symlink():
                raise ValueError(f"Checkpoint state file must not be a symlink: {cand}")
            if cand.is_file():
                state_file = cand
                break
    if not state_file.is_file():
        raise ValueError(f"Checkpoint state file missing in {ckpt_dir}")

    is_distributed = bool(
        ckpt_dir.parent.name == "distributed-checkpoints"
        or (isinstance(info, dict) and info.get("kind") == "hypergan-distributed-training-checkpoint")
        or state_file.name == "rank-00000.pt"
    )
    source_kind = "distributed-checkpoint" if is_distributed else "training-checkpoint"

    expected_sha256 = None
    if isinstance(info, dict):
        if state_file.name == "state.pt":
            sha = info.get("state_sha256")
            if isinstance(sha, str) and sha:
                expected_sha256 = sha
        elif state_file.name == "rank-00000.pt":
            ranks = info.get("ranks")
            if isinstance(ranks, list):
                r0 = next((r for r in ranks if isinstance(r, dict) and r.get("rank") == 0), None)
                if r0 is not None and isinstance(r0.get("sha256"), str) and r0["sha256"]:
                    expected_sha256 = r0["sha256"]
    actual_sha256 = expected_sha256 or file_sha256(state_file)

    source_run_id = info.get("run_id") if isinstance(info, dict) else None
    source_step = info.get("step") if isinstance(info, dict) and type(info.get("step")) is int else None
    source_slug = None
    source_config = info.get("config") if isinstance(info, dict) and isinstance(info.get("config"), dict) else None

    # Inspect parent run manifest if this checkpoint resides inside <run_dir>/checkpoints/<gen>
    if ckpt_dir.parent.name in ("checkpoints", "distributed-checkpoints"):
        parent_run_dir = ckpt_dir.parent.parent
        run_manifest = _read_optional_json(parent_run_dir / "manifest.json")
        if isinstance(run_manifest, dict):
            same_run = (
                source_run_id is None
                or run_manifest.get("run_id") is None
                or run_manifest.get("run_id") == source_run_id
            )
            if same_run:
                if source_run_id is None and isinstance(run_manifest.get("run_id"), str):
                    source_run_id = run_manifest["run_id"]
                if isinstance(run_manifest.get("slug"), str) and run_manifest["slug"]:
                    source_slug = run_manifest["slug"]
                if source_config is None and isinstance(run_manifest.get("config"), dict):
                    source_config = run_manifest["config"]

    if source_config is None and isinstance(info, dict) and isinstance(info.get("identity"), dict):
        id_cfg = info["identity"].get("config")
        if isinstance(id_cfg, dict):
            source_config = id_cfg

    return {
        "checkpoint_path": str(ckpt_dir),
        "state_file": str(state_file.resolve()),
        "expected_sha256": expected_sha256,
        "source_state_sha256": actual_sha256,
        "source_kind": source_kind,
        "source_run_id": source_run_id,
        "source_slug": source_slug,
        "source_step": source_step,
        "source_config": source_config,
        "checkpoint_manifest": info,
    }


def _resolve_target_metadata(
    init_from: str | Path,
    init_checkpoint: str | int | None = None,
    *,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Torch-free resolution of an ``--init-from`` target to a verified checkpoint or bundle."""
    target_raw, parsed_ckpt = parse_init_target(init_from, init_checkpoint)
    raw_path = Path(target_raw)
    if not raw_path.is_absolute() and cwd is not None:
        cwd_candidate = Path(cwd) / raw_path
        if cwd_candidate.exists() or cwd_candidate.is_symlink():
            raw_path = cwd_candidate

    if raw_path.is_symlink():
        raise ValueError(f"init-from target must not be a symlink: {raw_path}")

    # 1. Explicit .pt file (exported EMA bundle or direct checkpoint state file)
    if raw_path.is_file() and raw_path.suffix.lower() == ".pt":
        if parsed_ckpt is not None:
            raise ValueError(
                "init_checkpoint cannot be combined with an explicit .pt file path"
            )
        pt_path = raw_path.resolve()
        if pt_path.name in ("state.pt", "rank-00000.pt") and (pt_path.parent / "manifest.json").is_file():
            return _inspect_checkpoint_dir_metadata(pt_path.parent)
        sidecar_sha = _read_sha256_sidecar(pt_path)
        actual_sha = file_sha256(pt_path)
        if sidecar_sha is not None and actual_sha != sidecar_sha:
            raise ValueError(f"Checksum mismatch for {pt_path}: expected {sidecar_sha}, got {actual_sha}")
        source_kind = "ema-bundle" if pt_path.name == "model.pt" else "checkpoint-file"
        source_run_id = None
        source_slug = None
        source_config = None
        parent_manifest = _read_optional_json(pt_path.parent / "manifest.json")
        if isinstance(parent_manifest, dict):
            if isinstance(parent_manifest.get("run_id"), str):
                source_run_id = parent_manifest["run_id"]
            if isinstance(parent_manifest.get("slug"), str) and parent_manifest["slug"]:
                source_slug = parent_manifest["slug"]
            if isinstance(parent_manifest.get("config"), dict):
                source_config = parent_manifest["config"]
        return {
            "checkpoint_path": str(pt_path),
            "state_file": str(pt_path),
            "expected_sha256": sidecar_sha,
            "source_state_sha256": actual_sha,
            "source_kind": source_kind,
            "source_run_id": source_run_id,
            "source_slug": source_slug,
            "source_step": None,
            "source_config": source_config,
            "checkpoint_manifest": None,
        }

    # 2. Explicit checkpoint directory
    if raw_path.is_dir() and _is_checkpoint_dir(raw_path):
        if parsed_ckpt is not None:
            raise ValueError(
                "init_checkpoint cannot be combined with an explicit checkpoint directory"
            )
        return _inspect_checkpoint_dir_metadata(raw_path)

    # 3. Exported bundle directory containing model.pt without run manifest/checkpoints
    if (
        raw_path.is_dir()
        and (raw_path / "model.pt").is_file()
        and not (raw_path / "manifest.json").is_file()
        and not (raw_path / "checkpoints").is_dir()
        and not (raw_path / "distributed-checkpoints").is_dir()
    ):
        if parsed_ckpt is not None:
            raise ValueError(
                "init_checkpoint cannot be combined with an exported inference bundle directory"
            )
        model_pt = raw_path / "model.pt"
        if model_pt.is_symlink():
            raise ValueError(f"Inference bundle must not be a symlink: {model_pt}")
        model_pt = model_pt.resolve()
        sidecar_sha = _read_sha256_sidecar(model_pt)
        actual_sha = file_sha256(model_pt)
        if sidecar_sha is not None and actual_sha != sidecar_sha:
            raise ValueError(f"Checksum mismatch for {model_pt}: expected {sidecar_sha}, got {actual_sha}")
        return {
            "checkpoint_path": str(model_pt),
            "state_file": str(model_pt),
            "expected_sha256": sidecar_sha,
            "source_state_sha256": actual_sha,
            "source_kind": "ema-bundle",
            "source_run_id": None,
            "source_slug": None,
            "source_step": None,
            "source_config": None,
            "checkpoint_manifest": None,
        }

    # 4. Run directory / slug / tag / short ID / @latest / @best via registry lookup
    from .registry import resolve_run_target

    run_dir = resolve_run_target(target_raw, cwd=cwd)
    if run_dir.is_symlink():
        raise ValueError(f"Run directory must not be a symlink: {run_dir}")
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"init-from source not found: {init_from}")

    has_ckpt_dir = (run_dir / "checkpoints").is_dir() or (run_dir / "distributed-checkpoints").is_dir()
    if has_ckpt_dir:
        ckpt_dir = resolve_checkpoint(run_dir, parsed_ckpt if parsed_ckpt is not None else "latest")
        if ckpt_dir.is_file() and ckpt_dir.suffix.lower() == ".pt":
            return _resolve_target_metadata(ckpt_dir, None, cwd=cwd)
        meta = _inspect_checkpoint_dir_metadata(ckpt_dir)
        run_manifest = _read_optional_json(run_dir / "manifest.json")
        if isinstance(run_manifest, dict):
            if meta["source_slug"] is None and isinstance(run_manifest.get("slug"), str):
                meta["source_slug"] = run_manifest["slug"]
            if meta["source_run_id"] is None and isinstance(run_manifest.get("run_id"), str):
                meta["source_run_id"] = run_manifest["run_id"]
            if meta["source_config"] is None and isinstance(run_manifest.get("config"), dict):
                meta["source_config"] = run_manifest["config"]
        return meta

    # Fallback: run directory that only has an exported model.pt bundle
    model_pt = run_dir / "model.pt"
    if parsed_ckpt is None and model_pt.is_file():
        meta = _resolve_target_metadata(model_pt, None, cwd=cwd)
        run_manifest = _read_optional_json(run_dir / "manifest.json")
        if isinstance(run_manifest, dict):
            meta["source_run_id"] = run_manifest.get("run_id")
            meta["source_slug"] = run_manifest.get("slug")
            if isinstance(run_manifest.get("config"), dict):
                meta["source_config"] = run_manifest["config"]
        return meta

    raise ValueError(f"No training checkpoint or exported model bundle found in {run_dir}")


def resolve_init_provenance(
    init_from: str | Path,
    init_checkpoint: str | int | None = None,
    *,
    optimizer_mode: str = "auto",
    ema_mode: str = "checkpoint",
    strict_ambiguous: bool = False,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve and validate ``--init-from`` provenance without importing Torch."""
    opt_mode, ema_m, strict_amb, min_sim = validate_init_options(
        optimizer_mode=optimizer_mode,
        ema_mode=ema_mode,
        strict_ambiguous=strict_ambiguous,
        min_similarity=min_similarity,
    )
    meta = _resolve_target_metadata(init_from, init_checkpoint, cwd=cwd)
    return {
        "init_from": str(init_from),
        "init_checkpoint": init_checkpoint,
        "checkpoint_path": meta["checkpoint_path"],
        "source_kind": meta["source_kind"],
        "source_run_id": meta["source_run_id"],
        "source_slug": meta["source_slug"],
        "source_step": meta["source_step"],
        "source_state_sha256": meta["source_state_sha256"],
        "optimizer_mode": opt_mode,
        "ema_mode": ema_m,
        "min_similarity": min_sim,
        "strict_ambiguous": strict_amb,
    }


def canonical_init_provenance(init_spec: dict[str, Any]) -> dict[str, Any]:
    """Return the canonical provenance record persisted in ``manifest.json['init_from']``."""
    return {
        "checkpoint_path": str(init_spec["checkpoint_path"]),
        "source_kind": str(init_spec["source_kind"]),
        "source_run_id": init_spec.get("source_run_id"),
        "source_slug": init_spec.get("source_slug"),
        "source_step": init_spec.get("source_step"),
        "source_state_sha256": str(init_spec["source_state_sha256"]),
        "optimizer_mode": str(init_spec["optimizer_mode"]),
        "ema_mode": str(init_spec["ema_mode"]),
        "strict_ambiguous": bool(init_spec["strict_ambiguous"]),
    }


def verify_init_provenance_match(recorded: dict[str, Any] | None, requested: dict[str, Any]) -> None:
    """Verify repeat-``train`` idempotence: ``requested`` must match ``manifest['init_from']``."""
    if not isinstance(recorded, dict):
        raise ConfigError(
            "Init-from specification differs from the original run (the existing run was not initialized "
            "with --init-from); omit --init-from to resume or choose a new run directory"
        )
    req_canon = canonical_init_provenance(requested)
    diffs = []
    for key in (
        "checkpoint_path",
        "source_state_sha256",
        "optimizer_mode",
        "ema_mode",
        "strict_ambiguous",
    ):
        if recorded.get(key) != req_canon.get(key):
            diffs.append(f"{key}: recorded {recorded.get(key)!r}, requested {req_canon.get(key)!r}")
    if diffs:
        raise ConfigError(
            "Init-from specification differs from the original run ("
            + "; ".join(diffs)
            + "); use a new run directory for a different warm-start source"
        )


def resolve_init_source(
    init_from: str | Path,
    init_checkpoint: str | int | None = None,
    *,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve, integrity-verify, and load a checkpoint or EMA bundle into a normalized descriptor."""
    from .checkpoints import _load_verified_torch_state

    meta = _resolve_target_metadata(init_from, init_checkpoint, cwd=cwd)
    state_file = Path(meta["state_file"])
    payload = _load_verified_torch_state(state_file, expected_sha256=meta["expected_sha256"])
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type in {state_file}: {type(payload).__name__}")

    source_kind = meta["source_kind"]
    source_config = meta["source_config"]
    source_run_id = meta["source_run_id"]
    source_slug = meta["source_slug"]
    source_step = meta["source_step"]

    # Exported EMA inference bundle (`kind == 'ema-inference'`)
    if payload.get("kind") == "ema-inference" or (
        "model_states" in payload and "graph" not in payload
    ):
        source_kind = "ema-bundle"
        model_states = payload.get("model_states") or {}
        model_buffers = payload.get("model_buffers") or {}
        if not isinstance(model_states, dict) or not model_states:
            raise ValueError(f"Exported EMA bundle has no model_states: {state_file}")

        state_dict_graph: dict[str, Any] = {}
        buffers_graph: dict[str, Any] = {}
        for comp_name, comp_sd in model_states.items():
            if not isinstance(comp_sd, dict):
                continue
            for k, v in comp_sd.items():
                state_dict_graph[f"models.{comp_name}.{k}"] = v
        if isinstance(model_buffers, dict):
            for comp_name, comp_buf in model_buffers.items():
                if not isinstance(comp_buf, dict):
                    continue
                for k, v in comp_buf.items():
                    buffers_graph[f"models.{comp_name}.{k}"] = v

        if source_config is None:
            if isinstance(payload.get("config"), dict):
                source_config = payload["config"]
            elif isinstance(payload.get("components"), dict):
                source_config = {"components": payload["components"]}
        identity = payload.get("identity") if isinstance(payload.get("identity"), dict) else {}
        if source_run_id is None and isinstance(identity.get("run_id"), str) and identity["run_id"]:
            source_run_id = identity["run_id"]
        if source_step is None:
            step_val = payload.get("step", identity.get("source_step"))
            if type(step_val) is int:
                source_step = step_val

        return {
            "checkpoint_path": meta["checkpoint_path"],
            "source_run_id": source_run_id,
            "source_slug": source_slug,
            "source_step": source_step,
            "source_state_sha256": meta["source_state_sha256"],
            "source_config": source_config,
            "state_dict_graph": state_dict_graph,
            "state_dict_ema_graph": state_dict_graph,
            "buffers_graph": buffers_graph,
            "buffers_ema_graph": buffers_graph,
            "prior": payload.get("prior"),
            "ema_prior": payload.get("prior"),
            "prior_buffers": payload.get("prior_buffers"),
            "ema_prior_buffers": payload.get("prior_buffers"),
            "prior_regularizer": None,
            "trainable_graph": None,
            "trainable_prior": None,
            "optimizers": None,
            "critic_names": None,
            "source_kind": source_kind,
        }

    # Full training checkpoint (single-process or distributed)
    if "graph" not in payload or not isinstance(payload["graph"], dict):
        raise ValueError(f"Checkpoint payload in {state_file} is missing model state dict ('graph')")

    ckpt_manifest = meta.get("checkpoint_manifest")
    if isinstance(ckpt_manifest, dict):
        if type(payload.get("step")) is int and type(ckpt_manifest.get("step")) is int:
            if payload["step"] != ckpt_manifest["step"]:
                raise ValueError("Checkpoint step metadata mismatch")
        if source_kind == "distributed-checkpoint" and isinstance(ckpt_manifest.get("replicated_sha256"), str):
            from .distributed_checkpoints import _shared_digest
            if _shared_digest(payload) != ckpt_manifest["replicated_sha256"]:
                raise ValueError("Distributed checkpoint shared state digest mismatch")

    if source_step is None and type(payload.get("step")) is int:
        source_step = payload["step"]

    buffers = payload.get("buffers") if isinstance(payload.get("buffers"), dict) else {}
    trainable = payload.get("trainable") if isinstance(payload.get("trainable"), dict) else {}

    return {
        "checkpoint_path": meta["checkpoint_path"],
        "source_run_id": source_run_id,
        "source_slug": source_slug,
        "source_step": source_step,
        "source_state_sha256": meta["source_state_sha256"],
        "source_config": source_config,
        "state_dict_graph": payload["graph"],
        "state_dict_ema_graph": payload.get("ema_graph") if isinstance(payload.get("ema_graph"), dict) else None,
        "buffers_graph": buffers.get("graph") if isinstance(buffers.get("graph"), dict) else {},
        "buffers_ema_graph": buffers.get("ema_graph") if isinstance(buffers.get("ema_graph"), dict) else None,
        "prior": payload.get("prior") if isinstance(payload.get("prior"), dict) else None,
        "ema_prior": payload.get("ema_prior") if isinstance(payload.get("ema_prior"), dict) else None,
        "prior_buffers": buffers.get("prior") if isinstance(buffers.get("prior"), dict) else None,
        "ema_prior_buffers": buffers.get("ema_prior") if isinstance(buffers.get("ema_prior"), dict) else None,
        "prior_regularizer": payload.get("prior_regularizer"),
        "trainable_graph": trainable.get("graph") if isinstance(trainable.get("graph"), dict) else None,
        "trainable_prior": trainable.get("prior") if isinstance(trainable.get("prior"), dict) else None,
        "optimizers": payload.get("optimizers") if isinstance(payload.get("optimizers"), list) else None,
        "critic_names": payload.get("critic_names") if isinstance(payload.get("critic_names"), list) else None,
        "source_kind": "training-checkpoint" if source_kind == "checkpoint-file" else source_kind,
    }


def _register_symbolic_providers(registry: Any, pretrained_providers: dict[str, Any] | None) -> Any:
    """Register pretrained providers for torch-free symbolic HNDL shape resolution."""
    from .pretrained_providers import (
        _dinov3_shape_fn,
        _mae_vitb16_shape_fn,
        _resnet18_shape_fn,
        register_providers,
    )

    try:
        return register_providers(registry, pretrained_providers)
    except Exception:
        # Symbolic shape_fn fallback when the source run's local provider checkout
        # (e.g. a pinned DINOv3 git directory from another machine) is unavailable.
        if "torchvision_resnet18" not in registry.pretrained_providers:
            registry.pretrained_provider(
                "torchvision_resnet18",
                lambda *a, **kw: None,
                shape_fn=_resnet18_shape_fn,
            )
        if "mae_vitb16" not in registry.pretrained_providers:
            registry.pretrained_provider(
                "mae_vitb16",
                lambda *a, **kw: None,
                readouts={"patch_tokens": lambda m, x: x, "multidepth": lambda m, x: x},
                shape_fn=_mae_vitb16_shape_fn,
            )
        if isinstance(pretrained_providers, dict):
            for name in pretrained_providers:
                if name not in registry.pretrained_providers and name == "dinov3_vits16":
                    registry.pretrained_provider(
                        name,
                        lambda *a, **kw: None,
                        readouts={"patch_tokens": lambda m, x: x, "multidepth": lambda m, x: x},
                        shape_fn=_dinov3_shape_fn,
                    )
        return registry


def _resolve_cached_parameters_torch_free(parameters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Substitute already-cached HTTP(S) weight URLs without downloading or importing Torch."""
    if not isinstance(parameters, dict) or not parameters:
        return parameters
    weights_path = parameters.get("weights_path")
    if not isinstance(weights_path, str):
        return parameters
    from .cache import _is_url, _url_to_filename, _validate_local_file, get_cache_dir

    if not _is_url(weights_path):
        return parameters
    cached_path = get_cache_dir() / _url_to_filename(weights_path.strip())
    if not cached_path.is_file():
        return parameters
    sha = parameters.get("weights_sha256")
    expected_sha = sha.strip() if isinstance(sha, str) and sha.strip() else None
    resolved = dict(parameters)
    resolved["weights_path"] = str(_validate_local_file(cached_path, expected_sha256=expected_sha))
    return resolved


def resolve_source_plan(component_spec: dict[str, Any] | None):
    """Re-resolve an HNDL component's source ``ResolvedPlan`` torch-free, or return ``None``."""
    if not isinstance(component_spec, dict) or "reuse" in component_spec:
        return None
    factory = component_spec.get("factory")
    args = component_spec.get("args")
    if not isinstance(args, dict):
        return None

    try:
        from hndl import Registry, resolve as hndl_resolve
        from .hndl_augmentation import register_augmentation
        from .network_config import packaged_source, render_source

        if factory == "hndl":
            raw_source = args.get("source")
            if raw_source is None and isinstance(args.get("file"), str):
                raw_source = packaged_source(args["file"])
            if not isinstance(raw_source, str) or not raw_source.strip():
                return None
            params = _resolve_cached_parameters_torch_free(args.get("parameters"))
            source_text = render_source(raw_source, params)
            input_shape = args.get("input_shape")
            output_shape = args.get("output_shape")
            input_dtype = args.get("input_dtype")
            providers = args.get("pretrained_providers")
        elif factory == "mlp":
            raw_source = args.get("source")
            if raw_source is None:
                hidden = args.get("hidden", (64, 64))
                neg_slope = args.get("negative_slope", 0.2)
                raw_source = "\n".join(
                    f"linear({width})\nleaky_relu({neg_slope!r})" for width in hidden
                ) + "\nlinear()"
            source_text = render_source(raw_source, args.get("parameters"))
            input_shape = args.get("input_shape") or ("B", args["input_dim"])
            output_shape = args.get("output_shape") or ("B", args["output_dim"])
            input_dtype = args.get("input_dtype")
            providers = args.get("pretrained_providers")
        elif factory == "linear":
            bias = args.get("bias", True)
            source_text = f"linear(bias={bias!r})"
            input_shape = ("B", args["in_features"])
            output_shape = ("B", args["out_features"])
            input_dtype = None
            providers = None
        else:
            return None

        if input_shape is None or output_shape is None:
            return None

        registry = register_augmentation(Registry.builtins())
        registry = _register_symbolic_providers(registry, providers)
        return hndl_resolve(
            source_text,
            input_shape=input_shape,
            output_shape=output_shape,
            registry=registry,
            input_dtype=input_dtype,
        )
    except Exception:
        return None


def _hndl_inner_module(module: Any) -> tuple[Any | None, str]:
    """Return ``(hndl_graph_module, target_prefix)`` if ``module`` wraps or is an HNDL module."""
    inner = getattr(module, "network", None)
    if inner is not None and hasattr(inner, "plan") and hasattr(inner, "state_dict"):
        return inner, "network."
    if hasattr(module, "plan") and hasattr(module, "state_dict"):
        return module, ""
    return None, ""


def _extract_component_dict(full_dict: dict[str, Any] | None, comp_name: str) -> dict[str, Any]:
    if not isinstance(full_dict, dict):
        return {}
    prefix = f"models.{comp_name}."
    return {k[len(prefix):]: v for k, v in full_dict.items() if k.startswith(prefix)}


def _strip_inner_network_prefix(
    sd: dict[str, Any],
    buffers: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Strip ``network.`` wrapper prefix if present so keys align with ``HNDLNetwork.network``."""
    has_net_prefix = any(k.startswith("network.") for k in sd) or any(k.startswith("network.") for k in buffers)
    if not has_net_prefix:
        return dict(sd), dict(buffers), ""
    inner_sd = {
        (k[len("network."):] if k.startswith("network.") else k): v
        for k, v in sd.items()
    }
    inner_buf = {
        (k[len("network."):] if k.startswith("network.") else k): v
        for k, v in buffers.items()
    }
    return inner_sd, inner_buf, "network."


def _exact_match_module(
    module: Any,
    comp_sd: dict[str, Any],
    comp_buffers: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Exact key + shape/dtype in-place copy for non-HNDL ``nn.Module`` components."""
    import torch

    matched_entries: list[dict[str, Any]] = []
    unmatched_target: list[str] = []
    matched_source_keys: set[str] = set()
    target_to_source: dict[str, str] = {}
    matched_param_count = 0
    total_target_param_count = 0

    with torch.no_grad():
        for key, param in module.named_parameters():
            numel = int(param.numel())
            total_target_param_count += numel
            src = comp_sd.get(key)
            if (
                isinstance(src, torch.Tensor)
                and tuple(src.shape) == tuple(param.shape)
                and src.dtype == param.dtype
            ):
                param.copy_(src.to(device=param.device, dtype=param.dtype))
                matched_param_count += numel
                matched_source_keys.add(key)
                target_to_source[key] = key
                matched_entries.append({
                    "source_key": key,
                    "target_key": key,
                    "source_node": None,
                    "target_node": None,
                    "tier": "exact",
                    "score": 1.0,
                    "shape": list(param.shape),
                })
            else:
                unmatched_target.append(key)

        buffers_loaded: list[str] = []
        buffers_unmatched_target: list[str] = []
        for key, buf in module.named_buffers():
            src = comp_buffers.get(key)
            if src is None:
                src = comp_sd.get(key)
            if (
                isinstance(src, torch.Tensor)
                and tuple(src.shape) == tuple(buf.shape)
                and src.dtype == buf.dtype
            ):
                buf.copy_(src.to(device=buf.device, dtype=buf.dtype))
                buffers_loaded.append(key)
                matched_source_keys.add(key)
            else:
                buffers_unmatched_target.append(key)

    unmatched_source: list[str] = []
    dropped_source_param_count = 0
    for key, val in comp_sd.items():
        if key not in matched_source_keys:
            unmatched_source.append(key)
            if isinstance(val, torch.Tensor) and key not in comp_buffers:
                dropped_source_param_count += int(val.numel())

    receipt = {
        "matched": matched_entries,
        "unmatched_target": unmatched_target,
        "unmatched_source": unmatched_source,
        "ambiguous": [],
        "buffers_loaded": buffers_loaded,
        "buffers_unmatched_target": buffers_unmatched_target,
        "matched_param_count": matched_param_count,
        "total_target_param_count": total_target_param_count,
        "new_param_count": total_target_param_count - matched_param_count,
        "dropped_source_param_count": dropped_source_param_count,
        "backend": "exact",
        "source_plan_used": False,
    }
    return receipt, target_to_source


def _match_component(
    comp_name: str,
    module: Any,
    comp_sd: dict[str, Any],
    comp_buffers: dict[str, Any],
    *,
    source_spec: dict[str, Any] | None,
    min_similarity: float,
    strict_ambiguous: bool,
    warnings_out: list[str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Match and load weights/buffers into one component; returns ``(receipt_dict, target_to_source_comp_keys)``."""
    import torch

    hndl_mod, target_inner_prefix = _hndl_inner_module(module)
    if not comp_sd and not comp_buffers:
        unmatched_target = [k for k, _ in module.named_parameters()]
        buffers_unmatched = [k for k, _ in module.named_buffers()]
        total_params = sum(int(p.numel()) for p in module.parameters())
        return (
            {
                "matched": [],
                "unmatched_target": unmatched_target,
                "unmatched_source": [],
                "ambiguous": [],
                "buffers_loaded": [],
                "buffers_unmatched_target": buffers_unmatched,
                "matched_param_count": 0,
                "total_target_param_count": total_params,
                "new_param_count": total_params,
                "dropped_source_param_count": 0,
                "backend": "hndl" if hndl_mod is not None else "exact",
                "source_plan_used": False,
            },
            {},
        )

    if hndl_mod is not None:
        try:
            from hndl.torch import load_matched_state_dict
        except ImportError as exc:
            raise ImportError(
                "HNDL weight matching requires hndl.torch.load_matched_state_dict (upgrade hndl)"
            ) from exc

        inner_sd, inner_buffers, src_inner_prefix = _strip_inner_network_prefix(comp_sd, comp_buffers)
        source_plan = resolve_source_plan(source_spec)
        if source_spec is not None and source_plan is None:
            warnings_out.append(
                f"Component '{comp_name}': could not re-resolve source HNDL plan; fell back to Tier-4 matching"
            )
        receipt_obj = load_matched_state_dict(
            hndl_mod,
            inner_sd,
            source_plan=source_plan,
            source_buffers=inner_buffers,
            min_similarity=min_similarity,
            strict_ambiguous=strict_ambiguous,
            copy_buffers=True,
        )
        receipt_dict = dict(receipt_obj.to_dict())
        receipt_dict["backend"] = "hndl"
        receipt_dict["source_plan_used"] = source_plan is not None
        target_to_source: dict[str, str] = {}
        for km in receipt_obj.matched:
            target_to_source[f"{target_inner_prefix}{km.target_key}"] = f"{src_inner_prefix}{km.source_key}"
        return receipt_dict, target_to_source

    return _exact_match_module(module, comp_sd, comp_buffers)


def _copy_module_state_in_place(dst: Any, src: Any) -> None:
    import torch

    src_params = dict(src.named_parameters())
    src_buffers = dict(src.named_buffers())
    with torch.no_grad():
        for key, param in dst.named_parameters():
            if key in src_params:
                param.copy_(src_params[key].to(device=param.device, dtype=param.dtype))
        for key, buf in dst.named_buffers():
            if key in src_buffers:
                buf.copy_(src_buffers[key].to(device=buf.device, dtype=buf.dtype))


def _transfer_prior(
    trainer: Any,
    source: dict[str, Any],
    *,
    ema_mode: str,
    warnings_out: list[str],
) -> tuple[dict[str, Any], dict[str, str], bool]:
    """Copy matching prior, ema_prior, and prior_regularizer state in-place."""
    import torch
    from .recipes import move_tensors

    prior = getattr(trainer, "prior", None)
    ema_prior = getattr(trainer, "ema_prior", None)
    if prior is None:
        return (
            {
                "status": "absent",
                "matched_param_count": 0,
                "total_target_param_count": 0,
                "matched_keys": [],
                "unmatched_target_keys": [],
                "buffers_loaded": [],
                "prior_regularizer_restored": False,
                "note": "trainer has no prior module",
            },
            {},
            False,
        )

    src_prior = source.get("prior") if isinstance(source.get("prior"), dict) else {}
    src_prior_bufs = source.get("prior_buffers") if isinstance(source.get("prior_buffers"), dict) else {}

    matched_keys: list[str] = []
    unmatched_keys: list[str] = []
    buffers_loaded: list[str] = []
    buffers_unmatched: list[str] = []
    target_to_source: dict[str, str] = {}
    matched_params = 0
    total_params = 0

    with torch.no_grad():
        for key, param in prior.named_parameters():
            numel = int(param.numel())
            total_params += numel
            val = src_prior.get(key)
            if isinstance(val, torch.Tensor) and tuple(val.shape) == tuple(param.shape) and val.dtype == param.dtype:
                param.copy_(val.to(device=param.device, dtype=param.dtype))
                matched_params += numel
                matched_keys.append(key)
                target_to_source[f"prior.{key}"] = f"prior.{key}"
            else:
                unmatched_keys.append(key)

        for key, buf in prior.named_buffers():
            val = src_prior_bufs.get(key)
            if val is None:
                val = src_prior.get(key)
            if isinstance(val, torch.Tensor) and tuple(val.shape) == tuple(buf.shape) and val.dtype == buf.dtype:
                buf.copy_(val.to(device=buf.device, dtype=buf.dtype))
                buffers_loaded.append(key)
            else:
                buffers_unmatched.append(key)

    fully_matched = (not unmatched_keys) and (not buffers_unmatched) and (total_params > 0 or bool(buffers_loaded))

    if ema_prior is not None:
        _copy_module_state_in_place(ema_prior, prior)
        src_ema_prior = source.get("ema_prior") if isinstance(source.get("ema_prior"), dict) else None
        src_ema_bufs = source.get("ema_prior_buffers") if isinstance(source.get("ema_prior_buffers"), dict) else {}
        if ema_mode == "checkpoint" and src_ema_prior is not None:
            with torch.no_grad():
                for key, param in ema_prior.named_parameters():
                    val = src_ema_prior.get(key)
                    if (
                        isinstance(val, torch.Tensor)
                        and tuple(val.shape) == tuple(param.shape)
                        and val.dtype == param.dtype
                    ):
                        param.copy_(val.to(device=param.device, dtype=param.dtype))
                for key, buf in ema_prior.named_buffers():
                    val = src_ema_bufs.get(key)
                    if val is None:
                        val = src_ema_prior.get(key)
                    if (
                        isinstance(val, torch.Tensor)
                        and tuple(val.shape) == tuple(buf.shape)
                        and val.dtype == buf.dtype
                    ):
                        buf.copy_(val.to(device=buf.device, dtype=buf.dtype))

    prior_reg_restored = False
    prior_reg_note: str | None = None
    saved_prior_reg = source.get("prior_regularizer")
    recipe = getattr(trainer, "recipe", None)
    spread = getattr(trainer, "spread", None)
    if saved_prior_reg is not None and recipe is not None and callable(getattr(recipe, "restore_prior_regularizer", None)):
        if fully_matched:
            try:
                target_dev = getattr(trainer, "device", torch.device("cpu"))
                moved = move_tensors(copy.deepcopy(saved_prior_reg), target_dev)
                recipe.restore_prior_regularizer(spread, moved, validate_only=True)
                recipe.restore_prior_regularizer(spread, moved)
                prior_reg_restored = True
            except Exception as exc:
                prior_reg_note = f"skipped incompatible prior_regularizer state: {exc}"
                warnings_out.append(f"Prior regularizer: {prior_reg_note}")
        else:
            prior_reg_note = "skipped prior_regularizer because prior parameters/buffers did not fully match"

    if total_params == 0 and not buffers_loaded:
        status = "stateless"
        note = "prior has no parameters or buffers"
    elif fully_matched:
        status = "matched"
        note = prior_reg_note
    elif matched_params > 0 or buffers_loaded:
        status = "partial"
        note = prior_reg_note or f"unmatched prior keys: {', '.join(unmatched_keys or buffers_unmatched)}"
    else:
        status = "skipped"
        note = "source prior missing or incompatible shape/dtype; kept fresh prior initialization"

    receipt = {
        "status": status,
        "matched_param_count": matched_params,
        "total_target_param_count": total_params,
        "matched_keys": matched_keys,
        "unmatched_target_keys": unmatched_keys,
        "buffers_loaded": buffers_loaded,
        "buffers_unmatched_target": buffers_unmatched,
        "prior_regularizer_restored": prior_reg_restored,
        "note": note,
    }
    return receipt, target_to_source, fully_matched


def _normalize_loaded_optimizer_device(opt: Any, target_device: Any) -> None:
    import torch
    from .training import _skip_cpu_capture_guard

    for group in opt.param_groups:
        use_device_step = bool(group.get("fused") or group.get("capturable")) and target_device.type != "cpu"
        step_device = target_device if use_device_step else torch.device("cpu")
        for p in group["params"]:
            p_state = opt.state.get(p)
            if isinstance(p_state, dict) and isinstance(p_state.get("step"), torch.Tensor):
                p_state["step"] = p_state["step"].to(step_device)
    if target_device.type == "cpu":
        _skip_cpu_capture_guard(opt)


def _sync_critic_anchor_from_live(opt: Any, live_critic: Any) -> None:
    anchor = getattr(opt, "anchor", None)
    ema_mod = getattr(anchor, "ema", None) if anchor is not None else None
    if ema_mod is not None and live_critic is not None:
        try:
            _copy_module_state_in_place(ema_mod, live_critic)
        except Exception:
            pass


def _find_unified_equil_key(sd: dict[str, Any]) -> str | None:
    for key in sd:
        if isinstance(key, str) and key.startswith("unified_v") and key.endswith("_equil"):
            return key
    return None


def _find_unified_record_packet_key(record_sd: dict[str, Any]) -> str | None:
    for key in _UNIFIED_RECORD_PACKET_KEYS:
        if key in record_sd and isinstance(record_sd[key], dict):
            return key
    return None


def _optimizer_schema_compatible(live_sd: dict[str, Any], saved_sd: Any) -> tuple[bool, str | None]:
    if not isinstance(saved_sd, dict):
        return False, "saved optimizer state is not a dictionary"
    if set(saved_sd.keys()) != set(live_sd.keys()):
        return False, f"optimizer state schema differs ({sorted(saved_sd.keys())} vs {sorted(live_sd.keys())})"
    live_groups = live_sd.get("param_groups")
    saved_groups = saved_sd.get("param_groups")
    if not isinstance(live_groups, list) or not isinstance(saved_groups, list) or len(live_groups) != len(saved_groups):
        return False, "optimizer param_group count differs"
    for lg, sg in zip(live_groups, saved_groups):
        if not isinstance(sg, dict):
            return False, "invalid saved param_group"
        if lg.get("role") != sg.get("role") or lg.get("algorithm") != sg.get("algorithm"):
            return False, f"param_group role/algorithm differs ({sg.get('role')}/{sg.get('algorithm')} vs {lg.get('role')}/{lg.get('algorithm')})"
    equil_key = _find_unified_equil_key(live_sd)
    if equil_key is not None:
        lm = live_sd[equil_key]
        sm = saved_sd.get(equil_key)
        if not isinstance(sm, dict) or set(sm.keys()) != set(lm.keys()):
            return False, f"{equil_key} metadata schema differs"
        for field in ("schema", "family", "generator_free", "direction_blend"):
            if sm.get(field) != lm.get(field):
                return False, f"{equil_key}.{field} differs ({sm.get(field)!r} vs {lm.get(field)!r})"
    if "regularizer" in live_sd:
        lr = live_sd["regularizer"]
        sr = saved_sd.get("regularizer")
        if not isinstance(sr, dict) or sr.get("optimizer_family") != lr.get("optimizer_family"):
            return False, "critic regularizer optimizer_family differs"
    return True, None


def _live_optimizer_param_groups(opt: Any, param_id_to_name: dict[int, str]) -> list[tuple[list[int], list[str | None]]]:
    seen_ids: dict[int, int] = {}
    next_pid = 0
    groups_out: list[tuple[list[int], list[str | None]]] = []
    for grp in opt.param_groups:
        grp_pids: list[int] = []
        grp_names: list[str | None] = []
        for p in grp["params"]:
            obj_id = id(p)
            if obj_id not in seen_ids:
                seen_ids[obj_id] = next_pid
                next_pid += 1
            pid = seen_ids[obj_id]
            grp_pids.append(pid)
            grp_names.append(param_id_to_name.get(obj_id))
        groups_out.append((grp_pids, grp_names))
    return groups_out


def _saved_critic_component_names(source: dict[str, Any], saved_critic_names: list[str]) -> list[str]:
    cfg = source.get("source_config")
    if isinstance(cfg, dict):
        names = ["discriminator", *(t["component"] for t in cfg.get("adversarial_terms", ()) if isinstance(t, dict) and isinstance(t.get("component"), str))]
        return list(dict.fromkeys(names))
    return list(saved_critic_names)


def _saved_optimizer_group_names(
    role_name: str,
    saved_sd: dict[str, Any],
    source: dict[str, Any],
    saved_critic_names: list[str],
) -> list[dict[str, int]] | None:
    """Reconstruct per-group ``old_full_name -> old_pid`` from ``trainable_graph`` / ``trainable_prior``."""
    trainable_graph = source.get("trainable_graph")
    if not isinstance(trainable_graph, dict):
        return None
    saved_groups = saved_sd.get("param_groups")
    if not isinstance(saved_groups, list):
        return None

    critic_comp_names = _saved_critic_component_names(source, saved_critic_names)
    critic_comp_set = set(critic_comp_names)

    if role_name == "generator":
        has_encoder_group = any(
            isinstance(g, dict) and g.get("role") == "encoder" for g in saved_groups
        )
        if has_encoder_group:
            source_cfg = source.get("source_config") if isinstance(source.get("source_config"), dict) else {}
            comps_cfg = source_cfg.get("components") if isinstance(source_cfg.get("components"), dict) else {}
            encoder_comp_set = {
                comp_name
                for comp_name, spec in comps_cfg.items()
                if isinstance(spec, dict)
                and spec.get("role") == "encoder"
                and comp_name not in critic_comp_set
            }
            if not encoder_comp_set:
                encoder_comp_set = {
                    k.split(".", 2)[1]
                    for k, req in trainable_graph.items()
                    if req
                    and k.startswith("models.")
                    and len(k.split(".", 2)) >= 3
                    and k.split(".", 2)[1] not in critic_comp_set
                    and (
                        k.split(".", 2)[1] == "encoder"
                        or k.split(".", 2)[1].startswith("encoder_")
                        or k.split(".", 2)[1].endswith("_encoder")
                    )
                }
            gen_names = [
                f"graph.{k}"
                for k, req in trainable_graph.items()
                if req
                and k.startswith("models.")
                and k.split(".", 2)[1] not in critic_comp_set
                and k.split(".", 2)[1] not in encoder_comp_set
            ]
            enc_names = [
                f"graph.{k}"
                for k, req in trainable_graph.items()
                if req
                and k.startswith("models.")
                and k.split(".", 2)[1] in encoder_comp_set
            ]
            trainable_prior = source.get("trainable_prior")
            if isinstance(trainable_prior, dict):
                prior_names = [f"prior.{k}" for k, req in trainable_prior.items() if req]
            elif isinstance(source.get("prior"), dict):
                prior_names = [f"prior.{k}" for k in source["prior"]]
            else:
                prior_names = None
            groups_expected_names: list[list[str]] = []
            for grp in saved_groups:
                g_role = grp.get("role") if isinstance(grp, dict) else None
                if g_role == "generator":
                    groups_expected_names.append(gen_names)
                elif g_role == "encoder":
                    groups_expected_names.append(enc_names)
                elif g_role == "prior":
                    if prior_names is None:
                        return None
                    groups_expected_names.append(prior_names)
                else:
                    return None
        else:
            # Group 0: generator + non-critic trainable auxiliaries in ComponentGraph.models order
            gen_names = [
                f"graph.{k}"
                for k, req in trainable_graph.items()
                if req and k.startswith("models.") and k.split(".", 2)[1] not in critic_comp_set
            ]
            groups_expected_names = [gen_names]
            if len(saved_groups) > 1:
                trainable_prior = source.get("trainable_prior")
                if isinstance(trainable_prior, dict):
                    prior_names = [f"prior.{k}" for k, req in trainable_prior.items() if req]
                elif isinstance(source.get("prior"), dict):
                    prior_names = [f"prior.{k}" for k in source["prior"]]
                else:
                    return None
                groups_expected_names.append(prior_names)
            if len(groups_expected_names) != len(saved_groups):
                return None
    else:
        source_cfg = source.get("source_config") if isinstance(source.get("source_config"), dict) else {}
        is_legacy_shared_critic = (
            role_name == "discriminator"
            and len(saved_critic_names) == 1
            and not source_cfg.get("recipe")
            and len(critic_comp_names) > 1
        )
        if is_legacy_shared_critic:
            critic_names_ordered: list[str] = []
            for comp in critic_comp_names:
                prefix = f"models.{comp}."
                critic_names_ordered.extend(
                    f"graph.{k}" for k, req in trainable_graph.items() if req and k.startswith(prefix)
                )
        else:
            prefix = f"models.{role_name}."
            critic_names_ordered = [
                f"graph.{k}" for k, req in trainable_graph.items() if req and k.startswith(prefix)
            ]
        # Distribute across saved groups (normally 1 group; handle multi-group if counts sum cleanly)
        if len(saved_groups) == 1:
            groups_expected_names = [critic_names_ordered]
        else:
            total_saved = sum(len(g.get("params", ())) for g in saved_groups)
            if total_saved != len(critic_names_ordered):
                return None
            groups_expected_names = []
            offset = 0
            for g in saved_groups:
                cnt = len(g.get("params", ()))
                groups_expected_names.append(critic_names_ordered[offset : offset + cnt])
                offset += cnt

    result: list[dict[str, int]] = []
    for grp, expected_names in zip(saved_groups, groups_expected_names):
        saved_pids = grp.get("params")
        if not isinstance(saved_pids, list) or len(saved_pids) != len(expected_names):
            return None
        result.append({name: pid for name, pid in zip(expected_names, saved_pids)})
    return result


def _saved_optimizer_group_name_lists(
    role_name: str,
    saved_sd: dict[str, Any],
    source: dict[str, Any],
    saved_critic_names: list[str],
) -> list[list[str]] | None:
    mapping = _saved_optimizer_group_names(role_name, saved_sd, source, saved_critic_names)
    if mapping is None:
        return None
    return [list(grp_map.keys()) for grp_map in mapping]


def _seed_shared_unified_record_stats(
    opt_d: Any,
    saved_opt_d: dict[str, Any] | None,
    target_device: Any,
) -> bool:
    """Seed shared UnifiedV18/V17 record stats when ``opt_g`` is restored but ``opt_d`` is reset."""
    if saved_opt_d is None or not isinstance(saved_opt_d, dict):
        return False
    live_record = getattr(opt_d, "record", None)
    if live_record is None or not callable(getattr(live_record, "state_dict", None)):
        return False
    saved_reg = saved_opt_d.get("regularizer")
    if not isinstance(saved_reg, dict) or not isinstance(saved_reg.get("record"), dict):
        return False
    try:
        fresh_rec_sd = copy.deepcopy(live_record.state_dict())
        saved_rec_sd = saved_reg["record"]
        live_pkt_key = _find_unified_record_packet_key(fresh_rec_sd)
        saved_pkt_key = _find_unified_record_packet_key(saved_rec_sd)
        if live_pkt_key is None or saved_pkt_key is None:
            return False
        live_pkt = fresh_rec_sd[live_pkt_key]
        saved_pkt = saved_rec_sd[saved_pkt_key]
        seeded_any = False
        for stat_key in _SHARED_RECORD_STATS:
            if stat_key in live_pkt and stat_key in saved_pkt:
                live_pkt[stat_key] = copy.deepcopy(saved_pkt[stat_key])
                seeded_any = True
        if not seeded_any:
            return False
        if "margin_initialized" in live_pkt:
            live_pkt["margin_initialized"] = False
        if "grad_sq_initialized" in live_pkt:
            live_pkt["grad_sq_initialized"] = False
        live_record.load_state_dict(fresh_rec_sd)
        if callable(getattr(live_record, "restore_device_state", None)):
            live_record.restore_device_state(target_device)
        return True
    except Exception:
        return False


def _prepare_remapped_optimizer_state(
    role_name: str,
    opt: Any,
    live_sd: dict[str, Any],
    saved_sd: dict[str, Any],
    live_groups: list[tuple[list[int], list[str | None]]],
    saved_group_maps: list[dict[str, int]],
    target_to_source: dict[str, str],
    *,
    is_exact_unchanged: bool,
    prior_fully_matched: bool,
    target_device: Any,
    live_critic: Any = None,
) -> tuple[dict[str, Any], int, int]:
    """Construct a validated remapped optimizer state dict preserving new run hyperparams."""
    from .recipes import move_tensors

    remapped = copy.deepcopy(live_sd)
    remapped["state"] = {}
    saved_state = saved_sd.get("state") if isinstance(saved_sd.get("state"), dict) else {}

    matched_count = 0
    new_count = 0
    for g_idx, ((grp_pids, grp_names), old_map) in enumerate(zip(live_groups, saved_group_maps)):
        for new_pid, new_name in zip(grp_pids, grp_names):
            old_name = target_to_source.get(new_name) if new_name is not None else None
            old_pid = old_map.get(old_name) if old_name is not None else None
            if old_pid is not None:
                p_state = saved_state.get(old_pid)
                if p_state is None and str(old_pid) in saved_state:
                    p_state = saved_state[str(old_pid)]
                if isinstance(p_state, dict) and p_state:
                    remapped["state"][new_pid] = copy.deepcopy(p_state)
                matched_count += 1
            else:
                new_count += 1

    # Copy extra recipe keys (e.g. unified_v18_equil, regularizer) with architecture-sensitive resets.
    equil_key = _find_unified_equil_key(live_sd)
    for key in live_sd:
        if key in ("state", "param_groups"):
            continue
        if key == equil_key:
            meta = copy.deepcopy(saved_sd[key])
            if not is_exact_unchanged:
                if "prev_flip_sketch" in meta:
                    meta["prev_flip_sketch"] = None
                if role_name != "generator":
                    if "ema_flip_cos" in meta:
                        meta["ema_flip_cos"] = 0.0
                    if "critic_flip_gain" in meta:
                        meta["critic_flip_gain"] = 1.0
                if isinstance(meta.get("constraint_geometry"), dict) and "pending" in meta["constraint_geometry"]:
                    meta["constraint_geometry"]["pending"] = None
            if isinstance(meta.get("sampled_rows"), list) and not prior_fully_matched:
                meta["sampled_rows"] = [None for _ in meta["sampled_rows"]]
            remapped[key] = move_tensors(meta, target_device)
        elif key == "regularizer":
            reg = move_tensors(copy.deepcopy(saved_sd["regularizer"]), target_device)
            if not is_exact_unchanged and isinstance(reg, dict):
                rec = reg.get("record")
                if isinstance(rec, dict):
                    pkt_key = _find_unified_record_packet_key(rec)
                    if pkt_key is not None and isinstance(rec[pkt_key], dict):
                        pkt = rec[pkt_key]
                        if "margin_initialized" in pkt:
                            pkt["margin_initialized"] = False
                        if "grad_sq_initialized" in pkt:
                            pkt["grad_sq_initialized"] = False
                        if "ema_margin" in pkt:
                            pkt["ema_margin"] = 0.0
                        if "ema_grad_sq" in pkt:
                            pkt["ema_grad_sq"] = 0.0
                # Legacy anchor EMA critic state inside regularizer cannot load mismatched shapes.
                if reg.get("ema") is not None:
                    _sync_critic_anchor_from_live(opt, live_critic)
                    reg["ema"] = copy.deepcopy(opt.state_dict()["regularizer"]["ema"])
            remapped["regularizer"] = reg
        else:
            remapped[key] = move_tensors(copy.deepcopy(saved_sd[key]), target_device)

    return remapped, matched_count, new_count


def _transfer_optimizers(
    trainer: Any,
    source: dict[str, Any],
    *,
    optimizer_mode: str,
    target_to_source: dict[str, str],
    prior_fully_matched: bool,
    warnings_out: list[str],
) -> dict[str, Any]:
    """Remap or restore optimizer states according to ``optimizer_mode``."""
    import torch

    target_device = torch.device(getattr(trainer, "device", "cpu"))
    saved_optimizers = source.get("optimizers")
    saved_critic_names = source.get("critic_names") or ["discriminator"]

    # Map live optimizers by role name
    live_critics = getattr(trainer, "critic_optimizers", None)
    if not isinstance(live_critics, dict):
        opt_d = getattr(trainer, "opt_d", None)
        live_critics = {"discriminator": opt_d} if opt_d is not None else {}

    live_opts: list[tuple[str, Any]] = []
    if getattr(trainer, "opt_g", None) is not None:
        live_opts.append(("generator", trainer.opt_g))
    for cname, copt in live_critics.items():
        if copt is not None:
            live_opts.append((cname, copt))

    # Map saved optimizers by role name
    saved_by_role: dict[str, dict[str, Any]] = {}
    if isinstance(saved_optimizers, list) and saved_optimizers:
        saved_by_role["generator"] = saved_optimizers[0]
        for cname, sopt in zip(saved_critic_names, saved_optimizers[1:]):
            saved_by_role[cname] = sopt

    # Parameter identity lookup across live graph and prior
    param_id_to_name: dict[int, str] = {}
    for k, p in trainer.graph.named_parameters():
        param_id_to_name[id(p)] = f"graph.{k}"
    if getattr(trainer, "prior", None) is not None:
        for k, p in trainer.prior.named_parameters():
            param_id_to_name[id(p)] = f"prior.{k}"

    if optimizer_mode == "none" or not saved_by_role:
        note = None if optimizer_mode == "none" else "source checkpoint contains no optimizer states"
        if note:
            warnings_out.append(f"Optimizers: {note}; initialized fresh optimizers")
        for cname, copt in live_critics.items():
            live_mod = trainer.graph.models[cname] if cname in trainer.graph.models else None
            _sync_critic_anchor_from_live(copt, live_mod)
        details = {}
        for role_name, opt in live_opts:
            total = sum(len(g["params"]) for g in opt.param_groups)
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total,
                "total_params": total,
                "shared_record_seeded": False,
                "warning": note,
            }
        return {
            "requested_mode": optimizer_mode,
            "resolved_mode": "none",
            "details": details,
        }

    # Evaluate schema compatibility for each live optimizer
    compat_map: dict[str, tuple[bool, str | None]] = {}
    live_sds: dict[str, dict[str, Any]] = {}
    for role_name, opt in live_opts:
        lsd = opt.state_dict()
        live_sds[role_name] = lsd
        if role_name not in saved_by_role:
            compat_map[role_name] = (False, f"no saved optimizer for '{role_name}'")
        else:
            compat_map[role_name] = _optimizer_schema_compatible(lsd, saved_by_role[role_name])

    if optimizer_mode == "auto":
        resolved_mode = "matched" if any(ok for ok, _ in compat_map.values()) else "none"
    else:
        resolved_mode = optimizer_mode

    if resolved_mode == "none":
        for cname, copt in live_critics.items():
            live_mod = trainer.graph.models[cname] if cname in trainer.graph.models else None
            _sync_critic_anchor_from_live(copt, live_mod)
        details = {}
        for role_name, opt in live_opts:
            total = sum(len(g["params"]) for g in opt.param_groups)
            _, reason = compat_map[role_name]
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total,
                "total_params": total,
                "shared_record_seeded": False,
                "warning": reason,
            }
        return {
            "requested_mode": optimizer_mode,
            "resolved_mode": "none",
            "details": details,
        }

    # Restore critic optimizers BEFORE generator optimizer so opt_g's g_peak_ref
    # takes precedence on the shared UnifiedV18/UnifiedV17 record!
    ordered_roles = [item for item in live_opts if item[0] != "generator"]
    ordered_roles.extend(item for item in live_opts if item[0] == "generator")

    details: dict[str, dict[str, Any]] = {}
    restored_flags: dict[str, bool] = {}

    for role_name, opt in ordered_roles:
        live_sd = live_sds[role_name]
        live_groups = _live_optimizer_param_groups(opt, param_id_to_name)
        total_params = sum(len(pids) for pids, _ in live_groups)
        live_critic_mod = (
            trainer.graph.models[role_name]
            if role_name != "generator" and role_name in trainer.graph.models
            else None
        )

        is_compat, reason = compat_map[role_name]
        if not is_compat:
            if role_name != "generator":
                _sync_critic_anchor_from_live(opt, live_critic_mod)
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total_params,
                "total_params": total_params,
                "shared_record_seeded": False,
                "warning": reason,
            }
            restored_flags[role_name] = False
            continue

        saved_sd = saved_by_role[role_name]
        saved_group_maps = _saved_optimizer_group_names(role_name, saved_sd, source, saved_critic_names)
        if saved_group_maps is None or len(saved_group_maps) != len(live_groups):
            msg = f"cannot align saved parameter inventory for optimizer '{role_name}'; resetting optimizer"
            warnings_out.append(msg)
            if role_name != "generator":
                _sync_critic_anchor_from_live(opt, live_critic_mod)
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total_params,
                "total_params": total_params,
                "shared_record_seeded": False,
                "warning": msg,
            }
            restored_flags[role_name] = False
            continue

        saved_name_lists = [list(m.keys()) for m in saved_group_maps]
        is_exact_unchanged = True
        for (_, live_names), saved_names in zip(live_groups, saved_name_lists):
            if len(live_names) != len(saved_names):
                is_exact_unchanged = False
                break
            for ln, sn in zip(live_names, saved_names):
                if ln is None or target_to_source.get(ln) != sn:
                    is_exact_unchanged = False
                    break
            if not is_exact_unchanged:
                break

        if resolved_mode == "unchanged" and not is_exact_unchanged:
            if role_name != "generator":
                _sync_critic_anchor_from_live(opt, live_critic_mod)
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total_params,
                "total_params": total_params,
                "shared_record_seeded": False,
                "warning": None,
            }
            restored_flags[role_name] = False
            continue

        try:
            remapped, matched_cnt, new_cnt = _prepare_remapped_optimizer_state(
                role_name,
                opt,
                live_sd,
                saved_sd,
                live_groups,
                saved_group_maps,
                target_to_source,
                is_exact_unchanged=is_exact_unchanged,
                prior_fully_matched=prior_fully_matched,
                target_device=target_device,
                live_critic=live_critic_mod,
            )
            validate_fn = getattr(opt, "validate_state_dict", None)
            if callable(validate_fn):
                validate_fn(remapped)
            opt.load_state_dict(remapped)
            _normalize_loaded_optimizer_device(opt, target_device)
            details[role_name] = {
                "status": "restored" if is_exact_unchanged else "remapped",
                "matched_params": matched_cnt,
                "new_params": new_cnt,
                "total_params": total_params,
                "shared_record_seeded": False,
                "warning": None,
            }
            restored_flags[role_name] = True
        except Exception as exc:
            # Clean fallback to fresh optimizer state
            opt.state.clear()
            try:
                opt.load_state_dict(copy.deepcopy(live_sd))
            except Exception:
                pass
            if role_name != "generator":
                _sync_critic_anchor_from_live(opt, live_critic_mod)
            warn_msg = f"Optimizer '{role_name}' rejected remapped state ({type(exc).__name__}: {exc}); fell back to fresh state"
            warnings_out.append(warn_msg)
            details[role_name] = {
                "status": "reset",
                "matched_params": 0,
                "new_params": total_params,
                "total_params": total_params,
                "shared_record_seeded": False,
                "warning": warn_msg,
            }
            restored_flags[role_name] = False

    # Keep shared UnifiedV19/UnifiedV18/UnifiedV17 record consistent when opt_g was restored
    # but primary critic opt_d was reset (e.g. optimizer_mode='unchanged' or fallback).
    if restored_flags.get("generator") and not restored_flags.get("discriminator"):
        opt_d = live_critics.get("discriminator")
        if opt_d is not None:
            seeded = _seed_shared_unified_record_stats(opt_d, saved_by_role.get("discriminator"), target_device)
            if seeded:
                # Re-sync opt_g's g_peak_ref onto the seeded shared record
                live_record = getattr(opt_d, "record", None)
                opt_g = getattr(trainer, "opt_g", None)
                if live_record is not None and opt_g is not None and hasattr(opt_g, "_g_peak_ref"):
                    rec_mod = getattr(type(live_record), "__module__", "")
                    if hasattr(live_record, "_v22_g_peak_ref") or rec_mod.startswith("particlegan._unified_v22"):
                        live_record._v22_g_peak_ref = float(opt_g._g_peak_ref)
                        live_record._v22_g_peak_ref_t = None
                    elif hasattr(live_record, "_v21_g_peak_ref") or rec_mod.startswith("particlegan._unified_v21"):
                        live_record._v21_g_peak_ref = float(opt_g._g_peak_ref)
                        live_record._v21_g_peak_ref_t = None
                    elif hasattr(live_record, "_v20_g_peak_ref") or rec_mod.startswith("particlegan._unified_v20"):
                        live_record._v20_g_peak_ref = float(opt_g._g_peak_ref)
                        live_record._v20_g_peak_ref_t = None
                    elif hasattr(live_record, "_v19_g_peak_ref") or rec_mod.startswith("particlegan._unified_v19"):
                        live_record._v19_g_peak_ref = float(opt_g._g_peak_ref)
                        live_record._v19_g_peak_ref_t = None
                    elif hasattr(live_record, "_v18_g_peak_ref") or rec_mod.startswith("particlegan._unified_v18"):
                        live_record._v18_g_peak_ref = float(opt_g._g_peak_ref)
                        live_record._v18_g_peak_ref_t = None
                if "discriminator" in details:
                    details["discriminator"]["shared_record_seeded"] = True

    thermal_coordinator = getattr(trainer, "thermal_coordinator", None)
    if thermal_coordinator is not None and callable(getattr(thermal_coordinator, "synchronize", None)):
        thermal_coordinator.synchronize()

    # Keep deterministic key order matching live_opts
    ordered_details = {role_name: details[role_name] for role_name, _ in live_opts if role_name in details}
    return {
        "requested_mode": optimizer_mode,
        "resolved_mode": resolved_mode,
        "details": ordered_details,
    }


def apply_init_transfer(
    trainer: Any,
    source: dict[str, Any],
    *,
    optimizer_mode: str = "auto",
    ema_mode: str = "checkpoint",
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    strict_ambiguous: bool = False,
) -> dict[str, Any]:
    """Transfer weights, buffers, EMA, prior, and optimizer state from ``source`` into ``trainer``."""
    import torch

    optimizer_mode, ema_mode, strict_ambiguous, min_similarity = validate_init_options(
        optimizer_mode=optimizer_mode,
        ema_mode=ema_mode,
        strict_ambiguous=strict_ambiguous,
        min_similarity=min_similarity,
    )

    warnings_out: list[str] = []
    source_config = source.get("source_config") if isinstance(source.get("source_config"), dict) else {}
    source_components_cfg = (
        source_config.get("components") if isinstance(source_config.get("components"), dict) else {}
    )
    src_graph_sd = source.get("state_dict_graph") or {}
    src_graph_bufs = source.get("buffers_graph") or {}

    component_receipts: dict[str, dict[str, Any]] = {}
    target_to_source: dict[str, str] = {}
    total_matched_params = 0
    total_target_params = 0
    total_new_params = 0
    total_dropped_source_params = 0

    for comp_name, comp_module in trainer.graph.models.items():
        comp_sd = _extract_component_dict(src_graph_sd, comp_name)
        comp_bufs = _extract_component_dict(src_graph_bufs, comp_name)
        comp_spec = source_components_cfg.get(comp_name)
        comp_receipt, comp_map = _match_component(
            comp_name,
            comp_module,
            comp_sd,
            comp_bufs,
            source_spec=comp_spec,
            min_similarity=min_similarity,
            strict_ambiguous=strict_ambiguous,
            warnings_out=warnings_out,
        )
        component_receipts[comp_name] = comp_receipt
        for tgt_k, src_k in comp_map.items():
            target_to_source[f"graph.models.{comp_name}.{tgt_k}"] = f"graph.models.{comp_name}.{src_k}"
        total_matched_params += int(comp_receipt["matched_param_count"])
        total_target_params += int(comp_receipt["total_target_param_count"])
        total_new_params += int(comp_receipt["new_param_count"])
        total_dropped_source_params += int(comp_receipt["dropped_source_param_count"])

    # Account for source components not present in the target graph
    source_comp_names = sorted({
        k.split(".", 2)[1]
        for k in src_graph_sd
        if isinstance(k, str) and k.startswith("models.") and len(k.split(".", 2)) >= 3
    })
    dropped_source_components: list[dict[str, Any]] = []
    for src_comp in source_comp_names:
        if src_comp not in trainer.graph.models:
            comp_sd = _extract_component_dict(src_graph_sd, src_comp)
            comp_bufs = _extract_component_dict(src_graph_bufs, src_comp)
            dropped_cnt = sum(
                int(v.numel())
                for k, v in comp_sd.items()
                if isinstance(v, torch.Tensor) and k not in comp_bufs
            )
            total_dropped_source_params += dropped_cnt
            dropped_source_components.append({"name": src_comp, "param_count": dropped_cnt})

    if total_matched_params == 0:
        raise ValueError(
            "Weight transfer matched 0 parameters across the entire model graph; "
            "verify that --init-from points to a compatible checkpoint"
        )

    # EMA graph handling
    ema_graph = getattr(trainer, "ema_graph", None)
    ema_matched_params = 0
    ema_synced_new_params = 0
    ema_applied_from = "none"
    if ema_graph is not None:
        # Always start by copying live weights/buffers so any newly added layers start with ema == live.
        _copy_module_state_in_place(ema_graph, trainer.graph)
        src_ema_sd = source.get("state_dict_ema_graph")
        src_ema_bufs = source.get("buffers_ema_graph") or {}
        if ema_mode == "checkpoint" and isinstance(src_ema_sd, dict) and src_ema_sd:
            ema_applied_from = "checkpoint"
            for comp_name, ema_comp in ema_graph.models.items():
                comp_sd = _extract_component_dict(src_ema_sd, comp_name)
                comp_bufs = _extract_component_dict(src_ema_bufs, comp_name)
                if not comp_sd and not comp_bufs:
                    ema_synced_new_params += sum(int(p.numel()) for p in ema_comp.parameters())
                    continue
                comp_spec = source_components_cfg.get(comp_name)
                ema_comp_receipt, _ = _match_component(
                    comp_name,
                    ema_comp,
                    comp_sd,
                    comp_bufs,
                    source_spec=comp_spec,
                    min_similarity=min_similarity,
                    strict_ambiguous=strict_ambiguous,
                    warnings_out=[],
                )
                ema_matched_params += int(ema_comp_receipt["matched_param_count"])
                ema_synced_new_params += int(ema_comp_receipt["new_param_count"])
        else:
            ema_applied_from = "live"
            ema_synced_new_params = total_target_params
            if ema_mode == "checkpoint" and not src_ema_sd:
                warnings_out.append("EMA: source checkpoint had no EMA weights; copied live transferred weights to ema_graph")

    # Prior, EMA prior, and prior regularizer
    prior_receipt, prior_key_map, prior_fully_matched = _transfer_prior(
        trainer, source, ema_mode=ema_mode, warnings_out=warnings_out
    )
    target_to_source.update(prior_key_map)

    # Optimizer state remapping / restoration
    opt_receipt = _transfer_optimizers(
        trainer,
        source,
        optimizer_mode=optimizer_mode,
        target_to_source=target_to_source,
        prior_fully_matched=prior_fully_matched,
        warnings_out=warnings_out,
    )

    components_summary = {
        name: {
            "matched_param_count": int(r["matched_param_count"]),
            "total_target_param_count": int(r["total_target_param_count"]),
            "new_param_count": int(r["new_param_count"]),
            "dropped_source_param_count": int(r["dropped_source_param_count"]),
            "backend": r.get("backend", "exact"),
            "source_plan_used": bool(r.get("source_plan_used", False)),
        }
        for name, r in component_receipts.items()
    }

    receipt = {
        "schema_version": INIT_TRANSFER_SCHEMA,
        "source": {
            "checkpoint_path": str(source["checkpoint_path"]),
            "source_kind": str(source["source_kind"]),
            "source_run_id": source.get("source_run_id"),
            "source_slug": source.get("source_slug"),
            "source_step": source.get("source_step"),
            "source_state_sha256": str(source["source_state_sha256"]),
        },
        "options": {
            "optimizer_mode": optimizer_mode,
            "resolved_optimizer_mode": opt_receipt["resolved_mode"],
            "ema_mode": ema_mode,
            "min_similarity": min_similarity,
            "strict_ambiguous": strict_ambiguous,
        },
        "components": component_receipts,
        "dropped_source_components": dropped_source_components,
        "prior": prior_receipt,
        "ema": {
            "mode": ema_mode,
            "applied_from": ema_applied_from,
            "matched_param_count": ema_matched_params,
            "synced_new_param_count": ema_synced_new_params,
        },
        "optimizers": opt_receipt,
        "warnings": warnings_out,
        "summary": {
            "matched_param_count": total_matched_params,
            "total_target_param_count": total_target_params,
            "new_param_count": total_new_params,
            "dropped_source_param_count": total_dropped_source_params,
            "matched_fraction": (
                float(total_matched_params) / float(total_target_params) if total_target_params > 0 else 0.0
            ),
            "components": components_summary,
        },
    }
    return receipt


def compact_init_summary(receipt: dict[str, Any]) -> dict[str, Any]:
    """Return a bounded (<2 KiB) summary safe for ``manifest.json`` and ``events.jsonl``."""
    src = receipt.get("source") or {}
    summary = receipt.get("summary") or {}
    opts = receipt.get("optimizers") or {}
    opt_brief = {
        name: {
            "status": info.get("status"),
            "matched_params": info.get("matched_params", 0),
            "total_params": info.get("total_params", 0),
            "shared_record_seeded": bool(info.get("shared_record_seeded", False)),
        }
        for name, info in (opts.get("details") or {}).items()
    }
    return {
        "source_slug": src.get("source_slug"),
        "source_step": src.get("source_step"),
        "source_kind": src.get("source_kind"),
        "checkpoint_path": src.get("checkpoint_path"),
        "matched_param_count": summary.get("matched_param_count", 0),
        "total_target_param_count": summary.get("total_target_param_count", 0),
        "new_param_count": summary.get("new_param_count", 0),
        "dropped_source_param_count": summary.get("dropped_source_param_count", 0),
        "components": summary.get("components") or {},
        "optimizer_mode": opts.get("resolved_mode", (receipt.get("options") or {}).get("resolved_optimizer_mode", "none")),
        "optimizers": opt_brief,
        "ema_applied_from": (receipt.get("ema") or {}).get("applied_from", "live"),
    }


def format_init_transfer_summary(receipt_or_summary: dict[str, Any]) -> str:
    """Format a concise 3–5 line weight-transfer summary for CLI launch output."""
    if "summary" in receipt_or_summary and "source" in receipt_or_summary:
        data = compact_init_summary(receipt_or_summary)
    else:
        data = receipt_or_summary

    src_label = data.get("source_slug") or Path(str(data.get("checkpoint_path") or "checkpoint")).name
    step = data.get("source_step")
    step_str = f"step {step:,}" if isinstance(step, int) else "step ?"
    kind = data.get("source_kind") or "checkpoint"
    lines = [f"Init transfer:  from {src_label} ({step_str}, {kind})"]

    comps = data.get("components") or {}
    comp_items = list(comps.items())
    if len(comp_items) <= 3:
        for name, stats in comp_items:
            matched = int(stats.get("matched_param_count", 0))
            total = int(stats.get("total_target_param_count", 0))
            new_p = int(stats.get("new_param_count", 0))
            dropped = int(stats.get("dropped_source_param_count", 0))
            pct = (100.0 * matched / total) if total > 0 else 0.0
            extras = []
            if new_p > 0:
                extras.append(f"+{new_p:,} new")
            if dropped > 0:
                extras.append(f"-{dropped:,} dropped")
            extra_str = f"; {', '.join(extras)}" if extras else ""
            lines.append(f"  {name + ':':<14}{matched:,} / {total:,} params matched ({pct:.1f}%{extra_str})")
    else:
        parts = []
        for name, stats in comp_items:
            matched = int(stats.get("matched_param_count", 0))
            total = int(stats.get("total_target_param_count", 0))
            pct = (100.0 * matched / total) if total > 0 else 0.0
            parts.append(f"{name} {matched:,}/{total:,} ({pct:.0f}%)")
        lines.append("  components:   " + ", ".join(parts))

    opt_mode = data.get("optimizer_mode", "none")
    opt_details = data.get("optimizers") or {}
    opt_parts = []
    for name, info in opt_details.items():
        st = info.get("status", "reset")
        if st == "remapped":
            opt_parts.append(f"{name}: remapped {info.get('matched_params', 0)}/{info.get('total_params', 0)}")
        elif st == "reset" and info.get("shared_record_seeded"):
            opt_parts.append(f"{name}: reset (record seeded)")
        else:
            opt_parts.append(f"{name}: {st}")
    opt_str = f"{opt_mode} ({', '.join(opt_parts)})" if opt_parts else str(opt_mode)
    ema_str = data.get("ema_applied_from", "live")
    lines.append(f"  optimizers:   {opt_str} · ema: {ema_str}")
    return "\n".join(lines)
