#!/usr/bin/env python3
"""Reproducible dual-GPU diagnostic benchmark for HyperGAN federated training.

Compares fixed-initialization single-GPU training against real separate-process
loopback-TCP federated training across merge rules at equal ``effective_steps``.
Never performs seed sweeps: every mode runs from the exact same initialization
seed and resolved model recipe (verified via ``config_sha256``).

Default workload:
    CIFAR-10 with frozen DINOv3 ViT-S/16 backbone + ``particlegan:unified_v18``
    (extending ``examples/cifar10-pure-transformer-dinov3-nonorm.toml``).

Quick offline / CI smoke (no dataset or pretrained weights downloads):
    python scripts/benchmark_federated_2gpu.py --synthetic --devices cpu,cpu --plan

Inspect full dual-GPU plan without allocating GPUs or writing output:
    python scripts/benchmark_federated_2gpu.py --plan

Run bounded dual-GPU comparison (VRAM-headroom guarded):
    python scripts/benchmark_federated_2gpu.py --output reports/federated-2gpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_CONFIG = REPO_ROOT / "examples" / "cifar10-pure-transformer-dinov3-nonorm.toml"
DEFAULT_PRESET = "particlegan:unified_v18"
DEFAULT_MODES = "single_gpu,delta_sgd,weight_average,delayed_nesterov"
DEFAULT_OUTPUT = "reports/federated-2gpu-benchmark"

MODE_ALIASES: dict[str, tuple[str, str | None]] = {
    "single_gpu": ("single_gpu", None),
    "baseline": ("single_gpu", None),
    "delta_sgd": ("federated_delta_sgd", "delta_sgd"),
    "federated_delta_sgd": ("federated_delta_sgd", "delta_sgd"),
    "weight_average": ("federated_weight_average", "weight_average"),
    "federated_weight_average": ("federated_weight_average", "weight_average"),
    "delayed_nesterov": ("federated_delayed_nesterov", "delayed_nesterov"),
    "federated_delayed_nesterov": ("federated_delayed_nesterov", "delayed_nesterov"),
    "quorum_diloco": ("federated_quorum_diloco", "quorum_diloco"),
    "federated_quorum_diloco": ("federated_quorum_diloco", "quorum_diloco"),
}

STALENESS_CHOICES = ("constant", "polynomial", "hinge")
OPT_SYNC_CHOICES = ("merge", "master", "local")
WIRE_DTYPE_CHOICES = ("float32", "bfloat16", "float16")


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return val


def _positive_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite positive float")
    return val


def _non_negative_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise argparse.ArgumentTypeError("must be a finite non-negative float")
    return val


def _parse_modes(raw: str) -> list[tuple[str, str | None]]:
    selected: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token not in MODE_ALIASES:
            valid = sorted({"single_gpu", "delta_sgd", "weight_average", "delayed_nesterov", "quorum_diloco"})
            raise ValueError(f"Unknown benchmark mode {part!r}; expected comma-separated subset of {valid}")
        canonical, rule = MODE_ALIASES[token]
        if canonical in seen:
            raise ValueError(f"Duplicate benchmark mode {canonical!r}")
        seen.add(canonical)
        selected.append((canonical, rule))
    if not selected:
        raise ValueError("At least one benchmark mode must be selected")
    return selected


def _normalize_device_token(token: str) -> str:
    cleaned = token.strip().lower()
    if not cleaned:
        raise ValueError("Empty device token in --devices")
    if cleaned == "cpu":
        return "cpu"
    for prefix in ("cuda:", "gpu"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    if not cleaned.isdigit():
        raise ValueError(f"Invalid device token {token!r}; expected GPU index (e.g. '0') or 'cpu'")
    return str(int(cleaned))


def _parse_devices(raw: str, *, need_federated: bool) -> tuple[tuple[str, ...], bool]:
    """Parse ``--devices`` into federated islands tuple and ``is_cpu`` flag.

    Examples:
        ``"0,1"``     -> ``(("0", "1"), False)``
        ``"0,1;2,3"`` -> ``(("0,1", "2,3"), False)``
        ``"cpu,cpu"`` -> ``(("cpu", "cpu"), True)``
        ``"cpu;cpu"`` -> ``(("cpu", "cpu"), True)``
    """
    text = raw.strip()
    if not text:
        raise ValueError("--devices cannot be empty")
    if ";" in text:
        islands: list[str] = []
        for entry in text.split(";"):
            sub_tokens = [_normalize_device_token(tok) for tok in entry.split(",")]
            if any(t == "cpu" for t in sub_tokens) and any(t != "cpu" for t in sub_tokens):
                raise ValueError(f"Cannot mix 'cpu' and GPU indices within an island: {entry!r}")
            if all(t != "cpu" for t in sub_tokens) and len(set(sub_tokens)) != len(sub_tokens):
                raise ValueError(f"Duplicate GPU device within the same island: {entry!r}")
            islands.append(",".join(sub_tokens))
    else:
        islands = [_normalize_device_token(tok) for tok in text.split(",")]

    all_tokens = [tok for isl in islands for tok in isl.split(",")]
    has_cpu = any(t == "cpu" for t in all_tokens)
    has_gpu = any(t != "cpu" for t in all_tokens)
    if has_cpu and has_gpu:
        raise ValueError(f"Cannot mix 'cpu' and CUDA devices across --devices={raw!r}")
    if need_federated and len(islands) < 2:
        raise ValueError(
            f"Federated modes require at least 2 islands in --devices (got {raw!r}); "
            "pass e.g. --devices 0,1 or --devices cpu,cpu"
        )
    return tuple(islands), has_cpu


def _unique_gpu_indices(islands: tuple[str, ...]) -> list[int]:
    seen: list[int] = []
    for isl in islands:
        for tok in isl.split(","):
            if tok != "cpu":
                idx = int(tok)
                if idx not in seen:
                    seen.append(idx)
    return seen


def _resolve_base_config(config_arg: str | None) -> Path:
    if config_arg is None:
        path = DEFAULT_BASE_CONFIG
    else:
        candidate = Path(config_arg)
        path = candidate if candidate.is_file() else (REPO_ROOT / candidate)
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Base model config not found: {resolved}")
    return resolved


def _extract_cifar10_root(base_config_path: Path) -> str:
    try:
        parsed = tomllib.loads(base_config_path.read_text(encoding="utf-8"))
        data_args = (parsed.get("data") or {}).get("args") or {}
        if isinstance(data_args, dict) and isinstance(data_args.get("root"), str):
            return data_args["root"]
    except Exception:
        pass
    return "~/.hypergan/cache/cifar10"


def build_benchmark_model_toml(
    *,
    synthetic: bool,
    base_config: Path | None,
    preset: str,
    steps: int,
    seed: int,
    is_cpu: bool,
    batch_size: int | None,
) -> str:
    """Render the fixed-initialization ``hypergan-model/1`` TOML shared by all modes."""
    device_str = "cpu" if is_cpu else "cuda"
    metrics_every = max(1, min(10, steps))

    if synthetic:
        eff_batch = 32 if batch_size is None else batch_size
        return (
            "# Auto-generated offline synthetic federated benchmark config.\n"
            "# Exercises frozen backbone exclusion (trainable = false) and learned particle prior.\n"
            'format = "hypergan-model/1"\n'
            'name = "federated-2gpu-synthetic-smoke"\n'
            f"defaults = {json.dumps(preset)}\n\n"
            "[data]\n"
            'builtin = "gaussian_grid"\n'
            "args = { side = 10, noise = 0.015 }\n\n"
            "[prior]\n"
            'kind = "particles"\n'
            "z_dim = 8\n"
            "num_particles = 256\n"
            f"initialization_seed = {seed + 2}\n\n"
            "[networks.generator]\n"
            'role = "generator"\n'
            'inputs = { x = "latent" }\n'
            'input_shape = ["B", 8]\n'
            'output_shape = ["B", 2]\n'
            'source = """\n'
            "linear(64)\n"
            "leaky_relu(0.2)\n"
            "linear(64)\n"
            "leaky_relu(0.2)\n"
            "linear(2)\n"
            '"""\n\n'
            "[networks.frozen_backbone]\n"
            'role = "auxiliary"\n'
            "trainable = false\n"
            'inputs = { x = "generated" }\n'
            'input_shape = ["B", 2]\n'
            'output_shape = ["B", 32]\n'
            'source = """\n'
            "linear(32)\n"
            "leaky_relu(0.2)\n"
            "linear(32)\n"
            '"""\n\n'
            "[networks.frozen_target]\n"
            'role = "auxiliary"\n'
            'reuse = "frozen_backbone"\n'
            "freeze_parameters = true\n"
            'inputs = { x = "batch.real" }\n\n'
            "[networks.discriminator]\n"
            'role = "critic"\n'
            'inputs = { x = "candidate" }\n'
            'input_shape = ["B", 2]\n'
            'output_shape = ["B", 1]\n'
            'source = """\n'
            "linear(64)\n"
            "leaky_relu(0.2)\n"
            "linear(64)\n"
            "leaky_relu(0.2)\n"
            "linear(1)\n"
            '"""\n\n'
            "[[losses]]\n"
            'type = "adversarial"\n'
            'critic = "discriminator"\n'
            "weight = 1.0\n"
            "penalty = 1.0\n\n"
            "[[losses]]\n"
            'type = "prior"\n'
            "weight = 1.0\n\n"
            "[[losses]]\n"
            'type = "objective"\n'
            'id = "frozen_feat_l2"\n'
            'fn = "mse"\n'
            "weight = 0.01\n"
            'input = "frozen_backbone"\n'
            'target = "frozen_target"\n\n'
            "[train]\n"
            f"steps = {steps}\n"
            f"batch_size = {eff_batch}\n"
            f"seed = {seed}\n"
            f"device = {json.dumps(device_str)}\n"
            'precision = "float32"\n'
            "ema = 0.995\n\n"
            "[metrics]\n"
            'preset = "standard"\n'
            f"every_steps = {metrics_every}\n\n"
            "[checkpoints]\n"
            "keep_last = 2\n"
            'export_bundle = "never"\n'
        )

    assert base_config is not None
    lines = [
        "# Auto-generated fixed-initialization federated benchmark model config.",
        "# Inherits architecture/data from base config and pins preset + fixed seed.",
        'format = "hypergan-model/1"',
        'name = "federated-2gpu-benchmark"',
        f"extends = {json.dumps(base_config.as_posix())}",
        f"defaults = {json.dumps(preset)}",
        "",
        "[train]",
        f"steps = {steps}",
        f"seed = {seed}",
        f"device = {json.dumps(device_str)}",
    ]
    if batch_size is not None:
        lines.append(f"batch_size = {batch_size}")
    lines.extend(
        [
            "",
            "[metrics]",
            'preset = "standard"',
            f"every_steps = {metrics_every}",
            "",
            "[checkpoints]",
            "keep_last = 2",
            'export_bundle = "never"',
            "",
        ]
    )
    return "\n".join(lines)


def _build_mode_command(
    *,
    python_exe: str,
    model_toml: Path,
    run_dir: Path,
    mode_name: str,
    merge_rule: str | None,
    islands: tuple[str, ...],
    is_cpu: bool,
    steps: int,
    warmup: int,
    sync_every: int,
    stagger: int,
    cooldown: int,
    outer_lr: float,
    outer_momentum: float,
    mix_alpha: float,
    staleness: str,
    opt_sync: str,
    wire_dtype: str,
    max_delta_norm: float,
    quorum: int,
) -> tuple[list[str], dict[str, str]]:
    progress_every = max(1, min(50, steps))
    cmd = [
        python_exe,
        "-m",
        "hypergan",
        "train",
        str(model_toml),
        "--run-dir",
        str(run_dir),
        "--steps",
        str(steps),
        "--checkpoint-every",
        str(steps),
        "--progress-every",
        str(progress_every),
        "--no-server",
        "--no-previews",
    ]
    env_overrides: dict[str, str] = {}

    if merge_rule is None:
        if is_cpu:
            cmd.extend(["--devices", "cpu"])
        else:
            primary_gpu = islands[0].split(",")[0]
            env_overrides["CUDA_VISIBLE_DEVICES"] = primary_gpu
            cmd.extend(["--devices", "0"])
        return cmd, env_overrides

    if not is_cpu:
        flat_devices = ",".join(tok for isl in islands for tok in isl.split(","))
        cmd.extend(["--devices", flat_devices])
    cmd.extend(
        [
            "--federated",
            "local",
            "--fed-islands",
            ";".join(islands),
            "--fed-merge",
            merge_rule,
            "--fed-warmup",
            str(warmup),
            "--fed-sync-every",
            str(sync_every),
            "--fed-stagger",
            str(stagger),
            "--fed-cooldown",
            str(cooldown),
            "--fed-stop-on",
            "effective_steps",
            "--fed-staleness",
            staleness,
            "--fed-opt-sync",
            opt_sync,
            "--fed-wire-dtype",
            wire_dtype,
        ]
    )
    if merge_rule in ("delta_sgd", "delayed_nesterov", "quorum_diloco"):
        cmd.extend(["--fed-outer-lr", str(outer_lr)])
    if merge_rule in ("delayed_nesterov", "quorum_diloco"):
        cmd.extend(["--fed-outer-momentum", str(outer_momentum)])
    if merge_rule == "weight_average":
        cmd.extend(["--fed-mix-alpha", str(mix_alpha)])
    if merge_rule == "quorum_diloco":
        cmd.extend(["--fed-quorum", str(quorum)])
    if max_delta_norm > 0.0:
        cmd.extend(["--fed-max-delta-norm", str(max_delta_norm)])

    return cmd, env_overrides


def _build_fid_commands(
    *,
    python_exe: str,
    run_dir: Path,
    primary_gpu: str,
    is_cpu: bool,
    fid_samples: int,
    fid_batch_size: int,
    fid_seed: int,
    cifar10_root: str,
) -> tuple[list[str], list[str], dict[str, str], Path, Path]:
    bundle_path = run_dir / "eval_ema_bundle.pt"
    receipt_path = run_dir / "fid_receipt.json"
    export_cmd = [
        python_exe,
        "-m",
        "hypergan",
        "export",
        str(run_dir),
        "--checkpoint",
        "latest",
        "--format",
        "bundle",
        "-o",
        str(bundle_path),
        "--device",
        "cpu",
    ]
    eval_device = "cpu" if is_cpu else "cuda:0"
    eval_env = {} if is_cpu else {"CUDA_VISIBLE_DEVICES": primary_gpu}
    eval_cmd = [
        python_exe,
        "-m",
        "hypergan.image_metrics",
        str(bundle_path),
        "--metrics",
        "inception_fid",
        "--samples",
        str(fid_samples),
        "--batch-size",
        str(fid_batch_size),
        "--seed",
        str(fid_seed),
        "--device",
        eval_device,
        "--cifar10-root",
        cifar10_root,
        "--output",
        str(receipt_path),
    ]
    return export_cmd, eval_cmd, eval_env, bundle_path, receipt_path


def check_gpu_vram_headroom(
    gpu_indices: list[int],
    *,
    min_free_gib: float,
    allow_low_vram: bool,
) -> list[dict[str, Any]]:
    """Query free/total VRAM via ``torch.cuda.mem_get_info`` before launching jobs."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --devices cpu,cpu --synthetic for CPU smoke runs")
    device_count = torch.cuda.device_count()
    reports: list[dict[str, Any]] = []
    insufficient: list[str] = []

    for idx in gpu_indices:
        if idx < 0 or idx >= device_count:
            raise ValueError(f"Requested GPU {idx} out of range (visible device_count={device_count})")
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        used_bytes = max(0, total_bytes - free_bytes)
        free_gib = free_bytes / (1024 ** 3)
        used_gib = used_bytes / (1024 ** 3)
        total_gib = total_bytes / (1024 ** 3)
        ok = free_gib >= min_free_gib
        name = torch.cuda.get_device_name(idx)
        reports.append(
            {
                "device": idx,
                "name": name,
                "free_bytes": int(free_bytes),
                "used_bytes": int(used_bytes),
                "total_bytes": int(total_bytes),
                "free_gib": round(free_gib, 3),
                "used_gib": round(used_gib, 3),
                "total_gib": round(total_gib, 3),
                "min_required_gib": round(min_free_gib, 3),
                "headroom_ok": ok,
            }
        )
        if not ok:
            insufficient.append(
                f"GPU {idx} ({name}): {free_gib:.2f} GiB free / {total_gib:.2f} GiB total "
                f"(used {used_gib:.2f} GiB by concurrent processes; need >= {min_free_gib:.2f} GiB)"
            )

    if insufficient and not allow_low_vram:
        raise RuntimeError(
            "Insufficient free GPU VRAM headroom (pass --allow-low-vram or lower --min-free-vram-gib to override):\n"
            + "\n".join(f"  - {line}" for line in insufficient)
        )
    return reports


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _first_not_none(*values: Any) -> Any:
    for val in values:
        if val is not None:
            return val
    return None


def _parse_events_jsonl(events_path: Path) -> dict[str, Any]:
    """Scan ``events.jsonl`` for loss finiteness and staleness distribution."""
    loss_keys = ("loss/d_total", "loss/g_total", "loss/prior_regularizer")
    last_losses: dict[str, float | None] = {k: None for k in loss_keys}
    non_finite_events: list[str] = []
    staleness_samples: list[float] = []
    prev_syncs = 0
    latest_fed: dict[str, float] = {}

    if not events_path.is_file():
        return {
            "last_losses": last_losses,
            "all_losses_finite": True,
            "non_finite_events": non_finite_events,
            "staleness_samples": staleness_samples,
            "latest_fed": latest_fed,
        }

    with events_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            metrics = rec.get("metrics")
            if not isinstance(metrics, dict):
                continue
            step = rec.get("step", line_no)
            for lk in loss_keys:
                if lk in metrics and metrics[lk] is not None:
                    val = _as_finite_float(metrics[lk])
                    if val is None:
                        non_finite_events.append(f"step={step}:{lk}={metrics[lk]!r}")
                    else:
                        last_losses[lk] = val
            for mk, mv in metrics.items():
                if isinstance(mk, str) and mk.startswith("federated/"):
                    fv = _as_finite_float(mv)
                    if fv is not None:
                        latest_fed[mk] = fv
            cur_syncs = _as_int(metrics.get("federated/syncs"))
            cur_stale = _as_finite_float(metrics.get("federated/staleness"))
            if cur_syncs is not None and cur_syncs > prev_syncs and cur_stale is not None:
                staleness_samples.append(cur_stale)
                prev_syncs = cur_syncs

    return {
        "last_losses": last_losses,
        "all_losses_finite": len(non_finite_events) == 0,
        "non_finite_events": non_finite_events,
        "staleness_samples": staleness_samples,
        "latest_fed": latest_fed,
    }


def _collect_worker_receipts(run_dir: Path) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    workers_root = run_dir / "federated-workers"
    if not workers_root.is_dir():
        return receipts
    for path in sorted(workers_root.glob("worker-*/worker_receipt.json")):
        data = _read_json_if_exists(path)
        if data is not None:
            receipts.append({"path": str(path), **data})
    return receipts


def parse_run_metrics(
    *,
    mode_name: str,
    merge_rule: str | None,
    run_dir: Path,
    wall_seconds: float,
    target_steps: int,
    expect_frozen: bool,
    fid_value: float | None = None,
) -> dict[str, Any]:
    """Parse HyperGAN run artifacts and assert finite losses + zero frozen wire bytes."""
    manifest = _read_json_if_exists(run_dir / "manifest.json") or {}
    summary = _read_json_if_exists(run_dir / "summary.json") or {}
    fed_doc = _read_json_if_exists(run_dir / "federated.json") or {}
    manifest_fed = manifest.get("federated") if isinstance(manifest.get("federated"), dict) else {}
    latest = summary.get("latest") if isinstance(summary.get("latest"), dict) else {}
    events_info = _parse_events_jsonl(run_dir / "events.jsonl")
    worker_receipts = _collect_worker_receipts(run_dir)

    status = str(summary.get("status") or manifest.get("status") or "unknown")
    config_sha256 = manifest.get("config_sha256") or fed_doc.get("config_sha256")
    master_steps = _first_not_none(_as_int(summary.get("step")), _as_int(manifest.get("steps")), 0)

    d_loss = _first_not_none(_as_finite_float(latest.get("loss/d_total")), events_info["last_losses"].get("loss/d_total"))
    g_loss = _first_not_none(_as_finite_float(latest.get("loss/g_total")), events_info["last_losses"].get("loss/g_total"))
    prior_loss = _first_not_none(
        _as_finite_float(latest.get("loss/prior_regularizer")),
        events_info["last_losses"].get("loss/prior_regularizer"),
    )

    losses_finite = (
        events_info["all_losses_finite"]
        and d_loss is not None
        and g_loss is not None
        and (prior_loss is None or math.isfinite(prior_loss))
    )

    is_federated = merge_rule is not None
    if is_federated:
        effective_steps = _first_not_none(
            _as_int(manifest_fed.get("effective_steps")),
            _as_int(fed_doc.get("effective_steps")),
            _as_int(latest.get("federated/effective_steps")),
            _as_int(events_info["latest_fed"].get("federated/effective_steps")),
        )
        merged_worker_steps = _first_not_none(
            _as_int(manifest_fed.get("merged_worker_steps")),
            _as_int(fed_doc.get("merged_worker_steps")),
            _as_int(latest.get("federated/merged_worker_steps")),
            _as_int(events_info["latest_fed"].get("federated/merged_worker_steps")),
            0,
        )
        if effective_steps is None:
            effective_steps = master_steps + merged_worker_steps

        sync_count = _first_not_none(
            _as_int(manifest_fed.get("syncs")),
            _as_int(manifest_fed.get("sync_count")),
            _as_int(fed_doc.get("syncs")),
            _as_int(fed_doc.get("sync_count")),
            _as_int(latest.get("federated/syncs")),
            _as_int(events_info["latest_fed"].get("federated/syncs")),
        )
        if sync_count is None:
            sync_count = sum(
                _first_not_none(_as_int(w.get("sync_count")), _as_int(w.get("syncs")), 0)
                for w in worker_receipts
            )

        rejected_syncs = _first_not_none(
            _as_int(manifest_fed.get("rejected")),
            _as_int(fed_doc.get("rejected")),
            _as_int(latest.get("federated/rejected")),
            _as_int(events_info["latest_fed"].get("federated/rejected")),
            0,
        )

        # Staleness statistics (preserve valid 0.0 values)
        mean_staleness = _first_not_none(
            _as_finite_float(manifest_fed.get("mean_staleness")),
            _as_finite_float(fed_doc.get("mean_staleness")),
        )
        max_staleness = _first_not_none(
            _as_finite_float(manifest_fed.get("max_staleness")),
            _as_finite_float(fed_doc.get("max_staleness")),
        )
        samples = events_info["staleness_samples"]
        if mean_staleness is None:
            if samples:
                mean_staleness = sum(samples) / len(samples)
            else:
                mean_staleness = _first_not_none(
                    _as_finite_float(latest.get("federated/staleness")),
                    _as_finite_float(events_info["latest_fed"].get("federated/staleness")),
                )
        if max_staleness is None:
            if samples:
                max_staleness = max(samples)
            else:
                max_staleness = mean_staleness

        # Wire traffic (MB in / out from master's perspective; preserve valid 0.0 values)
        wire_mb_in = _first_not_none(
            _as_finite_float(manifest_fed.get("wire_mb_in")),
            _as_finite_float(fed_doc.get("wire_mb_in")),
            _as_finite_float(latest.get("federated/wire_mb_in")),
            _as_finite_float(events_info["latest_fed"].get("federated/wire_mb_in")),
        )
        wire_mb_out = _first_not_none(
            _as_finite_float(manifest_fed.get("wire_mb_out")),
            _as_finite_float(fed_doc.get("wire_mb_out")),
            _as_finite_float(latest.get("federated/wire_mb_out")),
            _as_finite_float(events_info["latest_fed"].get("federated/wire_mb_out")),
        )
        if wire_mb_in is None and worker_receipts:
            total_worker_sent = sum(_first_not_none(_as_int(w.get("bytes_sent")), 0) for w in worker_receipts)
            wire_mb_in = total_worker_sent / (1024 ** 2)
        if wire_mb_out is None and worker_receipts:
            total_worker_recv = sum(_first_not_none(_as_int(w.get("bytes_received")), 0) for w in worker_receipts)
            wire_mb_out = total_worker_recv / (1024 ** 2)

        excluded_frozen_bytes = _first_not_none(
            _as_int(fed_doc.get("excluded_frozen_bytes")),
            _as_int(manifest_fed.get("excluded_frozen_bytes")),
            max(
                (_first_not_none(_as_int(w.get("excluded_frozen_bytes")), 0) for w in worker_receipts),
                default=0,
            ),
        )
        trainable_bytes = _first_not_none(
            _as_int(fed_doc.get("trainable_bytes")),
            _as_int(manifest_fed.get("trainable_bytes")),
            0,
        )
        frozen_bytes_transmitted = (
            _first_not_none(_as_int(fed_doc.get("frozen_bytes_transmitted")), 0)
            + _first_not_none(_as_int(manifest_fed.get("frozen_bytes_transmitted")), 0)
            + sum(
                _first_not_none(
                    _as_int(w.get("frozen_bytes_sent")),
                    _as_int(w.get("frozen_bytes_transmitted")),
                    0,
                )
                for w in worker_receipts
            )
        )
        frozen_param_count = _first_not_none(
            _as_int(fed_doc.get("frozen_param_count")),
            _as_int(manifest_fed.get("frozen_param_count")),
            0,
        )
        zero_frozen_bytes_ok = (frozen_bytes_transmitted == 0) and (
            (not expect_frozen and frozen_param_count == 0) or excluded_frozen_bytes > 0
        )
    else:
        effective_steps = master_steps if master_steps > 0 else target_steps
        merged_worker_steps = 0
        sync_count = 0
        rejected_syncs = 0
        mean_staleness = None
        max_staleness = None
        wire_mb_in = 0.0
        wire_mb_out = 0.0
        excluded_frozen_bytes = 0
        trainable_bytes = 0
        frozen_bytes_transmitted = 0
        zero_frozen_bytes_ok = True

    effective_steps_per_sec = (effective_steps / wall_seconds) if wall_seconds > 0 else 0.0

    return {
        "mode": mode_name,
        "merge_rule": merge_rule,
        "run_dir": str(run_dir),
        "status": status,
        "config_sha256": config_sha256,
        "master_steps": master_steps,
        "merged_worker_steps": merged_worker_steps,
        "effective_steps": effective_steps,
        "wall_seconds": round(wall_seconds, 4),
        "effective_steps_per_sec": round(effective_steps_per_sec, 4),
        "speedup_vs_single_gpu": None,
        "losses": {
            "d_loss": d_loss,
            "g_loss": g_loss,
            "prior_loss": prior_loss,
        },
        "losses_finite": losses_finite,
        "non_finite_events": events_info["non_finite_events"],
        "sync_count": sync_count,
        "rejected_syncs": rejected_syncs,
        "mean_staleness": None if mean_staleness is None else round(mean_staleness, 4),
        "max_staleness": None if max_staleness is None else round(max_staleness, 4),
        "wire_mb_in": None if wire_mb_in is None else round(wire_mb_in, 4),
        "wire_mb_out": None if wire_mb_out is None else round(wire_mb_out, 4),
        "trainable_bytes": trainable_bytes,
        "excluded_frozen_bytes": excluded_frozen_bytes,
        "frozen_bytes_transmitted": frozen_bytes_transmitted,
        "zero_frozen_bytes_ok": zero_frozen_bytes_ok,
        "frozen_sha256": fed_doc.get("frozen_sha256") or manifest_fed.get("frozen_sha256"),
        "workers": worker_receipts,
        "fid": fid_value,
    }


def _extract_fid_from_receipt(receipt_path: Path) -> float | None:
    doc = _read_json_if_exists(receipt_path)
    if not doc:
        return None
    for container_key in ("scores", "metrics", "results"):
        sub = doc.get(container_key)
        if isinstance(sub, dict):
            for key in ("inception_fid", "fid", "inception/fid"):
                val = _as_finite_float(sub.get(key))
                if val is not None:
                    return val
    for key in ("inception_fid", "fid"):
        val = _as_finite_float(doc.get(key))
        if val is not None:
            return val
    return None


def finalize_report(
    *,
    plan: dict[str, Any],
    results: list[dict[str, Any]],
    vram_headroom: list[dict[str, Any]],
) -> dict[str, Any]:
    """Attach baseline speedups and cross-mode invariants to the final report."""
    baseline = next((r for r in results if r["mode"] == "single_gpu"), None)
    base_rate = baseline["effective_steps_per_sec"] if baseline and baseline["effective_steps_per_sec"] > 0 else None
    config_hashes = {r["config_sha256"] for r in results if r.get("config_sha256")}

    for row in results:
        if base_rate is not None and row["effective_steps_per_sec"] > 0:
            row["speedup_vs_single_gpu"] = round(row["effective_steps_per_sec"] / base_rate, 3)

    all_completed = all(r["status"] in ("complete", "completed") for r in results)
    all_finite = all(r["losses_finite"] for r in results)
    all_zero_frozen = all(r["zero_frozen_bytes_ok"] for r in results)
    same_config_sha = len(config_hashes) <= 1

    return {
        "schema_version": 1,
        "status": (
            "passed"
            if (all_completed and all_finite and all_zero_frozen and same_config_sha)
            else "failed"
        ),
        "checks": {
            "all_completed": all_completed,
            "all_losses_finite": all_finite,
            "zero_frozen_bytes_transmitted": all_zero_frozen,
            "identical_config_sha256": same_config_sha,
            "config_sha256_values": sorted(config_hashes),
        },
        "workload": plan["workload"],
        "fixed_initialization": plan["fixed_initialization"],
        "devices": plan["devices"],
        "islands": plan["islands"],
        "schedule": plan["schedule"],
        "vram_headroom": vram_headroom,
        "results": results,
    }


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render human- and AI-agent-readable Markdown comparison table."""
    has_fid = any(r.get("fid") is not None for r in report["results"])
    lines = [
        "# Dual-GPU Federated Training Benchmark",
        "",
        f"- **Workload**: `{report['workload']['kind']}` (`preset={report['workload']['preset']}`, "
        f"`seed={report['fixed_initialization']['seed']}`, fixed initialization, no seed sweeps)",
        f"- **Islands**: `{';'.join(report['islands'])}` | "
        f"**Schedule**: `steps={report['schedule']['steps']}`, `warmup={report['schedule']['warmup']}`, "
        f"`sync_every={report['schedule']['sync_every']}`, `stagger={report['schedule']['stagger']}`, "
        f"`cooldown={report['schedule']['cooldown']}`",
        f"- **Overall checks**: status=`{report['status']}`, "
        f"all_losses_finite=`{report['checks']['all_losses_finite']}`, "
        f"zero_frozen_bytes_transmitted=`{report['checks']['zero_frozen_bytes_transmitted']}`, "
        f"identical_config_sha256=`{report['checks']['identical_config_sha256']}`",
        "",
    ]

    if report.get("vram_headroom"):
        lines.append("## Pre-launch GPU VRAM Headroom")
        lines.append("")
        lines.append("| GPU | Name | Free (GiB) | Used (GiB) | Total (GiB) | Headroom OK |")
        lines.append("| ---: | :--- | ---: | ---: | ---: | :---: |")
        for gpu in report["vram_headroom"]:
            lines.append(
                f"| {gpu['device']} | {gpu['name']} | {gpu['free_gib']:.2f} | "
                f"{gpu['used_gib']:.2f} | {gpu['total_gib']:.2f} | {gpu['headroom_ok']} |"
            )
        lines.append("")

    header = (
        "| Mode | Eff. Steps | Wall (s) | Eff. Steps/s | Speedup | Syncs | Mean/Max Stale | "
        "Wire MB In/Out | Excl. Frozen (MB) | d_loss | g_loss | prior_loss | Finite |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |"
    if has_fid:
        header += " FID |"
        sep += " ---: |"
    lines.extend(["## Results", "", header, sep])

    def _fmt(val: float | None, fmt: str = ".4f") -> str:
        return "—" if val is None else format(val, fmt)

    for row in report["results"]:
        speedup_str = "—" if row["speedup_vs_single_gpu"] is None else f"{row['speedup_vs_single_gpu']:.2f}x"
        stale_str = (
            "—"
            if row["mean_staleness"] is None or row["max_staleness"] is None
            else f"{row['mean_staleness']:.2f} / {row['max_staleness']:.2f}"
        )
        wire_str = (
            "—"
            if row["merge_rule"] is None
            else f"{_fmt(row['wire_mb_in'], '.2f')} / {_fmt(row['wire_mb_out'], '.2f')}"
        )
        excl_mb = row["excluded_frozen_bytes"] / (1024 ** 2)
        losses = row["losses"]
        md_row = (
            f"| `{row['mode']}` | {row['effective_steps']} | {row['wall_seconds']:.2f} | "
            f"{row['effective_steps_per_sec']:.2f} | {speedup_str} | {row['sync_count']} | "
            f"{stale_str} | {wire_str} | {excl_mb:.2f} | "
            f"{_fmt(losses['d_loss'])} | {_fmt(losses['g_loss'])} | {_fmt(losses['prior_loss'])} | "
            f"{row['losses_finite']} |"
        )
        if has_fid:
            md_row += f" {_fmt(row.get('fid'), '.2f')} |"
        lines.append(md_row)

    lines.append("")
    return "\n".join(lines)


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI inputs and construct a complete dry-run execution plan (torch-free)."""
    modes = _parse_modes(args.modes)
    need_federated = any(rule is not None for _, rule in modes)
    islands, is_cpu = _parse_devices(args.devices, need_federated=need_federated)

    if args.warmup + args.cooldown > args.steps:
        raise ValueError(
            f"--warmup ({args.warmup}) + --cooldown ({args.cooldown}) cannot exceed --steps ({args.steps})"
        )
    if args.eval_fid and args.synthetic:
        raise ValueError("--eval-fid requires an image workload and cannot be combined with --synthetic")

    base_config = None if args.synthetic else _resolve_base_config(args.config)
    if args.synthetic:
        expect_frozen = True
    else:
        assert base_config is not None
        base_text = base_config.read_text(encoding="utf-8")
        expect_frozen = (
            "pretrained(" in base_text
            or "trainable = false" in base_text
            or "freeze_parameters = true" in base_text
        )
    cifar10_root = (
        args.cifar10_root
        if args.cifar10_root is not None
        else (_extract_cifar10_root(base_config) if base_config is not None else "~/.hypergan/cache/cifar10")
    )
    output_dir = Path(args.output).resolve()
    model_toml = output_dir / "benchmark_model.toml"
    model_toml_text = build_benchmark_model_toml(
        synthetic=args.synthetic,
        base_config=base_config,
        preset=args.preset,
        steps=args.steps,
        seed=args.seed,
        is_cpu=is_cpu,
        batch_size=args.batch_size,
    )

    min_free_gib = (
        args.min_free_vram_gib
        if args.min_free_vram_gib is not None
        else (0.5 if args.synthetic else 4.0)
    )
    primary_gpu = islands[0].split(",")[0]

    planned_runs: list[dict[str, Any]] = []
    for mode_name, merge_rule in modes:
        run_dir = output_dir / "runs" / mode_name
        cmd, env_overrides = _build_mode_command(
            python_exe=args.python,
            model_toml=model_toml,
            run_dir=run_dir,
            mode_name=mode_name,
            merge_rule=merge_rule,
            islands=islands,
            is_cpu=is_cpu,
            steps=args.steps,
            warmup=args.warmup,
            sync_every=args.sync_every,
            stagger=args.stagger,
            cooldown=args.cooldown,
            outer_lr=args.outer_lr,
            outer_momentum=args.outer_momentum,
            mix_alpha=args.mix_alpha,
            staleness=args.staleness,
            opt_sync=args.opt_sync,
            wire_dtype=args.wire_dtype,
            max_delta_norm=args.max_delta_norm,
            quorum=args.quorum,
        )
        entry: dict[str, Any] = {
            "mode": mode_name,
            "merge_rule": merge_rule,
            "run_dir": str(run_dir),
            "log_file": str(output_dir / "logs" / f"{mode_name}.log"),
            "command": cmd,
            "env_overrides": env_overrides,
        }
        if args.eval_fid:
            export_cmd, eval_cmd, eval_env, bundle_path, receipt_path = _build_fid_commands(
                python_exe=args.python,
                run_dir=run_dir,
                primary_gpu=primary_gpu,
                is_cpu=is_cpu,
                fid_samples=args.fid_samples,
                fid_batch_size=args.fid_batch_size,
                fid_seed=args.fid_seed,
                cifar10_root=cifar10_root,
            )
            entry["eval_fid"] = {
                "export_command": export_cmd,
                "eval_command": eval_cmd,
                "env_overrides": eval_env,
                "bundle_path": str(bundle_path),
                "receipt_path": str(receipt_path),
            }
        planned_runs.append(entry)

    return {
        "schema_version": 1,
        "dry_run": bool(args.plan or args.dry_run),
        "fixed_initialization": {
            "seed": args.seed,
            "seed_sweeps": False,
        },
        "workload": {
            "kind": "synthetic" if args.synthetic else "cifar10_dinov3_transformer",
            "base_config": None if base_config is None else str(base_config),
            "preset": args.preset,
            "batch_size_override": args.batch_size,
            "expect_frozen_backbone": expect_frozen,
        },
        "devices": args.devices,
        "islands": list(islands),
        "is_cpu": is_cpu,
        "gpu_indices": _unique_gpu_indices(islands),
        "schedule": {
            "steps": args.steps,
            "warmup": args.warmup,
            "sync_every": args.sync_every,
            "stagger": args.stagger,
            "cooldown": args.cooldown,
            "stop_on": "effective_steps",
            "staleness_decay": args.staleness,
            "sync_optimizer_state": args.opt_sync,
            "wire_dtype": args.wire_dtype,
            "outer_lr": args.outer_lr,
            "outer_momentum": args.outer_momentum,
            "mix_alpha": args.mix_alpha,
            "max_delta_norm": args.max_delta_norm,
            "quorum": args.quorum,
        },
        "vram_policy": {
            "min_free_vram_gib": min_free_gib,
            "allow_low_vram": bool(args.allow_low_vram),
        },
        "eval_fid": {
            "enabled": bool(args.eval_fid),
            "samples": args.fid_samples,
            "batch_size": args.fid_batch_size,
            "seed": args.fid_seed,
            "cifar10_root": cifar10_root,
        },
        "output_dir": str(output_dir),
        "benchmark_model_toml": str(model_toml),
        "benchmark_model_preview": model_toml_text,
        "runs": planned_runs,
    }


def _run_subprocess(
    cmd: list[str],
    *,
    env_overrides: dict[str, str],
    log_path: Path,
    timeout_seconds: float,
) -> float:
    env = os.environ.copy()
    src_dir = str(REPO_ROOT / "src")
    existing_pp = env.get("PYTHONPATH", "")
    if src_dir not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    env.update(env_overrides)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
            check=False,
        )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            pass
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}\n"
            f"See log: {log_path}\n--- log tail ---\n{tail}"
        )
    return elapsed


def execute_benchmark(plan: dict[str, Any], *, overwrite: bool, timeout_seconds: float) -> dict[str, Any]:
    output_dir = Path(plan["output_dir"])
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir} (pass --overwrite to replace)"
            )
        shutil.rmtree(output_dir)

    vram_headroom: list[dict[str, Any]] = []
    if not plan["is_cpu"]:
        vram_headroom = check_gpu_vram_headroom(
            plan["gpu_indices"],
            min_free_gib=plan["vram_policy"]["min_free_vram_gib"],
            allow_low_vram=plan["vram_policy"]["allow_low_vram"],
        )
        for gpu in vram_headroom:
            print(
                f"[vram] GPU {gpu['device']} ({gpu['name']}): "
                f"{gpu['free_gib']:.2f} GiB free / {gpu['total_gib']:.2f} GiB total "
                f"(used {gpu['used_gib']:.2f} GiB)"
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    (output_dir / "runs").mkdir(parents=True, exist_ok=True)
    model_toml = Path(plan["benchmark_model_toml"])
    model_toml.write_text(plan["benchmark_model_preview"], encoding="utf-8")

    results: list[dict[str, Any]] = []
    try:
        for run_spec in plan["runs"]:
            mode_name = run_spec["mode"]
            print(f"[bench] running {mode_name} -> {run_spec['run_dir']}")
            wall_seconds = _run_subprocess(
                run_spec["command"],
                env_overrides=run_spec["env_overrides"],
                log_path=Path(run_spec["log_file"]),
                timeout_seconds=timeout_seconds,
            )

            fid_value: float | None = None
            if "eval_fid" in run_spec:
                eval_spec = run_spec["eval_fid"]
                _run_subprocess(
                    eval_spec["export_command"],
                    env_overrides={},
                    log_path=output_dir / "logs" / f"{mode_name}.export.log",
                    timeout_seconds=timeout_seconds,
                )
                _run_subprocess(
                    eval_spec["eval_command"],
                    env_overrides=eval_spec["env_overrides"],
                    log_path=output_dir / "logs" / f"{mode_name}.fid.log",
                    timeout_seconds=timeout_seconds,
                )
                fid_value = _extract_fid_from_receipt(Path(eval_spec["receipt_path"]))

            metrics_row = parse_run_metrics(
                mode_name=mode_name,
                merge_rule=run_spec["merge_rule"],
                run_dir=Path(run_spec["run_dir"]),
                wall_seconds=wall_seconds,
                target_steps=plan["schedule"]["steps"],
                expect_frozen=bool(plan["workload"]["expect_frozen_backbone"]),
                fid_value=fid_value,
            )
            results.append(metrics_row)
            (output_dir / "partial.json").write_text(
                json.dumps(results, indent=2) + "\n", encoding="utf-8"
            )

        report = finalize_report(plan=plan, results=results, vram_headroom=vram_headroom)
        (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_text = render_comparison_markdown(report)
        (output_dir / "comparison.md").write_text(md_text, encoding="utf-8")
        print(md_text)

        if report["status"] != "passed":
            raise RuntimeError(
                f"Benchmark verification failed: {json.dumps(report['checks'], sort_keys=True)}"
            )
        return report
    except BaseException as exc:
        (output_dir / "failure.json").write_text(
            json.dumps({"status": "failed", "error": str(exc)}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Base hypergan-model/1 TOML config (default: examples/cifar10-pure-transformer-dinov3-nonorm.toml)",
    )
    parser.add_argument(
        "--preset",
        default=DEFAULT_PRESET,
        help=f"ParticleGAN/HyperGAN formulation preset override (default: {DEFAULT_PRESET})",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run a fast offline synthetic workload with a frozen auxiliary backbone and 256-particle prior (no downloads)",
    )
    parser.add_argument(
        "--modes",
        default=DEFAULT_MODES,
        help=(
            "Comma-separated comparison modes from {single_gpu,delta_sgd,weight_average,delayed_nesterov,quorum_diloco} "
            f"(default: {DEFAULT_MODES})"
        ),
    )
    parser.add_argument(
        "--devices",
        default="0,1",
        help="Comma-separated GPU indices (e.g. '0,1'), semicolon islands ('0,1;2,3'), or 'cpu,cpu' (default: 0,1)",
    )
    parser.add_argument(
        "--steps",
        type=_positive_int,
        default=200,
        help="Equal effective_steps budget compared across all modes (default: 200)",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=40,
        help="Master-only federated warmup steps before v0 broadcast (default: 40)",
    )
    parser.add_argument(
        "--sync-every",
        type=_positive_int,
        default=40,
        help="Worker local training steps between federated TCP syncs (default: 40)",
    )
    parser.add_argument(
        "--stagger",
        type=_non_negative_int,
        default=10,
        help="Per-worker first-round step offset to stagger initial sync bursts (default: 10)",
    )
    parser.add_argument(
        "--cooldown",
        type=_non_negative_int,
        default=40,
        help="Master-only cooldown refinement steps at the end of federated runs (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="Optional train.batch_size override (defaults to base config batch_size, or 32 for --synthetic)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Single fixed initialization seed shared by all modes (never swept; default: 0)",
    )
    parser.add_argument("--outer-lr", type=_positive_float, default=0.5, help="Federated outer_lr (default: 0.5)")
    parser.add_argument(
        "--outer-momentum",
        type=_non_negative_float,
        default=0.9,
        help="Federated outer_momentum in [0, 1) for delayed_nesterov/quorum_diloco (default: 0.9)",
    )
    parser.add_argument(
        "--mix-alpha",
        type=_positive_float,
        default=0.25,
        help="Federated mix_alpha in (0, 1] for weight_average (default: 0.25)",
    )
    parser.add_argument(
        "--staleness",
        choices=STALENESS_CHOICES,
        default="polynomial",
        help="Staleness decay schedule (default: polynomial)",
    )
    parser.add_argument(
        "--opt-sync",
        choices=OPT_SYNC_CHOICES,
        default="merge",
        help="Optimizer state synchronization mode (default: merge)",
    )
    parser.add_argument(
        "--wire-dtype",
        choices=WIRE_DTYPE_CHOICES,
        default="float32",
        help="Wire tensor serialization dtype (default: float32)",
    )
    parser.add_argument(
        "--max-delta-norm",
        type=_non_negative_float,
        default=0.0,
        help="Optional global L2 delta norm clip (0.0 disables; default: 0.0)",
    )
    parser.add_argument(
        "--quorum",
        type=_positive_int,
        default=1,
        help="Quorum size when quorum_diloco mode is selected (default: 1)",
    )
    parser.add_argument(
        "--min-free-vram-gib",
        type=_non_negative_float,
        default=None,
        help="Minimum free VRAM headroom (GiB) required per target GPU before launch (default: 4.0, or 0.5 for --synthetic)",
    )
    parser.add_argument(
        "--allow-low-vram",
        action="store_true",
        help="Allow launching even if free VRAM is below --min-free-vram-gib",
    )
    parser.add_argument(
        "--eval-fid",
        action="store_true",
        help="After each mode completes, export its EMA bundle and run Inception FID on the primary GPU",
    )
    parser.add_argument(
        "--fid-samples",
        type=_positive_int,
        default=5000,
        help="Number of generated/reference samples for --eval-fid (default: 5000)",
    )
    parser.add_argument(
        "--fid-batch-size",
        type=_positive_int,
        default=128,
        help="Batch size for --eval-fid (default: 128)",
    )
    parser.add_argument(
        "--fid-seed",
        type=int,
        default=34002,
        help="Deterministic evaluation seed for --eval-fid (default: 34002)",
    )
    parser.add_argument(
        "--cifar10-root",
        default=None,
        help="Optional CIFAR-10 root directory override for --eval-fid",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=3600.0,
        help="Per-mode subprocess timeout in seconds (default: 3600)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output directory for report.json, comparison.md, logs, and runs (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing --output directory",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print the resolved JSON benchmark plan and commands without touching GPUs or writing output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --plan",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used to invoke `python -m hypergan ...` (default: current interpreter)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (0.0 <= args.outer_momentum < 1.0):
        parser.error("--outer-momentum must be in [0.0, 1.0)")
    if not (0.0 < args.mix_alpha <= 1.0):
        parser.error("--mix-alpha must be in (0.0, 1.0]")

    plan = build_plan(args)
    if args.plan or args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    execute_benchmark(plan, overwrite=args.overwrite, timeout_seconds=args.timeout_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
