"""Split conditioner specification and auxiliary artifact emitter (SigLIP2, colorization BT.601, generic)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F

from ..colorspace import LUMA_FORMULA
from ..model_description import redact_text
from .package import atomic_write_bytes, atomic_write_json, sha256_file
from .spec import CONDITIONER_MODES

SIGLIP2_DEFAULT_MODEL_ID = "google/siglip2-base-patch16-224"
_TEXT_SCALE_RE = re.compile(r'scale\(\s*\w+\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*name\s*=\s*["\']g_text_scale["\']')


@dataclass
class ConditionerArtifact:
    """Conditioner metadata plus any emitted sidecar files (``spec.json``, ``train_mean``, ``prompt_bank``)."""

    kind: str  # "none" | "siglip2_text" | "colorization_luma" | "tensor"
    mode: str  # "manifest" | "prompt-bank" | "remote-endpoint"
    spec: dict[str, Any] = field(default_factory=dict)
    files: dict[str, Path] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _extract_in_graph_text_scale(config: Mapping[str, Any]) -> float | None:
    components = config.get("components")
    if not isinstance(components, Mapping):
        return None
    gen = components.get("generator")
    if not isinstance(gen, Mapping):
        return None
    src = (gen.get("args") or {}).get("source")
    if isinstance(src, str):
        m = _TEXT_SCALE_RE.search(src)
        if m:
            return float(m.group(1))
    return None


def _is_siglip2_model(
    orig_config: Mapping[str, Any],
    cond_specs: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any] | None]:
    data_cfg = orig_config.get("data") if isinstance(orig_config.get("data"), Mapping) else {}
    factory = str(data_cfg.get("factory") or "")
    if "TextImagePairData" in factory or "text2img" in factory:
        for cs in cond_specs:
            if cs["name"] in ("text", "text_pooled") or (len(cs["shape"]) == 2 and cs["shape"][1] == 768):
                return True, cs
    for cs in cond_specs:
        if cs["name"] in ("text_pooled", "text") and len(cs["shape"]) == 2 and cs["shape"][1] == 768:
            return True, cs
    return False, None


def _is_colorization_model(
    orig_config: Mapping[str, Any],
    cond_specs: list[dict[str, Any]],
    output_shape: list[int | str],
    *,
    stripped_preprocessors: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any] | None]:
    for prep in stripped_preprocessors:
        if prep.get("component") == "luma" or prep.get("exposed_input") == "gray":
            for cs in cond_specs:
                if cs["name"] == prep.get("exposed_input", "gray"):
                    return True, cs
    data_cfg = orig_config.get("data") if isinstance(orig_config.get("data"), Mapping) else {}
    factory = str(data_cfg.get("factory") or "")
    is_rgb_out = len(output_shape) == 4 and output_shape[1] == 3
    if is_rgb_out:
        for cs in cond_specs:
            if cs["name"] == "gray" and len(cs["shape"]) == 4 and cs["shape"][1] == 1:
                return True, cs
        if "ColorizationData" in factory or "colorization" in str(orig_config.get("name", "")).lower():
            if cond_specs:
                return True, cond_specs[0]
    return False, None


def _resolve_train_mean(
    orig_config: Mapping[str, Any],
    run_dir: Path | None,
) -> tuple[torch.Tensor | None, str | None]:
    """Attempt to load or compute the SigLIP2 training split mean embedding without leaking local paths."""
    if run_dir is not None:
        for cand_name in ("train_mean.pt", "conditioner/train_mean.pt", "train_mean.bin"):
            cand = run_dir / cand_name
            if cand.is_file():
                if cand.suffix == ".bin":
                    arr = np.frombuffer(cand.read_bytes(), dtype="<f4").copy()
                    return torch.from_numpy(arr).reshape(1, -1), None
                loaded = torch.load(cand, map_location="cpu", weights_only=True)
                if isinstance(loaded, torch.Tensor):
                    return loaded.detach().to(torch.float32).reshape(1, -1), None
                if isinstance(loaded, dict) and isinstance(loaded.get("train_mean"), torch.Tensor):
                    return loaded["train_mean"].detach().to(torch.float32).reshape(1, -1), None

    data_cfg = orig_config.get("data") if isinstance(orig_config.get("data"), Mapping) else {}
    data_args = data_cfg.get("args") if isinstance(data_cfg.get("args"), Mapping) else {}
    root = data_args.get("root")
    image_size = int(data_args.get("image_size", 128))
    if isinstance(root, str) and root and not root.startswith("…/"):
        root_path = Path(root).expanduser()
        if (root_path / "cache" / "siglip2_base_p16_224.pt").is_file() and (
            root_path / "cache" / f"images_{image_size}.pt"
        ).is_file():
            try:
                from ..text2img import _compute_train_text_mean
                mean_vec = _compute_train_text_mean(root_path, image_size=image_size)
                return mean_vec.detach().to(device="cpu", dtype=torch.float32).reshape(1, -1), None
            except Exception as exc:
                return None, f"Failed to compute SigLIP2 train_mean from dataset cache: {redact_text(str(exc))}"

    return None, (
        "Model uses center_text=true but the SigLIP2 dataset cache is unavailable on this host; "
        "conditioner/train_mean.bin was not emitted."
    )


def _load_prompt_bank(
    prompt_bank_path: Path,
    *,
    dim: int,
    center_text: bool,
    train_mean: torch.Tensor | None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load and validate a pre-encoded prompt bank JSON/SafeTensors/PT file."""
    path = Path(prompt_bank_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prompt bank file not found: {path}")

    prompts: list[str] = []
    embeddings: np.ndarray | None = None
    already_centered = True

    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            if not raw:
                raise ValueError("Prompt bank JSON list must be nonempty")
            rows = []
            for idx, item in enumerate(raw):
                if not isinstance(item, dict) or "prompt" not in item or "embedding" not in item:
                    raise ValueError(f"Prompt bank item {idx} must have 'prompt' and 'embedding' fields")
                prompts.append(str(item["prompt"]))
                rows.append(item["embedding"])
            embeddings = np.asarray(rows, dtype=np.float32)
        elif isinstance(raw, dict):
            already_centered = bool(raw.get("centered", True))
            if "prompts" in raw and "embeddings" in raw:
                prompts = [str(p) for p in raw["prompts"]]
                embeddings = np.asarray(raw["embeddings"], dtype=np.float32)
            elif "entries" in raw and isinstance(raw["entries"], list):
                rows = []
                for idx, item in enumerate(raw["entries"]):
                    prompts.append(str(item["prompt"]))
                    rows.append(item["embedding"])
                embeddings = np.asarray(rows, dtype=np.float32)
            else:
                raise ValueError("Prompt bank JSON must contain {prompts, embeddings} or a list of {prompt, embedding}")
        else:
            raise ValueError("Prompt bank JSON must be a list or object")
    elif suffix == ".safetensors":
        import safetensors.torch
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "embeddings" not in f.keys():
                raise ValueError("Prompt bank .safetensors must contain an 'embeddings' tensor")
            embeddings = f.get_tensor("embeddings").to(torch.float32).numpy()
            prompts = json.loads(meta.get("prompts", "[]"))
            already_centered = meta.get("centered", "true").lower() != "false"
            if not prompts:
                prompts = [f"prompt_{i}" for i in range(embeddings.shape[0])]
    else:
        raise ValueError(f"Unsupported prompt bank format {suffix!r}; use .json or .safetensors")

    if embeddings is None or embeddings.ndim != 2 or embeddings.shape[1] != dim:
        got = None if embeddings is None else list(embeddings.shape)
        raise ValueError(f"Prompt bank embeddings must have shape [N, {dim}], got {got}")
    if len(prompts) != embeddings.shape[0]:
        raise ValueError(
            f"Prompt bank prompt count ({len(prompts)}) does not match embeddings rows ({embeddings.shape[0]})"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Prompt bank contains non-finite values")

    emb_t = torch.from_numpy(embeddings.copy()).to(torch.float32)
    if center_text and not already_centered and train_mean is not None:
        emb_t = F.normalize(emb_t - train_mean.to(torch.float32), dim=-1)
    else:
        emb_t = F.normalize(emb_t, dim=-1)
    embeddings_out = emb_t.numpy().astype("<f4", copy=False)
    entries = [{"index": idx, "prompt": text} for idx, text in enumerate(prompts)]
    return entries, embeddings_out


def emit_conditioner_artifacts(
    *,
    orig_config: Mapping[str, Any],
    cond_specs: list[dict[str, Any]],
    output_shape: list[int | str],
    stripped_preprocessors: list[dict[str, Any]],
    conditioner_dir: Path | None,
    mode: str = "manifest",
    prompt_bank: Path | str | None = None,
    remote_endpoint: str | None = None,
    include_preprocessor: bool = False,
    run_dir: Path | None = None,
) -> ConditionerArtifact:
    """Detect the model's conditioning contract and write ``conditioner/spec.json`` (+ sidecars)."""
    if mode not in CONDITIONER_MODES:
        raise ValueError(f"conditioner must be one of {', '.join(CONDITIONER_MODES)}, got {mode!r}")

    effective_mode = mode
    if prompt_bank is not None and effective_mode == "manifest":
        effective_mode = "prompt-bank"
    if remote_endpoint is not None:
        parsed = urlparse(str(remote_endpoint))
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"remote_endpoint must be a valid http(s) URL, got {remote_endpoint!r}")
        if effective_mode == "manifest":
            effective_mode = "remote-endpoint"

    warnings: list[str] = []
    files: dict[str, Path] = {}
    is_siglip2, sig_cs = _is_siglip2_model(orig_config, cond_specs)
    is_color, col_cs = _is_colorization_model(
        orig_config,
        cond_specs,
        output_shape,
        stripped_preprocessors=stripped_preprocessors,
    )

    if not cond_specs:
        kind = "none"
        spec: dict[str, Any] = {
            "kind": "none",
            "mode": effective_mode,
            "inputs": [],
        }
    elif is_siglip2 and sig_cs is not None:
        kind = "siglip2_text"
        data_args = (orig_config.get("data") or {}).get("args") or {}
        center_text = bool(data_args.get("center_text", False))
        dim = int(sig_cs["shape"][1]) if len(sig_cs["shape"]) >= 2 and isinstance(sig_cs["shape"][1], int) else 768
        in_graph_scale = _extract_in_graph_text_scale(orig_config)
        spec = {
            "kind": "siglip2_text",
            "mode": effective_mode,
            "input_name": sig_cs["name"],
            "model_id": SIGLIP2_DEFAULT_MODEL_ID,
            "dim": dim,
            "l2_normalize": True,
            "center_text": center_text,
            "in_graph_scale": in_graph_scale,
            "inputs": cond_specs,
        }
        train_mean: torch.Tensor | None = None
        if center_text:
            train_mean, warn = _resolve_train_mean(orig_config, run_dir)
            if warn:
                warnings.append(warn)
                spec["train_mean_missing_warning"] = warn
            elif train_mean is not None and conditioner_dir is not None:
                conditioner_dir.mkdir(parents=True, exist_ok=True)
                mean_arr = train_mean.reshape(-1).numpy().astype("<f4", copy=False)
                mean_bin = conditioner_dir / "train_mean.bin"
                atomic_write_bytes(mean_bin, mean_arr.tobytes())
                files["train_mean_bin"] = mean_bin
                spec["train_mean_bin"] = "conditioner/train_mean.bin"
                spec["train_mean_sha256"] = sha256_file(mean_bin)
                try:
                    import safetensors.torch
                    mean_st = conditioner_dir / "train_mean.safetensors"
                    tmp_st = mean_st.with_name(mean_st.name + ".tmp")
                    try:
                        safetensors.torch.save_file(
                            {"train_mean": train_mean.contiguous().clone()},
                            str(tmp_st),
                            metadata={"model_id": SIGLIP2_DEFAULT_MODEL_ID, "dim": str(dim), "dtype": "float32"},
                        )
                        tmp_st.replace(mean_st)
                    finally:
                        tmp_st.unlink(missing_ok=True)
                    files["train_mean_safetensors"] = mean_st
                    spec["train_mean_safetensors"] = "conditioner/train_mean.safetensors"
                except ImportError:
                    pass

        if prompt_bank is not None:
            entries, emb_arr = _load_prompt_bank(
                Path(prompt_bank),
                dim=dim,
                center_text=center_text,
                train_mean=train_mean,
            )
            if conditioner_dir is not None:
                conditioner_dir.mkdir(parents=True, exist_ok=True)
                pb_bin = conditioner_dir / "prompt_bank.bin"
                atomic_write_bytes(pb_bin, emb_arr.tobytes())
                pb_json = conditioner_dir / "prompt_bank.json"
                atomic_write_json(
                    pb_json,
                    {
                        "dim": dim,
                        "count": len(entries),
                        "dtype": "float32",
                        "endian": "little",
                        "centered": center_text,
                        "bin": "conditioner/prompt_bank.bin",
                        "bin_sha256": sha256_file(pb_bin),
                        "entries": entries,
                    },
                )
                files["prompt_bank_bin"] = pb_bin
                files["prompt_bank_json"] = pb_json
                spec["prompt_bank"] = "conditioner/prompt_bank.json"
                spec["prompt_bank_bin"] = "conditioner/prompt_bank.bin"
                spec["prompt_bank_count"] = len(entries)

        if remote_endpoint is not None:
            spec["remote_endpoint"] = str(remote_endpoint)
    elif is_color and col_cs is not None:
        kind = "colorization_luma"
        spec = {
            "kind": "colorization_luma",
            "mode": effective_mode,
            "input_name": col_cs["name"],
            "include_preprocessor": bool(include_preprocessor),
            "formula": LUMA_FORMULA,
            "weights": {"r": 0.299, "g": 0.587, "b": 0.114},
            "alpha_composite": "white",
            "resize": "letterbox_lanczos",
            "range": [-1.0, 1.0],
            "layout": "nchw",
            "shape": col_cs["shape"],
            "dtype": col_cs["dtype"],
            "inputs": cond_specs,
        }
    else:
        kind = "tensor"
        spec = {
            "kind": "tensor",
            "mode": effective_mode,
            "inputs": cond_specs,
        }

    if conditioner_dir is not None:
        conditioner_dir.mkdir(parents=True, exist_ok=True)
        spec_path = atomic_write_json(conditioner_dir / "spec.json", spec)
        files["spec"] = spec_path

    return ConditionerArtifact(kind=kind, mode=effective_mode, spec=spec, files=files, warnings=warnings)


__all__ = [
    "ConditionerArtifact",
    "SIGLIP2_DEFAULT_MODEL_ID",
    "emit_conditioner_artifacts",
]
